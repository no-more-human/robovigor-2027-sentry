# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：ROS 2 sensor_msgs/Image 到 OpenCV 标准 BGR 数组的统一解码与校验 (image_encoding.py)
运行平台：Nano-A / PC 离线仿真端
设计目的：
  在自瞄节点入口显式校验 Image.encoding（bgr8 / rgb8 / bgra8 / rgba8）与字节尺寸，
  对 bgr8 保持零拷贝，对 rgb8/rgba8/bgra8 自动转为 BGR，彻底消除跨节点 RGB/BGR 混用隐患。
================================================================================
"""
from typing import Optional, Union

import cv2
import numpy as np

BufferLike = Union[bytes, bytearray, memoryview, np.ndarray]

_ENCODING_CHANNELS = {
    "bgr8": 3,
    "rgb8": 3,
    "bgra8": 4,
    "rgba8": 4,
}


def decode_image_to_bgr(
    data: BufferLike,
    height: int,
    width: int,
    encoding: str = "bgr8",
    step: int = 0,
) -> Optional[np.ndarray]:
    """将 ROS Image 原始字节按 encoding 解码为 (H, W, 3) uint8 BGR 图像；非法输入返回 None。"""
    h = int(height)
    w = int(width)
    if h <= 0 or w <= 0:
        return None

    enc = (encoding or "bgr8").strip().lower()
    channels = _ENCODING_CHANNELS.get(enc)
    if channels is None:
        return None

    buf = memoryview(data)
    row_bytes = w * channels
    stride = int(step) if int(step) > 0 else row_bytes
    if stride < row_bytes:
        return None

    required_bytes = h * stride
    if buf.nbytes < required_bytes:
        return None

    if stride == row_bytes:
        raw = np.frombuffer(buf, dtype=np.uint8, count=required_bytes).reshape((h, w, channels))
    else:
        raw = (
            np.frombuffer(buf, dtype=np.uint8, count=required_bytes)
            .reshape((h, stride))[:, :row_bytes]
            .reshape((h, w, channels))
        )

    if enc == "bgr8":
        return raw
    if enc == "rgb8":
        return cv2.cvtColor(raw, cv2.COLOR_RGB2BGR)
    if enc == "bgra8":
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    if enc == "rgba8":
        return cv2.cvtColor(raw, cv2.COLOR_RGBA2BGR)
    return None
