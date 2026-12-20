# -*- coding: utf-8 -*-
"""rv_camera 图像后处理与 180° 旋转单元测试（无硬件依赖）。"""
from pathlib import Path
import sys

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from rv_camera.galaxy_driver import postprocess_galaxy_frame  # noqa: E402


def test_postprocess_preserves_channel_order() -> None:
    # 不做额外 R/B 通道交换（实车大恒 SDK 产出已与 OpenCV BGR 对齐）
    src = np.zeros((2, 2, 3), dtype=np.uint8)
    src[0, 0] = [20, 10, 255]
    src[1, 1] = [250, 15, 5]

    out = postprocess_galaxy_frame(src, rotate_180=False)
    assert out.shape == (2, 2, 3)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out[0, 0], [20, 10, 255])
    np.testing.assert_array_equal(out[1, 1], [250, 15, 5])


def test_postprocess_rotate_180() -> None:
    src = np.zeros((3, 4, 3), dtype=np.uint8)
    src[0, 0] = [50, 100, 200]  # 左上角
    src[0, 3] = [30, 20, 10]    # 右上角

    out_rot = postprocess_galaxy_frame(src, rotate_180=True)
    assert out_rot.shape == (3, 4, 3)
    # 旋转 180° 后：原左上 (0,0) -> 新右下 (2,3)，原右上 (0,3) -> 新左下 (2,0)
    np.testing.assert_array_equal(out_rot[2, 3], [50, 100, 200])
    np.testing.assert_array_equal(out_rot[2, 0], [30, 20, 10])
    np.testing.assert_array_equal(out_rot[0, 0], [0, 0, 0])
