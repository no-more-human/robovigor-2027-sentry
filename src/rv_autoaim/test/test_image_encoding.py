# -*- coding: utf-8 -*-
"""rv_autoaim ROS Image encoding 解码与 RGB/BGR 自动转换单元测试。"""
from pathlib import Path
import sys

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from rv_autoaim.image_encoding import decode_image_to_bgr  # noqa: E402


def test_decode_bgr8_passthrough() -> None:
    src = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    out = decode_image_to_bgr(src.tobytes(), height=1, width=2, encoding="bgr8")
    assert out is not None
    assert out.shape == (1, 2, 3)
    np.testing.assert_array_equal(out, src)


def test_decode_rgb8_converts_to_bgr() -> None:
    rgb = np.array([[[255, 10, 20], [1, 2, 3]]], dtype=np.uint8)
    out = decode_image_to_bgr(rgb.tobytes(), height=1, width=2, encoding="rgb8")
    assert out is not None
    np.testing.assert_array_equal(out[0, 0], [20, 10, 255])
    np.testing.assert_array_equal(out[0, 1], [3, 2, 1])


def test_decode_rgba8_and_bgra8() -> None:
    rgba = np.array([[[200, 100, 50, 255]]], dtype=np.uint8)
    out_rgba = decode_image_to_bgr(rgba.tobytes(), height=1, width=1, encoding="rgba8")
    assert out_rgba is not None
    np.testing.assert_array_equal(out_rgba[0, 0], [50, 100, 200])

    bgra = np.array([[[50, 100, 200, 128]]], dtype=np.uint8)
    out_bgra = decode_image_to_bgr(bgra.tobytes(), height=1, width=1, encoding="bgra8")
    assert out_bgra is not None
    np.testing.assert_array_equal(out_bgra[0, 0], [50, 100, 200])


def test_decode_with_row_padding_step() -> None:
    # 2x2 BGR 图像，每行 6 字节 + 2 字节对齐填充 = step 8
    row0 = bytes([1, 2, 3, 4, 5, 6, 0, 0])
    row1 = bytes([7, 8, 9, 10, 11, 12, 0, 0])
    out = decode_image_to_bgr(row0 + row1, height=2, width=2, encoding="bgr8", step=8)
    assert out is not None
    np.testing.assert_array_equal(out[0, 0], [1, 2, 3])
    np.testing.assert_array_equal(out[1, 1], [10, 11, 12])


def test_decode_rejects_unsupported_or_invalid_inputs() -> None:
    data = bytes(12)
    assert decode_image_to_bgr(data, height=2, width=2, encoding="mono8") is None
    assert decode_image_to_bgr(data, height=2, width=2, encoding="bayer_rggb8") is None
    assert decode_image_to_bgr(bytes(5), height=2, width=2, encoding="bgr8") is None
    assert decode_image_to_bgr(data, height=0, width=2, encoding="bgr8") is None
    assert decode_image_to_bgr(data, height=2, width=2, encoding="bgr8", step=3) is None
