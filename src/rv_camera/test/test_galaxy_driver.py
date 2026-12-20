# -*- coding: utf-8 -*-
"""rv_camera 图像转 BGR 与 180° 旋转单元测试（无硬件依赖）。"""
from pathlib import Path
import sys

import numpy as np

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from rv_camera.galaxy_driver import convert_rgb_to_bgr  # noqa: E402


def test_convert_rgb_to_bgr_channel_order() -> None:
    # RGB 纯红 (255, 0, 0) 应转为 BGR (0, 0, 255)；RGB 纯蓝 (0, 0, 255) 应转为 BGR (255, 0, 0)
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[0, 0] = [255, 10, 20]  # R=255, G=10, B=20
    rgb[1, 1] = [5, 15, 250]   # R=5, G=15, B=250

    bgr = convert_rgb_to_bgr(rgb, rotate_180=False)
    assert bgr.shape == (2, 2, 3)
    assert bgr.dtype == np.uint8
    np.testing.assert_array_equal(bgr[0, 0], [20, 10, 255])
    np.testing.assert_array_equal(bgr[1, 1], [250, 15, 5])


def test_convert_rgb_to_bgr_rotate_180() -> None:
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    rgb[0, 0] = [200, 100, 50]  # 左上角
    rgb[0, 3] = [10, 20, 30]    # 右上角

    bgr_rot = convert_rgb_to_bgr(rgb, rotate_180=True)
    assert bgr_rot.shape == (3, 4, 3)
    # 旋转 180° 后：原左上 (0,0) -> 新右下 (2,3)，原右上 (0,3) -> 新左下 (2,0)
    np.testing.assert_array_equal(bgr_rot[2, 3], [50, 100, 200])
    np.testing.assert_array_equal(bgr_rot[2, 0], [30, 20, 10])
    np.testing.assert_array_equal(bgr_rot[0, 0], [0, 0, 0])
