# -*- coding: utf-8 -*-
"""rv_camera 图像后处理与 180° 旋转单元测试（无硬件依赖）。"""
from pathlib import Path
import sys

import cv2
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


def test_bayer_rotation_matches_decode_first() -> None:
    rng = np.random.default_rng(42)
    for code in (cv2.COLOR_BayerBG2BGR, cv2.COLOR_BayerRG2BGR,
                 cv2.COLOR_BayerGB2BGR, cv2.COLOR_BayerGR2BGR, cv2.COLOR_GRAY2BGR):
        for shape in ((48, 64), (47, 64), (48, 63), (47, 63)):
            raw = rng.integers(0, 256, shape, dtype=np.uint8)
            reference = cv2.cvtColor(raw, code)
            np.testing.assert_array_equal(postprocess_galaxy_frame(raw, False, code), reference)
            expected = cv2.rotate(reference, cv2.ROTATE_180)
            np.testing.assert_array_equal(postprocess_galaxy_frame(raw, True, code), expected)
            raw12 = raw.astype(np.uint16) << 4
            np.testing.assert_array_equal(postprocess_galaxy_frame(raw12, True, code, 4), expected)


def test_bayer_red_blue_and_buffer_reuse() -> None:
    for pattern, code in (("RGGB", cv2.COLOR_BayerBG2BGR), ("BGGR", cv2.COLOR_BayerRG2BGR),
                          ("GRBG", cv2.COLOR_BayerGB2BGR), ("GBRG", cv2.COLOR_BayerGR2BGR)):
        raw = np.empty((32, 48), dtype=np.uint8)
        for i, channel in enumerate(pattern):
            raw[i // 2::2, i % 2:24:2] = {"R": 220, "G": 90, "B": 20}[channel]
            raw[i // 2::2, 24 + i % 2::2] = {"R": 20, "G": 90, "B": 220}[channel]
        raw.setflags(write=False)
        scratch = np.empty_like(raw)
        first = postprocess_galaxy_frame(raw, True, code, rotation_buffer=scratch)
        np.testing.assert_array_equal(scratch, raw[::-1, ::-1])
        np.testing.assert_array_equal(first[16, 10], [220, 90, 20])
        np.testing.assert_array_equal(first[16, 38], [20, 90, 220])
        saved = first.copy()
        second = postprocess_galaxy_frame(np.zeros_like(raw), True, code, rotation_buffer=scratch)
        assert not np.shares_memory(first, second)
        np.testing.assert_array_equal(first, saved)
        assert not second.any()
