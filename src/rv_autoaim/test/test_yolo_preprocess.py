"""Offline YOLO letterbox regression tests against the original OpenCV pipeline."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rv_autoaim.detectors.yolo_detector import YoloArmorDetector  # noqa: E402


def reference(frame, input_hw):
    h, w = frame.shape[:2]
    th, tw = input_hw
    scale = min(tw / w, th / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (tw - nw) * 0.5, (th - nh) * 0.5
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    blob = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(blob), scale, (float(left), float(top))


class TestYoloPreprocess(unittest.TestCase):
    def setUp(self):
        self.detector = YoloArmorDetector(backend="lightbar_only")

    def test_exact_output_across_layout_changes(self):
        rng = np.random.default_rng(42)
        for hw in [(256, 256), (384, 640), (255, 257)]:
            self.detector._input_hw = hw
            for h, w in [(1024, 1280), (720, 1280), (481, 639), (640, 480),
                         (256, 256), (513, 511), (1024, 1280)]:
                with self.subTest(hw=hw, frame=(h, w)):
                    frame = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
                    if h == 481:
                        frame = frame[:, ::-1]
                    frame.setflags(write=False)
                    expected, scale, pad = reference(frame, hw)
                    actual, s, p = self.detector._preprocess(frame)
                    self.assertEqual((s, p), (scale, pad))
                    self.assertEqual(actual.dtype, np.float32)
                    self.assertTrue(actual.flags.c_contiguous)
                    np.testing.assert_array_equal(actual, expected)

    def test_buffer_reuse_and_thread_isolation(self):
        frame = np.zeros((64, 80, 3), dtype=np.uint8)
        preprocess = self.detector._preprocess
        first = preprocess(frame)[0]
        frame[:] = (255, 127, 1)
        second = preprocess(frame)[0]
        self.assertIs(first, second)
        with ThreadPoolExecutor(max_workers=1) as pool:
            other = pool.submit(preprocess, np.zeros_like(frame)).result()[0]
        self.assertFalse(np.shares_memory(second, other))
        np.testing.assert_array_equal(second, reference(frame, (256, 256))[0])
