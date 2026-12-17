# -*- coding: utf-8 -*-
"""
弹道解算器弹速滤波与基础求解单元测试。

运行：
    python -m unittest discover -s src/rv_autoaim/test -v
"""
import math
from pathlib import Path
import sys
import unittest

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

from rv_autoaim.ballistics.projectile_solver import ProjectileSolver  # noqa: E402


DEFAULT_SPEED = 23.5
MIN_SPEED = 16.0
MAX_SPEED = 24.8
ALPHA = 0.25


class TestSpeedFilter(unittest.TestCase):
    """实测弹速滤波器的合法性校验、突变门控与平滑行为。"""

    def setUp(self) -> None:
        self.solver = ProjectileSolver(
            bullet_speed_default_mps=DEFAULT_SPEED,
            bullet_speed_min_mps=MIN_SPEED,
            bullet_speed_max_mps=MAX_SPEED,
        )

    def _update(self, measured_mps):
        return self.solver.update_measured_speed(measured_mps, alpha=ALPHA)

    def _assert_speed(self, expected_mps: float) -> None:
        self.assertAlmostEqual(self.solver.bullet_speed_mps, expected_mps, places=9)

    def test_invalid_inputs_are_rejected_and_speed_stays_unchanged(self) -> None:
        invalid_values = (0, float("nan"), float("inf"), 15.9, 100, None, "abc")
        for value in invalid_values:
            with self.subTest(value=value):
                result = self._update(value)
                self.assertAlmostEqual(result, DEFAULT_SPEED, places=9)
                self._assert_speed(DEFAULT_SPEED)

    def test_inputs_above_max_are_rejected(self) -> None:
        for value in (25.0, 25.5):
            with self.subTest(value=value):
                result = self._update(value)
                self.assertAlmostEqual(result, DEFAULT_SPEED, places=9)
                self._assert_speed(DEFAULT_SPEED)

    def test_valid_upper_boundary_24_8_updates_with_ema(self) -> None:
        result = self._update(24.8)
        expected = (1.0 - ALPHA) * DEFAULT_SPEED + ALPHA * 24.8
        self.assertAlmostEqual(result, expected, places=9)
        self.assertAlmostEqual(result, 23.825, places=9)
        self._assert_speed(23.825)

    def test_single_spike_17_0_is_marked_suspicious_without_update(self) -> None:
        result = self._update(17.0)
        self.assertAlmostEqual(result, DEFAULT_SPEED, places=9)
        self._assert_speed(DEFAULT_SPEED)
        self.assertEqual(self.solver._pending_count, 1)
        self.assertAlmostEqual(self.solver._pending_measured_mps, 17.0, places=9)

    def test_two_consecutive_17_0_confirm_and_update(self) -> None:
        first = self._update(17.0)
        self.assertAlmostEqual(first, DEFAULT_SPEED, places=9)
        second = self._update(17.0)
        expected = (1.0 - ALPHA) * DEFAULT_SPEED + ALPHA * 17.0
        self.assertAlmostEqual(second, expected, places=9)
        self.assertAlmostEqual(second, 21.875, places=9)
        self._assert_speed(21.875)
        self.assertEqual(self.solver._pending_count, 0)
        self.assertIsNone(self.solver._pending_measured_mps)

    def test_normal_input_clears_pending_suspicion_and_updates(self) -> None:
        self.assertAlmostEqual(self._update(17.0), DEFAULT_SPEED, places=9)
        self.assertEqual(self.solver._pending_count, 1)
        result = self._update(23.0)
        expected = (1.0 - ALPHA) * DEFAULT_SPEED + ALPHA * 23.0
        self.assertAlmostEqual(result, expected, places=9)
        self.assertAlmostEqual(result, 23.375, places=9)
        self._assert_speed(23.375)
        self.assertEqual(self.solver._pending_count, 0)
        self.assertIsNone(self.solver._pending_measured_mps)

    def test_invalid_input_does_not_reset_pending_confirmation(self) -> None:
        self.assertAlmostEqual(self._update(17.0), DEFAULT_SPEED, places=9)
        self.assertEqual(self.solver._pending_count, 1)
        self.assertAlmostEqual(self._update(100.0), DEFAULT_SPEED, places=9)
        self.assertEqual(self.solver._pending_count, 1)
        self.assertAlmostEqual(self.solver._pending_measured_mps, 17.0, places=9)
        result = self._update(17.0)
        self.assertAlmostEqual(result, 21.875, places=9)
        self._assert_speed(21.875)
        self.assertEqual(self.solver._pending_count, 0)

    def test_initialization_clamps_default_speed_to_bounds(self) -> None:
        high = ProjectileSolver(
            bullet_speed_default_mps=30.0,
            bullet_speed_min_mps=MIN_SPEED,
            bullet_speed_max_mps=MAX_SPEED,
        )
        low = ProjectileSolver(
            bullet_speed_default_mps=10.0,
            bullet_speed_min_mps=MIN_SPEED,
            bullet_speed_max_mps=MAX_SPEED,
        )
        self.assertAlmostEqual(high.bullet_speed_mps, MAX_SPEED, places=9)
        self.assertAlmostEqual(low.bullet_speed_mps, MIN_SPEED, places=9)

    def test_numeric_string_is_parsed_and_filtered(self) -> None:
        result = self._update("24.0")
        expected = (1.0 - ALPHA) * DEFAULT_SPEED + ALPHA * 24.0
        self.assertAlmostEqual(result, expected, places=9)
        self.assertAlmostEqual(result, 23.625, places=9)
        self._assert_speed(23.625)

    def test_input_26_0_above_max_is_rejected(self) -> None:
        result = self._update(26.0)
        self.assertAlmostEqual(result, DEFAULT_SPEED, places=9)
        self._assert_speed(DEFAULT_SPEED)

    def test_repeated_legal_step_22_0_is_tracked(self) -> None:
        values = [self._update(22.0) for _ in range(10)]
        self.assertAlmostEqual(values[0], 23.125, places=9)
        expected = 22.0 + (DEFAULT_SPEED - 22.0) * ((1.0 - ALPHA) ** 10)
        self.assertAlmostEqual(values[-1], expected, places=9)
        self.assertAlmostEqual(self.solver.bullet_speed_mps, expected, places=9)
        for previous, current in zip(values, values[1:]):
            self.assertLess(current, previous)
        self.assertGreater(values[-1], 22.0)

    def test_reverse_suspicious_input_resets_pending_count(self) -> None:
        # 先通过合法 22.0 输入把估计降到 22.6328125，使 24.8 成为合法范围内的向上可疑突变
        for _ in range(3):
            self._update(22.0)
        self.assertAlmostEqual(self.solver.bullet_speed_mps, 22.6328125, places=9)

        unchanged = self.solver.bullet_speed_mps
        self.assertAlmostEqual(self._update(17.0), unchanged, places=9)
        self.assertEqual(self.solver._pending_count, 1)
        self.assertAlmostEqual(self.solver._pending_measured_mps, 17.0, places=9)

        # 方向反转：不得复用旧方向计数直接更新，应重置为新的待确认方向
        self.assertAlmostEqual(self._update(24.8), unchanged, places=9)
        self._assert_speed(unchanged)
        self.assertEqual(self.solver._pending_count, 1)
        self.assertAlmostEqual(self.solver._pending_measured_mps, 24.8, places=9)

        # 同一新方向再次输入，才确认并执行 EMA
        expected = (1.0 - ALPHA) * unchanged + ALPHA * 24.8
        result = self._update(24.8)
        self.assertAlmostEqual(result, expected, places=9)
        self.assertAlmostEqual(result, 23.174609375, places=9)
        self.assertEqual(self.solver._pending_count, 0)


class TestBallisticSolver(unittest.TestCase):
    """1D 弹道模型基础求解行为。"""

    def setUp(self) -> None:
        self.solver = ProjectileSolver(
            bullet_speed_default_mps=DEFAULT_SPEED,
            bullet_speed_min_mps=MIN_SPEED,
            bullet_speed_max_mps=MAX_SPEED,
        )

    def _assert_solution_is_finite(self, solution) -> None:
        for field in (
            "yaw_target_rad",
            "pitch_target_rad",
            "flight_time_s",
            "impact_speed_mps",
            "impact_normal_speed_mps",
            "horizontal_dist_m",
        ):
            self.assertTrue(math.isfinite(getattr(solution, field)), msg=field)

    def test_normal_targets_at_2m_and_5m_are_valid_and_finite(self) -> None:
        for distance in (2.0, 5.0):
            with self.subTest(distance=distance):
                solution = self.solver.solve([distance, 0.0, 0.0])
                self.assertTrue(solution.valid)
                self.assertGreater(solution.flight_time_s, 0.0)
                self._assert_solution_is_finite(solution)

    def test_too_close_or_invalid_targets_return_invalid_without_exception(self) -> None:
        targets = (
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [float("nan"), 0.0, 0.0],
            [2.0, 0.0, float("inf")],
        )
        for target in targets:
            with self.subTest(target=target):
                solution = self.solver.solve(target)
                self.assertFalse(solution.valid)

    def test_lower_bullet_speed_requires_larger_pitch(self) -> None:
        distance = 5.0
        low_speed = self.solver.solve([distance, 0.0, 0.0], v0_override_mps=16.0)
        high_speed = self.solver.solve([distance, 0.0, 0.0], v0_override_mps=24.8)
        self.assertTrue(low_speed.valid)
        self.assertTrue(high_speed.valid)
        self.assertGreater(low_speed.pitch_target_rad, high_speed.pitch_target_rad)
        self._assert_solution_is_finite(low_speed)
        self._assert_solution_is_finite(high_speed)

    def test_pitch_monotonically_increases_with_target_height(self) -> None:
        pitches = []
        for height in (-0.3, 0.0, 0.3):
            with self.subTest(height=height):
                solution = self.solver.solve([5.0, 0.0, height])
                self.assertTrue(solution.valid)
                self._assert_solution_is_finite(solution)
                pitches.append(solution.pitch_target_rad)
        self.assertLess(pitches[0], pitches[1])
        self.assertLess(pitches[1], pitches[2])


if __name__ == "__main__":
    unittest.main()
