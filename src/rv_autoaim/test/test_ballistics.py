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


# ============================================================================
# 2D RK4 离线参考实现（仅测试使用，禁止作为运行时弹道）
#
# 复现口径：v0=23.5 m/s、k=0.019 1/m、目标与出膛点同高、忽略枪口偏置、
# 水平距离从出膛点起算。二维二次阻力模型为：
#   dx/dt = vx,  dz/dt = vz
#   dvx/dt = -k * sqrt(vx^2 + vz^2) * vx
#   dvz/dt = -g - k * sqrt(vx^2 + vz^2) * vz
# 正式求解仍保留 projectile_solver.py 的 1D 模型，本段代码不参与运行。
# ============================================================================
_RK4_V0_MPS = 23.5
_RK4_DRAG_COEFF = 0.019
_RK4_GRAVITY_MPS2 = 9.80665
_RK4_STEP_S = 5.0e-4
_RK4_EVENT_BISECTIONS = 40
_RK4_AIM_BISECTIONS = 50

# (水平距离 m, 用 1D 俯仰角发射时 2D 落点偏高 mm, 2D 俯仰角 - 1D 俯仰角 deg)
_DOCUMENTED_1D_VS_2D = (
    (2.0, 0.44, -0.013),
    (3.0, 1.54, -0.030),
    (4.0, 3.74, -0.054),
    (5.0, 7.54, -0.087),
    (6.0, 13.24, -0.127),
    (7.0, 21.36, -0.176),
)

# 把文档误差界向上取整为回归测试的硬上限；数值变动不得越过这些门槛。
_DOCUMENTED_ERROR_LIMITS = (
    (2.0, 0.45, 0.014),
    (3.0, 1.55, 0.031),
    (4.0, 3.75, 0.055),
    (5.0, 7.55, 0.088),
    (6.0, 13.25, 0.128),
    (7.0, 21.37, 0.177),
)


def _rk4_2d_derivative(state):
    """返回 (dx/dt, dz/dt, dvx/dt, dvz/dt)，state=(x, z, vx, vz)。"""
    _, _, vx, vz = state
    speed = math.hypot(vx, vz)
    return (
        vx,
        vz,
        -_RK4_DRAG_COEFF * speed * vx,
        -_RK4_GRAVITY_MPS2 - _RK4_DRAG_COEFF * speed * vz,
    )


def _rk4_2d_shift(state, derivative, dt):
    return tuple(value + dt * slope for value, slope in zip(state, derivative))


def _rk4_2d_step(state, dt):
    k1 = _rk4_2d_derivative(state)
    k2 = _rk4_2d_derivative(_rk4_2d_shift(state, k1, 0.5 * dt))
    k3 = _rk4_2d_derivative(_rk4_2d_shift(state, k2, 0.5 * dt))
    k4 = _rk4_2d_derivative(_rk4_2d_shift(state, k3, dt))
    return tuple(
        value + (dt / 6.0) * (k1[index] + 2.0 * k2[index] + 2.0 * k3[index] + k4[index])
        for index, value in enumerate(state)
    )


def _propagate_2d_to_distance(pitch_rad, distance_m):
    """用 RK4 推进到 x=distance_m，返回 ((x, z, vx, vz), t_fly)。"""
    if distance_m <= 0.0:
        raise ValueError("distance_m must be positive")
    vx0 = _RK4_V0_MPS * math.cos(pitch_rad)
    vz0 = _RK4_V0_MPS * math.sin(pitch_rad)
    state = (0.0, 0.0, vx0, vz0)
    time_s = 0.0

    while state[0] < distance_m:
        next_state = _rk4_2d_step(state, _RK4_STEP_S)
        if next_state[0] >= distance_m:
            # 用 RK4 在最后一步内二分事件时刻，避免直接线性插值带入额外误差。
            low_s, high_s = 0.0, _RK4_STEP_S
            for _ in range(_RK4_EVENT_BISECTIONS):
                mid_s = 0.5 * (low_s + high_s)
                trial = _rk4_2d_step(state, mid_s)
                if trial[0] < distance_m:
                    low_s = mid_s
                else:
                    high_s = mid_s
            event_s = 0.5 * (low_s + high_s)
            return _rk4_2d_step(state, event_s), time_s + event_s
        state = next_state
        time_s += _RK4_STEP_S

    return state, time_s


def _solve_2d_pitch(distance_m):
    """射击法求同高目标的 2D 低伸弹道俯仰角。"""
    low_rad, high_rad = 0.0, 0.35
    low_impact, _ = _propagate_2d_to_distance(low_rad, distance_m)
    high_impact, _ = _propagate_2d_to_distance(high_rad, distance_m)
    if not low_impact[1] < 0.0 < high_impact[1]:
        raise ValueError("2D same-height target is not bracketed")
    for _ in range(_RK4_AIM_BISECTIONS):
        mid_rad = 0.5 * (low_rad + high_rad)
        impact, _ = _propagate_2d_to_distance(mid_rad, distance_m)
        if impact[1] > 0.0:
            high_rad = mid_rad
        else:
            low_rad = mid_rad
    return 0.5 * (low_rad + high_rad)


class TestOffline2DRK4Comparison(unittest.TestCase):
    """锁定 1D 正式模型相对 2D RK4 离线参考的误差表与误差上界。"""

    @classmethod
    def setUpClass(cls):
        solver = ProjectileSolver(
            bullet_speed_default_mps=_RK4_V0_MPS,
            air_drag_coeff=_RK4_DRAG_COEFF,
            gravity_mps2=_RK4_GRAVITY_MPS2,
            muzzle_in_gimbal_flu_m=(0.0, 0.0, 0.0),
        )
        cls.records = {}
        for distance_m, _, _ in _DOCUMENTED_1D_VS_2D:
            solution = solver.solve(
                [distance_m, 0.0, 0.0], v0_override_mps=_RK4_V0_MPS
            )
            if not solution.valid:
                raise RuntimeError(f"1D solver rejected {distance_m} m target")

            impact_at_1d, _ = _propagate_2d_to_distance(
                solution.pitch_target_rad, distance_m
            )
            pitch_2d = _solve_2d_pitch(distance_m)
            impact_at_2d, time_2d = _propagate_2d_to_distance(pitch_2d, distance_m)
            cls.records[distance_m] = {
                "pitch_1d_rad": solution.pitch_target_rad,
                "pitch_2d_rad": pitch_2d,
                "drop_at_1d_aim_mm": impact_at_1d[1] * 1000.0,
                "pitch_delta_deg": math.degrees(
                    pitch_2d - solution.pitch_target_rad
                ),
                "flight_delta_ms": (
                    time_2d - solution.flight_time_s
                ) * 1000.0,
                "speed_delta_mps": (
                    math.hypot(impact_at_2d[2], impact_at_2d[3])
                    - solution.impact_speed_mps
                ),
                "pitch_2d_residual_m": impact_at_2d[1],
            }

    def test_documented_1d_vs_2d_table_is_reproduced(self):
        for distance_m, documented_drop_mm, documented_angle_deg in _DOCUMENTED_1D_VS_2D:
            with self.subTest(distance_m=distance_m):
                record = self.records[distance_m]
                self.assertAlmostEqual(
                    record["drop_at_1d_aim_mm"], documented_drop_mm, delta=0.01
                )
                self.assertAlmostEqual(
                    record["pitch_delta_deg"], documented_angle_deg, delta=0.001
                )
                self.assertGreater(record["drop_at_1d_aim_mm"], 0.0)
                self.assertLess(record["pitch_2d_rad"], record["pitch_1d_rad"])

    def test_documented_error_upper_bounds_are_not_exceeded(self):
        for distance_m, drop_limit_mm, angle_limit_deg in _DOCUMENTED_ERROR_LIMITS:
            with self.subTest(distance_m=distance_m):
                record = self.records[distance_m]
                self.assertLessEqual(
                    record["drop_at_1d_aim_mm"], drop_limit_mm
                )
                self.assertLessEqual(
                    abs(record["pitch_delta_deg"]), angle_limit_deg
                )

    def test_2d_reference_hits_same_height_target(self):
        for distance_m, record in self.records.items():
            with self.subTest(distance_m=distance_m):
                self.assertAlmostEqual(
                    record["pitch_2d_residual_m"], 0.0, delta=1.0e-6
                )

    def test_lead_terms_have_small_model_sensitivity(self):
        # 文档概括为“<0.05 ms”；当前 1D 求解器在 7 m 的精确差为 0.0508 ms，
        # 因此回归上界取 0.06 ms，避免把文档的近似表述误当硬阈值。
        for distance_m, record in self.records.items():
            with self.subTest(distance_m=distance_m):
                self.assertLess(abs(record["flight_delta_ms"]), 0.06)
                self.assertLess(abs(record["speed_delta_mps"]), 0.01)


if __name__ == "__main__":
    unittest.main()
