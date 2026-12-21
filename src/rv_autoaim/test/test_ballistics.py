# -*- coding: utf-8 -*-
"""
弹道解算器弹速滤波、基础求解与 1D/2D 模型差异单元测试。

运行：
    python -m unittest discover -s src/rv_autoaim/test -v

说明：文件末尾的 2D-RK4 仅作为离线参考实现用于 T2 模型评审，不参与实车运行时求解。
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


# ---------------------------------------------------------------------------
# 2D 空气阻力 RK4 离线参考模型（仅测试用，不参与实车运行时求解）
# 参考模型：x-z 平面质点，速度 v=(vx, vz)
#   ax = -k * |v| * vx
#   az = -g - k * |v| * vz
# 正式 1D 求解器无重力弹道按直线 z=x*tan(p) 近似，仅水平速度做二次风阻衰减，
# 重力下坠以 -0.5*g*t_fly^2 叠加；2D 参考对合速度施加二次风阻，竖直阻力随
# 速度方向变化，故同 pitch 下 2D 落点偏高，需更低 pitch 才能命中同高目标。
#
# 决策记录摘要（详见 T2 评审说明/测试报告）：
#   - 本次实打继续使用 1D；2D-RK4 仅为离线参考，不新增运行时 drag_model 开关。
#   - RK4 升级触发条件：实打 4-5m 残差 > 10mm，或 6-7m 残差 > 15mm。
#   - 禁止为拟合竖直落点而单独修改 air_drag_coeff；改 k 必须同时评估飞行时间/
#     提前量影响。本表 7m 的模型差异已超过 15mm，若实打覆盖 7m 需重点复核。
#   - 本表是 1D/2D 模型间差异，不等同于实打命中残差；实打触发判断仍以实打记录为准。
#   - 离线误差上界：2-7m 落点偏高 0.44~21.36mm、pitch 差 0.013~0.176°、
#     飞行时间差 ≤0.06ms、末端速度差 ≤0.01m/s（7m 飞行时间精确差约 0.0508ms）。
#   - 2-5m 最大落点偏高 7.54mm（低于 10mm 触发线）；6m 13.24mm（低于 15mm）；
#     7m 21.36mm（高于 15mm），若实打覆盖 7m 需重点复核。
#   - 对照实验将枪口外参置零、目标与出膛点同高，以隔离阻力模型差异；正式求解
#     仍保留默认枪口外参，实车绝对落点还需结合零偏与实打标定。
# ---------------------------------------------------------------------------
RK4_REFERENCE_DRAG_COEFF = 0.019
RK4_REFERENCE_GRAVITY_MPS2 = 9.80665
RK4_REFERENCE_STEP_S = 5.0e-4
_RK4_MAX_STEP_HALVINGS = 64

# (距离 m, 1D 瞄准时 2D 落点偏高 mm, 2D 所需 pitch - 1D pitch deg)
RK4_REFERENCE_TABLE = (
    (2.0, 0.44, -0.013),
    (3.0, 1.54, -0.030),
    (4.0, 3.74, -0.054),
    (5.0, 7.54, -0.087),
    (6.0, 13.24, -0.127),
    (7.0, 21.36, -0.176),
)
RK4_MAX_LANDING_ERROR_MM = 22.0
RK4_MAX_PITCH_ERROR_DEG = 0.18
# 7m 精确 |Δt|≈0.0508ms，略高于文档“<0.05ms”的两位小数口径；离线参考上界取 0.06ms。
RK4_MAX_FLIGHT_TIME_DIFF_MS = 0.06
RK4_MAX_IMPACT_SPEED_DIFF_MPS = 0.01


def _rk4_derivative(
    vx_mps: float,
    vz_mps: float,
    drag_coeff: float,
    gravity_mps2: float,
) -> tuple[float, float]:
    """返回 2D 质点模型的 (ax, az)。"""
    speed_mps = math.hypot(vx_mps, vz_mps)
    return (
        -drag_coeff * speed_mps * vx_mps,
        -gravity_mps2 - drag_coeff * speed_mps * vz_mps,
    )


def _rk4_trajectory_to_x(
    pitch_rad: float,
    target_x_m: float,
    v0_mps: float = DEFAULT_SPEED,
    drag_coeff: float = RK4_REFERENCE_DRAG_COEFF,
    gravity_mps2: float = RK4_REFERENCE_GRAVITY_MPS2,
    step_s: float = RK4_REFERENCE_STEP_S,
) -> tuple[float, float, float]:
    """
    对 2D 空气阻力模型做 RK4 积分，积分到水平距离 target_x_m。

    返回 (相对出膛点的高度 z, 飞行时间, 末端速率)。积分跨越目标 x 时自动减半步长，
    保证在 x=target_x_m 处精确截断，避免插值误差影响毫米级落点比较。
    """
    x_m = 0.0
    z_m = 0.0
    vx_mps = v0_mps * math.cos(pitch_rad)
    vz_mps = v0_mps * math.sin(pitch_rad)
    time_s = 0.0

    while x_m < target_x_m:
        step = step_s
        for _ in range(_RK4_MAX_STEP_HALVINGS):
            k1_vx, k1_vz = _rk4_derivative(vx_mps, vz_mps, drag_coeff, gravity_mps2)
            k2_vx, k2_vz = _rk4_derivative(
                vx_mps + 0.5 * step * k1_vx,
                vz_mps + 0.5 * step * k1_vz,
                drag_coeff,
                gravity_mps2,
            )
            k3_vx, k3_vz = _rk4_derivative(
                vx_mps + 0.5 * step * k2_vx,
                vz_mps + 0.5 * step * k2_vz,
                drag_coeff,
                gravity_mps2,
            )
            k4_vx, k4_vz = _rk4_derivative(
                vx_mps + step * k3_vx,
                vz_mps + step * k3_vz,
                drag_coeff,
                gravity_mps2,
            )
            next_x_m = x_m + step / 6.0 * (
                vx_mps
                + 2.0 * (vx_mps + 0.5 * step * k1_vx)
                + 2.0 * (vx_mps + 0.5 * step * k2_vx)
                + (vx_mps + step * k3_vx)
            )
            if next_x_m <= target_x_m:
                break
            step *= 0.5
        else:
            raise RuntimeError("RK4 步长细化未能收敛到目标水平距离")

        x_m = next_x_m
        z_m += step / 6.0 * (
            vz_mps
            + 2.0 * (vz_mps + 0.5 * step * k1_vz)
            + 2.0 * (vz_mps + 0.5 * step * k2_vz)
            + (vz_mps + step * k3_vz)
        )
        vx_mps += step / 6.0 * (k1_vx + 2.0 * k2_vx + 2.0 * k3_vx + k4_vx)
        vz_mps += step / 6.0 * (k1_vz + 2.0 * k2_vz + 2.0 * k3_vz + k4_vz)
        time_s += step

    return z_m, time_s, math.hypot(vx_mps, vz_mps)


def _rk4_hit_pitch_rad(
    target_x_m: float,
    v0_mps: float = DEFAULT_SPEED,
    drag_coeff: float = RK4_REFERENCE_DRAG_COEFF,
    gravity_mps2: float = RK4_REFERENCE_GRAVITY_MPS2,
    step_s: float = RK4_REFERENCE_STEP_S,
) -> float:
    """二分求 2D-RK4 模型命中同高目标 target_x_m 所需的 pitch (rad)。"""
    low = 0.0
    high = 0.2
    low_z, _, _ = _rk4_trajectory_to_x(
        low, target_x_m, v0_mps=v0_mps, drag_coeff=drag_coeff,
        gravity_mps2=gravity_mps2, step_s=step_s,
    )
    high_z, _, _ = _rk4_trajectory_to_x(
        high, target_x_m, v0_mps=v0_mps, drag_coeff=drag_coeff,
        gravity_mps2=gravity_mps2, step_s=step_s,
    )
    if not (low_z < 0.0 < high_z):
        raise RuntimeError("RK4 俯仰角二分区间未包住同高目标")

    for _ in range(60):
        mid = 0.5 * (low + high)
        mid_z, _, _ = _rk4_trajectory_to_x(
            mid, target_x_m, v0_mps=v0_mps, drag_coeff=drag_coeff,
            gravity_mps2=gravity_mps2, step_s=step_s,
        )
        if mid_z < 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


class TestBallisticModelReference(unittest.TestCase):
    """1D 正式模型与 2D-RK4 离线参考的 2-7m 同高目标误差评估。"""

    def setUp(self) -> None:
        # 对照实验令虚拟枪口与俯仰轴原点重合，仅比较阻力模型差异；正式求解仍用默认枪口外参。
        self.solver = ProjectileSolver(
            bullet_speed_default_mps=DEFAULT_SPEED,
            bullet_speed_min_mps=MIN_SPEED,
            bullet_speed_max_mps=MAX_SPEED,
            air_drag_coeff=RK4_REFERENCE_DRAG_COEFF,
            gravity_mps2=RK4_REFERENCE_GRAVITY_MPS2,
            muzzle_in_gimbal_flu_m=(0.0, 0.0, 0.0),
        )

    def _compare_at_distance(self, distance_m: float) -> tuple[float, float, float, float]:
        solution = self.solver.solve([distance_m, 0.0, 0.0])
        self.assertTrue(solution.valid)

        # 1) 用 1D 输出的 pitch 发射，2D 模型在 x=d 处相对目标的高度差
        landing_z_m, _, _ = _rk4_trajectory_to_x(
            solution.pitch_target_rad, distance_m
        )
        # 2) 2D 模型命中同高目标所需 pitch，并取其飞行时间/末端速率
        hit_pitch_rad = _rk4_hit_pitch_rad(distance_m)
        _, flight_time_2d_s, impact_speed_2d_mps = _rk4_trajectory_to_x(
            hit_pitch_rad, distance_m
        )
        return (
            landing_z_m * 1000.0,
            math.degrees(hit_pitch_rad - solution.pitch_target_rad),
            (flight_time_2d_s - solution.flight_time_s) * 1000.0,
            impact_speed_2d_mps - solution.impact_speed_mps,
        )

    def test_1d_vs_rk4_discrepancy_matches_reference_table_and_bounds(self) -> None:
        previous_landing_mm = 0.0
        previous_angle_deg = 0.0
        for distance_m, expected_landing_mm, expected_angle_deg in RK4_REFERENCE_TABLE:
            with self.subTest(distance_m=distance_m):
                landing_mm, angle_deg, _, _ = self._compare_at_distance(distance_m)

                self.assertAlmostEqual(landing_mm, expected_landing_mm, delta=0.01)
                self.assertAlmostEqual(angle_deg, expected_angle_deg, delta=0.001)
                self.assertGreater(landing_mm, 0.0)
                self.assertLess(angle_deg, 0.0)
                self.assertLessEqual(landing_mm, RK4_MAX_LANDING_ERROR_MM)
                self.assertLessEqual(abs(angle_deg), RK4_MAX_PITCH_ERROR_DEG)
                self.assertGreater(landing_mm, previous_landing_mm)
                self.assertGreater(abs(angle_deg), abs(previous_angle_deg))
                previous_landing_mm = landing_mm
                previous_angle_deg = angle_deg

    def test_1d_vs_rk4_flight_time_and_impact_speed_within_bounds(self) -> None:
        max_flight_time_diff_ms = 0.0
        max_impact_speed_diff_mps = 0.0
        for distance_m, _, _ in RK4_REFERENCE_TABLE:
            with self.subTest(distance_m=distance_m):
                _, _, flight_time_diff_ms, impact_speed_diff_mps = (
                    self._compare_at_distance(distance_m)
                )
                self.assertLessEqual(
                    abs(flight_time_diff_ms), RK4_MAX_FLIGHT_TIME_DIFF_MS
                )
                self.assertLessEqual(
                    abs(impact_speed_diff_mps), RK4_MAX_IMPACT_SPEED_DIFF_MPS
                )
                max_flight_time_diff_ms = max(
                    max_flight_time_diff_ms, abs(flight_time_diff_ms)
                )
                max_impact_speed_diff_mps = max(
                    max_impact_speed_diff_mps, abs(impact_speed_diff_mps)
                )
        self.assertLessEqual(
            max_flight_time_diff_ms, RK4_MAX_FLIGHT_TIME_DIFF_MS
        )
        self.assertLessEqual(
            max_impact_speed_diff_mps, RK4_MAX_IMPACT_SPEED_DIFF_MPS
        )


if __name__ == "__main__":
    unittest.main()
