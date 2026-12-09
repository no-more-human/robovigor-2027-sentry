# -*- coding: utf-8 -*-
"""
纯 NumPy 滤波器单元测试（不依赖 ROS / OpenCV / pytest）。

运行：
    python -m unittest discover -s src/rv_autoaim/test -v
或：
    PYTHONPATH=src/rv_autoaim python -m unittest src.rv_autoaim.test.test_trackers -v

覆盖场景：
  - 静止目标初始化/收敛
  - 匀速平移
  - 匀速小陀螺（连续相位换板）
  - 平移 + 自转
  - 正弦变速小陀螺（自适应 Q）
  - 单帧野值拒收（不丢速度）
  - 换目标 ID 保护
  - 短暂遮挡滑行
  - CV 保底跟踪与门限
  - 各向异性 R 的径向/切向量级
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

# 允许直接从仓库根目录运行
_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from rv_autoaim.ballistics.projectile_solver import ProjectileSolver  # noqa: E402
from rv_autoaim.solver.aim_and_fire_solver import TraditionalAimSolver  # noqa: E402
from rv_autoaim.trackers.kalman_cv import KalmanCV3D  # noqa: E402
from rv_autoaim.trackers.robot_ekf import RobotSpinEKF  # noqa: E402


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _visible_plate(
    center_xy: np.ndarray,
    theta: float,
    r0: float,
    r1: float,
    armor_num: int = 4,
    camera_xy: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """选择最正对相机的装甲板，返回 (世界位置, 法向角, 半径)。"""
    cam = np.zeros(2) if camera_xy is None else np.asarray(camera_xy, dtype=float)
    facing = math.atan2(float(cam[1] - center_xy[1]), float(cam[0] - center_xy[0]))
    step = 2.0 * math.pi / armor_num

    best_k = 0
    best_err = float("inf")
    for k in range(armor_num):
        err = abs(_wrap(theta + k * step - facing))
        if err < best_err:
            best_err = err
            best_k = k

    r = r0 if (best_k % 2 == 0) else r1
    ang = theta + best_k * step
    pos = np.array(
        [
            center_xy[0] + r * math.cos(ang),
            center_xy[1] + r * math.sin(ang),
            -0.10,
        ],
        dtype=float,
    )
    return pos, _wrap(ang), r


def _noisy(
    pos: np.ndarray,
    yaw: float,
    rng: np.random.Generator,
    sigma_xy: float = 0.006,
    sigma_z: float = 0.008,
    sigma_yaw: float = 0.008,
) -> tuple[np.ndarray, float]:
    out = np.asarray(pos, dtype=float).copy()
    out[0] += rng.normal(0.0, sigma_xy)
    out[1] += rng.normal(0.0, sigma_xy)
    out[2] += rng.normal(0.0, sigma_z)
    return out, _wrap(yaw + rng.normal(0.0, sigma_yaw))


def _make_ekf(**kwargs) -> RobotSpinEKF:
    params = dict(
        default_radius_m=0.25,
        q_pos=0.05,
        q_vel=8.0,
        q_yaw=0.08,
        q_vyaw=60.0,
        r_pixel_sigma_px=1.0,
        focal_length_px=1666.67,
        armor_width_m=0.135,
    )
    params.update(kwargs)
    return RobotSpinEKF(**params)


class TestRobotSpinEKF(unittest.TestCase):
    def test_static_target_converges(self) -> None:
        rng = np.random.default_rng(7)
        ekf = _make_ekf()
        truth = np.array([5.0, 0.3])
        theta = math.pi
        for _ in range(250):
            pos, yaw, _ = _visible_plate(truth, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3, distance_m=5.0)
        self.assertTrue(ekf.initialized)
        self.assertLess(float(np.linalg.norm(ekf.center_position[:2] - truth)), 0.03)
        self.assertLess(float(np.linalg.norm(ekf.center_velocity)), 0.08)
        self.assertLess(abs(ekf.mean_radius_m - 0.25), 0.02)
        self.assertEqual(ekf.rejected_measurements, 0)

    def test_constant_velocity(self) -> None:
        rng = np.random.default_rng(11)
        ekf = _make_ekf()
        center0 = np.array([4.5, -1.2])
        vel = np.array([1.2, 0.45])
        theta = math.pi
        t = 0.0
        for _ in range(300):
            center = center0 + vel * t
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3, distance_m=float(np.linalg.norm(center)))
            t += 0.01
        self.assertLess(float(np.linalg.norm(ekf.center_velocity[:2] - vel)), 0.18)
        self.assertLess(float(np.linalg.norm(ekf.center_position[:2] - (center0 + vel * t))), 0.08)

    def test_constant_spin_tracks_omega(self) -> None:
        rng = np.random.default_rng(23)
        ekf = _make_ekf()
        center = np.array([4.0, 0.8])
        omega = 6.0
        theta = math.pi
        t = 0.0
        for _ in range(400):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=7, distance_m=4.0)
            theta += omega * 0.01
            t += 0.01
        self.assertLess(abs(ekf.v_yaw_rad_s - omega), 0.30)
        self.assertLess(float(np.linalg.norm(ekf.center_position[:2] - center)), 0.05)
        self.assertLess(abs(ekf.mean_radius_m - 0.25), 0.03)

    def test_spin_plus_translation(self) -> None:
        rng = np.random.default_rng(31)
        ekf = _make_ekf()
        center = np.array([5.5, -1.0])
        vel = np.array([-0.8, 0.6])
        omega = 5.0
        theta = math.pi
        t = 0.0
        for _ in range(500):
            cur = center + vel * t
            pos, yaw, _ = _visible_plate(cur, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3, distance_m=float(np.linalg.norm(cur)))
            theta += omega * 0.01
            t += 0.01
        self.assertLess(abs(ekf.v_yaw_rad_s - omega), 0.6)
        self.assertLess(float(np.linalg.norm(ekf.center_velocity[:2] - vel)), 0.35)

    def test_plate_switch_does_not_jump_center(self) -> None:
        rng = np.random.default_rng(41)
        ekf = _make_ekf()
        center = np.array([4.0, 0.0])
        omega = 8.0
        theta = math.pi
        positions = []
        for _ in range(400):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3, distance_m=4.0)
            positions.append(ekf.center_position[:2].copy())
            theta += omega * 0.01
        # 跳过前 50 帧收敛期，换板瞬间中心不应出现 > 6 cm 的跳变
        diffs = [np.linalg.norm(positions[i] - positions[i - 1]) for i in range(51, len(positions))]
        self.assertLess(max(diffs), 0.06)

    def test_sinusoidal_spin_with_adaptive_q(self) -> None:
        rng = np.random.default_rng(53)
        ekf = _make_ekf(adaptive_q=True, q_scale_max=6.0)
        center = np.array([4.5, 0.2])
        theta = math.pi
        omega_errors = []
        t = 0.0
        for i in range(600):
            omega = 7.0 * math.sin(2.0 * math.pi * 0.8 * t)
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3, distance_m=4.5)
            if i > 200:
                omega_errors.append(ekf.v_yaw_rad_s - omega)
            theta += omega * 0.01
            t += 0.01
        rmse = float(np.sqrt(np.mean(np.square(omega_errors))))
        self.assertLess(rmse, 1.6)

    def test_outlier_rejected_without_losing_velocity(self) -> None:
        rng = np.random.default_rng(61)
        ekf = _make_ekf()
        center = np.array([4.0, 0.0])
        vel = np.array([1.0, 0.0])
        theta = math.pi
        t = 0.0
        for _ in range(200):
            cur = center + vel * t
            pos, yaw, _ = _visible_plate(cur, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3, distance_m=4.0)
            t += 0.01
        v_before = ekf.center_velocity.copy()

        pos, yaw, _ = _visible_plate(center + vel * t, theta, 0.25, 0.25)
        z, zyaw = _noisy(pos, yaw, rng)
        z_bad = z + np.array([1.5, -1.2, 0.4])  # 远超门限
        ekf.update(z_bad, _wrap(zyaw + 0.9), 0.01, target_id=3, distance_m=4.0)

        self.assertGreater(ekf.rejected_measurements, 0)
        self.assertLess(float(np.linalg.norm(ekf.center_velocity - v_before)), 0.25)
        self.assertTrue(np.all(np.isfinite(ekf.x)))

    def test_target_id_switch_reinitializes(self) -> None:
        rng = np.random.default_rng(71)
        ekf = _make_ekf()
        a = np.array([5.0, 0.0])
        b = np.array([3.0, 3.0])
        theta = math.pi
        for _ in range(60):
            pos, yaw, _ = _visible_plate(a, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3)
        self.assertEqual(ekf.target_id, 3)

        for _ in range(4):
            pos, yaw, _ = _visible_plate(b, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=7)

        self.assertEqual(ekf.target_id, 7)
        self.assertEqual(ekf.target_switches, 1)
        self.assertLess(float(np.linalg.norm(ekf.center_position[:2] - b)), 0.10)

    def test_target_id_confirmation_requires_same_candidate(self) -> None:
        rng = np.random.default_rng(73)
        ekf = _make_ekf()
        center = np.array([5.0, 0.0])
        theta = math.pi
        for _ in range(60):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3)

        for candidate_id in (7, 1, 7):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=candidate_id)
        self.assertEqual(ekf.target_id, 3)
        self.assertEqual(ekf.target_switches, 0)

        pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
        z, zyaw = _noisy(pos, yaw, rng)
        ekf.update(z, zyaw, 0.01, target_id=7)
        self.assertEqual(ekf.target_id, 7)
        self.assertEqual(ekf.target_switches, 1)

    def test_target_id_confirmation_resets_on_missing(self) -> None:
        rng = np.random.default_rng(74)
        ekf = _make_ekf()
        center = np.array([5.0, 0.0])
        theta = math.pi
        for _ in range(40):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3)

        pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
        z, zyaw = _noisy(pos, yaw, rng)
        ekf.update(z, zyaw, 0.01, target_id=7)
        ekf.update(None, None, 0.01, target_id=7)
        ekf.update(z, zyaw, 0.01, target_id=7)
        self.assertEqual(ekf.target_id, 3)

        ekf.update(z, zyaw, 0.01, target_id=7)
        self.assertEqual(ekf.target_id, 7)
        self.assertEqual(ekf.target_switches, 1)

    def test_target_id_alternating_does_not_switch(self) -> None:
        rng = np.random.default_rng(75)
        ekf = _make_ekf()
        center = np.array([5.0, 0.0])
        theta = math.pi
        for _ in range(40):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3)

        for candidate_id in (7, 1, 7, 1):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=candidate_id)
        self.assertEqual(ekf.target_id, 3)
        self.assertEqual(ekf.target_switches, 0)

    def test_target_id_pending_timeout_resets(self) -> None:
        rng = np.random.default_rng(76)
        ekf = _make_ekf()
        center = np.array([5.0, 0.0])
        theta = math.pi
        for _ in range(40):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3)

        reset_seen = False
        for i in range(60):
            candidate_id = 7 if i % 2 == 0 else 1
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ok = ekf.update(z, zyaw, 0.01, target_id=candidate_id)
            if not ok:
                reset_seen = True
                self.assertFalse(ekf.initialized)
                self.assertEqual(ekf.target_id, 0)
                self.assertEqual(ekf.lost_sec, 0.0)
                break

        self.assertTrue(reset_seen)
        self.assertEqual(ekf.target_switches, 0)

    def test_omega_init_uses_elapsed_time_across_short_gap(self) -> None:
        ekf = _make_ekf()
        center = np.array([4.0, 0.0])
        theta = math.pi
        pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
        ekf.update(pos, yaw, 0.01, target_id=3, distance_m=4.0)

        ekf.update(None, None, 0.01, target_id=3)
        ekf.update(None, None, 0.01, target_id=3)
        theta += 0.04
        pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
        ekf.update(pos, yaw, 0.02, target_id=3, distance_m=4.0)

        # 累计时间 0.02 + 0.02 = 0.04 s；若误用当前 dt=0.02 会得到 2 rad/s
        self.assertLess(abs(ekf.v_yaw_rad_s - 1.0), 0.6)
        self.assertTrue(ekf._omega_initialized)

    def test_omega_init_disabled_after_long_gap(self) -> None:
        ekf = _make_ekf()
        center = np.array([4.0, 0.0])
        theta = math.pi
        pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
        ekf.update(pos, yaw, 0.01, target_id=3, distance_m=4.0)

        for _ in range(8):
            ekf.update(None, None, 0.01, target_id=3)
        theta += 0.05
        pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
        ekf.update(pos, yaw, 0.02, target_id=3, distance_m=4.0)

        # 0.10 s 超过半个换板相位跨度，禁止差分初始化，不能出现异常大角速度
        self.assertLess(abs(ekf.v_yaw_rad_s), 2.0)
        self.assertTrue(ekf._omega_initialized)

    def test_omega_init_not_committed_on_gate_rejection(self) -> None:
        ekf = _make_ekf()
        center = np.array([4.0, 0.0])
        theta = math.pi
        pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
        ekf.update(pos, yaw, 0.01, target_id=3, distance_m=4.0)

        theta += 0.02
        pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
        z_bad = pos + np.array([1.5, -1.2, 0.4])
        ekf.update(z_bad, yaw, 0.02, target_id=3, distance_m=4.0)
        self.assertEqual(ekf.rejected_measurements, 1)
        self.assertFalse(ekf._omega_initialized)
        self.assertLess(abs(ekf.x[7]), 1e-9)
        self.assertGreater(ekf.P[7, 7], 4.0)

        theta += 0.02
        pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
        ekf.update(pos, yaw, 0.02, target_id=3, distance_m=4.0)
        self.assertTrue(ekf._omega_initialized)
        self.assertLess(abs(ekf.v_yaw_rad_s - 1.0), 0.6)

    def test_occlusion_coasts_then_recovers(self) -> None:
        rng = np.random.default_rng(83)
        ekf = _make_ekf()
        center = np.array([4.2, 0.5])
        theta = math.pi
        for _ in range(100):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3)

        for _ in range(20):  # 0.20 s 遮挡 < max_lost_sec
            ekf.update(None, None, 0.01, target_id=3)
        self.assertTrue(ekf.initialized)
        self.assertGreater(ekf.lost_sec, 0.15)
        self.assertTrue(np.all(np.isfinite(ekf.center_position)))

        for _ in range(60):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3)
        self.assertLess(ekf.lost_sec, 1e-9)
        self.assertLess(float(np.linalg.norm(ekf.center_position[:2] - center)), 0.05)

    def test_nonfinite_measurement_counts_as_miss(self) -> None:
        rng = np.random.default_rng(89)
        ekf = _make_ekf()
        center = np.array([4.0, 0.0])
        for _ in range(30):
            pos, yaw, _ = _visible_plate(center, math.pi, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3)
        lost_before = ekf.lost_sec
        ekf.update(np.array([np.nan, 0.0, 0.0]), float("nan"), 0.01, target_id=3)
        self.assertGreater(ekf.lost_sec, lost_before)
        self.assertEqual(ekf.invalid_measurements, 1)

    def test_yaw_residual_uses_selected_plate_at_boundary(self) -> None:
        ekf = _make_ekf()
        center = np.array([5.0, 0.0])
        pos = np.array([center[0] + 0.25, center[1], -0.10])
        ekf.init_from_armor(pos, 0.0, target_id=3)
        ekf.update(pos, math.pi / 4.0, 0.01, target_id=3, distance_m=5.0)
        # round(0.5) -> 板 0，残差应为 +pi/4，而不是边界另一侧的 -pi/4
        self.assertAlmostEqual(ekf.last_yaw_residual, math.pi / 4.0, places=6)

    def test_radius_anisotropy(self) -> None:
        ekf = _make_ekf()
        R = ekf._measurement_noise(np.array([6.0, 0.0, -0.1]), 6.0, 1.0)
        # 视线沿 x：径向 Rxx 应显著大于切向 Ryy
        self.assertGreater(R[0, 0], 4.0 * R[1, 1])
        self.assertGreater(math.sqrt(R[0, 0]), 0.05)
        self.assertLess(math.sqrt(R[1, 1]), 0.02)

    def test_uncertainty_api(self) -> None:
        rng = np.random.default_rng(97)
        ekf = _make_ekf()
        center = np.array([4.0, 0.0])
        for _ in range(80):
            pos, yaw, _ = _visible_plate(center, math.pi, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3)
        self.assertGreater(ekf.center_sigma_at(0.05), 0.0)
        self.assertGreater(ekf.yaw_sigma_at(0.05), 0.0)
        cov = ekf.predict_center_covariance(0.05)
        self.assertEqual(cov.shape, (3, 3))
        self.assertGreater(np.linalg.eigvalsh(cov)[0], -1e-9)


class TestAimAndFireSolver(unittest.TestCase):
    def _converged_ekf(self, spin: float = 0.0) -> RobotSpinEKF:
        rng = np.random.default_rng(301)
        ekf = _make_ekf()
        center = np.array([5.0, 0.0])
        theta = math.pi
        for _ in range(250):
            pos, yaw, _ = _visible_plate(center, theta, 0.25, 0.25)
            z, zyaw = _noisy(pos, yaw, rng)
            ekf.update(z, zyaw, 0.01, target_id=3, distance_m=5.0)
            theta += spin * 0.01
        return ekf

    def _solver(self) -> TraditionalAimSolver:
        proj = ProjectileSolver(
            bullet_speed_default_mps=23.5,
            muzzle_in_gimbal_flu_m=(0.18, 0.0, 0.0),
        )
        return TraditionalAimSolver(
            projectile_solver=proj,
            pipeline_latency_sec=0.010,
            min_fire_interval_sec=0.0,
            fire_window_frames=1,
            max_aim_sigma_m=0.20,
        )

    def test_static_fire_permit_and_state_age(self) -> None:
        ekf = self._converged_ekf()
        solver = self._solver()
        out = solver.solve_ekf(ekf, 0.0, 0.0, 1.0, state_age_sec=0.01)
        self.assertTrue(out.tracking)
        self.assertEqual(out.mode, 1)
        self.assertAlmostEqual(out.state_age_sec, 0.01, places=6)
        self.assertIsNotNone(out.aim_point_world_m)
        self.assertEqual(out.aim_point_world_m.shape, (3,))
        self.assertGreater(out.yaw_sigma_rad, 0.0)

        out2 = solver.solve_ekf(
            ekf,
            out.yaw_target_rad,
            out.pitch_target_rad,
            1.01,
            state_age_sec=0.01,
            measurement_updated=True,
        )
        self.assertEqual(out2.fire, 1)

    def test_large_state_age_clamped_by_solver(self) -> None:
        ekf = self._converged_ekf()
        solver = self._solver()
        out = solver.solve_ekf(ekf, 0.0, 0.0, 1.0, state_age_sec=5.0)
        self.assertAlmostEqual(out.state_age_sec, solver.max_state_age_sec, places=6)

    def test_fire_gate_uses_muzzle_exit_horizon(self) -> None:
        ekf = self._converged_ekf()
        solver = self._solver()
        base = solver.solve_ekf(ekf, 0.0, 0.0, 1.0, state_age_sec=0.0)

        # 出膛时刻对齐、但命中时刻会因 1 rad/s 转动偏离约 0.2 rad：
        # 正确实现应允许开火；若误用 pipeline_latency + t_fly 预测则会拒绝。
        current_yaw = base.yaw_target_rad - 1.0 * solver.pipeline_latency_sec
        out = solver.solve_ekf(
            ekf,
            current_yaw,
            base.pitch_target_rad,
            1.01,
            state_age_sec=0.0,
            current_yaw_vel_rad_s=1.0,
            measurement_updated=True,
        )
        self.assertEqual(out.fire, 1)

    def test_reset_fire_readiness_keeps_engagement_state(self) -> None:
        solver = self._solver()
        solver._fire_ready_frames = 2
        solver._spin_mode = True
        solver._prev_plate_index = 2
        solver.reset_fire_readiness()
        self.assertEqual(solver._fire_ready_frames, 0)
        self.assertTrue(solver._spin_mode)
        self.assertEqual(solver._prev_plate_index, 2)

    def test_missing_measurement_blocks_fire(self) -> None:
        ekf = self._converged_ekf()
        solver = self._solver()
        base = solver.solve_ekf(ekf, 0.0, 0.0, 1.0, state_age_sec=0.0)
        out = solver.solve_ekf(
            ekf,
            base.yaw_target_rad,
            base.pitch_target_rad,
            1.01,
            state_age_sec=0.0,
            measurement_updated=False,
        )
        self.assertEqual(out.fire, 0)
        self.assertEqual(solver._fire_ready_frames, 0)

    def test_spin_mode_outputs_finite(self) -> None:
        ekf = self._converged_ekf(spin=6.0)
        solver = self._solver()
        out = solver.solve_ekf(ekf, 0.0, 0.0, 2.0, state_age_sec=0.02)
        self.assertTrue(out.tracking)
        self.assertGreaterEqual(out.selected_plate_idx, 0)
        self.assertLess(out.selected_plate_idx, 4)
        self.assertTrue(np.isfinite(out.yaw_target_rad))
        self.assertTrue(np.isfinite(out.pitch_target_rad))

    def test_cv_branch(self) -> None:
        rng = np.random.default_rng(303)
        kf = KalmanCV3D(focal_length_px=1666.67)
        pos = np.array([4.5, 0.3, -0.1])
        for _ in range(150):
            kf.update(pos + rng.normal(0.0, 0.005, size=3), 0.01, distance_m=4.5)
        solver = self._solver()
        out = solver.solve_cv(kf, 0.0, 0.0, 1.0, state_age_sec=0.01)
        self.assertTrue(out.tracking)
        self.assertAlmostEqual(out.state_age_sec, 0.01, places=6)
        self.assertIsNotNone(out.aim_point_world_m)


class TestKalmanCV3D(unittest.TestCase):
    def test_constant_velocity(self) -> None:
        rng = np.random.default_rng(101)
        kf = KalmanCV3D(focal_length_px=1666.67)
        center0 = np.array([5.0, 0.0, -0.1])
        vel = np.array([1.0, 0.5, 0.0])
        t = 0.0
        for _ in range(300):
            z_true = center0 + vel * t
            z = z_true + rng.normal(0.0, 0.006, size=3)
            kf.update(z, 0.01, distance_m=float(np.linalg.norm(z_true)))
            t += 0.01
        self.assertLess(float(np.linalg.norm(kf.velocity - vel)), 0.20)
        self.assertLess(float(np.linalg.norm(kf.position - (center0 + vel * t))), 0.08)

    def test_outlier_gate_does_not_zero_velocity(self) -> None:
        rng = np.random.default_rng(103)
        kf = KalmanCV3D(focal_length_px=1666.67)
        center0 = np.array([5.0, 0.0, -0.1])
        vel = np.array([1.0, 0.0, 0.0])
        t = 0.0
        for _ in range(200):
            z_true = center0 + vel * t
            z = z_true + rng.normal(0.0, 0.005, size=3)
            kf.update(z, 0.01, distance_m=float(np.linalg.norm(z_true)))
            t += 0.01
        v_before = kf.velocity.copy()
        kf.update(np.array([9.0, 8.0, 8.0]), 0.01, distance_m=12.0)
        self.assertGreater(kf.rejected_measurements, 0)
        self.assertLess(float(np.linalg.norm(kf.velocity - v_before)), 0.25)
        self.assertTrue(np.all(np.isfinite(kf.x)))

    def test_nan_is_miss(self) -> None:
        kf = KalmanCV3D()
        kf.update(np.array([5.0, 0.0, -0.1]), 0.01)
        lost_before = kf.lost_sec
        kf.update(np.array([np.nan, 0.0, 0.0]), 0.01)
        self.assertGreater(kf.lost_sec, lost_before)
        self.assertEqual(kf.invalid_measurements, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
