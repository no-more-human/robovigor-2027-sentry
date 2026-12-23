# -*- coding: utf-8 -*-
"""单元测试：小装甲板 PnP 与中远距离 15° 固定仰倾 1-DoF 重投影精修 (pose_solver.py)。"""
import math
import time
import unittest

import cv2
import numpy as np

from rv_autoaim.pnp.pose_solver import (
    ArmorPoseSolver,
    R_FLU_FROM_OPT,
    quat_to_rotmat,
    wrap_pi,
)


def _euler_zyx_to_quat_xyzw(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """将 FLU 欧拉角 (yaw Z, pitch Y, roll X) 转为 [qx, qy, qz, qw]。"""
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return np.array([qx, qy, qz, qw], dtype=np.float64)


def _project_synthetic_armor(
    solver: ArmorPoseSolver,
    armor_pos_world_m: np.ndarray,
    armor_yaw_world_rad: float,
    armor_pitch_world_rad: float,
    imu_quat_xyzw: np.ndarray,
) -> np.ndarray:
    """根据真实世界系装甲板中心与法向角，生成带畸变的合成图像四角点 [TL, TR, BR, BL]。"""
    r_world_from_gimbal = quat_to_rotmat(imu_quat_xyzw)
    r_world_from_opt = r_world_from_gimbal @ R_FLU_FROM_OPT
    r_opt_from_world = r_world_from_opt.T

    # 构造 R_world_from_obj (任意指定 armor_pitch_world_rad, roll=0)
    cy, sy = math.cos(armor_yaw_world_rad), math.sin(armor_yaw_world_rad)
    cp, sp = math.cos(armor_pitch_world_rad), math.sin(armor_pitch_world_rad)
    r_world_from_obj = np.array(
        [
            [-sy, sp * cy, -cp * cy],
            [cy, sp * sy, -cp * sy],
            [0.0, -cp, -sp],
        ],
        dtype=np.float64,
    )

    p_gimbal = r_world_from_gimbal.T @ armor_pos_world_m
    t_opt = R_FLU_FROM_OPT.T @ (p_gimbal - solver.cam_in_gimbal_flu_m)
    r_opt_from_obj = r_opt_from_world @ r_world_from_obj
    rvec, _ = cv2.Rodrigues(r_opt_from_obj)

    pts_2d, _ = cv2.projectPoints(
        solver.object_points_m,
        rvec,
        t_opt.reshape(3, 1),
        solver.camera_matrix,
        solver.dist_coeffs,
    )
    return pts_2d.reshape(4, 2)


class TestArmorPoseSolver1DoFRefinement(unittest.TestCase):
    def setUp(self) -> None:
        self.camera_matrix = [
            1296.9322, 0.0, 654.7218,
            0.0, 1298.5305, 528.8965,
            0.0, 0.0, 1.0,
        ]
        self.dist_coeffs = [-0.20302, 0.097617, 0.000197, 0.000394, 0.123319]
        self.armor_pitch = 0.261799  # +15 deg

        self.solver_refined = ArmorPoseSolver(
            camera_matrix=self.camera_matrix,
            dist_coeffs=self.dist_coeffs,
            expected_armor_pitch_rad=self.armor_pitch,
            enable_yaw_1dof_refinement=True,
            yaw_refinement_min_distance_m=3.0,
        )
        self.solver_ippe_only = ArmorPoseSolver(
            camera_matrix=self.camera_matrix,
            dist_coeffs=self.dist_coeffs,
            expected_armor_pitch_rad=self.armor_pitch,
            enable_yaw_1dof_refinement=False,
        )

    def test_noiseless_recovery_with_tilted_gimbal(self) -> None:
        """无噪声场景下（含云台非零 yaw/pitch/roll 姿态），1-DoF 精修应精确还原世界系航向角与位置。"""
        imu_q = _euler_zyx_to_quat_xyzw(yaw=0.35, pitch=-0.08, roll=0.05)
        r_world_from_gimbal = quat_to_rotmat(imu_q)

        for dist in (2.2, 4.5, 6.2):
            # 将装甲板放在云台前方 dist 米处
            armor_pos_world = r_world_from_gimbal @ np.array([dist, 0.15, -0.05], dtype=np.float64)
            view_yaw = math.atan2(-armor_pos_world[1], -armor_pos_world[0])

            for rel_yaw_deg in (-48.0, -20.0, 0.0, 25.0, 52.0):
                true_yaw = wrap_pi(view_yaw + math.radians(rel_yaw_deg))
                corners = _project_synthetic_armor(
                    self.solver_refined,
                    armor_pos_world,
                    true_yaw,
                    self.armor_pitch,
                    imu_q,
                )
                pose = self.solver_refined.solve(corners, imu_quat_xyzw=imu_q)
                self.assertIsNotNone(pose)
                assert pose is not None

                yaw_err_deg = abs(math.degrees(wrap_pi(pose.armor_yaw_world_rad - true_yaw)))
                pos_err_m = float(np.linalg.norm(pose.pos_world_m - armor_pos_world))
                self.assertLess(
                    yaw_err_deg,
                    0.3,
                    msg=f"dist={dist}, rel_yaw={rel_yaw_deg} deg -> err={yaw_err_deg:.3f} deg",
                )
                self.assertLess(pos_err_m, 0.015)
                if dist >= 3.0:
                    self.assertAlmostEqual(
                        float(pose.normal_world[2]),
                        math.sin(self.armor_pitch),
                        places=5,
                    )

    def test_far_distance_noisy_corners_reduce_yaw_error_and_flips(self) -> None:
        """远距离 (5.5m) 加噪场景下，1-DoF 精修应显著降低法向角 RMS 误差与姿态翻转率。"""
        rng = np.random.default_rng(2027)
        imu_q = _euler_zyx_to_quat_xyzw(yaw=-0.22, pitch=0.04, roll=0.02)
        r_world_from_gimbal = quat_to_rotmat(imu_q)
        armor_pos_world = r_world_from_gimbal @ np.array([5.5, -0.2, 0.1], dtype=np.float64)
        view_yaw = math.atan2(-armor_pos_world[1], -armor_pos_world[0])

        errs_ippe = []
        errs_1dof = []
        flips_ippe = 0
        flips_1dof = 0

        for rel_deg in (-40.0, -30.0, 30.0, 40.0):
            true_yaw = wrap_pi(view_yaw + math.radians(rel_deg))
            clean_corners = _project_synthetic_armor(
                self.solver_refined,
                armor_pos_world,
                true_yaw,
                self.armor_pitch,
                imu_q,
            )
            for _ in range(50):
                noisy = clean_corners + rng.normal(0.0, 0.8, size=(4, 2))
                pose_ippe = self.solver_ippe_only.solve(noisy, imu_quat_xyzw=imu_q)
                pose_1dof = self.solver_refined.solve(noisy, imu_quat_xyzw=imu_q)
                self.assertIsNotNone(pose_ippe)
                self.assertIsNotNone(pose_1dof)
                assert pose_ippe is not None and pose_1dof is not None

                err_ippe = abs(math.degrees(wrap_pi(pose_ippe.armor_yaw_world_rad - true_yaw)))
                err_1dof = abs(math.degrees(wrap_pi(pose_1dof.armor_yaw_world_rad - true_yaw)))
                errs_ippe.append(err_ippe)
                errs_1dof.append(err_1dof)
                if err_ippe > 25.0:
                    flips_ippe += 1
                if err_1dof > 25.0:
                    flips_1dof += 1

        rms_ippe = math.sqrt(float(np.mean(np.square(errs_ippe))))
        rms_1dof = math.sqrt(float(np.mean(np.square(errs_1dof))))
        self.assertLess(
            rms_1dof,
            rms_ippe,
            msg=f"Expected 1-DoF RMS ({rms_1dof:.2f} deg) < IPPE RMS ({rms_ippe:.2f} deg)",
        )
        self.assertLessEqual(
            flips_1dof,
            flips_ippe,
            msg=f"Expected 1-DoF flips ({flips_1dof}) <= IPPE flips ({flips_ippe})",
        )

    def test_near_distance_preserves_6dof_ippe_for_tilted_armor(self) -> None:
        """近距离 (<3m) 保持 6-DoF IPPE，不强行钳位到 15° 仰倾，以保留斜坡适应性。"""
        imu_q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        armor_pos_world = np.array([1.8, 0.0, 0.0], dtype=np.float64)
        tilted_pitch = math.radians(28.0)  # 模拟敌车在 13° 斜坡上
        true_yaw = math.pi + math.radians(15.0)

        corners = _project_synthetic_armor(
            self.solver_refined,
            armor_pos_world,
            true_yaw,
            tilted_pitch,
            imu_q,
        )
        pose = self.solver_refined.solve(corners, imu_quat_xyzw=imu_q)
        self.assertIsNotNone(pose)
        assert pose is not None
        # 近距离未触发 1-DoF 钳位，应接近真实 28° 倾角而非 15°
        self.assertGreater(float(pose.normal_world[2]), math.sin(math.radians(23.0)))

    def test_runtime_is_fast_enough_for_realtime_loop(self) -> None:
        """单帧 1-DoF 精修耗时应足够低，满足高帧率实时自瞄需求。"""
        imu_q = _euler_zyx_to_quat_xyzw(yaw=0.1, pitch=-0.05, roll=0.0)
        armor_pos_world = np.array([5.0, 0.3, 0.0], dtype=np.float64)
        corners = _project_synthetic_armor(
            self.solver_refined,
            armor_pos_world,
            math.pi - 0.35,
            self.armor_pitch,
            imu_q,
        )
        t0 = time.perf_counter()
        iters = 100
        for _ in range(iters):
            pose = self.solver_refined.solve(corners, imu_quat_xyzw=imu_q)
            self.assertIsNotNone(pose)
        avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
        self.assertLess(avg_ms, 2.5, msg=f"1-DoF solve avg latency too high: {avg_ms:.3f} ms")


if __name__ == "__main__":
    unittest.main()
