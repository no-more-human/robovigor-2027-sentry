# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：小装甲板四点 PnP 位姿解算与惯性世界坐标系转换 (pose_solver.py)
【代码要求与目的】
  输入图像四角点 [TL, TR, BR, BL] 与云台 IMU 四元数，输出惯性世界系 (FLU) 下的三维位置与法向朝向角。
  已修复旧代码硬编码 FOV、零畸变与直接用水平框测距的问题。
【现有问题与队员思考方向】
  远距离（>4m）时单块小装甲板像素很小，角点轻微噪声会导致共面四点 PnP 产生姿态翻转（双解跳变）
  与深度抖动。请思考如何利用地面机器人装甲板已知物理倾角约束或时序滤波进一步提升法向角稳定性。
================================================================================
"""
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Optional, Sequence, Tuple
import yaml

import cv2
import numpy as np


# 从相机光学系 (RDF: X右, Y下, Z前) 到云台 FLU 系 (X前, Y左, Z上) 的正交旋转矩阵 (det = +1)
R_FLU_FROM_OPT = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)


def quat_to_rotmat(imu_quat_xyzw: Sequence[float]) -> np.ndarray:
    """将单位四元数 [qx, qy, qz, qw] 转为 3x3 旋转矩阵 R_world_from_gimbal。"""
    qx, qy, qz, qw = [float(v) for v in imu_quat_xyzw]
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-9:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm

    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz

    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def wrap_pi(angle: float) -> float:
    """将角度归一化到 (-pi, +pi]。"""
    return math.atan2(math.sin(angle), math.cos(angle))


def slerp_quat(
    q0: Sequence[float], q1: Sequence[float], alpha: float
) -> np.ndarray:
    """四元数球面线性插值 (x, y, z, w)，用于按图像时间戳对齐 200Hz 云台 IMU。"""
    a = np.asarray(q0, dtype=np.float64).reshape(4).copy()
    b = np.asarray(q1, dtype=np.float64).reshape(4).copy()
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    a /= na
    b /= nb
    t = float(np.clip(alpha, 0.0, 1.0))

    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + t * (b - a)
        out /= max(float(np.linalg.norm(out)), 1e-9)
        return out

    theta0 = math.acos(float(np.clip(dot, -1.0, 1.0)))
    sin_theta0 = math.sin(theta0)
    if sin_theta0 < 1e-9:
        return a
    s0 = math.sin((1.0 - t) * theta0) / sin_theta0
    s1 = math.sin(t * theta0) / sin_theta0
    out = s0 * a + s1 * b
    out /= max(float(np.linalg.norm(out)), 1e-9)
    return out


@dataclass
class ArmorPose3D:
    """单块装甲板在相机系与世界系下的完整三维位姿解算结果。"""

    pos_cam_opt_m: np.ndarray      # shape (3,), 相机光学系 [x_right, y_down, z_fwd] (m)
    pos_world_m: np.ndarray        # shape (3,), 惯性世界系 [x, y, z] (m)
    normal_world: np.ndarray       # shape (3,), 装甲板外法线单位向量（指向受击面外侧）
    armor_yaw_world_rad: float     # 装甲板外法线在世界水平面内的航向角 atan2(ny, nx) (rad)
    distance_m: float              # 到相机的三维欧氏距离 (m)
    reproj_error_px: float         # 四点重投影均方根误差 (px)


class ArmorPoseSolver:
    """基于 IPPE 的小装甲板高精度三维位姿与世界系变换解算器。"""

    def __init__(
        self,
        camera_matrix: Sequence[float] = (1666.67, 0.0, 640.0, 0.0, 1666.67, 512.0, 0.0, 0.0, 1.0),
        dist_coeffs: Sequence[float] = (-0.0852, 0.1140, 0.0002, -0.0003, 0.0),
        cam_in_gimbal_flu_m: Sequence[float] = (0.095, 0.0, -0.055),
        small_armor_width_m: float = 0.135,
        small_armor_height_m: float = 0.055,
        expected_armor_pitch_rad: float = 0.261799,  # 15 deg
    ) -> None:
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)
        self.cam_in_gimbal_flu_m = np.asarray(cam_in_gimbal_flu_m, dtype=np.float64).reshape(3)
        self.expected_nz = math.sin(float(expected_armor_pitch_rad))

        hw = 0.5 * float(small_armor_width_m)
        hh = 0.5 * float(small_armor_height_m)
        # 严格共面 Z=0，顺序对应 [TL, TR, BR, BL]
        self.object_points_m = np.array(
            [
                [-hw, -hh, 0.0],
                [+hw, -hh, 0.0],
                [+hw, +hh, 0.0],
                [-hw, +hh, 0.0],
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_camera_yaml(
        cls,
        yaml_path: str | Path,
        cam_in_gimbal_flu_m: Sequence[float] = (0.095, 0.0, -0.055),
        small_armor_width_m: float = 0.135,
        small_armor_height_m: float = 0.055,
    ) -> "ArmorPoseSolver":
        """直接从 rv_camera/config/sentry_camera.yaml 读取内参矩阵 K 与畸变 D。"""
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
        params = raw.get("camera_node", {}).get("ros__parameters", raw)
        k_data = params["camera_matrix"]["data"]
        d_data = params["distortion_coefficients"]["data"]
        return cls(
            camera_matrix=k_data,
            dist_coeffs=d_data,
            cam_in_gimbal_flu_m=cam_in_gimbal_flu_m,
            small_armor_width_m=small_armor_width_m,
            small_armor_height_m=small_armor_height_m,
        )

    def solve(
        self,
        corners_px: np.ndarray,
        imu_quat_xyzw: Sequence[float] = (0.0, 0.0, 0.0, 1.0),
        yaw_prior_rad: Optional[float] = None,
        yaw_prior_period_rad: float = 0.0,
        yaw_prior_weight: float = 0.0,
    ) -> Optional[ArmorPose3D]:
        """
        输入图像四角点 [TL, TR, BR, BL] 及云台 IMU 四元数 [qx, qy, qz, qw]，
        返回世界系三维位置、距离与装甲板外法线航向角。

        yaw_prior_rad / yaw_prior_period_rad / yaw_prior_weight：
            可选的时序先验（EKF 预测的参考板相位）。IPPE 双解在远距离容易翻转，
            用“与预测相位（按 90° 取模）的偏差”作为额外代价可显著减少法向角跳变。
            默认关闭，不影响离线调用。
        """
        img_pts = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
        if not np.all(np.isfinite(img_pts)):
            return None

        r_world_from_gimbal = quat_to_rotmat(imu_quat_xyzw)
        r_world_from_opt = r_world_from_gimbal @ R_FLU_FROM_OPT

        try:
            num_sols, rvecs, tvecs, reproj_errs = cv2.solvePnPGeneric(
                self.object_points_m,
                img_pts,
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE,
            )
        except cv2.error:
            num_sols = 0
            rvecs, tvecs, reproj_errs = [], [], None

        if num_sols == 0:
            ok, rvec, tvec = cv2.solvePnP(
                self.object_points_m, img_pts, self.camera_matrix, self.dist_coeffs
            )
            if not ok:
                return None
            rvecs, tvecs = [rvec], [tvec]
            reproj_errs = np.array([[0.0]], dtype=np.float64)

        best_pose: Optional[ArmorPose3D] = None
        best_cost = float("inf")

        for idx in range(len(rvecs)):
            t_opt = np.asarray(tvecs[idx], dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(t_opt)) or t_opt[2] <= 0.15 or t_opt[2] > 15.0:
                continue

            r_opt_obj, _ = cv2.Rodrigues(rvecs[idx])
            # 装甲板外法线在 obj 系为 [0, 0, -1]（朝向相机）
            n_opt = r_opt_obj @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            if n_opt[2] >= 0.0:
                # 外法线背对相机，不可见解
                continue

            n_world = r_world_from_opt @ n_opt
            n_world /= max(np.linalg.norm(n_world), 1e-9)

            reproj = float(reproj_errs[idx][0]) if reproj_errs is not None else 0.0
            # 综合重投影误差与地面装甲板 +15° 仰倾先验 (nz ≈ +0.259) 选择物理真实解
            pitch_prior_penalty = abs(float(n_world[2]) - self.expected_nz) * 4.0
            armor_yaw = math.atan2(float(n_world[1]), float(n_world[0]))

            yaw_prior_penalty = 0.0
            if yaw_prior_rad is not None and yaw_prior_weight > 0.0:
                diff = armor_yaw - float(yaw_prior_rad)
                if yaw_prior_period_rad > 1e-6:
                    half = 0.5 * float(yaw_prior_period_rad)
                    diff = (diff + half) % float(yaw_prior_period_rad) - half
                else:
                    diff = wrap_pi(diff)
                yaw_prior_penalty = float(yaw_prior_weight) * abs(float(diff))

            cost = reproj + pitch_prior_penalty + yaw_prior_penalty

            if cost < best_cost:
                best_cost = cost
                p_gimbal_flu = R_FLU_FROM_OPT @ t_opt + self.cam_in_gimbal_flu_m
                p_world = r_world_from_gimbal @ p_gimbal_flu
                best_pose = ArmorPose3D(
                    pos_cam_opt_m=t_opt,
                    pos_world_m=p_world,
                    normal_world=n_world,
                    armor_yaw_world_rad=armor_yaw,
                    distance_m=float(np.linalg.norm(t_opt)),
                    reproj_error_px=reproj,
                )

        return best_pose

    def project_world_point_to_pixel(
        self, point_world_m: np.ndarray, imu_quat_xyzw: Sequence[float]
    ) -> Optional[Tuple[float, float]]:
        """将世界系预测点逆投影回像素平面，供 Web Monitor 直观叠加显示超前瞄准红点。"""
        r_world_from_gimbal = quat_to_rotmat(imu_quat_xyzw)
        p_gimbal_flu = r_world_from_gimbal.T @ np.asarray(point_world_m, dtype=np.float64).reshape(3)
        p_opt = R_FLU_FROM_OPT.T @ (p_gimbal_flu - self.cam_in_gimbal_flu_m)
        if p_opt[2] <= 0.05:
            return None
        pts_2d, _ = cv2.projectPoints(
            p_opt.reshape(1, 1, 3),
            np.zeros((3, 1), dtype=np.float64),
            np.zeros((3, 1), dtype=np.float64),
            self.camera_matrix,
            self.dist_coeffs,
        )
        u, v = float(pts_2d[0, 0, 0]), float(pts_2d[0, 0, 1])
        return (u, v)
