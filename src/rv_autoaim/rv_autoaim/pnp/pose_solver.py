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
        enable_yaw_1dof_refinement: bool = True,
        yaw_refinement_min_distance_m: float = 3.0,
    ) -> None:
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        self.dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)
        self.cam_in_gimbal_flu_m = np.asarray(cam_in_gimbal_flu_m, dtype=np.float64).reshape(3)
        self.expected_armor_pitch_rad = float(expected_armor_pitch_rad)
        self.expected_nz = math.sin(self.expected_armor_pitch_rad)
        self._cos_expected_pitch = math.cos(self.expected_armor_pitch_rad)
        self._sin_expected_pitch = self.expected_nz
        self.enable_yaw_1dof_refinement = bool(enable_yaw_1dof_refinement)
        self.yaw_refinement_min_distance_m = max(0.0, float(yaw_refinement_min_distance_m))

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
        expected_armor_pitch_rad: float = 0.261799,
        enable_yaw_1dof_refinement: bool = True,
        yaw_refinement_min_distance_m: float = 3.0,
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
            expected_armor_pitch_rad=expected_armor_pitch_rad,
            enable_yaw_1dof_refinement=enable_yaw_1dof_refinement,
            yaw_refinement_min_distance_m=yaw_refinement_min_distance_m,
        )

    def _build_armor_rot_world(self, yaw_world_rad: float) -> np.ndarray:
        """
        根据世界系装甲板外法线航向角 yaw 与固定仰倾角 (+15°)、零横滚 (0°)，
        构造 R_world_from_obj (3x3, det=+1)。
        列向量依次对应 obj 系的 +X(TL->TR 水平向右), +Y(TL->BL 向下), +Z(-n_world 朝板内)。
        """
        cy = math.cos(yaw_world_rad)
        sy = math.sin(yaw_world_rad)
        cp = self._cos_expected_pitch
        sp = self._sin_expected_pitch
        return np.array(
            [
                [-sy, sp * cy, -cp * cy],
                [cy, sp * sy, -cp * sy],
                [0.0, -cp, -sp],
            ],
            dtype=np.float64,
        )

    def _compute_yaw_prior_penalty(
        self,
        armor_yaw_rad: float,
        yaw_prior_rad: Optional[float],
        yaw_prior_period_rad: float,
        yaw_prior_weight: float,
    ) -> float:
        if yaw_prior_rad is None or yaw_prior_weight <= 0.0:
            return 0.0
        diff = armor_yaw_rad - float(yaw_prior_rad)
        if yaw_prior_period_rad > 1e-6:
            half = 0.5 * float(yaw_prior_period_rad)
            diff = (diff + half) % float(yaw_prior_period_rad) - half
        else:
            diff = wrap_pi(diff)
        return float(yaw_prior_weight) * abs(float(diff))

    def _refine_yaw_1dof(
        self,
        img_pts: np.ndarray,
        t_opt: np.ndarray,
        r_world_from_opt: np.ndarray,
        init_pose: ArmorPose3D,
        yaw_prior_rad: Optional[float],
        yaw_prior_period_rad: float,
        yaw_prior_weight: float,
    ) -> ArmorPose3D:
        """
        中远距离 1-DoF 重投影精修（借鉴 sp_vision_25 optimize_yaw）：
        保持 IPPE 平移初值 t_opt 不变，施加地面装甲板固定仰倾 (+15°) 与零横滚约束，
        在可见航向区间内用粗网格多谷定位 + 黄金分割搜索最小化四角点重投影误差，
        有效抑制共面四点 PnP 远距离姿态翻转与法向角抖动。
        """
        r_opt_from_world = r_world_from_opt.T
        v_cam_to_armor_world = r_world_from_opt @ t_opt
        horiz_norm = math.hypot(float(v_cam_to_armor_world[0]), float(v_cam_to_armor_world[1]))
        if horiz_norm > 1e-4:
            # 从装甲板指向相机的水平方向即“正对相机”的参考航向角
            view_yaw = math.atan2(-float(v_cam_to_armor_world[1]), -float(v_cam_to_armor_world[0]))
        else:
            view_yaw = init_pose.armor_yaw_world_rad

        # 一次性去畸变至归一化相机平面，避免在迭代循环内反复调用 cv2.projectPoints
        img_pts_norm = cv2.undistortPoints(
            img_pts.reshape(4, 1, 2), self.camera_matrix, self.dist_coeffs
        ).reshape(4, 2)
        focal_xy = np.array(
            [float(self.camera_matrix[0, 0]), float(self.camera_matrix[1, 1])],
            dtype=np.float64,
        )

        def reproj_rms_norm_px(yaw_rad: float) -> float:
            r_opt_obj = r_opt_from_world @ self._build_armor_rot_world(yaw_rad)
            # 外法线在相机光学系的 Z 分量需 < 0（朝向相机）
            if -float(r_opt_obj[2, 2]) >= -1e-4:
                return float("inf")
            pts_opt = self.object_points_m @ r_opt_obj.T + t_opt
            if np.any(pts_opt[:, 2] <= 0.05):
                return float("inf")
            proj_norm = pts_opt[:, :2] / pts_opt[:, 2:3]
            diff_px = (proj_norm - img_pts_norm) * focal_xy
            return math.sqrt(float(np.mean(np.sum(diff_px * diff_px, axis=1))))

        # 1. 粗网格扫描可见区间 [-71.6°, +71.6°]，防止双谷（共面镜像解）被单一区间搜索漏掉
        half_span = 1.25  # ~71.6 deg
        num_grid = 29
        grid_yaws = np.linspace(view_yaw - half_span, view_yaw + half_span, num_grid)
        grid_step = float(grid_yaws[1] - grid_yaws[0])
        grid_errs = np.array([reproj_rms_norm_px(float(y)) for y in grid_yaws], dtype=np.float64)

        if not np.any(np.isfinite(grid_errs)):
            return init_pose

        # 收集所有局部极小值（及全局最小）作为黄金分割候选区间
        candidate_indices = []
        for i in range(num_grid):
            if not math.isfinite(float(grid_errs[i])):
                continue
            left_ok = (i == 0) or (grid_errs[i] <= grid_errs[i - 1])
            right_ok = (i == num_grid - 1) or (grid_errs[i] <= grid_errs[i + 1])
            if left_ok and right_ok:
                candidate_indices.append(i)
        if not candidate_indices:
            candidate_indices.append(int(np.argmin(grid_errs)))

        # 2. 对每个局部极小值所在的窄区间做黄金分割搜索，求无偏几何最优 yaw
        inv_phi = 0.6180339887498949
        inv_phi2 = 1.0 - inv_phi
        best_yaw: Optional[float] = None
        best_cost = float("inf")

        for idx in candidate_indices:
            a = float(grid_yaws[idx]) - grid_step
            b = float(grid_yaws[idx]) + grid_step
            c = a + inv_phi2 * (b - a)
            d = a + inv_phi * (b - a)
            fc = reproj_rms_norm_px(c)
            fd = reproj_rms_norm_px(d)

            for _ in range(14):
                if fc < fd:
                    b = d
                    d = c
                    fd = fc
                    c = a + inv_phi2 * (b - a)
                    fc = reproj_rms_norm_px(c)
                else:
                    a = c
                    c = d
                    fc = fd
                    d = a + inv_phi * (b - a)
                    fd = reproj_rms_norm_px(d)

            yaw_star = 0.5 * (a + b)
            err_star = reproj_rms_norm_px(yaw_star)
            if not math.isfinite(err_star):
                continue

            # 用重投影误差 + 可选时序相位先验在多个候选谷之间消歧
            yaw_wrapped = wrap_pi(yaw_star)
            cost = err_star + self._compute_yaw_prior_penalty(
                yaw_wrapped, yaw_prior_rad, yaw_prior_period_rad, yaw_prior_weight
            )
            if cost < best_cost:
                best_cost = cost
                best_yaw = yaw_wrapped

        if best_yaw is None:
            return init_pose

        # 3. 用完整畸变模型复算精确重投影 RMS，并做异常斜坡/离群保护
        r_world_obj = self._build_armor_rot_world(best_yaw)
        r_opt_obj = r_opt_from_world @ r_world_obj
        rvec_refined, _ = cv2.Rodrigues(r_opt_obj)
        proj_2d, _ = cv2.projectPoints(
            self.object_points_m,
            rvec_refined,
            t_opt.reshape(3, 1),
            self.camera_matrix,
            self.dist_coeffs,
        )
        diff_px = proj_2d.reshape(4, 2) - img_pts
        reproj_exact_px = math.sqrt(float(np.mean(np.sum(diff_px * diff_px, axis=1))))

        # 若敌车处于极陡斜坡或角点严重畸变导致 1-DoF 模型误差异常偏大，则回退 6-DoF IPPE
        max_acceptable_reproj = max(3.5, init_pose.reproj_error_px * 2.5 + 2.0)
        if not math.isfinite(reproj_exact_px) or reproj_exact_px > max_acceptable_reproj:
            return init_pose

        n_world = -r_world_obj[:, 2]
        n_world /= max(float(np.linalg.norm(n_world)), 1e-9)
        return ArmorPose3D(
            pos_cam_opt_m=init_pose.pos_cam_opt_m,
            pos_world_m=init_pose.pos_world_m,
            normal_world=n_world,
            armor_yaw_world_rad=best_yaw,
            distance_m=init_pose.distance_m,
            reproj_error_px=reproj_exact_px,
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

            yaw_prior_penalty = self._compute_yaw_prior_penalty(
                armor_yaw, yaw_prior_rad, yaw_prior_period_rad, yaw_prior_weight
            )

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

        if (
            best_pose is not None
            and self.enable_yaw_1dof_refinement
            and best_pose.distance_m >= self.yaw_refinement_min_distance_m
        ):
            best_pose = self._refine_yaw_1dof(
                img_pts=img_pts,
                t_opt=best_pose.pos_cam_opt_m,
                r_world_from_opt=r_world_from_opt,
                init_pose=best_pose,
                yaw_prior_rad=yaw_prior_rad,
                yaw_prior_period_rad=yaw_prior_period_rad,
                yaw_prior_weight=yaw_prior_weight,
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
