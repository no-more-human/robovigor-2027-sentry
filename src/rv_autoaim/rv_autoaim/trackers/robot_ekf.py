# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：整车旋转中心建模的 3D EKF 反小陀螺状态估计器 (robot_ekf.py)
运行平台：Nano-A (自瞄板) / PC 离线仿真端（纯 NumPy，零外部滤波库依赖）

【状态向量 (10 维)】
    x = [xc, vx, yc, vy, zc, vz, theta, omega, r0, r1]^T
    - (xc, yc, zc) : 敌车旋转中心（世界/云台重力对齐系，单位 m）
    - (vx, vy, vz) : 旋转中心平移速度（m/s）
    - theta        : 参考装甲板 0 的外法线航向角（rad，连续相位，不按 90° 硬跳）
    - omega        : 整车自转角速度（rad/s）
    - r0 / r1      : 偶数板 / 奇数板到旋转中心的半径（m，兼容长短轴底盘）

【观测向量 (4 维)】
    z = [x_armor, y_armor, z_armor, yaw_armor]
    由 IPPE PnP + 云台 IMU 四元数转到世界系后给出。

【本次优化要点】
  1. 换板不再把 theta 硬跳 ±90°：把 yaw 新息折叠到 ±(step/2)，滤波器保持连续相位，
     避免换板瞬间旋转中心被拉偏、协方差语义被破坏；
  2. 增加 4 自由度马氏距离门限，单帧 PnP 跳变只拒收并轻微膨胀 P，不再整机重置；
  3. 半径拆成 r0/r1 两个状态，换板只切换观测矩阵列，不再用状态外的 another_r 硬交换；
  4. 删除物理上不存在的“奇偶板高度差 dz_pair”，统一由 zc 描述；
  5. R 根据目标距离、像素噪声、重投影误差在线构造，并按径向/切向各向异性分配；
  6. 目标 ID 连续变化确认后才重建，防止分类抖动/换目标污染滤波器；
  7. 新息驱动自适应 Q（NIS 缩放），兼顾匀速小陀螺与变速/急停工况；
  8. 角度归一化、协方差对称化、solve 代替 inv、Cholesky 失败回退；
  9. 对外暴露 yaw/位置不确定度，供火控做“没有把握就不开火”的门控；
 10. 内置 NIS、门限、拒收次数、板号等诊断量，便于 Web Monitor / 日志定位问题。

【仍然存在、需要实车数据继续打磨的点】
  - “世界系”原点目前仍在云台/IMU（缺少底盘里程计平移补偿），见 docs/kalman_optimization.md；
  - 匀角速 + 自适应 Q 仍是近似，后续可升级为 CT/CA IMM 或增加角加速度状态；
  - 半径 r0/r1 的可观测性依赖目标转过至少半圈，超短交火窗口内应更多依赖先验。
================================================================================
"""
from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import numpy as np


def wrap_rad(angle: float) -> float:
    """将任意弧度角归一化至 (-pi, +pi]。"""
    return math.atan2(math.sin(angle), math.cos(angle))


def wrap_period(angle: float, period: float) -> float:
    """将角度折叠到 [-period/2, +period/2)，用于多块对称装甲板的相位新息。"""
    if period <= 1e-9:
        return wrap_rad(angle)
    half = 0.5 * float(period)
    return (float(angle) + half) % float(period) - half


@dataclass
class PredictedArmor:
    """未来 (t + t_fly) 时刻单块候选装甲板的世界系位置与法向角。"""

    plate_index: int
    pos_world_m: np.ndarray     # shape (3,)
    yaw_world_rad: float        # 外法线世界航向角 (-pi, pi]
    radius_m: float


class RobotSpinEKF:
    """10 维整车旋转中心 3D EKF 反小陀螺状态估计器（连续相位 + 马氏门限 + 自适应 Q）。"""

    STATE_DIM = 10
    _IDX_R_EVEN = 8
    _IDX_R_ODD = 9

    def __init__(
        self,
        armor_num: int = 4,
        default_radius_m: float = 0.25,
        odd_radius_ratio: float = 1.0,
        min_radius_m: float = 0.18,
        max_radius_m: float = 0.36,
        max_lost_sec: float = 0.35,
        q_pos: float = 0.05,
        q_vel: float = 8.0,
        q_yaw: float = 0.08,
        q_vyaw: float = 60.0,
        q_radius: float = 0.001,
        r_xyz: float = 0.0025,
        r_yaw: float = 0.02,
        gate_chi2: float = 18.47,
        reject_reset_count: int = 5,
        adaptive_q: bool = True,
        q_scale_min: float = 1.0,
        q_scale_max: float = 4.0,
        max_yaw_rate_rad_s: float = 18.0,
        r_pixel_sigma_px: float = 1.0,
        focal_length_px: float = 0.0,
        armor_width_m: float = 0.135,
        r_xyz_max: float = 0.0625,
        r_yaw_max: float = 0.36,
        target_id_confirm_frames: int = 2,
    ) -> None:
        self.armor_num = max(3, int(armor_num))
        self.step_angle = 2.0 * math.pi / self.armor_num
        self.default_radius_m = float(default_radius_m)
        self.odd_radius_ratio = float(odd_radius_ratio)
        self.min_radius_m = float(min_radius_m)
        self.max_radius_m = float(max_radius_m)
        self.max_lost_sec = float(max_lost_sec)

        self.q_pos = float(q_pos)
        self.q_vel = float(q_vel)
        self.q_yaw = float(q_yaw)
        self.q_vyaw = float(q_vyaw)
        self.q_radius = float(q_radius)
        self.r_xyz = float(r_xyz)
        self.r_yaw = float(r_yaw)

        self.gate_chi2 = float(gate_chi2)
        self.reject_reset_count = max(1, int(reject_reset_count))
        self.adaptive_q = bool(adaptive_q)
        self.q_scale_min = float(max(0.05, q_scale_min))
        self.q_scale_max = float(max(self.q_scale_min, q_scale_max))
        self.max_yaw_rate_rad_s = float(max(1.0, max_yaw_rate_rad_s))
        self.r_pixel_sigma_px = float(max(0.1, r_pixel_sigma_px))
        self.focal_length_px = float(max(0.0, focal_length_px))
        self.armor_width_m = float(max(1e-3, armor_width_m))
        self.r_xyz_max = float(max(1e-4, r_xyz_max))
        self.r_yaw_max = float(max(1e-4, r_yaw_max))
        self.target_id_confirm_frames = max(1, int(target_id_confirm_frames))

        self.x = np.zeros(self.STATE_DIM, dtype=np.float64)
        self.P = np.eye(self.STATE_DIM, dtype=np.float64)

        self.initialized = False
        self.lost_sec = 0.0
        self.tracked_frames = 0
        self.target_id = 0

        # 诊断 / 自适应状态
        self._q_scale = 1.0
        self._pending_target_id = -1
        self._pending_target_hits = 0
        self._reject_streak = 0
        self._omega_initialized = False
        self.last_nis = 0.0
        self.last_nis_yaw = 0.0
        self.last_gate_d2 = 0.0
        self.last_plate_index = 0
        self.last_yaw_residual = 0.0
        self.last_r_used = self.default_radius_m
        self.last_r_sigma_xy = 0.0
        self.last_r_sigma_yaw = 0.0
        self.rejected_measurements = 0
        self.invalid_measurements = 0
        self.target_switches = 0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def _reset_target_confirmation(self) -> None:
        """清空“待确认的新目标 ID”状态。

        换目标必须是同一个候选 ID 连续 N 帧有效观测；缺测帧或候选 ID 改变都会
        打断确认，避免 7 -> 1 这种交替分类抖动被累计成 2 帧。
        """
        self._pending_target_id = -1
        self._pending_target_hits = 0

    def reset(self) -> None:
        self.x.fill(0.0)
        self.P = np.eye(self.STATE_DIM, dtype=np.float64)
        self.initialized = False
        self.lost_sec = 0.0
        self.tracked_frames = 0
        self.target_id = 0

        self._q_scale = 1.0
        self._reset_target_confirmation()
        self._reject_streak = 0
        self._omega_initialized = False
        self.last_nis = 0.0
        self.last_nis_yaw = 0.0
        self.last_gate_d2 = 0.0
        self.last_plate_index = 0
        self.last_yaw_residual = 0.0
        self.last_r_used = self.default_radius_m
        self.last_r_sigma_xy = 0.0
        self.last_r_sigma_yaw = 0.0

    def init_from_armor(
        self, pos_world_m: np.ndarray, armor_yaw_rad: float, target_id: int = 3
    ) -> None:
        """由首帧单块装甲板观测反推敌车初始旋转中心 (xc = xa - r*cos(yaw))。"""
        xa, ya, za = [float(v) for v in pos_world_m]
        r0 = float(np.clip(self.default_radius_m, self.min_radius_m, self.max_radius_m))
        r1 = float(
            np.clip(
                self.default_radius_m * self.odd_radius_ratio,
                self.min_radius_m,
                self.max_radius_m,
            )
        )
        theta = wrap_rad(float(armor_yaw_rad))
        xc = xa - r0 * math.cos(theta)
        yc = ya - r0 * math.sin(theta)

        self.x = np.array(
            [xc, 0.0, yc, 0.0, za, 0.0, theta, 0.0, r0, r1],
            dtype=np.float64,
        )
        self.P = np.diag(
            [0.03, 2.0, 0.03, 2.0, 0.02, 1.0, 0.05, 5.0, 0.01, 0.01]
        ).astype(np.float64)
        self.initialized = True
        self.lost_sec = 0.0
        self.tracked_frames = 1
        self.target_id = int(target_id)

        self._reset_target_confirmation()
        self._reject_streak = 0
        self._omega_initialized = False
        self.last_plate_index = 0
        self.last_yaw_residual = 0.0
        self.last_r_used = r0
        self.last_r_sigma_xy = 0.0
        self.last_r_sigma_yaw = 0.0

    # ------------------------------------------------------------------
    # 预测
    # ------------------------------------------------------------------
    def _q_scale_now(self) -> float:
        return float(self._q_scale) if self.adaptive_q else 1.0

    def _predict_step(self, dt: float) -> None:
        dt = float(np.clip(dt, 1e-4, 0.2))
        qs = self._q_scale_now()

        F = np.eye(self.STATE_DIM, dtype=np.float64)
        F[0, 1] = dt
        F[2, 3] = dt
        F[4, 5] = dt
        F[6, 7] = dt

        Q = np.zeros((self.STATE_DIM, self.STATE_DIM), dtype=np.float64)
        for p_idx, v_idx, q_p, q_v in (
            (0, 1, self.q_pos, self.q_vel),
            (2, 3, self.q_pos, self.q_vel),
            (4, 5, self.q_pos * 0.5, self.q_vel * 0.3),
            (6, 7, self.q_yaw, self.q_vyaw),
        ):
            q_v_eff = q_v * qs
            Q[p_idx, p_idx] = q_p * dt + (dt**3) * q_v_eff / 3.0
            Q[p_idx, v_idx] = 0.5 * (dt**2) * q_v_eff
            Q[v_idx, p_idx] = 0.5 * (dt**2) * q_v_eff
            Q[v_idx, v_idx] = q_v_eff * dt
        Q[self._IDX_R_EVEN, self._IDX_R_EVEN] = self.q_radius * dt
        Q[self._IDX_R_ODD, self._IDX_R_ODD] = self.q_radius * dt

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self._clamp_physical_state()

    def _clamp_physical_state(self) -> None:
        self.x[self._IDX_R_EVEN] = float(
            np.clip(self.x[self._IDX_R_EVEN], self.min_radius_m, self.max_radius_m)
        )
        self.x[self._IDX_R_ODD] = float(
            np.clip(self.x[self._IDX_R_ODD], self.min_radius_m, self.max_radius_m)
        )
        self.x[7] = float(np.clip(self.x[7], -self.max_yaw_rate_rad_s, self.max_yaw_rate_rad_s))

    # ------------------------------------------------------------------
    # 观测模型
    # ------------------------------------------------------------------
    @classmethod
    def _radius_index(cls, plate_index: int) -> int:
        return cls._IDX_R_EVEN if (int(plate_index) % 2 == 0) else cls._IDX_R_ODD

    def _h_and_jacobian(
        self, x: np.ndarray, plate_index: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """计算第 plate_index 块装甲板的观测预测 h(x) 与解析雅可比 H (4x10)。"""
        xc, _, yc, _, zc, _, theta, _, _, _ = x
        r_idx = self._radius_index(plate_index)
        r = float(x[r_idx])
        plate_yaw = theta + float(plate_index) * self.step_angle
        cy = math.cos(plate_yaw)
        sy = math.sin(plate_yaw)

        hx = np.array(
            [
                xc + r * cy,
                yc + r * sy,
                zc,
                plate_yaw,
            ],
            dtype=np.float64,
        )
        H = np.zeros((4, self.STATE_DIM), dtype=np.float64)
        # x_armor = xc + r*cos(theta + k*step)
        H[0, 0] = 1.0
        H[0, 6] = -r * sy
        H[0, r_idx] = cy
        # y_armor = yc + r*sin(theta + k*step)
        H[1, 2] = 1.0
        H[1, 6] = r * cy
        H[1, r_idx] = sy
        # z_armor = zc
        H[2, 4] = 1.0
        # yaw_armor = theta + k*step
        H[3, 6] = 1.0
        return hx, H

    def _measurement_noise(
        self,
        z_xyz: np.ndarray,
        distance_m: Optional[float],
        reproj_error_px: float,
    ) -> np.ndarray:
        """按距离/像素噪声/重投影误差构造各向异性 R（径向 vs 切向）。

        针孔模型下，单块 135 mm 装甲板在距离 d 处的像素宽度 w_px = f*W/d：
          - 深度方向标准差  sigma_d ≈ d * sigma_px / w_px ≈ d^2*sigma_px/(f*W)
          - 切向（横向）标准差 sigma_t ≈ d * sigma_px / f
        远距离时深度误差远大于横向误差，用各向同性 5 cm 会把两者都调错。
        """
        if distance_m is not None and math.isfinite(float(distance_m)) and float(distance_m) > 0.1:
            d = float(distance_m)
        else:
            d = float(np.linalg.norm(z_xyz))
        d = max(0.5, d)

        s_px = float(
            np.clip(
                self.r_pixel_sigma_px + 0.08 * max(0.0, float(reproj_error_px)),
                0.3,
                6.0,
            )
        )

        if self.focal_length_px > 0.0:
            w_px = max(6.0, self.focal_length_px * self.armor_width_m / d)
            sigma_d = float(np.clip(d * s_px / w_px, 0.008, math.sqrt(self.r_xyz_max)))
            sigma_t = float(np.clip(d * s_px / self.focal_length_px, 0.002, sigma_d))
            sigma_yaw = float(
                np.clip(
                    1.5 * math.atan2(s_px, w_px),
                    0.008,
                    math.sqrt(self.r_yaw_max),
                )
            )
        else:
            # 没有相机内参时的退化路径：使用 YAML 的 r_xyz / r_yaw 并随距离放大
            sigma_d = float(
                np.clip(math.sqrt(self.r_xyz) * (1.0 + 0.12 * d), 0.01, math.sqrt(self.r_xyz_max))
            )
            sigma_t = float(max(0.003, 0.25 * sigma_d))
            sigma_yaw = float(
                np.clip(
                    math.sqrt(self.r_yaw) * (1.0 + 0.05 * d),
                    0.008,
                    math.sqrt(self.r_yaw_max),
                )
            )

        sigma_z = float(max(0.02, 0.6 * sigma_d))

        xy = np.asarray(z_xyz[:2], dtype=np.float64)
        norm_xy = float(np.linalg.norm(xy))
        if norm_xy > 1e-6:
            u = xy / norm_xy
        else:
            u = np.array([1.0, 0.0], dtype=np.float64)

        # R_xy = sigma_t^2 * I + (sigma_d^2 - sigma_t^2) * u u^T
        R_xy = (sigma_t**2) * np.eye(2, dtype=np.float64)
        R_xy += (sigma_d**2 - sigma_t**2) * np.outer(u, u)

        R = np.zeros((4, 4), dtype=np.float64)
        R[0:2, 0:2] = R_xy
        R[2, 2] = sigma_z**2
        R[3, 3] = sigma_yaw**2

        self.last_r_sigma_xy = sigma_t
        self.last_r_sigma_yaw = sigma_yaw
        return R

    # ------------------------------------------------------------------
    # 更新
    # ------------------------------------------------------------------
    def _coast(self, dt: float) -> bool:
        """无有效观测：仅预测并累计丢帧时间；超时后重置。"""
        self._reset_target_confirmation()
        if not self.initialized:
            return False
        self.lost_sec += max(0.0, float(dt))
        if self.lost_sec > self.max_lost_sec:
            self.reset()
            return False
        self._predict_step(dt)
        return True

    def update(
        self,
        pos_world_m: Optional[np.ndarray],
        armor_yaw_rad: Optional[float],
        dt: float,
        target_id: int = 3,
        distance_m: Optional[float] = None,
        reproj_error_px: float = 0.0,
    ) -> bool:
        """执行单帧预测与装甲板观测融合。

        参数
        ----
        pos_world_m, armor_yaw_rad : 当前帧观测；None/NaN 表示丢帧。
        dt                        : 距上一帧的真实时间（s）。
        target_id                 : 检测器给出的机器人编号（1/3/7）。同一个候选 ID
                                    连续 `target_id_confirm_frames` 帧有效观测才切换；
                                    缺测或候选 ID 改变会清零确认计数。
        distance_m                : PnP 相机系测距（m），用于自适应 R；缺省用位置模长。
        reproj_error_px           : 四点重投影 RMS（px），用于自适应 R。
        """
        dt = max(0.0, float(dt))

        if pos_world_m is None or armor_yaw_rad is None:
            return self._coast(dt)

        z_xyz = np.asarray(pos_world_m, dtype=np.float64).reshape(3)
        yaw_meas = float(armor_yaw_rad)
        if not np.all(np.isfinite(z_xyz)) or not math.isfinite(yaw_meas):
            self.invalid_measurements += 1
            return self._coast(dt)

        if not self.initialized:
            self.init_from_armor(z_xyz, yaw_meas, target_id=target_id)
            return True

        # ---- 换目标保护：同一个候选 ID 连续 N 帧才重建，避免分类抖动/串目标 ----
        if int(target_id) != int(self.target_id):
            candidate_id = int(target_id)
            if candidate_id == self._pending_target_id:
                self._pending_target_hits += 1
            else:
                self._pending_target_id = candidate_id
                self._pending_target_hits = 1

            if self._pending_target_hits < self.target_id_confirm_frames:
                self.lost_sec += dt
                if self.lost_sec > self.max_lost_sec:
                    self.reset()
                    return False
                self._predict_step(dt)
                return True

            self.target_switches += 1
            self.init_from_armor(z_xyz, yaw_meas, target_id=candidate_id)
            return True
        self._reset_target_confirmation()

        self._predict_step(dt)

        # ---- 第二帧用相位差准备 omega 初值（只计算，不提交） ----
        # 必须使用“两次有效观测之间的累计时间”，而不是当前帧间隔：若首帧后
        # 缺测 0.08 s、下一帧 dt=0.02 s，只看 dt 会把角速度放大 5 倍。
        dt_since_valid = max(0.0, float(self.lost_sec) + dt)
        max_init_span = 0.5 * self.step_angle / max(self.max_yaw_rate_rad_s, 1e-3)
        omega_candidate: Optional[float] = None
        if (
            self.tracked_frames == 1
            and not self._omega_initialized
            and 1e-4 < dt_since_valid <= max_init_span
        ):
            omega_guess = (
                wrap_period(yaw_meas - float(self.x[6]), self.step_angle) / dt_since_valid
            )
            if math.isfinite(omega_guess) and abs(omega_guess) <= self.max_yaw_rate_rad_s:
                omega_candidate = float(
                    np.clip(omega_guess, -self.max_yaw_rate_rad_s, self.max_yaw_rate_rad_s)
                )

        # ---- 连续相位换板：只把残差折叠到 ±step/2，不移动 theta ----
        phase_err = wrap_rad(yaw_meas - float(self.x[6]))
        plate_index = int(round(phase_err / self.step_angle)) % self.armor_num
        r_idx = self._radius_index(plate_index)
        r_used = float(self.x[r_idx])

        hx, H = self._h_and_jacobian(self.x, plate_index)
        # 必须相对“所选板号”的预测角求残差。直接用 wrap_period(phase_err, step)
        # 在 +step/2 边界会选板 0 却得到 -step/2，位置模型与 yaw 新息方向相反。
        yaw_residual = wrap_rad(yaw_meas - float(hx[3]))
        y = np.array(
            [z_xyz[0] - hx[0], z_xyz[1] - hx[1], z_xyz[2] - hx[2], yaw_residual],
            dtype=np.float64,
        )
        y[3] = wrap_rad(float(y[3]))

        R = self._measurement_noise(z_xyz, distance_m, reproj_error_px)
        S = H @ self.P @ H.T + R
        S = 0.5 * (S + S.T)

        try:
            S_inv_y = np.linalg.solve(S, y)
            d2 = float(y.T @ S_inv_y)
        except np.linalg.LinAlgError:
            S = S + np.eye(4, dtype=np.float64) * 1e-6
            try:
                S_inv_y = np.linalg.solve(S, y)
                d2 = float(y.T @ S_inv_y)
            except np.linalg.LinAlgError:
                self._reject_streak += 1
                self.rejected_measurements += 1
                self.lost_sec += dt
                return True

        self.last_gate_d2 = d2
        self.last_plate_index = plate_index
        self.last_yaw_residual = yaw_residual
        self.last_r_used = r_used

        if d2 > self.gate_chi2:
            # 单帧野值：拒收 + 膨胀 P，保持速度/半径/锁定状态
            self._reject_streak += 1
            self.rejected_measurements += 1
            self.lost_sec += dt
            self.P = 0.5 * (self.P + self.P.T) * 1.05
            if self.adaptive_q:
                self._q_scale = float(
                    np.clip(self._q_scale * 1.15, self.q_scale_min, self.q_scale_max)
                )
            if self._reject_streak >= self.reject_reset_count:
                self.init_from_armor(z_xyz, yaw_meas, target_id=target_id)
            return True

        # ---- 门限通过后才提交 omega 初值，拒收帧不得污染状态 ----
        # S = H P H^T + R 不依赖 omega 行/列（H[:,7]=0），因此可以先用旧 P 过门限，
        # 再写入候选初值并用新 P 重算 K，门限结果不变。
        if self.tracked_frames == 1 and not self._omega_initialized:
            if omega_candidate is not None:
                self.x[7] = float(omega_candidate)
                self.P[7, :] = 0.0
                self.P[:, 7] = 0.0
                self.P[7, 7] = 1.0
                self.P[6, 6] = max(float(self.P[6, 6]), 0.01)
            self._omega_initialized = True

        try:
            K = np.linalg.solve(S, H @ self.P).T
        except np.linalg.LinAlgError:
            K = self.P @ H.T @ np.linalg.pinv(S)

        I = np.eye(self.STATE_DIM, dtype=np.float64)
        I_KH = I - K @ H
        x_new = self.x + K @ y
        P_new = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        P_new = 0.5 * (P_new + P_new.T)

        if not np.all(np.isfinite(x_new)) or not np.all(np.isfinite(P_new)):
            self.init_from_armor(z_xyz, yaw_meas, target_id=target_id)
            return True

        self.x = x_new
        self.P = P_new
        self.x[6] = wrap_rad(float(self.x[6]))
        self._clamp_physical_state()

        self._reject_streak = 0
        self.lost_sec = 0.0
        self.tracked_frames += 1
        self.target_id = int(target_id)

        # ---- 新息驱动的 Q 自适应（NIS 期望值 = 观测维数 4） ----
        # 只允许把 Q 放大到 1.0~q_scale_max 倍：R 本身是保守的，NIS 偏小不能反推
        # “模型过快”，否则会在变速小陀螺时把 q 越压越小、造成角速度滞后。
        # 另外单独看 yaw 通道 NIS：位置 R 很大时总 NIS 会被稀释，必须让角速度
        # 机动直接驱动 q_vyaw。
        self.last_nis = d2 / 4.0
        self.last_nis_yaw = float((y[3] ** 2) / max(float(S[3, 3]), 1e-9))
        if self.adaptive_q:
            nis_drive = max(1.0, self.last_nis, self.last_nis_yaw)
            nis_target = float(np.clip(nis_drive, 1.0, 3.0))
            self._q_scale = float(
                np.clip(
                    0.9 * self._q_scale + 0.1 * nis_target,
                    max(1.0, self.q_scale_min),
                    self.q_scale_max,
                )
            )
        return True

    # ------------------------------------------------------------------
    # 预测输出
    # ------------------------------------------------------------------
    def _transition(self, dt: float) -> np.ndarray:
        dt = max(0.0, float(dt))
        F = np.eye(self.STATE_DIM, dtype=np.float64)
        F[0, 1] = dt
        F[2, 3] = dt
        F[4, 5] = dt
        F[6, 7] = dt
        return F

    def predict_center_at(self, dt_ahead: float) -> np.ndarray:
        """预测未来 dt_ahead 秒后的敌车整车旋转中心三维坐标。"""
        dt = max(0.0, float(dt_ahead))
        return np.array(
            [
                self.x[0] + self.x[1] * dt,
                self.x[2] + self.x[3] * dt,
                self.x[4] + self.x[5] * dt,
            ],
            dtype=np.float64,
        )

    def predict_center_covariance(self, dt_ahead: float) -> np.ndarray:
        """预测旋转中心 (x, y, z) 的 3x3 协方差，供火控评估超前不确定度。"""
        dt = max(0.0, float(dt_ahead))
        F = self._transition(dt)
        P = F @ self.P @ F.T
        P[0, 0] += self.q_pos * dt
        P[2, 2] += self.q_pos * dt
        P[4, 4] += self.q_pos * 0.5 * dt
        idx = [0, 2, 4]
        return P[np.ix_(idx, idx)]

    def center_sigma_at(self, dt_ahead: float) -> float:
        """旋转中心水平位置的最大方向标准差（m）。"""
        cov = self.predict_center_covariance(dt_ahead)
        try:
            eigvals = np.linalg.eigvalsh(cov[0:2, 0:2])
            var = float(max(eigvals[-1], 0.0))
        except np.linalg.LinAlgError:
            var = float(max(cov[0, 0], cov[1, 1], 0.0))
        return math.sqrt(var)

    def yaw_sigma_at(self, dt_ahead: float) -> float:
        """预测装甲板相位 yaw 的标准差（rad）。"""
        dt = max(0.0, float(dt_ahead))
        qs = self._q_scale_now()
        var = (
            self.P[6, 6]
            + 2.0 * dt * self.P[6, 7]
            + (dt**2) * self.P[7, 7]
            + self.q_yaw * dt
            + (dt**3) * self.q_vyaw * qs / 3.0
        )
        return math.sqrt(max(0.0, float(var)))

    def predict_armors_at(self, dt_ahead: float) -> List[PredictedArmor]:
        """预测未来 dt_ahead 秒后全部装甲板的三维坐标与外法线朝向。"""
        dt = max(0.0, float(dt_ahead))
        theta_p = wrap_rad(float(self.x[6] + self.x[7] * dt))
        xc_p = float(self.x[0] + self.x[1] * dt)
        yc_p = float(self.x[2] + self.x[3] * dt)
        zc_p = float(self.x[4] + self.x[5] * dt)

        plates: List[PredictedArmor] = []
        for k in range(self.armor_num):
            ang = wrap_rad(theta_p + k * self.step_angle)
            rk = float(self.x[self._radius_index(k)])
            pos = np.array(
                [xc_p + rk * math.cos(ang), yc_p + rk * math.sin(ang), zc_p],
                dtype=np.float64,
            )
            plates.append(
                PredictedArmor(
                    plate_index=k,
                    pos_world_m=pos,
                    yaw_world_rad=ang,
                    radius_m=rk,
                )
            )
        return plates

    # ------------------------------------------------------------------
    # 只读属性
    # ------------------------------------------------------------------
    @property
    def center_position(self) -> np.ndarray:
        return np.array([self.x[0], self.x[2], self.x[4]], dtype=np.float64)

    @property
    def center_velocity(self) -> np.ndarray:
        return np.array([self.x[1], self.x[3], self.x[5]], dtype=np.float64)

    @property
    def v_yaw_rad_s(self) -> float:
        return float(self.x[7])

    @property
    def reference_yaw_rad(self) -> float:
        """参考板 0 的连续相位（rad）。"""
        return float(self.x[6])

    @property
    def current_plate_yaw_rad(self) -> float:
        """最近一帧观测到的物理装甲板法向角（rad）。"""
        return wrap_rad(float(self.x[6] + self.last_plate_index * self.step_angle))

    @property
    def radius_m(self) -> float:
        """当前参考板半径（兼容旧接口）。"""
        return float(self.x[self._IDX_R_EVEN])

    @property
    def radius_even_m(self) -> float:
        return float(self.x[self._IDX_R_EVEN])

    @property
    def radius_odd_m(self) -> float:
        return float(self.x[self._IDX_R_ODD])

    @property
    def mean_radius_m(self) -> float:
        return 0.5 * (float(self.x[self._IDX_R_EVEN]) + float(self.x[self._IDX_R_ODD]))

    @property
    def q_scale(self) -> float:
        return float(self._q_scale)

    @property
    def reject_streak(self) -> int:
        return int(self._reject_streak)
