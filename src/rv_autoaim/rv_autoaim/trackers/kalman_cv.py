# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：惯性世界系 3D 匀速卡尔曼滤波器 (kalman_cv.py)
运行平台：Nano-A (自瞄板) / PC 离线仿真端（纯 NumPy 实现，零外部滤波库依赖）

状态向量 (6 维)：x = [px, vx, py, vy, pz, vz]^T  (单位: m, m/s，世界 FLU 系)
观测向量 (3 维)：z = [px, py, pz]^T              (由 IPPE PnP + 四元数世界变换给出)

用途说明：
  1. 修复旧仓 kalman_tracker.py 在图像像素平面滤波且主循环未调用的历史问题；
  2. 作为“目标基本不转”的高可靠线性保底跟踪器，支持马氏距离野值剔除、短暂丢帧惯性外推；
  3. 旋转目标请优先使用 RobotSpinEKF——CV 对圆周运动存在原理性模型失配。

本次优化要点：
  1. 门限失败不再 init_state() 清零速度：拒收 + 膨胀 P，连续 N 帧异常才重建；
  2. NaN / 非有限观测走与丢帧相同的“预测 + 累计丢帧”路径，不再吞掉时间；
  3. R 根据距离/像素噪声/重投影误差在线构造（径向 vs 切向各向异性），远距离不再过信 PnP；
  4. 新息驱动自适应 Q（NIS 缩放），急停/变向时比固定 Q 更稳；
  5. 对外暴露 predict_center_covariance / center_sigma_at，供火控做不确定度门控；
  6. 保留 Joseph 对称正定协方差更新，并增加对称化与 solve 回退。
================================================================================
"""
import math
from typing import Optional

import numpy as np


class KalmanCV3D:
    """惯性世界系三维匀速 (Constant Velocity) 卡尔曼跟踪器。"""

    STATE_DIM = 6

    def __init__(
        self,
        q_pos: float = 0.04,
        q_vel: float = 6.0,
        r_xyz: float = 0.0025,
        max_lost_sec: float = 0.35,
        gate_chi2: float = 16.27,  # 3 自由度 99.9% 置信门限
        reject_reset_count: int = 5,
        adaptive_q: bool = True,
        q_scale_min: float = 1.0,
        q_scale_max: float = 4.0,
        r_pixel_sigma_px: float = 1.0,
        focal_length_px: float = 0.0,
        armor_width_m: float = 0.135,
        r_xyz_max: float = 0.0625,
    ) -> None:
        self.q_pos = float(q_pos)
        self.q_vel = float(q_vel)
        self.r_xyz = float(r_xyz)
        self.max_lost_sec = float(max_lost_sec)
        self.gate_chi2 = float(gate_chi2)
        self.reject_reset_count = max(1, int(reject_reset_count))
        self.adaptive_q = bool(adaptive_q)
        self.q_scale_min = float(max(0.05, q_scale_min))
        self.q_scale_max = float(max(self.q_scale_min, q_scale_max))
        self.r_pixel_sigma_px = float(max(0.1, r_pixel_sigma_px))
        self.focal_length_px = float(max(0.0, focal_length_px))
        self.armor_width_m = float(max(1e-3, armor_width_m))
        self.r_xyz_max = float(max(1e-4, r_xyz_max))

        self.x = np.zeros(self.STATE_DIM, dtype=np.float64)
        self.P = np.eye(self.STATE_DIM, dtype=np.float64)
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.R = np.eye(3, dtype=np.float64) * self.r_xyz
        self.initialized = False
        self.lost_sec = 0.0
        self.tracked_frames = 0

        self._q_scale = 1.0
        self._reject_streak = 0
        self.last_nis = 0.0
        self.last_gate_d2 = 0.0
        self.rejected_measurements = 0
        self.invalid_measurements = 0
        self.last_sigma_xy = 0.0

    def reset(self) -> None:
        self.x.fill(0.0)
        self.P = np.eye(self.STATE_DIM, dtype=np.float64)
        self.initialized = False
        self.lost_sec = 0.0
        self.tracked_frames = 0
        self._q_scale = 1.0
        self._reject_streak = 0
        self.last_nis = 0.0
        self.last_gate_d2 = 0.0
        self.last_sigma_xy = 0.0

    def init_state(self, pos_world_m: np.ndarray) -> None:
        px, py, pz = [float(v) for v in pos_world_m]
        self.x = np.array([px, 0.0, py, 0.0, pz, 0.0], dtype=np.float64)
        self.P = np.diag([0.05, 2.0, 0.05, 2.0, 0.02, 1.0]).astype(np.float64)
        self.initialized = True
        self.lost_sec = 0.0
        self.tracked_frames = 1
        self._reject_streak = 0

    def _q_scale_now(self) -> float:
        return float(self._q_scale) if self.adaptive_q else 1.0

    def _transition(self, dt: float) -> np.ndarray:
        dt = max(0.0, float(dt))
        F = np.eye(self.STATE_DIM, dtype=np.float64)
        F[0, 1] = dt
        F[2, 3] = dt
        F[4, 5] = dt
        return F

    def _build_R(
        self,
        z: np.ndarray,
        distance_m: Optional[float],
        reproj_error_px: float,
    ) -> np.ndarray:
        if distance_m is not None and math.isfinite(float(distance_m)) and float(distance_m) > 0.1:
            d = float(distance_m)
        else:
            d = float(np.linalg.norm(z))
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
        else:
            sigma_d = float(
                np.clip(math.sqrt(self.r_xyz) * (1.0 + 0.12 * d), 0.01, math.sqrt(self.r_xyz_max))
            )
            sigma_t = float(max(0.003, 0.25 * sigma_d))
        sigma_z = float(max(0.02, 0.6 * sigma_d))

        xy = np.asarray(z[:2], dtype=np.float64)
        norm_xy = float(np.linalg.norm(xy))
        if norm_xy > 1e-6:
            u = xy / norm_xy
        else:
            u = np.array([1.0, 0.0], dtype=np.float64)

        R_xy = (sigma_t**2) * np.eye(2, dtype=np.float64)
        R_xy += (sigma_d**2 - sigma_t**2) * np.outer(u, u)

        R = np.zeros((3, 3), dtype=np.float64)
        R[0:2, 0:2] = R_xy
        R[2, 2] = sigma_z**2
        self.last_sigma_xy = sigma_t
        return R

    def predict(self, dt: float) -> np.ndarray:
        if not self.initialized:
            return np.zeros(3, dtype=np.float64)
        dt = float(np.clip(dt, 1e-4, 0.2))
        qs = self._q_scale_now()

        F = self._transition(dt)
        q_block = np.array(
            [
                [self.q_pos * dt + 0.333 * self.q_vel * qs * dt**3, 0.5 * self.q_vel * qs * dt**2],
                [0.5 * self.q_vel * qs * dt**2, self.q_vel * qs * dt],
            ],
            dtype=np.float64,
        )
        Q = np.zeros((self.STATE_DIM, self.STATE_DIM), dtype=np.float64)
        Q[0:2, 0:2] = q_block
        Q[2:4, 2:4] = q_block
        Q[4:6, 4:6] = q_block * 0.5

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        return self.position

    def _coast(self, dt: float) -> bool:
        if not self.initialized:
            return False
        self.lost_sec += max(0.0, float(dt))
        if self.lost_sec > self.max_lost_sec:
            self.reset()
            return False
        self.predict(dt)
        return True

    def update(
        self,
        pos_world_m: Optional[np.ndarray],
        dt: float,
        distance_m: Optional[float] = None,
        reproj_error_px: float = 0.0,
    ) -> bool:
        """执行单拍预测+更新；若 pos_world_m 为 None 则执行丢帧惯性滑行。"""
        dt = max(0.0, float(dt))

        if pos_world_m is None:
            return self._coast(dt)

        z = np.asarray(pos_world_m, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(z)):
            self.invalid_measurements += 1
            return self._coast(dt)

        if not self.initialized:
            self.init_state(z)
            return True

        self.predict(dt)

        R = self._build_R(z, distance_m, reproj_error_px)
        self.R = R
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R
        S = 0.5 * (S + S.T)

        try:
            S_inv_y = np.linalg.solve(S, y)
            d2 = float(y.T @ S_inv_y)
        except np.linalg.LinAlgError:
            S = S + np.eye(3, dtype=np.float64) * 1e-6
            try:
                S_inv_y = np.linalg.solve(S, y)
                d2 = float(y.T @ S_inv_y)
            except np.linalg.LinAlgError:
                self.rejected_measurements += 1
                self.lost_sec += dt
                return True

        self.last_gate_d2 = d2

        if d2 > self.gate_chi2:
            # 单帧野值：拒收 + 膨胀 P，不把速度清零
            self._reject_streak += 1
            self.rejected_measurements += 1
            self.lost_sec += dt
            self.P = 0.5 * (self.P + self.P.T) * 1.05
            if self.adaptive_q:
                self._q_scale = float(
                    np.clip(self._q_scale * 1.15, self.q_scale_min, self.q_scale_max)
                )
            if self._reject_streak >= self.reject_reset_count:
                self.init_state(z)
            return True

        K = np.linalg.solve(S, self.H @ self.P).T
        I = np.eye(self.STATE_DIM, dtype=np.float64)
        I_KH = I - K @ self.H
        x_new = self.x + K @ y
        P_new = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        P_new = 0.5 * (P_new + P_new.T)

        if not np.all(np.isfinite(x_new)) or not np.all(np.isfinite(P_new)):
            self.init_state(z)
            return True

        self.x = x_new
        self.P = P_new
        self._reject_streak = 0
        self.lost_sec = 0.0
        self.tracked_frames += 1

        self.last_nis = d2 / 3.0
        if self.adaptive_q:
            nis_target = float(np.clip(self.last_nis, 1.0, 3.0))
            self._q_scale = float(
                np.clip(
                    0.9 * self._q_scale + 0.1 * nis_target,
                    max(1.0, self.q_scale_min),
                    self.q_scale_max,
                )
            )
        return True

    def predict_position_ahead(self, dt_ahead: float) -> np.ndarray:
        dt_ahead = max(0.0, float(dt_ahead))
        return np.array(
            [
                self.x[0] + self.x[1] * dt_ahead,
                self.x[2] + self.x[3] * dt_ahead,
                self.x[4] + self.x[5] * dt_ahead,
            ],
            dtype=np.float64,
        )

    def predict_center_covariance(self, dt_ahead: float) -> np.ndarray:
        """预测位置 (x, y, z) 的 3x3 协方差。"""
        dt = max(0.0, float(dt_ahead))
        F = self._transition(dt)
        P = F @ self.P @ F.T
        P[0, 0] += self.q_pos * dt
        P[2, 2] += self.q_pos * dt
        P[4, 4] += self.q_pos * 0.5 * dt
        idx = [0, 2, 4]
        return P[np.ix_(idx, idx)]

    def center_sigma_at(self, dt_ahead: float) -> float:
        cov = self.predict_center_covariance(dt_ahead)
        try:
            eigvals = np.linalg.eigvalsh(cov[0:2, 0:2])
            var = float(max(eigvals[-1], 0.0))
        except np.linalg.LinAlgError:
            var = float(max(cov[0, 0], cov[1, 1], 0.0))
        return math.sqrt(var)

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x[0], self.x[2], self.x[4]], dtype=np.float64)

    @property
    def velocity(self) -> np.ndarray:
        return np.array([self.x[1], self.x[3], self.x[5]], dtype=np.float64)

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))

    @property
    def reject_streak(self) -> int:
        return int(self._reject_streak)

    @property
    def q_scale(self) -> float:
        return float(self._q_scale)
