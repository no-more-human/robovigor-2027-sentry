# -*- coding: utf-8 -*-
"""
================================================================================
模块职责:17mm / 42mm 弹丸弹道仰角与飞行时间解算 (projectile_solver.py)
【代码要求与目的】
  已修复旧代码把哨兵弹速误写为 12.0 m/s 的错误(2027 哨兵默认 23.5 m/s,红线 < 25.0 m/s)。
  输入世界系预测目标点，补偿枪口安装外参并迭代重力下坠与一维空气阻力，输出云台目标 (yaw, pitch)。
【现有问题与队员思考方向】
  实车摩擦轮温度变化和连发射击会引起弹速波动，且枪管机械安装往往存在微小零位偏角；
  请结合实弹打靶测试，思考实测弹速异常值过滤与不同距离下的仰角标定补偿方案。
================================================================================
"""
from dataclasses import dataclass
import math
import threading
from typing import Optional, Sequence

import numpy as np


# 实测弹速突变门控：相对当前估计的跳变超过阈值时，需连续确认同向采样才允许更新
_SPEED_JUMP_THRESHOLD_MPS = 2.0
_SPEED_GLITCH_CONFIRM_COUNT = 2


@dataclass
class BallisticSolution:
    """弹道解算输出结构体（世界 FLU 右手系唯一标准:Yaw 左正,Pitch 抬头正）。"""

    valid: bool
    yaw_target_rad: float
    pitch_target_rad: float
    flight_time_s: float
    impact_speed_mps: float
    impact_normal_speed_mps: float
    effective_hit_speed_ok: bool
    horizontal_dist_m: float


class ProjectileSolver:
    """17mm / 42mm 弹丸空气阻力迭代弹道解算器。"""

    def __init__(
        self,
        bullet_speed_default_mps: float = 23.5,
        bullet_speed_min_mps: float = 16.0,
        bullet_speed_max_mps: float = 24.8,
        air_drag_coeff: float = 0.019,
        gravity_mps2: float = 9.80665,
        muzzle_in_gimbal_flu_m: Sequence[float] = (0.180, 0.0, 0.0),
        min_effective_normal_mps: float = 12.0,
        max_iterations: int = 12,
    ) -> None:
        self.bullet_speed_default = float(bullet_speed_default_mps)
        self.bullet_speed_min = float(bullet_speed_min_mps)
        self.bullet_speed_max = float(bullet_speed_max_mps)
        self.air_drag_coeff = max(1e-5, float(air_drag_coeff))
        self.gravity = float(gravity_mps2)
        self.muzzle_in_gimbal_flu_m = np.asarray(muzzle_in_gimbal_flu_m, dtype=np.float64).reshape(3)
        self.min_effective_normal_mps = float(min_effective_normal_mps)
        self.max_iterations = int(max_iterations)

        self._smoothed_speed = min(
            max(self.bullet_speed_default, self.bullet_speed_min),
            self.bullet_speed_max,
        )
        # 可疑突变确认记忆：最近一次可疑测量值与连续同向计数
        self._pending_measured_mps: Optional[float] = None
        self._pending_count: int = 0
        # 串行化“读取当前估计→待确认门控→提交 EMA”的完整状态更新过程
        self._speed_lock = threading.Lock()

    def update_measured_speed(self, measured_mps: float, alpha: float = 0.25) -> float:
        """融合下位机实测弹速（合法性校验、可疑突变门控与指数移动平均平滑）。"""
        with self._speed_lock:
            try:
                measured = float(measured_mps)
            except (TypeError, ValueError):
                return self._smoothed_speed

            # 非法或超限输入直接拒绝，不进入 EMA，也不修改任何滤波内部状态
            if (
                not math.isfinite(measured)
                or measured <= 0.0
                or measured < self.bullet_speed_min
                or measured > self.bullet_speed_max
            ):
                return self._smoothed_speed

            current = self._smoothed_speed
            delta = measured - current
            if abs(delta) > _SPEED_JUMP_THRESHOLD_MPS:
                same_direction = (
                    self._pending_count > 0
                    and self._pending_measured_mps is not None
                    and delta * (self._pending_measured_mps - current) > 0.0
                )
                if same_direction:
                    self._pending_count += 1
                else:
                    self._pending_count = 1
                self._pending_measured_mps = measured

                if self._pending_count < _SPEED_GLITCH_CONFIRM_COUNT:
                    return self._smoothed_speed

                # 连续同向确认完成，允许本次测量值进入 EMA
                self._pending_count = 0
                self._pending_measured_mps = None
            else:
                self._pending_count = 0
                self._pending_measured_mps = None

            updated = (1.0 - alpha) * current + alpha * measured
            self._smoothed_speed = min(
                max(updated, self.bullet_speed_min),
                self.bullet_speed_max,
            )
            return self._smoothed_speed

    @property
    def bullet_speed_mps(self) -> float:
        return self._smoothed_speed

    def forward_trajectory(
        self, pitch_rad: float, horiz_dist_m: float, v0_mps: float
    ) -> Optional[tuple[float, float, float, float]]:
        """
        给定发射仰角 pitch_rad 与水平距离 horiz_dist_m,计算:
        (弹道末端相对出膛点的高度 dz, 飞行时间 t_fly, 末端水平速度 vx_f, 末端垂直速度 vz_f)
        """
        cos_p = math.cos(pitch_rad)
        if cos_p <= 0.15 or horiz_dist_m <= 1e-4:
            return None

        k = self.air_drag_coeff
        exp_kd = math.exp(min(k * horiz_dist_m, 10.0))
        vx0 = v0_mps * cos_p
        vz0 = v0_mps * math.sin(pitch_rad)

        t_fly = (exp_kd - 1.0) / (k * vx0)
        if not math.isfinite(t_fly) or t_fly <= 0.0 or t_fly > 2.5:
            return None

        # 受二次风阻衰减后的末端水平速度 vx_f = vx0 / exp(k * d)
        # 无重力时阻力沿速度反方向不改变弹道直线斜率 z = d*tan(pitch)，重力项随拉长的 t_fly 产生真实下坠
        vx_f = vx0 / exp_kd
        dz = horiz_dist_m * math.tan(pitch_rad) - 0.5 * self.gravity * (t_fly**2)
        vz_f = vx_f * math.tan(pitch_rad) - self.gravity * t_fly
        return dz, t_fly, vx_f, vz_f

    def solve(
        self,
        target_pos_world_m: np.ndarray,
        target_normal_world: Optional[np.ndarray] = None,
        v0_override_mps: Optional[float] = None,
    ) -> BallisticSolution:
        """
        输入世界系下的预测目标点 [x, y, z]（原点位于云台俯仰旋转中心），
        输出云台应指向的世界系绝对 (yaw_target_rad, pitch_target_rad) 与飞行时间。
        """
        p = np.asarray(target_pos_world_m, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(p)):
            return BallisticSolution(False, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0.0)

        v0 = float(v0_override_mps) if v0_override_mps is not None else self._smoothed_speed
        v0 = max(self.bullet_speed_min, min(v0, self.bullet_speed_max))

        # 考虑枪口相对俯仰轴横向偏置 (muzzle_y) 引起的微小水平视差修正，以及前伸长度 (muzzle_x)
        horiz_center = math.hypot(float(p[0]), float(p[1]))
        if horiz_center < 0.25:
            return BallisticSolution(False, 0.0, 0.0, 0.0, 0.0, 0.0, False, horiz_center)

        yaw_base = math.atan2(float(p[1]), float(p[0]))
        muzzle_y = float(self.muzzle_in_gimbal_flu_m[1])
        if abs(muzzle_y) > 1e-5 and abs(muzzle_y) < horiz_center:
            yaw_target = yaw_base - math.asin(muzzle_y / horiz_center)
        else:
            yaw_target = yaw_base

        # 初值猜测：几何仰角
        pitch = math.atan2(float(p[2]), horiz_center)
        pitch = max(-0.65, min(0.85, pitch))

        muzzle_x = float(self.muzzle_in_gimbal_flu_m[0])
        muzzle_z = float(self.muzzle_in_gimbal_flu_m[2])

        t_fly = horiz_center / v0
        vx_f, vz_f = v0, 0.0
        converged = False

        for _ in range(self.max_iterations):
            # 枪口随仰角旋转后的真实出膛位置：(muzzle_x*cos(p) - muzzle_z*sin(p), muzzle_x*sin(p) + muzzle_z*cos(p))
            cp, sp = math.cos(pitch), math.sin(pitch)
            d_eff = max(0.05, horiz_center - (muzzle_x * cp - muzzle_z * sp))
            z_muzzle = muzzle_x * sp + muzzle_z * cp
            dz_req = float(p[2]) - z_muzzle

            traj = self.forward_trajectory(pitch, d_eff, v0)
            if traj is None:
                break
            dz_pred, t_fly, vx_f, vz_f = traj
            err_z = dz_req - dz_pred
            if abs(err_z) < 1e-4:
                converged = True
                break

            # 有限差分导数 d(dz_pred)/d(pitch) 做阻尼牛顿步，保证单调快速收敛
            eps = 1e-4
            traj_eps = self.forward_trajectory(pitch + eps, d_eff, v0)
            if traj_eps is not None:
                slope = (traj_eps[0] - dz_pred) / eps
            else:
                slope = max(1.0, d_eff / max(cp * cp, 0.1))

            if abs(slope) < 1e-3:
                break
            pitch = max(-0.70, min(0.95, pitch + 0.85 * (err_z / slope)))

        if not converged and abs(err_z if "err_z" in locals() else 1.0) > 0.02:
            return BallisticSolution(False, yaw_target, pitch, t_fly, 0.0, 0.0, False, horiz_center)

        # 计算三维末端弹速向量与装甲板法向速度分量
        vel_vec = np.array(
            [vx_f * math.cos(yaw_target), vx_f * math.sin(yaw_target), vz_f], dtype=np.float64
        )
        impact_speed = float(np.linalg.norm(vel_vec))

        if target_normal_world is not None:
            n_unit = np.asarray(target_normal_world, dtype=np.float64).reshape(3)
            n_norm = float(np.linalg.norm(n_unit))
            if n_norm > 1e-6:
                # 弹丸迎面射向装甲板外法线，取 -dot(v, n)
                normal_speed = max(0.0, float(-np.dot(vel_vec, n_unit / n_norm)))
            else:
                normal_speed = impact_speed
        else:
            normal_speed = impact_speed

        speed_ok = normal_speed >= self.min_effective_normal_mps
        return BallisticSolution(
            valid=True,
            yaw_target_rad=yaw_target,
            pitch_target_rad=pitch,
            flight_time_s=t_fly,
            impact_speed_mps=impact_speed,
            impact_normal_speed_mps=normal_speed,
            effective_hit_speed_ok=speed_ok,
            horizontal_dist_m=horiz_center,
        )
