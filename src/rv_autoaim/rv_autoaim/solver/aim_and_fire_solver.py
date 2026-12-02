# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：超前瞄准点求解与开火时机门控基线 (aim_and_fire_solver.py)
【代码要求与目的】
  串联 EKF 状态外推、弹道飞行时间与 Nano-B 跨网线指令 (SentryVisionCtrl)，输出最终云台目标角与 fire。
  保留 BaseAimAndFireSolver 抽象接口（供后续重装仓库无缝替换残差 RL 策略）。
【现有问题与队员思考方向】
  当前 pipeline_latency_sec（采图+推理+串口+拨弹盘出膛总延迟）采用了固定常数估计，
  且云台跟随高速小陀螺时的选板切换角与开火窗口较为初级。请结合实车拨弹延迟测量与 rm_aim_sim 优化火控策略。
================================================================================
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np

from rv_autoaim.ballistics.projectile_solver import ProjectileSolver
from rv_autoaim.trackers.kalman_cv import KalmanCV3D
from rv_autoaim.trackers.robot_ekf import PredictedArmor, RobotSpinEKF, wrap_rad


@dataclass
class VisionCtrlDirective:
    """跨网线来自 Nano-B 行为树 (SentryVisionCtrl.msg) 的战术管控指令（单板兵种默认全放行）。"""

    force_ceasefire: bool = False
    enable_scan: bool = False
    scan_center_yaw_rad: float = 0.0
    scan_amplitude_rad: float = math.pi
    scan_speed_rad_s: float = 1.4
    force_turn_to_hurt: bool = False
    hurt_target_yaw_rad: float = 0.0
    max_fire_rate_hz: int = 0


@dataclass
class AimControlOutput:
    """输出给 GimbalCmd 与可视化监控器的统一火控决策结构。"""

    tracking: bool
    mode: int                         # 0=扫描/保持, 1=世界系绝对角跟踪
    yaw_target_rad: float
    pitch_target_rad: float
    yaw_vel_ff_rad_s: float
    pitch_vel_ff_rad_s: float
    fire: int                         # 0=停火, 1=开火许可
    aim_point_world_m: Optional[np.ndarray]
    selected_plate_idx: int
    flight_time_s: float
    distance_m: float


class BaseAimAndFireSolver(ABC):
    """自瞄后端瞄准与火控策略统一抽象接口（为重装残差 RL 预留无缝替换点）。"""

    @abstractmethod
    def solve_ekf(
        self,
        ekf: RobotSpinEKF,
        current_yaw_rad: float,
        current_pitch_rad: float,
        now_sec: float,
        directive: Optional[VisionCtrlDirective] = None,
    ) -> AimControlOutput:
        raise NotImplementedError


class TraditionalAimSolver(BaseAimAndFireSolver):
    """确定性物理弹道迭代 + 反小陀螺选板 + 动态角窗口火控求解器。"""

    def __init__(
        self,
        projectile_solver: ProjectileSolver,
        small_armor_width_m: float = 0.135,
        pipeline_latency_sec: float = 0.018,
        anti_top_omega_thresh_rad_s: float = 2.2,
        max_orient_angle_rad: float = 0.65,
        hit_window_scale: float = 0.75,
        pitch_window_rad: float = 0.030,
        max_effective_range_m: float = 7.5,
        yaw_zero_bias_rad: float = 0.0,
        pitch_zero_bias_rad: float = 0.0,
        command_deadband_rad: float = 0.0,
        armor_pitch_rad: float = 0.261799,
        default_patrol_scan_speed_rad_s: float = 1.4,
        patrol_pitch_rad: float = -0.06,
        hurt_pitch_rad: float = -0.05,
        min_tracked_frames: int = 2,
        max_fire_lost_sec: float = 0.05,
    ) -> None:
        self.projectile = projectile_solver
        self.small_armor_width_m = float(small_armor_width_m)
        self.pipeline_latency_sec = float(pipeline_latency_sec)
        self.anti_top_omega_thresh = float(anti_top_omega_thresh_rad_s)
        self.max_orient_angle_rad = float(max_orient_angle_rad)
        self.hit_window_scale = float(hit_window_scale)
        self.pitch_window_rad = float(pitch_window_rad)
        self.max_effective_range_m = float(max_effective_range_m)
        self.yaw_zero_bias_rad = float(yaw_zero_bias_rad)
        self.pitch_zero_bias_rad = float(pitch_zero_bias_rad)
        self.command_deadband_rad = float(command_deadband_rad)
        self.armor_pitch_rad = float(armor_pitch_rad)
        self.default_patrol_scan_speed_rad_s = float(default_patrol_scan_speed_rad_s)
        self.patrol_pitch_rad = float(patrol_pitch_rad)
        self.hurt_pitch_rad = float(hurt_pitch_rad)
        self.min_tracked_frames = max(1, int(min_tracked_frames))
        self.max_fire_lost_sec = max(0.0, float(max_fire_lost_sec))

        self._last_fire_sec = 0.0
        self._scan_phase = 0.0
        self._last_solve_sec: Optional[float] = None

    def _compute_idle_or_scan(
        self, current_yaw_rad: float, current_pitch_rad: float, now_sec: float, directive: VisionCtrlDirective
    ) -> AimControlOutput:
        dt = 0.01 if self._last_solve_sec is None else min(0.1, max(0.0, now_sec - self._last_solve_sec))
        self._last_solve_sec = now_sec

        # 优先级 1：盲区挨打强制快速转头索敌
        if directive.force_turn_to_hurt:
            return AimControlOutput(
                tracking=False,
                mode=1,
                yaw_target_rad=float(directive.hurt_target_yaw_rad),
                pitch_target_rad=self.hurt_pitch_rad,
                yaw_vel_ff_rad_s=0.0,
                pitch_vel_ff_rad_s=0.0,
                fire=0,
                aim_point_world_m=None,
                selected_plate_idx=-1,
                flight_time_s=0.0,
                distance_m=0.0,
            )

        # 优先级 2：无目标主动巡逻扫描
        if directive.enable_scan:
            self._scan_phase += directive.scan_speed_rad_s * dt
            if directive.scan_amplitude_rad >= math.pi - 0.05:
                scan_yaw = wrap_rad(directive.scan_center_yaw_rad + self._scan_phase)
                yaw_ff = directive.scan_speed_rad_s
            else:
                scan_yaw = wrap_rad(
                    directive.scan_center_yaw_rad
                    + directive.scan_amplitude_rad * math.sin(self._scan_phase)
                )
                yaw_ff = (
                    directive.scan_amplitude_rad
                    * directive.scan_speed_rad_s
                    * math.cos(self._scan_phase)
                )
            return AimControlOutput(
                tracking=False,
                mode=0,
                yaw_target_rad=scan_yaw,
                pitch_target_rad=self.patrol_pitch_rad,  # 轻微低头俯视平地敌车装甲板高度
                yaw_vel_ff_rad_s=yaw_ff,
                pitch_vel_ff_rad_s=0.0,
                fire=0,
                aim_point_world_m=None,
                selected_plate_idx=-1,
                flight_time_s=0.0,
                distance_m=0.0,
            )

        # 默认保持当前云台姿态，停火待命
        return AimControlOutput(
            tracking=False,
            mode=0,
            yaw_target_rad=current_yaw_rad,
            pitch_target_rad=current_pitch_rad,
            yaw_vel_ff_rad_s=0.0,
            pitch_vel_ff_rad_s=0.0,
            fire=0,
            aim_point_world_m=None,
            selected_plate_idx=-1,
            flight_time_s=0.0,
            distance_m=0.0,
        )

    def _check_fire_rate_budget(self, now_sec: float, directive: VisionCtrlDirective) -> bool:
        if directive.force_ceasefire:
            return False
        if directive.max_fire_rate_hz > 0:
            min_interval = 1.0 / float(directive.max_fire_rate_hz)
            if (now_sec - self._last_fire_sec) < min_interval:
                return False
        return True

    def solve_ekf(
        self,
        ekf: RobotSpinEKF,
        current_yaw_rad: float,
        current_pitch_rad: float,
        now_sec: float,
        directive: Optional[VisionCtrlDirective] = None,
    ) -> AimControlOutput:
        ctrl = (
            directive
            if directive is not None
            else VisionCtrlDirective(scan_speed_rad_s=self.default_patrol_scan_speed_rad_s)
        )
        if not ekf.initialized or ekf.tracked_frames < self.min_tracked_frames:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        self._last_solve_sec = now_sec

        # Step 1: 两轮不动点迭代求解总提前时间 dt_lead = t_latency + t_fly
        center_now = ekf.center_position
        approx_dist = max(0.5, float(np.linalg.norm(center_now[:2])))
        if approx_dist > self.max_effective_range_m:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        min_bullet_speed = max(1e-3, self.projectile.bullet_speed_min)
        t_fly = approx_dist / max(min_bullet_speed, self.projectile.bullet_speed_mps)
        for _ in range(2):
            c_pred = ekf.predict_center_at(self.pipeline_latency_sec + t_fly)
            sol_c = self.projectile.solve(c_pred)
            if sol_c.valid:
                t_fly = sol_c.flight_time_s

        dt_lead = self.pipeline_latency_sec + t_fly
        plates = ekf.predict_armors_at(dt_lead)
        center_future = ekf.predict_center_at(dt_lead)
        center_azim = math.atan2(float(center_future[1]), float(center_future[0]))
        ideal_facing_yaw = wrap_rad(center_azim + math.pi)  # 正对本车的外法线方向

        # Step 2: 挑选未来 dt_lead 时刻最正对本车的装甲板
        best_plate: PredictedArmor = min(
            plates, key=lambda p: abs(wrap_rad(p.yaw_world_rad - ideal_facing_yaw))
        )
        orient_diff = abs(wrap_rad(best_plate.yaw_world_rad - ideal_facing_yaw))

        # Step 3: 反小陀螺策略 —— 当敌车高速自转 (|omega| > 2.2 rad/s) 时，
        # 云台水平指向锁死“敌车整车旋转中心预瞄轴”防电机剧烈摆振，仅在正面窗口到达瞬间扣扳机！
        spinning_fast = abs(ekf.v_yaw_rad_s) >= self.anti_top_omega_thresh
        aim_target_pos = (
            np.array(
                [
                    center_future[0] + best_plate.radius_m * math.cos(ideal_facing_yaw),
                    center_future[1] + best_plate.radius_m * math.sin(ideal_facing_yaw),
                    best_plate.pos_world_m[2],
                ],
                dtype=np.float64,
            )
            if spinning_fast
            else best_plate.pos_world_m
        )

        cos_pitch = math.cos(self.armor_pitch_rad)
        plate_normal = np.array(
            [
                cos_pitch * math.cos(best_plate.yaw_world_rad),
                cos_pitch * math.sin(best_plate.yaw_world_rad),
                math.sin(self.armor_pitch_rad),
            ],
            dtype=np.float64,
        )
        ballistic_plate = self.projectile.solve(best_plate.pos_world_m, target_normal_world=plate_normal)
        ballistic_aim = (
            self.projectile.solve(aim_target_pos, target_normal_world=plate_normal)
            if spinning_fast
            else ballistic_plate
        )
        if not ballistic_aim.valid or not ballistic_plate.valid:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        yaw_cmd = wrap_rad(ballistic_aim.yaw_target_rad + self.yaw_zero_bias_rad)
        pitch_cmd = ballistic_aim.pitch_target_rad + self.pitch_zero_bias_rad

        # 计算平移引起的角速度前馈量
        vel = ekf.center_velocity
        d_sq = max(0.25, float(center_future[0] ** 2 + center_future[1] ** 2))
        yaw_vel_ff = float((center_future[0] * vel[1] - center_future[1] * vel[0]) / d_sq)

        # Step 4: 基于小装甲板投影半宽的动态命中角窗口火控
        proj_half_width = (
            0.5 * self.small_armor_width_m * max(0.2, math.cos(min(orient_diff, 1.3)))
        )
        yaw_hit_window = math.atan2(
            proj_half_width * self.hit_window_scale, max(0.5, ballistic_plate.horizontal_dist_m)
        )
        # 检查当前云台真实朝向（或跟踪就绪时的目标朝向）与未来真实装甲板弹道角的偏差
        plate_yaw_req = wrap_rad(ballistic_plate.yaw_target_rad + self.yaw_zero_bias_rad)
        plate_pitch_req = ballistic_plate.pitch_target_rad + self.pitch_zero_bias_rad

        yaw_err = abs(wrap_rad(plate_yaw_req - current_yaw_rad))
        pitch_err = abs(plate_pitch_req - current_pitch_rad)

        can_hit = (
            orient_diff <= self.max_orient_angle_rad
            and yaw_err <= yaw_hit_window
            and pitch_err <= self.pitch_window_rad
            and ballistic_plate.effective_hit_speed_ok
            and (ekf.lost_sec <= 0.0 or ekf.lost_sec < self.max_fire_lost_sec)
        )

        fire = 0
        if can_hit and self._check_fire_rate_budget(now_sec, ctrl):
            fire = 1
            self._last_fire_sec = now_sec

        if self.command_deadband_rad > 0.0:
            if abs(wrap_rad(yaw_cmd - current_yaw_rad)) < self.command_deadband_rad:
                yaw_cmd = current_yaw_rad
            if abs(pitch_cmd - current_pitch_rad) < self.command_deadband_rad:
                pitch_cmd = current_pitch_rad

        return AimControlOutput(
            tracking=True,
            mode=1,
            yaw_target_rad=yaw_cmd,
            pitch_target_rad=pitch_cmd,
            yaw_vel_ff_rad_s=yaw_vel_ff,
            pitch_vel_ff_rad_s=0.0,
            fire=fire,
            aim_point_world_m=best_plate.pos_world_m,
            selected_plate_idx=best_plate.plate_index,
            flight_time_s=ballistic_plate.flight_time_s,
            distance_m=ballistic_plate.horizontal_dist_m,
        )

    def solve_cv(
        self,
        kf_cv: KalmanCV3D,
        current_yaw_rad: float,
        current_pitch_rad: float,
        now_sec: float,
        directive: Optional[VisionCtrlDirective] = None,
    ) -> AimControlOutput:
        """适配 6 维保底 KalmanCV3D 的超前弹道与动态窗口火控接口。"""
        ctrl = (
            directive
            if directive is not None
            else VisionCtrlDirective(scan_speed_rad_s=self.default_patrol_scan_speed_rad_s)
        )
        if not kf_cv.initialized or kf_cv.tracked_frames < self.min_tracked_frames:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        self._last_solve_sec = now_sec
        dist0 = max(0.5, float(np.linalg.norm(kf_cv.position[:2])))
        min_bullet_speed = max(1e-3, self.projectile.bullet_speed_min)
        t_fly = dist0 / max(min_bullet_speed, self.projectile.bullet_speed_mps)
        for _ in range(2):
            p_pred = kf_cv.predict_position_ahead(self.pipeline_latency_sec + t_fly)
            sol = self.projectile.solve(p_pred)
            if sol.valid:
                t_fly = sol.flight_time_s

        aim_pt = kf_cv.predict_position_ahead(self.pipeline_latency_sec + t_fly)
        sol = self.projectile.solve(aim_pt)
        if not sol.valid or sol.horizontal_dist_m > self.max_effective_range_m:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        yaw_cmd = wrap_rad(sol.yaw_target_rad + self.yaw_zero_bias_rad)
        pitch_cmd = sol.pitch_target_rad + self.pitch_zero_bias_rad

        yaw_win = math.atan2(0.5 * self.small_armor_width_m * self.hit_window_scale, sol.horizontal_dist_m)
        yaw_err = abs(wrap_rad(yaw_cmd - current_yaw_rad))
        pitch_err = abs(pitch_cmd - current_pitch_rad)

        fire = 0
        if (
            yaw_err <= yaw_win
            and pitch_err <= self.pitch_window_rad
            and sol.effective_hit_speed_ok
            and (kf_cv.lost_sec <= 0.0 or kf_cv.lost_sec < self.max_fire_lost_sec)
            and self._check_fire_rate_budget(now_sec, ctrl)
        ):
            fire = 1
            self._last_fire_sec = now_sec

        return AimControlOutput(
            tracking=True,
            mode=1,
            yaw_target_rad=yaw_cmd,
            pitch_target_rad=pitch_cmd,
            yaw_vel_ff_rad_s=0.0,
            pitch_vel_ff_rad_s=0.0,
            fire=fire,
            aim_point_world_m=aim_pt,
            selected_plate_idx=0,
            flight_time_s=sol.flight_time_s,
            distance_m=sol.horizontal_dist_m,
        )
