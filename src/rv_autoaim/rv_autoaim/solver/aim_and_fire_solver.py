# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：超前瞄准点求解与开火时机门控 (aim_and_fire_solver.py)
运行平台：Nano-A (自瞄板) / PC 离线仿真端

【代码要求与目的】
  串联 EKF 状态外推、弹道飞行时间与 Nano-B 跨网线指令 (SentryVisionCtrl)，
  输出最终云台目标角、速度前馈与 fire。
  保留 BaseAimAndFireSolver 抽象接口（供后续重装仓库无缝替换残差 RL 策略）。

【本次优化要点】
  1. 时间基准显式化：dt_lead = 实测 state_age（采图→现在）+ 命令通路延迟 + 飞行时间；
     不再假设“状态就在当前时刻”，Nano 推理抖动会被真实补偿；
  2. 云台在弹丸出膛时刻的角度用当前角 + 实测 yaw/pitch 角速度外推；目标角仍由弹道解
     给出并包含飞行时间，开火判据更接近真实出膛状态；
  3. 俯仰窗口随距离自适应（按装甲板半高投影），远距离不再用固定 1.7° 放空枪；
  4. 使用 EKF/KF 协方差做不确定度门控：预测横向 σ 超过目标半宽预算时不开火；
  5. 小陀螺选板/模式切换加入迟滞，避免 45° 边界与 2.2 rad/s 阈值附近指令抖动；
  6. 平移 + 自转的合成角速度前馈（含 r*omega 切向项），不再只有平移项；
  7. 本地点射限频（min_fire_interval_sec）与连续满足窗口帧数，防止热量锁枪/浪费弹丸；
  8. aim_point_world_m 返回真正的瞄准点（小陀螺模式为“正对本车”的过板点），
     便于 Web Monitor 与 rm_aim_sim 调试时看到真实目标。

【仍然需要实车标定的量】
  - pipeline_latency_sec（命令通路：串口 + 云台位置环 + 拨弹/发射延迟）需用阶跃响应实测；
  - nominal state_age 由相机 driver / 推理耗时决定，本节点已用 header stamp 实测；
  - 装甲板半高、hit_window_scale、max_yaw_sigma 需结合弹丸散布与命中统计整定。
================================================================================
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import List, Optional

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
    yaw_sigma_rad: float = 0.0        # 当前状态横向 1σ 折算到角度（rad），用于监控/日志
    state_age_sec: float = 0.0        # 本帧采图→求解的实际耗时（s）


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
        state_age_sec: float = 0.0,
        current_yaw_vel_rad_s: float = 0.0,
        current_pitch_vel_rad_s: float = 0.0,
        measurement_updated: bool = False,
        gimbal_age_sec: float = 0.0,
    ) -> AimControlOutput:
        raise NotImplementedError


class TraditionalAimSolver(BaseAimAndFireSolver):
    """确定性物理弹道迭代 + 反小陀螺选板 + 动态角窗口 + 协方差门控火控求解器。"""

    def __init__(
        self,
        projectile_solver: ProjectileSolver,
        small_armor_width_m: float = 0.135,
        small_armor_height_m: float = 0.055,
        pipeline_latency_sec: float = 0.010,
        anti_top_omega_thresh_rad_s: float = 2.2,
        max_orient_angle_rad: float = 0.65,
        hit_window_scale: float = 0.75,
        pitch_window_rad: float = 0.030,
        pitch_margin_rad: float = 0.003,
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
        max_state_age_sec: float = 0.20,
        min_fire_interval_sec: float = 0.0,
        fire_window_frames: int = 2,
        max_yaw_sigma_rad: float = 0.12,
        max_aim_sigma_m: float = 0.12,
        plate_switch_hysteresis_rad: float = 0.10,
        spin_mode_hysteresis_rad_s: float = 0.25,
        max_yaw_rate_ff_rad_s: float = 20.0,
        use_gimbal_velocity_prediction: bool = True,
    ) -> None:
        self.projectile = projectile_solver
        self.small_armor_width_m = float(small_armor_width_m)
        self.small_armor_height_m = float(small_armor_height_m)
        self.pipeline_latency_sec = max(0.0, float(pipeline_latency_sec))
        self.anti_top_omega_thresh = float(anti_top_omega_thresh_rad_s)
        self.max_orient_angle_rad = float(max_orient_angle_rad)
        self.hit_window_scale = float(hit_window_scale)
        self.pitch_window_rad = float(pitch_window_rad)
        self.pitch_margin_rad = max(0.0, float(pitch_margin_rad))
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
        self.max_state_age_sec = max(0.0, float(max_state_age_sec))
        self.min_fire_interval_sec = max(0.0, float(min_fire_interval_sec))
        self.fire_window_frames = max(1, int(fire_window_frames))
        self.max_yaw_sigma_rad = max(1e-3, float(max_yaw_sigma_rad))
        self.max_aim_sigma_m = max(1e-3, float(max_aim_sigma_m))
        self.plate_switch_hysteresis_rad = max(0.0, float(plate_switch_hysteresis_rad))
        self.spin_mode_hysteresis_rad_s = max(0.0, float(spin_mode_hysteresis_rad_s))
        self.max_yaw_rate_ff_rad_s = max(0.0, float(max_yaw_rate_ff_rad_s))
        self.use_gimbal_velocity_prediction = bool(use_gimbal_velocity_prediction)

        self._last_fire_sec = -1.0e9
        self._scan_phase = 0.0
        self._last_solve_sec: Optional[float] = None

        self._prev_plate_index = -1
        self._spin_mode = False
        self._fire_ready_frames = 0

    # ------------------------------------------------------------------
    # 公共小工具
    # ------------------------------------------------------------------
    @staticmethod
    def _bearing_rate(px: float, py: float, vx: float, vy: float) -> float:
        """世界系目标点相对云台原点的方位角速度 d(atan2(y,x))/dt。"""
        d2 = max(0.25, float(px * px + py * py))
        return float((px * vy - py * vx) / d2)

    def _reset_engagement(self) -> None:
        self._prev_plate_index = -1
        self._spin_mode = False
        self._fire_ready_frames = 0

    def reset_fire_readiness(self) -> None:
        """仅清零连续满足开火窗口的计数，保留选板/小陀螺迟滞状态。

        用于云台状态超时的安全停机分支：停机前后的帧不能被当成“连续两帧”。
        """
        self._fire_ready_frames = 0

    def _select_plate(self, plates: List[PredictedArmor], facing_yaw: float) -> PredictedArmor:
        """选择未来最正对本车的装甲板；带迟滞，避免 45° 边界逐帧抖动。"""
        best = min(plates, key=lambda p: abs(wrap_rad(p.yaw_world_rad - facing_yaw)))
        if 0 <= self._prev_plate_index < len(plates):
            prev = plates[self._prev_plate_index]
            prev_diff = abs(wrap_rad(prev.yaw_world_rad - facing_yaw))
            best_diff = abs(wrap_rad(best.yaw_world_rad - facing_yaw))
            if prev_diff <= best_diff + self.plate_switch_hysteresis_rad:
                best = prev
        self._prev_plate_index = int(best.plate_index)
        return best

    def _update_spin_mode(self, omega_rad_s: float) -> bool:
        """小陀螺模式带 ±hysteresis 的迟滞切换，防止阈值附近瞄准点来回跳。"""
        omega_abs = abs(float(omega_rad_s))
        enter = self.anti_top_omega_thresh + self.spin_mode_hysteresis_rad_s
        leave = max(0.0, self.anti_top_omega_thresh - self.spin_mode_hysteresis_rad_s)
        if self._spin_mode:
            if omega_abs < leave:
                self._spin_mode = False
        elif omega_abs >= enter:
            self._spin_mode = True
        return self._spin_mode

    def _pitch_window(self, distance_m: float) -> float:
        """按装甲板半高投影计算俯仰命中窗口，pitch_window_rad 作为绝对上限。"""
        d = max(0.5, float(distance_m))
        geometric = math.atan2(
            0.5 * self.small_armor_height_m * max(0.2, self.hit_window_scale), d
        )
        return float(min(self.pitch_window_rad, geometric + self.pitch_margin_rad))

    def _predicted_gimbal_angle(
        self, current_rad: float, rate_rad_s: float, horizon_sec: float
    ) -> float:
        if not self.use_gimbal_velocity_prediction:
            return float(current_rad)
        rate = float(
            np.clip(
                float(rate_rad_s),
                -self.max_yaw_rate_ff_rad_s,
                self.max_yaw_rate_ff_rad_s,
            )
        )
        return float(current_rad) + rate * max(0.0, float(horizon_sec))

    def _yaw_feedforward_ekf(
        self,
        ekf: RobotSpinEKF,
        best: PredictedArmor,
        spin_mode: bool,
        facing_yaw: float,
        aim_pos: np.ndarray,
    ) -> float:
        """平移 + 自转合成前馈：v_plate = v_center + r*omega*[-sin, cos]。"""
        v = ekf.center_velocity
        omega = ekf.v_yaw_rad_s
        if spin_mode:
            center_future = ekf.predict_center_at(0.0)
            facing_rate = self._bearing_rate(
                float(center_future[0]),
                float(center_future[1]),
                float(v[0]),
                float(v[1]),
            )
            r = float(best.radius_m)
            vx = float(v[0]) - r * math.sin(facing_yaw) * facing_rate
            vy = float(v[1]) + r * math.cos(facing_yaw) * facing_rate
        else:
            r = float(best.radius_m)
            ang = float(best.yaw_world_rad)
            vx = float(v[0]) - r * omega * math.sin(ang)
            vy = float(v[1]) + r * omega * math.cos(ang)

        ff = self._bearing_rate(float(aim_pos[0]), float(aim_pos[1]), vx, vy)
        return float(np.clip(ff, -self.max_yaw_rate_ff_rad_s, self.max_yaw_rate_ff_rad_s))

    def _check_fire_rate_budget(self, now_sec: float, directive: VisionCtrlDirective) -> bool:
        if directive.force_ceasefire:
            return False
        elapsed = float(now_sec) - float(self._last_fire_sec)
        if self.min_fire_interval_sec > 0.0 and elapsed < self.min_fire_interval_sec:
            return False
        if directive.max_fire_rate_hz > 0:
            min_interval = 1.0 / float(directive.max_fire_rate_hz)
            if elapsed < min_interval:
                return False
        return True

    def _compute_idle_or_scan(
        self,
        current_yaw_rad: float,
        current_pitch_rad: float,
        now_sec: float,
        directive: VisionCtrlDirective,
    ) -> AimControlOutput:
        self._reset_engagement()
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
                pitch_target_rad=self.patrol_pitch_rad,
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

    # ------------------------------------------------------------------
    # EKF 主分支
    # ------------------------------------------------------------------
    def solve_ekf(
        self,
        ekf: RobotSpinEKF,
        current_yaw_rad: float,
        current_pitch_rad: float,
        now_sec: float,
        directive: Optional[VisionCtrlDirective] = None,
        state_age_sec: float = 0.0,
        current_yaw_vel_rad_s: float = 0.0,
        current_pitch_vel_rad_s: float = 0.0,
        measurement_updated: bool = False,
        gimbal_age_sec: float = 0.0,
    ) -> AimControlOutput:
        ctrl = (
            directive
            if directive is not None
            else VisionCtrlDirective(scan_speed_rad_s=self.default_patrol_scan_speed_rad_s)
        )
        if not ekf.initialized or ekf.tracked_frames < self.min_tracked_frames:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        self._last_solve_sec = now_sec
        state_age = float(np.clip(float(state_age_sec), 0.0, self.max_state_age_sec))

        # Step 1: 三帧不动点迭代求解总提前时间 dt_lead = state_age + latency + t_fly
        center_now = ekf.center_position
        approx_dist = max(0.5, float(np.linalg.norm(center_now[:2])))
        if approx_dist > self.max_effective_range_m:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        min_bullet_speed = max(1e-3, self.projectile.bullet_speed_min)
        t_fly = approx_dist / max(min_bullet_speed, self.projectile.bullet_speed_mps)
        for _ in range(3):
            c_pred = ekf.predict_center_at(state_age + self.pipeline_latency_sec + t_fly)
            sol_c = self.projectile.solve(c_pred)
            if sol_c.valid:
                t_fly = sol_c.flight_time_s

        dt_lead = state_age + self.pipeline_latency_sec + t_fly
        plates = ekf.predict_armors_at(dt_lead)
        center_future = ekf.predict_center_at(dt_lead)
        if not plates:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        center_azim = math.atan2(float(center_future[1]), float(center_future[0]))
        ideal_facing_yaw = wrap_rad(center_azim + math.pi)  # 正对本车的外法线方向

        # Step 2: 选取未来命中时刻最正对本车的装甲板（带迟滞）
        best_plate = self._select_plate(plates, ideal_facing_yaw)
        orient_diff = abs(wrap_rad(best_plate.yaw_world_rad - ideal_facing_yaw))

        # Step 3: 反小陀螺策略：高速自转时水平锁死“敌车旋转中心预瞄轴”，
        # 仅在正面窗口到达瞬间扣扳机；低速时直接瞄准未来板中心。
        spin_fast = self._update_spin_mode(ekf.v_yaw_rad_s)
        if spin_fast:
            aim_target_pos = np.array(
                [
                    center_future[0] + best_plate.radius_m * math.cos(ideal_facing_yaw),
                    center_future[1] + best_plate.radius_m * math.sin(ideal_facing_yaw),
                    center_future[2],
                ],
                dtype=np.float64,
            )
        else:
            aim_target_pos = best_plate.pos_world_m

        cos_pitch = math.cos(self.armor_pitch_rad)
        plate_normal = np.array(
            [
                cos_pitch * math.cos(best_plate.yaw_world_rad),
                cos_pitch * math.sin(best_plate.yaw_world_rad),
                math.sin(self.armor_pitch_rad),
            ],
            dtype=np.float64,
        )
        ballistic_plate = self.projectile.solve(
            best_plate.pos_world_m, target_normal_world=plate_normal
        )
        ballistic_aim = self.projectile.solve(
            aim_target_pos, target_normal_world=plate_normal
        )
        if not ballistic_aim.valid or not ballistic_plate.valid:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        yaw_cmd = wrap_rad(ballistic_aim.yaw_target_rad + self.yaw_zero_bias_rad)
        pitch_cmd = ballistic_aim.pitch_target_rad + self.pitch_zero_bias_rad
        yaw_vel_ff = self._yaw_feedforward_ekf(
            ekf, best_plate, spin_fast, ideal_facing_yaw, aim_target_pos
        )

        # Step 4: 命中时刻的几何窗口 + 当前状态不确定度门控
        d_eff = max(0.5, float(ballistic_plate.horizontal_dist_m))
        proj_half_width = (
            0.5 * self.small_armor_width_m * max(0.2, math.cos(min(orient_diff, 1.3)))
        )
        yaw_hit_window = math.atan2(
            proj_half_width * self.hit_window_scale, d_eff
        )
        pitch_hit_window = self._pitch_window(d_eff)

        # 不确定度门控使用“当前状态”的协方差：它代表滤波器此刻的估计质量。
        # 配置契约：max_aim_sigma_m / max_yaw_sigma_rad 是当前状态 1σ，不是命中时刻
        # 的预测 1σ。若把 q_vel/q_vyaw 在 t_lead 上继续积分，会把“目标可能机动”的先验
        # 当成估计误差，导致 5 m 外几乎永远不开火；机动风险由窗口/限频控制。
        sigma_pos = ekf.center_sigma_at(0.0)
        sigma_yaw = ekf.yaw_sigma_at(0.0)
        sigma_lateral = float(math.hypot(sigma_pos, best_plate.radius_m * sigma_yaw))
        sigma_angle = sigma_lateral / d_eff
        uncertainty_ok = (
            sigma_lateral <= self.max_aim_sigma_m and sigma_yaw <= self.max_yaw_sigma_rad
        )

        # Step 5: 出膛时刻的云台角预测（当前角 + 实测角速度 * 命令通路延迟）
        # 弹丸在 pipeline_latency_sec 后离开枪口；此后云台转动不再改变弹道方向。
        # 云台快照 A 在求解开始时已有 gimbal_age_sec 的年龄；先外推到当前求解时刻，
        # 再加命令通路延迟，得到真正的出膛时刻。
        horizon = max(0.0, float(gimbal_age_sec)) + self.pipeline_latency_sec
        yaw_at_exit = self._predicted_gimbal_angle(
            current_yaw_rad, current_yaw_vel_rad_s, horizon
        )
        pitch_at_exit = self._predicted_gimbal_angle(
            current_pitch_rad, current_pitch_vel_rad_s, horizon
        )
        plate_yaw_req = wrap_rad(ballistic_plate.yaw_target_rad + self.yaw_zero_bias_rad)
        plate_pitch_req = ballistic_plate.pitch_target_rad + self.pitch_zero_bias_rad

        yaw_err = abs(wrap_rad(plate_yaw_req - yaw_at_exit))
        pitch_err = abs(plate_pitch_req - pitch_at_exit)

        in_window = (
            orient_diff <= self.max_orient_angle_rad
            and yaw_err <= yaw_hit_window
            and pitch_err <= pitch_hit_window
            and ballistic_plate.effective_hit_speed_ok
            and uncertainty_ok
            and measurement_updated
            and (ekf.lost_sec <= 0.0 or ekf.lost_sec < self.max_fire_lost_sec)
        )

        # Step 6: 连续满足窗口 + 本地限频
        if in_window:
            self._fire_ready_frames += 1
        else:
            self._fire_ready_frames = 0
        required_frames = 1 if spin_fast else self.fire_window_frames

        fire = 0
        if (
            self._fire_ready_frames >= required_frames
            and self._check_fire_rate_budget(now_sec, ctrl)
        ):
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
            aim_point_world_m=aim_target_pos,
            selected_plate_idx=best_plate.plate_index,
            flight_time_s=ballistic_aim.flight_time_s,
            distance_m=d_eff,
            yaw_sigma_rad=sigma_angle,
            state_age_sec=state_age,
        )

    # ------------------------------------------------------------------
    # CV 保底分支
    # ------------------------------------------------------------------
    def solve_cv(
        self,
        kf_cv: KalmanCV3D,
        current_yaw_rad: float,
        current_pitch_rad: float,
        now_sec: float,
        directive: Optional[VisionCtrlDirective] = None,
        state_age_sec: float = 0.0,
        current_yaw_vel_rad_s: float = 0.0,
        current_pitch_vel_rad_s: float = 0.0,
        measurement_updated: bool = False,
        gimbal_age_sec: float = 0.0,
    ) -> AimControlOutput:
        """适配 6 维保底 KalmanCV3D 的超前弹道与动态窗口火控接口。

        注意：CV 只跟踪装甲板点位置，无法感知自转/朝向，仅适合“目标基本不转”的兜底场景。
        """
        ctrl = (
            directive
            if directive is not None
            else VisionCtrlDirective(scan_speed_rad_s=self.default_patrol_scan_speed_rad_s)
        )
        if not kf_cv.initialized or kf_cv.tracked_frames < self.min_tracked_frames:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        self._last_solve_sec = now_sec
        state_age = float(np.clip(float(state_age_sec), 0.0, self.max_state_age_sec))

        dist0 = max(0.5, float(np.linalg.norm(kf_cv.position[:2])))
        if dist0 > self.max_effective_range_m:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        min_bullet_speed = max(1e-3, self.projectile.bullet_speed_min)
        t_fly = dist0 / max(min_bullet_speed, self.projectile.bullet_speed_mps)
        for _ in range(3):
            p_pred = kf_cv.predict_position_ahead(
                state_age + self.pipeline_latency_sec + t_fly
            )
            sol = self.projectile.solve(p_pred)
            if sol.valid:
                t_fly = sol.flight_time_s

        dt_lead = state_age + self.pipeline_latency_sec + t_fly
        aim_pt = kf_cv.predict_position_ahead(dt_lead)
        sol = self.projectile.solve(aim_pt)
        if not sol.valid or sol.horizontal_dist_m > self.max_effective_range_m:
            return self._compute_idle_or_scan(current_yaw_rad, current_pitch_rad, now_sec, ctrl)

        yaw_cmd = wrap_rad(sol.yaw_target_rad + self.yaw_zero_bias_rad)
        pitch_cmd = sol.pitch_target_rad + self.pitch_zero_bias_rad

        d_eff = max(0.5, float(sol.horizontal_dist_m))
        yaw_win = math.atan2(
            0.5 * self.small_armor_width_m * self.hit_window_scale, d_eff
        )
        pitch_win = self._pitch_window(d_eff)

        # 与 EKF 分支一致：门控是“当前状态”1σ；角度约束的是出膛时刻的云台角。
        sigma_pos = kf_cv.center_sigma_at(0.0)
        sigma_angle = float(sigma_pos / d_eff)
        uncertainty_ok = sigma_pos <= self.max_aim_sigma_m

        # 云台快照 A 在求解开始时已有 gimbal_age_sec 的年龄；先外推到当前求解时刻，
        # 再加命令通路延迟，得到真正的出膛时刻。
        horizon = max(0.0, float(gimbal_age_sec)) + self.pipeline_latency_sec
        yaw_at_exit = self._predicted_gimbal_angle(
            current_yaw_rad, current_yaw_vel_rad_s, horizon
        )
        pitch_at_exit = self._predicted_gimbal_angle(
            current_pitch_rad, current_pitch_vel_rad_s, horizon
        )
        yaw_err = abs(wrap_rad(yaw_cmd - yaw_at_exit))
        pitch_err = abs(pitch_cmd - pitch_at_exit)

        in_window = (
            yaw_err <= yaw_win
            and pitch_err <= pitch_win
            and sol.effective_hit_speed_ok
            and uncertainty_ok
            and measurement_updated
            and (kf_cv.lost_sec <= 0.0 or kf_cv.lost_sec < self.max_fire_lost_sec)
        )
        if in_window:
            self._fire_ready_frames += 1
        else:
            self._fire_ready_frames = 0

        fire = 0
        if (
            self._fire_ready_frames >= self.fire_window_frames
            and self._check_fire_rate_budget(now_sec, ctrl)
        ):
            fire = 1
            self._last_fire_sec = now_sec

        vel = kf_cv.velocity
        yaw_vel_ff = float(
            np.clip(
                self._bearing_rate(
                    float(aim_pt[0]),
                    float(aim_pt[1]),
                    float(vel[0]),
                    float(vel[1]),
                ),
                -self.max_yaw_rate_ff_rad_s,
                self.max_yaw_rate_ff_rad_s,
            )
        )

        return AimControlOutput(
            tracking=True,
            mode=1,
            yaw_target_rad=yaw_cmd,
            pitch_target_rad=pitch_cmd,
            yaw_vel_ff_rad_s=yaw_vel_ff,
            pitch_vel_ff_rad_s=0.0,
            fire=fire,
            aim_point_world_m=aim_pt,
            selected_plate_idx=0,
            flight_time_s=sol.flight_time_s,
            distance_m=d_eff,
            yaw_sigma_rad=sigma_angle,
            state_age_sec=state_age,
        )
