#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：ROS 2 传统自瞄主节点 (autoaim_node.py)
运行平台：Nano-A (自瞄板 192.168.10.1)，单板步兵/重装无需改代码直接通过 YAML 切换复用
订阅话题：
  - /camera/image_raw     (sensor_msgs/msg/Image)              : 工业相机或离线视频流
  - /gimbal/state         (rv_interfaces/msg/GimbalState)      : 下位机 200Hz+ 云台 IMU 四元数与弹速
  - /decision/vision_ctrl (rv_interfaces/msg/SentryVisionCtrl) : [可选] Nano-B 行为树跨网线战术管控
发布话题：
  - /autoaim/gimbal_cmd   (rv_interfaces/msg/GimbalCmd)        : 发往云台串口桥的目标角与开火指令
  - /autoaim/target       (rv_interfaces/msg/ArmorTarget)      : 跨网线同步给 Nano-B 行为树的世界系敌情
================================================================================
"""
import math
import os
from pathlib import Path
import time
from typing import Optional

import numpy as np
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from rv_autoaim.ballistics.projectile_solver import ProjectileSolver
from rv_autoaim.detectors.yolo_detector import YoloArmorDetector
from rv_autoaim.monitor.web_monitor import WebDebugMonitor
from rv_autoaim.pnp.pose_solver import ArmorPose3D, ArmorPoseSolver
from rv_autoaim.solver.aim_and_fire_solver import TraditionalAimSolver, VisionCtrlDirective
from rv_autoaim.trackers.kalman_cv import KalmanCV3D
from rv_autoaim.trackers.robot_ekf import RobotSpinEKF
from rv_interfaces.msg import ArmorTarget, GimbalCmd, GimbalState, SentryVisionCtrl


def _resolve_resource_path(raw_path: str) -> str:
    """解析相对资源路径：CWD 不存在时依次通过环境变量、ROS 前缀与包路径向上回溯定位仓库根目录。"""
    if not raw_path:
        return raw_path
    rel_path = Path(raw_path).expanduser()
    if rel_path.is_absolute() or rel_path.exists():
        return str(rel_path)

    search_roots: list[Path] = []
    env_ws = os.environ.get("ROBOVIGOR_WS", "").strip()
    if env_ws:
        search_roots.append(Path(env_ws).expanduser())

    for env_var in ("COLCON_PREFIX_PATH", "AMENT_PREFIX_PATH"):
        raw_prefixes = os.environ.get(env_var, "")
        for entry in raw_prefixes.split(os.pathsep):
            if entry.strip():
                p_entry = Path(entry.strip()).expanduser()
                search_roots.append(p_entry)
                search_roots.extend(p_entry.parents)

    try:
        from ament_index_python.packages import get_package_share_directory

        share_dir = Path(get_package_share_directory("rv_autoaim"))
        search_roots.append(share_dir)
        search_roots.extend(share_dir.parents)
    except Exception:
        pass

    this_file = Path(__file__)
    search_roots.extend(this_file.resolve().parents)
    search_roots.extend(this_file.absolute().parents)
    search_roots.append(Path("/ws"))

    seen: set[Path] = set()
    for root in search_roots:
        if root in seen:
            continue
        seen.add(root)
        candidate = root / rel_path
        if candidate.exists():
            return str(candidate)

    if env_ws:
        return str(Path(env_ws).expanduser() / rel_path)
    return raw_path


class AutoaimNode(Node):
    """串联检测 -> IPPE PnP -> 世界系变换 -> 3D EKF -> 空气阻力弹道 -> 动态火控的 ROS 2 主节点。"""

    def __init__(self) -> None:
        super().__init__("autoaim_node")

        # 声明全套可配置参数（均由 sentry_autoaim.yaml / infantry_autoaim.yaml / heavy_autoaim.yaml 注入）
        self.declare_parameter("robot_type", "sentry")
        self.declare_parameter("default_self_color", "red")
        self.declare_parameter("solver_type", "traditional")
        self.declare_parameter("world_frame_id", "world")

        ro_desc = ParameterDescriptor(read_only=True)
        self.declare_parameter("topics.image_raw", "/camera/image_raw", descriptor=ro_desc)
        self.declare_parameter("topics.gimbal_state", "/gimbal/state", descriptor=ro_desc)
        self.declare_parameter("topics.vision_ctrl", "/decision/vision_ctrl", descriptor=ro_desc)
        self.declare_parameter("topics.gimbal_cmd", "/autoaim/gimbal_cmd", descriptor=ro_desc)
        self.declare_parameter("topics.target", "/autoaim/target", descriptor=ro_desc)

        self.declare_parameter("detector.backend", "auto")
        self.declare_parameter("detector.model_path", "models/armor_detector/best_256n_legacy2026.onnx")
        self.declare_parameter("detector.labels_yaml", "models/armor_detector/labels_2027.yaml")
        self.declare_parameter("detector.conf_threshold", 0.45)
        self.declare_parameter("detector.nms_threshold", 0.45)
        self.declare_parameter("detector.enable_lightbar_refiner", True)
        self.declare_parameter("detector.min_lightbar_brightness", 110)

        self.declare_parameter("geometry.small_armor_width_m", 0.135)
        self.declare_parameter("geometry.small_armor_height_m", 0.055)
        self.declare_parameter("geometry.armor_pitch_rad", 0.261799)
        self.declare_parameter(
            "geometry.camera_matrix",
            [1666.67, 0.0, 640.0, 0.0, 1666.67, 512.0, 0.0, 0.0, 1.0],
        )
        self.declare_parameter("geometry.dist_coeffs", [-0.0852, 0.1140, 0.0002, -0.0003, 0.0])
        self.declare_parameter("geometry.cam_in_gimbal_flu_m", [0.095, 0.0, -0.055])
        self.declare_parameter("geometry.muzzle_in_gimbal_flu_m", [0.180, 0.0, 0.0])
        self.declare_parameter("geometry.yaw_zero_bias_rad", 0.0)
        self.declare_parameter("geometry.pitch_zero_bias_rad", 0.0)

        self.declare_parameter("tracker.type", "robot_ekf")
        self.declare_parameter("tracker.max_lost_sec", 0.35)
        self.declare_parameter("tracker.armor_num", 4)
        self.declare_parameter("tracker.default_radius_m", 0.25)
        self.declare_parameter("tracker.min_radius_m", 0.18)
        self.declare_parameter("tracker.max_radius_m", 0.36)
        self.declare_parameter("tracker.q_pos", 0.05)
        self.declare_parameter("tracker.q_vel", 8.0)
        self.declare_parameter("tracker.q_yaw", 0.08)
        self.declare_parameter("tracker.q_vyaw", 25.0)
        self.declare_parameter("tracker.q_radius", 0.001)
        self.declare_parameter("tracker.r_xyz", 0.0025)
        self.declare_parameter("tracker.r_yaw", 0.02)
        self.declare_parameter("tracker.distance_weight", 60.0)
        self.declare_parameter("tracker.coasting_confidence", 0.6)

        self.declare_parameter("ballistics.bullet_speed_default_mps", 23.5)
        self.declare_parameter("ballistics.bullet_speed_min_mps", 16.0)
        self.declare_parameter("ballistics.bullet_speed_max_mps", 24.8)
        self.declare_parameter("ballistics.air_drag_coeff", 0.019)
        self.declare_parameter("ballistics.gravity_mps2", 9.80665)
        self.declare_parameter("ballistics.min_effective_normal_mps", 12.0)
        self.declare_parameter("ballistics.max_effective_range_m", 7.5)

        self.declare_parameter("fire_control.pipeline_latency_sec", 0.018)
        self.declare_parameter("fire_control.anti_top_omega_thresh_rad_s", 2.2)
        self.declare_parameter("fire_control.max_orient_angle_rad", 0.65)
        self.declare_parameter("fire_control.hit_window_scale", 0.75)
        self.declare_parameter("fire_control.pitch_window_rad", 0.030)
        self.declare_parameter("fire_control.command_deadband_rad", 0.0)
        self.declare_parameter("fire_control.default_patrol_scan_speed_rad_s", 1.4)
        self.declare_parameter("fire_control.patrol_pitch_rad", -0.06)
        self.declare_parameter("fire_control.hurt_pitch_rad", -0.05)
        self.declare_parameter("fire_control.min_tracked_frames", 2)
        self.declare_parameter("fire_control.max_fire_lost_sec", 0.05)

        self.declare_parameter("web_monitor.enable", False)
        self.declare_parameter("web_monitor.host", "0.0.0.0")
        self.declare_parameter("web_monitor.port", 5000)
        self.declare_parameter("web_monitor.jpeg_quality", 75)

        default_self = str(self.get_parameter("default_self_color").value).lower()
        self._self_color_id = 1 if default_self == "red" else 2
        self._tracker_type = str(self.get_parameter("tracker.type").value).lower()
        self._world_frame_id = str(self.get_parameter("world_frame_id").value)
        self._distance_weight = float(self.get_parameter("tracker.distance_weight").value)
        self._coasting_confidence = float(self.get_parameter("tracker.coasting_confidence").value)
        self._default_patrol_scan_speed_rad_s = float(
            self.get_parameter("fire_control.default_patrol_scan_speed_rad_s").value
        )

        model_path = _resolve_resource_path(str(self.get_parameter("detector.model_path").value))
        labels_yaml = _resolve_resource_path(str(self.get_parameter("detector.labels_yaml").value))

        # 初始化算法流水线各组件
        self.detector = YoloArmorDetector(
            model_path=model_path,
            labels_yaml=labels_yaml,
            backend=str(self.get_parameter("detector.backend").value),
            conf_threshold=float(self.get_parameter("detector.conf_threshold").value),
            nms_threshold=float(self.get_parameter("detector.nms_threshold").value),
            enable_lightbar_refiner=bool(self.get_parameter("detector.enable_lightbar_refiner").value),
            min_lightbar_brightness=int(self.get_parameter("detector.min_lightbar_brightness").value),
        )

        armor_w = float(self.get_parameter("geometry.small_armor_width_m").value)
        armor_h = float(self.get_parameter("geometry.small_armor_height_m").value)
        armor_pitch = float(self.get_parameter("geometry.armor_pitch_rad").value)
        self.pose_solver = ArmorPoseSolver(
            camera_matrix=self.get_parameter("geometry.camera_matrix").value,
            dist_coeffs=self.get_parameter("geometry.dist_coeffs").value,
            cam_in_gimbal_flu_m=self.get_parameter("geometry.cam_in_gimbal_flu_m").value,
            small_armor_width_m=armor_w,
            small_armor_height_m=armor_h,
            expected_armor_pitch_rad=armor_pitch,
        )

        max_lost = float(self.get_parameter("tracker.max_lost_sec").value)
        self.ekf = RobotSpinEKF(
            armor_num=int(self.get_parameter("tracker.armor_num").value),
            default_radius_m=float(self.get_parameter("tracker.default_radius_m").value),
            min_radius_m=float(self.get_parameter("tracker.min_radius_m").value),
            max_radius_m=float(self.get_parameter("tracker.max_radius_m").value),
            max_lost_sec=max_lost,
            q_pos=float(self.get_parameter("tracker.q_pos").value),
            q_vel=float(self.get_parameter("tracker.q_vel").value),
            q_yaw=float(self.get_parameter("tracker.q_yaw").value),
            q_vyaw=float(self.get_parameter("tracker.q_vyaw").value),
            q_radius=float(self.get_parameter("tracker.q_radius").value),
            r_xyz=float(self.get_parameter("tracker.r_xyz").value),
            r_yaw=float(self.get_parameter("tracker.r_yaw").value),
        )
        self.kf_cv = KalmanCV3D(max_lost_sec=max_lost)

        self.projectile = ProjectileSolver(
            bullet_speed_default_mps=float(self.get_parameter("ballistics.bullet_speed_default_mps").value),
            bullet_speed_min_mps=float(self.get_parameter("ballistics.bullet_speed_min_mps").value),
            bullet_speed_max_mps=float(self.get_parameter("ballistics.bullet_speed_max_mps").value),
            air_drag_coeff=float(self.get_parameter("ballistics.air_drag_coeff").value),
            gravity_mps2=float(self.get_parameter("ballistics.gravity_mps2").value),
            muzzle_in_gimbal_flu_m=self.get_parameter("geometry.muzzle_in_gimbal_flu_m").value,
            min_effective_normal_mps=float(self.get_parameter("ballistics.min_effective_normal_mps").value),
        )

        self.aim_solver = TraditionalAimSolver(
            projectile_solver=self.projectile,
            small_armor_width_m=armor_w,
            pipeline_latency_sec=float(self.get_parameter("fire_control.pipeline_latency_sec").value),
            anti_top_omega_thresh_rad_s=float(
                self.get_parameter("fire_control.anti_top_omega_thresh_rad_s").value
            ),
            max_orient_angle_rad=float(self.get_parameter("fire_control.max_orient_angle_rad").value),
            hit_window_scale=float(self.get_parameter("fire_control.hit_window_scale").value),
            pitch_window_rad=float(self.get_parameter("fire_control.pitch_window_rad").value),
            max_effective_range_m=float(self.get_parameter("ballistics.max_effective_range_m").value),
            yaw_zero_bias_rad=float(self.get_parameter("geometry.yaw_zero_bias_rad").value),
            pitch_zero_bias_rad=float(self.get_parameter("geometry.pitch_zero_bias_rad").value),
            command_deadband_rad=float(self.get_parameter("fire_control.command_deadband_rad").value),
            armor_pitch_rad=armor_pitch,
            default_patrol_scan_speed_rad_s=self._default_patrol_scan_speed_rad_s,
            patrol_pitch_rad=float(self.get_parameter("fire_control.patrol_pitch_rad").value),
            hurt_pitch_rad=float(self.get_parameter("fire_control.hurt_pitch_rad").value),
            min_tracked_frames=int(self.get_parameter("fire_control.min_tracked_frames").value),
            max_fire_lost_sec=float(self.get_parameter("fire_control.max_fire_lost_sec").value),
        )

        self.monitor = WebDebugMonitor(
            enable=bool(self.get_parameter("web_monitor.enable").value),
            host=str(self.get_parameter("web_monitor.host").value),
            port=int(self.get_parameter("web_monitor.port").value),
            jpeg_quality=int(self.get_parameter("web_monitor.jpeg_quality").value),
        )
        self.monitor.start()

        # 运行时状态缓存
        self._imu_quat = [0.0, 0.0, 0.0, 1.0]
        self._current_yaw_rad = 0.0
        self._current_pitch_rad = 0.0
        self._directive = VisionCtrlDirective(scan_speed_rad_s=self._default_patrol_scan_speed_rad_s)
        self._last_frame_mono: Optional[float] = None
        self._last_frame_stamp: Optional[float] = None
        self._fps_ema = 0.0

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        gimbal_cmd_topic = str(self.get_parameter("topics.gimbal_cmd").value)
        target_topic = str(self.get_parameter("topics.target").value)
        gimbal_state_topic = str(self.get_parameter("topics.gimbal_state").value)
        vision_ctrl_topic = str(self.get_parameter("topics.vision_ctrl").value)
        image_raw_topic = str(self.get_parameter("topics.image_raw").value)

        self._cmd_pub = self.create_publisher(GimbalCmd, gimbal_cmd_topic, sensor_qos)
        self._target_pub = self.create_publisher(ArmorTarget, target_topic, 10)

        self.create_subscription(GimbalState, gimbal_state_topic, self._on_gimbal_state, sensor_qos)
        self.create_subscription(SentryVisionCtrl, vision_ctrl_topic, self._on_vision_ctrl, 10)
        self.create_subscription(Image, image_raw_topic, self._on_image, sensor_qos)

        self.get_logger().info(
            f"AutoaimNode ready | detector={self.detector.active_backend} | tracker={self._tracker_type} | "
            f"v0={self.projectile.bullet_speed_mps:.1f}m/s"
        )

    def _on_gimbal_state(self, msg: GimbalState) -> None:
        if msg.robot_color in (GimbalState.COLOR_RED, GimbalState.COLOR_BLUE):
            self._self_color_id = int(msg.robot_color)
        self._imu_quat = [float(v) for v in msg.imu_quat]
        self._current_yaw_rad = float(msg.yaw_imu_rad)
        self._current_pitch_rad = float(msg.pitch_imu_rad)
        self.projectile.update_measured_speed(float(msg.bullet_speed_mps))

    def _on_vision_ctrl(self, msg: SentryVisionCtrl) -> None:
        raw_scan_speed = float(msg.scan_speed_rad_s)
        scan_speed = (
            raw_scan_speed
            if abs(raw_scan_speed) > 1e-6
            else self._default_patrol_scan_speed_rad_s
        )
        self._directive = VisionCtrlDirective(
            force_ceasefire=bool(msg.force_ceasefire),
            enable_scan=bool(msg.enable_scan),
            scan_center_yaw_rad=float(msg.scan_center_yaw_rad),
            scan_amplitude_rad=float(msg.scan_amplitude_rad),
            scan_speed_rad_s=scan_speed,
            force_turn_to_hurt=bool(msg.force_turn_to_hurt),
            hurt_target_yaw_rad=float(msg.hurt_target_yaw_rad),
            max_fire_rate_hz=int(msg.max_fire_rate_hz),
        )

    def _compute_frame_dt(self, msg: Image, now_mono: float) -> float:
        """优先采用有效的图像 Header 时间戳差值计算 dt，时间戳为 0 或跳变异常时回退 perf_counter。"""
        mono_dt = 0.01 if self._last_frame_mono is None else (now_mono - self._last_frame_mono)
        self._last_frame_mono = now_mono

        stamp_sec = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        if math.isfinite(stamp_sec) and stamp_sec > 0.0:
            if self._last_frame_stamp is None:
                raw_dt = mono_dt
            else:
                stamp_dt = stamp_sec - self._last_frame_stamp
                if math.isfinite(stamp_dt) and 0.0 < stamp_dt <= 5.0:
                    raw_dt = stamp_dt
                else:
                    raw_dt = mono_dt
            self._last_frame_stamp = stamp_sec
        else:
            self._last_frame_stamp = None
            raw_dt = mono_dt

        return min(0.2, max(1e-4, raw_dt))

    def _on_image(self, msg: Image) -> None:
        t0 = time.perf_counter()
        dt = self._compute_frame_dt(msg, t0)
        inst_fps = 1.0 / dt
        self._fps_ema = inst_fps if self._fps_ema <= 0.0 else (0.9 * self._fps_ema + 0.1 * inst_fps)

        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        enemy_color_id = 2 if self._self_color_id == 1 else 1

        detections = self.detector.detect(frame, enemy_color_id=enemy_color_id)

        # 选择距画面中心最近的高优先级目标做四点 IPPE PnP
        img_center = np.array([msg.width * 0.5, msg.height * 0.5], dtype=np.float64)
        best_det = None
        best_pose: Optional[ArmorPose3D] = None
        best_score = float("inf")

        for det in detections:
            pose = self.pose_solver.solve(det.corners_px, self._imu_quat)
            if pose is None:
                continue
            px_dist = float(np.linalg.norm(det.center_px - img_center))
            score = px_dist + self._distance_weight * pose.distance_m
            if score < best_score:
                best_score = score
                best_det = det
                best_pose = pose

        # 更新 3D 状态跟踪器并计算弹道火控输出
        if self._tracker_type == "kalman_cv":
            self.kf_cv.update(best_pose.pos_world_m if best_pose is not None else None, dt)
            out = self.aim_solver.solve_cv(
                self.kf_cv, self._current_yaw_rad, self._current_pitch_rad, t0, self._directive
            )
            center_world = self.kf_cv.position
            vel_world = self.kf_cv.velocity
            omega = 0.0
            radius = 0.0
        else:
            self.ekf.update(
                best_pose.pos_world_m if best_pose is not None else None,
                best_pose.armor_yaw_world_rad if best_pose is not None else None,
                dt,
                target_id=(best_det.robot_id if best_det is not None else 3),
            )
            out = self.aim_solver.solve_ekf(
                self.ekf, self._current_yaw_rad, self._current_pitch_rad, t0, self._directive
            )
            center_world = self.ekf.center_position
            vel_world = self.ekf.center_velocity
            omega = self.ekf.v_yaw_rad_s
            radius = self.ekf.radius_m

        now_ros = self.get_clock().now().to_msg()
        target_id = best_det.robot_id if best_det is not None else (self.ekf.target_id if out.tracking else 0)

        # 1. 发布云台控制消息 GimbalCmd
        cmd_msg = GimbalCmd()
        cmd_msg.header.stamp = now_ros
        cmd_msg.header.frame_id = self._world_frame_id
        cmd_msg.mode = int(out.mode)
        cmd_msg.yaw_target_rad = float(out.yaw_target_rad)
        cmd_msg.pitch_target_rad = float(out.pitch_target_rad)
        cmd_msg.yaw_vel_ff_rad_s = float(out.yaw_vel_ff_rad_s)
        cmd_msg.pitch_vel_ff_rad_s = float(out.pitch_vel_ff_rad_s)
        cmd_msg.fire = int(out.fire)
        cmd_msg.target_id = int(target_id)
        cmd_msg.target_distance_m = float(out.distance_m)
        cmd_msg.source_timestamp = float(t0)
        self._cmd_pub.publish(cmd_msg)

        # 2. 发布跨网线敌情状态消息 ArmorTarget (供 Nano-B 行为树决策读取)
        tgt_msg = ArmorTarget()
        tgt_msg.header.stamp = now_ros
        tgt_msg.header.frame_id = self._world_frame_id
        tgt_msg.locked = bool(out.tracking)
        tgt_msg.target_id = int(target_id)
        tgt_msg.armor_color = int(enemy_color_id)
        if out.tracking:
            tgt_msg.position_world.x = float(center_world[0])
            tgt_msg.position_world.y = float(center_world[1])
            tgt_msg.position_world.z = float(center_world[2])
            tgt_msg.velocity_world.x = float(vel_world[0])
            tgt_msg.velocity_world.y = float(vel_world[1])
            tgt_msg.velocity_world.z = float(vel_world[2])
            tgt_msg.target_v_yaw_rad_s = float(omega)
            tgt_msg.radius_m = float(radius)
            tgt_msg.distance_m = float(out.distance_m)
            tgt_msg.confidence = (
                float(best_det.confidence) if best_det is not None else self._coasting_confidence
            )
        self._target_pub.publish(tgt_msg)

        # 3. 可选渲染 Web Monitor 调试流
        if self.monitor.enable:
            c_px = (
                self.pose_solver.project_world_point_to_pixel(center_world, self._imu_quat)
                if out.tracking
                else None
            )
            a_px = (
                self.pose_solver.project_world_point_to_pixel(out.aim_point_world_m, self._imu_quat)
                if out.aim_point_world_m is not None
                else None
            )
            self.monitor.render_and_push(
                bgr_frame=frame,
                detections=detections,
                center_px=c_px,
                aim_px=a_px,
                distance_m=out.distance_m,
                omega_rad_s=omega,
                bullet_speed_mps=self.projectile.bullet_speed_mps,
                fire=out.fire,
                fps=self._fps_ema,
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AutoaimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
