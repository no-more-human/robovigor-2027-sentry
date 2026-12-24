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

【本次优化要点】
  1. IMU 四元数按图像 header 时间戳做 SLERP 时间对齐，不再拿“当前最新”姿态解算旧图；
     多线程执行器让 200Hz 云台回调不被检测推理阻塞；
  2. 检测关联从“画面中心最近”改为“EKF 预测装甲板位置马氏/欧氏最近”，
     防止画面中心出现另一台车时把旧滤波器带偏；
  3. 实测 state_age = 图像时间戳 → 当前 ROS 时间，显式传给火控做超前补偿；
  4. 滤波器传入 PnP 测距与重投影误差，R 在线自适应；
  5. KF 的 q/r/gate 参数全部从 YAML 注入，不再只传 max_lost_sec；
  6. ArmorTarget 补齐 target_yaw_rad，locked/confidence 随丢帧衰减；
  7. Web Monitor 增加 σ、NIS、IMU/图像时间差、拒收次数，便于现场定位。
================================================================================
"""
import math
import os
from pathlib import Path
import threading
import time
from typing import List, Optional, Tuple

import numpy as np
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from rv_autoaim.ballistics.projectile_solver import ProjectileSolver
from rv_autoaim.detectors.base_detector import ArmorDetection
from rv_autoaim.detectors.yolo_detector import YoloArmorDetector
from rv_autoaim.image_encoding import decode_image_to_bgr
from rv_autoaim.monitor.web_monitor import WebDebugMonitor
from rv_autoaim.pnp.pose_solver import ArmorPose3D, ArmorPoseSolver, slerp_quat, wrap_pi
from rv_autoaim.solver.aim_and_fire_solver import TraditionalAimSolver, VisionCtrlDirective
from rv_autoaim.trackers.kalman_cv import KalmanCV3D
from rv_autoaim.trackers.robot_ekf import RobotSpinEKF, wrap_rad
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

    _MAX_FRAME_DT_SEC = 0.2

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

        self.declare_parameter("camera.direct_capture", False)
        self.declare_parameter("camera.serial_number", "")
        self.declare_parameter("camera.width", 1280)
        self.declare_parameter("camera.height", 1024)
        self.declare_parameter("camera.fps", 200.0)
        self.declare_parameter("camera.exposure_us", 2500.0)
        self.declare_parameter("camera.gain_db", 10.0)
        self.declare_parameter("camera.wb_red", 1.52)
        self.declare_parameter("camera.wb_green", 1.00)
        self.declare_parameter("camera.wb_blue", 1.38)
        self.declare_parameter("camera.rotate_180", False)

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
        self.declare_parameter("tracker.odd_radius_ratio", 1.0)
        self.declare_parameter("tracker.min_radius_m", 0.18)
        self.declare_parameter("tracker.max_radius_m", 0.36)
        self.declare_parameter("tracker.q_pos", 0.05)
        self.declare_parameter("tracker.q_vel", 8.0)
        self.declare_parameter("tracker.q_yaw", 0.08)
        self.declare_parameter("tracker.q_vyaw", 60.0)
        self.declare_parameter("tracker.q_radius", 0.001)
        self.declare_parameter("tracker.r_xyz", 0.0025)
        self.declare_parameter("tracker.r_yaw", 0.02)
        self.declare_parameter("tracker.gate_chi2", 18.47)
        self.declare_parameter("tracker.kf_gate_chi2", 16.27)
        self.declare_parameter("tracker.reject_reset_count", 5)
        self.declare_parameter("tracker.adaptive_q", True)
        self.declare_parameter("tracker.q_scale_min", 1.0)
        self.declare_parameter("tracker.q_scale_max", 4.0)
        self.declare_parameter("tracker.max_yaw_rate_rad_s", 18.0)
        self.declare_parameter("tracker.r_pixel_sigma_px", 1.0)
        self.declare_parameter("tracker.r_xyz_max", 0.0625)
        self.declare_parameter("tracker.r_yaw_max", 0.36)
        self.declare_parameter("tracker.target_id_confirm_frames", 2)
        self.declare_parameter("tracker.assoc_gate_m", 0.85)
        self.declare_parameter("tracker.assoc_yaw_weight_m_per_rad", 0.15)
        self.declare_parameter("tracker.distance_weight", 60.0)
        self.declare_parameter("tracker.coasting_confidence", 0.6)

        self.declare_parameter("ballistics.bullet_speed_default_mps", 23.5)
        self.declare_parameter("ballistics.bullet_speed_min_mps", 16.0)
        self.declare_parameter("ballistics.bullet_speed_max_mps", 24.8)
        self.declare_parameter("ballistics.air_drag_coeff", 0.019)
        self.declare_parameter("ballistics.gravity_mps2", 9.80665)
        self.declare_parameter("ballistics.min_effective_normal_mps", 12.0)
        self.declare_parameter("ballistics.max_effective_range_m", 7.5)

        self.declare_parameter("fire_control.pipeline_latency_sec", 0.010)
        self.declare_parameter("fire_control.anti_top_omega_thresh_rad_s", 2.2)
        self.declare_parameter("fire_control.max_orient_angle_rad", 0.65)
        self.declare_parameter("fire_control.hit_window_scale", 0.75)
        self.declare_parameter("fire_control.pitch_window_rad", 0.030)
        self.declare_parameter("fire_control.pitch_margin_rad", 0.003)
        self.declare_parameter("fire_control.command_deadband_rad", 0.0)
        self.declare_parameter("fire_control.default_patrol_scan_speed_rad_s", 1.4)
        self.declare_parameter("fire_control.patrol_pitch_rad", -0.06)
        self.declare_parameter("fire_control.hurt_pitch_rad", -0.05)
        self.declare_parameter("fire_control.min_tracked_frames", 2)
        self.declare_parameter("fire_control.max_fire_lost_sec", 0.05)
        self.declare_parameter("fire_control.gimbal_timeout_sec", 0.10)
        self.declare_parameter("fire_control.max_state_age_sec", 0.20)
        self.declare_parameter("fire_control.min_fire_interval_sec", 0.11)
        self.declare_parameter("fire_control.fire_window_frames", 2)
        self.declare_parameter("fire_control.max_yaw_sigma_rad", 0.12)
        self.declare_parameter("fire_control.max_aim_sigma_m", 0.12)
        self.declare_parameter("fire_control.plate_switch_hysteresis_rad", 0.10)
        self.declare_parameter("fire_control.spin_mode_hysteresis_rad_s", 0.25)
        self.declare_parameter("fire_control.max_yaw_rate_ff_rad_s", 20.0)
        self.declare_parameter("fire_control.use_gimbal_velocity_prediction", True)

        self.declare_parameter("web_monitor.enable", False)
        self.declare_parameter("web_monitor.host", "0.0.0.0")
        self.declare_parameter("web_monitor.port", 5000)
        self.declare_parameter("web_monitor.jpeg_quality", 75)

        default_self = str(self.get_parameter("default_self_color").value).lower()
        self._self_color_id = 1 if default_self == "red" else 2
        self._tracker_type = str(self.get_parameter("tracker.type").value).lower()
        if self._tracker_type not in ("robot_ekf", "kalman_cv"):
            self.get_logger().warn(
                f"未知 tracker.type={self._tracker_type!r}，回退到 robot_ekf"
            )
            self._tracker_type = "robot_ekf"

        self._world_frame_id = str(self.get_parameter("world_frame_id").value)
        self._distance_weight = float(self.get_parameter("tracker.distance_weight").value)
        self._coasting_confidence = float(self.get_parameter("tracker.coasting_confidence").value)
        self._assoc_gate_m = float(self.get_parameter("tracker.assoc_gate_m").value)
        self._assoc_yaw_weight = float(
            self.get_parameter("tracker.assoc_yaw_weight_m_per_rad").value
        )
        self._default_patrol_scan_speed_rad_s = float(
            self.get_parameter("fire_control.default_patrol_scan_speed_rad_s").value
        )
        self._gimbal_timeout_sec = float(
            self.get_parameter("fire_control.gimbal_timeout_sec").value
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
        camera_matrix = (
            np.asarray(self.get_parameter("geometry.camera_matrix").value, dtype=np.float64)
            .reshape(3, 3)
        )
        self._camera_matrix = camera_matrix
        self._focal_length_px = float(camera_matrix[0, 0])

        self.pose_solver = ArmorPoseSolver(
            camera_matrix=camera_matrix,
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
            odd_radius_ratio=float(self.get_parameter("tracker.odd_radius_ratio").value),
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
            gate_chi2=float(self.get_parameter("tracker.gate_chi2").value),
            reject_reset_count=int(self.get_parameter("tracker.reject_reset_count").value),
            adaptive_q=bool(self.get_parameter("tracker.adaptive_q").value),
            q_scale_min=float(self.get_parameter("tracker.q_scale_min").value),
            q_scale_max=float(self.get_parameter("tracker.q_scale_max").value),
            max_yaw_rate_rad_s=float(self.get_parameter("tracker.max_yaw_rate_rad_s").value),
            r_pixel_sigma_px=float(self.get_parameter("tracker.r_pixel_sigma_px").value),
            focal_length_px=self._focal_length_px,
            armor_width_m=armor_w,
            r_xyz_max=float(self.get_parameter("tracker.r_xyz_max").value),
            r_yaw_max=float(self.get_parameter("tracker.r_yaw_max").value),
            target_id_confirm_frames=int(
                self.get_parameter("tracker.target_id_confirm_frames").value
            ),
        )
        self.kf_cv = KalmanCV3D(
            q_pos=float(self.get_parameter("tracker.q_pos").value),
            q_vel=float(self.get_parameter("tracker.q_vel").value),
            r_xyz=float(self.get_parameter("tracker.r_xyz").value),
            max_lost_sec=max_lost,
            gate_chi2=float(self.get_parameter("tracker.kf_gate_chi2").value),
            reject_reset_count=int(self.get_parameter("tracker.reject_reset_count").value),
            adaptive_q=bool(self.get_parameter("tracker.adaptive_q").value),
            q_scale_min=float(self.get_parameter("tracker.q_scale_min").value),
            q_scale_max=float(self.get_parameter("tracker.q_scale_max").value),
            r_pixel_sigma_px=float(self.get_parameter("tracker.r_pixel_sigma_px").value),
            focal_length_px=self._focal_length_px,
            armor_width_m=armor_w,
            r_xyz_max=float(self.get_parameter("tracker.r_xyz_max").value),
        )

        self.projectile = ProjectileSolver(
            bullet_speed_default_mps=float(self.get_parameter("ballistics.bullet_speed_default_mps").value),
            bullet_speed_min_mps=float(self.get_parameter("ballistics.bullet_speed_min_mps").value),
            bullet_speed_max_mps=float(self.get_parameter("ballistics.bullet_speed_max_mps").value),
            air_drag_coeff=float(self.get_parameter("ballistics.air_drag_coeff").value),
            gravity_mps2=float(self.get_parameter("ballistics.gravity_mps2").value),
            muzzle_in_gimbal_flu_m=self.get_parameter("geometry.muzzle_in_gimbal_flu_m").value,
            min_effective_normal_mps=float(
                self.get_parameter("ballistics.min_effective_normal_mps").value
            ),
        )

        self.aim_solver = TraditionalAimSolver(
            projectile_solver=self.projectile,
            small_armor_width_m=armor_w,
            small_armor_height_m=armor_h,
            pipeline_latency_sec=float(self.get_parameter("fire_control.pipeline_latency_sec").value),
            anti_top_omega_thresh_rad_s=float(
                self.get_parameter("fire_control.anti_top_omega_thresh_rad_s").value
            ),
            max_orient_angle_rad=float(self.get_parameter("fire_control.max_orient_angle_rad").value),
            hit_window_scale=float(self.get_parameter("fire_control.hit_window_scale").value),
            pitch_window_rad=float(self.get_parameter("fire_control.pitch_window_rad").value),
            pitch_margin_rad=float(self.get_parameter("fire_control.pitch_margin_rad").value),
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
            max_state_age_sec=float(self.get_parameter("fire_control.max_state_age_sec").value),
            min_fire_interval_sec=float(
                self.get_parameter("fire_control.min_fire_interval_sec").value
            ),
            fire_window_frames=int(self.get_parameter("fire_control.fire_window_frames").value),
            max_yaw_sigma_rad=float(self.get_parameter("fire_control.max_yaw_sigma_rad").value),
            max_aim_sigma_m=float(self.get_parameter("fire_control.max_aim_sigma_m").value),
            plate_switch_hysteresis_rad=float(
                self.get_parameter("fire_control.plate_switch_hysteresis_rad").value
            ),
            spin_mode_hysteresis_rad_s=float(
                self.get_parameter("fire_control.spin_mode_hysteresis_rad_s").value
            ),
            max_yaw_rate_ff_rad_s=float(
                self.get_parameter("fire_control.max_yaw_rate_ff_rad_s").value
            ),
            use_gimbal_velocity_prediction=bool(
                self.get_parameter("fire_control.use_gimbal_velocity_prediction").value
            ),
        )

        self.monitor = WebDebugMonitor(
            enable=bool(self.get_parameter("web_monitor.enable").value),
            host=str(self.get_parameter("web_monitor.host").value),
            port=int(self.get_parameter("web_monitor.port").value),
            jpeg_quality=int(self.get_parameter("web_monitor.jpeg_quality").value),
        )
        self.monitor.start()

        # 运行时状态缓存
        self._imu_lock = threading.Lock()
        self._directive_lock = threading.Lock()
        self._imu_buffer: List[Tuple[float, np.ndarray]] = []
        self._latest_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._latest_imu_stamp = 0.0
        # 火控只消费同一条 GimbalState 消息的快照，避免多线程下 yaw/pitch/角速度
        # 分别被不同回调更新，导致“半新半旧”的云台状态进入开火许可。
        self._gimbal_snapshot = (
            0.0,
            self._latest_quat.copy(),
            0.0,
            0.0,
            0.0,
            0.0,
        )
        self._gimbal_attitude_valid = False
        self._last_imu_age_sec = 0.0
        self._last_state_age_sec = 0.0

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

        # 图像回调串行化（保护 EKF），云台回调可并发执行（200Hz 不被推理阻塞）
        self._image_cb_group = MutuallyExclusiveCallbackGroup()
        self._imu_cb_group = ReentrantCallbackGroup()
        self.create_subscription(
            GimbalState,
            gimbal_state_topic,
            self._on_gimbal_state,
            sensor_qos,
            callback_group=self._imu_cb_group,
        )
        self.create_subscription(SentryVisionCtrl, vision_ctrl_topic, self._on_vision_ctrl, 10)

        self._direct_capture = bool(self.get_parameter("camera.direct_capture").value)
        self._camera_driver = None
        self._capture_stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None

        if self._direct_capture:
            from rv_camera.galaxy_driver import GalaxyCameraDriver

            self._camera_driver = GalaxyCameraDriver(
                logger=self.get_logger(),
                serial_number=str(self.get_parameter("camera.serial_number").value),
                width=int(self.get_parameter("camera.width").value),
                height=int(self.get_parameter("camera.height").value),
                fps=float(self.get_parameter("camera.fps").value),
                exposure_us=float(self.get_parameter("camera.exposure_us").value),
                gain_db=float(self.get_parameter("camera.gain_db").value),
                wb_rgb=(
                    float(self.get_parameter("camera.wb_red").value),
                    float(self.get_parameter("camera.wb_green").value),
                    float(self.get_parameter("camera.wb_blue").value),
                ),
                rotate_180=bool(self.get_parameter("camera.rotate_180").value),
            )
            self._camera_driver.start()
            self._capture_thread = threading.Thread(
                target=self._direct_capture_loop,
                name="autoaim_direct_capture",
                daemon=True,
            )
            self._capture_thread.start()
            capture_mode = "direct_galaxy"
        else:
            self._topic_condition = threading.Condition()
            self._pending_image = None
            self._topic_stamp = None
            self._topic_gap = False
            self.create_subscription(
                Image,
                image_raw_topic,
                self._on_image,
                sensor_qos,
                callback_group=self._image_cb_group,
            )
            self._capture_thread = threading.Thread(
                target=self._topic_capture_loop, name="autoaim_topic_capture", daemon=True
            )
            self._capture_thread.start()
            capture_mode = f"topic({image_raw_topic})"

        self.get_logger().info(
            f"AutoaimNode process started | capture={capture_mode} | detector={self.detector.active_backend} | "
            f"tracker={self._tracker_type} | v0={self.projectile.bullet_speed_mps:.1f}m/s | "
            f"f={self._focal_length_px:.1f}px"
        )

    # ------------------------------------------------------------------
    # 传感器输入
    # ------------------------------------------------------------------
    @staticmethod
    def _stamp_to_sec(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def _on_gimbal_state(self, msg: GimbalState) -> None:
        if msg.robot_color in (GimbalState.COLOR_RED, GimbalState.COLOR_BLUE):
            self._self_color_id = int(msg.robot_color)

        quat = np.asarray([float(v) for v in msg.imu_quat], dtype=np.float64).reshape(4)
        norm = float(np.linalg.norm(quat))
        if not np.all(np.isfinite(quat)) or norm < 1e-9:
            # 全零/NaN/极小四元数表示姿态不可用：立即撤销控制许可，不用单位姿态
            # 装作有效样本，也不刷新快照时间戳；后续有效样本再恢复。
            with self._imu_lock:
                self._gimbal_attitude_valid = False
            return
        quat = quat / norm

        stamp = self._stamp_to_sec(msg.header.stamp)
        if not math.isfinite(stamp) or stamp <= 0.0:
            stamp = self.get_clock().now().nanoseconds * 1e-9

        with self._imu_lock:
            accepted = False
            if self._imu_buffer and stamp < self._imu_buffer[-1][0]:
                # 乱序旧包直接丢弃，避免把时间轴拉回过去
                pass
            else:
                if self._imu_buffer and abs(stamp - self._imu_buffer[-1][0]) < 1e-9:
                    self._imu_buffer[-1] = (stamp, quat)
                else:
                    self._imu_buffer.append((stamp, quat))
                if len(self._imu_buffer) > 256:
                    del self._imu_buffer[:-256]
                self._latest_quat = quat
                self._latest_imu_stamp = stamp
                self._gimbal_snapshot = (
                    stamp,
                    quat.copy(),
                    float(msg.yaw_imu_rad),
                    float(msg.pitch_imu_rad),
                    float(msg.yaw_vel_rad_s),
                    float(msg.pitch_vel_rad_s),
                )
                self._gimbal_attitude_valid = True
                accepted = True

        if accepted:
            self.projectile.update_measured_speed(float(msg.bullet_speed_mps))

    def _read_gimbal_snapshot(
        self,
    ) -> Tuple[float, np.ndarray, float, float, float, float, bool]:
        """读取同一条 GimbalState 的一致性快照及姿态有效性。"""
        with self._imu_lock:
            stamp, quat, yaw, pitch, yaw_vel, pitch_vel = self._gimbal_snapshot
            return (
                stamp,
                quat.copy(),
                yaw,
                pitch,
                yaw_vel,
                pitch_vel,
                bool(self._gimbal_attitude_valid),
            )

    def _quat_at(self, stamp_sec: float) -> Tuple[np.ndarray, float, bool]:
        """按图像时间戳插值云台姿态；返回 (quat_xyzw, 时间差绝对值 s, 姿态是否有效)。"""
        with self._imu_lock:
            buf = list(self._imu_buffer)
            latest = self._latest_quat.copy()

        if not buf:
            return latest, 0.0, False
        if not math.isfinite(stamp_sec) or stamp_sec <= 0.0:
            return latest, 0.0, True
        if stamp_sec <= buf[0][0]:
            return buf[0][1].copy(), float(buf[0][0] - stamp_sec), True
        if stamp_sec >= buf[-1][0]:
            return buf[-1][1].copy(), float(stamp_sec - buf[-1][0]), True

        lo, hi = 0, len(buf) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if buf[mid][0] <= stamp_sec:
                lo = mid
            else:
                hi = mid
        t0, q0 = buf[lo]
        t1, q1 = buf[hi]
        if t1 - t0 <= 1e-9:
            return q1.copy(), 0.0, True
        alpha = (stamp_sec - t0) / (t1 - t0)
        return slerp_quat(q0, q1, alpha), 0.5 * float(t1 - t0), True

    def _on_vision_ctrl(self, msg: SentryVisionCtrl) -> None:
        raw_scan_speed = float(msg.scan_speed_rad_s)
        scan_speed = (
            raw_scan_speed
            if abs(raw_scan_speed) > 1e-6
            else self._default_patrol_scan_speed_rad_s
        )
        directive = VisionCtrlDirective(
            force_ceasefire=bool(msg.force_ceasefire),
            enable_scan=bool(msg.enable_scan),
            scan_center_yaw_rad=float(msg.scan_center_yaw_rad),
            scan_amplitude_rad=float(msg.scan_amplitude_rad),
            scan_speed_rad_s=scan_speed,
            force_turn_to_hurt=bool(msg.force_turn_to_hurt),
            hurt_target_yaw_rad=float(msg.hurt_target_yaw_rad),
            max_fire_rate_hz=int(msg.max_fire_rate_hz),
        )
        with self._directive_lock:
            self._directive = directive

    def _compute_frame_dt(self, stamp_sec: float, now_mono: float) -> float:
        """优先采用有效的图像时间戳差值计算 dt，时间戳为 0 或跳变异常时回退 perf_counter。"""
        mono_dt = 0.01 if self._last_frame_mono is None else (now_mono - self._last_frame_mono)
        self._last_frame_mono = now_mono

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

        return min(self._MAX_FRAME_DT_SEC, max(1e-4, raw_dt))

    # ------------------------------------------------------------------
    # 目标关联
    # ------------------------------------------------------------------
    def _build_pose_candidates(
        self, detections: List[ArmorDetection], imu_quat: np.ndarray
    ) -> List[Tuple[ArmorDetection, ArmorPose3D]]:
        yaw_prior: Optional[float] = None
        yaw_period = 0.0
        yaw_weight = 0.0
        if self._tracker_type != "kalman_cv" and self.ekf.initialized:
            yaw_prior = self.ekf.reference_yaw_rad
            yaw_period = 2.0 * math.pi / float(self.ekf.armor_num)
            yaw_weight = 12.0  # px/rad：与重投影误差同量级，避免压过几何残差

        candidates: List[Tuple[ArmorDetection, ArmorPose3D]] = []
        for det in detections:
            pose = self.pose_solver.solve(
                det.corners_px,
                imu_quat,
                yaw_prior_rad=yaw_prior,
                yaw_prior_period_rad=yaw_period,
                yaw_prior_weight=yaw_weight,
            )
            if pose is not None:
                candidates.append((det, pose))
        return candidates

    @staticmethod
    def _fallback_score(det: ArmorDetection, pose: ArmorPose3D, img_center: np.ndarray, dist_weight: float) -> float:
        px_dist = float(np.linalg.norm(det.center_px - img_center))
        return px_dist + dist_weight * pose.distance_m

    def _select_candidate(
        self,
        candidates: List[Tuple[ArmorDetection, ArmorPose3D]],
        img_center: np.ndarray,
    ) -> Tuple[Optional[ArmorDetection], Optional[ArmorPose3D]]:
        """优先关联到当前滤波预测位置；丢失一段时间后才允许换新目标。"""
        if not candidates:
            return None, None

        if self._tracker_type == "kalman_cv":
            if self.kf_cv.initialized:
                pred = self.kf_cv.predict_position_ahead(0.0)
                best = None
                best_assoc = float("inf")
                for det, pose in candidates:
                    assoc = float(np.linalg.norm(pose.pos_world_m - pred))
                    if assoc < best_assoc:
                        best_assoc = assoc
                        best = (det, pose)
                if best is not None and best_assoc <= self._assoc_gate_m:
                    return best
                if self.kf_cv.lost_sec < 0.05:
                    return None, None
        else:
            if self.ekf.initialized:
                plates = self.ekf.predict_armors_at(0.0)
                current_id = int(self.ekf.target_id)
                best_same = None
                best_same_assoc = float("inf")
                best_new = None
                best_new_score = float("inf")
                for det, pose in candidates:
                    if int(det.robot_id) == current_id:
                        assoc = float("inf")
                        for plate in plates:
                            d_xyz = float(np.linalg.norm(pose.pos_world_m - plate.pos_world_m))
                            d_yaw = abs(wrap_pi(pose.armor_yaw_world_rad - plate.yaw_world_rad))
                            assoc = min(assoc, d_xyz + self._assoc_yaw_weight * d_yaw)
                        if assoc < best_same_assoc:
                            best_same_assoc = assoc
                            best_same = (det, pose)
                    score = self._fallback_score(det, pose, img_center, self._distance_weight)
                    if score < best_new_score:
                        best_new_score = score
                        best_new = (det, pose)

                if best_same is not None and best_same_assoc <= self._assoc_gate_m:
                    return best_same
                # 旧目标连续缺失超过 ~2 帧，才允许锁定新目标；否则先惯性滑行
                if best_new is not None and self.ekf.lost_sec >= 0.05:
                    return best_new
                return None, None

        # 尚未初始化 / 已超时重置：按画面中心 + 距离优先搜索
        best = min(
            candidates,
            key=lambda item: self._fallback_score(
                item[0], item[1], img_center, self._distance_weight
            ),
        )
        return best

    def _tracker_lost_sec(self) -> float:
        if self._tracker_type == "kalman_cv":
            return float(self.kf_cv.lost_sec)
        return float(self.ekf.lost_sec)

    def _tracker_center_sigma(self) -> float:
        if self._tracker_type == "kalman_cv":
            return float(self.kf_cv.center_sigma_at(0.0))
        return float(self.ekf.center_sigma_at(0.0))

    def _tracker_diagnostics(self) -> Tuple[float, int]:
        if self._tracker_type == "kalman_cv":
            return float(self.kf_cv.last_nis), int(self.kf_cv.rejected_measurements)
        return float(self.ekf.last_nis), int(self.ekf.rejected_measurements)

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def _estimate_state_age_sec(self, image_stamp_sec: float) -> float:
        """按当前 ROS 时钟估算“图像采集 → 当前时刻”的真实年龄（s）。

        必须在检测 + PnP + 关联/跟踪器更新之后调用；否则 Nano 上十几到几十毫秒的
        推理耗时不会被火控的超前量补偿，运动目标会打提前量不足。

        这里只负责返回真实正年龄：即使年龄很大也不能回退为 0（否则火控会误以为
        图像新鲜）。`solve_ekf()` / `solve_cv()` 会按 `max_state_age_sec` 统一限幅；
        “过期图像是否丢帧/停火”属于独立的策略决策，本方法不擅自处理。
        """
        now_ros_sec = self.get_clock().now().nanoseconds * 1e-9
        if image_stamp_sec > 0.0 and (now_ros_sec - image_stamp_sec) >= 0.0:
            return float(now_ros_sec - image_stamp_sec)
        return 0.0

    def _publish_safe_stop(
        self,
        fallback_time_sec: float,
        yaw_rad: float,
        pitch_rad: float,
        reason: str,
    ) -> None:
        """云台状态不可用时发布安全停机命令：fire=0、速度前馈=0、不锁定目标。"""
        now_ros = self.get_clock().now().to_msg()
        self.get_logger().warn(
            f"autoaim safe stop: {reason}",
            throttle_duration_sec=1.0,
        )

        cmd_msg = GimbalCmd()
        cmd_msg.header.stamp = now_ros
        cmd_msg.header.frame_id = self._world_frame_id
        cmd_msg.mode = int(GimbalCmd.MODE_HOLD_OR_SCAN)
        cmd_msg.yaw_target_rad = float(yaw_rad)
        cmd_msg.pitch_target_rad = float(pitch_rad)
        cmd_msg.yaw_vel_ff_rad_s = 0.0
        cmd_msg.pitch_vel_ff_rad_s = 0.0
        cmd_msg.fire = int(GimbalCmd.FIRE_OFF)
        cmd_msg.target_id = 0
        cmd_msg.target_distance_m = 0.0
        # 与正常发布一致：source_timestamp 使用 perf_counter 单调时钟
        cmd_msg.source_timestamp = float(fallback_time_sec)
        self._cmd_pub.publish(cmd_msg)

        tgt_msg = ArmorTarget()
        tgt_msg.header.stamp = now_ros
        tgt_msg.header.frame_id = self._world_frame_id
        tgt_msg.locked = False
        tgt_msg.target_id = 0
        tgt_msg.armor_color = int(2 if self._self_color_id == 1 else 1)
        self._target_pub.publish(tgt_msg)

    def _render_stop_monitor(
        self,
        frame: np.ndarray,
        detections,
        state_age_sec: float,
        status_text: str = "",
    ) -> None:
        """安全停机时刷新 HUD，避免 Web Monitor 继续显示上一帧的 FIRE PERMIT。"""
        if not self.monitor.enable:
            return
        nis, rejected = self._tracker_diagnostics()
        self.monitor.render_and_push(
            bgr_frame=frame,
            detections=detections,
            center_px=None,
            aim_px=None,
            distance_m=0.0,
            omega_rad_s=0.0,
            bullet_speed_mps=self.projectile.bullet_speed_mps,
            fire=0,
            fps=self._fps_ema,
            tracker_sigma_m=0.0,
            yaw_sigma_rad=0.0,
            nis=nis,
            rejected=rejected,
            imu_age_ms=self._last_imu_age_sec * 1000.0,
            state_age_ms=state_age_sec * 1000.0,
            status_text=status_text,
        )

    def _reset_after_image_gap(self) -> None:
        """断流后丢弃旧状态，恢复首帧重新建立时间基准。"""
        self.aim_solver.reset_fire_readiness()
        self.ekf.reset()
        self.kf_cv.reset()
        self._last_frame_mono = None
        self._last_frame_stamp = None

    def _direct_capture_loop(self) -> None:
        """同进程直采消费线程：从 GalaxyCameraDriver 取最新 BGR 帧并复用 _process_frame。"""
        assert self._camera_driver is not None
        while not self._capture_stop_event.is_set() and rclpy.ok():
            frame, capture_mono, gap = self._camera_driver.get_frame_with_gap()
            if gap > self._MAX_FRAME_DT_SEC and self._last_frame_mono is not None:
                self._reset_after_image_gap()
            if frame is None:
                time.sleep(0.0005)
                continue

            now_ros_sec = self.get_clock().now().nanoseconds * 1e-9
            now_mono = time.perf_counter()
            if capture_mono > 0.0:
                elapsed = max(0.0, now_mono - capture_mono)
                image_stamp_sec = max(0.0, now_ros_sec - elapsed)
            else:
                image_stamp_sec = now_ros_sec

            try:
                self._process_frame(frame, image_stamp_sec)
            except Exception as exc:
                self._stop_after_frame_error(now_mono, f"Direct capture frame processing error: {exc}")

    def _stop_after_frame_error(self, timestamp: float, reason: str) -> None:
        """处理失败打断连续观测，下一帧不得沿用失败前的就绪计数。"""
        self.aim_solver.reset_fire_readiness()
        _, _, yaw, pitch, _, _, valid = self._read_gimbal_snapshot()
        self._publish_safe_stop(timestamp, yaw if valid else 0.0, pitch if valid else 0.0, reason)

    def _on_image(self, msg: Image) -> None:
        """接收回调只记录相邻消息的连续性，不等待解码和推理。"""
        stamp = self._stamp_to_sec(msg.header.stamp)
        with self._topic_condition:
            if self._capture_stop_event.is_set():
                return
            if stamp > 0.0 and math.isfinite(stamp):
                if self._topic_stamp is not None:
                    delta = stamp - self._topic_stamp
                    if delta < 0.0 or delta > self._MAX_FRAME_DT_SEC:
                        self._topic_gap = True
                self._topic_stamp = stamp
            else:
                # 无效时间戳无法证明观测连续，保留上次有效时间供后续比较。
                self._topic_gap = True
            # 覆盖旧消息时保留断流标记，直到处理线程取走恢复后的图像。
            self._pending_image = (msg, stamp)
            self._topic_condition.notify()

    def _topic_capture_loop(self) -> None:
        while True:
            with self._topic_condition:
                self._topic_condition.wait_for(
                    lambda: self._pending_image is not None or self._capture_stop_event.is_set()
                )
                if self._capture_stop_event.is_set():
                    return
                msg, stamp = self._pending_image
                self._pending_image = None
                gap, self._topic_gap = self._topic_gap, False

            if gap:
                self._reset_after_image_gap()
            try:
                self._process_topic_image(msg, stamp)
            except Exception as exc:
                self._stop_after_frame_error(time.perf_counter(), f"Topic frame processing error: {exc}")

    def _process_topic_image(self, msg: Image, image_stamp_sec: float) -> None:
        frame = decode_image_to_bgr(
            msg.data,
            height=int(msg.height),
            width=int(msg.width),
            encoding=str(msg.encoding),
            step=int(msg.step),
        )
        if frame is None:
            # 解码失败视为本帧无有效视觉观测：推进跟踪器缺测计时、清零连续开火计数，
            # 并主动发布安全停机指令，防止 Nano-B / 串口桥沿用历史锁定状态。
            t0 = time.perf_counter()
            dt = self._compute_frame_dt(image_stamp_sec, t0)
            if self._tracker_type == "kalman_cv":
                self.kf_cv.update(None, dt)
            else:
                self.ekf.update(
                    None,
                    None,
                    dt,
                    target_id=(int(self.ekf.target_id) if self.ekf.initialized else 3),
                )
            self.aim_solver.reset_fire_readiness()
            _, _, hold_yaw, hold_pitch, _, _, gimbal_att_ok = self._read_gimbal_snapshot()
            self._publish_safe_stop(
                t0,
                hold_yaw if gimbal_att_ok else 0.0,
                hold_pitch if gimbal_att_ok else 0.0,
                f"invalid image message: encoding={msg.encoding!r}, "
                f"size={msg.width}x{msg.height}, step={msg.step}, bytes={len(msg.data)}",
            )
            if self.monitor.enable:
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                self._render_stop_monitor(
                    placeholder,
                    [],
                    self._estimate_state_age_sec(image_stamp_sec),
                    status_text=f"SAFE STOP: INVALID IMAGE ({msg.encoding} {msg.width}x{msg.height})",
                )
            return
        self._process_frame(frame, image_stamp_sec)

    def _process_frame(self, frame: np.ndarray, image_stamp_sec: float) -> None:
        t0 = time.perf_counter()
        dt = self._compute_frame_dt(image_stamp_sec, t0)
        inst_fps = 1.0 / dt
        self._fps_ema = inst_fps if self._fps_ema <= 0.0 else (0.9 * self._fps_ema + 0.1 * inst_fps)

        image_stamp = float(image_stamp_sec)

        imu_quat, imu_age, imu_valid = self._quat_at(image_stamp)
        self._last_imu_age_sec = imu_age
        if not imu_valid:
            # 帧处理开始时没有有效姿态：不能用单位姿态生成瞄准指令，只发停机输出。
            self._publish_safe_stop(t0, 0.0, 0.0, "no valid IMU attitude at frame start")
            return

        enemy_color_id = 2 if self._self_color_id == 1 else 1

        detections = self.detector.detect(frame, enemy_color_id=enemy_color_id)
        candidates = self._build_pose_candidates(detections, imu_quat)

        img_h, img_w = frame.shape[:2]
        img_center = np.array([img_w * 0.5, img_h * 0.5], dtype=np.float64)
        best_det, best_pose = self._select_candidate(candidates, img_center)

        # 更新 3D 状态跟踪器
        if self._tracker_type == "kalman_cv":
            self.kf_cv.update(
                best_pose.pos_world_m if best_pose is not None else None,
                dt,
                distance_m=best_pose.distance_m if best_pose is not None else None,
                reproj_error_px=best_pose.reproj_error_px if best_pose is not None else 0.0,
            )
        else:
            self.ekf.update(
                best_pose.pos_world_m if best_pose is not None else None,
                best_pose.armor_yaw_world_rad if best_pose is not None else None,
                dt,
                target_id=(
                    int(best_det.robot_id)
                    if best_det is not None
                    else (int(self.ekf.target_id) if self.ekf.initialized else 3)
                ),
                distance_m=best_pose.distance_m if best_pose is not None else None,
                reproj_error_px=best_pose.reproj_error_px if best_pose is not None else 0.0,
            )

        # 检测 + PnP + 跟踪器更新完成后再测图像年龄，火控才能补偿真实推理耗时
        state_age = self._estimate_state_age_sec(image_stamp)
        self._last_state_age_sec = state_age

        # 火控使用一条完整云台消息的快照（yaw/pitch/角速度同源），位姿仍用图像
        # 时间戳插值；两者通过 state_age / solve_time 对齐到同一决策时刻。
        (
            gimbal_stamp,
            _,
            gimbal_yaw_rad,
            gimbal_pitch_rad,
            gimbal_yaw_vel_rad_s,
            gimbal_pitch_vel_rad_s,
            gimbal_attitude_valid,
        ) = self._read_gimbal_snapshot()
        now_ros_sec = self.get_clock().now().nanoseconds * 1e-9
        gimbal_age_sec = (
            float(now_ros_sec - gimbal_stamp) if gimbal_stamp > 0.0 else float("inf")
        )
        gimbal_valid = (
            gimbal_attitude_valid
            and 0.0 <= gimbal_age_sec <= self._gimbal_timeout_sec
        )
        if not gimbal_valid:
            self.aim_solver.reset_fire_readiness()
            self._publish_safe_stop(
                t0,
                gimbal_yaw_rad,
                gimbal_pitch_rad,
                f"gimbal state invalid (stamp={gimbal_stamp:.3f}, age={gimbal_age_sec:.3f}s)",
            )
            self._render_stop_monitor(frame, detections, state_age)
            return

        # 停火指令与最终发布共用同一把短锁；推理/求解不在锁内。
        with self._directive_lock:
            directive = self._directive

        # 火控限频必须使用“即将求解/发布”的单调时刻，而不是推理前的 t0；
        # t0 仍用于帧间隔/FPS，避免推理耗时波动导致开火间隔被提前消耗。
        solve_time = time.perf_counter()

        # EKF 只有在本帧观测被当前轨迹真正接受时，才允许把检测 ID/置信度对外发布。
        ekf_measurement_accepted = (
            best_det is not None
            and best_pose is not None
            and self.ekf.initialized
            and int(best_det.robot_id) == int(self.ekf.target_id)
            and self.ekf.lost_sec <= 1e-9
        )

        # 计算火控输出
        if self._tracker_type == "kalman_cv":
            measurement_updated = best_pose is not None and self.kf_cv.lost_sec <= 1e-9
        else:
            measurement_updated = ekf_measurement_accepted

        if self._tracker_type == "kalman_cv":
            out = self.aim_solver.solve_cv(
                self.kf_cv,
                gimbal_yaw_rad,
                gimbal_pitch_rad,
                solve_time,
                directive,
                state_age_sec=state_age,
                current_yaw_vel_rad_s=gimbal_yaw_vel_rad_s,
                current_pitch_vel_rad_s=gimbal_pitch_vel_rad_s,
                measurement_updated=measurement_updated,
                gimbal_age_sec=gimbal_age_sec,
            )
            center_world = self.kf_cv.position
            vel_world = self.kf_cv.velocity
            omega = 0.0
            radius = 0.0
            target_yaw = 0.0
            tracker_target_id = 0
            tracker_accepted = measurement_updated
        else:
            out = self.aim_solver.solve_ekf(
                self.ekf,
                gimbal_yaw_rad,
                gimbal_pitch_rad,
                solve_time,
                directive,
                state_age_sec=state_age,
                current_yaw_vel_rad_s=gimbal_yaw_vel_rad_s,
                current_pitch_vel_rad_s=gimbal_pitch_vel_rad_s,
                measurement_updated=measurement_updated,
                gimbal_age_sec=gimbal_age_sec,
            )
            center_world = self.ekf.center_position
            vel_world = self.ekf.center_velocity
            omega = self.ekf.v_yaw_rad_s
            radius = self.ekf.mean_radius_m
            target_yaw = self.ekf.current_plate_yaw_rad if self.ekf.initialized else 0.0
            tracker_target_id = int(self.ekf.target_id) if self.ekf.initialized else 0
            tracker_accepted = measurement_updated

        now_ros = self.get_clock().now().to_msg()
        if self._tracker_type == "kalman_cv":
            target_id = int(best_det.robot_id) if (best_det is not None and out.tracking) else 0
        else:
            target_id = int(tracker_target_id) if out.tracking else 0
        lost_sec = self._tracker_lost_sec()

        # 1. 发布云台控制消息 GimbalCmd
        cmd_msg = GimbalCmd()
        cmd_msg.header.stamp = now_ros
        cmd_msg.header.frame_id = self._world_frame_id
        cmd_msg.mode = int(out.mode)
        cmd_msg.yaw_target_rad = float(out.yaw_target_rad)
        cmd_msg.pitch_target_rad = float(out.pitch_target_rad)
        cmd_msg.yaw_vel_ff_rad_s = float(out.yaw_vel_ff_rad_s)
        cmd_msg.pitch_vel_ff_rad_s = float(out.pitch_vel_ff_rad_s)
        cmd_msg.target_id = int(target_id)
        cmd_msg.target_distance_m = float(out.distance_m)
        # GimbalCmd.msg 声明为“相机采图单调时钟时间戳”，统一使用 perf_counter；
        # 图像 header 时间只在内部用于 IMU 插值/state_age。
        cmd_msg.source_timestamp = float(t0)
        # 停火状态与最终发布共享同一个短临界区：即使 SentryVisionCtrl 在求解后
        # 才到达，也不能把基于旧 directive 的 fire=1 发出去。
        #
        # 注意：这里必须检查“本次决策所用快照 A”的年龄，而不是发布瞬间最新的
        # 快照 B。B 新鲜不能证明 A 新鲜；求解耗时超过 gimbal_timeout 时，
        # 即使期间来了新 B，基于旧 A 的命令也不能发布。
        publish_invalid = False
        decision_age_sec = 0.0
        with self._directive_lock:
            publish_now_sec = self.get_clock().now().nanoseconds * 1e-9
            decision_age_sec = (
                float(publish_now_sec - gimbal_stamp)
                if gimbal_stamp > 0.0
                else float("inf")
            )
            # 姿态有效性撤销与最终发布必须共用 _imu_lock：不能在读完后释放锁，
            # 否则云台回调可以在检查和 publish 之间把 valid 置 false。
            with self._imu_lock:
                publish_attitude_valid = bool(self._gimbal_attitude_valid)
                if not (
                    publish_attitude_valid
                    and 0.0 <= decision_age_sec <= self._gimbal_timeout_sec
                ):
                    publish_invalid = True
                else:
                    if self._directive.force_ceasefire:
                        out.fire = 0
                    cmd_msg.fire = int(out.fire)
                    self._cmd_pub.publish(cmd_msg)

        if publish_invalid:
            self.aim_solver.reset_fire_readiness()
            self._publish_safe_stop(
                t0,
                gimbal_yaw_rad,
                gimbal_pitch_rad,
                f"decision gimbal snapshot expired before publish (age={decision_age_sec:.3f}s)",
            )
            self._render_stop_monitor(frame, detections, state_age)
            return

        # 2. 发布跨网线敌情状态消息 ArmorTarget (供 Nano-B 行为树决策读取)
        tgt_msg = ArmorTarget()
        tgt_msg.header.stamp = now_ros
        tgt_msg.header.frame_id = self._world_frame_id
        tgt_msg.locked = bool(out.tracking and lost_sec < 0.10)
        tgt_msg.target_id = int(target_id)
        tgt_msg.armor_color = int(enemy_color_id)
        if out.tracking:
            tgt_msg.position_world.x = float(center_world[0])
            tgt_msg.position_world.y = float(center_world[1])
            tgt_msg.position_world.z = float(center_world[2])
            tgt_msg.velocity_world.x = float(vel_world[0])
            tgt_msg.velocity_world.y = float(vel_world[1])
            tgt_msg.velocity_world.z = float(vel_world[2])
            tgt_msg.target_yaw_rad = float(wrap_rad(target_yaw))
            tgt_msg.target_v_yaw_rad_s = float(omega)
            tgt_msg.radius_m = float(radius)
            tgt_msg.distance_m = float(out.distance_m)
            if tracker_accepted and best_det is not None:
                tgt_msg.confidence = float(best_det.confidence)
            else:
                tgt_msg.confidence = float(
                    max(0.0, self._coasting_confidence * math.exp(-lost_sec / 0.15))
                )
        self._target_pub.publish(tgt_msg)

        # 3. 可选渲染 Web Monitor 调试流
        if self.monitor.enable:
            c_px = (
                self.pose_solver.project_world_point_to_pixel(center_world, imu_quat)
                if out.tracking
                else None
            )
            a_px = (
                self.pose_solver.project_world_point_to_pixel(out.aim_point_world_m, imu_quat)
                if out.aim_point_world_m is not None
                else None
            )
            nis, rejected = self._tracker_diagnostics()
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
                tracker_sigma_m=self._tracker_center_sigma(),
                yaw_sigma_rad=float(out.yaw_sigma_rad),
                nis=nis,
                rejected=rejected,
                imu_age_ms=self._last_imu_age_sec * 1000.0,
                state_age_ms=self._last_state_age_sec * 1000.0,
            )


    def destroy_node(self) -> bool:
        self._capture_stop_event.set()
        if not self._direct_capture:
            with self._topic_condition:
                self._pending_image = None
                self._topic_condition.notify_all()
        capture_still_alive = False
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=1.0)
            capture_still_alive = self._capture_thread.is_alive()
        if self._camera_driver is not None:
            try:
                self._camera_driver.stop()
            except Exception:
                pass
            self._camera_driver = None
        if capture_still_alive:
            self.get_logger().warn(
                "Capture thread did not exit within 1.0s; skipping detector.close() to avoid CUDA UAF"
            )
        elif hasattr(self, "detector") and hasattr(self.detector, "close"):
            try:
                self.detector.close()
            except Exception:
                pass
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AutoaimNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
