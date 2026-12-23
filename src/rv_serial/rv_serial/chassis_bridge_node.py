#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：Nano-B 底盘、大 Yaw 编码器与 2027 裁判系统双向串口桥接节点 (chassis_bridge_node)
运行平台：Nano-B (导航决策板 192.168.10.2)
订阅话题：
  - /cmd_vel           (geometry_msgs/msg/Twist) : 经 twist_mux 仲裁后的全向底盘线速度/角速度
  - /chassis/spin_gear (std_msgs/msg/UInt8)      : 行为树下发的小陀螺档位 (0=关, 1=移动陀螺, 2=高速变速陀螺)
发布话题：
  - /referee/state     (rv_interfaces/msg/RefereeState) : 2027 RMUL 裁判系统全状态（含虚弱、RFID、750发余弹）
  - /chassis/odom      (nav_msgs/msg/Odometry)          : 底盘轮速里程计反馈
  - /joint_states      (sensor_msgs/msg/JointState)     : 发布实时 gimbal_yaw_joint 大 Yaw 编码器角度！
                                                          （双雷达点云投影到 base_footprint 的 TF 命脉！）
================================================================================
"""
import math
import os
import threading
import time

from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
import serial
from serial import SerialException, SerialTimeoutException
from std_msgs.msg import UInt8, UInt64MultiArray
from tf2_ros import TransformBroadcaster

from rv_interfaces.msg import RefereeState
from rv_serial.protocol import (
    CMD_ID_CHASSIS_CMD,
    CMD_ID_CHASSIS_ODOM,
    CMD_ID_REFEREE_STATE,
    ChassisCmdPayload,
    ChassisOdomPayload,
    FrameUnpacker,
    RefereeStatePayload,
    euler_flu_to_quat,
    pack_frame,
)


class ChassisBridgeNode(Node):
    """Nano-B 底盘与裁判系统 0xA5 双向串口桥接节点。"""

    def __init__(self) -> None:
        super().__init__("chassis_bridge_node")

        self.declare_parameter("serial_port", "/dev/rv_chassis")
        self.declare_parameter("baud_rate", 921600)
        self.declare_parameter("reconnect_interval_sec", 0.5)
        self.declare_parameter("cmd_timeout_sec", 0.200)
        self.declare_parameter("rx_poll_hz", 500.0)
        self.declare_parameter("write_timeout_sec", 0.03)
        self.declare_parameter("max_consecutive_tx_timeouts", 5)
        self.declare_parameter("publish_odom_tf", False)
        self.declare_parameter("follow_gimbal_default", True)
        # 命令参考系，唯一事实来源（同时决定"要不要在桥接层转坐标"和"下位机的 follow_gimbal 位"）：
        #   auto   = 跟随 follow_gimbal_default（保持历史行为）
        #   base   = 按底盘系解算 —— Nav2 的 base_footprint 就是这个系，**边走边转必须用它**
        #   gimbal = 按大 Yaw 系解算 —— 自转时命令会随底盘旋转叠加，行进方向变成螺旋
        # 2026-12-13：自转已改为默认项（spin_gear_default=1），
        # 所以参考系必须默认 base —— 否则自转时命令随大 Yaw 系旋转，行进方向变成螺旋
        self.declare_parameter("cmd_frame", "base")
        # 自转时底盘 yaw 由小陀螺接管，Nav2 的 wz 会和它打架，默认丢弃
        self.declare_parameter("spin_zero_wz", True)
        # 自转默认档位：0=关 1=移动陀螺 2=高速变速。行为树可用 /chassis/spin_gear 覆盖。
        self.declare_parameter("spin_gear_default", 1)

        self.serial_port_path = str(self.get_parameter("serial_port").value)
        self.baud_rate = int(self.get_parameter("baud_rate").value)
        self.reconnect_interval_sec = float(self.get_parameter("reconnect_interval_sec").value)
        self.cmd_timeout_sec = float(self.get_parameter("cmd_timeout_sec").value)
        self.rx_poll_hz = float(self.get_parameter("rx_poll_hz").value)
        self.write_timeout_sec = max(0.005, float(self.get_parameter("write_timeout_sec").value))
        self.max_consecutive_tx_timeouts = max(
            1, int(self.get_parameter("max_consecutive_tx_timeouts").value)
        )
        self.publish_odom_tf = bool(self.get_parameter("publish_odom_tf").value)
        self.follow_gimbal = 1 if bool(self.get_parameter("follow_gimbal_default").value) else 0
        cmd_frame = str(self.get_parameter("cmd_frame").value).strip().lower()
        if cmd_frame == "auto":
            cmd_frame = "gimbal" if self.follow_gimbal else "base"
        if cmd_frame not in ("base", "gimbal"):
            self.get_logger().warn(f"未知 cmd_frame='{cmd_frame}'，回退 base")
            cmd_frame = "base"
        self.cmd_frame = cmd_frame
        # 两者必须一致：只改其中一个就会让"算的系"和"解的系"错配
        self.follow_gimbal = 1 if cmd_frame == "gimbal" else 0
        self.spin_zero_wz = bool(self.get_parameter("spin_zero_wz").value)
        self.spin_gear_default = int(self.get_parameter("spin_gear_default").value) & 0xFF
        self._gimbal_yaw = 0.0
        self.get_logger().info(
            f"命令参考系 cmd_frame={self.cmd_frame}（follow_gimbal={self.follow_gimbal}），"
            f"spin_zero_wz={self.spin_zero_wz}，自转默认档位={self.spin_gear_default}")
        if self.spin_gear_default != 0 and self.cmd_frame != "base":
            self.get_logger().warn(
                "自转默认开启，但命令参考系不是 base：行进方向会随底盘旋转变成螺旋！"
                "请把 cmd_frame 设为 base（需要下位机支持 follow_gimbal=0）")

        # 拆分为独立发送/连接锁与协议解析锁：
        # - _tx_lock 仅保护开关串口与 _send_chassis_cmd，避免阻塞读串口期间阻塞发送；
        # - _parser_lock 专用于互斥 _unpacker.reset() 与 feed()，不阻塞 TX 写入。
        self._tx_lock = threading.Lock()
        self._parser_lock = threading.Lock()
        self._serial: serial.Serial | None = None
        self._opened_realpath: str | None = None
        self._serial_ready = False
        self._shutting_down = False
        self._unpacker = FrameUnpacker()
        self._tx_seq = 0
        self._tx_timeout_count = 0
        # 自转默认开启：上电即按 spin_gear_default 转，行为树可随时覆盖
        self._spin_gear = int(self.get_parameter("spin_gear_default").value) & 0xFF
        self._last_cmd_mono = 0.0
        self._watchdog_stopped = False
        self._last_warn_time = 0.0

        # 航位推算积分状态（供无雷达调试或轮速融合参考）
        self._odom_x = 0.0
        self._odom_y = 0.0
        self._odom_yaw = 0.0
        self._last_odom_mono: float | None = None

        self._cb_group = ReentrantCallbackGroup()

        self._referee_pub = self.create_publisher(RefereeState, "/referee/state", 10)
        if self.publish_odom_tf:
            # Humble has no Publisher.get_gid(). Exclude endpoints visible before creation.
            self._prior_odom_gids = self._odom_gids()
            self._odom_gid = None
        self._odom_pub = self.create_publisher(Odometry, "/chassis/odom", 10)
        self._joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self._tf_broadcaster = TransformBroadcaster(self) if self.publish_odom_tf else None

        if self.publish_odom_tf:
            self._odom_epoch = time.monotonic_ns()
            self._epoch_pub = self.create_publisher(UInt64MultiArray, "/chassis/odom_epoch", 10)

        self._cmd_vel_sub = self.create_subscription(
            Twist, "/cmd_vel", self._on_cmd_vel, 10, callback_group=self._cb_group
        )
        self._spin_sub = self.create_subscription(
            UInt8, "/chassis/spin_gear", self._on_spin_gear, 10, callback_group=self._cb_group
        )

        self._connect_serial()
        self.create_timer(self.reconnect_interval_sec, self._on_reconnect, callback_group=self._cb_group)
        self.create_timer(0.020, self._on_watchdog, callback_group=self._cb_group)
        self._rx_thread = threading.Thread(
            target=self._rx_loop, name="chassis_serial_rx", daemon=True
        )
        self._rx_thread.start()

        self.get_logger().info(
            f"ChassisBridgeNode started: port={self.serial_port_path}, baud={self.baud_rate}"
        )

    def _port_target_switched(self) -> bool:
        opened = self._opened_realpath
        if not self._serial_ready or opened is None:
            return False
        if not os.path.exists(self.serial_port_path):
            return False
        resolved = os.path.realpath(self.serial_port_path)
        return resolved != opened and os.path.exists(resolved)

    def _connect_serial(self) -> bool:
        if self._shutting_down:
            return False
        with self._tx_lock:
            if self._shutting_down:
                return False
            resolved_port = os.path.realpath(self.serial_port_path)
            if self._serial is not None and self._serial.is_open:
                if (
                    self._opened_realpath is not None
                    and resolved_port != self._opened_realpath
                    and os.path.exists(resolved_port)
                ):
                    self.get_logger().warn(
                        f"Chassis serial target switched ({self._opened_realpath} -> {resolved_port}), reopening"
                    )
                    try:
                        self._serial.close()
                    except Exception:
                        pass
                    self._serial = None
                    self._opened_realpath = None
                    self._serial_ready = False
                else:
                    self._serial_ready = True
                    return True
            try:
                ser = serial.Serial(
                    port=resolved_port,
                    baudrate=self.baud_rate,
                    timeout=0.02,
                    write_timeout=self.write_timeout_sec,
                )
                with self._parser_lock:
                    self._unpacker.reset()
                self._serial = ser
                self._opened_realpath = resolved_port
                self._serial_ready = True
                self._tx_timeout_count = 0
                # 重连后清除急停已发标志，确保断线期间被丢弃的超时急停包能被看门狗补发
                self._watchdog_stopped = False
                self.get_logger().info(
                    f"Connected to chassis serial: {self.serial_port_path} -> {resolved_port}"
                )
                return True
            except Exception as exc:
                self._serial = None
                self._opened_realpath = None
                self._serial_ready = False
                now = time.monotonic()
                if now - self._last_warn_time > 3.0:
                    self.get_logger().warn(f"Waiting for chassis serial {self.serial_port_path}: {exc}")
                    self._last_warn_time = now
                return False

    def _close_serial(self, expected: serial.Serial | None = None) -> None:
        with self._tx_lock:
            if expected is not None and self._serial is not expected:
                return
            ser = self._serial
            self._serial = None
            self._opened_realpath = None
            self._serial_ready = False
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass

    def _on_reconnect(self) -> None:
        if self._shutting_down:
            return
        if not self._serial_ready or self._port_target_switched():
            self._connect_serial()
        with self._tx_lock:
            if not self._shutting_down and not self._rx_thread.is_alive():
                self.get_logger().error("Chassis RX thread unexpectedly exited, restarting")
                self._rx_thread = threading.Thread(
                    target=self._rx_loop, name="chassis_serial_rx", daemon=True
                )
                self._rx_thread.start()

    def _on_spin_gear(self, msg: UInt8) -> None:
        with self._tx_lock:
            self._spin_gear = int(msg.data) & 0xFF

    def _on_cmd_vel(self, msg: Twist) -> None:
        if not (
            math.isfinite(msg.linear.x)
            and math.isfinite(msg.linear.y)
            and math.isfinite(msg.angular.z)
        ):
            return
        recv_mono = time.monotonic()
        with self._tx_lock:
            if self._shutting_down:
                return
            # 等锁前已打接收时间戳；若已有更新命令先处理，直接丢弃旧回调；
            # 若等锁期间已超时，绝不下发过期速度包，改为记录时间并补发零速急停包
            if recv_mono < self._last_cmd_mono:
                return
            if time.monotonic() - recv_mono > self.cmd_timeout_sec:
                self._last_cmd_mono = recv_mono
                if not self._watchdog_stopped and self._send_chassis_cmd_locked(
                    vx=0.0, vy=0.0, wz=0.0, spin_gear=0
                ):
                    self._watchdog_stopped = True
                return
            self._last_cmd_mono = recv_mono
            self._watchdog_stopped = False
            self._send_chassis_cmd_locked(
                vx=float(msg.linear.x),
                vy=float(msg.linear.y),
                wz=float(msg.angular.z),
                spin_gear=self._spin_gear,
            )

    def _on_watchdog(self) -> None:
        if self._shutting_down:
            return
        with self._tx_lock:
            if self._shutting_down or self._last_cmd_mono <= 0.0:
                return
            if not self._serial_ready or self._serial is None:
                return
            age = time.monotonic() - self._last_cmd_mono
            if age > self.cmd_timeout_sec and not self._watchdog_stopped:
                if self._send_chassis_cmd_locked(vx=0.0, vy=0.0, wz=0.0, spin_gear=0):
                    self._watchdog_stopped = True

    def _send_chassis_cmd(self, vx: float, vy: float, wz: float, spin_gear: int) -> bool:
        with self._tx_lock:
            return self._send_chassis_cmd_locked(vx=vx, vy=vy, wz=wz, spin_gear=spin_gear)

    def _send_chassis_cmd_locked(
        self,
        vx: float,
        vy: float,
        wz: float,
        spin_gear: int,
    ) -> bool:
        if not self._serial_ready or self._serial is None:
            return False
        seq = self._tx_seq
        self._tx_seq = (self._tx_seq + 1) & 0xFF
        payload = ChassisCmdPayload(
            vx_m_s=vx,
            vy_m_s=vy,
            wz_rad_s=0.0 if self.spin_zero_wz and spin_gear else wz,
            spin_gear=spin_gear,
            follow_gimbal=self.follow_gimbal,
        ).to_bytes()
        pkt = pack_frame(CMD_ID_CHASSIS_CMD, payload, seq)
        try:
            written = self._serial.write(pkt)
            if written != len(pkt):
                raise SerialTimeoutException(f"Partial chassis TX write: {written}/{len(pkt)} bytes")
            self._tx_timeout_count = 0
            return True
        except SerialTimeoutException as exc:
            self._tx_timeout_count += 1
            if self._tx_timeout_count < self.max_consecutive_tx_timeouts:
                self.get_logger().warn(
                    f"Chassis TX write timeout ({self._tx_timeout_count}/"
                    f"{self.max_consecutive_tx_timeouts}): {exc}"
                )
                return False
            self.get_logger().error(
                f"Chassis TX timed out {self._tx_timeout_count} times consecutively, closing port: {exc}"
            )
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
            self._opened_realpath = None
            self._serial_ready = False
            self._tx_timeout_count = 0
            return False
        except (SerialException, OSError) as exc:
            self.get_logger().error(f"Chassis TX error, closing port: {exc}")
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
            self._opened_realpath = None
            self._serial_ready = False
            self._tx_timeout_count = 0
            return False

    def _rx_loop(self) -> None:
        while not self._shutting_down:
            ser = self._serial
            if not self._serial_ready or ser is None:
                time.sleep(0.05)
                continue
            try:
                # 阻塞等待至少 1 字节，有数据时顺带读出缓冲区剩余字节（不持 _tx_lock）
                first = ser.read(1)
                if not first:
                    continue
                waiting = ser.in_waiting
                chunk = first + (ser.read(min(waiting, 1024)) if waiting > 0 else b"")
            except (SerialException, OSError, TypeError, ValueError) as exc:
                if self._shutting_down:
                    break
                self.get_logger().error(f"Chassis RX error, reconnecting: {exc}")
                self._close_serial(expected=ser)
                continue

            if self._shutting_down:
                break

            try:
                with self._parser_lock:
                    if self._serial is not ser:
                        continue
                    frames = list(self._unpacker.feed(chunk))
                for frame in frames:
                    if frame.cmd_id == CMD_ID_CHASSIS_ODOM:
                        try:
                            odom_p = ChassisOdomPayload.from_bytes(frame.payload)
                            self._publish_odom_and_joint(odom_p)
                        except ValueError as exc:
                            self.get_logger().warn(f"Invalid 0x0102 length: {exc}")
                    elif frame.cmd_id == CMD_ID_REFEREE_STATE:
                        try:
                            ref_p = RefereeStatePayload.from_bytes(frame.payload)
                            self._publish_referee(ref_p)
                        except ValueError as exc:
                            self.get_logger().warn(f"Invalid 0x0103 length: {exc}")
            except Exception as exc:
                if self._shutting_down:
                    break
                self.get_logger().error(f"Chassis RX parse/publish error: {exc}")

    def _odom_gids(self):
        return {bytes(info.endpoint_gid) for info in self.get_publishers_info_by_topic("/chassis/odom")
                if info.node_name == self.get_name() and info.node_namespace == self.get_namespace()}

    def _publish_odom_and_joint(self, p: ChassisOdomPayload) -> None:
        now = self.get_clock().now()
        now_stamp = now.to_msg()
        now_mono = time.monotonic()
        dt = 0.0 if self._last_odom_mono is None else min(0.1, max(0.0, now_mono - self._last_odom_mono))
        self._last_odom_mono = now_mono

        self._odom_yaw += p.wz_rad_s * dt
        cy, sy = math.cos(self._odom_yaw), math.sin(self._odom_yaw)
        self._odom_x += (p.vx_m_s * cy - p.vy_m_s * sy) * dt
        self._odom_y += (p.vx_m_s * sy + p.vy_m_s * cy) * dt

        # 1. 发布大 Yaw 实时编码器关节状态，驱动 robot_state_publisher 实时更新双雷达 TF
        js = JointState()
        js.header.stamp = now_stamp
        js.name = ["gimbal_yaw_joint", "small_yaw_joint"]
        js.position = [float(p.big_yaw_encoder_rad), 0.0]
        self._joint_pub.publish(js)

        # 2. 发布轮速里程计
        qx, qy, qz, qw = euler_flu_to_quat(0.0, 0.0, self._odom_yaw)
        odom = Odometry()
        odom.header.stamp = now_stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_footprint"
        odom.pose.pose.position.x = self._odom_x
        odom.pose.pose.position.y = self._odom_y
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = float(p.vx_m_s)
        odom.twist.twist.linear.y = float(p.vy_m_s)
        odom.twist.twist.angular.z = float(p.wz_rad_s)
        self._odom_pub.publish(odom)

        if self._tf_broadcaster is not None:
            if self._odom_gid is None:
                gids = self._odom_gids() - self._prior_odom_gids
                if len(gids) != 1:
                    return  # Retry discovery on the next frame; never tag an ambiguous TF.
                self._odom_gid = gids.pop()
            self._epoch_pub.publish(UInt64MultiArray(
                data=[now.nanoseconds, self._odom_epoch, *self._odom_gid]))
            tf_msg = TransformStamped()
            tf_msg.header = odom.header
            tf_msg.child_frame_id = "base_footprint"
            tf_msg.transform.translation.x = odom.pose.pose.position.x
            tf_msg.transform.translation.y = odom.pose.pose.position.y
            tf_msg.transform.rotation = odom.pose.pose.orientation
            self._tf_broadcaster.sendTransform(tf_msg)

    def _publish_referee(self, p: RefereeStatePayload) -> None:
        msg = RefereeState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.robot_color = p.robot_color
        msg.game_progress = p.game_progress
        msg.stage_remain_time_s = p.stage_remain_time_s
        msg.current_hp = p.current_hp
        msg.max_hp = p.max_hp
        msg.shooter_heat = p.shooter_heat
        msg.shooter_heat_limit = p.shooter_heat_limit
        msg.shooter_cooling_rate = p.shooter_cooling_rate
        msg.projectile_allowance_17mm = p.projectile_allowance_17mm
        msg.chassis_buffer_energy_j = float(p.chassis_buffer_energy_j)
        msg.is_weakened = p.is_weakened
        msg.is_invincible = p.is_invincible
        msg.shooter_power_on = p.shooter_power_on
        msg.chassis_power_on = p.chassis_power_on
        msg.rfid_own_supply_zone = p.rfid_own_supply_zone
        msg.rfid_central_zone = p.rfid_central_zone
        msg.rfid_own_highland_zone = p.rfid_own_highland_zone
        msg.central_zone_status = p.central_zone_status
        msg.own_control_score = p.own_control_score
        msg.enemy_control_score = p.enemy_control_score
        msg.hurt_detected = p.hurt_armor_id in (0, 1, 2, 3) and p.hurt_type > 0
        msg.hurt_armor_id = p.hurt_armor_id
        msg.hurt_type = p.hurt_type
        self._referee_pub.publish(msg)

    def destroy_node(self) -> bool:
        self._shutting_down = True
        self._close_serial()
        if self._rx_thread.is_alive():
            self._rx_thread.join(timeout=0.5)
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ChassisBridgeNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
