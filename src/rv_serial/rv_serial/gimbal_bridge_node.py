#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：Nano-A 云台双向串口桥接节点 (gimbal_bridge_node)
运行平台：Nano-A (自瞄板 192.168.10.1)，单板步兵/重装直接原样复用
订阅话题：
  - /autoaim/gimbal_cmd (rv_interfaces/msg/GimbalCmd) : 自瞄解算出的目标角度与开火指令
发布话题：
  - /gimbal/state       (rv_interfaces/msg/GimbalState): 200~500Hz 云台 IMU 姿态与实测弹速
核心修复点：
  1. 彻底移除旧 comm_node.py 中隐式加负号 (-yaw, -pitch) 与重复 0.35° 死区的历史 Bug；
  2. 补齐 RX 高频接收循环，实时解析 0x0101 报文输出四元数与弹速；
  3. 保留断线 0.5s 自动重连与 45ms 超时停火补零看门狗机制。
================================================================================
"""
import math
import os
import subprocess
import threading
import time

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
import serial
from serial import SerialException, SerialTimeoutException

from rv_interfaces.msg import GimbalCmd, GimbalState
from rv_serial.protocol import (
    CMD_ID_GIMBAL_CMD,
    CMD_ID_GIMBAL_STATE,
    FrameUnpacker,
    GimbalCmdPayload,
    GimbalStatePayload,
    pack_frame,
    pack_legacy_autoaim_0401,
    quat_to_euler_flu,
)


class GimbalBridgeNode(Node):
    """Nano-A 云台 STM32 0xA5 双向串口桥接节点。"""

    def __init__(self) -> None:
        super().__init__("gimbal_bridge_node")

        self.declare_parameter("serial_port", "/dev/rv_gimbal")
        self.declare_parameter("baud_rate", 921600)
        self.declare_parameter("reconnect_interval_sec", 0.5)
        self.declare_parameter("cmd_timeout_sec", 0.045)
        self.declare_parameter("rx_poll_hz", 1000.0)
        self.declare_parameter("legacy_9byte_tx", False)
        self.declare_parameter("write_timeout_sec", 0.03)
        self.declare_parameter("max_consecutive_tx_timeouts", 5)

        self.serial_port_path: str = str(self.get_parameter("serial_port").value)
        self.baud_rate: int = int(self.get_parameter("baud_rate").value)
        self.reconnect_interval_sec: float = float(self.get_parameter("reconnect_interval_sec").value)
        self.cmd_timeout_sec: float = float(self.get_parameter("cmd_timeout_sec").value)
        self.rx_poll_hz: float = float(self.get_parameter("rx_poll_hz").value)
        self.legacy_9byte_tx: bool = bool(self.get_parameter("legacy_9byte_tx").value)
        self.write_timeout_sec: float = max(0.005, float(self.get_parameter("write_timeout_sec").value))
        self.max_consecutive_tx_timeouts: int = max(
            1, int(self.get_parameter("max_consecutive_tx_timeouts").value)
        )

        # 拆分为独立发送/连接锁与协议解析锁：
        # - _tx_lock 仅保护开关串口与 _send_cmd_packet，避免阻塞读串口期间阻塞发送；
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
        self._last_cmd_mono = 0.0
        self._timeout_zero_sent = False
        self._last_warn_time = 0.0

        self._cb_group = ReentrantCallbackGroup()
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self._state_pub = self.create_publisher(GimbalState, "/gimbal/state", sensor_qos)
        self._cmd_sub = self.create_subscription(
            GimbalCmd,
            "/autoaim/gimbal_cmd",
            self._on_gimbal_cmd,
            sensor_qos,
            callback_group=self._cb_group,
        )

        self._connect_serial()
        self._reconnect_timer = self.create_timer(
            self.reconnect_interval_sec, self._on_reconnect_timer, callback_group=self._cb_group
        )
        self._watchdog_timer = self.create_timer(
            0.010, self._on_watchdog_timer, callback_group=self._cb_group
        )
        self._rx_thread = threading.Thread(
            target=self._rx_loop, name="gimbal_serial_rx", daemon=True
        )
        self._rx_thread.start()
        self.get_logger().info(
            f"GimbalBridgeNode started: port={self.serial_port_path}, baud={self.baud_rate}, "
            f"legacy_9byte_tx={self.legacy_9byte_tx}"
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
                        f"Gimbal serial target switched ({self._opened_realpath} -> {resolved_port}), reopening"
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
                if os.path.exists("/bin/setserial"):
                    try:
                        subprocess.run(
                            ["/bin/setserial", resolved_port, "low_latency"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=0.5,
                            check=False,
                        )
                    except Exception:
                        pass
                with self._parser_lock:
                    self._unpacker.reset()
                self._serial = ser
                self._opened_realpath = resolved_port
                self._serial_ready = True
                self._tx_timeout_count = 0
                # 重连后清除停止包已发标志，确保断线期间被丢弃的超时停火包能被看门狗补发
                self._timeout_zero_sent = False
                self.get_logger().info(
                    f"Connected to gimbal serial: {self.serial_port_path} -> {resolved_port}"
                )
                return True
            except Exception as exc:
                self._serial = None
                self._opened_realpath = None
                self._serial_ready = False
                now = time.monotonic()
                if now - self._last_warn_time > 3.0:
                    self.get_logger().warn(f"Waiting for gimbal serial {self.serial_port_path}: {exc}")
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

    def _on_reconnect_timer(self) -> None:
        if self._shutting_down:
            return
        if not self._serial_ready or self._port_target_switched():
            self._connect_serial()
        with self._tx_lock:
            if not self._shutting_down and not self._rx_thread.is_alive():
                self.get_logger().error("Gimbal RX thread unexpectedly exited, restarting")
                self._rx_thread = threading.Thread(
                    target=self._rx_loop, name="gimbal_serial_rx", daemon=True
                )
                self._rx_thread.start()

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
                self.get_logger().error(f"Gimbal RX error, reconnecting: {exc}")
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
                    if frame.cmd_id == CMD_ID_GIMBAL_STATE:
                        try:
                            payload = GimbalStatePayload.from_bytes(frame.payload)
                        except ValueError as exc:
                            self.get_logger().warn(f"Invalid 0x0101 length: {exc}")
                            continue
                        self._publish_gimbal_state(payload)
            except Exception as exc:
                if self._shutting_down:
                    break
                self.get_logger().error(f"Gimbal RX parse/publish error: {exc}")

    def _publish_gimbal_state(self, p: GimbalStatePayload) -> None:
        msg = GimbalState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "world"
        msg.control_mode = p.control_mode
        msg.robot_color = p.robot_color
        msg.imu_quat = [float(p.qx), float(p.qy), float(p.qz), float(p.qw)]
        roll, pitch_elev, yaw = quat_to_euler_flu(p.qx, p.qy, p.qz, p.qw)
        msg.roll_imu_rad = float(roll)
        msg.pitch_imu_rad = float(pitch_elev)
        msg.yaw_imu_rad = float(yaw)
        msg.yaw_vel_rad_s = float(p.yaw_vel_rad_s)
        msg.pitch_vel_rad_s = float(p.pitch_vel_rad_s)
        msg.big_yaw_encoder_rad = float(p.big_yaw_encoder_rad)
        msg.small_yaw_encoder_rad = float(p.small_yaw_encoder_rad)
        msg.bullet_speed_mps = float(p.bullet_speed_mps) if p.bullet_speed_mps > 5.0 else 23.5
        self._state_pub.publish(msg)

    def _on_gimbal_cmd(self, msg: GimbalCmd) -> None:
        if not (math.isfinite(msg.yaw_target_rad) and math.isfinite(msg.pitch_target_rad)):
            return
        recv_mono = time.monotonic()
        with self._tx_lock:
            if self._shutting_down:
                return
            # 等锁前已打接收时间戳；若已有更新命令先处理，直接丢弃旧回调；
            # 若等锁期间已超时，绝不下发过期开火包，改为记录时间并补发安全停火包
            if recv_mono < self._last_cmd_mono:
                return
            if time.monotonic() - recv_mono > self.cmd_timeout_sec:
                self._last_cmd_mono = recv_mono
                if not self._timeout_zero_sent and self._send_cmd_packet_locked(
                    mode=GimbalCmd.MODE_HOLD_OR_SCAN,
                    yaw_rad=0.0,
                    pitch_rad=0.0,
                    yaw_vel=0.0,
                    pitch_vel=0.0,
                    fire=GimbalCmd.FIRE_OFF,
                    target_id=0,
                ):
                    self._timeout_zero_sent = True
                return
            self._last_cmd_mono = recv_mono
            self._timeout_zero_sent = False
            # 严格保持右手系唯一标准：不取反、不重复施加死区！
            self._send_cmd_packet_locked(
                mode=int(msg.mode),
                yaw_rad=float(msg.yaw_target_rad),
                pitch_rad=float(msg.pitch_target_rad),
                yaw_vel=float(msg.yaw_vel_ff_rad_s),
                pitch_vel=float(msg.pitch_vel_ff_rad_s),
                fire=int(msg.fire),
                target_id=int(msg.target_id),
            )

    def _on_watchdog_timer(self) -> None:
        if self._shutting_down:
            return
        with self._tx_lock:
            if self._shutting_down or self._last_cmd_mono <= 0.0:
                return
            if not self._serial_ready or self._serial is None:
                return
            age = time.monotonic() - self._last_cmd_mono
            if age > self.cmd_timeout_sec and not self._timeout_zero_sent:
                if self._send_cmd_packet_locked(
                    mode=GimbalCmd.MODE_HOLD_OR_SCAN,
                    yaw_rad=0.0,
                    pitch_rad=0.0,
                    yaw_vel=0.0,
                    pitch_vel=0.0,
                    fire=GimbalCmd.FIRE_OFF,
                    target_id=0,
                ):
                    self._timeout_zero_sent = True

    def _send_cmd_packet(
        self,
        mode: int,
        yaw_rad: float,
        pitch_rad: float,
        yaw_vel: float,
        pitch_vel: float,
        fire: int,
        target_id: int,
    ) -> bool:
        with self._tx_lock:
            return self._send_cmd_packet_locked(
                mode=mode,
                yaw_rad=yaw_rad,
                pitch_rad=pitch_rad,
                yaw_vel=yaw_vel,
                pitch_vel=pitch_vel,
                fire=fire,
                target_id=target_id,
            )

    def _send_cmd_packet_locked(
        self,
        mode: int,
        yaw_rad: float,
        pitch_rad: float,
        yaw_vel: float,
        pitch_vel: float,
        fire: int,
        target_id: int,
    ) -> bool:
        if not self._serial_ready or self._serial is None:
            return False
        seq = self._tx_seq
        self._tx_seq = (self._tx_seq + 1) & 0xFF
        if self.legacy_9byte_tx:
            pkt = pack_legacy_autoaim_0401(
                math.degrees(yaw_rad), math.degrees(pitch_rad), fire, seq
            )
        else:
            payload = GimbalCmdPayload(
                mode=mode,
                yaw_target_rad=yaw_rad,
                pitch_target_rad=pitch_rad,
                yaw_vel_ff_rad_s=yaw_vel,
                pitch_vel_ff_rad_s=pitch_vel,
                fire=fire,
                target_id=target_id,
            ).to_bytes()
            pkt = pack_frame(CMD_ID_GIMBAL_CMD, payload, seq)
        try:
            written = self._serial.write(pkt)
            if written != len(pkt):
                raise SerialTimeoutException(f"Partial gimbal TX write: {written}/{len(pkt)} bytes")
            self._tx_timeout_count = 0
            return True
        except SerialTimeoutException as exc:
            self._tx_timeout_count += 1
            if self._tx_timeout_count < self.max_consecutive_tx_timeouts:
                self.get_logger().warn(
                    f"Gimbal TX write timeout ({self._tx_timeout_count}/"
                    f"{self.max_consecutive_tx_timeouts}): {exc}"
                )
                return False
            self.get_logger().error(
                f"Gimbal TX timed out {self._tx_timeout_count} times consecutively, closing port: {exc}"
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
            self.get_logger().error(f"Gimbal TX error, closing port: {exc}")
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
            self._opened_realpath = None
            self._serial_ready = False
            self._tx_timeout_count = 0
            return False

    def destroy_node(self) -> bool:
        self._shutting_down = True
        self._close_serial()
        if self._rx_thread.is_alive():
            self._rx_thread.join(timeout=0.5)
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GimbalBridgeNode()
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
