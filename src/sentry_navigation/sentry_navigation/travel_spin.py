#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：行走自转策略层 (travel_spin.py)
运行平台：Nano-B / PC Sim

【解决什么】
  决策树只表达"要不要开小陀螺"（档位 0/1/2），但它不知道车在不在动。
  结果就是：一进战斗分支立刻开始转，到了点驻守之后还在转。
  这个节点夹在中间，把"意图"变成"实际档位"：

      决策树 → /chassis/spin_gear_cmd (0/1/2，纯意图)
                        │
                  travel_spin（在动就转，停稳就停）
                        ▼
                 /chassis/spin_gear → chassis_bridge → 下位机

  · 正在走（指令线速度 > 阈值，持续 move_confirm_sec）→ 输出请求的档位（转）；
  · 停稳（指令线速度 ≈ 0，持续 stop_hold_sec）→ 输出 0（到点驻守不转）；
  · 请求本身就是 0（待命/禁动分支）→ 恒输出 0。

【为什么用 /cmd_vel 判断"在不在动"】
  /cmd_vel 是 twist_mux 仲裁后的最终指令，包含 Nav2 / 战术 / 禁动所有来源，
  而且比"看是否到点"更直接：Nav2 到了点自然会发零速，这里就停转。
  不用订阅 Action 状态，也就不会因为行为树"永远 SUCCESS"而误判。

【⚠️ 必须配套 cmd_frame=base】
  自转时底盘航向一直在变，Nav2 的 (vx,vy) 是在 base_footprint 系算的。
  如果下位机按大 Yaw 系解算（follow_gimbal=1），行进方向会跟着转成螺旋。
  自转行走前务必确认：ros2 param get /chassis_bridge_node cmd_frame  → base
================================================================================
"""
import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Bool, UInt8


class TravelSpin(Node):
    def __init__(self):
        super().__init__("travel_spin")
        d = self.declare_parameter
        d("enabled", True)                       # false = 原样透传（老行为）
        d("request_topic", "/chassis/spin_gear_cmd")
        d("output_topic", "/chassis/spin_gear")
        d("cmd_topic", "/cmd_vel")
        d("move_speed_thresh", 0.12)             # m/s：超过它算"在走"
        d("move_confirm_sec", 0.30)              # 连续走这么久才开始转（防抖）
        d("stop_hold_sec", 0.80)                 # 连续停这么久才停转（到点驻守）
        d("default_request", 1)              # 与 bridge 的 spin_gear_default 对齐
        d("publish_hz", 20.0)
        d("cmd_timeout_sec", 0.2)

        gp = self.get_parameter
        self.enabled = bool(gp("enabled").value)
        self.thresh = float(gp("move_speed_thresh").value)
        self.confirm = float(gp("move_confirm_sec").value)
        self.cmd_timeout = float(gp("cmd_timeout_sec").value)
        self.hold = float(gp("stop_hold_sec").value)

        self._braking = True
        self.create_subscription(Bool, "/corner_brake_state", self._on_brake, 1)
        self._request = int(gp("default_request").value)
        self._last_cmd = None
        self._last_now = None
        self._speed = 0.0
        self._spinning = False
        self._moving_since = None
        self._still_since = None

        self.create_subscription(UInt8, str(gp("request_topic").value), self._on_request, 10)
        self.create_subscription(Twist, str(gp("cmd_topic").value), self._on_cmd, 10)
        self.pub = self.create_publisher(UInt8, str(gp("output_topic").value), 10)
        self.pub_spinning = self.create_publisher(Bool, "/travel_spin_active", 10)
        self.create_timer(1.0 / float(gp("publish_hz").value), self._tick)

        self.get_logger().info(
            f"travel_spin: enabled={self.enabled}, 阈值 {self.thresh:.2f} m/s, "
            f"确认 {self.confirm:.2f}s / 保持 {self.hold:.2f}s")

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_brake(self, msg: Bool) -> None:
        self._braking = msg.data
        if self._braking:
            self._last_cmd = None
            self._tick()

    def _on_request(self, msg: UInt8) -> None:
        self._request = int(msg.data) & 0xFF

    def _on_cmd(self, msg: Twist) -> None:
        self._speed = math.hypot(float(msg.linear.x), float(msg.linear.y))
        self._last_cmd = self._now() if math.isfinite(self._speed) else None

    def _tick(self) -> None:
        now = self._now()

        if self._last_now is not None and now < self._last_now:
            self._last_cmd = None
            self._moving_since = self._still_since = None
        self._last_now = now

        if self._braking:
            self._spinning = False
            self._moving_since = self._still_since = None
            self.pub.publish(UInt8(data=0))
            self.pub_spinning.publish(Bool(data=False))
            return

        if not self.enabled:
            self.pub.publish(UInt8(data=self._request))
            return

        if self._last_cmd is None or not 0 <= now - self._last_cmd <= self.cmd_timeout:
            self._spinning = False
            self._moving_since = self._still_since = None
            self.pub.publish(UInt8(data=0))
            self.pub_spinning.publish(Bool(data=False))
            return

        # 请求为 0（待命/禁动/撤退关陀螺）→ 直接透传，并复位状态
        if self._request == 0:
            if self._spinning:
                self.get_logger().info("请求档位 0 → 停转")
            self._spinning = False
            self._moving_since = None
            self._still_since = None
            self.pub.publish(UInt8(data=0))
            self.pub_spinning.publish(Bool(data=False))
            return

        if self._speed > self.thresh:
            self._still_since = None
            if self._moving_since is None:
                self._moving_since = now
            if not self._spinning and now - self._moving_since >= self.confirm:
                self._spinning = True
                self.get_logger().info(
                    f"开始行走自转（档位 {self._request}，指令速度 {self._speed:.2f} m/s）")
        else:
            self._moving_since = None
            if self._still_since is None:
                self._still_since = now
            if self._spinning and now - self._still_since >= self.hold:
                self._spinning = False
                self.get_logger().info("已停稳 → 停止自转（到点驻守）")

        out = self._request if self._spinning else 0
        self.pub.publish(UInt8(data=out))
        self.pub_spinning.publish(Bool(data=self._spinning))


def main(args=None):
    rclpy.init(args=args)
    node = TravelSpin()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
