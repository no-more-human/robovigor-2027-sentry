  #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：拐角速度限速 + 突发障碍急停 (corner_speed_limiter.py)  v2
运行平台：Nano-B / PC Sim

【v2 相对 v1 的三处变化 —— 都是为了"拐角突发障碍"】

1) 近场扇区跟着**运动方向**走，不再固定跟着车头 +x
   全向底盘经常横着走；拐角处障碍常常从侧前方冒出来。扇区中心取
   atan2(vy, vx)（来自最近一条指令），所以"往哪走就看哪"。

2) 突发障碍检测 + 锁存急停
   拐角处障碍不是"慢慢靠近"，而是**一帧之内从"没有"变成"很近"**。
   两种触发：
     · 突然出现：上一帧该方向是空的（>2.0 m 或 inf），这一帧 < 1.0 m
     · 接近过快：相邻两帧的接近速率 > approach_rate_mps（对方在朝你冲）
   触发后锁存 brake_latch_sec，期间 factor=0 且**绕过斜率限制**（立即停）。
   锁存结束后按斜率慢慢恢复，避免"一停一冲"。

3) 硬急停门限
   扇区内最近距离 < emergency_stop_m（默认 0.40 m，略大于车半径 0.315）
   → 立即 factor=0。因为扇区跟着运动方向，所以"想倒车出去"时扇区会转开，
   不会把自己锁死。

【接线】controller_server → /cmd_vel_nav_raw → 本节点 → /cmd_vel_nav → twist_mux
================================================================================
"""
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32
from tf2_ros import Buffer, TransformException, TransformListener

from sentry_navigation.corner_speed_profile import (
    heading_change,
    max_curvature,
    path_ahead,
    smooth_points,
    speed_limit,
)


class CornerSpeedLimiter(Node):
    def __init__(self):
        super().__init__("corner_speed_limiter")
        d = self.declare_parameter
        # ---- 速度剖面 ----
        d("enabled", True)
        d("v_top", 2.2)
        d("v_min", 1.20)
        d("a_lat", 4.0)
        d("a_brake", 3.0)
        d("lookahead_m", 1.2)
        d("turn_gain", 0.35)
        d("smooth_window", 7)
        d("factor_slew_per_s", 2.5)
        # ---- 近场扇区 ----
        d("scan_topic", "/scan")
        d("scan_half_angle_deg", 60.0)      # 扇区半宽，跟着运动方向
        d("obstacle_slow_start_m", 1.60)
        d("stop_clearance_m", 0.45)
        # ---- 突发障碍急停 ----
        d("emergency_stop_m", 0.40)         # 硬门限（略大于车半径 0.315）
        d("sudden_appear_far_m", 2.00)      # 上一帧"这么远或更远"算空地
        d("sudden_appear_near_m", 1.00)     # 这一帧"这么近"算突然出现
        d("approach_rate_mps", 1.20)        # 接近速率门限
        d("brake_latch_sec", 0.60)          # 急停锁存时长
        d("emergency_slew_bypass", True)    # 急停绕过斜率限制（立即停）
        # ---- 其他 ----
        d("scan_timeout_sec", 0.3)
        d("path_timeout_sec", 1.0)
        d("rate_hz", 20.0)
        d("cmd_in_topic", "/cmd_vel_nav_raw")
        d("cmd_out_topic", "/cmd_vel_nav")

        gp = self.get_parameter
        self.enabled = bool(gp("enabled").value)
        self.v_top = float(gp("v_top").value)
        self.v_min = float(gp("v_min").value)
        self.a_lat = float(gp("a_lat").value)
        self.a_brake = float(gp("a_brake").value)
        self.lookahead = float(gp("lookahead_m").value)
        self.turn_gain = float(gp("turn_gain").value)
        self.window = int(gp("smooth_window").value)
        self.slew = float(gp("factor_slew_per_s").value)
        self.scan_half = math.radians(float(gp("scan_half_angle_deg").value))
        self.obs_start = float(gp("obstacle_slow_start_m").value)
        self.stop_clear = float(gp("stop_clearance_m").value)
        self.emergency_m = float(gp("emergency_stop_m").value)
        self.appear_far = float(gp("sudden_appear_far_m").value)
        self.appear_near = float(gp("sudden_appear_near_m").value)
        self.approach = float(gp("approach_rate_mps").value)
        self.latch_sec = float(gp("brake_latch_sec").value)
        self.bypass = bool(gp("emergency_slew_bypass").value)
        self.scan_timeout = float(gp("scan_timeout_sec").value)
        self.path_timeout = float(gp("path_timeout_sec").value)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self._scan = None
        self._scan_recv_ns = None
        self._path = None
        self._path_recv_ns = 0
        self._motion_yaw = 0.0            # 运动方向（base 系），扇区中心
        self._front_range = float("inf")  # 扇区内最近距离
        self._prev_range = float("inf")
        self._prev_range_ns = 0
        self._brake_until_ns = 0
        self._factor = 1.0
        self._last_tick_ns = None
        self._reason = "straight"
        self._emergency = False

        self.create_subscription(Path, "/plan", self._on_plan, 5)
        self.create_subscription(LaserScan, str(gp("scan_topic").value), self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Twist, str(gp("cmd_in_topic").value), self._on_cmd, 5)
        self.pub_cmd = self.create_publisher(Twist, str(gp("cmd_out_topic").value), 10)
        self.pub_dbg = self.create_publisher(Float32, "/corner_speed_limit", 10)
        self.pub_brake = self.create_publisher(Bool, "/corner_brake_state", 10)

        self.create_timer(1.0 / float(gp("rate_hz").value), self._tick)
        self.get_logger().info(
            f"corner_speed_limiter v2: v=[{self.v_min:.2f},{self.v_top:.2f}] m/s, "
            f"扇区±{math.degrees(self.scan_half):.0f}°(随运动方向), "
            f"急停 {self.emergency_m:.2f} m / 锁存 {self.latch_sec:.2f} s")

    # ------------------------------------------------------------------ 输入
    def _on_plan(self, msg: Path) -> None:
        self._path = msg
        self._path_recv_ns = self.get_clock().now().nanoseconds

    def _on_cmd(self, msg: Twist) -> None:
        # 扇区中心跟着"运动方向"：全向底盘横移时，车头方向不是危险方向
        if math.hypot(msg.linear.x, msg.linear.y) > 0.02:
            self._motion_yaw = math.atan2(msg.linear.y, msg.linear.x)
        # Re-evaluate the cached observation before forwarding a changed direction.
        if self.enabled:
            if self._scan is not None:
                self._measure_scan(self._scan, cached=True)
            self._tick()

        out = Twist()
        speed = math.hypot(msg.linear.x, msg.linear.y)
        if self._emergency or not math.isfinite(speed):
            self.pub_cmd.publish(out)
            return
        scale = self._factor
        if self.enabled and speed > self.v_top:
            scale *= self.v_top / speed
        out.linear.x = msg.linear.x * scale
        out.linear.y = msg.linear.y * scale
        out.linear.z = msg.linear.z
        # 角速度不缩放：全向底盘的转向是独立自由度
        out.angular = msg.angular
        self.pub_cmd.publish(out)

    def _on_scan(self, msg: LaserScan) -> None:
        now = self.get_clock().now().nanoseconds
        self._check_clock(now)
        stamp = msg.header.stamp
        observed = stamp.sec * 1_000_000_000 + stamp.nanosec
        if not 0 <= now - observed <= self.scan_timeout * 1e9:
            return
        if self._scan_recv_ns is not None and observed <= self._scan_recv_ns:
            return
        self._scan = msg
        self._scan_recv_ns = observed
        self._measure_scan(msg)

    def _measure_scan(self, msg: LaserScan, *, cached=False) -> None:
        """Measure the current motion sector in the latest scan."""
        best = float("inf")
        amin, inc = msg.angle_min, msg.angle_increment
        lo, hi = msg.range_min, msg.range_max
        for i, r in enumerate(msg.ranges):
            if not (lo <= r <= hi):
                continue
            da = math.atan2(math.sin(amin + i * inc - self._motion_yaw),
                            math.cos(amin + i * inc - self._motion_yaw))
            if -self.scan_half <= da <= self.scan_half and r < best:
                best = r
        self._front_range = best
        if cached:
            # Reproject the previous sample without advancing the scan clock.
            self._prev_range = best
            return

        now_ns = self._scan_recv_ns
        dt = (now_ns - self._prev_range_ns) * 1e-9 if self._prev_range_ns else 0.0

        if math.isfinite(best):
            # ① 突然出现：上一帧是空地，这一帧很近
            was_empty = (not math.isfinite(self._prev_range)) or self._prev_range > self.appear_far
            if was_empty and best < self.appear_near:
                self._latch(now_ns, f"突发障碍 {best:.2f} m（上一帧 {self._fmt_prev()}）")
            # ② 接近过快：相当于对方在朝你冲
            elif dt > 1e-3 and math.isfinite(self._prev_range):
                rate = (self._prev_range - best) / dt
                if rate > self.approach:
                    self._latch(now_ns, f"接近过快 {rate:.1f} m/s（{self._prev_range:.2f}→{best:.2f} m）")
        self._prev_range = best
        self._prev_range_ns = now_ns

    def _fmt_prev(self) -> str:
        return "空地" if not math.isfinite(self._prev_range) else f"{self._prev_range:.2f} m"

    def _latch(self, now_ns: int, why: str) -> None:
        self._brake_until_ns = now_ns + int(self.latch_sec * 1e9)
        self.get_logger().warn(f"急停锁存 {self.latch_sec:.2f}s：{why}")

    # ------------------------------------------------------------------ 计算
    def _robot_xy(self, frame: str):
        try:
            tf = self.tf_buffer.lookup_transform(frame or "map", "base_footprint", rclpy.time.Time())
        except TransformException:
            return None
        return (tf.transform.translation.x, tf.transform.translation.y)

    def _check_clock(self, now):
        if ((self._last_tick_ns is not None and now < self._last_tick_ns)
                or (self._scan_recv_ns is not None and now < self._scan_recv_ns)):
            self._last_tick_ns = self._scan_recv_ns = None
            self._path = self._scan = None
            self._brake_until_ns = self._prev_range_ns = 0
            self._front_range = self._prev_range = float("inf")
            self._factor = 0.0 if self.enabled else 1.0

    def _tick(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        self._check_clock(now_ns)
        v_lim, reason, dtheta_deg = self.v_top, "straight", 0.0

        if self.enabled and self._path is not None and len(self._path.poses) > 2:
            age = (now_ns - self._path_recv_ns) * 1e-9
            if 0.0 <= age <= self.path_timeout:
                xy = self._robot_xy(self._path.header.frame_id)
                if xy is not None:
                    pts = smooth_points(
                        [(p.pose.position.x, p.pose.position.y) for p in self._path.poses],
                        window=self.window)
                    ahead = path_ahead(pts, xy, self.lookahead)
                    dt_rad = heading_change(ahead)
                    dtheta_deg = math.degrees(dt_rad)
                    v_lim, reason = speed_limit(
                        self.v_top, self.v_min,
                        kappa=max_curvature(ahead), dtheta=dt_rad,
                        d_front=self._front_range,
                        a_lat=self.a_lat, a_brake=self.a_brake,
                        turn_gain=self.turn_gain,
                        v_ratio_min=self.v_min / max(self.v_top, 1e-3),
                        stop_clearance=self.stop_clear,
                        obstacle_slow_start=self.obs_start)
        obstacle_limit = self.v_top
        if self.enabled:
            obstacle_limit, _ = speed_limit(
                self.v_top, self.v_min, d_front=self._front_range,
                a_brake=self.a_brake, stop_clearance=self.stop_clear,
                obstacle_slow_start=self.obs_start)

            if obstacle_limit < v_lim:
                v_lim, reason = obstacle_limit, "obstacle"

        # ---- 急停判定 ----
        latched = now_ns < self._brake_until_ns
        too_close = self._front_range < self.emergency_m
        scan_age = ((now_ns - self._scan_recv_ns) * 1e-9
                    if self._scan_recv_ns is not None else float("inf"))
        scan_stale = not 0.0 <= scan_age <= self.scan_timeout
        emergency = self.enabled and (latched or too_close or scan_stale)
        was_emergency = self._emergency
        if emergency:
            reason = "brake"
            if too_close and not latched:
                self._latch(now_ns, f"距离过近 {self._front_range:.2f} m")
            self._emergency = True
        else:
            self._emergency = False

        # ---- 限幅 + 斜率限制 ----
        if emergency and not was_emergency:
            self.pub_cmd.publish(Twist())

        target = max(0.0, min(self.v_top, v_lim)) / max(self.v_top, 1e-3)
        dt = (max(0, now_ns - self._last_tick_ns) * 1e-9
              if self._last_tick_ns is not None else 0.0)
        self._last_tick_ns = now_ns
        step = self.slew * dt
        if emergency and (self.bypass or scan_stale):
            self._factor = 0.0                       # 立即停，不等斜率
        elif emergency:
            self._factor = max(0.0, self._factor - step)
        else:
            self._factor += max(-step, min(step, target - self._factor))
        # A tighter turn target must never hide the hard braking ceiling.
        ceiling = obstacle_limit / max(self.v_top, 1e-3)
        self._factor = max(0.0, min(1.0, ceiling, self._factor))

        new_v = self._factor * self.v_top
        if reason != self._reason:
            self.get_logger().info(
                f"限速依据 {self._reason} -> {reason}：{new_v:.2f} m/s"
                f"（前方 {dtheta_deg:.0f}° 转角，扇区内最近 {self._front_range:.2f} m）")
            self._reason = reason
        self.pub_dbg.publish(Float32(data=float(new_v)))
        self.pub_brake.publish(Bool(data=bool(self._emergency)))


def main(args=None):
    rclpy.init(args=args)
    node = CornerSpeedLimiter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
