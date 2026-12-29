#!/usr/bin/env python3
"""Gazebo-only patrol target. Never publishes chassis or hardware commands."""
import math

import rclpy
from action_msgs.msg import GoalStatusArray
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from rv_interfaces.msg import RefereeState
from std_msgs.msg import Bool, Float64, String
from tf2_ros import Buffer, TransformException, TransformListener


def clearance(grid, x, y):
    info = grid.info
    r = info.resolution
    origin = info.origin
    if (not math.isfinite(r) or r <= 0 or abs(origin.orientation.w) < .99999
            or len(grid.data) != info.width * info.height):
        return 0.
    u, v = (x - origin.position.x) / r, (y - origin.position.y) / r
    if not (0 <= u < info.width and 0 <= v < info.height):
        return 0.
    distance = min(u, v, info.width - u, info.height - v) * r
    radius = math.ceil(.7 / r)
    for j in range(max(0, int(v)-radius), min(info.height, int(v)+radius+1)):
        for i in range(max(0, int(u)-radius), min(info.width, int(u)+radius+1)):
            cost = grid.data[j * info.width + i]
            if cost < 0 or cost >= 99:
                distance = min(distance, r * math.hypot(max(0., abs(i+.5-u)-.5),
                                                        max(0., abs(j+.5-v)-.5)))
    return distance


def sweep(elapsed, distance):
    # Rounded triangle, with a smooth start and reduced travel near walls.
    scale = min(1., max(0., (distance - .39) / .21))
    phase = 2 * math.pi * elapsed / 2.8
    return (math.radians(8) * scale * min(1., elapsed)
            * math.asin(.96 * math.sin(phase)) / math.asin(.96))


class Patrol(Node):
    def __init__(self):
        super().__init__('patrol_scan')
        if not self.get_parameter('use_sim_time').value:
            raise RuntimeError('Simulation time required')
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.pub = self.create_publisher(Float64, '/sim/patrol_yaw', 1)
        self.grid = self.ref = self.start = None
        self.estop = self.recovery = self.spin = self.engaged = False
        self.localized = None
        self.last_goal = -1
        self.previous = self.now()
        self.target = 0.
        self.create_subscription(RefereeState, '/referee/state', self.referee, 1)
        self.create_subscription(OccupancyGrid, '/local_costmap/costmap',
                                 lambda m: setattr(self, 'grid', m), 1)
        self.create_subscription(String, '/localization/status',
                                 lambda m: setattr(self, 'localized', m.data == 'CONVERGED'), 1)
        for topic, attr in [('/estop', 'estop'), ('/spin_mode', 'spin')]:
            self.create_subscription(Bool, topic, lambda m, a=attr: setattr(self, a, m.data), 1)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for action in ('navigate_to_pose', 'navigate_through_poses', 'follow_waypoints'):
            self.create_subscription(GoalStatusArray, '/' + action + '/_action/status',
                                     self.navigation, qos)
        self.create_subscription(GoalStatusArray, '/move_to_free/_action/status',
                                 self.recover, qos)
        self.create_timer(.02, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def navigation(self, msg):
        if msg.status_list:
            latest = max(msg.status_list, key=lambda s: Time.from_msg(s.goal_info.stamp).nanoseconds)
            stamp = Time.from_msg(latest.goal_info.stamp).nanoseconds
            if stamp >= self.last_goal:
                self.last_goal = stamp
                self.engaged = latest.status in (1, 2, 4)

    def recover(self, msg):
        self.recovery = any(s.status in (1, 2, 3) for s in msg.status_list)

    def referee(self, msg):
        self.ref = self.now() if (msg.game_progress == 4 and msg.current_hp > 0
                                  and msg.chassis_power_on and not msg.is_weakened) else None

    def space(self, now):
        if (not self.engaged or self.estop or self.recovery or self.spin
                or self.localized is False or self.ref is None or self.grid is None
                or not 0 <= now - self.ref < .5):
            return 0.
        header = self.grid.header
        if not 0 <= now - Time.from_msg(header.stamp).nanoseconds * 1e-9 < 1.5:
            return 0.
        try:
            for frame in ('map', header.frame_id):
                tf = self.tf.lookup_transform(frame, 'base_footprint', Time())
                if abs(now - Time.from_msg(tf.header.stamp).nanoseconds * 1e-9) > 1.2:
                    return 0.
        except TransformException:
            return 0.
        pos = tf.transform.translation
        return clearance(self.grid, pos.x, pos.y)

    def tick(self):
        now = self.now()
        dt = now - self.previous
        self.previous = now
        if dt < 0 or dt > .25:
            self.engaged = False
            self.ref = self.grid = None
            self.last_goal = -1
        distance = self.space(now)
        if distance <= .39:
            self.start = None
            self.target = 0.
        else:
            if self.start is None:
                self.start = now
            error = sweep(now - self.start, distance) - self.target
            self.target += max(-.4 * dt, min(.4 * dt, error))
        self.pub.publish(Float64(data=self.target))


if __name__ == '__main__':
    rclpy.init()
    node = Patrol()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
