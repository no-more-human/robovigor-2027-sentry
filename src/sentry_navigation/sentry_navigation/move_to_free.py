"""仅供隔离仿真。沿用 Nav2 BackUp action 和主导航限速链路。"""
import math
from threading import Lock
import time

import rclpy
from geometry_msgs.msg import Twist
from nav2_msgs.action import BackUp
from nav2_msgs.msg import Costmap
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from .escape_geometry import Grid, Motion, body_velocity, valid_goal


def seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class MoveToFree(Node):
    def __init__(self):
        super().__init__('move_to_free')
        if not self.get_parameter('use_sim_time').value:
            raise RuntimeError('move_to_free requires simulation time')
        self.directions = self.declare_parameter('directions', 36).value
        self.radius = self.declare_parameter('radius', 0.35).value
        self.margin = self.declare_parameter('margin', 0.10).value
        if not (4 <= self.directions <= 144 and 0.35 <= self.radius <= 1.
                and 0.05 <= self.margin <= 0.5):
            raise ValueError('invalid recovery parameters')
        self.latest = None
        self.busy = Lock()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.cmd = self.create_publisher(Twist, 'cmd_vel_nav_raw', 1)
        self.create_subscription(Costmap, 'local_costmap/costmap_raw', self.receive, 1)
        self.server = ActionServer(
            self, BackUp, 'move_to_free', self.execute,
            callback_group=ReentrantCallbackGroup(), goal_callback=self.accept,
            cancel_callback=lambda _: CancelResponse.ACCEPT)

    def receive(self, msg):
        self.latest = msg

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def accept(self, goal):
        if (not self.get_parameter('use_sim_time').value or goal.target.y or goal.target.z
                or not valid_goal(abs(goal.target.x), goal.speed, seconds(goal.time_allowance))
                or not self.busy.acquire(blocking=False)):
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def observe(self, msg, now):
        meta = msg.metadata
        origin = meta.origin
        q = origin.orientation
        if not (msg.header.frame_id == 'odom' and -0.02 <= now - seconds(msg.header.stamp) <= 0.30
                and abs(q.x)+abs(q.y)+abs(q.z) < 1e-6 and abs(abs(q.w)-1) < 1e-6):
            raise ValueError('stale or incompatible costmap')
        grid = Grid(meta.size_x, meta.size_y, meta.resolution,
                    origin.position.x, origin.position.y, msg.data)
        tf = self.tf.lookup_transform('odom', 'base_footprint', Time())
        p, q = tf.transform.translation, tf.transform.rotation
        if not (-0.03 <= now - seconds(tf.header.stamp) <= 0.20
                and abs(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w - 1) < 0.01
                and math.isfinite(p.x) and math.isfinite(p.y)):
            raise ValueError('stale or invalid TF')
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        return grid, p.x, p.y, yaw

    def run_motion(self, handle, start):
        goal = handle.request
        target, speed = abs(goal.target.x), goal.speed
        limit = seconds(goal.time_allowance)
        wall_start = last_tick = time.monotonic()
        previous = start
        motion = None
        began = start
        while rclpy.ok() and not handle.is_cancel_requested:
            now, wall = self.now(), time.monotonic()
            if now > previous:
                last_tick = wall
            if (now < previous or now-start >= limit or wall-wall_start > limit+1
                    or wall-last_tick > 0.35 or not self.get_parameter('use_sim_time').value):
                raise ValueError('timeout or simulation clock stopped')
            previous = now
            msg = self.latest
            if msg is None or seconds(msg.header.stamp) <= start:
                if motion or now-start > 0.6 or wall-wall_start > 1.0:
                    raise ValueError('no fresh costmap')
                self.cmd.publish(Twist())
                time.sleep(0.05)
                continue
            grid, x, y, yaw = self.observe(msg, now)
            if motion is None:
                angle = grid.choose(x, y, yaw, target, self.radius, self.margin, self.directions)
                if angle is None:
                    raise ValueError('no traversable direction')
                motion = Motion(x, y, angle, target, speed)
                began = now
                self.get_logger().info(f'Selected odom angle {math.degrees(angle):.1f} deg')
            progress = motion.progress(x, y, now-began)
            if grid.score(x, y, motion.angle, max(0., target-progress),
                          self.radius, self.margin) is None:
                raise ValueError('route became blocked')
            handle.publish_feedback(BackUp.Feedback(distance_traveled=progress))
            if progress >= target:
                return True
            if handle.is_cancel_requested:
                break
            if time.monotonic()-wall > 0.1:
                raise ValueError('control computation exceeded 100 ms')
            cmd = Twist()
            cmd.linear.x, cmd.linear.y = body_velocity(motion.angle, yaw, speed)
            self.cmd.publish(cmd)
            time.sleep(0.05)
        return False

    def execute(self, handle):
        start = self.now()
        completed = False
        try:
            try:
                completed = self.run_motion(handle, start)
            except Exception as exc:
                self.get_logger().warning(f'Recovery stopped: {exc}')
            finally:
                if rclpy.ok():
                    self.cmd.publish(Twist())
            if handle.is_cancel_requested:
                handle.canceled()
            elif completed:
                handle.succeed()
            else:
                handle.abort()
            elapsed = Duration(seconds=max(0., self.now()-start))
            return BackUp.Result(total_elapsed_time=elapsed.to_msg())
        finally:
            self.busy.release()


def main(args=None):
    rclpy.init(args=args)
    node = MoveToFree()
    # 控制循环占用一个线程，其他线程继续接收 TF、地图和取消请求。
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
