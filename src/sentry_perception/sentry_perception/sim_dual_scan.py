"""Gazebo only: fuse time-aligned PointCloud2 observations for Nav2, never AMCL."""
from collections import deque
import math

import numpy as np


def pair_frames(mid, odin, now, last, age, skew, wait):
    """Queues contain (stamp_ns, cloud). Anchor on Mid's 360-degree view."""
    valid = [(t, m) for t, m in mid if last < t <= now and now-t <= age]
    if not valid:
        return None
    t, m = max(valid, key=lambda x: x[0])
    matches = [(u, o) for u, o in odin if 0 <= now-u <= age and abs(u-t) <= skew]
    if matches:
        return (t, m), min(matches, key=lambda x: abs(x[0]-t))
    if now-t >= wait:
        return (t, m), None
    return None


def filter_xyz(points, transform, low, high, near, far):
    # base_footprint origin is at floor level. Circular exclusion preserves diagonals.
    pts = points @ transform[:3, :3].T + transform[:3, 3]
    r2 = pts[:, 0]**2 + pts[:, 1]**2
    return pts[(r2 >= near**2) & (r2 <= far**2) &
               (pts[:, 2] >= low) & (pts[:, 2] <= high)].astype(np.float32)


def suppress_floor_speckles(points):
    """Only Odin's low band needs local support against simulated range noise."""
    if not len(points):
        return points
    low = points[:, 2] < .12
    if not low.any():
        return points
    # 4 cm horizontal cells, within the configured 3.5 m near field.
    keys = np.floor(points[:, :2] / .04).astype(np.int32)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return points[(~low) | (counts[inv.reshape(-1)] >= 3)]


def project(points, bins=720):
    ranges = np.full(bins, np.inf, dtype=np.float32)
    angle = np.arctan2(points[:, 1], points[:, 0]).astype(np.float64)
    # Nearest half-degree bin, wrapping +pi onto -pi.
    idx = np.rint((angle + np.pi) * (bins / (2*np.pi))).astype(int) % bins
    np.minimum.at(ranges, idx, np.hypot(points[:, 0], points[:, 1]))
    return ranges


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan, PointCloud2
    from std_msgs.msg import Header, String
    from tf2_ros import Buffer, TransformException, TransformListener
    from sentry_perception.cloud_fusion_node import (
        CloudFusionNode, _quat_trans_to_mat, _xyz_from_msg)

    class DualScan(Node):
        def __init__(self):
            super().__init__('sim_dual_scan')
            def param(k, v):
                return self.declare_parameter(k, v).value

            self.fixed_world = param('expect_fixed_world', False)
            self.age = int(param('max_age', .25)*1e9)
            self.compensate = param('motion_compensation', False)
            self.skew = int(param('max_skew', .01)*1e9)
            self.wait = int(param('pair_wait', .065)*1e9)
            self.near = param('range_min', .35)
            self.limits = {
                'mid': param('mid_limits', [.04, .65, 12.]),
                'odin': param('odin_limits', [.065, .65, 3.5])}
            if not 0 < self.skew <= self.wait < self.age <= 300000000:
                raise ValueError('require 0 < max_skew <= pair_wait < max_age <= 0.30')
            for lo, hi, far in self.limits.values():
                if not (0 <= lo < hi and 0 < self.near < far):
                    raise ValueError('invalid height or range window')
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
            self.mid, self.odin = deque(maxlen=5), deque(maxlen=5)
            self.last = self.prev = self.report_at = -1
            self.mode = None
            self.scan_pub = self.create_publisher(LaserScan, '/scan_obstacles', 2)
            self.cloud_pub = self.create_publisher(PointCloud2, '/perception/obstacle_cloud', 2)
            self.status = self.create_publisher(String, '/sim_nav/fusion_status', 2)
            self.create_subscription(PointCloud2, '/mid360s/points',
                                     lambda m: self.store(self.mid, m), qos_profile_sensor_data)
            self.create_subscription(PointCloud2, '/manifold/device0/cloud/raw',
                                     lambda m: self.store(self.odin, m), qos_profile_sensor_data)
            self.create_timer(.02, self.tick)
            self.create_timer(1.0, self.check_alignment)

        def check_alignment(self):
            # Observe only. Never modify the transform or suppress obstacle returns.
            try:
                tr = self.tf.lookup_transform('map', 'world', Time()).transform
            except TransformException:
                self.get_logger().warning('map -> world unavailable')
                return
            p, q = tr.translation, tr.rotation
            yaw = math.degrees(math.atan2(2*(q.w*q.z + q.x*q.y),
                                          1 - 2*(q.y*q.y + q.z*q.z)))
            mode = 'fixed' if self.fixed_world else 'amcl'
            text = f'alignment={mode} map_world_xy=({p.x:.3f},{p.y:.3f}) yaw_deg={yaw:.2f}'
            if self.fixed_world and (math.hypot(p.x, p.y) > .001 or abs(yaw) > .01):
                self.get_logger().warning('Unexpected fixed TF; check duplicate publishers: ' + text)
            else:
                self.get_logger().info(text)

        def store(self, queue, msg):
            t = Time.from_msg(msg.header.stamp).nanoseconds
            if t > 0 and msg.header.frame_id:
                queue.append((t, msg))

        def points(self, entry, anchor, key):
            _, msg = entry
            stamp = Time.from_msg(msg.header.stamp)
            # Direct mode keeps sensor extrinsics but skips world-based time alignment.
            if not self.compensate or stamp.nanoseconds == anchor.nanoseconds:
                tr = self.tf.lookup_transform('base_footprint', msg.header.frame_id, stamp)
            else:
                tr = self.tf.lookup_transform_full(
                    'base_footprint', anchor, msg.header.frame_id, stamp, 'world')
            q, t = tr.transform.rotation, tr.transform.translation
            mat = _quat_trans_to_mat(q.x, q.y, q.z, q.w, t.x, t.y, t.z)
            lo, hi, far = self.limits[key]
            return filter_xyz(_xyz_from_msg(msg), mat, lo, hi, self.near, far)

        def report(self, now, text):
            mode = text.split(' mid=')[0]
            if now >= self.report_at or mode != self.mode:
                self.mode = mode
                self.status.publish(String(data=text))
                if not text.startswith('dual '):
                    self.get_logger().warning(text)
                self.report_at = now + 1000000000

        def tick(self):
            now = self.get_clock().now().nanoseconds
            if now < self.prev:
                self.last = self.report_at = -1
                self.tf.clear()
                self.mid.clear()
                self.odin.clear()
            self.prev = now
            pair = pair_frames(self.mid, self.odin, now, self.last, self.age,
                               self.skew, self.wait)
            if pair is None:
                if self.last < 0 or now-self.last > self.age:
                    self.report(now, 'waiting_mid: no fresh 360 scan')
                return
            mid, odin = pair
            stamp = Time.from_msg(mid[1].header.stamp)
            try:
                a = self.points(mid, stamp, 'mid')
            except TransformException:
                if now-mid[0] >= self.wait:
                    self.report(now, 'waiting_mid_tf')
                return  # retry while TF arrives, never replace 360 coverage with Odin alone
            b = np.empty((0, 3), dtype=np.float32)
            rejected = 0
            state = 'mid_only: no_pair'
            if odin is not None:
                try:
                    raw = self.points(odin, stamp, 'odin')
                    b = suppress_floor_speckles(raw)
                    rejected = len(raw) - len(b)
                    state = 'dual' if len(b) else 'mid_only: odin_empty'
                except TransformException:
                    if now-mid[0] < self.wait:
                        return
                    state = 'mid_only: odin_tf'
            self.last = mid[0]
            # Only consume the matched frame. Keep newer frames for the next cycle.
            if odin is not None:
                while self.odin and self.odin[0][0] <= odin[0]:
                    self.odin.popleft()
            pts = np.vstack((a, b))
            mr, od = project(a), project(b)
            scan = LaserScan()
            scan.header = Header(frame_id='base_footprint', stamp=mid[1].header.stamp)
            scan.angle_min = -math.pi
            scan.angle_increment = 2*math.pi / len(mr)
            scan.angle_max = scan.angle_min + (len(mr)-1)*scan.angle_increment
            scan.scan_time = .1
            scan.time_increment = 0.
            scan.range_min = self.near
            scan.range_max = max(v[2] for v in self.limits.values())
            scan.ranges = np.minimum(mr, od).tolist()
            self.scan_pub.publish(scan)
            if self.cloud_pub.get_subscription_count():
                self.cloud_pub.publish(CloudFusionNode._to_msg(scan.header, pts))
            skew = abs(odin[0]-mid[0])/1e6 if odin else -1.
            self.report(now, f'{state} mid={len(a)} odin={len(b)} '
                        f'odin_bins={np.count_nonzero(od < mr)} dt_ms={skew:.1f} '
                        f'odin_speckles={rejected} '
                        f'merge={"compensated" if self.compensate else "direct"}')

    rclpy.init(args=args)
    node = DualScan()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
