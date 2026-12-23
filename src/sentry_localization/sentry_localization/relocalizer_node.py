#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：启动区开局点云配准重定位与定位监测节点 (relocalizer_node.py)
运行平台：Nano-B (192.168.10.2)
订阅话题：/perception/obstacle_cloud (PointCloud2, base_footprint) + TF(odom -> base_footprint)
发布话题：TF(map -> odom) + /localization/status (INIT / CONVERGED / FAILED)

【代码要求与队员改进思考方向】
  哨兵上电摆放在红/蓝启动区后，需将雷达当前扫到的赛场边界与已知地图配准，发布稳定的 `map -> odom`。
  现有基线代码的局限（请定位组思考优化）：
    1. 当前仅用 2D 栅格障碍点做基础点到点 ICP，而 2027 RMUL 12m×8m 赛场具有中心对称特征，
       若上场摆放朝向偏差较大，容易陷入局部极小值；
    2. 实车采完三维 `.pcd` 地图后，建议评估切换为 `third_party.repos` 中的 3D `small_gicp`
       利用高地挡板三维特征消除对称歧义，并在被冲撞打滑后触发更可靠的自动重定位。
================================================================================
"""
from collections import deque
import math
from pathlib import Path
from typing import Tuple

from geometry_msgs.msg import TransformStamped
import numpy as np
import rclpy
from rclpy.clock import JumpThreshold
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial import cKDTree
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String, UInt64MultiArray
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener
import yaml


_WAIT_FOR_EPOCH = object()
_MAX_AGE_NS = 500_000_000  # wheel TF and recovery clouds


def _pose_to_mat(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def _load_occupancy_obstacles(yaml_path: Path) -> np.ndarray:
    meta = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    raw = (yaml_path.parent / meta["image"]).read_bytes()
    parts = raw.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    img = np.frombuffer(parts[3], dtype=np.uint8, count=w * h).reshape(h, w)
    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])
    rows, cols = np.nonzero(img < 50)
    return np.stack([ox + (cols + 0.5) * res, oy + (h - rows - 0.5) * res], axis=1)


def _icp_2d(src: np.ndarray, tree: cKDTree, init_mat: np.ndarray) -> Tuple[np.ndarray, float, float]:
    cur = init_mat.copy()
    rmse, inlier = float("inf"), 0.0
    for it in range(35):
        moved = src @ cur[:2, :2].T + cur[:2, 2]
        dist, idx = tree.query(moved, k=1)
        mask = dist < max(0.15, 1.0 * (0.85**it))
        if mask.sum() < 10:
            break
        p, q = moved[mask], tree.data[idx[mask]]
        pc, qc = p.mean(axis=0), q.mean(axis=0)
        u, _, vt = np.linalg.svd((p - pc).T @ (q - qc))
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[-1, :] *= -1
            r = vt.T @ u.T
        t = qc - r @ pc
        step = np.eye(3)
        step[:2, :2], step[:2, 2] = r, t
        cur = step @ cur
        rmse = float(np.sqrt(np.mean(np.sum((p @ r.T + t - q) ** 2, axis=1))))
        inlier = float(mask.mean())
    return cur, rmse, inlier


def _fusion_pair_ns():
    from ament_index_python.packages import get_package_share_directory

    path = Path(get_package_share_directory("sentry_perception")) / "config/perception_filter.yaml"
    params = yaml.safe_load(path.read_text(encoding="utf-8"))["cloud_fusion_node"]["ros__parameters"]
    gap = float(params["max_pair_dt"])
    if not 0 <= gap < _MAX_AGE_NS * 1e-9:
        raise ValueError("max_pair_dt must be non-negative and shorter than the cloud timeout")
    return math.ceil(gap * 1e9)


class RelocalizerNode(Node):
    """开局 2D ICP 重定位基线节点。"""

    def __init__(self) -> None:
        super().__init__("relocalizer_node")
        self.declare_parameter("map_yaml", "")
        self.declare_parameter("robot_color", "red")
        self.declare_parameter("red_start_pose", [1.25, 6.75, -0.7854])
        self.declare_parameter("blue_start_pose", [10.75, 1.25, 2.3562])
        self.declare_parameter("cloud_topic", "/perception/obstacle_cloud")
        self.declare_parameter("frames_to_accumulate", 6)
        self.declare_parameter("rmse_ok", 0.10)
        self.declare_parameter("inlier_ok", 0.55)
        self.declare_parameter("recheck_period_sec", 5.0)
        self.declare_parameter("recheck_jump_m", 0.25)

        map_yaml = str(self.get_parameter("map_yaml").value)
        if not map_yaml:
            from ament_index_python.packages import get_package_share_directory

            map_yaml = str(
                Path(get_package_share_directory("sentry_navigation"))
                / "maps/rmul_2027/occupancy/rmul_2027.yaml"
            )
        self.tree = cKDTree(_load_occupancy_obstacles(Path(map_yaml)))

        color = str(self.get_parameter("robot_color").value).lower()
        sx, sy, syaw = self.get_parameter("red_start_pose" if color == "red" else "blue_start_pose").value
        self.init_guess = _pose_to_mat(float(sx), float(sy), float(syaw))
        self.n_frames = int(self.get_parameter("frames_to_accumulate").value)
        self.rmse_ok = float(self.get_parameter("rmse_ok").value)
        self.inlier_ok = float(self.get_parameter("inlier_ok").value)
        self.recheck_period = float(self.get_parameter("recheck_period_sec").value)
        self.recheck_jump = float(self.get_parameter("recheck_jump_m").value)
        if not all(math.isfinite(v) and v > 0 for v in (self.recheck_period, self.recheck_jump)):
            raise ValueError("recheck_period_sec and recheck_jump_m must be finite and positive")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self)
        self.status_pub = self.create_publisher(String, "/localization/status", 5)

        self._wheel_odom = self.declare_parameter("wheel_odom", False).value
        self._epochs = deque(maxlen=32)
        self._pending_epoch = self._pending_match = None
        if self._wheel_odom:
            self._pair_ns = _fusion_pair_ns()
            self.create_subscription(UInt64MultiArray, "/chassis/odom_epoch", self._on_epoch, 10)
        self._wheel_sample = None  # (publisher GID, bridge epoch), stamp, trusted map pose
        self._trusted_stamp = self._recovery_started = None
        self._recovery_seed = self._candidate = None
        self._cloud_stamp = None
        self._frames = []
        self._t_map_odom = None
        self._last_check = self._last_seen = self.get_clock().now()
        self._clock_rewound = False
        self._jump_handle = self.get_clock().create_jump_callback(
            JumpThreshold(min_forward=None, min_backward=Duration(nanoseconds=-1), on_clock_change=False),
            post_callback=self._on_rewind)
        self._status = "INIT"
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.create_subscription(PointCloud2, str(self.get_parameter("cloud_topic").value), self._on_cloud, qos)
        self.create_timer(0.1, self._on_timer)

    def _on_rewind(self, _jump):
        # The clock may catch up before the next cloud or timer callback.
        # Clear dynamic TF before new samples arrive. Static transforms survive.
        self.tf_buffer.clear()
        self._clock_rewound = True

    def _check_time(self, now) -> None:
        elapsed = (now - self._last_check).nanoseconds * 1e-9
        previous, self._last_seen = self._last_seen, now
        if self._clock_rewound or now < previous or elapsed < 0:
            if not self._clock_rewound:
                self.tf_buffer.clear()
            self._clock_rewound = False
            self._recovery_started = None
            self._cloud_stamp = None
            self._frames.clear()
            self._last_check = now
            self._epochs.clear()
            self._pending_epoch = self._pending_match = None
            self._t_map_odom = self._wheel_sample = self._trusted_stamp = None
            self._recovery_seed = self._candidate = None
            self._set_status("INIT")
        elif self._status == "CONVERGED" and elapsed > 2 * self.recheck_period:
            # Allow one missed recheck, then require a new batch of observations.
            self._frames.clear()
            self._set_status("FAILED")

    def _on_epoch(self, msg: UInt64MultiArray) -> None:
        if len(msg.data) < 3:
            return
        ns, epoch, *gid = msg.data
        if any(value > 255 for value in gid):
            return
        self._epochs.append((ns, (bytes(gid), epoch)))
        if ns not in (self._pending_match, self._pending_epoch):
            return
        now = self.get_clock().now()
        self._check_time(now)
        if not 0 <= now.nanoseconds - ns <= _MAX_AGE_NS:
            return
        retry_timer = ns == self._pending_epoch
        if retry_timer:
            self._pending_epoch = None
        if ns == self._pending_match:
            self._pending_match = None
            if self._wheel_sample is not None and ns < self._wheel_sample[1].nanoseconds:
                # A newer verified sample has already superseded this batch.
                self._frames.clear()
                return
            self._try_match(now, ns)
            retry_timer = self._status == "CONVERGED"
        if retry_timer:
            self._on_timer(ns)

    def _odom_pose(self, now, retry_ns=None, *, for_match=False):
        # A newer TF may already be buffered by the time the original tag arrives.
        query = rclpy.time.Time(nanoseconds=retry_ns or 0, clock_type=now.clock_type)
        try:
            tf = self.tf_buffer.lookup_transform("odom", "base_footprint", query,
                                                 timeout=Duration(seconds=0 if self._wheel_odom else 0.02))
        except TransformException:
            return None
        q, t = tf.transform.rotation, tf.transform.translation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        pose = _pose_to_mat(t.x, t.y, yaw)
        if not self._wheel_odom:
            return pose

        publishers = self.get_publishers_info_by_topic("/chassis/odom")
        stamp = rclpy.time.Time.from_msg(tf.header.stamp)
        if len(publishers) != 1 or not 0 <= (now - stamp).nanoseconds <= _MAX_AGE_NS:
            return None
        if retry_ns is not None and stamp.nanoseconds != retry_ns:
            return None
        # Match the exact TF sample, never the last tag delivered by DDS.
        sources = {source for ns, source in self._epochs if ns == stamp.nanoseconds}
        gid = bytes(publishers[0].endpoint_gid)
        if not sources:
            if self._wheel_sample is not None and self._status == "CONVERGED":
                (last_gid, _), verified, _ = self._wheel_sample
                if gid != last_gid or not 0 <= (now - verified).nanoseconds <= _MAX_AGE_NS:
                    return None
            if for_match:
                self._pending_match = stamp.nanoseconds
            elif self._pending_epoch is None or now.nanoseconds - self._pending_epoch > _MAX_AGE_NS:
                self._pending_epoch = stamp.nanoseconds
            return _WAIT_FOR_EPOCH
        if len(sources) != 1:
            return None
        source = sources.pop()
        if source[0] != gid:  # Also enforce this before the very first ICP fit.
            return None
        if self._wheel_sample is not None:
            (old_gid, old_epoch), old_stamp, last_pose = self._wheel_sample
            # Discovery and TF are independent. Neither can advance the origin alone.
            if (source[0] != old_gid) != (source[1] != old_epoch) or stamp < old_stamp:
                return None
            if source[0] != old_gid or self._recovery_seed is not None:
                # Only the first accepted restart gets a minimum verification period.
                age = (now - self._trusted_stamp).nanoseconds * 1e-9
                limit = 2 * self.recheck_period
                if source[0] == old_gid and self._recovery_started is not None:
                    accepted = (self._recovery_started - self._trusted_stamp).nanoseconds * 1e-9
                    limit = max(limit, accepted + self.recheck_period)
                if not 0 <= age <= limit:
                    return None
            if source[0] != old_gid:
                # Reject cached TF and ambiguous restarts far from the new origin.
                gap = (stamp - old_stamp).nanoseconds * 1e-9
                if not (0 < gap <= 2 * self.recheck_period and
                        math.hypot(t.x, t.y) <= self.recheck_jump and abs(yaw) <= 0.25):
                    return None
                if self._recovery_started is None:
                    self._recovery_started = now
                self._recovery_seed = last_pose
                self._cloud_stamp = stamp
                self._wheel_sample = (source, stamp, last_pose)
                self._set_status("FAILED")
                self.get_logger().warn("Wheel odometry restarted, verifying map alignment")
        if not for_match:
            self._pending_epoch = None
        if self._status == "CONVERGED" and not for_match:
            self._trusted_stamp = stamp
            self._wheel_sample = (source, stamp, self._t_map_odom @ pose)
        self._sample_source = source, stamp
        return pose

    def _on_cloud(self, msg: PointCloud2) -> None:
        now = self.get_clock().now()
        self._check_time(now)
        if self._pending_match is not None:
            # Keep this batch paired with its original TF until the tag arrives.
            if 0 <= now.nanoseconds - self._pending_match <= _MAX_AGE_NS:
                return
            self._pending_match = None
            self._frames.clear()
        if self._recovery_seed is not None:
            stamp = rclpy.time.Time.from_msg(msg.header.stamp)
            # Fusion stamps the newest input. Even the oldest input must be
            # newer than the restart or the previous accepted cloud (across batches).
            gap_ns = (stamp - self._cloud_stamp).nanoseconds
            if gap_ns <= self._pair_ns or not 0 <= (now - stamp).nanoseconds <= _MAX_AGE_NS:
                return
            if gap_ns > _MAX_AGE_NS:
                self._frames.clear()
                self._candidate = None
        pts = np.array(
            [[p[0], p[1]] for p in point_cloud2.read_points(msg, field_names=("x", "y"), skip_nans=True)],
            dtype=np.float64,
        )
        if len(pts) < 20:
            return
        if self._recovery_seed is not None:
            self._cloud_stamp = stamp
        self._frames.append(pts)
        if len(self._frames) > self.n_frames:
            self._frames.pop(0)

        if len(self._frames) >= self.n_frames:
            self._try_match(now)

    def _try_match(self, now, retry_ns=None):
        elapsed = (now - self._last_check).nanoseconds * 1e-9
        if self._t_map_odom is not None and self._recovery_seed is None and 0 <= elapsed < self.recheck_period:
            return
        t_odom_base = self._odom_pose(now, retry_ns, for_match=True)
        if t_odom_base is _WAIT_FOR_EPOCH:
            return
        self._pending_match = None
        self._last_check = now
        if t_odom_base is None or not self._frames:
            if self._t_map_odom is not None:
                self._set_status("FAILED")
            elif self._wheel_odom:
                self._frames.clear()
            return

        anchor = self._recovery_seed if self._recovery_seed is not None else self._t_map_odom
        guess = self.init_guess if anchor is None else anchor @ t_odom_base
        t_map_base, rmse, inlier = _icp_2d(np.vstack(self._frames), self.tree, guess)
        # Compare the corrected base position, not the translation of the odom origin.
        jump = np.linalg.norm(t_map_base[:2, 2] - guess[:2, 2])
        if not (rmse < self.rmse_ok and inlier > self.inlier_ok
                and np.isfinite(t_map_base).all()
                and (self._t_map_odom is None or jump <= self.recheck_jump)):
            self._set_status("FAILED")
            return
        alignment = t_map_base @ np.linalg.inv(t_odom_base)
        if self._recovery_seed is not None:
            correction = np.linalg.inv(guess) @ t_map_base
            if abs(math.atan2(correction[1, 0], correction[0, 0])) > math.radians(15):
                self._set_status("FAILED")
                return
            # Require two disjoint batches agreeing within 5 cm and 5 degrees.
            self._frames.clear()
            prev = self._candidate
            self._candidate = alignment
            if prev is None:
                return
            delta = np.linalg.inv(prev) @ alignment
            if (np.linalg.norm(delta[:2, 2]) > 0.05 or
                    abs(math.atan2(delta[1, 0], delta[0, 0])) > math.radians(5)):
                return
            self._recovery_seed = self._candidate = self._recovery_started = None
        if self._wheel_odom:
            self._wheel_sample = (*self._sample_source, t_map_base)
            self._trusted_stamp = self._sample_source[1]
            self._pending_epoch = None
        self._t_map_odom = alignment
        self._set_status("CONVERGED")

    def _set_status(self, status: str) -> None:
        if status == "FAILED" and self._wheel_odom:
            self._pending_epoch = self._pending_match = self._candidate = None
            self._frames.clear()
        self._status = status
        self.status_pub.publish(String(data=status))

    def _on_timer(self, retry_ns=None) -> None:
        now = self.get_clock().now()
        previous = self._status
        self._check_time(now)
        if self._wheel_odom and self._t_map_odom is not None:
            pose = self._odom_pose(now, retry_ns)
            if pose is _WAIT_FOR_EPOCH:
                return
            if pose is None:
                self._set_status("FAILED")
                return
        if self._status != "CONVERGED":
            if previous == self._status:
                self.status_pub.publish(String(data=self._status))
            return
        x = float(self._t_map_odom[0, 2])
        y = float(self._t_map_odom[1, 2])
        yaw = math.atan2(float(self._t_map_odom[1, 0]), float(self._t_map_odom[0, 0]))

        tf = TransformStamped()
        tf.header.stamp = (now if retry_ns is None else self._wheel_sample[1]).to_msg()
        tf.header.frame_id = "map"
        tf.child_frame_id = "odom"
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw * 0.5), math.cos(yaw * 0.5)
        self.tf_pub.sendTransform(tf)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RelocalizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
