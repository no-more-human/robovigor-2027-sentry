#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：双雷达点云投影、车身自滤除与融合节点 (cloud_fusion_node.py)
运行平台：Nano-B (192.168.10.2) / PC Gazebo 仿真

【2026-12-13 v3：两颗雷达的"数据统一"】
  1. 按源分层：Mid-360S 走"远场带"(0.08~0.65 m、12 m)，Odin1 走"近场带"
     (0.02~0.35 m、3.5 m)。原来两颗雷达共用一个高度带和量程，
     结果 Odin 的近场优势被 0.08 m 下限裁掉、Mid-360S 又被 3 m 截断。
  2. 时间窗配对：两路帧的时间差超过 max_pair_dt（默认 60 ms）就优先保留全向 Mid，
     绝不把 100 ms 前的 Odin 帧和刚到的 Mid-360S 帧混在一起（那是"假统一"）。
  3. 时间戳与 TF：输出用参与融合的最新输入帧时间戳；TF 按各自帧的时间查。
     大 Yaw 以 3 rad/s 转动时，一帧内相位差 17°，用"最新 TF"投会把 5 m 处的墙抹开 1.5 m。
  4. 单帧不重复发布：输入没更新就不发（原来 15 Hz 定时器把同一帧发两遍，位置还不一样）。
  5. 某一路雷达静默 2 s 打 WARN（原来静默 continue，"名义双雷达、实际单雷达"无人发现）。
  6. 读点/建点云走 numpy 直通，去掉 .tolist() + create_cloud_xyz32。
================================================================================
"""
import math

import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

_DATATYPE_TO_NP = {
    PointField.INT8: "<i1", PointField.UINT8: "<u1",
    PointField.INT16: "<i2", PointField.UINT16: "<u2",
    PointField.INT32: "<i4", PointField.UINT32: "<u4",
    PointField.FLOAT32: "<f4", PointField.FLOAT64: "<f8",
}


def _quat_trans_to_mat(qx, qy, qz, qw, tx, ty, tz):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        return np.eye(4)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    mat[:3, 3] = [tx, ty, tz]
    return mat


def _xyz_from_msg(msg):
    n = int(msg.width) * int(msg.height)
    if n == 0 or len(msg.data) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    step = int(msg.point_step)
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    usable = min(n, len(buf) // max(step, 1))
    if usable == 0:
        return np.zeros((0, 3), dtype=np.float64)
    mat = buf[: usable * step].reshape(usable, step)
    out = np.empty((usable, 3), dtype=np.float64)
    for i, name in enumerate(("x", "y", "z")):
        f = next((f for f in msg.fields if f.name == name), None)
        if f is None:
            return np.zeros((0, 3), dtype=np.float64)
        dt = np.dtype(_DATATYPE_TO_NP[int(f.datatype)]).newbyteorder(">" if msg.is_bigendian else "<")
        col = np.ascontiguousarray(mat[:, int(f.offset): int(f.offset) + dt.itemsize])
        out[:, i] = col.view(dt).reshape(-1)
    good = np.all(np.isfinite(out), axis=1)
    return out[good]


class CloudFusionNode(Node):
    def __init__(self):
        super().__init__("cloud_fusion_node")
        d = self.declare_parameter
        d("target_frame", "base_footprint")
        d("mid360_topic", "/mid360s/points")
        d("odin_topic", "/manifold/device0/cloud/raw")
        d("output_topic", "/perception/obstacle_cloud")
        d("enable_odin", True)
        d("publish_hz", 10.0)
        d("max_cloud_age_sec", 0.30)
        d("stale_warn_sec", 2.0)
        d("max_pair_dt", 0.06)          # 两路时间差超过它就优先保留全向 Mid
        d("voxel_size", 0.04)
        d("range_min", 0.15)
        d("body_half_x", 0.315)
        d("body_half_y", 0.315)
        d("body_z_min", -0.05)
        d("body_z_max", 0.80)
        # 远场：Mid-360S
        d("mid360_range_max", 12.0)
        d("mid360_z_min", 0.08)
        d("mid360_z_max", 0.65)
        # 近场：Odin1 Lite
        d("odin_range_max", 3.5)
        d("odin_z_min", 0.02)
        d("odin_z_max", 0.35)

        g = self.get_parameter
        self.target_frame = str(g("target_frame").value)
        self.voxel = float(g("voxel_size").value)
        self.max_age = float(g("max_cloud_age_sec").value)
        self.stale_warn = float(g("stale_warn_sec").value)
        self.max_pair_dt = float(g("max_pair_dt").value)
        self.r_min = float(g("range_min").value)
        self.bx = float(g("body_half_x").value)
        self.by = float(g("body_half_y").value)
        self.bz_min = float(g("body_z_min").value)
        self.bz_max = float(g("body_z_max").value)
        self.enable_odin = bool(g("enable_odin").value)
        self.spec = {
            "mid360": dict(zmin=float(g("mid360_z_min").value), zmax=float(g("mid360_z_max").value),
                           rmax=float(g("mid360_range_max").value), warn=None),
            "odin": dict(zmin=float(g("odin_z_min").value), zmax=float(g("odin_z_max").value),
                         rmax=float(g("odin_range_max").value), warn=None),
        }

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=2)

        self._latest = {"mid360": None, "odin": None}
        self._last_warn_ns = {"mid360": 0, "odin": 0}
        self._last_pub_key = None

        self.create_subscription(PointCloud2, str(g("mid360_topic").value),
                                 lambda m: self._store("mid360", m), qos)
        if self.enable_odin:
            self.create_subscription(PointCloud2, str(g("odin_topic").value),
                                     lambda m: self._store("odin", m), qos)

        self.pub = self.create_publisher(PointCloud2, str(g("output_topic").value), 5)
        self.create_timer(1.0 / float(g("publish_hz").value), self._on_timer)
        self.get_logger().info(
            "CloudFusionNode v3: mid360 z=[%.2f,%.2f] r<=%.1fm | odin z=[%.2f,%.2f] r<=%.1fm | "
            "pair_dt<=%.0fms | body=±%.2fm" % (
                self.spec["mid360"]["zmin"], self.spec["mid360"]["zmax"], self.spec["mid360"]["rmax"],
                self.spec["odin"]["zmin"], self.spec["odin"]["zmax"], self.spec["odin"]["rmax"],
                self.max_pair_dt * 1000.0, self.bx))

    # ------------------------------------------------------------------ 输入
    def _store(self, key, msg):
        self._latest[key] = (msg, self.get_clock().now().nanoseconds)

    def _stamp_ns(self, key):
        e = self._latest[key]
        return 0 if e is None else (e[0].header.stamp.sec * 1_000_000_000 + e[0].header.stamp.nanosec)

    # ------------------------------------------------------------------ 过滤
    def _filter(self, pts_lidar, tf_mat, key):
        if len(pts_lidar) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        s = self.spec[key]
        pts = pts_lidar @ tf_mat[:3, :3].T + tf_mat[:3, 3]
        dist = np.hypot(pts[:, 0], pts[:, 1])
        in_body = (((pts[:, 0] / self.bx)**2 + (pts[:, 1] / self.by)**2 <= 1.0)
                   & (pts[:, 2] >= self.bz_min) & (pts[:, 2] <= self.bz_max))
        keep = ((dist >= self.r_min) & (dist <= s["rmax"]) & (~in_body)
                & (pts[:, 2] >= s["zmin"]) & (pts[:, 2] <= s["zmax"]))
        return pts[keep].astype(np.float32)

    def _voxel(self, pts):
        if self.voxel <= 0.0 or len(pts) == 0:
            return pts
        q = np.round(pts / self.voxel).astype(np.int32)
        view = np.ascontiguousarray(q).view([("x", "<i4"), ("y", "<i4"), ("z", "<i4")]).ravel()
        _, idx = np.unique(view, return_index=True)
        return pts[np.sort(idx)]

    # ------------------------------------------------------------------ 主循环
    def _on_timer(self):
        now_ns = self.get_clock().now().nanoseconds
        cand = {}          # key -> (pts, stamp_ns)

        for key in ("mid360", "odin"):
            if key == "odin" and not self.enable_odin:
                continue
            entry = self._latest[key]
            if entry is None:
                self._warn(key, now_ns, "从未收到数据")
                continue
            msg, recv_ns = entry
            if not 0 <= (now_ns - recv_ns) * 1e-9 <= self.max_age:
                self._warn(key, now_ns, f"{(now_ns - recv_ns) * 1e-9:.2f}s 没有新帧")
                continue
            stamp = msg.header.stamp
            try:
                tf = self.tf_buffer.lookup_transform(
                    self.target_frame, msg.header.frame_id, stamp, timeout=Duration(seconds=0.02))
            except TransformException as exc:
                self.get_logger().warn(
                    f"TF {self.target_frame}<-{msg.header.frame_id} missing: {exc}",
                    throttle_duration_sec=2.0)
                continue
            q, t = tf.transform.rotation, tf.transform.translation
            mat = _quat_trans_to_mat(q.x, q.y, q.z, q.w, t.x, t.y, t.z)
            cand[key] = (self._filter(_xyz_from_msg(msg), mat, key),
                         stamp.sec * 1_000_000_000 + stamp.nanosec)

        if not cand:
            return
        if len(cand) == 2:
            skew = abs(cand["mid360"][1] - cand["odin"][1]) * 1e-9
            if skew > self.max_pair_dt:
                # Prefer full coverage unless the Mid frame contains no usable points.
                key = "mid360" if len(cand["mid360"][0]) else "odin"
                cand = {key: cand[key]}

        # Failed transforms remain eligible for retry on the next timer tick.
        key_pair = tuple((key, value[1]) for key, value in cand.items())
        if key_pair == self._last_pub_key:
            return

        clouds = [v[0] for v in cand.values() if len(v[0])]
        stamp_list = [v[1] for v in cand.values()]
        merged = self._voxel(np.vstack(clouds)) if clouds else np.zeros((0, 3), dtype=np.float32)

        hdr = Header()
        if stamp_list:
            newest = max(stamp_list)
            hdr.stamp.sec = int(newest // 1_000_000_000)
            hdr.stamp.nanosec = int(newest % 1_000_000_000)
        else:
            hdr.stamp = self.get_clock().now().to_msg()
        hdr.frame_id = self.target_frame
        self.pub.publish(self._to_msg(hdr, merged.astype(np.float32)))
        self._last_pub_key = key_pair

    def _warn(self, key, now_ns, reason):
        if (now_ns - self._last_warn_ns[key]) * 1e-9 < self.stale_warn:
            return
        self._last_warn_ns[key] = now_ns
        if key == "odin":
            self.get_logger().warn(
                f"Odin 点云 {reason}：近场补盲失效（/scan_near 也没数据）。"
                f"检查 odin_ros_driver_rev1 是否安装、/manifold/device0/cloud/raw 是否在发")
        else:
            self.get_logger().warn(f"Mid-360S 点云 {reason}：检查 livox_ros_driver2")

    @staticmethod
    def _to_msg(hdr, pts):
        msg = PointCloud2()
        msg.header = hdr
        msg.height = 1
        msg.width = int(pts.shape[0])
        msg.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 12
        msg.row_step = 12 * int(pts.shape[0])
        msg.is_dense = True
        msg.data = np.ascontiguousarray(pts).tobytes()
        return msg


def main(args=None):
    rclpy.init(args=args)
    node = CloudFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
