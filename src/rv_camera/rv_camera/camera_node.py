#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：ROS 2 相机发布节点 (camera_node.py)
运行平台：Nano-A (自瞄板) / PC 离线视频调试端
发布话题：
  - /camera/image_raw   (sensor_msgs/msg/Image)
  - /camera/camera_info (sensor_msgs/msg/CameraInfo)
思考提示：
  ROS 2 跨进程传 1280x1024 原始图像存在一定序列化拷贝开销；若上车实测延迟偏高，
  可思考如何将相机采集直接内嵌进 autoaim_node 同进程零拷贝调用。
================================================================================
"""
import sys
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from rv_camera.galaxy_driver import GalaxyCameraDriver
from rv_camera.video_source import VideoFrameSource


class CameraNode(Node):
    """统一封装大恒工业相机与本地视频回放的 ROS 2 节点。"""

    def __init__(self) -> None:
        super().__init__("camera_node")
        self._bridge = CvBridge()

        self.declare_parameter("source_type", "galaxy")  # "galaxy" 或 "video"
        self.declare_parameter("video_path", "data/videos/test_armor.mp4")
        self.declare_parameter("loop_video", True)
        self.declare_parameter("serial_number", "")
        self.declare_parameter("width", 1280)
        self.declare_parameter("height", 1024)
        self.declare_parameter("fps", 200.0)
        self.declare_parameter("exposure_us", 2500.0)
        self.declare_parameter("gain_db", 10.0)
        self.declare_parameter("wb_red", 1.52)
        self.declare_parameter("wb_green", 1.00)
        self.declare_parameter("wb_blue", 1.38)
        self.declare_parameter("rotate_180", False)
        self.declare_parameter("frame_id", "front_camera_optical_frame")
        self.declare_parameter("distortion_model", "plumb_bob")
        self.declare_parameter(
            "camera_matrix.data",
            [1666.67, 0.0, 640.0, 0.0, 1666.67, 512.0, 0.0, 0.0, 1.0],
        )
        self.declare_parameter(
            "distortion_coefficients.data",
            [-0.0852, 0.1140, 0.0002, -0.0003, 0.0],
        )

        source_type = str(self.get_parameter("source_type").value).lower()
        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.fps = float(self.get_parameter("fps").value)
        self.frame_id = str(self.get_parameter("frame_id").value)

        k_data = [float(x) for x in self.get_parameter("camera_matrix.data").value]
        d_data = [float(x) for x in self.get_parameter("distortion_coefficients.data").value]
        distortion_model = self.get_parameter("distortion_model").value

        if distortion_model != "plumb_bob":
            raise ValueError(
                f"不支持的 distortion_model {distortion_model!r}，当前仅支持 'plumb_bob'"
            )

        if len(d_data) != 5:
            raise ValueError(
                f"plumb_bob 需要 5 个畸变系数，实际配置了 {len(d_data)} 个"
            )

        self._cam_info = CameraInfo()
        self._cam_info.width = self.width
        self._cam_info.height = self.height
        self._cam_info.distortion_model = distortion_model
        self._cam_info.k = k_data
        self._cam_info.d = d_data
        self._cam_info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        self._cam_info.p = [
            k_data[0], k_data[1], k_data[2], 0.0,
            k_data[3], k_data[4], k_data[5], 0.0,
            k_data[6], k_data[7], k_data[8], 0.0,
        ]

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        self._img_pub = self.create_publisher(Image, "/camera/image_raw", qos)
        self._info_pub = self.create_publisher(CameraInfo, "/camera/camera_info", qos)

        if source_type == "galaxy":
            self._driver = GalaxyCameraDriver(
                logger=self.get_logger(),
                serial_number=str(self.get_parameter("serial_number").value),
                width=self.width,
                height=self.height,
                fps=self.fps,
                exposure_us=float(self.get_parameter("exposure_us").value),
                gain_db=float(self.get_parameter("gain_db").value),
                wb_rgb=(
                    float(self.get_parameter("wb_red").value),
                    float(self.get_parameter("wb_green").value),
                    float(self.get_parameter("wb_blue").value),
                ),
                rotate_180=bool(self.get_parameter("rotate_180").value),
            )
        else:
            self._driver = VideoFrameSource(
                video_path=str(self.get_parameter("video_path").value),
                fps=self.fps,
                loop=bool(self.get_parameter("loop_video").value),
            )

        self._driver.start()
        self._timer = self.create_timer(1.0 / max(self.fps * 1.5, 60.0), self._poll_frame)
        self.get_logger().info(f"CameraNode process started (source_type='{source_type}')")

    def _poll_frame(self) -> None:
        frame, _ = self._driver.get_frame()
        if frame is None:
            return

        stamp = self.get_clock().now().to_msg()
        # CvBridge 批量写入像素，避开 frame.tobytes() 给 Image.data 直接赋 bytes 时的逐项校验造成的延时
        img_msg = self._bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        img_msg.header.stamp = stamp
        img_msg.header.frame_id = self.frame_id
        self._img_pub.publish(img_msg)

        self._cam_info.header = img_msg.header
        self._cam_info.width = img_msg.width
        self._cam_info.height = img_msg.height
        self._info_pub.publish(self._cam_info)

    def destroy_node(self) -> bool:
        self._driver.stop()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None

    try:
        try:
            node = CameraNode()
        except (RuntimeError, FileNotFoundError) as exc:
            # 启动错误：相机未连接、SDK 缺失、视频无法打开等
            print(f"[camera_node] 启动失败: {exc}", file=sys.stderr)
            raise SystemExit(1) from None

        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass

    finally:
        # SystemExit、KeyboardInterrupt 和其他异常都会经过这里
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
