"""Request unconditional ceasefire during navigation-only operation."""
import rclpy
from rv_interfaces.msg import SentryVisionCtrl


def main(args=None):
    rclpy.init(args=args)
    node = rclpy.create_node("navigation_ceasefire")
    pub = node.create_publisher(SentryVisionCtrl, "/decision/vision_ctrl", 1)

    def inhibit():
        msg = SentryVisionCtrl()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.force_ceasefire = True
        pub.publish(msg)

    node.create_timer(0.05, inhibit)
    try:
        inhibit()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
