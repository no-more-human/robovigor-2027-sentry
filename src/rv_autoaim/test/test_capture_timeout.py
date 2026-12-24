"""Exercise direct and topic capture loops with a simulated clock and no ROS runtime."""
from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


class CaptureTimeoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        modules = {name: Mock() for name in (
            "rcl_interfaces.msg", "rclpy", "rclpy.callback_groups", "rclpy.executors",
            "rclpy.node", "rclpy.qos", "sensor_msgs.msg", "rv_interfaces.msg",
        )}
        modules["rclpy.node"].Node = object
        # Restore only the ROS stubs. Reloading native modules such as NumPy is unsafe.
        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            for name, stub in modules.items():
                if name in sys.modules:
                    cls.addClassCleanup(sys.modules.__setitem__, name, sys.modules[name])
                else:
                    cls.addClassCleanup(sys.modules.pop, name, None)
                sys.modules[name] = stub
            cls.node_type = runpy.run_path(str(ROOT / "rv_autoaim/autoaim_node.py"))["AutoaimNode"]

    def setUp(self):
        self.node = self.node_type.__new__(self.node_type)
        node = self.node
        node.aim_solver = Mock()
        node.ekf = Mock()
        node.kf_cv = Mock()
        node._last_frame_mono = 10.0
        node._last_frame_stamp = 10.0
        node._camera_driver = Mock()
        node._capture_stop_event = Mock()
        node.get_clock = Mock()
        node.get_clock.return_value.now.return_value.nanoseconds = 11000000000
        node._process_frame = Mock()
        node.get_logger = Mock()
        node._read_gimbal_snapshot = Mock(return_value=(0, None, 0.3, -0.1, 0, 0, True))
        node._world_frame_id = "world"
        node._self_color_id = 1
        node._cmd_pub = Mock()
        node._target_pub = Mock()

    def run_frames(self, frames, times):
        node = self.node
        node._capture_stop_event.is_set.side_effect = [False] * len(frames) + [True]
        node._camera_driver.get_frame_with_gap.side_effect = frames
        clock = Mock()
        clock.perf_counter.side_effect = times
        with patch.dict(node._direct_capture_loop.__globals__, time=clock):
            node._direct_capture_loop()

    def test_empty_polls_reset_once_before_recovery(self):
        self.run_frames([(None, 0, 0.01), (None, 0, 0.5), (None, 0, 1.0)], [])
        self.node.aim_solver.reset_fire_readiness.assert_called_once()
        self.node.ekf.reset.assert_called_once()
        self.node.kf_cv.reset.assert_called_once()
        self.assertIsNone(self.node._last_frame_mono)
        self.assertIsNone(self.node._last_frame_stamp)

    def test_gap_without_empty_poll_resets_before_processing(self):
        observed = []
        self.node._process_frame.side_effect = lambda *_: observed.append(
            (self.node.aim_solver.reset_fire_readiness.called, self.node._last_frame_mono)
        )
        self.run_frames([(object(), 11.0, 1.0)], [11.0])
        self.assertEqual(observed, [(True, None)])

    def test_slow_processing_with_continuous_capture(self):
        self.run_frames([(object(), 10.01, 0.01)], [10.5])
        self.node.aim_solver.reset_fire_readiness.assert_not_called()
        self.node.ekf.reset.assert_not_called()

    def run_topic_burst(self, stamps, fail_first=False):
        node = self.node
        node._topic_condition = Condition()
        node._pending_image = None
        node._topic_stamp = None
        node._topic_gap = False
        node._capture_stop_event = Event()
        entered, release, done = Event(), Event(), Event()
        observed = []

        def process(frame, stamp):
            observed.append((stamp, node.aim_solver.reset_fire_readiness.call_count))
            if len(observed) == 1:
                entered.set()
                release.wait(3)
                if fail_first:
                    raise RuntimeError("simulated frame error")
            else:
                done.set()

        def send(ms):
            msg = Mock(data=bytes(12), width=2, height=2, encoding="bgr8", step=6)
            msg.header.stamp.sec = ms // 1000
            msg.header.stamp.nanosec = ms % 1000 * 1000000
            node._on_image(msg)

        node._process_frame.side_effect = process
        with ThreadPoolExecutor(max_workers=1) as pool:
            worker = pool.submit(node._topic_capture_loop)
            try:
                send(10000)
                self.assertTrue(entered.wait(1))
                for stamp in stamps:
                    send(stamp)
                release.set()
                self.assertTrue(done.wait(1))
            finally:
                release.set()
                node._capture_stop_event.set()
                with node._topic_condition:
                    node._topic_condition.notify_all()
                worker.result(timeout=2)
        return observed

    def test_topic_slow_consumer_does_not_reset(self):
        self.assertEqual(self.run_topic_burst(range(10005, 10301, 5)), [(10.0, 0), (10.3, 0)])

    def test_topic_recovery_resets_before_processing(self):
        self.assertEqual(self.run_topic_burst([10300, 10305, 10310]), [(10.0, 0), (10.31, 1)])
        self.node.kf_cv.reset.assert_called_once()

    def test_topic_clock_rewind(self):
        self.assertEqual(self.run_topic_burst([9000, 9010]), [(10.0, 0), (9.01, 1)])

    def test_short_empty_poll_preserves_state(self):
        self.run_frames([(None, 0, 0.01), (object(), 10.02, 0.02)], [10.02])
        self.node.aim_solver.reset_fire_readiness.assert_not_called()
        self.node.ekf.reset.assert_not_called()
        self.node.kf_cv.reset.assert_not_called()
        self.node._process_frame.assert_called_once()

    def assert_safe_stop(self):
        self.node.aim_solver.reset_fire_readiness.assert_called_once()
        self.node._cmd_pub.publish.assert_called_once()
        cmd = self.node._cmd_pub.publish.call_args.args[0]
        self.assertEqual((cmd.fire, cmd.yaw_vel_ff_rad_s, cmd.pitch_vel_ff_rad_s), (0, 0.0, 0.0))
        self.assertEqual((cmd.yaw_target_rad, cmd.pitch_target_rad), (0.3, -0.1))
        self.assertFalse(self.node._target_pub.publish.call_args.args[0].locked)

    def test_topic_failure_stops_before_next_frame(self):
        with patch.dict(self.node._publish_safe_stop.__globals__, GimbalCmd=Mock(FIRE_OFF=0, MODE_HOLD_OR_SCAN=0)):
            observed = self.run_topic_burst([10005], fail_first=True)
        self.assertEqual(observed, [(10.0, 0), (10.005, 1)])
        self.assert_safe_stop()

    def test_direct_failure_stops_before_next_frame(self):
        self.node._process_frame.side_effect = [RuntimeError("simulated frame error"), None]
        with patch.dict(self.node._publish_safe_stop.__globals__, GimbalCmd=Mock(FIRE_OFF=0, MODE_HOLD_OR_SCAN=0)):
            self.run_frames([(object(), 10.01, 0.01), (object(), 10.02, 0.01)], [10.01, 10.02])
        self.assert_safe_stop()
        self.assertEqual(self.node._process_frame.call_count, 2)

    def test_zero_stamp_does_not_erase_gap(self):
        self.assertEqual(self.run_topic_burst([0, 10300]), [(10.0, 0), (10.3, 1)])

    def test_zero_stamp_invalidates_continuity(self):
        self.assertEqual(self.run_topic_burst([0, 0]), [(10.0, 0), (0.0, 1)])
        self.assertEqual(self.node._topic_stamp, 10.0)
