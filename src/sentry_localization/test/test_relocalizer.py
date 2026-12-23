"""ROS callback tests, using the installed map and a controlled odometry transform."""
from unittest.mock import Mock

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")
from geometry_msgs.msg import TransformStamped
from rclpy.duration import Duration
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header
from sentry_localization import relocalizer_node as loc


@pytest.fixture
def node():
    rclpy.init(args=[])
    n = loc.RelocalizerNode()
    tf = TransformStamped()
    tf.header.frame_id = "odom"
    tf.child_frame_id = "base_footprint"
    tf.transform.rotation.w = 1.0
    n.tf_buffer.set_transform_static(tf, "test")
    n.tf_pub = Mock()
    n.status_pub = Mock()
    try:
        yield n
    finally:
        n.destroy_node()
        rclpy.shutdown()


def feed(node, xy):
    pts = np.column_stack([xy, np.full(len(xy), 0.2)])
    for _ in range(node.n_frames):
        if node._recovery_seed is not None:
            advance_wheel(node, 100_000_000)
        header = Header(frame_id="base_footprint", stamp=node.get_clock().now().to_msg())
        msg = create_cloud_xyz32(header, pts.tolist())
        node._on_cloud(msg)


def advance_wheel(node, ns):
    clock = node.get_clock()
    now = clock.now()
    clock.now.side_effect = None
    clock.now.return_value = now + Duration(nanoseconds=ns)
    stamp = clock.now()
    node.tf_buffer.lookup_transform.return_value.header.stamp = stamp.to_msg()
    gid = node.get_publishers_info_by_topic("/chassis/odom")[0].endpoint_gid[0]
    node._on_epoch(loc.UInt64MultiArray(data=[stamp.nanoseconds, gid, gid]))


def converge(node):
    scan = (node.tree.data[::50] - node.init_guess[:2, 2]) @ node.init_guess[:2, :2]
    feed(node, scan)
    node._on_timer()
    assert node.status_pub.publish.call_args.args[0].data == "CONVERGED"
    node.tf_pub.sendTransform.assert_called_once()
    return scan


def test_failed_match_suspends_tf_until_recovery(node):
    scan = converge(node)
    bad = np.full((80, 2), 6.0)
    feed(node, bad)
    node._last_check -= Duration(seconds=6)
    feed(node, bad)
    node._on_timer()
    assert node.status_pub.publish.call_args.args[0].data == "FAILED"
    node.tf_pub.sendTransform.assert_called_once()
    feed(node, scan)
    node._last_check -= Duration(seconds=6)
    feed(node, scan)
    node._on_timer()
    assert node.status_pub.publish.call_args.args[0].data == "CONVERGED"
    assert node.tf_pub.sendTransform.call_count == 2


def test_large_correction_rejected_even_with_good_fit(node, monkeypatch):
    scan = converge(node)
    corrected = node.init_guess.copy()
    corrected[0, 2] += node.recheck_jump + 0.01
    monkeypatch.setattr(loc, "_icp_2d", lambda *_: (corrected, 0.01, 0.99))
    node._last_check -= Duration(seconds=6)
    feed(node, scan)
    node._on_timer()
    assert node.status_pub.publish.call_args.args[0].data == "FAILED"
    node.tf_pub.sendTransform.assert_called_once()


def test_rewind_after_last_icp_resets_state(node):
    converge(node)
    checked = node._last_check
    node._check_time(checked + Duration(seconds=4))
    node._check_time(checked + Duration(seconds=3))
    assert node._status == "INIT" and node._t_map_odom is None
    assert not node._frames
    node.tf_pub.sendTransform.assert_called_once()


def test_rewind_drops_dynamic_tf_but_keeps_static_tf(node):
    scan = converge(node)
    now = node.get_clock().now()
    tf = TransformStamped()
    tf.header.frame_id = "base_footprint"
    tf.child_frame_id = "sensor"
    tf.header.stamp = now.to_msg()
    tf.transform.rotation.w = 1.0
    node.tf_buffer.set_transform(tf, "test")
    latest = rclpy.time.Time()
    assert node.tf_buffer.can_transform("odom", "sensor", latest)
    node._on_rewind(None)
    node._check_time(now)
    assert not node.tf_buffer.can_transform("odom", "sensor", latest)
    assert node.tf_buffer.can_transform("odom", "base_footprint", latest)
    feed(node, scan)
    assert node._status == "CONVERGED"


def test_missing_cloud_and_clock_reset(node):
    converge(node)
    node._last_check -= Duration(seconds=11)
    node._on_timer()
    assert node.status_pub.publish.call_args.args[0].data == "FAILED"
    node._last_check = node.get_clock().now() + Duration(seconds=1)
    node._on_timer()
    assert node.status_pub.publish.call_args.args[0].data == "INIT"
    assert not node._frames and node._t_map_odom is None
    node.tf_pub.sendTransform.assert_called_once()


@pytest.fixture
def wheel_input(node, monkeypatch):
    # Advance simulated time independently of CPU time spent in ICP.
    clock = Mock()
    now = node.get_clock().now()

    def tick():
        nonlocal now
        now += Duration(seconds=0.001)
        return now

    clock.now.side_effect = tick
    monkeypatch.setattr(node, "get_clock", lambda: clock)
    node._wheel_odom = True
    node._pair_ns = loc._fusion_pair_ns()
    node.tf_buffer = Mock()
    tf = TransformStamped()
    tf.transform.rotation.w = 1.0
    node.tf_buffer.lookup_transform.return_value = tf
    publishers = [Mock(endpoint_gid=[1])]
    monkeypatch.setattr(node, "get_publishers_info_by_topic", lambda _: publishers)

    def tag(epoch):
        stamp = rclpy.time.Time.from_msg(tf.header.stamp)
        node._on_epoch(loc.UInt64MultiArray(data=[stamp.nanoseconds, epoch, epoch]))

    def sample(x, epoch=None):
        tf.header.stamp = node.get_clock().now().to_msg()
        tf.transform.translation.x = x
        tag(epoch if epoch is not None else publishers[0].endpoint_gid[0])
        node._on_timer()

    return publishers, sample


@pytest.fixture
def wheel(node, wheel_input):
    publishers, sample = wheel_input
    sample(0.0)
    scan = converge(node)
    sample(0.5)
    return publishers, sample, scan - [0.5, 0.0]


@pytest.mark.parametrize("gid,epoch", [(1, 2), (2, 1)])
def test_no_mixed_initial_source(node, wheel_input, gid, epoch):
    publishers, sample = wheel_input
    publishers[0].endpoint_gid = [gid]
    sample(0.0, epoch=epoch)
    scan = (node.tree.data[::50] - node.init_guess[:2, 2]) @ node.init_guess[:2, :2]
    feed(node, scan)
    node._on_timer()
    assert node._wheel_sample is None and node._status == "INIT" and not node._frames
    node.tf_pub.sendTransform.assert_not_called()
    publishers[0].endpoint_gid = [2]
    sample(0.0, epoch=2)
    converge(node)
    assert node._wheel_sample[0] == (bytes([2]), 2)


def test_epoch_always_after_timer(node, wheel):
    tf = node.tf_buffer.lookup_transform.return_value
    clock = node.get_clock()
    clock.now.side_effect = None
    start = node._wheel_sample[1]
    for i in range(1, 13):
        stamp = start + Duration(nanoseconds=i * 100_000_000)
        tf.header.stamp = stamp.to_msg()
        clock.now.return_value = stamp
        node._on_timer()
        assert node.tf_pub.sendTransform.call_count == 1 + i
        clock.now.return_value = stamp + Duration(nanoseconds=15_000_000)
        node._on_epoch(loc.UInt64MultiArray(data=[stamp.nanoseconds, 1, 1]))
        assert node._status == "CONVERGED"
        assert node._wheel_sample[1] == stamp
        assert node.tf_pub.sendTransform.call_count == 2 + i


def test_timer_only_retry_does_not_recheck_cached_clouds(node, wheel):
    node._last_check -= Duration(seconds=6)
    last = node._last_check
    stamp = node.get_clock().now()
    node.tf_buffer.lookup_transform.return_value.header.stamp = stamp.to_msg()
    node._on_timer()
    node._on_epoch(loc.UInt64MultiArray(data=[stamp.nanoseconds, 1, 1]))
    assert node._last_check == last
    node._last_check -= Duration(seconds=5)
    node._on_timer()
    assert node._status == "FAILED"


def test_late_initial_tag_retries_pending_icp(node, wheel_input):
    tf = node.tf_buffer.lookup_transform.return_value
    stamp = node.get_clock().now()
    tf.header.stamp = stamp.to_msg()
    scan = (node.tree.data[::50] - node.init_guess[:2, 2]) @ node.init_guess[:2, :2]
    feed(node, scan)
    for data in ([stamp.nanoseconds, 1], [stamp.nanoseconds, 1, 256],
                 [stamp.nanoseconds - 1, 1, 1]):
        node._on_epoch(loc.UInt64MultiArray(data=data))
    assert node._wheel_sample is None
    node._on_epoch(loc.UInt64MultiArray(data=[stamp.nanoseconds, 1, 1]))
    assert node._status == "CONVERGED"
    node.tf_pub.sendTransform.assert_called_once()


def test_next_tf_overtakes_pending_tag(node, wheel_input):
    node.tf_buffer = loc.Buffer()
    clock = node.get_clock()
    start = clock.now()
    clock.now.side_effect = None

    def put(i):
        stamp = start + Duration(nanoseconds=50_000_000 * i)
        clock.now.return_value = stamp
        tf = TransformStamped()
        tf.header = Header(frame_id="odom", stamp=stamp.to_msg())
        tf.child_frame_id = "base_footprint"
        tf.transform.rotation.w = 1.0
        tf.transform.translation.x = 0.01 * i
        node.tf_buffer.set_transform(tf, "test")
        return stamp

    pending = put(0)
    scan = (node.tree.data[::50] - node.init_guess[:2, 2]) @ node.init_guess[:2, :2]
    feed(node, scan)
    for i in range(1, 21):
        newer = put(i)
        node._on_epoch(loc.UInt64MultiArray(data=[pending.nanoseconds, 1, 1]))
        assert node._status == "CONVERGED"
        assert node._wheel_sample[1] == pending
        assert node.tf_pub.sendTransform.call_count == i
        node._on_timer()  # wait for the newer sample's tag
        pending = newer
    np.testing.assert_allclose(node._t_map_odom, node.init_guess, atol=1e-4)


@pytest.mark.parametrize("second,expected", [(8, "CONVERGED"), (12, "FAILED")])
def test_unverified_restart_does_not_extend_window(node, wheel, second, expected):
    publishers, sample, scan = wheel
    clock = node.get_clock()
    clock.now.side_effect = None
    start = node._wheel_sample[1]
    for gid, seconds in [(2, 6), (3, second)]:
        clock.now.return_value = start + Duration(seconds=seconds)
        publishers[0].endpoint_gid = [gid]
        sample(0.0)
        assert node._status == "FAILED" and node._trusted_stamp == start
    feed(node, scan)
    feed(node, scan)
    node._on_timer()
    assert node._status == expected
    assert node.tf_pub.sendTransform.call_count == (3 if expected == "CONVERGED" else 2)


@pytest.mark.parametrize("delay,expected", [(0, "CONVERGED"), (5, "FAILED")])
def test_late_restart_has_bounded_verification_time(node, wheel, delay, expected):
    publishers, sample, scan = wheel
    clock = node.get_clock()
    clock.now.side_effect = None
    start = node._trusted_stamp
    clock.now.return_value = start + Duration(seconds=9.9)
    publishers[0].endpoint_gid = [2]
    sample(0.0)
    assert node._recovery_seed is not None
    clock.now.return_value += Duration(seconds=delay)
    feed(node, scan)
    assert node._status == "FAILED"
    feed(node, scan)
    node._on_timer()
    assert node._status == expected
    assert node.tf_pub.sendTransform.call_count == (3 if expected == "CONVERGED" else 2)


def test_fusion_window_includes_restart_and_batch_boundary(node, wheel):
    publishers, sample, scan = wheel
    publishers[0].endpoint_gid = [2]
    sample(0.0)
    clock = node.get_clock()
    clock.now.side_effect = None
    clock.now.return_value = node._cloud_stamp
    points = np.column_stack([scan, np.full(len(scan), 0.2)]).tolist()

    def cloud(delta_ns):
        advance_wheel(node, delta_ns)
        header = Header(frame_id="base_footprint", stamp=clock.now().to_msg())
        node._on_cloud(create_cloud_xyz32(header, points))

    for batch in range(2):
        cloud(node._pair_ns)  # oldest input can still equal the boundary
        assert not node._frames and node._status == "FAILED"
        cloud(1)
        assert len(node._frames) == 1
        cloud(node._pair_ns // 2)
        assert len(node._frames) == 1
        for _ in range(node.n_frames - 1):
            cloud(100_000_000)
        assert node._status == ("FAILED" if batch == 0 else "CONVERGED")


def test_wheel_restart_requires_two_new_matches(node, wheel):
    publishers, sample, scan = wheel
    publishers[0].endpoint_gid = [2]
    node._on_timer()  # cached TF
    assert node._status == "FAILED" and node._recovery_seed is None
    sample(0.0)
    old = Header(frame_id="base_footprint", stamp=node._cloud_stamp.to_msg())
    node._on_cloud(create_cloud_xyz32(old, [[1., 2., 0.2]] * 80))
    assert not node._frames
    feed(node, scan)
    assert node._candidate is not None
    feed(node, np.full((80, 2), 6.0))
    assert node._candidate is None
    feed(node, scan)
    node._on_timer()
    assert node._status == "FAILED" and node.tf_pub.sendTransform.call_count == 2
    feed(node, scan)
    node._on_timer()
    assert node._status == "CONVERGED" and node.tf_pub.sendTransform.call_count == 3
    expected = node.init_guess @ loc._pose_to_mat(0.5, 0.0, 0.0)
    np.testing.assert_allclose(node._t_map_odom, expected, atol=1e-4)


@pytest.mark.parametrize("tf_first", [True, False], ids=["tf_first", "gid_first"])
def test_restart_delivery_order(node, wheel, tf_first):
    publishers, sample, scan = wheel
    if not tf_first:
        # Near origin: even an unseen old TF passes the restart distance check.
        sample(0.2)
        scan = scan + [0.3, 0.0]
    previous = node._wheel_sample
    broadcasts = node.tf_pub.sendTransform.call_count
    if tf_first:
        sample(0.0, epoch=2)  # new TF, discovery still shows old GID
    else:
        publishers[0].endpoint_gid = [2]
        sample(0.2, epoch=1)  # newer stamp than previous, still from old bridge
    assert node._status == "FAILED"
    assert node._wheel_sample is previous and node._recovery_seed is None
    feed(node, scan)
    feed(node, scan)
    node._on_timer()
    assert node.tf_pub.sendTransform.call_count == broadcasts

    publishers[0].endpoint_gid = [2]
    sample(0.0, epoch=2)
    np.testing.assert_allclose(node._recovery_seed, previous[2])
    feed(node, scan)
    node._on_timer()
    assert node._status == "FAILED" and node.tf_pub.sendTransform.call_count == broadcasts
    feed(node, scan)
    node._on_timer()
    assert node._status == "CONVERGED" and node.tf_pub.sendTransform.call_count == broadcasts + 1
    np.testing.assert_allclose(node._t_map_odom, previous[2], atol=1e-4)


def test_missing_epoch_never_reuses_last_tag(node, wheel):
    tf = node.tf_buffer.lookup_transform.return_value
    tf.header.stamp = node.get_clock().now().to_msg()
    tf.transform.translation.x = 0.0
    previous = node._wheel_sample
    node._on_timer()
    assert node._wheel_sample is previous and node.tf_pub.sendTransform.call_count == 2
    assert node._status == "CONVERGED"
    stamp = rclpy.time.Time.from_msg(tf.header.stamp)
    node._on_epoch(loc.UInt64MultiArray(data=[stamp.nanoseconds, 1, 1]))
    assert node._status == "CONVERGED" and node.tf_pub.sendTransform.call_count == 3


def test_continuously_missing_epoch_times_out(node, wheel):
    source, stamp, pose = node._wheel_sample
    node._wheel_sample = (source, stamp - Duration(seconds=1), pose)
    tf = node.tf_buffer.lookup_transform.return_value
    tf.header.stamp = node.get_clock().now().to_msg()
    node._on_timer()
    assert node._status == "FAILED" and node.tf_pub.sendTransform.call_count == 2


def test_stale_wheel_tf_suspends_broadcast(node, wheel):
    tf = node.tf_buffer.lookup_transform.return_value
    tf.header.stamp = (node.get_clock().now() - Duration(seconds=1)).to_msg()
    node._on_timer()
    assert node._status == "FAILED" and node.tf_pub.sendTransform.call_count == 2


def test_return_to_origin_is_not_a_restart(node, wheel):
    _, sample, _ = wheel
    sample(0.0)
    assert node._status == "CONVERGED" and node._recovery_seed is None


def test_ambiguous_or_displaced_wheel_restart_stays_failed(node, wheel):
    publishers, sample, _ = wheel
    publishers.append(Mock(endpoint_gid=[2]))
    sample(0.0)
    assert node._status == "FAILED"
    publishers.pop(0)
    sample(0.6)
    assert node._recovery_seed is None
    assert node.tf_pub.sendTransform.call_count == 2
