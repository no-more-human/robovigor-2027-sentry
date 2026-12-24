# -*- coding: utf-8 -*-
"""WebDebugMonitor 异步缩放推流、限频与无客户端短路单元测试。"""
import time

import cv2
import numpy as np

from rv_autoaim.detectors.base_detector import ArmorDetection
from rv_autoaim.monitor.web_monitor import WebDebugMonitor


def _make_dummy_detection() -> ArmorDetection:
    corners = np.array(
        [[400.0, 300.0], [520.0, 300.0], [520.0, 360.0], [400.0, 360.0]],
        dtype=np.float64,
    )
    return ArmorDetection(
        corners_px=corners,
        bbox_xyxy=np.array([400.0, 300.0, 520.0, 360.0], dtype=np.float64),
        color_id=2,
        robot_id=3,
        confidence=0.92,
    )


def _wait_for_seq(monitor: WebDebugMonitor, target_seq: int, timeout: float = 1.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        with monitor._jpeg_cond:
            if monitor._jpeg_seq >= target_seq:
                return True
        time.sleep(0.01)
    return False


def _wait_for_completed(monitor: WebDebugMonitor, target_count: int, timeout: float = 1.0) -> bool:
    deadline = time.perf_counter() + timeout
    with monitor._jpeg_cond:
        while monitor._completed_tasks < target_count:
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                return False
            monitor._jpeg_cond.wait(timeout=remaining)
        return True


def test_zero_overhead_when_no_clients():
    monitor = WebDebugMonitor(enable=True, stream_width=640, stream_height=512, max_fps=15.0)
    # 不依赖 Flask 是否安装，强制保持 enable=True 测试编码核心
    monitor.enable = True
    try:
        assert not monitor.has_clients
        assert not monitor.should_push()

        frame = np.zeros((1024, 1280, 3), dtype=np.uint8)
        monitor.render_and_push(frame, [_make_dummy_detection()], fps=120.0)
        time.sleep(0.05)

        assert monitor._latest_jpeg is None
        assert monitor._jpeg_seq == 0
    finally:
        monitor.stop()


def test_async_downscale_to_640x512_and_stream_client_lifecycle():
    monitor = WebDebugMonitor(enable=True, stream_width=640, stream_height=512, max_fps=15.0)
    monitor.enable = True
    gen = monitor._stream_generator(keepalive_interval_sec=5.0)
    try:
        # 模拟一个活跃浏览器客户端连接（先启动生成器推进到等待处）
        # 直接在线程中消费一帧以验证客户端计数增减与 JPEG 输出
        received = []

        def _consume_one():
            try:
                received.append(next(gen))
            finally:
                gen.close()

        import threading

        t = threading.Thread(target=_consume_one, daemon=True)
        t.start()

        deadline = time.perf_counter() + 0.5
        while monitor.active_clients == 0 and time.perf_counter() < deadline:
            time.sleep(0.005)
        assert monitor.active_clients == 1
        assert monitor.should_push()

        frame = np.full((1024, 1280, 3), 30, dtype=np.uint8)
        monitor.render_and_push(
            bgr_frame=frame,
            detections=[_make_dummy_detection()],
            center_px=(640.0, 512.0),
            aim_px=(660.0, 500.0),
            distance_m=3.25,
            omega_rad_s=4.5,
            bullet_speed_mps=23.5,
            fire=1,
            fps=145.2,
            tracker_sigma_m=0.03,
            yaw_sigma_rad=0.05,
            nis=2.4,
            rejected=1,
            imu_age_ms=1.8,
            state_age_ms=6.2,
        )

        assert _wait_for_seq(monitor, 1, timeout=1.0)
        t.join(timeout=1.0)
        assert len(received) == 1
        assert b"Content-Type: image/jpeg" in received[0]
        assert b"Content-Length: " in received[0]

        # 从实际推送给浏览器的 MJPEG 分片中提取 JPEG 载荷并校验尺寸为 640x512
        _, payload = received[0].split(b"\r\n\r\n", 1)
        jpg_bytes = payload[:-2] if payload.endswith(b"\r\n") else payload
        decoded = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape == (512, 640, 3)

        # 客户端断开后计数归零，且普通画面缓存自动清理（防后续连接看到旧 FIRE PERMIT）
        assert monitor.active_clients == 0
        assert not monitor.has_clients
        assert monitor._latest_jpeg is None
    finally:
        monitor.stop()


def test_original_resolution_when_zero():
    monitor = WebDebugMonitor(enable=True, stream_width=0, stream_height=0, max_fps=0.0)
    monitor.enable = True
    try:
        with monitor._client_lock:
            monitor._active_clients = 1
        frame = np.zeros((720, 960, 3), dtype=np.uint8)
        monitor.render_and_push(frame, [])
        assert _wait_for_seq(monitor, 1, timeout=1.0)
        decoded = cv2.imdecode(
            np.frombuffer(monitor._latest_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        assert decoded is not None
        assert decoded.shape == (720, 960, 3)
    finally:
        monitor.stop()


def test_rate_limiting_max_fps():
    monitor = WebDebugMonitor(enable=True, stream_width=320, stream_height=256, max_fps=15.0)
    monitor.enable = True
    try:
        with monitor._client_lock:
            monitor._active_clients = 1
        frame = np.zeros((512, 640, 3), dtype=np.uint8)

        # 连续推送 5 帧，受 15 fps 限制只应接收第 1 帧
        for _ in range(5):
            monitor.render_and_push(frame, [])
        pushed_mono = monitor._last_push_mono
        assert pushed_mono > 0.0

        assert _wait_for_completed(monitor, 1, timeout=1.0)
        assert monitor._jpeg_seq == 1
        # 在确定处于限频窗口内的时刻，should_push 必须返回 False
        assert not monitor.should_push(now_mono=pushed_mono + 0.01)

        # 超过 1/15 s (~66.7ms) 后应允许投递第 2 帧
        assert monitor.should_push(now_mono=pushed_mono + 0.08)
        time.sleep(0.08)
        assert monitor.should_push()
        monitor.render_and_push(frame, [])
        assert _wait_for_seq(monitor, 2, timeout=1.0)
    finally:
        monitor.stop()


def test_runtime_config_update_without_restart():
    monitor = WebDebugMonitor(enable=True, stream_width=640, stream_height=512, max_fps=15.0, jpeg_quality=75)
    monitor.enable = True
    try:
        with monitor._client_lock:
            monitor._active_clients = 1
        frame = np.zeros((1024, 1280, 3), dtype=np.uint8)

        # 默认 640x512
        monitor.render_and_push(frame, [])
        assert _wait_for_seq(monitor, 1, timeout=1.0)
        img1 = cv2.imdecode(np.frombuffer(monitor._latest_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img1 is not None and img1.shape == (512, 640, 3)

        # 运行时切回原图 + 30fps + Q90
        cfg = monitor.update_stream_config(stream_width=0, stream_height=0, max_fps=30.0, jpeg_quality=90)
        assert cfg["stream_width"] == 0
        assert cfg["stream_height"] == 0
        assert cfg["max_fps"] == 30.0
        assert cfg["jpeg_quality"] == 90

        # 等待超过新帧率间隔 (1/30 s) 后推第二帧，验证原图分辨率生效
        time.sleep(0.04)
        monitor.render_and_push(frame, [])
        assert _wait_for_seq(monitor, 2, timeout=1.0)
        img2 = cv2.imdecode(np.frombuffer(monitor._latest_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img2 is not None and img2.shape == (1024, 1280, 3)

        # 若安装了 Flask，同时测试 / 和 /api/config 路由
        if monitor._app is not None:
            client = monitor._app.test_client()
            resp_home = client.get("/")
            assert resp_home.status_code == 200
            assert b"/api/config" in resp_home.data

            resp_post = client.post(
                "/api/config",
                json={"stream_width": 640, "stream_height": 512, "max_fps": 20, "jpeg_quality": 60},
            )
            assert resp_post.status_code == 200
            body = resp_post.get_json()
            assert body["stream_width"] == 640
            assert body["stream_height"] == 512
            assert body["max_fps"] == 20.0
            assert body["jpeg_quality"] == 60

            # 部分非法载荷应返回 400 且保持原配置不变（原子提交）
            resp_bad = client.post(
                "/api/config",
                json={"stream_width": 320, "stream_height": "bad"},
            )
            assert resp_bad.status_code == 400
            assert monitor.get_stream_config()["stream_width"] == 640
            assert monitor.get_stream_config()["stream_height"] == 512

            # HTTP API 不允许传 max_fps<=0 取消限频
            resp_unbounded = client.post("/api/config", json={"max_fps": 0})
            assert resp_unbounded.status_code == 400
            assert monitor.get_stream_config()["max_fps"] == 20.0
    finally:
        monitor.stop()


def test_single_zero_dimension_keeps_original_and_no_upscale():
    monitor = WebDebugMonitor(enable=True, stream_width=0, stream_height=512, max_fps=0.0)
    monitor.enable = True
    try:
        with monitor._client_lock:
            monitor._active_clients = 1
        frame = np.zeros((1024, 1280, 3), dtype=np.uint8)

        # 仅宽为 0，高保留默认 512 -> 保持原图 1280x1024
        monitor.render_and_push(frame, [])
        assert _wait_for_seq(monitor, 1, timeout=1.0)
        img1 = cv2.imdecode(np.frombuffer(monitor._latest_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img1 is not None and img1.shape == (1024, 1280, 3)

        # 仅高为 0，宽为 640 -> 保持原图 1280x1024
        monitor.update_stream_config(stream_width=640, stream_height=0)
        monitor.render_and_push(frame, [])
        assert _wait_for_seq(monitor, 2, timeout=1.0)
        img2 = cv2.imdecode(np.frombuffer(monitor._latest_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img2 is not None and img2.shape == (1024, 1280, 3)

        # 请求大于源尺寸时不放大
        monitor.update_stream_config(stream_width=2560, stream_height=2048)
        monitor.render_and_push(frame, [])
        assert _wait_for_seq(monitor, 3, timeout=1.0)
        img3 = cv2.imdecode(np.frombuffer(monitor._latest_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img3 is not None and img3.shape == (1024, 1280, 3)
    finally:
        monitor.stop()


def test_force_push_bypasses_rate_limit_and_clears_stale_cache():
    monitor = WebDebugMonitor(enable=True, stream_width=320, stream_height=256, max_fps=15.0)
    monitor.enable = True
    try:
        with monitor._client_lock:
            monitor._active_clients = 1
        frame = np.zeros((512, 640, 3), dtype=np.uint8)

        # 先推一帧普通 FIRE PERMIT，记录投递时刻构造确定在窗口内的检查时间点
        monitor.render_and_push(frame, [], fire=1)
        pushed_mono = monitor._last_push_mono
        in_window_mono = pushed_mono + 0.01
        assert _wait_for_seq(monitor, 1, timeout=1.0)
        assert not monitor.should_push(now_mono=in_window_mono)

        # 仍在限频窗口内，安全停机 force=True 必须放行并替换缓存
        assert monitor.should_push(now_mono=in_window_mono, force=True)
        monitor.render_and_push(
            frame, [], fire=0, status_text="SAFE STOP", force=True, is_stop_frame=True
        )
        assert _wait_for_seq(monitor, 2, timeout=1.0)
        assert monitor._latest_jpeg is not None

        # 无客户端时停机恢复（clear_if_no_clients=True）应直接清除过期缓存且不触发编码
        with monitor._client_lock:
            monitor._active_clients = 0
        assert not monitor.should_push(force=True, clear_if_no_clients=True)
        assert monitor._latest_jpeg is None
        assert monitor._jpeg_seq == 2
    finally:
        monitor.stop()


def test_inflight_encode_rejected_after_cache_clear():
    """验证清理缓存时递增代次，编码线程中已在途的旧任务完成后不能写回过期 JPEG。"""
    import threading

    monitor = WebDebugMonitor(enable=True, stream_width=320, stream_height=256, max_fps=15.0)
    monitor.enable = True
    encode_started = threading.Event()
    allow_finish = threading.Event()
    orig_render = monitor._render_and_encode

    def _slow_render(task):
        encode_started.set()
        allow_finish.wait(timeout=2.0)
        return orig_render(task)

    monitor._render_and_encode = _slow_render
    try:
        with monitor._client_lock:
            monitor._active_clients = 1
        frame = np.zeros((512, 640, 3), dtype=np.uint8)

        # 1. 推送一帧 FIRE PERMIT 任务，等待编码线程将其取走进入在途状态
        monitor.render_and_push(frame, [], fire=1)
        assert encode_started.wait(timeout=1.0)

        # 2. 客户端断开并触发缓存清理（即便在途任务尚未完成，也应递增代次）
        with monitor._client_lock:
            monitor._active_clients = 0
        assert not monitor.should_push(force=False, clear_if_no_clients=True)

        # 3. 放行旧在途编码任务完成，同步等待工作线程执行完发布/丢弃判定后再断言
        allow_finish.set()
        assert _wait_for_completed(monitor, 1, timeout=1.0)
        assert monitor._latest_jpeg is None
        assert monitor._jpeg_seq == 0
    finally:
        allow_finish.set()
        monitor.stop()


def test_config_update_does_not_reset_rate_limit():
    monitor = WebDebugMonitor(enable=True, stream_width=320, stream_height=256, max_fps=15.0)
    monitor.enable = True
    try:
        with monitor._client_lock:
            monitor._active_clients = 1
        frame = np.zeros((512, 640, 3), dtype=np.uint8)
        monitor.render_and_push(frame, [])
        pushed_mono = monitor._last_push_mono
        assert pushed_mono > 0.0
        in_window_mono = pushed_mono + 0.01

        assert _wait_for_seq(monitor, 1, timeout=1.0)
        assert not monitor.should_push(now_mono=in_window_mono)

        # 重复提交相同 max_fps 不应清零上次投递计时从而绕过限频
        monitor.update_stream_config(max_fps=15.0)
        assert not monitor.should_push(now_mono=in_window_mono)
    finally:
        monitor.stop()


def test_stream_generator_keepalive_and_socket_disconnect_cleanup():
    """验证无新帧时通过保活分片与 socket EOF 均能及时退出并归零客户端计数。"""
    import socket as _socket

    monitor = WebDebugMonitor(enable=True, stream_width=320, stream_height=256, max_fps=15.0)
    monitor.enable = True
    try:
        # 1. 无新帧时等待超时会发送保活分片，关闭生成器后计数归零
        gen = monitor._stream_generator(keepalive_interval_sec=0.05)
        chunk = next(gen)
        assert chunk == b"\r\n"
        assert monitor.active_clients == 1
        gen.close()
        assert monitor.active_clients == 0

        # 2. 使用 socketpair 模拟真实对端关闭，即使无新 JPEG 也应迅速退出并归零计数
        server_sock, peer_sock = _socket.socketpair()
        try:
            gen2 = monitor._stream_generator(keepalive_interval_sec=5.0, client_sock=server_sock)
            peer_sock.close()
            chunks = list(gen2)
            assert chunks == []
            assert monitor.active_clients == 0
        finally:
            server_sock.close()
            peer_sock.close()
    finally:
        monitor.stop()


def test_stop_diagnostic_cached_when_idle_for_late_viewer():
    """验证无客户端时首次停机仍缓存 1 帧诊断画面，事后接入的浏览器可直接看到停机 HUD。"""
    monitor = WebDebugMonitor(enable=True, stream_width=320, stream_height=256, max_fps=15.0)
    monitor.enable = True
    try:
        assert monitor.active_clients == 0
        frame = np.zeros((512, 640, 3), dtype=np.uint8)

        # 首次停机（state_changed=True -> cache_when_idle=True）允许缓存 1 帧诊断画面
        assert monitor.should_push(force=True, cache_when_idle=True)
        monitor.render_and_push(
            frame,
            [],
            fire=0,
            status_text="SAFE STOP: INVALID IMAGE",
            force=True,
            cache_when_idle=True,
            is_stop_frame=True,
        )
        assert _wait_for_seq(monitor, 1, timeout=1.0)
        assert monitor._latest_jpeg is not None

        # 后续持续停机稳态（cache_when_idle=False）无客户端时短路且保留已缓存诊断图
        assert not monitor.should_push(force=False, cache_when_idle=False)
        assert monitor._latest_jpeg is not None

        # 事后浏览器接入应立即收到这张缓存的停机诊断帧
        gen = monitor._stream_generator(keepalive_interval_sec=5.0)
        try:
            chunk = next(gen)
            assert b"Content-Type: image/jpeg" in chunk
        finally:
            gen.close()
        # 观众断开后停机诊断图仍保留，直到系统恢复正常才清理
        assert monitor._latest_jpeg is not None

        # 系统恢复正常（无客户端）时清理过期停机诊断图
        assert not monitor.should_push(force=True, clear_if_no_clients=True)
        assert monitor._latest_jpeg is None
    finally:
        monitor.stop()
