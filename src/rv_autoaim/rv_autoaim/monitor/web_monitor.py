# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：轻量 Flask MJPEG 网页调试推流监控器 (web_monitor.py)
运行平台：Nano-A (自瞄板 192.168.10.1:5000) / PC 本地开发端
重构自：mei_code/comm_node/src/Autoaim_2026/RV_Autoaim_2026/monitor.py
赛场运维用法：
  赛前 3 分钟准备阶段，队员将笔记本网线插入车上 5 口千兆交换机第 5 口 (IP 设 192.168.10.100)，
  浏览器访问 http://192.168.10.1:5000 即可实时核对：
    - 绿色四点多边形：检测到的发光装甲板 4 角点 [TL, TR, BR, BL]
    - 黄色圆圈：EKF 估计的敌车旋转中心逆投影像素点
    - 红色实心靶心：含空气阻力与飞行时间超前预测的最终弹道瞄准点
    - 左上角遥测 HUD：FPS、推理耗时、测距、小陀螺转速 omega、实测弹速与开火状态

性能设计：
  - 无浏览器客户端连接时零开销短路（不缩放、不绘图、不编码）
  - 推流帧率限频（默认 15 fps），避免高帧率自瞄主循环空转编码
  - 独立后台线程完成缩放（默认 640x512）、HUD 绘制与 JPEG 编码，单槽覆写不阻塞主线程
================================================================================
"""
from dataclasses import dataclass
import math
import select
import socket
import threading
import time
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

from rv_autoaim.detectors.base_detector import ArmorDetection


@dataclass
class _RenderTask:
    bgr_frame: np.ndarray
    detections: Tuple[ArmorDetection, ...]
    center_px: Optional[Tuple[float, float]]
    aim_px: Optional[Tuple[float, float]]
    distance_m: float
    omega_rad_s: float
    bullet_speed_mps: float
    fire: int
    fps: float
    tracker_sigma_m: float
    yaw_sigma_rad: float
    nis: float
    rejected: int
    imu_age_ms: float
    state_age_ms: float
    status_text: str
    generation: int = 0
    is_stop_frame: bool = False


class WebDebugMonitor:
    """线程安全的轻量级异步 Flask MJPEG 自瞄调试画面服务器。"""

    def __init__(
        self,
        enable: bool = False,
        host: str = "0.0.0.0",
        port: int = 5000,
        jpeg_quality: int = 75,
        stream_width: int = 640,
        stream_height: int = 512,
        max_fps: float = 15.0,
    ) -> None:
        self.enable = bool(enable)
        self.host = str(host)
        self.port = int(port)
        self.jpeg_quality = int(max(15, min(jpeg_quality, 95)))
        self.stream_width = int(max(0, stream_width))
        self.stream_height = int(max(0, stream_height))
        self.max_fps = float(max(0.0, max_fps))
        self._min_push_interval = (1.0 / self.max_fps) if self.max_fps > 0.0 else 0.0

        self._client_lock = threading.Lock()
        self._active_clients = 0
        self._last_push_mono = 0.0

        self._slot_cond = threading.Condition()
        self._pending_task: Optional[_RenderTask] = None

        self._jpeg_cond = threading.Condition()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_is_stop_frame = False
        self._jpeg_seq = 0
        self._cache_generation = 0
        self._has_cached_or_inflight = False
        self._inflight_is_stop_frame = False
        self._completed_tasks = 0

        self._stop_event = threading.Event()
        self._app = None
        self._server_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None

        if self.enable:
            self._init_flask()

    def get_stream_config(self) -> dict:
        """线程安全地读取当前推流分辨率、帧率与画质配置。"""
        with self._client_lock:
            return {
                "stream_width": self.stream_width,
                "stream_height": self.stream_height,
                "max_fps": self.max_fps,
                "jpeg_quality": self.jpeg_quality,
                "active_clients": self._active_clients,
            }

    @staticmethod
    def _parse_int_field(value, name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer, not bool")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return int(value)

    @staticmethod
    def _parse_float_field(value, name: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a number, not bool")
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"{name} must be finite")
        return parsed

    def update_stream_config(
        self,
        stream_width: Optional[int] = None,
        stream_height: Optional[int] = None,
        max_fps: Optional[float] = None,
        jpeg_quality: Optional[int] = None,
        allow_unbounded_fps: bool = True,
    ) -> dict:
        """运行时原子更新推流参数（先完整校验再一次提交，失败时保持原配置不变）。"""
        new_width: Optional[int] = None
        new_height: Optional[int] = None
        new_fps: Optional[float] = None
        new_quality: Optional[int] = None

        if stream_width is not None:
            w = self._parse_int_field(stream_width, "stream_width")
            new_width = 0 if w <= 0 else int(max(160, min(w, 4096)))
        if stream_height is not None:
            h = self._parse_int_field(stream_height, "stream_height")
            new_height = 0 if h <= 0 else int(max(120, min(h, 4096)))
        if max_fps is not None:
            fps = self._parse_float_field(max_fps, "max_fps")
            if fps <= 0.0:
                if not allow_unbounded_fps:
                    raise ValueError("max_fps must be > 0")
                new_fps = 0.0
            else:
                new_fps = float(max(1.0, min(fps, 60.0)))
        if jpeg_quality is not None:
            q = self._parse_int_field(jpeg_quality, "jpeg_quality")
            new_quality = int(max(15, min(q, 95)))

        with self._client_lock:
            if new_width is not None:
                self.stream_width = new_width
            if new_height is not None:
                self.stream_height = new_height
            if new_fps is not None:
                self.max_fps = new_fps
                self._min_push_interval = (1.0 / self.max_fps) if self.max_fps > 0.0 else 0.0
            if new_quality is not None:
                self.jpeg_quality = new_quality
            return {
                "stream_width": self.stream_width,
                "stream_height": self.stream_height,
                "max_fps": self.max_fps,
                "jpeg_quality": self.jpeg_quality,
                "active_clients": self._active_clients,
            }

    @property
    def active_clients(self) -> int:
        with self._client_lock:
            return self._active_clients

    @property
    def has_clients(self) -> bool:
        return self.enable and self.active_clients > 0

    def _clear_cached_frame(self) -> None:
        """清空待编码槽与缓存 JPEG，并递增代次使在途编码任务结果失效。"""
        with self._slot_cond:
            self._pending_task = None
            with self._jpeg_cond:
                if not self._has_cached_or_inflight and self._latest_jpeg is None:
                    return
                self._cache_generation += 1
                self._latest_jpeg = None
                self._latest_is_stop_frame = False
                self._has_cached_or_inflight = False

    def _clear_non_diagnostic_cache(self) -> None:
        """最后一位观众断开时清除普通画面缓存与在途普通任务，但保留停机诊断图。"""
        with self._slot_cond:
            pending_is_stop = (
                self._pending_task is not None and self._pending_task.is_stop_frame
            )
            if not pending_is_stop:
                self._pending_task = None
            with self._jpeg_cond:
                if pending_is_stop or self._inflight_is_stop_frame or self._latest_is_stop_frame:
                    return
                if not self._has_cached_or_inflight and self._latest_jpeg is None:
                    return
                self._cache_generation += 1
                self._latest_jpeg = None
                self._latest_is_stop_frame = False
                self._has_cached_or_inflight = False

    def should_push(
        self,
        now_mono: Optional[float] = None,
        force: bool = False,
        clear_if_no_clients: bool = False,
        cache_when_idle: bool = False,
    ) -> bool:
        """快速判断当前帧是否需要投递给网页监控。

        - 普通帧：无客户端或未到限频间隔时直接短路；
        - 状态切换强制帧（``force=True``）：有客户端时绕过限频立即放行；
        - 停机诊断首帧（``cache_when_idle=True``）：即使无客户端也允许编码 1 帧供事后接入排查；
        - 停机恢复等清理（``clear_if_no_clients=True``）：无客户端时清除旧缓存并使在途任务失效。
        """
        if not self.enable:
            return False
        with self._client_lock:
            if self._active_clients <= 0:
                if cache_when_idle:
                    return True
                if clear_if_no_clients:
                    self._clear_cached_frame()
                return False
            if force:
                return True
            if self._min_push_interval > 0.0:
                now = time.perf_counter() if now_mono is None else float(now_mono)
                if self._last_push_mono > 0.0 and (now - self._last_push_mono) < self._min_push_interval:
                    return False
        return True

    def _init_flask(self) -> None:
        try:
            from flask import Flask, Response, jsonify, render_template_string, request
        except ImportError:
            self.enable = False
            return

        app = Flask(__name__)

        @app.route("/")
        def index():
            html = """
            <!doctype html>
            <html>
            <head>
              <meta charset="utf-8">
              <title>RoboVigor 2027 Autoaim Live HUD</title>
              <style>
                body { background: #111318; color: #e2e8f0; font-family: monospace; margin: 16px; }
                h3 { margin: 0 0 10px 0; }
                .toolbar {
                  display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
                  margin-bottom: 12px; padding: 8px 10px;
                  background: #1a202c; border: 1px solid #2d3748; border-radius: 6px;
                }
                .group { display: flex; align-items: center; gap: 4px; margin-right: 8px; }
                .label { color: #94a3b8; font-size: 12px; margin-right: 2px; }
                button {
                  background: #2d3748; color: #e2e8f0; border: 1px solid #4a5568;
                  border-radius: 4px; padding: 4px 8px; font-family: monospace;
                  font-size: 12px; cursor: pointer;
                }
                button:hover { background: #3b475c; }
                button.active { background: #2563eb; border-color: #60a5fa; color: #ffffff; }
                .status { color: #68d391; font-size: 12px; margin-left: auto; }
                img { max-width: 96vw; border: 2px solid #2d3748; border-radius: 6px; display: block; }
              </style>
            </head>
            <body>
              <h3>RoboVigor 2027 Sentry [Nano-A 192.168.10.1] — Traditional Autoaim HUD</h3>
              <div class="toolbar">
                <div class="group">
                  <span class="label">分辨率:</span>
                  <button data-res="640x512" onclick="setCfg({stream_width:640,stream_height:512})">640x512</button>
                  <button data-res="0x0" onclick="setCfg({stream_width:0,stream_height:0})">原图</button>
                </div>
                <div class="group">
                  <span class="label">帧率:</span>
                  <button data-fps="10" onclick="setCfg({max_fps:10})">10fps</button>
                  <button data-fps="15" onclick="setCfg({max_fps:15})">15fps</button>
                  <button data-fps="20" onclick="setCfg({max_fps:20})">20fps</button>
                  <button data-fps="30" onclick="setCfg({max_fps:30})">30fps</button>
                </div>
                <div class="group">
                  <span class="label">画质:</span>
                  <button data-q="60" onclick="setCfg({jpeg_quality:60})">Q60</button>
                  <button data-q="75" onclick="setCfg({jpeg_quality:75})">Q75</button>
                  <button data-q="90" onclick="setCfg({jpeg_quality:90})">Q90</button>
                </div>
                <span class="status" id="cfgStatus">加载中...</span>
              </div>
              <img src="/video_feed" alt="Live MJPEG Stream"/>
              <script>
                function renderState(cfg) {
                  const isOrig = cfg.stream_width === 0 || cfg.stream_height === 0;
                  const resKey = isOrig ? "0x0" : (cfg.stream_width + "x" + cfg.stream_height);
                  document.querySelectorAll("button[data-res]").forEach(b => {
                    b.classList.toggle("active", b.dataset.res === resKey);
                  });
                  document.querySelectorAll("button[data-fps]").forEach(b => {
                    b.classList.toggle("active", Number(b.dataset.fps) === Math.round(cfg.max_fps));
                  });
                  document.querySelectorAll("button[data-q]").forEach(b => {
                    b.classList.toggle("active", Number(b.dataset.q) === Number(cfg.jpeg_quality));
                  });
                  const resText = isOrig
                    ? "原图" : (cfg.stream_width + "x" + cfg.stream_height);
                  document.getElementById("cfgStatus").textContent =
                    "当前: " + resText + " | " + cfg.max_fps + "fps | Q" + cfg.jpeg_quality;
                }
                async function refreshCfg() {
                  try {
                    const r = await fetch("/api/config");
                    if (r.ok) renderState(await r.json());
                  } catch (e) {}
                }
                async function setCfg(patch) {
                  try {
                    const r = await fetch("/api/config", {
                      method: "POST",
                      headers: {"Content-Type": "application/json"},
                      body: JSON.stringify(patch)
                    });
                    if (r.ok) renderState(await r.json());
                  } catch (e) {}
                }
                refreshCfg();
              </script>
            </body>
            </html>
            """
            return render_template_string(html)

        @app.route("/api/config", methods=["GET", "POST"])
        def api_config():
            if request.method == "POST":
                data = request.get_json(silent=True) or {}
                try:
                    cfg = self.update_stream_config(
                        stream_width=data.get("stream_width"),
                        stream_height=data.get("stream_height"),
                        max_fps=data.get("max_fps"),
                        jpeg_quality=data.get("jpeg_quality"),
                        allow_unbounded_fps=False,
                    )
                except (TypeError, ValueError):
                    return jsonify({"error": "invalid config parameters"}), 400
                return jsonify(cfg)
            return jsonify(self.get_stream_config())

        @app.route("/video_feed")
        def video_feed():
            client_sock = request.environ.get("werkzeug.socket")
            return Response(
                self._stream_generator(client_sock=client_sock),
                mimetype="multipart/x-mixed-replace; boundary=frame",
            )

        self._app = app

    def start(self) -> None:
        if not self.enable or self._app is None:
            return
        self._stop_event.clear()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(
                target=self._encode_loop,
                name="web_monitor_encoder",
                daemon=True,
            )
            self._worker_thread.start()
        if self._server_thread is None or not self._server_thread.is_alive():
            self._server_thread = threading.Thread(
                target=lambda: self._app.run(
                    host=self.host, port=self.port, threaded=True, debug=False, use_reloader=False
                ),
                name="web_monitor_http",
                daemon=True,
            )
            self._server_thread.start()

    def stop(self) -> None:
        """优雅停止后台编码线程并唤醒阻塞中的流式客户端。"""
        self._stop_event.set()
        with self._slot_cond:
            self._pending_task = None
            self._slot_cond.notify_all()
        with self._jpeg_cond:
            self._jpeg_cond.notify_all()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=0.5)

    @staticmethod
    def _is_client_disconnected(client_sock) -> bool:
        """非阻塞探测底层 TCP socket 是否已收到对端关闭（EOF/RST）。"""
        if client_sock is None or not isinstance(client_sock, socket.socket):
            return False
        try:
            readable, _, _ = select.select([client_sock], [], [], 0.0)
            if readable:
                peeked = client_sock.recv(1, socket.MSG_PEEK)
                if peeked == b"":
                    return True
        except BlockingIOError:
            return False
        except OSError:
            return True
        except Exception:
            return False
        return False

    @staticmethod
    def _format_mjpeg_part(jpg: bytes) -> bytes:
        header = (
            f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n"
        ).encode("ascii")
        return header + jpg + b"\r\n"

    def _stream_generator(
        self,
        keepalive_interval_sec: float = 1.0,
        client_sock=None,
    ):
        with self._client_lock:
            self._active_clients += 1
        last_seq = -1
        last_yield_mono = time.perf_counter()
        wait_timeout = (
            min(0.2, keepalive_interval_sec) if keepalive_interval_sec > 0.0 else 0.2
        )
        try:
            while not self._stop_event.is_set():
                if self._is_client_disconnected(client_sock):
                    break
                jpg: Optional[bytes] = None
                send_keepalive = False
                with self._jpeg_cond:
                    if self._latest_jpeg is None or self._jpeg_seq == last_seq:
                        self._jpeg_cond.wait(timeout=wait_timeout)
                    if self._stop_event.is_set():
                        break
                    if self._latest_jpeg is not None and self._jpeg_seq != last_seq:
                        jpg = self._latest_jpeg
                        last_seq = self._jpeg_seq
                    elif keepalive_interval_sec > 0.0 and (
                        time.perf_counter() - last_yield_mono
                    ) >= keepalive_interval_sec:
                        jpg = self._latest_jpeg
                        send_keepalive = True

                if self._is_client_disconnected(client_sock):
                    break
                if jpg is not None:
                    yield self._format_mjpeg_part(jpg)
                    last_yield_mono = time.perf_counter()
                elif send_keepalive:
                    # 尚无任何 JPEG 帧时发送合法 RFC 2046 preamble 空行，触发 WSGI 写检测断开
                    yield b"\r\n"
                    last_yield_mono = time.perf_counter()
        finally:
            with self._client_lock:
                self._active_clients = max(0, self._active_clients - 1)
                if self._active_clients == 0:
                    self._clear_non_diagnostic_cache()

    @staticmethod
    def _compute_target_size(
        src_w: int, src_h: int, target_w: int, target_h: int
    ) -> Tuple[int, int]:
        if src_w <= 0 or src_h <= 0:
            return src_w, src_h
        # 任一维配置为 0 时保持原图分辨率；缩放时不允许放大超过源尺寸
        if target_w <= 0 or target_h <= 0:
            return src_w, src_h
        return min(src_w, target_w), min(src_h, target_h)

    def _render_and_encode(self, task: _RenderTask) -> Optional[bytes]:
        with self._client_lock:
            target_w = self.stream_width
            target_h = self.stream_height
            jpeg_quality = self.jpeg_quality

        src_h, src_w = task.bgr_frame.shape[:2]
        dst_w, dst_h = self._compute_target_size(src_w, src_h, target_w, target_h)

        if (dst_w, dst_h) != (src_w, src_h) and dst_w > 0 and dst_h > 0:
            vis = cv2.resize(task.bgr_frame, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
            scale_x = dst_w / float(src_w)
            scale_y = dst_h / float(src_h)
        else:
            vis = task.bgr_frame.copy()
            scale_x = 1.0
            scale_y = 1.0

        h, w = vis.shape[:2]
        compact_hud = w <= 800
        cross_size = 16 if compact_hud else 24
        poly_thickness = 1 if compact_hud else 2
        det_font_scale = 0.45 if compact_hud else 0.55
        det_thickness = 1 if compact_hud else 2
        marker_radius = 5 if compact_hud else 6
        aim_radius = 5 if compact_hud else 7
        hud_font_scale = 0.48 if compact_hud else 0.70
        hud_thickness = 1 if compact_hud else 2
        hud_x = 10 if compact_hud else 14
        hud_y0 = 22 if compact_hud else 30
        hud_step = 20 if compact_hud else 28

        # 画面光学中心十字准星
        cv2.drawMarker(vis, (w // 2, h // 2), (160, 160, 160), cv2.MARKER_CROSS, cross_size, 1)

        # 绘制装甲板四角多边形 [TL, TR, BR, BL]
        for det in task.detections:
            corners = det.corners_px.astype(np.float64, copy=True)
            corners[:, 0] *= scale_x
            corners[:, 1] *= scale_y
            pts = np.rint(corners).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 80), thickness=poly_thickness)
            tl = (int(pts[0, 0, 0]), int(pts[0, 0, 1]))
            cv2.putText(
                vis,
                f"ID:{det.robot_id} {det.confidence:.2f}",
                (tl[0], max(14, tl[1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                det_font_scale,
                (0, 255, 80),
                det_thickness,
            )

        if task.center_px is not None:
            cx = task.center_px[0] * scale_x
            cy = task.center_px[1] * scale_y
            if 0.0 <= cx < w and 0.0 <= cy < h:
                cv2.circle(vis, (int(round(cx)), int(round(cy))), marker_radius, (0, 220, 255), 2)

        if task.aim_px is not None:
            ax = task.aim_px[0] * scale_x
            ay = task.aim_px[1] * scale_y
            if 0.0 <= ax < w and 0.0 <= ay < h:
                color = (0, 0, 255) if task.fire else (255, 120, 0)
                cv2.circle(vis, (int(round(ax)), int(round(ay))), aim_radius, color, -1)

        hud_lines = [
            f"FPS: {task.fps:5.1f} | V_bullet: {task.bullet_speed_mps:.1f} m/s",
            f"Dist: {task.distance_m:4.2f} m | Omega: {task.omega_rad_s:+.2f} rad/s",
            f"Sigma_xy: {task.tracker_sigma_m * 100.0:4.1f} cm | Sigma_yaw: {task.yaw_sigma_rad * 57.2958:4.1f} deg",
            f"NIS: {task.nis:5.2f} | Rej: {int(task.rejected):3d} | dT_imu: {task.imu_age_ms:4.1f} ms | dT_img: {task.state_age_ms:4.1f} ms",
            f"FIRE: {'PERMIT [1]' if task.fire else 'HOLD [0]'}",
        ]
        for i, text in enumerate(hud_lines):
            cv2.putText(
                vis,
                text,
                (hud_x, hud_y0 + i * hud_step),
                cv2.FONT_HERSHEY_SIMPLEX,
                hud_font_scale,
                (0, 80, 255) if (i == 4 and task.fire) else (80, 255, 160),
                hud_thickness,
            )

        if task.status_text:
            cv2.putText(
                vis,
                task.status_text,
                (hud_x, max(hud_y0 + len(hud_lines) * hud_step + 12, h // 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                hud_font_scale,
                (0, 60, 255),
                hud_thickness,
            )

        ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok:
            return None
        return enc.tobytes()

    def _encode_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._slot_cond:
                while self._pending_task is None and not self._stop_event.is_set():
                    self._slot_cond.wait(timeout=0.2)
                if self._stop_event.is_set():
                    break
                task = self._pending_task
                self._pending_task = None
                if task is not None:
                    with self._jpeg_cond:
                        self._inflight_is_stop_frame = task.is_stop_frame

            if task is None:
                continue

            jpg: Optional[bytes] = None
            try:
                jpg = self._render_and_encode(task)
            except Exception:
                # 后台调试推流绝不允许抛出未捕获异常影响自瞄进程
                jpg = None

            with self._jpeg_cond:
                self._inflight_is_stop_frame = False
                self._completed_tasks += 1
                # 拒绝缓存清理前启动的旧代次在途任务，防止覆盖已清理的停机状态
                if jpg is not None and task.generation == self._cache_generation:
                    self._latest_jpeg = jpg
                    self._latest_is_stop_frame = task.is_stop_frame
                    self._jpeg_seq += 1
                self._jpeg_cond.notify_all()

    def render_and_push(
        self,
        bgr_frame: np.ndarray,
        detections: Iterable[ArmorDetection],
        center_px: Optional[Tuple[float, float]] = None,
        aim_px: Optional[Tuple[float, float]] = None,
        distance_m: float = 0.0,
        omega_rad_s: float = 0.0,
        bullet_speed_mps: float = 23.5,
        fire: int = 0,
        fps: float = 0.0,
        tracker_sigma_m: float = 0.0,
        yaw_sigma_rad: float = 0.0,
        nis: float = 0.0,
        rejected: int = 0,
        imu_age_ms: float = 0.0,
        state_age_ms: float = 0.0,
        status_text: str = "",
        force: bool = False,
        clear_if_no_clients: bool = False,
        cache_when_idle: bool = False,
        is_stop_frame: bool = False,
    ) -> Optional[np.ndarray]:
        """非阻塞投递最新帧与 HUD 元数据至后台编码线程。

        - 普通帧在无客户端或限频窗口内零开销返回；
        - ``force=True``（状态切换帧）绕过限频并递增代次作废旧在途任务；
        - ``cache_when_idle=True`` 允许无客户端时缓存停机诊断首帧供事后接入排查；
        - ``clear_if_no_clients=True`` 在无客户端时清除过时缓存并使在途任务失效。
        """
        if not self.enable:
            return None

        now = time.perf_counter()
        with self._client_lock:
            if self._active_clients <= 0:
                if not cache_when_idle:
                    if clear_if_no_clients:
                        self._clear_cached_frame()
                    return None
                self._last_push_mono = now
            else:
                if (
                    not force
                    and self._min_push_interval > 0.0
                    and self._last_push_mono > 0.0
                    and (now - self._last_push_mono) < self._min_push_interval
                ):
                    return None
                self._last_push_mono = now

        with self._slot_cond:
            # 若外部未调用 start() 但仍直接测试 render_and_push，在锁内延迟启动后台编码线程
            if self._worker_thread is None or not self._worker_thread.is_alive():
                if not self._stop_event.is_set():
                    self._worker_thread = threading.Thread(
                        target=self._encode_loop,
                        name="web_monitor_encoder",
                        daemon=True,
                    )
                    self._worker_thread.start()

            with self._jpeg_cond:
                if force or is_stop_frame:
                    # 状态切换强制帧递增代次，防止旧在途 FIRE PERMIT 编码完反过来覆写停机状态
                    self._cache_generation += 1
                    self._latest_jpeg = None
                    self._latest_is_stop_frame = False
                generation = self._cache_generation
                self._has_cached_or_inflight = True
            self._pending_task = _RenderTask(
                bgr_frame=bgr_frame,
                detections=tuple(detections),
                center_px=center_px,
                aim_px=aim_px,
                distance_m=distance_m,
                omega_rad_s=omega_rad_s,
                bullet_speed_mps=bullet_speed_mps,
                fire=fire,
                fps=fps,
                tracker_sigma_m=tracker_sigma_m,
                yaw_sigma_rad=yaw_sigma_rad,
                nis=nis,
                rejected=rejected,
                imu_age_ms=imu_age_ms,
                state_age_ms=state_age_ms,
                status_text=status_text,
                generation=generation,
                is_stop_frame=bool(is_stop_frame),
            )
            self._slot_cond.notify()
        return None
