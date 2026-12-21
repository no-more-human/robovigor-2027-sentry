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
================================================================================
"""
import threading
import time
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

from rv_autoaim.detectors.base_detector import ArmorDetection


class WebDebugMonitor:
    """线程安全的轻量级 Flask MJPEG 自瞄调试画面服务器。"""

    def __init__(
        self,
        enable: bool = False,
        host: str = "0.0.0.0",
        port: int = 5000,
        jpeg_quality: int = 75,
    ) -> None:
        self.enable = bool(enable)
        self.host = str(host)
        self.port = int(port)
        self.jpeg_quality = int(max(15, min(jpeg_quality, 95)))

        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._app = None
        self._thread: Optional[threading.Thread] = None

        if self.enable:
            self._init_flask()

    def _init_flask(self) -> None:
        try:
            from flask import Flask, Response, render_template_string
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
                img { max-width: 96vw; border: 2px solid #2d3748; border-radius: 6px; }
              </style>
            </head>
            <body>
              <h3>RoboVigor 2027 Sentry [Nano-A 192.168.10.1] — Traditional Autoaim HUD</h3>
              <img src="/video_feed" alt="Live MJPEG Stream"/>
            </body>
            </html>
            """
            return render_template_string(html)

        @app.route("/video_feed")
        def video_feed():
            return Response(
                self._stream_generator(),
                mimetype="multipart/x-mixed-replace; boundary=frame",
            )

        self._app = app

    def start(self) -> None:
        if not self.enable or self._app is None:
            return
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=lambda: self._app.run(
                    host=self.host, port=self.port, threaded=True, debug=False, use_reloader=False
                ),
                daemon=True,
            )
            self._thread.start()

    def _stream_generator(self):
        while True:
            with self._lock:
                jpg = self._latest_jpeg
            if jpg is None:
                time.sleep(0.02)
                continue
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.025)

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
    ) -> Optional[np.ndarray]:
        if not self.enable:
            return None

        vis = bgr_frame.copy()
        h, w = vis.shape[:2]
        # 画面光学中心十字准星
        cv2.drawMarker(vis, (w // 2, h // 2), (160, 160, 160), cv2.MARKER_CROSS, 24, 1)

        # 绘制装甲板四角多边形 [TL, TR, BR, BL]
        for det in detections:
            pts = det.corners_px.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 80), thickness=2)
            tl = tuple(det.corners_px[0].astype(int))
            cv2.putText(
                vis,
                f"ID:{det.robot_id} {det.confidence:.2f}",
                (tl[0], max(18, tl[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 80),
                2,
            )

        if center_px is not None and 0 <= center_px[0] < w and 0 <= center_px[1] < h:
            cv2.circle(vis, (int(center_px[0]), int(center_px[1])), 6, (0, 220, 255), 2)

        if aim_px is not None and 0 <= aim_px[0] < w and 0 <= aim_px[1] < h:
            color = (0, 0, 255) if fire else (255, 120, 0)
            cv2.circle(vis, (int(aim_px[0]), int(aim_px[1])), 7, color, -1)

        hud_lines = [
            f"FPS: {fps:5.1f} | V_bullet: {bullet_speed_mps:.1f} m/s",
            f"Dist: {distance_m:4.2f} m | Omega: {omega_rad_s:+.2f} rad/s",
            f"Sigma_xy: {tracker_sigma_m * 100.0:4.1f} cm | Sigma_yaw: {yaw_sigma_rad * 57.2958:4.1f} deg",
            f"NIS: {nis:5.2f} | Rej: {int(rejected):3d} | dT_imu: {imu_age_ms:4.1f} ms | dT_img: {state_age_ms:4.1f} ms",
            f"FIRE: {'PERMIT [1]' if fire else 'HOLD [0]'}",
        ]
        for i, text in enumerate(hud_lines):
            cv2.putText(
                vis,
                text,
                (14, 30 + i * 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 80, 255) if (i == 4 and fire) else (80, 255, 160),
                2,
            )

        if status_text:
            cv2.putText(
                vis,
                status_text,
                (14, max(190, h // 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 60, 255),
                2,
            )

        ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            with self._lock:
                self._latest_jpeg = enc.tobytes()
        return vis
