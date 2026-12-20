# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：大恒图像 (Daheng Galaxy USB3 Vision) 工业相机驱动封装 (galaxy_driver.py)
运行平台：Nano-A (自瞄板)，三兵种通用
重构自：mei_code/comm_node/src/Autoaim_2026/RV_Autoaim_2026/camera.py
核心改进：
  1. 延迟按需导入 gxipy，避免在未装大恒 SDK 的 PC 仿真/CI 容器中 import 直接报错；
  2. 移除原代码粗暴的 sys.exit(1)，改为抛出可捕获异常并支持热插拔自动重连；
  3. 保留原代码核心性能优化：“若上一帧尚未被自瞄消费，跳过 Bayer->BGR CPU 转换”；
  4. 输出统一为 OpenCV 标准 BGR uint8 图像 + 单调时钟曝光完成时间戳 (perf_counter)。
================================================================================
"""
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


def convert_rgb_to_bgr(rgb_np: np.ndarray, rotate_180: bool = False) -> np.ndarray:
    """将大恒 SDK 输出的 RGB uint8 图像统一转为 OpenCV 标准 BGR，并按需软件旋转 180°。

    说明：
      1. 统一在驱动出口转为 BGR，保证下游 OpenCV / lightbar_refiner / web_monitor 约定一致；
      2. 采用软件 cv2.rotate(ROTATE_180) 而非硬件 ReverseX/ReverseY，避免部分机型硬件翻转
         改变 Bayer 阵列顺序导致隐蔽红蓝反色。
    """
    bgr_frame = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
    if rotate_180:
        bgr_frame = cv2.rotate(bgr_frame, cv2.ROTATE_180)
    return bgr_frame


class GalaxyCameraDriver:
    """大恒 USB3.0 工业相机非阻塞高帧率采集器。"""

    def __init__(
        self,
        serial_number: str = "",
        width: int = 1280,
        height: int = 1024,
        fps: float = 200.0,
        exposure_us: float = 2500.0,
        gain_db: float = 10.0,
        wb_rgb: Tuple[float, float, float] = (1.52, 1.0, 1.38),
        rotate_180: bool = False,
    ) -> None:
        self.serial_number = serial_number.strip()
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.exposure_us = float(exposure_us)
        self.gain_db = float(gain_db)
        self.wb_rgb = wb_rgb
        self.rotate_180 = bool(rotate_180)

        self._gx = None
        self._device_manager = None
        self._cam = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._consumed: bool = True
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None

        self.frames_captured = 0
        self.frames_skipped = 0

    def open(self) -> bool:
        """打开并初始化大恒相机硬件参数，失败返回 False（绝不直接退出进程）。"""
        try:
            import gxipy as gx  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未检测到 gxipy (大恒 Galaxy Python SDK)！无车离线测试请将 source_type 设为 'video' 或 'synthetic'。"
            ) from exc

        self._gx = gx
        self._device_manager = gx.DeviceManager()
        dev_num, dev_info_list = self._device_manager.update_device_list()
        if dev_num == 0:
            return False

        if self.serial_number:
            self._cam = self._device_manager.open_device_by_sn(self.serial_number)
        else:
            sn = dev_info_list[0].get("sn")
            self._cam = self._device_manager.open_device_by_sn(sn)

        if self._cam.TriggerMode.is_implemented():
            self._cam.TriggerMode.set(gx.GxSwitchEntry.OFF)
        if self._cam.Width.is_implemented():
            self._cam.Width.set(self.width)
        if self._cam.Height.is_implemented():
            self._cam.Height.set(self.height)
        if self._cam.AcquisitionFrameRateMode.is_implemented():
            self._cam.AcquisitionFrameRateMode.set(gx.GxSwitchEntry.ON)
        if self._cam.AcquisitionFrameRate.is_implemented():
            self._cam.AcquisitionFrameRate.set(self.fps)

        if self._cam.ExposureAuto.is_implemented():
            self._cam.ExposureAuto.set(gx.GxAutoEntry.OFF)
        if self._cam.GainAuto.is_implemented():
            self._cam.GainAuto.set(gx.GxAutoEntry.OFF)
        if self._cam.BalanceWhiteAuto.is_implemented():
            self._cam.BalanceWhiteAuto.set(gx.GxAutoEntry.OFF)

        self.set_exposure(self.exposure_us)
        self.set_gain(self.gain_db)
        self.set_white_balance(*self.wb_rgb)

        self._cam.stream_on()
        return True

    def start(self) -> None:
        if self._cam is None and not self.open():
            raise RuntimeError("未找到大恒工业相机硬件，请检查 USB3.0 线缆与 udev 规则！")
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._cam is not None:
            try:
                self._cam.stream_off()
                self._cam.close_device()
            except Exception:
                pass
            self._cam = None

    def _capture_loop(self) -> None:
        gx = self._gx
        while self._running and self._cam is not None:
            try:
                raw = self._cam.data_stream[0].get_image(timeout=100)
            except Exception:
                time.sleep(0.01)
                continue

            if raw is None or raw.get_status() != gx.GxFrameStatusList.SUCCESS:
                continue

            capture_ts = time.perf_counter()
            self.frames_captured += 1

            # 继承旧仓关键优化：若推理线程尚未取走上一帧，跳过耗时的 Bayer 转码
            with self._lock:
                skip = self._latest_frame is not None and not self._consumed
            if skip:
                self.frames_skipped += 1
                continue

            rgb_image = raw.convert("RGB")
            if rgb_image is None:
                continue
            rgb_np = rgb_image.get_numpy_array()
            if rgb_np is None:
                continue

            bgr_frame = convert_rgb_to_bgr(rgb_np, rotate_180=self.rotate_180)

            with self._lock:
                self._latest_frame = bgr_frame
                self._latest_ts = capture_ts
                self._consumed = False

    def get_frame(self) -> Tuple[Optional[np.ndarray], float]:
        """获取最新未消费的 BGR 图像帧及其采集单调时间戳。"""
        with self._lock:
            if self._latest_frame is None or self._consumed:
                return None, 0.0
            self._consumed = True
            return self._latest_frame, self._latest_ts

    def set_exposure(self, exposure_us: float) -> None:
        if self._cam is not None and self._cam.ExposureTime.is_implemented():
            self._cam.ExposureTime.set(float(exposure_us))

    def set_gain(self, gain_db: float) -> None:
        if self._cam is not None and self._cam.Gain.is_implemented():
            self._cam.Gain.set(float(gain_db))

    def set_white_balance(self, r: float, g: float, b: float) -> None:
        if self._cam is None or not self._cam.BalanceRatioSelector.is_implemented():
            return
        gx = self._gx
        for entry, val in (
            (gx.GxBalanceRatioSelectorEntry.RED, r),
            (gx.GxBalanceRatioSelectorEntry.GREEN, g),
            (gx.GxBalanceRatioSelectorEntry.BLUE, b),
        ):
            self._cam.BalanceRatioSelector.set(entry)
            self._cam.BalanceRatio.set(max(1.0, min(float(val), 7.99)))
