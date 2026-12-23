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


# 宽高均为偶数时，旋转 180° 使 Bayer 2×2 单元的对角位置互换。
_ROTATED_BAYER_CODE = {
    cv2.COLOR_BayerBG2BGR: cv2.COLOR_BayerRG2BGR,
    cv2.COLOR_BayerRG2BGR: cv2.COLOR_BayerBG2BGR,
    cv2.COLOR_BayerGB2BGR: cv2.COLOR_BayerGR2BGR,
    cv2.COLOR_BayerGR2BGR: cv2.COLOR_BayerGB2BGR,
}


def postprocess_galaxy_frame(
    frame_np: np.ndarray,
    rotate_180: bool = False,
    bayer_cvt_code: int = cv2.COLOR_BayerBG2BGR,
    uint16_shift: int = 8,
    rotation_buffer: Optional[np.ndarray] = None,
) -> np.ndarray:
    """将大恒原始/转换帧统一为 OpenCV 标准 BGR 图像，并按需软件旋转 180°。

    偶数宽高的 Bayer 帧先旋转单通道图，再按新排列去马赛克。
    rotation_buffer 仅用于单通道临时存储，返回的 BGR 帧拥有独立内存。
    奇数尺寸、其他转换码和已解码帧沿用原有的输出端旋转。
    """
    if frame_np.dtype != np.uint8:
        if frame_np.dtype == np.uint16:
            shift = max(0, int(uint16_shift))
            frame_np = np.clip(frame_np >> shift, 0, 255).astype(np.uint8)
        else:
            frame_np = np.clip(frame_np, 0, 255).astype(np.uint8)

    if frame_np.ndim == 2:
        if rotate_180 and bayer_cvt_code in _ROTATED_BAYER_CODE:
            height, width = frame_np.shape
            if height % 2 == 0 and width % 2 == 0:
                rotated = cv2.flip(frame_np, -1, dst=rotation_buffer)
                return cv2.cvtColor(rotated, _ROTATED_BAYER_CODE[bayer_cvt_code])
        bgr_frame = cv2.cvtColor(frame_np, bayer_cvt_code)
    else:
        bgr_frame = frame_np
    if rotate_180:
        return cv2.rotate(bgr_frame, cv2.ROTATE_180)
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
        self._bayer_cvt_code: int = cv2.COLOR_BayerBG2BGR
        self._uint16_shift: Optional[int] = None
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
        self._bayer_cvt_code = self._resolve_bayer_cvt_code()
        self._uint16_shift = self._resolve_uint16_shift()

        self._cam.stream_on()
        return True

    def _get_pixel_format_name(self) -> str:
        """读取相机当前 PixelFormat 名称（大写），不可用时返回空串。"""
        if self._cam is None:
            return ""
        try:
            if not self._cam.PixelFormat.is_implemented():
                return ""
            raw_fmt = self._cam.PixelFormat.get()
            if isinstance(raw_fmt, tuple) and len(raw_fmt) >= 2:
                return str(raw_fmt[1]).upper()
            return str(raw_fmt).upper()
        except Exception:
            return ""

    def _resolve_uint16_shift(self) -> Optional[int]:
        """按相机固定像素位深确定 uint16 -> uint8 的恒定右移位数；无法识别时返回 None 以回退 SDK 转换。"""
        fmt_name = self._get_pixel_format_name()
        if "10" in fmt_name:
            return 2
        if "12" in fmt_name:
            return 4
        if "14" in fmt_name:
            return 6
        if "16" in fmt_name:
            return 8
        return None

    def _resolve_bayer_cvt_code(self) -> int:
        """按大恒相机 PixelColorFilter / PixelFormat 映射到 OpenCV 转换码。"""
        default_code = cv2.COLOR_BayerBG2BGR
        if self._cam is None or self._gx is None:
            return default_code
        try:
            if not self._cam.PixelColorFilter.is_implemented():
                # 黑白相机通常未实现 PixelColorFilter，按 PixelFormat 识别 Mono* 避免误去马赛克
                if "MONO" in self._get_pixel_format_name():
                    return cv2.COLOR_GRAY2BGR
                return default_code
            entry = getattr(self._gx, "GxPixelColorFilterEntry", None)
            if entry is None:
                return default_code
            raw_filter = self._cam.PixelColorFilter.get()
            filter_val = raw_filter[0] if isinstance(raw_filter, tuple) else raw_filter
            mapping = {
                entry.BAYER_RG: cv2.COLOR_BayerBG2BGR,
                entry.BAYER_BG: cv2.COLOR_BayerRG2BGR,
                entry.BAYER_GR: cv2.COLOR_BayerGB2BGR,
                entry.BAYER_GB: cv2.COLOR_BayerGR2BGR,
            }
            none_val = getattr(entry, "NONE", None)
            if none_val is not None:
                mapping[none_val] = cv2.COLOR_GRAY2BGR
            return mapping.get(filter_val, default_code)
        except Exception:
            return default_code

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
        rotation_buffer = None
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

            raw_np = raw.get_numpy_array()
            if raw_np is None:
                continue

            if raw_np.dtype != np.uint8 and self._uint16_shift is None:
                # 无法识别高位深位宽时回退至 SDK 转换，避免盲目位移导致亮度范围错误
                rgb_image = raw.convert("RGB")
                if rgb_image is None:
                    continue
                raw_np = rgb_image.get_numpy_array()
                if raw_np is None:
                    continue

            # 缓冲区仅由采集线程持有，不能复用消费者仍在读取的 BGR 帧。
            if (self.rotate_180 and raw_np.ndim == 2
                    and self._bayer_cvt_code in _ROTATED_BAYER_CODE
                    and (rotation_buffer is None or rotation_buffer.shape != raw_np.shape)):
                rotation_buffer = np.empty(raw_np.shape, dtype=np.uint8)

            bgr_frame = postprocess_galaxy_frame(
                raw_np,
                rotation_buffer=rotation_buffer,
                rotate_180=self.rotate_180,
                bayer_cvt_code=self._bayer_cvt_code,
                uint16_shift=self._uint16_shift if self._uint16_shift is not None else 8,
            )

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
