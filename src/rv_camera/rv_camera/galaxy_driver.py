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
import logging
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

_LOG = logging.getLogger(__name__)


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

    _FRAME_TIMEOUT = 0.5
    _RETRY_DELAY = 0.5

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
        logger=_LOG,
    ) -> None:
        self._logger = logger
        self.serial_number = serial_number.strip()
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.exposure_us = float(exposure_us)
        self.gain_db = float(gain_db)
        self.wb_rgb = tuple(wb_rgb)
        self.rotate_180 = bool(rotate_180)

        self._gx = None
        self._device_manager = None
        self._cam = None
        self._bayer_cvt_code: int = cv2.COLOR_BayerBG2BGR
        self._uint16_shift: Optional[int] = None
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._sync_opening = False
        self._frame_gap = 0.0
        self._last_valid_ts = None
        self._pending_gap = 0.0
        self._settings_lock = threading.RLock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._consumed: bool = True
        self._stop = threading.Event()
        self.state = "stopped"
        self.reconnect_count = 0
        self.last_error = ""
        self._rotation_buffer = None
        self._thread: Optional[threading.Thread] = None

        self.frames_captured = 0
        self.frames_skipped = 0

    def _load_sdk(self) -> None:
        if self._gx is not None:
            return
        try:
            import gxipy as gx  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未检测到 gxipy (大恒 Galaxy Python SDK)！无车离线测试请将 source_type 设为 'video' 或 'synthetic'。"
            ) from exc

        self._gx = gx

    def open(self) -> bool:
        """同步打开设备，后台采集期间不得另行打开。"""
        with self._lifecycle_lock:
            if self._sync_opening or (self._thread is not None and self._thread.is_alive()):
                raise RuntimeError("Galaxy 正在打开或采集，无法重复打开设备")
            self._stop.clear()
            if self._cam is not None:
                return True
            self._sync_opening = True

        # SDK 阻塞期间允许 stop() 发出取消。仅打开设备的线程负责清理。
        try:
            opened = self._open_device()
        finally:
            with self._lifecycle_lock:
                cancelled = self._stop.is_set()
                if not cancelled:
                    self._sync_opening = False
            if cancelled:
                try:
                    self._close_camera()
                finally:
                    with self._lifecycle_lock:
                        self._sync_opening = False
        return opened and not cancelled

    def _open_device(self) -> bool:
        self._load_sdk()
        gx = self._gx
        self._device_manager = gx.DeviceManager()
        if self._stop.is_set():
            return False
        dev_num, dev_info_list = self._device_manager.update_device_list()
        if self._stop.is_set() or dev_num == 0:
            return False

        if not self.serial_number:
            if dev_num != 1:
                raise RuntimeError("检测到多台 Galaxy 相机，请指定 serial_number")
            # 首次选定后即固定设备，开流失败时也不能切换到另一套标定。
            self.serial_number = dev_info_list[0].get("sn") or ""
            if self.serial_number:
                self._logger.warning(f"未指定 serial_number，自动绑定 {self.serial_number}，请核对标定")
        sn = self.serial_number
        if not sn or not any(info.get("sn") == sn for info in dev_info_list):
            return False
        self._cam = self._device_manager.open_device_by_sn(sn)
        try:
            # SDK 调用可能晚于 stop() 返回，取消后不再推进到下一阶段。
            if not self._stop.is_set():
                self._configure_camera()
            if self._stop.is_set():
                self._close_camera()
                return False
            self._cam.stream_on()
        except Exception:
            self._close_camera()
            raise
        self.serial_number = sn
        return True

    def _configure_camera(self) -> None:
        gx = self._gx
        # SDK 调用可能阻塞，返回后若已请求停止，跳过剩余配置并由 open() 清理。
        for name, value in (
            ("TriggerMode", gx.GxSwitchEntry.OFF),
            ("Width", self.width),
            ("Height", self.height),
            ("AcquisitionFrameRateMode", gx.GxSwitchEntry.ON),
            ("AcquisitionFrameRate", self.fps),
            ("ExposureAuto", gx.GxAutoEntry.OFF),
            ("GainAuto", gx.GxAutoEntry.OFF),
            ("BalanceWhiteAuto", gx.GxAutoEntry.OFF),
        ):
            if self._stop.is_set():
                return
            feature = getattr(self._cam, name)
            if feature.is_implemented() and not self._stop.is_set():
                feature.set(value)

        # 读取重连配置和应用设置期间，避免并发更新被旧值覆盖。
        with self._settings_lock:
            if self._stop.is_set():
                return
            self.set_exposure(self.exposure_us)
            if self._stop.is_set():
                return
            self.set_gain(self.gain_db)
            if self._stop.is_set():
                return
            self.set_white_balance(*self.wb_rgb)
        if not self._stop.is_set():
            self._bayer_cvt_code = self._resolve_bayer_cvt_code()
        if not self._stop.is_set():
            self._uint16_shift = self._resolve_uint16_shift()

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
        """正常运行时重复启动无效，停止超时后需等旧线程退出再重试。"""
        with self._lifecycle_lock:
            if self._sync_opening:
                raise RuntimeError("Galaxy 同步打开尚未结束，请稍后重试 start()")
            if self._thread is not None and self._thread.is_alive():
                if self._stop.is_set():
                    raise RuntimeError("Galaxy 采集线程正在退出，请等待设备释放后重试 start()")
                return
            self._load_sdk()  # 缺少 SDK 属于部署错误，仍在调用线程直接报错。
            self._stop.clear()
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop.set()
            if self._sync_opening:
                return  # 同步 open() 在 SDK 返回后完成清理
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=2.0)
                if self._thread.is_alive():
                    self._logger.warning("Galaxy SDK 尚未退出，等待采集线程自行释放设备")
                    return
            else:
                self._close_camera()  # 兼容只调用 open() 的场景

    def _close_camera(self) -> None:
        with self._lock:
            self._latest_frame = None
            self._latest_ts = 0.0
            self._consumed = True
        with self._settings_lock:
            cam, self._cam = self._cam, None
        if cam is not None:
            try:
                cam.stream_off()
            except Exception:
                pass  # 拔线后停流可能失败，仍需尝试关闭设备。
            try:
                cam.close_device()
            except Exception as exc:
                self._logger.warning(f"Galaxy 关闭设备失败: {exc}")
        self._device_manager = None

    def _capture_loop(self) -> None:
        delay = self._RETRY_DELAY
        next_warning = 0.0
        was_online = False
        self.state = "connecting"
        last_good = time.monotonic()
        try:
            while not self._stop.is_set():
                if self._cam is None:
                    self.state = "connecting"
                    try:
                        if not self._open_device():
                            if self._stop.is_set():
                                break
                            raise ConnectionError("未找到指定相机")
                        last_good = time.monotonic()
                        continue
                    except Exception as exc:
                        self.last_error = str(exc)
                else:
                    try:
                        valid = self._capture_one()
                        error = "没有有效图像"
                    except Exception as exc:
                        valid, error = False, str(exc)
                    if self._stop.is_set():
                        break
                    if valid:
                        last_good = time.monotonic()
                        if self.state != "streaming":
                            self.state = "streaming"
                            if was_online:
                                self.reconnect_count += 1
                            was_online = True
                            delay = self._RETRY_DELAY
                            self.last_error = ""
                            self._logger.info(f"Galaxy 相机 {self.serial_number} 已收到有效帧，采集就绪")
                        continue
                    if time.monotonic() - last_good < self._FRAME_TIMEOUT:
                        self._stop.wait(0.01)
                        continue
                    self.last_error = error

                self.state = "recovering"
                self._close_camera()
                if time.monotonic() >= next_warning:
                    self._logger.warning(f"Galaxy 相机 {self.serial_number} 异常，准备重连: {self.last_error}")
                    next_warning = time.monotonic() + 5.0
                self._stop.wait(delay)
                delay = min(5.0, delay * 2)
        finally:
            self._close_camera()
            self.state = "stopped"

    def _capture_one(self) -> bool:
        """有效的主动跳帧也表明设备仍在正常出图。"""
        raw = self._cam.data_stream[0].get_image(timeout=100)
        if raw is None or raw.get_status() != self._gx.GxFrameStatusList.SUCCESS:
            return False

        capture_ts = time.perf_counter()
        self.frames_captured += 1

        # 继承旧仓关键优化：若推理线程尚未取走上一帧，跳过耗时的 Bayer 转码
        with self._lock:
            skip = self._latest_frame is not None and not self._consumed
            if skip:
                self._record_valid_capture(capture_ts)
        if skip:
            self.frames_skipped += 1
            return True

        raw_np = raw.get_numpy_array()
        if raw_np is None:
            return False

        if raw_np.dtype != np.uint8 and self._uint16_shift is None:
            # 无法识别高位深位宽时回退至 SDK 转换，避免盲目位移导致亮度范围错误
            rgb_image = raw.convert("RGB")
            if rgb_image is None:
                return False
            raw_np = rgb_image.get_numpy_array()
            if raw_np is None:
                return False

        # 缓冲区仅由采集线程持有，不能复用消费者仍在读取的 BGR 帧。
        if (self.rotate_180 and raw_np.ndim == 2
                and self._bayer_cvt_code in _ROTATED_BAYER_CODE
                and (self._rotation_buffer is None or self._rotation_buffer.shape != raw_np.shape)):
            self._rotation_buffer = np.empty(raw_np.shape, dtype=np.uint8)

        bgr_frame = postprocess_galaxy_frame(
            raw_np,
            rotation_buffer=self._rotation_buffer,
            rotate_180=self.rotate_180,
            bayer_cvt_code=self._bayer_cvt_code,
            uint16_shift=self._uint16_shift if self._uint16_shift is not None else 8,
        )

        with self._lock:
            self._record_valid_capture(capture_ts)
            # 只交付截至本帧的间隔。之后的跳帧间隔留给下一张实际转换的帧。
            self._frame_gap, self._pending_gap = self._pending_gap, 0.0
            self._latest_frame = bgr_frame
            self._latest_ts = capture_ts
            self._consumed = False
        return True

    def _record_valid_capture(self, stamp: float) -> None:
        """在帧锁内计入主动跳帧，保留两次消费之间最长的采集间隔。"""
        if self._last_valid_ts is not None:
            self._pending_gap = max(self._pending_gap, stamp - self._last_valid_ts)
        self._last_valid_ts = stamp

    def get_frame_with_gap(self) -> Tuple[Optional[np.ndarray], float, float]:
        """同时读取帧和采集间隔，空帧时也报告持续无图的时间。"""
        with self._lock:
            if self._stop.is_set() or self._latest_frame is None or self._consumed:
                idle = 0.0 if self._last_valid_ts is None else time.perf_counter() - self._last_valid_ts
                return None, 0.0, max(idle, self._pending_gap)
            self._consumed = True
            return self._latest_frame, self._latest_ts, self._frame_gap

    def get_frame(self) -> Tuple[Optional[np.ndarray], float]:
        """保持相机节点和标定工具的双返回值接口。"""
        frame, stamp, _ = self.get_frame_with_gap()
        return frame, stamp

    # 离线时保存目标值，在线写入抛异常时保留原配置。
    def set_exposure(self, exposure_us: float) -> None:
        value = float(exposure_us)
        with self._settings_lock:
            if self._cam is not None and self._cam.ExposureTime.is_implemented():
                self._cam.ExposureTime.set(value)
            self.exposure_us = value

    def set_gain(self, gain_db: float) -> None:
        value = float(gain_db)
        with self._settings_lock:
            if self._cam is not None and self._cam.Gain.is_implemented():
                self._cam.Gain.set(value)
            self.gain_db = value

    def set_white_balance(self, r: float, g: float, b: float) -> None:
        rgb = tuple(max(1.0, min(float(v), 7.99)) for v in (r, g, b))
        with self._settings_lock:
            # 取消同步打开后，旧设备可能尚未释放。此时仅保存下次连接的配置。
            if self._stop.is_set():
                self.wb_rgb = rgb
                return
            if self._cam is not None and self._cam.BalanceRatioSelector.is_implemented():
                selector = self._gx.GxBalanceRatioSelectorEntry
                # SDK 分通道写入。保留每次成功写入的值，后续通道失败仍向调用方报错。
                for i, entry in enumerate((selector.RED, selector.GREEN, selector.BLUE)):
                    if self._stop.is_set():
                        break
                    self._cam.BalanceRatioSelector.set(entry)
                    if self._stop.is_set():
                        break
                    self._cam.BalanceRatio.set(rgb[i])
                    self.wb_rgb = rgb[:i + 1] + self.wb_rgb[i + 1:]
            else:
                self.wb_rgb = rgb
