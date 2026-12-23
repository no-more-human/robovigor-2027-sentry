# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：装甲板神经网络检测器封装 (yolo_detector.py)
运行平台：Nano-A (Orin Nano 8GB) / PC 调试端
【代码要求与目的】
  继承 BaseArmorDetector，输入 BGR 原图与敌方颜色，输出有序四角点 [TL, TR, BR, BL] 的 ArmorDetection 列表。
  内存红线：实车 Nano-A 严禁 import torch / ultralytics（会吃掉近 2GB 共享内存）。
【现有问题与队员改进方向】
  1. 当前基线使用 onnxruntime 加载 2026 旧版矩形框模型 (`best_256n_legacy2026.onnx`)；
     等 12 月中旬 2027 点阵屏装甲板到货后，需重新采集训练关键点模型（直接回归 4 个灯条顶点）并更新后处理。
  2. 在 Orin Nano 8GB 上，onnxruntime CPU/默认执行器帧率有限；请思考如何编写纯 TensorRT
     (`.engine` + CUDA 显存绑定) 推理后端替换本基线，以稳定跑满 150~200 FPS。
================================================================================
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import ctypes
import ctypes.util
import logging
import threading
import yaml

import cv2
import numpy as np

from rv_autoaim.detectors.base_detector import ArmorDetection, BaseArmorDetector
from rv_autoaim.detectors.lightbar_refiner import LightbarRefiner

_LOGGER = logging.getLogger(__name__)

_CUDA_MEMCPY_HOST_TO_DEVICE = 1
_CUDA_MEMCPY_DEVICE_TO_HOST = 2


def _load_cudart() -> ctypes.CDLL:
    """通过标准库 ctypes 加载 CUDA Runtime，零外部依赖（不依赖 pycuda/torch）。"""
    candidates = ["libcudart.so", "libcudart.so.12"]
    found = ctypes.util.find_library("cudart")
    if found and found not in candidates:
        candidates.append(found)

    last_exc: Optional[Exception] = None
    lib: Optional[ctypes.CDLL] = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError as exc:
            last_exc = exc

    if lib is None:
        raise RuntimeError(f"无法加载 CUDA Runtime (libcudart.so): {last_exc}")

    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int

    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int

    lib.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cudaMemcpyAsync.restype = ctypes.c_int

    lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaStreamCreate.restype = ctypes.c_int

    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int

    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaStreamDestroy.restype = ctypes.c_int

    if hasattr(lib, "cudaGetErrorString"):
        lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        lib.cudaGetErrorString.restype = ctypes.c_char_p

    return lib


class _TensorRT10Runner:
    """基于 TensorRT 10.x 张量名 API + ctypes libcudart 的零额外依赖推理封装。"""

    def __init__(self, engine_path: Path) -> None:
        import tensorrt as trt  # type: ignore

        self._closed = False
        self._cudart = _load_cudart()
        self._stream = ctypes.c_void_p()
        self._device_ptrs: List[ctypes.c_void_p] = []
        self._runtime = None
        self._engine = None
        self._context = None

        self._input_name = ""
        self._input_shape: Tuple[int, ...] = ()
        self._input_dtype = np.dtype(np.float32)
        self._input_nbytes = 0
        self._d_input = ctypes.c_void_p()

        self._outputs: List[Tuple[str, ctypes.c_void_p, np.ndarray, int]] = []
        self.input_hw: Tuple[int, int] = (256, 256)

        try:
            logger = trt.Logger(trt.Logger.WARNING)
            self._runtime = trt.Runtime(logger)
            engine_bytes = engine_path.read_bytes()
            self._engine = self._runtime.deserialize_cuda_engine(engine_bytes)
            if self._engine is None:
                raise RuntimeError(f"TensorRT 反序列化引擎失败: {engine_path}")

            self._context = self._engine.create_execution_context()
            if self._context is None:
                raise RuntimeError(f"TensorRT 创建执行上下文失败: {engine_path}")

            self._cuda_check(
                self._cudart.cudaStreamCreate(ctypes.byref(self._stream)),
                "cudaStreamCreate",
            )

            input_names: List[str] = []
            output_names: List[str] = []
            for idx in range(int(self._engine.num_io_tensors)):
                name = self._engine.get_tensor_name(idx)
                mode = self._engine.get_tensor_mode(name)
                if mode == trt.TensorIOMode.INPUT:
                    input_names.append(name)
                elif mode == trt.TensorIOMode.OUTPUT:
                    output_names.append(name)

            if not input_names or not output_names:
                raise RuntimeError(
                    f"TensorRT 引擎 IO 张量异常: inputs={input_names}, outputs={output_names}"
                )

            # 1. 分配主输入张量显存
            self._input_name = input_names[0]
            in_shape = tuple(int(d) for d in self._engine.get_tensor_shape(self._input_name))
            if any(d <= 0 for d in in_shape):
                if in_shape[0] <= 0 and all(d > 0 for d in in_shape[1:]):
                    in_shape = (1,) + in_shape[1:]
                    self._context.set_input_shape(self._input_name, in_shape)
                else:
                    raise RuntimeError(f"不支持动态输入尺寸: {self._input_name} shape={in_shape}")

            self._input_shape = in_shape
            self._input_dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(self._input_name)))
            self._input_nbytes = int(np.prod(self._input_shape)) * self._input_dtype.itemsize
            self._d_input = self._alloc_device(self._input_nbytes, self._input_name)

            if len(self._input_shape) == 4:
                self.input_hw = (int(self._input_shape[2]), int(self._input_shape[3]))

            # 2. 为每个输出张量分配固定显存与复用 Host 缓冲（推理循环零 malloc）
            for out_name in output_names:
                out_shape = tuple(int(d) for d in self._context.get_tensor_shape(out_name))
                if any(d <= 0 for d in out_shape):
                    out_shape = tuple(int(d) for d in self._engine.get_tensor_shape(out_name))
                if any(d <= 0 for d in out_shape):
                    raise RuntimeError(f"无法确定输出张量尺寸: {out_name} shape={out_shape}")

                out_dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(out_name)))
                out_nbytes = int(np.prod(out_shape)) * out_dtype.itemsize
                d_out = self._alloc_device(out_nbytes, out_name)
                h_out = np.empty(out_shape, dtype=out_dtype)
                self._outputs.append((out_name, d_out, h_out, out_nbytes))
        except Exception:
            self.close()
            raise

    def _cuda_error_str(self, err: int) -> str:
        if hasattr(self._cudart, "cudaGetErrorString"):
            raw = self._cudart.cudaGetErrorString(err)
            if raw:
                return f" ({raw.decode('utf-8', errors='replace')})"
        return ""

    def _cuda_check(self, err: int, op: str) -> None:
        if err == 0:
            return
        raise RuntimeError(f"CUDA {op} 失败: code={err}{self._cuda_error_str(err)}")

    def _alloc_device(self, nbytes: int, tensor_name: str) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        self._cuda_check(
            self._cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(nbytes)),
            f"cudaMalloc({tensor_name})",
        )
        self._device_ptrs.append(ptr)
        return ptr

    def infer(self, blob: np.ndarray) -> np.ndarray:
        if self._closed:
            raise RuntimeError("TensorRT 推理器已释放")

        host_in = np.ascontiguousarray(blob, dtype=self._input_dtype)
        if host_in.nbytes != self._input_nbytes:
            raise ValueError(
                f"TensorRT 输入字节数不匹配: got {host_in.nbytes}, expected {self._input_nbytes}"
            )

        self._cuda_check(
            self._cudart.cudaMemcpyAsync(
                self._d_input,
                ctypes.c_void_p(host_in.ctypes.data),
                ctypes.c_size_t(self._input_nbytes),
                _CUDA_MEMCPY_HOST_TO_DEVICE,
                self._stream,
            ),
            "cudaMemcpyAsync(H2D)",
        )

        self._context.set_tensor_address(self._input_name, int(self._d_input.value))
        for out_name, d_out, _, _ in self._outputs:
            self._context.set_tensor_address(out_name, int(d_out.value))

        ok = self._context.execute_async_v3(int(self._stream.value))
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 执行返回 False")

        _, d_out0, h_out0, out0_nbytes = self._outputs[0]
        self._cuda_check(
            self._cudart.cudaMemcpyAsync(
                ctypes.c_void_p(h_out0.ctypes.data),
                d_out0,
                ctypes.c_size_t(out0_nbytes),
                _CUDA_MEMCPY_DEVICE_TO_HOST,
                self._stream,
            ),
            "cudaMemcpyAsync(D2H)",
        )
        self._cuda_check(
            self._cudart.cudaStreamSynchronize(self._stream),
            "cudaStreamSynchronize",
        )
        return h_out0.astype(np.float32, copy=False)

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True

        cudart = getattr(self, "_cudart", None)
        if cudart is not None:
            for ptr in getattr(self, "_device_ptrs", []):
                if ptr and ptr.value:
                    try:
                        err = int(cudart.cudaFree(ptr))
                        if err != 0:
                            _LOGGER.warning(
                                "CUDA cudaFree 失败: code=%d%s",
                                err,
                                self._cuda_error_str(err),
                            )
                    except Exception as exc:
                        _LOGGER.warning("CUDA cudaFree 异常: %s", exc)
            self._device_ptrs = []

            stream = getattr(self, "_stream", None)
            if stream and stream.value:
                try:
                    err = int(cudart.cudaStreamDestroy(stream))
                    if err != 0:
                        _LOGGER.warning(
                            "CUDA cudaStreamDestroy 失败: code=%d%s",
                            err,
                            self._cuda_error_str(err),
                        )
                except Exception as exc:
                    _LOGGER.warning("CUDA cudaStreamDestroy 异常: %s", exc)
                self._stream = ctypes.c_void_p()

        self._context = None
        self._engine = None
        self._runtime = None

    def __del__(self) -> None:
        self.close()


class YoloArmorDetector(BaseArmorDetector):
    """支持 TensorRT 10.3 FP16 与 ONNXRuntime 自动回退的装甲板检测器。"""

    def __init__(
        self,
        model_path: str = "models/armor_detector/best_256n_legacy2026.onnx",
        labels_yaml: str = "models/armor_detector/labels_2027.yaml",
        backend: str = "auto",
        conf_threshold: float = 0.45,
        nms_threshold: float = 0.45,
        enable_lightbar_refiner: bool = True,
        min_lightbar_brightness: int = 110,
    ) -> None:
        self.model_path = Path(model_path)
        self.backend = backend.strip().lower()
        self.conf_threshold = float(conf_threshold)
        self.nms_threshold = float(nms_threshold)
        self.enable_lightbar_refiner = bool(enable_lightbar_refiner)
        self.refiner = LightbarRefiner(min_brightness=min_lightbar_brightness)

        self._session = None
        self._trt_runner: Optional[_TensorRT10Runner] = None
        self._input_name = ""
        self._input_hw: Tuple[int, int] = (256, 256)
        self._active_backend = "uninitialized"
        self._preprocess_buffers = threading.local()
        self._labels_cfg = self._load_labels(Path(labels_yaml))
        self._init_session()

    @staticmethod
    def _load_labels(path: Path) -> Dict:
        if path.is_file():
            return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return {}

    @staticmethod
    def _resolve_engine_path(model_path: Path) -> Optional[Path]:
        """优先匹配同目录同名 .engine 或 _fp16.engine（或 model_path 本身即为 .engine）。"""
        if model_path.suffix.lower() == ".engine":
            return model_path if model_path.is_file() else None

        candidates = [
            model_path.with_suffix(".engine"),
            model_path.with_name(f"{model_path.stem}_fp16.engine"),
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        return None

    @staticmethod
    def _resolve_onnx_path(model_path: Path) -> Optional[Path]:
        """在 ONNXRuntime 回退路径下定位对应的 .onnx 文件。"""
        if model_path.suffix.lower() == ".onnx":
            return model_path if model_path.is_file() else None

        if model_path.suffix.lower() == ".engine":
            candidates = [model_path.with_suffix(".onnx")]
            if model_path.stem.endswith("_fp16"):
                candidates.append(model_path.with_name(f"{model_path.stem[:-5]}.onnx"))
            for cand in candidates:
                if cand.is_file():
                    return cand
            return None

        return model_path if model_path.is_file() else None

    def _init_onnx_session(self, onnx_path: Path) -> None:
        import onnxruntime as ort  # type: ignore

        avail = ort.get_available_providers()
        providers = [
            p
            for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
            if p in avail
        ]
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 3
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(onnx_path), sess_options=sess_opts, providers=providers
        )
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self._input_hw = (int(shape[2]), int(shape[3]))
        self._active_backend = providers[0] if providers else "CPUExecutionProvider"

    def _init_session(self) -> None:
        if self.backend == "lightbar_only":
            self._session = None
            self._trt_runner = None
            self._active_backend = "lightbar_only"
            return

        if self.backend in ("tensorrt", "trt"):
            engine_path = self._resolve_engine_path(self.model_path)
            if engine_path is None:
                raise FileNotFoundError(f"未找到 TensorRT 引擎文件: {self.model_path}")
            self._trt_runner = _TensorRT10Runner(engine_path)
            self._input_hw = self._trt_runner.input_hw
            self._active_backend = f"TensorRT({engine_path.name})"
            return

        if self.backend == "auto":
            engine_path = self._resolve_engine_path(self.model_path)
            if engine_path is not None:
                try:
                    self._trt_runner = _TensorRT10Runner(engine_path)
                    self._input_hw = self._trt_runner.input_hw
                    self._active_backend = f"TensorRT({engine_path.name})"
                    return
                except Exception as exc:
                    _LOGGER.warning(
                        "TensorRT 引擎初始化失败 (%s)，自动回退至 ONNXRuntime: %s",
                        engine_path,
                        exc,
                    )
                    self._trt_runner = None

        onnx_path = self._resolve_onnx_path(self.model_path)
        if onnx_path is None:
            raise FileNotFoundError(f"未找到模型权重文件: {self.model_path}")
        self._init_onnx_session(onnx_path)

    def close(self) -> None:
        if self._trt_runner is not None:
            self._trt_runner.close()
            self._trt_runner = None

    def __del__(self) -> None:
        self.close()

    @property
    def active_backend(self) -> str:
        return self._active_backend

    def _preprocess(self, bgr_frame: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """返回的 blob 由当前线程复用，仅在下一次预处理前有效。"""
        h0, w0 = bgr_frame.shape[:2]
        th, tw = self._input_hw
        scale = min(tw / w0, th / h0)
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        left, top = (tw - nw) // 2, (th - nh) // 2

        # 缩放区域改变时重建画布，防止旧图像残留在新的填充区。
        buffers = self._preprocess_buffers
        layout = (th, tw, nh, nw, bgr_frame.dtype)
        if getattr(buffers, "layout", None) != layout:
            buffers.padded = np.full((th, tw, 3), 114, dtype=bgr_frame.dtype)
            buffers.blob = np.empty((1, 3, th, tw), dtype=np.float32)
            buffers.layout = layout

        roi = buffers.padded[top:top + nh, left:left + nw]
        cv2.resize(bgr_frame, (nw, nh), dst=roi, interpolation=cv2.INTER_LINEAR)
        # 通道反转和转置只创建视图，归一化直接写入连续的 NCHW 缓冲区。
        rgb_chw = buffers.padded[:, :, ::-1].transpose(2, 0, 1)
        np.divide(rgb_chw, np.float32(255.0), out=buffers.blob[0], dtype=np.float32)
        return buffers.blob, scale, (float(left), float(top))

    def detect(self, bgr_frame: np.ndarray, enemy_color_id: int) -> List[ArmorDetection]:
        if self._trt_runner is None and self._session is None:
            return []
        blob, scale, (pad_x, pad_y) = self._preprocess(bgr_frame)
        if self._trt_runner is not None:
            pred = self._trt_runner.infer(blob)
        else:
            pred = self._session.run(None, {self._input_name: blob})[0]
        return self._postprocess(pred, bgr_frame, scale, pad_x, pad_y, enemy_color_id)

    def _postprocess(
        self,
        pred: np.ndarray,
        bgr_frame: np.ndarray,
        scale: float,
        pad_x: float,
        pad_y: float,
        enemy_color_id: int,
    ) -> List[ArmorDetection]:
        arr = pred[0] if pred.ndim == 3 else pred
        if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 64:
            arr = arr.T

        num_classes = arr.shape[1] - 4
        if num_classes <= 0:
            return []

        cls_scores = arr[:, 4 : 4 + num_classes]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(arr)), cls_ids]
        keep = confs >= self.conf_threshold
        if not np.any(keep):
            return []

        arr, cls_ids, confs = arr[keep], cls_ids[keep], confs[keep]
        cx, cy, bw, bh = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        x1 = (cx - 0.5 * bw - pad_x) / scale
        y1 = (cy - 0.5 * bh - pad_y) / scale
        x2 = (cx + 0.5 * bw - pad_x) / scale
        y2 = (cy + 0.5 * bh - pad_y) / scale

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(boxes_xywh, confs.tolist(), self.conf_threshold, self.nms_threshold)
        if len(indices) == 0:
            return []

        legacy_cfg = self._labels_cfg.get("legacy_bbox_2026", {})
        blue_ids = set(legacy_cfg.get("blue_class_ids", range(0, 9)))
        red_ids = set(legacy_cfg.get("red_class_ids", range(9, 18)))
        id_map = legacy_cfg.get("id_to_robot_number", {})

        results: List[ArmorDetection] = []
        for idx in np.array(indices).flatten():
            cid = int(cls_ids[idx])
            det_color = 1 if cid in red_ids else (2 if cid in blue_ids else 0)
            if det_color != enemy_color_id:
                continue

            bbox = np.array([x1[idx], y1[idx], x2[idx], y2[idx]], dtype=np.float64)
            robot_id = int(id_map.get(cid, id_map.get(str(cid), 3)))

            if self.enable_lightbar_refiner:
                corners, is_lit = self.refiner.refine_roi_corners(bgr_frame, bbox, enemy_color_id)
                if corners is None or not is_lit:
                    continue
            else:
                corners = np.array(
                    [[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]]],
                    dtype=np.float64,
                )

            results.append(
                ArmorDetection(
                    corners_px=corners,
                    bbox_xyxy=bbox,
                    color_id=det_color,
                    robot_id=robot_id,
                    confidence=float(confs[idx]),
                    is_lit=True,
                )
            )
        return results
