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
from typing import Dict, List, Tuple
import yaml

import cv2
import numpy as np

from rv_autoaim.detectors.base_detector import ArmorDetection, BaseArmorDetector
from rv_autoaim.detectors.lightbar_refiner import LightbarRefiner


class YoloArmorDetector(BaseArmorDetector):
    """基于 ONNXRuntime 的装甲板检测基线（留有升级纯 TensorRT 与 4 关键点模型的清晰入口）。"""

    def __init__(
        self,
        model_path: str = "models/armor_detector/best_256n_legacy2026.onnx",
        labels_yaml: str = "models/armor_detector/labels_2027.yaml",
        backend: str = "onnx",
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
        self._input_name = ""
        self._input_hw: Tuple[int, int] = (256, 256)
        self._active_backend = "uninitialized"
        self._labels_cfg = self._load_labels(Path(labels_yaml))
        self._init_session()

    @staticmethod
    def _load_labels(path: Path) -> Dict:
        if path.is_file():
            return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return {}

    def _init_session(self) -> None:
        if self.backend == "lightbar_only":
            self._session = None
            self._active_backend = "lightbar_only"
            return

        if not self.model_path.is_file():
            raise FileNotFoundError(f"未找到模型权重文件: {self.model_path}")

        import onnxruntime as ort  # type: ignore

        avail = ort.get_available_providers()
        providers = [
            p
            for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
            if p in avail
        ]
        self._session = ort.InferenceSession(str(self.model_path), providers=providers)
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self._input_hw = (int(shape[2]), int(shape[3]))
        self._active_backend = providers[0] if providers else "CPUExecutionProvider"

    @property
    def active_backend(self) -> str:
        return self._active_backend

    def _preprocess(self, bgr_frame: np.ndarray) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        h0, w0 = bgr_frame.shape[:2]
        th, tw = self._input_hw
        scale = min(tw / w0, th / h0)
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        resized = cv2.resize(bgr_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

        dw, dh = (tw - nw) * 0.5, (th - nh) * 0.5
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(blob), scale, (float(left), float(top))

    def detect(self, bgr_frame: np.ndarray, enemy_color_id: int) -> List[ArmorDetection]:
        if self._session is None:
            return []
        blob, scale, (pad_x, pad_y) = self._preprocess(bgr_frame)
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
