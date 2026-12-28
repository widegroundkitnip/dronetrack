"""Load local detector backends without fetching weights or switching runtimes."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import DetectorConfig
from .health import normalize_radiometric
from .onnx_detector import ONNXDetector

__all__ = ["Detector", "load_detector"]


class Detector(ONNXDetector):
    """ONNX detector retaining the original BGR conversion helper."""

    @staticmethod
    def _prep_image(img: np.ndarray, color_order: str = "bgr") -> np.ndarray:
        arr = np.asarray(img)
        if arr.dtype == np.uint16:
            _, u8, _ = normalize_radiometric(arr, color_order)
            return np.repeat(u8[:, :, None], 3, axis=2)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            arr = arr[:, :, :3]
            if color_order.lower() == "rgb":
                arr = np.ascontiguousarray(arr[:, :, ::-1])
        return arr


_DETECTOR_CACHE: dict[tuple, Detector] = {}


def load_detector(cfg: DetectorConfig, irst_cfg=None):
    """Cache model sessions, but never share the state of a contrast detector."""
    if not cfg.enabled or not cfg.weights:
        return None
    if str(cfg.weights).strip().lower() == "irst":
        from .irst import IRSTDetector

        return IRSTDetector(irst_cfg)
    wpath = Path(cfg.weights)
    if wpath.suffix.lower() != ".onnx":
        raise ValueError("Detector weights must be a .onnx file or 'irst'")
    key = (
        str(wpath.resolve()),
        cfg.imgsz,
        cfg.conf,
        cfg.classes,
        cfg.device,
        cfg.tiles,
        cfg.tile_overlap,
    )
    det = _DETECTOR_CACHE.get(key)
    if det is None:
        try:
            det = Detector(cfg)
        except ImportError as exc:
            raise ImportError("Install onnxruntime to use an ONNX detector") from exc
        _DETECTOR_CACHE[key] = det
    return det
