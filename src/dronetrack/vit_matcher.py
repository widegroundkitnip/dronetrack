"""Zero-shot Vision Transformer matcher backed by ViTTrack ONNX (~0.7 MB).

Supports ONNX Runtime as the primary inference engine (~1.8 ms/frame on CPU)
with automatic fallback to OpenCV DNN when onnxruntime is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .config import MatcherConfig

__all__ = ["ViTMatch", "ViTTrackMatcher"]

_MEAN_RGB = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_STD_RGB = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
_TEMPLATE_SZ = 128
_SEARCH_SZ = 256
_MAP_SZ = 16


@dataclass(frozen=True)
class ViTMatch:
    """Decoded prediction from one ViTTrack forward pass."""

    cx: float
    cy: float
    w: float
    h: float
    score: float
    raw_score: float


def _as_rgb_uint8(frame: np.ndarray, color_order: str = "bgr") -> np.ndarray:
    """Convert HxW or HxWx3/4 frame into contiguous HxWx3 RGB uint8."""
    a = np.asarray(frame)
    if a.ndim == 2:
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        return np.repeat(a[:, :, None], 3, axis=2)
    if a.ndim == 3:
        if a.shape[2] == 1:
            g = a[:, :, 0]
            if g.dtype != np.uint8:
                g = np.clip(g, 0, 255).astype(np.uint8)
            return np.repeat(g[:, :, None], 3, axis=2)
        if a.shape[2] in (3, 4):
            rgb = a[:, :, :3]
            if color_order.lower() == "bgr":
                rgb = rgb[:, :, ::-1]
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            return np.ascontiguousarray(rgb)
    raise ValueError(f"unsupported frame shape for ViTTrack: {a.shape}")


def _resize_rgb(crop: np.ndarray, out_size: int) -> np.ndarray:
    """Bilinear resize of HxWx3 uint8 array to (out_size, out_size, 3) float32."""
    try:
        import cv2

        return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR).astype(
            np.float32
        )
    except Exception:
        pass

    src_h, src_w = crop.shape[:2]
    if src_h == out_size and src_w == out_size:
        return crop.astype(np.float32)
    ys = np.clip((np.arange(out_size, dtype=np.float64) + 0.5) * (src_h / out_size) - 0.5, 0.0, src_h - 1.0)
    xs = np.clip((np.arange(out_size, dtype=np.float64) + 0.5) * (src_w / out_size) - 0.5, 0.0, src_w - 1.0)
    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0).astype(np.float32)[:, None, None]
    wx = (xs - x0).astype(np.float32)[None, :, None]
    src = crop.astype(np.float32)
    top = src[y0[:, None], x0[None, :]] * (1.0 - wx) + src[y0[:, None], x1[None, :]] * wx
    bot = src[y1[:, None], x0[None, :]] * (1.0 - wx) + src[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _crop_blob(
    rgb: np.ndarray,
    cx: float,
    cy: float,
    crop_sz: int,
    out_size: int,
) -> tuple[np.ndarray, float, float, int]:
    """Extract a square context crop with edge padding, resize, and ImageNet-normalize.

    Returns (blob [1,3,out_size,out_size], x0, y0, crop_sz).
    """
    fh, fw = rgb.shape[:2]
    crop_sz = max(4, int(crop_sz))
    x0 = int(round(cx - crop_sz / 2.0))
    y0 = int(round(cy - crop_sz / 2.0))
    x1 = x0 + crop_sz
    y1 = y0 + crop_sz

    if x0 >= 0 and y0 >= 0 and x1 <= fw and y1 <= fh:
        patch = rgb[y0:y1, x0:x1]
    else:
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(fw, x1), min(fh, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            ys = np.clip(np.arange(y0, y1), 0, fh - 1)
            xs = np.clip(np.arange(x0, x1), 0, fw - 1)
            patch = rgb[ys[:, None], xs[None, :]]
        else:
            sub = rgb[cy0:cy1, cx0:cx1]
            patch = np.pad(
                sub,
                ((cy0 - y0, y1 - cy1), (cx0 - x0, x1 - cx1), (0, 0)),
                mode="edge",
            )

    resized = _resize_rgb(patch, out_size)
    chw = resized.transpose(2, 0, 1) * (1.0 / 255.0)
    norm = (chw - _MEAN_RGB) / _STD_RGB
    return np.ascontiguousarray(norm[None], dtype=np.float32), float(x0), float(y0), crop_sz


def _default_model_path() -> Path:
    return Path(__file__).resolve().parents[2] / "models" / "object_tracking_vittrack_2023sep.onnx"


class _ONNXRunner:
    """Thin backend wrapper supporting onnxruntime and OpenCV DNN."""

    def __init__(self, model_path: Path, device: str = "cpu"):
        self._ort = None
        self._cv_net = None
        try:
            import onnxruntime as ort

            ort.set_default_logger_severity(3)
            avail = set(ort.get_available_providers())
            if device == "cuda" and "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            elif device == "auto" and "CUDAExecutionProvider" in avail:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                providers = ["CPUExecutionProvider"]
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 2
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
            return
        except ImportError:
            pass

        try:
            import cv2

            self._cv_net = cv2.dnn.readNetFromONNX(str(model_path))
            return
        except ImportError as exc:
            raise ImportError(
                "ViTTrackMatcher requires 'onnxruntime' (recommended) or 'opencv-python'."
            ) from exc

    def run(
        self, template_blob: np.ndarray, search_blob: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._ort is not None:
            o1, o2, o3 = self._ort.run(
                ["output1", "output2", "output3"],
                {"template": template_blob, "search": search_blob},
            )
            return o1, o2, o3
        assert self._cv_net is not None
        self._cv_net.setInput(template_blob, "template")
        self._cv_net.setInput(search_blob, "search")
        o1, o2, o3 = self._cv_net.forward(["output1", "output2", "output3"])
        return o1, o2, o3


_RUNNER_CACHE: dict[tuple[str, str], _ONNXRunner] = {}


def _get_runner(model_path: Path, device: str) -> _ONNXRunner:
    key = (str(model_path.resolve()), device)
    runner = _RUNNER_CACHE.get(key)
    if runner is None:
        runner = _ONNXRunner(model_path, device=device)
        _RUNNER_CACHE[key] = runner
    return runner


class ViTTrackMatcher:
    """Zero-shot ViTTrack matcher with immutable frame-0 anchor template."""

    def __init__(self, cfg: MatcherConfig | None = None, color_order: str = "bgr"):
        self.cfg = cfg or MatcherConfig(kind="vit")
        self.color_order = color_order
        path = Path(self.cfg.model_path) if self.cfg.model_path else _default_model_path()
        if not path.exists():
            raise FileNotFoundError(
                f"ViTTrack ONNX model not found at {path}. "
                "Download object_tracking_vittrack_2023sep.onnx from OpenCV Zoo."
            )
        self._runner = _get_runner(path, self.cfg.device)
        self._template_blob: np.ndarray | None = None
        self._tpl_crop_sz: int = 64
        self._size_cal_w: float = 1.0
        self._size_cal_h: float = 1.0
        h1d = np.hanning(_MAP_SZ + 2)[1:-1].astype(np.float32)
        self._hann2d = (h1d[:, None] * h1d[None, :]).astype(np.float32)

    def init(self, frame: np.ndarray, box: tuple[float, float, float, float]) -> None:
        """Crop and cache the immutable frame-0 anchor template and calibrate box scale."""
        rgb = _as_rgb_uint8(frame, self.color_order)
        x, y, w, h = (float(v) for v in box)
        cx = x + w / 2.0
        cy = y + h / 2.0
        min_tpl = max(
            16,
            int(round(self.cfg.min_search_crop * (self.cfg.template_factor / max(self.cfg.search_factor, 1e-3)))),
        )
        crop_sz = max(min_tpl, int(math.ceil(math.sqrt(max(1.0, w * h)) * self.cfg.template_factor)))
        self._tpl_crop_sz = crop_sz
        blob, _, _, _ = _crop_blob(rgb, cx, cy, crop_sz, _TEMPLATE_SZ)
        self._template_blob = blob

        # Self-calibrate aspect/tightness ratio on frame 0 to prevent iterative box shrink
        # on loose annotation boxes while preserving genuine target scale changes.
        self._size_cal_w = 1.0
        self._size_cal_h = 1.0
        m0 = self.track(frame, cx, cy, w, h, use_hanning=True)
        if m0.raw_score >= 0.30 and m0.w >= 2.0 and m0.h >= 2.0:
            self._size_cal_w = float(np.clip(w / m0.w, 0.5, 2.0))
            self._size_cal_h = float(np.clip(h / m0.h, 0.5, 2.0))

    def _decode(
        self,
        conf_out: np.ndarray,
        size_out: np.ndarray,
        offset_out: np.ndarray,
        x0: float,
        y0: float,
        crop_sz: int,
        use_hanning: bool,
    ) -> ViTMatch:
        conf_map = conf_out.reshape(_MAP_SZ, _MAP_SZ)
        size_map = size_out.reshape(2, _MAP_SZ, _MAP_SZ)
        offset_map = offset_out.reshape(2, _MAP_SZ, _MAP_SZ)

        scored = conf_map * self._hann2d if use_hanning else conf_map
        iy, ix = np.unravel_index(int(np.argmax(scored)), scored.shape)
        win_score = float(scored[iy, ix])
        raw_score = float(conf_map[iy, ix])

        ox = float(offset_map[0, iy, ix])
        oy = float(offset_map[1, iy, ix])
        norm_cx = (ix + ox) / float(_MAP_SZ)
        norm_cy = (iy + oy) / float(_MAP_SZ)
        norm_w = max(0.0, float(size_map[0, iy, ix]))
        norm_h = max(0.0, float(size_map[1, iy, ix]))

        cx = x0 + norm_cx * crop_sz
        cy = y0 + norm_cy * crop_sz
        bw = max(2.0, norm_w * crop_sz * self._size_cal_w)
        bh = max(2.0, norm_h * crop_sz * self._size_cal_h)
        return ViTMatch(cx=cx, cy=cy, w=bw, h=bh, score=win_score, raw_score=raw_score)

    def track(
        self,
        frame: np.ndarray,
        pred_cx: float,
        pred_cy: float,
        w: float,
        h: float,
        use_hanning: bool | None = None,
        crop_override: int | None = None,
    ) -> ViTMatch:
        """Locate and regress the target box inside a search crop around (pred_cx, pred_cy)."""
        if self._template_blob is None:
            raise RuntimeError("init() must be called before track()")
        rgb = _as_rgb_uint8(frame, self.color_order)
        if crop_override is not None:
            crop_sz = int(crop_override)
        else:
            crop_sz = max(
                int(round(self.cfg.min_search_crop)),
                int(math.ceil(math.sqrt(max(1.0, w * h)) * self.cfg.search_factor)),
            )
        search_blob, x0, y0, crop_sz = _crop_blob(rgb, pred_cx, pred_cy, crop_sz, _SEARCH_SZ)
        o1, o2, o3 = self._runner.run(self._template_blob, search_blob)
        hann = self.cfg.use_hanning if use_hanning is None else use_hanning
        return self._decode(o1, o2, o3, x0, y0, crop_sz, use_hanning=hann)

    def score_proposals(
        self,
        frame: np.ndarray,
        centers: list[tuple[float, float]],
        w: float,
        h: float,
        crop_override: int | None = None,
    ) -> list[ViTMatch]:
        """Evaluate multiple candidate regions without Hanning bias, strongest raw score first."""
        if self._template_blob is None or not centers:
            return []
        rgb = _as_rgb_uint8(frame, self.color_order)
        crop_sz = (
            int(crop_override)
            if crop_override is not None
            else max(
                int(round(self.cfg.min_search_crop)),
                int(math.ceil(math.sqrt(max(1.0, w * h)) * self.cfg.search_factor)),
            )
        )
        matches: list[ViTMatch] = []
        for cx, cy in centers:
            search_blob, x0, y0, sz = _crop_blob(rgb, cx, cy, crop_sz, _SEARCH_SZ)
            o1, o2, o3 = self._runner.run(self._template_blob, search_blob)
            matches.append(self._decode(o1, o2, o3, x0, y0, sz, use_hanning=False))
        matches.sort(key=lambda m: -m.raw_score)
        return matches
