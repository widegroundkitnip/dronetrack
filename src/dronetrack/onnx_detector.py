"""ONNX Runtime detector for channel-first YOLO outputs.

Runs exported YOLOv8/YOLOv8-P2 ``.onnx`` models using only ``numpy`` and
``onnxruntime`` (with optional OpenCV for faster resizing), emitting full
per-class probability vectors ``class_probs`` for calibrated Wald SPRT and
split conformal prediction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import DetectorConfig
from .health import normalize_radiometric
from .types import Detection

__all__ = ["ONNXDetector", "letterbox_image", "decode_yolo_output"]


def _resize_hwc(img: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    try:
        import cv2

        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    except Exception:
        pass
    h, w = img.shape[:2]
    if h == new_h and w == new_w:
        return img
    ys = np.clip((np.arange(new_h, dtype=np.float64) + 0.5) * (h / new_h) - 0.5, 0.0, h - 1.0)
    xs = np.clip((np.arange(new_w, dtype=np.float64) + 0.5) * (w / new_w) - 0.5, 0.0, w - 1.0)
    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0).astype(np.float32)[:, None, None]
    wx = (xs - x0).astype(np.float32)[None, :, None]
    src = img.astype(np.float32)
    top = src[y0[:, None], x0[None, :]] * (1.0 - wx) + src[y0[:, None], x1[None, :]] * wx
    bot = src[y1[:, None], x0[None, :]] * (1.0 - wx) + src[y1[:, None], x1[None, :]] * wx
    return np.clip(np.rint(top * (1.0 - wy) + bot * wy), 0.0, 255.0).astype(np.uint8)


def letterbox_image(
    img_rgb: np.ndarray, target_size: int = 640, pad_value: int = 114
) -> tuple[np.ndarray, float, float, float]:
    """Aspect-preserving resize + symmetric padding to ``(target_size, target_size, 3)``.

    Returns ``(padded_rgb, scale, pad_x, pad_y)``.
    """
    h, w = img_rgb.shape[:2]
    scale = min(float(target_size) / max(1, h), float(target_size) / max(1, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = _resize_hwc(img_rgb, new_w, new_h)
    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_x = pad_w * 0.5
    pad_y = pad_h * 0.5
    left = int(round(pad_x - 0.1))
    right = pad_w - left
    top = int(round(pad_y - 0.1))
    bottom = pad_h - top
    canvas = np.full((target_size, target_size, 3), pad_value, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas, scale, float(left), float(top)


def _nms_class_aware(
    boxes: list[Detection], iou_thr: float = 0.5, class_aware: bool = True
) -> list[Detection]:
    if not boxes:
        return []
    arr = np.array(
        [
            [
                b.cx - b.w * 0.5,
                b.cy - b.h * 0.5,
                b.cx + b.w * 0.5,
                b.cy + b.h * 0.5,
                b.confidence,
                b.class_id,
            ]
            for b in boxes
        ],
        dtype=np.float32,
    )
    order = np.argsort(-arr[:, 4])
    keep: list[Detection] = []
    while order.size:
        i = int(order[0])
        keep.append(boxes[i])
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(arr[i, 0], arr[rest, 0])
        yy1 = np.maximum(arr[i, 1], arr[rest, 1])
        xx2 = np.minimum(arr[i, 2], arr[rest, 2])
        yy2 = np.minimum(arr[i, 3], arr[rest, 3])
        inter = np.clip(xx2 - xx1, 0.0, None) * np.clip(yy2 - yy1, 0.0, None)
        area_i = (arr[i, 2] - arr[i, 0]) * (arr[i, 3] - arr[i, 1])
        area_r = (arr[rest, 2] - arr[rest, 0]) * (arr[rest, 3] - arr[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-6)
        if class_aware:
            same = arr[rest, 5] == arr[i, 5]
            order = rest[(~same) | (iou <= iou_thr)]
        else:
            order = rest[iou <= iou_thr]
    return keep


def decode_yolo_output(
    raw_out: np.ndarray,
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_w: int,
    orig_h: int,
    conf_thr: float = 0.15,
    classes: tuple[int, ...] | None = None,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    iou_thr: float = 0.5,
    topk: int = 100,
) -> list[Detection]:
    """Decode YOLOv8/P2 ONNX output ``[1, 4+C, N]`` into typed ``Detection`` list.

    Preserves the full multi-class score vector in ``Detection.class_probs`` so
    downstream Wald SPRT and split conformal prediction can use competing-class
    posteriors directly.
    """
    arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    # Transpose [4+C, N] into one row per candidate.
    arr = arr.T
    if arr.shape[1] < 5:
        return []

    boxes_xywh = arr[:, :4]
    cls_scores = arr[:, 4:]
    n_cls = cls_scores.shape[1]

    best_cls = np.argmax(cls_scores, axis=1)
    best_conf = cls_scores[np.arange(cls_scores.shape[0]), best_cls]
    mask = best_conf >= float(conf_thr)
    if classes is not None:
        cls_mask = np.isin(best_cls, list(classes))
        mask = mask & cls_mask
    if not np.any(mask):
        return []

    sel_boxes = boxes_xywh[mask]
    sel_scores = cls_scores[mask]
    sel_cls = best_cls[mask]
    sel_conf = best_conf[mask]

    # Pre-limit to top 300 candidates before NMS for guaranteed O(1) latency on IoT CPUs.
    if sel_conf.size > 300:
        idx = np.argpartition(-sel_conf, 300)[:300]
        sel_boxes = sel_boxes[idx]
        sel_scores = sel_scores[idx]
        sel_cls = sel_cls[idx]
        sel_conf = sel_conf[idx]

    inv_s = 1.0 / max(scale, 1e-6)
    dets: list[Detection] = []
    for k in range(sel_conf.size):
        cx = float((sel_boxes[k, 0] - pad_x) * inv_s) + offset_x
        cy = float((sel_boxes[k, 1] - pad_y) * inv_s) + offset_y
        bw = float(sel_boxes[k, 2] * inv_s)
        bh = float(sel_boxes[k, 3] * inv_s)
        cx = float(np.clip(cx, 0.0, float(orig_w - 1) + offset_x))
        cy = float(np.clip(cy, 0.0, float(orig_h - 1) + offset_y))
        if bw < 2.0 or bh < 2.0:
            continue
        if n_cls >= 2:
            s_vec = np.clip(sel_scores[k].astype(np.float64), 1e-6, 1.0)
            s_sum = float(s_vec.sum())
            probs = tuple(float(v / s_sum) for v in s_vec) if s_sum > 1e-6 else None
        else:
            p0 = float(np.clip(sel_conf[k], 1e-4, 1.0 - 1e-4))
            probs = (p0, 1.0 - p0)
        dets.append(
            Detection(
                cx=cx,
                cy=cy,
                w=bw,
                h=bh,
                confidence=float(sel_conf[k]),
                class_id=int(sel_cls[k]),
                class_probs=probs,
            )
        )
    return _nms_class_aware(dets, iou_thr=iou_thr, class_aware=True)[:topk]


class ONNXDetector:
    """Run a local detector using ONNX Runtime."""

    def __init__(self, cfg: DetectorConfig, num_threads: int = 4):
        import onnxruntime as ort

        if not cfg.weights:
            raise ValueError("DetectorConfig.weights must be set")
        path = Path(cfg.weights)
        if not path.exists():
            raise FileNotFoundError(f"ONNX detector not found: {path}")

        self.cfg = cfg
        self.classes = tuple(cfg.classes) if cfg.classes is not None else None
        self.calls = 0

        ort.set_default_logger_severity(3)
        avail = set(ort.get_available_providers())
        if cfg.device in ("cuda", "0", "cuda:0") and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(num_threads))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        inp = self._sess.get_inputs()[0]
        self._in_name = inp.name
        self._out_name = self._sess.get_outputs()[0].name
        # Respect static ONNX input resolution when baked into the graph.
        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self.imgsz = int(shape[2])
        else:
            self.imgsz = int(cfg.imgsz)

    @staticmethod
    def _to_rgb_u8(img: np.ndarray, color_order: str = "bgr") -> np.ndarray:
        arr = np.asarray(img)
        if arr.dtype == np.uint16:
            _, u8, _ = normalize_radiometric(arr, color_order)
            return np.repeat(u8[:, :, None], 3, axis=2)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return np.repeat(arr[:, :, None], 3, axis=2)
        if arr.shape[2] >= 3:
            rgb = arr[:, :, :3]
            if color_order.lower() == "bgr":
                rgb = rgb[:, :, ::-1]
            return np.ascontiguousarray(rgb)
        raise ValueError(f"unsupported frame shape: {arr.shape}")

    def _run_crop(
        self,
        crop_rgb: np.ndarray,
        conf_thr: float,
        ox: float = 0.0,
        oy: float = 0.0,
        topk: int = 100,
    ) -> list[Detection]:
        h, w = crop_rgb.shape[:2]
        padded, scale, px, py = letterbox_image(crop_rgb, self.imgsz)
        blob = np.ascontiguousarray(
            padded.transpose(2, 0, 1)[None].astype(np.float32) * (1.0 / 255.0)
        )
        out = self._sess.run([self._out_name], {self._in_name: blob})[0]
        self.calls += 1
        return decode_yolo_output(
            out,
            scale=scale,
            pad_x=px,
            pad_y=py,
            orig_w=w,
            orig_h=h,
            conf_thr=conf_thr,
            classes=self.classes,
            offset_x=ox,
            offset_y=oy,
            topk=topk,
        )

    def detect(
        self,
        img: np.ndarray,
        topk: int | None = None,
        conf: float | None = None,
        color_order: str = "bgr",
    ) -> list[Detection]:
        limit = int(topk if topk is not None else self.cfg.topk)
        thr = float(conf if conf is not None else self.cfg.conf)
        rgb = self._to_rgb_u8(img, color_order=color_order)
        h, w = rgb.shape[:2]

        if self.cfg.tiles <= 1 or max(h, w) <= int(self.imgsz * 1.25):
            return self._run_crop(rgb, thr, 0.0, 0.0, topk=limit)

        all_boxes = self._run_crop(rgb, thr, 0.0, 0.0, topk=limit)
        n = self.cfg.tiles
        tw = int(round(w / n * (1.0 + self.cfg.tile_overlap)))
        th = int(round(h / n * (1.0 + self.cfg.tile_overlap)))
        xs = [int(round(i * (w - tw) / max(1, n - 1))) for i in range(n)]
        ys = [int(round(i * (h - th) / max(1, n - 1))) for i in range(n)]
        for y0 in ys:
            for x0 in xs:
                crop = rgb[y0 : y0 + th, x0 : x0 + tw]
                if crop.size:
                    all_boxes.extend(self._run_crop(crop, thr, float(x0), float(y0), topk=limit))
        return _nms_class_aware(all_boxes, iou_thr=0.5, class_aware=True)[:limit]

    def detect_foveated(
        self,
        img: np.ndarray,
        roi_centers: list[tuple[float, float]] | None = None,
        roi_size: int = 512,
        horizon_tile: tuple[int, int, int, int] | None = None,
        topk: int | None = None,
        conf: float | None = None,
        color_order: str = "bgr",
        max_rois: int = 4,
    ) -> list[Detection]:
        limit = int(topk if topk is not None else self.cfg.topk)
        thr = float(conf if conf is not None else self.cfg.conf)
        rgb = self._to_rgb_u8(img, color_order=color_order)
        fh, fw = rgb.shape[:2]
        if max(fh, fw) <= int(self.imgsz * 1.15):
            return self._run_crop(rgb, thr, 0.0, 0.0, topk=limit)

        all_boxes = self._run_crop(rgb, thr, 0.0, 0.0, topk=limit)
        if roi_centers:
            sz = max(128, min(int(roi_size), min(fh, fw)))
            for cx, cy in roi_centers[:max_rois]:
                x0 = max(0, min(fw - sz, int(round(cx - sz * 0.5))))
                y0 = max(0, min(fh - sz, int(round(cy - sz * 0.5))))
                crop = rgb[y0 : y0 + sz, x0 : x0 + sz]
                if crop.size:
                    all_boxes.extend(self._run_crop(crop, thr, float(x0), float(y0), topk=limit))
        if horizon_tile is not None:
            hx0, hy0, htw, hth = horizon_tile
            hx1 = min(fw, hx0 + htw)
            hy1 = min(fh, hy0 + hth)
            if hx1 > hx0 + 32 and hy1 > hy0 + 32:
                all_boxes.extend(
                    self._run_crop(rgb[hy0:hy1, hx0:hx1], thr, float(hx0), float(hy0), topk=limit)
                )
        return _nms_class_aware(all_boxes, iou_thr=0.5, class_aware=True)[:limit]
