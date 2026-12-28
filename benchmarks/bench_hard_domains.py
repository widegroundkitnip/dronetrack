"""Evaluate an ONNX IoT detector across OOD real-world, Night RGB, Fast-FPV Blur, and Rain/Fog/Glare splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dronetrack import DetectorConfig, ONNXDetector
from dronetrack._report import open_report


SPLITS = ("ood_real", "night_rgb", "fpv_blur", "rain_fog_glare")
IOU_THRESHOLD = 0.45


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax - aw * 0.5, bx - bw * 0.5)
    y1 = max(ay - ah * 0.5, by - bh * 0.5)
    x2 = min(ax + aw * 0.5, bx + bw * 0.5)
    y2 = min(ay + ah * 0.5, by + bh * 0.5)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    uni = aw * ah + bw * bh - inter
    return inter / uni if uni > 1e-6 else 0.0


def _pairs(split_dir: Path) -> list[tuple[Path, Path]]:
    if not split_dir.is_dir():
        raise ValueError(f"Missing evaluation split: {split_dir}")
    images, labels = split_dir / "images", split_dir / "labels"
    for folder in (images, labels):
        if not folder.is_dir():
            raise ValueError(f"Missing directory: {folder}")

    pairs = []
    for image in sorted(images.glob("*.png")):
        label = labels / f"{image.stem}.txt"
        if not image.is_file():
            raise ValueError(f"Not an image file: {image}")
        if not label.is_file():
            raise ValueError(f"Missing label: {label}")
        pairs.append((image, label))
    if not pairs:
        raise ValueError(f"No PNG images in {images}")
    unmatched = set(labels.glob("*.txt")) - {label for _, label in pairs}
    if unmatched:
        raise ValueError(f"Label has no matching image: {min(unmatched)}")
    return pairs


def _drone_boxes(label: Path, w: int, h: int) -> list[tuple[float, float, float, float]]:
    boxes = []
    for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, x, y, width, height = map(float, line.split())
        except ValueError as exc:
            raise ValueError(f"{label}:{number}: expected class, center x, center y, width, height") from exc
        if not (cls.is_integer() and cls >= 0 and 0 <= x <= 1 and 0 <= y <= 1
                and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"{label}:{number}: invalid class or normalized box")
        if cls == 0:
            boxes.append((x * w, y * h, width * w, height * h))
    return boxes


def eval_split(det: ONNXDetector, split_dir: Path, conf_thr: float = 0.25, iou_thr: float = IOU_THRESHOLD) -> dict:
    return _score(det, _pairs(split_dir), conf_thr, iou_thr)


def _score(det: ONNXDetector, pairs: list[tuple[Path, Path]], conf_thr: float, iou_thr: float) -> dict:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError("Install opencv-python to read benchmark images") from exc

    decoded = scored = tp = fp = fn = 0
    for ip, lp in pairs:
        try:
            im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        except cv2.error as exc:
            raise ValueError(f"Cannot decode image: {ip}") from exc
        if im is None or im.size == 0:
            raise ValueError(f"Cannot decode image: {ip}")
        decoded += 1
        h, w = im.shape[:2]
        gts = _drone_boxes(lp, w, h)

        dets = [d for d in det.detect(im, topk=20, conf=conf_thr, color_order="bgr") if d.class_id == 0]
        matched_gt: set[int] = set()
        for d in dets:
            best_i = -1
            best_iou = 0.0
            for gi, g in enumerate(gts):
                if gi in matched_gt:
                    continue
                iou = _box_iou((d.cx, d.cy, d.w, d.h), g)
                if iou > best_iou:
                    best_iou = iou
                    best_i = gi
            if best_i >= 0 and best_iou >= iou_thr:
                tp += 1
                matched_gt.add(best_i)
            else:
                fp += 1
        fn += len(gts) - len(matched_gt)
        scored += 1

    if not len(pairs) == decoded == scored:
        raise RuntimeError(f"Incomplete split: {len(pairs)} discovered, {decoded} decoded, {scored} scored")
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    return {
        "images": scored,
        "discovered": len(pairs),
        "decoded": decoded,
        "scored": scored,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark ONNX detector on four required image splits.")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--stress-root", type=Path, required=True, help="Required splits: " + ", ".join(SPLITS))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    try:
        inputs = {name: _pairs(args.stress_root / name) for name in SPLITS}
        sources = [args.onnx]
        sources.extend(path for pairs in inputs.values() for pair in pairs for path in pair)
        with open_report(args.out, sources) as report:
            det = ONNXDetector(
                DetectorConfig(enabled=True, weights=str(args.onnx), imgsz=640, conf=args.conf, classes=None, device="cpu"),
                num_threads=args.threads,
            )
            results = {name: _score(det, pairs, args.conf, IOU_THRESHOLD) for name, pairs in inputs.items()}
            if report is not None:
                json.dump(results, report, indent=2, allow_nan=False)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        ap.exit(1, f"{ap.prog}: {exc}\n")

    for split, r in results.items():
        print(
            f"  {split:16s} ({r['discovered']} discovered, {r['decoded']} decoded, {r['scored']} scored): "
            f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} (TP={r['tp']} FP={r['fp']} FN={r['fn']})",
        )


if __name__ == "__main__":
    main()
