"""Candidate generation: template NCC, cropped motion, cropped contrast, and motion saliency."""

from __future__ import annotations

import math

import numpy as np

from .image import box_sum, padded_region, resize, shift_image
from .ncc import (
    PreparedTemplate,
    _surface_from_region,
    correlation_surface,
    correlation_surface_window,
    next_fast_len,
    parabola,
    peaks,
)
from .psr import psr as peak_ratio
from .types import Candidate

__all__ = [
    "template_candidates",
    "motion_candidate",
    "contrast_candidates",
    "motion_saliency_proposals",
]


def _window_bounds(
    cx: float, cy: float, radius: int, w: int, h: int, fh: int, fw: int
) -> tuple[int, int, int, int]:
    x0 = max(0, int(math.floor(cx - w / 2.0 - radius)))
    y0 = max(0, int(math.floor(cy - h / 2.0 - radius)))
    x1 = min(fw, int(math.ceil(cx - w / 2.0 + radius)) + w)
    y1 = min(fh, int(math.ceil(cy - h / 2.0 + radius)) + h)
    return x0, y0, x1, y1


def _candidates_from_surface(
    surface: np.ndarray,
    x0: float,
    y0: float,
    tw: float,
    th: float,
    pred_cx: float,
    pred_cy: float,
    coord_scale: float = 1.0,
) -> list[Candidate]:
    iy_top, ix_top = np.unravel_index(int(np.argmax(surface)), surface.shape)
    ratio = peak_ratio(surface, peak_idx=(int(iy_top), int(ix_top)))
    surf_mean = float(surface.mean())
    found = peaks(surface, count=4, min_sep=max(3, int(tw) // 2), copy=True)
    out: list[Candidate] = []
    sh, sw = surface.shape
    for val, iy, ix in found:
        dx = parabola(float(surface[iy, ix - 1]), val, float(surface[iy, ix + 1])) if 0 < ix < sw - 1 else 0.0
        dy = parabola(float(surface[iy - 1, ix]), val, float(surface[iy + 1, ix])) if 0 < iy < sh - 1 else 0.0
        cx = x0 + (ix + tw / 2.0 + dx) * coord_scale
        cy = y0 + (iy + th / 2.0 + dy) * coord_scale
        out.append(
            Candidate(
                kind="template",
                cx=float(cx),
                cy=float(cy),
                score=float(val),
                sharpness=float(val - surf_mean),
                psr=float(ratio),
            )
        )
    if len(found) > 1:
        best, second = found[0][0], found[1][0]
        if best > 1e-6 and second > 0.92 * best:
            nearest = min(
                range(len(out)),
                key=lambda i: math.hypot(out[i].cx - pred_cx, out[i].cy - pred_cy),
            )
            chosen = out[nearest]
            return [
                Candidate(
                    chosen.kind,
                    chosen.cx,
                    chosen.cy,
                    chosen.score,
                    chosen.sharpness,
                    True,
                    0,
                    0,
                    chosen.psr,
                )
            ]
    return out[:1]


def template_candidates(
    img: np.ndarray,
    template: np.ndarray | PreparedTemplate,
    cx: float,
    cy: float,
    radius: int,
    scales: tuple[float, ...] | None = None,
    window_side: int = 0,
    anchor_template: PreparedTemplate | None = None,
    anchor_blend: float = 0.0,
    downsample: float = 1.0,
) -> list[Candidate]:
    """Locate template peaks using fast float64 FFT NCC.

    Supports spatial weighting (via PreparedTemplate), optional anchor surface
    blending, and downsampled matching for oversized targets.
    """
    prep = (
        template
        if isinstance(template, PreparedTemplate)
        else PreparedTemplate.from_patch(template)
    )
    th0, tw0 = prep.shape

    if downsample < 0.999:
        # Downsample search ROI so large targets fit the canonical template cleanly.
        inv = 1.0 / downsample
        raw_side = int(round((window_side if window_side else max(tw0, th0) + 2 * radius) * inv))
        raw_side = max(raw_side, int(round(max(tw0, th0) * inv)) + 4)
        rx0 = int(round(cx - raw_side / 2.0))
        ry0 = int(round(cy - raw_side / 2.0))
        roi_full, _, _ = padded_region(img, rx0, ry0, raw_side, raw_side)
        small_side = max(max(tw0, th0) + 2, int(round(raw_side * downsample)))
        roi_small = resize(roi_full, small_side, small_side)
        eff_scale = raw_side / float(small_side)
        surface = _surface_from_region(roi_small, prep)
        if surface is None:
            return []
        if anchor_template is not None and anchor_blend > 0.0 and anchor_template.shape == prep.shape:
            anc_surf = _surface_from_region(roi_small, anchor_template)
            if anc_surf is not None and anc_surf.shape == surface.shape:
                surface = (1.0 - anchor_blend) * surface + anchor_blend * anc_surf
        return _candidates_from_surface(
            surface, float(rx0), float(ry0), float(tw0), float(th0), cx, cy, coord_scale=eff_scale
        )

    if not scales:
        try:
            if window_side:
                side = max(int(window_side), max(tw0, th0))
                x0 = int(round(cx - side / 2.0))
                y0 = int(round(cy - side / 2.0))
                roi, _, _ = padded_region(img, x0, y0, side, side)
            else:
                fh, fw = img.shape
                x0 = max(0, int(math.floor(cx - tw0 / 2.0 - radius)))
                y0 = max(0, int(math.floor(cy - th0 / 2.0 - radius)))
                x1 = min(fw, int(math.ceil(cx - tw0 / 2.0 + radius)) + tw0)
                y1 = min(fh, int(math.ceil(cy - th0 / 2.0 + radius)) + th0)
                if x1 - x0 < tw0 or y1 - y0 < th0:
                    return []
                roi = img[y0:y1, x0:x1]
        except ValueError:
            return []

        pad_shape = (
            next_fast_len(roi.shape[0] + th0 - 1),
            next_fast_len(roi.shape[1] + tw0 - 1),
        )
        r64 = roi.astype(np.float64, copy=False)
        r_centered = r64 - float(r64.mean())
        roi_fft = np.fft.rfft2(r_centered, s=pad_shape)
        roi2_fft = (
            np.fft.rfft2(r_centered * r_centered, s=pad_shape)
            if prep.weight is not None
            else None
        )
        surface = _surface_from_region(
            roi, prep, roi_fft=roi_fft, roi2_fft=roi2_fft, pad_shape=pad_shape
        )
        if surface is None:
            return []
        if anchor_template is not None and anchor_blend > 0.0 and anchor_template.shape == prep.shape:
            anc_surf = _surface_from_region(
                roi, anchor_template, roi_fft=roi_fft, roi2_fft=roi2_fft, pad_shape=pad_shape
            )
            if anc_surf is not None and anc_surf.shape == surface.shape:
                surface = (1.0 - anchor_blend) * surface + anchor_blend * anc_surf
        return _candidates_from_surface(surface, float(x0), float(y0), float(tw0), float(th0), cx, cy)

    # Multi-scale path with deduplicated integer sizes and shared ROI FFT.
    seen_dims: set[tuple[int, int]] = set()
    scale_items: list[tuple[float, int, int, PreparedTemplate]] = []
    max_tw, max_th = tw0, th0
    for sc in scales:
        w = max(4, int(round(tw0 * sc)))
        h = max(4, int(round(th0 * sc)))
        if (w, h) in seen_dims:
            continue
        seen_dims.add((w, h))
        if (w, h) == (tw0, th0):
            p_sc = prep
        else:
            t_sc = resize(prep.template.astype(np.float32), w, h)
            w_sc = resize(prep.weight.astype(np.float32), w, h) if prep.weight is not None else None
            p_sc = PreparedTemplate.from_patch(t_sc, w_sc)
        scale_items.append((sc, w, h, p_sc))
        max_tw = max(max_tw, w)
        max_th = max(max_th, h)

    if window_side:
        side = max(int(window_side), max(max_tw, max_th))
        x0 = int(round(cx - side / 2.0))
        y0 = int(round(cy - side / 2.0))
        roi, _, _ = padded_region(img, x0, y0, side, side)
    else:
        fh, fw = img.shape
        x0, y0, x1, y1 = _window_bounds(cx, cy, radius, max_tw, max_th, fh, fw)
        if x1 - x0 < max_tw or y1 - y0 < max_th:
            return []
        roi = img[y0:y1, x0:x1]

    pad_shape = (
        next_fast_len(roi.shape[0] + max_th - 1),
        next_fast_len(roi.shape[1] + max_tw - 1),
    )
    r64 = roi.astype(np.float64, copy=False)
    r_centered = r64 - float(r64.mean())
    roi_fft = np.fft.rfft2(r_centered, s=pad_shape)
    roi2_fft = (
        np.fft.rfft2(r_centered * r_centered, s=pad_shape)
        if prep.weight is not None
        else None
    )

    scored = []
    for sc, w, h, p_sc in scale_items:
        if roi.shape[0] < h or roi.shape[1] < w:
            continue
        surface = _surface_from_region(
            roi, p_sc, roi_fft=roi_fft, roi2_fft=roi2_fft, pad_shape=pad_shape
        )
        if surface is None:
            continue
        cands = _candidates_from_surface(surface, float(x0), float(y0), float(w), float(h), cx, cy)
        if cands:
            scored.append((sc, w, h, cands))

    if not scored:
        return []
    best_i = max(range(len(scored)), key=lambda i: scored[i][3][0].score)
    _, w, h, cands = scored[best_i]
    return [
        Candidate(c.kind, c.cx, c.cy, c.score, c.sharpness, c.ambiguous, w, h, c.psr)
        for c in cands
    ]


def _weighted_centroid_1d(patch: np.ndarray, origin_x: int, origin_y: int) -> tuple[float, float] | None:
    total = float(patch.sum())
    if total <= 1e-6:
        return None
    col_sums = patch.sum(axis=0, dtype=np.float64)
    row_sums = patch.sum(axis=1, dtype=np.float64)
    px = origin_x + float((col_sums @ np.arange(patch.shape[1], dtype=np.float64)) / total) + 0.5
    py = origin_y + float((row_sums @ np.arange(patch.shape[0], dtype=np.float64)) / total) + 0.5
    return px, py


def motion_candidate(
    img: np.ndarray,
    prev: np.ndarray | None,
    cx: float,
    cy: float,
    radius: int,
    w: int,
    h: int,
    cam_shift: tuple[float, float] = (0.0, 0.0),
) -> Candidate | None:
    """Cropped, camera-motion-compensated temporal difference finder."""
    if prev is None or prev.shape != img.shape:
        return None
    fh, fw = img.shape
    x0, y0, x1, y1 = _window_bounds(cx, cy, radius, w, h, fh, fw)
    if x1 - x0 < w or y1 - y0 < h:
        return None

    # Crop ROI before differencing and integral summation.
    sub_curr = img[y0:y1, x0:x1]
    cdx, cdy = int(round(cam_shift[0])), int(round(cam_shift[1]))
    if cdx != 0 or cdy != 0:
        sub_prev, _, _ = padded_region(prev, x0 - cdx, y0 - cdy, x1 - x0, y1 - y0)
    else:
        sub_prev = prev[y0:y1, x0:x1]

    diff = np.abs(sub_curr - sub_prev)

    # Suppress parallax ringing along strong static background edges during pans.
    if cdx != 0 or cdy != 0:
        gx = np.abs(np.diff(sub_curr, axis=1, prepend=sub_curr[:, :1]))
        gy = np.abs(np.diff(sub_curr, axis=0, prepend=sub_curr[:1, :]))
        edge_supp = 1.0 / (1.0 + 0.08 * (gx + gy))
        diff = diff * edge_supp

    sub = box_sum(diff, h, w)
    if sub.size == 0:
        return None
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    peak = float(sub[iy, ix])
    area = float(w * h)
    score = float(np.clip((peak / area) / 40.0, 0.0, 1.0))
    sharpness = float((peak - float(sub.mean())) / (area * 40.0))

    # Local coordinates inside diff (exact bounds, no border centroid shift).
    ly0 = int(iy)
    lx0 = int(ix)
    patch = diff[ly0 : ly0 + h, lx0 : lx0 + w]
    cent = _weighted_centroid_1d(patch, x0 + lx0, y0 + ly0)
    if cent is not None:
        px, py = cent
    else:
        px = x0 + ix + w / 2.0
        py = y0 + iy + h / 2.0
    return Candidate("motion", float(px), float(py), score, sharpness)


def contrast_candidates(
    img: np.ndarray,
    cx: float,
    cy: float,
    radius: int,
    w: int,
    h: int,
    background: float,
    spread: float,
    rank: str = "fill",
) -> list[Candidate]:
    """Cropped bright/dark contrast blob finder with single-pass integral sums."""
    fh, fw = img.shape
    x0, y0, x1, y1 = _window_bounds(cx, cy, radius, w, h, fh, fw)
    if x1 - x0 < w or y1 - y0 < h:
        return []

    roi = img[y0:y1, x0:x1]
    signed = roi - float(background)
    abs_dev = np.abs(signed)
    need = max(6.0, 3.0 * float(spread))
    area = float(w * h)
    out: list[Candidate] = []

    for polarity in (1.0, -1.0):
        mask = (signed * polarity > need).astype(np.float32)
        sub = box_sum(mask, h, w)
        if sub.size == 0:
            continue
        if rank == "dev":
            dev = np.where(mask > 0.0, abs_dev, 0.0)
            dsub = box_sum(dev, h, w)
            ratio = dsub / np.maximum(sub, 1.0)
            ratio[sub < 0.05 * area] = -1.0
            iy, ix = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
        else:
            iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)

        ly0, lx0 = int(iy), int(ix)
        mpatch = mask[ly0 : ly0 + h, lx0 : lx0 + w]
        cent = _weighted_centroid_1d(mpatch, x0 + lx0, y0 + ly0)
        if cent is not None:
            px, py = cent
        else:
            px = x0 + ix + w / 2.0
            py = y0 + iy + h / 2.0

        mbool = mpatch > 0.0
        step = float(abs_dev[ly0 : ly0 + h, lx0 : lx0 + w][mbool].mean()) if mbool.any() else 0.0
        z = step / max(float(spread), 1.0)
        score = float(min(1.0, 0.20 + 0.45 * (1.0 - math.exp(-z / 1.5))))
        out.append(Candidate("contrast", float(px), float(py), score, float(min(1.0, step / 80.0))))

    out.sort(key=lambda c: -c.score)
    return out


def motion_saliency_proposals(
    img: np.ndarray,
    prev: np.ndarray | None,
    target_w: float,
    target_h: float,
    cam_shift: tuple[float, float] = (0.0, 0.0),
    downsample: int = 4,
    topk: int = 6,
) -> list[tuple[float, float, float]]:
    """Full-frame GMC-compensated moving target proposals as (cx, cy, strength)."""
    if prev is None or prev.shape != img.shape:
        return []
    ds = max(1, int(downsample), max(img.shape) // 320)
    fh, fw = img.shape
    if fh // ds < 24 or fw // ds < 24:
        ds = 1

    curr_s = img[::ds, ::ds]
    prev_s = shift_image(prev[::ds, ::ds], cam_shift[0] / ds, cam_shift[1] / ds)
    diff = np.abs(curr_s - prev_s)

    # Mask border strip invalidated by camera shift.
    margin_x = max(1, int(math.ceil(abs(cam_shift[0]) / ds)) + 1)
    margin_y = max(1, int(math.ceil(abs(cam_shift[1]) / ds)) + 1)
    if margin_y < diff.shape[0] // 2:
        diff[:margin_y, :] = 0.0
        diff[-margin_y:, :] = 0.0
    if margin_x < diff.shape[1] // 2:
        diff[:, :margin_x] = 0.0
        diff[:, -margin_x:] = 0.0

    # Down-weight strong static edges during camera pans.
    if abs(cam_shift[0]) > 0.5 or abs(cam_shift[1]) > 0.5:
        gx = np.abs(np.diff(curr_s, axis=1, prepend=curr_s[:, :1]))
        gy = np.abs(np.diff(curr_s, axis=0, prepend=curr_s[:1, :]))
        diff = diff / (1.0 + 0.12 * (gx + gy))

    kw = max(2, int(round(target_w / ds)))
    kh = max(2, int(round(target_h / ds)))
    if diff.shape[0] <= kh or diff.shape[1] <= kw:
        return []

    energy = box_sum(diff, kh, kw) / float(kw * kh)
    med = float(np.median(energy))
    mad = float(np.median(np.abs(energy - med))) + 1e-6
    thr = max(4.0, med + 4.5 * 1.4826 * mad)

    min_sep = max(3, max(kw, kh))
    found = peaks(energy, count=topk, min_sep=min_sep, copy=False)
    proposals: list[tuple[float, float, float]] = []
    for val, iy, ix in found:
        if val < thr:
            break
        cx = (ix + kw / 2.0) * ds
        cy = (iy + kh / 2.0) * ds
        proposals.append((float(cx), float(cy), float(val)))
    return proposals
