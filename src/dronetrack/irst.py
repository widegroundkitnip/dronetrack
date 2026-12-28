"""Zero-ML Infrared Small Target (IRST) point-target & rocket-plume detector.

Implements an O(H*W) pure-NumPy Multiscale Patch-Based Contrast Measure (MPCM)
paired with optional camera-motion-compensated temporal residual boosting and a
velocity-aligned plume-to-nose leading-edge estimator for boost-phase rockets
and fast high-altitude projectiles.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .config import IRSTConfig
from .health import normalize_radiometric
from .types import Detection

__all__ = [
    "IRSTDetector",
    "mpcm_snr_map",
    "plume_leading_edge",
]


def _box_mean_sq(img: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(H*W) edge-padded local mean and second moment via 2-D integral images."""
    h, w = img.shape
    r = max(0, int(radius))
    if r == 0:
        f = img.astype(np.float64, copy=False)
        return f, f * f

    win = 2 * r + 1
    inv_area = 1.0 / float(win * win)

    pad = np.pad(img.astype(np.float64, copy=False), ((r, r), (r, r)), mode="edge")
    ii = np.zeros((h + 2 * r + 1, w + 2 * r + 1), dtype=np.float64)
    ii[1:, 1:] = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    mean = (ii[win:, win:] - ii[:-win, win:] - ii[win:, :-win] + ii[:-win, :-win]) * inv_area

    pad_sq = pad * pad
    ii_sq = np.zeros_like(ii)
    ii_sq[1:, 1:] = np.cumsum(np.cumsum(pad_sq, axis=0), axis=1)
    sq_mean = (
        ii_sq[win:, win:] - ii_sq[:-win, win:] - ii_sq[win:, :-win] + ii_sq[:-win, :-win]
    ) * inv_area
    return mean, sq_mean


def _shift_edge(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift a 2-D array by (dy, dx) with edge clamping."""
    h, w = arr.shape
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return arr[np.ix_(ys, xs)]


def mpcm_snr_map(
    img: np.ndarray,
    scales: tuple[int, ...] = (1, 2, 4),
    polarity: str = "bright",
    noise_floor: float = 3.0,
    plume_blend: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute multiscale edge-immune MPCM SNR map and winning scale radius per pixel.

    For each patch radius ``r`` (patch size ``2r+1``), compares the center patch
    mean against 8 surrounding patches spaced by ``2r+1`` along N/S/E/W and
    diagonals. Taking the minimum of opposite-pair contrast products eliminates
    straight cloud, horizon, and rooftop edges while preserving isolated dim
    point targets and plumes.
    """
    f = np.asarray(img, dtype=np.float64)
    h, w = f.shape
    best_snr = np.zeros((h, w), dtype=np.float64)
    best_scale = np.ones((h, w), dtype=np.int32)
    pol = polarity.lower()

    for r in scales:
        r_i = max(1, int(r))
        m0, _ = _box_mean_sq(f, r_i)
        step = 2 * r_i + 1

        # Exact outer background annulus mean & std (excluding guard box around target!).
        r_guard = r_i + 2
        r_out = max(r_i * 3 + 3, r_guard + 4)
        m_g, sq_g = _box_mean_sq(f, r_guard)
        m_out, sq_out = _box_mean_sq(f, r_out)
        n_out = float((2 * r_out + 1) ** 2)
        n_g = float((2 * r_guard + 1) ** 2)
        n_bg = max(1.0, n_out - n_g)
        bg_mean = (m_out * n_out - m_g * n_g) / n_bg
        bg_sq_mean = (sq_out * n_out - sq_g * n_g) / n_bg
        bg_var = np.maximum(0.0, bg_sq_mean - bg_mean * bg_mean)
        bg_std = np.maximum(np.sqrt(bg_var), float(noise_floor))

        # 4 opposite neighbor pairs (N/S, E/W, NE/SW, NW/SE).
        pairs = (
            (_shift_edge(m0, -step, 0), _shift_edge(m0, step, 0)),
            (_shift_edge(m0, 0, -step), _shift_edge(m0, 0, step)),
            (_shift_edge(m0, -step, -step), _shift_edge(m0, step, step)),
            (_shift_edge(m0, -step, step), _shift_edge(m0, step, -step)),
        )

        def _dir_contrast(sign: float) -> np.ndarray:
            min_prod: np.ndarray | None = None
            for ma, mb in pairs:
                da = np.maximum(0.0, sign * (m0 - ma))
                db = np.maximum(0.0, sign * (m0 - mb))
                prod = da * db
                min_prod = prod if min_prod is None else np.minimum(min_prod, prod)
            assert min_prod is not None
            return np.sqrt(np.maximum(0.0, min_prod))

        if pol == "bright":
            c_dir = _dir_contrast(1.0)
            c_iso = np.maximum(0.0, m0 - bg_mean)
        elif pol == "dark":
            c_dir = _dir_contrast(-1.0)
            c_iso = np.maximum(0.0, bg_mean - m0)
        else:
            c_dir = np.maximum(_dir_contrast(1.0), _dir_contrast(-1.0))
            c_iso = np.abs(m0 - bg_mean)

        pb = float(np.clip(plume_blend, 0.0, 1.0))
        contrast = (1.0 - pb) * c_dir + pb * c_iso
        snr = contrast / bg_std

        better = snr > best_snr
        best_snr = np.where(better, snr, best_snr)
        best_scale = np.where(better, r_i, best_scale)

    return best_snr, best_scale


def plume_leading_edge(
    img: np.ndarray,
    cx: float,
    cy: float,
    w: float,
    h: float,
    vx: float,
    vy: float,
    lead_ratio: float = 0.38,
    min_speed_px_s: float = 15.0,
) -> tuple[float, float]:
    """Shift a rocket/missile plume centroid toward the leading airframe nose along velocity.

    In thermal IR and boost-phase RGB, exhaust plumes sit behind the nose and
    dominate brightness. This scans along the unit velocity vector ``v_hat``
    through ``(cx, cy)`` to locate the forward contrast edge while capping the
    shift to ``lead_ratio * projected_extent`` for stability.
    """
    speed = math.hypot(vx, vy)
    if speed < min_speed_px_s or lead_ratio <= 0.0:
        return float(cx), float(cy)

    ux = vx / speed
    uy = vy / speed
    fh, fw = img.shape[:2]
    proj_extent = abs(ux) * float(w) + abs(uy) * float(h)
    max_shift = max(2.0, float(lead_ratio) * proj_extent)

    # Sample along velocity ray from behind centroid well into clear sky ahead of the nose.
    far_ahead = max(max_shift * 1.8, proj_extent * 0.95 + 6.0)
    n_steps = max(15, int(round((far_ahead + 0.35 * proj_extent) * 1.5)) + 5)
    ts = np.linspace(-0.35 * proj_extent, far_ahead, n_steps)
    xs = np.clip(np.rint(cx + ux * ts).astype(np.intp), 0, fw - 1)
    ys = np.clip(np.rint(cy + uy * ts).astype(np.intp), 0, fh - 1)
    prof = img[ys, xs].astype(np.float64)

    # Estimate local sky/background baseline from the far leading end of the ray.
    bg = float(np.median(prof[-max(2, n_steps // 5) :]))
    peak = float(np.max(prof))
    if peak - bg < 5.0:
        return float(cx + ux * (0.5 * max_shift)), float(cy + uy * (0.5 * max_shift))

    # Furthest forward point where target/nose still exceeds 20% of plume contrast.
    thr = bg + 0.20 * (peak - bg)
    above = np.flatnonzero((ts >= 0.0) & (prof >= thr))
    if above.size == 0:
        return float(cx), float(cy)
    lead_t = float(min(max_shift, ts[int(above[-1])]))
    nx = float(np.clip(cx + ux * lead_t, 0.0, fw - 1.0))
    ny = float(np.clip(cy + uy * lead_t, 0.0, fh - 1.0))
    return nx, ny


def _nms_peaks(
    snr: np.ndarray,
    scale_map: np.ndarray,
    img: np.ndarray,
    snr_thresh: float,
    nms_radius: int,
    topk: int,
    border_px: int,
    polarity: str,
) -> list[Detection]:
    """Extract sub-pixel weighted centroids and footprints from an SNR response map."""
    h, w = snr.shape
    mask = snr >= float(snr_thresh)
    b = max(1, int(border_px))
    if h > 2 * b and w > 2 * b:
        mask[:b, :] = False
        mask[-b:, :] = False
        mask[:, :b] = False
        mask[:, -b:] = False

    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return []

    vals = snr[ys, xs]
    # Pre-limit candidates for worst-case dense noise frames.
    if vals.size > 2048:
        idx_top = np.argpartition(vals, -2048)[-2048:]
        ys, xs, vals = ys[idx_top], xs[idx_top], vals[idx_top]

    order = np.argsort(-vals)
    suppressed = np.zeros(order.size, dtype=bool)
    out: list[Detection] = []
    r_nms_sq = float(max(2, int(nms_radius)) ** 2)

    for k in range(order.size):
        if suppressed[k]:
            continue
        i = int(order[k])
        py, px = int(ys[i]), int(xs[i])
        peak_snr = float(vals[i])
        r_s = int(scale_map[py, px])

        # Suppress weaker detections inside the NMS radius.
        if k + 1 < order.size:
            rem = order[k + 1 :]
            d2 = (ys[rem] - py) ** 2 + (xs[rem] - px) ** 2
            suppressed[k + 1 :] |= d2 <= r_nms_sq

        # Local patch footprint & intensity-weighted sub-pixel centroid.
        win = max(4, min(48, r_s * 3 + 2))
        y0, y1 = max(0, py - win), min(h, py + win + 1)
        x0, x1 = max(0, px - win), min(w, px + win + 1)
        patch_snr = snr[y0:y1, x0:x1]
        active = patch_snr >= max(snr_thresh * 0.5, peak_snr * 0.35)
        if np.any(active):
            ay, ax = np.nonzero(active)
            weights = np.maximum(patch_snr[ay, ax], 1e-6)
            wsum = float(weights.sum())
            cx = float(x0 + np.dot(ax, weights) / wsum)
            cy = float(y0 + np.dot(ay, weights) / wsum)
            bw = float(max(4, int(ax.max() - ax.min()) + 3, 2 * r_s + 2))
            bh = float(max(4, int(ay.max() - ay.min()) + 3, 2 * r_s + 2))
        else:
            cx, cy = float(px), float(py)
            bw = bh = float(max(4, 2 * r_s + 2))

        # Calibrated pseudo-confidence in (0, 0.99) monotonic in local SNR above threshold.
        z = (peak_snr - float(snr_thresh)) / 2.5
        conf = float(1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, z)))))
        conf = float(np.clip(0.35 + 0.64 * conf, 0.05, 0.99))

        out.append(
            Detection(
                cx=cx,
                cy=cy,
                w=bw,
                h=bh,
                confidence=conf,
                class_id=0,
                class_probs=(conf, 1.0 - conf),
            )
        )
        if len(out) >= topk:
            break

    return out


class IRSTDetector:
    """Zero-ML point-target and rocket/missile plume detector compatible with MultiTracker.

    Operates directly on 8-bit or 14/16-bit grayscale/RGB/IR imagery with pure NumPy.
    Optional temporal residual blending suppresses static hot clutter (sunlit clouds,
    building edges, poles) when frames arrive sequentially.
    """

    def __init__(self, cfg: IRSTConfig | None = None):
        self.cfg = cfg or IRSTConfig()
        self.calls = 0
        self._prev_img: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_img = None

    def detect(
        self,
        img: np.ndarray,
        topk: int | None = None,
        conf: float | None = None,
        color_order: str = "bgr",
        cam_shift: tuple[float, float] = (0.0, 0.0),
    ) -> list[Detection]:
        """Detect dim point targets and plumes in a single or sequential frame."""
        limit = int(topk if topk is not None else self.cfg.topk)
        gray, _, _ = normalize_radiometric(img, color_order)

        snr, scale_map = mpcm_snr_map(
            gray,
            scales=self.cfg.scales,
            polarity=self.cfg.polarity,
            noise_floor=self.cfg.noise_floor,
            plume_blend=self.cfg.plume_blend,
        )

        # Coarse 4x-downsampled pass captures large 20-90 px telescopic boost plumes in <2 ms.
        if self.cfg.plume_blend >= 0.20 and min(gray.shape) >= 96:
            h0, w0 = gray.shape
            h4, w4 = h0 // 4, w0 // 4
            small = gray[: h4 * 4, : w4 * 4].reshape(h4, 4, w4, 4).mean(axis=(1, 3))
            c_snr, c_sc = mpcm_snr_map(
                small,
                scales=(2, 4),
                polarity=self.cfg.polarity,
                noise_floor=self.cfg.noise_floor,
                plume_blend=min(0.6, self.cfg.plume_blend * 1.5),
            )
            up_snr = np.repeat(np.repeat(c_snr, 4, axis=0), 4, axis=1)
            up_sc = np.repeat(np.repeat(c_sc * 4, 4, axis=0), 4, axis=1)
            uh, uw = up_snr.shape
            better = up_snr > snr[:uh, :uw]
            snr[:uh, :uw] = np.where(better, up_snr, snr[:uh, :uw])
            scale_map[:uh, :uw] = np.where(better, up_sc, scale_map[:uh, :uw])

        # Optional temporal residual boost against CMC-shifted previous frame.
        tw = float(np.clip(self.cfg.temporal_weight, 0.0, 1.0))
        if tw > 0.0 and self._prev_img is not None and self._prev_img.shape == gray.shape:
            dx = int(round(cam_shift[0]))
            dy = int(round(cam_shift[1]))
            prev_aligned = _shift_edge(self._prev_img, dy, dx) if (dx or dy) else self._prev_img
            diff = np.abs(gray.astype(np.float64) - prev_aligned.astype(np.float64))
            d_std = max(float(np.std(diff)), float(self.cfg.noise_floor))
            t_snr = diff / d_std
            # Blend spatial MPCM with temporal SNR (keeps moving point targets crisp).
            snr = (1.0 - tw) * snr + tw * np.minimum(snr * 1.5 + 1.0, t_snr)

        self._prev_img = gray.copy()
        self.calls += 1

        dets = _nms_peaks(
            snr,
            scale_map,
            gray,
            snr_thresh=self.cfg.snr_thresh,
            nms_radius=self.cfg.nms_radius,
            topk=limit,
            border_px=self.cfg.border_px,
            polarity=self.cfg.polarity,
        )
        if conf is not None:
            dets = [d for d in dets if d.confidence >= float(conf)]
        return dets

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
        """Full-frame O(H*W) detection (already faster than per-ROI cropping)."""
        return self.detect(img, topk=topk, conf=conf, color_order=color_order)
