"""Compact edge-orientation histogram descriptor for patch verification."""

from __future__ import annotations

import numpy as np

__all__ = ["edge_descriptor", "edge_similarity"]


def edge_descriptor(patch: np.ndarray, bins: int = 8) -> np.ndarray:
    """2x2 spatial grid of normalized gradient-orientation histograms."""
    p = np.asarray(patch, dtype=np.float32)
    h, w = p.shape
    if h < 4 or w < 4:
        return np.zeros(4 * bins, dtype=np.float32)
    gx = p[1:-1, 2:] - p[1:-1, :-2]
    gy = p[2:, 1:-1] - p[:-2, 1:-1]
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bidx = np.clip((ang * (bins / np.pi)).astype(np.intp), 0, bins - 1)

    mh, mw = mag.shape
    hy, hx = max(1, mh // 2), max(1, mw // 2)
    cells = [
        (0, hy, 0, hx),
        (0, hy, hx, mw),
        (hy, mh, 0, hx),
        (hy, mh, hx, mw),
    ]
    out = np.zeros(4 * bins, dtype=np.float32)
    for k, (y0, y1, x0, x1) in enumerate(cells):
        cm = mag[y0:y1, x0:x1].ravel()
        cb = bidx[y0:y1, x0:x1].ravel()
        if cm.size == 0:
            continue
        hist = np.bincount(cb, weights=cm, minlength=bins).astype(np.float32)
        total = float(hist.sum())
        if total > 1e-6:
            hist /= total
        out[k * bins : (k + 1) * bins] = hist
    return out


def edge_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Normalized histogram intersection in [0, 1]."""
    if a.shape != b.shape or a.size == 0:
        return 0.0
    return float(np.minimum(a, b).sum() / 4.0)
