"""Peak-to-sidelobe ratio (PSR) in O(1) extra memory."""

from __future__ import annotations

import numpy as np

__all__ = ["psr", "EXCLUDE"]

EXCLUDE = 5


def psr(
    surface: np.ndarray | None,
    exclude: int = EXCLUDE,
    peak_idx: tuple[int, int] | None = None,
) -> float:
    """Compute (peak - sidelobe_mean) / sidelobe_std excluding a box around the peak."""
    if surface is None or surface.size == 0:
        return 0.0
    s = np.asarray(surface, dtype=np.float64)
    if peak_idx is None:
        iy, ix = np.unravel_index(int(np.argmax(s)), s.shape)
    else:
        iy, ix = peak_idx
    peak = float(s[iy, ix])
    h, w = s.shape
    y0, y1 = max(0, iy - exclude), min(h, iy + exclude + 1)
    x0, x1 = max(0, ix - exclude), min(w, ix + exclude + 1)

    excl = s[y0:y1, x0:x1]
    n_side = s.size - excl.size
    if n_side < 8:
        return 0.0

    # Subtract peak neighborhood sums from full surface sums (no boolean mask copy).
    tot_sum = float(s.sum())
    tot_sq = float(np.einsum("ij,ij->", s, s))
    ex_sum = float(excl.sum())
    ex_sq = float(np.einsum("ij,ij->", excl, excl))

    side_sum = tot_sum - ex_sum
    side_sq = tot_sq - ex_sq
    mean = side_sum / n_side
    var = max(0.0, side_sq / n_side - mean * mean)
    sd = float(np.sqrt(var))
    if sd <= 1e-12:
        return 0.0
    return (peak - mean) / sd
