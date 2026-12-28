"""Fast float64 FFT normalized cross-correlation (uniform and spatially weighted)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .image import box_sums, padded_region

__all__ = [
    "Match",
    "PreparedTemplate",
    "next_fast_len",
    "parabola",
    "peaks",
    "make_spatial_weight",
    "weighted_corr",
    "correlation_surface",
    "correlation_surface_window",
    "match",
]

_FAST_LEN_CACHE: dict[int, int] = {}


def next_fast_len(n: int) -> int:
    """Smallest 2*3*5-smooth integer >= n for fast FFT execution."""
    n = max(1, int(n))
    hit = _FAST_LEN_CACHE.get(n)
    if hit is not None:
        return hit
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            # Find smallest power of 2 such that p2 * p35 >= n.
            rem = (n + p35 - 1) // p35
            p2 = 1 << (rem - 1).bit_length() if rem > 1 else 1
            cand = p2 * p35
            if cand < best:
                best = cand
            p35 *= 3
        p5 *= 5
    _FAST_LEN_CACHE[n] = best
    return best


def parabola(left: float, centre: float, right: float) -> float:
    """Subpixel vertex offset of the parabola through (-1, left), (0, centre), (1, right)."""
    den = left - 2.0 * centre + right
    if abs(den) < 1e-12:
        return 0.0
    shift = 0.5 * (left - right) / den
    return float(np.clip(shift, -0.5, 0.5))


def peaks(
    surface: np.ndarray, count: int = 2, min_sep: int = 3, copy: bool = True
) -> list[tuple[float, int, int]]:
    """Top peaks on a 2-D surface separated by at least min_sep pixels."""
    work = surface.copy() if copy else surface
    out: list[tuple[float, int, int]] = []
    h, w = work.shape
    for _ in range(count):
        iy, ix = np.unravel_index(int(np.argmax(work)), work.shape)
        val = float(work[iy, ix])
        if not np.isfinite(val):
            break
        out.append((val, int(iy), int(ix)))
        y0, y1 = max(0, iy - min_sep), min(h, iy + min_sep + 1)
        x0, x1 = max(0, ix - min_sep), min(w, ix + min_sep + 1)
        work[y0:y1, x0:x1] = -np.inf
    return out


def make_spatial_weight(
    model_w: int,
    model_h: int,
    target_w: float,
    target_h: float,
    bg_min: float = 0.05,
) -> np.ndarray:
    """Construct a foreground-focused spatial weight mask in [bg_min, 1.0].

    Pixels inside the target box receive weight 1.0; pixels in the surrounding
    padding ring taper smoothly via a raised cosine down to bg_min.
    """
    tw = max(2.0, min(float(target_w), float(model_w)))
    th = max(2.0, min(float(target_h), float(model_h)))
    ys = np.arange(model_h, dtype=np.float64) - (model_h - 1) / 2.0
    xs = np.arange(model_w, dtype=np.float64) - (model_w - 1) / 2.0

    half_x = tw / 2.0
    half_y = th / 2.0
    pad_x = max(1.0, (model_w - tw) / 2.0)
    pad_y = max(1.0, (model_h - th) / 2.0)

    dx = np.clip((np.abs(xs) - half_x) / pad_x, 0.0, 1.0)
    dy = np.clip((np.abs(ys) - half_y) / pad_y, 0.0, 1.0)
    wx = bg_min + (1.0 - bg_min) * 0.5 * (1.0 + np.cos(np.pi * dx))
    wy = bg_min + (1.0 - bg_min) * 0.5 * (1.0 + np.cos(np.pi * dy))
    return (wy[:, None] * wx[None, :]).astype(np.float64)


def weighted_corr(a: np.ndarray, b: np.ndarray, weight: np.ndarray | None = None) -> float:
    """Zero-mean weighted Pearson correlation of two same-shape patches."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.shape != b64.shape or a64.size == 0:
        return -1.0
    if weight is None:
        da = a64 - a64.mean()
        db = b64 - b64.mean()
        den = float(np.sqrt((da * da).sum() * (db * db).sum()))
        if den <= 1e-12:
            return 0.0
        return float((da * db).sum() / den)
    w = np.asarray(weight, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return 0.0
    ma = float((w * a64).sum() / w_sum)
    mb = float((w * b64).sum() / w_sum)
    da = a64 - ma
    db = b64 - mb
    va = float((w * da * da).sum())
    vb = float((w * db * db).sum())
    den = float(np.sqrt(max(0.0, va * vb)))
    if den <= 1e-12:
        return 0.0
    return float((w * da * db).sum() / den)


@dataclass
class Match:
    """Single correlation match result."""

    score: float
    dx: float
    dy: float
    peak_x: float
    peak_y: float
    sharpness: float


@dataclass
class PreparedTemplate:
    """Precomputed template statistics and cached FFT spectra."""

    template: np.ndarray
    weight: np.ndarray | None
    w_sum: float
    t_mean: float
    t_weighted: np.ndarray
    t_ss: float
    _fft_t_cache: dict[tuple[int, int], np.ndarray] = field(default_factory=dict, repr=False)
    _fft_w_cache: dict[tuple[int, int], np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def shape(self) -> tuple[int, int]:
        return self.template.shape

    @classmethod
    def from_patch(
        cls,
        template: np.ndarray,
        weight: np.ndarray | None = None,
    ) -> PreparedTemplate:
        t = np.asarray(template, dtype=np.float64)
        if weight is None:
            n = float(t.size)
            t_mean = float(t.mean()) if t.size else 0.0
            t_dev = t - t_mean
            t_ss = float((t_dev * t_dev).sum())
            return cls(t, None, n, t_mean, t_dev, t_ss)
        w = np.asarray(weight, dtype=np.float64)
        if w.shape != t.shape:
            raise ValueError(f"weight shape {w.shape} != template shape {t.shape}")
        w_sum = float(w.sum())
        t_mean = float((w * t).sum() / w_sum) if w_sum > 1e-12 else 0.0
        t_dev = t - t_mean
        t_weighted = w * t_dev
        t_ss = float((w * t_dev * t_dev).sum())
        return cls(t, w, w_sum, t_mean, t_weighted, t_ss)

    def conj_fft_t(self, pad_shape: tuple[int, int]) -> np.ndarray:
        spec = self._fft_t_cache.get(pad_shape)
        if spec is None:
            spec = np.conj(np.fft.rfft2(self.t_weighted, s=pad_shape))
            if len(self._fft_t_cache) >= 8:
                self._fft_t_cache.clear()
            self._fft_t_cache[pad_shape] = spec
        return spec

    def conj_fft_w(self, pad_shape: tuple[int, int]) -> np.ndarray:
        assert self.weight is not None
        spec = self._fft_w_cache.get(pad_shape)
        if spec is None:
            spec = np.conj(np.fft.rfft2(self.weight, s=pad_shape))
            if len(self._fft_w_cache) >= 8:
                self._fft_w_cache.clear()
            self._fft_w_cache[pad_shape] = spec
        return spec


def _surface_from_region(
    region: np.ndarray,
    prepared: PreparedTemplate,
    roi_fft: np.ndarray | None = None,
    roi2_fft: np.ndarray | None = None,
    pad_shape: tuple[int, int] | None = None,
) -> np.ndarray | None:
    if prepared.t_ss <= 1e-9:
        return None
    fh, fw = region.shape
    th, tw = prepared.shape
    if fh < th or fw < tw:
        raise ValueError("search region smaller than the template")
    out_h = fh - th + 1
    out_w = fw - tw + 1
    if pad_shape is None:
        pad_shape = (next_fast_len(fh + th - 1), next_fast_len(fw + tw - 1))

    # Center region around its mean to eliminate catastrophic cancellation in variance.
    r64 = region.astype(np.float64, copy=False)
    r_centered = r64 - float(r64.mean())

    if roi_fft is None:
        roi_fft = np.fft.rfft2(r_centered, s=pad_shape)

    num = np.fft.irfft2(roi_fft * prepared.conj_fft_t(pad_shape), s=pad_shape)[:out_h, :out_w]

    if prepared.weight is None:
        s1, s2 = box_sums(r_centered, th, tw)
        var = s2 - (s1 * s1) / prepared.w_sum
    else:
        if roi2_fft is None:
            roi2_fft = np.fft.rfft2(r_centered * r_centered, s=pad_shape)
        w_spec = prepared.conj_fft_w(pad_shape)
        s1 = np.fft.irfft2(roi_fft * w_spec, s=pad_shape)[:out_h, :out_w]
        s2 = np.fft.irfft2(roi2_fft * w_spec, s=pad_shape)[:out_h, :out_w]
        var = s2 - (s1 * s1) / prepared.w_sum

    den = np.sqrt(np.maximum(var, 0.0) * prepared.t_ss)
    with np.errstate(divide="ignore", invalid="ignore"):
        surface = np.where(den > 1e-9, num / den, 0.0)
    return surface


def correlation_surface(
    image: np.ndarray,
    template: np.ndarray | PreparedTemplate,
    cx: float,
    cy: float,
    radius: int,
) -> tuple[np.ndarray | None, int, int]:
    """NCC surface over a clipped search region around (cx, cy)."""
    prep = (
        template
        if isinstance(template, PreparedTemplate)
        else PreparedTemplate.from_patch(template)
    )
    th, tw = prep.shape
    fh, fw = image.shape
    half_w, half_h = tw / 2.0, th / 2.0

    x0 = max(0, int(np.floor(cx - half_w - radius)))
    y0 = max(0, int(np.floor(cy - half_h - radius)))
    x1 = min(fw, int(np.ceil(cx - half_w + radius)) + tw)
    y1 = min(fh, int(np.ceil(cy - half_h + radius)) + th)
    if x1 - x0 < tw or y1 - y0 < th:
        raise ValueError("search region smaller than the template")

    region = image[y0:y1, x0:x1]
    surface = _surface_from_region(region, prep)
    return surface, x0, y0


def correlation_surface_window(
    image: np.ndarray,
    template: np.ndarray | PreparedTemplate,
    cx: float,
    cy: float,
    side: int,
) -> tuple[np.ndarray | None, int, int]:
    """NCC surface over an edge-padded square window centered on (cx, cy)."""
    prep = (
        template
        if isinstance(template, PreparedTemplate)
        else PreparedTemplate.from_patch(template)
    )
    th, tw = prep.shape
    if side < max(tw, th):
        side = int(max(tw, th))
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    roi, _, _ = padded_region(image, x0, y0, side, side)
    surface = _surface_from_region(roi, prep)
    if surface is None:
        return None, 0, 0
    return surface, x0, y0


def match(
    image: np.ndarray,
    template: np.ndarray | PreparedTemplate,
    cx: float,
    cy: float,
    radius: int,
) -> Match:
    """Locate template near (cx, cy) with subpixel parabola refinement."""
    prep = (
        template
        if isinstance(template, PreparedTemplate)
        else PreparedTemplate.from_patch(template)
    )
    th, tw = prep.shape
    surface, x0, y0 = correlation_surface(image, prep, cx, cy, radius)
    if surface is None:
        return Match(0.0, 0.0, 0.0, float(cx), float(cy), 0.0)

    iy, ix = np.unravel_index(int(np.argmax(surface)), surface.shape)
    peak = float(surface[iy, ix])
    dx = parabola(surface[iy, ix - 1], peak, surface[iy, ix + 1]) if 0 < ix < surface.shape[1] - 1 else 0.0
    dy = parabola(surface[iy - 1, ix], peak, surface[iy + 1, ix]) if 0 < iy < surface.shape[0] - 1 else 0.0

    peak_x = x0 + ix + tw / 2.0
    peak_y = y0 + iy + th / 2.0
    sharpness = peak - float(surface.mean())
    return Match(peak, dx, dy, peak_x + dx, peak_y + dy, sharpness)
