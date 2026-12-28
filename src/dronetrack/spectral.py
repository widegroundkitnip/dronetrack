"""Optical wing-beat frequency and micro-motion spectral discriminator.

Extracts subpixel intensity-weighted foreground moments (area, oriented aspect
ratio, vertical residual oscillation, and integrated SNR) from CMC-aligned
target crops and applies Hann-windowed STFT/Welch spectral analysis to separate
flapping birds (2-15 Hz periodic deformation) and strobing aircraft (1-2 Hz
broadband impulses) from rigid rotary/fixed-wing UAVs.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import math

import numpy as np

from .image import patch_fractional

__all__ = ["SpectralFeatures", "MicroMotionAnalyzer"]


@dataclass(frozen=True)
class SpectralFeatures:
    """Summary of micro-motion periodicity over a track's observation window."""

    samples: int
    dominant_hz: float
    wingbeat_snr: float
    strobe_kurtosis: float
    aspect_cv: float
    wingbeat_score: float  # [0, 1]: 0 = rigid UAV, 1 = strong flapping bird
    drone_llr: float  # positive favors rigid UAV, negative favors flapping bird


def _extract_crop_moments(
    img: np.ndarray, cx: float, cy: float, w: float, h: float
) -> tuple[float, float, float, float] | None:
    """Compute subpixel intensity-weighted foreground (area, aspect, dy_sub, snr)."""
    side_w = max(9, int(round(max(w * 2.2, 13.0))))
    side_h = max(9, int(round(max(h * 2.2, 13.0))))
    try:
        patch = patch_fractional(img, cx, cy, side_w, side_h, clamp_border=True)
    except ValueError:
        return None
    ph, pw = patch.shape
    if ph < 7 or pw < 7:
        return None

    # Estimate local ring background median and MAD from border pixels.
    border = np.concatenate([patch[0, :], patch[-1, :], patch[1:-1, 0], patch[1:-1, -1]])
    bg = float(np.median(border))
    mad = float(np.median(np.abs(border - bg)))
    noise = max(1.4826 * mad, 1.5)

    # Polarity-invariant foreground contrast weights inside inner target box.
    dev = np.abs(patch - bg)
    y0 = max(1, ph // 5)
    y1 = min(ph - 1, ph - ph // 5)
    x0 = max(1, pw // 5)
    x1 = min(pw - 1, pw - pw // 5)
    inner = dev[y0:y1, x0:x1]
    if inner.size == 0:
        return None

    thr = max(2.0 * noise, 0.35 * float(inner.max()))
    weights = np.maximum(0.0, inner - thr)
    w_sum = float(weights.sum())
    if w_sum <= 1e-4:
        return None

    ih, iw = inner.shape
    ys = np.arange(ih, dtype=np.float64)[:, None]
    xs = np.arange(iw, dtype=np.float64)[None, :]
    mx = float((weights * xs).sum() / w_sum)
    my = float((weights * ys).sum() / w_sum)
    dx = xs - mx
    dy = ys - my
    mxx = float((weights * dx * dx).sum() / w_sum) + 0.25
    myy = float((weights * dy * dy).sum() / w_sum) + 0.25
    mxy = float((weights * dx * dy).sum() / w_sum)

    # Eigenvalues of 2x2 second-moment tensor -> oriented aspect ratio & effective area.
    tr = mxx + myy
    det = max(0.0, mxx * myy - mxy * mxy)
    disc = math.sqrt(max(0.0, 0.25 * tr * tr - det))
    lam1 = max(1e-3, 0.5 * tr + disc)
    lam2 = max(1e-3, 0.5 * tr - disc)
    aspect = math.sqrt(lam1 / lam2)
    area = 4.0 * math.pi * math.sqrt(lam1 * lam2)
    dy_sub = my - (ih - 1) * 0.5
    peak_snr = float(inner.max()) / noise
    return area, aspect, dy_sub, peak_snr


class MicroMotionAnalyzer:
    """Sliding-window STFT analyzer separating flapping birds from rigid drones."""

    def __init__(
        self,
        max_samples: int = 90,
        min_samples: int = 24,
        wingbeat_band_hz: tuple[float, float] = (2.2, 13.5),
    ):
        self.max_samples = int(max_samples)
        self.min_samples = int(min_samples)
        self.wingbeat_band_hz = wingbeat_band_hz
        self._areas: collections.deque[float] = collections.deque(maxlen=self.max_samples)
        self._aspects: collections.deque[float] = collections.deque(maxlen=self.max_samples)
        self._dys: collections.deque[float] = collections.deque(maxlen=self.max_samples)
        self._snrs: collections.deque[float] = collections.deque(maxlen=self.max_samples)
        self._dts: collections.deque[float] = collections.deque(maxlen=self.max_samples)

    def reset(self) -> None:
        self._areas.clear()
        self._aspects.clear()
        self._dys.clear()
        self._snrs.clear()
        self._dts.clear()

    def push_frame(
        self, img: np.ndarray, cx: float, cy: float, w: float, h: float, dt: float
    ) -> None:
        m = _extract_crop_moments(img, cx, cy, w, h)
        if m is not None:
            self.push_moments(m[0], m[1], m[2], m[3], dt)

    def push_moments(
        self, area: float, aspect: float, dy_sub: float, snr: float, dt: float
    ) -> None:
        self._areas.append(float(area))
        self._aspects.append(float(aspect))
        self._dys.append(float(dy_sub))
        self._snrs.append(float(snr))
        self._dts.append(max(1e-3, float(dt)))

    def _band_psd_peak(self, signal: np.ndarray, fs: float) -> tuple[float, float]:
        """Return (dominant_hz, narrowband_peak_to_median_snr) inside wingbeat band."""
        n = signal.size
        x = signal - float(signal.mean())
        std = float(x.std())
        if std < 1e-4:
            return 0.0, 0.0
        x = x / std
        win = np.hanning(n)
        spec = np.abs(np.fft.rfft(x * win)) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)

        lo, hi = self.wingbeat_band_hz
        hi = min(hi, 0.48 * fs)
        mask = (freqs >= lo) & (freqs <= hi)
        if not np.any(mask):
            return 0.0, 0.0
        band_spec = spec[mask]
        band_freqs = freqs[mask]
        pk_idx = int(np.argmax(band_spec))
        pk_val = float(band_spec[pk_idx])
        floor = float(np.median(spec[freqs >= 0.8])) + 1e-9
        return float(band_freqs[pk_idx]), pk_val / floor

    def analyze(self) -> SpectralFeatures:
        n = len(self._aspects)
        if n < self.min_samples:
            return SpectralFeatures(
                samples=n,
                dominant_hz=0.0,
                wingbeat_snr=0.0,
                strobe_kurtosis=0.0,
                aspect_cv=0.0,
                wingbeat_score=0.0,
                drone_llr=0.0,
            )

        mean_dt = float(np.median(self._dts))
        fs = 1.0 / max(mean_dt, 1e-3)
        aspects = np.asarray(self._aspects, dtype=np.float64)
        areas = np.asarray(self._areas, dtype=np.float64)
        snrs = np.asarray(self._snrs, dtype=np.float64)

        aspect_cv = float(aspects.std() / max(float(aspects.mean()), 1e-3))
        area_cv = float(areas.std() / max(float(areas.mean()), 1e-3))

        f_asp, snr_asp = self._band_psd_peak(aspects, fs)
        f_area, snr_area = self._band_psd_peak(areas, fs)
        if snr_asp >= snr_area:
            dom_hz, wb_snr = f_asp, snr_asp
        else:
            dom_hz, wb_snr = f_area, snr_area

        # Impulsive aircraft anti-collision strobe kurtosis on intensity SNR time-series.
        s_centered = snrs - float(snrs.mean())
        s_var = float(np.mean(s_centered**2))
        strobe_kurt = float(np.mean(s_centered**4) / (s_var**2 + 1e-9)) if s_var > 1e-3 else 0.0

        # Flapping requires both meaningful geometric deformation (CV) and narrowband periodicity.
        deform = max(aspect_cv, 0.7 * area_cv)
        raw_wb = 0.0
        if deform >= 0.06 and wb_snr >= 4.5:
            raw_wb = min(1.0, (deform - 0.05) / 0.18) * min(1.0, (wb_snr - 4.0) / 8.0)

        # Conservative LLR contribution: strong periodic flapping penalizes drone hypothesis;
        # steady rigid silhouette gives mild positive evidence (since gliding birds can look rigid).
        if raw_wb >= 0.35:
            drone_llr = -2.2 * raw_wb
        elif deform < 0.04 and n >= 36:
            drone_llr = 0.25
        else:
            drone_llr = 0.0

        return SpectralFeatures(
            samples=n,
            dominant_hz=dom_hz,
            wingbeat_snr=wb_snr,
            strobe_kurtosis=strobe_kurt,
            aspect_cv=aspect_cv,
            wingbeat_score=float(np.clip(raw_wb, 0.0, 1.0)),
            drone_llr=float(drone_llr),
        )
