"""Deterministic sensor health, NUC freeze, AGC pumping, and radiometric normalization."""

from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np

from .image import as_gray

__all__ = [
    "HealthStatus",
    "SensorHealthReport",
    "SensorHealthMonitor",
    "normalize_radiometric",
]


class HealthStatus:
    """SAPIENT-aligned sensor health status codes."""

    HEALTHY = "healthy"
    NUC_FREEZE = "nuc_freeze"
    SATURATED = "saturated"
    AGC_PUMP = "agc_pump"
    DEGRADED = "degraded"
    CORRUPT = "corrupt"


@dataclass(frozen=True)
class SensorHealthReport:
    """Per-frame deterministic health assessment."""

    status: str
    is_frozen: bool = False
    is_corrupt: bool = False
    agc_step: bool = False
    saturated_frac: float = 0.0
    grad_energy: float = 0.0
    frame_mad: float = 0.0
    consecutive_frozen: int = 0
    pts_gap: bool = False
    # The legacy nuc_freeze alert alone does not establish a hardware event.
    freeze_source: str | None = None


def normalize_radiometric(
    frame: np.ndarray, color_order: str = "bgr"
) -> tuple[np.ndarray, np.ndarray, float]:
    """Normalize 8-bit, 14/16-bit radiometric, or float frames to (gray_f32, gray_u8, full_scale).

    For ``uint16`` thermal feeds, applies an outlier-robust median/MAD linear
    stretch into ``[0, 255]`` instead of saturating via naive ``clip(0, 255)``.
    """
    arr = np.asarray(frame)
    if arr.dtype == np.uint16:
        if arr.ndim == 3:
            raw = arr[:, :, 0].astype(np.float32)
        else:
            raw = arr.astype(np.float32)
        full_scale = 16383.0 if float(raw.max()) <= 16383.0 else 65535.0
        med = float(np.median(raw))
        mad = float(np.median(np.abs(raw - med)))
        sigma = max(1.4826 * mad, 1.0)
        lo = med - 4.0 * sigma
        hi = med + 4.0 * sigma
        scaled = np.clip((raw - lo) * (255.0 / max(hi - lo, 1e-3)), 0.0, 255.0).astype(np.float32)
        u8 = np.rint(scaled).astype(np.uint8)
        return scaled, u8, full_scale

    gray_f32 = as_gray(arr, color_order)
    full_scale = 255.0
    if arr.dtype in (np.float32, np.float64) and float(np.nanmax(gray_f32)) <= 1.05:
        gray_f32 = np.clip(gray_f32 * 255.0, 0.0, 255.0).astype(np.float32)
    u8 = np.clip(np.rint(gray_f32), 0.0, 255.0).astype(np.uint8)
    return gray_f32, u8, full_scale


class SensorHealthMonitor:
    """Monitors incoming EO/IR frames for NUC freezes, saturation, AGC pumping, and corruption."""

    def __init__(
        self,
        freeze_mad_thresh: float = 1e-3,
        sat_frac_thresh: float = 0.08,
        agc_step_thresh: float = 18.0,
        min_grad_energy: float = 1.2,
        nominal_dt: float = 1.0 / 30.0,
    ):
        self.freeze_mad_thresh = float(freeze_mad_thresh)
        self.sat_frac_thresh = float(sat_frac_thresh)
        self.agc_step_thresh = float(agc_step_thresh)
        self.min_grad_energy = float(min_grad_energy)
        self.nominal_dt = float(nominal_dt)

        self._prev_sub: np.ndarray | None = None
        self._med_hist: collections.deque[float] = collections.deque(maxlen=10)
        self._frozen_count = 0

    def reset(self) -> None:
        self._prev_sub = None
        self._med_hist.clear()
        self._frozen_count = 0

    def update(
        self,
        raw_frame: np.ndarray,
        gray_f32: np.ndarray,
        dt: float,
        full_scale: float = 255.0,
        nuc_flag: bool = False,
    ) -> SensorHealthReport:
        arr = np.asarray(raw_frame)
        if arr.size == 0 or not np.isfinite(gray_f32).all():
            self._frozen_count = 0
            return SensorHealthReport(status=HealthStatus.CORRUPT, is_corrupt=True)

        # Subsample to ~160px grid for sub-0.2 ms health metrics.
        h, w = gray_f32.shape[:2]
        step = max(1, max(h, w) // 160)
        sub = gray_f32[::step, ::step]

        # Check completely flat / dead frame.
        if float(sub.max() - sub.min()) < 1e-3:
            self._frozen_count = self._frozen_count + 1 if nuc_flag else 0
            return SensorHealthReport(
                status=HealthStatus.NUC_FREEZE if nuc_flag else HealthStatus.CORRUPT,
                is_frozen=nuc_flag,
                is_corrupt=not nuc_flag,
                consecutive_frozen=self._frozen_count,
                freeze_source="nuc_flag" if nuc_flag else None,
            )

        # Saturation fraction on original bit depth.
        raw_sub = arr[::step, ::step]
        sat_thresh = 0.98 * full_scale
        sat_frac = float(np.mean(raw_sub >= sat_thresh))

        # Spatial gradient energy (Tenengrad proxy for fog/blur/obscured optics).
        gx = np.abs(sub[:, 1:] - sub[:, :-1])
        gy = np.abs(sub[1:, :] - sub[:-1, :])
        grad_energy = float(0.5 * (gx.mean() + gy.mean())) if gx.size and gy.size else 0.0

        # Frame-to-frame residual MAD for NUC shutter / frozen stream detection.
        frame_mad = 999.0
        freeze_source = "nuc_flag" if nuc_flag else None
        if self._prev_sub is not None and self._prev_sub.shape == sub.shape:
            frame_mad = float(np.mean(np.abs(sub - self._prev_sub)))
            if not nuc_flag and frame_mad <= self.freeze_mad_thresh:
                freeze_source = "repeated_frame"

        is_frozen = freeze_source is not None
        if is_frozen:
            self._frozen_count += 1
        else:
            self._frozen_count = 0
            self._prev_sub = sub.copy()

        # AGC / AE pumping jump detection.
        med = float(np.median(sub))
        agc_step = False
        if len(self._med_hist) >= 3 and not is_frozen:
            ref_med = float(np.median(self._med_hist))
            if abs(med - ref_med) >= self.agc_step_thresh:
                agc_step = True
        if not is_frozen:
            self._med_hist.append(med)

        pts_gap = bool(dt <= 0.0 or dt > 2.5 * self.nominal_dt)

        if is_frozen:
            status = HealthStatus.NUC_FREEZE
        elif sat_frac >= self.sat_frac_thresh:
            status = HealthStatus.SATURATED
        elif agc_step:
            status = HealthStatus.AGC_PUMP
        elif grad_energy < self.min_grad_energy:
            status = HealthStatus.DEGRADED
        else:
            status = HealthStatus.HEALTHY

        return SensorHealthReport(
            status=status,
            is_frozen=is_frozen,
            is_corrupt=False,
            agc_step=agc_step,
            saturated_frac=sat_frac,
            grad_energy=grad_energy,
            frame_mad=frame_mad,
            consecutive_frozen=self._frozen_count,
            pts_gap=pts_gap,
            freeze_source=freeze_source,
        )
