"""Target scale estimation: 1-D fDSST scale-space correlation filter and extent fallback."""

from __future__ import annotations

import math

import numpy as np

from .config import ScaleConfig
from .image import patch_fractional, resize
from .ncc import parabola

__all__ = ["ScaleFilter", "measure_extent"]


def _scale_descriptor(patch16: np.ndarray, w2d: np.ndarray) -> np.ndarray:
    """768-D spatial intensity + gradient unit vector on a 16x16 canonical grid."""
    p = patch16.astype(np.float32, copy=False)
    std = float(p.std())
    if std <= 1e-6:
        return np.zeros(768, dtype=np.float32)
    p = (p - float(p.mean())) / std
    gx = np.diff(p, axis=1, prepend=p[:, :1])
    gy = np.diff(p, axis=0, prepend=p[:1, :])
    feat = np.concatenate(
        [(p * w2d).ravel(), (0.5 * gx * w2d).ravel(), (0.5 * gy * w2d).ravel()]
    )
    norm = float(np.linalg.norm(feat))
    if norm > 1e-6:
        feat /= norm
    return feat


class ScaleFilter:
    """1-D multi-scale correlation estimator over a 16x16 intensity+gradient representation."""

    def __init__(self, cfg: ScaleConfig | None = None):
        self.cfg = cfg or ScaleConfig()
        n = int(self.cfg.num_scales)
        if n % 2 == 0:
            n += 1
        self._n = n
        half = n // 2
        self._idx = np.arange(-half, half + 1, dtype=np.float64)
        self._factors = self.cfg.scale_step ** self._idx
        # Mild quadratic prior discourages scale drift when response is flat.
        self._prior = 0.0008 * (self._idx ** 2)
        self._w2d = (
            0.15 + 0.85 * (np.hanning(16)[:, None] * np.hanning(16)[None, :])
        ).astype(np.float32)
        self._anchor: np.ndarray | None = None
        self._model: np.ndarray | None = None

    @staticmethod
    def _sample_patch16(img: np.ndarray, cx: float, cy: float, sw: float, sh: float) -> np.ndarray:
        """Continuously sample an arbitrary (sw, sh) window directly onto a 16x16 grid."""
        fh, fw = img.shape
        g = (np.arange(16, dtype=np.float64) + 0.5) / 16.0 - 0.5
        xs = np.clip(cx + g * max(4.0, sw), 0.0, fw - 1.0)
        ys = np.clip(cy + g * max(4.0, sh), 0.0, fh - 1.0)
        x0 = np.floor(xs).astype(np.intp)
        y0 = np.floor(ys).astype(np.intp)
        x1 = np.minimum(x0 + 1, fw - 1)
        y1 = np.minimum(y0 + 1, fh - 1)
        wx = (xs - x0).astype(np.float32)[None, :]
        wy = (ys - y0).astype(np.float32)[:, None]
        top = img[y0[:, None], x0[None, :]] * (1.0 - wx) + img[y0[:, None], x1[None, :]] * wx
        bot = img[y1[:, None], x0[None, :]] * (1.0 - wx) + img[y1[:, None], x1[None, :]] * wx
        return (top * (1.0 - wy) + bot * wy).astype(np.float32)

    def _descriptor_at(
        self, img: np.ndarray, cx: float, cy: float, base_w: float, base_h: float, scale: float
    ) -> np.ndarray:
        ctx = 1.4
        p16 = self._sample_patch16(img, cx, cy, base_w * ctx * scale, base_h * ctx * scale)
        return _scale_descriptor(p16, self._w2d)

    def init(
        self, img: np.ndarray, cx: float, cy: float, base_w: float, base_h: float, scale: float = 1.0
    ) -> None:
        desc = self._descriptor_at(img, cx, cy, base_w, base_h, scale)
        self._anchor = desc.copy()
        self._model = desc.copy()

    def estimate(
        self, img: np.ndarray, cx: float, cy: float, base_w: float, base_h: float, scale: float
    ) -> tuple[float, float]:
        """Return (scale_multiplier, peak_score). Multiplier is 1.0 when match is weak."""
        if self._model is None or self._anchor is None:
            return 1.0, 0.0
        ctx = 1.4
        raw = np.empty(self._n, dtype=np.float64)
        ref = 0.7 * self._model + 0.3 * self._anchor
        ref_norm = float(np.linalg.norm(ref))
        if ref_norm <= 1e-6:
            return 1.0, 0.0
        ref = ref / ref_norm

        for i, fac in enumerate(self._factors):
            p16 = self._sample_patch16(
                img, cx, cy, base_w * ctx * scale * fac, base_h * ctx * scale * fac
            )
            d = _scale_descriptor(p16, self._w2d)
            raw[i] = float(np.dot(ref, d))

        penalized = raw - self._prior
        peak_idx = int(np.argmax(penalized))
        peak_raw = float(raw[peak_idx])
        if peak_raw < 0.55:
            return 1.0, peak_raw

        offset = 0.0
        if 0 < peak_idx < self._n - 1:
            offset = parabola(
                float(penalized[peak_idx - 1]),
                float(penalized[peak_idx]),
                float(penalized[peak_idx + 1]),
            )
        half = self._n // 2
        step = (peak_idx - half) + offset
        mult = float(self.cfg.scale_step ** step)
        max_r = float(self.cfg.max_step_ratio)
        mult = max(1.0 / max_r, min(max_r, mult))
        # Return peak score scaled so existing ratio thresholds work intuitively.
        return mult, peak_raw * 10.0

    def update(
        self, img: np.ndarray, cx: float, cy: float, base_w: float, base_h: float, scale: float
    ) -> None:
        if self._model is None or self._anchor is None:
            self.init(img, cx, cy, base_w, base_h, scale)
            return
        desc = self._descriptor_at(img, cx, cy, base_w, base_h, scale)
        if float(np.dot(desc, self._anchor)) < 0.50:
            return
        lr = float(self.cfg.learn_rate)
        blended = (1.0 - lr) * self._model + lr * desc
        norm = float(np.linalg.norm(blended))
        if norm > 1e-6:
            self._model = (blended / norm).astype(np.float32)


def measure_extent(
    img: np.ndarray,
    cx: float,
    cy: float,
    w: int,
    h: int,
    min_size: int = 8,
    max_size: int = 256,
) -> tuple[int, int, float, float, float] | None:
    """Measure structured target extent and weighted centroid around (cx, cy)."""
    ww = int(min(max(2 * w, w + 8), max_size * 2))
    hh = int(min(max(2 * h, h + 8), max_size * 2))
    fh, fw = img.shape
    ww = min(ww, fw)
    hh = min(hh, fh)
    if ww < 6 or hh < 6:
        return None
    x0 = max(0, min(fw - ww, int(round(cx - ww / 2))))
    y0 = max(0, min(fh - hh, int(round(cy - hh / 2))))
    win = img[y0 : y0 + hh, x0 : x0 + ww].astype(np.float64)

    border = np.concatenate([win[0, :], win[-1, :], win[:, 0], win[:, -1]])
    bg = float(np.median(border))
    spread = float(border.std())
    need = max(6.0, 3.0 * spread)
    dev = np.abs(win - bg)
    mask = dev > need
    if int(mask.sum()) < 8:
        return None

    cols = mask.sum(axis=0).astype(np.float64)
    rows = mask.sum(axis=1).astype(np.float64)
    xs = np.where(cols >= max(1.0, 0.25 * float(cols.max())))[0]
    ys = np.where(rows >= max(1.0, 0.25 * float(rows.max())))[0]
    if xs.size == 0 or ys.size == 0:
        return None
    mw = int(min(max_size, max(min_size, int(xs[-1] - xs[0] + 1))))
    mh = int(min(max_size, max(min_size, int(ys[-1] - ys[0] + 1))))

    wgt = dev * mask
    wsum = float(wgt.sum())
    if wsum > 1e-6:
        ccx = x0 + float((wgt.sum(axis=0) @ np.arange(ww, dtype=np.float64)) / wsum) + 0.5
        ccy = y0 + float((wgt.sum(axis=1) @ np.arange(hh, dtype=np.float64)) / wsum) + 0.5
    else:
        ccx, ccy = float(cx), float(cy)
    fill = float(mask.sum()) / float(max(1, mw * mh))
    return mw, mh, ccx, ccy, fill
