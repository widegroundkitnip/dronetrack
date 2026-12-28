"""Acceptance gate: score, PSR, appearance reference, and patch structure."""

from __future__ import annotations

import numpy as np

from .config import GateConfig

__all__ = ["structure", "signature", "signed_signature", "Gate"]


def signature(patch: np.ndarray) -> float:
    """Mean intensity of the brighter half of a patch."""
    flat = np.asarray(patch, dtype=np.float64).ravel()
    if flat.size == 0:
        return 0.0
    k = max(1, flat.size // 2)
    return float(np.partition(flat, flat.size - k)[flat.size - k :].mean())


def signed_signature(patch: np.ndarray) -> float:
    """Center mean minus surrounding ring mean (polarity-aware contrast)."""
    p = np.asarray(patch, dtype=np.float64)
    h, w = p.shape
    if h < 5 or w < 5:
        return 0.0
    ch, cw = max(1, int(h * 0.3)), max(1, int(w * 0.3))
    centre = p[ch : h - ch, cw : w - cw]
    if centre.size == 0 or centre.size == p.size:
        return 0.0
    c_sum = float(centre.sum())
    r_sum = float(p.sum()) - c_sum
    r_count = p.size - centre.size
    return float(c_sum / centre.size - r_sum / r_count)


def structure(patch: np.ndarray) -> tuple[float, float]:
    """Return (variance, mean gradient magnitude) of a patch."""
    p = np.asarray(patch, dtype=np.float64)
    var = float(p.var())
    if p.shape[0] > 1 and p.shape[1] > 1:
        gx = float(np.abs(np.diff(p, axis=1)).mean())
        gy = float(np.abs(np.diff(p, axis=0)).mean())
        grad = 0.5 * (gx + gy)
    else:
        grad = 0.0
    return var, grad


class Gate:
    """Validates candidate observations before updating tracker state."""

    def __init__(self, cfg: GateConfig | None = None):
        self.cfg = cfg or GateConfig()
        self.min_score = {
            "template": self.cfg.min_score_template,
            "motion": self.cfg.min_score_motion,
            "contrast": self.cfg.min_score_contrast,
        }

    def check(
        self,
        patch: np.ndarray,
        score: float,
        sharpness: float,
        kind: str = "template",
        ambiguous: bool = False,
        reference: tuple[float, ...] | None = None,
        psr: float | None = None,
        step_floor: float = 0.0,
        near_prediction: bool = False,
    ) -> tuple[bool, float, str]:
        """Return (accepted, confidence, reason).

        Passing psr=None skips PSR gating explicitly; passing psr=0.0 enforces it
        so flat/degenerate surfaces are never silently accepted.
        """
        c = self.cfg

        if kind == "contrast" and step_floor and sharpness < step_floor:
            return False, 0.0, "low-contrast-step"

        floor = self.min_score.get(kind, c.min_score_template)
        if score < floor:
            return False, 0.0, "weak-peak"
        if score > c.max_score:
            return False, 0.0, "degenerate-peak"
        if sharpness < c.min_sharpness:
            return False, 0.0, "plateau"

        weak_psr = False
        strong = False
        if kind == "template" and psr is not None and psr < c.min_psr:
            if score >= c.strong_score and psr > 0.0:
                strong = True
            elif near_prediction and psr >= c.min_psr_weak:
                weak_psr = True
            else:
                return False, 0.0, "low-template-psr"

        if reference is not None:
            t_mean, t_std = reference[0], reference[1]
            tol = max(c.brightness_tolerance, 0.8 * t_std)
            if abs(signature(patch) - t_mean) > tol:
                return False, 0.0, "brightness"
            if kind == "template" and len(reference) > 2:
                t_signed = float(reference[2])
                if abs(t_signed) >= c.min_signed_contrast:
                    s_tol = max(tol, 0.6 * abs(t_signed))
                    if abs(signed_signature(patch) - t_signed) > s_tol:
                        return False, 0.0, "polarity"

        var, grad = structure(patch)
        if kind == "template":
            if var < c.min_variance:
                return False, 0.0, "flat-variance"
            if grad < c.min_gradient:
                return False, 0.0, "flat-gradient"

        peak = (score - floor) / max(1e-9, 1.0 - floor)
        body = min(1.0, var / (4.0 * c.min_variance))
        conf = float(np.clip(0.6 * peak + 0.4 * body, 0.0, 1.0))
        if ambiguous:
            conf *= 0.6
        if weak_psr and psr is not None:
            conf *= float(np.clip(psr / max(1e-9, c.min_psr), 0.0, 1.0))
        if strong:
            return True, conf, "ok-strong-score"
        return True, conf, "ok" if not weak_psr else "ok-weak-psr"
