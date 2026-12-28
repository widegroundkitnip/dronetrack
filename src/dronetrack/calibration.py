"""Post-hoc temperature scaling and split conformal prediction for C-UAS assurance."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

__all__ = [
    "expected_calibration_error",
    "ConformalCalibrator",
]


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    z = logits - np.max(logits, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(np.sum(e, axis=axis, keepdims=True), 1e-12)


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> float:
    """Compute top-1 Expected Calibration Error (ECE) on multi-class probabilities."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.intp)
    if p.ndim == 1:
        conf = np.where(p >= 0.5, p, 1.0 - p)
        pred = (p >= 0.5).astype(np.intp)
    else:
        pred = np.argmax(p, axis=-1)
        conf = np.max(p, axis=-1)
    acc = (pred == y).astype(np.float64)
    n = y.size
    if n == 0:
        return 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


@dataclass
class ConformalCalibrator:
    """Temperature scaling + Split Conformal Prediction for class sets and box intervals.

    Produces finite-sample distribution-free coverage guarantees:
    - ``predict_set(probs)`` emits all plausible classes at error level ``alpha``
      (e.g. ``(0, 1)`` = ``{drone, bird}`` on ambiguous distant targets vs ``(0,)``
      for high-certainty drone locks).
    - ``box_interval(box)`` expands a bounding box by the conformalized residual
      quantile ``q_box`` (in normalized target-size units).
    """

    temperature: float = 1.0
    q_class: float = 0.90
    q_box_rel: float = 0.25
    alpha: float = 0.05

    def calibrate_probs(self, probs: np.ndarray) -> np.ndarray:
        """Apply temperature scaling in log-probability space."""
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        t = max(0.05, float(self.temperature))
        if p.ndim == 1 and p.size == 1:
            logit = math.log(float(p[0]) / (1.0 - float(p[0]))) / t
            return np.array([1.0 / (1.0 + math.exp(-logit))], dtype=np.float64)
        logits = np.log(p) / t
        return _softmax(logits, axis=-1)

    def fit_temperature(self, cal_probs: np.ndarray, cal_labels: np.ndarray) -> float:
        """Optimize scalar temperature T minimizing negative log-likelihood on calibration data."""
        p = np.clip(np.asarray(cal_probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        y = np.asarray(cal_labels, dtype=np.intp)
        if y.size == 0:
            return self.temperature
        log_p = np.log(p)

        def nll(temp: float) -> float:
            q = _softmax(log_p / temp, axis=-1)
            return float(-np.mean(np.log(np.clip(q[np.arange(y.size), y], 1e-9, 1.0))))

        # 1-D golden-section search on T in [0.25, 6.0].
        a, b = 0.25, 6.0
        gr = (math.sqrt(5.0) - 1.0) * 0.5
        c = b - gr * (b - a)
        d = a + gr * (b - a)
        fc, fd = nll(c), nll(d)
        for _ in range(28):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - gr * (b - a)
                fc = nll(c)
            else:
                a, c, fc = c, d, fd
                d = a + gr * (b - a)
                fd = nll(d)
        self.temperature = float(0.5 * (a + b))
        return self.temperature

    def fit_conformal(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        alpha: float | None = None,
    ) -> float:
        """Compute finite-sample split conformal quantile q_hat = Quantile(1 - p_true)."""
        if alpha is not None:
            self.alpha = float(alpha)
        y = np.asarray(cal_labels, dtype=np.intp)
        n = y.size
        if n == 0:
            return self.q_class
        cal_p = self.calibrate_probs(cal_probs)
        scores = 1.0 - cal_p[np.arange(n), y]
        level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / float(n))
        self.q_class = float(np.quantile(scores, level, method="higher"))
        return self.q_class

    def predict_set(self, probs: np.ndarray | tuple[float, ...]) -> tuple[int, ...]:
        """Return calibrated conformal class prediction set C(x) sorted by probability."""
        p = self.calibrate_probs(np.asarray(probs, dtype=np.float64))
        thr = 1.0 - self.q_class
        order = np.argsort(-p)
        selected = [int(i) for i in order if float(p[i]) >= thr]
        if not selected:
            selected = [int(order[0])]
        return tuple(selected)

    def fit_box_conformal(
        self,
        pred_boxes: np.ndarray,
        gt_boxes: np.ndarray,
        alpha: float | None = None,
    ) -> float:
        """Compute conformalized relative box-edge margin quantile across (x,y,w,h) boxes."""
        if alpha is not None:
            self.alpha = float(alpha)
        pb = np.asarray(pred_boxes, dtype=np.float64)
        gb = np.asarray(gt_boxes, dtype=np.float64)
        n = pb.shape[0]
        if n == 0:
            return self.q_box_rel
        scales = np.maximum(np.maximum(pb[:, 2], pb[:, 3]), 4.0)
        dx1 = np.abs(pb[:, 0] - gb[:, 0]) / scales
        dy1 = np.abs(pb[:, 1] - gb[:, 1]) / scales
        dx2 = np.abs((pb[:, 0] + pb[:, 2]) - (gb[:, 0] + gb[:, 2])) / scales
        dy2 = np.abs((pb[:, 1] + pb[:, 3]) - (gb[:, 1] + gb[:, 3])) / scales
        res = np.maximum(np.maximum(dx1, dy1), np.maximum(dx2, dy2))
        level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / float(n))
        self.q_box_rel = float(np.quantile(res, level, method="higher"))
        return self.q_box_rel

    def box_interval(
        self, box: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        """Return conformalized outer bounding box (x, y, w, h) covering GT at 1 - alpha."""
        x, y, w, h = (float(v) for v in box)
        pad = self.q_box_rel * max(w, h, 4.0)
        return (x - pad, y - pad, w + 2.0 * pad, h + 2.0 * pad)
