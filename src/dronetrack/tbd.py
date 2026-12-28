"""ByteTrack 2-stage Hungarian association, calibrated Wald SPRT, and Track-Before-Detect."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .calibration import ConformalCalibrator
from .config import MotionConfig, TBDConfig
from .health import HealthStatus
from .irst import plume_leading_edge
from .motion import IMMFilter
from .spectral import MicroMotionAnalyzer
from .types import Detection, Result, State

__all__ = [
    "TrackLifecycle",
    "linear_sum_assignment",
    "normalized_wasserstein_distance",
    "ManagedTrack",
    "ByteTrackTBD",
]

_LARGE_COST = 1e6


class TrackLifecycle:
    """Lifecycle states for cold-start multi-target tracks."""

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    COASTING = "coasting"
    DORMANT = "dormant"
    LOST = "lost"


def linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact minimum-cost assignment for rectangular matrices in pure NumPy."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost_matrix must be 2-D")
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)

    transposed = n_rows > n_cols
    if transposed:
        cost = cost.T
        n_rows, n_cols = cost.shape

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.intp)
    way = np.zeros(n_cols + 1, dtype=np.intp)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            row_i0 = cost[i0 - 1]
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n_rows, dtype=np.intp)
    col_ind = np.empty(n_rows, dtype=np.intp)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[p[j] - 1] = p[j] - 1
            col_ind[p[j] - 1] = j - 1

    if transposed:
        order = np.argsort(col_ind)
        return col_ind[order], row_ind[order]
    order = np.argsort(row_ind)
    return row_ind[order], col_ind[order]


def _box_iou(
    ax: float, ay: float, aw: float, ah: float, bx: float, by: float, bw: float, bh: float
) -> float:
    x1 = max(ax - aw / 2.0, bx - bw / 2.0)
    y1 = max(ay - ah / 2.0, by - bh / 2.0)
    x2 = min(ax + aw / 2.0, bx + bw / 2.0)
    y2 = min(ay + ah / 2.0, by + bh / 2.0)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 1e-6 else 0.0


def normalized_wasserstein_distance(
    ax: float,
    ay: float,
    aw: float,
    ah: float,
    bx: float,
    by: float,
    bw: float,
    bh: float,
    c: float = 16.0,
) -> float:
    """Normalized Wasserstein Distance (NWD) similarity in (0, 1] for tiny-object boxes.

    Unlike IoU, NWD degrades smoothly when sub-10 px targets jitter by 2-4 pixels.
    """
    w2_sq = (ax - bx) ** 2 + (ay - by) ** 2 + 0.25 * ((aw - bw) ** 2 + (ah - bh) ** 2)
    return float(math.exp(-math.sqrt(max(0.0, w2_sq)) / max(c, 1.0)))


@dataclass
class ManagedTrack:
    """Internal state for one target managed by ByteTrackTBD."""

    track_id: int
    motion: IMMFilter
    cx: float
    cy: float
    w: float
    h: float
    confidence: float
    class_id: int = 0
    lifecycle: str = TrackLifecycle.TENTATIVE
    age: int = 1
    hits: int = 1
    misses: int = 0
    dormant_frames: int = 0
    evidence: float = 0.0
    llr: float = 0.0
    conf_sum: float = 0.0
    birth_cx: float = 0.0
    birth_cy: float = 0.0
    steps: list[float] = field(default_factory=list)
    last_obs_cx: float = 0.0
    last_obs_cy: float = 0.0
    class_posterior: np.ndarray = field(default_factory=lambda: np.array([0.85, 0.15], dtype=np.float64))
    spectral: MicroMotionAnalyzer = field(default_factory=MicroMotionAnalyzer)
    wingbeat_score: float = 0.0
    distractor_hits: int = 0
    elapsed_since_obs: float = 0.0

    def __post_init__(self) -> None:
        self.evidence = self.confidence
        self.conf_sum = self.confidence
        self.birth_cx = self.cx
        self.birth_cy = self.cy
        self.last_obs_cx = self.cx
        self.last_obs_cy = self.cy

    @property
    def mean_confidence(self) -> float:
        return self.conf_sum / max(1, self.hits)

    @property
    def net_displacement(self) -> float:
        return math.hypot(self.cx - self.birth_cx, self.cy - self.birth_cy)


class ByteTrackTBD:
    """Two-stage ByteTrack association with calibrated Wald SPRT, NWD, and STFT micro-motion.

    Key fielded C-UAS safeguards:
    - Always advances unmatched tracks via ``motion.coast(dt)`` (never stalls IMM prediction).
    - NUC/FFC freeze mode propagates covariance without incrementing miss counters.
    - Normalized Wasserstein Distance (NWD) + Mahalanobis association prevents sub-10 px IoU collapse.
    - Competing distractor classes (bird, airplane, helicopter) contribute negative LLR evidence.
    - Optical STFT wing-beat analysis penalizes periodic 2-15 Hz flapping birds.
    - Split Conformal calibrator emits finite-sample coverage class sets alongside calibrated probs.
    - ``DORMANT`` gallery retains lost tracks for 100+ frame occlusion recovery.
    """

    def __init__(
        self,
        tbd_cfg: TBDConfig | None = None,
        motion_cfg: MotionConfig | None = None,
        calibrator: ConformalCalibrator | None = None,
    ):
        self.cfg = tbd_cfg or TBDConfig()
        self.motion_cfg = motion_cfg or MotionConfig()
        self.calibrator = calibrator or ConformalCalibrator(
            temperature=self.cfg.temperature,
            q_class=self.cfg.conformal_q,
        )
        self._tracks: list[ManagedTrack] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    @property
    def tracks(self) -> list[ManagedTrack]:
        return list(self._tracks)

    @property
    def confirmed_tracks(self) -> list[ManagedTrack]:
        return [
            t
            for t in self._tracks
            if t.lifecycle in (TrackLifecycle.CONFIRMED, TrackLifecycle.COASTING)
        ]

    def _det_probs(self, det: Detection) -> np.ndarray:
        if det.class_probs is not None and len(det.class_probs) >= 2:
            raw = np.asarray(det.class_probs, dtype=np.float64)
            return self.calibrator.calibrate_probs(raw)
        p_t = float(np.clip(det.confidence, 0.01, 0.99))
        if det.class_id in self.cfg.target_classes:
            raw = np.array([p_t, 1.0 - p_t], dtype=np.float64)
        else:
            raw = np.array([max(0.02, 1.0 - p_t) * 0.25, p_t], dtype=np.float64)
            raw /= raw.sum()
        return self.calibrator.calibrate_probs(raw)

    def _spawn(self, det: Detection) -> ManagedTrack:
        filt = IMMFilter(self.motion_cfg)
        filt.reset(det.cx, det.cy)
        probs = self._det_probs(det)
        p_drone = float(np.clip(probs[0], 1e-4, 1.0 - 1e-4))
        init_llr = self.cfg.sprt_corr_discount * math.log(p_drone / (1.0 - p_drone))
        tr = ManagedTrack(
            track_id=self._next_id,
            motion=filt,
            cx=float(det.cx),
            cy=float(det.cy),
            w=max(4.0, float(det.w)),
            h=max(4.0, float(det.h)),
            confidence=float(det.confidence),
            class_id=int(det.class_id),
            lifecycle=TrackLifecycle.TENTATIVE,
            llr=init_llr,
            class_posterior=probs,
        )
        self._next_id += 1
        return tr

    def _cost_matrix(
        self, tracks: list[ManagedTrack], dets: list[Detection]
    ) -> np.ndarray:
        n_t, n_d = len(tracks), len(dets)
        cost = np.full((n_t, n_d), _LARGE_COST, dtype=np.float64)
        for i, tr in enumerate(tracks):
            scale = max(24.0, max(tr.w, tr.h))
            # Scale association radius smoothly with covariance / misses (uncapped for long NUC freezes).
            pxx, _, _, pyy = tr.motion.position_covariance()
            cov_r = 3.5 * math.sqrt(max(pxx, pyy, 1.0))
            max_dist = max(
                self.cfg.max_assoc_dist_factor * scale * (1.0 + 0.25 * min(tr.misses, 12)),
                cov_r,
            )
            nwd_c = max(12.0, 0.75 * scale)
            for j, d in enumerate(dets):
                dist = math.hypot(d.cx - tr.cx, d.cy - tr.cy)
                if dist > max_dist:
                    continue
                area_ratio = (d.w * d.h) / max(1.0, tr.w * tr.h)
                if area_ratio < 0.15 or area_ratio > 6.5:
                    continue
                iou = _box_iou(tr.cx, tr.cy, tr.w, tr.h, d.cx, d.cy, d.w, d.h)
                nwd = normalized_wasserstein_distance(
                    tr.cx, tr.cy, tr.w, tr.h, d.cx, d.cy, d.w, d.h, c=nwd_c
                )
                if tr.hits >= 3 and iou < 0.05 and nwd < 0.25:
                    if not tr.motion.gate_allows(
                        d.cx,
                        d.cy,
                        max(tr.w, tr.h),
                        sigma=max(self.motion_cfg.sigma_det * 2.5, 5.0),
                    ):
                        continue
                norm_dist = dist / max(1.0, max_dist)
                # Blend NWD (dominant for tiny boxes) with IoU and normalized center distance.
                cost[i, j] = 0.45 * (1.0 - nwd) + 0.20 * (1.0 - iou) + 0.35 * norm_dist
        return cost

    def _associate(
        self, tracks: list[ManagedTrack], dets: list[Detection]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        cost = self._cost_matrix(tracks, dets)
        r_ind, c_ind = linear_sum_assignment(cost)
        matched: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        for r, c in zip(r_ind, c_ind):
            if cost[r, c] < _LARGE_COST * 0.5:
                matched.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))
        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
        return matched, unmatched_t, unmatched_d

    def _update_matched(
        self,
        tr: ManagedTrack,
        det: Detection,
        dt: float,
        img: np.ndarray | None = None,
        competing_distractors: list[Detection] | None = None,
    ) -> None:
        step = math.hypot(det.cx - tr.last_obs_cx, det.cy - tr.last_obs_cy)
        tr.steps.append(step)
        if len(tr.steps) > 12:
            tr.steps.pop(0)

        sigma = (
            self.motion_cfg.sigma_det
            if det.confidence >= self.cfg.high_conf
            else self.motion_cfg.sigma_match_base
        )
        obs_dt = max(dt, tr.elapsed_since_obs)
        tr.motion.observe(
            det.cx, det.cy, obs_dt, sigma=sigma, is_anchor=(det.confidence >= self.cfg.high_conf)
        )
        tr.elapsed_since_obs = 0.0
        tr.cx = float(det.cx)
        tr.cy = float(det.cy)
        tr.last_obs_cx = float(det.cx)
        tr.last_obs_cy = float(det.cy)
        alpha = self.cfg.size_blend
        tr.w = max(4.0, tr.w + alpha * (float(det.w) - tr.w))
        tr.h = max(4.0, tr.h + alpha * (float(det.h) - tr.h))
        tr.confidence = float(det.confidence)
        tr.hits += 1
        tr.misses = 0
        tr.dormant_frames = 0
        tr.evidence = min(10.0, tr.evidence * 0.92 + float(det.confidence))
        tr.conf_sum += float(det.confidence)

        # Update calibrated class posterior and Wald SPRT log-likelihood ratio.
        probs = self._det_probs(det)
        if tr.class_posterior.shape == probs.shape:
            tr.class_posterior = 0.75 * tr.class_posterior + 0.25 * probs
            tr.class_posterior /= max(float(tr.class_posterior.sum()), 1e-9)
        else:
            tr.class_posterior = probs

        p_drone = float(np.clip(probs[0], 0.02, 0.98))
        # Center neutral detection around high_conf so strong hits accumulate LLR cleanly.
        p_null = max(0.08, min(0.45, self.cfg.high_conf * 0.75))
        step_llr = math.log(p_drone / p_null)

        # Penalize if a competing distractor (bird/airplane/helicopter) overlaps this location.
        if competing_distractors:
            best_dist_conf = 0.0
            for dd in competing_distractors:
                if _box_iou(det.cx, det.cy, det.w, det.h, dd.cx, dd.cy, dd.w, dd.h) >= 0.25 or math.hypot(
                    det.cx - dd.cx, det.cy - dd.cy
                ) <= 0.75 * max(det.w, det.h, 16.0):
                    best_dist_conf = max(best_dist_conf, dd.confidence)
            if best_dist_conf > 0.20:
                tr.distractor_hits += 1
                step_llr -= 2.0 * best_dist_conf

        # Optional optical STFT wing-beat micro-motion discriminator.
        if self.cfg.use_spectral and img is not None:
            tr.spectral.push_frame(img, tr.cx, tr.cy, tr.w, tr.h, dt)
            sf = tr.spectral.analyze()
            tr.wingbeat_score = sf.wingbeat_score
            if sf.samples >= tr.spectral.min_samples and sf.drone_llr != 0.0:
                step_llr += 0.25 * sf.drone_llr

        step_llr = float(np.clip(step_llr, -3.0, 2.5))
        tr.llr = float(np.clip(tr.llr + self.cfg.sprt_corr_discount * step_llr, -12.0, 20.0))

        # Retroactive STFT wing-beat bird veto on confirmed tracks once >= 24 samples accumulate.
        if (
            self.cfg.use_spectral
            and tr.lifecycle == TrackLifecycle.CONFIRMED
            and tr.wingbeat_score >= 0.72
            and tr.llr < 2.0
        ):
            tr.lifecycle = TrackLifecycle.LOST
            return

        if tr.lifecycle == TrackLifecycle.COASTING:
            tr.lifecycle = TrackLifecycle.CONFIRMED
        elif tr.lifecycle == TrackLifecycle.TENTATIVE:
            self._maybe_confirm(tr)

    def _maybe_confirm(self, tr: ManagedTrack) -> None:
        cfg = self.cfg
        if tr.hits < cfg.confirm_min_hits:
            return
        if cfg.use_sprt:
            if tr.llr < cfg.sprt_alert_thresh and tr.evidence < cfg.confirm_score_threshold * 1.35:
                return
        elif tr.evidence < cfg.confirm_score_threshold:
            return

        # Reject if flapping wing-beat detector strongly indicates a bird.
        if cfg.use_spectral and tr.wingbeat_score >= 0.65:
            return

        # Static-clutter hysteresis: require genuine CMC-compensated motion unless
        # multi-frame confidence is high enough for a true hovering drone.
        moving = tr.net_displacement >= cfg.static_disp_min_px
        high_conf_hover = (
            tr.mean_confidence >= cfg.static_override_conf and tr.hits >= cfg.confirm_frames
        )
        if not (moving or high_conf_hover):
            return

        # Kinematic continuity gate: reject erratic teleporting false alarms.
        if len(tr.steps) >= 3:
            med_step = float(np.median(tr.steps))
            max_step = float(np.max(tr.steps))
            if (
                med_step >= 2.0
                and max_step > cfg.max_jerk_ratio * med_step
                and max_step > 2.0 * max(tr.w, tr.h)
            ):
                return

        tr.lifecycle = TrackLifecycle.CONFIRMED

    def _try_revive_dormant(
        self, det: Detection, dormant: list[ManagedTrack], dt: float
    ) -> ManagedTrack | None:
        """Attempt to re-associate a new detection to a recently occluded dormant track."""
        best_tr: ManagedTrack | None = None
        best_dist = float("inf")
        for tr in dormant:
            if tr.lifecycle != TrackLifecycle.DORMANT:
                continue
            elapsed_f = max(1, tr.dormant_frames + tr.misses)
            # Reachable kinematic cone expanding with elapsed occlusion duration.
            max_reach = max(80.0, 6.0 * max(tr.w, tr.h)) + 12.0 * min(elapsed_f, 40)
            dist = math.hypot(det.cx - tr.cx, det.cy - tr.cy)
            if dist > max_reach:
                continue
            area_ratio = (det.w * det.h) / max(1.0, tr.w * tr.h)
            if area_ratio < 0.25 or area_ratio > 4.0:
                continue
            if dist < best_dist:
                best_dist = dist
                best_tr = tr
        if best_tr is not None:
            best_tr.motion.reset(det.cx, det.cy)
            best_tr.lifecycle = TrackLifecycle.CONFIRMED
            self._update_matched(best_tr, det, dt)
        return best_tr

    def update(
        self,
        detections: list[Detection],
        dt: float,
        cam_shift: tuple[float, float] = (0.0, 0.0),
        cam_H: np.ndarray | None = None,
        frame_shape: tuple[int, int] | None = None,
        include_tentative: bool = False,
        img: np.ndarray | None = None,
        frozen: bool = False,
        sensor_health: str = HealthStatus.HEALTHY,
        detector_ran: bool = True,
        freeze_source: str | None = None,
    ) -> list[Result]:
        """Advance all tracks by one frame using ByteTrack 2-stage association + SPRT TBD."""
        cam_dx, cam_dy = float(cam_shift[0]), float(cam_shift[1])
        fh, fw = frame_shape if frame_shape is not None else (0, 0)

        # 1. Compensate all tracks for camera motion and predict forward.
        for tr in self._tracks:
            if cam_H is not None:
                tr.motion.apply_camera_transform(cam_H)
                H = np.asarray(cam_H, dtype=np.float64).reshape(3, 3)
                for attr_x, attr_y in (("birth_cx", "birth_cy"), ("last_obs_cx", "last_obs_cy")):
                    ax, ay = getattr(tr, attr_x), getattr(tr, attr_y)
                    w = H[2, 0] * ax + H[2, 1] * ay + H[2, 2]
                    if abs(w) > 1e-8:
                        setattr(tr, attr_x, float((H[0, 0] * ax + H[0, 1] * ay + H[0, 2]) / w))
                        setattr(tr, attr_y, float((H[1, 0] * ax + H[1, 1] * ay + H[1, 2]) / w))
            elif cam_dx != 0.0 or cam_dy != 0.0:
                tr.motion.shift_position(cam_dx, cam_dy)
                tr.birth_cx += cam_dx
                tr.birth_cy += cam_dy
                tr.last_obs_cx += cam_dx
                tr.last_obs_cy += cam_dy

            if tr.lifecycle == TrackLifecycle.DORMANT:
                tr.dormant_frames += 1
                if tr.dormant_frames > self.cfg.dormant_max_frames:
                    tr.lifecycle = TrackLifecycle.LOST
                continue

            px, py = tr.motion.predict(dt)
            if fw > 0 and fh > 0:
                px = min(max(px, 0.0), float(fw - 1))
                py = min(max(py, 0.0), float(fh - 1))
            tr.cx = float(px)
            tr.cy = float(py)
            tr.elapsed_since_obs += dt
            if detector_ran or tr.lifecycle != TrackLifecycle.TENTATIVE:
                tr.age += 1

        # NUC / shutter freeze path: coast IMM cleanly without incrementing miss deletion counters.
        if frozen:
            for tr in self._tracks:
                if tr.lifecycle in (TrackLifecycle.CONFIRMED, TrackLifecycle.COASTING, TrackLifecycle.TENTATIVE):
                    cx_c, cy_c = tr.motion.coast(dt)
                    if fw > 0 and fh > 0:
                        cx_c = min(max(cx_c, 0.0), float(fw - 1))
                        cy_c = min(max(cy_c, 0.0), float(fh - 1))
                    tr.cx, tr.cy = float(cx_c), float(cy_c)
            return self._emit_results(
                cam_dx, cam_dy, include_tentative, sensor_health, frozen=True, freeze_source=freeze_source
            )

        # Partition target-class detections vs competing distractors (bird/airplane/helicopter).
        target_dets = [d for d in detections if d.class_id in self.cfg.target_classes]
        distractor_dets = [d for d in detections if d.class_id not in self.cfg.target_classes]

        high_dets = [d for d in target_dets if d.confidence >= self.cfg.high_conf]
        low_dets = [
            d for d in target_dets if self.cfg.low_conf <= d.confidence < self.cfg.high_conf
        ]

        active = [
            t
            for t in self._tracks
            if t.lifecycle in (TrackLifecycle.CONFIRMED, TrackLifecycle.COASTING)
        ]
        tentative = [t for t in self._tracks if t.lifecycle == TrackLifecycle.TENTATIVE]
        dormant = [t for t in self._tracks if t.lifecycle == TrackLifecycle.DORMANT]

        # 2. ByteTrack Stage 1: match confirmed/coasting tracks to high-conf detections.
        m1, un_active, un_high = self._associate(active, high_dets)
        for ti, di in m1:
            self._update_matched(active[ti], high_dets[di], dt, img=img, competing_distractors=distractor_dets)

        # 3. ByteTrack Stage 2: recover remaining confirmed/coasting tracks with low-conf detections.
        rem_active = [active[i] for i in un_active]
        m2, un_active2, _ = self._associate(rem_active, low_dets)
        for ti, di in m2:
            self._update_matched(rem_active[ti], low_dets[di], dt, img=img, competing_distractors=distractor_dets)

        # Coast unmatched confirmed tracks (clears _predicted_this_step so IMM keeps advancing!).
        for ti in un_active2:
            tr = rem_active[ti]
            cx_c, cy_c = tr.motion.coast(dt)
            if fw > 0 and fh > 0:
                cx_c = min(max(cx_c, 0.0), float(fw - 1))
                cy_c = min(max(cy_c, 0.0), float(fh - 1))
            tr.cx, tr.cy = float(cx_c), float(cy_c)
            if detector_ran or detections:
                tr.misses += 1
                tr.evidence *= 0.85
                tr.llr = max(-12.0, tr.llr - 0.15)
            # Also check if a distractor cleanly explains this unmatched location.
            for dd in distractor_dets:
                if math.hypot(dd.cx - tr.cx, dd.cy - tr.cy) <= max(20.0, max(tr.w, tr.h)):
                    tr.llr -= 0.5 * dd.confidence
                    break
            if tr.misses > self.cfg.max_coast_frames:
                if self.cfg.dormant_max_frames > 0:
                    tr.lifecycle = TrackLifecycle.DORMANT
                    tr.dormant_frames = 0
                else:
                    tr.lifecycle = TrackLifecycle.LOST
            else:
                tr.lifecycle = TrackLifecycle.COASTING

        # 4. Stage 3: match tentative tracks to remaining high-conf detections.
        rem_high = [high_dets[j] for j in un_high]
        m3, un_tent, un_high2 = self._associate(tentative, rem_high)
        for ti, di in m3:
            self._update_matched(tentative[ti], rem_high[di], dt, img=img, competing_distractors=distractor_dets)

        for ti in un_tent:
            tr = tentative[ti]
            cx_c, cy_c = tr.motion.coast(dt)
            if fw > 0 and fh > 0:
                cx_c = min(max(cx_c, 0.0), float(fw - 1))
                cy_c = min(max(cy_c, 0.0), float(fh - 1))
            tr.cx, tr.cy = float(cx_c), float(cy_c)
            # Only penalize tentative misses on frames where the detector actually ran!
            if detector_ran:
                tr.misses += 1
                tr.evidence *= 0.80
                tr.llr -= 0.35
                if (
                    tr.misses > self.cfg.tentative_max_misses
                    or tr.age > self.cfg.tentative_max_age
                    or tr.llr < self.cfg.sprt_reject_thresh
                ):
                    tr.lifecycle = TrackLifecycle.LOST

        # 5. Revive dormant gallery tracks or spawn new tentative tracks.
        for di in un_high2:
            det = rem_high[di]
            dup = False
            for tr in active:
                if tr.lifecycle in (TrackLifecycle.LOST, TrackLifecycle.DORMANT):
                    continue
                if _box_iou(tr.cx, tr.cy, tr.w, tr.h, det.cx, det.cy, det.w, det.h) > 0.35:
                    dup = True
                    break
            if dup:
                continue
            if dormant and self._try_revive_dormant(det, dormant, dt) is not None:
                continue
            self._tracks.append(self._spawn(det))

        # 6. Prune dead tracks.
        self._tracks = [t for t in self._tracks if t.lifecycle != TrackLifecycle.LOST]

        return self._emit_results(
            cam_dx, cam_dy, include_tentative, sensor_health, img=img, freeze_source=freeze_source
        )

    def _emit_results(
        self,
        cam_dx: float,
        cam_dy: float,
        include_tentative: bool,
        sensor_health: str,
        img: np.ndarray | None = None,
        *,
        frozen: bool = False,
        freeze_source: str | None = None,
    ) -> list[Result]:
        results: list[Result] = []
        for tr in self._tracks:
            if tr.lifecycle == TrackLifecycle.DORMANT:
                continue
            if tr.lifecycle == TrackLifecycle.TENTATIVE and not include_tentative:
                continue
            # A freeze preserves the miss count without supplying a new measurement.
            measured = not frozen and tr.misses == 0
            state = State.TRACKING if tr.lifecycle == TrackLifecycle.CONFIRMED and measured else State.PREDICTED
            c_probs = tuple(float(v) for v in tr.class_posterior)
            c_set = self.calibrator.predict_set(tr.class_posterior)
            out_cx, out_cy = float(tr.cx), float(tr.cy)
            if self.cfg.plume_lead_ratio > 0.0 and img is not None and tr.hits >= 2:
                out_cx, out_cy = plume_leading_edge(
                    img,
                    out_cx,
                    out_cy,
                    tr.w,
                    tr.h,
                    tr.motion.vx,
                    tr.motion.vy,
                    lead_ratio=self.cfg.plume_lead_ratio,
                )
            results.append(
                Result(
                    cx=out_cx,
                    cy=out_cy,
                    w=float(tr.w),
                    h=float(tr.h),
                    state=state,
                    confidence=float(tr.confidence if tr.misses == 0 else tr.confidence * 0.5),
                    quality=float(tr.mean_confidence),
                    has_position=True,
                    w_measured=measured,
                    target_id=tr.track_id,
                    cam_shift=(cam_dx, cam_dy),
                    class_id=tr.class_id,
                    class_probs=c_probs,
                    conformal_set=c_set,
                    sensor_health=sensor_health,
                    freeze_source=freeze_source,
                    covariance_xy=tr.motion.position_covariance(),
                    llr=float(tr.llr),
                    wingbeat_score=float(tr.wingbeat_score),
                )
            )
        return results
