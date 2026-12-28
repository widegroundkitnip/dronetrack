"""Single-target drone tracking engine."""

from __future__ import annotations

import collections
from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from .candidates import contrast_candidates, motion_candidate, template_candidates
from .config import TrackerConfig
from .detector import Detector, load_detector
from .edges import edge_descriptor, edge_similarity
from .gate import Gate, signature, signed_signature
from .gmc import GlobalMotionEstimator
from .health import HealthStatus, SensorHealthMonitor, SensorHealthReport, normalize_radiometric
from .image import as_gray, patch_at, patch_fractional, patch_size, resize
from .motion import IMMFilter, EMAPredictor, make_motion_model
from .ncc import PreparedTemplate, make_spatial_weight, weighted_corr
from .reacquire import GlobalReacquirer
from .scale import ScaleFilter, measure_extent
from .temporal import TemporalFrameBuffer
from .types import Candidate, Detection, Result, State
from .vit_matcher import ViTMatch, ViTTrackMatcher
from .window import model_size, search_side, template_downsample_factor

__all__ = ["Tracker"]

DRIFT_ANCHOR_SLACK = 25.0
DRIFT_ANCHOR_SCALE = 30.0
DRIFT_STEP_SLACK = 8.0
DRIFT_STEP_SCALE = 12.0


@dataclass
class _TrackerSnapshot:
    motion_snap: Any
    scale: float
    aspect: float
    misses: int
    hits: int
    last_pos: tuple[float, float]
    last_sig: float
    drift: float
    last_kind: str
    last_reason: str
    dyn_tpl: PreparedTemplate | None
    anchor_tpl: PreparedTemplate | None
    det_stale: int
    det_used: int
    tframe: int


class Tracker:
    """Single-target visual drone tracker with GMC, weighted NCC, IMM motion, and fDSST scale."""

    def __init__(self, config: TrackerConfig | None = None, detector: Detector | None = None):
        self.cfg = config or TrackerConfig()
        self.gate = Gate(self.cfg.gate)
        self.motion: IMMFilter | EMAPredictor = make_motion_model(self.cfg.motion)
        self.gmc = GlobalMotionEstimator(self.cfg.gmc)
        self._health = SensorHealthMonitor()
        self._last_health = SensorHealthReport(status=HealthStatus.HEALTHY)
        self.scale_filter = ScaleFilter(self.cfg.scale) if self.cfg.scale.method == "fdsst" else None
        self.reacquirer = GlobalReacquirer(self.cfg.reacquire)

        self._detector: Detector | None = detector
        self._temporal_buf: TemporalFrameBuffer | None = (
            TemporalFrameBuffer(
                lag_far=self.cfg.detector.temporal_lag_far,
                lag_near=self.cfg.detector.temporal_lag_near,
                color_order=self.cfg.color_order,
                gmc_cfg=self.cfg.gmc,
            )
            if self.cfg.detector.temporal
            else None
        )
        self._temporal_frame: np.ndarray | None = None
        self._vit: ViTTrackMatcher | None = (
            ViTTrackMatcher(self.cfg.matcher, color_order=self.cfg.color_order)
            if self.cfg.matcher.kind == "vit"
            else None
        )
        self._vit_pending: ViTMatch | None = None
        self._vit_confirm_hits = 0
        self._vit_grid_idx = 0

        # Canonical immutable lock size and single-source scale/aspect state.
        self._tw0 = 0.0
        self._th0 = 0.0
        self._scale = 1.0
        self._aspect = 1.0
        self._tpl_downsample = 1.0

        # Canonical template dimensions and dual-template state.
        self._tmw = 0
        self._tmh = 0
        self._model_w = 0
        self._model_h = 0
        self._weight: np.ndarray | None = None
        self._anchor_tpl: PreparedTemplate | None = None
        self._dyn_tpl: PreparedTemplate | None = None
        self._lock_edge: np.ndarray | None = None
        self._lock_std = 0.0
        self._t_stats: tuple[float, float, float] = (0.0, 0.0, 0.0)

        # BackTrack history ring buffer: (small_roi, x0, y0, cx, cy).
        self._bt_hist: collections.deque[tuple[np.ndarray, int, int, float, float]] = (
            collections.deque(maxlen=max(1, self.cfg.template.backtrack_frames + 1))
        )

        # Frame-to-frame state.
        self._prev: np.ndarray | None = None
        self._misses = 0
        self._hits = 0
        self._last_pos = (0.0, 0.0)
        self._last_sig = 0.0
        self.drift = 1.0
        self._last_kind = ""
        self._last_reason = ""
        self._diff_hist: collections.deque[float] = collections.deque(maxlen=15)
        self._scene_change = False

        # Detector-steering state.
        self._tframe = 0
        self._det_used = 0
        self._det_stale = 0
        self._verify_adopted = 0
        self._verify_refused = 0

    # -------------------------------------------------------------- sizing

    @property
    def _floor(self) -> int:
        return min(int(round(self._tw0)), int(round(self._th0)), self.cfg.scale.min_size)

    @property
    def _w(self) -> int:
        val = self._tw0 * self._scale * math.sqrt(self._aspect)
        return int(round(min(self.cfg.scale.max_size, max(self._floor, val))))

    @property
    def _h(self) -> int:
        val = self._th0 * self._scale / math.sqrt(self._aspect)
        return int(round(min(self.cfg.scale.max_size, max(self._floor, val))))

    @property
    def last_health(self) -> SensorHealthReport:
        return self._last_health

    def _get_detector(self) -> Detector | None:
        if self._detector is None:
            self._detector = load_detector(self.cfg.detector)
        return self._detector

    # --------------------------------------------------------------- lock

    def lock(self, frame, box) -> None:
        """Initialize appearance templates, motion filter, and scale estimator from one frame."""
        img = as_gray(frame, self.cfg.color_order)
        fh, fw = img.shape
        w, h = patch_size(box)
        cx = float(box[0]) + w / 2.0
        cy = float(box[1]) + h / 2.0

        tcfg = self.cfg.template
        ds = template_downsample_factor(w, h, max_size=tcfg.max_size, pad=tcfg.pad_px)
        self._tpl_downsample = ds

        if ds < 0.999:
            raw_w = min(fw, max(w + tcfg.pad_px, int(round(w + tcfg.pad_px))))
            raw_h = min(fh, max(h + tcfg.pad_px, int(round(h + tcfg.pad_px))))
            full_patch = patch_fractional(img, cx, cy, raw_w, raw_h, clamp_border=True)
            mw = max(tcfg.min_size, min(tcfg.max_size, int(round(raw_w * ds))))
            mh = max(tcfg.min_size, min(tcfg.max_size, int(round(raw_h * ds))))
            template = resize(full_patch, mw, mh)
            eff_tw, eff_th = w * ds, h * ds
            self._model_w, self._model_h = raw_w, raw_h
        else:
            mw, mh = model_size(
                w, h, cx, cy, fw, fh, pad=tcfg.pad_px, min_size=tcfg.min_size, max_size=tcfg.max_size
            )
            template = patch_fractional(img, cx, cy, mw, mh, clamp_border=True).copy()
            eff_tw, eff_th = float(w), float(h)
            self._model_w, self._model_h = mw, mh

        self._weight = (
            make_spatial_weight(mw, mh, eff_tw, eff_th, bg_min=tcfg.bg_min_weight)
            if tcfg.weighted_ncc
            else None
        )
        self._anchor_tpl = PreparedTemplate.from_patch(template, self._weight)
        self._dyn_tpl = PreparedTemplate.from_patch(template.copy(), self._weight)
        self._lock_edge = edge_descriptor(template)
        self._lock_std = float(patch_fractional(img, cx, cy, w, h, clamp_border=True).std())
        self._t_stats = (signature(template), float(template.std()), signed_signature(template))

        self._tw0 = float(w)
        self._th0 = float(h)
        self._scale = 1.0
        self._aspect = 1.0
        self._tmw, self._tmh = mw, mh
        self._last_sig = float(self._t_stats[0])
        self._last_pos = (cx, cy)
        self.drift = 1.0

        self.motion.reset(cx, cy)
        self.gmc.reset()
        self.gmc.update(img)
        self._health.reset()
        # Compare the lock frame and updates in the same units, including 16-bit input.
        health_img, _, full_scale = normalize_radiometric(frame, self.cfg.color_order)
        self._last_health = self._health.update(frame, health_img, 1.0 / 30.0, full_scale=full_scale)
        if self._temporal_buf is not None:
            self._temporal_buf.reset()
            self._temporal_frame, _ = self._temporal_buf.push(img, cam_shift=(0.0, 0.0))
        self.reacquirer.reset()
        if self.scale_filter is not None and self.cfg.scale.enabled:
            self.scale_filter.init(img, cx, cy, self._tw0, self._th0, 1.0)

        self._bt_hist.clear()
        self._record_backtrack(img, cx, cy)
        if self._vit is not None:
            self._vit.init(frame, (float(box[0]), float(box[1]), float(w), float(h)))
            self._vit_pending = None
            self._vit_confirm_hits = 0
            self._vit_grid_idx = 0
        self._prev = img.copy()
        self._misses = 0
        self._hits = 0
        self._tframe = 0
        self._det_used = 0
        self._det_stale = 0
        self._verify_adopted = 0
        self._verify_refused = 0
        self._diff_hist.clear()
        self._scene_change = False

    # ----------------------------------------------------------- snapshot

    def snapshot(self) -> _TrackerSnapshot:
        return _TrackerSnapshot(
            motion_snap=self.motion.snapshot(),
            scale=self._scale,
            aspect=self._aspect,
            misses=self._misses,
            hits=self._hits,
            last_pos=self._last_pos,
            last_sig=self._last_sig,
            drift=self.drift,
            last_kind=self._last_kind,
            last_reason=self._last_reason,
            dyn_tpl=self._dyn_tpl,
            anchor_tpl=self._anchor_tpl,
            det_stale=self._det_stale,
            det_used=self._det_used,
            tframe=self._tframe,
        )

    def restore(self, snap: _TrackerSnapshot) -> None:
        self.motion.restore(snap.motion_snap)
        self._scale = snap.scale
        self._aspect = snap.aspect
        self._misses = snap.misses
        self._hits = snap.hits
        self._last_pos = snap.last_pos
        self._last_sig = snap.last_sig
        self.drift = snap.drift
        self._last_kind = snap.last_kind
        self._last_reason = snap.last_reason
        self._dyn_tpl = snap.dyn_tpl
        self._anchor_tpl = snap.anchor_tpl
        self._det_stale = snap.det_stale
        self._det_used = snap.det_used
        self._tframe = snap.tframe

    # ------------------------------------------------------------- update

    def update(self, frame, dt: float, nuc_flag: bool = False) -> Result:
        """Process one video frame and return the updated target state."""
        if self._dyn_tpl is None or self._anchor_tpl is None:
            raise RuntimeError("lock() must be called before update()")

        # A failed load must not advance the frame counter or motion history.
        dcfg = self.cfg.detector
        det = self._get_detector() if dcfg.enabled else None
        img, _, full_scale = normalize_radiometric(frame, self.cfg.color_order)
        health = self._health.update(frame, img, dt, full_scale=full_scale, nuc_flag=nuc_flag)
        self._last_health = health

        # Identical pixels can be a stationary scene. Only a flag confirms a shutter event.
        if health.is_corrupt or nuc_flag:
            fh, fw = img.shape
            cx_c, cy_c = self.motion.coast(dt)
            cx_c = min(max(cx_c, 0.0), float(fw - 1))
            cy_c = min(max(cy_c, 0.0), float(fh - 1))
            result = Result(cx_c, cy_c, float(self._w), float(self._h), State.PREDICTED, 0.0, 0.0)
        else:
            result = self._track_frame(frame, img, dt, det)
        if health.status == HealthStatus.HEALTHY:
            return result
        return replace(result, sensor_health=health.status, freeze_source=health.freeze_source)

    def _track_frame(self, raw_frame, img: np.ndarray, dt: float, det: Detector | None) -> Result:
        fh, fw = img.shape
        dcfg = self.cfg.detector

        # 1. Global Motion Compensation (camera pan/tilt).
        cam_dx, cam_dy, _ = self.gmc.update(img)
        cam_shift = (cam_dx, cam_dy)
        if self._temporal_buf is not None:
            self._temporal_frame, _ = self._temporal_buf.push(img, cam_shift=cam_shift)
        if cam_dx != 0.0 or cam_dy != 0.0:
            self.motion.shift_position(cam_dx, cam_dy)
            self.reacquirer.shift_pending(cam_dx, cam_dy)
            self._last_pos = (self._last_pos[0] + cam_dx, self._last_pos[1] + cam_dy)
            if self._vit_pending is not None:
                vp = self._vit_pending
                self._vit_pending = ViTMatch(
                    vp.cx + cam_dx, vp.cy + cam_dy, vp.w, vp.h, vp.score, vp.raw_score
                )

        # Optional IR scene-change guard.
        self._update_scene_guard(img)

        # 2. Motion prediction (exactly once per frame).
        px, py = self.motion.predict(dt)
        px = min(max(px, self._w / 2.0 + 1.0), fw - self._w / 2.0 - 1.0)
        py = min(max(py, self._h / 2.0 + 1.0), fh - self._h / 2.0 - 1.0)

        # 3. Optional detector-steered path.
        if det is not None and self._tframe % max(1, dcfg.detect_every) == 0:
            self._tframe += 1
            hit = self._detection_step(det, raw_frame, img, px, py, dt, cam_shift)
            if hit is not None:
                self._prev = img
                return hit
        else:
            self._tframe += 1

        # 3b. Zero-shot ViTTrack ONNX matcher branch when configured.
        if self._vit is not None:
            res = self._update_vit(raw_frame, img, px, py, dt, cam_shift)
            self._prev = img
            return res

        # Update dynamic model footprint.
        if self._tpl_downsample >= 0.999:
            self._model_w, self._model_h = model_size(
                self._w,
                self._h,
                px,
                py,
                fw,
                fh,
                pad=self.cfg.template.pad_px,
                min_size=self.cfg.template.min_size,
                max_size=self.cfg.template.max_size,
            )

        radius = self.motion.radius(dt, max(self._w, self._h), self._hits)

        # 4. Candidate ladder: template -> motion -> contrast.
        best: tuple[Candidate, float, str, np.ndarray] | None = None
        for kind in self._ladder():
            for cand in self._produce(kind, img, px, py, radius, cam_shift):
                try:
                    patch = patch_at(img, cand.cx, cand.cy, self._model_w, self._model_h)
                except ValueError:
                    continue

                if not self._bridge_gate_allows(cand, img):
                    continue

                reach = 0.35 * max(self._w, self._h)
                near = math.hypot(cand.cx - px, cand.cy - py) <= reach
                ok, conf, reason = self.gate.check(
                    patch,
                    cand.score,
                    cand.sharpness,
                    cand.kind,
                    cand.ambiguous,
                    psr=cand.psr,
                    near_prediction=near,
                )
                if not ok:
                    self._last_reason = reason
                    continue

                # Non-template candidates must be confirmed by local template refinement
                # (except tiny targets where contrast is primary, which still check reference).
                if cand.kind != "template" and self.cfg.gate.strict_non_template:
                    refined = self._refine(img, cand)
                    if refined is not None:
                        try:
                            r_patch = patch_at(
                                img, refined.cx, refined.cy, self._model_w, self._model_h
                            )
                        except ValueError:
                            r_patch = None
                        if r_patch is not None:
                            ok_r, conf_r, reason_r = self.gate.check(
                                r_patch,
                                refined.score,
                                refined.sharpness,
                                "template",
                                refined.ambiguous,
                                psr=refined.psr,
                                near_prediction=near,
                            )
                            if ok_r:
                                best = (refined, conf_r, reason_r, r_patch)
                                break
                    # On a static camera, a strong localized motion peak near prediction
                    # is genuine target movement (never static noise or pan clutter).
                    cam_static = cam_shift[0] == 0.0 and cam_shift[1] == 0.0
                    if (
                        cand.kind == "motion"
                        and cam_static
                        and near
                        and cand.score >= 0.22
                        and cand.sharpness >= 0.06
                    ):
                        ok_ref, conf_ref, reason_ref = self.gate.check(
                            patch,
                            cand.score,
                            cand.sharpness,
                            cand.kind,
                            cand.ambiguous,
                            reference=self._t_stats,
                            psr=cand.psr,
                            near_prediction=near,
                        )
                        if ok_ref:
                            best = (cand, conf_ref * 0.85, reason_ref, patch)
                            break
                    if cand.kind == "contrast" and (self._w * self._h <= self.cfg.small_area):
                        ok_ref, conf_ref, reason_ref = self.gate.check(
                            patch,
                            cand.score,
                            cand.sharpness,
                            cand.kind,
                            cand.ambiguous,
                            reference=self._t_stats,
                            psr=cand.psr,
                            near_prediction=near,
                        )
                        if ok_ref:
                            best = (cand, conf_ref, reason_ref, patch)
                            break
                    self._last_reason = "non-template-unverified"
                    continue

                best = (cand, conf, reason, patch)
                break
            if best is not None:
                break

        # 5. Wide template arbiter when a non-template candidate won.
        rcfg = self.cfg.reacquire
        if best is not None and rcfg.wide_arbiter and best[0].kind != "template":
            alt = self._wide_template(img, px, py)
            if (
                alt is not None
                and alt.score >= rcfg.wide_arbiter_score
                and alt.score > best[0].score + rcfg.wide_arbiter_margin
            ):
                try:
                    alt_patch = patch_at(img, alt.cx, alt.cy, self._model_w, self._model_h)
                except ValueError:
                    alt_patch = None
                if alt_patch is not None:
                    ok2, conf2, reason2 = self.gate.check(
                        alt_patch,
                        alt.score,
                        alt.sharpness,
                        alt.kind,
                        alt.ambiguous,
                        psr=alt.psr,
                    )
                    if ok2:
                        best = (alt, conf2, reason2, alt_patch)

        # 6. Optional IR scene-change guard.
        coast_guard = False
        if best is not None and self._scene_change:
            reach = self.cfg.scene_reach * max(self._w, self._h)
            if math.hypot(best[0].cx - px, best[0].cy - py) > reach:
                self._last_reason = "scene-change-coast"
                best = None
                coast_guard = True

        if best is None and coast_guard:
            cx_c, cy_c = self.motion.coast(dt)
            self._prev = img
            self._last_kind = "motion"
            return Result(
                cx_c,
                cy_c,
                float(self._w),
                float(self._h),
                State.PREDICTED,
                0.0,
                0.0,
                cam_shift=cam_shift,
            )

        if best is None:
            res = self._handle_miss(img, px, py, dt, cam_shift)
            self._prev = img
            return res

        cand, conf, accepted_reason, patch = best

        # Refine non-template candidates and re-extract patch at the refined center.
        if cand.kind != "template":
            refined = self._refine(img, cand)
            if refined is not None:
                try:
                    patch = patch_at(img, refined.cx, refined.cy, self._model_w, self._model_h)
                    cand = refined
                except ValueError:
                    pass

        # 7. Commit motion update (Dual-R: tight for strong/anchor matches, inflated for weak bridge).
        is_bridge = self.cfg.detector.enabled and self._det_used > 0
        if is_bridge:
            sigma = self.motion.match_sigma_for_psr(cand.psr)
            self.motion.observe(cand.cx, cand.cy, dt, sigma=sigma, is_anchor=False)
        else:
            is_clean = cand.kind == "template" and (cand.psr or 0.0) >= self.cfg.gate.min_psr
            sigma = (
                self.cfg.motion.sigma_det
                if is_clean
                else self.motion.match_sigma_for_psr(cand.psr)
            )
            self.motion.observe(cand.cx, cand.cy, dt, sigma=sigma, is_anchor=is_clean)

        self._misses = 0
        self.reacquirer.reset()
        self._vit_pending = None
        self._vit_confirm_hits = 0
        self._hits += 1
        self._last_kind = cand.kind
        self._last_reason = accepted_reason
        self._last_pos = (float(cand.cx), float(cand.cy))

        # 8. Scale update (1-D fDSST or extent fallback).
        measured = False
        if self.cfg.scale.enabled and self._hits > self.cfg.scale.holdoff:
            measured = self._update_scale(img, cand)

        # 9. Appearance drift metric + Anchor-tethered Dual-Template BackTrack update.
        comp = self._to_canonical(patch)
        sig = float(signature(comp if comp is not None else patch))
        d_anchor = abs(sig - self._t_stats[0])
        d_step = abs(sig - self._last_sig)
        self._last_sig = sig
        self.drift = math.exp(
            -max(0.0, d_anchor - DRIFT_ANCHOR_SLACK) / DRIFT_ANCHOR_SCALE
            - max(0.0, d_step - DRIFT_STEP_SLACK) / DRIFT_STEP_SCALE
        )

        if (
            self.cfg.template.enable_adaptation
            and comp is not None
            and cand.kind == "template"
            and (cand.psr or 0.0) >= self.cfg.template.learn_min_psr
        ):
            self._maybe_adapt_template(comp, cand.cx, cand.cy)

        self._record_backtrack(img, cand.cx, cand.cy)
        self._prev = img

        return Result(
            float(cand.cx),
            float(cand.cy),
            float(self._w),
            float(self._h),
            State.TRACKING,
            float(conf * self.drift),
            float(cand.score),
            w_measured=measured,
            sig=sig,
            psr=cand.psr,
            cam_shift=cam_shift,
        )

    # ------------------------------------------------------------ helpers

    def _ladder(self) -> tuple[str, ...]:
        if self._w * self._h < self.cfg.small_area:
            return ("contrast", "template", "motion")
        return ("template", "motion", "contrast")

    def _produce(
        self,
        kind: str,
        img: np.ndarray,
        px: float,
        py: float,
        radius: int,
        cam_shift: tuple[float, float],
    ) -> list[Candidate]:
        assert self._dyn_tpl is not None and self._anchor_tpl is not None
        if kind == "template":
            side = search_side(self._w, self._h)
            if self._tpl_downsample < 0.999:
                side = max(side, int(round(max(self._tmw, self._tmh) * 2.0)))
            return template_candidates(
                img,
                self._dyn_tpl,
                px,
                py,
                radius,
                window_side=side,
                anchor_template=self._anchor_tpl,
                anchor_blend=self.cfg.template.anchor_blend,
                downsample=self._tpl_downsample,
            )
        if kind == "motion":
            c = motion_candidate(
                img, self._prev, px, py, radius, self._w, self._h, cam_shift=cam_shift
            )
            return [c] if c is not None else []
        if kind == "contrast":
            fh, fw = img.shape
            try:
                win = patch_at(
                    img,
                    min(max(px, 16.0), fw - 17.0),
                    min(max(py, 16.0), fh - 17.0),
                    min(max(self._w * 2, 32), fw - 2),
                    min(max(self._h * 2, 32), fh - 2),
                )
                bg = float(np.median(win))
                spread = float(win.std())
            except ValueError:
                bg = float(np.median(img))
                spread = float(img.std())
            return contrast_candidates(img, px, py, radius, self._w, self._h, bg, spread)
        return []

    def _bridge_gate_allows(self, cand: Candidate, img: np.ndarray) -> bool:
        dcfg = self.cfg.detector
        if not (dcfg.enabled and self._det_used > 0):
            return True
        if self._det_stale > dcfg.bridge_stale_intervals:
            return True

        # Wired Kalman / IMM Mahalanobis innovation gate (replacing dead code).
        if dcfg.use_kalman_bridge and isinstance(self.motion, IMMFilter):
            sigma = self.motion.match_sigma_for_psr(cand.psr)
            if not self.motion.gate_allows(cand.cx, cand.cy, max(self._w, self._h), sigma=sigma):
                self._last_reason = "bridge-mahalanobis"
                return False
            # OCM check: reject low-anchor-correlation backward walks during cruise.
            if self.motion.opposes_momentum(cand.cx, cand.cy):
                try:
                    p = patch_at(img, cand.cx, cand.cy, self._model_w, self._model_h)
                    comp = self._to_canonical(p)
                except ValueError:
                    comp = None
                if (
                    comp is None
                    or self._anchor_tpl is None
                    or weighted_corr(comp, self._anchor_tpl.template, self._anchor_tpl.weight) < 0.65
                ):
                    self._last_reason = "bridge-ocm"
                    return False
            return True

        if dcfg.bridge_max_px > 0.0:
            if math.hypot(cand.cx - self._last_pos[0], cand.cy - self._last_pos[1]) > dcfg.bridge_max_px:
                self._last_reason = "bridge-cap"
                return False
        return True

    def _to_canonical(self, patch: np.ndarray | None) -> np.ndarray | None:
        if patch is None or self._anchor_tpl is None:
            return None
        th, tw = self._anchor_tpl.shape
        ph, pw = patch.shape
        if (ph, pw) == (th, tw):
            return patch.astype(np.float32, copy=False)
        if self._tpl_downsample < 0.999:
            return resize(patch, tw, th)
        ratio = 0.5 * (pw / max(1.0, float(tw)) + ph / max(1.0, float(th)))
        if not 0.5 <= ratio <= 2.0:
            return None
        return resize(patch, tw, th)

    def _record_backtrack(self, img: np.ndarray, cx: float, cy: float) -> None:
        rad = max(24, int(round(1.5 * max(self._model_w, self._model_h))))
        fh, fw = img.shape
        x0 = max(0, int(round(cx - rad)))
        y0 = max(0, int(round(cy - rad)))
        x1 = min(fw, int(round(cx + rad)))
        y1 = min(fh, int(round(cy + rad)))
        if x1 - x0 >= self._tmw and y1 - y0 >= self._tmh:
            self._bt_hist.append((img[y0:y1, x0:x1].copy(), x0, y0, float(cx), float(cy)))

    def _maybe_adapt_template(self, fresh: np.ndarray, cx: float, cy: float) -> None:
        """Anchor-tethered dual-template update with K-frame BackTrack verification."""
        assert self._anchor_tpl is not None and self._dyn_tpl is not None
        tcfg = self.cfg.template

        # 1. Anchor tether forbids unbounded drift away from target appearance.
        anc_corr = weighted_corr(fresh, self._anchor_tpl.template, self._anchor_tpl.weight)
        if anc_corr < tcfg.anchor_min_corr:
            self._verify_refused += 1
            return

        # 2. K-frame BackTrack check rejects self-consistent static background drift.
        if len(self._bt_hist) >= tcfg.backtrack_frames + 1:
            old_roi, ox0, oy0, ocx, ocy = self._bt_hist[0]
            cand_prep = PreparedTemplate.from_patch(fresh, self._weight)
            cands = template_candidates(
                old_roi,
                cand_prep,
                ocx - ox0,
                ocy - oy0,
                max(12, int(round(0.75 * max(self._w, self._h)))),
                downsample=self._tpl_downsample,
            )
            if not cands:
                self._verify_refused += 1
                return
            bt = cands[0]
            tol = max(3.0, 0.25 * min(self._w, self._h))
            bt_err = math.hypot((bt.cx + ox0) - ocx, (bt.cy + oy0) - ocy)
            if bt.score < tcfg.backtrack_min_corr or bt_err > tol:
                self._verify_refused += 1
                return

        a = tcfg.learn_rate_dyn
        blended = self._dyn_tpl.template * (1.0 - a) + fresh.astype(np.float64) * a
        self._dyn_tpl = PreparedTemplate.from_patch(blended, self._weight)
        self._verify_adopted += 1

    def _update_scale(self, img: np.ndarray, cand: Candidate) -> bool:
        scfg = self.cfg.scale
        if self.scale_filter is not None and scfg.method == "fdsst":
            mult, ratio = self.scale_filter.estimate(
                img, cand.cx, cand.cy, self._tw0, self._th0, self._scale
            )
            if ratio >= scfg.min_psr and abs(mult - 1.0) > 1e-4:
                target_scale = self._scale * mult
                lo = scfg.min_size / max(1.0, min(self._tw0, self._th0))
                hi = scfg.max_size / max(1.0, max(self._tw0, self._th0))
                target_scale = min(hi, max(lo, target_scale))
                self._scale += scfg.alpha * (target_scale - self._scale)
            if cand.kind == "template" and (cand.psr or 0.0) >= self.cfg.template.learn_min_psr:
                self.scale_filter.update(img, cand.cx, cand.cy, self._tw0, self._th0, self._scale)
            return ratio >= scfg.min_psr

        got = measure_extent(
            img, cand.cx, cand.cy, self._w, self._h, scfg.min_size, scfg.max_size
        )
        if got is None:
            return False
        mw, mh, _, _, fill = got
        if fill < 0.25:
            return False
        # Symmetric scale estimate across both axes.
        sc_w = mw / max(1.0, self._tw0 * math.sqrt(self._aspect))
        sc_h = mh / max(1.0, self._th0 / math.sqrt(self._aspect))
        target_scale = 0.5 * (sc_w + sc_h)
        lo = scfg.min_size / max(1.0, min(self._tw0, self._th0))
        hi = scfg.max_size / max(1.0, max(self._tw0, self._th0))
        target_scale = min(hi, max(lo, target_scale))
        self._scale += scfg.alpha * (target_scale - self._scale)
        return True

    def _refine(self, img: np.ndarray, cand: Candidate) -> Candidate | None:
        if self._dyn_tpl is None:
            return None
        found = template_candidates(
            img,
            self._dyn_tpl,
            cand.cx,
            cand.cy,
            radius=max(4, int(round(0.25 * max(self._w, self._h)))),
            downsample=self._tpl_downsample,
        )
        if not found or found[0].score < self.cfg.gate.min_refine_score:
            return None
        return found[0]

    def _wide_template(self, img: np.ndarray, px: float, py: float) -> Candidate | None:
        if self._anchor_tpl is None:
            return None
        rad = max(200, int(round(3.0 * max(self._w, self._h))))
        found = template_candidates(
            img, self._anchor_tpl, px, py, rad, downsample=self._tpl_downsample
        )
        return found[0] if found else None

    def _update_scene_guard(self, img: np.ndarray) -> None:
        self._scene_change = False
        if (
            self.cfg.scene_guard
            and self._lock_std < self.cfg.scene_max_std
            and self._prev is not None
            and self._prev.shape == img.shape
        ):
            d = np.abs(img[::4, ::4] - self._prev[::4, ::4])
            md = float(np.median(d))
            if len(self._diff_hist) >= 5:
                base = float(np.median(np.array(self._diff_hist)))
                self._scene_change = md > max(
                    self.cfg.scene_floor, self.cfg.scene_ratio * max(base, 0.5)
                )
            self._diff_hist.append(md)

    def _handle_miss(
        self,
        img: np.ndarray,
        px: float,
        py: float,
        dt: float,
        cam_shift: tuple[float, float],
    ) -> Result:
        self._misses += 1
        rcfg = self.cfg.reacquire

        # Coast for coast_frames while advancing the motion filter cleanly.
        if self._misses <= rcfg.coast_frames:
            cx_c, cy_c = self.motion.coast(dt)
            fh, fw = img.shape
            cx_c = min(max(cx_c, 0.0), float(fw - 1))
            cy_c = min(max(cy_c, 0.0), float(fh - 1))
            return Result(
                cx_c,
                cy_c,
                float(self._w),
                float(self._h),
                State.PREDICTED,
                0.0,
                0.0,
                cam_shift=cam_shift,
            )

        # Past coast horizon: attempt full-frame global re-acquisition.
        assert self._dyn_tpl is not None and self._anchor_tpl is not None
        recovered = self.reacquirer.step(
            img=img,
            prev=self._prev,
            pred_cx=px,
            pred_cy=py,
            cam_shift=cam_shift,
            gate=self.gate,
            dyn_tpl=self._dyn_tpl,
            anchor_tpl=self._anchor_tpl,
            lock_edge=self._lock_edge,
            target_w=self._w,
            target_h=self._h,
            model_w=self._model_w,
            model_h=self._model_h,
            reference=self._t_stats,
            downsample=self._tpl_downsample,
            misses=self._misses,
        )

        if recovered is not None:
            cand, conf, patch = recovered
            # Clean full reset on reacquisition (clears velocity spikes & stale state).
            self.motion.reset(cand.cx, cand.cy)
            self._misses = 0
            self._hits += 1
            self._last_pos = (float(cand.cx), float(cand.cy))
            self._last_kind = cand.kind
            self._last_reason = "reacquired"
            self._bt_hist.clear()
            self._record_backtrack(img, cand.cx, cand.cy)
            return Result(
                float(cand.cx),
                float(cand.cy),
                float(self._w),
                float(self._h),
                State.TRACKING,
                float(conf),
                float(cand.score),
                psr=cand.psr,
                cam_shift=cam_shift,
            )

        if self._misses == rcfg.coast_frames + 1:
            self.motion.reset_velocity()

        state = State.LOST if self._misses > rcfg.max_misses else State.UNAVAILABLE
        return Result(
            float(px),
            float(py),
            float(self._w),
            float(self._h),
            state,
            0.0,
            0.0,
            has_position=False,
            cam_shift=cam_shift,
        )

    def _detection_step(
        self,
        det: Detector,
        raw_frame,
        img: np.ndarray,
        px: float,
        py: float,
        dt: float,
        cam_shift: tuple[float, float],
    ) -> Result | None:
        if self._dyn_tpl is None or self._anchor_tpl is None:
            return None
        dcfg = self.cfg.detector
        floor = dcfg.conf_track if self._det_used > 0 else dcfg.conf
        if dcfg.temporal and self._temporal_frame is not None:
            boxes = det.detect(
                self._temporal_frame, topk=dcfg.topk, conf=floor, color_order="bgr"
            )
        else:
            det_in = img if dcfg.grayscale else raw_frame
            boxes = det.detect(
                det_in, topk=dcfg.topk, conf=floor, color_order=self.cfg.color_order
            )
        if not boxes:
            self._det_stale += 1
            return None

        fh, fw = img.shape
        is_lost = self._misses > self.cfg.reacquire.coast_frames
        if is_lost:
            # When track is lost, allow confident detections anywhere in the frame to re-acquire.
            max_jump = math.hypot(fw, fh)
            min_conf = dcfg.conf
        else:
            stale = max(1, self._det_stale)
            max_jump = (
                max(60.0, dcfg.jump_ratio * max(self._w, self._h) * max(1, dcfg.detect_every)) * stale
            )
            max_jump = min(max_jump, 0.5 * min(fh, fw))
            min_conf = floor
        chosen: Detection | None = None
        best_dist = float("inf")
        for b in boxes:
            if b.confidence < min_conf:
                continue
            d = math.hypot(b.cx - px, b.cy - py)
            if d <= max_jump and d < best_dist:
                best_dist = d
                chosen = b

        if chosen is None:
            self._det_stale += 1
            return None

        # Single-source scale & aspect update (no double-counting against _tw0/_th0).
        a_box = dcfg.box_blend
        det_scale = math.sqrt((chosen.w * chosen.h) / max(1.0, self._tw0 * self._th0))
        det_aspect = (chosen.w / max(1.0, chosen.h)) / max(1e-3, self._tw0 / max(1.0, self._th0))
        scfg = self.cfg.scale
        lo = scfg.min_size / max(1.0, min(self._tw0, self._th0))
        hi = scfg.max_size / max(1.0, max(self._tw0, self._th0))
        det_scale = min(hi, max(lo, det_scale))
        det_aspect = min(3.0, max(1.0 / 3.0, det_aspect))
        self._scale += a_box * (det_scale - self._scale)
        self._aspect += a_box * (det_aspect - self._aspect)

        if is_lost:
            self.motion.reset(chosen.cx, chosen.cy)
        else:
            # Anchor observation triggers OC-SORT ORU if recovering from a detector gap.
            self.motion.observe(
                chosen.cx, chosen.cy, dt, sigma=self.cfg.motion.sigma_det, is_anchor=True
            )
        self._misses = 0
        self.reacquirer.reset()
        self._vit_pending = None
        self._vit_confirm_hits = 0
        self._hits += 1
        self._det_used += 1
        self._det_stale = 0
        self._last_pos = (float(chosen.cx), float(chosen.cy))
        self._last_kind = "detector"
        self._last_reason = "detector"

        # Update dynamic (and high-confidence anchor) templates using resized canonical patch.
        try:
            mw, mh = model_size(
                self._w,
                self._h,
                chosen.cx,
                chosen.cy,
                fw,
                fh,
                pad=self.cfg.template.pad_px,
                min_size=self.cfg.template.min_size,
                max_size=self.cfg.template.max_size,
            )
            patch = patch_fractional(img, chosen.cx, chosen.cy, mw, mh, clamp_border=True)
            fresh = self._to_canonical(patch)
        except ValueError:
            fresh = None

        tcfg = self.cfg.template
        if fresh is not None:
            lr_d = tcfg.learn_rate_det
            dyn_blend = self._dyn_tpl.template * (1.0 - lr_d) + fresh.astype(np.float64) * lr_d
            self._dyn_tpl = PreparedTemplate.from_patch(dyn_blend, self._weight)
            if chosen.confidence >= tcfg.anchor_update_min_conf:
                lr_a = tcfg.learn_rate_anc
                anc_blend = self._anchor_tpl.template * (1.0 - lr_a) + fresh.astype(np.float64) * lr_a
                self._anchor_tpl = PreparedTemplate.from_patch(anc_blend, self._weight)
                self._t_stats = (
                    signature(anc_blend),
                    float(anc_blend.std()),
                    signed_signature(anc_blend),
                )
            if self.scale_filter is not None and self.cfg.scale.enabled:
                self.scale_filter.update(
                    img, chosen.cx, chosen.cy, self._tw0, self._th0, self._scale
                )

        self._record_backtrack(img, chosen.cx, chosen.cy)
        return Result(
            float(chosen.cx),
            float(chosen.cy),
            float(self._w),
            float(self._h),
            State.TRACKING,
            float(chosen.confidence),
            float(chosen.confidence),
            w_measured=True,
            cam_shift=cam_shift,
        )

    # ------------------------------------------------------- ViTTrack path

    def _blend_box_size(self, bw: float, bh: float, alpha: float) -> None:
        scfg = self.cfg.scale
        det_scale = math.sqrt((bw * bh) / max(1.0, self._tw0 * self._th0))
        det_aspect = (bw / max(1.0, bh)) / max(1e-3, self._tw0 / max(1.0, self._th0))
        lo = scfg.min_size / max(1.0, min(self._tw0, self._th0))
        hi = scfg.max_size / max(1.0, max(self._tw0, self._th0))
        det_scale = min(hi, max(lo, det_scale))
        det_aspect = min(3.5, max(1.0 / 3.5, det_aspect))
        self._scale += alpha * (det_scale - self._scale)
        self._aspect += alpha * (det_aspect - self._aspect)

    def _update_vit(
        self,
        raw_frame,
        img: np.ndarray,
        px: float,
        py: float,
        dt: float,
        cam_shift: tuple[float, float],
    ) -> Result:
        assert self._vit is not None
        mcfg = self.cfg.matcher
        fh, fw = img.shape

        # If currently lost past coast horizon, run ViTTrack global re-acquisition directly.
        if self._misses > self.cfg.reacquire.coast_frames:
            return self._vit_handle_miss(raw_frame, img, px, py, dt, cam_shift)

        pred_m = self._vit.track(raw_frame, px, py, float(self._w), float(self._h))
        # Clamp center within frame bounds.
        cx = min(max(pred_m.cx, 0.0), float(fw - 1))
        cy = min(max(pred_m.cy, 0.0), float(fh - 1))

        # Calibrated acceptance on raw_score (Hanning already ranked the 16x16 grid).
        accepted = False
        strong = pred_m.raw_score >= mcfg.accept_score
        if strong:
            accepted = True
        elif pred_m.raw_score >= mcfg.weak_score:
            dist = math.hypot(cx - px, cy - py)
            near_lim = max(28.0, 0.85 * max(self._w, self._h))
            area_ratio = (pred_m.w * pred_m.h) / max(1.0, float(self._w * self._h))
            if dist <= near_lim and 0.45 <= area_ratio <= 2.2:
                accepted = True

        # Optional bridge gate when detector-steered.
        if accepted and self.cfg.detector.enabled and self._det_used > 0:
            if self._det_stale <= self.cfg.detector.bridge_stale_intervals:
                if not self.motion.gate_allows(
                    cx, cy, max(self._w, self._h), sigma=self.cfg.motion.sigma_match_base
                ):
                    accepted = False

        if not accepted:
            self._last_reason = "vit-low-score"
            return self._vit_handle_miss(raw_frame, img, px, py, dt, cam_shift)

        is_bridge = self.cfg.detector.enabled and self._det_used > 0
        sigma = (
            self.cfg.motion.sigma_det
            if (strong and not is_bridge)
            else self.cfg.motion.sigma_match_base * (1.0 if strong else 2.5)
        )
        self.motion.observe(cx, cy, dt, sigma=sigma, is_anchor=(strong and not is_bridge))

        if self.cfg.scale.enabled and strong:
            self._blend_box_size(pred_m.w, pred_m.h, mcfg.size_blend)

        self._misses = 0
        self._vit_pending = None
        self._vit_confirm_hits = 0
        self._hits += 1
        self._last_pos = (cx, cy)
        self._last_kind = "vit"
        self._last_reason = "ok" if strong else "ok-weak"
        return Result(
            cx,
            cy,
            float(self._w),
            float(self._h),
            State.TRACKING,
            float(np.clip(pred_m.raw_score, 0.0, 1.0)),
            float(pred_m.raw_score),
            w_measured=self.cfg.scale.enabled and strong,
            cam_shift=cam_shift,
        )

    def _vit_handle_miss(
        self,
        raw_frame,
        img: np.ndarray,
        px: float,
        py: float,
        dt: float,
        cam_shift: tuple[float, float],
    ) -> Result:
        assert self._vit is not None
        from .candidates import motion_saliency_proposals

        self._misses += 1
        rcfg = self.cfg.reacquire
        mcfg = self.cfg.matcher
        fh, fw = img.shape

        if self._misses <= rcfg.coast_frames:
            cx_c, cy_c = self.motion.coast(dt)
            cx_c = min(max(cx_c, 0.0), float(fw - 1))
            cy_c = min(max(cy_c, 0.0), float(fh - 1))
            return Result(
                cx_c,
                cy_c,
                float(self._w),
                float(self._h),
                State.PREDICTED,
                0.0,
                0.0,
                cam_shift=cam_shift,
            )

        # Stage 3: confirm pending candidate around its GMC-shifted location.
        if self._vit_pending is not None:
            cand = self._vit.track(
                raw_frame,
                self._vit_pending.cx,
                self._vit_pending.cy,
                float(self._w),
                float(self._h),
                use_hanning=False,
            )
            if cand.raw_score >= mcfg.reacquire_score:
                self._vit_confirm_hits += 1
                self._vit_pending = cand
                if self._vit_confirm_hits >= rcfg.confirm_frames:
                    return self._vit_commit_reacquire(cand, cam_shift)
            else:
                self._vit_pending = None
                self._vit_confirm_hits = 0

        # Stage 1+2: evaluate proposals at native 2x template scale ratio so small
        # targets are never shrunk inside the 256x256 search input.
        native_crop = max(
            int(round(mcfg.min_search_crop)),
            int(math.ceil(math.sqrt(max(1.0, float(self._w * self._h))) * mcfg.search_factor)),
        )
        centers: list[tuple[float, float]] = [(px, py)]
        if rcfg.global_reacquire:
            for mcx, mcy, _ in motion_saliency_proposals(
                img,
                self._prev,
                float(self._w),
                float(self._h),
                cam_shift=cam_shift,
                downsample=rcfg.coarse_downsample,
                topk=rcfg.motion_saliency_topk,
            ):
                centers.append((mcx, mcy))

            # Full-frame covering grid tiles at matched scale (up to 4 tiles/frame).
            step = max(96, int(round(native_crop * 0.80)))
            xs = list(range(step // 2, max(step // 2 + 1, fw), step))
            ys = list(range(step // 2, max(step // 2 + 1, fh), step))
            n_grid = len(xs) * len(ys)
            for _ in range(min(4, n_grid)):
                idx = self._vit_grid_idx % n_grid
                self._vit_grid_idx += 1
                centers.append((float(xs[idx % len(xs)]), float(ys[idx // len(xs)])))

        scored = self._vit.score_proposals(
            raw_frame, centers, float(self._w), float(self._h), crop_override=native_crop
        )
        if scored and scored[0].raw_score >= mcfg.reacquire_score:
            best = scored[0]
            if rcfg.confirm_frames <= 1:
                return self._vit_commit_reacquire(best, cam_shift)
            self._vit_pending = best
            self._vit_confirm_hits = 1

        if self._misses == rcfg.coast_frames + 1:
            self.motion.reset_velocity()

        state = State.LOST if self._misses > rcfg.max_misses else State.UNAVAILABLE
        return Result(
            float(px),
            float(py),
            float(self._w),
            float(self._h),
            state,
            0.0,
            0.0,
            has_position=False,
            cam_shift=cam_shift,
        )

    def _vit_commit_reacquire(self, cand: ViTMatch, cam_shift: tuple[float, float]) -> Result:
        self.motion.reset(cand.cx, cand.cy)
        if self.cfg.scale.enabled:
            self._blend_box_size(cand.w, cand.h, self.cfg.matcher.size_blend)
        self._misses = 0
        self._vit_pending = None
        self._vit_confirm_hits = 0
        self._hits += 1
        self._last_pos = (float(cand.cx), float(cand.cy))
        self._last_kind = "vit"
        self._last_reason = "reacquired"
        return Result(
            float(cand.cx),
            float(cand.cy),
            float(self._w),
            float(self._h),
            State.TRACKING,
            float(np.clip(cand.raw_score, 0.0, 1.0)),
            float(cand.raw_score),
            w_measured=self.cfg.scale.enabled,
            cam_shift=cam_shift,
        )
