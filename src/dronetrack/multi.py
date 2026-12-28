"""Multi-target tracking with manual lock rollback and hybrid cold-start ByteTrack+SPRT."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from .config import TrackerConfig
from .detector import Detector, load_detector
from .gmc import GlobalMotionEstimator
from .health import HealthStatus, SensorHealthMonitor, SensorHealthReport, normalize_radiometric
from .tbd import ByteTrackTBD
from .temporal import TemporalFrameBuffer
from .tracker import Tracker
from .types import Detection, Result, State

__all__ = ["MultiTracker"]


class MultiTracker:
    """Multi-target drone tracker supporting both locked-box and hybrid cold-start N-target modes.

    - **Locked-box mode** (:meth:`lock` + :meth:`update`): tracks manually initialized
      bounding boxes with full state snapshot/rollback on overlap suppression.
    - **Cold-start N-target mode** (:meth:`step`): shares one ``SensorHealthMonitor``,
      one tiered ``GlobalMotionEstimator`` (with active-track mask exclusion), one
      ``TemporalFrameBuffer``, and one detector pass (supporting adaptive foveated ROIs)
      across all targets, feeding ``ByteTrackTBD`` (Wald SPRT + NWD + STFT wing-beat +
      conformal sets). When ``detect_every > 1`` and ``enable_visual_bridge=True``,
      bridges confirmed tracks visually on intermediate frames with per-track matchers.
    """

    def __init__(
        self,
        config: TrackerConfig | None = None,
        overlap_fraction: float = 0.6,
        detector: Detector | None = None,
        enable_visual_bridge: bool = False,
        foveated_rois: bool = False,
    ):
        self.cfg = config or TrackerConfig()
        self.overlap_fraction = float(overlap_fraction)
        self.enable_visual_bridge = bool(enable_visual_bridge)
        self.foveated_rois = bool(foveated_rois)
        self._trackers: list[Tracker] = []
        self._ids: list[int] = []

        # Cold-start N-target state.
        self._detector: Detector | None = detector
        self._health = SensorHealthMonitor()
        self._last_health: SensorHealthReport = SensorHealthReport(status=HealthStatus.HEALTHY)
        self._gmc = GlobalMotionEstimator(self.cfg.gmc)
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
        self._tbd = ByteTrackTBD(self.cfg.tbd, self.cfg.motion)
        self._bridges: dict[int, Tracker] = {}
        self._horizon_idx = 0
        self._frame_idx = 0

    def reset(self) -> None:
        self._trackers.clear()
        self._ids.clear()
        self._health.reset()
        self._last_health = SensorHealthReport(status=HealthStatus.HEALTHY)
        self._gmc.reset()
        if self._temporal_buf is not None:
            self._temporal_buf.reset()
        self._tbd.reset()
        self._bridges.clear()
        self._horizon_idx = 0
        self._frame_idx = 0

    @property
    def last_health(self) -> SensorHealthReport:
        return self._last_health

    def _get_detector(self) -> Detector | None:
        if self._detector is None:
            self._detector = load_detector(self.cfg.detector, irst_cfg=self.cfg.irst)
        return self._detector

    # ------------------------------------------------------ manual lock mode

    def lock(self, frame, boxes) -> None:
        """Initialize one tracker per bounding box (IDs assigned 1..N)."""
        self._trackers = []
        self._ids = []
        for target_id, box in enumerate(boxes, start=1):
            t = Tracker(self.cfg, detector=self._detector)
            t.lock(frame, box)
            self._trackers.append(t)
            self._ids.append(target_id)
        self._last_health = (
            self._trackers[0].last_health if self._trackers else SensorHealthReport(status=HealthStatus.HEALTHY)
        )

    def update(self, frame, dt: float, nuc_flag: bool = False) -> list[Result]:
        """Update all manually locked targets with overlap ownership arbitration."""
        if not self._trackers:
            raise RuntimeError("lock() must be called before update()")

        # Health depends on raw channel clipping and bit depth, not the target box.
        snaps = [t.snapshot() for t in self._trackers]
        results = [t.update(frame, dt, nuc_flag=nuc_flag) for t in self._trackers]
        self._last_health = self._trackers[0].last_health

        order = sorted(
            range(len(results)),
            key=lambda i: (-results[i].confidence, -results[i].quality),
        )
        suppressed: set[int] = set()
        for i in order:
            if i in suppressed or results[i].state != State.TRACKING:
                continue
            for j in range(len(results)):
                if j == i or j in suppressed or results[j].state != State.TRACKING:
                    continue
                if not self._claim_same(i, j, results):
                    continue
                self._trackers[j].restore(snaps[j])
                px, py = self._trackers[j].motion.coast(dt)
                suppressed.add(j)
                results[j] = dataclasses.replace(
                    results[j],
                    cx=float(px),
                    cy=float(py),
                    state=State.PREDICTED,
                    confidence=0.0,
                    suppressed=True,
                    suppressed_by=self._ids[i],
                )

        return [
            dataclasses.replace(r, target_id=tid) for r, tid in zip(results, self._ids)
        ]

    # ----------------------------------------------- cold-start N-target mode

    def _horizon_tile(self, fw: int, fh: int, tile_sz: int = 640) -> tuple[int, int, int, int] | None:
        if fw <= tile_sz:
            return None
        step = max(256, int(tile_sz * 0.8))
        xs = list(range(0, max(1, fw - tile_sz + 1), step))
        if xs[-1] + tile_sz < fw:
            xs.append(fw - tile_sz)
        x0 = xs[self._horizon_idx % len(xs)]
        self._horizon_idx += 1
        y0 = max(0, min(fh - tile_sz, int(round(fh * 0.5 - tile_sz * 0.5))))
        return (x0, y0, min(tile_sz, fw), min(tile_sz, fh))

    def _bridge_detections(self, frame: np.ndarray, dt: float) -> list[Detection]:
        """Run per-track visual bridge trackers on non-detector frames to emit pseudo-detections."""
        if not self.enable_visual_bridge:
            return []
        active_ids = {tr.track_id for tr in self._tbd.confirmed_tracks}
        for dead_id in [tid for tid in self._bridges if tid not in active_ids]:
            self._bridges.pop(dead_id, None)

        pseudo: list[Detection] = []
        for tr in self._tbd.confirmed_tracks:
            bt = self._bridges.get(tr.track_id)
            if bt is None:
                continue
            r = bt.update(frame, dt)
            if r.state == State.TRACKING and r.confidence >= 0.30:
                pseudo.append(
                    Detection(
                        cx=r.cx,
                        cy=r.cy,
                        w=r.w,
                        h=r.h,
                        confidence=min(0.85, max(self.cfg.tbd.low_conf + 0.05, r.confidence)),
                        class_id=tr.class_id,
                    )
                )
        return pseudo

    def _sync_bridges(self, frame: np.ndarray, results: list[Result]) -> None:
        """Anchor or refresh per-track visual bridge templates on detector keyframes."""
        if not self.enable_visual_bridge:
            return
        bridge_cfg = dataclasses.replace(
            self.cfg,
            detector=dataclasses.replace(self.cfg.detector, enabled=False),
        )
        live_ids = {r.target_id for r in results}
        for dead_id in [tid for tid in self._bridges if tid not in live_ids]:
            self._bridges.pop(dead_id, None)
        for r in results:
            if r.state != State.TRACKING:
                continue
            existing = self._bridges.get(r.target_id)
            needs_reanchor = existing is None
            if existing is not None:
                lx, ly = existing._last_pos
                if math.hypot(lx - r.cx, ly - r.cy) > 0.45 * max(r.w, r.h, 16.0):
                    needs_reanchor = True
            if needs_reanchor:
                bt = Tracker(bridge_cfg)
                try:
                    bt.lock(frame, r.box())
                    self._bridges[r.target_id] = bt
                except ValueError:
                    pass

    def step(
        self,
        frame: np.ndarray,
        dt: float,
        detections: list[Detection] | None = None,
        include_tentative: bool = False,
        nuc_flag: bool = False,
        hw_prior_H: np.ndarray | None = None,
    ) -> list[Result]:
        """Process one frame in cold-start N-target mode with Health + CMC + ByteTrack/SPRT."""
        # Load before recording the frame so a retry is not mistaken for a freeze.
        dcfg = self.cfg.detector
        det = self._get_detector() if detections is None and dcfg.enabled else None
        img, _, full_scale = normalize_radiometric(frame, self.cfg.color_order)
        fh, fw = img.shape

        # 1. Deterministic sensor health & NUC freeze monitoring.
        health = self._health.update(frame, img, dt, full_scale=full_scale, nuc_flag=nuc_flag)
        self._last_health = health
        if detections is None and health.is_corrupt:
            if self._temporal_buf is not None:
                self._temporal_buf.reset()
            return self._tbd.update(
                [],
                dt,
                frame_shape=(fh, fw),
                include_tentative=include_tentative,
                frozen=True,
                sensor_health=health.status,
            )

        effective_frozen = bool(nuc_flag) if detections is not None else health.is_frozen

        # 2. Tiered Global Motion Compensation (masking out active tracks).
        mask_boxes = [
            (t.cx - t.w * 0.5, t.cy - t.h * 0.5, t.w, t.h) for t in self._tbd.confirmed_tracks
        ]
        if effective_frozen:
            cam_shift = (0.0, 0.0)
            cam_H = None
        else:
            tf = self._gmc.estimate_transform(img, mask_boxes=mask_boxes, hw_prior_H=hw_prior_H)
            cam_shift = (tf.dx, tf.dy)
            cam_H = tf.H if tf.dof_mode not in ("none", "translation") else None

        # 3. Single shared temporal frame stack (freeze-safe, zero duplicate GMC).
        temporal_frame: np.ndarray | None = None
        if self._temporal_buf is not None:
            temporal_frame, _ = self._temporal_buf.push(
                img, cam_shift=cam_shift, cam_H=cam_H, frozen=effective_frozen
            )

        # 4. Shared detector pass (swarm-safe topk >= 100) or hybrid visual bridge.
        dets: list[Detection]
        ran_detector = False
        if detections is not None:
            dets = list(detections)
            ran_detector = True
        elif effective_frozen:
            dets = []
        else:
            # Adaptive IoT cadence: burst-confirm tentative tracks quickly, then relax to detect_every.
            has_tentative = any(t.lifecycle == "tentative" for t in self._tbd.tracks)
            is_keyframe = det is not None and (
                (self._frame_idx % max(1, dcfg.detect_every) == 0)
                or (has_tentative and self.enable_visual_bridge)
            )
            if is_keyframe and det is not None:
                ran_detector = True
                floor = min(dcfg.conf, dcfg.conf_track, self.cfg.tbd.low_conf)
                swarm_topk = max(dcfg.topk, 100)
                det_src = temporal_frame if (dcfg.temporal and temporal_frame is not None) else (img if dcfg.grayscale else frame)
                det_order = "bgr" if (dcfg.temporal and temporal_frame is not None) else self.cfg.color_order
                if self.foveated_rois:
                    roi_centers = [(t.cx, t.cy) for t in self._tbd.tracks if t.lifecycle != "dormant"]
                    htile = self._horizon_tile(fw, fh, tile_sz=min(dcfg.imgsz, 640))
                    dets = det.detect_foveated(
                        det_src,
                        roi_centers=roi_centers,
                        roi_size=min(dcfg.imgsz, 512),
                        horizon_tile=htile,
                        topk=swarm_topk,
                        conf=floor,
                        color_order=det_order,
                    )
                else:
                    if hasattr(det, "detect") and getattr(det, "cfg", None) is not None and hasattr(det.cfg, "snr_thresh"):
                        dets = det.detect(
                            det_src,
                            topk=swarm_topk,
                            conf=floor,
                            color_order=det_order,
                            cam_shift=cam_shift,
                        )
                    else:
                        dets = det.detect(det_src, topk=swarm_topk, conf=floor, color_order=det_order)
            else:
                dets = self._bridge_detections(frame, dt)

        self._frame_idx += 1
        results = self._tbd.update(
            dets,
            dt,
            cam_shift=cam_shift,
            cam_H=cam_H,
            frame_shape=(fh, fw),
            include_tentative=include_tentative,
            img=img,
            frozen=effective_frozen,
            sensor_health=health.status,
            freeze_source=health.freeze_source,
            detector_ran=ran_detector,
        )
        if ran_detector and not effective_frozen:
            self._sync_bridges(frame, results)
        return results

    def _claim_same(self, i: int, j: int, results: list[Result]) -> bool:
        a, b = results[i], results[j]
        if not (a.has_position and b.has_position):
            return False
        dist = math.hypot(a.cx - b.cx, a.cy - b.cy)
        mean_size = 0.5 * (max(a.w, a.h) + max(b.w, b.h))
        return dist < self.overlap_fraction * mean_size

    @property
    def size(self) -> int:
        return len(self._trackers) if self._trackers else len(self._tbd.confirmed_tracks)
