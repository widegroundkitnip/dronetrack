"""Full-frame global re-acquisition: motion saliency, coarse pyramid, and covering grid."""

from __future__ import annotations

import math

import numpy as np

from .candidates import contrast_candidates, motion_saliency_proposals, template_candidates
from .config import ReacquireConfig
from .edges import edge_descriptor, edge_similarity
from .gate import Gate
from .image import patch_at, resize
from .ncc import PreparedTemplate, _surface_from_region, next_fast_len, peaks, weighted_corr
from .types import Candidate

__all__ = ["GlobalReacquirer"]


class GlobalReacquirer:
    """Camera-agnostic multi-stage re-acquisition after target loss.

    Stage 1 (proposals):
        - GMC-compensated full-frame motion saliency (catches moving drones anywhere).
        - 4x downsampled full-frame multi-scale NCC pyramid (catches hovering drones).
        - Covering grid sweep over the entire frame as a deterministic fallback.
    Stage 2 (verification):
        - Full-resolution template NCC with strict PSR + reference + anchor correlation.
    Stage 3 (confirmation):
        - GMC-shifted, size-scaled second-frame verification before returning to TRACKING.
    """

    def __init__(self, cfg: ReacquireConfig | None = None):
        self.cfg = cfg or ReacquireConfig()
        self._grid_index = 0
        self._pending: Candidate | None = None
        self._confirm_hits = 0

    def reset(self) -> None:
        self._grid_index = 0
        self._pending = None
        self._confirm_hits = 0

    def shift_pending(self, dx: float, dy: float) -> None:
        if self._pending is not None and (dx != 0.0 or dy != 0.0):
            p = self._pending
            self._pending = Candidate(
                p.kind, p.cx + dx, p.cy + dy, p.score, p.sharpness, p.ambiguous, p.w, p.h, p.psr
            )

    @property
    def has_pending(self) -> bool:
        return self._pending is not None

    def _verify_candidate(
        self,
        img: np.ndarray,
        cand: Candidate,
        gate: Gate,
        model_w: int,
        model_h: int,
        reference: tuple[float, ...],
        anchor_tpl: PreparedTemplate,
        lock_edge: np.ndarray | None,
        downsample: float,
    ) -> tuple[bool, float, Candidate, np.ndarray | None]:
        """Strict verification requiring PSR, reference, and anchor agreement."""
        try:
            patch = patch_at(img, cand.cx, cand.cy, model_w, model_h)
        except ValueError:
            return False, 0.0, cand, None

        ok, conf, _ = gate.check(
            patch,
            cand.score,
            cand.sharpness,
            cand.kind,
            cand.ambiguous,
            reference=reference,
            psr=cand.psr,
            step_floor=self.cfg.step_floor if cand.kind == "contrast" else 0.0,
        )
        if not ok:
            return False, 0.0, cand, None
        if cand.kind == "template" and cand.score < self.cfg.min_score:
            return False, 0.0, cand, None

        # Check anchor template correlation on canonical shape.
        th, tw = anchor_tpl.shape
        comp = patch if patch.shape == (th, tw) else resize(patch, tw, th)
        anc_corr = weighted_corr(comp, anchor_tpl.template, anchor_tpl.weight)
        if cand.kind == "template" and anc_corr < 0.45:
            return False, 0.0, cand, None
        if cand.kind != "template":
            if anc_corr < 0.40:
                if lock_edge is None or edge_similarity(lock_edge, edge_descriptor(comp)) < 0.45:
                    return False, 0.0, cand, None

        return True, conf, cand, patch

    def _confirm_pending(
        self,
        img: np.ndarray,
        gate: Gate,
        tpl: PreparedTemplate,
        anchor_tpl: PreparedTemplate,
        lock_edge: np.ndarray | None,
        target_w: int,
        target_h: int,
        model_w: int,
        model_h: int,
        reference: tuple[float, ...],
        downsample: float,
    ) -> tuple[Candidate, float, np.ndarray | None] | None:
        """Confirm a pending re-lock inside a size-scaled window around its GMC-shifted position."""
        assert self._pending is not None
        px, py = self._pending.cx, self._pending.cy
        rad = max(16, int(round(0.75 * max(target_w, target_h))))
        cands = template_candidates(
            img,
            tpl,
            px,
            py,
            rad,
            downsample=downsample,
        )
        for cand in cands:
            ok, conf, verified, patch = self._verify_candidate(
                img,
                cand,
                gate,
                model_w,
                model_h,
                reference,
                anchor_tpl,
                lock_edge,
                downsample,
            )
            if ok:
                self._confirm_hits += 1
                self._pending = verified
                if self._confirm_hits >= self.cfg.confirm_frames:
                    self.reset()
                    return verified, conf, patch
                return None

        # Pending candidate vanished; clear and resume global search next frame.
        self._pending = None
        self._confirm_hits = 0
        return None

    def _coarse_pyramid_proposals(
        self,
        img: np.ndarray,
        anchor_tpl: PreparedTemplate,
        downsample: float,
    ) -> list[tuple[float, float, float]]:
        ds = max(2, int(self.cfg.coarse_downsample))
        fh, fw = img.shape
        if fh // ds < 24 or fw // ds < 24:
            return []
        small_img = img[::ds, ::ds]
        sh, sw = small_img.shape
        th0, tw0 = anchor_tpl.shape
        # Account for oversized-target template downsampling when projecting to coarse grid.
        eff_tw = tw0 / downsample
        eff_th = th0 / downsample

        pad_h = next_fast_len(sh + max(8, int(math.ceil(eff_th * 1.25 / ds))) - 1)
        pad_w = next_fast_len(sw + max(8, int(math.ceil(eff_tw * 1.25 / ds))) - 1)
        r64 = small_img.astype(np.float64)
        r_centered = r64 - float(r64.mean())
        roi_fft = np.fft.rfft2(r_centered, s=(pad_h, pad_w))

        best_proposals: list[tuple[float, float, float]] = []
        for sc in self.cfg.coarse_scales:
            cw = max(5, int(round(eff_tw * sc / ds)))
            ch = max(5, int(round(eff_th * sc / ds)))
            if cw >= sw - 2 or ch >= sh - 2:
                continue
            ct = resize(anchor_tpl.template.astype(np.float32), cw, ch)
            prep_c = PreparedTemplate.from_patch(ct)
            surf = _surface_from_region(
                small_img, prep_c, roi_fft=roi_fft, pad_shape=(pad_h, pad_w)
            )
            if surf is None:
                continue
            for val, iy, ix in peaks(surf, count=self.cfg.coarse_topk, min_sep=max(3, cw), copy=False):
                if val < 0.45:
                    break
                cx = (ix + cw / 2.0) * ds
                cy = (iy + ch / 2.0) * ds
                best_proposals.append((float(cx), float(cy), float(val)))

        best_proposals.sort(key=lambda t: -t[2])
        # Deduplicate spatially close proposals across scales.
        dedup: list[tuple[float, float, float]] = []
        min_d = max(16.0, 0.6 * max(eff_tw, eff_th))
        for cx, cy, val in best_proposals:
            if all(math.hypot(cx - ox, cy - oy) >= min_d for ox, oy, _ in dedup):
                dedup.append((cx, cy, val))
                if len(dedup) >= self.cfg.coarse_topk:
                    break
        return dedup

    def _grid_tile_center(self, fw: int, fh: int) -> tuple[float, float]:
        stride = max(64, int(self.cfg.grid_stride))
        xs = list(range(stride // 2, max(stride // 2 + 1, fw), stride))
        ys = list(range(stride // 2, max(stride // 2 + 1, fh), stride))
        if not xs:
            xs = [fw // 2]
        if not ys:
            ys = [fh // 2]
        n_total = len(xs) * len(ys)
        idx = self._grid_index % n_total
        self._grid_index += 1
        return float(xs[idx % len(xs)]), float(ys[idx // len(xs)])

    def step(
        self,
        img: np.ndarray,
        prev: np.ndarray | None,
        pred_cx: float,
        pred_cy: float,
        cam_shift: tuple[float, float],
        gate: Gate,
        dyn_tpl: PreparedTemplate,
        anchor_tpl: PreparedTemplate,
        lock_edge: np.ndarray | None,
        target_w: int,
        target_h: int,
        model_w: int,
        model_h: int,
        reference: tuple[float, ...],
        downsample: float,
        misses: int,
    ) -> tuple[Candidate, float, np.ndarray | None] | None:
        """Attempt one frame of re-acquisition. Returns (cand, conf, patch) when confirmed."""
        if self._pending is not None:
            return self._confirm_pending(
                img,
                gate,
                anchor_tpl,
                anchor_tpl,
                lock_edge,
                target_w,
                target_h,
                model_w,
                model_h,
                reference,
                downsample,
            )

        fh, fw = img.shape
        local_rad = max(32, int(round(1.5 * max(target_w, target_h))))
        probe_centers: list[tuple[float, float, int]] = [(pred_cx, pred_cy, local_rad)]

        if self.cfg.global_reacquire:
            # 1. Full-frame GMC motion-saliency proposals.
            for cx, cy, _ in motion_saliency_proposals(
                img,
                prev,
                float(target_w),
                float(target_h),
                cam_shift=cam_shift,
                downsample=self.cfg.coarse_downsample,
                topk=self.cfg.motion_saliency_topk,
            ):
                probe_centers.append((cx, cy, max(24, max(target_w, target_h))))

            # 2. Full-frame 4x downsampled multi-scale NCC pyramid (every 2nd miss).
            if misses % 2 == 0:
                for cx, cy, _ in self._coarse_pyramid_proposals(img, anchor_tpl, downsample):
                    probe_centers.append((cx, cy, max(28, max(target_w, target_h))))

            # 3. Full-frame covering grid fallback (1 tile per frame).
            gx, gy = self._grid_tile_center(fw, fh)
            probe_centers.append((gx, gy, self.cfg.grid_radius))

        best_hit: tuple[float, Candidate, float, np.ndarray | None] | None = None
        for px, py, rad in probe_centers:
            cands = template_candidates(
                img,
                anchor_tpl,
                px,
                py,
                rad,
                downsample=downsample,
            )
            for cand in cands:
                ok, conf, verified, patch = self._verify_candidate(
                    img,
                    cand,
                    gate,
                    model_w,
                    model_h,
                    reference,
                    anchor_tpl,
                    lock_edge,
                    downsample,
                )
                if ok and (best_hit is None or verified.score > best_hit[0]):
                    best_hit = (verified.score, verified, conf, patch)

        # Contrast fallback around predicted position for tiny/uniform targets.
        if best_hit is None and target_w * target_h <= 256:
            try:
                bg_win = patch_at(
                    img,
                    min(max(pred_cx, 32.0), fw - 33.0),
                    min(max(pred_cy, 32.0), fh - 33.0),
                    min(64, fw - 2),
                    min(64, fh - 2),
                )
                bg = float(np.median(bg_win))
                spread = float(bg_win.std())
                for cand in contrast_candidates(
                    img, pred_cx, pred_cy, local_rad, target_w, target_h, bg, spread, rank="dev"
                ):
                    ok, conf, verified, patch = self._verify_candidate(
                        img,
                        cand,
                        gate,
                        model_w,
                        model_h,
                        reference,
                        anchor_tpl,
                        lock_edge,
                        downsample,
                    )
                    if ok:
                        best_hit = (verified.score, verified, conf, patch)
                        break
            except ValueError:
                pass

        if best_hit is None:
            return None

        _, cand, conf, patch = best_hit
        if self.cfg.confirm_frames <= 1:
            self.reset()
            return cand, conf, patch
        self._pending = cand
        self._confirm_hits = 1
        return None
