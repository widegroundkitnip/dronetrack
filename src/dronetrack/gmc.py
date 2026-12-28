"""Global motion compensation via tiered homography (PyrLK+RANSAC) or FFT phase correlation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .config import GMCConfig
from .ncc import next_fast_len, parabola
from .psr import psr as surface_psr

__all__ = ["CameraTransform", "estimate_camera_shift", "GlobalMotionEstimator"]


@dataclass(frozen=True)
class CameraTransform:
    """Estimated frame-to-frame camera motion mapping previous pixels to current pixels."""

    H: np.ndarray
    dx: float
    dy: float
    scale: float = 1.0
    dof_mode: str = "none"  # "hw_prior", "homography", "affine", "similarity", "translation", "none"
    inlier_ratio: float = 0.0
    rmse_px: float = 0.0

    @staticmethod
    def identity() -> "CameraTransform":
        return CameraTransform(
            H=np.eye(3, dtype=np.float64),
            dx=0.0,
            dy=0.0,
            scale=1.0,
            dof_mode="none",
            inlier_ratio=0.0,
            rmse_px=0.0,
        )

    @staticmethod
    def from_translation(dx: float, dy: float, ratio: float = 1.0) -> "CameraTransform":
        H = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)], [0.0, 0.0, 1.0]], dtype=np.float64)
        return CameraTransform(
            H=H,
            dx=float(dx),
            dy=float(dy),
            scale=1.0,
            dof_mode="translation" if (dx != 0.0 or dy != 0.0) else "none",
            inlier_ratio=min(1.0, ratio / 10.0),
            rmse_px=0.0,
        )

    def map_point(self, x: float, y: float) -> tuple[float, float]:
        denom = self.H[2, 0] * x + self.H[2, 1] * y + self.H[2, 2]
        if abs(denom) < 1e-8:
            return x + self.dx, y + self.dy
        nx = (self.H[0, 0] * x + self.H[0, 1] * y + self.H[0, 2]) / denom
        ny = (self.H[1, 0] * x + self.H[1, 1] * y + self.H[1, 2]) / denom
        return float(nx), float(ny)


def _gradient_mag(img: np.ndarray) -> np.ndarray:
    gx = np.empty_like(img)
    gy = np.empty_like(img)
    gx[:, 1:-1] = img[:, 2:] - img[:, :-2]
    gx[:, 0] = img[:, 1] - img[:, 0]
    gx[:, -1] = img[:, -1] - img[:, -2]
    gy[1:-1, :] = img[2:, :] - img[:-2, :]
    gy[0, :] = img[1, :] - img[0, :]
    gy[-1, :] = img[-1, :] - img[-2, :]
    return np.hypot(gx, gy)


def _is_well_conditioned_h(H: np.ndarray, max_shift: float) -> bool:
    if not np.isfinite(H).all() or abs(H[2, 2]) < 1e-6:
        return False
    Hn = H / H[2, 2]
    # Guard against perspective collapse or wild scale/shear jumps.
    if abs(Hn[2, 0]) > 2e-3 or abs(Hn[2, 1]) > 2e-3:
        return False
    s = np.linalg.svd(Hn[:2, :2], compute_uv=False)
    if s[0] > 1.35 or s[1] < 0.72 or (s[0] / max(s[1], 1e-6)) > 1.35:
        return False
    if math.hypot(float(Hn[0, 2]), float(Hn[1, 2])) > max_shift:
        return False
    return True


class GlobalMotionEstimator:
    """Estimates frame-to-frame camera motion via tiered Homography or FFT phase correlation.

    Cascade order when ``cfg.method == "homography"``:
      0. Optional hardware IMU/gimbal encoder ``hw_prior_H``.
      1. Masked grid-bucketed Shi-Tomasi + FB-checked PyrLK + USAC_MAGSAC
         (Homography -> Affine -> Similarity with conditioning guard).
      2. Pure-NumPy Hanning-windowed gradient FFT phase correlation fallback.
    """

    def __init__(self, cfg: GMCConfig | None = None):
        self.cfg = cfg or GMCConfig()
        self._prev_fft: np.ndarray | None = None
        self._prev_u8: np.ndarray | None = None
        self._shape: tuple[int, int] | None = None
        self._pad_shape: tuple[int, int] = (0, 0)
        self._window: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_fft = None
        self._prev_u8 = None
        self._shape = None

    def _prepare_grid(self, h: int, w: int) -> None:
        self._shape = (h, w)
        self._pad_shape = (next_fast_len(h), next_fast_len(w))
        wy = np.hanning(h).astype(np.float32)[:, None]
        wx = np.hanning(w).astype(np.float32)[None, :]
        self._window = wy * wx

    def _eff_downsample(self, img: np.ndarray) -> int:
        ds = max(1, self.cfg.downsample, max(img.shape) // 240)
        if img.shape[0] // ds < 16 or img.shape[1] // ds < 16:
            return 1
        return ds

    def _spectrum(self, img: np.ndarray) -> tuple[np.ndarray, float, int]:
        ds = self._eff_downsample(img)
        small = img[::ds, ::ds]
        if self._shape != small.shape:
            self._prepare_grid(*small.shape)
        std = float(small.std())
        if std < self.cfg.min_frame_std:
            return np.empty(0), 0.0, ds
        grad = _gradient_mag(small)
        grad -= float(grad.mean())
        win = grad * self._window
        return np.fft.rfft2(win, s=self._pad_shape), std, ds

    def _update_fft(self, img: np.ndarray) -> tuple[float, float, float]:
        spec, _, ds = self._spectrum(img)
        if spec.size == 0 or self._prev_fft is None or self._prev_fft.shape != spec.shape:
            self._prev_fft = spec if spec.size else None
            return 0.0, 0.0, 0.0

        cross = spec * np.conj(self._prev_fft)
        mag = np.abs(cross)
        floor = 1e-3 * float(mag.max()) + 1e-9
        norm = cross / (mag + floor)
        corr = np.fft.irfft2(norm, s=self._pad_shape)
        self._prev_fft = spec

        ph, pw = self._pad_shape
        iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
        ratio = surface_psr(corr, exclude=3, peak_idx=(int(iy), int(ix)))
        if ratio < self.cfg.min_peak_ratio:
            return 0.0, 0.0, 0.0

        left = float(corr[iy, (ix - 1) % pw])
        mid = float(corr[iy, ix])
        right = float(corr[iy, (ix + 1) % pw])
        up = float(corr[(iy - 1) % ph, ix])
        down = float(corr[(iy + 1) % ph, ix])
        sx = parabola(left, mid, right)
        sy = parabola(up, mid, down)

        dx_s = (ix if ix <= pw // 2 else ix - pw) + sx
        dy_s = (iy if iy <= ph // 2 else iy - ph) + sy
        dx = float(dx_s * ds)
        dy = float(dy_s * ds)

        dist = math.hypot(dx, dy)
        if dist < self.cfg.min_shift_px or dist > self.cfg.max_shift_px:
            return 0.0, 0.0, 0.0
        return dx, dy, float(ratio)

    def _estimate_pyrlk(
        self,
        img: np.ndarray,
        mask_boxes: list[tuple[float, float, float, float]] | None = None,
    ) -> CameraTransform | None:
        try:
            import cv2
        except ImportError:
            return None

        fh, fw = img.shape[:2]
        scale = min(1.0, 640.0 / float(max(fh, fw)))
        if scale < 0.999:
            sw, sh = max(32, int(round(fw * scale))), max(32, int(round(fh * scale)))
            curr_u8 = cv2.resize(
                np.clip(img, 0, 255).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_AREA
            )
        else:
            curr_u8 = np.clip(img, 0, 255).astype(np.uint8)

        prev_u8 = self._prev_u8
        self._prev_u8 = curr_u8
        if prev_u8 is None or prev_u8.shape != curr_u8.shape:
            return None
        if float(curr_u8.std()) < self.cfg.min_frame_std:
            return None

        # Mask out active target boxes (expanded 1.3x) so near-field drones never bias CMC.
        sh, sw = curr_u8.shape
        mask = np.full((sh, sw), 255, dtype=np.uint8)
        if mask_boxes:
            for bx, by, bw, bh in mask_boxes:
                pad_w, pad_h = 0.15 * bw, 0.15 * bh
                x0 = max(0, int(math.floor((bx - pad_w) * scale)))
                y0 = max(0, int(math.floor((by - pad_h) * scale)))
                x1 = min(sw, int(math.ceil((bx + bw + pad_w) * scale)))
                y1 = min(sh, int(math.ceil((by + bh + pad_h) * scale)))
                if x1 > x0 and y1 > y0:
                    mask[y0:y1, x0:x1] = 0

        pts0 = cv2.goodFeaturesToTrack(
            prev_u8,
            maxCorners=self.cfg.max_corners,
            qualityLevel=0.01,
            minDistance=max(8, min(sh, sw) // 24),
            mask=mask,
        )
        if pts0 is None or len(pts0) < 12:
            return None

        lk_params = dict(
            winSize=(15, 15),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        pts1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_u8, curr_u8, pts0, None, **lk_params)
        pts0_fb, st2, _ = cv2.calcOpticalFlowPyrLK(curr_u8, prev_u8, pts1, None, **lk_params)
        if pts1 is None or pts0_fb is None:
            return None

        fb_err = np.linalg.norm((pts0 - pts0_fb).reshape(-1, 2), axis=1)
        good = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err <= self.cfg.fb_max_px)
        p0 = pts0.reshape(-1, 2)[good]
        p1 = pts1.reshape(-1, 2)[good]
        if len(p0) < 8:
            return None

        # Fit robustly: try 8-DOF homography when spatial spread is wide, else 6-DOF affine / 4-DOF similarity.
        spread_x = float(p0[:, 0].max() - p0[:, 0].min()) / float(sw)
        spread_y = float(p0[:, 1].max() - p0[:, 1].min()) / float(sh)
        H_small: np.ndarray | None = None
        inliers: np.ndarray | None = None
        mode = "none"

        if len(p0) >= 16 and spread_x > 0.35 and spread_y > 0.35:
            method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
            H_cand, inl = cv2.findHomography(p0, p1, method, self.cfg.ransac_thresh_px)
            if H_cand is not None and inl is not None and _is_well_conditioned_h(H_cand, self.cfg.max_shift_px * scale):
                H_small, inliers, mode = H_cand.astype(np.float64), inl.reshape(-1) > 0, "homography"

        if H_small is None:
            M_aff, inl = cv2.estimateAffine2D(
                p0, p1, method=cv2.RANSAC, ransacReprojThreshold=self.cfg.ransac_thresh_px
            )
            if M_aff is not None and inl is not None:
                H_cand = np.vstack([M_aff, [0.0, 0.0, 1.0]]).astype(np.float64)
                if _is_well_conditioned_h(H_cand, self.cfg.max_shift_px * scale):
                    H_small, inliers, mode = H_cand, inl.reshape(-1) > 0, "affine"

        if H_small is None:
            M_sim, inl = cv2.estimateAffinePartial2D(
                p0, p1, method=cv2.RANSAC, ransacReprojThreshold=self.cfg.ransac_thresh_px
            )
            if M_sim is not None and inl is not None:
                H_cand = np.vstack([M_sim, [0.0, 0.0, 1.0]]).astype(np.float64)
                if _is_well_conditioned_h(H_cand, self.cfg.max_shift_px * scale):
                    H_small, inliers, mode = H_cand, inl.reshape(-1) > 0, "similarity"

        if H_small is None or inliers is None:
            return None

        inlier_ratio = float(inliers.mean())
        if int(inliers.sum()) < 6 or inlier_ratio < 0.35:
            return None

        # Compute reprojection RMSE on inliers (in full-resolution pixels).
        p0_h = np.hstack([p0[inliers], np.ones((int(inliers.sum()), 1))])
        proj = (H_small @ p0_h.T).T
        proj = proj[:, :2] / np.maximum(proj[:, 2:3], 1e-8)
        rmse = float(np.sqrt(np.mean(np.sum((proj - p1[inliers]) ** 2, axis=1)))) / max(scale, 1e-6)

        # Lift H_small back to full-resolution coordinates: H = S^-1 H_small S.
        S = np.diag([scale, scale, 1.0])
        S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])
        H_full = S_inv @ H_small @ S
        H_full /= H_full[2, 2]

        cx, cy = fw * 0.5, fh * 0.5
        tf = CameraTransform(
            H=H_full,
            dx=0.0,
            dy=0.0,
            scale=float(math.sqrt(max(1e-6, abs(float(np.linalg.det(H_full[:2, :2])))))),
            dof_mode=mode,
            inlier_ratio=inlier_ratio,
            rmse_px=rmse,
        )
        nx, ny = tf.map_point(cx, cy)
        dx, dy = nx - cx, ny - cy
        if math.hypot(dx, dy) < self.cfg.min_shift_px and abs(tf.scale - 1.0) < 0.005:
            return CameraTransform.identity()
        return CameraTransform(
            H=H_full,
            dx=dx,
            dy=dy,
            scale=tf.scale,
            dof_mode=mode,
            inlier_ratio=inlier_ratio,
            rmse_px=rmse,
        )

    def estimate_transform(
        self,
        img: np.ndarray,
        mask_boxes: list[tuple[float, float, float, float]] | None = None,
        hw_prior_H: np.ndarray | None = None,
    ) -> CameraTransform:
        """Estimate full 3x3 CameraTransform (Tier 0 HW prior -> Tier 1 PyrLK -> Tier 2 FFT)."""
        if not self.cfg.enabled:
            return CameraTransform.identity()

        if hw_prior_H is not None:
            H = np.asarray(hw_prior_H, dtype=np.float64).reshape(3, 3)
            if _is_well_conditioned_h(H, self.cfg.max_shift_px):
                fh, fw = img.shape[:2]
                cx, cy = fw * 0.5, fh * 0.5
                tmp = CameraTransform(H=H, dx=0.0, dy=0.0, dof_mode="hw_prior", inlier_ratio=1.0)
                nx, ny = tmp.map_point(cx, cy)
                scale = float(math.sqrt(max(1e-6, abs(float(np.linalg.det(H[:2, :2]))))))
                return CameraTransform(
                    H=H, dx=nx - cx, dy=ny - cy, scale=scale, dof_mode="hw_prior", inlier_ratio=1.0
                )

        if self.cfg.method == "homography":
            tf = self._estimate_pyrlk(img, mask_boxes=mask_boxes)
            if tf is not None:
                # Keep FFT state synchronized for seamless fallback if scene goes featureless.
                self._spectrum_sync(img)
                return tf

        dx, dy, ratio = self._update_fft(img)
        return CameraTransform.from_translation(dx, dy, ratio)

    def _spectrum_sync(self, img: np.ndarray) -> None:
        spec, _, _ = self._spectrum(img)
        self._prev_fft = spec if spec.size else None

    def update(self, img: np.ndarray) -> tuple[float, float, float]:
        """Compute camera shift (dx, dy, confidence) from previous frame to img."""
        if not self.cfg.enabled:
            return 0.0, 0.0, 0.0
        if self.cfg.method == "homography":
            tf = self.estimate_transform(img)
            return tf.dx, tf.dy, tf.inlier_ratio * 10.0
        return self._update_fft(img)


def estimate_camera_shift(
    prev: np.ndarray, curr: np.ndarray, cfg: GMCConfig | None = None
) -> tuple[float, float, float]:
    """One-shot camera translation estimate between two grayscale frames."""
    est = GlobalMotionEstimator(cfg)
    est.update(prev)
    return est.update(curr)
