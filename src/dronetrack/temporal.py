"""Camera-motion-compensated 3-channel temporal frame synthesis.

Builds a unified ``[W(I_{t-lag_far}), W(I_{t-lag_near}), I_t]`` uint8 tensor
that cancels static background clutter across both RGB and thermal IR cameras
while highlighting small moving aerial targets as chromatic motion triplets.
Supports both 2-DOF translation and full 3x3 homography chaining, 14/16-bit
radiometric inputs, and NUC/FFC freeze preservation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import GMCConfig
from .gmc import GlobalMotionEstimator
from .health import normalize_radiometric

__all__ = ["warp_shift", "warp_homography", "TemporalFrameBuffer", "build_temporal_triplet"]


def _translation_h(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)], [0.0, 0.0, 1.0]], dtype=np.float64)


def _is_pure_translation(H: np.ndarray, tol: float = 1e-4) -> bool:
    return bool(
        abs(H[0, 0] - 1.0) < tol
        and abs(H[1, 1] - 1.0) < tol
        and abs(H[0, 1]) < tol
        and abs(H[1, 0]) < tol
        and abs(H[2, 0]) < tol
        and abs(H[2, 1]) < tol
        and abs(H[2, 2] - 1.0) < tol
    )


def warp_shift(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift a 2-D uint8 image by (dx, dy) pixels with border replication."""
    h, w = img.shape[:2]
    if abs(dx) < 1e-2 and abs(dy) < 1e-2:
        return img.copy()

    try:
        import cv2

        m = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
        return cv2.warpAffine(
            img,
            m,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except Exception:
        pass

    ix = int(np.floor(dx))
    iy = int(np.floor(dy))
    fx = float(dx - ix)
    fy = float(dy - iy)

    ys0 = np.clip(np.arange(h, dtype=np.intp) - iy, 0, h - 1)
    xs0 = np.clip(np.arange(w, dtype=np.intp) - ix, 0, w - 1)
    if fx < 1e-3 and fy < 1e-3:
        return img[ys0[:, None], xs0[None, :]]

    ys1 = np.clip(ys0 - 1, 0, h - 1)
    xs1 = np.clip(xs0 - 1, 0, w - 1)
    src = img.astype(np.float32)
    w00 = (1.0 - fy) * (1.0 - fx)
    w01 = (1.0 - fy) * fx
    w10 = fy * (1.0 - fx)
    w11 = fy * fx
    out = (
        src[ys0[:, None], xs0[None, :]] * w00
        + src[ys0[:, None], xs1[None, :]] * w01
        + src[ys1[:, None], xs0[None, :]] * w10
        + src[ys1[:, None], xs1[None, :]] * w11
    )
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def warp_homography(img: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Warp a 2-D uint8 image by a 3x3 homography ``H`` with border replication."""
    if _is_pure_translation(H):
        return warp_shift(img, float(H[0, 2]), float(H[1, 2]))

    h, w = img.shape[:2]
    try:
        import cv2

        return cv2.warpPerspective(
            img,
            H.astype(np.float64),
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except Exception:
        pass

    # Pure-NumPy inverse homography bilinear warp fallback.
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return img.copy()

    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    denom = H_inv[2, 0] * xs + H_inv[2, 1] * ys + H_inv[2, 2]
    denom = np.where(np.abs(denom) < 1e-8, 1e-8, denom)
    sx = (H_inv[0, 0] * xs + H_inv[0, 1] * ys + H_inv[0, 2]) / denom
    sy = (H_inv[1, 0] * xs + H_inv[1, 1] * ys + H_inv[1, 2]) / denom

    x0 = np.clip(np.floor(sx).astype(np.intp), 0, w - 1)
    y0 = np.clip(np.floor(sy).astype(np.intp), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    fx = np.clip(sx - x0, 0.0, 1.0).astype(np.float32)
    fy = np.clip(sy - y0, 0.0, 1.0).astype(np.float32)
    src = img.astype(np.float32)
    out = (
        src[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + src[y0, x1] * fx * (1.0 - fy)
        + src[y1, x0] * (1.0 - fx) * fy
        + src[y1, x1] * fx * fy
    )
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


@dataclass
class _FrameRecord:
    gray_u8: np.ndarray
    H_prev_to_this: np.ndarray


class TemporalFrameBuffer:
    """Ring buffer of frames and step homographies for CMC temporal stacking.

    Each call to :meth:`push` returns ``(temporal_u8, cam_shift)`` where
    ``temporal_u8`` has shape ``(H, W, 3)`` with channels
    ``[W(I_{t-lag_far}), W(I_{t-lag_near}), I_t]`` aligned to frame ``t``.
    """

    def __init__(
        self,
        lag_far: int = 4,
        lag_near: int = 1,
        color_order: str = "bgr",
        gmc_cfg: GMCConfig | None = None,
    ):
        if lag_far < 1 or lag_near < 1:
            raise ValueError("temporal lags must be >= 1")
        self.lag_far = int(max(lag_far, lag_near))
        self.lag_near = int(min(lag_far, lag_near))
        self.color_order = color_order
        self._gmc = GlobalMotionEstimator(gmc_cfg or GMCConfig())
        self._buf: deque[_FrameRecord] = deque(maxlen=self.lag_far + 1)
        self._last_triplet: np.ndarray | None = None

    def reset(self) -> None:
        self._gmc.reset()
        self._buf.clear()
        self._last_triplet = None

    def _compose_to_latest(self, idx: int) -> np.ndarray:
        """Compose step homographies from buffer index ``idx`` to ``len(buf)-1``."""
        H = np.eye(3, dtype=np.float64)
        for k in range(idx + 1, len(self._buf)):
            H = self._buf[k].H_prev_to_this @ H
        if abs(H[2, 2]) > 1e-8:
            H = H / H[2, 2]
        return H

    def push(
        self,
        frame: np.ndarray,
        cam_shift: tuple[float, float] | None = None,
        cam_H: np.ndarray | None = None,
        frozen: bool = False,
    ) -> tuple[np.ndarray, tuple[float, float]]:
        """Append one frame and return ``(temporal_hwc_u8, (cam_dx, cam_dy))``.

        When ``frozen=True`` (thermal NUC/FFC shutter freeze), returns the last
        valid triplet without polluting the temporal history buffer.
        """
        if frozen and self._last_triplet is not None:
            return self._last_triplet, (0.0, 0.0)

        gray_f32, gray_u8, _ = normalize_radiometric(frame, self.color_order)

        if cam_H is not None:
            H_step = np.asarray(cam_H, dtype=np.float64).reshape(3, 3)
            dx, dy = float(H_step[0, 2]), float(H_step[1, 2])
        elif cam_shift is not None:
            dx, dy = float(cam_shift[0]), float(cam_shift[1])
            H_step = _translation_h(dx, dy)
        else:
            dx, dy, _ = self._gmc.update(gray_f32)
            H_step = _translation_h(dx, dy)

        if self._buf and self._buf[-1].gray_u8.shape != gray_u8.shape:
            self._buf.clear()
            H_step = np.eye(3, dtype=np.float64)
            dx, dy = 0.0, 0.0

        self._buf.append(_FrameRecord(gray_u8=gray_u8, H_prev_to_this=H_step))

        n = len(self._buf)
        idx_far = max(0, n - 1 - self.lag_far)
        idx_near = max(0, n - 1 - self.lag_near)

        c_far = warp_homography(self._buf[idx_far].gray_u8, self._compose_to_latest(idx_far))
        c_near = warp_homography(self._buf[idx_near].gray_u8, self._compose_to_latest(idx_near))
        triplet = np.ascontiguousarray(np.stack([c_far, c_near, gray_u8], axis=-1))
        self._last_triplet = triplet
        return triplet, (dx, dy)


def build_temporal_triplet(
    frame_far: np.ndarray,
    frame_near: np.ndarray,
    frame_curr: np.ndarray,
    color_order: str = "bgr",
    gmc_cfg: GMCConfig | None = None,
) -> np.ndarray:
    """Stateless CMC 3-channel synthesis from three frames ``(t-k, t-1, t)``."""
    cfg = gmc_cfg or GMCConfig()
    f_far, u_far, _ = normalize_radiometric(frame_far, color_order)
    f_near, u_near, _ = normalize_radiometric(frame_near, color_order)
    f_curr, u_curr, _ = normalize_radiometric(frame_curr, color_order)

    est = GlobalMotionEstimator(cfg)
    est.update(f_far)
    dx1, dy1, _ = est.update(f_near)
    dx2, dy2, _ = est.update(f_curr)

    c_far = warp_shift(u_far, dx1 + dx2, dy1 + dy2)
    c_near = warp_shift(u_near, dx2, dy2)
    return np.ascontiguousarray(np.stack([c_far, c_near, u_curr], axis=-1))
