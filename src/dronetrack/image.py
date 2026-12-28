"""Frame conversion, cropping, resampling, and integral-image utilities."""

from __future__ import annotations

import numpy as np

__all__ = [
    "as_gray",
    "crop",
    "patch_at",
    "patch_fractional",
    "resize",
    "patch_size",
    "padded_region",
    "box_sum",
    "box_sums",
    "shift_image",
]

_LUMA_BGR = np.array([0.114, 0.587, 0.299], dtype=np.float32)
_LUMA_RGB = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def as_gray(frame, color_order: str = "bgr") -> np.ndarray:
    """Return a contiguous float32 2-D grayscale image."""
    a = np.asarray(frame)
    if a.ndim == 2 and a.dtype == np.float32 and a.flags["C_CONTIGUOUS"]:
        if a.size == 0:
            raise ValueError("empty frame")
        return a
    if a.ndim == 3:
        if a.shape[2] == 1:
            a = a[:, :, 0]
        elif a.shape[2] in (3, 4):
            weights = _LUMA_RGB if color_order.lower() == "rgb" else _LUMA_BGR
            a = a[:, :, :3].astype(np.float32) @ weights
        else:
            raise ValueError(f"unsupported channel count: {a.shape[2]}")
    if a.ndim != 2:
        raise ValueError(f"expected a 2-D frame, got shape {a.shape}")
    if a.dtype != np.float32:
        a = a.astype(np.float32)
    if not a.flags["C_CONTIGUOUS"]:
        a = np.ascontiguousarray(a)
    if a.size == 0:
        raise ValueError("empty frame")
    return a


def crop(img: np.ndarray, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """Slice an integer region, raising ValueError if outside bounds."""
    fh, fw = img.shape
    if w <= 0 or h <= 0:
        raise ValueError("crop size must be positive")
    if x0 < 0 or y0 < 0 or x0 + w > fw or y0 + h > fh:
        raise ValueError(f"crop ({x0},{y0},{w},{h}) outside frame {fw}x{fh}")
    return img[y0 : y0 + h, x0 : x0 + w]


def patch_at(img: np.ndarray, cx: float, cy: float, w: int, h: int) -> np.ndarray:
    """Crop a whole-pixel patch centered at (cx, cy)."""
    x0 = int(round(cx - w / 2.0))
    y0 = int(round(cy - h / 2.0))
    return crop(img, x0, y0, w, h)


def patch_fractional(
    img: np.ndarray, cx: float, cy: float, w: int, h: int, clamp_border: bool = False
) -> np.ndarray:
    """Bilinear-sampled patch centered on subpixel (cx, cy)."""
    w, h = int(w), int(h)
    if w <= 0 or h <= 0:
        raise ValueError("patch size must be positive")
    fh, fw = img.shape
    ys = cy - h / 2.0 + np.arange(h, dtype=np.float64)
    xs = cx - w / 2.0 + np.arange(w, dtype=np.float64)
    if clamp_border:
        ys = np.clip(ys, 0.0, fh - 1.0)
        xs = np.clip(xs, 0.0, fw - 1.0)
    elif xs[0] < 0 or ys[0] < 0 or xs[-1] > fw - 1 or ys[-1] > fh - 1:
        raise ValueError("fractional patch outside frame")

    x0 = np.floor(xs).astype(np.intp)
    y0 = np.floor(ys).astype(np.intp)
    x1 = np.minimum(x0 + 1, fw - 1)
    y1 = np.minimum(y0 + 1, fh - 1)

    # Slice the tight bounding box first to avoid copying full image rows.
    bx0, bx1 = int(x0[0]), int(x1[-1]) + 1
    by0, by1 = int(y0[0]), int(y1[-1]) + 1
    sub = img[by0:by1, bx0:bx1]
    lx0, lx1 = x0 - bx0, x1 - bx0
    ly0, ly1 = y0 - by0, y1 - by0

    wx = (xs - x0).astype(np.float32)[None, :]
    wy = (ys - y0).astype(np.float32)[:, None]
    top = sub[ly0[:, None], lx0[None, :]] * (1.0 - wx) + sub[ly0[:, None], lx1[None, :]] * wx
    bot = sub[ly1[:, None], lx0[None, :]] * (1.0 - wx) + sub[ly1[:, None], lx1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Pixel-center-aligned bilinear resize to (h, w)."""
    w = max(1, int(w))
    h = max(1, int(h))
    src_h, src_w = img.shape
    if (src_h, src_w) == (h, w):
        return img.astype(np.float32, copy=False)
    ys = (np.arange(h, dtype=np.float64) + 0.5) * (src_h / h) - 0.5
    xs = (np.arange(w, dtype=np.float64) + 0.5) * (src_w / w) - 0.5
    ys = np.clip(ys, 0.0, src_h - 1.0)
    xs = np.clip(xs, 0.0, src_w - 1.0)
    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (ys - y0).astype(np.float32)[:, None]
    wx = (xs - x0).astype(np.float32)[None, :]
    src = img.astype(np.float32, copy=False)
    top = src[y0[:, None], x0[None, :]] * (1.0 - wx) + src[y0[:, None], x1[None, :]] * wx
    bot = src[y1[:, None], x0[None, :]] * (1.0 - wx) + src[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def patch_size(box) -> tuple[int, int]:
    """Convert (x, y, w, h) to integer (w, h) with a minimum of 1 pixel."""
    return max(1, int(round(float(box[2])))), max(1, int(round(float(box[3]))))


def padded_region(
    img: np.ndarray, x0: int, y0: int, w: int, h: int
) -> tuple[np.ndarray, int, int]:
    """Extract (w, h) region starting at (x0, y0) with edge replication when out of bounds."""
    fh, fw = img.shape
    if w <= 0 or h <= 0:
        raise ValueError("region size must be positive")
    x1, y1 = x0 + w, y0 + h
    if x0 >= 0 and y0 >= 0 and x1 <= fw and y1 <= fh:
        return img[y0:y1, x0:x1], int(x0), int(y0)
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(fw, x1), min(fh, y1)
    if cx1 <= cx0 or cy1 <= cy0:
        ys = np.clip(np.arange(y0, y1), 0, fh - 1)
        xs = np.clip(np.arange(x0, x1), 0, fw - 1)
        return img[ys[:, None], xs[None, :]], int(x0), int(y0)
    sub = img[cy0:cy1, cx0:cx1]
    pad_top = cy0 - y0
    pad_bot = y1 - cy1
    pad_left = cx0 - x0
    pad_right = x1 - cx1
    return (
        np.pad(sub, ((pad_top, pad_bot), (pad_left, pad_right)), mode="edge"),
        int(x0),
        int(y0),
    )


def box_sum(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Window sum over every valid h x w placement via a single float64 integral image."""
    arr = np.asarray(img, dtype=np.float64)
    ii = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    np.cumsum(arr, axis=0, out=ii[1:, 1:])
    np.cumsum(ii[1:, 1:], axis=1, out=ii[1:, 1:])
    return ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]


def box_sums(img: np.ndarray, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum and sum of squares over every valid h x w window in float64."""
    arr = np.asarray(img, dtype=np.float64)
    ii = np.zeros((arr.shape[0] + 1, arr.shape[1] + 1), dtype=np.float64)
    np.cumsum(arr, axis=0, out=ii[1:, 1:])
    np.cumsum(ii[1:, 1:], axis=1, out=ii[1:, 1:])
    ii2 = np.zeros_like(ii)
    np.cumsum(arr * arr, axis=0, out=ii2[1:, 1:])
    np.cumsum(ii2[1:, 1:], axis=1, out=ii2[1:, 1:])
    s1 = ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]
    s2 = ii2[h:, w:] - ii2[:-h, w:] - ii2[h:, :-w] + ii2[:-h, :-w]
    return s1, s2


def shift_image(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Shift an image by integer-rounded (dx, dy) with edge padding."""
    ix = int(round(dx))
    iy = int(round(dy))
    if ix == 0 and iy == 0:
        return img
    fh, fw = img.shape
    roi, _, _ = padded_region(img, -ix, -iy, fw, fh)
    return roi
