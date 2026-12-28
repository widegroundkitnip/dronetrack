"""Search window and canonical model sizing helpers."""

from __future__ import annotations

__all__ = ["search_side", "model_size", "template_downsample_factor"]

SEARCH_TINY = 64
SEARCH_SMALL = 128
SEARCH_LARGE = 256
TINY_MAX = 16
SMALL_MAX = 80


def search_side(width: float, height: float) -> int:
    """Square search window side for a given target bounding box."""
    largest = max(float(width), float(height))
    if largest <= TINY_MAX:
        return SEARCH_TINY
    return SEARCH_SMALL if largest <= SMALL_MAX else SEARCH_LARGE


def template_downsample_factor(box_w: float, box_h: float, max_size: int = 128, pad: int = 16) -> float:
    """Downsample factor in (0, 1] so oversized targets are scaled rather than center-cropped."""
    raw_max = max(float(box_w), float(box_h)) + pad
    if raw_max <= max_size:
        return 1.0
    return float(max_size) / raw_max


def _one_axis(
    box_axis: float, centre: float, frame_axis: int, pad: int, min_size: int, max_size: int
) -> int:
    raw = float(box_axis) + pad
    room = 2.0 * min(centre - 2.0, frame_axis - 3.0 - centre)
    size = min(raw, room)
    return int(max(min_size, min(max_size, round(size))))


def model_size(
    box_w: float,
    box_h: float,
    cx: float,
    cy: float,
    frame_w: int,
    frame_h: int,
    pad: int = 16,
    min_size: int = 16,
    max_size: int = 128,
) -> tuple[int, int]:
    """Compute canonical model (width, height) clamped to frame room and bounds."""
    return (
        _one_axis(box_w, cx, frame_w, pad, min_size, max_size),
        _one_axis(box_h, cy, frame_h, pad, min_size, max_size),
    )
