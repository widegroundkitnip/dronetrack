"""Unit and integration tests for ViTTrack ONNX zero-shot matcher."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dronetrack import GMCConfig, MatcherConfig, ReacquireConfig, State, Tracker, TrackerConfig
from dronetrack.detector import Detector
from dronetrack.vit_matcher import ViTTrackMatcher, _as_rgb_uint8, _crop_blob, _default_model_path


def _has_vit_runtime() -> bool:
    if not _default_model_path().exists():
        return False
    for mod in ("onnxruntime", "cv2"):
        try:
            __import__(mod)
            return True
        except ImportError:
            continue
    return False


def test_as_rgb_uint8_conversions():
    gray = np.full((16, 16), 120.0, dtype=np.float32)
    rgb_from_gray = _as_rgb_uint8(gray)
    assert rgb_from_gray.shape == (16, 16, 3) and rgb_from_gray.dtype == np.uint8
    assert int(rgb_from_gray[0, 0, 0]) == 120

    bgr = np.zeros((16, 16, 3), dtype=np.uint8)
    bgr[:, :, 0] = 10
    bgr[:, :, 2] = 200
    rgb = _as_rgb_uint8(bgr, color_order="bgr")
    assert tuple(rgb[0, 0]) == (200, 0, 10)


def test_crop_blob_handles_border_padding_and_shape():
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    blob, x0, y0, sz = _crop_blob(rgb, cx=5.0, cy=5.0, crop_sz=40, out_size=128)
    assert blob.shape == (1, 3, 128, 128)
    assert blob.dtype == np.float32
    assert sz == 40
    assert x0 == -15.0 and y0 == -15.0


def test_detector_prep_image_color_order():
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    rgb[:, :, 0] = 210  # R
    rgb[:, :, 2] = 30   # B
    # The conversion helper returns BGR; color_order="rgb" must swap channels.
    bgr_out = Detector._prep_image(rgb, color_order="rgb")
    assert tuple(bgr_out[0, 0]) == (30, 0, 210)
    # Already-BGR input stays unchanged.
    same = Detector._prep_image(rgb, color_order="bgr")
    assert tuple(same[0, 0]) == (210, 0, 30)


@pytest.mark.skipif(not _has_vit_runtime(), reason="onnxruntime/cv2 or ViTTrack ONNX model unavailable")
def test_vit_matcher_tracks_and_detects_occlusion():
    rng = np.random.default_rng(7)
    bg = rng.normal(100, 18, size=(360, 480, 3)).clip(0, 255).astype(np.uint8)

    def render(pos: tuple[float, float] | None, w: int = 36, h: int = 28) -> np.ndarray:
        f = bg.copy()
        if pos is not None:
            x0, y0 = int(pos[0] - w // 2), int(pos[1] - h // 2)
            f[y0 : y0 + h, x0 : x0 + w] = (210, 60, 30)
            f[y0 + 5 : y0 + h - 5, x0 + 7 : x0 + w - 7] = (245, 245, 240)
        return f

    cfg = TrackerConfig(
        color_order="rgb",
        gmc=GMCConfig(enabled=False),
        matcher=MatcherConfig(kind="vit"),
        reacquire=ReacquireConfig(coast_frames=2, confirm_frames=2, global_reacquire=True),
    )
    t = Tracker(cfg)
    t.lock(render((120.0, 180.0)), (102, 166, 36, 28))

    # Track moving target cleanly.
    errs = []
    for k in range(1, 10):
        tx = 120.0 + 8.0 * k
        r = t.update(render((tx, 180.0)), 1.0 / 30.0)
        assert r.state == State.TRACKING
        errs.append(float(np.hypot(r.cx - tx, r.cy - 180.0)))
    assert float(np.mean(errs)) < 3.0

    # Occlude for 5 frames -> must go unavailable/lost (no silent drift).
    for _ in range(5):
        r_occ = t.update(render(None), 1.0 / 30.0)
    assert r_occ.lost

    # Reappear 220 px away -> global ViTTrack reacquirer must recover cleanly.
    recovered = False
    for k in range(8):
        tx, ty = 360.0 + 4.0 * k, 240.0
        r = t.update(render((tx, ty)), 1.0 / 30.0)
        if r.state == State.TRACKING and np.hypot(r.cx - tx, r.cy - ty) < 8.0:
            recovered = True
            break
    assert recovered, "ViTTrack global reacquirer failed to recover target after occlusion"
