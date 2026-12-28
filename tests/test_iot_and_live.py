"""Unit tests for zero-PyTorch ONNXDetector decoding, detect_every bridging, STFT veto, and downscaling."""

from __future__ import annotations

import math

import numpy as np

from dronetrack import (
    ByteTrackTBD,
    Detection,
    GMCConfig,
    HealthStatus,
    MultiTracker,
    State,
    TBDConfig,
    Tracker,
    TrackerConfig,
    decode_yolo_output,
    downscale_frame,
    letterbox_image,
)


def test_letterbox_and_decode_yolo_output_preserves_multiclass_probs():
    rgb = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    padded, scale, px, py = letterbox_image(rgb, target_size=640)
    assert padded.shape == (640, 640, 3)
    assert abs(scale - (640.0 / 1920.0)) < 1e-6
    assert px == 0.0 and py > 100.0

    # Construct synthetic [1, 4+4, 3] YOLO output: 1 drone, 1 overlapping bird, 1 low-conf noise.
    cx_orig, cy_orig, w_orig, h_orig = 960.0, 540.0, 48.0, 36.0
    out = np.zeros((1, 8, 3), dtype=np.float32)
    # Candidate 0: drone (class 0)
    out[0, :4, 0] = [cx_orig * scale + px, cy_orig * scale + py, w_orig * scale, h_orig * scale]
    out[0, 4:, 0] = [0.82, 0.10, 0.04, 0.04]
    # Candidate 1: competing bird (class 1) at same spot (class-aware NMS must keep both!)
    out[0, :4, 1] = [cx_orig * scale + px, cy_orig * scale + py, w_orig * scale, h_orig * scale]
    out[0, 4:, 1] = [0.10, 0.70, 0.10, 0.10]
    # Candidate 2: below threshold
    out[0, :4, 2] = [100.0, 100.0, 20.0, 20.0]
    out[0, 4:, 2] = [0.05, 0.02, 0.01, 0.01]

    dets = decode_yolo_output(out, scale, px, py, orig_w=1920, orig_h=1080, conf_thr=0.15)
    assert len(dets) == 2
    assert dets[0].class_id == 0 and abs(dets[0].cx - cx_orig) < 1.5 and abs(dets[0].cy - cy_orig) < 1.5
    assert dets[0].class_probs is not None and len(dets[0].class_probs) == 4
    assert abs(sum(dets[0].class_probs) - 1.0) < 1e-5
    assert dets[1].class_id == 1


def test_detect_every_skips_frames_without_killing_tentative_tracks():
    # Previously detect_every=5 killed tentative tracks on frames 1-4 (tentative_max_misses=2).
    tbd = ByteTrackTBD(TBDConfig(confirm_min_hits=4, tentative_max_misses=2, use_spectral=False))
    dt = 1.0 / 30.0
    cx = 100.0
    confirmed = []
    for k in range(25):
        cx += 3.0
        is_key = (k % 5 == 0)
        dets = [Detection(cx, 200.0, 20.0, 16.0, 0.80, class_id=0)] if is_key else []
        confirmed = tbd.update(dets, dt, frame_shape=(480, 640), detector_ran=is_key)
    assert len(confirmed) == 1
    assert abs(confirmed[0].cx - cx) < 15.0


def test_retroactive_stft_wingbeat_vetoes_confirmed_bird():
    tbd = ByteTrackTBD(TBDConfig(confirm_min_hits=4, use_spectral=True))
    dt = 1.0 / 30.0
    cx = 120.0
    # Confirm track in first 6 frames with moderate confidence.
    for _ in range(6):
        cx += 3.0
        res = tbd.update([Detection(cx, 180.0, 20.0, 16.0, 0.60, class_id=0)], dt, frame_shape=(480, 640))
    assert len(res) == 1
    tr = tbd.confirmed_tracks[0]
    tr.llr = 1.5  # Borderline drone LLR

    # Feed 30 frames of strong 6 Hz bird wing-beat moments directly into the track's analyzer.
    for k in range(30):
        flap = math.sin(2.0 * math.pi * 6.0 * (k * dt))
        tr.spectral.push_moments(area=180.0 + 60.0 * flap, aspect=1.7 + 0.65 * flap, dy_sub=0.8 * flap, snr=8.0, dt=dt)

    # Next matched update triggers retroactive STFT veto and drops the bird track.
    cx += 3.0
    res_after = tbd.update(
        [Detection(cx, 180.0, 20.0, 16.0, 0.40, class_id=0)],
        dt,
        frame_shape=(480, 640),
        img=np.full((480, 640), 120.0, dtype=np.float32),
    )
    assert len(res_after) == 0


def test_downscale_frame_and_tracker_nuc_freeze_guard():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    small, sx, sy = downscale_frame(frame, max_width=640)
    assert small.shape == (360, 640, 3)
    assert abs(sx - 3.0) < 1e-6 and abs(sy - 3.0) < 1e-6

    # Single-target Tracker NUC freeze guard coasts cleanly without corrupting state.
    rng = np.random.default_rng(9)
    bg = rng.normal(110, 18, size=(240, 320)).clip(0, 255).astype(np.uint8)
    f0 = bg.copy()
    f0[100:124, 120:148] = 240
    t = Tracker(TrackerConfig(gmc=GMCConfig(enabled=False)))
    t.lock(f0, (120, 100, 28, 24))
    r_nuc = t.update(f0, 1.0 / 30.0, nuc_flag=True)
    assert r_nuc.state == State.PREDICTED
    assert r_nuc.sensor_health == HealthStatus.NUC_FREEZE
