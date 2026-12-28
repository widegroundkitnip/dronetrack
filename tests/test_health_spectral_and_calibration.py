"""Unit and fault-injection tests for health monitoring, STFT wing-beat, conformal SPRT, and swarms."""

from __future__ import annotations

import math

import numpy as np

from dronetrack import (
    ByteTrackTBD,
    ConformalCalibrator,
    Detection,
    GMCConfig,
    HealthStatus,
    MicroMotionAnalyzer,
    MultiTracker,
    SensorHealthMonitor,
    State,
    TBDConfig,
    TrackerConfig,
    expected_calibration_error,
    normalize_radiometric,
    normalized_wasserstein_distance,
)


def test_16bit_radiometric_normalization_preserves_contrast():
    # Simulate 14-bit LWIR background around 8200 counts with a warm 8350-count drone.
    rng = np.random.default_rng(1)
    raw16 = rng.normal(8200, 12, size=(128, 160)).clip(0, 16383).astype(np.uint16)
    raw16[60:68, 76:84] = 8350

    f32, u8, fs = normalize_radiometric(raw16)
    assert fs == 16383.0
    assert u8.dtype == np.uint8 and f32.dtype == np.float32
    # Background must NOT saturate to 255 (unlike naive uint8 clipping).
    bg_med = float(np.median(u8[:40, :40]))
    tgt_peak = float(u8[62:66, 78:82].mean())
    assert 90.0 < bg_med < 165.0
    assert tgt_peak > bg_med + 50.0


def test_sensor_health_detects_nuc_freeze_saturation_agc_and_corrupt():
    rng = np.random.default_rng(3)
    mon = SensorHealthMonitor()
    dt = 1.0 / 30.0

    f1 = rng.normal(120, 20, size=(120, 160)).clip(0, 255).astype(np.uint8)
    f2 = rng.normal(120, 20, size=(120, 160)).clip(0, 255).astype(np.uint8)
    r1 = mon.update(f1, f1.astype(np.float32), dt)
    r2 = mon.update(f2, f2.astype(np.float32), dt)
    assert r1.status == HealthStatus.HEALTHY and r2.status == HealthStatus.HEALTHY

    # Inject duplicate frozen frame (thermal NUC/FFC shutter).
    r_nuc = mon.update(f2, f2.astype(np.float32), dt)
    assert r_nuc.is_frozen and r_nuc.status == HealthStatus.NUC_FREEZE
    assert r_nuc.consecutive_frozen == 1

    # Inject solar blooming / saturation (>10% clipped at 255).
    f_sat = f2.copy()
    f_sat[:30, :] = 255
    r_sat = mon.update(f_sat, f_sat.astype(np.float32), dt)
    assert r_sat.status == HealthStatus.SATURATED

    # Inject corrupt NaN frame.
    bad = f2.astype(np.float32)
    bad[10, 10] = np.nan
    r_bad = mon.update(bad, bad, dt)
    assert r_bad.is_corrupt and r_bad.status == HealthStatus.CORRUPT


def test_tbd_unmatched_track_advances_during_coast_and_survives_nuc_freeze():
    # Verifies fix for frozen-coast bug AND 1.5s NUC freeze resilience.
    tbd = ByteTrackTBD(TBDConfig(max_coast_frames=20))
    dt = 1.0 / 30.0

    # Establish velocity (+6 px/frame right) and confirm track.
    cx = 100.0
    for _ in range(6):
        cx += 6.0
        res = tbd.update([Detection(cx, 150.0, 20.0, 16.0, 0.80)], dt, frame_shape=(480, 640))
    assert len(res) == 1 and res[0].state == State.TRACKING
    x_before = res[0].cx

    # Unmatched coast for 5 frames: position MUST advance smoothly, never stall!
    xs = []
    for _ in range(5):
        r = tbd.update([], dt, frame_shape=(480, 640))
        assert len(r) == 1 and r[0].state == State.PREDICTED
        xs.append(r[0].cx)
    assert xs[-1] > x_before + 15.0
    assert xs[1] > xs[0] and xs[3] > xs[2]

    # Inject 35-frame (1.17s) NUC freeze: track must survive (misses NOT incremented toward deletion).
    for _ in range(35):
        r_f = tbd.update([], dt, frame_shape=(480, 640), frozen=True, sensor_health=HealthStatus.NUC_FREEZE)
        assert len(r_f) == 1 and r_f[0].sensor_health == HealthStatus.NUC_FREEZE


def test_stft_micro_motion_separates_flapping_bird_from_rigid_drone():
    dt = 1.0 / 30.0
    bird = MicroMotionAnalyzer(max_samples=90, min_samples=24)
    drone = MicroMotionAnalyzer(max_samples=90, min_samples=24)

    for k in range(60):
        t = k * dt
        # Flapping bird at 6.0 Hz: strong periodic aspect + area modulation.
        flap = math.sin(2.0 * math.pi * 6.0 * t)
        bird.push_moments(area=180.0 + 55.0 * flap, aspect=1.7 + 0.55 * flap, dy_sub=0.8 * flap, snr=8.0, dt=dt)
        # Rigid quadcopter: nearly constant silhouette with tiny measurement jitter.
        jitter = 0.02 * math.sin(1.3 * k)
        drone.push_moments(area=180.0 + 2.0 * jitter, aspect=1.35 + jitter, dy_sub=0.1 * jitter, snr=8.0, dt=dt)

    fb = bird.analyze()
    fd = drone.analyze()
    assert 4.5 <= fb.dominant_hz <= 7.5
    assert fb.wingbeat_score >= 0.55 and fb.drone_llr < -1.0
    assert fd.wingbeat_score < 0.10 and fd.drone_llr > 0.0


def test_conformal_calibrator_reduces_ece_and_guarantees_coverage():
    rng = np.random.default_rng(11)
    n_cal, n_test = 400, 400
    # Overconfident synthetic 4-class logits (T_true = 2.5).
    y_all = rng.integers(0, 4, size=n_cal + n_test)
    logits = rng.normal(0.0, 1.4, size=(n_cal + n_test, 4))
    logits[np.arange(n_cal + n_test), y_all] += 2.2
    raw_probs = np.exp(logits * 2.5 - np.max(logits * 2.5, axis=1, keepdims=True))
    raw_probs /= raw_probs.sum(axis=1, keepdims=True)

    p_cal, y_cal = raw_probs[:n_cal], y_all[:n_cal]
    p_tst, y_tst = raw_probs[n_cal:], y_all[n_cal:]

    cal = ConformalCalibrator(alpha=0.10)
    ece_before = expected_calibration_error(p_tst, y_tst)
    cal.fit_temperature(p_cal, y_cal)
    ece_after = expected_calibration_error(cal.calibrate_probs(p_tst), y_tst)
    assert ece_after < ece_before * 0.5

    cal.fit_conformal(p_cal, y_cal, alpha=0.10)
    covered = sum(int(y_tst[i] in cal.predict_set(p_tst[i])) for i in range(n_test))
    assert covered / n_test >= 0.86  # 1 - alpha = 0.90 (+/- finite-sample variance)


def test_swarm_30_targets_distractor_suppression_and_dormant_recovery():
    # 1. Verify swarm capacity > 10 (30 simultaneous drones tracked cleanly).
    mt = MultiTracker(TrackerConfig(gmc=GMCConfig(enabled=False)))
    rng = np.random.default_rng(5)
    bg = rng.normal(120, 12, size=(600, 800)).clip(0, 255).astype(np.uint8)
    dt = 1.0 / 30.0
    res = []
    for k in range(7):
        frame = bg.copy()
        # Slight per-frame noise so health monitor does not treat static synthetic bg as NUC freeze.
        frame[0, 0] = (100 + k * 7) % 255
        frame[1, 1] = (50 + k * 13) % 255
        dets = [
            Detection(40.0 + (i % 6) * 120.0 + 3.0 * k, 50.0 + (i // 6) * 100.0, 16.0, 14.0, 0.80, class_id=0)
            for i in range(30)
        ]
        res = mt.step(frame, dt, detections=dets)
    assert len(res) == 30

    # 2. Verify competing bird detections suppress a weak overlapping drone hypothesis.
    tbd_b = ByteTrackTBD(TBDConfig(use_sprt=True, use_spectral=False))
    for k in range(6):
        cx = 200.0 + 4.0 * k
        out = tbd_b.update(
            [
                Detection(cx, 200.0, 18.0, 14.0, 0.38, class_id=0),
                Detection(cx, 200.0, 18.0, 14.0, 0.85, class_id=1),  # strong bird overlap!
            ],
            dt,
            frame_shape=(480, 640),
        )
    assert len(out) == 0

    # 3. Verify 60-frame occlusion recovery preserves original target_id via DORMANT gallery.
    tbd_d = ByteTrackTBD(TBDConfig(max_coast_frames=5, dormant_max_frames=100, use_spectral=False))
    cx = 100.0
    for _ in range(6):
        cx += 3.0
        r = tbd_d.update([Detection(cx, 200.0, 20.0, 16.0, 0.85)], dt, frame_shape=(480, 640))
    orig_id = r[0].target_id
    for _ in range(40):
        tbd_d.update([], dt, frame_shape=(480, 640))
    # Reappear 50 px away inside reachable cone -> original track_id revived!
    r_rev = tbd_d.update([Detection(cx + 50.0, 205.0, 20.0, 16.0, 0.85)], dt, frame_shape=(480, 640))
    assert len(r_rev) == 1 and r_rev[0].target_id == orig_id


def test_nwd_smooth_for_tiny_boxes():
    # Two 6x6 boxes shifted by 7 px have IoU=0, yet NWD stays smoothly positive for association.
    sim = normalized_wasserstein_distance(100.0, 100.0, 6.0, 6.0, 107.0, 100.0, 6.0, 6.0, c=12.0)
    assert 0.45 < sim < 0.70
