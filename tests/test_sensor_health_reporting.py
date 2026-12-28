"""Check frame health separately from whether a target has a new measurement."""

import json

import numpy as np
import pytest

from dronetrack import (
    Detection, GMCConfig, HealthStatus, MultiTracker, ScaleConfig,
    SensorHealthMonitor, State, Tracker, TrackerConfig,
)
from dronetrack import cli
from dronetrack.live import LiveFrame


DT = 1 / 30
BOX = (32, 32, 20, 20)
CONFIG = TrackerConfig(gmc=GMCConfig(enabled=False), scale=ScaleConfig(enabled=False))


def scene():
    return np.random.default_rng(59).integers(30, 170, (96, 128), dtype=np.uint8)


def test_monitor_distinguishes_a_repeat_from_a_sensor_flag():
    monitor = SensorHealthMonitor()
    image = scene()
    gray = image.astype(np.float32)
    monitor.update(image, gray, DT)
    repeat = monitor.update(image, gray.copy(), DT)
    flagged = monitor.update(image, gray, DT, nuc_flag=True)
    assert repeat.status == flagged.status == HealthStatus.NUC_FREEZE
    assert repeat.freeze_source == "repeated_frame"
    assert flagged.freeze_source == "nuc_flag"
    fresh = monitor.update(image + 1, gray + 1, DT)
    assert fresh.status == HealthStatus.HEALTHY and fresh.freeze_source is None
    assert fresh.consecutive_frozen == 0


def test_invalid_frames_do_not_extend_the_freeze_count():
    monitor = SensorHealthMonitor()
    blank = np.zeros((96, 128), dtype=np.float32)
    flagged = monitor.update(blank, blank, DT, nuc_flag=True)
    assert flagged.is_frozen and flagged.consecutive_frozen == 1
    assert flagged.freeze_source == "nuc_flag"
    corrupt = monitor.update(blank, blank, DT)
    assert corrupt.is_corrupt and not corrupt.is_frozen
    assert corrupt.consecutive_frozen == 0 and corrupt.freeze_source is None
    monitor.update(blank, blank, DT, nuc_flag=True)
    invalid = np.full_like(blank, np.nan)
    assert monitor.update(invalid, invalid, DT).is_corrupt
    assert monitor.update(blank, blank, DT, nuc_flag=True).consecutive_frozen == 1


@pytest.mark.parametrize("mode", ["single", "locked"])
def test_stationary_match_and_flagged_freeze_have_different_evidence(mode):
    image = scene()
    tracker = Tracker(CONFIG) if mode == "single" else MultiTracker(CONFIG)
    tracker.lock(image, BOX if mode == "single" else [BOX])

    def update(frame, **kwargs):
        value = tracker.update(frame, DT, **kwargs)
        return value if mode == "single" else value[0]

    repeated = update(image.copy())
    assert repeated.state == State.TRACKING
    assert repeated.sensor_health == HealthStatus.NUC_FREEZE
    assert repeated.freeze_source == tracker.last_health.freeze_source == "repeated_frame"
    flagged = update(image, nuc_flag=True)
    assert flagged.state == State.PREDICTED and not flagged.w_measured
    assert flagged.sensor_health == tracker.last_health.status == HealthStatus.NUC_FREEZE
    assert flagged.freeze_source == tracker.last_health.freeze_source == "nuc_flag"
    changed = image.copy()
    changed[:2] += 2
    fresh = update(changed)
    assert fresh.state == State.TRACKING
    assert fresh.sensor_health == tracker.last_health.status == HealthStatus.HEALTHY
    assert fresh.freeze_source is None and tracker.last_health.consecutive_frozen == 0


@pytest.mark.parametrize("kind", ["saturated", "degraded", "agc_pump", "corrupt"])
def test_all_tracker_modes_report_the_same_frame_health(kind):
    image = scene()
    single, locked, multi = Tracker(CONFIG), MultiTracker(CONFIG), MultiTracker(CONFIG)
    single.lock(image, BOX)
    locked.lock(image, [BOX, BOX])
    detections = [Detection(42, 42, 20, 20, 0.96)]
    multi.step(image, DT, detections=detections, include_tentative=True)
    for i in (1, 2):
        single.update(image + i, DT)
        locked.update(image + i, DT)
        multi.step(image + i, DT, detections=detections, include_tentative=True)

    current = image.copy()
    if kind == "saturated":
        current = np.repeat(image[:, :, None], 3, axis=2)
        current[:30, :, 2] = 255  # Clipping in one channel can disappear in grayscale.
    elif kind == "degraded":
        current.fill(100)
        current[:, 20:] = 101
    elif kind == "agc_pump":
        current += 50
    else:
        current.fill(0)

    result = single.update(current, DT)
    manual = locked.update(current, DT)
    tracks = multi.step(current, DT, include_tentative=True)
    assert len(manual) == 2 and len(tracks) == 1
    assert all(r.sensor_health == kind for r in [result, *manual, *tracks])
    assert single.last_health.status == locked.last_health.status == multi.last_health.status == kind
    assert all(r.freeze_source is None for r in [result, *manual, *tracks])


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_lock_and_update_compare_the_same_intensity_scale(dtype):
    image = scene().astype(dtype)
    image = image * 15 + 7000 if dtype == np.uint16 else image / 255
    single, locked = Tracker(CONFIG), MultiTracker(CONFIG)
    single.lock(image, BOX)
    locked.lock(image, [BOX])
    for result in (single.update(image.copy(), DT), locked.update(image.copy(), DT)[0]):
        assert result.sensor_health == HealthStatus.NUC_FREEZE
        assert result.freeze_source == "repeated_frame"
    assert single.last_health.frame_mad == locked.last_health.frame_mad == 0


def test_external_observation_can_be_fresh_when_pixels_repeat():
    tracker = MultiTracker(CONFIG)
    image = scene()
    observations = [Detection(42, 42, 20, 20, 0.96)]
    for i in range(7):
        tracker.step(image + i, DT, detections=observations)
    measured, = tracker.step(image + 6, DT, detections=observations)
    assert measured.state == State.TRACKING and measured.w_measured
    assert measured.sensor_health == tracker.last_health.status == HealthStatus.NUC_FREEZE
    assert measured.freeze_source == "repeated_frame"
    held, = tracker.step(image + 6, DT, nuc_flag=True, detections=observations)
    assert held.state == State.PREDICTED and not held.w_measured
    assert held.freeze_source == "nuc_flag"
    tracker.reset()
    assert tracker.last_health.status == HealthStatus.HEALTHY
    assert tracker.last_health.freeze_source is None


@pytest.mark.parametrize("flagged", [True, False])
def test_coasting_track_is_not_a_new_measurement(flagged):
    multi = MultiTracker(CONFIG)
    image = scene()
    for i in range(7):
        multi.step(image + i, DT, detections=[Detection(30 + 2 * i, 42, 18, 18, 0.96)])
    held, = multi.step(image + 6, DT, nuc_flag=flagged)
    assert held.state == State.PREDICTED and not held.w_measured
    assert held.sensor_health == multi.last_health.status == HealthStatus.NUC_FREEZE
    assert held.freeze_source == ("nuc_flag" if flagged else "repeated_frame")


@pytest.mark.parametrize("mode", ["box", "automatic"])
def test_cli_reports_repeats_even_without_tracks(monkeypatch, tmp_path, mode):
    image = scene()
    frames = (LiveFrame(image.copy(), i * DT, DT, i) for i in range(2))
    monkeypatch.setattr(cli, "_frames", lambda *_: frames)
    output = tmp_path / "health.json"
    args = ["--box", "32,32,20,20"] if mode == "box" else ["--weights", "irst"]
    cli.main(["input.mov", *args, "--out", str(output)])
    row = json.loads(output.read_text())[-1]
    assert row["frame"] == 1
    if mode == "automatic":
        assert row["tracks"] == []
    assert row["health"] == HealthStatus.NUC_FREEZE
    assert row["freeze_source"] == "repeated_frame"
