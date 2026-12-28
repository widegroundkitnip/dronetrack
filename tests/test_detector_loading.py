"""The source distribution selects a local backend without an implicit fallback."""

import sys
from unittest.mock import Mock

import numpy as np
import pytest

from dronetrack import DetectorConfig, IRSTDetector, MultiTracker, Tracker, TrackerConfig
from dronetrack.cli import main
from dronetrack.detector import load_detector


def _start(mode, config, first):
    box = (32, 32, 20, 20)
    if mode == "single":
        tracker = Tracker(config)
        tracker.lock(first, box)
        return tracker.update
    multi = MultiTracker(config)
    if mode == "locked":
        multi.lock(first, [box])
        return multi.update
    return multi.step


@pytest.mark.parametrize("mode", ["single", "locked", "step"])
def test_missing_runtime_stays_visible_on_each_call(mode, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    detector = DetectorConfig(enabled=True, weights=str(tmp_path / "model.onnx"), detect_every=3)
    first, frame, other = np.random.default_rng(59).integers(30, 180, (3, 96, 128), dtype=np.uint8)
    update = _start(mode, TrackerConfig(detector=detector), first)

    for image in (frame, frame, other):
        with pytest.raises(ImportError, match="Install onnxruntime"):
            update(image, 1 / 30)


@pytest.mark.parametrize("mode", ["single", "locked", "step"])
def test_retry_processes_the_same_frame_and_reuses_detector(mode, monkeypatch):
    detector = IRSTDetector()
    build = Mock(side_effect=[RuntimeError("initialization failed"), detector])
    monkeypatch.setattr("dronetrack.irst.IRSTDetector", build)
    config = TrackerConfig(detector=DetectorConfig(enabled=True, weights="irst", detect_every=3))
    frames = np.random.default_rng(59).integers(30, 180, (5, 96, 128), dtype=np.uint8)
    update = _start(mode, config, frames[0])

    with pytest.raises(RuntimeError, match="initialization failed"):
        update(frames[1], 1 / 30)
    for frame, expected_calls in zip(frames[1:], (1, 1, 1, 2), strict=True):
        update(frame, 1 / 30)
        assert detector.calls == expected_calls
    assert build.call_count == 2


def test_supplied_detections_bypass_the_optional_runtime(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    detector = DetectorConfig(enabled=True, weights=str(tmp_path / "model.onnx"))
    multi = MultiTracker(TrackerConfig(detector=detector))
    frame = np.random.default_rng(59).integers(30, 180, (96, 128), dtype=np.uint8)

    with pytest.raises(ImportError, match="Install onnxruntime"):
        multi.step(frame, 1 / 30)
    assert multi.step(frame, 1 / 30, detections=[]) == []
    with pytest.raises(ImportError, match="Install onnxruntime"):
        multi.step(frame, 1 / 30)


def test_contrast_detector_is_not_shared_between_streams():
    config = DetectorConfig(enabled=True, weights="irst")
    first = load_detector(config)
    assert isinstance(first, IRSTDetector)
    assert load_detector(config) is not first


def test_unsupported_format_fails_before_video_or_model_loading(capsys):
    with pytest.raises(ValueError, match="onnx"):
        load_detector(DetectorConfig(enabled=True, weights="model.bin"))
    with pytest.raises(SystemExit) as exc:
        main(["input.mp4", "--weights", "model.bin"])
    assert exc.value.code == 2
    assert "--weights expects" in capsys.readouterr().err


def test_region_option_requires_an_onnx_detector(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["input.mp4", "--weights", "irst", "--foveated"])
    assert exc.value.code == 2
    assert "--foveated requires" in capsys.readouterr().err


def test_missing_runtime_does_not_switch_backends(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    config = DetectorConfig(enabled=True, weights=str(tmp_path / "model.onnx"))
    with pytest.raises(ImportError, match="Install onnxruntime"):
        load_detector(config)
