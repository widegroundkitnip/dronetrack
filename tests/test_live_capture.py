"""Exercise the camera reader and CLI without opening a device or network socket."""

import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dronetrack import LatestFrameCapture, cli


FRAME = np.random.default_rng(42).integers(50, 150, (100, 140), dtype=np.uint8)
URL = "rtsp://user_marker@camera.invalid/path_marker?key=query_marker"


@pytest.fixture
def camera(monkeypatch):
    camera = Mock()
    camera.isOpened.return_value = True
    backend = SimpleNamespace(VideoCapture=Mock(return_value=camera), CAP_PROP_BUFFERSIZE=9)
    monkeypatch.setitem(sys.modules, "cv2", backend)
    return camera


def test_timeout_is_retryable_and_file_end_is_not_a_timeout(camera):
    resume = threading.Event()

    def paused():
        yield True, FRAME
        resume.wait(5)
        yield True, FRAME + 1
        yield False, None

    camera.read.side_effect = paused()
    with LatestFrameCapture("recording.mov") as capture:
        assert capture.read().frame_index == 0
        try:
            with pytest.raises(TimeoutError, match="[Tt]imed out"):
                capture.read(timeout_s=0.01)
        finally:
            resume.set()
        assert capture.read().frame_index == 1
        assert capture.read() is None
    camera.release.assert_called_once()


def assert_private_failure(capsys, output, message):
    previous = b'[{"frame":17}]\n'
    output.write_bytes(previous)
    with pytest.raises(SystemExit) as exc:
        cli.main([URL, "--box", "32,32,20,20", "--out", str(output)])
    assert exc.value.code == 1
    result = capsys.readouterr()
    assert message in result.err.lower() and not result.out
    for marker in ("user_marker", "path_marker", "query_marker"):
        assert marker not in result.err
    assert output.read_bytes() == previous
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize("failed_open", [False, True])
def test_failed_open_omits_camera_address(camera, capsys, tmp_path, failed_open):
    if failed_open:
        sys.modules["cv2"].VideoCapture.side_effect = RuntimeError(URL)
    else:
        camera.isOpened.return_value = False
    assert_private_failure(capsys, tmp_path / "report.json", "open")


def test_failed_camera_setup_releases_handle(camera, capsys, tmp_path):
    camera.set.side_effect = RuntimeError(URL)
    assert_private_failure(capsys, tmp_path / "report.json", "open")
    camera.release.assert_called_once()


def test_failed_close_does_not_expose_backend_message(camera):
    camera.release.side_effect = RuntimeError(URL)
    capture = LatestFrameCapture(URL, realtime=False)
    with pytest.raises(RuntimeError, match="close") as exc:
        capture.close()
    assert "user_marker" not in str(exc.value)
    assert "path_marker" not in str(exc.value)
    assert "query_marker" not in str(exc.value)


@pytest.mark.parametrize("end", [(False, None), RuntimeError(URL)], ids=["disconnect", "exception"])
def test_live_read_failure_is_not_eof(camera, capsys, tmp_path, end):
    camera.read.side_effect = [(True, FRAME), end]
    assert_private_failure(capsys, tmp_path / "report.json", "read")
    camera.release.assert_called_once()


def test_live_stall_does_not_commit_partial_output(camera, capsys, tmp_path, monkeypatch):
    resume = threading.Event()
    read = LatestFrameCapture.read

    def pause_after_one():
        yield True, FRAME
        resume.wait(5)
        yield False, None

    waits = iter([2.0, 0.05])

    def short_wait(capture):
        timeout = next(waits)
        try:
            return read(capture, timeout_s=timeout)
        finally:
            if timeout == 0.05:
                resume.set()

    camera.read.side_effect = pause_after_one()
    monkeypatch.setattr(LatestFrameCapture, "read", short_wait)
    assert_private_failure(capsys, tmp_path / "report.json", "timed out")
    assert resume.is_set()
    camera.release.assert_called_once()


def test_realtime_file_can_finish_normally(camera, tmp_path):
    camera.read.side_effect = [(True, FRAME), (False, None)]
    output = tmp_path / "report.json"
    cli.main(["clip.mov", "--realtime", "--box", "32,32,20,20", "--out", str(output)])
    assert json.loads(output.read_text()) == []
    camera.release.assert_called_once()
