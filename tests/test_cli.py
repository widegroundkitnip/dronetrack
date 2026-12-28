"""Decoder pipe and capture boundaries, without requiring video tools or a camera."""

import json
import subprocess
import sys

import numpy as np
import pytest

from dronetrack import cli
from dronetrack.live import LiveFrame


def decoder(monkeypatch, size, status):
    # Use a real child and pipe, including a nonzero exit after complete frames.
    spawn = subprocess.Popen
    monkeypatch.setattr(cli, "_probe", lambda path: (96, 72))

    def launch(args, **kwargs):
        assert args[0] == "ffmpeg"
        program = f"import sys; sys.stdout.buffer.write(bytes({size})); sys.exit({status})"
        return spawn([sys.executable, "-c", program], **kwargs)

    monkeypatch.setattr(cli.subprocess, "Popen", launch)


@pytest.mark.parametrize("size,status", [(0, 0), (96 * 72 + 1, 0), (96 * 72, 7)])
def test_invalid_decoder_result_does_not_commit(monkeypatch, tmp_path, capsys, size, status):
    decoder(monkeypatch, size, status)
    output = tmp_path / "output.json"
    with pytest.raises(SystemExit) as exc:
        cli.main(["clip.mov", "--box", "24,16,16,16", "--out", str(output)])
    assert exc.value.code != 0
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "dronetrack:" in captured.err
    assert "fps" not in captured.out.lower()
    assert not list(tmp_path.iterdir())


def test_single_frame_is_valid_without_updates(monkeypatch, tmp_path, capsys):
    decoder(monkeypatch, 96 * 72, 0)
    output = tmp_path / "output.json"
    cli.main(["clip.mov", "--box", "24,16,16,16", "--out", str(output)])
    assert json.loads(output.read_text()) == []
    summary = capsys.readouterr().out
    assert "1 input frame" in summary and "0 updates" in summary
    assert "fps" not in summary.lower()


def test_report_cannot_replace_implicit_matcher(monkeypatch, tmp_path, capsys):
    from dronetrack import vit_matcher

    model = tmp_path / "default.onnx"
    model.write_bytes(b"matcher input")
    monkeypatch.setattr(vit_matcher, "_default_model_path", lambda: model)
    # No tracks on the first frame, so the visual bridge has not loaded its model yet.
    decoder(monkeypatch, 96 * 72 * 3, 0)
    with pytest.raises(SystemExit) as exc:
        cli.main(["clip.mov", "--weights", "irst", "--visual-bridge", "--matcher", "vit", "--out", str(model)])
    assert exc.value.code == 1
    result = capsys.readouterr()
    assert "report" in result.err.lower() and not result.out
    assert model.read_bytes() == b"matcher input"


def test_live_limit_does_not_request_a_second_frame(monkeypatch, tmp_path):
    class Capture:
        def __init__(self, *args, **kwargs):
            self.reads = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            self.reads += 1
            assert self.reads == 1
            return LiveFrame(np.zeros((72, 96, 3), dtype=np.uint8), 0.0, 1 / 30, 42)

    monkeypatch.setattr(cli, "LatestFrameCapture", Capture)
    monkeypatch.setitem(sys.modules, "cv2", object())
    output = tmp_path / "one.json"
    cli.main(["0", "--box", "24,16,16,16", "--max-frames", "1", "--out", str(output)])
    assert json.loads(output.read_text()) == []
