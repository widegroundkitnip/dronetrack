"""Accounting checks for the optional image benchmark without a model or OpenCV."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from dronetrack.types import Detection


SPLITS = ("ood_real", "night_rgb", "fpv_blur", "rain_fog_glare")
LABEL = "0 0.5 0.5 0.2 0.2\n"


@pytest.fixture
def bench(monkeypatch):
    # The decoder double treats an empty file as a failed read.
    def read_image(filename, mode):
        if Path(filename).stat().st_size:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        return None

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(IMREAD_COLOR=1, imread=read_image))
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import bench_hard_domains

    return bench_hard_domains


def make_split(root, name, problem=None):
    split = root / name
    if problem == "missing":
        return
    images = split / "images"
    labels = split / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    if problem == "empty":
        return
    (images / "sample.png").write_bytes(b"fixture")
    if problem != "missing label":
        (labels / "sample.txt").write_text(LABEL)
    if problem == "unreadable":
        (images / "unreadable.png").touch()
        (labels / "unreadable.txt").write_text(LABEL)
    if problem == "orphan":
        (labels / "orphan.txt").write_text(LABEL)


def test_scored_count_includes_explicit_negative_images(bench, tmp_path):
    make_split(tmp_path, "sample")
    split = tmp_path / "sample"
    (split / "labels/sample.txt").write_text(LABEL + "0 0.2 0.2 0.1 0.1\n")
    (split / "images/sky.png").write_bytes(b"fixture")
    (split / "labels/sky.txt").touch()
    det = Mock()
    det.detect.return_value = [Detection(50, 50, 20, 20, 0.9)]

    result = bench.eval_split(det, split)
    assert det.detect.call_count == 2
    assert result["images"] == result["discovered"] == result["decoded"] == result["scored"] == 2
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 1)
    assert result["precision"] == result["recall"] == result["f1"] == 0.5


@pytest.mark.parametrize("row", ["0 0.5", "0 NaN 0.5 0.2 0.2", "0 0.5 0.5 0 0.2", "0.5 0.5 0.5 0.2 0.2"])
def test_malformed_annotation_is_not_a_negative(bench, tmp_path, row):
    make_split(tmp_path, "invalid")
    (tmp_path / "invalid/labels/sample.txt").write_text(LABEL + row)
    det = Mock()
    det.detect.return_value = []
    with pytest.raises(ValueError, match=r"sample\.txt:2"):
        bench.eval_split(det, tmp_path / "invalid")
    det.detect.assert_not_called()


def run_benchmark(bench, monkeypatch, tmp_path, factory):
    monkeypatch.setattr(bench, "ONNXDetector", factory)
    monkeypatch.setattr(sys, "argv", ["bench_hard_domains.py", "--onnx", "model.onnx",
                                     "--stress-root", str(tmp_path), "--out", str(tmp_path / "result.json")])
    bench.main()


@pytest.mark.parametrize("problem, detail", [
    ("missing", "rain_fog_glare"),
    ("empty", "images"),
    ("missing label", "sample.txt"),
    ("orphan", "orphan.txt"),
    ("unreadable", "unreadable.png"),
])
def test_incomplete_run_preserves_report_and_prints_no_scores(
    bench, tmp_path, monkeypatch, capsys, problem, detail
):
    for name in SPLITS:
        make_split(tmp_path, name, problem if name == "rain_fog_glare" else None)
    output = tmp_path / "result.json"
    previous = b'{"previous": true}\n'
    output.write_bytes(previous)
    factory = Mock()
    factory.return_value.detect.return_value = []

    with pytest.raises(SystemExit) as exc:
        run_benchmark(bench, monkeypatch, tmp_path, factory)
    assert exc.value.code != 0
    captured = capsys.readouterr()
    assert "rain_fog_glare" in captured.err and detail in captured.err
    assert "F1=" not in captured.out
    assert output.read_bytes() == previous
    if problem == "unreadable":
        assert factory.return_value.detect.call_count == 4
    else:
        factory.assert_not_called()


@pytest.mark.parametrize("name", ["model.onnx", "night_rgb/images/sample.png", "rain_fog_glare/labels/sample.txt"])
@pytest.mark.parametrize("alias", ["direct", "relative", "hardlink", "symlink"])
def test_report_cannot_replace_inputs(bench, tmp_path, monkeypatch, capsys, name, alias):
    for split in SPLITS:
        make_split(tmp_path, split)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model input")
    source = tmp_path / name
    output = tmp_path / "report.json"
    if alias == "hardlink":
        output.hardlink_to(source)
    elif alias == "symlink":
        output.symlink_to(source)
    elif alias == "relative":
        output = tmp_path / "ood_real" / ".." / name
    else:
        output = source
    previous = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    factory = Mock()
    factory.return_value.detect.return_value = []
    monkeypatch.setattr(bench, "ONNXDetector", factory)
    monkeypatch.setattr(sys, "argv", ["bench_hard_domains.py", "--onnx", str(model),
                                     "--stress-root", str(tmp_path), "--out", str(output)])
    with pytest.raises(SystemExit) as exc:
        bench.main()
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "report" in captured.err.lower() and not captured.out
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == previous
    assert output.samefile(source)
    assert output.is_symlink() == (alias == "symlink")
    factory.assert_not_called()


def test_complete_report_accounts_for_each_split(bench, tmp_path, monkeypatch, capsys):
    for name in SPLITS:
        make_split(tmp_path, name)
    factory = Mock()
    factory.return_value.detect.return_value = []
    run_benchmark(bench, monkeypatch, tmp_path, factory)
    results = json.loads((tmp_path / "result.json").read_text())
    assert set(results) == set(SPLITS)
    assert factory.return_value.detect.call_count == len(SPLITS)
    for row in results.values():
        assert row["images"] == row["discovered"] == row["decoded"] == row["scored"] == 1
        assert (row["tp"], row["fp"], row["fn"]) == (0, 0, 1)
    assert capsys.readouterr().out.count("F1=") == len(SPLITS)
