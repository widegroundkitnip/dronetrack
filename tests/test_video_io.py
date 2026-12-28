"""Exercise the Python CLI under pytest and the optional Linux runner under CTest."""

import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
class TestVideoIO(unittest.TestCase):
    edge = None

    @classmethod
    def setUpClass(cls):
        # Uncompressed MOV puts each frame at a predictable offset after the header.
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.video = cls.root / "input.mov"
        cls.frame_bytes = 96 * 72 * 3
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-s", "96x72",
             "-pix_fmt", "rgb24", "-r", "30", "-i", "pipe:0", "-c:v", "rawvideo",
             "-threads", "1", "-movflags", "+faststart", str(cls.video)],
            input=random.Random(44).randbytes(6 * cls.frame_bytes), check=True, timeout=15,
        )

    def run_cli(self, source, output, *options, limit_write=False):
        if self.edge:
            command = [self.edge, str(source), "--mode", "irst", "--json-out", str(output)]
        else:
            command = [sys.executable, "-m", "dronetrack.cli", str(source),
                       "--box", "24,16,16,16", "--out", str(output)]
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        src = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (src, env.get("PYTHONPATH"))))
        if limit_write:
            # Limit only this process's regular files. The decoded video uses a pipe.
            launcher = (
                "import os, resource, signal, sys; "
                "signal.signal(signal.SIGXFSZ, signal.SIG_IGN); "
                "resource.setrlimit(resource.RLIMIT_FSIZE, (16, 16)); "
                "os.execv(sys.argv[1], sys.argv[1:])"
            )
            command = [sys.executable, "-c", launcher, *command]
        return subprocess.run(command + list(options), cwd=self.root, env=env,
                              capture_output=True, text=True, timeout=15)

    def assert_failed(self, result):
        self.assertGreater(result.returncode, 0, result.stdout)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertTrue(result.stderr.strip())
        self.assertRegex(result.stderr, r"dronetrack(_edge)?: ")
        self.assertNotIn("fps", result.stdout.lower())
        self.assertNotIn("Processed", result.stdout)

    def test_literal_filename_and_full_recording(self):
        source = self.root / "camera 'A' $5 (day).mov"
        shutil.copyfile(self.video, source)
        output = self.root / "report with spaces.json"
        result = self.run_cli(source, output)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(output.read_text())
        if self.edge:
            self.assertEqual(report["frames"], 6)
            self.assertEqual([r["frame"] for r in report["per_frame"]], list(range(6)))
        else:
            self.assertEqual([r["frame"] for r in report], list(range(1, 6)))

    def test_cap_includes_the_first_frame(self):
        for extra in ([], ["--downscale", "96"]):
            with self.subTest(extra=extra):
                output = self.root / "limit.json"
                output.unlink(missing_ok=True)
                result = self.run_cli(self.video, output, "--max-frames", "1", *extra)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(output.read_text())
                if self.edge:
                    self.assertEqual(report["frames"], 1)
                    self.assertEqual(len(report["per_frame"]), 1)
                else:
                    self.assertEqual(report, [])
                    self.assertIn("1 input frame", result.stdout)
                    self.assertIn("0 updates", result.stdout)
                    self.assertNotIn("fps", result.stdout.lower())

    def test_interrupted_recording_preserves_previous_report(self):
        data = self.video.read_bytes()
        start = data.index(b"mdat") + 4
        self.assertLess(data.index(b"moov"), start)
        for size in (0, 2 * self.frame_bytes + 100):
            with self.subTest(payload=size):
                source = self.root / "interrupted.mov"
                source.write_bytes(data[:start + size])
                dimensions = subprocess.check_output(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=width,height", "-of", "csv=p=0", str(source)], timeout=15,
                )
                self.assertEqual(dimensions.strip(), b"96,72")
                output = self.root / "previous.json"
                output.write_text('["previous"]')
                self.assert_failed(self.run_cli(source, output))
                self.assertEqual(output.read_text(), '["previous"]')

    def test_output_failure_never_reports_success(self):
        destination = self.root / "directory"
        destination.mkdir()
        self.assert_failed(self.run_cli(self.video, destination))
        self.assertTrue(destination.is_dir())

    @unittest.skipUnless(os.name == "posix", "requires a file size limit")
    def test_failed_write_keeps_previous_report(self):
        output = self.root / "existing.json"
        output.write_text('["previous"]')
        before = set(self.root.iterdir())
        result = self.run_cli(self.video, output, limit_write=True)
        self.assert_failed(result)
        self.assertIn("report", result.stderr.lower())
        self.assertEqual(output.read_text(), '["previous"]')
        self.assertEqual(set(self.root.iterdir()), before)

    def test_missing_output_parent(self):
        destination = self.root / "missing" / "report.json"
        result = self.run_cli(self.video, destination)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(destination.is_file())
        self.assertTrue(json.loads(destination.read_text()))

    def test_report_cannot_replace_the_recording(self):
        source = self.root / "keep.mov"
        shutil.copyfile(self.video, source)
        self.assert_failed(self.run_cli(source, source))
        self.assertEqual(source.read_bytes(), self.video.read_bytes())

    def test_report_cannot_replace_model_inputs(self):
        # A one-frame run needs no inference, so this also runs without an SDK.
        for flag in ("--model" if self.edge else "--weights", "--vit-model"):
            with self.subTest(flag=flag):
                model = self.root / f"{flag[2:]}.onnx"
                model.write_bytes(b"model input")
                alias = model.with_suffix(".json")
                alias.hardlink_to(model)
                for path in (model, alias):
                    result = self.run_cli(self.video, path, flag, str(model), "--max-frames", "1")
                    self.assert_failed(result)
                    self.assertIn("report", result.stderr.lower())
                    self.assertTrue(alias.samefile(model))
                    self.assertEqual(model.read_bytes(), b"model input")

    def test_report_cannot_replace_a_recording_via_a_missing_parent(self):
        source = self.root / "original.mov"
        shutil.copyfile(self.video, source)
        output = self.root / "new-parent" / ".." / source.name
        self.assert_failed(self.run_cli(source, output))
        self.assertEqual(source.read_bytes(), self.video.read_bytes())

    def test_unsupported_url_is_not_passed_to_the_file_decoder(self):
        result = self.run_cli("unknown://camera.invalid/path_marker?key=query_marker", self.root / "bad.json")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("URL", result.stderr)
        for marker in ("path_marker", "query_marker"):
            self.assertNotIn(marker, result.stdout + result.stderr)


if __name__ == "__main__":
    TestVideoIO.edge = sys.argv.pop(1)
    unittest.main(verbosity=2)
