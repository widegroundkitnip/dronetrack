"""Command-line entry point for live camera/RTSP and offline video drone tracking."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from contextlib import closing
from pathlib import Path

import numpy as np

from . import vit_matcher
from ._report import open_report
from .config import (
    DetectorConfig,
    GMCConfig,
    MatcherConfig,
    ScaleConfig,
    TBDConfig,
    TemplateConfig,
    TrackerConfig,
)
from .live import LatestFrameCapture, LiveFrame, _is_live_source, downscale_frame
from .multi import MultiTracker
from .tracker import Tracker


def _probe(path: Path) -> tuple[int, int]:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height", "-of", "csv=p=0:s=x", "-i", str(path)],
            text=True,
        )
        w, h = map(int, out.strip().split("x"))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Could not probe video: {path}") from exc
    if w <= 0 or h <= 0:
        raise RuntimeError("Invalid video dimensions")
    return w, h


def _iter_frames_ffmpeg(path: Path, w: int, h: int, max_frames: int = 0, rgb: bool = False):
    args = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-map", "0:v:0"]
    # Let the decoder stop at the limit so its exit status still matters.
    if max_frames:
        args.extend(["-frames:v", str(max_frames)])
    args.extend(["-f", "rawvideo", "-pix_fmt", "rgb24" if rgb else "gray", "pipe:1"])
    shape = (h, w, 3) if rgb else (h, w)
    nbytes = w * h * (3 if rgb else 1)
    with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        try:
            index = 0
            while buf := proc.stdout.read(nbytes):
                if len(buf) != nbytes:
                    raise RuntimeError("FFmpeg returned an incomplete video frame")
                if max_frames and index >= max_frames:
                    raise RuntimeError("FFmpeg exceeded the requested frame limit")
                yield index, np.frombuffer(buf, dtype=np.uint8).reshape(shape)
                index += 1
            status = proc.wait()
            if status:
                raise RuntimeError(f"FFmpeg failed to decode video (exit {status})")
        finally:
            if proc.poll() is None:
                proc.kill()  # The consumer stopped early. Popen's context manager reaps it.


def _frames(args, live: bool, rgb: bool):
    if live:
        with LatestFrameCapture(args.video, max_width=args.downscale, realtime=True,
                                nominal_fps=args.fps) as capture:
            count = 0
            while not args.max_frames or count < args.max_frames:
                frame = capture.read()
                if frame is None:
                    break
                count += 1
                yield frame
        return

    path = Path(args.video).absolute()
    w, h = _probe(path)
    dt = 1.0 / max(args.fps, 1.0)
    with closing(_iter_frames_ffmpeg(path, w, h, args.max_frames, rgb)) as frames:
        for index, image in frames:
            resized, sx, sy = downscale_frame(image, args.downscale)
            yield LiveFrame(resized, index * dt, dt, index, sx, sy)


def _input_paths(args) -> list[Path]:
    paths = [] if _is_live_source(args.video) else [Path(args.video)]
    if args.weights and args.weights.strip().lower() != "irst":
        paths.append(Path(args.weights))
    if args.vit_model:
        paths.append(Path(args.vit_model))
    elif args.matcher == "vit":
        paths.append(vit_matcher._default_model_path())
    return paths


def _track_record(result, frame: LiveFrame) -> dict:
    sx, sy = frame.scale_x, frame.scale_y
    return {
        "state": result.state,
        "box": [round(x * scale, 2) for x, scale in zip(result.box(), (sx, sy, sx, sy))],
        "confidence": round(result.confidence, 4),
        "health": result.sensor_health,
        "freeze_source": result.freeze_source,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="dronetrack", description="Live & offline IoT drone tracker.")
    ap.add_argument("video", type=str, help="Video path, camera index (e.g. 0), /dev/video0, or RTSP URL")
    ap.add_argument("--box", default=None, help="Initial bounding box as x,y,w,h (omit for cold-start with --weights)")
    ap.add_argument("--fps", type=float, default=30.0, help="Nominal frame rate (used for offline files)")
    ap.add_argument("--max-frames", type=int, default=0, help="Optional frame limit")
    ap.add_argument("--downscale", type=int, default=0,
                    help="Target width in pixels (0 disables resizing; minimum 32 pixels per resized dimension)")
    ap.add_argument("--realtime", action="store_true", help="Drop stale frames via threaded capture (auto-enabled for live streams)")
    ap.add_argument("--display", action="store_true", help="Render live OpenCV HUD window (press q to quit)")
    ap.add_argument("--matcher", default="ncc", choices=("ncc", "vit"), help="Visual matcher backend")
    ap.add_argument("--vit-model", type=str, default=None, help="Path to ViTTrack ONNX file")
    ap.add_argument("--gmc-method", default="fft", choices=("fft", "homography"), help="GMC algorithm")
    ap.add_argument("--no-gmc", action="store_true", help="Disable global motion compensation")
    ap.add_argument("--no-scale", action="store_true", help="Disable scale estimation")
    ap.add_argument("--weights", type=str, default=None, help="Path to a compatible .onnx detector, or 'irst' for local contrast")
    ap.add_argument("--profile", default="drone", choices=("drone", "high-speed"), help="Kinematic profile ('high-speed' for rockets/FPV)")
    ap.add_argument("--plume-lead", type=float, default=0.0, help="Velocity-aligned plume-to-nose offset ratio (e.g. 0.35 for rockets)")
    ap.add_argument("--temporal", action="store_true", help="Feed 3-channel CMC temporal triplets to detector")
    ap.add_argument("--multiclass", action="store_true", help="Retain bird/airplane/heli classes for SPRT negative LLR")
    ap.add_argument("--imgsz", type=int, default=640, help="Detector input resolution")
    ap.add_argument("--tiles", type=int, default=1, help="Tiling grid for large images (ONNX only)")
    ap.add_argument("--detect-every", type=int, default=1, help="Detector interval in frames (e.g. 5 with --visual-bridge)")
    ap.add_argument("--visual-bridge", action="store_true", help="Bridge confirmed tracks with ViTTrack/NCC between detector keyframes")
    ap.add_argument("--foveated", action="store_true", help="Use native-resolution regions with an ONNX detector")
    ap.add_argument("--device", default="cpu", help="ONNX device ('cpu' or 'cuda' when available)")
    ap.add_argument("--out", type=Path, default=None, help="Write per-frame JSON track log")
    args = ap.parse_args(argv)

    if args.box is None and not args.weights:
        raise SystemExit("Provide either --box x,y,w,h or --weights for cold-start tracking")

    if args.weights and args.weights.strip().lower() != "irst" and Path(args.weights).suffix.lower() != ".onnx":
        ap.error("--weights expects a .onnx file or 'irst'")
    if args.foveated and args.weights and args.weights.strip().lower() == "irst":
        ap.error("--foveated requires an ONNX detector")

    init_box = None
    if args.box is not None:
        parts = [float(v) for v in args.box.split(",")]
        if len(parts) != 4:
            raise SystemExit("--box must have four comma-separated numbers: x,y,w,h")
        init_box = (parts[0], parts[1], parts[2], parts[3])

    if args.max_frames < 0:
        ap.error("--max-frames must be nonnegative")
    if "://" in args.video and not _is_live_source(args.video):
        ap.error("Unsupported video URL scheme")
    live_mode = args.realtime or _is_live_source(args.video)
    use_rgb = not live_mode and (
        args.display or args.matcher == "vit"
        or (bool(args.weights) and args.weights != "irst" and not args.temporal)
    )
    if args.profile == "high-speed":
        cfg = TrackerConfig.high_speed_preset(
            color_order="rgb" if use_rgb else "bgr",
            plume_lead_ratio=args.plume_lead if args.plume_lead > 0 else 0.35,
            detector_weights=args.weights or "irst",
        )
    else:
        cfg = TrackerConfig(
            color_order="rgb" if use_rgb else "bgr",
            gmc=GMCConfig(enabled=not args.no_gmc, method=args.gmc_method),
            scale=ScaleConfig(enabled=not args.no_scale),
            template=TemplateConfig(),
            matcher=MatcherConfig(kind=args.matcher, model_path=args.vit_model),
            detector=DetectorConfig(
                enabled=bool(args.weights),
                weights=args.weights,
                imgsz=args.imgsz,
                classes=None if args.multiclass else (0,),
                device=args.device,
                tiles=args.tiles,
                detect_every=max(1, args.detect_every),
                temporal=args.temporal,
            ),
            tbd=TBDConfig(target_classes=(0,), plume_lead_ratio=args.plume_lead),
        )

    if args.display:
        import cv2

    inputs = updates = 0
    try:
        with (
            open_report(args.out, _input_paths(args)) as report,
            closing(_frames(args, live_mode, use_rgb)) as frames,
        ):
            tracker = Tracker(cfg) if init_box is not None else None
            multi = None if tracker else MultiTracker(
                cfg, enable_visual_bridge=args.visual_bridge, foveated_rois=args.foveated
            )
            t0 = time.perf_counter()
            if report is not None:
                report.write("[")
            for lf in frames:
                inputs += 1
                frame = lf.frame
                if tracker is not None:
                    if inputs == 1:
                        sx, sy = lf.scale_x, lf.scale_y
                        tracker.lock(frame, tuple(x / s for x, s in zip(init_box, (sx, sy, sx, sy))))
                        continue
                    result = tracker.update(frame, lf.dt)
                    draw_list = [] if result.lost else [result]
                    if report is not None:
                        row = _track_record(result, lf)
                        row.update(frame=lf.frame_index, quality=round(result.quality, 4))
                else:
                    assert multi is not None
                    draw_list = multi.step(frame, lf.dt)
                    if report is not None:
                        tracks = [
                            dict(_track_record(r, lf), id=r.target_id, llr=round(r.llr, 2),
                                 conformal_set=list(r.conformal_set) if r.conformal_set else [0])
                            for r in draw_list
                        ]
                        row = {
                            "frame": lf.frame_index,
                            "health": multi.last_health.status,
                            "freeze_source": multi.last_health.freeze_source,
                            "tracks": tracks,
                        }
                if report is not None:
                    if updates:
                        report.write(",\n")
                    json.dump(row, report, allow_nan=False)
                updates += 1

                if args.display:
                    vis = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if use_rgb else frame.copy()
                    for r in draw_list:
                        x, y, w_b, h_b = r.box()
                        cv2.rectangle(vis, (int(x), int(y)), (int(x + w_b), int(y + h_b)), (60, 245, 140), 2)
                        cv2.putText(
                            vis,
                            f"ID {r.target_id} {r.confidence:.2f}",
                            (int(x), max(16, int(y) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (60, 245, 140),
                            1,
                            cv2.LINE_AA,
                        )
                    cv2.imshow("dronetrack live", vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
            if not inputs:
                raise RuntimeError("No video frames decoded")
            if report is not None:
                report.write("]\n")
    except OSError as exc:
        ap.exit(1, f"dronetrack: video or report I/O error: {exc}\n")
    except (RuntimeError, ValueError) as exc:
        ap.exit(1, f"dronetrack: {exc}\n")
    finally:
        if args.display:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t0
    summary = f"Processed {inputs} input frame{'s' if inputs != 1 else ''}, {updates} updates"
    if updates and elapsed > 0:
        summary += f" ({inputs / elapsed:.1f} fps)"
    print(summary)


if __name__ == "__main__":
    main()
