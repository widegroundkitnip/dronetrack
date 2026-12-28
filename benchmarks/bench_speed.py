"""CPU single-core latency benchmark for dronetrack."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from dronetrack import GMCConfig, MatcherConfig, ScaleConfig, Tracker, TrackerConfig


def _make_sequence(h: int, w: int, tw: int, th: int, n_frames: int = 80) -> tuple[list[np.ndarray], tuple]:
    rng = np.random.default_rng(42)
    bg = rng.normal(110.0, 15.0, size=(h, w)).astype(np.float32)
    patch = rng.uniform(30.0, 240.0, size=(th, tw)).astype(np.float32)
    frames = []
    for k in range(n_frames):
        f = bg.copy()
        cx = 120 + 3 * k
        cy = h // 2
        x0, y0 = cx - tw // 2, cy - th // 2
        if k < 50 or k >= 65:
            f[y0 : y0 + th, x0 : x0 + tw] = patch
        frames.append(f)
    return frames, (120 - tw // 2, h // 2 - th // 2, tw, th)


def bench(name: str, tw: int, th: int, cfg: TrackerConfig) -> None:
    frames, box = _make_sequence(512, 640, tw, th, n_frames=80)
    t = Tracker(cfg)
    t.lock(frames[0], box)
    # Warmup
    for f in frames[1:6]:
        t.update(f, 1.0 / 30.0)

    times_track = []
    for f in frames[6:46]:
        t0 = time.perf_counter()
        t.update(f, 1.0 / 30.0)
        times_track.append((time.perf_counter() - t0) * 1000.0)

    times_miss = []
    for f in frames[50:65]:
        t0 = time.perf_counter()
        t.update(f, 1.0 / 30.0)
        times_miss.append((time.perf_counter() - t0) * 1000.0)

    print(
        f"{name:34s} | track med {np.median(times_track):5.2f} ms ({1000/np.median(times_track):5.0f} fps) "
        f"| miss med {np.median(times_miss):5.2f} ms"
    )


def main() -> None:
    print("640x512 single-core CPU latency:")
    bench("small 33x21 (weighted + GMC)", 33, 21, TrackerConfig())
    bench("small 33x21 (weighted, no GMC)", 33, 21, TrackerConfig(gmc=GMCConfig(enabled=False)))
    bench("medium 75x39 (weighted + GMC)", 75, 39, TrackerConfig())
    bench(
        "medium 75x39 (unweighted, no GMC)",
        75,
        39,
        TrackerConfig(gmc=GMCConfig(enabled=False), template=TrackerConfig().template.__class__(weighted_ncc=False)),
    )
    bench(
        "medium 75x39 (no scale, no GMC)",
        75,
        39,
        TrackerConfig(gmc=GMCConfig(enabled=False), scale=ScaleConfig(enabled=False)),
    )

    vit_model = Path(__file__).resolve().parents[1] / "models" / "object_tracking_vittrack_2023sep.onnx"
    if vit_model.exists():
        try:
            bench(
                "small 33x21 (ViTTrack ONNX + GMC)",
                33,
                21,
                TrackerConfig(matcher=MatcherConfig(kind="vit", model_path=str(vit_model))),
            )
            bench(
                "medium 75x39 (ViTTrack ONNX + GMC)",
                75,
                39,
                TrackerConfig(matcher=MatcherConfig(kind="vit", model_path=str(vit_model))),
            )
        except ImportError:
            print("ViTTrack benchmark skipped (onnxruntime / opencv-python not installed).")


if __name__ == "__main__":
    main()
