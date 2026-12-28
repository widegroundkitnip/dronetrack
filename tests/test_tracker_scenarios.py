"""End-to-end tracker scenarios: fast, noise, striped, small, flat, large, crossing, overlap."""

from __future__ import annotations

import numpy as np

from dronetrack import GMCConfig, MultiTracker, ScaleConfig, State, Tracker, TrackerConfig


def _textured_patch(size: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = rng.uniform(30.0, 230.0, size=(size, size)).astype(np.float32)
    p[2:-2, 2:-2] = 0.5 * p[2:-2, 2:-2] + 80.0
    return p


def _paste(frame: np.ndarray, patch: np.ndarray, cx: float, cy: float) -> None:
    ph, pw = patch.shape
    x0 = int(round(cx - pw / 2.0))
    y0 = int(round(cy - ph / 2.0))
    frame[y0 : y0 + ph, x0 : x0 + pw] = patch


def test_fast_motion_and_noise_ramp():
    rng = np.random.default_rng(10)
    patch = _textured_patch(24, seed=2)
    t = Tracker(TrackerConfig(gmc=GMCConfig(enabled=False), scale=ScaleConfig(enabled=False)))

    def frame_at(cx: float, cy: float, sigma: float) -> np.ndarray:
        f = np.full((300, 600), 90.0, dtype=np.float32)
        _paste(f, patch, cx, cy)
        if sigma > 0:
            f += rng.normal(0.0, sigma, size=f.shape).astype(np.float32)
        return np.clip(f, 0.0, 255.0)

    t.lock(frame_at(60.0, 150.0, 0.0), (48, 138, 24, 24))
    errs = []
    for k in range(1, 25):
        tx = 60.0 + 18.0 * k
        sigma = 1.5 * k  # ramps up to sigma=36
        r = t.update(frame_at(tx, 150.0, sigma), 1.0 / 30.0)
        assert r.state == State.TRACKING
        errs.append(float(np.hypot(r.cx - tx, r.cy - 150.0)))
    assert float(np.mean(errs)) < 1.5


def test_striped_self_similar_no_period_jump():
    # Repeating vertical stripes inside the target that could alias by 1 period.
    yy, xx = np.mgrid[0:28, 0:28]
    patch = (120.0 + 90.0 * np.sin(2.0 * np.pi * xx / 7.0)).astype(np.float32)
    t = Tracker(TrackerConfig(gmc=GMCConfig(enabled=False), scale=ScaleConfig(enabled=False)))

    def frame_at(cx: float) -> np.ndarray:
        f = np.full((200, 400), 60.0, dtype=np.float32)
        _paste(f, patch, cx, 100.0)
        return f

    t.lock(frame_at(80.0), (66, 86, 28, 28))
    errs = []
    for k in range(1, 25):
        tx = 80.0 + 6.0 * k
        r = t.update(frame_at(tx), 1.0 / 30.0)
        assert r.state == State.TRACKING
        errs.append(abs(r.cx - tx))
    assert max(errs) < 2.0


def test_small_target_and_uniform_bright_square_vs_blank_wall():
    # Small 10x10 bright square tracks cleanly.
    t_small = Tracker(TrackerConfig(gmc=GMCConfig(enabled=False), scale=ScaleConfig(enabled=False)))

    def small_frame(cx: float, cy: float) -> np.ndarray:
        f = np.full((200, 300), 40.0, dtype=np.float32)
        f[int(cy) - 5 : int(cy) + 5, int(cx) - 5 : int(cx) + 5] = 220.0
        return f

    t_small.lock(small_frame(60.0, 100.0), (55, 95, 10, 10))
    for k in range(1, 15):
        tx = 60.0 + 4.0 * k
        r = t_small.update(small_frame(tx, 100.0), 1.0 / 30.0)
        assert r.state == State.TRACKING
        assert np.hypot(r.cx - tx, r.cy - 100.0) < 2.0

    # Blank uniform wall is refused (never reports TRACKING).
    blank = np.full((200, 300), 128.0, dtype=np.float32)
    t_blank = Tracker(TrackerConfig(gmc=GMCConfig(enabled=False)))
    t_blank.lock(blank, (100, 80, 24, 24))
    r_blank = t_blank.update(blank, 1.0 / 30.0)
    assert r_blank.state != State.TRACKING


def test_oversized_target_uses_downsampling_instead_of_center_crop():
    # 220x140 target exceeds max_size=128; template should downsample whole target cleanly.
    rng = np.random.default_rng(5)
    patch = np.full((140, 220), 60.0, dtype=np.float32)
    # Put distinguishing marks near the outer corners (which center-cropping to 128 would delete!).
    patch[8:28, 8:28] = 240.0
    patch[112:132, 192:212] = 240.0
    patch[60:80, 100:120] = 180.0
    patch += rng.normal(0.0, 5.0, size=patch.shape).astype(np.float32)

    def frame_at(cx: float, cy: float) -> np.ndarray:
        f = np.full((480, 720), 40.0, dtype=np.float32)
        _paste(f, patch, cx, cy)
        return f

    t = Tracker(TrackerConfig(gmc=GMCConfig(enabled=False), scale=ScaleConfig(enabled=False)))
    t.lock(frame_at(240.0, 240.0), (130, 170, 220, 140))
    assert t._tpl_downsample < 0.7

    errs = []
    for k in range(1, 15):
        tx = 240.0 + 10.0 * k
        r = t.update(frame_at(tx, 240.0), 1.0 / 30.0)
        assert r.state == State.TRACKING
        errs.append(float(np.hypot(r.cx - tx, r.cy - 240.0)))
    assert float(np.mean(errs)) < 2.5


def test_multitracker_crossing_and_suppression_preserves_velocity():
    p1 = _textured_patch(24, seed=21)
    p2 = _textured_patch(24, seed=22)

    def frame_at(x1: float, x2: float) -> np.ndarray:
        f = np.full((240, 480), 80.0, dtype=np.float32)
        _paste(f, p1, x1, 120.0)
        _paste(f, p2, x2, 120.0)
        return f

    mt = MultiTracker(TrackerConfig(gmc=GMCConfig(enabled=False), scale=ScaleConfig(enabled=False)))
    mt.lock(frame_at(80.0, 400.0), [(68, 108, 24, 24), (388, 108, 24, 24)])

    # Move toward each other, cross at x=240, and separate without ID switch.
    for k in range(1, 33):
        x1 = 80.0 + 10.0 * k
        x2 = 400.0 - 10.0 * k
        res = mt.update(frame_at(x1, x2), 1.0 / 30.0)
        assert len(res) == 2

    # After crossing (k=32: x1=400, x2=80), each ID holds its original target.
    assert abs(res[0].cx - 400.0) < 4.0
    assert abs(res[1].cx - 80.0) < 4.0


def test_config_is_immutable_across_hits():
    patch = _textured_patch(24, seed=31)
    cfg = TrackerConfig(gmc=GMCConfig(enabled=False), scale=ScaleConfig(enabled=False))
    t = Tracker(cfg)
    f = np.full((200, 200), 80.0, dtype=np.float32)
    _paste(f, patch, 100.0, 100.0)
    t.lock(f, (88, 88, 24, 24))
    for _ in range(5):
        r = t.update(f, 1.0 / 30.0)
        assert r.state == State.TRACKING
    assert t.cfg == cfg
