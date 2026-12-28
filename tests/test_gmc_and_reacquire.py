"""Tests for GMC phase correlation, weighted NCC clutter immunity, BackTrack, and reacquisition."""

from __future__ import annotations

import numpy as np

from dronetrack import (
    GMCConfig,
    ReacquireConfig,
    ScaleConfig,
    State,
    TemplateConfig,
    Tracker,
    TrackerConfig,
)
from dronetrack.gmc import estimate_camera_shift
from dronetrack.image import patch_fractional
from dronetrack.ncc import PreparedTemplate, make_spatial_weight, match


def _textured_world(h: int, w: int, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(120.0, 35.0, size=(h, w)).astype(np.float32)
    # Add multi-scale structure (buildings/horizon/trees).
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    struct = 30.0 * np.sin(xx / 17.0) + 25.0 * np.cos(yy / 23.0) + 20.0 * np.sin((xx + yy) / 11.0)
    return np.clip(base + struct, 0.0, 255.0).astype(np.float32)


def _stamp_drone(frame: np.ndarray, cx: float, cy: float, size: int = 18, bright: float = 245.0) -> None:
    h, w = frame.shape
    r = size // 2
    x0, y0 = int(round(cx)) - r, int(round(cy)) - r
    x1, y1 = x0 + size, y0 + size
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return
    # High-contrast rotor/body cross on dark pad.
    frame[y0:y1, x0:x1] = 25.0
    mid_x, mid_y = (x0 + x1) // 2, (y0 + y1) // 2
    frame[mid_y - 2 : mid_y + 3, x0 + 2 : x1 - 2] = bright
    frame[y0 + 2 : y1 - 2, mid_x - 2 : mid_x + 3] = bright


def test_gmc_measures_large_ptz_whip_pan_and_zero_on_static():
    world = _textured_world(720, 1200)
    f0 = world[100:580, 300:940].copy()  # 480x640
    # Camera pans left by 120 px, up by 40 px -> image content shifts (+120, +40).
    f1 = world[60:540, 180:820].copy()
    dx, dy, conf = estimate_camera_shift(f0, f1)
    assert conf >= 3.5
    assert abs(dx - 120.0) < 2.0
    assert abs(dy - 40.0) < 2.0

    # Static frame returns zero shift.
    dx0, dy0, _ = estimate_camera_shift(f0, f0.copy())
    assert dx0 == 0.0 and dy0 == 0.0

    # Featureless flat sky returns zero shift.
    sky = np.full((480, 640), 180.0, dtype=np.float32)
    dxs, dys, _ = estimate_camera_shift(sky, sky)
    assert dxs == 0.0 and dys == 0.0


def test_weighted_ncc_resists_high_contrast_background_ring():
    h, w = 160, 240
    bg = np.full((h, w), 100.0, dtype=np.float32)
    # Strong static vertical treeline stripes across the scene.
    for x in range(20, w - 20, 14):
        bg[:, x : x + 4] = 220.0

    def render(tx: float, ty: float) -> np.ndarray:
        f = bg.copy()
        _stamp_drone(f, tx, ty, size=14, bright=240.0)
        return f

    f0 = render(70.0, 80.0)
    # 14x14 target with PAD=16 -> 30x30 model (78% background!).
    tpl = patch_fractional(f0, 70.0, 80.0, 30, 30)
    unweighted = PreparedTemplate.from_patch(tpl, weight=None)
    weighted = PreparedTemplate.from_patch(
        tpl, weight=make_spatial_weight(30, 30, 14.0, 14.0, bg_min=0.05)
    )

    # Shift target 7 px right (half a stripe period) so the background ring clashes.
    f1 = render(77.0, 80.0)
    m_unw = match(f1, unweighted, 77.0, 80.0, radius=14)
    m_wgt = match(f1, weighted, 77.0, 80.0, radius=14)

    err_unw = abs(m_unw.peak_x - 77.0)
    err_wgt = abs(m_wgt.peak_x - 77.0)
    assert err_wgt < 1.0, f"weighted NCC error too high: {err_wgt}"
    assert err_wgt < err_unw


def test_tracker_survives_120px_ptz_whip_pan():
    world = _textured_world(800, 1400, seed=55)
    cam_x, cam_y = 560, 160
    drone_wx, drone_wy = 700.0, 400.0

    def grab(cx_cam: int, cy_cam: int, dwx: float, dwy: float) -> tuple[np.ndarray, float, float]:
        f = world[cy_cam : cy_cam + 480, cx_cam : cx_cam + 640].copy()
        tx, ty = dwx - cx_cam, dwy - cy_cam
        _stamp_drone(f, tx, ty, size=24)
        return f, tx, ty

    t = Tracker(TrackerConfig(scale=ScaleConfig(enabled=False)))
    f0, tx0, ty0 = grab(cam_x, cam_y, drone_wx, drone_wy)
    t.lock(f0, (tx0 - 12, ty0 - 12, 24, 24))

    errs = []
    for k in range(1, 25):
        drone_wx += 3.0
        # Whip-pan camera violently on frames 6-8 (-110 px/frame -> +110 px image shift!).
        if 6 <= k <= 8:
            cam_x -= 110
        frame, tx, ty = grab(cam_x, cam_y, drone_wx, drone_wy)
        res = t.update(frame, 1.0 / 30.0)
        assert not res.lost, f"lost track at frame {k} during PTZ pan"
        errs.append(float(np.hypot(res.cx - tx, res.cy - ty)))

    assert float(np.median(errs)) < 2.5
    assert max(errs) < 6.0


def test_global_reacquire_recovers_after_occlusion_and_far_jump():
    rng = np.random.default_rng(99)
    bg = rng.normal(100.0, 8.0, size=(480, 640)).astype(np.float32)

    def render(pos: tuple[float, float] | None) -> np.ndarray:
        f = bg.copy()
        if pos is not None:
            _stamp_drone(f, pos[0], pos[1], size=24)
        return f

    cfg = TrackerConfig(
        gmc=GMCConfig(enabled=False),
        scale=ScaleConfig(enabled=False),
        reacquire=ReacquireConfig(coast_frames=2, confirm_frames=2, global_reacquire=True),
    )
    t = Tracker(cfg)
    t.lock(render((100.0, 120.0)), (88, 108, 24, 24))

    # Track 5 frames, occlude 6 frames, reappear 380 px away moving at 6 px/frame.
    for k in range(1, 6):
        r = t.update(render((100.0 + 4 * k, 120.0)), 1.0 / 30.0)
        assert r.state == State.TRACKING

    for _ in range(6):
        t.update(render(None), 1.0 / 30.0)

    recovered = False
    for k in range(8):
        tx, ty = 480.0 + 6.0 * k, 340.0
        r = t.update(render((tx, ty)), 1.0 / 30.0)
        if r.state == State.TRACKING and np.hypot(r.cx - tx, r.cy - ty) < 5.0:
            recovered = True
            break
    assert recovered, "global reacquirer failed to recover target 380 px away"


def test_backtrack_rejects_static_drift_and_adopts_valid_change():
    rng = np.random.default_rng(77)
    bg = rng.normal(100.0, 12.0, size=(240, 320)).astype(np.float32)
    cfg = TrackerConfig(
        gmc=GMCConfig(enabled=False),
        scale=ScaleConfig(enabled=False),
        template=TemplateConfig(enable_adaptation=True, backtrack_frames=3, learn_min_psr=6.0),
    )
    t = Tracker(cfg)

    def render(tx: float, ty: float, bright: float) -> np.ndarray:
        f = bg.copy()
        _stamp_drone(f, tx, ty, size=22, bright=bright)
        return f

    t.lock(render(80.0, 120.0, 245.0), (69, 109, 22, 22))
    # Genuine smooth target motion with gradual brightness shift -> should adopt updates.
    for k in range(1, 20):
        tx = 80.0 + 5.0 * k
        bright = max(170.0, 245.0 - 2.5 * k)
        r = t.update(render(tx, 120.0, bright), 1.0 / 30.0)
        assert r.state == State.TRACKING
        assert np.hypot(r.cx - tx, r.cy - 120.0) < 2.0
    assert t._verify_adopted >= 5

    # Feed a completely foreign patch to _maybe_adapt_template -> anchor/BackTrack must refuse it.
    before_refused = t._verify_refused
    foreign = rng.uniform(0, 255, size=t._anchor_tpl.shape).astype(np.float32)
    t._maybe_adapt_template(foreign, 200.0, 120.0)
    assert t._verify_refused == before_refused + 1
