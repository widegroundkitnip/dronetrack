"""Pure-NumPy unit tests for zero-ML IRST point-target detection and high-speed ballistic tracking."""

from __future__ import annotations

import numpy as np

from dronetrack import (
    IRSTConfig,
    IRSTDetector,
    MotionConfig,
    MultiTracker,
    TrackerConfig,
    mpcm_snr_map,
    plume_leading_edge,
)
from dronetrack.motion import IMMFilter


def _make_cloud_and_target(h: int = 160, w: int = 200, tx: float = 110.0, ty: float = 75.0) -> np.ndarray:
    """Synthetic thermal scene with a sharp bright cloud edge and a dim 3x3 point target."""
    rng = np.random.default_rng(7)
    img = rng.normal(40.0, 2.0, size=(h, w))
    # Bright horizontal cloud deck across bottom half (strong straight step edge!).
    img[115:, :] += 85.0
    # Isolated dim point target (+35 intensity over sky, 3x3 Gaussian spot).
    yy, xx = np.mgrid[0:h, 0:w]
    img += 40.0 * np.exp(-0.5 * (((xx - tx) ** 2 + (yy - ty) ** 2) / (1.3 ** 2)))
    return np.clip(img, 0, 255).astype(np.uint8)


def test_mpcm_detects_dim_point_target_and_rejects_cloud_edge():
    img = _make_cloud_and_target(tx=110.0, ty=75.0)
    snr, _ = mpcm_snr_map(img, scales=(1, 2, 4), polarity="bright", plume_blend=0.0)
    # Cloud edge at y=115 should have near-zero MPCM response despite +85 step.
    edge_max = float(np.max(snr[110:122, 10:190]))
    target_peak = float(np.max(snr[71:80, 106:115]))
    assert target_peak > 6.0
    assert edge_max < 2.0

    det = IRSTDetector(IRSTConfig(scales=(1, 2, 4), snr_thresh=4.0, plume_blend=0.0, temporal_weight=0.0))
    dets = det.detect(img)
    assert len(dets) >= 1
    assert abs(dets[0].cx - 110.0) < 1.5
    assert abs(dets[0].cy - 75.0) < 1.5


def test_plume_leading_edge_shifts_aimpoint_toward_nose():
    img = np.full((120, 160), 25.0, dtype=np.float32)
    # Bright exhaust plume centered at x=70, body/nose extending forward to x=88 (+x velocity).
    img[58:63, 56:76] = 240.0  # bright plume
    img[59:62, 76:89] = 110.0  # cooler airframe nose
    nx, ny = plume_leading_edge(img, cx=68.0, cy=60.0, w=32.0, h=8.0, vx=400.0, vy=0.0, lead_ratio=0.45)
    assert nx > 76.0  # shifted well ahead of plume center toward nose
    assert abs(ny - 60.0) < 1.5


def test_high_speed_ballistic_coldstart_tracking():
    """Zero-ML IRST + high_speed_preset locks onto a fast 12 px/frame arcing projectile."""
    cfg = TrackerConfig.high_speed_preset(
        polarity="bright",
        plume_lead_ratio=0.0,
        gravity_px_s2=180.0,
        detector_weights="irst",
    )
    mt = MultiTracker(cfg)
    dt = 1.0 / 30.0
    x, y = 24.0, 130.0
    vx, vy = 360.0, -210.0  # ~12 px/frame horizontal + upward arc
    g = 180.0

    confirmed = 0
    errs = []
    for f in range(18):
        img = _make_cloud_and_target(h=180, w=280, tx=x, ty=y)
        res = mt.step(img, dt)
        if res:
            confirmed += 1
            errs.append(float(np.hypot(res[0].cx - x, res[0].cy - y)))
        x += vx * dt
        y += vy * dt + 0.5 * g * dt * dt
        vy += g * dt

    assert confirmed >= 10
    assert float(np.median(errs)) < 3.0


def test_imm_gravity_bias_and_speed_gate():
    filt = IMMFilter(
        MotionConfig(
            sigma_a_maneuver=5000.0,
            gravity_px_s2=300.0,
            speed_gate_scale=0.4,
            gate_floor_px=10.0,
        )
    )
    filt.reset(50.0, 50.0)
    dt = 1.0 / 30.0
    filt.observe(80.0, 50.0, dt)  # vx = 900 px/s -> 30 px/frame
    px, py = filt.predict(dt)
    assert px > 105.0
    assert py > 50.05  # gravity pulls +y downward
    # Velocity-adaptive gate admits a 11 px maneuver jump at 30 px/frame.
    assert filt.gate_allows(px + 11.0, py, target_size=8.0)
