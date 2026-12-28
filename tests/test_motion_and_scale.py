"""Tests for IMM CV+Singer motion model (reversals, coasting, ORU) and 1-D fDSST scale."""

from __future__ import annotations

import math

import numpy as np

from dronetrack.config import MotionConfig, ScaleConfig
from dronetrack.motion import IMMFilter, _singer_fq
from dronetrack.scale import ScaleFilter


def test_singer_q_is_symmetric_positive_semidefinite():
    for dt in (1.0 / 240.0, 1.0 / 60.0, 1.0 / 30.0, 0.1, 0.5):
        F, Q = _singer_fq(dt, tau_m=0.15, sigma_a=2000.0)
        assert np.allclose(Q, Q.T, atol=1e-12)
        eigs = np.linalg.eigvalsh(Q)
        assert float(eigs.min()) >= -1e-9


def test_imm_two_point_velocity_init_no_dead_zone():
    dt = 1.0 / 30.0
    imm = IMMFilter(MotionConfig())
    imm.reset(100.0, 100.0)
    # Frame 1 moves +10 px -> velocity must initialize immediately.
    imm.predict(dt)
    imm.observe(110.0, 100.0, dt, sigma=2.5, is_anchor=True)
    px, py = imm.predict(dt)
    assert abs(px - 120.0) < 2.0
    assert abs(py - 100.0) < 1.0


def test_imm_sharp_direction_reversal():
    dt = 1.0 / 30.0
    imm = IMMFilter(MotionConfig())
    x = 100.0
    imm.reset(x, 100.0)
    for _ in range(20):
        x += 10.0
        imm.predict(dt)
        imm.observe(x, 100.0, dt, sigma=2.5, is_anchor=True)

    # Instantaneous reversal: +10 -> -10 px/frame.
    errs = []
    maneuver_probs = []
    for k in range(15):
        x -= 10.0
        px, _ = imm.predict(dt)
        errs.append(abs(px - x))
        imm.observe(x, 100.0, dt, sigma=2.5, is_anchor=True)
        maneuver_probs.append(imm.maneuver_prob)

    # Singer mode engages rapidly and prediction settles cleanly.
    assert max(maneuver_probs[:4]) > 0.65
    assert errs[5] < 4.0
    assert float(np.mean(errs[5:])) < 2.0


def test_imm_coast_advances_and_recovery_has_no_slingshot():
    dt = 1.0 / 30.0
    imm = IMMFilter(MotionConfig())
    x = 50.0
    imm.reset(x, 80.0)
    for _ in range(15):
        x += 8.0
        imm.predict(dt)
        imm.observe(x, 80.0, dt, sigma=2.5, is_anchor=True)

    # Coast 3 frames: positions must advance linearly, NOT freeze.
    coasts = []
    for _ in range(3):
        x += 8.0
        cx_c, _ = imm.coast(dt)
        coasts.append(cx_c)
    assert coasts[1] > coasts[0] + 4.0
    assert coasts[2] > coasts[1] + 4.0

    # Recover on frame 4 at true x + 8: velocity must stay near 240 px/s (no k*v spike).
    x += 8.0
    imm.predict(dt)
    imm.observe(x, 80.0, dt, sigma=2.5, is_anchor=True)
    assert abs(imm.vx - 240.0) < 35.0


def test_imm_oru_recovers_velocity_after_matcher_drift():
    dt = 1.0 / 30.0
    imm = IMMFilter(MotionConfig(use_oru=True))
    x = 100.0
    imm.reset(x, 100.0)
    for _ in range(6):
        x += 6.0
        imm.predict(dt)
        imm.observe(x, 100.0, dt, sigma=2.5, is_anchor=True)

    # 8 frames of slow backward drift on weak matcher bridge frames (is_anchor=False).
    drift_x = x
    for _ in range(8):
        x += 6.0
        drift_x -= 2.0
        imm.predict(dt)
        imm.observe(drift_x, 100.0, dt, sigma=15.0, is_anchor=False)

    # Detector recovers at true position x + 6 -> ORU rolls back and restores +180 px/s velocity.
    x += 6.0
    imm.predict(dt)
    imm.observe(x, 100.0, dt, sigma=2.5, is_anchor=True)
    assert abs(imm.vx - 180.0) < 25.0


def test_fdsst_tracks_target_growth_on_textured_background():
    rng = np.random.default_rng(19)
    h, w = 180, 180
    bg = rng.normal(110.0, 18.0, size=(h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    def render(size: float) -> np.ndarray:
        frame = bg.copy()
        r = size / 2.0
        dx = (xx - 90.0) / max(r, 1.0)
        dy = (yy - 90.0) / max(r, 1.0)
        inside = (np.abs(dx) <= 1.0) & (np.abs(dy) <= 1.0)
        # Distinct cross-pattern drone silhouette inside the box.
        arms = inside & ((np.abs(dx) < 0.25) | (np.abs(dy) < 0.25))
        ring = inside & ((dx * dx + dy * dy) <= 0.85)
        frame[ring] = 175.0
        frame[arms] = 240.0
        return frame

    sf = ScaleFilter(ScaleConfig())
    base_size = 16.0
    scale = 1.0
    sf.init(render(base_size), 90.0, 90.0, base_size, base_size, scale)

    for step in range(1, 35):
        true_size = base_size * (1.025 ** step)
        img = render(true_size)
        mult, ratio = sf.estimate(img, 90.0, 90.0, base_size, base_size, scale)
        scale *= mult
        sf.update(img, 90.0, 90.0, base_size, base_size, scale)

    est_size = base_size * scale
    true_final = base_size * (1.025 ** 34)
    rel_err = abs(est_size - true_final) / true_final
    assert rel_err < 0.15, f"expected ~{true_final:.1f}, got {est_size:.1f}"
