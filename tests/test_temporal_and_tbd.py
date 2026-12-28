"""Unit tests for CMC temporal frame stacking, Hungarian assignment, and ByteTrack+TBD."""

from __future__ import annotations

import itertools
import math

import numpy as np

from dronetrack import (
    ByteTrackTBD,
    Detection,
    GMCConfig,
    MultiTracker,
    State,
    TBDConfig,
    TemporalFrameBuffer,
    TrackerConfig,
    linear_sum_assignment,
    warp_shift,
)


def test_warp_shift_aligns_translated_image():
    rng = np.random.default_rng(1)
    img = rng.integers(20, 230, size=(80, 100), dtype=np.uint8)
    shifted = warp_shift(img, 6.0, -4.0)
    # Interior region shifted by (+6, -4) matches source exactly.
    assert np.array_equal(shifted[0:70, 10:95], img[4:74, 4:89])


def test_temporal_buffer_cancels_pan_and_highlights_moving_target():
    rng = np.random.default_rng(7)
    canvas = rng.normal(120, 30, size=(240, 320)).clip(0, 255).astype(np.uint8)
    # Smooth texture slightly so phase correlation locks cleanly.
    canvas = ((canvas.astype(np.float32) + np.roll(canvas, 1, axis=1) + np.roll(canvas, 1, axis=0)) / 3.0).astype(
        np.uint8
    )

    buf = TemporalFrameBuffer(lag_far=4, lag_near=1, gmc_cfg=GMCConfig(downsample=2))
    triplet = None
    for k in range(6):
        ox, oy = 40 + 4 * k, 30 - 2 * k
        frame = canvas[oy : oy + 160, ox : ox + 200].copy()
        # Draw a small moving target moving right by +6 px/frame in frame coordinates.
        tx, ty = 60 + 6 * k, 80
        frame[ty - 4 : ty + 4, tx - 4 : tx + 4] = 250
        triplet, _ = buf.push(frame)

    assert triplet is not None and triplet.shape == (160, 200, 3) and triplet.dtype == np.uint8
    # Static background region away from borders and target should cancel across ch0 and ch2.
    bg_diff = np.abs(triplet[20:60, 20:140, 0].astype(np.float32) - triplet[20:60, 20:140, 2].astype(np.float32))
    assert float(bg_diff.mean()) < 4.0

    # Moving target location at frame k=5 (tx=90, ty=80) must pop out strongly in ch2 vs ch0.
    tgt_diff = np.abs(triplet[76:84, 86:94, 2].astype(np.float32) - triplet[76:84, 86:94, 0].astype(np.float32))
    assert float(tgt_diff.mean()) > 60.0


def test_linear_sum_assignment_matches_bruteforce():
    rng = np.random.default_rng(42)
    for shape in [(4, 4), (3, 5), (5, 3), (1, 4), (4, 1)]:
        cost = rng.uniform(0.0, 10.0, size=shape)
        r_ind, c_ind = linear_sum_assignment(cost)
        got = float(cost[r_ind, c_ind].sum())

        n_r, n_c = shape
        if n_r <= n_c:
            best = min(
                sum(cost[r, p[r]] for r in range(n_r))
                for p in itertools.permutations(range(n_c), n_r)
            )
        else:
            best = min(
                sum(cost[p[c], c] for c in range(n_c))
                for p in itertools.permutations(range(n_r), n_c)
            )
        assert abs(got - best) < 1e-9


def test_tbd_rejects_static_clutter_and_confirms_moving_and_highconf_hover():
    tbd = ByteTrackTBD(TBDConfig())
    dt = 1.0 / 30.0

    # Feed 8 frames with:
    # 1) Static moderate-conf false alarm (conf=0.52) drifting with camera pan (+5, 0)
    # 2) Genuine moving drone (conf=0.48, moving +4 px/f relative to background)
    # 3) Genuine high-conf hovering drone (conf=0.84, stationary relative to background)
    sx, sy = 100.0, 100.0
    mx, my = 250.0, 200.0
    hx, hy = 400.0, 120.0
    out = []
    for k in range(8):
        cam = (5.0, 0.0) if k > 0 else (0.0, 0.0)
        sx += cam[0]
        hx += cam[0]
        mx += cam[0] + 4.0
        dets = [
            Detection(sx, sy, 24.0, 18.0, confidence=0.52),
            Detection(mx, my, 20.0, 16.0, confidence=0.48),
            Detection(hx, hy, 22.0, 16.0, confidence=0.84),
        ]
        out = tbd.update(dets, dt, cam_shift=cam, frame_shape=(480, 640))

    # Static clutter must NOT confirm; moving drone and high-conf hover MUST confirm.
    assert len(out) == 2
    xs = sorted(r.cx for r in out)
    assert abs(xs[0] - mx) < 3.0
    assert abs(xs[1] - hx) < 3.0

    # Stage-2 ByteTrack recovery: drop moving drone confidence to 0.18 (below high_conf=0.35).
    mx += 4.0
    out_low = tbd.update(
        [Detection(mx, my, 20.0, 16.0, confidence=0.18)],
        dt,
        cam_shift=(0.0, 0.0),
        frame_shape=(480, 640),
    )
    tracked = [r for r in out_low if r.state == State.TRACKING]
    assert len(tracked) == 1 and abs(tracked[0].cx - mx) < 3.0


def test_multitracker_cold_start_crossing_targets_preserve_ids():
    mt = MultiTracker(TrackerConfig(gmc=GMCConfig(enabled=False)))
    blank = np.full((320, 400), 120, dtype=np.uint8)
    dt = 1.0 / 30.0

    # Two drones approaching on crossing diagonals.
    id_a = id_b = None
    for k in range(18):
        ax, ay = 80.0 + 10.0 * k, 80.0 + 6.0 * k
        bx, by = 80.0 + 10.0 * k, 200.0 - 6.0 * k
        dets = [
            Detection(ax, ay, 24.0, 18.0, confidence=0.75),
            Detection(bx, by, 24.0, 18.0, confidence=0.75),
        ]
        res = mt.step(blank, dt, detections=dets)
        if k == 5:
            assert len(res) == 2
            res_sorted = sorted(res, key=lambda r: r.cy)
            id_a, id_b = res_sorted[0].target_id, res_sorted[1].target_id
        elif k == 17:
            by_id = {r.target_id: r for r in res}
            assert id_a in by_id and id_b in by_id
            # After crossing at k=10, target A (started top) is now below target B.
            assert math.hypot(by_id[id_a].cx - ax, by_id[id_a].cy - ay) < 5.0
            assert math.hypot(by_id[id_b].cx - bx, by_id[id_b].cy - by) < 5.0
