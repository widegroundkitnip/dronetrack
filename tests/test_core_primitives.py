"""Unit tests for image utilities, FFT NCC (uniform & weighted), PSR, and Gate."""

from __future__ import annotations

import numpy as np
import pytest

from dronetrack.config import GateConfig
from dronetrack.gate import Gate, signature, signed_signature, structure
from dronetrack.image import as_gray, box_sum, box_sums, padded_region, patch_fractional, resize
from dronetrack.ncc import (
    PreparedTemplate,
    correlation_surface,
    make_spatial_weight,
    match,
    next_fast_len,
    weighted_corr,
)
from dronetrack.psr import psr


def test_as_gray_rgb_vs_bgr():
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    frame[:, :, 0] = 100  # channel 0: B in BGR, R in RGB
    g_bgr = as_gray(frame, color_order="bgr")
    g_rgb = as_gray(frame, color_order="rgb")
    assert g_bgr.dtype == np.float32
    assert np.isclose(g_bgr[0, 0], 11.4, atol=0.1)
    assert np.isclose(g_rgb[0, 0], 29.9, atol=0.1)


def test_padded_region_interior_zero_copy_and_border_edge_pad():
    img = np.arange(100, dtype=np.float32).reshape(10, 10)
    roi, ox, oy = padded_region(img, 2, 3, 4, 5)
    assert (ox, oy) == (2, 3)
    assert np.shares_memory(roi, img)
    assert np.array_equal(roi, img[3:8, 2:6])

    roi_b, bx, by = padded_region(img, -2, -1, 5, 4)
    assert (bx, by) == (-2, -1)
    assert roi_b.shape == (4, 5)
    assert roi_b[0, 0] == img[0, 0]
    assert roi_b[3, 4] == img[2, 2]


def test_box_sum_matches_box_sums():
    rng = np.random.default_rng(0)
    img = rng.uniform(0, 255, size=(64, 80)).astype(np.float32)
    s1_only = box_sum(img, 9, 11)
    s1, s2 = box_sums(img, 9, 11)
    assert np.allclose(s1_only, s1, atol=1e-9)
    # Spot check a window directly.
    win = img[5:14, 7:18].astype(np.float64)
    assert np.isclose(s1[5, 7], win.sum())
    assert np.isclose(s2[5, 7], (win * win).sum())


def test_next_fast_len_smooth():
    for n in [1, 17, 129, 257, 346, 513, 1009]:
        m = next_fast_len(n)
        assert m >= n
        rem = m
        for p in (2, 3, 5):
            while rem % p == 0:
                rem //= p
        assert rem == 1


def test_weighted_ncc_exact_parity_with_direct_sliding():
    rng = np.random.default_rng(42)
    img = rng.uniform(20, 220, size=(48, 56)).astype(np.float32)
    tpl = img[14:32, 18:38].copy() + rng.normal(0, 2.0, size=(18, 20)).astype(np.float32)
    w = make_spatial_weight(20, 18, 10.0, 8.0, bg_min=0.05)
    prep = PreparedTemplate.from_patch(tpl, w)

    surface, x0, y0 = correlation_surface(img, prep, 28.0, 23.0, radius=6)
    assert surface is not None
    # Verify several positions directly against weighted_corr.
    for iy in range(0, surface.shape[0], 3):
        for ix in range(0, surface.shape[1], 3):
            patch = img[y0 + iy : y0 + iy + 18, x0 + ix : x0 + ix + 20]
            direct = weighted_corr(patch, tpl, w)
            assert np.isclose(surface[iy, ix], direct, atol=1e-10)


def test_subpixel_ncc_precision():
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)
    # Smooth textured Gaussian blob at fractional position.
    def render(cx, cy):
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        blob = 140.0 * np.exp(-r2 / (2.0 * 5.0 ** 2))
        tex = 25.0 * np.sin(0.5 * (xx - cx)) * np.cos(0.4 * (yy - cy)) * np.exp(-r2 / 50.0)
        return (50.0 + blob + tex).astype(np.float32)

    img0 = render(60.0, 60.0)
    tpl = patch_fractional(img0, 60.0, 60.0, 28, 28)
    errs = []
    for k in range(1, 13):
        tx = 60.0 + 0.25 * k
        ty = 60.0 + 0.20 * k
        m = match(render(tx, ty), tpl, tx, ty, radius=10)
        errs.append(np.hypot(m.peak_x - tx, m.peak_y - ty))
    assert float(np.mean(errs)) < 0.15


def test_psr_o1_matches_masked_reference():
    rng = np.random.default_rng(11)
    surf = rng.normal(0.1, 0.05, size=(41, 45))
    surf[20, 22] = 0.95

    got = psr(surf, exclude=5)
    mask = np.ones_like(surf, dtype=bool)
    mask[15:26, 17:28] = False
    ref = (0.95 - surf[mask].mean()) / surf[mask].std()
    assert np.isclose(got, ref, rtol=1e-10, atol=1e-10)


def test_gate_enforces_zero_psr_and_rejects_flat_patch():
    gate = Gate(GateConfig())
    rng = np.random.default_rng(3)
    textured = rng.uniform(0, 200, size=(24, 24)).astype(np.float32)
    flat = np.full((24, 24), 120.0, dtype=np.float32)

    # Explicit psr=0.0 must FAIL (never silently bypassed).
    ok, _, reason = gate.check(textured, score=0.95, sharpness=0.5, kind="template", psr=0.0)
    assert not ok
    assert reason == "low-template-psr"

    # Flat patch must fail variance/gradient even with high score & PSR.
    ok2, _, reason2 = gate.check(flat, score=0.99, sharpness=0.5, kind="template", psr=12.0)
    assert not ok2
    assert reason2 in ("flat-variance", "flat-gradient")

    # Textured patch with good PSR passes with calibrated confidence.
    ok3, conf3, reason3 = gate.check(textured, score=0.85, sharpness=0.4, kind="template", psr=10.0)
    assert ok3 and 0.0 < conf3 <= 1.0 and reason3 == "ok"


def test_resize_preserves_constant_and_shape():
    src = np.full((20, 30), 77.0, dtype=np.float32)
    out = resize(src, 15, 10)
    assert out.shape == (10, 15)
    assert np.allclose(out, 77.0)
