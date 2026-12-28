"""Unit tests for 3-D geometry, zoom LUT, RS de-skew, MSC/SR-UKF, CI, and triangulation."""

from __future__ import annotations

import math

import numpy as np

from dronetrack import (
    CameraIntrinsics,
    Cartesian3DTrackFilter,
    LOSMeasurement,
    MSCBearingFilter,
    PlatformPose,
    ZoomIntrinsicsLUT,
    covariance_intersection,
    deskew_rolling_shutter,
    eo_to_ir_homography,
    los_rates_inertial,
    lrf_range_gate,
    pixel_to_los,
    rotation_homography,
    triangulate_bearings,
)


def test_zoom_lut_and_distortion_roundtrip():
    c0 = CameraIntrinsics(fx=800.0, fy=800.0, cx=960.0, cy=540.0, k1=-0.08, k2=0.01)
    c1 = CameraIntrinsics(fx=2400.0, fy=2400.0, cx=980.0, cy=525.0, k1=-0.02, k2=0.0)
    lut = ZoomIntrinsicsLUT([(0.0, c0), (1.0, c1)])
    mid = lut.at(0.5)
    assert abs(mid.fx - 1600.0) < 1e-6 and abs(mid.cx - 970.0) < 1e-6

    xn, yn = c0.undistort_normalized(1250.0, 310.0)
    proj = c0.project_ray(np.array([xn, yn, 1.0]))
    assert proj is not None
    assert math.hypot(proj[0] - 1250.0, proj[1] - 310.0) < 1e-3


def test_pixel_to_los_rs_deskew_and_eo_ir_homography():
    intr = CameraIntrinsics(fx=1000.0, fy=1000.0, cx=500.0, cy=500.0, width=1000, height=1000, rs_row_dt=2e-5)
    pose = PlatformPose(gimbal_az=math.radians(30.0), gimbal_el=math.radians(15.0), omega_cam=(0.0, 0.2, 0.0))

    # Boresight center pixel maps directly to (az=30 deg, el=15 deg).
    los = pixel_to_los(500.0, 500.0, intr, pose)
    assert abs(math.degrees(los.az) - 30.0) < 1e-4
    assert abs(math.degrees(los.el) - 15.0) < 1e-4
    assert los.R_ae.shape == (2, 2) and np.all(np.linalg.eigvalsh(los.R_ae) > 0)

    # Rolling shutter de-skew shifts bottom row under yaw rate while leaving mid-row unchanged.
    u_mid, v_mid = deskew_rolling_shutter(500.0, 500.0, intr, pose.omega_cam)
    u_bot, _ = deskew_rolling_shutter(500.0, 900.0, intr, pose.omega_cam)
    assert abs(u_mid - 500.0) < 1e-6 and abs(u_bot - 500.0) > 1.0

    # EO -> IR co-registration and pure-rotation homography map boresight cleanly.
    intr_ir = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=256.0, width=640, height=512)
    H_ir = eo_to_ir_homography(intr, intr_ir, np.eye(3))
    pt = H_ir @ np.array([500.0, 500.0, 1.0])
    assert abs(pt[0] / pt[2] - 320.0) < 1e-6 and abs(pt[1] / pt[2] - 256.0) < 1e-6

    pose2 = PlatformPose(gimbal_az=math.radians(31.0), gimbal_el=math.radians(15.0))
    H_rot = rotation_homography(intr.K, intr.K, pose.R_world_to_cam, pose2.R_world_to_cam)
    assert H_rot.shape == (3, 3) and np.isfinite(H_rot).all()

    # Transport-theorem LOS rate: static pixel under +0.5 rad/s camera yaw around +Y_c gives +0.5 rad/s az_dot.
    p_yaw = PlatformPose(gimbal_az=0.0, gimbal_el=0.0, omega_cam=(0.0, 0.5, 0.0))
    az_dot, el_dot = los_rates_inertial(500.0, 500.0, 0.0, 0.0, intr, p_yaw)
    assert abs(az_dot - 0.5) < 1e-4 and abs(el_dot) < 1e-4


def test_msc_filter_handles_zenith_overhead_flyover_and_lrf_collapse():
    # Drone flies directly overhead through zenith (el = 89.5 deg -> 90 -> 88 deg): zero gimbal lock!
    msc = MSCBearingFilter(prior_range_m=500.0)
    dt = 0.05
    true_pos = np.array([-20.0, 0.2, -220.0], dtype=np.float64)
    vel = np.array([25.0, 0.0, 0.0], dtype=np.float64)

    for k in range(35):
        p = true_pos + vel * (k * dt)
        u = p / float(np.linalg.norm(p))
        az = math.atan2(float(u[1]), float(u[0]))
        el = math.atan2(-float(u[2]), math.hypot(float(u[0]), float(u[1])))
        los = LOSMeasurement(unit_ned=u, az=az, el=el, R_ae=np.diag([1e-6, 1e-6]), timestamp=k * dt)
        if k == 0:
            msc.init(los, prior_range_m=500.0)
        else:
            msc.predict(dt)
            msc.update_bearing(los)

    assert np.isfinite(msc.u_ref).all() and np.isfinite(msc.P).all()
    p_end = true_pos + vel * (34 * dt)
    u_end = p_end / float(np.linalg.norm(p_end))
    ang_err_deg = math.degrees(math.acos(float(np.clip(np.dot(msc.u_ref, u_end), -1.0, 1.0))))
    assert ang_err_deg < 0.5

    # Single LRF pulse collapses range error from 500 m prior to true ~220 m range!
    true_r = float(np.linalg.norm(p_end))
    msc.update_range(true_r, sigma_range_m=1.5)
    assert abs(msc.range_m - true_r) < 3.0


def test_cartesian_3d_filter_oosm_and_covariance_intersection():
    kf = Cartesian3DTrackFilter()
    kf.init(np.array([200.0, 100.0, -80.0]), np.array([15.0, -5.0, 0.0]), timestamp=0.0)
    true_v = np.array([15.0, -5.0, 0.0])

    for k in range(1, 15):
        t = k * 0.1
        p_true = np.array([200.0, 100.0, -80.0]) + true_v * t
        kf.update_position_3d(p_true, np.diag([4.0, 4.0, 4.0]), timestamp=t)

    # Inject a delayed out-of-sequence measurement (0.2s old) -> must remain finite & accurate.
    p_delayed = np.array([200.0, 100.0, -80.0]) + true_v * 1.2
    chi2 = kf.update_position_3d(p_delayed, np.diag([2.0, 2.0, 2.0]), timestamp=1.2)
    assert np.isfinite(chi2) and chi2 < 5.0
    p_now = np.array([200.0, 100.0, -80.0]) + true_v * 1.4
    assert float(np.linalg.norm(kf.x[0:3] - p_now)) < 2.0

    # LRF range gate check.
    assert lrf_range_gate(250.0, 10.0, 255.0)
    assert not lrf_range_gate(250.0, 10.0, 900.0)

    # Covariance Intersection consistency check.
    x1 = np.array([100.0, 50.0, -40.0])
    P1 = np.diag([16.0, 4.0, 9.0])
    x2 = np.array([101.0, 49.0, -41.0])
    P2 = np.diag([4.0, 16.0, 9.0])
    xf, Pf, w = covariance_intersection(x1, P1, x2, P2, fast=False)
    assert 0.0 <= w <= 1.0
    assert np.all(np.linalg.eigvalsh(Pf) > 0)
    # CI fusion improves determinant over both individual covariances.
    assert np.linalg.det(Pf) < min(np.linalg.det(P1), np.linalg.det(P2))


def test_multi_eo_triangulation_and_ghost_rejection():
    target = np.array([400.0, 300.0, -120.0], dtype=np.float64)
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([0.0, 250.0, 0.0])
    p3 = np.array([150.0, 0.0, 0.0])
    u1 = (target - p1) / np.linalg.norm(target - p1)
    u2 = (target - p2) / np.linalg.norm(target - p2)
    u3 = (target - p3) / np.linalg.norm(target - p3)

    res = triangulate_bearings([p1, p2, p3], [u1, u2, u3], [0.001, 0.001, 0.001])
    assert res.valid
    assert float(np.linalg.norm(res.pos_ned - target)) < 0.5
    assert res.parallax_deg > 15.0

    # Reject ghost rays with large skew miss distance.
    u2_ghost = np.array([0.9, 0.1, -0.43])
    u2_ghost /= np.linalg.norm(u2_ghost)
    bad = triangulate_bearings([p1, p2], [u1, u2_ghost], [0.001, 0.001])
    assert not bad.valid
