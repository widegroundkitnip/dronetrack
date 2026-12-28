"""3-D camera/gimbal coordinate tree, dynamic zoom intrinsics, RS de-skew, and EO/IR co-registration."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

__all__ = [
    "CameraIntrinsics",
    "ZoomIntrinsicsLUT",
    "PlatformPose",
    "LOSMeasurement",
    "rodrigues",
    "rotation_homography",
    "eo_to_ir_homography",
    "pixel_to_los",
    "los_rates_inertial",
    "deskew_rolling_shutter",
]


def rodrigues(rotvec: np.ndarray) -> np.ndarray:
    """SO(3) exponential map exp([rotvec]_x) in pure NumPy."""
    v = np.asarray(rotvec, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(v))
    if theta < 1e-10:
        K = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + K
    k = v / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics with Brown-Conrady radial/tangential distortion."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 1920
    height: int = 1080
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    rs_row_dt: float = 0.0  # seconds per sensor row (0.0 = global shutter)

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )

    @property
    def K_inv(self) -> np.ndarray:
        return np.array(
            [
                [1.0 / self.fx, 0.0, -self.cx / self.fx],
                [0.0, 1.0 / self.fy, -self.cy / self.fy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def undistort_normalized(self, u: float, v: float, iters: int = 5) -> tuple[float, float]:
        """Convert distorted pixel (u, v) to undistorted normalized coordinates (x_n, y_n)."""
        xd = (float(u) - self.cx) / self.fx
        yd = (float(v) - self.cy) / self.fy
        if abs(self.k1) < 1e-12 and abs(self.k2) < 1e-12 and abs(self.p1) < 1e-12 and abs(self.p2) < 1e-12:
            return xd, yd
        x, y = xd, yd
        for _ in range(iters):
            r2 = x * x + y * y
            radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 * r2 * r2
            dx = 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x)
            dy = self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y
            x = (xd - dx) / max(radial, 1e-6)
            y = (yd - dy) / max(radial, 1e-6)
        return float(x), float(y)

    def project_ray(self, ray_cam: np.ndarray) -> tuple[float, float] | None:
        """Project a 3-D camera-frame vector (+Z forward, +X right, +Y down) into pixels."""
        r = np.asarray(ray_cam, dtype=np.float64).reshape(3)
        if r[2] <= 1e-6:
            return None
        x = r[0] / r[2]
        y = r[1] / r[2]
        r2 = x * x + y * y
        radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 * r2 * r2
        xd = x * radial + 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x)
        yd = y * radial + self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y
        return float(self.fx * xd + self.cx), float(self.fy * yd + self.cy)


class ZoomIntrinsicsLUT:
    """Piecewise-linear calibrated lookup table mapping zoom encoder z -> CameraIntrinsics.

    Captures continuous focal length changes and motorized-zoom principal point wander.
    """

    def __init__(self, stops: list[tuple[float, CameraIntrinsics]]):
        if not stops:
            raise ValueError("ZoomIntrinsicsLUT requires at least one calibration stop")
        self._stops = sorted(stops, key=lambda item: float(item[0]))
        self._zs = np.array([float(s[0]) for s in self._stops], dtype=np.float64)

    def at(self, zoom_encoder: float) -> CameraIntrinsics:
        z = float(zoom_encoder)
        if z <= self._zs[0]:
            return self._stops[0][1]
        if z >= self._zs[-1]:
            return self._stops[-1][1]
        idx = int(np.searchsorted(self._zs, z, side="right")) - 1
        idx = max(0, min(idx, len(self._stops) - 2))
        z0, c0 = self._stops[idx]
        z1, c1 = self._stops[idx + 1]
        t = (z - z0) / max(z1 - z0, 1e-9)
        lerp = lambda a, b: float(a + t * (b - a))
        return CameraIntrinsics(
            fx=lerp(c0.fx, c1.fx),
            fy=lerp(c0.fy, c1.fy),
            cx=lerp(c0.cx, c1.cx),
            cy=lerp(c0.cy, c1.cy),
            width=c0.width,
            height=c0.height,
            k1=lerp(c0.k1, c1.k1),
            k2=lerp(c0.k2, c1.k2),
            p1=lerp(c0.p1, c1.p1),
            p2=lerp(c0.p2, c1.p2),
            k3=lerp(c0.k3, c1.k3),
            rs_row_dt=lerp(c0.rs_row_dt, c1.rs_row_dt),
        )


def _rot_az_el_roll_ned(az: float, el: float, roll: float = 0.0) -> np.ndarray:
    """Rotation matrix R_{W->C} mapping NED world vectors to camera frame (+Z boresight, +X right, +Y down).

    At az=0, el=0, roll=0: camera +Z points North (+N), +X points East (+E), +Y points Down (+D).
    Positive azimuth turns clockwise toward East; positive elevation pitches upward (-D).
    """
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)
    cr, sr = math.cos(roll), math.sin(roll)

    # Boresight (+Z_c), Right (+X_c), Down (+Y_c) expressed in NED [N, E, D].
    z_ned = np.array([ce * ca, ce * sa, -se], dtype=np.float64)
    x0 = np.array([-sa, ca, 0.0], dtype=np.float64)
    y0 = np.array([se * ca, se * sa, ce], dtype=np.float64)
    x_ned = cr * x0 + sr * y0
    y_ned = -sr * x0 + cr * y0
    return np.vstack([x_ned, y_ned, z_ned])


@dataclass(frozen=True)
class PlatformPose:
    """Synchronized platform + gimbal pose at frame mid-exposure timestamp."""

    pos_ned: np.ndarray = None  # type: ignore[assignment]
    gimbal_az: float = 0.0  # rad, clockwise from North
    gimbal_el: float = 0.0  # rad, positive up
    gimbal_roll: float = 0.0  # rad
    omega_cam: tuple[float, float, float] = (0.0, 0.0, 0.0)  # inertial camera angular vel (rad/s) in cam frame
    R_boresight: np.ndarray | None = None  # optional calibrated 3x3 gimbal->camera boresight residual
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        if self.pos_ned is None:
            object.__setattr__(self, "pos_ned", np.zeros(3, dtype=np.float64))

    @property
    def R_world_to_cam(self) -> np.ndarray:
        R = _rot_az_el_roll_ned(self.gimbal_az, self.gimbal_el, self.gimbal_roll)
        if self.R_boresight is not None:
            R = np.asarray(self.R_boresight, dtype=np.float64).reshape(3, 3) @ R
        return R


@dataclass(frozen=True)
class LOSMeasurement:
    """Inertial Line-of-Sight ray and angular measurement in NED."""

    unit_ned: np.ndarray  # [u_N, u_E, u_D], ||u|| == 1
    az: float  # rad, clockwise from North
    el: float  # rad, positive up
    R_ae: np.ndarray  # 2x2 covariance on [az, el] (rad^2)
    timestamp: float


def deskew_rolling_shutter(
    u: float, v: float, intr: CameraIntrinsics, omega_cam: tuple[float, float, float]
) -> tuple[float, float]:
    """De-skew a rolling-shutter pixel (u, v) onto mid-frame reference exposure time."""
    if abs(intr.rs_row_dt) < 1e-12:
        return float(u), float(v)
    omega = np.asarray(omega_cam, dtype=np.float64)
    if float(np.linalg.norm(omega)) < 1e-9:
        return float(u), float(v)
    dt_row = (float(v) - 0.5 * intr.height) * intr.rs_row_dt
    xn, yn = intr.undistort_normalized(u, v)
    ray = np.array([xn, yn, 1.0], dtype=np.float64)
    # Rotate from exposure time t(v) back to mid-frame t_mid.
    R_corr = rodrigues(-omega * dt_row)
    ray_mid = R_corr @ ray
    proj = intr.project_ray(ray_mid)
    return proj if proj is not None else (float(u), float(v))


def rotation_homography(
    K_prev: np.ndarray,
    K_curr: np.ndarray,
    R_w2c_prev: np.ndarray,
    R_w2c_curr: np.ndarray,
) -> np.ndarray:
    """Exact pure-rotation + optical-zoom homography H_{prev->curr} = K_curr R_curr R_prev^T K_prev^-1."""
    H = K_curr @ R_w2c_curr @ R_w2c_prev.T @ np.linalg.inv(K_prev)
    if abs(H[2, 2]) > 1e-10:
        H = H / H[2, 2]
    return H


def eo_to_ir_homography(
    intr_eo: CameraIntrinsics,
    intr_ir: CameraIntrinsics,
    R_eo_to_ir: np.ndarray,
    t_eo_to_ir: np.ndarray | None = None,
    range_m: float | None = None,
) -> np.ndarray:
    """Co-registration homography mapping EO pixels to IR pixels (infinity or finite-range plane)."""
    R = np.asarray(R_eo_to_ir, dtype=np.float64).reshape(3, 3)
    M = R.copy()
    if t_eo_to_ir is not None and range_m is not None and range_m > 1.0:
        # Frontoparallel target plane n = [0, 0, 1]^T at range_m in EO frame.
        t = np.asarray(t_eo_to_ir, dtype=np.float64).reshape(3, 1)
        n = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
        M = R + (t @ n) / float(range_m)
    H = intr_ir.K @ M @ intr_eo.K_inv
    if abs(H[2, 2]) > 1e-10:
        H = H / H[2, 2]
    return H


def pixel_to_los(
    u: float,
    v: float,
    intr: CameraIntrinsics,
    pose: PlatformPose,
    pixel_cov: np.ndarray | None = None,
    pointing_sigma_rad: float = 0.0005,
    timing_sigma_s: float = 0.0005,
) -> LOSMeasurement:
    """Convert pixel (u, v) + pose into inertial NED LOS ray, (az, el), and exact 2x2 covariance."""
    u_ds, v_ds = deskew_rolling_shutter(u, v, intr, pose.omega_cam)
    R_c2w = pose.R_world_to_cam.T

    def _ray_and_ae(px: float, py: float) -> tuple[np.ndarray, float, float]:
        xn, yn = intr.undistort_normalized(px, py)
        ray_c = np.array([xn, yn, 1.0], dtype=np.float64)
        ray_c /= float(np.linalg.norm(ray_c))
        u_w = R_c2w @ ray_c
        u_w /= float(np.linalg.norm(u_w))
        az = math.atan2(float(u_w[1]), float(u_w[0]))
        horiz = math.hypot(float(u_w[0]), float(u_w[1]))
        el = math.atan2(-float(u_w[2]), horiz)
        return u_w, az, el

    u_w, az, el = _ray_and_ae(u_ds, v_ds)

    # Central-difference Jacobian J_u = d[az, el]/d[u, v].
    eps = 0.5
    _, az_px, el_px = _ray_and_ae(u_ds + eps, v_ds)
    _, az_mx, el_mx = _ray_and_ae(u_ds - eps, v_ds)
    _, az_py, el_py = _ray_and_ae(u_ds, v_ds + eps)
    _, az_my, el_my = _ray_and_ae(u_ds, v_ds - eps)

    def _wrap(d: float) -> float:
        return (d + math.pi) % (2.0 * math.pi) - math.pi

    J = np.array(
        [
            [_wrap(az_px - az_mx) / (2.0 * eps), _wrap(az_py - az_my) / (2.0 * eps)],
            [(el_px - el_mx) / (2.0 * eps), (el_py - el_my) / (2.0 * eps)],
        ],
        dtype=np.float64,
    )
    R_uv = (
        np.asarray(pixel_cov, dtype=np.float64).reshape(2, 2)
        if pixel_cov is not None
        else np.diag([4.0, 4.0])
    )
    slew_rate = float(np.linalg.norm(np.asarray(pose.omega_cam, dtype=np.float64)))
    extra_var = pointing_sigma_rad**2 + (slew_rate * timing_sigma_s) ** 2
    R_ae = J @ R_uv @ J.T + np.diag([extra_var, extra_var])
    R_ae = 0.5 * (R_ae + R_ae.T)
    return LOSMeasurement(unit_ned=u_w, az=az, el=el, R_ae=R_ae, timestamp=pose.timestamp)


def los_rates_inertial(
    u: float,
    v: float,
    du_dt: float,
    dv_dt: float,
    intr: CameraIntrinsics,
    pose: PlatformPose,
) -> tuple[float, float]:
    """Compute inertial LOS rates (az_dot, el_dot) via transport theorem (rad/s)."""
    xn, yn = intr.undistort_normalized(u, v)
    dxn = float(du_dt) / intr.fx
    dyn = float(dv_dt) / intr.fy
    r = np.array([xn, yn, 1.0], dtype=np.float64)
    dr = np.array([dxn, dyn, 0.0], dtype=np.float64)
    rn = float(np.linalg.norm(r))
    u_c = r / rn
    du_c = (dr - u_c * float(np.dot(u_c, dr))) / rn

    omega = np.asarray(pose.omega_cam, dtype=np.float64)
    R_c2w = pose.R_world_to_cam.T
    u_w = R_c2w @ u_c
    du_w = R_c2w @ (du_c + np.cross(omega, u_c))

    horiz_sq = max(float(u_w[0] ** 2 + u_w[1] ** 2), 1e-8)
    horiz = math.sqrt(horiz_sq)
    az_dot = float((u_w[0] * du_w[1] - u_w[1] * du_w[0]) / horiz_sq)
    el_dot = float(-du_w[2] / max(horiz, 1e-6))
    return az_dot, el_dot
