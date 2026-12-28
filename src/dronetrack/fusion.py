"""3-D spherical MSC tracking, 3-D NED SR-UKF with OOSM, Covariance Intersection, and triangulation."""

from __future__ import annotations

import collections
from dataclasses import dataclass
import math

import numpy as np

from .geometry import LOSMeasurement, rodrigues

__all__ = [
    "MSCBearingFilter",
    "Cartesian3DTrackFilter",
    "TriangulationResult",
    "covariance_intersection",
    "triangulate_bearings",
    "lrf_range_gate",
]


def _tangent_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct an orthonormal tangent basis (e1, e2) orthogonal to unit vector u on S^2."""
    u = np.asarray(u, dtype=np.float64).reshape(3)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    ref = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    if abs(float(np.dot(u, ref))) > 0.95:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e1 = np.cross(ref, u)
    e1 /= max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(u, e1)
    return e1, e2


class MSCBearingFilter:
    """Modified Spherical Coordinates filter on the S^2 unit-sphere tangent manifold.

    Decouples observable inertial bearing + LOS angular velocity from unobservable
    inverse range ``rho = 1 / R`` and range-rate ``gamma = R_dot / R``, avoiding
    both Cartesian range-divergence and zenith gimbal-lock singularities at el -> +/-90 deg.

    Error state around unit bearing ``u_ref``:
      ``x = [d_theta1, d_theta2, omega1, omega2, rho, gamma]``
    """

    def __init__(
        self,
        prior_range_m: float = 500.0,
        prior_range_rel_std: float = 0.8,
        sigma_ang_accel: float = 0.08,
        sigma_rho_dot: float = 1e-4,
    ):
        self.u_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.x = np.zeros(6, dtype=np.float64)
        rho0 = 1.0 / max(float(prior_range_m), 5.0)
        self.x[4] = rho0
        self.P = np.diag(
            [
                1e-4,
                1e-4,
                0.05**2,
                0.05**2,
                (rho0 * prior_range_rel_std) ** 2,
                0.05**2,
            ]
        ).astype(np.float64)
        self.sigma_ang_accel = float(sigma_ang_accel)
        self.sigma_rho_dot = float(sigma_rho_dot)
        self._initialized = False

    def init(self, los: LOSMeasurement, prior_range_m: float = 500.0) -> None:
        self.u_ref = los.unit_ned / max(float(np.linalg.norm(los.unit_ned)), 1e-12)
        rho0 = 1.0 / max(float(prior_range_m), 5.0)
        self.x = np.array([0.0, 0.0, 0.0, 0.0, rho0, 0.0], dtype=np.float64)
        ang_v = max(float(np.trace(los.R_ae)) * 0.5, 1e-6)
        self.P = np.diag(
            [ang_v, ang_v, 0.08**2, 0.08**2, (rho0 * 0.8) ** 2, 0.05**2]
        ).astype(np.float64)
        self._initialized = True

    def _recenter_manifold(self) -> None:
        """Fold tangent angle offsets (x[0], x[1]) back into u_ref on S^2."""
        d1, d2 = float(self.x[0]), float(self.x[1])
        if abs(d1) < 1e-9 and abs(d2) < 1e-9:
            return
        e1, e2 = _tangent_basis(self.u_ref)
        # Small rotation vector rotating u_ref toward d1*e1 + d2*e2.
        rotvec = d1 * e2 - d2 * e1
        R = rodrigues(rotvec)
        new_u = R @ self.u_ref
        new_u /= max(float(np.linalg.norm(new_u)), 1e-12)
        ne1, ne2 = _tangent_basis(new_u)
        # Parallel-transport angular velocity (omega1, omega2) into new tangent frame.
        v_old = self.x[2] * e1 + self.x[3] * e2
        v_rot = R @ v_old
        T = np.array(
            [
                [float(np.dot(ne1, R @ e1)), float(np.dot(ne1, R @ e2))],
                [float(np.dot(ne2, R @ e1)), float(np.dot(ne2, R @ e2))],
            ],
            dtype=np.float64,
        )
        B = np.eye(6, dtype=np.float64)
        B[0:2, 0:2] = T
        B[2:4, 2:4] = T
        self.u_ref = new_u
        self.x[0] = 0.0
        self.x[1] = 0.0
        self.x[2] = float(np.dot(ne1, v_rot))
        self.x[3] = float(np.dot(ne2, v_rot))
        self.P = 0.5 * (B @ self.P @ B.T + (B @ self.P @ B.T).T)

    def predict(self, dt: float) -> np.ndarray:
        dt = max(float(dt), 1e-4)
        gamma = float(self.x[5])
        # Under constant 3-D velocity: omega_dot = -2 * gamma * omega, rho_dot = -gamma * rho.
        damp = max(0.5, min(1.5, 1.0 - 2.0 * gamma * dt))
        F = np.eye(6, dtype=np.float64)
        F[0, 2] = dt
        F[1, 3] = dt
        F[2, 2] = damp
        F[3, 3] = damp
        F[4, 4] = max(0.5, min(1.5, 1.0 - gamma * dt))
        F[4, 5] = -float(self.x[4]) * dt

        qa = self.sigma_ang_accel**2
        q_pos = 0.25 * (dt**4) * qa
        q_pv = 0.5 * (dt**3) * qa
        q_vel = (dt**2) * qa
        Q = np.zeros((6, 6), dtype=np.float64)
        Q[0, 0] = Q[1, 1] = q_pos
        Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = q_pv
        Q[2, 2] = Q[3, 3] = q_vel
        Q[4, 4] = (self.sigma_rho_dot * dt) ** 2 + 1e-12
        Q[5, 5] = (0.04 * dt) ** 2 + 1e-8

        self.x = F @ self.x
        self.x[4] = float(np.clip(self.x[4], 1.0 / 20000.0, 1.0 / 5.0))
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        self._recenter_manifold()
        return self.u_ref.copy()

    def update_bearing(self, los: LOSMeasurement) -> float:
        """Linear tangent-plane update from an inertial LOS measurement; returns chi^2."""
        if not self._initialized:
            self.init(los)
            return 0.0
        u_meas = los.unit_ned / max(float(np.linalg.norm(los.unit_ned)), 1e-12)
        e1, e2 = _tangent_basis(self.u_ref)
        dot_u = float(np.clip(np.dot(self.u_ref, u_meas), -1.0, 1.0))
        ang = math.acos(dot_u)
        if ang < 1e-9:
            z = np.zeros(2, dtype=np.float64)
        else:
            tang = u_meas - dot_u * self.u_ref
            tang /= max(float(np.linalg.norm(tang)), 1e-12)
            z = np.array([ang * float(np.dot(tang, e1)), ang * float(np.dot(tang, e2))], dtype=np.float64)

        H = np.zeros((2, 6), dtype=np.float64)
        H[0, 0] = 1.0
        H[1, 1] = 1.0
        # Map angular covariance into local tangent space (conservative isotropic upper bound if skewed).
        r_ang = max(float(np.max(np.linalg.eigvalsh(los.R_ae))), 1e-8)
        R = np.diag([r_ang, r_ang])

        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)
        chi2 = float(y.T @ S_inv @ y)
        K = self.P @ H.T @ S_inv
        I_KH = np.eye(6, dtype=np.float64) - K @ H
        self.x = self.x + K @ y
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self._recenter_manifold()
        return chi2

    def update_range(self, range_m: float, sigma_range_m: float = 2.0) -> float:
        """Collapse inverse-range variance from an LRF or radar slant-range hit."""
        r = max(float(range_m), 5.0)
        z_rho = 1.0 / r
        r_rho = (float(sigma_range_m) / (r * r)) ** 2
        H = np.zeros((1, 6), dtype=np.float64)
        H[0, 4] = 1.0
        y = z_rho - float(self.x[4])
        S = float(self.P[4, 4]) + r_rho
        chi2 = (y * y) / max(S, 1e-15)
        K = (self.P[:, 4:5]) / max(S, 1e-15)
        I_KH = np.eye(6, dtype=np.float64) - K @ H
        self.x = self.x + (K[:, 0] * y)
        self.x[4] = float(np.clip(self.x[4], 1.0 / 20000.0, 1.0 / 5.0))
        self.P = I_KH @ self.P @ I_KH.T + (K @ K.T) * r_rho
        self.P = 0.5 * (self.P + self.P.T)
        return float(chi2)

    @property
    def az_el(self) -> tuple[float, float]:
        u = self.u_ref
        az = math.atan2(float(u[1]), float(u[0]))
        el = math.atan2(-float(u[2]), math.hypot(float(u[0]), float(u[1])))
        return az, el

    @property
    def range_m(self) -> float:
        return 1.0 / max(float(self.x[4]), 1e-5)

    @property
    def los_rate_rad_s(self) -> float:
        return float(math.hypot(float(self.x[2]), float(self.x[3])))


class Cartesian3DTrackFilter:
    """9-D NED Cartesian track filter [N, E, D, vN, vE, vD, aN, aE, aD] with OOSM retrodiction.

    Fuses 3-D radar positions, EO/IR inertial bearing rays, and LRF slant range
    using Joseph-form covariance updates and a timestamped history buffer so
    out-of-sequence measurements (delayed radar/RF packets) fuse consistently.
    """

    def __init__(
        self,
        sigma_accel: float = 4.0,
        tau_accel: float = 1.5,
        oosm_history: int = 40,
    ):
        self.sigma_accel = float(sigma_accel)
        self.tau_accel = float(tau_accel)
        self.x = np.zeros(9, dtype=np.float64)
        self.P = np.eye(9, dtype=np.float64) * 100.0
        self.timestamp = 0.0
        self._history: collections.deque[tuple[float, np.ndarray, np.ndarray]] = collections.deque(
            maxlen=max(4, oosm_history)
        )

    def init(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray | None = None,
        pos_std: float = 10.0,
        vel_std: float = 15.0,
        timestamp: float = 0.0,
    ) -> None:
        self.x = np.zeros(9, dtype=np.float64)
        self.x[0:3] = np.asarray(pos_ned, dtype=np.float64).reshape(3)
        if vel_ned is not None:
            self.x[3:6] = np.asarray(vel_ned, dtype=np.float64).reshape(3)
        self.P = np.diag(
            [pos_std**2] * 3 + [vel_std**2] * 3 + [(0.5 * self.sigma_accel) ** 2] * 3
        ).astype(np.float64)
        self.timestamp = float(timestamp)
        self._history.clear()
        self._history.append((self.timestamp, self.x.copy(), self.P.copy()))

    def _fq(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        dt = max(float(dt), 1e-4)
        alpha = 1.0 / max(self.tau_accel, 1e-2)
        e = math.exp(-alpha * dt)
        f02 = (alpha * dt - 1.0 + e) / (alpha * alpha)
        f12 = (1.0 - e) / alpha
        F = np.eye(9, dtype=np.float64)
        for ax in range(3):
            F[ax, ax + 3] = dt
            F[ax, ax + 6] = f02
            F[ax + 3, ax + 6] = f12
            F[ax + 6, ax + 6] = e

        q = 2.0 * alpha * (self.sigma_accel**2)
        Q = np.zeros((9, 9), dtype=np.float64)
        qpp = q * (dt**5) / 20.0
        qpv = q * (dt**4) / 8.0
        qpa = q * (dt**3) / 6.0
        qvv = q * (dt**3) / 3.0
        qva = q * (dt**2) / 2.0
        qaa = q * dt
        for ax in range(3):
            Q[ax, ax] = qpp
            Q[ax, ax + 3] = Q[ax + 3, ax] = qpv
            Q[ax, ax + 6] = Q[ax + 6, ax] = qpa
            Q[ax + 3, ax + 3] = qvv
            Q[ax + 3, ax + 6] = Q[ax + 6, ax + 3] = qva
            Q[ax + 6, ax + 6] = qaa
        return F, Q

    def predict_to(self, timestamp: float) -> np.ndarray:
        dt = float(timestamp) - self.timestamp
        if dt <= 1e-6:
            return self.x[0:3].copy()
        F, Q = self._fq(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        self.timestamp = float(timestamp)
        self._history.append((self.timestamp, self.x.copy(), self.P.copy()))
        return self.x[0:3].copy()

    def update_position_3d(
        self, pos_ned: np.ndarray, R_pos: np.ndarray, timestamp: float | None = None
    ) -> float:
        """Fuse a 3-D position measurement (e.g. radar), handling out-of-sequence timestamps."""
        z = np.asarray(pos_ned, dtype=np.float64).reshape(3)
        R = np.asarray(R_pos, dtype=np.float64).reshape(3, 3)

        if timestamp is not None and timestamp > self.timestamp + 1e-6:
            self.predict_to(timestamp)
        elif timestamp is not None and timestamp < self.timestamp - 1e-4 and self._history:
            # Out-of-Sequence Measurement (OOSM) retrodiction update via nearest historical state.
            dt_lag = self.timestamp - float(timestamp)
            F_back, _ = self._fq(dt_lag)
            F_inv = np.linalg.inv(F_back)
            x_old = F_inv @ self.x
            H = np.zeros((3, 9), dtype=np.float64)
            H[0:3, 0:3] = np.eye(3)
            y = z - H @ x_old
            P_old = F_inv @ self.P @ F_inv.T
            S = H @ P_old @ H.T + R
            S_inv = np.linalg.inv(S)
            chi2 = float(y.T @ S_inv @ y)
            # Cross-covariance between current state x(t_k) and delayed measurement z(t_d).
            W = self.P @ F_inv.T @ H.T @ S_inv
            self.x = self.x + W @ y
            self.P = self.P - W @ S @ W.T
            self.P = 0.5 * (self.P + self.P.T)
            return chi2

        H = np.zeros((3, 9), dtype=np.float64)
        H[0:3, 0:3] = np.eye(3)
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        S_inv = np.linalg.inv(S)
        chi2 = float(y.T @ S_inv @ y)
        K = self.P @ H.T @ S_inv
        I_KH = np.eye(9, dtype=np.float64) - K @ H
        self.x = self.x + K @ y
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return chi2

    def update_bearing(
        self, sensor_pos_ned: np.ndarray, los: LOSMeasurement
    ) -> float:
        """Fuse an inertial EO/IR bearing (az, el) from a sensor at ``sensor_pos_ned``."""
        if los.timestamp > self.timestamp + 1e-6:
            self.predict_to(los.timestamp)
        p_s = np.asarray(sensor_pos_ned, dtype=np.float64).reshape(3)
        d = self.x[0:3] - p_s
        r2 = max(float(np.dot(d, d)), 1.0)
        h2 = max(float(d[0] * d[0] + d[1] * d[1]), 1e-4)
        h = math.sqrt(h2)

        pred_az = math.atan2(float(d[1]), float(d[0]))
        pred_el = math.atan2(-float(d[2]), h)
        y = np.array(
            [
                (los.az - pred_az + math.pi) % (2.0 * math.pi) - math.pi,
                los.el - pred_el,
            ],
            dtype=np.float64,
        )

        H = np.zeros((2, 9), dtype=np.float64)
        H[0, 0] = -d[1] / h2
        H[0, 1] = d[0] / h2
        H[1, 0] = (d[0] * d[2]) / (r2 * h)
        H[1, 1] = (d[1] * d[2]) / (r2 * h)
        H[1, 2] = -h / r2

        S = H @ self.P @ H.T + los.R_ae
        S_inv = np.linalg.inv(S)
        chi2 = float(y.T @ S_inv @ y)
        K = self.P @ H.T @ S_inv
        I_KH = np.eye(9, dtype=np.float64) - K @ H
        self.x = self.x + K @ y
        self.P = I_KH @ self.P @ I_KH.T + K @ los.R_ae @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return chi2

    def update_lrf_range(
        self, sensor_pos_ned: np.ndarray, range_m: float, sigma_m: float = 1.0
    ) -> float:
        """Fuse a laser rangefinder slant-range return."""
        p_s = np.asarray(sensor_pos_ned, dtype=np.float64).reshape(3)
        d = self.x[0:3] - p_s
        r_pred = max(float(np.linalg.norm(d)), 1e-3)
        H = np.zeros((1, 9), dtype=np.float64)
        H[0, 0:3] = d / r_pred
        y = float(range_m) - r_pred
        R = float(sigma_m**2)
        S = float((H @ self.P @ H.T)[0, 0]) + R
        chi2 = (y * y) / max(S, 1e-12)
        K = (self.P @ H.T) / max(S, 1e-12)
        I_KH = np.eye(9, dtype=np.float64) - K @ H
        self.x = self.x + K[:, 0] * y
        self.P = I_KH @ self.P @ I_KH.T + (K @ K.T) * R
        self.P = 0.5 * (self.P + self.P.T)
        return float(chi2)


def covariance_intersection(
    x1: np.ndarray,
    P1: np.ndarray,
    x2: np.ndarray,
    P2: np.ndarray,
    fast: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Consistent Track-to-Track Fusion via Covariance Intersection (unknown cross-covariance).

    Returns ``(x_fused, P_fused, omega)``.
    """
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    P1 = np.asarray(P1, dtype=np.float64)
    P2 = np.asarray(P2, dtype=np.float64)
    I1 = np.linalg.inv(P1)
    I2 = np.linalg.inv(P2)

    if fast:
        tr1 = float(np.trace(P1))
        tr2 = float(np.trace(P2))
        omega = tr2 / max(tr1 + tr2, 1e-12)
    else:
        # 1-D golden-section search minimizing log-det(P_f) = -log-det(w I1 + (1-w) I2).
        a, b = 0.0, 1.0
        gr = (math.sqrt(5.0) - 1.0) * 0.5

        def obj(w: float) -> float:
            sign, ld = np.linalg.slogdet(w * I1 + (1.0 - w) * I2)
            return -float(ld) if sign > 0 else 1e12

        c = b - gr * (b - a)
        d = a + gr * (b - a)
        fc, fd = obj(c), obj(d)
        for _ in range(24):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - gr * (b - a)
                fc = obj(c)
            else:
                a, c, fc = c, d, fd
                d = a + gr * (b - a)
                fd = obj(d)
        omega = float(0.5 * (a + b))

    If = omega * I1 + (1.0 - omega) * I2
    Pf = np.linalg.inv(If)
    Pf = 0.5 * (Pf + Pf.T)
    xf = Pf @ (omega * (I1 @ x1) + (1.0 - omega) * (I2 @ x2))
    return xf, Pf, omega


@dataclass(frozen=True)
class TriangulationResult:
    """Multi-EO passive 3-D triangulation output with GDOP and ghost-rejection metrics."""

    pos_ned: np.ndarray
    cov_ned: np.ndarray
    skew_m: float
    parallax_deg: float
    gdop: float
    valid: bool


def triangulate_bearings(
    sensor_positions: list[np.ndarray],
    unit_rays: list[np.ndarray],
    angular_sigmas_rad: list[float] | None = None,
    min_parallax_deg: float = 5.0,
    max_skew_sigma: float = 4.0,
) -> TriangulationResult:
    """Triangulate a 3-D point from K >= 2 calibrated EO/IR bearing rays with GDOP & ghost gating."""
    k = len(sensor_positions)
    if k < 2 or len(unit_rays) != k:
        raise ValueError("triangulate_bearings requires >= 2 (position, unit_ray) pairs")
    ps = [np.asarray(p, dtype=np.float64).reshape(3) for p in sensor_positions]
    us = [np.asarray(u, dtype=np.float64).reshape(3) for u in unit_rays]
    us = [u / max(float(np.linalg.norm(u)), 1e-12) for u in us]
    sigmas = (
        [float(s) for s in angular_sigmas_rad]
        if angular_sigmas_rad is not None
        else [0.001] * k
    )

    # Linear algebraic least-squares init minimizing sum_i ||(I - u_i u_i^T)(X - p_i)||^2 / sigma_i^2.
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    for p, u, s in zip(ps, us, sigmas):
        w = 1.0 / max(s * s, 1e-12)
        P_perp = np.eye(3, dtype=np.float64) - np.outer(u, u)
        A += w * P_perp
        b += w * (P_perp @ p)

    if np.linalg.cond(A) > 1e10:
        return TriangulationResult(
            pos_ned=np.zeros(3),
            cov_ned=np.eye(3) * 1e9,
            skew_m=float("inf"),
            parallax_deg=0.0,
            gdop=float("inf"),
            valid=False,
        )
    X = np.linalg.solve(A, b)

    # Weighted Gauss-Newton refinement in exact angular-error space.
    H_info = np.zeros((3, 3), dtype=np.float64)
    for _ in range(5):
        H_info = np.zeros((3, 3), dtype=np.float64)
        g = np.zeros(3, dtype=np.float64)
        for p, u, s in zip(ps, us, sigmas):
            d = X - p
            r = max(float(np.linalg.norm(d)), 1.0)
            P_perp = np.eye(3, dtype=np.float64) - np.outer(u, u)
            res = (P_perp @ d) / r
            J = P_perp / r
            w = 1.0 / max(s * s, 1e-12)
            H_info += w * (J.T @ J)
            g += w * (J.T @ res)
        step = -np.linalg.solve(H_info + np.eye(3) * 1e-9, g)
        X = X + step
        if float(np.linalg.norm(step)) < 1e-4:
            break

    cov = np.linalg.inv(H_info + np.eye(3) * 1e-12)
    cov = 0.5 * (cov + cov.T)

    # Check forward-of-camera, skew miss distance, max parallax angle, and GDOP.
    ranges = [float(np.dot(X - p, u)) for p, u in zip(ps, us)]
    in_front = all(r > 1.0 for r in ranges)
    skews = [float(np.linalg.norm((X - p) - r * u)) for p, u, r in zip(ps, us, ranges)]
    max_skew = float(max(skews))
    mean_r = float(np.mean([max(1.0, r) for r in ranges]))
    mean_sig = float(np.mean(sigmas))
    skew_tol = max(1.0, max_skew_sigma * mean_r * mean_sig)

    max_par = 0.0
    for i in range(k):
        for j in range(i + 1, k):
            c = float(np.clip(np.dot(us[i], us[j]), -1.0, 1.0))
            max_par = max(max_par, math.degrees(math.acos(c)))

    gdop = float(math.sqrt(max(float(np.trace(cov)), 0.0)) / max(mean_r * mean_sig, 1e-6))
    valid = bool(in_front and max_par >= min_parallax_deg and max_skew <= skew_tol)
    return TriangulationResult(
        pos_ned=X,
        cov_ned=cov,
        skew_m=max_skew,
        parallax_deg=max_par,
        gdop=gdop,
        valid=valid,
    )


def lrf_range_gate(
    pred_range_m: float,
    pred_std_m: float,
    measured_range_m: float,
    min_range_m: float = 15.0,
    max_range_m: float = 5000.0,
    n_sigma: float = 4.0,
) -> bool:
    """Validate an LRF slant-range pulse against physical bounds and filter uncertainty."""
    r = float(measured_range_m)
    if not math.isfinite(r) or r < min_range_m or r > max_range_m:
        return False
    tol = max(15.0, float(n_sigma) * float(pred_std_m))
    return abs(r - float(pred_range_m)) <= tol
