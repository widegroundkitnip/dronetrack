"""Motion models: 2-model IMM (CV + Singer) with Dual-R/ORU and EMA fallback."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .config import MotionConfig

__all__ = ["DT_FLOOR", "IMMFilter", "EMAPredictor", "make_motion_model"]

DT_FLOOR = 1.0 / 240.0

# 2x6 observation matrix picking position (x, y) from [x, y, vx, vy, ax, ay].
_H = np.zeros((2, 6), dtype=np.float64)
_H[0, 0] = 1.0
_H[1, 1] = 1.0
_I6 = np.eye(6, dtype=np.float64)


def _inv2x2(S: np.ndarray) -> tuple[np.ndarray, float]:
    """Analytic inverse and determinant of a 2x2 symmetric PD matrix."""
    a, b = float(S[0, 0]), float(S[0, 1])
    c, d = float(S[1, 0]), float(S[1, 1])
    det = a * d - b * c
    if det <= 1e-12:
        det = 1e-12
    inv = np.array([[d, -b], [-c, a]], dtype=np.float64) / det
    return inv, det


def _cv_fq(dt: float, sigma_a: float) -> tuple[np.ndarray, np.ndarray]:
    """6x6 constant-velocity transition and process noise (acceleration clamped to 0)."""
    F = np.eye(6, dtype=np.float64)
    F[0, 2] = dt
    F[1, 3] = dt
    F[4, 4] = 0.0
    F[5, 5] = 0.0

    q = sigma_a * sigma_a
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    block = np.array([[dt4 * 0.25, dt3 * 0.5], [dt3 * 0.5, dt2]], dtype=np.float64) * q
    Q = np.zeros((6, 6), dtype=np.float64)
    Q[np.ix_([0, 2], [0, 2])] = block
    Q[np.ix_([1, 3], [1, 3])] = block
    Q[4, 4] = 1e-6
    Q[5, 5] = 1e-6
    return F, Q


def _singer_fq(dt: float, tau_m: float, sigma_a: float) -> tuple[np.ndarray, np.ndarray]:
    """6x6 Singer correlated-acceleration transition and exact analytical Q."""
    alpha = 1.0 / max(tau_m, 1e-3)
    u = alpha * dt
    if u < 1e-3:
        # Small-u Taylor expansion avoids numerical cancellation.
        f02 = 0.5 * dt * dt
        f12 = dt
        f22 = 1.0 - u + 0.5 * u * u
        q = 2.0 * alpha * sigma_a * sigma_a
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        dt5 = dt4 * dt
        b = np.array(
            [
                [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
                [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0],
                [dt3 / 6.0, dt2 / 2.0, dt],
            ],
            dtype=np.float64,
        ) * q
    else:
        e1 = math.exp(-u)
        e2 = e1 * e1
        f02 = (u - 1.0 + e1) / (alpha * alpha)
        f12 = (1.0 - e1) / alpha
        f22 = e1

        c = 2.0 * alpha * sigma_a * sigma_a
        a2 = alpha * alpha
        a3 = a2 * alpha
        a4 = a2 * a2
        a5 = a4 * alpha

        q00 = (1.0 - e2 + 2.0 * u + (2.0 / 3.0) * (u ** 3) - 2.0 * u * u - 4.0 * u * e1) / (2.0 * a5)
        q01 = (e2 + 1.0 - 2.0 * e1 + 2.0 * u * e1 - 2.0 * u + u * u) / (2.0 * a4)
        q02 = (1.0 - e2 - 2.0 * u * e1) / (2.0 * a3)
        q11 = (4.0 * e1 - 3.0 - e2 + 2.0 * u) / (2.0 * a3)
        q12 = (e2 + 1.0 - 2.0 * e1) / (2.0 * a2)
        q22 = (1.0 - e2) / (2.0 * alpha)
        b = np.array([[q00, q01, q02], [q01, q11, q12], [q02, q12, q22]], dtype=np.float64) * c

    F = np.eye(6, dtype=np.float64)
    F[0, 2] = dt
    F[0, 4] = f02
    F[1, 3] = dt
    F[1, 5] = f02
    F[2, 4] = f12
    F[3, 5] = f12
    F[4, 4] = f22
    F[5, 5] = f22

    Q = np.zeros((6, 6), dtype=np.float64)
    Q[np.ix_([0, 2, 4], [0, 2, 4])] = b
    Q[np.ix_([1, 3, 5], [1, 3, 5])] = b
    return F, Q


@dataclass
class _IMMSnapshot:
    xs: list[np.ndarray]
    Ps: list[np.ndarray]
    mu: np.ndarray
    x: np.ndarray
    P: np.ndarray
    vel_initialized: bool
    last_pos: tuple[float, float]
    obs_pos: tuple[float, float]
    obs_vel: tuple[float, float] | None
    gap_steps: int
    predicted_this_step: bool


class IMMFilter:
    """Two-model Interacting Multiple Model filter (Cruise CV + Maneuver Singer).

    Supports:
    - Two-point velocity initialization on the first measurement after lock.
    - Dual-R updates (tight trust for detector hits, PSR-inflated trust for matcher).
    - Mahalanobis innovation gating against the predicted state.
    - OC-SORT Observation-Centric Re-Update (ORU) after detector/occlusion gaps.
    - Full snapshot/restore for multi-target arbitration.
    """

    # Continuous-time Markov jump rates (1/s) calibrated so P(1/30 s) ~= [[0.92, 0.08], [0.25, 0.75]].
    _LAMBDA_01 = 2.95
    _LAMBDA_10 = 9.20

    @classmethod
    def _ctmc_pi(cls, dt: float) -> np.ndarray:
        """Exact 2-state continuous-time Markov transition matrix exp(Lambda * dt)."""
        dt = max(float(dt), DT_FLOOR)
        s = cls._LAMBDA_01 + cls._LAMBDA_10
        e = math.exp(-s * dt)
        p01 = (cls._LAMBDA_01 / s) * (1.0 - e)
        p10 = (cls._LAMBDA_10 / s) * (1.0 - e)
        return np.array([[1.0 - p01, p01], [p10, 1.0 - p10]], dtype=np.float64)

    def __init__(self, cfg: MotionConfig | None = None):
        self.cfg = cfg or MotionConfig()
        self._xs = [np.zeros(6, dtype=np.float64) for _ in range(2)]
        self._Ps = [np.eye(6, dtype=np.float64) for _ in range(2)]
        self._mu = np.array([0.85, 0.15], dtype=np.float64)
        self._x = np.zeros(6, dtype=np.float64)
        self._P = np.eye(6, dtype=np.float64)
        self._vel_initialized = False
        self._last_pos = (0.0, 0.0)
        self._anchor_snap: _IMMSnapshot | None = None
        self._obs_pos = (0.0, 0.0)
        self._obs_vel: tuple[float, float] | None = None
        self._gap_steps = 0
        self._predicted_this_step = False
        self._last_dt = 1.0 / 30.0

    def reset(self, cx: float, cy: float) -> None:
        v_var = float(self.cfg.init_vel_std ** 2)
        p_var = float(self.cfg.sigma_det ** 2)
        a_var = float((0.5 * self.cfg.sigma_a_maneuver) ** 2)
        x0 = np.array([float(cx), float(cy), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        p_cv = np.diag([p_var, p_var, v_var, v_var, 1e-4, 1e-4])
        p_sg = np.diag([p_var, p_var, v_var, v_var, a_var, a_var])
        self._xs = [x0.copy(), x0.copy()]
        self._Ps = [p_cv, p_sg]
        self._mu = np.array([0.85, 0.15], dtype=np.float64)
        self._combine()
        self._vel_initialized = False
        self._last_pos = (float(cx), float(cy))
        self._obs_pos = (float(cx), float(cy))
        self._obs_vel = None
        self._gap_steps = 0
        self._predicted_this_step = False
        self._anchor_snap = self.snapshot()

    def reset_velocity(self) -> None:
        for i in range(2):
            self._xs[i][2:6] = 0.0
            self._Ps[i][2, 2] = self.cfg.init_vel_std ** 2
            self._Ps[i][3, 3] = self.cfg.init_vel_std ** 2
        self._combine()
        self._vel_initialized = False
        self._obs_vel = None

    def shift_position(self, dx: float, dy: float) -> None:
        """Apply a known global camera shift without perturbing target velocity."""
        if dx == 0.0 and dy == 0.0:
            return
        for i in range(2):
            self._xs[i][0] += dx
            self._xs[i][1] += dy
        self._x[0] += dx
        self._x[1] += dy
        self._last_pos = (self._last_pos[0] + dx, self._last_pos[1] + dy)
        self._obs_pos = (self._obs_pos[0] + dx, self._obs_pos[1] + dy)
        if self._anchor_snap is not None:
            for arr in self._anchor_snap.xs:
                arr[0] += dx
                arr[1] += dy
            self._anchor_snap.x[0] += dx
            self._anchor_snap.x[1] += dy
            self._anchor_snap.obs_pos = (
                self._anchor_snap.obs_pos[0] + dx,
                self._anchor_snap.obs_pos[1] + dy,
            )

    def apply_camera_transform(self, H: np.ndarray) -> None:
        """Apply a 3x3 camera homography with local Jacobian transport of velocity/accel/covariance."""
        Hm = np.asarray(H, dtype=np.float64).reshape(3, 3)
        if abs(Hm[2, 2]) < 1e-8:
            return
        Hm = Hm / Hm[2, 2]
        # Fast path for pure translation.
        if (
            abs(Hm[0, 0] - 1.0) < 1e-5
            and abs(Hm[1, 1] - 1.0) < 1e-5
            and abs(Hm[0, 1]) < 1e-5
            and abs(Hm[1, 0]) < 1e-5
            and abs(Hm[2, 0]) < 1e-6
            and abs(Hm[2, 1]) < 1e-6
        ):
            self.shift_position(float(Hm[0, 2]), float(Hm[1, 2]))
            return

        def _proj_and_jac(px: float, py: float) -> tuple[float, float, np.ndarray]:
            w = Hm[2, 0] * px + Hm[2, 1] * py + Hm[2, 2]
            if abs(w) < 1e-8:
                return px, py, np.eye(2, dtype=np.float64)
            u = (Hm[0, 0] * px + Hm[0, 1] * py + Hm[0, 2]) / w
            v = (Hm[1, 0] * px + Hm[1, 1] * py + Hm[1, 2]) / w
            J = np.array(
                [
                    [(Hm[0, 0] - u * Hm[2, 0]) / w, (Hm[0, 1] - u * Hm[2, 1]) / w],
                    [(Hm[1, 0] - v * Hm[2, 0]) / w, (Hm[1, 1] - v * Hm[2, 1]) / w],
                ],
                dtype=np.float64,
            )
            return float(u), float(v), J

        for i in range(2):
            u, v, J = _proj_and_jac(float(self._xs[i][0]), float(self._xs[i][1]))
            B = np.zeros((6, 6), dtype=np.float64)
            B[0:2, 0:2] = J
            B[2:4, 2:4] = J
            B[4:6, 4:6] = J
            self._xs[i][0] = u
            self._xs[i][1] = v
            self._xs[i][2:4] = J @ self._xs[i][2:4]
            self._xs[i][4:6] = J @ self._xs[i][4:6]
            Pj = B @ self._Ps[i] @ B.T
            self._Ps[i] = 0.5 * (Pj + Pj.T)

        self._combine()
        lx, ly, _ = _proj_and_jac(*self._last_pos)
        ox, oy, _ = _proj_and_jac(*self._obs_pos)
        self._last_pos = (lx, ly)
        self._obs_pos = (ox, oy)
        if self._anchor_snap is not None:
            for arr in self._anchor_snap.xs:
                ax, ay, J = _proj_and_jac(float(arr[0]), float(arr[1]))
                arr[0], arr[1] = ax, ay
                arr[2:4] = J @ arr[2:4]
                arr[4:6] = J @ arr[4:6]
            ax, ay, _ = _proj_and_jac(float(self._anchor_snap.x[0]), float(self._anchor_snap.x[1]))
            self._anchor_snap.x[0], self._anchor_snap.x[1] = ax, ay
            aox, aoy, _ = _proj_and_jac(*self._anchor_snap.obs_pos)
            self._anchor_snap.obs_pos = (aox, aoy)

    def position_covariance(self) -> tuple[float, float, float, float]:
        """Return flattened 2x2 position covariance (pxx, pxy, pyx, pyy)."""
        return (
            float(self._P[0, 0]),
            float(self._P[0, 1]),
            float(self._P[1, 0]),
            float(self._P[1, 1]),
        )

    def _combine(self) -> None:
        x = self._mu[0] * self._xs[0] + self._mu[1] * self._xs[1]
        P = np.zeros((6, 6), dtype=np.float64)
        for i in range(2):
            d = (self._xs[i] - x)[:, None]
            P += self._mu[i] * (self._Ps[i] + d @ d.T)
        self._x = x
        self._P = 0.5 * (P + P.T)

    def _step_predict(self, dt: float) -> None:
        dt = max(float(dt), DT_FLOOR)
        self._last_dt = dt
        pi = self._ctmc_pi(dt)
        c_bar = self._mu @ pi
        c_bar = np.maximum(c_bar, 1e-9)

        # IMM state & covariance mixing.
        mixed_x = []
        mixed_P = []
        for j in range(2):
            w0 = (pi[0, j] * self._mu[0]) / c_bar[j]
            w1 = (pi[1, j] * self._mu[1]) / c_bar[j]
            xj = w0 * self._xs[0] + w1 * self._xs[1]
            d0 = (self._xs[0] - xj)[:, None]
            d1 = (self._xs[1] - xj)[:, None]
            Pj = w0 * (self._Ps[0] + d0 @ d0.T) + w1 * (self._Ps[1] + d1 @ d1.T)
            mixed_x.append(xj)
            mixed_P.append(0.5 * (Pj + Pj.T))

        F_cv, Q_cv = _cv_fq(dt, self.cfg.sigma_a_cruise)
        F_sg, Q_sg = _singer_fq(dt, self.cfg.maneuver_tau, self.cfg.sigma_a_maneuver)
        g = float(self.cfg.gravity_px_s2)
        for j, (F, Q) in enumerate(((F_cv, Q_cv), (F_sg, Q_sg))):
            xj = F @ mixed_x[j]
            if g != 0.0:
                xj[1] += 0.5 * g * dt * dt
                xj[3] += g * dt
            self._xs[j] = xj
            Pj = F @ mixed_P[j] @ F.T + Q
            self._Ps[j] = 0.5 * (Pj + Pj.T)

        self._mu = c_bar / float(c_bar.sum())
        self._combine()
        self._predicted_this_step = True

    def predict(self, dt: float) -> tuple[float, float]:
        """Advance state by dt (at most once per frame) and return predicted (x, y)."""
        if not self._predicted_this_step:
            self._step_predict(dt)
        return float(self._x[0]), float(self._x[1])

    def peek_predict(self, dt: float) -> tuple[float, float]:
        """Non-mutating position prediction one step ahead."""
        if self._predicted_this_step:
            return float(self._x[0]), float(self._x[1])
        dt = max(float(dt), DT_FLOOR)
        return float(self._x[0] + self._x[2] * dt), float(self._x[1] + self._x[3] * dt)

    def coast(self, dt: float) -> tuple[float, float]:
        """Advance state without a measurement, damping maneuver velocity gently."""
        if not self._predicted_this_step:
            self._step_predict(dt)
        dt = max(float(dt), DT_FLOOR)
        if self._mu[1] > 0.5 and self.cfg.coast_vel_decay_tau > 0.0:
            decay = math.exp(-dt / self.cfg.coast_vel_decay_tau)
            for j in range(2):
                self._xs[j][2] *= decay
                self._xs[j][3] *= decay
            self._combine()
        self._gap_steps += 1
        self._predicted_this_step = False
        return float(self._x[0]), float(self._x[1])

    def _kf_update(self, z: np.ndarray, sigma: float) -> float:
        R = np.eye(2, dtype=np.float64) * (sigma * sigma)
        likes = np.empty(2, dtype=np.float64)
        nis_out = 0.0
        for j in range(2):
            xj = self._xs[j]
            Pj = self._Ps[j]
            nu = z - xj[:2]
            S = Pj[:2, :2] + R
            S_inv, det = _inv2x2(S)
            nis = float(nu @ S_inv @ nu)
            # Gaussian likelihood with clamp to prevent numerical underflow.
            likes[j] = math.exp(-0.5 * min(nis, 60.0)) / math.sqrt(max(det, 1e-12))
            K = Pj[:, :2] @ S_inv
            self._xs[j] = xj + K @ nu
            IKH = _I6 - K @ _H
            P_new = IKH @ Pj @ IKH.T + K @ R @ K.T
            self._Ps[j] = 0.5 * (P_new + P_new.T)
            nis_out += float(self._mu[j]) * nis

        post = self._mu * likes
        total = float(post.sum())
        if total > 1e-15:
            self._mu = np.clip(post / total, 0.01, 0.99)
            self._mu /= float(self._mu.sum())
        self._combine()
        return nis_out

    def observe(
        self,
        cx: float,
        cy: float,
        dt: float,
        sigma: float | None = None,
        is_anchor: bool = True,
    ) -> float:
        """Fold a measured (cx, cy) into the IMM filter.

        Args:
            sigma: measurement noise std in pixels (smaller = higher trust).
            is_anchor: True for detector or high-confidence observations that
                update the OC-SORT ORU anchor snapshot.
        """
        dt = max(float(dt), DT_FLOOR)
        meas_sigma = float(sigma if sigma is not None else self.cfg.sigma_det)
        z = np.array([float(cx), float(cy)], dtype=np.float64)

        # Two-point velocity initialization on the very first accepted observation.
        if not self._vel_initialized:
            vx = (cx - self._last_pos[0]) / dt
            vy = (cy - self._last_pos[1]) / dt
            r_var = meas_sigma * meas_sigma
            v_var = 2.0 * r_var / (dt * dt)
            pv_cov = r_var / dt
            a_var = (0.5 * self.cfg.sigma_a_maneuver) ** 2
            for j in range(2):
                self._xs[j] = np.array([cx, cy, vx, vy, 0.0, 0.0], dtype=np.float64)
                Pj = np.diag([r_var, r_var, v_var, v_var, 1e-4 if j == 0 else a_var, 1e-4 if j == 0 else a_var])
                Pj[0, 2] = Pj[2, 0] = pv_cov
                Pj[1, 3] = Pj[3, 1] = pv_cov
                self._Ps[j] = Pj
            self._combine()
            self._vel_initialized = True
            self._last_pos = (float(cx), float(cy))
            self._predicted_this_step = False
            if is_anchor:
                self._obs_vel = (vx, vy)
                self._obs_pos = (float(cx), float(cy))
                self._gap_steps = 0
                self._anchor_snap = self.snapshot()
            return 0.0

        # OC-SORT Observation-Centric Re-Update (ORU) after a gap >= 2 steps.
        if (
            is_anchor
            and self.cfg.use_oru
            and self._gap_steps >= 2
            and self._anchor_snap is not None
        ):
            steps = self._gap_steps + 1
            ox, oy = self._anchor_snap.obs_pos
            self.restore(self._anchor_snap)
            nis = 0.0
            for k in range(1, steps + 1):
                frac = k / float(steps)
                zx = ox + frac * (cx - ox)
                zy = oy + frac * (cy - oy)
                self._step_predict(dt)
                nis = self._kf_update(np.array([zx, zy], dtype=np.float64), meas_sigma)
            self._last_pos = (float(cx), float(cy))
            self._obs_vel = ((cx - ox) / (steps * dt), (cy - oy) / (steps * dt))
            self._obs_pos = (float(cx), float(cy))
            self._gap_steps = 0
            self._predicted_this_step = False
            self._anchor_snap = self.snapshot()
            return nis

        if not self._predicted_this_step:
            self._step_predict(dt)
        nis = self._kf_update(z, meas_sigma)
        self._last_pos = (float(cx), float(cy))
        self._predicted_this_step = False

        if is_anchor:
            ox, oy = self._obs_pos
            self._obs_vel = ((cx - ox) / dt, (cy - oy) / dt)
            self._obs_pos = (float(cx), float(cy))
            self._gap_steps = 0
            self._anchor_snap = self.snapshot()
        else:
            self._gap_steps += 1
        return nis

    def mahalanobis_sq(self, cx: float, cy: float, sigma: float | None = None) -> float:
        """Squared Mahalanobis distance of (cx, cy) from current predicted state."""
        r = float(sigma if sigma is not None else self.cfg.sigma_det)
        S = self._P[:2, :2] + np.eye(2, dtype=np.float64) * (r * r)
        S_inv, _ = _inv2x2(S)
        nu = np.array([cx - float(self._x[0]), cy - float(self._x[1])], dtype=np.float64)
        return float(nu @ S_inv @ nu)

    def position_sigma(self) -> float:
        """Largest 1-sigma position uncertainty across axes, in pixels."""
        return float(math.sqrt(max(float(self._P[0, 0]), float(self._P[1, 1]), 0.0)))

    def gate_allows(
        self, cx: float, cy: float, target_size: float, sigma: float | None = None
    ) -> bool:
        """Check whether candidate (cx, cy) falls within the innovation gate."""
        dist = math.hypot(cx - float(self._x[0]), cy - float(self._x[1]))
        speed_pad = float(self.cfg.speed_gate_scale) * self.speed * self._last_dt
        floor = max(self.cfg.gate_floor_px, 0.35 * float(target_size), speed_pad)
        if dist <= floor:
            return True
        return self.mahalanobis_sq(cx, cy, sigma) <= self.cfg.gate_chi2

    def opposes_momentum(self, cx: float, cy: float) -> bool:
        """OCM check: True if a bridge step sharply opposes recent anchor velocity while cruising."""
        if not self.cfg.use_ocm or self._obs_vel is None or self._mu[0] < 0.70:
            return False
        ovx, ovy = self._obs_vel
        ospeed = math.hypot(ovx, ovy)
        if ospeed < 25.0:
            return False
        dx = cx - self._last_pos[0]
        dy = cy - self._last_pos[1]
        step = math.hypot(dx, dy)
        if step < 2.0:
            return False
        cos = (dx * ovx + dy * ovy) / (step * ospeed)
        return cos < -0.5

    def match_sigma_for_psr(self, psr_val: float | None) -> float:
        """PSR-scaled measurement std for matcher bridge frames (Dual-R)."""
        base = self.cfg.sigma_match_base
        if psr_val is None or psr_val <= 0.0:
            return base * 3.0
        scale = max(1.0, 14.0 / max(float(psr_val), 1.0))
        return base * min(scale, 4.0)

    def radius(self, dt: float, size: int = 24, hits: int = 99) -> int:
        """Dynamic search radius based on target size, speed, and covariance."""
        dt = max(float(dt), DT_FLOOR)
        base = max(10, int(round(0.6 * size)))
        warm = 30 if hits < 3 else 0
        unc = int(round(2.0 * self.position_sigma())) if hits >= 3 else 0
        return base + warm + max(int(round(self.speed * dt * 2.5)), min(unc, 64))

    def snapshot(self) -> _IMMSnapshot:
        return _IMMSnapshot(
            xs=[x.copy() for x in self._xs],
            Ps=[P.copy() for P in self._Ps],
            mu=self._mu.copy(),
            x=self._x.copy(),
            P=self._P.copy(),
            vel_initialized=self._vel_initialized,
            last_pos=self._last_pos,
            obs_pos=self._obs_pos,
            obs_vel=self._obs_vel,
            gap_steps=self._gap_steps,
            predicted_this_step=self._predicted_this_step,
        )

    def restore(self, snap: _IMMSnapshot) -> None:
        self._xs = [x.copy() for x in snap.xs]
        self._Ps = [P.copy() for P in snap.Ps]
        self._mu = snap.mu.copy()
        self._x = snap.x.copy()
        self._P = snap.P.copy()
        self._vel_initialized = snap.vel_initialized
        self._last_pos = snap.last_pos
        self._obs_pos = snap.obs_pos
        self._obs_vel = snap.obs_vel
        self._gap_steps = snap.gap_steps
        self._predicted_this_step = snap.predicted_this_step

    @property
    def cx(self) -> float:
        return float(self._x[0])

    @property
    def cy(self) -> float:
        return float(self._x[1])

    @property
    def vx(self) -> float:
        return float(self._x[2])

    @property
    def vy(self) -> float:
        return float(self._x[3])

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def maneuver_prob(self) -> float:
        return float(self._mu[1])


class EMAPredictor:
    """Cleaned exponential-smoothed constant-velocity predictor with proper coasting."""

    def __init__(self, cfg: MotionConfig | None = None):
        self.cfg = cfg or MotionConfig(mode="ema")
        self.tau = float(self.cfg.tau)
        self.cx = 0.0
        self.cy = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self._vel_initialized = False
        self._gap_dt = 0.0

    def reset(self, cx: float, cy: float) -> None:
        self.cx, self.cy = float(cx), float(cy)
        self.vx = self.vy = 0.0
        self._vel_initialized = False
        self._gap_dt = 0.0

    def reset_velocity(self) -> None:
        self.vx = 0.0
        self.vy = 0.0
        self._vel_initialized = False

    def shift_position(self, dx: float, dy: float) -> None:
        self.cx += dx
        self.cy += dy

    def predict(self, dt: float) -> tuple[float, float]:
        dt = max(float(dt), DT_FLOOR)
        return self.cx + self.vx * dt, self.cy + self.vy * dt

    def peek_predict(self, dt: float) -> tuple[float, float]:
        return self.predict(dt)

    def coast(self, dt: float) -> tuple[float, float]:
        dt = max(float(dt), DT_FLOOR)
        self.cx += self.vx * dt
        self.cy += self.vy * dt
        self._gap_dt += dt
        return self.cx, self.cy

    def observe(
        self,
        cx: float,
        cy: float,
        dt: float,
        sigma: float | None = None,
        is_anchor: bool = True,
    ) -> float:
        dt = max(float(dt), DT_FLOOR)
        eff_dt = dt + self._gap_dt
        self._gap_dt = 0.0
        mvx = (cx - self.cx) / eff_dt
        mvy = (cy - self.cy) / eff_dt
        if not self._vel_initialized:
            self.vx, self.vy = mvx, mvy
            self._vel_initialized = True
        else:
            alpha = 1.0 - math.exp(-dt / self.tau)
            self.vx += alpha * (mvx - self.vx)
            self.vy += alpha * (mvy - self.vy)
        self.cx, self.cy = float(cx), float(cy)
        return 0.0

    def position_sigma(self) -> float:
        return self.cfg.gate_floor_px

    def gate_allows(
        self, cx: float, cy: float, target_size: float, sigma: float | None = None
    ) -> bool:
        return True

    def opposes_momentum(self, cx: float, cy: float) -> bool:
        return False

    def match_sigma_for_psr(self, psr_val: float | None) -> float:
        return self.cfg.sigma_match_base

    def radius(self, dt: float, size: int = 24, hits: int = 99) -> int:
        dt = max(float(dt), DT_FLOOR)
        base = max(10, int(round(0.6 * size)))
        warm = 30 if hits < 3 else 0
        return base + warm + int(round(self.speed * dt * 2.5))

    def snapshot(self) -> tuple:
        return (self.cx, self.cy, self.vx, self.vy, self._vel_initialized, self._gap_dt)

    def restore(self, snap: tuple) -> None:
        self.cx, self.cy, self.vx, self.vy, self._vel_initialized, self._gap_dt = snap

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    @property
    def maneuver_prob(self) -> float:
        return 0.0


def make_motion_model(cfg: MotionConfig | None = None) -> IMMFilter | EMAPredictor:
    cfg = cfg or MotionConfig()
    if cfg.mode == "ema":
        return EMAPredictor(cfg)
    return IMMFilter(cfg)
