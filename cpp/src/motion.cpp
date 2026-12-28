#include "dronetrack/motion.hpp"

#include <algorithm>
#include <cmath>

namespace dronetrack {

namespace {

using Vec6 = IMMFilter::Vec6;
using Mat6 = IMMFilter::Mat6;

inline double& at(Mat6& m, int r, int c) { return m[r * 6 + c]; }
inline double at(const Mat6& m, int r, int c) { return m[r * 6 + c]; }

Mat6 eye6() {
    Mat6 m{};
    for (int i = 0; i < 6; ++i) at(m, i, i) = 1.0;
    return m;
}

Vec6 mat6_vec6(const Mat6& A, const Vec6& x) {
    Vec6 y{};
    for (int i = 0; i < 6; ++i) {
        double s = 0.0;
        for (int j = 0; j < 6; ++j) s += at(A, i, j) * x[j];
        y[i] = s;
    }
    return y;
}

Mat6 mat6_mul(const Mat6& A, const Mat6& B) {
    Mat6 C{};
    for (int i = 0; i < 6; ++i) {
        for (int k = 0; k < 6; ++k) {
            const double aik = at(A, i, k);
            if (aik == 0.0) continue;
            for (int j = 0; j < 6; ++j) {
                at(C, i, j) += aik * at(B, k, j);
            }
        }
    }
    return C;
}

Mat6 mat6_mul_bt(const Mat6& A, const Mat6& B) {
    Mat6 C{};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            double s = 0.0;
            for (int k = 0; k < 6; ++k) s += at(A, i, k) * at(B, j, k);
            at(C, i, j) = s;
        }
    }
    return C;
}

Mat6 symmetrize(const Mat6& M) {
    Mat6 S{};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            at(S, i, j) = 0.5 * (at(M, i, j) + at(M, j, i));
        }
    }
    return S;
}

void cv_fq(double dt, double sigma_a, Mat6& F, Mat6& Q) {
    F = eye6();
    at(F, 0, 2) = dt;
    at(F, 1, 3) = dt;
    at(F, 4, 4) = 0.0;
    at(F, 5, 5) = 0.0;

    Q.fill(0.0);
    const double q = sigma_a * sigma_a;
    const double dt2 = dt * dt;
    const double dt3 = dt2 * dt;
    const double dt4 = dt2 * dt2;
    const double b00 = dt4 * 0.25 * q;
    const double b01 = dt3 * 0.5 * q;
    const double b11 = dt2 * q;

    at(Q, 0, 0) = b00; at(Q, 0, 2) = b01; at(Q, 2, 0) = b01; at(Q, 2, 2) = b11;
    at(Q, 1, 1) = b00; at(Q, 1, 3) = b01; at(Q, 3, 1) = b01; at(Q, 3, 3) = b11;
    at(Q, 4, 4) = 1e-6;
    at(Q, 5, 5) = 1e-6;
}

void singer_fq(double dt, double tau_m, double sigma_a, Mat6& F, Mat6& Q) {
    const double alpha = 1.0 / std::max(tau_m, 1e-3);
    const double u = alpha * dt;
    double f02, f12, f22;
    double b[3][3];
    if (u < 1e-3) {
        f02 = 0.5 * dt * dt;
        f12 = dt;
        f22 = 1.0 - u + 0.5 * u * u;
        const double q = 2.0 * alpha * sigma_a * sigma_a;
        const double dt2 = dt * dt, dt3 = dt2 * dt, dt4 = dt2 * dt2, dt5 = dt4 * dt;
        b[0][0] = dt5 / 20.0 * q; b[0][1] = dt4 / 8.0 * q; b[0][2] = dt3 / 6.0 * q;
        b[1][0] = b[0][1];        b[1][1] = dt3 / 3.0 * q; b[1][2] = dt2 / 2.0 * q;
        b[2][0] = b[0][2];        b[2][1] = b[1][2];       b[2][2] = dt * q;
    } else {
        const double e1 = std::exp(-u);
        const double e2 = e1 * e1;
        const double a2 = alpha * alpha;
        const double a3 = a2 * alpha;
        const double a4 = a2 * a2;
        const double a5 = a4 * alpha;
        f02 = (u - 1.0 + e1) / a2;
        f12 = (1.0 - e1) / alpha;
        f22 = e1;
        const double c = 2.0 * alpha * sigma_a * sigma_a;
        b[0][0] = (1.0 - e2 + 2.0 * u + (2.0 / 3.0) * u * u * u - 2.0 * u * u - 4.0 * u * e1) / (2.0 * a5) * c;
        b[0][1] = (e2 + 1.0 - 2.0 * e1 + 2.0 * u * e1 - 2.0 * u + u * u) / (2.0 * a4) * c;
        b[0][2] = (1.0 - e2 - 2.0 * u * e1) / (2.0 * a3) * c;
        b[1][0] = b[0][1];
        b[1][1] = (4.0 * e1 - 3.0 - e2 + 2.0 * u) / (2.0 * a3) * c;
        b[1][2] = (e2 + 1.0 - 2.0 * e1) / (2.0 * a2) * c;
        b[2][0] = b[0][2];
        b[2][1] = b[1][2];
        b[2][2] = (1.0 - e2) / (2.0 * alpha) * c;
    }

    F = eye6();
    at(F, 0, 2) = dt; at(F, 0, 4) = f02;
    at(F, 1, 3) = dt; at(F, 1, 5) = f02;
    at(F, 2, 4) = f12;
    at(F, 3, 5) = f12;
    at(F, 4, 4) = f22;
    at(F, 5, 5) = f22;

    Q.fill(0.0);
    const int idx_x[3] = {0, 2, 4};
    const int idx_y[3] = {1, 3, 5};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            at(Q, idx_x[i], idx_x[j]) = b[i][j];
            at(Q, idx_y[i], idx_y[j]) = b[i][j];
        }
    }
}

}  // namespace

IMMFilter::IMMFilter(const MotionConfig& cfg) : cfg_(cfg) {
    reset(0.0, 0.0);
}

void IMMFilter::reset(double cx, double cy) {
    const double v_var = cfg_.init_vel_std * cfg_.init_vel_std;
    const double p_var = cfg_.sigma_det * cfg_.sigma_det;
    const double a_var = (0.5 * cfg_.sigma_a_maneuver) * (0.5 * cfg_.sigma_a_maneuver);

    Vec6 x0 = {cx, cy, 0.0, 0.0, 0.0, 0.0};
    Mat6 p_cv{}, p_sg{};
    at(p_cv, 0, 0) = p_var; at(p_cv, 1, 1) = p_var;
    at(p_cv, 2, 2) = v_var; at(p_cv, 3, 3) = v_var;
    at(p_cv, 4, 4) = 1e-4;  at(p_cv, 5, 5) = 1e-4;

    p_sg = p_cv;
    at(p_sg, 4, 4) = a_var;
    at(p_sg, 5, 5) = a_var;

    xs_[0] = x0; xs_[1] = x0;
    Ps_[0] = p_cv; Ps_[1] = p_sg;
    mu_ = {0.85, 0.15};
    combine();

    vel_initialized_ = false;
    last_x_ = cx; last_y_ = cy;
    obs_x_ = cx; obs_y_ = cy;
    gap_steps_ = 0;
    predicted_this_step_ = false;
    anchor_ = take_snapshot();
    has_anchor_ = true;
}

void IMMFilter::shift_position(double dx, double dy) {
    if (dx == 0.0 && dy == 0.0) return;
    for (int i = 0; i < 2; ++i) {
        xs_[i][0] += dx;
        xs_[i][1] += dy;
    }
    x_[0] += dx;
    x_[1] += dy;
    last_x_ += dx;
    last_y_ += dy;
    obs_x_ += dx;
    obs_y_ += dy;
    if (has_anchor_) {
        for (int i = 0; i < 2; ++i) {
            anchor_.xs[i][0] += dx;
            anchor_.xs[i][1] += dy;
        }
        anchor_.x[0] += dx;
        anchor_.x[1] += dy;
        anchor_.obs_x += dx;
        anchor_.obs_y += dy;
    }
}

void IMMFilter::combine() {
    for (int k = 0; k < 6; ++k) {
        x_[k] = mu_[0] * xs_[0][k] + mu_[1] * xs_[1][k];
    }
    Mat6 P{};
    for (int m = 0; m < 2; ++m) {
        Vec6 d{};
        for (int k = 0; k < 6; ++k) d[k] = xs_[m][k] - x_[k];
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                at(P, i, j) += mu_[m] * (at(Ps_[m], i, j) + d[i] * d[j]);
            }
        }
    }
    P_ = symmetrize(P);
}

void IMMFilter::step_predict(double dt) {
    dt = std::max(dt, kDtFloor);
    last_dt_ = dt;

    constexpr double kL01 = 2.95;
    constexpr double kL10 = 9.20;
    constexpr double kS = kL01 + kL10;
    const double e = std::exp(-kS * dt);
    const double p01 = (kL01 / kS) * (1.0 - e);
    const double p10 = (kL10 / kS) * (1.0 - e);
    const double pi[2][2] = {{1.0 - p01, p01}, {p10, 1.0 - p10}};

    double c_bar[2] = {
        std::max(mu_[0] * pi[0][0] + mu_[1] * pi[1][0], 1e-9),
        std::max(mu_[0] * pi[0][1] + mu_[1] * pi[1][1], 1e-9),
    };

    std::array<Vec6, 2> mixed_x{};
    std::array<Mat6, 2> mixed_P{};
    for (int j = 0; j < 2; ++j) {
        const double w0 = (pi[0][j] * mu_[0]) / c_bar[j];
        const double w1 = (pi[1][j] * mu_[1]) / c_bar[j];
        for (int k = 0; k < 6; ++k) {
            mixed_x[j][k] = w0 * xs_[0][k] + w1 * xs_[1][k];
        }
        Vec6 d0{}, d1{};
        for (int k = 0; k < 6; ++k) {
            d0[k] = xs_[0][k] - mixed_x[j][k];
            d1[k] = xs_[1][k] - mixed_x[j][k];
        }
        Mat6 Pj{};
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                at(Pj, r, c) = w0 * (at(Ps_[0], r, c) + d0[r] * d0[c]) +
                               w1 * (at(Ps_[1], r, c) + d1[r] * d1[c]);
            }
        }
        mixed_P[j] = symmetrize(Pj);
    }

    Mat6 F_cv, Q_cv, F_sg, Q_sg;
    cv_fq(dt, cfg_.sigma_a_cruise, F_cv, Q_cv);
    singer_fq(dt, cfg_.maneuver_tau, cfg_.sigma_a_maneuver, F_sg, Q_sg);

    const Mat6* Fs[2] = {&F_cv, &F_sg};
    const Mat6* Qs[2] = {&Q_cv, &Q_sg};
    for (int j = 0; j < 2; ++j) {
        Vec6 xj = mat6_vec6(*Fs[j], mixed_x[j]);
        if (cfg_.gravity_px_s2 != 0.0) {
            xj[1] += 0.5 * cfg_.gravity_px_s2 * dt * dt;
            xj[3] += cfg_.gravity_px_s2 * dt;
        }
        xs_[j] = xj;
        Mat6 FP = mat6_mul(*Fs[j], mixed_P[j]);
        Mat6 Pj = mat6_mul_bt(FP, *Fs[j]);
        for (int k = 0; k < 36; ++k) Pj[k] += (*Qs[j])[k];
        Ps_[j] = symmetrize(Pj);
    }

    const double sum_c = c_bar[0] + c_bar[1];
    mu_[0] = c_bar[0] / sum_c;
    mu_[1] = c_bar[1] / sum_c;
    combine();
    predicted_this_step_ = true;
}

std::pair<double, double> IMMFilter::predict(double dt) {
    if (!predicted_this_step_) step_predict(dt);
    return {x_[0], x_[1]};
}

std::pair<double, double> IMMFilter::coast(double dt) {
    if (!predicted_this_step_) step_predict(dt);
    dt = std::max(dt, kDtFloor);
    if (mu_[1] > 0.5 && cfg_.coast_vel_decay_tau > 0.0) {
        const double decay = std::exp(-dt / cfg_.coast_vel_decay_tau);
        for (int j = 0; j < 2; ++j) {
            xs_[j][2] *= decay;
            xs_[j][3] *= decay;
        }
        combine();
    }
    ++gap_steps_;
    predicted_this_step_ = false;
    return {x_[0], x_[1]};
}

double IMMFilter::kf_update(double zx, double zy, double sigma) {
    const double r_var = sigma * sigma;
    double likes[2] = {0.0, 0.0};
    double nis_out = 0.0;

    for (int j = 0; j < 2; ++j) {
        const double nu0 = zx - xs_[j][0];
        const double nu1 = zy - xs_[j][1];
        const double s00 = at(Ps_[j], 0, 0) + r_var;
        const double s01 = at(Ps_[j], 0, 1);
        const double s10 = at(Ps_[j], 1, 0);
        const double s11 = at(Ps_[j], 1, 1) + r_var;
        const double det = std::max(s00 * s11 - s01 * s10, 1e-12);
        const double i00 = s11 / det;
        const double i01 = -s01 / det;
        const double i10 = -s10 / det;
        const double i11 = s00 / det;

        const double nis = nu0 * (i00 * nu0 + i01 * nu1) + nu1 * (i10 * nu0 + i11 * nu1);
        likes[j] = std::exp(-0.5 * std::min(nis, 60.0)) / std::sqrt(det);

        double K[6][2];
        for (int r = 0; r < 6; ++r) {
            const double p0 = at(Ps_[j], r, 0);
            const double p1 = at(Ps_[j], r, 1);
            K[r][0] = p0 * i00 + p1 * i10;
            K[r][1] = p0 * i01 + p1 * i11;
            xs_[j][r] += K[r][0] * nu0 + K[r][1] * nu1;
        }

        // Joseph-form covariance update for numerical symmetry & positive definiteness.
        Mat6 IKH = eye6();
        for (int r = 0; r < 6; ++r) {
            at(IKH, r, 0) -= K[r][0];
            at(IKH, r, 1) -= K[r][1];
        }
        Mat6 tmp = mat6_mul(IKH, Ps_[j]);
        Mat6 P_new = mat6_mul_bt(tmp, IKH);
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                at(P_new, r, c) += (K[r][0] * K[c][0] + K[r][1] * K[c][1]) * r_var;
            }
        }
        Ps_[j] = symmetrize(P_new);
        nis_out += mu_[j] * nis;
    }

    const double post0 = mu_[0] * likes[0];
    const double post1 = mu_[1] * likes[1];
    const double tot = post0 + post1;
    if (tot > 1e-15) {
        const double m0 = std::clamp(post0 / tot, 0.01, 0.99);
        const double m1 = std::clamp(post1 / tot, 0.01, 0.99);
        mu_[0] = m0 / (m0 + m1);
        mu_[1] = m1 / (m0 + m1);
    }
    combine();
    return nis_out;
}

double IMMFilter::observe(double cx, double cy, double dt, double sigma, bool is_anchor) {
    dt = std::max(dt, kDtFloor);
    const double meas_sigma = (sigma > 0.0) ? sigma : cfg_.sigma_det;

    if (!vel_initialized_) {
        const double vx = (cx - last_x_) / dt;
        const double vy = (cy - last_y_) / dt;
        const double r_var = meas_sigma * meas_sigma;
        const double v_var = 2.0 * r_var / (dt * dt);
        const double pv_cov = r_var / dt;
        const double a_var = (0.5 * cfg_.sigma_a_maneuver) * (0.5 * cfg_.sigma_a_maneuver);
        for (int j = 0; j < 2; ++j) {
            xs_[j] = {cx, cy, vx, vy, 0.0, 0.0};
            Mat6 Pj{};
            at(Pj, 0, 0) = r_var; at(Pj, 1, 1) = r_var;
            at(Pj, 2, 2) = v_var; at(Pj, 3, 3) = v_var;
            at(Pj, 4, 4) = (j == 0) ? 1e-4 : a_var;
            at(Pj, 5, 5) = (j == 0) ? 1e-4 : a_var;
            at(Pj, 0, 2) = at(Pj, 2, 0) = pv_cov;
            at(Pj, 1, 3) = at(Pj, 3, 1) = pv_cov;
            Ps_[j] = Pj;
        }
        combine();
        vel_initialized_ = true;
        last_x_ = cx; last_y_ = cy;
        predicted_this_step_ = false;
        if (is_anchor) {
            obs_x_ = cx; obs_y_ = cy;
            gap_steps_ = 0;
            anchor_ = take_snapshot();
            has_anchor_ = true;
        }
        return 0.0;
    }

    if (is_anchor && cfg_.use_oru && gap_steps_ >= 2 && has_anchor_) {
        const int steps = gap_steps_ + 1;
        const double ox = anchor_.obs_x;
        const double oy = anchor_.obs_y;
        restore_snapshot(anchor_);
        double nis = 0.0;
        for (int k = 1; k <= steps; ++k) {
            const double frac = static_cast<double>(k) / static_cast<double>(steps);
            step_predict(dt);
            nis = kf_update(ox + frac * (cx - ox), oy + frac * (cy - oy), meas_sigma);
        }
        last_x_ = cx; last_y_ = cy;
        obs_x_ = cx; obs_y_ = cy;
        gap_steps_ = 0;
        predicted_this_step_ = false;
        anchor_ = take_snapshot();
        return nis;
    }

    if (!predicted_this_step_) step_predict(dt);
    const double nis = kf_update(cx, cy, meas_sigma);
    last_x_ = cx; last_y_ = cy;
    predicted_this_step_ = false;

    if (is_anchor) {
        obs_x_ = cx; obs_y_ = cy;
        gap_steps_ = 0;
        anchor_ = take_snapshot();
        has_anchor_ = true;
    } else {
        ++gap_steps_;
    }
    return nis;
}

double IMMFilter::mahalanobis_sq(double cx, double cy, double sigma) const {
    const double r = (sigma > 0.0) ? sigma : cfg_.sigma_det;
    const double r_var = r * r;
    const double s00 = at(P_, 0, 0) + r_var;
    const double s01 = at(P_, 0, 1);
    const double s10 = at(P_, 1, 0);
    const double s11 = at(P_, 1, 1) + r_var;
    const double det = std::max(s00 * s11 - s01 * s10, 1e-12);
    const double nu0 = cx - x_[0];
    const double nu1 = cy - x_[1];
    return (nu0 * (s11 * nu0 - s01 * nu1) + nu1 * (-s10 * nu0 + s00 * nu1)) / det;
}

bool IMMFilter::gate_allows(double cx, double cy, double target_size, double sigma) const {
    const double dist = std::hypot(cx - x_[0], cy - x_[1]);
    const double speed_pad = cfg_.speed_gate_scale * speed() * last_dt_;
    const double floor_px = std::max({cfg_.gate_floor_px, 0.35 * target_size, speed_pad});
    if (dist <= floor_px) return true;
    return mahalanobis_sq(cx, cy, sigma) <= cfg_.gate_chi2;
}

std::array<double, 4> IMMFilter::position_covariance() const {
    return {at(P_, 0, 0), at(P_, 0, 1), at(P_, 1, 0), at(P_, 1, 1)};
}

IMMFilter::Snapshot IMMFilter::take_snapshot() const {
    return Snapshot{xs_, Ps_, mu_, x_, P_, vel_initialized_, last_x_, last_y_, obs_x_, obs_y_, gap_steps_, predicted_this_step_};
}

void IMMFilter::restore_snapshot(const Snapshot& s) {
    xs_ = s.xs; Ps_ = s.Ps; mu_ = s.mu; x_ = s.x; P_ = s.P;
    vel_initialized_ = s.vel_initialized;
    last_x_ = s.last_x; last_y_ = s.last_y;
    obs_x_ = s.obs_x; obs_y_ = s.obs_y;
    gap_steps_ = s.gap_steps;
    predicted_this_step_ = s.predicted_this_step;
}

}  // namespace dronetrack
