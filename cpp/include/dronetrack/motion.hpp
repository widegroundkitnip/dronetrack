#pragma once

#include "dronetrack/types.hpp"

#include <array>
#include <cmath>
#include <utility>

namespace dronetrack {

class IMMFilter {
public:
    static constexpr double kDtFloor = 1.0 / 240.0;
    using Vec6 = std::array<double, 6>;
    using Mat6 = std::array<double, 36>;  // row-major 6x6

    explicit IMMFilter(const MotionConfig& cfg = {});

    void reset(double cx, double cy);
    void shift_position(double dx, double dy);

    std::pair<double, double> predict(double dt);
    std::pair<double, double> coast(double dt);
    double observe(double cx, double cy, double dt, double sigma = -1.0, bool is_anchor = true);

    double mahalanobis_sq(double cx, double cy, double sigma = -1.0) const;
    bool gate_allows(double cx, double cy, double target_size, double sigma = -1.0) const;
    std::array<double, 4> position_covariance() const;

    double cx() const { return x_[0]; }
    double cy() const { return x_[1]; }
    double vx() const { return x_[2]; }
    double vy() const { return x_[3]; }
    double speed() const { return std::hypot(x_[2], x_[3]); }
    double maneuver_prob() const { return mu_[1]; }

private:
    struct Snapshot {
        std::array<Vec6, 2> xs{};
        std::array<Mat6, 2> Ps{};
        std::array<double, 2> mu{0.85, 0.15};
        Vec6 x{};
        Mat6 P{};
        bool vel_initialized = false;
        double last_x = 0.0, last_y = 0.0;
        double obs_x = 0.0, obs_y = 0.0;
        int gap_steps = 0;
        bool predicted_this_step = false;
    };

    void combine();
    void step_predict(double dt);
    double kf_update(double zx, double zy, double sigma);
    Snapshot take_snapshot() const;
    void restore_snapshot(const Snapshot& s);

    MotionConfig cfg_;
    std::array<Vec6, 2> xs_{};
    std::array<Mat6, 2> Ps_{};
    std::array<double, 2> mu_{0.85, 0.15};
    Vec6 x_{};
    Mat6 P_{};
    bool vel_initialized_ = false;
    double last_x_ = 0.0, last_y_ = 0.0;
    double obs_x_ = 0.0, obs_y_ = 0.0;
    int gap_steps_ = 0;
    bool predicted_this_step_ = false;
    double last_dt_ = 1.0 / 30.0;
    bool has_anchor_ = false;
    Snapshot anchor_{};
};

}  // namespace dronetrack
