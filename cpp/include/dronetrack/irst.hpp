#pragma once

#include "dronetrack/image_ops.hpp"
#include "dronetrack/types.hpp"

#include <utility>
#include <vector>

namespace dronetrack {

/// Velocity-aligned plume-to-nose leading-edge estimator for boost-phase rockets/missiles.
std::pair<double, double> plume_leading_edge(
    const ImageU8& gray,
    double cx,
    double cy,
    double w,
    double h,
    double vx,
    double vy,
    double lead_ratio = 0.38,
    double min_speed_px_s = 15.0
);

/// Zero-ML O(H*W) integral-image Multiscale Patch-Based Contrast Measure (MPCM) detector.
class IRSTDetector {
public:
    explicit IRSTDetector(const IRSTConfig& cfg = {});

    void reset();

    std::vector<Detection> detect(
        const ImageU8& gray,
        double cam_dx = 0.0,
        double cam_dy = 0.0,
        int topk_override = -1
    );

    int calls() const { return calls_; }

private:
    void compute_mpcm(
        const double* img,
        int w,
        int h,
        const std::vector<int>& scales,
        double plume_blend,
        std::vector<double>& best_snr,
        std::vector<int>& best_scale
    );

    IRSTConfig cfg_;
    ImageU8 prev_gray_;
    int calls_ = 0;

    // Reusable scratch buffers (zero per-frame allocations after warm-up).
    std::vector<double> img_f_;
    std::vector<double> ii_;
    std::vector<double> ii_sq_;
    std::vector<double> m0_;
    std::vector<double> m_guard_;
    std::vector<double> sq_guard_;
    std::vector<double> m_out_;
    std::vector<double> sq_out_;
    std::vector<double> best_snr_;
    std::vector<int> best_scale_;
};

}  // namespace dronetrack
