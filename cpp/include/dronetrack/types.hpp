#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace dronetrack {

struct Detection {
    double cx = 0.0;
    double cy = 0.0;
    double w = 0.0;
    double h = 0.0;
    double confidence = 0.0;
    int class_id = 0;
    std::array<double, 4> class_probs = {0.85, 0.15, 0.0, 0.0};
    int num_classes = 2;
};

struct TrackResult {
    int track_id = 0;
    double cx = 0.0;
    double cy = 0.0;
    double w = 0.0;
    double h = 0.0;
    double vx = 0.0;
    double vy = 0.0;
    double confidence = 0.0;
    double llr = 0.0;
    int class_id = 0;
    bool coasting = false;
};

struct MotionConfig {
    double sigma_a_cruise = 40.0;
    double sigma_a_maneuver = 2000.0;
    double maneuver_tau = 0.15;
    double init_vel_std = 250.0;
    double sigma_det = 2.5;
    double sigma_match_base = 5.0;
    double gate_chi2 = 16.0;
    double gate_floor_px = 12.0;
    double coast_vel_decay_tau = 0.25;
    double gravity_px_s2 = 0.0;
    double speed_gate_scale = 0.0;
    bool use_oru = true;
};

struct IRSTConfig {
    std::vector<int> scales = {1, 2, 4};
    int polarity = 1;  // +1 bright, -1 dark, 0 both
    double snr_thresh = 4.5;
    double noise_floor = 3.0;
    double plume_blend = 0.15;
    double temporal_weight = 0.25;
    int nms_radius = 12;
    int border_px = 6;
    int topk = 20;
};

struct TBDConfig {
    double high_conf = 0.35;
    double low_conf = 0.12;
    int confirm_frames = 5;
    int confirm_min_hits = 4;
    double confirm_score_threshold = 1.6;
    int max_coast_frames = 15;
    int dormant_max_frames = 120;
    int tentative_max_misses = 2;
    int tentative_max_age = 7;
    double static_disp_min_px = 4.0;
    double static_override_conf = 0.72;
    double max_assoc_dist_factor = 2.8;
    double max_jerk_ratio = 4.5;
    double size_blend = 0.30;
    bool use_sprt = true;
    double sprt_alert_thresh = 3.2;
    double sprt_reject_thresh = -4.0;
    double sprt_corr_discount = 0.45;
    double plume_lead_ratio = 0.0;
    int target_class = 0;
};

}  // namespace dronetrack
