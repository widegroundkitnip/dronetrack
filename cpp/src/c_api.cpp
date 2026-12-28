#include "dronetrack/c_api.h"
#include "dronetrack/irst.hpp"
#include "dronetrack/tbd.hpp"

#include <algorithm>
#include <cstring>

struct DtIRSTHandle {
    dronetrack::IRSTDetector det;
    explicit DtIRSTHandle(const dronetrack::IRSTConfig& c) : det(c) {}
};

struct DtTBDHandle {
    dronetrack::ByteTrackTBD tbd;
    DtTBDHandle(const dronetrack::TBDConfig& tc, const dronetrack::MotionConfig& mc) : tbd(tc, mc) {}
};

extern "C" {

DtIRSTHandle* dt_irst_create(double snr_thresh, double plume_blend, double temporal_weight, int32_t polarity) {
    dronetrack::IRSTConfig cfg;
    cfg.snr_thresh = snr_thresh;
    cfg.plume_blend = plume_blend;
    cfg.temporal_weight = temporal_weight;
    cfg.polarity = polarity;
    return new DtIRSTHandle(cfg);
}

void dt_irst_destroy(DtIRSTHandle* h) {
    delete h;
}

int32_t dt_irst_detect(
    DtIRSTHandle* h,
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    double cam_dx,
    double cam_dy,
    DtDetection* out_dets,
    int32_t max_dets
) {
    if (!h || !gray || width <= 0 || height <= 0 || !out_dets || max_dets <= 0) return 0;
    dronetrack::ImageU8 img;
    img.width = width;
    img.height = height;
    img.channels = 1;
    img.data.assign(gray, gray + static_cast<size_t>(width) * static_cast<size_t>(height));
    const auto dets = h->det.detect(img, cam_dx, cam_dy, max_dets);
    const int32_t n = std::min<int32_t>(static_cast<int32_t>(dets.size()), max_dets);
    for (int32_t i = 0; i < n; ++i) {
        out_dets[i] = DtDetection{
            dets[i].cx, dets[i].cy, dets[i].w, dets[i].h, dets[i].confidence, dets[i].class_id
        };
    }
    return n;
}

DtTBDHandle* dt_tbd_create(int32_t high_speed_preset, double plume_lead_ratio) {
    dronetrack::MotionConfig mc;
    dronetrack::TBDConfig tc;
    if (high_speed_preset) {
        mc.sigma_a_cruise = 150.0;
        mc.sigma_a_maneuver = 6000.0;
        mc.maneuver_tau = 0.25;
        mc.init_vel_std = 800.0;
        mc.sigma_det = 3.5;
        mc.gate_chi2 = 25.0;
        mc.gate_floor_px = 18.0;
        mc.speed_gate_scale = 0.35;
        tc.high_conf = 0.40;
        tc.low_conf = 0.18;
        tc.confirm_frames = 4;
        tc.confirm_min_hits = 3;
        tc.confirm_score_threshold = 1.2;
        tc.max_assoc_dist_factor = 5.0;
        tc.max_jerk_ratio = 8.0;
    }
    tc.plume_lead_ratio = plume_lead_ratio;
    return new DtTBDHandle(tc, mc);
}

void dt_tbd_destroy(DtTBDHandle* h) {
    delete h;
}

int32_t dt_tbd_update(
    DtTBDHandle* h,
    const DtDetection* dets,
    int32_t num_dets,
    double dt,
    double cam_dx,
    double cam_dy,
    int32_t frame_w,
    int32_t frame_h,
    const uint8_t* gray_opt,
    DtTrackResult* out_tracks,
    int32_t max_tracks
) {
    if (!h || !out_tracks || max_tracks <= 0) return 0;
    std::vector<dronetrack::Detection> in_dets;
    in_dets.reserve(num_dets > 0 ? static_cast<size_t>(num_dets) : 0);
    for (int32_t i = 0; i < num_dets; ++i) {
        dronetrack::Detection d;
        d.cx = dets[i].cx; d.cy = dets[i].cy;
        d.w = dets[i].w; d.h = dets[i].h;
        d.confidence = dets[i].confidence;
        d.class_id = dets[i].class_id;
        d.class_probs = {d.confidence, 1.0 - d.confidence, 0.0, 0.0};
        d.num_classes = 2;
        in_dets.push_back(d);
    }

    dronetrack::ImageU8 gray;
    const dronetrack::ImageU8* gray_ptr = nullptr;
    if (gray_opt && frame_w > 0 && frame_h > 0) {
        gray.width = frame_w;
        gray.height = frame_h;
        gray.channels = 1;
        gray.data.assign(gray_opt, gray_opt + static_cast<size_t>(frame_w) * static_cast<size_t>(frame_h));
        gray_ptr = &gray;
    }

    const auto tracks = h->tbd.update(in_dets, dt, cam_dx, cam_dy, frame_w, frame_h, false, gray_ptr, true);
    const int32_t n = std::min<int32_t>(static_cast<int32_t>(tracks.size()), max_tracks);
    for (int32_t i = 0; i < n; ++i) {
        out_tracks[i] = DtTrackResult{
            tracks[i].track_id, tracks[i].cx, tracks[i].cy, tracks[i].w, tracks[i].h,
            tracks[i].vx, tracks[i].vy, tracks[i].confidence, tracks[i].llr,
            tracks[i].class_id, tracks[i].coasting ? 1 : 0
        };
    }
    return n;
}

}  // extern "C"
