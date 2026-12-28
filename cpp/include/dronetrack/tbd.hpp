#pragma once

#include "dronetrack/image_ops.hpp"
#include "dronetrack/motion.hpp"
#include "dronetrack/types.hpp"

#include <array>
#include <deque>
#include <utility>
#include <vector>

namespace dronetrack {

/// Exact O(N^3) Hungarian minimum-cost assignment for rectangular row-major cost matrix.
/// Returns pairs of (row_idx, col_idx).
std::vector<std::pair<int, int>> linear_sum_assignment(
    const std::vector<double>& cost, int n_rows, int n_cols
);

double box_iou(double ax, double ay, double aw, double ah, double bx, double by, double bw, double bh);
double normalized_wasserstein_distance(
    double ax, double ay, double aw, double ah, double bx, double by, double bw, double bh, double c = 16.0
);

class ByteTrackTBD {
public:
    enum class Lifecycle { Tentative, Confirmed, Coasting, Dormant, Lost };

    explicit ByteTrackTBD(const TBDConfig& tbd_cfg = {}, const MotionConfig& motion_cfg = {});

    void reset();

    std::vector<TrackResult> update(
        const std::vector<Detection>& detections,
        double dt,
        double cam_dx = 0.0,
        double cam_dy = 0.0,
        int frame_w = 0,
        int frame_h = 0,
        bool include_tentative = false,
        const ImageU8* gray_img = nullptr,
        bool detector_ran = true
    );

    int active_count() const;

private:
    struct ManagedTrack {
        int track_id = 0;
        IMMFilter motion;
        double cx = 0.0, cy = 0.0, w = 8.0, h = 8.0;
        double confidence = 0.0;
        int class_id = 0;
        Lifecycle lifecycle = Lifecycle::Tentative;
        int age = 1;
        int hits = 1;
        int misses = 0;
        int dormant_frames = 0;
        double evidence = 0.0;
        double llr = 0.0;
        double conf_sum = 0.0;
        double birth_cx = 0.0, birth_cy = 0.0;
        double last_obs_cx = 0.0, last_obs_cy = 0.0;
        double elapsed_since_obs = 0.0;
        std::deque<double> steps;

        double mean_confidence() const { return conf_sum / static_cast<double>(hits > 0 ? hits : 1); }
    };

    ManagedTrack spawn(const Detection& det);
    void associate(
        const std::vector<int>& track_indices,
        const std::vector<const Detection*>& dets,
        std::vector<std::pair<int, int>>& matched,
        std::vector<int>& un_tracks,
        std::vector<int>& un_dets
    ) const;
    void update_matched(
        ManagedTrack& tr,
        const Detection& det,
        double dt,
        const std::vector<const Detection*>& distractors
    );
    void maybe_confirm(ManagedTrack& tr) const;
    bool try_revive_dormant(const Detection& det, const std::vector<int>& dormant_idx, double dt);

    TBDConfig cfg_;
    MotionConfig motion_cfg_;
    std::vector<ManagedTrack> tracks_;
    int next_id_ = 1;
};

}  // namespace dronetrack
