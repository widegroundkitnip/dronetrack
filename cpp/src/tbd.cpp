#include "dronetrack/tbd.hpp"
#include "dronetrack/irst.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace dronetrack {

namespace {
constexpr double kLargeCost = 1e6;
}

std::vector<std::pair<int, int>> linear_sum_assignment(
    const std::vector<double>& cost, int n_rows, int n_cols
) {
    if (n_rows <= 0 || n_cols <= 0) return {};
    const bool transposed = n_rows > n_cols;
    const int nr = transposed ? n_cols : n_rows;
    const int nc = transposed ? n_rows : n_cols;

    auto get_cost = [&](int r, int c) -> double {
        return transposed ? cost[static_cast<size_t>(c) * n_cols + r]
                          : cost[static_cast<size_t>(r) * n_cols + c];
    };

    std::vector<double> u(nr + 1, 0.0), v(nc + 1, 0.0);
    std::vector<int> p(nc + 1, 0), way(nc + 1, 0);

    for (int i = 1; i <= nr; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(nc + 1, std::numeric_limits<double>::infinity());
        std::vector<uint8_t> used(nc + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = p[j0];
            double delta = std::numeric_limits<double>::infinity();
            int j1 = 0;
            for (int j = 1; j <= nc; ++j) {
                if (!used[j]) {
                    const double cur = get_cost(i0 - 1, j - 1) - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= nc; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<std::pair<int, int>> out;
    out.reserve(static_cast<size_t>(nr));
    for (int j = 1; j <= nc; ++j) {
        if (p[j] > 0) {
            if (transposed) {
                out.emplace_back(j - 1, p[j] - 1);
            } else {
                out.emplace_back(p[j] - 1, j - 1);
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

double box_iou(double ax, double ay, double aw, double ah, double bx, double by, double bw, double bh) {
    const double x1 = std::max(ax - aw * 0.5, bx - bw * 0.5);
    const double y1 = std::max(ay - ah * 0.5, by - bh * 0.5);
    const double x2 = std::min(ax + aw * 0.5, bx + bw * 0.5);
    const double y2 = std::min(ay + ah * 0.5, by + bh * 0.5);
    const double inter = std::max(0.0, x2 - x1) * std::max(0.0, y2 - y1);
    const double uni = aw * ah + bw * bh - inter;
    return uni > 1e-6 ? (inter / uni) : 0.0;
}

double normalized_wasserstein_distance(
    double ax, double ay, double aw, double ah, double bx, double by, double bw, double bh, double c
) {
    const double dx = ax - bx;
    const double dy = ay - by;
    const double dw = aw - bw;
    const double dh = ah - bh;
    const double w2_sq = dx * dx + dy * dy + 0.25 * (dw * dw + dh * dh);
    return std::exp(-std::sqrt(std::max(0.0, w2_sq)) / std::max(c, 1.0));
}

ByteTrackTBD::ByteTrackTBD(const TBDConfig& tbd_cfg, const MotionConfig& motion_cfg)
    : cfg_(tbd_cfg), motion_cfg_(motion_cfg) {}

void ByteTrackTBD::reset() {
    tracks_.clear();
    next_id_ = 1;
}

int ByteTrackTBD::active_count() const {
    int c = 0;
    for (const auto& t : tracks_) {
        if (t.lifecycle == Lifecycle::Confirmed || t.lifecycle == Lifecycle::Coasting) ++c;
    }
    return c;
}

ByteTrackTBD::ManagedTrack ByteTrackTBD::spawn(const Detection& det) {
    ManagedTrack tr;
    tr.track_id = next_id_++;
    tr.motion = IMMFilter(motion_cfg_);
    tr.motion.reset(det.cx, det.cy);
    tr.cx = det.cx;
    tr.cy = det.cy;
    tr.w = std::max(4.0, det.w);
    tr.h = std::max(4.0, det.h);
    tr.confidence = det.confidence;
    tr.class_id = det.class_id;
    tr.lifecycle = Lifecycle::Tentative;
    tr.evidence = det.confidence;
    tr.conf_sum = det.confidence;
    tr.birth_cx = det.cx;
    tr.birth_cy = det.cy;
    tr.last_obs_cx = det.cx;
    tr.last_obs_cy = det.cy;

    const double p0 = std::clamp(det.num_classes >= 2 ? det.class_probs[0] : det.confidence, 1e-4, 1.0 - 1e-4);
    tr.llr = cfg_.sprt_corr_discount * std::log(p0 / (1.0 - p0));
    return tr;
}

void ByteTrackTBD::associate(
    const std::vector<int>& track_indices,
    const std::vector<const Detection*>& dets,
    std::vector<std::pair<int, int>>& matched,
    std::vector<int>& un_tracks,
    std::vector<int>& un_dets
) const {
    matched.clear();
    un_tracks.clear();
    un_dets.clear();
    const int nt = static_cast<int>(track_indices.size());
    const int nd = static_cast<int>(dets.size());
    if (nt == 0 || nd == 0) {
        for (int i = 0; i < nt; ++i) un_tracks.push_back(i);
        for (int j = 0; j < nd; ++j) un_dets.push_back(j);
        return;
    }

    std::vector<double> cost(static_cast<size_t>(nt) * nd, kLargeCost);
    for (int i = 0; i < nt; ++i) {
        const ManagedTrack& tr = tracks_[track_indices[i]];
        const double scale = std::max(24.0, std::max(tr.w, tr.h));
        const auto cov = tr.motion.position_covariance();
        const double cov_r = 3.5 * std::sqrt(std::max({cov[0], cov[3], 1.0}));
        const double max_dist = std::max(
            cfg_.max_assoc_dist_factor * scale * (1.0 + 0.25 * std::min(tr.misses, 12)),
            cov_r
        );
        const double nwd_c = std::max(12.0, 0.75 * scale);

        for (int j = 0; j < nd; ++j) {
            const Detection& d = *dets[j];
            const double dist = std::hypot(d.cx - tr.cx, d.cy - tr.cy);
            if (dist > max_dist) continue;
            const double area_ratio = (d.w * d.h) / std::max(1.0, tr.w * tr.h);
            if (area_ratio < 0.15 || area_ratio > 6.5) continue;

            const double iou = box_iou(tr.cx, tr.cy, tr.w, tr.h, d.cx, d.cy, d.w, d.h);
            const double nwd = normalized_wasserstein_distance(tr.cx, tr.cy, tr.w, tr.h, d.cx, d.cy, d.w, d.h, nwd_c);
            if (tr.hits >= 3 && iou < 0.05 && nwd < 0.25) {
                if (!tr.motion.gate_allows(d.cx, d.cy, std::max(tr.w, tr.h), std::max(motion_cfg_.sigma_det * 2.5, 5.0))) {
                    continue;
                }
            }
            const double norm_dist = dist / std::max(1.0, max_dist);
            cost[static_cast<size_t>(i) * nd + j] = 0.45 * (1.0 - nwd) + 0.20 * (1.0 - iou) + 0.35 * norm_dist;
        }
    }

    const auto pairs = linear_sum_assignment(cost, nt, nd);
    std::vector<uint8_t> mt(nt, 0), md(nd, 0);
    for (const auto& [r, c] : pairs) {
        if (cost[static_cast<size_t>(r) * nd + c] < kLargeCost * 0.5) {
            matched.emplace_back(r, c);
            mt[r] = 1;
            md[c] = 1;
        }
    }
    for (int i = 0; i < nt; ++i) if (!mt[i]) un_tracks.push_back(i);
    for (int j = 0; j < nd; ++j) if (!md[j]) un_dets.push_back(j);
}

void ByteTrackTBD::update_matched(
    ManagedTrack& tr,
    const Detection& det,
    double dt,
    const std::vector<const Detection*>& distractors
) {
    const double step = std::hypot(det.cx - tr.last_obs_cx, det.cy - tr.last_obs_cy);
    tr.steps.push_back(step);
    if (tr.steps.size() > 12) tr.steps.pop_front();

    const bool is_high = det.confidence >= cfg_.high_conf;
    const double sigma = is_high ? motion_cfg_.sigma_det : motion_cfg_.sigma_match_base;
    const double obs_dt = std::max(dt, tr.elapsed_since_obs);
    tr.motion.observe(det.cx, det.cy, obs_dt, sigma, is_high);
    tr.elapsed_since_obs = 0.0;

    tr.cx = det.cx;
    tr.cy = det.cy;
    tr.last_obs_cx = det.cx;
    tr.last_obs_cy = det.cy;
    tr.w = std::max(4.0, tr.w + cfg_.size_blend * (det.w - tr.w));
    tr.h = std::max(4.0, tr.h + cfg_.size_blend * (det.h - tr.h));
    tr.confidence = det.confidence;
    ++tr.hits;
    tr.misses = 0;
    tr.dormant_frames = 0;
    tr.evidence = std::min(10.0, tr.evidence * 0.92 + det.confidence);
    tr.conf_sum += det.confidence;

    const double p_drone = std::clamp(det.num_classes >= 2 ? det.class_probs[0] : det.confidence, 0.02, 0.98);
    const double p_null = std::clamp(cfg_.high_conf * 0.75, 0.08, 0.45);
    double step_llr = std::log(p_drone / p_null);

    double best_dist = 0.0;
    for (const Detection* dd : distractors) {
        if (box_iou(det.cx, det.cy, det.w, det.h, dd->cx, dd->cy, dd->w, dd->h) >= 0.25 ||
            std::hypot(det.cx - dd->cx, det.cy - dd->cy) <= 0.75 * std::max({det.w, det.h, 16.0})) {
            best_dist = std::max(best_dist, dd->confidence);
        }
    }
    if (best_dist > 0.20) step_llr -= 2.0 * best_dist;

    step_llr = std::clamp(step_llr, -3.0, 2.5);
    tr.llr = std::clamp(tr.llr + cfg_.sprt_corr_discount * step_llr, -12.0, 20.0);

    if (tr.lifecycle == Lifecycle::Coasting) {
        tr.lifecycle = Lifecycle::Confirmed;
    } else if (tr.lifecycle == Lifecycle::Tentative) {
        maybe_confirm(tr);
    }
}

void ByteTrackTBD::maybe_confirm(ManagedTrack& tr) const {
    if (tr.hits < cfg_.confirm_min_hits) return;
    if (cfg_.use_sprt) {
        if (tr.llr < cfg_.sprt_alert_thresh && tr.evidence < cfg_.confirm_score_threshold * 1.35) return;
    } else if (tr.evidence < cfg_.confirm_score_threshold) {
        return;
    }

    const double net_disp = std::hypot(tr.cx - tr.birth_cx, tr.cy - tr.birth_cy);
    const bool moving = net_disp >= cfg_.static_disp_min_px;
    const bool hover = tr.mean_confidence() >= cfg_.static_override_conf && tr.hits >= cfg_.confirm_frames;
    if (!moving && !hover) return;

    if (tr.steps.size() >= 3) {
        std::vector<double> s(tr.steps.begin(), tr.steps.end());
        std::sort(s.begin(), s.end());
        const double med = s[s.size() / 2];
        const double max_s = s.back();
        if (med >= 2.0 && max_s > cfg_.max_jerk_ratio * med && max_s > 2.0 * std::max(tr.w, tr.h)) {
            return;
        }
    }
    tr.lifecycle = Lifecycle::Confirmed;
}

bool ByteTrackTBD::try_revive_dormant(const Detection& det, const std::vector<int>& dormant_idx, double dt) {
    int best_i = -1;
    double best_dist = std::numeric_limits<double>::infinity();
    for (int idx : dormant_idx) {
        const ManagedTrack& tr = tracks_[idx];
        if (tr.lifecycle != Lifecycle::Dormant) continue;
        const int elapsed = std::max(1, tr.dormant_frames + tr.misses);
        const double max_reach = std::max(80.0, 6.0 * std::max(tr.w, tr.h)) + 12.0 * std::min(elapsed, 40);
        const double dist = std::hypot(det.cx - tr.cx, det.cy - tr.cy);
        if (dist > max_reach) continue;
        const double area_ratio = (det.w * det.h) / std::max(1.0, tr.w * tr.h);
        if (area_ratio < 0.25 || area_ratio > 4.0) continue;
        if (dist < best_dist) {
            best_dist = dist;
            best_i = idx;
        }
    }
    if (best_i >= 0) {
        tracks_[best_i].motion.reset(det.cx, det.cy);
        tracks_[best_i].lifecycle = Lifecycle::Confirmed;
        update_matched(tracks_[best_i], det, dt, {});
        return true;
    }
    return false;
}

std::vector<TrackResult> ByteTrackTBD::update(
    const std::vector<Detection>& detections,
    double dt,
    double cam_dx,
    double cam_dy,
    int frame_w,
    int frame_h,
    bool include_tentative,
    const ImageU8* gray_img,
    bool detector_ran
) {
    // 1. Camera motion compensation & forward prediction.
    for (auto& tr : tracks_) {
        if (cam_dx != 0.0 || cam_dy != 0.0) {
            tr.motion.shift_position(cam_dx, cam_dy);
            tr.birth_cx += cam_dx;
            tr.birth_cy += cam_dy;
            tr.last_obs_cx += cam_dx;
            tr.last_obs_cy += cam_dy;
        }
        if (tr.lifecycle == Lifecycle::Dormant) {
            ++tr.dormant_frames;
            if (tr.dormant_frames > cfg_.dormant_max_frames) tr.lifecycle = Lifecycle::Lost;
            continue;
        }
        auto [px, py] = tr.motion.predict(dt);
        if (frame_w > 0 && frame_h > 0) {
            px = std::clamp(px, 0.0, static_cast<double>(frame_w - 1));
            py = std::clamp(py, 0.0, static_cast<double>(frame_h - 1));
        }
        tr.cx = px;
        tr.cy = py;
        tr.elapsed_since_obs += dt;
        if (detector_ran || tr.lifecycle != Lifecycle::Tentative) ++tr.age;
    }

    std::vector<const Detection*> high_dets, low_dets, distractors;
    for (const auto& d : detections) {
        if (d.class_id != cfg_.target_class) {
            distractors.push_back(&d);
        } else if (d.confidence >= cfg_.high_conf) {
            high_dets.push_back(&d);
        } else if (d.confidence >= cfg_.low_conf) {
            low_dets.push_back(&d);
        }
    }

    std::vector<int> active, tentative, dormant;
    for (int i = 0; i < static_cast<int>(tracks_.size()); ++i) {
        const auto lc = tracks_[i].lifecycle;
        if (lc == Lifecycle::Confirmed || lc == Lifecycle::Coasting) active.push_back(i);
        else if (lc == Lifecycle::Tentative) tentative.push_back(i);
        else if (lc == Lifecycle::Dormant) dormant.push_back(i);
    }

    std::vector<std::pair<int, int>> m1, m2, m3;
    std::vector<int> un_active, un_high, un_active2, un_low, un_tent, un_high2;

    // 2. Stage 1: active vs high-conf detections.
    associate(active, high_dets, m1, un_active, un_high);
    for (const auto& [ti, di] : m1) {
        update_matched(tracks_[active[ti]], *high_dets[di], dt, distractors);
    }

    // 3. Stage 2: remaining active vs low-conf detections.
    std::vector<int> rem_active;
    for (int idx : un_active) rem_active.push_back(active[idx]);
    associate(rem_active, low_dets, m2, un_active2, un_low);
    for (const auto& [ti, di] : m2) {
        update_matched(tracks_[rem_active[ti]], *low_dets[di], dt, distractors);
    }

    for (int idx : un_active2) {
        ManagedTrack& tr = tracks_[rem_active[idx]];
        auto [cx_c, cy_c] = tr.motion.coast(dt);
        if (frame_w > 0 && frame_h > 0) {
            cx_c = std::clamp(cx_c, 0.0, static_cast<double>(frame_w - 1));
            cy_c = std::clamp(cy_c, 0.0, static_cast<double>(frame_h - 1));
        }
        tr.cx = cx_c; tr.cy = cy_c;
        if (detector_ran || !detections.empty()) {
            ++tr.misses;
            tr.evidence *= 0.85;
            tr.llr = std::max(-12.0, tr.llr - 0.15);
        }
        if (tr.misses > cfg_.max_coast_frames) {
            tr.lifecycle = (cfg_.dormant_max_frames > 0) ? Lifecycle::Dormant : Lifecycle::Lost;
            tr.dormant_frames = 0;
        } else {
            tr.lifecycle = Lifecycle::Coasting;
        }
    }

    // 4. Stage 3: tentative vs remaining high-conf detections.
    std::vector<const Detection*> rem_high;
    for (int di : un_high) rem_high.push_back(high_dets[di]);
    associate(tentative, rem_high, m3, un_tent, un_high2);
    for (const auto& [ti, di] : m3) {
        update_matched(tracks_[tentative[ti]], *rem_high[di], dt, distractors);
    }
    for (int idx : un_tent) {
        ManagedTrack& tr = tracks_[tentative[idx]];
        auto [cx_c, cy_c] = tr.motion.coast(dt);
        if (frame_w > 0 && frame_h > 0) {
            cx_c = std::clamp(cx_c, 0.0, static_cast<double>(frame_w - 1));
            cy_c = std::clamp(cy_c, 0.0, static_cast<double>(frame_h - 1));
        }
        tr.cx = cx_c; tr.cy = cy_c;
        if (detector_ran) {
            ++tr.misses;
            tr.evidence *= 0.80;
            tr.llr -= 0.35;
            if (tr.misses > cfg_.tentative_max_misses || tr.age > cfg_.tentative_max_age ||
                tr.llr < cfg_.sprt_reject_thresh) {
                tr.lifecycle = Lifecycle::Lost;
            }
        }
    }

    // 5. Revive dormant or spawn new tentative tracks.
    for (int di : un_high2) {
        const Detection& det = *rem_high[di];
        bool dup = false;
        for (int idx : active) {
            const ManagedTrack& tr = tracks_[idx];
            if (tr.lifecycle == Lifecycle::Lost || tr.lifecycle == Lifecycle::Dormant) continue;
            if (box_iou(tr.cx, tr.cy, tr.w, tr.h, det.cx, det.cy, det.w, det.h) > 0.35) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        if (!dormant.empty() && try_revive_dormant(det, dormant, dt)) continue;
        tracks_.push_back(spawn(det));
    }

    // 6. Prune lost tracks and emit outputs.
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(),
                       [](const ManagedTrack& t) { return t.lifecycle == Lifecycle::Lost; }),
        tracks_.end()
    );

    std::vector<TrackResult> out;
    for (const auto& tr : tracks_) {
        if (tr.lifecycle == Lifecycle::Dormant) continue;
        if (tr.lifecycle == Lifecycle::Tentative && !include_tentative) continue;
        double ox = tr.cx;
        double oy = tr.cy;
        if (cfg_.plume_lead_ratio > 0.0 && gray_img != nullptr && !gray_img->empty() && tr.hits >= 2) {
            std::tie(ox, oy) = plume_leading_edge(
                *gray_img, ox, oy, tr.w, tr.h, tr.motion.vx(), tr.motion.vy(), cfg_.plume_lead_ratio
            );
        }
        TrackResult r;
        r.track_id = tr.track_id;
        r.cx = ox;
        r.cy = oy;
        r.w = tr.w;
        r.h = tr.h;
        r.vx = tr.motion.vx();
        r.vy = tr.motion.vy();
        r.confidence = (tr.misses == 0) ? tr.confidence : (tr.confidence * 0.5);
        r.llr = tr.llr;
        r.class_id = tr.class_id;
        r.coasting = (tr.misses > 0);
        out.push_back(r);
    }
    return out;
}

}  // namespace dronetrack
