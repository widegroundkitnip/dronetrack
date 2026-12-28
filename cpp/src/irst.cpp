#include "dronetrack/irst.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace dronetrack {

namespace {

inline int clamp_idx(int v, int hi) {
    return v < 0 ? 0 : (v > hi ? hi : v);
}

void build_integral_images(
    const double* img,
    int w,
    int h,
    std::vector<double>& ii,
    std::vector<double>& ii_sq
) {
    const int stride = w + 1;
    ii.assign(static_cast<size_t>(h + 1) * stride, 0.0);
    ii_sq.assign(static_cast<size_t>(h + 1) * stride, 0.0);
    for (int y = 0; y < h; ++y) {
        double row_sum = 0.0;
        double row_sq = 0.0;
        const double* src = img + static_cast<size_t>(y) * w;
        const double* prev_ii = ii.data() + static_cast<size_t>(y) * stride;
        const double* prev_sq = ii_sq.data() + static_cast<size_t>(y) * stride;
        double* cur_ii = ii.data() + static_cast<size_t>(y + 1) * stride;
        double* cur_sq = ii_sq.data() + static_cast<size_t>(y + 1) * stride;
        for (int x = 0; x < w; ++x) {
            const double v = src[x];
            row_sum += v;
            row_sq += v * v;
            cur_ii[x + 1] = prev_ii[x + 1] + row_sum;
            cur_sq[x + 1] = prev_sq[x + 1] + row_sq;
        }
    }
}

void box_mean_and_sq(
    const std::vector<double>& ii,
    const std::vector<double>& ii_sq,
    int w,
    int h,
    int r,
    std::vector<double>& out_mean,
    std::vector<double>* out_sq
) {
    const int stride = w + 1;
    const size_t npix = static_cast<size_t>(w) * h;
    out_mean.resize(npix);
    if (out_sq) out_sq->resize(npix);

    for (int y = 0; y < h; ++y) {
        const int y0 = std::max(0, y - r);
        const int y1 = std::min(h, y + r + 1);
        const int bh = y1 - y0;
        const double* r0 = ii.data() + static_cast<size_t>(y0) * stride;
        const double* r1 = ii.data() + static_cast<size_t>(y1) * stride;
        const double* s0 = ii_sq.data() + static_cast<size_t>(y0) * stride;
        const double* s1 = ii_sq.data() + static_cast<size_t>(y1) * stride;
        double* om = out_mean.data() + static_cast<size_t>(y) * w;
        double* os = out_sq ? (out_sq->data() + static_cast<size_t>(y) * w) : nullptr;

        for (int x = 0; x < w; ++x) {
            const int x0 = std::max(0, x - r);
            const int x1 = std::min(w, x + r + 1);
            const double inv_area = 1.0 / static_cast<double>(bh * (x1 - x0));
            om[x] = (r1[x1] - r0[x1] - r1[x0] + r0[x0]) * inv_area;
            if (os) {
                os[x] = (s1[x1] - s0[x1] - s1[x0] + s0[x0]) * inv_area;
            }
        }
    }
}

}  // namespace

std::pair<double, double> plume_leading_edge(
    const ImageU8& gray,
    double cx,
    double cy,
    double w,
    double h,
    double vx,
    double vy,
    double lead_ratio,
    double min_speed_px_s
) {
    const double speed = std::hypot(vx, vy);
    if (speed < min_speed_px_s || lead_ratio <= 0.0 || gray.empty()) {
        return {cx, cy};
    }
    const double ux = vx / speed;
    const double uy = vy / speed;
    const double proj_extent = std::abs(ux) * w + std::abs(uy) * h;
    const double max_shift = std::max(2.0, lead_ratio * proj_extent);
    const double far_ahead = std::max(max_shift * 1.8, proj_extent * 0.95 + 6.0);
    const double t_min = -0.35 * proj_extent;
    const int n_steps = std::max(15, static_cast<int>(std::lround((far_ahead - t_min) * 1.5)) + 5);

    std::vector<double> ts(n_steps);
    std::vector<double> prof(n_steps);
    double peak = 0.0;
    for (int i = 0; i < n_steps; ++i) {
        const double t = t_min + (far_ahead - t_min) * (static_cast<double>(i) / (n_steps - 1));
        ts[i] = t;
        const int ix = clamp_idx(static_cast<int>(std::lround(cx + ux * t)), gray.width - 1);
        const int iy = clamp_idx(static_cast<int>(std::lround(cy + uy * t)), gray.height - 1);
        const double v = static_cast<double>(gray.data[static_cast<size_t>(iy) * gray.width + ix]);
        prof[i] = v;
        if (v > peak) peak = v;
    }

    const int tail_n = std::max(2, n_steps / 5);
    std::vector<double> tail(prof.end() - tail_n, prof.end());
    std::nth_element(tail.begin(), tail.begin() + tail.size() / 2, tail.end());
    const double bg = tail[tail.size() / 2];

    if (peak - bg < 5.0) {
        return {cx + ux * (0.5 * max_shift), cy + uy * (0.5 * max_shift)};
    }
    const double thr = bg + 0.20 * (peak - bg);
    int last_above = -1;
    for (int i = 0; i < n_steps; ++i) {
        if (ts[i] >= 0.0 && prof[i] >= thr) {
            last_above = i;
        }
    }
    if (last_above < 0) return {cx, cy};
    const double lead_t = std::min(max_shift, ts[last_above]);
    const double nx = std::clamp(cx + ux * lead_t, 0.0, static_cast<double>(gray.width - 1));
    const double ny = std::clamp(cy + uy * lead_t, 0.0, static_cast<double>(gray.height - 1));
    return {nx, ny};
}

IRSTDetector::IRSTDetector(const IRSTConfig& cfg) : cfg_(cfg) {}

void IRSTDetector::reset() {
    prev_gray_ = ImageU8{};
}

void IRSTDetector::compute_mpcm(
    const double* img,
    int w,
    int h,
    const std::vector<int>& scales,
    double plume_blend,
    std::vector<double>& best_snr,
    std::vector<int>& best_scale
) {
    const size_t npix = static_cast<size_t>(w) * h;
    best_snr.assign(npix, 0.0);
    best_scale.assign(npix, 1);

    build_integral_images(img, w, h, ii_, ii_sq_);
    const double pb = std::clamp(plume_blend, 0.0, 1.0);
    const double nf = std::max(0.5, cfg_.noise_floor);

    for (int r_raw : scales) {
        const int r = std::max(1, r_raw);
        const int step = 2 * r + 1;
        const int r_guard = r + 2;
        const int r_out = std::max(r * 3 + 3, r_guard + 4);

        box_mean_and_sq(ii_, ii_sq_, w, h, r, m0_, nullptr);
        box_mean_and_sq(ii_, ii_sq_, w, h, r_guard, m_guard_, &sq_guard_);
        box_mean_and_sq(ii_, ii_sq_, w, h, r_out, m_out_, &sq_out_);

        const double n_g = static_cast<double>((2 * r_guard + 1) * (2 * r_guard + 1));
        const double n_o = static_cast<double>((2 * r_out + 1) * (2 * r_out + 1));
        const double n_bg = std::max(1.0, n_o - n_g);

        auto dir_pair_min = [&](int y, int x, double sign) -> double {
            const double c0 = m0_[static_cast<size_t>(y) * w + x];
            const int yn = clamp_idx(y - step, h - 1);
            const int ys = clamp_idx(y + step, h - 1);
            const int xw = clamp_idx(x - step, w - 1);
            const int xe = clamp_idx(x + step, w - 1);

            auto d = [&](int yy, int xx) -> double {
                double v = sign * (c0 - m0_[static_cast<size_t>(yy) * w + xx]);
                return v > 0.0 ? v : 0.0;
            };
            const double p1 = d(yn, x) * d(ys, x);
            const double p2 = d(y, xw) * d(y, xe);
            const double p3 = d(yn, xw) * d(ys, xe);
            const double p4 = d(yn, xe) * d(ys, xw);
            return std::sqrt(std::min({p1, p2, p3, p4}));
        };

        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                const double bg_mean = (m_out_[idx] * n_o - m_guard_[idx] * n_g) / n_bg;
                const double bg_sq = (sq_out_[idx] * n_o - sq_guard_[idx] * n_g) / n_bg;
                const double bg_std = std::max(std::sqrt(std::max(0.0, bg_sq - bg_mean * bg_mean)), nf);

                double c_dir = 0.0;
                double c_iso = 0.0;
                if (cfg_.polarity > 0) {
                    c_dir = dir_pair_min(y, x, 1.0);
                    c_iso = std::max(0.0, m0_[idx] - bg_mean);
                } else if (cfg_.polarity < 0) {
                    c_dir = dir_pair_min(y, x, -1.0);
                    c_iso = std::max(0.0, bg_mean - m0_[idx]);
                } else {
                    c_dir = std::max(dir_pair_min(y, x, 1.0), dir_pair_min(y, x, -1.0));
                    c_iso = std::abs(m0_[idx] - bg_mean);
                }
                const double snr = ((1.0 - pb) * c_dir + pb * c_iso) / bg_std;
                if (snr > best_snr[idx]) {
                    best_snr[idx] = snr;
                    best_scale[idx] = r;
                }
            }
        }
    }
}

std::vector<Detection> IRSTDetector::detect(
    const ImageU8& gray, double cam_dx, double cam_dy, int topk_override
) {
    if (gray.empty()) return {};
    const int w = gray.width;
    const int h = gray.height;
    const size_t npix = static_cast<size_t>(w) * h;

    img_f_.resize(npix);
    for (size_t i = 0; i < npix; ++i) {
        img_f_[i] = static_cast<double>(gray.data[i]);
    }

    compute_mpcm(img_f_.data(), w, h, cfg_.scales, cfg_.plume_blend, best_snr_, best_scale_);

    // Coarse 4x downsampled pass for large 20-90 px telescopic boost plumes.
    if (cfg_.plume_blend >= 0.20 && std::min(w, h) >= 96) {
        const int w4 = w / 4;
        const int h4 = h / 4;
        std::vector<double> small(static_cast<size_t>(w4) * h4, 0.0);
        for (int y = 0; y < h4; ++y) {
            for (int x = 0; x < w4; ++x) {
                double s = 0.0;
                for (int dy = 0; dy < 4; ++dy) {
                    for (int dx = 0; dx < 4; ++dx) {
                        s += img_f_[static_cast<size_t>(y * 4 + dy) * w + (x * 4 + dx)];
                    }
                }
                small[static_cast<size_t>(y) * w4 + x] = s * 0.0625;
            }
        }
        std::vector<double> c_snr;
        std::vector<int> c_sc;
        compute_mpcm(small.data(), w4, h4, {2, 4}, std::min(0.6, cfg_.plume_blend * 1.5), c_snr, c_sc);
        for (int y = 0; y < h4 * 4; ++y) {
            for (int x = 0; x < w4 * 4; ++x) {
                const size_t ci = static_cast<size_t>(y / 4) * w4 + (x / 4);
                const size_t fi = static_cast<size_t>(y) * w + x;
                if (c_snr[ci] > best_snr_[fi]) {
                    best_snr_[fi] = c_snr[ci];
                    best_scale_[fi] = c_sc[ci] * 4;
                }
            }
        }
    }

    // Optional CMC-aligned temporal residual blending.
    const double tw = std::clamp(cfg_.temporal_weight, 0.0, 1.0);
    if (tw > 0.0 && prev_gray_.width == w && prev_gray_.height == h) {
        ImageU8 prev_aligned;
        warp_shift_u8(prev_gray_, cam_dx, cam_dy, prev_aligned);
        std::vector<double> diff(npix);
        double sum = 0.0, sq = 0.0;
        for (size_t i = 0; i < npix; ++i) {
            double d = std::abs(static_cast<double>(gray.data[i]) - static_cast<double>(prev_aligned.data[i]));
            diff[i] = d;
            sum += d;
            sq += d * d;
        }
        const double mean = sum / static_cast<double>(npix);
        const double d_std = std::max(std::sqrt(std::max(0.0, sq / npix - mean * mean)), cfg_.noise_floor);
        for (size_t i = 0; i < npix; ++i) {
            const double t_snr = diff[i] / d_std;
            best_snr_[i] = (1.0 - tw) * best_snr_[i] + tw * std::min(best_snr_[i] * 1.5 + 1.0, t_snr);
        }
    }

    prev_gray_ = gray;
    ++calls_;

    // Peak extraction + NMS + sub-pixel weighted centroid.
    struct Cand {
        int x, y;
        double snr;
    };
    std::vector<Cand> cands;
    const int b = std::max(1, cfg_.border_px);
    for (int y = b; y < h - b; ++y) {
        for (int x = b; x < w - b; ++x) {
            const double s = best_snr_[static_cast<size_t>(y) * w + x];
            if (s >= cfg_.snr_thresh) {
                cands.push_back({x, y, s});
            }
        }
    }
    if (cands.empty()) return {};

    if (cands.size() > 2048) {
        std::nth_element(cands.begin(), cands.begin() + 2048, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.snr > b.snr; });
        cands.resize(2048);
    }
    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.snr > b.snr; });

    const int limit = topk_override > 0 ? topk_override : cfg_.topk;
    const int r_nms_sq = std::max(2, cfg_.nms_radius) * std::max(2, cfg_.nms_radius);
    std::vector<uint8_t> suppressed(cands.size(), 0);
    std::vector<Detection> out;
    out.reserve(static_cast<size_t>(limit));

    for (size_t i = 0; i < cands.size(); ++i) {
        if (suppressed[i]) continue;
        const int px = cands[i].x;
        const int py = cands[i].y;
        const double peak = cands[i].snr;
        const int r_s = best_scale_[static_cast<size_t>(py) * w + px];

        for (size_t j = i + 1; j < cands.size(); ++j) {
            const int dx = cands[j].x - px;
            const int dy = cands[j].y - py;
            if (dx * dx + dy * dy <= r_nms_sq) suppressed[j] = 1;
        }

        const int win = std::clamp(r_s * 3 + 2, 4, 48);
        const int y0 = std::max(0, py - win);
        const int y1 = std::min(h, py + win + 1);
        const int x0 = std::max(0, px - win);
        const int x1 = std::min(w, px + win + 1);
        const double cut = std::max(cfg_.snr_thresh * 0.5, peak * 0.35);

        double wsum = 0.0, sx = 0.0, sy = 0.0;
        int min_x = x1, max_x = x0, min_y = y1, max_y = y0;
        for (int yy = y0; yy < y1; ++yy) {
            for (int xx = x0; xx < x1; ++xx) {
                const double s = best_snr_[static_cast<size_t>(yy) * w + xx];
                if (s >= cut) {
                    wsum += s;
                    sx += s * xx;
                    sy += s * yy;
                    min_x = std::min(min_x, xx);
                    max_x = std::max(max_x, xx);
                    min_y = std::min(min_y, yy);
                    max_y = std::max(max_y, yy);
                }
            }
        }

        Detection det;
        if (wsum > 1e-6) {
            det.cx = sx / wsum;
            det.cy = sy / wsum;
            det.w = static_cast<double>(std::max({4, (max_x - min_x) + 3, 2 * r_s + 2}));
            det.h = static_cast<double>(std::max({4, (max_y - min_y) + 3, 2 * r_s + 2}));
        } else {
            det.cx = static_cast<double>(px);
            det.cy = static_cast<double>(py);
            det.w = det.h = static_cast<double>(std::max(4, 2 * r_s + 2));
        }
        const double z = std::clamp((peak - cfg_.snr_thresh) / 2.5, -12.0, 12.0);
        const double sig = 1.0 / (1.0 + std::exp(-z));
        det.confidence = std::clamp(0.35 + 0.64 * sig, 0.05, 0.99);
        det.class_id = 0;
        det.class_probs = {det.confidence, 1.0 - det.confidence, 0.0, 0.0};
        det.num_classes = 2;
        out.push_back(det);
        if (static_cast<int>(out.size()) >= limit) break;
    }
    return out;
}

}  // namespace dronetrack
