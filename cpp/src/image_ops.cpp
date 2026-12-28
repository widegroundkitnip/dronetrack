#include "dronetrack/image_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace dronetrack {

ImageU8 to_grayscale(const uint8_t* src, int w, int h, int channels, bool is_bgr) {
    ImageU8 out;
    out.width = w;
    out.height = h;
    out.channels = 1;
    out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    if (channels == 1) {
        std::memcpy(out.data.data(), src, out.data.size());
        return out;
    }
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    uint8_t* dst = out.data.data();
    // Exact integer BT.601 approximation: 0.299 R + 0.587 G + 0.114 B.
    for (size_t i = 0; i < n; ++i) {
        const uint8_t c0 = src[i * channels + 0];
        const uint8_t c1 = src[i * channels + 1];
        const uint8_t c2 = src[i * channels + 2];
        const uint32_t r = is_bgr ? c2 : c0;
        const uint32_t g = c1;
        const uint32_t b = is_bgr ? c0 : c2;
        dst[i] = static_cast<uint8_t>((77u * r + 150u * g + 29u * b + 128u) >> 8);
    }
    return out;
}

std::pair<ImageU8, std::pair<double, double>> downscale_frame(const ImageU8& src, int max_width) {
    if (max_width <= 0 || src.width <= max_width || src.empty()) {
        return {src, {1.0, 1.0}};
    }
    const int new_w = std::max(32, max_width & ~1);
    const int new_h = std::max(32, static_cast<int>(std::lround(src.height * (static_cast<double>(new_w) / src.width))) & ~1);

    ImageU8 dst;
    dst.width = new_w;
    dst.height = new_h;
    dst.channels = src.channels;
    dst.data.resize(static_cast<size_t>(new_w) * static_cast<size_t>(new_h) * static_cast<size_t>(src.channels));

    const double sx = static_cast<double>(src.width) / static_cast<double>(new_w);
    const double sy = static_cast<double>(src.height) / static_cast<double>(new_h);
    const int ch = src.channels;

    std::vector<int> x0s(new_w), x1s(new_w);
    std::vector<float> wxs(new_w);
    for (int x = 0; x < new_w; ++x) {
        double fx = (x + 0.5) * sx - 0.5;
        fx = std::clamp(fx, 0.0, static_cast<double>(src.width - 1));
        int x0 = static_cast<int>(std::floor(fx));
        x0s[x] = x0;
        x1s[x] = std::min(x0 + 1, src.width - 1);
        wxs[x] = static_cast<float>(fx - x0);
    }

    for (int y = 0; y < new_h; ++y) {
        double fy = (y + 0.5) * sy - 0.5;
        fy = std::clamp(fy, 0.0, static_cast<double>(src.height - 1));
        int y0 = static_cast<int>(std::floor(fy));
        int y1 = std::min(y0 + 1, src.height - 1);
        float wy = static_cast<float>(fy - y0);
        float inv_wy = 1.0f - wy;

        const uint8_t* row0 = src.data.data() + static_cast<size_t>(y0) * src.width * ch;
        const uint8_t* row1 = src.data.data() + static_cast<size_t>(y1) * src.width * ch;
        uint8_t* out_row = dst.data.data() + static_cast<size_t>(y) * new_w * ch;

        for (int x = 0; x < new_w; ++x) {
            const int x0 = x0s[x] * ch;
            const int x1 = x1s[x] * ch;
            const float wx = wxs[x];
            const float inv_wx = 1.0f - wx;
            for (int c = 0; c < ch; ++c) {
                float top = row0[x0 + c] * inv_wx + row0[x1 + c] * wx;
                float bot = row1[x0 + c] * inv_wx + row1[x1 + c] * wx;
                int v = static_cast<int>(std::lround(top * inv_wy + bot * wy));
                out_row[x * ch + c] = static_cast<uint8_t>(std::clamp(v, 0, 255));
            }
        }
    }
    return {std::move(dst), {static_cast<double>(src.width) / new_w, static_cast<double>(src.height) / new_h}};
}

LetterboxMeta letterbox_to_nchw_f32(
    const ImageU8& src_rgb, int target_size, std::vector<float>& out_nchw, uint8_t pad_val
) {
    LetterboxMeta meta{};
    const int h = src_rgb.height;
    const int w = src_rgb.width;
    const float scale = std::min(static_cast<float>(target_size) / std::max(1, h),
                                 static_cast<float>(target_size) / std::max(1, w));
    const int new_w = std::max(1, static_cast<int>(std::lround(w * scale)));
    const int new_h = std::max(1, static_cast<int>(std::lround(h * scale)));
    const int pad_x = (target_size - new_w) / 2;
    const int pad_y = (target_size - new_h) / 2;

    meta.scale = scale;
    meta.pad_x = static_cast<float>(pad_x);
    meta.pad_y = static_cast<float>(pad_y);

    const size_t plane = static_cast<size_t>(target_size) * static_cast<size_t>(target_size);
    out_nchw.assign(3 * plane, static_cast<float>(pad_val) / 255.0f);

    float* pR = out_nchw.data();
    float* pG = out_nchw.data() + plane;
    float* pB = out_nchw.data() + 2 * plane;

    const double sx = static_cast<double>(w) / static_cast<double>(new_w);
    const double sy = static_cast<double>(h) / static_cast<double>(new_h);
    const int ch = src_rgb.channels;
    constexpr float kInv255 = 1.0f / 255.0f;

    std::vector<int> x0s(new_w), x1s(new_w);
    std::vector<float> wxs(new_w);
    for (int x = 0; x < new_w; ++x) {
        double fx = std::clamp((x + 0.5) * sx - 0.5, 0.0, static_cast<double>(w - 1));
        int x0 = static_cast<int>(std::floor(fx));
        x0s[x] = x0;
        x1s[x] = std::min(x0 + 1, w - 1);
        wxs[x] = static_cast<float>(fx - x0);
    }

    for (int y = 0; y < new_h; ++y) {
        double fy = std::clamp((y + 0.5) * sy - 0.5, 0.0, static_cast<double>(h - 1));
        int y0 = static_cast<int>(std::floor(fy));
        int y1 = std::min(y0 + 1, h - 1);
        float wy = static_cast<float>(fy - y0);
        float inv_wy = 1.0f - wy;

        const uint8_t* row0 = src_rgb.data.data() + static_cast<size_t>(y0) * w * ch;
        const uint8_t* row1 = src_rgb.data.data() + static_cast<size_t>(y1) * w * ch;
        const size_t dst_row = static_cast<size_t>(y + pad_y) * target_size + static_cast<size_t>(pad_x);

        for (int x = 0; x < new_w; ++x) {
            const float wx = wxs[x];
            const float inv_wx = 1.0f - wx;
            if (ch == 1) {
                float top = row0[x0s[x]] * inv_wx + row0[x1s[x]] * wx;
                float bot = row1[x0s[x]] * inv_wx + row1[x1s[x]] * wx;
                float v = (top * inv_wy + bot * wy) * kInv255;
                pR[dst_row + x] = v;
                pG[dst_row + x] = v;
                pB[dst_row + x] = v;
            } else {
                const int i0 = x0s[x] * ch;
                const int i1 = x1s[x] * ch;
                float r = ((row0[i0 + 0] * inv_wx + row0[i1 + 0] * wx) * inv_wy +
                           (row1[i0 + 0] * inv_wx + row1[i1 + 0] * wx) * wy) * kInv255;
                float g = ((row0[i0 + 1] * inv_wx + row0[i1 + 1] * wx) * inv_wy +
                           (row1[i0 + 1] * inv_wx + row1[i1 + 1] * wx) * wy) * kInv255;
                float b = ((row0[i0 + 2] * inv_wx + row0[i1 + 2] * wx) * inv_wy +
                           (row1[i0 + 2] * inv_wx + row1[i1 + 2] * wx) * wy) * kInv255;
                pR[dst_row + x] = r;
                pG[dst_row + x] = g;
                pB[dst_row + x] = b;
            }
        }
    }
    return meta;
}

void warp_shift_u8(const ImageU8& src, double dx, double dy, ImageU8& dst) {
    const int w = src.width;
    const int h = src.height;
    dst.width = w;
    dst.height = h;
    dst.channels = 1;
    dst.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));

    const int idx = static_cast<int>(std::lround(dx));
    const int idy = static_cast<int>(std::lround(dy));
    if (idx == 0 && idy == 0) {
        std::memcpy(dst.data.data(), src.data.data(), dst.data.size());
        return;
    }

    for (int y = 0; y < h; ++y) {
        const int sy = std::clamp(y - idy, 0, h - 1);
        const uint8_t* srow = src.data.data() + static_cast<size_t>(sy) * w;
        uint8_t* drow = dst.data.data() + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            const int sx = std::clamp(x - idx, 0, w - 1);
            drow[x] = srow[sx];
        }
    }
}

std::pair<double, double> estimate_shift_coarse(
    const ImageU8& prev_gray, const ImageU8& curr_gray, int max_shift
) {
    if (prev_gray.empty() || prev_gray.width != curr_gray.width || prev_gray.height != curr_gray.height) {
        return {0.0, 0.0};
    }
    const int fw = prev_gray.width;
    const int fh = prev_gray.height;
    if (fw < 48 || fh < 48) return {0.0, 0.0};

    // Fast 3-level coarse-to-fine SAD pyramid (8x -> 4x -> 2x) handling up to +/-96 px pans in <0.8 ms.
    auto make_ds = [&](const ImageU8& src, int ds) -> std::pair<int, int> {
        return {src.width / ds, src.height / ds};
    };
    auto eval_level = [&](int ds, int cx, int cy, int rad, int step) -> std::pair<int, int> {
        const auto [w, h] = make_ds(prev_gray, ds);
        if (w < 16 || h < 16) return {cx, cy};
        std::vector<uint8_t> a(static_cast<size_t>(w) * h);
        std::vector<uint8_t> b(static_cast<size_t>(w) * h);
        for (int y = 0; y < h; ++y) {
            const uint8_t* pr = prev_gray.data.data() + static_cast<size_t>(y * ds) * fw;
            const uint8_t* cr = curr_gray.data.data() + static_cast<size_t>(y * ds) * fw;
            for (int x = 0; x < w; ++x) {
                a[static_cast<size_t>(y) * w + x] = pr[x * ds];
                b[static_cast<size_t>(y) * w + x] = cr[x * ds];
            }
        }
        const int lim_x = std::min(max_shift / ds, w / 3);
        const int lim_y = std::min(max_shift / ds, h / 3);
        double best_sad = std::numeric_limits<double>::infinity();
        int bx = cx, by = cy;
        for (int dy = std::max(-lim_y, cy - rad); dy <= std::min(lim_y, cy + rad); dy += step) {
            const int y0 = std::max(0, dy);
            const int y1 = std::min(h, h + dy);
            for (int dx = std::max(-lim_x, cx - rad); dx <= std::min(lim_x, cx + rad); dx += step) {
                const int x0 = std::max(0, dx);
                const int x1 = std::min(w, w + dx);
                const int area = (y1 - y0) * (x1 - x0);
                if (area < 32) continue;
                uint64_t sad = 0;
                for (int y = y0; y < y1; ++y) {
                    const uint8_t* ra = a.data() + static_cast<size_t>(y - dy) * w;
                    const uint8_t* rb = b.data() + static_cast<size_t>(y) * w;
                    for (int x = x0; x < x1; ++x) {
                        sad += static_cast<uint64_t>(std::abs(static_cast<int>(rb[x]) - static_cast<int>(ra[x - dx])));
                    }
                }
                const double norm_sad = static_cast<double>(sad) / static_cast<double>(area);
                if (norm_sad < best_sad) {
                    best_sad = norm_sad;
                    bx = dx;
                    by = dy;
                }
            }
        }
        return {bx, by};
    };

    const int r8 = std::max(2, max_shift / 8);
    auto [dx8, dy8] = eval_level(8, 0, 0, r8, 1);
    auto [dx4, dy4] = eval_level(4, dx8 * 2, dy8 * 2, 2, 1);
    auto [dx2, dy2] = eval_level(2, dx4 * 2, dy4 * 2, 2, 1);
    return {static_cast<double>(dx2 * 2), static_cast<double>(dy2 * 2)};
}

TemporalFrameBuffer::TemporalFrameBuffer(int lag_far, int lag_near)
    : lag_far_(std::max(1, lag_far)), lag_near_(std::max(1, lag_near)) {}

void TemporalFrameBuffer::reset() {
    ring_.clear();
}

const ImageU8& TemporalFrameBuffer::push(
    const ImageU8& gray, double cam_dx, double cam_dy, bool frozen
) {
    if (!ring_.empty() &&
        (ring_.back().gray.width != gray.width || ring_.back().gray.height != gray.height)) {
        ring_.clear();
    }

    if (!frozen) {
        for (auto& e : ring_) {
            e.cum_dx += cam_dx;
            e.cum_dy += cam_dy;
        }
        ring_.push_back(Entry{gray, 0.0, 0.0});
        while (static_cast<int>(ring_.size()) > lag_far_ + 1) {
            ring_.pop_front();
        }
    } else if (ring_.empty()) {
        ring_.push_back(Entry{gray, 0.0, 0.0});
    }

    const int n = static_cast<int>(ring_.size());
    const Entry& e_far = ring_[std::max(0, n - 1 - lag_far_)];
    const Entry& e_near = ring_[std::max(0, n - 1 - lag_near_)];

    warp_shift_u8(e_far.gray, e_far.cum_dx, e_far.cum_dy, warp_far_);
    warp_shift_u8(e_near.gray, e_near.cum_dx, e_near.cum_dy, warp_near_);

    const int w = gray.width;
    const int h = gray.height;
    triplet_.width = w;
    triplet_.height = h;
    triplet_.channels = 3;
    triplet_.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);

    const size_t npix = static_cast<size_t>(w) * static_cast<size_t>(h);
    const uint8_t* cur = gray.data.data();
    const uint8_t* pf = warp_far_.data.data();
    const uint8_t* pn = warp_near_.data.data();
    uint8_t* out = triplet_.data.data();

    // RGB layout matching BGR-trained [B=W(I_{t-far}), G=W(I_{t-near}), R=I_t] -> RGB [R=I_t, G=W(I_{t-near}), B=W(I_{t-far})].
    for (size_t i = 0; i < npix; ++i) {
        out[i * 3 + 0] = cur[i];
        out[i * 3 + 1] = pn[i];
        out[i * 3 + 2] = pf[i];
    }
    return triplet_;
}

}  // namespace dronetrack
