#pragma once

#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace dronetrack {

struct ImageU8 {
    int width = 0;
    int height = 0;
    int channels = 1;  // 1 (gray) or 3 (RGB/BGR)
    std::vector<uint8_t> data;

    bool empty() const { return width <= 0 || height <= 0 || data.empty(); }
};

struct LetterboxMeta {
    float scale = 1.0f;
    float pad_x = 0.0f;
    float pad_y = 0.0f;
};

/// Convert RGB or BGR interleaved uint8 frame to single-channel luma uint8.
ImageU8 to_grayscale(const uint8_t* src, int w, int h, int channels, bool is_bgr = true);

/// Resize with bilinear interpolation when 0 < max_width < src.width.
/// Resized dimensions are even and at least 32 pixels each. Rounding and the
/// minimum can change the aspect ratio or exceed a requested width below 32.
/// Returns {downscaled_image, {scale_x, scale_y}} mapping downscaled coords back to native.
std::pair<ImageU8, std::pair<double, double>> downscale_frame(const ImageU8& src, int max_width);

/// Aspect-preserving bilinear resize + symmetric padding into NCHW float32 [0,1] RGB tensor.
LetterboxMeta letterbox_to_nchw_f32(
    const ImageU8& src_rgb, int target_size, std::vector<float>& out_nchw, uint8_t pad_val = 114
);

/// Shift a single-channel uint8 image by integer (dx, dy) with edge clamping.
void warp_shift_u8(const ImageU8& src, double dx, double dy, ImageU8& dst);

/// Fast coarse translational GMC using 4x-downsampled block-SAD search around (0,0).
std::pair<double, double> estimate_shift_coarse(
    const ImageU8& prev_gray, const ImageU8& curr_gray, int max_shift = 24
);

/// RGB channels: current frame, aligned near frame, aligned far frame.
class TemporalFrameBuffer {
public:
    TemporalFrameBuffer(int lag_far = 4, int lag_near = 1);

    void reset();

    /// Push current grayscale frame + camera shift (prev -> curr) and build 3-ch RGB triplet.
    const ImageU8& push(const ImageU8& gray, double cam_dx = 0.0, double cam_dy = 0.0, bool frozen = false);

private:
    struct Entry {
        ImageU8 gray;
        double cum_dx = 0.0;
        double cum_dy = 0.0;
    };
    int lag_far_;
    int lag_near_;
    std::deque<Entry> ring_;
    ImageU8 warp_far_;
    ImageU8 warp_near_;
    ImageU8 triplet_;
};

}  // namespace dronetrack
