#include "dronetrack/onnx_detector.hpp"
#include "dronetrack/tbd.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace dronetrack {

namespace {

constexpr float kMeanRGB[3] = {0.485f, 0.456f, 0.406f};
constexpr float kStdRGB[3] = {0.229f, 0.224f, 0.225f};
constexpr int kTplSz = 128;
constexpr int kSearchSz = 256;
constexpr int kMapSz = 16;

void crop_vit_blob(
    const ImageU8& rgb,
    double cx,
    double cy,
    int crop_sz,
    int out_sz,
    std::vector<float>& out_blob,
    double& out_x0,
    double& out_y0
) {
    crop_sz = std::max(4, crop_sz);
    const int x0 = static_cast<int>(std::lround(cx - crop_sz * 0.5));
    const int y0 = static_cast<int>(std::lround(cy - crop_sz * 0.5));
    out_x0 = static_cast<double>(x0);
    out_y0 = static_cast<double>(y0);

    const size_t plane = static_cast<size_t>(out_sz) * static_cast<size_t>(out_sz);
    out_blob.resize(3 * plane);
    float* pR = out_blob.data();
    float* pG = pR + plane;
    float* pB = pG + plane;

    const int fw = rgb.width;
    const int fh = rgb.height;
    const int ch = rgb.channels;
    const double scale = static_cast<double>(crop_sz) / static_cast<double>(out_sz);
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int y = 0; y < out_sz; ++y) {
        const double fy = y0 + (y + 0.5) * scale - 0.5;
        const int sy0 = std::clamp(static_cast<int>(std::floor(fy)), 0, fh - 1);
        const int sy1 = std::clamp(sy0 + 1, 0, fh - 1);
        const float wy = static_cast<float>(std::clamp(fy - std::floor(fy), 0.0, 1.0));
        const float inv_wy = 1.0f - wy;

        const uint8_t* r0 = rgb.data.data() + static_cast<size_t>(sy0) * fw * ch;
        const uint8_t* r1 = rgb.data.data() + static_cast<size_t>(sy1) * fw * ch;
        const size_t dst_row = static_cast<size_t>(y) * out_sz;

        for (int x = 0; x < out_sz; ++x) {
            const double fx = x0 + (x + 0.5) * scale - 0.5;
            const int sx0 = std::clamp(static_cast<int>(std::floor(fx)), 0, fw - 1);
            const int sx1 = std::clamp(sx0 + 1, 0, fw - 1);
            const float wx = static_cast<float>(std::clamp(fx - std::floor(fx), 0.0, 1.0));
            const float inv_wx = 1.0f - wx;

            float vals[3];
            if (ch == 1) {
                const float v = ((r0[sx0] * inv_wx + r0[sx1] * wx) * inv_wy +
                                 (r1[sx0] * inv_wx + r1[sx1] * wx) * wy) * kInv255;
                vals[0] = vals[1] = vals[2] = v;
            } else {
                const int i0 = sx0 * ch;
                const int i1 = sx1 * ch;
                for (int c = 0; c < 3; ++c) {
                    vals[c] = ((r0[i0 + c] * inv_wx + r0[i1 + c] * wx) * inv_wy +
                               (r1[i0 + c] * inv_wx + r1[i1 + c] * wx) * wy) * kInv255;
                }
            }
            pR[dst_row + x] = (vals[0] - kMeanRGB[0]) / kStdRGB[0];
            pG[dst_row + x] = (vals[1] - kMeanRGB[1]) / kStdRGB[1];
            pB[dst_row + x] = (vals[2] - kMeanRGB[2]) / kStdRGB[2];
        }
    }
}

Ort::Env& shared_ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "dronetrack_edge");
    return env;
}

}  // namespace

struct ONNXDetector::Impl {
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::string input_name;
    std::string output_name;
};

ONNXDetector::ONNXDetector(const std::string& model_path, int imgsz, int num_threads)
    : impl_(std::make_unique<Impl>()), imgsz_(imgsz) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(std::max(1, num_threads));
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    impl_->session = std::make_unique<Ort::Session>(shared_ort_env(), model_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    impl_->input_name = impl_->session->GetInputNameAllocated(0, alloc).get();
    impl_->output_name = impl_->session->GetOutputNameAllocated(0, alloc).get();
}

ONNXDetector::~ONNXDetector() = default;

std::vector<Detection> ONNXDetector::detect(
    const ImageU8& rgb, double conf_thresh, double iou_thresh, int topk
) {
    if (rgb.empty()) return {};
    const auto lb = letterbox_to_nchw_f32(rgb, imgsz_, input_buf_);
    const std::array<int64_t, 4> in_shape = {1, 3, imgsz_, imgsz_};
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        impl_->mem_info, input_buf_.data(), input_buf_.size(), in_shape.data(), in_shape.size()
    );

    const char* in_names[] = {impl_->input_name.c_str()};
    const char* out_names[] = {impl_->output_name.c_str()};
    auto outputs = impl_->session->Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, 1);
    ++calls_;

    const auto& out = outputs[0];
    const auto shape = out.GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 3 || shape[1] < 5) return {};
    const int64_t ch = shape[1];
    const int64_t n = shape[2];
    const int n_cls = static_cast<int>(ch - 4);
    const float* data = out.GetTensorData<float>();

    const double inv_scale = 1.0 / std::max(1e-6f, lb.scale);
    std::vector<Detection> raw;
    raw.reserve(64);

    for (int64_t i = 0; i < n; ++i) {
        double best_score = 0.0;
        int best_cls = 0;
        for (int c = 0; c < n_cls; ++c) {
            const double s = static_cast<double>(data[(4 + c) * n + i]);
            if (s > best_score) {
                best_score = s;
                best_cls = c;
            }
        }
        if (best_score < conf_thresh) continue;

        const double bx = (static_cast<double>(data[0 * n + i]) - lb.pad_x) * inv_scale;
        const double by = (static_cast<double>(data[1 * n + i]) - lb.pad_y) * inv_scale;
        const double bw = static_cast<double>(data[2 * n + i]) * inv_scale;
        const double bh = static_cast<double>(data[3 * n + i]) * inv_scale;
        if (bw < 1.5 || bh < 1.5) continue;

        Detection d;
        d.cx = std::clamp(bx, 0.0, static_cast<double>(rgb.width));
        d.cy = std::clamp(by, 0.0, static_cast<double>(rgb.height));
        d.w = bw;
        d.h = bh;
        d.confidence = best_score;
        d.class_id = best_cls;
        if (n_cls >= 2) {
            d.num_classes = std::min(4, n_cls);
            double sum = 0.0;
            for (int c = 0; c < d.num_classes; ++c) {
                d.class_probs[c] = std::max(0.0, static_cast<double>(data[(4 + c) * n + i]));
                sum += d.class_probs[c];
            }
            if (sum > 1e-6) {
                for (int c = 0; c < d.num_classes; ++c) d.class_probs[c] /= sum;
            }
        } else {
            d.num_classes = 2;
            d.class_probs = {best_score, 1.0 - best_score, 0.0, 0.0};
        }
        raw.push_back(d);
    }

    if (raw.empty()) return {};
    std::sort(raw.begin(), raw.end(),
              [](const Detection& a, const Detection& b) { return a.confidence > b.confidence; });

    // Class-aware NMS.
    std::vector<uint8_t> suppressed(raw.size(), 0);
    std::vector<Detection> keep;
    keep.reserve(std::min<size_t>(raw.size(), static_cast<size_t>(topk)));
    for (size_t i = 0; i < raw.size(); ++i) {
        if (suppressed[i]) continue;
        keep.push_back(raw[i]);
        if (static_cast<int>(keep.size()) >= topk) break;
        for (size_t j = i + 1; j < raw.size(); ++j) {
            if (suppressed[j] || raw[j].class_id != raw[i].class_id) continue;
            if (box_iou(raw[i].cx, raw[i].cy, raw[i].w, raw[i].h,
                        raw[j].cx, raw[j].cy, raw[j].w, raw[j].h) > iou_thresh) {
                suppressed[j] = 1;
            }
        }
    }
    return keep;
}

// ------------------------------------------------------------------ ViTTrack

struct ViTTrackBridge::Impl {
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
};

ViTTrackBridge::ViTTrackBridge(const std::string& model_path, int num_threads)
    : impl_(std::make_unique<Impl>()) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(std::max(1, num_threads));
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    impl_->session = std::make_unique<Ort::Session>(shared_ort_env(), model_path.c_str(), opts);

    constexpr double kPi = 3.14159265358979323846;
    float h1d[kMapSz];
    for (int i = 0; i < kMapSz; ++i) {
        h1d[i] = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * (i + 1) / (kMapSz + 1))));
    }
    for (int y = 0; y < kMapSz; ++y) {
        for (int x = 0; x < kMapSz; ++x) {
            hann2d_[y * kMapSz + x] = h1d[y] * h1d[x];
        }
    }
}

ViTTrackBridge::~ViTTrackBridge() = default;

ViTTrackBridge::Anchor ViTTrackBridge::make_anchor(
    const ImageU8& rgb, double cx, double cy, double w, double h
) {
    Anchor a;
    const int min_tpl = 32;
    const int crop_sz = std::max(min_tpl, static_cast<int>(std::ceil(std::sqrt(std::max(1.0, w * h)) * 2.0)));
    a.tpl_crop_sz = crop_sz;
    a.last_cx = cx;
    a.last_cy = cy;
    a.last_w = std::max(4.0, w);
    a.last_h = std::max(4.0, h);
    double x0, y0;
    crop_vit_blob(rgb, cx, cy, crop_sz, kTplSz, a.template_blob, x0, y0);
    a.valid = true;

    // Self-calibrate aspect tightness on anchor frame.
    Detection d0;
    if (track(rgb, a, d0, 0) && d0.w >= 2.0 && d0.h >= 2.0) {
        a.size_cal_w = std::clamp(w / d0.w, 0.5, 2.0);
        a.size_cal_h = std::clamp(h / d0.h, 0.5, 2.0);
    }
    a.last_cx = cx;
    a.last_cy = cy;
    a.last_w = std::max(4.0, w);
    a.last_h = std::max(4.0, h);
    return a;
}

bool ViTTrackBridge::track(const ImageU8& rgb, Anchor& anchor, Detection& out_det, int class_id) {
    if (!anchor.valid || rgb.empty()) return false;
    const int crop_sz = std::max(
        64,
        std::max(anchor.tpl_crop_sz * 2,
                 static_cast<int>(std::ceil(std::sqrt(std::max(1.0, anchor.last_w * anchor.last_h)) * 4.0)))
    );
    double x0 = 0.0, y0 = 0.0;
    crop_vit_blob(rgb, anchor.last_cx, anchor.last_cy, crop_sz, kSearchSz, search_buf_, x0, y0);

    const std::array<int64_t, 4> tpl_shape = {1, 3, kTplSz, kTplSz};
    const std::array<int64_t, 4> srch_shape = {1, 3, kSearchSz, kSearchSz};
    Ort::Value inputs[2] = {
        Ort::Value::CreateTensor<float>(
            impl_->mem_info, anchor.template_blob.data(), anchor.template_blob.size(), tpl_shape.data(), 4
        ),
        Ort::Value::CreateTensor<float>(
            impl_->mem_info, search_buf_.data(), search_buf_.size(), srch_shape.data(), 4
        ),
    };
    const char* in_names[2] = {"template", "search"};
    const char* out_names[3] = {"output1", "output2", "output3"};
    auto outputs = impl_->session->Run(Ort::RunOptions{nullptr}, in_names, inputs, 2, out_names, 3);

    const float* conf_map = outputs[0].GetTensorData<float>();
    const float* size_map = outputs[1].GetTensorData<float>();
    const float* off_map = outputs[2].GetTensorData<float>();

    int best_idx = 0;
    float best_win = -1e9f;
    for (int i = 0; i < kMapSz * kMapSz; ++i) {
        const float sc = conf_map[i] * hann2d_[i];
        if (sc > best_win) {
            best_win = sc;
            best_idx = i;
        }
    }
    const float raw_score = conf_map[best_idx];
    if (raw_score < 0.30f) return false;

    const int iy = best_idx / kMapSz;
    const int ix = best_idx % kMapSz;
    const float ox = off_map[best_idx];
    const float oy = off_map[kMapSz * kMapSz + best_idx];
    const float sw = std::max(0.0f, size_map[best_idx]);
    const float sh = std::max(0.0f, size_map[kMapSz * kMapSz + best_idx]);

    const double cx = x0 + ((ix + ox) / static_cast<double>(kMapSz)) * crop_sz;
    const double cy = y0 + ((iy + oy) / static_cast<double>(kMapSz)) * crop_sz;
    const double bw = std::max(4.0, sw * crop_sz * anchor.size_cal_w);
    const double bh = std::max(4.0, sh * crop_sz * anchor.size_cal_h);

    anchor.last_cx = cx;
    anchor.last_cy = cy;
    anchor.last_w = anchor.last_w + 0.25 * (bw - anchor.last_w);
    anchor.last_h = anchor.last_h + 0.25 * (bh - anchor.last_h);

    out_det.cx = cx;
    out_det.cy = cy;
    out_det.w = anchor.last_w;
    out_det.h = anchor.last_h;
    out_det.confidence = std::clamp(static_cast<double>(raw_score), 0.18, 0.85);
    out_det.class_id = class_id;
    out_det.num_classes = 2;
    out_det.class_probs = {out_det.confidence, 1.0 - out_det.confidence, 0.0, 0.0};
    return true;
}

}  // namespace dronetrack
