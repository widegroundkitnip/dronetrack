#pragma once

#include "dronetrack/image_ops.hpp"
#include "dronetrack/types.hpp"

#include <memory>
#include <string>
#include <vector>

namespace dronetrack {

/// Zero-Python ONNXRuntime C++ YOLO-P2 FP32/INT8 multi-class detector.
class ONNXDetector {
public:
    ONNXDetector(const std::string& model_path, int imgsz = 640, int num_threads = 4);
    ~ONNXDetector();

    ONNXDetector(const ONNXDetector&) = delete;
    ONNXDetector& operator=(const ONNXDetector&) = delete;

    std::vector<Detection> detect(
        const ImageU8& rgb,
        double conf_thresh = 0.15,
        double iou_thresh = 0.50,
        int topk = 100
    );

    int calls() const { return calls_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    int imgsz_ = 640;
    int calls_ = 0;
    std::vector<float> input_buf_;
};

/// Zero-Python ONNXRuntime C++ ViTTrack visual bridge (~0.7 MB ONNX).
class ViTTrackBridge {
public:
    ViTTrackBridge(const std::string& model_path, int num_threads = 2);
    ~ViTTrackBridge();

    ViTTrackBridge(const ViTTrackBridge&) = delete;
    ViTTrackBridge& operator=(const ViTTrackBridge&) = delete;

    struct Anchor {
        std::vector<float> template_blob;
        int tpl_crop_sz = 64;
        double last_cx = 0.0, last_cy = 0.0, last_w = 16.0, last_h = 16.0;
        double size_cal_w = 1.0, size_cal_h = 1.0;
        bool valid = false;
    };

    Anchor make_anchor(const ImageU8& rgb, double cx, double cy, double w, double h);
    bool track(const ImageU8& rgb, Anchor& anchor, Detection& out_det, int class_id = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::vector<float> search_buf_;
    float hann2d_[16 * 16]{};
};

}  // namespace dronetrack
