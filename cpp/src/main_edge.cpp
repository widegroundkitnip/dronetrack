#include "dronetrack/image_ops.hpp"
#include "dronetrack/irst.hpp"
#include "dronetrack/onnx_detector.hpp"
#include "dronetrack/tbd.hpp"
#include "edge_io.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct Args {
    std::string video;
    std::string mode = "yolo";  // "yolo" or "irst"
    std::string model_path;
    std::string vit_path;
    std::string json_out;
    int width = 0;
    int height = 0;
    int downscale = 0;
    int imgsz = 640;
    int detect_every = 5;
    int threads = 4;
    int max_frames = 180;
    double fps = 30.0;
    double start_sec = 0.0;
    double plume_lead = 0.0;
    bool temporal = false;
    bool high_speed = false;
};

bool probe_video(const std::string& path, int& w, int& h, double& fps) {
    edge_io::ChildOutput probe({"ffprobe", "-v", "error", "-select_streams", "v:0",
                                "-show_entries", "stream=width,height,r_frame_rate",
                                "-of", "csv=p=0", "-i", path});
    char buf[256] = {};
    const size_t count = probe.read(buf, sizeof(buf) - 1);
    if (!count || count == sizeof(buf) - 1) return false;
    int num = 30, den = 1;
    if (std::sscanf(buf, "%d,%d,%d/%d", &w, &h, &num, &den) >= 2) {
        if (den > 0 && num > 0) fps = static_cast<double>(num) / static_cast<double>(den);
        return w > 0 && h > 0;
    }
    return false;
}

double percentile(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(std::floor(q * (vals.size() - 1))));
    return vals[idx];
}

void print_usage() {
    std::cerr
        << "Usage: dronetrack_edge <video> [options]\n"
        << "  --mode yolo|irst        Detector backend (default: yolo)\n"
        << "  --model <path.onnx>     YOLO-P2 FP32/INT8 ONNX path\n"
        << "  --vit-model <path.onnx> Optional ViTTrack ONNX visual bridge\n"
        << "  --temporal              Feed 3-ch CMC temporal triplet to YOLO\n"
        << "  --downscale <W>         Downscale input width (e.g. 640 or 960)\n"
        << "  --detect-every <N>      Detector cadence in frames (default: 5)\n"
        << "  --high-speed            Use high-G ballistic profile\n"
        << "  --plume-lead <ratio>    Velocity-aligned nose-lead ratio (e.g. 0.35)\n"
        << "  --start-sec <S>         Optional start timestamp in seconds\n"
        << "  --max-frames <N>        Max frames to process (default: 180)\n"
        << "  --threads <N>           ONNXRuntime CPU threads (default: 4)\n"
        << "  --json-out <file.json>  Optional per-frame tracks + latency report\n";
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    if (std::string_view(argv[1]).find("://") != std::string_view::npos) {
        throw std::runtime_error("Expected a local recording, not a URL");
    }
    Args a;
    a.video = std::filesystem::absolute(argv[1]).string();
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << k << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        if (k == "--mode") a.mode = next();
        else if (k == "--model") a.model_path = next();
        else if (k == "--vit-model") a.vit_path = next();
        else if (k == "--json-out") {
            a.json_out = next();
            if (a.json_out.empty()) throw std::runtime_error("Missing report path");
        }
        else if (k == "--downscale") a.downscale = std::stoi(next());
        else if (k == "--imgsz") a.imgsz = std::stoi(next());
        else if (k == "--detect-every") a.detect_every = std::max(1, std::stoi(next()));
        else if (k == "--threads") a.threads = std::max(1, std::stoi(next()));
        else if (k == "--max-frames") a.max_frames = std::max(1, std::stoi(next()));
        else if (k == "--start-sec") a.start_sec = std::stod(next());
        else if (k == "--plume-lead") a.plume_lead = std::stod(next());
        else if (k == "--temporal") a.temporal = true;
        else if (k == "--high-speed") a.high_speed = true;
    }

    if (a.mode != "yolo" && a.mode != "irst") throw std::runtime_error("Invalid detector mode");
    const std::vector<std::filesystem::path> inputs{a.video, a.model_path, a.vit_path};
    if (!a.json_out.empty()) edge_io::check_report(a.json_out, inputs);
    int w0 = 0, h0 = 0;
    double fps = 30.0;
    if (!probe_video(a.video, w0, h0, fps)) {
        throw std::runtime_error("Could not probe video: " + a.video);
    }
    int w = w0, h = h0;
    if (a.downscale > 0 && w0 > a.downscale) {
        w = a.downscale & ~1;
        h = static_cast<int>(std::lround(h0 * (static_cast<double>(w) / w0))) & ~1;
    }
    if (w <= 0 || h <= 0) throw std::runtime_error("Invalid video dimensions");
    const double sx = static_cast<double>(w0) / static_cast<double>(w);
    const double sy = static_cast<double>(h0) / static_cast<double>(h);
    const double dt = 1.0 / std::max(1.0, fps);

    std::unique_ptr<dronetrack::ONNXDetector> yolo;
    std::unique_ptr<dronetrack::ViTTrackBridge> vit;
    std::unique_ptr<dronetrack::IRSTDetector> irst;

    if (a.mode == "yolo") {
        if (a.model_path.empty()) {
            std::cerr << "--model is required in yolo mode\n";
            return 1;
        }
        yolo = std::make_unique<dronetrack::ONNXDetector>(a.model_path, a.imgsz, a.threads);
        if (!a.vit_path.empty()) {
            vit = std::make_unique<dronetrack::ViTTrackBridge>(a.vit_path, std::min(2, a.threads));
        }
    } else {
        dronetrack::IRSTConfig ic;
        ic.scales = a.high_speed ? std::vector<int>{1, 2, 4, 6} : std::vector<int>{1, 2, 4};
        ic.snr_thresh = 4.5;
        ic.plume_blend = a.high_speed ? 0.20 : 0.10;
        ic.temporal_weight = 0.25;
        irst = std::make_unique<dronetrack::IRSTDetector>(ic);
    }

    dronetrack::MotionConfig mc;
    dronetrack::TBDConfig tc;
    if (a.high_speed) {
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
    tc.plume_lead_ratio = a.plume_lead;

    dronetrack::TemporalFrameBuffer tbuf(4, 1);
    dronetrack::ByteTrackTBD tbd(tc, mc);
    std::map<int, dronetrack::ViTTrackBridge::Anchor> bridges;

    std::vector<std::string> command = {"ffmpeg", "-nostdin", "-v", "error", "-xerror"};
    if (a.start_sec > 0.0) command.insert(command.end(), {"-ss", std::to_string(a.start_sec)});
    // FFmpeg owns the limit. Reaching it must produce a normal decoder exit.
    command.insert(command.end(), {"-i", a.video, "-map", "0:v:0", "-vf",
                                   "scale=" + std::to_string(w) + ":" + std::to_string(h),
                                   "-frames:v", std::to_string(a.max_frames), "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "pipe:1"});
    edge_io::ChildOutput decoder(std::move(command));

    dronetrack::ImageU8 frame_rgb;
    frame_rgb.width = w;
    frame_rgb.height = h;
    frame_rgb.channels = 3;
    frame_rgb.data.resize(static_cast<size_t>(w) * h * 3);

    dronetrack::ImageU8 prev_gray;
    std::vector<double> times_ms;
    times_ms.reserve(static_cast<size_t>(a.max_frames));
    int confirmed_frames = 0;
    std::map<int, int> seen_ids;

    std::ostringstream json_frames;
    json_frames.exceptions(std::ios::failbit | std::ios::badbit);
    json_frames << "[";

    for (int idx = 0; ; ++idx) {
        const size_t got = decoder.read(frame_rgb.data.data(), frame_rgb.data.size());
        if (!got) break;
        if (got != frame_rgb.data.size()) throw std::runtime_error("Incomplete video frame");
        if (idx >= a.max_frames) throw std::runtime_error("FFmpeg exceeded the requested frame limit");

        const auto t0 = std::chrono::steady_clock::now();

        const auto gray = dronetrack::to_grayscale(frame_rgb.data.data(), w, h, 3, false);
        double cam_dx = 0.0, cam_dy = 0.0;
        if (!prev_gray.empty()) {
            std::tie(cam_dx, cam_dy) = dronetrack::estimate_shift_coarse(prev_gray, gray, 96);
        }
        prev_gray = gray;

        const dronetrack::ImageU8* det_img = &frame_rgb;
        if (a.mode == "yolo" && a.temporal) {
            det_img = &tbuf.push(gray, cam_dx, cam_dy, false);
        }

        std::vector<dronetrack::Detection> dets;
        bool ran_det = false;
        if (a.mode == "irst") {
            dets = irst->detect(gray, cam_dx, cam_dy, 30);
            ran_det = true;
        } else {
            const bool keyframe = (idx % a.detect_every == 0) || (tbd.active_count() == 0 && idx < 10);
            if (keyframe) {
                dets = yolo->detect(*det_img, tc.low_conf, 0.50, 100);
                ran_det = true;
            } else if (vit) {
                for (auto& [tid, anc] : bridges) {
                    anc.last_cx += cam_dx;
                    anc.last_cy += cam_dy;
                    dronetrack::Detection bd;
                    if (vit->track(frame_rgb, anc, bd, 0)) {
                        dets.push_back(bd);
                    }
                }
            }
        }

        const auto tracks = tbd.update(dets, dt, cam_dx, cam_dy, w, h, false, &gray, ran_det);
        if (ran_det && vit) {
            for (const auto& tr : tracks) {
                if (tr.coasting) continue;
                auto it = bridges.find(tr.track_id);
                const bool need = (it == bridges.end()) ||
                                  (std::hypot(it->second.last_cx - tr.cx, it->second.last_cy - tr.cy) >
                                   0.45 * std::max({tr.w, tr.h, 16.0}));
                if (need) {
                    bridges[tr.track_id] = vit->make_anchor(frame_rgb, tr.cx, tr.cy, tr.w, tr.h);
                } else {
                    it->second.last_cx = tr.cx;
                    it->second.last_cy = tr.cy;
                    it->second.last_w = tr.w;
                    it->second.last_h = tr.h;
                }
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        times_ms.push_back(ms);

        if (!tracks.empty()) {
            ++confirmed_frames;
            for (const auto& tr : tracks) seen_ids[tr.track_id]++;
        }

        if (!a.json_out.empty()) {
            if (idx > 0) json_frames << ",";
            json_frames << "{\"frame\":" << idx << ",\"ms\":" << std::fixed << std::setprecision(2) << ms << ",\"tracks\":[";
            for (size_t k = 0; k < tracks.size(); ++k) {
                if (k > 0) json_frames << ",";
                const auto& tr = tracks[k];
                json_frames << "{\"id\":" << tr.track_id
                            << ",\"cx\":" << (tr.cx * sx)
                            << ",\"cy\":" << (tr.cy * sy)
                            << ",\"w\":" << (tr.w * sx)
                            << ",\"h\":" << (tr.h * sy)
                            << ",\"conf\":" << tr.confidence << "}";
            }
            json_frames << "]}";
        }
    }
    if (times_ms.empty()) throw std::runtime_error("No video frames decoded");
    json_frames << "]";

    std::vector<double> warm(times_ms.begin() + std::min<size_t>(5, times_ms.size()), times_ms.end());
    if (warm.empty()) warm = times_ms;
    double mean_ms = 0.0;
    for (double v : warm) mean_ms += v;
    mean_ms /= warm.size();
    const double p50 = percentile(warm, 0.50);
    const double p95 = percentile(warm, 0.95);
    const double p99 = percentile(warm, 0.99);
    const double fps_mean = mean_ms > 0.0 ? 1000.0 / mean_ms : 0.0;

    if (!a.json_out.empty()) {
        std::ostringstream report;
        report.exceptions(std::ios::failbit | std::ios::badbit);
        report << "{\"mode\":\"" << a.mode << "\",\"width\":" << w << ",\"height\":" << h
               << ",\"frames\":" << times_ms.size()
               << ",\"mean_ms\":" << mean_ms << ",\"fps\":" << fps_mean
               << ",\"p50_ms\":" << p50 << ",\"p95_ms\":" << p95 << ",\"p99_ms\":" << p99
               << ",\"confirmed_frames\":" << confirmed_frames
               << ",\"unique_tracks\":" << seen_ids.size()
               << ",\"per_frame\":" << json_frames.view() << "}\n";
        edge_io::write_report(a.json_out, inputs, report.view());
    }

    std::cout << std::fixed << std::setprecision(2)
              << "dronetrack_edge (" << a.mode << " " << w << "x" << h
              << " det_every=" << a.detect_every << " threads=" << a.threads << "): "
              << times_ms.size() << " frames | mean=" << mean_ms << "ms (" << fps_mean << " FPS)"
              << " p50=" << p50 << "ms p95=" << p95 << "ms p99=" << p99 << "ms"
              << " | confirmed=" << confirmed_frames << "/" << times_ms.size()
              << " tracks=" << seen_ids.size() << "\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "dronetrack_edge: " << error.what() << "\n";
    return 1;
}
