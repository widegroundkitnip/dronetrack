#include "dronetrack/c_api.h"
#include "dronetrack/image_ops.hpp"
#include "dronetrack/irst.hpp"
#include "dronetrack/motion.hpp"
#include "dronetrack/tbd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n"; \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {

dronetrack::ImageU8 make_scene(int w, int h, double tx, double ty, uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(40.0, 2.0);
    dronetrack::ImageU8 img;
    img.width = w;
    img.height = h;
    img.channels = 1;
    img.data.resize(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            double v = noise(rng);
            if (y >= h - 45) v += 85.0;  // bright cloud horizon edge
            const double d2 = (x - tx) * (x - tx) + (y - ty) * (y - ty);
            v += 45.0 * std::exp(-0.5 * d2 / (1.3 * 1.3));
            img.data[static_cast<size_t>(y) * w + x] =
                static_cast<uint8_t>(std::clamp(std::lround(v), 0l, 255l));
        }
    }
    return img;
}

void test_imm_and_gravity() {
    dronetrack::MotionConfig mc;
    mc.sigma_a_maneuver = 5000.0;
    mc.gravity_px_s2 = 300.0;
    mc.speed_gate_scale = 0.4;
    dronetrack::IMMFilter filt(mc);
    filt.reset(50.0, 50.0);
    const double dt = 1.0 / 30.0;
    filt.observe(80.0, 50.0, dt);
    auto [px, py] = filt.predict(dt);
    CHECK(px > 105.0);
    CHECK(py > 50.05);
    CHECK(filt.gate_allows(px + 11.0, py, 8.0));
}

void test_hungarian_exact() {
    std::vector<double> cost = {
        4.0, 1.0, 3.0,
        2.0, 0.0, 5.0,
        3.0, 2.0, 2.0
    };
    const auto pairs = dronetrack::linear_sum_assignment(cost, 3, 3);
    CHECK(pairs.size() == 3);
    double total = 0.0;
    for (const auto& [r, c] : pairs) total += cost[r * 3 + c];
    CHECK(std::abs(total - 5.0) < 1e-9);
}

void test_irst_and_ballistic_tbd() {
    dronetrack::IRSTConfig ic;
    ic.scales = {1, 2, 4};
    ic.snr_thresh = 4.0;
    ic.plume_blend = 0.0;
    ic.temporal_weight = 0.0;
    dronetrack::IRSTDetector det(ic);

    dronetrack::MotionConfig mc;
    mc.sigma_a_maneuver = 6000.0;
    mc.gravity_px_s2 = 180.0;
    mc.speed_gate_scale = 0.35;
    dronetrack::TBDConfig tc;
    tc.confirm_min_hits = 3;
    tc.confirm_frames = 4;
    tc.max_assoc_dist_factor = 5.0;
    dronetrack::ByteTrackTBD tbd(tc, mc);

    const double dt = 1.0 / 30.0;
    double x = 24.0, y = 120.0, vx = 360.0, vy = -180.0, g = 180.0;
    int confirmed = 0;
    for (int f = 0; f < 18; ++f) {
        const auto img = make_scene(280, 180, x, y, 100 + f);
        const auto dets = det.detect(img);
        CHECK(!dets.empty());
        const auto tracks = tbd.update(dets, dt, 0.0, 0.0, 280, 180);
        if (!tracks.empty()) {
            ++confirmed;
            CHECK(std::hypot(tracks[0].cx - x, tracks[0].cy - y) < 4.0);
        }
        x += vx * dt;
        y += vy * dt + 0.5 * g * dt * dt;
        vy += g * dt;
    }
    CHECK(confirmed >= 10);
}

void test_plume_leading_edge_and_temporal() {
    dronetrack::ImageU8 img;
    img.width = 160;
    img.height = 120;
    img.channels = 1;
    img.data.assign(160 * 120, 25);
    for (int y = 58; y < 63; ++y) {
        for (int x = 56; x < 76; ++x) img.data[y * 160 + x] = 240;
        for (int x = 76; x < 89; ++x) img.data[y * 160 + x] = 110;
    }
    auto [nx, ny] = dronetrack::plume_leading_edge(img, 68.0, 60.0, 32.0, 8.0, 400.0, 0.0, 0.45);
    CHECK(nx > 76.0);
    CHECK(std::abs(ny - 60.0) < 1.5);

    dronetrack::TemporalFrameBuffer tb(4, 1);
    const auto& t1 = tb.push(img, 0.0, 0.0);
    CHECK(t1.channels == 3 && t1.width == 160 && t1.height == 120);
}

void test_c_api() {
    auto* ih = dt_irst_create(4.0, 0.0, 0.0, 1);
    auto* th = dt_tbd_create(1, 0.0);
    const auto img = make_scene(200, 160, 100.0, 70.0, 7);
    DtDetection dets[16];
    const int n = dt_irst_detect(ih, img.data.data(), img.width, img.height, 0.0, 0.0, dets, 16);
    CHECK(n >= 1);
    CHECK(std::abs(dets[0].cx - 100.0) < 2.0);
    DtTrackResult trs[16];
    (void)dt_tbd_update(th, dets, n, 1.0 / 30.0, 0.0, 0.0, img.width, img.height, img.data.data(), trs, 16);
    dt_tbd_destroy(th);
    dt_irst_destroy(ih);
}

}  // namespace

int main() {
    test_imm_and_gravity();
    test_hungarian_exact();
    test_irst_and_ballistic_tbd();
    test_plume_leading_edge_and_temporal();
    test_c_api();
    std::cout << "All C++20 dronetrack_core tests passed.\n";
    return 0;
}
