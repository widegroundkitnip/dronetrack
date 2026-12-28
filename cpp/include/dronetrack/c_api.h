#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct DtDetection {
    double cx;
    double cy;
    double w;
    double h;
    double confidence;
    int32_t class_id;
} DtDetection;

typedef struct DtTrackResult {
    int32_t track_id;
    double cx;
    double cy;
    double w;
    double h;
    double vx;
    double vy;
    double confidence;
    double llr;
    int32_t class_id;
    int32_t coasting;
} DtTrackResult;

typedef struct DtIRSTHandle DtIRSTHandle;
typedef struct DtTBDHandle DtTBDHandle;

DtIRSTHandle* dt_irst_create(double snr_thresh, double plume_blend, double temporal_weight, int32_t polarity);
void dt_irst_destroy(DtIRSTHandle* h);
int32_t dt_irst_detect(
    DtIRSTHandle* h,
    const uint8_t* gray,
    int32_t width,
    int32_t height,
    double cam_dx,
    double cam_dy,
    DtDetection* out_dets,
    int32_t max_dets
);

DtTBDHandle* dt_tbd_create(int32_t high_speed_preset, double plume_lead_ratio);
void dt_tbd_destroy(DtTBDHandle* h);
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
);

#ifdef __cplusplus
}
#endif
