#ifndef SUB_TRACKMOT_H
#define SUB_TRACKMOT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_TRACKMOT_VERSION_STRING "0.1.0"

#define SUB_TRACKMOT_OK 0
#define SUB_TRACKMOT_ERR_NULL 1
#define SUB_TRACKMOT_ERR_ARG 2
#define SUB_TRACKMOT_ERR_PANIC 3

typedef struct SubDetection {
    float x1;
    float y1;
    float x2;
    float y2;
    float score;
    uint32_t class_id;
} SubDetection;

typedef struct SubTrack {
    uint64_t track_id;
    float x1;
    float y1;
    float x2;
    float y2;
    float vx_px_s;
    float vy_px_s;
    float score;
    uint32_t class_id;
    uint16_t age_frames;
    uint16_t hits;
    uint16_t time_since_update;
    uint8_t state;
    uint8_t reserved;
} SubTrack;

typedef struct SubTrackerHandle SubTrackerHandle;

const char *sub_trackmot_version(void);
const char *sub_trackmot_last_error(void);
SubTrackerHandle *sub_trackmot_new(uint8_t mode, uint8_t cost_metric);
int32_t sub_trackmot_update(
    SubTrackerHandle *h,
    const SubDetection *dets,
    size_t det_count,
    uint8_t low_res_frame,
    SubTrack *out_tracks,
    size_t max_tracks,
    size_t *out_count
);
void sub_trackmot_free(SubTrackerHandle *h);
int32_t sub_trackmot_solve_jv(
    const double *costs,
    size_t rows,
    size_t cols,
    double reject_cost,
    int32_t *out_row_match,
    int32_t *out_col_match,
    double *out_total_cost
);

#ifdef __cplusplus
}
#endif

#endif /* SUB_TRACKMOT_H */
