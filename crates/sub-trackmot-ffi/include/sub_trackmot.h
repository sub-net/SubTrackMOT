#ifndef SUB_TRACKMOT_H
#define SUB_TRACKMOT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_TRACKMOT_VERSION_STRING "0.3.0"

#define SUB_TRACKMOT_OK 0
#define SUB_TRACKMOT_ERR_NULL 1
#define SUB_TRACKMOT_ERR_ARG 2
#define SUB_TRACKMOT_ERR_PANIC 3

#define SUB_TRACKMOT_MAX_DETS 128
#define SUB_TRACKMOT_MAX_TRACKS 128
#define SUB_TRACKMOT_MAX_JV_DIM 4096

/* SubDetection is 24 bytes. SubTrack is 48 bytes. Both use C ABI alignment. */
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

/* last_error stays valid until the next FFI call on the same thread. Do not free it. */
const char *sub_trackmot_last_error(void);

/* cost_metric 3 (Mahalanobis3d) is rejected: this handle tracks 2D boxes only. */
SubTrackerHandle *sub_trackmot_new(uint8_t mode, uint8_t cost_metric);

/*
 * Pointers must be aligned for their element types.
 * Byte lengths must be <= SIZE_MAX/2 (isize::MAX on the Rust side).
 * dets covers min(det_count, 128) records. Extra detections are ignored.
 * out_tracks covers min(max_tracks, 128) records.
 * dets and out_tracks must not overlap.
 */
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

/*
 * costs covers rows * cols doubles. rows and cols must be <= 4096.
 * out_row_match covers rows int32 values. out_col_match covers cols int32 values.
 * costs, out_row_match, out_col_match, and out_total_cost must not overlap.
 * Match outputs may be uninitialized. All pointers must be aligned.
 */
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
