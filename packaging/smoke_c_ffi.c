/*
 * C99 smoke test for libsub_trackmot.
 *
 * cc -std=c99 -Wall -Wextra -Werror -pedantic packaging/smoke_c_ffi.c \
 *    -Icrates/sub-trackmot-ffi/include \
 *    -L<libdir> -Wl,-rpath,<libdir> -lsub_trackmot -lm \
 *    -o smoke_c_ffi
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "sub_trackmot.h"

int main(void) {
    const char *ver = sub_trackmot_version();
    SubTrackerHandle *h = NULL;
    SubDetection dets[1];
    SubTrack tracks[8];
    size_t count = 0;
    double costs[6] = {0.2, 0.9, 0.8, 0.1, 0.9, 0.9};
    int32_t rm[2] = {-1, -1};
    int32_t cm[3] = {-1, -1, -1};
    double total = 0.0;
    int32_t rc;

    if (!ver || strcmp(ver, SUB_TRACKMOT_VERSION_STRING) != 0) {
        fprintf(stderr, "smoke: version mismatch\n");
        return 1;
    }

    h = sub_trackmot_new(0, 0);
    if (!h) {
        fprintf(stderr, "smoke: sub_trackmot_new failed: %s\n", sub_trackmot_last_error());
        return 1;
    }

    dets[0].x1 = 10.0f;
    dets[0].y1 = 20.0f;
    dets[0].x2 = 50.0f;
    dets[0].y2 = 80.0f;
    dets[0].score = 0.9f;
    dets[0].class_id = 1U;

    rc = sub_trackmot_update(h, dets, 1, 0, tracks, 8, &count);
    sub_trackmot_free(h);
    sub_trackmot_free(NULL);
    if (rc != SUB_TRACKMOT_OK || count != 1U || tracks[0].track_id == 0U) {
        fprintf(stderr, "smoke: update failed (%d, count=%zu)\n", rc, count);
        return 1;
    }

    rc = sub_trackmot_solve_jv(costs, 2, 3, 0.5, rm, cm, &total);
    if (rc != SUB_TRACKMOT_OK || rm[0] != -1 || rm[1] != 0 || cm[0] != 1 || fabs(total - 0.6) > 1e-9) {
        fprintf(stderr, "smoke: solve_jv failed (%d, total=%.3f, rm=[%d,%d])\n", rc, total, rm[0], rm[1]);
        return 1;
    }

    printf("smoke_c_ffi: PASS (version %s)\n", ver);
    return 0;
}
