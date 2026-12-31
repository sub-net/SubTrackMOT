use sub_trackmot_core::{
    compute_cost_matrix_into, compute_cost_matrix_scalar, decode_stm1_frame, encode_stm1_frame,
    mahalanobis_3d_sq, mr2_rescore_union, Box2D, CostMetric, Detection, FixedTracker, JvWorkspace,
    RecordKind, StmHeader, TrackError, TrackSnapshot, TrackerConfig, TrackerMode,
    DET_RECORD_2D_BYTES, HEADER_BYTES, MAX_RECORDS_PER_FRAME, STM1_VERSION, TRACK_RECORD_2D_BYTES,
    TRAILER_BYTES,
};

fn brute_force_opt(costs: &[f64], rows: usize, cols: usize, reject_cost: f64) -> f64 {
    #[allow(clippy::too_many_arguments)]
    fn rec(
        r: usize,
        rows: usize,
        cols: usize,
        costs: &[f64],
        reject_cost: f64,
        used: &mut [bool],
        cur: f64,
        best: &mut f64,
    ) {
        if r == rows {
            if cur < *best {
                *best = cur;
            }
            return;
        }
        // Option 1: reject row r.
        rec(
            r + 1,
            rows,
            cols,
            costs,
            reject_cost,
            used,
            cur + reject_cost,
            best,
        );
        // Option 2: match row r to unused finite col c.
        for c in 0..cols {
            let val = costs[r * cols + c];
            if !used[c] && val.is_finite() {
                used[c] = true;
                rec(r + 1, rows, cols, costs, reject_cost, used, cur + val, best);
                used[c] = false;
            }
        }
    }
    let mut used = [false; 8];
    let mut best = f64::INFINITY;
    rec(
        0,
        rows,
        cols,
        costs,
        reject_cost,
        &mut used[..cols],
        0.0,
        &mut best,
    );
    best
}

#[test]
fn rectangular_jv_matches_brute_force_global_optimum() {
    let mut ws = JvWorkspace::<8, 8>::new();
    let mut rm = [-1i32; 8];
    let mut cm = [-1i32; 8];
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_f = || {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = ((rng >> 40) & 0x1F) as i32;
        if v == 31 {
            f64::INFINITY
        } else {
            (v - 8) as f64 * 0.25 // includes negatives and ties
        }
    };

    for m in 1..=6usize {
        for n in 1..=6usize {
            let mut costs = [0.0f64; 36];
            for trial in 0..20 {
                for slot in &mut costs[..m * n] {
                    *slot = next_f();
                }
                let reject = ((trial % 5) as f64 - 1.0) * 0.75;
                let got = ws
                    .solve(&costs[..m * n], m, n, reject, &mut rm[..m], &mut cm[..n])
                    .unwrap();
                let exp = brute_force_opt(&costs[..m * n], m, n, reject);
                assert!(
                    (got - exp).abs() < 1e-9,
                    "JV mismatch m={m} n={n} trial={trial} rej={reject}: got={got} exp={exp}"
                );
                // Verify bijection consistency.
                for r in 0..m {
                    if rm[r] >= 0 {
                        assert_eq!(cm[rm[r] as usize], r as i32);
                    }
                }
                for c in 0..n {
                    if cm[c] >= 0 {
                        assert_eq!(rm[cm[c] as usize], c as i32);
                    }
                }
                #[cfg(feature = "alloc")]
                {
                    let mut rm2 = [-1i32; 8];
                    let mut cm2 = [-1i32; 8];
                    let got2 = sub_trackmot_core::solve_rect_jv(
                        &costs[..m * n],
                        m,
                        n,
                        reject,
                        &mut rm2[..m],
                        &mut cm2[..n],
                    )
                    .unwrap();
                    assert!((got2 - exp).abs() < 1e-9);
                }
            }
        }
    }
}

#[test]
fn ocsort_virtual_trajectory_and_mr2_rescore() {
    let cfg = TrackerConfig {
        mode: TrackerMode::OcSort,
        min_init_hits: 1,
        max_lost_frames: 20,
        ..TrackerConfig::default()
    };
    let mut tracker = FixedTracker::<16, 16>::new(cfg);
    let mut out = [TrackSnapshot {
        track_id: 0,
        bbox: Box2D::default(),
        vx_px_s: 0.0,
        vy_px_s: 0.0,
        score: 0.0,
        class_id: 0,
        age_frames: 0,
        hits: 0,
        time_since_update: 0,
        state: sub_trackmot_core::TrackState::Removed,
    }; 16];

    // Establish moving object for 5 frames, occlude 10 frames, then re-acquire.
    let mut init_id = 0u64;
    for f in 0..5u32 {
        let x = 100.0 + f as f32 * 4.0;
        let dets = [Detection {
            bbox: Box2D {
                x1: x,
                y1: 50.0,
                x2: x + 40.0,
                y2: 110.0,
            },
            score: 0.9,
            class_id: 1,
        }];
        let n = tracker.update(&dets, false, &mut out);
        assert_eq!(n, 1);
        init_id = out[0].track_id;
    }
    for _ in 0..10 {
        let n = tracker.update(&[], false, &mut out);
        assert_eq!(n, 1);
        assert_eq!(out[0].track_id, init_id);
    }
    let rx = 100.0 + 15.0 * 4.0;
    let dets = [Detection {
        bbox: Box2D {
            x1: rx,
            y1: 50.0,
            x2: rx + 40.0,
            y2: 110.0,
        },
        score: 0.85,
        class_id: 1,
    }];
    let n = tracker.update(&dets, false, &mut out);
    assert_eq!(n, 1);
    assert_eq!(
        out[0].track_id, init_id,
        "OC-SORT should preserve ID across 10-frame occlusion"
    );

    // MR2 rescore union strictly boosts consistent detections.
    let fused = mr2_rescore_union(0.6, 0.5);
    assert!((fused - 0.8).abs() < 1e-6);
}

#[test]
fn bytetrack_recovers_low_score_and_cost_simd_parity() {
    let mut tracker = FixedTracker::<8, 8>::new(TrackerConfig {
        mode: TrackerMode::ByteTrack,
        high_thresh: 0.5,
        low_thresh: 0.1,
        min_init_hits: 1,
        ..TrackerConfig::default()
    });
    let mut out = [TrackSnapshot {
        track_id: 0,
        bbox: Box2D::default(),
        vx_px_s: 0.0,
        vy_px_s: 0.0,
        score: 0.0,
        class_id: 0,
        age_frames: 0,
        hits: 0,
        time_since_update: 0,
        state: sub_trackmot_core::TrackState::Removed,
    }; 8];

    let d1 = [Detection {
        bbox: Box2D {
            x1: 10.0,
            y1: 10.0,
            x2: 50.0,
            y2: 60.0,
        },
        score: 0.9,
        class_id: 0,
    }];
    assert_eq!(tracker.update(&d1, false, &mut out), 1);
    let id = out[0].track_id;

    // Low-score dip recovered in Stage 2.
    let d2 = [Detection {
        bbox: Box2D {
            x1: 12.0,
            y1: 10.0,
            x2: 52.0,
            y2: 60.0,
        },
        score: 0.25,
        class_id: 0,
    }];
    assert_eq!(tracker.update(&d2, false, &mut out), 1);
    assert_eq!(out[0].track_id, id);
    assert_eq!(out[0].time_since_update, 0);

    // SIMD vs scalar parity across IoU, GIoU, DIoU + 3D Mahalanobis.
    let t = [d1[0].bbox, d2[0].bbox];
    let d = [
        d1[0].bbox,
        Box2D {
            x1: 100.0,
            y1: 100.0,
            x2: 140.0,
            y2: 150.0,
        },
        d2[0].bbox,
        Box2D {
            x1: 20.0,
            y1: 20.0,
            x2: 60.0,
            y2: 70.0,
        },
        Box2D {
            x1: 11.0,
            y1: 11.0,
            x2: 51.0,
            y2: 61.0,
        },
    ];
    for metric in [CostMetric::IoU, CostMetric::GIoU, CostMetric::DIoU] {
        let mut a = [0.0f64; 10];
        let mut b = [0.0f64; 10];
        compute_cost_matrix_into(&t, &d, metric, &mut a);
        compute_cost_matrix_scalar(&t, &d, metric, &mut b);
        assert_eq!(a, b);
    }
    let m2 = mahalanobis_3d_sq(
        [1.0, 2.0, 0.0],
        [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 1.0]],
    )
    .unwrap();
    assert!((m2 - 1.25).abs() < 1e-12);
    assert_eq!(
        mahalanobis_3d_sq([1.0, 0.0, 0.0], [[0.0; 3]; 3]),
        Err(TrackError::InvalidArgument)
    );
}

#[test]
fn stm1_roundtrip_and_adversarial_rejections() {
    let hdr = StmHeader {
        version: STM1_VERSION,
        mode: TrackerMode::ByteTraX,
        cost_metric: CostMetric::GIoU,
        flags: 0,
        frame_index: 7,
        timestamp_us: 123_456,
        img_width_px: 1920,
        img_height_px: 1080,
        record_count: 1,
        record_kind: RecordKind::Detections,
        payload_len: DET_RECORD_2D_BYTES as u32,
    };
    let mut body = [0u8; DET_RECORD_2D_BYTES];
    body[0..4].copy_from_slice(&10.0f32.to_le_bytes());
    body[4..8].copy_from_slice(&20.0f32.to_le_bytes());
    body[8..12].copy_from_slice(&50.0f32.to_le_bytes());
    body[12..16].copy_from_slice(&80.0f32.to_le_bytes());
    body[16..20].copy_from_slice(&0.75f32.to_le_bytes());

    let mut frame = [0u8; HEADER_BYTES + DET_RECORD_2D_BYTES + TRAILER_BYTES];
    let n = encode_stm1_frame(&hdr, &body, &mut frame).unwrap();
    let (dh, db) = decode_stm1_frame(&frame[..n]).unwrap();
    assert_eq!(dh, hdr);
    assert_eq!(db, &body);

    // Inverted box rejected.
    let mut bad_body = body;
    bad_body[0..4].copy_from_slice(&90.0f32.to_le_bytes());
    let mut bad_frame = [0u8; HEADER_BYTES + DET_RECORD_2D_BYTES + TRAILER_BYTES];
    encode_stm1_frame(&hdr, &bad_body, &mut bad_frame).unwrap();
    assert_eq!(
        decode_stm1_frame(&bad_frame),
        Err(TrackError::InvalidGeometry)
    );

    // Trailer CRC mismatch.
    let mut bad_crc = frame;
    bad_crc[n - 1] ^= 0xFF;
    assert_eq!(
        decode_stm1_frame(&bad_crc),
        Err(TrackError::PayloadCrcMismatch)
    );

    // Record count bomb.
    let mut bomb = hdr;
    bomb.record_count = MAX_RECORDS_PER_FRAME + 1;
    bomb.payload_len = bomb.record_count * TRACK_RECORD_2D_BYTES as u32;
    assert_eq!(bomb.validate(), Err(TrackError::LimitExceeded));
}
