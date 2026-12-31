use sub_trackmot_core::{
    compute_cost_matrix_into, compute_cost_matrix_mahalanobis_3d, compute_cost_matrix_scalar,
    decode_stm1_frame, detection_is_valid, diou, encode_stm1_frame, giou, iou, Box2D, Box3D,
    CostMetric, Detection, FixedTracker, JvWorkspace, KalmanBox, RecordKind, StmHeader, TrackError,
    TrackSnapshot, TrackState, TrackerConfig, TrackerMode, DET_RECORD_2D_BYTES, HEADER_BYTES,
    MAX_JV_ABS_COST, STM1_VERSION, TRACK_RECORD_2D_BYTES, TRAILER_BYTES,
};

fn empty_snap() -> TrackSnapshot {
    TrackSnapshot {
        track_id: 0,
        bbox: Box2D::default(),
        vx_px_s: 0.0,
        vy_px_s: 0.0,
        score: 0.0,
        class_id: 0,
        age_frames: 0,
        hits: 0,
        time_since_update: 0,
        state: TrackState::Removed,
    }
}

fn det_at(x: f32, score: f32) -> Detection {
    Detection {
        bbox: Box2D {
            x1: x,
            y1: 10.0,
            x2: x + 20.0,
            y2: 40.0,
        },
        score,
        class_id: 0,
    }
}

fn greedy_cost(costs: &[f64], rows: usize, cols: usize, reject: f64) -> f64 {
    let mut used = [false; 64];
    let mut total = 0.0;
    for r in 0..rows {
        let mut best = reject;
        let mut best_c = None;
        for c in 0..cols {
            if used[c] {
                continue;
            }
            let v = costs[r * cols + c];
            if v < best {
                best = v;
                best_c = Some(c);
            }
        }
        if let Some(c) = best_c {
            used[c] = true;
            total += best;
        } else {
            total += reject;
        }
    }
    total
}

#[test]
fn jv_workspace_covers_33_and_50_without_greedy_fallback() {
    let mut ws = JvWorkspace::<64, 64>::new();
    for n in [33usize, 50, 64] {
        let mut costs = [0.0f64; 64 * 64];
        for r in 0..n {
            for c in 0..n {
                // Off-diagonal cheaper pattern that greedy mishandles when order is adversarial.
                costs[r * n + c] = if r == c {
                    0.40
                } else {
                    0.10 + ((r + c) % 7) as f64 * 0.01
                };
            }
        }
        let mut rm = [-1i32; 64];
        let mut cm = [-1i32; 64];
        let jv = ws
            .solve(&costs[..n * n], n, n, 0.85, &mut rm[..n], &mut cm[..n])
            .unwrap();
        let greedy = greedy_cost(&costs[..n * n], n, n, 0.85);
        assert!(
            jv <= greedy + 1e-12,
            "JV cost {jv} worse than greedy {greedy} at n={n}"
        );
        if n == 33 {
            assert!(
                (jv - greedy).abs() > 1e-9,
                "33x33 fixture must distinguish JV from greedy"
            );
        }
    }
}

#[test]
fn tracker_50_objects_keeps_ids_with_real_jv() {
    let mut tracker = FixedTracker::<64, 64>::new(TrackerConfig {
        min_init_hits: 1,
        ..TrackerConfig::default()
    });
    let mut dets = [det_at(0.0, 0.9); 50];
    for (i, d) in dets.iter_mut().enumerate() {
        *d = det_at((i as f32) * 30.0, 0.9);
    }
    let mut out = [empty_snap(); 64];
    assert_eq!(tracker.update(&dets, false, &mut out), 50);
    let mut ids = [0u64; 50];
    for i in 0..50 {
        ids[i] = out[i].track_id;
    }
    for d in &mut dets {
        d.bbox.x1 += 1.0;
        d.bbox.x2 += 1.0;
    }
    assert_eq!(tracker.update(&dets, false, &mut out), 50);
    let mut matched = 0usize;
    for id in ids {
        if out.iter().any(|s| s.track_id == id) {
            matched += 1;
        }
    }
    assert_eq!(matched, 50);
}

#[test]
fn mahalanobis_3d_is_not_silent_iou() {
    let a = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    };
    let b = Box2D {
        x1: 1.0,
        y1: 1.0,
        x2: 11.0,
        y2: 11.0,
    };
    let mut out = [0.0f64; 1];
    assert_eq!(
        compute_cost_matrix_scalar(&[a], &[b], CostMetric::Mahalanobis3d, &mut out),
        Err(TrackError::InvalidArgument)
    );
    assert_eq!(
        compute_cost_matrix_into(&[a], &[b], CostMetric::Mahalanobis3d, &mut out),
        Err(TrackError::InvalidArgument)
    );

    let t3 = [Box3D {
        cx_m: 0.0,
        cy_m: 0.0,
        cz_m: 0.0,
        sx_m: 1.0,
        sy_m: 1.0,
        sz_m: 1.0,
        yaw_rad: 0.0,
    }];
    let d3 = [Box3D {
        cx_m: 1.0,
        cy_m: 0.0,
        cz_m: 0.0,
        sx_m: 1.0,
        sy_m: 1.0,
        sz_m: 1.0,
        yaw_rad: 0.0,
    }];
    compute_cost_matrix_mahalanobis_3d(&t3, &d3, &mut out).unwrap();
    let iou_cost = (1.0 - sub_trackmot_core::iou(a, b)) as f64;
    assert!(
        (out[0] - iou_cost).abs() > 1e-6,
        "3D Mahalanobis cost must not equal 2D IoU cost"
    );

    let cfg = TrackerConfig {
        cost_metric: CostMetric::Mahalanobis3d,
        min_init_hits: 1,
        ..TrackerConfig::default()
    };
    assert_eq!(cfg.validate(), Err(TrackError::InvalidArgument));
    assert!(FixedTracker::<8, 8>::try_new(cfg).is_err());

    let mut tracker = FixedTracker::<8, 8>::new(cfg);
    let mut snaps = [empty_snap(); 8];
    let d = [det_at(10.0, 0.9)];
    assert_eq!(tracker.update(&d, false, &mut snaps), 0);
    assert_eq!(tracker.update(&d, false, &mut snaps), 0);
    assert_eq!(
        tracker.active_tracks(&mut snaps),
        0,
        "Mahalanobis3d must not spawn duplicate 2D tracks"
    );
}

#[test]
fn nan_inf_and_inverted_boxes_do_not_spawn() {
    let mut tracker = FixedTracker::<8, 8>::new(TrackerConfig {
        min_init_hits: 1,
        init_score_thresh: 0.1,
        ..TrackerConfig::default()
    });
    let mut out = [empty_snap(); 8];
    let nan_score = [Detection {
        bbox: Box2D {
            x1: 0.0,
            y1: 0.0,
            x2: 10.0,
            y2: 10.0,
        },
        score: f32::NAN,
        class_id: 0,
    }];
    assert_eq!(tracker.update(&nan_score, false, &mut out), 0);
    let inf_score = [Detection {
        bbox: Box2D {
            x1: 0.0,
            y1: 0.0,
            x2: 10.0,
            y2: 10.0,
        },
        score: f32::INFINITY,
        class_id: 0,
    }];
    assert_eq!(tracker.update(&inf_score, false, &mut out), 0);
    let nan_box = [Detection {
        bbox: Box2D {
            x1: f32::NAN,
            y1: 0.0,
            x2: 10.0,
            y2: 10.0,
        },
        score: 0.9,
        class_id: 0,
    }];
    assert_eq!(tracker.update(&nan_box, false, &mut out), 0);
    let inverted = [Detection {
        bbox: Box2D {
            x1: 10.0,
            y1: 10.0,
            x2: 1.0,
            y2: 1.0,
        },
        score: 0.9,
        class_id: 0,
    }];
    assert_eq!(tracker.update(&inverted, false, &mut out), 0);
}

#[test]
fn extreme_finite_boxes_do_not_spawn_nonfinite_snapshots() {
    let huge = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 1.0e20,
        y2: 1.0e20,
    };
    assert!(!huge.is_valid());
    assert!(!huge.area().is_finite());

    let mut tracker = FixedTracker::<8, 8>::new(TrackerConfig {
        min_init_hits: 1,
        init_score_thresh: 0.1,
        ..TrackerConfig::default()
    });
    let mut out = [empty_snap(); 8];
    let det = [Detection {
        bbox: huge,
        score: 0.9,
        class_id: 0,
    }];
    assert_eq!(tracker.update(&det, false, &mut out), 0);
    assert_eq!(tracker.active_tracks(&mut out), 0);
}

#[test]
fn extreme_aspect_ratio_boxes_are_rejected() {
    let wide = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 1.0e20,
        y2: 1.0,
    };
    let tall = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 1.0,
        y2: 1.0e20,
    };
    assert!(wide.area().is_finite());
    assert!(tall.area().is_finite());
    assert!(!wide.is_valid());
    assert!(!tall.is_valid());

    let mut kf = KalmanBox::init(Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    });
    kf.x[2] = 1.0e20;
    kf.x[3] = 1.0e20;
    let recon = kf.bbox();
    assert!(
        recon.x1.is_finite()
            && recon.y1.is_finite()
            && recon.x2.is_finite()
            && recon.y2.is_finite(),
        "Kalman bbox must keep corners finite for extreme s,r"
    );

    let mut tracker = FixedTracker::<8, 8>::new(TrackerConfig {
        min_init_hits: 1,
        init_score_thresh: 0.1,
        ..TrackerConfig::default()
    });
    let mut out = [empty_snap(); 8];
    let dets = [
        Detection {
            bbox: wide,
            score: 0.9,
            class_id: 0,
        },
        Detection {
            bbox: tall,
            score: 0.9,
            class_id: 0,
        },
    ];
    assert_eq!(tracker.update(&dets, false, &mut out), 0);
    assert_eq!(tracker.active_tracks(&mut out), 0);
}

#[test]
fn zero_extent_extreme_aspect_boxes_are_rejected() {
    let wide = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 1.0e35,
        y2: 0.0,
    };
    let tall = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 0.0,
        y2: 1.0e35,
    };
    assert!(!wide.is_valid());
    assert!(!tall.is_valid());

    let mut tracker = FixedTracker::<8, 8>::new(TrackerConfig {
        min_init_hits: 1,
        init_score_thresh: 0.1,
        ..TrackerConfig::default()
    });
    let mut out = [empty_snap(); 8];
    let dets = [
        Detection {
            bbox: wide,
            score: 0.9,
            class_id: 0,
        },
        Detection {
            bbox: tall,
            score: 0.9,
            class_id: 0,
        },
    ];
    assert_eq!(tracker.update(&dets, false, &mut out), 0);
    assert_eq!(tracker.active_tracks(&mut out), 0);
}

#[test]
fn overflow_center_boxes_fail_is_valid_and_do_not_spawn() {
    let line = Box2D {
        x1: 2.0e38,
        y1: 0.0,
        x2: 2.0e38,
        y2: 10.0,
    };
    let point = Box2D {
        x1: 2.0e38,
        y1: 2.0e38,
        x2: 2.0e38,
        y2: 2.0e38,
    };
    assert!(!line.is_valid());
    assert!(!point.is_valid());
    assert!(!(line.x1 + line.x2).is_finite());
    assert!(!(point.x1 + point.x2).is_finite());
    assert!(!(point.y1 + point.y2).is_finite());

    let mut tracker = FixedTracker::<8, 8>::new(TrackerConfig {
        min_init_hits: 1,
        init_score_thresh: 0.1,
        ..TrackerConfig::default()
    });
    let mut out = [empty_snap(); 8];
    let dets = [
        Detection {
            bbox: line,
            score: 0.9,
            class_id: 0,
        },
        Detection {
            bbox: point,
            score: 0.9,
            class_id: 0,
        },
    ];
    assert_eq!(tracker.update(&dets, false, &mut out), 0);
    assert_eq!(tracker.active_tracks(&mut out), 0);
}

#[test]
fn disjoint_collinear_degenerate_giou_cost_is_one_and_does_not_associate() {
    let a = Box2D {
        x1: 10.0,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    };
    let b = Box2D {
        x1: 10.0,
        y1: 100.0,
        x2: 10.0,
        y2: 100.0,
    };
    let huge_line = Box2D {
        x1: 2.5e19,
        y1: 0.0,
        x2: 2.5e19,
        y2: 1.5e19,
    };
    assert!(!a.is_valid());
    assert!(!b.is_valid());
    assert!(!huge_line.is_valid());
    assert!(!detection_is_valid(&Detection {
        bbox: a,
        score: 0.9,
        class_id: 0,
    }));
    assert!(!detection_is_valid(&Detection {
        bbox: b,
        score: 0.9,
        class_id: 0,
    }));
    assert_eq!(giou(a, b), -1.0);
    let cost = 0.5 * (1.0 - giou(a, b) as f64);
    assert_eq!(cost, 1.0);

    let tracks = [a];
    let dets = [b; 17];
    let mut simd = [0.0f64; 17];
    let mut scalar = [0.0f64; 17];
    compute_cost_matrix_into(&tracks, &dets, CostMetric::GIoU, &mut simd).unwrap();
    compute_cost_matrix_scalar(&tracks, &dets, CostMetric::GIoU, &mut scalar).unwrap();
    assert_eq!(simd, scalar);
    for (i, (simd_cost, scalar_cost)) in simd.iter().zip(scalar.iter()).enumerate() {
        assert_eq!(*simd_cost, 1.0, "simd GIoU cost at lane {i}");
        assert_eq!(*scalar_cost, 1.0, "scalar GIoU cost at lane {i}");
    }

    let mut ws = JvWorkspace::<4, 4>::new();
    let mut rm = [-1i32; 4];
    let mut cm = [-1i32; 4];
    ws.solve(&scalar[..1], 1, 1, 0.8, &mut rm[..1], &mut cm[..1])
        .unwrap();
    assert_eq!(rm[0], -1, "GIoU cost 1.0 must reject at default threshold");
    assert_eq!(cm[0], -1);

    let mut tracker = FixedTracker::<4, 4>::new(TrackerConfig {
        cost_metric: CostMetric::GIoU,
        min_init_hits: 2,
        init_score_thresh: 0.1,
        match_cost_thresh: 0.8,
        ..TrackerConfig::default()
    });
    let mut out = [empty_snap(); 4];
    let first = [Detection {
        bbox: a,
        score: 0.9,
        class_id: 0,
    }];
    assert_eq!(tracker.update(&first, false, &mut out), 0);
    let second = [Detection {
        bbox: b,
        score: 0.9,
        class_id: 0,
    }];
    assert_eq!(tracker.update(&second, false, &mut out), 0);
    assert_eq!(tracker.active_tracks(&mut out), 0);
    assert!(
        out.iter().all(|s| s.state != TrackState::Confirmed),
        "degenerate zero-width boxes must not spawn or confirm tracks"
    );

    let tiny_a = Box2D {
        x1: 10.0,
        y1: 0.0,
        x2: 10.01,
        y2: 10.0,
    };
    let tiny_b = Box2D {
        x1: 10.0,
        y1: 100.0,
        x2: 10.01,
        y2: 100.01,
    };
    assert!(tiny_a.is_valid());
    assert!(tiny_b.is_valid());
    let mut tiny_tracker = FixedTracker::<4, 4>::new(TrackerConfig {
        min_init_hits: 1,
        init_score_thresh: 0.1,
        match_cost_thresh: 0.8,
        ..TrackerConfig::default()
    });
    let tiny_first = [Detection {
        bbox: tiny_a,
        score: 0.9,
        class_id: 0,
    }];
    assert_eq!(tiny_tracker.update(&tiny_first, false, &mut out), 1);
    let first_id = out[0].track_id;
    let tiny_second = [Detection {
        bbox: tiny_b,
        score: 0.9,
        class_id: 0,
    }];
    assert_eq!(tiny_tracker.update(&tiny_second, false, &mut out), 2);
    assert!(
        out[..2].iter().any(|s| s.track_id == first_id),
        "the first tiny track must stay unmatched"
    );
    assert!(
        out[..2]
            .iter()
            .any(|s| s.track_id != first_id && s.hits == 1),
        "the second tiny box must spawn a separate track"
    );
    assert!(
        out[..2].iter().all(|s| s.hits == 1),
        "tiny disjoint boxes must never associate across frames"
    );

    let hdr = StmHeader {
        version: STM1_VERSION,
        mode: TrackerMode::ByteTrack,
        cost_metric: CostMetric::GIoU,
        flags: 0,
        frame_index: 1,
        timestamp_us: 1,
        img_width_px: 640,
        img_height_px: 480,
        record_count: 1,
        record_kind: RecordKind::Detections,
        payload_len: DET_RECORD_2D_BYTES as u32,
    };
    let mut body = [0u8; DET_RECORD_2D_BYTES];
    body[0..4].copy_from_slice(&a.x1.to_le_bytes());
    body[4..8].copy_from_slice(&a.y1.to_le_bytes());
    body[8..12].copy_from_slice(&a.x2.to_le_bytes());
    body[12..16].copy_from_slice(&a.y2.to_le_bytes());
    body[16..20].copy_from_slice(&0.9f32.to_le_bytes());
    let mut frame = [0u8; HEADER_BYTES + DET_RECORD_2D_BYTES + TRAILER_BYTES];
    assert_eq!(
        encode_stm1_frame(&hdr, &body, &mut frame),
        Err(TrackError::InvalidGeometry)
    );
}

#[test]
fn kalman_nonfinite_state_never_emits_infinite_corners() {
    let mut kf = KalmanBox::init(Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    });
    kf.x[0] = f64::INFINITY;
    kf.x[4] = f64::INFINITY;
    kf.predict();
    let after_predict = kf.bbox();
    assert!(
        after_predict.x1.is_finite()
            && after_predict.y1.is_finite()
            && after_predict.x2.is_finite()
            && after_predict.y2.is_finite()
    );
    kf.update(Box2D {
        x1: f32::NAN,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    });
    let after_update = kf.bbox();
    assert!(
        after_update.x1.is_finite()
            && after_update.y1.is_finite()
            && after_update.x2.is_finite()
            && after_update.y2.is_finite()
    );
    assert!(kf.x.iter().all(|v| v.is_finite()));
}

#[test]
fn kalman_sanitizes_corrupted_state_before_nonfinite_measurement() {
    let mut kf = KalmanBox::init(Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    });
    kf.x[0] = f64::NAN;
    kf.update(Box2D {
        x1: f32::NAN,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    });
    assert!(
        kf.x.iter().all(|v| v.is_finite()),
        "update must sanitize public state even when the measurement is NaN"
    );
    kf.x[1] = f64::INFINITY;
    kf.predict();
    assert!(
        kf.x.iter().all(|v| v.is_finite()),
        "predict must sanitize public state before advancing"
    );
}

#[test]
fn kalman_predict_keeps_small_positive_area() {
    let small = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 0.01,
        y2: 10.0,
    };
    assert!(small.is_valid());
    let mut kf = KalmanBox::init(small);
    let area_before = kf.x[2];
    assert!(
        (area_before - 0.1).abs() < 1e-5,
        "init area {area_before} must stay near 0.1"
    );
    kf.predict();
    assert!(
        (kf.x[2] - area_before).abs() < 1e-4,
        "predict must not inflate small area {} to 1.0",
        kf.x[2]
    );
    let recon = kf.bbox();
    assert!(
        (recon.width() - 0.01).abs() < 1e-3 && (recon.height() - 10.0).abs() < 1e-2,
        "predicted box {:?} must keep the small positive extents",
        recon
    );
}

#[test]
fn overflowing_disjoint_giou_stays_scale_invariant() {
    let a = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 1.5e19,
        y2: 1.5e19,
    };
    let b = Box2D {
        x1: 1.6e19,
        y1: 0.0,
        x2: 3.1e19,
        y2: 1.5e19,
    };
    let a_s = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 15.0,
        y2: 15.0,
    };
    let b_s = Box2D {
        x1: 16.0,
        y1: 0.0,
        x2: 31.0,
        y2: 15.0,
    };
    assert!(a.is_valid() && b.is_valid() && a_s.is_valid() && b_s.is_valid());
    let g = giou(a, b);
    let g_s = giou(a_s, b_s);
    assert!(
        (g + 1.0 / 31.0).abs() < 1e-5,
        "huge disjoint GIoU {g} must stay near -1/31"
    );
    assert!(
        (g - g_s).abs() < 1e-5,
        "huge GIoU {g} must match the scaled pair {g_s}"
    );
    let cost = 0.5 * (1.0 - g as f64);
    assert!(
        (cost - 0.516129).abs() < 1e-5,
        "huge disjoint GIoU cost {cost} must stay near 0.516129"
    );

    let tracks = [a];
    let dets = [b; 17];
    let mut simd = [0.0f64; 17];
    let mut scalar = [0.0f64; 17];
    compute_cost_matrix_into(&tracks, &dets, CostMetric::GIoU, &mut simd).unwrap();
    compute_cost_matrix_scalar(&tracks, &dets, CostMetric::GIoU, &mut scalar).unwrap();
    assert_eq!(simd, scalar);
    for (i, c) in simd.iter().enumerate() {
        assert!(
            (*c - 0.516129).abs() < 1e-5,
            "simd/scalar GIoU cost {c} at lane {i} must stay near 0.516129"
        );
    }
}

#[test]
fn huge_square_self_iou_is_one_and_keeps_one_track() {
    let huge = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 1.5e19,
        y2: 1.5e19,
    };
    assert!(huge.is_valid());
    assert_eq!(iou(huge, huge), 1.0);

    let mut tracker = FixedTracker::<4, 4>::new(TrackerConfig {
        min_init_hits: 1,
        init_score_thresh: 0.1,
        ..TrackerConfig::default()
    });
    let det = [Detection {
        bbox: huge,
        score: 0.9,
        class_id: 0,
    }];
    let mut out = [empty_snap(); 4];
    assert_eq!(tracker.update(&det, false, &mut out), 1);
    let id = out[0].track_id;
    assert_eq!(tracker.update(&det, false, &mut out), 1);
    assert_eq!(out[0].track_id, id);
    assert_eq!(out[0].hits, 2);
}

fn scale_box(b: Box2D, s: f32) -> Box2D {
    Box2D {
        x1: b.x1 * s,
        y1: b.y1 * s,
        x2: b.x2 * s,
        y2: b.y2 * s,
    }
}

#[test]
fn widely_separated_giou_diou_costs_match_rescaling() {
    let track = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 1.0e13,
        y2: 1.0e13,
    };
    let far = Box2D {
        x1: 2.0e19,
        y1: 2.0e19,
        x2: 2.0e19 + 1.0e13,
        y2: 2.0e19 + 1.0e13,
    };
    assert!(track.is_valid());
    assert!(far.is_valid());
    let tracks = [track];
    let dets = [far; 17];
    let scale = 1.0e-16;
    let tracks_s = [scale_box(track, scale)];
    let dets_s = [scale_box(far, scale); 17];
    for metric in [CostMetric::GIoU, CostMetric::DIoU] {
        let mut simd = [0.0f64; 17];
        let mut scalar = [0.0f64; 17];
        let mut scaled = [0.0f64; 17];
        compute_cost_matrix_into(&tracks, &dets, metric, &mut simd).unwrap();
        compute_cost_matrix_scalar(&tracks, &dets, metric, &mut scalar).unwrap();
        compute_cost_matrix_scalar(&tracks_s, &dets_s, metric, &mut scaled).unwrap();
        for i in 0..17 {
            assert!(
                (simd[i] - 1.0).abs() < 1e-4,
                "simd cost {} at lane {i} metric={metric:?} must be ~1.0, not 0.5",
                simd[i]
            );
            assert!(
                (scalar[i] - 1.0).abs() < 1e-4,
                "scalar cost {} at lane {i} metric={metric:?} must be ~1.0, not 0.5",
                scalar[i]
            );
            assert!(
                (simd[i] - scaled[i]).abs() < 1e-4,
                "simd {} vs rescaled {} at lane {i} metric={metric:?}",
                simd[i],
                scaled[i]
            );
            assert!(
                (scalar[i] - scaled[i]).abs() < 1e-4,
                "scalar {} vs rescaled {} at lane {i} metric={metric:?}",
                scalar[i],
                scaled[i]
            );
        }
        assert_eq!(simd, scalar, "widely separated parity metric={metric:?}");
    }

    let g = giou(track, far);
    let d = diou(track, far);
    assert!((0.5 * (1.0 - g) - 1.0).abs() < 1e-4);
    assert!((0.5 * (1.0 - d) - 1.0).abs() < 1e-4);

    for metric in [CostMetric::GIoU, CostMetric::DIoU] {
        let mut tracker = FixedTracker::<4, 4>::new(TrackerConfig {
            cost_metric: metric,
            min_init_hits: 1,
            init_score_thresh: 0.1,
            match_cost_thresh: 0.8,
            ..TrackerConfig::default()
        });
        let mut out = [empty_snap(); 4];
        let first = [Detection {
            bbox: track,
            score: 0.9,
            class_id: 0,
        }];
        assert_eq!(tracker.update(&first, false, &mut out), 1);
        let id = out[0].track_id;
        let second = [Detection {
            bbox: far,
            score: 0.9,
            class_id: 0,
        }];
        assert_eq!(tracker.update(&second, false, &mut out), 2);
        assert!(out.iter().any(|s| s.track_id == id));
    }
}

#[test]
fn nostd_129_identical_frames_keep_track_count() {
    let mut tracker = FixedTracker::<258, 258>::new(TrackerConfig {
        min_init_hits: 1,
        ..TrackerConfig::default()
    });
    let mut dets = [det_at(0.0, 0.9); 129];
    for (i, d) in dets.iter_mut().enumerate() {
        *d = det_at((i as f32) * 30.0, 0.9);
    }
    let mut out = [empty_snap(); 258];
    assert_eq!(tracker.update(&dets, false, &mut out), 129);
    let mut ids = [0u64; 129];
    for i in 0..129 {
        ids[i] = out[i].track_id;
        assert_eq!(out[i].hits, 1);
    }
    assert_eq!(
        tracker.update(&dets, false, &mut out),
        129,
        "a second identical 129-object frame must not spawn duplicate tracks"
    );
    for id in ids {
        let snap = out.iter().find(|s| s.track_id == id).expect("preserved id");
        assert_eq!(snap.hits, 2);
    }
}

#[test]
fn short_out_costs_returns_error() {
    let a = [Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 4.0,
        y2: 4.0,
    }];
    let mut short = [0.0f64; 0];
    assert_eq!(
        compute_cost_matrix_into(&a, &a, CostMetric::IoU, &mut short),
        Err(TrackError::OutputTooSmall)
    );
}

#[test]
fn jv_rejects_extreme_finite_costs_and_huge_dims() {
    let mut ws = JvWorkspace::<4, 4>::new();
    let mut rm = [-1i32; 4];
    let mut cm = [-1i32; 4];
    let costs = [MAX_JV_ABS_COST * 2.0, 0.1, 0.1, 0.1];
    assert_eq!(
        ws.solve(&costs, 2, 2, 0.5, &mut rm, &mut cm),
        Err(TrackError::InvalidArgument)
    );
    assert_eq!(
        ws.solve(&[0.1; 4], 2, 2, MAX_JV_ABS_COST * 2.0, &mut rm, &mut cm),
        Err(TrackError::InvalidArgument)
    );
}

#[test]
fn ocsort_restores_last_observation_before_virtual_replay() {
    let mut kf_obs = KalmanBox::init(Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    });
    let saved = kf_obs;
    for _ in 0..5 {
        kf_obs.predict();
    }
    let z_prev = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    };
    let z_curr = Box2D {
        x1: 20.0,
        y1: 0.0,
        x2: 30.0,
        y2: 10.0,
    };
    let mut restored = saved;
    restored.apply_virtual_trajectory(z_prev, z_curr, 6);
    let mut drifted = kf_obs;
    drifted.apply_virtual_trajectory(z_prev, z_curr, 6);
    let (rx, _, _, _) = restored.bbox().to_uysr();
    let (dx, _, _, _) = drifted.bbox().to_uysr();
    assert!(
        (rx - dx).abs() > 1e-3,
        "replay from a predicted state must differ from replay after restore"
    );

    let cfg = TrackerConfig {
        mode: TrackerMode::OcSort,
        min_init_hits: 1,
        max_lost_frames: 20,
        ..TrackerConfig::default()
    };
    let mut tracker = FixedTracker::<8, 8>::new(cfg);
    let mut out = [empty_snap(); 8];
    for f in 0..4u32 {
        let d = [det_at(10.0 + f as f32 * 4.0, 0.9)];
        assert_eq!(tracker.update(&d, false, &mut out), 1);
    }
    let id = out[0].track_id;
    for _ in 0..5 {
        assert_eq!(tracker.update(&[], false, &mut out), 1);
    }
    let d = [det_at(10.0 + 9.0 * 4.0, 0.9)];
    assert_eq!(tracker.update(&d, false, &mut out), 1);
    assert_eq!(out[0].track_id, id);
}

#[test]
fn ocsort_gap2_replay_includes_first_prediction() {
    let z_prev = Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    };
    let z_curr = Box2D {
        x1: 4.0,
        y1: 0.0,
        x2: 14.0,
        y2: 10.0,
    };
    let virt = Box2D {
        x1: 2.0,
        y1: 0.0,
        x2: 12.0,
        y2: 10.0,
    };
    let mut got = KalmanBox::init(z_prev);
    got.apply_virtual_trajectory(z_prev, z_curr, 2);

    let mut expect = KalmanBox::init(z_prev);
    expect.predict();
    expect.update(virt);
    expect.predict();
    expect.update(z_curr);

    assert_eq!(got.x[4].to_bits(), expect.x[4].to_bits());
    assert!(
        (got.x[4] - 1.99589443).abs() < 1e-8,
        "gap-2 velocity {} must match the first-prediction replay",
        got.x[4]
    );
    assert!(
        (got.x[4] - 2.17548949).abs() > 1e-4,
        "gap-2 velocity must not skip the first prediction"
    );
}

#[test]
fn velocity_scales_with_timestamp_delta() {
    let mut tracker = FixedTracker::<4, 4>::new(TrackerConfig {
        min_init_hits: 1,
        ..TrackerConfig::default()
    });
    let mut out = [empty_snap(); 4];
    let mut ts = 0u64;
    for step in 0..12u32 {
        let d = [det_at(step as f32 * 3.0, 0.9)];
        tracker.update_at(&d, ts, false, &mut out);
        ts += 33_333;
    }
    let v_slow = out[0].vx_px_s;
    let mut tracker_fast = FixedTracker::<4, 4>::new(TrackerConfig {
        min_init_hits: 1,
        ..TrackerConfig::default()
    });
    ts = 0;
    for step in 0..12u32 {
        let d = [det_at(step as f32 * 3.0, 0.9)];
        tracker_fast.update_at(&d, ts, false, &mut out);
        ts += 16_666;
    }
    let v_fast = out[0].vx_px_s;
    assert!(
        v_slow.abs() > 1.0,
        "vx_px_s={v_slow} should be pixels per second"
    );
    assert!(
        v_fast.abs() > v_slow.abs() * 1.4,
        "half the frame interval must raise px/s: slow={v_slow} fast={v_fast}"
    );
}

#[test]
fn tiny_positive_dt_keeps_exported_velocity_finite() {
    let mut tracker = FixedTracker::<4, 4>::new(TrackerConfig {
        min_init_hits: 1,
        ..TrackerConfig::default()
    });
    let mut out = [empty_snap(); 4];
    let first = [det_at(0.0, 0.9)];
    assert_eq!(
        tracker.update_with_dt(&first, false, 1.0 / 30.0, &mut out),
        1
    );
    let second = [det_at(1.0, 0.9)];
    assert_eq!(tracker.update_with_dt(&second, false, 1e-40, &mut out), 1);
    assert!(
        out[0].vx_px_s.is_finite() && out[0].vy_px_s.is_finite(),
        "vx={} vy={} must stay finite for dt_s=1e-40",
        out[0].vx_px_s,
        out[0].vy_px_s
    );
}

#[test]
fn consecutive_hits_required_for_confirmation() {
    let mut tracker = FixedTracker::<4, 4>::new(TrackerConfig {
        min_init_hits: 3,
        ..TrackerConfig::default()
    });
    let mut out = [empty_snap(); 4];
    let d = [det_at(5.0, 0.9)];
    tracker.update(&d, false, &mut out);
    assert_eq!(out[0].state, TrackState::Tentative);
    tracker.update(&d, false, &mut out);
    assert_eq!(out[0].state, TrackState::Tentative);
    tracker.update(&[], false, &mut out);
    tracker.update(&d, false, &mut out);
    assert_eq!(
        out[0].state,
        TrackState::Tentative,
        "a miss must reset the consecutive-hit counter"
    );
}

#[test]
fn stm1_rejects_trailing_bytes_reserved_and_invalid_encode() {
    let hdr = StmHeader {
        version: STM1_VERSION,
        mode: TrackerMode::ByteTrack,
        cost_metric: CostMetric::IoU,
        flags: 0,
        frame_index: 1,
        timestamp_us: 1,
        img_width_px: 640,
        img_height_px: 480,
        record_count: 1,
        record_kind: RecordKind::Detections,
        payload_len: DET_RECORD_2D_BYTES as u32,
    };
    let mut body = [0u8; DET_RECORD_2D_BYTES];
    body[0..4].copy_from_slice(&1.0f32.to_le_bytes());
    body[4..8].copy_from_slice(&2.0f32.to_le_bytes());
    body[8..12].copy_from_slice(&5.0f32.to_le_bytes());
    body[12..16].copy_from_slice(&8.0f32.to_le_bytes());
    body[16..20].copy_from_slice(&0.5f32.to_le_bytes());
    let mut frame = [0u8; HEADER_BYTES + DET_RECORD_2D_BYTES + TRAILER_BYTES + 1];
    let n = encode_stm1_frame(&hdr, &body, &mut frame).unwrap();
    frame[n] = 0xAB;
    assert_eq!(
        decode_stm1_frame(&frame[..n + 1]),
        Err(TrackError::LengthMismatch)
    );

    let mut reserved = body;
    reserved[24] = 1;
    let mut bad = [0u8; HEADER_BYTES + DET_RECORD_2D_BYTES + TRAILER_BYTES];
    assert_eq!(
        encode_stm1_frame(&hdr, &reserved, &mut bad),
        Err(TrackError::NonZeroReserved)
    );

    let mut inverted = body;
    inverted[0..4].copy_from_slice(&9.0f32.to_le_bytes());
    inverted[8..12].copy_from_slice(&1.0f32.to_le_bytes());
    assert_eq!(
        encode_stm1_frame(&hdr, &inverted, &mut bad),
        Err(TrackError::InvalidGeometry)
    );
}

#[test]
fn overlapping_boxes_33_use_jv_assignment() {
    // 33 tracks vs 33 detections exceeds the old 1024-pair greedy cutoff.
    let mut tracker = FixedTracker::<64, 64>::new(TrackerConfig {
        min_init_hits: 1,
        match_cost_thresh: 0.95,
        ..TrackerConfig::default()
    });
    let mut dets = [det_at(0.0, 0.95); 33];
    for (i, d) in dets.iter_mut().enumerate() {
        let x = (i as f32) * 8.0;
        *d = Detection {
            bbox: Box2D {
                x1: x,
                y1: 0.0,
                x2: x + 20.0,
                y2: 20.0,
            },
            score: 0.95,
            class_id: 0,
        };
    }
    let mut out = [empty_snap(); 64];
    assert_eq!(tracker.update(&dets, false, &mut out), 33);
    let first_ids: [u64; 33] = core::array::from_fn(|i| out[i].track_id);
    for d in &mut dets {
        d.bbox.x1 += 0.5;
        d.bbox.x2 += 0.5;
    }
    assert_eq!(tracker.update(&dets, false, &mut out), 33);
    for id in first_ids {
        assert!(out.iter().any(|s| s.track_id == id));
    }
}

fn encode_track_snapshot(snap: &TrackSnapshot) {
    let mut body = [0u8; TRACK_RECORD_2D_BYTES];
    body[0..8].copy_from_slice(&snap.track_id.to_le_bytes());
    body[8..12].copy_from_slice(&snap.bbox.x1.to_le_bytes());
    body[12..16].copy_from_slice(&snap.bbox.y1.to_le_bytes());
    body[16..20].copy_from_slice(&snap.bbox.x2.to_le_bytes());
    body[20..24].copy_from_slice(&snap.bbox.y2.to_le_bytes());
    body[24..28].copy_from_slice(&snap.vx_px_s.to_le_bytes());
    body[28..32].copy_from_slice(&snap.vy_px_s.to_le_bytes());
    body[32..36].copy_from_slice(&snap.score.to_le_bytes());
    body[36..40].copy_from_slice(&snap.class_id.to_le_bytes());
    body[40..42].copy_from_slice(&snap.age_frames.to_le_bytes());
    body[42..44].copy_from_slice(&snap.hits.to_le_bytes());
    body[44..46].copy_from_slice(&snap.time_since_update.to_le_bytes());
    body[46] = snap.state as u8;
    body[47] = 0;
    let hdr = StmHeader {
        version: STM1_VERSION,
        mode: TrackerMode::ByteTrack,
        cost_metric: CostMetric::IoU,
        flags: 0,
        frame_index: 1,
        timestamp_us: 1,
        img_width_px: 4096,
        img_height_px: 4096,
        record_count: 1,
        record_kind: RecordKind::Tracks,
        payload_len: TRACK_RECORD_2D_BYTES as u32,
    };
    let mut frame = [0u8; HEADER_BYTES + TRACK_RECORD_2D_BYTES + TRAILER_BYTES];
    let n = encode_stm1_frame(&hdr, &body, &mut frame).expect("STM1 encode");
    decode_stm1_frame(&frame[..n]).expect("STM1 decode");
}

fn thin_ulp() -> f32 {
    3000.0f32.next_up()
}

fn assert_thin_box_roundtrip(bbox: Box2D) {
    assert!(bbox.is_valid(), "thin box {bbox:?} must pass is_valid");
    let mut tracker = FixedTracker::<4, 4>::new(TrackerConfig::default());
    let mut out = [empty_snap(); 4];
    let det = [Detection {
        bbox,
        score: 0.9,
        class_id: 0,
    }];
    assert_eq!(tracker.update(&det, false, &mut out), 1);
    assert!(out[0].bbox.x2 > out[0].bbox.x1);
    assert!(out[0].bbox.y2 > out[0].bbox.y1);
    assert!(out[0].bbox.is_valid());
    encode_track_snapshot(&out[0]);
    let id = out[0].track_id;
    assert_eq!(tracker.update(&det, false, &mut out), 1);
    assert_eq!(out[0].track_id, id);
    assert_eq!(out[0].hits, 2);
    assert_eq!(out[0].state, TrackState::Confirmed);
    assert_eq!(tracker.active_tracks(&mut out), 1);
    encode_track_snapshot(&out[0]);
}

#[test]
fn thin_high_aspect_boxes_roundtrip_through_stm1() {
    let ulp = thin_ulp();
    assert_eq!(ulp.to_bits(), 3000.0f32.to_bits() + 1);
    assert_thin_box_roundtrip(Box2D {
        x1: 3000.0,
        y1: 0.0,
        x2: ulp,
        y2: 1.0,
    });
    assert_thin_box_roundtrip(Box2D {
        x1: 3000.0,
        y1: 0.0,
        x2: ulp,
        y2: 100.0,
    });
    assert_thin_box_roundtrip(Box2D {
        x1: 0.0,
        y1: 3000.0,
        x2: 1.0,
        y2: ulp,
    });
}

#[test]
fn kalman_sub_ulp_width_bbox_stays_valid_and_encodes() {
    let mut kf = KalmanBox::init(Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 10.0,
        y2: 10.0,
    });
    kf.x = [1.0e9, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let bbox = kf.bbox();
    assert!(bbox.x2 > bbox.x1 && bbox.y2 > bbox.y1);
    assert!(bbox.is_valid());
    encode_track_snapshot(&TrackSnapshot {
        track_id: 1,
        bbox,
        vx_px_s: 0.0,
        vy_px_s: 0.0,
        score: 0.9,
        class_id: 0,
        age_frames: 1,
        hits: 1,
        time_since_update: 0,
        state: TrackState::Confirmed,
    });
}
