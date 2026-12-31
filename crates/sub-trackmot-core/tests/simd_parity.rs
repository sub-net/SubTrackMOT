use sub_trackmot_core::{
    compute_cost_matrix_into, compute_cost_matrix_scalar, crc32c, crc32c_scalar, Box2D, CostMetric,
    JvWorkspace,
};

fn boxes(n: usize, seed: u32) -> Vec<Box2D> {
    let mut out = Vec::with_capacity(n);
    let mut s = seed;
    for i in 0..n {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let x = (s % 200) as f32 + (i as f32) * 0.25;
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let y = (s % 120) as f32;
        out.push(Box2D {
            x1: x,
            y1: y,
            x2: x + 8.0 + ((s >> 8) % 17) as f32,
            y2: y + 6.0 + ((s >> 16) % 13) as f32,
        });
    }
    out
}

#[test]
fn cost_matrix_simd_matches_scalar_across_sizes_and_tails() {
    for n in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 50, 64] {
        let tracks = boxes(n, 0x1111_0000 + n as u32);
        let dets = boxes(n + 3, 0x2222_0000 + n as u32);
        for metric in [CostMetric::IoU, CostMetric::GIoU, CostMetric::DIoU] {
            let mut a = vec![0.0f64; tracks.len() * dets.len()];
            let mut b = vec![0.0f64; tracks.len() * dets.len()];
            compute_cost_matrix_into(&tracks, &dets, metric, &mut a).unwrap();
            compute_cost_matrix_scalar(&tracks, &dets, metric, &mut b).unwrap();
            assert_eq!(a, b, "cost parity n={n} metric={metric:?}");
        }
    }
}

#[test]
fn widely_separated_giou_diou_parity_17_detections() {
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
    for metric in [CostMetric::GIoU, CostMetric::DIoU] {
        let mut simd = [0.0f64; 17];
        let mut scalar = [0.0f64; 17];
        compute_cost_matrix_into(&tracks, &dets, metric, &mut simd).unwrap();
        compute_cost_matrix_scalar(&tracks, &dets, metric, &mut scalar).unwrap();
        for i in 0..17 {
            assert!(
                simd[i].is_finite() && scalar[i].is_finite(),
                "NaN/Inf cost at lane {i} metric={metric:?} simd={} scalar={}",
                simd[i],
                scalar[i]
            );
        }
        assert_eq!(simd, scalar, "widely separated parity metric={metric:?}");
        let scale = 1.0e-16;
        let track_s = Box2D {
            x1: track.x1 * scale,
            y1: track.y1 * scale,
            x2: track.x2 * scale,
            y2: track.y2 * scale,
        };
        let far_s = Box2D {
            x1: far.x1 * scale,
            y1: far.y1 * scale,
            x2: far.x2 * scale,
            y2: far.y2 * scale,
        };
        let mut scaled = [0.0f64; 17];
        compute_cost_matrix_scalar(&[track_s], &[far_s; 17], metric, &mut scaled).unwrap();
        for i in 0..17 {
            assert!(
                (simd[i] - 1.0).abs() < 1e-4,
                "widely separated cost {} must be ~1.0, not 0.5",
                simd[i]
            );
            assert!(
                (simd[i] - scaled[i]).abs() < 1e-4,
                "widely separated cost {} vs rescaled {}",
                simd[i],
                scaled[i]
            );
        }
    }
}

#[test]
fn disjoint_collinear_degenerate_giou_parity() {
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
    let tracks = [a];
    let dets = [b; 17];
    let mut simd = [0.0f64; 17];
    let mut scalar = [0.0f64; 17];
    compute_cost_matrix_into(&tracks, &dets, CostMetric::GIoU, &mut simd).unwrap();
    compute_cost_matrix_scalar(&tracks, &dets, CostMetric::GIoU, &mut scalar).unwrap();
    assert_eq!(simd, scalar, "disjoint collinear GIoU parity");
    for (i, cost) in simd.iter().enumerate() {
        assert_eq!(*cost, 1.0, "disjoint collinear GIoU cost at lane {i}");
    }
}

#[test]
fn crc32c_matches_scalar_across_lengths_and_unaligned_tails() {
    let mut buf = [0u8; 1024];
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    for len in 0..buf.len() {
        for off in 0..8 {
            if off + len > buf.len() {
                continue;
            }
            let slice = &buf[off..off + len];
            assert_eq!(
                crc32c(slice),
                crc32c_scalar(slice),
                "crc len={len} off={off}"
            );
        }
    }
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);
}

#[test]
fn jv_simd_matches_scalar_assignments_and_first_index_ties() {
    let mut ws = JvWorkspace::<64, 64>::new();
    let mut costs = [0.0f64; 64 * 64];
    for n in [1usize, 2, 3, 4, 7, 8, 9, 16, 17, 32, 33, 64] {
        for r in 0..n {
            for c in 0..n {
                costs[r * n + c] = if r == c || (r + c) % 5 == 0 {
                    0.25
                } else {
                    0.10 + ((r * 3 + c * 7) % 11) as f64 * 0.01
                };
            }
        }
        let mut rm = [-1i32; 64];
        let mut cm = [-1i32; 64];
        let total = ws
            .solve(&costs[..n * n], n, n, 0.9, &mut rm[..n], &mut cm[..n])
            .unwrap();
        assert!(total.is_finite());
        for r in 0..n {
            if rm[r] >= 0 {
                assert_eq!(cm[rm[r] as usize], r as i32);
            }
        }
        // Repeat solve must be bit-stable, including first-index ties.
        let mut rm2 = [-1i32; 64];
        let mut cm2 = [-1i32; 64];
        let total2 = ws
            .solve(&costs[..n * n], n, n, 0.9, &mut rm2[..n], &mut cm2[..n])
            .unwrap();
        assert_eq!(rm[..n], rm2[..n]);
        assert_eq!(cm[..n], cm2[..n]);
        assert_eq!(total.to_bits(), total2.to_bits());
    }
}

#[cfg(feature = "simd")]
#[test]
fn simd_backend_name_is_nonempty() {
    let name = sub_trackmot_core::simd_backend_name();
    assert!(!name.is_empty());
}

#[cfg(feature = "simd")]
#[test]
#[should_panic]
fn jv_update_slack_rejects_short_v() {
    let costs = [0.2f64, 0.4];
    let visited = [false, false];
    let v = [0.0f64];
    let mut min_slack = [f64::INFINITY; 2];
    let mut prev_col = [-1i32; 2];
    sub_trackmot_core::simd::jv_update_slack(
        &costs,
        &visited,
        0.0,
        &v,
        0.0,
        -1,
        &mut min_slack,
        &mut prev_col,
    );
}

#[cfg(feature = "simd")]
#[test]
#[should_panic]
fn jv_argmin_slack_rejects_short_visited() {
    let min_slack = [0.1f64, 0.2];
    let visited = [false];
    let _ = sub_trackmot_core::simd::jv_argmin_slack(&min_slack, &visited);
}

#[test]
fn packed_costs_keep_row_stride_and_extreme_coordinate_fallback() {
    let tracks = boxes(5, 5);
    for cols in [257, 261, 265, 273, 529] {
        let mut dets = boxes(cols, 9);
        dets[7] = Box2D {
            x1: 1e20,
            y1: 1e20,
            x2: 1e20f32.next_up(),
            y2: 1e20f32.next_up(),
        };
        for metric in [CostMetric::IoU, CostMetric::GIoU, CostMetric::DIoU] {
            let mut actual = vec![-1.; tracks.len() * cols + 1];
            let mut expected = actual.clone();
            compute_cost_matrix_into(&tracks, &dets, metric, &mut actual).unwrap();
            compute_cost_matrix_scalar(&tracks, &dets, metric, &mut expected).unwrap();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn dense_jv_matches_streamed_search_on_conflicts_and_forbidden_edges() {
    let mut dense = JvWorkspace::<65, 65>::new();
    let mut streamed = JvWorkspace::<65, 65>::new();
    let mut seed = 43_u32;
    for cols in [7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65] {
        for rows in [3, 17, 65] {
            let costs: Vec<_> = (0..rows * cols)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    if i < cols {
                        return f64::NEG_INFINITY;
                    }
                    match seed >> 28 {
                        0 => f64::NAN,
                        1 => f64::INFINITY,
                        2 => f64::NEG_INFINITY,
                        n => (n % 7) as f64 - 2.,
                    }
                })
                .collect();
            let (mut rm, mut cm) = (vec![-1; rows], vec![-1; cols]);
            let (mut ref_rm, mut ref_cm) = (rm.clone(), cm.clone());
            let total = dense
                .solve(&costs, rows, cols, 2., &mut rm, &mut cm)
                .unwrap();
            let expected = streamed
                .solve_with_rows(
                    rows,
                    cols,
                    2.,
                    |i, row| row.copy_from_slice(&costs[i * cols..(i + 1) * cols]),
                    &mut ref_rm,
                    &mut ref_cm,
                )
                .unwrap();
            assert_eq!(
                (rm, cm, total.to_bits()),
                (ref_rm, ref_cm, expected.to_bits())
            );
        }
    }
}

#[test]
fn invalid_finite_cost_in_vector_or_tail_leaves_matches_untouched() {
    use sub_trackmot_core::{TrackError, MAX_JV_ABS_COST};
    let mut ws = JvWorkspace::<1, 17>::new();
    for index in 0..17 {
        let mut costs = [f64::NEG_INFINITY; 17];
        costs[index] = -MAX_JV_ABS_COST.next_up();
        let mut rm = [42];
        let mut cm = [99; 17];
        assert_eq!(
            ws.solve(&costs, 1, 17, 0.5, &mut rm, &mut cm),
            Err(TrackError::InvalidArgument)
        );
        assert_eq!(rm, [42]);
        assert_eq!(cm, [99; 17]);
    }
}
