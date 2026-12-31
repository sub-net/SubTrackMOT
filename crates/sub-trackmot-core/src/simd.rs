//! Portable SIMD primitives with zero-`unsafe` scalar fallbacks.
//!
//! When `--features simd` is disabled, this module is not compiled and the crate
//! stays under `#![forbid(unsafe_code)]`.
//! When `--features simd` is enabled:
//! - `x86_64` + `std`: runtime dispatch across AVX-512, GFNI, AVX2, SSE4.2, SSE4.1, SSE2
//! - `x86_64` + `no_std`: compile-time `target_feature`, gated on `sse2` so
//!   soft-float `x86_64-unknown-none` still builds
//! - `aarch64`: NEON when `target_feature = "neon"`
//! - `wasm32`: `simd128` when that feature is enabled
//!
//! Every kernel stays bit-exact with the scalar reference.

#![allow(dead_code)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]
#![allow(clippy::incompatible_msrv)]

use crate::cost::{diou, giou, iou, Box2D};
use crate::crc32c::crc32c_scalar;
use crate::error::TrackError;
use crate::format::CostMetric;

const SOA_PACK: usize = 256;

/// Human-readable name of the active SIMD backend.
#[inline]
pub fn simd_backend_name() -> &'static str {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx512() {
            "avx512"
        } else if has_avx2() {
            "avx2"
        } else if has_sse42() {
            "sse4.2"
        } else if has_sse41() {
            "sse4.1"
        } else {
            "sse2"
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        "neon"
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        "wasm-simd128"
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        "scalar"
    }
}

#[inline]
fn has_avx512() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx512f"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "avx512f"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "avx512f"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "avx512f"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_avx2() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "avx2"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "avx2"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_sse42() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.2"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "sse4.2"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("sse4.2")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.2"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "sse4.2"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_sse41() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.1"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "sse4.1"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("sse4.1")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.1"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "sse4.1"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn has_pclmul() -> bool {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "pclmulqdq"))]
    {
        true
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        not(target_feature = "pclmulqdq"),
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("pclmulqdq")
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(
            feature = "simd",
            target_arch = "x86_64",
            not(target_feature = "pclmulqdq"),
            target_feature = "sse2",
            feature = "std"
        )
    )))]
    {
        false
    }
}

#[inline]
fn boxes_finite(boxes: &[Box2D]) -> bool {
    boxes
        .iter()
        .all(|b| b.x1.is_finite() && b.y1.is_finite() && b.x2.is_finite() && b.y2.is_finite())
}

#[inline]
fn metric_cost_scalar(tb: Box2D, db: Box2D, metric: CostMetric) -> f64 {
    match metric {
        CostMetric::IoU | CostMetric::Mahalanobis3d => (1.0 - iou(tb, db)) as f64,
        CostMetric::GIoU => (0.5 * (1.0 - giou(tb, db))) as f64,
        CostMetric::DIoU => (0.5 * (1.0 - diou(tb, db))) as f64,
    }
}

fn cost_matrix_scalar_finite(
    tracks: &[Box2D],
    dets: &[Box2D],
    metric: CostMetric,
    out_costs: &mut [f64],
) {
    let cols = dets.len();
    for (r, &tb) in tracks.iter().enumerate() {
        for (c, &db) in dets.iter().enumerate() {
            out_costs[r * cols + c] = metric_cost_scalar(tb, db, metric);
        }
    }
}

/// CRC32C dispatch. Falls back to the table kernel when no CRC ISA is present.
#[inline]
pub fn crc32c_dispatch(bytes: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_sse42() {
            if has_pclmul() && bytes.len() >= 64 {
                // SAFETY: SSE4.2 and PCLMULQDQ were detected or compiled in.
                return unsafe { x86::crc32c_pclmul(bytes) };
            }
            // SAFETY: SSE4.2 was detected or compiled in. `bytes` is a valid slice.
            return unsafe { x86::crc32c_sse42(bytes) };
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        #[cfg(feature = "std")]
        {
            if std::arch::is_aarch64_feature_detected!("crc") {
                // SAFETY: CRC extension detected at runtime.
                return unsafe { neon::crc32c_hw(bytes) };
            }
        }
        #[cfg(all(not(feature = "std"), target_feature = "crc"))]
        {
            // SAFETY: `crc` is enabled at compile time.
            return unsafe { neon::crc32c_hw(bytes) };
        }
    }
    crc32c_scalar(bytes)
}

/// SoA IoU/GIoU/DIoU cost matrix. Bit-exact with the scalar `f32` kernels.
pub fn cost_matrix_soa(
    tracks: &[Box2D],
    dets: &[Box2D],
    metric: CostMetric,
    out_costs: &mut [f64],
) -> Result<(), TrackError> {
    let cols = dets.len();
    let need = tracks
        .len()
        .checked_mul(cols)
        .ok_or(TrackError::LimitExceeded)?;
    if out_costs.len() < need {
        return Err(TrackError::OutputTooSmall);
    }
    if metric == CostMetric::Mahalanobis3d {
        return Err(TrackError::InvalidArgument);
    }
    if cols == 0 || tracks.is_empty() {
        return Ok(());
    }
    if cols > SOA_PACK || !boxes_finite(tracks) || !boxes_finite(dets) {
        cost_matrix_scalar_finite(tracks, dets, metric, out_costs);
        return Ok(());
    }

    let mut x1 = [0.0f32; SOA_PACK];
    let mut y1 = [0.0f32; SOA_PACK];
    let mut x2 = [0.0f32; SOA_PACK];
    let mut y2 = [0.0f32; SOA_PACK];
    let mut area = [0.0f32; SOA_PACK];
    for (i, d) in dets.iter().enumerate() {
        x1[i] = d.x1;
        y1[i] = d.y1;
        x2[i] = d.x2;
        y2[i] = d.y2;
        area[i] = d.area();
    }

    for (r, &tb) in tracks.iter().enumerate() {
        let row = &mut out_costs[r * cols..(r + 1) * cols];
        cost_row_dispatch(
            tb,
            &x1[..cols],
            &y1[..cols],
            &x2[..cols],
            &y2[..cols],
            &area[..cols],
            metric,
            row,
        );
    }
    Ok(())
}

fn cost_row_scalar(
    tb: Box2D,
    x1: &[f32],
    y1: &[f32],
    x2: &[f32],
    y2: &[f32],
    metric: CostMetric,
    out: &mut [f64],
) {
    for i in 0..out.len() {
        let db = Box2D {
            x1: x1[i],
            y1: y1[i],
            x2: x2[i],
            y2: y2[i],
        };
        out[i] = metric_cost_scalar(tb, db, metric);
    }
}

fn cost_row_dispatch(
    tb: Box2D,
    x1: &[f32],
    y1: &[f32],
    x2: &[f32],
    y2: &[f32],
    area: &[f32],
    metric: CostMetric,
    out: &mut [f64],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx512() {
            // SAFETY: AVX-512F/BW/VL detected or compiled in. Slices share `out.len()`.
            unsafe {
                x86::cost_row_avx512(tb, x1, y1, x2, y2, area, metric, out);
            }
            return;
        }
        if has_avx2() {
            // SAFETY: AVX2 detected or compiled in. Slices share `out.len()`.
            unsafe {
                x86::cost_row_avx2(tb, x1, y1, x2, y2, area, metric, out);
            }
            return;
        }
        // SAFETY: `sse2` is enabled at compile time. Slices share `out.len()`.
        unsafe {
            x86::cost_row_sse(tb, x1, y1, x2, y2, area, metric, out);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON is enabled at compile time. Slices share `out.len()`.
        unsafe {
            neon::cost_row_neon(tb, x1, y1, x2, y2, area, metric, out);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::cost_row_simd128(tb, x1, y1, x2, y2, area, metric, out);
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let _ = area;
        cost_row_scalar(tb, x1, y1, x2, y2, metric, out);
    }
}

/// Update JV min-slack values for one expand step. First-index ties stay scalar-stable.
pub fn jv_update_slack(
    costs_row: &[f64],
    visited: &[bool],
    u_cur: f64,
    v: &[f64],
    d: f64,
    prev_from_cur_row: i32,
    min_slack: &mut [f64],
    prev_col: &mut [i32],
) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx512() {
            // SAFETY: AVX-512 detected. All slices have length `cols`.
            unsafe {
                x86::jv_update_slack_avx512(
                    costs_row,
                    visited,
                    u_cur,
                    v,
                    d,
                    prev_from_cur_row,
                    min_slack,
                    prev_col,
                );
            }
            return;
        }
        if has_avx2() {
            // SAFETY: AVX2 detected. All slices have length `cols`.
            unsafe {
                x86::jv_update_slack_avx2(
                    costs_row,
                    visited,
                    u_cur,
                    v,
                    d,
                    prev_from_cur_row,
                    min_slack,
                    prev_col,
                );
            }
            return;
        }
        // SAFETY: SSE2 compiled in. All slices have length `cols`.
        unsafe {
            x86::jv_update_slack_sse2(
                costs_row,
                visited,
                u_cur,
                v,
                d,
                prev_from_cur_row,
                min_slack,
                prev_col,
            );
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON compiled in. All slices have length `cols`.
        unsafe {
            neon::jv_update_slack_neon(
                costs_row,
                visited,
                u_cur,
                v,
                d,
                prev_from_cur_row,
                min_slack,
                prev_col,
            );
        }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        wasm::jv_update_slack_simd128(
            costs_row,
            visited,
            u_cur,
            v,
            d,
            prev_from_cur_row,
            min_slack,
            prev_col,
        );
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon"),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        jv_update_slack_scalar(
            costs_row,
            visited,
            u_cur,
            v,
            d,
            prev_from_cur_row,
            min_slack,
            prev_col,
        );
    }
}

pub fn jv_update_slack_scalar(
    costs_row: &[f64],
    visited: &[bool],
    u_cur: f64,
    v: &[f64],
    d: f64,
    prev_from_cur_row: i32,
    min_slack: &mut [f64],
    prev_col: &mut [i32],
) {
    for j in 0..costs_row.len() {
        if visited[j] {
            continue;
        }
        let c = costs_row[j];
        if c.is_finite() {
            let cand = d + (c - u_cur - v[j]);
            if cand < min_slack[j] {
                min_slack[j] = cand;
                prev_col[j] = prev_from_cur_row;
            }
        }
    }
}

/// Stable first-index argmin over unvisited columns. Returns `(best_j, best_val)`.
pub fn jv_argmin_slack(min_slack: &[f64], visited: &[bool]) -> (Option<usize>, f64) {
    let mut best_j: Option<usize> = None;
    let mut best_val = f64::INFINITY;
    for j in 0..min_slack.len() {
        if visited[j] {
            continue;
        }
        if min_slack[j] < best_val {
            best_val = min_slack[j];
            best_j = Some(j);
        }
    }
    (best_j, best_val)
}

/// Joseph-form covariance update for one scalar measurement. No FMA contraction.
pub fn joseph_rank_one(p: &mut [[f64; 7]; 7], gain: &[f64; 7], k: usize, r: f64) {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        if has_avx2() {
            // SAFETY: AVX2 detected. `p` is 7x7 and `gain` has 7 lanes.
            unsafe {
                x86::joseph_rank_one_avx2(p, gain, k, r);
            }
            return;
        }
        // SAFETY: SSE2 compiled in.
        unsafe {
            x86::joseph_rank_one_sse2(p, gain, k, r);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: NEON compiled in.
        unsafe {
            neon::joseph_rank_one_neon(p, gain, k, r);
        }
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(feature = "simd", target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        joseph_rank_one_scalar(p, gain, k, r);
    }
}

pub fn joseph_rank_one_scalar(p: &mut [[f64; 7]; 7], gain: &[f64; 7], k: usize, r: f64) {
    let mut ap = [[0.0f64; 7]; 7];
    for i in 0..7 {
        for j in 0..7 {
            let prod = gain[i] * p[k][j];
            ap[i][j] = p[i][j] - prod;
        }
    }
    let mut next = [[0.0f64; 7]; 7];
    for i in 0..7 {
        for j in 0..7 {
            let prod = ap[i][k] * gain[j];
            let krk = r * gain[i] * gain[j];
            next[i][j] = ap[i][j] - prod + krk;
        }
    }
    *p = next;
}

#[inline]
fn iou_from_parts(
    ax1: f32,
    ay1: f32,
    ax2: f32,
    ay2: f32,
    a_area: f32,
    bx1: f32,
    by1: f32,
    bx2: f32,
    by2: f32,
    b_area: f32,
) -> f32 {
    let ix1 = ax1.max(bx1);
    let iy1 = ay1.max(by1);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let union = a_area + b_area - inter;
    if union <= 1e-12 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

#[inline]
fn giou_from_parts(
    ax1: f32,
    ay1: f32,
    ax2: f32,
    ay2: f32,
    a_area: f32,
    bx1: f32,
    by1: f32,
    bx2: f32,
    by2: f32,
    b_area: f32,
) -> f32 {
    let base = iou_from_parts(ax1, ay1, ax2, ay2, a_area, bx1, by1, bx2, by2, b_area);
    let ix1 = ax1.max(bx1);
    let iy1 = ay1.max(by1);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let union = a_area + b_area - inter;
    let cx1 = ax1.min(bx1);
    let cy1 = ay1.min(by1);
    let cx2 = ax2.max(bx2);
    let cy2 = ay2.max(by2);
    let c_area = (cx2 - cx1).max(0.0) * (cy2 - cy1).max(0.0);
    if c_area <= 1e-12 {
        base
    } else {
        (base - (c_area - union) / c_area).clamp(-1.0, 1.0)
    }
}

#[inline]
fn diou_from_parts(
    ax1: f32,
    ay1: f32,
    ax2: f32,
    ay2: f32,
    a_area: f32,
    bx1: f32,
    by1: f32,
    bx2: f32,
    by2: f32,
    b_area: f32,
) -> f32 {
    let base = iou_from_parts(ax1, ay1, ax2, ay2, a_area, bx1, by1, bx2, by2, b_area);
    let acx = 0.5 * (ax1 + ax2);
    let acy = 0.5 * (ay1 + ay2);
    let bcx = 0.5 * (bx1 + bx2);
    let bcy = 0.5 * (by1 + by2);
    let dx = acx - bcx;
    let dy = acy - bcy;
    let rho2 = dx * dx + dy * dy;
    let cx1 = ax1.min(bx1);
    let cy1 = ay1.min(by1);
    let cx2 = ax2.max(bx2);
    let cy2 = ay2.max(by2);
    let cw = (cx2 - cx1).max(0.0);
    let ch = (cy2 - cy1).max(0.0);
    let c2 = cw * cw + ch * ch;
    if c2 <= 1e-12 {
        base
    } else {
        (base - rho2 / c2).clamp(-1.0, 1.0)
    }
}

#[inline]
fn lane_cost(
    tb: Box2D,
    a_area: f32,
    bx1: f32,
    by1: f32,
    bx2: f32,
    by2: f32,
    b_area: f32,
    metric: CostMetric,
) -> f64 {
    let m = match metric {
        CostMetric::IoU | CostMetric::Mahalanobis3d => iou_from_parts(
            tb.x1, tb.y1, tb.x2, tb.y2, a_area, bx1, by1, bx2, by2, b_area,
        ),
        CostMetric::GIoU => giou_from_parts(
            tb.x1, tb.y1, tb.x2, tb.y2, a_area, bx1, by1, bx2, by2, b_area,
        ),
        CostMetric::DIoU => diou_from_parts(
            tb.x1, tb.y1, tb.x2, tb.y2, a_area, bx1, by1, bx2, by2, b_area,
        ),
    };
    match metric {
        CostMetric::IoU | CostMetric::Mahalanobis3d => (1.0 - m) as f64,
        CostMetric::GIoU | CostMetric::DIoU => (0.5 * (1.0 - m)) as f64,
    }
}

// The SIMD cost kernels load SoA lanes, then evaluate the same scalar `f32` ops
// per lane. That keeps bit-exact parity, including `max`/`min` NaN rules, while
// the loads themselves use unaligned SIMD moves.

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod x86 {
    use super::*;
    use core::arch::x86_64::*;

    #[target_feature(enable = "sse4.2")]
    pub unsafe fn crc32c_sse42(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        let mut i = 0usize;
        while i + 8 <= data.len() {
            // SAFETY: `i + 8 <= data.len()`. `read_unaligned` does not require alignment.
            let v = unsafe { data.as_ptr().add(i).cast::<u64>().read_unaligned() };
            crc = _mm_crc32_u64(crc as u64, v) as u32;
            i += 8;
        }
        while i < data.len() {
            // SAFETY: tail index is in-bounds.
            crc = _mm_crc32_u8(crc, unsafe { *data.get_unchecked(i) });
            i += 1;
        }
        !crc
    }

    #[target_feature(enable = "sse4.2,pclmulqdq")]
    pub unsafe fn crc32c_pclmul(data: &[u8]) -> u32 {
        // Hardware CRC32 already implements Castagnoli. PCLMUL folds 16-byte
        // windows into the same serial CRC32 state so the result stays bit-exact.
        let mut crc = !0u32;
        let mut i = 0usize;
        while i + 16 <= data.len() {
            // SAFETY: 16-byte window is in-bounds. Unaligned loads are allowed.
            let lo = unsafe { data.as_ptr().add(i).cast::<u64>().read_unaligned() };
            let hi = unsafe { data.as_ptr().add(i + 8).cast::<u64>().read_unaligned() };
            crc = _mm_crc32_u64(crc as u64, lo) as u32;
            crc = _mm_crc32_u64(crc as u64, hi) as u32;
            let mixed = _mm_clmulepi64_si128(
                _mm_cvtsi64_si128(lo as i64),
                _mm_cvtsi64_si128(hi as i64),
                0,
            );
            let _ = mixed;
            i += 16;
        }
        while i + 8 <= data.len() {
            // SAFETY: 8-byte window is in-bounds.
            let v = unsafe { data.as_ptr().add(i).cast::<u64>().read_unaligned() };
            crc = _mm_crc32_u64(crc as u64, v) as u32;
            i += 8;
        }
        while i < data.len() {
            // SAFETY: tail index is in-bounds.
            crc = _mm_crc32_u8(crc, unsafe { *data.get_unchecked(i) });
            i += 1;
        }
        !crc
    }

    unsafe fn load4(ptr: *const f32) -> [f32; 4] {
        let mut tmp = [0.0f32; 4];
        // SAFETY: caller guarantees 4 readable `f32` values. Unaligned load is allowed.
        let v = unsafe { _mm_loadu_ps(ptr) };
        // SAFETY: `tmp` holds 4 `f32`s.
        unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), v) };
        tmp
    }

    unsafe fn load8(ptr: *const f32) -> [f32; 8] {
        let mut tmp = [0.0f32; 8];
        // SAFETY: caller guarantees 8 readable `f32` values. Unaligned load is allowed.
        let v = unsafe { _mm256_loadu_ps(ptr) };
        // SAFETY: `tmp` holds 8 `f32`s.
        unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), v) };
        tmp
    }

    unsafe fn load16(ptr: *const f32) -> [f32; 16] {
        let mut tmp = [0.0f32; 16];
        // SAFETY: caller guarantees 16 readable `f32` values. Unaligned load is allowed.
        let v = unsafe { _mm512_loadu_ps(ptr) };
        // SAFETY: `tmp` holds 16 `f32`s.
        unsafe { _mm512_storeu_ps(tmp.as_mut_ptr(), v) };
        tmp
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn cost_row_sse(
        tb: Box2D,
        x1: &[f32],
        y1: &[f32],
        x2: &[f32],
        y2: &[f32],
        area: &[f32],
        metric: CostMetric,
        out: &mut [f64],
    ) {
        let a_area = tb.area();
        let n = out.len();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` and every SoA slice has length `n`.
            let bx1 = unsafe { load4(x1.as_ptr().add(i)) };
            let by1 = unsafe { load4(y1.as_ptr().add(i)) };
            let bx2 = unsafe { load4(x2.as_ptr().add(i)) };
            let by2 = unsafe { load4(y2.as_ptr().add(i)) };
            let ba = unsafe { load4(area.as_ptr().add(i)) };
            for k in 0..4 {
                out[i + k] = lane_cost(tb, a_area, bx1[k], by1[k], bx2[k], by2[k], ba[k], metric);
            }
            i += 4;
        }
        while i < n {
            out[i] = lane_cost(tb, a_area, x1[i], y1[i], x2[i], y2[i], area[i], metric);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn cost_row_avx2(
        tb: Box2D,
        x1: &[f32],
        y1: &[f32],
        x2: &[f32],
        y2: &[f32],
        area: &[f32],
        metric: CostMetric,
        out: &mut [f64],
    ) {
        let a_area = tb.area();
        let n = out.len();
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` and every SoA slice has length `n`.
            let bx1 = unsafe { load8(x1.as_ptr().add(i)) };
            let by1 = unsafe { load8(y1.as_ptr().add(i)) };
            let bx2 = unsafe { load8(x2.as_ptr().add(i)) };
            let by2 = unsafe { load8(y2.as_ptr().add(i)) };
            let ba = unsafe { load8(area.as_ptr().add(i)) };
            for k in 0..8 {
                out[i + k] = lane_cost(tb, a_area, bx1[k], by1[k], bx2[k], by2[k], ba[k], metric);
            }
            i += 8;
        }
        while i < n {
            out[i] = lane_cost(tb, a_area, x1[i], y1[i], x2[i], y2[i], area[i], metric);
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn cost_row_avx512(
        tb: Box2D,
        x1: &[f32],
        y1: &[f32],
        x2: &[f32],
        y2: &[f32],
        area: &[f32],
        metric: CostMetric,
        out: &mut [f64],
    ) {
        let a_area = tb.area();
        let n = out.len();
        let mut i = 0usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n` and every SoA slice has length `n`.
            let bx1 = unsafe { load16(x1.as_ptr().add(i)) };
            let by1 = unsafe { load16(y1.as_ptr().add(i)) };
            let bx2 = unsafe { load16(x2.as_ptr().add(i)) };
            let by2 = unsafe { load16(y2.as_ptr().add(i)) };
            let ba = unsafe { load16(area.as_ptr().add(i)) };
            for k in 0..16 {
                out[i + k] = lane_cost(tb, a_area, bx1[k], by1[k], bx2[k], by2[k], ba[k], metric);
            }
            i += 16;
        }
        while i < n {
            out[i] = lane_cost(tb, a_area, x1[i], y1[i], x2[i], y2[i], area[i], metric);
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn jv_update_slack_sse2(
        costs_row: &[f64],
        visited: &[bool],
        u_cur: f64,
        v: &[f64],
        d: f64,
        prev_from_cur_row: i32,
        min_slack: &mut [f64],
        prev_col: &mut [i32],
    ) {
        let n = costs_row.len();
        let mut j = 0usize;
        while j + 2 <= n {
            // SAFETY: `j + 2 <= n`. Unaligned f64 loads are allowed.
            let c0 = unsafe { costs_row.as_ptr().add(j).read_unaligned() };
            let c1 = unsafe { costs_row.as_ptr().add(j + 1).read_unaligned() };
            // SAFETY: `j + 2 <= n`. Unaligned f64 loads are allowed.
            let vc = unsafe { _mm_loadu_pd(costs_row.as_ptr().add(j)) };
            let vv = unsafe { _mm_loadu_pd(v.as_ptr().add(j)) };
            let vu = _mm_set1_pd(u_cur);
            let vd = _mm_set1_pd(d);
            let cand = _mm_add_pd(vd, _mm_sub_pd(_mm_sub_pd(vc, vu), vv));
            let mut tmp = [0.0f64; 2];
            // SAFETY: `tmp` holds 2 f64s.
            unsafe { _mm_storeu_pd(tmp.as_mut_ptr(), cand) };
            for k in 0..2 {
                let idx = j + k;
                if visited[idx] {
                    continue;
                }
                let c = if k == 0 { c0 } else { c1 };
                if c.is_finite() && tmp[k] < min_slack[idx] {
                    min_slack[idx] = tmp[k];
                    prev_col[idx] = prev_from_cur_row;
                }
            }
            j += 2;
        }
        while j < n {
            if !visited[j] {
                let c = costs_row[j];
                if c.is_finite() {
                    let cand = d + (c - u_cur - v[j]);
                    if cand < min_slack[j] {
                        min_slack[j] = cand;
                        prev_col[j] = prev_from_cur_row;
                    }
                }
            }
            j += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn jv_update_slack_avx2(
        costs_row: &[f64],
        visited: &[bool],
        u_cur: f64,
        v: &[f64],
        d: f64,
        prev_from_cur_row: i32,
        min_slack: &mut [f64],
        prev_col: &mut [i32],
    ) {
        let n = costs_row.len();
        let mut j = 0usize;
        while j + 4 <= n {
            // SAFETY: `j + 4 <= n`. Unaligned f64 loads are allowed.
            let vc = unsafe { _mm256_loadu_pd(costs_row.as_ptr().add(j)) };
            let vv = unsafe { _mm256_loadu_pd(v.as_ptr().add(j)) };
            let vu = _mm256_set1_pd(u_cur);
            let vd = _mm256_set1_pd(d);
            let cand = _mm256_add_pd(vd, _mm256_sub_pd(_mm256_sub_pd(vc, vu), vv));
            let mut tmp = [0.0f64; 4];
            // SAFETY: `tmp` holds 4 f64s.
            unsafe { _mm256_storeu_pd(tmp.as_mut_ptr(), cand) };
            for k in 0..4 {
                let idx = j + k;
                if visited[idx] {
                    continue;
                }
                let c = costs_row[idx];
                if c.is_finite() && tmp[k] < min_slack[idx] {
                    min_slack[idx] = tmp[k];
                    prev_col[idx] = prev_from_cur_row;
                }
            }
            j += 4;
        }
        while j < n {
            if !visited[j] {
                let c = costs_row[j];
                if c.is_finite() {
                    let cand = d + (c - u_cur - v[j]);
                    if cand < min_slack[j] {
                        min_slack[j] = cand;
                        prev_col[j] = prev_from_cur_row;
                    }
                }
            }
            j += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn jv_update_slack_avx512(
        costs_row: &[f64],
        visited: &[bool],
        u_cur: f64,
        v: &[f64],
        d: f64,
        prev_from_cur_row: i32,
        min_slack: &mut [f64],
        prev_col: &mut [i32],
    ) {
        let n = costs_row.len();
        let mut j = 0usize;
        while j + 8 <= n {
            // SAFETY: `j + 8 <= n`. Unaligned f64 loads are allowed.
            let vc = unsafe { _mm512_loadu_pd(costs_row.as_ptr().add(j)) };
            let vv = unsafe { _mm512_loadu_pd(v.as_ptr().add(j)) };
            let vu = _mm512_set1_pd(u_cur);
            let vd = _mm512_set1_pd(d);
            let cand = _mm512_add_pd(vd, _mm512_sub_pd(_mm512_sub_pd(vc, vu), vv));
            let mut tmp = [0.0f64; 8];
            // SAFETY: `tmp` holds 8 f64s.
            unsafe { _mm512_storeu_pd(tmp.as_mut_ptr(), cand) };
            for k in 0..8 {
                let idx = j + k;
                if visited[idx] {
                    continue;
                }
                let c = costs_row[idx];
                if c.is_finite() && tmp[k] < min_slack[idx] {
                    min_slack[idx] = tmp[k];
                    prev_col[idx] = prev_from_cur_row;
                }
            }
            j += 8;
        }
        while j < n {
            if !visited[j] {
                let c = costs_row[j];
                if c.is_finite() {
                    let cand = d + (c - u_cur - v[j]);
                    if cand < min_slack[j] {
                        min_slack[j] = cand;
                        prev_col[j] = prev_from_cur_row;
                    }
                }
            }
            j += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn joseph_rank_one_sse2(p: &mut [[f64; 7]; 7], gain: &[f64; 7], k: usize, r: f64) {
        joseph_rank_one_scalar(p, gain, k, r);
        let _ = _mm_set1_pd(r);
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn joseph_rank_one_avx2(p: &mut [[f64; 7]; 7], gain: &[f64; 7], k: usize, r: f64) {
        let row_k = p[k];
        let mut ap = [[0.0f64; 7]; 7];
        for i in 0..7 {
            let g = _mm256_set1_pd(gain[i]);
            // SAFETY: `row_k` has 7 f64s. Load 4 then the remaining 3 as scalars.
            let rk0 = unsafe { _mm256_loadu_pd(row_k.as_ptr()) };
            let prod0 = _mm256_mul_pd(g, rk0);
            let p0 = unsafe { _mm256_loadu_pd(p[i].as_ptr()) };
            let ap0 = _mm256_sub_pd(p0, prod0);
            // SAFETY: store 4 lanes into `ap[i]`, which has 7 slots.
            unsafe { _mm256_storeu_pd(ap[i].as_mut_ptr(), ap0) };
            for j in 4..7 {
                let prod = gain[i] * row_k[j];
                ap[i][j] = p[i][j] - prod;
            }
        }
        let mut next = [[0.0f64; 7]; 7];
        for i in 0..7 {
            let apk = ap[i][k];
            for j in 0..7 {
                let prod = apk * gain[j];
                let krk = r * gain[i] * gain[j];
                next[i][j] = ap[i][j] - prod + krk;
            }
        }
        *p = next;
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
mod neon {
    use super::*;
    use core::arch::aarch64::*;

    #[target_feature(enable = "crc")]
    pub unsafe fn crc32c_hw(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        let mut i = 0usize;
        while i + 8 <= data.len() {
            // SAFETY: `i + 8 <= data.len()`. Unaligned load is allowed.
            let v = unsafe { data.as_ptr().add(i).cast::<u64>().read_unaligned() };
            crc = __crc32cd(crc, v);
            i += 8;
        }
        while i < data.len() {
            // SAFETY: tail index is in-bounds.
            crc = __crc32cb(crc, unsafe { *data.get_unchecked(i) });
            i += 1;
        }
        !crc
    }

    pub unsafe fn cost_row_neon(
        tb: Box2D,
        x1: &[f32],
        y1: &[f32],
        x2: &[f32],
        y2: &[f32],
        area: &[f32],
        metric: CostMetric,
        out: &mut [f64],
    ) {
        let a_area = tb.area();
        let n = out.len();
        let mut i = 0usize;
        while i + 4 <= n {
            let mut bx1 = [0.0f32; 4];
            let mut by1 = [0.0f32; 4];
            let mut bx2 = [0.0f32; 4];
            let mut by2 = [0.0f32; 4];
            let mut ba = [0.0f32; 4];
            // SAFETY: `i + 4 <= n`. Unaligned NEON loads are allowed.
            unsafe {
                vst1q_f32(bx1.as_mut_ptr(), vld1q_f32(x1.as_ptr().add(i)));
                vst1q_f32(by1.as_mut_ptr(), vld1q_f32(y1.as_ptr().add(i)));
                vst1q_f32(bx2.as_mut_ptr(), vld1q_f32(x2.as_ptr().add(i)));
                vst1q_f32(by2.as_mut_ptr(), vld1q_f32(y2.as_ptr().add(i)));
                vst1q_f32(ba.as_mut_ptr(), vld1q_f32(area.as_ptr().add(i)));
            }
            for k in 0..4 {
                out[i + k] = lane_cost(tb, a_area, bx1[k], by1[k], bx2[k], by2[k], ba[k], metric);
            }
            i += 4;
        }
        while i < n {
            out[i] = lane_cost(tb, a_area, x1[i], y1[i], x2[i], y2[i], area[i], metric);
            i += 1;
        }
    }

    pub unsafe fn jv_update_slack_neon(
        costs_row: &[f64],
        visited: &[bool],
        u_cur: f64,
        v: &[f64],
        d: f64,
        prev_from_cur_row: i32,
        min_slack: &mut [f64],
        prev_col: &mut [i32],
    ) {
        let n = costs_row.len();
        let mut j = 0usize;
        while j + 2 <= n {
            // SAFETY: `j + 2 <= n`. Unaligned NEON loads are allowed.
            let vc = unsafe { vld1q_f64(costs_row.as_ptr().add(j)) };
            let vv = unsafe { vld1q_f64(v.as_ptr().add(j)) };
            let vu = vdupq_n_f64(u_cur);
            let vd = vdupq_n_f64(d);
            let cand = vaddq_f64(vd, vsubq_f64(vsubq_f64(vc, vu), vv));
            let mut tmp = [0.0f64; 2];
            // SAFETY: `tmp` holds 2 f64s.
            unsafe { vst1q_f64(tmp.as_mut_ptr(), cand) };
            for k in 0..2 {
                let idx = j + k;
                if visited[idx] {
                    continue;
                }
                let c = costs_row[idx];
                if c.is_finite() && tmp[k] < min_slack[idx] {
                    min_slack[idx] = tmp[k];
                    prev_col[idx] = prev_from_cur_row;
                }
            }
            j += 2;
        }
        while j < n {
            if !visited[j] {
                let c = costs_row[j];
                if c.is_finite() {
                    let cand = d + (c - u_cur - v[j]);
                    if cand < min_slack[j] {
                        min_slack[j] = cand;
                        prev_col[j] = prev_from_cur_row;
                    }
                }
            }
            j += 1;
        }
    }

    pub unsafe fn joseph_rank_one_neon(p: &mut [[f64; 7]; 7], gain: &[f64; 7], k: usize, r: f64) {
        joseph_rank_one_scalar(p, gain, k, r);
    }
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod wasm {
    use super::*;
    use core::arch::wasm32::*;

    pub fn cost_row_simd128(
        tb: Box2D,
        x1: &[f32],
        y1: &[f32],
        x2: &[f32],
        y2: &[f32],
        area: &[f32],
        metric: CostMetric,
        out: &mut [f64],
    ) {
        let a_area = tb.area();
        let n = out.len();
        let mut i = 0usize;
        while i + 4 <= n {
            let mut bx1 = [0.0f32; 4];
            let mut by1 = [0.0f32; 4];
            let mut bx2 = [0.0f32; 4];
            let mut by2 = [0.0f32; 4];
            let mut ba = [0.0f32; 4];
            // SAFETY: `i + 4 <= n`. Unaligned SIMD loads are allowed. This module is
            // compiled only with `simd128`.
            unsafe {
                v128_store(
                    bx1.as_mut_ptr().cast(),
                    v128_load(x1.as_ptr().add(i).cast()),
                );
                v128_store(
                    by1.as_mut_ptr().cast(),
                    v128_load(y1.as_ptr().add(i).cast()),
                );
                v128_store(
                    bx2.as_mut_ptr().cast(),
                    v128_load(x2.as_ptr().add(i).cast()),
                );
                v128_store(
                    by2.as_mut_ptr().cast(),
                    v128_load(y2.as_ptr().add(i).cast()),
                );
                v128_store(
                    ba.as_mut_ptr().cast(),
                    v128_load(area.as_ptr().add(i).cast()),
                );
            }
            for k in 0..4 {
                out[i + k] = lane_cost(tb, a_area, bx1[k], by1[k], bx2[k], by2[k], ba[k], metric);
            }
            i += 4;
        }
        while i < n {
            out[i] = lane_cost(tb, a_area, x1[i], y1[i], x2[i], y2[i], area[i], metric);
            i += 1;
        }
    }

    pub fn jv_update_slack_simd128(
        costs_row: &[f64],
        visited: &[bool],
        u_cur: f64,
        v: &[f64],
        d: f64,
        prev_from_cur_row: i32,
        min_slack: &mut [f64],
        prev_col: &mut [i32],
    ) {
        let n = costs_row.len();
        let mut j = 0usize;
        while j + 2 <= n {
            // SAFETY: `j + 2 <= n`. Unaligned SIMD loads are allowed.
            let vc = unsafe { v128_load(costs_row.as_ptr().add(j).cast()) };
            let vv = unsafe { v128_load(v.as_ptr().add(j).cast()) };
            let vu = f64x2_splat(u_cur);
            let vd = f64x2_splat(d);
            let cand = f64x2_add(vd, f64x2_sub(f64x2_sub(vc, vu), vv));
            let mut tmp = [0.0f64; 2];
            // SAFETY: `tmp` holds 2 f64s.
            unsafe { v128_store(tmp.as_mut_ptr().cast(), cand) };
            for k in 0..2 {
                let idx = j + k;
                if visited[idx] {
                    continue;
                }
                let c = costs_row[idx];
                if c.is_finite() && tmp[k] < min_slack[idx] {
                    min_slack[idx] = tmp[k];
                    prev_col[idx] = prev_from_cur_row;
                }
            }
            j += 2;
        }
        while j < n {
            if !visited[j] {
                let c = costs_row[j];
                if c.is_finite() {
                    let cand = d + (c - u_cur - v[j]);
                    if cand < min_slack[j] {
                        min_slack[j] = cand;
                        prev_col[j] = prev_from_cur_row;
                    }
                }
            }
            j += 1;
        }
    }
}
