//! Portable SIMD primitives with zero-`unsafe` scalar fallbacks.
//!
//! When `--features simd` is disabled, this module is not compiled and the crate
//! stays under `#![forbid(unsafe_code)]`.
//! When `--features simd` is enabled:
//! - `x86_64` + `std`: runtime dispatch across AVX-512, GFNI, AVX2, SSE4.2, SSE4.1, SSE2
//! - `x86_64` + `no_std`: compile-time `target_feature`, gated on `sse2` so
//!   soft-float `x86_64-unknown-none` still builds
//! - `aarch64`: runtime NEON detection under `std`, compile-time otherwise
//! - `wasm32`: `simd128` when that feature is enabled
//!
//! Every kernel stays bit-exact with the scalar reference.

#![allow(dead_code)]
#![allow(clippy::missing_safety_doc)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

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
    #[cfg(all(target_arch = "aarch64", any(feature = "std", target_feature = "neon")))]
    {
        if detect_cost_backend() == SimdBackend::Neon {
            "neon"
        } else {
            "scalar"
        }
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        "wasm-simd128"
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", any(feature = "std", target_feature = "neon")),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        "scalar"
    }
}

#[inline]
fn has_avx512() -> bool {
    // AVX-512 kernels use BW/VL ops (JV masked stores, 256-bit mask compares).
    // Compile-time `avx512f` alone is not enough.
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "sse2",
        feature = "std"
    ))]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "avx512f",
        target_feature = "avx512bw",
        target_feature = "avx512vl",
        not(feature = "std")
    ))]
    {
        true
    }
    #[cfg(not(any(
        all(
            feature = "simd",
            target_arch = "x86_64",
            target_feature = "sse2",
            feature = "std"
        ),
        all(
            feature = "simd",
            target_arch = "x86_64",
            target_feature = "avx512f",
            target_feature = "avx512bw",
            target_feature = "avx512vl",
            not(feature = "std")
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum SimdBackend {
    Scalar,
    Sse2,
    Avx2,
    Avx512,
    Neon,
    Wasm,
}

pub(crate) fn avx512_available() -> bool {
    detect_cost_backend() == SimdBackend::Avx512
}

fn detect_cost_backend() -> SimdBackend {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        static CACHE: AtomicU8 = AtomicU8::new(0);
        match CACHE.load(Ordering::Relaxed) {
            1 => SimdBackend::Sse2,
            2 => SimdBackend::Avx2,
            3 => SimdBackend::Avx512,
            _ => {
                let b = if has_avx512() {
                    SimdBackend::Avx512
                } else if has_avx2() {
                    SimdBackend::Avx2
                } else {
                    SimdBackend::Sse2
                };
                CACHE.store(
                    match b {
                        SimdBackend::Sse2 => 1,
                        SimdBackend::Avx2 => 2,
                        SimdBackend::Avx512 => 3,
                        _ => 1,
                    },
                    Ordering::Relaxed,
                );
                b
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", any(feature = "std", target_feature = "neon")))]
    {
        #[cfg(feature = "std")]
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return SimdBackend::Scalar;
        }
        SimdBackend::Neon
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    {
        SimdBackend::Wasm
    }
    #[cfg(not(any(
        all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", any(feature = "std", target_feature = "neon")),
        all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        SimdBackend::Scalar
    }
}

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
fn bounded(b: Box2D) -> bool {
    // All differences and centre sums are <= 2e18 in magnitude. Even
    // the sum of two squared differences fits comfortably in f32. NaNs
    // and infinities fail this bound too. Use the original scalar f64
    // fallback logic outside it, without duplicating geometry per vector.
    b.x1.abs() <= 1e18 && b.x2.abs() <= 1e18 && b.y1.abs() <= 1e18 && b.y2.abs() <= 1e18
}

#[inline]
fn metric_cost_scalar(tb: Box2D, db: Box2D, metric: CostMetric) -> f64 {
    match metric {
        CostMetric::IoU | CostMetric::Mahalanobis3d => (1.0 - iou(tb, db)) as f64,
        CostMetric::GIoU => (0.5 * (1.0 - giou(tb, db))) as f64,
        CostMetric::DIoU => (0.5 * (1.0 - diou(tb, db))) as f64,
    }
}

fn cost_matrix_scalar(tracks: &[Box2D], dets: &[Box2D], metric: CostMetric, out_costs: &mut [f64]) {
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
    #[cfg(all(target_arch = "aarch64", any(feature = "std", target_feature = "neon")))]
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
    let backend = detect_cost_backend();
    if backend == SimdBackend::Scalar || cols < 4 {
        cost_matrix_scalar(tracks, dets, metric, out_costs);
        return Ok(());
    }

    let mut x1 = [0.0f32; SOA_PACK];
    let mut y1 = [0.0f32; SOA_PACK];
    let mut x2 = [0.0f32; SOA_PACK];
    let mut y2 = [0.0f32; SOA_PACK];
    let mut area = [0.0f32; SOA_PACK];
    for (block, pack) in dets.chunks(SOA_PACK).enumerate() {
        let start = block * SOA_PACK;
        let n = pack.len();
        let mut safe_pack = true;
        for (i, &d) in pack.iter().enumerate() {
            safe_pack &= bounded(d);
            x1[i] = d.x1;
            y1[i] = d.y1;
            x2[i] = d.x2;
            y2[i] = d.y2;
            area[i] = d.area();
        }
        // Short rows can still use the narrower kernels. SSE4.2 CPUs
        // share the SSE2 float arithmetic, including the scalar tail.
        let kernel = match backend {
            SimdBackend::Avx512 if (8..16).contains(&n) && has_avx2() => SimdBackend::Avx2,
            SimdBackend::Avx512 | SimdBackend::Avx2 if n < 8 => SimdBackend::Sse2,
            _ => backend,
        };
        for (&tb, row) in tracks.iter().zip(out_costs[..need].chunks_exact_mut(cols)) {
            let out = &mut row[start..start + n];
            if !safe_pack || !bounded(tb) {
                for (value, &db) in out.iter_mut().zip(pack) {
                    *value = metric_cost_scalar(tb, db, metric);
                }
                continue;
            }
            cost_row_with_backend(
                kernel,
                tb,
                &x1[..n],
                &y1[..n],
                &x2[..n],
                &y2[..n],
                &area[..n],
                metric,
                out,
            );
        }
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

fn cost_row_with_backend(
    backend: SimdBackend,
    tb: Box2D,
    x1: &[f32],
    y1: &[f32],
    x2: &[f32],
    y2: &[f32],
    area: &[f32],
    metric: CostMetric,
    out: &mut [f64],
) {
    assert_eq!(x1.len(), out.len());
    assert_eq!(y1.len(), out.len());
    assert_eq!(x2.len(), out.len());
    assert_eq!(y2.len(), out.len());
    assert_eq!(area.len(), out.len());
    let width = match backend {
        SimdBackend::Avx512 => 16,
        SimdBackend::Avx2 => 8,
        _ => 4,
    };
    if out.len() < width {
        return cost_row_scalar(tb, x1, y1, x2, y2, metric, out);
    }
    match backend {
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        SimdBackend::Avx512 => {
            // SAFETY: AVX-512F+BW+VL detected at runtime, or compiled in on `no_std`. Slices share `out.len()`.
            unsafe {
                x86::cost_row_avx512(tb, x1, y1, x2, y2, area, metric, out);
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        SimdBackend::Avx2 => {
            // SAFETY: AVX2 detected or compiled in. Slices share `out.len()`.
            unsafe {
                x86::cost_row_avx2(tb, x1, y1, x2, y2, area, metric, out);
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        SimdBackend::Sse2 => {
            // SAFETY: `sse2` is enabled at compile time. Slices share `out.len()`.
            unsafe {
                x86::cost_row_sse(tb, x1, y1, x2, y2, area, metric, out);
            }
        }
        #[cfg(all(target_arch = "aarch64", any(feature = "std", target_feature = "neon")))]
        SimdBackend::Neon => {
            // SAFETY: NEON detected or compiled in. Slices share `out.len()`.
            unsafe {
                neon::cost_row_neon(tb, x1, y1, x2, y2, area, metric, out);
            }
        }
        #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
        SimdBackend::Wasm => {
            wasm::cost_row_simd128(tb, x1, y1, x2, y2, area, metric, out);
        }
        _ => {
            cost_row_scalar(tb, x1, y1, x2, y2, metric, out);
        }
    }
}

fn assert_jv_slack_lens(
    costs_row: &[f64],
    visited: &[bool],
    v: &[f64],
    min_slack: &[f64],
    prev_col: &[i32],
) {
    assert_eq!(costs_row.len(), visited.len());
    assert_eq!(costs_row.len(), v.len());
    assert_eq!(costs_row.len(), min_slack.len());
    assert_eq!(costs_row.len(), prev_col.len());
}

/// Update JV min-slack values for one expand step. First-index ties stay scalar-stable.
#[inline(always)]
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
    assert_jv_slack_lens(costs_row, visited, v, min_slack, prev_col);
    match detect_cost_backend() {
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        SimdBackend::Avx512 => {
            // SAFETY: AVX-512 detected. All slices have equal length.
            unsafe {
                x86::jv_update_slack_avx512::<false>(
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
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        SimdBackend::Avx2 => {
            // SAFETY: AVX2 detected. All slices have equal length.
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
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        SimdBackend::Sse2 => {
            // SAFETY: SSE2 compiled in. All slices have equal length.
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
        #[cfg(all(target_arch = "aarch64", any(feature = "std", target_feature = "neon")))]
        SimdBackend::Neon => {
            // SAFETY: NEON detected or compiled in. All slices have equal length.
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
        SimdBackend::Wasm => {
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
        _ => {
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
    assert_jv_slack_lens(costs_row, visited, v, min_slack, prev_col);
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
#[inline(always)]
pub fn jv_argmin_slack(min_slack: &[f64], visited: &[bool]) -> (Option<usize>, f64) {
    assert_eq!(min_slack.len(), visited.len());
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
    assert_eq!(gain.len(), 7);
    assert!(k < 7);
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
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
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

// A partial tail overlaps the last full vector. Each lane writes a
// deterministic result independent of the previous contents of the row.
#[inline]
fn vector_offsets<const LANES: usize>(len: usize) -> impl Iterator<Item = usize> {
    assert!(len >= LANES);
    (0..len)
        .step_by(LANES)
        .map(move |start| start.min(len - LANES))
}

// Cost kernels evaluate IoU/GIoU/DIoU with SIMD arithmetic across lanes, then
// convert each `f32` metric to the same `f64` cost as the scalar path.

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) use x86::{invalid_costs, jv_update_slack_avx512, row_minimum};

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
    unsafe fn crc32c_fold128(a: __m128i, b: __m128i, keys: __m128i) -> __m128i {
        let t1 = _mm_clmulepi64_si128(a, keys, 0x00);
        let t2 = _mm_clmulepi64_si128(a, keys, 0x11);
        _mm_xor_si128(_mm_xor_si128(b, t1), t2)
    }

    #[target_feature(enable = "sse4.2,pclmulqdq")]
    unsafe fn crc32c_finish_pclmul(x: __m128i, tail: &[u8]) -> u32 {
        let mut lanes = [0u64; 2];
        // SAFETY: `lanes` holds two `u64` values.
        unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast(), x) };
        let mut crc = 0u32;
        crc = _mm_crc32_u64(crc as u64, lanes[0]) as u32;
        crc = _mm_crc32_u64(crc as u64, lanes[1]) as u32;
        for &b in tail {
            crc = _mm_crc32_u8(crc, b);
        }
        !crc
    }

    #[target_feature(enable = "sse4.2,pclmulqdq")]
    pub unsafe fn crc32c_pclmul(data: &[u8]) -> u32 {
        // Fold 16-byte windows with PCLMULQDQ, then reduce the 128-bit state
        // with the CRC32 instruction. The PCLMUL result is the returned CRC.
        if data.len() < 16 {
            return unsafe { crc32c_sse42(data) };
        }
        let k_fold1 = _mm_set_epi64x(0x493c_7d27, 0xf20c_0dfe);
        let k_fold4 = _mm_set_epi64x(0x9e4a_ddf8, 0x740e_ef02);
        // SAFETY: first 16 bytes exist. Unaligned loads are allowed.
        let mut x = unsafe { _mm_loadu_si128(data.as_ptr().cast()) };
        x = _mm_xor_si128(x, _mm_cvtsi32_si128(!0i32));
        let mut i = 16usize;
        if data.len() >= 64 {
            // SAFETY: four 16-byte windows exist.
            let mut x1 = unsafe { _mm_loadu_si128(data.as_ptr().add(16).cast()) };
            let mut x2 = unsafe { _mm_loadu_si128(data.as_ptr().add(32).cast()) };
            let mut x3 = unsafe { _mm_loadu_si128(data.as_ptr().add(48).cast()) };
            i = 64;
            while i + 64 <= data.len() {
                // SAFETY: 64-byte window is in-bounds.
                unsafe {
                    x = crc32c_fold128(x, _mm_loadu_si128(data.as_ptr().add(i).cast()), k_fold4);
                    x1 = crc32c_fold128(
                        x1,
                        _mm_loadu_si128(data.as_ptr().add(i + 16).cast()),
                        k_fold4,
                    );
                    x2 = crc32c_fold128(
                        x2,
                        _mm_loadu_si128(data.as_ptr().add(i + 32).cast()),
                        k_fold4,
                    );
                    x3 = crc32c_fold128(
                        x3,
                        _mm_loadu_si128(data.as_ptr().add(i + 48).cast()),
                        k_fold4,
                    );
                }
                i += 64;
            }
            x = unsafe { crc32c_fold128(x, x1, k_fold1) };
            x = unsafe { crc32c_fold128(x, x2, k_fold1) };
            x = unsafe { crc32c_fold128(x, x3, k_fold1) };
        }
        while i + 16 <= data.len() {
            // SAFETY: 16-byte window is in-bounds.
            unsafe {
                x = crc32c_fold128(x, _mm_loadu_si128(data.as_ptr().add(i).cast()), k_fold1);
            }
            i += 16;
        }
        unsafe { crc32c_finish_pclmul(x, &data[i..]) }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn iou_sse(
        ax1: __m128,
        ay1: __m128,
        ax2: __m128,
        ay2: __m128,
        a_area: __m128,
        bx1: __m128,
        by1: __m128,
        bx2: __m128,
        by2: __m128,
        b_area: __m128,
    ) -> __m128 {
        let ix1 = _mm_max_ps(ax1, bx1);
        let iy1 = _mm_max_ps(ay1, by1);
        let ix2 = _mm_min_ps(ax2, bx2);
        let iy2 = _mm_min_ps(ay2, by2);
        let zero = _mm_setzero_ps();
        let iw = _mm_max_ps(_mm_sub_ps(ix2, ix1), zero);
        let ih = _mm_max_ps(_mm_sub_ps(iy2, iy1), zero);
        let inter = _mm_mul_ps(iw, ih);
        let union = _mm_add_ps(_mm_sub_ps(a_area, inter), b_area);
        let small = _mm_cmple_ps(union, _mm_set1_ps(1e-12));
        let ratio = _mm_div_ps(inter, union);
        let clamped = _mm_min_ps(_mm_max_ps(ratio, zero), _mm_set1_ps(1.0));
        _mm_or_ps(_mm_and_ps(small, zero), _mm_andnot_ps(small, clamped))
    }

    #[target_feature(enable = "sse2")]
    unsafe fn metric_sse(
        tb: Box2D,
        a_area: f32,
        bx1: __m128,
        by1: __m128,
        bx2: __m128,
        by2: __m128,
        b_area: __m128,
        metric: CostMetric,
    ) -> __m128 {
        let ax1 = _mm_set1_ps(tb.x1);
        let ay1 = _mm_set1_ps(tb.y1);
        let ax2 = _mm_set1_ps(tb.x2);
        let ay2 = _mm_set1_ps(tb.y2);
        let aa = _mm_set1_ps(a_area);
        let base = unsafe { iou_sse(ax1, ay1, ax2, ay2, aa, bx1, by1, bx2, by2, b_area) };
        match metric {
            CostMetric::IoU | CostMetric::Mahalanobis3d => base,
            CostMetric::GIoU => {
                let ix1 = _mm_max_ps(ax1, bx1);
                let iy1 = _mm_max_ps(ay1, by1);
                let ix2 = _mm_min_ps(ax2, bx2);
                let iy2 = _mm_min_ps(ay2, by2);
                let zero = _mm_setzero_ps();
                let inter = _mm_mul_ps(
                    _mm_max_ps(_mm_sub_ps(ix2, ix1), zero),
                    _mm_max_ps(_mm_sub_ps(iy2, iy1), zero),
                );
                let union = _mm_add_ps(_mm_sub_ps(aa, inter), b_area);
                let c_area = _mm_mul_ps(
                    _mm_max_ps(_mm_sub_ps(_mm_max_ps(ax2, bx2), _mm_min_ps(ax1, bx1)), zero),
                    _mm_max_ps(_mm_sub_ps(_mm_max_ps(ay2, by2), _mm_min_ps(ay1, by1)), zero),
                );
                let usable = _mm_and_ps(
                    _mm_cmpgt_ps(c_area, _mm_set1_ps(1e-12)),
                    _mm_cmple_ps(c_area, _mm_set1_ps(f32::MAX)),
                );
                let giou = _mm_sub_ps(base, _mm_div_ps(_mm_sub_ps(c_area, union), c_area));
                let clamped = _mm_min_ps(_mm_max_ps(giou, _mm_set1_ps(-1.0)), _mm_set1_ps(1.0));
                let disjoint = _mm_or_ps(_mm_cmplt_ps(ix2, ix1), _mm_cmplt_ps(iy2, iy1));
                let fallback = _mm_or_ps(
                    _mm_and_ps(disjoint, _mm_set1_ps(-1.0)),
                    _mm_andnot_ps(disjoint, base),
                );
                _mm_or_ps(_mm_and_ps(usable, clamped), _mm_andnot_ps(usable, fallback))
            }
            CostMetric::DIoU => {
                let acx = _mm_mul_ps(_mm_set1_ps(0.5), _mm_add_ps(ax1, ax2));
                let acy = _mm_mul_ps(_mm_set1_ps(0.5), _mm_add_ps(ay1, ay2));
                let bcx = _mm_mul_ps(_mm_set1_ps(0.5), _mm_add_ps(bx1, bx2));
                let bcy = _mm_mul_ps(_mm_set1_ps(0.5), _mm_add_ps(by1, by2));
                let dx = _mm_sub_ps(acx, bcx);
                let dy = _mm_sub_ps(acy, bcy);
                let rho2 = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                let zero = _mm_setzero_ps();
                let cw = _mm_max_ps(_mm_sub_ps(_mm_max_ps(ax2, bx2), _mm_min_ps(ax1, bx1)), zero);
                let ch = _mm_max_ps(_mm_sub_ps(_mm_max_ps(ay2, by2), _mm_min_ps(ay1, by1)), zero);
                let c2 = _mm_add_ps(_mm_mul_ps(cw, cw), _mm_mul_ps(ch, ch));
                let usable = _mm_and_ps(
                    _mm_and_ps(
                        _mm_cmpgt_ps(c2, _mm_set1_ps(1e-12)),
                        _mm_cmple_ps(c2, _mm_set1_ps(f32::MAX)),
                    ),
                    _mm_cmple_ps(rho2, _mm_set1_ps(f32::MAX)),
                );
                let diou = _mm_sub_ps(base, _mm_div_ps(rho2, c2));
                let clamped = _mm_min_ps(_mm_max_ps(diou, _mm_set1_ps(-1.0)), _mm_set1_ps(1.0));
                _mm_or_ps(_mm_and_ps(usable, clamped), _mm_andnot_ps(usable, base))
            }
        }
    }

    #[target_feature(enable = "sse2")]
    unsafe fn store_cost4(metric_v: __m128, metric: CostMetric, out: &mut [f64], i: usize) {
        let one = _mm_set1_ps(1.0);
        let cost = match metric {
            CostMetric::IoU | CostMetric::Mahalanobis3d => _mm_sub_ps(one, metric_v),
            CostMetric::GIoU | CostMetric::DIoU => {
                _mm_mul_ps(_mm_set1_ps(0.5), _mm_sub_ps(one, metric_v))
            }
        };
        let lo = _mm_cvtps_pd(cost);
        let hi = _mm_cvtps_pd(_mm_movehl_ps(cost, cost));
        // SAFETY: caller guarantees `i + 4 <= out.len()`.
        unsafe {
            _mm_storeu_pd(out.as_mut_ptr().add(i), lo);
            _mm_storeu_pd(out.as_mut_ptr().add(i + 2), hi);
        }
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
        for i in vector_offsets::<4>(n) {
            // SAFETY: `i + 4 <= n` and every SoA slice has length `n`.
            unsafe {
                let bx1 = _mm_loadu_ps(x1.as_ptr().add(i));
                let by1 = _mm_loadu_ps(y1.as_ptr().add(i));
                let bx2 = _mm_loadu_ps(x2.as_ptr().add(i));
                let by2 = _mm_loadu_ps(y2.as_ptr().add(i));
                let ba = _mm_loadu_ps(area.as_ptr().add(i));
                let m = metric_sse(tb, a_area, bx1, by1, bx2, by2, ba, metric);
                store_cost4(m, metric, out, i);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn iou_avx2(
        ax1: __m256,
        ay1: __m256,
        ax2: __m256,
        ay2: __m256,
        a_area: __m256,
        bx1: __m256,
        by1: __m256,
        bx2: __m256,
        by2: __m256,
        b_area: __m256,
    ) -> __m256 {
        let ix1 = _mm256_max_ps(ax1, bx1);
        let iy1 = _mm256_max_ps(ay1, by1);
        let ix2 = _mm256_min_ps(ax2, bx2);
        let iy2 = _mm256_min_ps(ay2, by2);
        let zero = _mm256_setzero_ps();
        let inter = _mm256_mul_ps(
            _mm256_max_ps(_mm256_sub_ps(ix2, ix1), zero),
            _mm256_max_ps(_mm256_sub_ps(iy2, iy1), zero),
        );
        let union = _mm256_add_ps(_mm256_sub_ps(a_area, inter), b_area);
        let small = _mm256_cmp_ps(union, _mm256_set1_ps(1e-12), _CMP_LE_OS);
        let ratio = _mm256_div_ps(inter, union);
        let clamped = _mm256_min_ps(_mm256_max_ps(ratio, zero), _mm256_set1_ps(1.0));
        _mm256_or_ps(_mm256_and_ps(small, zero), _mm256_andnot_ps(small, clamped))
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
        let ax1 = _mm256_set1_ps(tb.x1);
        let ay1 = _mm256_set1_ps(tb.y1);
        let ax2 = _mm256_set1_ps(tb.x2);
        let ay2 = _mm256_set1_ps(tb.y2);
        let aa = _mm256_set1_ps(a_area);
        for i in vector_offsets::<8>(n) {
            // SAFETY: `i + 8 <= n` and every SoA slice has length `n`.
            unsafe {
                let bx1 = _mm256_loadu_ps(x1.as_ptr().add(i));
                let by1 = _mm256_loadu_ps(y1.as_ptr().add(i));
                let bx2 = _mm256_loadu_ps(x2.as_ptr().add(i));
                let by2 = _mm256_loadu_ps(y2.as_ptr().add(i));
                let ba = _mm256_loadu_ps(area.as_ptr().add(i));
                let base = iou_avx2(ax1, ay1, ax2, ay2, aa, bx1, by1, bx2, by2, ba);
                let m = match metric {
                    CostMetric::IoU | CostMetric::Mahalanobis3d => base,
                    CostMetric::GIoU => {
                        let ix1 = _mm256_max_ps(ax1, bx1);
                        let iy1 = _mm256_max_ps(ay1, by1);
                        let ix2 = _mm256_min_ps(ax2, bx2);
                        let iy2 = _mm256_min_ps(ay2, by2);
                        let zero = _mm256_setzero_ps();
                        let inter = _mm256_mul_ps(
                            _mm256_max_ps(_mm256_sub_ps(ix2, ix1), zero),
                            _mm256_max_ps(_mm256_sub_ps(iy2, iy1), zero),
                        );
                        let union = _mm256_add_ps(_mm256_sub_ps(aa, inter), ba);
                        let c_area = _mm256_mul_ps(
                            _mm256_max_ps(
                                _mm256_sub_ps(_mm256_max_ps(ax2, bx2), _mm256_min_ps(ax1, bx1)),
                                zero,
                            ),
                            _mm256_max_ps(
                                _mm256_sub_ps(_mm256_max_ps(ay2, by2), _mm256_min_ps(ay1, by1)),
                                zero,
                            ),
                        );
                        let usable = _mm256_and_ps(
                            _mm256_cmp_ps(c_area, _mm256_set1_ps(1e-12), _CMP_GT_OS),
                            _mm256_cmp_ps(c_area, _mm256_set1_ps(f32::MAX), _CMP_LE_OS),
                        );
                        let giou = _mm256_sub_ps(
                            base,
                            _mm256_div_ps(_mm256_sub_ps(c_area, union), c_area),
                        );
                        let clamped = _mm256_min_ps(
                            _mm256_max_ps(giou, _mm256_set1_ps(-1.0)),
                            _mm256_set1_ps(1.0),
                        );
                        let disjoint = _mm256_or_ps(
                            _mm256_cmp_ps(ix2, ix1, _CMP_LT_OS),
                            _mm256_cmp_ps(iy2, iy1, _CMP_LT_OS),
                        );
                        let fallback = _mm256_or_ps(
                            _mm256_and_ps(disjoint, _mm256_set1_ps(-1.0)),
                            _mm256_andnot_ps(disjoint, base),
                        );
                        _mm256_or_ps(
                            _mm256_and_ps(usable, clamped),
                            _mm256_andnot_ps(usable, fallback),
                        )
                    }
                    CostMetric::DIoU => {
                        let acx = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_add_ps(ax1, ax2));
                        let acy = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_add_ps(ay1, ay2));
                        let bcx = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_add_ps(bx1, bx2));
                        let bcy = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_add_ps(by1, by2));
                        let dx = _mm256_sub_ps(acx, bcx);
                        let dy = _mm256_sub_ps(acy, bcy);
                        let rho2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
                        let zero = _mm256_setzero_ps();
                        let cw = _mm256_max_ps(
                            _mm256_sub_ps(_mm256_max_ps(ax2, bx2), _mm256_min_ps(ax1, bx1)),
                            zero,
                        );
                        let ch = _mm256_max_ps(
                            _mm256_sub_ps(_mm256_max_ps(ay2, by2), _mm256_min_ps(ay1, by1)),
                            zero,
                        );
                        let c2 = _mm256_add_ps(_mm256_mul_ps(cw, cw), _mm256_mul_ps(ch, ch));
                        let usable = _mm256_and_ps(
                            _mm256_and_ps(
                                _mm256_cmp_ps(c2, _mm256_set1_ps(1e-12), _CMP_GT_OS),
                                _mm256_cmp_ps(c2, _mm256_set1_ps(f32::MAX), _CMP_LE_OS),
                            ),
                            _mm256_cmp_ps(rho2, _mm256_set1_ps(f32::MAX), _CMP_LE_OS),
                        );
                        let diou = _mm256_sub_ps(base, _mm256_div_ps(rho2, c2));
                        let clamped = _mm256_min_ps(
                            _mm256_max_ps(diou, _mm256_set1_ps(-1.0)),
                            _mm256_set1_ps(1.0),
                        );
                        _mm256_or_ps(
                            _mm256_and_ps(usable, clamped),
                            _mm256_andnot_ps(usable, base),
                        )
                    }
                };
                let one = _mm256_set1_ps(1.0);
                let cost = match metric {
                    CostMetric::IoU | CostMetric::Mahalanobis3d => _mm256_sub_ps(one, m),
                    CostMetric::GIoU | CostMetric::DIoU => {
                        _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_sub_ps(one, m))
                    }
                };
                let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(cost));
                let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(cost, 1));
                _mm256_storeu_pd(out.as_mut_ptr().add(i), lo);
                _mm256_storeu_pd(out.as_mut_ptr().add(i + 4), hi);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
        let ax1 = _mm512_set1_ps(tb.x1);
        let ay1 = _mm512_set1_ps(tb.y1);
        let ax2 = _mm512_set1_ps(tb.x2);
        let ay2 = _mm512_set1_ps(tb.y2);
        let aa = _mm512_set1_ps(a_area);
        for i in vector_offsets::<16>(n) {
            // SAFETY: `i + 16 <= n` and every SoA slice has length `n`.
            unsafe {
                let bx1 = _mm512_loadu_ps(x1.as_ptr().add(i));
                let by1 = _mm512_loadu_ps(y1.as_ptr().add(i));
                let bx2 = _mm512_loadu_ps(x2.as_ptr().add(i));
                let by2 = _mm512_loadu_ps(y2.as_ptr().add(i));
                let ba = _mm512_loadu_ps(area.as_ptr().add(i));
                let zero = _mm512_setzero_ps();
                let inter = _mm512_mul_ps(
                    _mm512_max_ps(
                        _mm512_sub_ps(_mm512_min_ps(ax2, bx2), _mm512_max_ps(ax1, bx1)),
                        zero,
                    ),
                    _mm512_max_ps(
                        _mm512_sub_ps(_mm512_min_ps(ay2, by2), _mm512_max_ps(ay1, by1)),
                        zero,
                    ),
                );
                let union = _mm512_add_ps(_mm512_sub_ps(aa, inter), ba);
                let small = _mm512_cmp_ps_mask(union, _mm512_set1_ps(1e-12), _CMP_LE_OS);
                let ratio = _mm512_div_ps(inter, union);
                let clamped = _mm512_min_ps(_mm512_max_ps(ratio, zero), _mm512_set1_ps(1.0));
                let base = _mm512_mask_blend_ps(small, clamped, zero);
                let m = match metric {
                    CostMetric::IoU | CostMetric::Mahalanobis3d => base,
                    CostMetric::GIoU => {
                        let ix1 = _mm512_max_ps(ax1, bx1);
                        let iy1 = _mm512_max_ps(ay1, by1);
                        let ix2 = _mm512_min_ps(ax2, bx2);
                        let iy2 = _mm512_min_ps(ay2, by2);
                        let c_area = _mm512_mul_ps(
                            _mm512_max_ps(
                                _mm512_sub_ps(_mm512_max_ps(ax2, bx2), _mm512_min_ps(ax1, bx1)),
                                zero,
                            ),
                            _mm512_max_ps(
                                _mm512_sub_ps(_mm512_max_ps(ay2, by2), _mm512_min_ps(ay1, by1)),
                                zero,
                            ),
                        );
                        let usable = _mm512_cmp_ps_mask(c_area, _mm512_set1_ps(1e-12), _CMP_GT_OS)
                            & _mm512_cmp_ps_mask(c_area, _mm512_set1_ps(f32::MAX), _CMP_LE_OS);
                        let giou = _mm512_sub_ps(
                            base,
                            _mm512_div_ps(_mm512_sub_ps(c_area, union), c_area),
                        );
                        let gclamped = _mm512_min_ps(
                            _mm512_max_ps(giou, _mm512_set1_ps(-1.0)),
                            _mm512_set1_ps(1.0),
                        );
                        let disjoint = _mm512_cmp_ps_mask(ix2, ix1, _CMP_LT_OS)
                            | _mm512_cmp_ps_mask(iy2, iy1, _CMP_LT_OS);
                        let fallback = _mm512_mask_blend_ps(disjoint, base, _mm512_set1_ps(-1.0));
                        _mm512_mask_blend_ps(usable, fallback, gclamped)
                    }
                    CostMetric::DIoU => {
                        let acx = _mm512_mul_ps(_mm512_set1_ps(0.5), _mm512_add_ps(ax1, ax2));
                        let acy = _mm512_mul_ps(_mm512_set1_ps(0.5), _mm512_add_ps(ay1, ay2));
                        let bcx = _mm512_mul_ps(_mm512_set1_ps(0.5), _mm512_add_ps(bx1, bx2));
                        let bcy = _mm512_mul_ps(_mm512_set1_ps(0.5), _mm512_add_ps(by1, by2));
                        let dx = _mm512_sub_ps(acx, bcx);
                        let dy = _mm512_sub_ps(acy, bcy);
                        let rho2 = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
                        let cw = _mm512_max_ps(
                            _mm512_sub_ps(_mm512_max_ps(ax2, bx2), _mm512_min_ps(ax1, bx1)),
                            zero,
                        );
                        let ch = _mm512_max_ps(
                            _mm512_sub_ps(_mm512_max_ps(ay2, by2), _mm512_min_ps(ay1, by1)),
                            zero,
                        );
                        let c2 = _mm512_add_ps(_mm512_mul_ps(cw, cw), _mm512_mul_ps(ch, ch));
                        let usable = _mm512_cmp_ps_mask(c2, _mm512_set1_ps(1e-12), _CMP_GT_OS)
                            & _mm512_cmp_ps_mask(c2, _mm512_set1_ps(f32::MAX), _CMP_LE_OS)
                            & _mm512_cmp_ps_mask(rho2, _mm512_set1_ps(f32::MAX), _CMP_LE_OS);
                        let diou = _mm512_sub_ps(base, _mm512_div_ps(rho2, c2));
                        let dclamped = _mm512_min_ps(
                            _mm512_max_ps(diou, _mm512_set1_ps(-1.0)),
                            _mm512_set1_ps(1.0),
                        );
                        _mm512_mask_blend_ps(usable, base, dclamped)
                    }
                };
                let one = _mm512_set1_ps(1.0);
                let cost = match metric {
                    CostMetric::IoU | CostMetric::Mahalanobis3d => _mm512_sub_ps(one, m),
                    CostMetric::GIoU | CostMetric::DIoU => {
                        _mm512_mul_ps(_mm512_set1_ps(0.5), _mm512_sub_ps(one, m))
                    }
                };
                let mut lanes = [0.0f32; 16];
                _mm512_storeu_ps(lanes.as_mut_ptr(), cost);
                let lo = _mm512_cvtps_pd(_mm256_loadu_ps(lanes.as_ptr()));
                let hi = _mm512_cvtps_pd(_mm256_loadu_ps(lanes.as_ptr().add(8)));
                _mm512_storeu_pd(out.as_mut_ptr().add(i), lo);
                _mm512_storeu_pd(out.as_mut_ptr().add(i + 8), hi);
            }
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(crate) unsafe fn invalid_costs(costs: &[f64]) -> bool {
        let (chunks, tail) = costs.as_chunks::<8>();
        let limit = _mm512_set1_pd(crate::MAX_JV_ABS_COST);
        let inf = _mm512_set1_pd(f64::INFINITY);
        let mut invalid = 0;
        for chunk in chunks {
            // SAFETY: exactly eight values, no alignment required.
            let vals = _mm512_abs_pd(unsafe { _mm512_loadu_pd(chunk.as_ptr()) });
            invalid |= _mm512_cmp_pd_mask(vals, limit, _CMP_GT_OQ)
                & _mm512_cmp_pd_mask(vals, inf, _CMP_LT_OQ);
        }
        invalid != 0
            || tail
                .iter()
                .any(|c| c.is_finite() && c.abs() > crate::MAX_JV_ABS_COST)
    }

    // Reduce values first, then scan equality masks in increasing order.
    // Reducing lane indices alone would break ties across vector boundaries.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn first_equal<const SKIP_VISITED: bool>(
        values: &[f64],
        visited: &[bool],
        best: f64,
    ) -> Option<usize> {
        let target = _mm512_set1_pd(best);
        let mut j = 0;
        while j + 8 <= values.len() {
            // SAFETY: a full block remains. If requested, visited has one byte per value.
            unsafe {
                let chunk = _mm512_loadu_pd(values.as_ptr().add(j));
                let mut hits = _mm512_cmp_pd_mask(chunk, target, _CMP_EQ_OQ);
                if SKIP_VISITED {
                    let vis = _mm_loadl_epi64(visited.as_ptr().add(j).cast());
                    hits &= _mm_cmpeq_epi8_mask(vis, _mm_setzero_si128()) as u8;
                }
                if hits != 0 {
                    return Some(j + hits.trailing_zeros() as usize);
                }
            }
            j += 8;
        }
        (j..values.len()).find(|&i| values[i] == best && (!SKIP_VISITED || !visited[i]))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(crate) unsafe fn row_minimum(row: &[f64], reject: f64) -> (Option<usize>, f64) {
        let mut minima = _mm512_set1_pd(reject);
        let (chunks, tail) = row.as_chunks::<8>();
        for chunk in chunks {
            // SAFETY: a full eight-element array, no alignment required.
            let vals = unsafe { _mm512_loadu_pd(chunk.as_ptr()) };
            // Ordered comparison excludes both -infinity and NaN.
            let valid = _mm512_cmp_pd_mask(vals, _mm512_set1_pd(f64::NEG_INFINITY), _CMP_GT_OQ);
            minima = _mm512_mask_min_pd(minima, valid, vals, minima);
        }
        let mut best = _mm512_reduce_min_pd(minima);
        for &c in tail {
            if c.is_finite() && c < best {
                best = c;
            }
        }
        if best < reject {
            // SAFETY: no visited mask is used.
            let col = unsafe { first_equal::<false>(row, &[], best) };
            (col, best)
        } else {
            (None, reject)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn jv_update_slack_avx512<const PICK: bool>(
        costs_row: &[f64],
        visited: &[bool],
        u_cur: f64,
        v: &[f64],
        d: f64,
        prev_from_cur_row: i32,
        min_slack: &mut [f64],
        prev_col: &mut [i32],
    ) -> (Option<usize>, f64) {
        let mut minima = _mm512_set1_pd(f64::INFINITY);
        let n = costs_row.len();
        let mut j = 0usize;
        let vu = _mm512_set1_pd(u_cur);
        let vd = _mm512_set1_pd(d);
        let exp_all = _mm512_set1_epi64(0x7ff0_0000_0000_0000u64 as i64);
        let prevv = _mm256_set1_epi32(prev_from_cur_row);
        while j + 8 <= n {
            // SAFETY: `j + 8 <= n`. Unaligned loads are allowed.
            unsafe {
                let vc = _mm512_loadu_pd(costs_row.as_ptr().add(j));
                let vv = _mm512_loadu_pd(v.as_ptr().add(j));
                let cand = _mm512_add_pd(vd, _mm512_sub_pd(_mm512_sub_pd(vc, vu), vv));
                let ms = _mm512_loadu_pd(min_slack.as_ptr().add(j));
                let bits = _mm512_castpd_si512(vc);
                let exp = _mm512_and_si512(bits, exp_all);
                let finite = _mm512_cmpneq_epi64_mask(exp, exp_all);
                let vis = _mm_loadl_epi64(visited.as_ptr().add(j).cast());
                let unvisited = _mm_cmpeq_epi8_mask(vis, _mm_setzero_si128()) as u8;
                let better = _mm512_cmp_pd_mask(cand, ms, _CMP_LT_OQ);
                let mask = finite & unvisited & better;
                if PICK {
                    let next = _mm512_mask_mov_pd(ms, mask, cand);
                    minima = _mm512_mask_min_pd(minima, unvisited, next, minima);
                }
                _mm512_mask_storeu_pd(min_slack.as_mut_ptr().add(j), mask, cand);
                _mm256_mask_storeu_epi32(prev_col.as_mut_ptr().add(j), mask, prevv);
            }
            j += 8;
        }
        let tail = j;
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
        if PICK {
            let mut best = _mm512_reduce_min_pd(minima);
            for j in tail..n {
                if !visited[j] && min_slack[j] < best {
                    best = min_slack[j];
                }
            }
            if best < f64::INFINITY {
                // SAFETY: caller provides equal-length slack and visited slices.
                return (
                    unsafe { first_equal::<true>(min_slack, visited, best) },
                    best,
                );
            }
        }
        (None, f64::INFINITY)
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

#[cfg(all(target_arch = "aarch64", any(feature = "std", target_feature = "neon")))]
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

    #[target_feature(enable = "neon")]
    unsafe fn iou_neon(
        ax1: float32x4_t,
        ay1: float32x4_t,
        ax2: float32x4_t,
        ay2: float32x4_t,
        a_area: float32x4_t,
        bx1: float32x4_t,
        by1: float32x4_t,
        bx2: float32x4_t,
        by2: float32x4_t,
        b_area: float32x4_t,
    ) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let inter = vmulq_f32(
            vmaxq_f32(vsubq_f32(vminq_f32(ax2, bx2), vmaxq_f32(ax1, bx1)), zero),
            vmaxq_f32(vsubq_f32(vminq_f32(ay2, by2), vmaxq_f32(ay1, by1)), zero),
        );
        let union = vaddq_f32(vsubq_f32(a_area, inter), b_area);
        let small = vcleq_f32(union, vdupq_n_f32(1e-12));
        let ratio = vdivq_f32(inter, union);
        let clamped = vminq_f32(vmaxq_f32(ratio, zero), vdupq_n_f32(1.0));
        vbslq_f32(small, zero, clamped)
    }

    #[target_feature(enable = "neon")]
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
        let ax1 = vdupq_n_f32(tb.x1);
        let ay1 = vdupq_n_f32(tb.y1);
        let ax2 = vdupq_n_f32(tb.x2);
        let ay2 = vdupq_n_f32(tb.y2);
        let aa = vdupq_n_f32(a_area);
        for i in vector_offsets::<4>(n) {
            // SAFETY: `i + 4 <= n`. Unaligned NEON loads are allowed.
            unsafe {
                let bx1 = vld1q_f32(x1.as_ptr().add(i));
                let by1 = vld1q_f32(y1.as_ptr().add(i));
                let bx2 = vld1q_f32(x2.as_ptr().add(i));
                let by2 = vld1q_f32(y2.as_ptr().add(i));
                let ba = vld1q_f32(area.as_ptr().add(i));
                let base = iou_neon(ax1, ay1, ax2, ay2, aa, bx1, by1, bx2, by2, ba);
                let m = match metric {
                    CostMetric::IoU | CostMetric::Mahalanobis3d => base,
                    CostMetric::GIoU => {
                        let ix1 = vmaxq_f32(ax1, bx1);
                        let iy1 = vmaxq_f32(ay1, by1);
                        let ix2 = vminq_f32(ax2, bx2);
                        let iy2 = vminq_f32(ay2, by2);
                        let zero = vdupq_n_f32(0.0);
                        let inter = vmulq_f32(
                            vmaxq_f32(vsubq_f32(ix2, ix1), zero),
                            vmaxq_f32(vsubq_f32(iy2, iy1), zero),
                        );
                        let union = vaddq_f32(vsubq_f32(aa, inter), ba);
                        let c_area = vmulq_f32(
                            vmaxq_f32(vsubq_f32(vmaxq_f32(ax2, bx2), vminq_f32(ax1, bx1)), zero),
                            vmaxq_f32(vsubq_f32(vmaxq_f32(ay2, by2), vminq_f32(ay1, by1)), zero),
                        );
                        let usable = vandq_u32(
                            vcgtq_f32(c_area, vdupq_n_f32(1e-12)),
                            vcleq_f32(c_area, vdupq_n_f32(f32::MAX)),
                        );
                        let giou = vsubq_f32(base, vdivq_f32(vsubq_f32(c_area, union), c_area));
                        let clamped =
                            vminq_f32(vmaxq_f32(giou, vdupq_n_f32(-1.0)), vdupq_n_f32(1.0));
                        let disjoint = vorrq_u32(vcltq_f32(ix2, ix1), vcltq_f32(iy2, iy1));
                        let fallback = vbslq_f32(disjoint, vdupq_n_f32(-1.0), base);
                        vbslq_f32(usable, clamped, fallback)
                    }
                    CostMetric::DIoU => {
                        let half = vdupq_n_f32(0.5);
                        let acx = vmulq_f32(half, vaddq_f32(ax1, ax2));
                        let acy = vmulq_f32(half, vaddq_f32(ay1, ay2));
                        let bcx = vmulq_f32(half, vaddq_f32(bx1, bx2));
                        let bcy = vmulq_f32(half, vaddq_f32(by1, by2));
                        let dx = vsubq_f32(acx, bcx);
                        let dy = vsubq_f32(acy, bcy);
                        let rho2 = vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy));
                        let zero = vdupq_n_f32(0.0);
                        let cw =
                            vmaxq_f32(vsubq_f32(vmaxq_f32(ax2, bx2), vminq_f32(ax1, bx1)), zero);
                        let ch =
                            vmaxq_f32(vsubq_f32(vmaxq_f32(ay2, by2), vminq_f32(ay1, by1)), zero);
                        let c2 = vaddq_f32(vmulq_f32(cw, cw), vmulq_f32(ch, ch));
                        let usable = vandq_u32(
                            vandq_u32(
                                vcgtq_f32(c2, vdupq_n_f32(1e-12)),
                                vcleq_f32(c2, vdupq_n_f32(f32::MAX)),
                            ),
                            vcleq_f32(rho2, vdupq_n_f32(f32::MAX)),
                        );
                        let diou = vsubq_f32(base, vdivq_f32(rho2, c2));
                        let clamped =
                            vminq_f32(vmaxq_f32(diou, vdupq_n_f32(-1.0)), vdupq_n_f32(1.0));
                        vbslq_f32(usable, clamped, base)
                    }
                };
                let one = vdupq_n_f32(1.0);
                let cost = match metric {
                    CostMetric::IoU | CostMetric::Mahalanobis3d => vsubq_f32(one, m),
                    CostMetric::GIoU | CostMetric::DIoU => {
                        vmulq_f32(vdupq_n_f32(0.5), vsubq_f32(one, m))
                    }
                };
                let mut lanes = [0.0f32; 4];
                vst1q_f32(lanes.as_mut_ptr(), cost);
                out[i] = lanes[0] as f64;
                out[i + 1] = lanes[1] as f64;
                out[i + 2] = lanes[2] as f64;
                out[i + 3] = lanes[3] as f64;
            }
        }
    }

    #[target_feature(enable = "neon")]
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
        let ax1 = f32x4_splat(tb.x1);
        let ay1 = f32x4_splat(tb.y1);
        let ax2 = f32x4_splat(tb.x2);
        let ay2 = f32x4_splat(tb.y2);
        let aa = f32x4_splat(a_area);
        for i in vector_offsets::<4>(n) {
            // SAFETY: `i + 4 <= n`. Unaligned SIMD loads are allowed.
            let (bx1, by1, bx2, by2, ba) = unsafe {
                (
                    v128_load(x1.as_ptr().add(i).cast()),
                    v128_load(y1.as_ptr().add(i).cast()),
                    v128_load(x2.as_ptr().add(i).cast()),
                    v128_load(y2.as_ptr().add(i).cast()),
                    v128_load(area.as_ptr().add(i).cast()),
                )
            };
            let zero = f32x4_splat(0.0);
            let inter = f32x4_mul(
                f32x4_max(f32x4_sub(f32x4_min(ax2, bx2), f32x4_max(ax1, bx1)), zero),
                f32x4_max(f32x4_sub(f32x4_min(ay2, by2), f32x4_max(ay1, by1)), zero),
            );
            let union = f32x4_add(f32x4_sub(aa, inter), ba);
            let small = f32x4_le(union, f32x4_splat(1e-12));
            let ratio = f32x4_div(inter, union);
            let clamped = f32x4_min(f32x4_max(ratio, zero), f32x4_splat(1.0));
            let base = v128_bitselect(zero, clamped, small);
            let m = match metric {
                CostMetric::IoU | CostMetric::Mahalanobis3d => base,
                CostMetric::GIoU => {
                    let ix1 = f32x4_max(ax1, bx1);
                    let iy1 = f32x4_max(ay1, by1);
                    let ix2 = f32x4_min(ax2, bx2);
                    let iy2 = f32x4_min(ay2, by2);
                    let c_area = f32x4_mul(
                        f32x4_max(f32x4_sub(f32x4_max(ax2, bx2), f32x4_min(ax1, bx1)), zero),
                        f32x4_max(f32x4_sub(f32x4_max(ay2, by2), f32x4_min(ay1, by1)), zero),
                    );
                    let usable = v128_and(
                        f32x4_gt(c_area, f32x4_splat(1e-12)),
                        f32x4_le(c_area, f32x4_splat(f32::MAX)),
                    );
                    let giou = f32x4_sub(base, f32x4_div(f32x4_sub(c_area, union), c_area));
                    let gclamped = f32x4_min(f32x4_max(giou, f32x4_splat(-1.0)), f32x4_splat(1.0));
                    let disjoint = v128_or(f32x4_lt(ix2, ix1), f32x4_lt(iy2, iy1));
                    let fallback = v128_bitselect(f32x4_splat(-1.0), base, disjoint);
                    v128_bitselect(gclamped, fallback, usable)
                }
                CostMetric::DIoU => {
                    let half = f32x4_splat(0.5);
                    let dx = f32x4_sub(
                        f32x4_mul(half, f32x4_add(ax1, ax2)),
                        f32x4_mul(half, f32x4_add(bx1, bx2)),
                    );
                    let dy = f32x4_sub(
                        f32x4_mul(half, f32x4_add(ay1, ay2)),
                        f32x4_mul(half, f32x4_add(by1, by2)),
                    );
                    let rho2 = f32x4_add(f32x4_mul(dx, dx), f32x4_mul(dy, dy));
                    let cw = f32x4_max(f32x4_sub(f32x4_max(ax2, bx2), f32x4_min(ax1, bx1)), zero);
                    let ch = f32x4_max(f32x4_sub(f32x4_max(ay2, by2), f32x4_min(ay1, by1)), zero);
                    let c2 = f32x4_add(f32x4_mul(cw, cw), f32x4_mul(ch, ch));
                    let usable = v128_and(
                        v128_and(
                            f32x4_gt(c2, f32x4_splat(1e-12)),
                            f32x4_le(c2, f32x4_splat(f32::MAX)),
                        ),
                        f32x4_le(rho2, f32x4_splat(f32::MAX)),
                    );
                    let diou = f32x4_sub(base, f32x4_div(rho2, c2));
                    let dclamped = f32x4_min(f32x4_max(diou, f32x4_splat(-1.0)), f32x4_splat(1.0));
                    v128_bitselect(dclamped, base, usable)
                }
            };
            let one = f32x4_splat(1.0);
            let cost = match metric {
                CostMetric::IoU | CostMetric::Mahalanobis3d => f32x4_sub(one, m),
                CostMetric::GIoU | CostMetric::DIoU => {
                    f32x4_mul(f32x4_splat(0.5), f32x4_sub(one, m))
                }
            };
            let mut lanes = [0.0f32; 4];
            // SAFETY: `lanes` holds 4 f32s.
            unsafe { v128_store(lanes.as_mut_ptr().cast(), cost) };
            out[i] = lanes[0] as f64;
            out[i + 1] = lanes[1] as f64;
            out[i + 2] = lanes[2] as f64;
            out[i + 3] = lanes[3] as f64;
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
