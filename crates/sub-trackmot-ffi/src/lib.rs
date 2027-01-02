//! Panic-safe C99 FFI bindings for `SubTrackMOT`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_trackmot_core::{
    solve_rect_jv, validate_jv_inputs, Box2D, CostMetric, Detection, FixedTracker, TrackSnapshot,
    TrackState, TrackerConfig, TrackerMode, MAX_JV_DIM,
};

pub const SUB_TRACKMOT_OK: i32 = 0;
pub const SUB_TRACKMOT_ERR_NULL: i32 = 1;
pub const SUB_TRACKMOT_ERR_ARG: i32 = 2;
pub const SUB_TRACKMOT_ERR_PANIC: i32 = 3;

/// Tracker capacity used by [`SubTrackerHandle`]. Extra detections are ignored.
pub const SUB_TRACKMOT_MAX_DETS: usize = 128;
/// Tracker capacity used by [`SubTrackerHandle`]. Extra output slots are ignored.
pub const SUB_TRACKMOT_MAX_TRACKS: usize = 128;

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").expect("empty"));
}

fn set_error(msg: &str) {
    let cs = CString::new(msg.replace('\0', " "))
        .unwrap_or_else(|_| CString::new("error").expect("valid"));
    LAST_ERROR.with(|slot| *slot.borrow_mut() = cs);
}

fn clear_error() {
    set_error("");
}

fn byte_len_ok<T>(count: usize) -> bool {
    count
        .checked_mul(core::mem::size_of::<T>())
        .is_some_and(|bytes| bytes <= isize::MAX as usize)
}

fn ptr_aligned<T>(p: *const T) -> bool {
    (p as usize).is_multiple_of(core::mem::align_of::<T>())
}

fn ranges_overlap(a: *const u8, a_len: usize, b: *const u8, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a0 = a as usize;
    let b0 = b as usize;
    let Some(a1) = a0.checked_add(a_len) else {
        return true;
    };
    let Some(b1) = b0.checked_add(b_len) else {
        return true;
    };
    a0 < b1 && b0 < a1
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubDetection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub class_id: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SubTrack {
    pub track_id: u64,
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub vx_px_s: f32,
    pub vy_px_s: f32,
    pub score: f32,
    pub class_id: u32,
    pub age_frames: u16,
    pub hits: u16,
    pub time_since_update: u16,
    pub state: u8,
    pub reserved: u8,
}

pub struct SubTrackerHandle(FixedTracker<128, 128>);

#[no_mangle]
pub extern "C" fn sub_trackmot_version() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Return the last error string for this thread.
///
/// The pointer stays valid until the next FFI call on the same thread.
/// The caller must not free it.
#[no_mangle]
pub extern "C" fn sub_trackmot_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn sub_trackmot_new(mode: u8, cost_metric: u8) -> *mut SubTrackerHandle {
    clear_error();
    let (Ok(m), Ok(cm)) = (TrackerMode::from_u8(mode), CostMetric::from_u8(cost_metric)) else {
        set_error("invalid mode or cost_metric");
        return ptr::null_mut();
    };
    if cm == CostMetric::Mahalanobis3d {
        set_error("Mahalanobis3d requires 3D boxes; 2D tracker rejects this metric");
        return ptr::null_mut();
    }
    let cfg = TrackerConfig {
        mode: m,
        cost_metric: cm,
        ..TrackerConfig::default()
    };
    Box::into_raw(Box::new(SubTrackerHandle(FixedTracker::new(cfg))))
}

/// # Safety
///
/// - `h` must be a live handle from [`sub_trackmot_new`].
/// - `dets` must be aligned for [`SubDetection`] and cover `min(det_count, 128)` elements
///   when `det_count > 0`. `det_count * size_of::<SubDetection>()` must be `<= isize::MAX`.
/// - `out_tracks` must be aligned for [`SubTrack`] and cover `min(max_tracks, 128)` elements
///   when `max_tracks > 0`.
/// - `out_count` must be aligned for `usize`.
/// - Input and output buffers must not overlap.
#[no_mangle]
pub unsafe extern "C" fn sub_trackmot_update(
    h: *mut SubTrackerHandle,
    dets: *const SubDetection,
    det_count: usize,
    low_res_frame: u8,
    out_tracks: *mut SubTrack,
    max_tracks: usize,
    out_count: *mut usize,
) -> i32 {
    if h.is_null()
        || out_count.is_null()
        || (det_count > 0 && dets.is_null())
        || (max_tracks > 0 && out_tracks.is_null())
    {
        set_error("null pointer argument");
        return SUB_TRACKMOT_ERR_NULL;
    }
    if !byte_len_ok::<SubDetection>(det_count)
        || !byte_len_ok::<SubTrack>(max_tracks)
        || !ptr_aligned(out_count)
        || (det_count > 0 && !ptr_aligned(dets))
        || (max_tracks > 0 && !ptr_aligned(out_tracks))
    {
        set_error("unaligned pointer or length exceeds isize::MAX");
        return SUB_TRACKMOT_ERR_ARG;
    }
    let det_n = det_count.min(SUB_TRACKMOT_MAX_DETS);
    let out_n = max_tracks.min(SUB_TRACKMOT_MAX_TRACKS);
    let det_bytes = det_n.saturating_mul(core::mem::size_of::<SubDetection>());
    let out_bytes = out_n.saturating_mul(core::mem::size_of::<SubTrack>());
    if ranges_overlap(
        dets as *const u8,
        det_bytes,
        out_tracks as *const u8,
        out_bytes,
    ) {
        set_error("detection and track buffers overlap");
        return SUB_TRACKMOT_ERR_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `h` is non-null and the caller guarantees a live handle.
        let handle = unsafe { &mut *h };
        let det_vec: Vec<Detection> = if det_n == 0 {
            Vec::new()
        } else {
            // SAFETY: `dets` is non-null, aligned, and covers `det_n` elements.
            let ds = unsafe { slice::from_raw_parts(dets, det_n) };
            ds.iter()
                .map(|d| Detection {
                    bbox: Box2D {
                        x1: d.x1,
                        y1: d.y1,
                        x2: d.x2,
                        y2: d.y2,
                    },
                    score: d.score,
                    class_id: d.class_id,
                })
                .collect()
        };
        let mut snaps = vec![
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
            };
            out_n
        ];
        let n = handle.0.update(&det_vec, low_res_frame != 0, &mut snaps);
        if n > 0 {
            for (i, s) in snaps[..n].iter().enumerate() {
                let rec = SubTrack {
                    track_id: s.track_id,
                    x1: s.bbox.x1,
                    y1: s.bbox.y1,
                    x2: s.bbox.x2,
                    y2: s.bbox.y2,
                    vx_px_s: s.vx_px_s,
                    vy_px_s: s.vy_px_s,
                    score: s.score,
                    class_id: s.class_id,
                    age_frames: s.age_frames,
                    hits: s.hits,
                    time_since_update: s.time_since_update,
                    state: s.state as u8,
                    reserved: 0,
                };
                // SAFETY: `out_tracks` is non-null, aligned, and covers `n <= out_n`
                // elements. C output memory may be uninitialized, so write by pointer.
                unsafe { ptr::write(out_tracks.add(i), rec) };
            }
        }
        // SAFETY: `out_count` is non-null and aligned.
        unsafe { *out_count = n };
    }));
    match res {
        Ok(()) => {
            clear_error();
            SUB_TRACKMOT_OK
        }
        Err(_) => {
            set_error("panic caught in sub_trackmot_update");
            SUB_TRACKMOT_ERR_PANIC
        }
    }
}

/// # Safety
/// `h` must be NULL or returned by [`sub_trackmot_new`].
#[no_mangle]
pub unsafe extern "C" fn sub_trackmot_free(h: *mut SubTrackerHandle) {
    if !h.is_null() {
        // SAFETY: caller guarantees `h` came from `sub_trackmot_new` or is NULL.
        unsafe { drop(Box::from_raw(h)) };
    }
}

/// # Safety
///
/// - `costs` must be aligned for `f64` and cover `rows * cols` elements.
/// - `out_row_match` must be aligned for `i32` and cover `rows` elements.
/// - `out_col_match` must be aligned for `i32` and cover `cols` elements.
/// - `out_total_cost` must be aligned for `f64`.
/// - `costs`, `out_row_match`, `out_col_match`, and `out_total_cost` must not overlap.
/// - Byte lengths of every buffer must be `<= isize::MAX`.
/// - `rows` and `cols` must be `<= 4096`.
/// - Match outputs may be uninitialized; this function writes every used slot.
#[no_mangle]
pub unsafe extern "C" fn sub_trackmot_solve_jv(
    costs: *const f64,
    rows: usize,
    cols: usize,
    reject_cost: f64,
    out_row_match: *mut i32,
    out_col_match: *mut i32,
    out_total_cost: *mut f64,
) -> i32 {
    let Some(len) = rows.checked_mul(cols) else {
        set_error("rows * cols overflow");
        return SUB_TRACKMOT_ERR_ARG;
    };
    if rows > MAX_JV_DIM || cols > MAX_JV_DIM {
        set_error("JV dimension exceeds 4096");
        return SUB_TRACKMOT_ERR_ARG;
    }
    if out_total_cost.is_null()
        || (len > 0 && costs.is_null())
        || (rows > 0 && out_row_match.is_null())
        || (cols > 0 && out_col_match.is_null())
    {
        set_error("null pointer argument");
        return SUB_TRACKMOT_ERR_NULL;
    }
    if !byte_len_ok::<f64>(len)
        || !byte_len_ok::<i32>(rows)
        || !byte_len_ok::<i32>(cols)
        || !ptr_aligned(out_total_cost)
        || (len > 0 && !ptr_aligned(costs))
        || (rows > 0 && !ptr_aligned(out_row_match))
        || (cols > 0 && !ptr_aligned(out_col_match))
    {
        set_error("unaligned pointer or length exceeds isize::MAX");
        return SUB_TRACKMOT_ERR_ARG;
    }
    let cost_bytes = len.saturating_mul(core::mem::size_of::<f64>());
    let row_bytes = rows.saturating_mul(core::mem::size_of::<i32>());
    let col_bytes = cols.saturating_mul(core::mem::size_of::<i32>());
    let total_bytes = core::mem::size_of::<f64>();
    if ranges_overlap(
        out_row_match as *const u8,
        row_bytes,
        out_col_match as *const u8,
        col_bytes,
    ) || ranges_overlap(
        costs as *const u8,
        cost_bytes,
        out_row_match as *const u8,
        row_bytes,
    ) || ranges_overlap(
        costs as *const u8,
        cost_bytes,
        out_col_match as *const u8,
        col_bytes,
    ) || ranges_overlap(
        costs as *const u8,
        cost_bytes,
        out_total_cost as *const u8,
        total_bytes,
    ) || ranges_overlap(
        out_row_match as *const u8,
        row_bytes,
        out_total_cost as *const u8,
        total_bytes,
    ) || ranges_overlap(
        out_col_match as *const u8,
        col_bytes,
        out_total_cost as *const u8,
        total_bytes,
    ) {
        set_error("JV input and output buffers overlap");
        return SUB_TRACKMOT_ERR_ARG;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let c_slice = if len == 0 {
            &[]
        } else {
            // SAFETY: `costs` is non-null, aligned, covers `len` elements, and does
            // not overlap the output buffers.
            unsafe { slice::from_raw_parts(costs, len) }
        };
        let mut rm = vec![-1i32; rows];
        let mut cm = vec![-1i32; cols];
        validate_jv_inputs(c_slice, rows, cols, reject_cost, &rm, &cm)?;
        let total = solve_rect_jv(c_slice, rows, cols, reject_cost, &mut rm, &mut cm)?;
        if rows > 0 {
            // SAFETY: `out_row_match` is non-null, aligned, covers `rows` elements,
            // and does not overlap the other buffers. C memory may be uninitialized.
            unsafe { ptr::copy_nonoverlapping(rm.as_ptr(), out_row_match, rows) };
        }
        if cols > 0 {
            // SAFETY: `out_col_match` is non-null, aligned, covers `cols` elements,
            // and does not overlap the other buffers. C memory may be uninitialized.
            unsafe { ptr::copy_nonoverlapping(cm.as_ptr(), out_col_match, cols) };
        }
        // SAFETY: `out_total_cost` is non-null, aligned, and does not overlap.
        unsafe { ptr::write(out_total_cost, total) };
        Ok::<(), sub_trackmot_core::TrackError>(())
    }));
    match res {
        Ok(Ok(())) => {
            clear_error();
            SUB_TRACKMOT_OK
        }
        Ok(Err(e)) => {
            set_error(&e.to_string());
            SUB_TRACKMOT_ERR_ARG
        }
        Err(_) => {
            set_error("panic caught in sub_trackmot_solve_jv");
            SUB_TRACKMOT_ERR_PANIC
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_match_buffers_are_rejected() {
        let costs = [0.2f64, 0.9, 0.8, 0.1, 0.9, 0.9];
        let mut both = [-1i32; 5];
        let mut total = 0.0f64;
        let rc = unsafe {
            sub_trackmot_solve_jv(
                costs.as_ptr(),
                2,
                3,
                0.5,
                both.as_mut_ptr(),
                both.as_mut_ptr().add(1),
                &mut total,
            )
        };
        assert_eq!(rc, SUB_TRACKMOT_ERR_ARG);
    }

    #[test]
    fn unaligned_cost_pointer_is_rejected() {
        let mut raw = [0u8; 64];
        let costs = raw.as_mut_ptr().wrapping_add(1) as *const f64;
        let mut rm = [-1i32; 2];
        let mut cm = [-1i32; 3];
        let mut total = 0.0f64;
        let rc = unsafe {
            sub_trackmot_solve_jv(
                costs,
                2,
                3,
                0.5,
                rm.as_mut_ptr(),
                cm.as_mut_ptr(),
                &mut total,
            )
        };
        assert_eq!(rc, SUB_TRACKMOT_ERR_ARG);
    }

    #[test]
    fn mahalanobis_metric_is_rejected_at_new() {
        let h = sub_trackmot_new(0, 3);
        assert!(h.is_null());
    }

    #[test]
    fn cost_buffer_overlap_with_row_match_is_rejected() {
        let mut buf = [0u8; 64];
        let costs = buf.as_ptr() as *const f64;
        let mut total = 0.0f64;
        let rc = unsafe {
            sub_trackmot_solve_jv(
                costs,
                2,
                3,
                0.5,
                buf.as_mut_ptr() as *mut i32,
                buf.as_mut_ptr().add(16) as *mut i32,
                &mut total,
            )
        };
        assert_eq!(rc, SUB_TRACKMOT_ERR_ARG);
    }

    #[test]
    fn cost_buffer_overlap_with_col_match_is_rejected() {
        let mut buf = [0u8; 64];
        let costs = buf.as_ptr() as *const f64;
        let mut rm = [-1i32; 2];
        let mut total = 0.0f64;
        let rc = unsafe {
            sub_trackmot_solve_jv(
                costs,
                2,
                3,
                0.5,
                rm.as_mut_ptr(),
                buf.as_mut_ptr() as *mut i32,
                &mut total,
            )
        };
        assert_eq!(rc, SUB_TRACKMOT_ERR_ARG);
    }

    #[test]
    fn uninitialized_match_outputs_are_written() {
        let costs = [0.2f64, 0.9, 0.8, 0.1, 0.9, 0.9];
        let mut rm = [core::mem::MaybeUninit::<i32>::uninit(); 2];
        let mut cm = [core::mem::MaybeUninit::<i32>::uninit(); 3];
        let mut total = core::mem::MaybeUninit::<f64>::uninit();
        let rc = unsafe {
            sub_trackmot_solve_jv(
                costs.as_ptr(),
                2,
                3,
                0.5,
                rm.as_mut_ptr().cast::<i32>(),
                cm.as_mut_ptr().cast::<i32>(),
                total.as_mut_ptr(),
            )
        };
        assert_eq!(rc, SUB_TRACKMOT_OK);
        let rm0 = unsafe { rm[0].assume_init() };
        let rm1 = unsafe { rm[1].assume_init() };
        let total = unsafe { total.assume_init() };
        assert_eq!(rm0, -1);
        assert_eq!(rm1, 0);
        assert!((total - 0.6).abs() < 1e-9);
    }
}
