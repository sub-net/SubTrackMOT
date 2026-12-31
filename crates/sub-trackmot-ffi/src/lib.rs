//! Panic-safe C99 FFI bindings for `SubTrackMOT`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_trackmot_core::{
    solve_rect_jv, Box2D, CostMetric, Detection, FixedTracker, TrackSnapshot, TrackState,
    TrackerConfig, TrackerMode,
};

pub const SUB_TRACKMOT_OK: i32 = 0;
pub const SUB_TRACKMOT_ERR_NULL: i32 = 1;
pub const SUB_TRACKMOT_ERR_ARG: i32 = 2;
pub const SUB_TRACKMOT_ERR_PANIC: i32 = 3;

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

#[no_mangle]
pub extern "C" fn sub_trackmot_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn sub_trackmot_new(mode: u8, cost_metric: u8) -> *mut SubTrackerHandle {
    let (Ok(m), Ok(cm)) = (TrackerMode::from_u8(mode), CostMetric::from_u8(cost_metric)) else {
        set_error("invalid mode or cost_metric");
        return ptr::null_mut();
    };
    let cfg = TrackerConfig {
        mode: m,
        cost_metric: cm,
        ..TrackerConfig::default()
    };
    Box::into_raw(Box::new(SubTrackerHandle(FixedTracker::new(cfg))))
}

/// # Safety
/// Pointer parameters must be valid for the specified counts (`dets` may be NULL when `det_count == 0`).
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
    let res = catch_unwind(AssertUnwindSafe(|| {
        let handle = unsafe { &mut *h };
        let det_vec: Vec<Detection> = if det_count == 0 {
            Vec::new()
        } else {
            let ds = unsafe { slice::from_raw_parts(dets, det_count) };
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
            max_tracks
        ];
        let n = handle.0.update(&det_vec, low_res_frame != 0, &mut snaps);
        if n > 0 {
            let out_slice = unsafe { slice::from_raw_parts_mut(out_tracks, n) };
            for (dst, s) in out_slice.iter_mut().zip(&snaps[..n]) {
                *dst = SubTrack {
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
            }
        }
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
        unsafe { drop(Box::from_raw(h)) };
    }
}

/// # Safety
/// Buffer pointers must cover `rows * cols`, `rows`, and `cols` elements respectively.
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
    if out_total_cost.is_null()
        || (len > 0 && costs.is_null())
        || (rows > 0 && out_row_match.is_null())
        || (cols > 0 && out_col_match.is_null())
    {
        set_error("null pointer argument");
        return SUB_TRACKMOT_ERR_NULL;
    }
    let res = catch_unwind(AssertUnwindSafe(|| {
        let c_slice = if len == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(costs, len) }
        };
        let rm = if rows == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(out_row_match, rows) }
        };
        let cm = if cols == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(out_col_match, cols) }
        };
        let total = solve_rect_jv(c_slice, rows, cols, reject_cost, rm, cm)?;
        unsafe { *out_total_cost = total };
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
