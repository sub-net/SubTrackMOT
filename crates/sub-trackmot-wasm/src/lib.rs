//! WebAssembly (`wasm-bindgen`) bindings for `SubTrackMOT`.

use js_sys::Int32Array;
use sub_trackmot_core::{
    solve_rect_jv, Box2D, CostMetric, Detection, FixedTracker, TrackSnapshot, TrackState,
    TrackerConfig, TrackerMode, MAX_JV_DIM,
};
use wasm_bindgen::prelude::*;

/// Maximum detections accepted in one WASM update (`128 * 6` floats).
const MAX_WASM_DETS: usize = 128;

/// Stateful multi-object tracker wrapper for browser WASM execution.
#[wasm_bindgen]
pub struct TrackerWasm {
    inner: FixedTracker<128, 128>,
}

#[wasm_bindgen]
impl TrackerWasm {
    /// Construct a new tracker for the given numeric `mode` and `cost_metric` tags.
    #[wasm_bindgen(constructor)]
    pub fn new(mode: u8, cost_metric: u8) -> Result<TrackerWasm, JsValue> {
        let m = TrackerMode::from_u8(mode).map_err(|e| JsValue::from_str(&e.to_string()))?;
        let cm = CostMetric::from_u8(cost_metric).map_err(|e| JsValue::from_str(&e.to_string()))?;
        if cm == CostMetric::Mahalanobis3d {
            return Err(JsValue::from_str(
                "Mahalanobis3d requires 3D boxes; 2D tracker rejects this metric",
            ));
        }
        Ok(Self {
            inner: FixedTracker::new(TrackerConfig {
                mode: m,
                cost_metric: cm,
                ..TrackerConfig::default()
            }),
        })
    }

    /// Update tracker from flat detection tuples `[x1, y1, x2, y2, score, class_id, ...]`
    /// and return active tracks as a compact JSON array string.
    ///
    /// `ts_us` is the frame timestamp in microseconds. Velocity uses the delta from the
    /// previous timestamp.
    pub fn update_flat(
        &mut self,
        ts_us: f64,
        flat_dets: &[f32],
        low_res_frame: bool,
    ) -> Result<String, JsValue> {
        if !flat_dets.len().is_multiple_of(6) {
            return Err(JsValue::from_str(
                "flat_dets length must be a multiple of 6",
            ));
        }
        let n_dets = flat_dets.len() / 6;
        if n_dets > MAX_WASM_DETS {
            return Err(JsValue::from_str("detection count exceeds 128"));
        }
        if !ts_us.is_finite() || ts_us < 0.0 {
            return Err(JsValue::from_str(
                "timestamp must be a finite non-negative value",
            ));
        }
        let mut dets = Vec::with_capacity(n_dets);
        for c in flat_dets.as_chunks::<6>().0 {
            let Some(class_id) = class_id_from_f32(c[5]) else {
                return Err(JsValue::from_str(
                    "class_id must be a finite non-negative value",
                ));
            };
            dets.push(Detection {
                bbox: Box2D {
                    x1: c[0],
                    y1: c[1],
                    x2: c[2],
                    y2: c[3],
                },
                score: c[4],
                class_id,
            });
        }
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
            128
        ];
        let ts = ts_us as u64;
        let n = self.inner.update_at(&dets, ts, low_res_frame, &mut snaps);
        let mut out = String::from("[");
        for (i, s) in snaps[..n].iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            if !s.bbox.x1.is_finite()
                || !s.bbox.y1.is_finite()
                || !s.bbox.x2.is_finite()
                || !s.bbox.y2.is_finite()
                || !s.score.is_finite()
            {
                return Err(JsValue::from_str("tracker produced a non-finite snapshot"));
            }
            out.push_str(&format!(
                "{{\"id\":{},\"x1\":{:.2},\"y1\":{:.2},\"x2\":{:.2},\"y2\":{:.2},\"score\":{:.3},\"vx\":{:.3},\"vy\":{:.3},\"state\":{}}}",
                s.track_id,
                s.bbox.x1,
                s.bbox.y1,
                s.bbox.x2,
                s.bbox.y2,
                s.score,
                s.vx_px_s,
                s.vy_px_s,
                s.state as u8
            ));
        }
        out.push(']');
        Ok(out)
    }
}

/// Parse a WASM `class_id` float. Compare in `f64` so `4294967296` cannot pass
/// after `u32::MAX as f32` rounds up, then saturate on the `u32` cast.
fn class_id_from_f32(val: f32) -> Option<u32> {
    if !val.is_finite() || val < 0.0 || (val as f64) > (u32::MAX as f64) {
        None
    } else {
        Some(val as u32)
    }
}

/// Solve rectangular linear assignment with implicit rejection and return `row_match` (`Int32Array`).
#[wasm_bindgen]
pub fn solve_rect_jv_f64(
    costs: &[f64],
    rows: u32,
    cols: u32,
    reject_cost: f64,
) -> Result<Int32Array, JsValue> {
    let r = rows as usize;
    let c = cols as usize;
    if r > MAX_JV_DIM || c > MAX_JV_DIM {
        return Err(JsValue::from_str("JV dimension exceeds 4096"));
    }
    let need = r
        .checked_mul(c)
        .ok_or_else(|| JsValue::from_str("rows * cols overflow"))?;
    if costs.len() < need {
        return Err(JsValue::from_str("cost buffer shorter than rows * cols"));
    }
    let mut rm = vec![-1i32; r];
    let mut cm = vec![-1i32; c];
    solve_rect_jv(costs, r, c, reject_cost, &mut rm, &mut cm)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(Int32Array::from(rm.as_slice()))
}

#[cfg(test)]
mod tests {
    use super::class_id_from_f32;

    #[test]
    fn class_id_rejects_u32_overflow_after_f32_round() {
        assert_eq!(class_id_from_f32(0.0), Some(0));
        assert_eq!(class_id_from_f32(7.0), Some(7));
        assert_eq!(class_id_from_f32(4_294_967_040.0), Some(4_294_967_040));
        assert_eq!(class_id_from_f32(4_294_967_296.0), None);
        assert_eq!(class_id_from_f32(-1.0), None);
        assert_eq!(class_id_from_f32(f32::NAN), None);
        assert_eq!(class_id_from_f32(f32::INFINITY), None);
    }
}
