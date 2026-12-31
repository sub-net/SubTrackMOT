//! WebAssembly (`wasm-bindgen`) bindings for `SubTrackMOT`.

use js_sys::Int32Array;
use sub_trackmot_core::{
    solve_rect_jv, Box2D, CostMetric, Detection, FixedTracker, TrackSnapshot, TrackState,
    TrackerConfig, TrackerMode,
};
use wasm_bindgen::prelude::*;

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
    pub fn update_flat(
        &mut self,
        _ts_us: f64,
        flat_dets: &[f32],
        low_res_frame: bool,
    ) -> Result<String, JsValue> {
        if !flat_dets.len().is_multiple_of(6) {
            return Err(JsValue::from_str(
                "flat_dets length must be a multiple of 6",
            ));
        }
        let mut dets = Vec::with_capacity(flat_dets.len() / 6);
        for c in flat_dets.chunks_exact(6) {
            dets.push(Detection {
                bbox: Box2D {
                    x1: c[0],
                    y1: c[1],
                    x2: c[2],
                    y2: c[3],
                },
                score: c[4],
                class_id: c[5].max(0.0) as u32,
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
        let n = self.inner.update(&dets, low_res_frame, &mut snaps);
        let mut out = String::from("[");
        for (i, s) in snaps[..n].iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"id\":{},\"x1\":{:.2},\"y1\":{:.2},\"x2\":{:.2},\"y2\":{:.2},\"score\":{:.3},\"state\":{}}}",
                s.track_id, s.bbox.x1, s.bbox.y1, s.bbox.x2, s.bbox.y2, s.score, s.state as u8
            ));
        }
        out.push(']');
        Ok(out)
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
    let mut rm = vec![-1i32; r];
    let mut cm = vec![-1i32; c];
    solve_rect_jv(costs, r, c, reject_cost, &mut rm, &mut cm)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(Int32Array::from(rm.as_slice()))
}
