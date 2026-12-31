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
        format_snapshots_json(&snaps[..n]).map_err(JsValue::from_str)
    }
}

/// Return `true` when every exported snapshot float is finite.
fn snapshot_floats_are_finite(s: &TrackSnapshot) -> bool {
    s.bbox.x1.is_finite()
        && s.bbox.y1.is_finite()
        && s.bbox.x2.is_finite()
        && s.bbox.y2.is_finite()
        && s.score.is_finite()
        && s.vx_px_s.is_finite()
        && s.vy_px_s.is_finite()
}

/// Format active snapshots as a compact JSON array with round-trip `f32` numbers.
fn format_snapshots_json(snaps: &[TrackSnapshot]) -> Result<String, &'static str> {
    let mut out = String::from("[");
    for (i, s) in snaps.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if !snapshot_floats_are_finite(s) {
            return Err("tracker produced a non-finite snapshot");
        }
        out.push_str(&format!(
            "{{\"id\":{},\"x1\":{},\"y1\":{},\"x2\":{},\"y2\":{},\"score\":{},\"vx\":{},\"vy\":{},\"state\":{}}}",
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
    use super::{class_id_from_f32, format_snapshots_json};
    use sub_trackmot_core::{Box2D, TrackSnapshot, TrackState};

    fn json_f32_field(json: &str, key: &str) -> f32 {
        let needle = format!("\"{key}\":");
        let start = json.find(&needle).expect("missing JSON field") + needle.len();
        let rest = &json[start..];
        let end = rest.find([',', '}']).expect("unterminated JSON field");
        rest[..end].parse::<f32>().expect("JSON field is not f32")
    }

    fn thin_snapshot(x1: f32, y1: f32, x2: f32, y2: f32) -> TrackSnapshot {
        TrackSnapshot {
            track_id: 1,
            bbox: Box2D { x1, y1, x2, y2 },
            vx_px_s: 0.0,
            vy_px_s: 0.0,
            score: 0.9,
            class_id: 0,
            age_frames: 1,
            hits: 1,
            time_since_update: 0,
            state: TrackState::Tentative,
        }
    }

    fn assert_round_trip_positive_extent(x1: f32, y1: f32, x2: f32, y2: f32) {
        let snap = thin_snapshot(x1, y1, x2, y2);
        let json = format_snapshots_json(&[snap]).expect("finite snapshot formats");
        let px1 = json_f32_field(&json, "x1");
        let py1 = json_f32_field(&json, "y1");
        let px2 = json_f32_field(&json, "x2");
        let py2 = json_f32_field(&json, "y2");
        assert_eq!(px1.to_bits(), x1.to_bits());
        assert_eq!(py1.to_bits(), y1.to_bits());
        assert_eq!(px2.to_bits(), x2.to_bits());
        assert_eq!(py2.to_bits(), y2.to_bits());
        assert!(px2 > px1 && py2 > py1, "collapsed JSON box {json}");
        assert_eq!(json_f32_field(&json, "score").to_bits(), 0.9f32.to_bits());
        assert_eq!(json_f32_field(&json, "vx").to_bits(), 0.0f32.to_bits());
        assert_eq!(json_f32_field(&json, "vy").to_bits(), 0.0f32.to_bits());
    }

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

    #[test]
    fn snapshot_json_round_trips_thin_width_box() {
        assert_round_trip_positive_extent(0.0, 0.0, 0.0049, 60.0);
    }

    #[test]
    fn snapshot_json_round_trips_one_ulp_horizontal_box() {
        let x2 = f32::from_bits(3000.0f32.to_bits() + 1);
        assert_round_trip_positive_extent(3000.0, 0.0, x2, 1.0);
    }

    #[test]
    fn snapshot_json_round_trips_one_ulp_vertical_box() {
        let y2 = f32::from_bits(3000.0f32.to_bits() + 1);
        assert_round_trip_positive_extent(0.0, 3000.0, 1.0, y2);
    }

    #[test]
    fn snapshot_json_rejects_non_finite_velocity() {
        let mut snap = thin_snapshot(0.0, 0.0, 1.0, 1.0);
        snap.vx_px_s = f32::NAN;
        assert_eq!(
            format_snapshots_json(&[snap]),
            Err("tracker produced a non-finite snapshot")
        );
        snap.vx_px_s = 0.0;
        snap.vy_px_s = f32::INFINITY;
        assert_eq!(
            format_snapshots_json(&[snap]),
            Err("tracker produced a non-finite snapshot")
        );
    }
}
