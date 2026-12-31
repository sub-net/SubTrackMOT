//! Zero-allocation fixed-capacity multi-object tracker supporting `ByteTrack`,
//! `OC-SORT`, `ByteTraX`, and `MR2-ByteTrack` rescoring.

use crate::cost::{compute_cost_matrix_into, Box2D};
use crate::format::{CostMetric, TrackState, TrackerMode};
use crate::jv::JvWorkspace;
use crate::kalman::{ocm_direction_cost, KalmanBox};

/// Input detection fed to [`FixedTracker::update`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Detection {
    pub bbox: Box2D,
    pub score: f32,
    pub class_id: u32,
}

/// Output track snapshot returned by [`FixedTracker::active_tracks`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackSnapshot {
    pub track_id: u64,
    pub bbox: Box2D,
    pub vx_px_s: f32,
    pub vy_px_s: f32,
    pub score: f32,
    pub class_id: u32,
    pub age_frames: u16,
    pub hits: u16,
    pub time_since_update: u16,
    pub state: TrackState,
}

/// Configurable association thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackerConfig {
    pub mode: TrackerMode,
    pub cost_metric: CostMetric,
    /// High-confidence detection split (`ByteTrack`).
    pub high_thresh: f32,
    /// Low-confidence detection recovery floor (`ByteTrack`).
    pub low_thresh: f32,
    /// Maximum matching cost (`1 - IoU`) before implicit rejection.
    pub match_cost_thresh: f64,
    /// Unified threshold used by `ByteTraX`.
    pub bytetrax_unified_thresh: f64,
    /// Minimum score required to spawn a new track (`ByteTraX` / `ByteTrack`).
    pub init_score_thresh: f32,
    /// Consecutive hits required to mark a track `Confirmed`.
    pub min_init_hits: u16,
    /// Frames a lost track stays eligible for re-association before removal.
    pub max_lost_frames: u16,
    /// Direction consistency weight for `OC-SORT` OCM term.
    pub ocm_weight: f64,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            mode: TrackerMode::ByteTrack,
            cost_metric: CostMetric::IoU,
            high_thresh: 0.5,
            low_thresh: 0.1,
            match_cost_thresh: 0.8,
            bytetrax_unified_thresh: 0.72,
            init_score_thresh: 0.6,
            min_init_hits: 2,
            max_lost_frames: 30,
            ocm_weight: 0.15,
        }
    }
}

/// Probability union confidence rescoring rule (`MR2-ByteTrack`).
#[inline]
pub fn mr2_rescore_union(s_prev: f32, s_curr: f32) -> f32 {
    let a = s_prev.clamp(0.0, 1.0);
    let b = s_curr.clamp(0.0, 1.0);
    1.0 - (1.0 - a) * (1.0 - b)
}

#[derive(Clone, Copy)]
struct InternalTrack {
    active: bool,
    track_id: u64,
    kf: KalmanBox,
    last_obs: Box2D,
    last_dir: (f64, f64),
    score: f32,
    class_id: u32,
    age_frames: u16,
    hits: u16,
    time_since_update: u16,
    state: TrackState,
}

impl InternalTrack {
    const fn empty() -> Self {
        Self {
            active: false,
            track_id: 0,
            kf: KalmanBox {
                x: [0.0; 7],
                p: [[0.0; 7]; 7],
            },
            last_obs: Box2D {
                x1: 0.0,
                y1: 0.0,
                x2: 0.0,
                y2: 0.0,
            },
            last_dir: (0.0, 0.0),
            score: 0.0,
            class_id: 0,
            age_frames: 0,
            hits: 0,
            time_since_update: 0,
            state: TrackState::Removed,
        }
    }
}

/// Zero-allocation fixed-capacity multi-object tracker.
pub struct FixedTracker<const MAX_TRACKS: usize, const MAX_DETS: usize> {
    pub config: TrackerConfig,
    tracks: [InternalTrack; MAX_TRACKS],
    next_id: u64,
    jv: JvWorkspace<MAX_TRACKS, MAX_DETS>,
}

impl<const MAX_TRACKS: usize, const MAX_DETS: usize> FixedTracker<MAX_TRACKS, MAX_DETS> {
    /// Construct a new empty tracker with `config`.
    pub const fn new(config: TrackerConfig) -> Self {
        Self {
            config,
            tracks: [InternalTrack::empty(); MAX_TRACKS],
            next_id: 1,
            jv: JvWorkspace::new(),
        }
    }

    /// Process one frame of detections (`low_res_frame` enables `MR2-ByteTrack` union rescoring).
    ///
    /// Writes active track snapshots into `out_tracks` and returns the count written.
    pub fn update(
        &mut self,
        detections: &[Detection],
        low_res_frame: bool,
        out_tracks: &mut [TrackSnapshot],
    ) -> usize {
        // Step 1: predict all active tracks.
        for t in &mut self.tracks {
            if t.active {
                t.kf.predict();
                t.age_frames = t.age_frames.saturating_add(1);
                t.time_since_update = t.time_since_update.saturating_add(1);
            }
        }

        let det_n = detections.len().min(MAX_DETS);
        let mut det_matched = [false; MAX_DETS];
        let mut track_matched = [false; MAX_TRACKS];

        // Collect active track slot indices.
        let mut t_slots = [0usize; MAX_TRACKS];
        let mut t_boxes = [Box2D::default(); MAX_TRACKS];
        let mut nt = 0usize;
        for (slot, t) in self.tracks.iter().enumerate() {
            if t.active {
                t_slots[nt] = slot;
                t_boxes[nt] = t.kf.bbox();
                nt += 1;
            }
        }

        // Partition detections according to mode.
        let mut high_idx = [0usize; MAX_DETS];
        let mut high_boxes = [Box2D::default(); MAX_DETS];
        let mut nh = 0usize;
        let mut low_idx = [0usize; MAX_DETS];
        let mut low_boxes = [Box2D::default(); MAX_DETS];
        let mut nl = 0usize;

        for (i, d) in detections[..det_n].iter().enumerate() {
            match self.config.mode {
                TrackerMode::ByteTraX => {
                    if d.score >= self.config.low_thresh {
                        high_idx[nh] = i;
                        high_boxes[nh] = d.bbox;
                        nh += 1;
                    }
                }
                _ => {
                    if d.score >= self.config.high_thresh {
                        high_idx[nh] = i;
                        high_boxes[nh] = d.bbox;
                        nh += 1;
                    } else if d.score >= self.config.low_thresh {
                        low_idx[nl] = i;
                        low_boxes[nl] = d.bbox;
                        nl += 1;
                    }
                }
            }
        }

        let thresh = if self.config.mode == TrackerMode::ByteTraX {
            self.config.bytetrax_unified_thresh
        } else {
            self.config.match_cost_thresh
        };

        // Stage 1 association.
        if nt > 0 && nh > 0 {
            self.associate_stage(
                &t_slots[..nt],
                &t_boxes[..nt],
                &high_idx[..nh],
                &high_boxes[..nh],
                detections,
                thresh,
                low_res_frame,
                &mut track_matched,
                &mut det_matched,
            );
        }

        // Stage 2: low-score recovery for unmatched tracks (ByteTrack / OC-SORT / MR2).
        if self.config.mode != TrackerMode::ByteTraX && nl > 0 {
            let mut rem_slots = [0usize; MAX_TRACKS];
            let mut rem_boxes = [Box2D::default(); MAX_TRACKS];
            let mut nr = 0usize;
            for i in 0..nt {
                let s = t_slots[i];
                if !track_matched[s] {
                    rem_slots[nr] = s;
                    rem_boxes[nr] = t_boxes[i];
                    nr += 1;
                }
            }
            if nr > 0 {
                self.associate_stage(
                    &rem_slots[..nr],
                    &rem_boxes[..nr],
                    &low_idx[..nl],
                    &low_boxes[..nl],
                    detections,
                    thresh,
                    low_res_frame,
                    &mut track_matched,
                    &mut det_matched,
                );
            }
        }

        // Update unmatched tracks and expire stale tracks.
        for (slot, t) in self.tracks.iter_mut().enumerate() {
            if !t.active || track_matched[slot] {
                continue;
            }
            if t.time_since_update > self.config.max_lost_frames {
                t.active = false;
                t.state = TrackState::Removed;
            } else if t.state == TrackState::Confirmed {
                t.state = TrackState::Lost;
            }
        }

        // Spawn new tracks from unmatched high-confidence detections.
        for (i, d) in detections[..det_n].iter().enumerate() {
            if det_matched[i] || d.score < self.config.init_score_thresh {
                continue;
            }
            if let Some(slot) = self.tracks.iter().position(|t| !t.active) {
                let id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1);
                let state = if self.config.min_init_hits <= 1 {
                    TrackState::Confirmed
                } else {
                    TrackState::Tentative
                };
                self.tracks[slot] = InternalTrack {
                    active: true,
                    track_id: id,
                    kf: KalmanBox::init(d.bbox),
                    last_obs: d.bbox,
                    last_dir: (0.0, 0.0),
                    score: d.score,
                    class_id: d.class_id,
                    age_frames: 1,
                    hits: 1,
                    time_since_update: 0,
                    state,
                };
            }
        }

        self.active_tracks(out_tracks)
    }

    #[allow(clippy::too_many_arguments)]
    fn associate_stage(
        &mut self,
        t_slots: &[usize],
        t_boxes: &[Box2D],
        det_indices: &[usize],
        det_boxes: &[Box2D],
        all_dets: &[Detection],
        thresh: f64,
        low_res_frame: bool,
        track_matched: &mut [bool; MAX_TRACKS],
        det_matched: &mut [bool; MAX_DETS],
    ) {
        let nr = t_slots.len();
        let nc = det_indices.len();
        // Reuse fixed stack cost buffer for embedded zero-alloc mode.
        let mut costs = [0.0f64; 1024];
        let use_len = nr.saturating_mul(nc);
        if use_len > costs.len() {
            // Greedy fallback for very large const instantiations exceeding 1024 pairs.
            for (r, &slot) in t_slots.iter().enumerate() {
                let mut best_c: Option<usize> = None;
                let mut best_val = thresh;
                for (c, &di) in det_indices.iter().enumerate() {
                    if det_matched[di] {
                        continue;
                    }
                    let mut single = [0.0f64; 1];
                    compute_cost_matrix_into(
                        &t_boxes[r..r + 1],
                        &det_boxes[c..c + 1],
                        self.config.cost_metric,
                        &mut single,
                    );
                    if single[0] < best_val {
                        best_val = single[0];
                        best_c = Some(c);
                    }
                }
                if let Some(c) = best_c {
                    let di = det_indices[c];
                    self.apply_match(slot, &all_dets[di], low_res_frame);
                    track_matched[slot] = true;
                    det_matched[di] = true;
                }
            }
            return;
        }

        compute_cost_matrix_into(
            t_boxes,
            det_boxes,
            self.config.cost_metric,
            &mut costs[..use_len],
        );
        if self.config.mode == TrackerMode::OcSort {
            for (r, &slot) in t_slots.iter().enumerate() {
                let t = &self.tracks[slot];
                for c in 0..nc {
                    if t.time_since_update > 1 {
                        let mut obs_c = [0.0f64; 1];
                        compute_cost_matrix_into(
                            core::slice::from_ref(&t.last_obs),
                            &det_boxes[c..c + 1],
                            self.config.cost_metric,
                            &mut obs_c,
                        );
                        if obs_c[0] < costs[r * nc + c] {
                            costs[r * nc + c] = obs_c[0];
                        }
                    }
                    let pen = ocm_direction_cost(t.last_obs, det_boxes[c], t.last_dir);
                    costs[r * nc + c] += self.config.ocm_weight * pen;
                }
            }
        }

        let mut row_m = [-1i32; MAX_TRACKS];
        let mut col_m = [-1i32; MAX_DETS];
        if self
            .jv
            .solve(
                &costs[..use_len],
                nr,
                nc,
                thresh,
                &mut row_m[..nr],
                &mut col_m[..nc],
            )
            .is_err()
        {
            return;
        }
        for (r, &mc) in row_m[..nr].iter().enumerate() {
            if mc >= 0 {
                let c = mc as usize;
                let slot = t_slots[r];
                let di = det_indices[c];
                if !det_matched[di] {
                    self.apply_match(slot, &all_dets[di], low_res_frame);
                    track_matched[slot] = true;
                    det_matched[di] = true;
                }
            }
        }
    }

    fn apply_match(&mut self, slot: usize, det: &Detection, low_res_frame: bool) {
        let t = &mut self.tracks[slot];
        let gap = t.time_since_update;
        let (px, py) = t.last_obs.center();
        let (cx, cy) = det.bbox.center();
        let dx = (cx - px) as f64;
        let dy = (cy - py) as f64;
        if dx * dx + dy * dy > 1e-4 {
            t.last_dir = (dx, dy);
        }
        if self.config.mode == TrackerMode::OcSort && gap > 1 {
            t.kf.apply_virtual_trajectory(t.last_obs, det.bbox, gap);
        } else {
            t.kf.update(det.bbox);
        }
        t.last_obs = det.bbox;
        t.score = if self.config.mode == TrackerMode::Mr2Rescored && low_res_frame {
            mr2_rescore_union(t.score, det.score)
        } else {
            det.score
        };
        t.class_id = det.class_id;
        t.hits = t.hits.saturating_add(1);
        t.time_since_update = 0;
        if t.hits >= self.config.min_init_hits {
            t.state = TrackState::Confirmed;
        }
    }

    /// Copy active track snapshots into `out_tracks` and return the count written.
    pub fn active_tracks(&self, out_tracks: &mut [TrackSnapshot]) -> usize {
        let mut n = 0usize;
        for t in &self.tracks {
            if !t.active || n >= out_tracks.len() {
                continue;
            }
            out_tracks[n] = TrackSnapshot {
                track_id: t.track_id,
                bbox: t.kf.bbox(),
                vx_px_s: t.kf.x[4] as f32,
                vy_px_s: t.kf.x[5] as f32,
                score: t.score,
                class_id: t.class_id,
                age_frames: t.age_frames,
                hits: t.hits,
                time_since_update: t.time_since_update,
                state: t.state,
            };
            n += 1;
        }
        n
    }
}
