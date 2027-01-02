//! Zero-allocation fixed-capacity multi-object tracker supporting `ByteTrack`,
//! `OC-SORT`, `ByteTraX`, and `MR2-ByteTrack` rescoring.

use crate::cost::{compute_cost_matrix_into, diou, giou, iou, Box2D};
use crate::error::TrackError;
use crate::format::{CostMetric, TrackState, TrackerMode};
use crate::jv::JvWorkspace;
use crate::kalman::{ocm_direction_cost, TrackFilter};

/// Default frame interval used when the caller does not supply a timestamp.
pub const DEFAULT_DT_S: f64 = 1.0 / 30.0;

/// Maximum pair count stored in the `no_std` stack cost workspace (`128 x 128`).
pub const MAX_NOSTD_PAIRS: usize = 16_384;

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

impl TrackerConfig {
    /// Reject metric choices that this 2D tracker cannot evaluate.
    pub fn validate(&self) -> Result<(), TrackError> {
        if self.cost_metric == CostMetric::Mahalanobis3d {
            return Err(TrackError::InvalidArgument);
        }
        if !self.high_thresh.is_finite()
            || !self.low_thresh.is_finite()
            || !self.match_cost_thresh.is_finite()
            || !self.bytetrax_unified_thresh.is_finite()
            || !self.init_score_thresh.is_finite()
            || !self.ocm_weight.is_finite()
            || self.ocm_weight < 0.0
        {
            return Err(TrackError::InvalidArgument);
        }
        Ok(())
    }
}

/// Probability union confidence rescoring rule (`MR2-ByteTrack`).
#[inline]
pub fn mr2_rescore_union(s_prev: f32, s_curr: f32) -> f32 {
    let a = s_prev.clamp(0.0, 1.0);
    let b = s_curr.clamp(0.0, 1.0);
    1.0 - (1.0 - a) * (1.0 - b)
}

/// Return `true` when a detection score is finite and the box has positive extents.
#[inline]
pub fn detection_is_valid(d: &Detection) -> bool {
    d.score.is_finite() && d.bbox.is_valid()
}

#[derive(Clone, Copy)]
struct InternalTrack {
    active: bool,
    track_id: u64,
    kf: TrackFilter,
    last_obs_kf: TrackFilter,
    last_obs: Box2D,
    last_dir: (f64, f64),
    score: f32,
    class_id: u32,
    age_frames: u16,
    hits: u16,
    consecutive_hits: u16,
    time_since_update: u16,
    state: TrackState,
}

impl InternalTrack {
    const fn empty() -> Self {
        Self {
            active: false,
            track_id: 0,
            kf: TrackFilter::EMPTY,
            last_obs_kf: TrackFilter::EMPTY,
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
            consecutive_hits: 0,
            time_since_update: 0,
            state: TrackState::Removed,
        }
    }
}

fn metric_pair_cost(metric: CostMetric, a: Box2D, b: Box2D) -> f64 {
    match metric {
        CostMetric::IoU => (1.0 - iou(a, b)) as f64,
        CostMetric::GIoU => (0.5 * (1.0 - giou(a, b))) as f64,
        CostMetric::DIoU => (0.5 * (1.0 - diou(a, b))) as f64,
        CostMetric::Mahalanobis3d => f64::INFINITY,
    }
}

fn fill_assoc_cost_row(
    config: TrackerConfig,
    tracks: &[InternalTrack],
    r: usize,
    t_slots: &[usize],
    t_boxes: &[Box2D],
    det_boxes: &[Box2D],
    row: &mut [f64],
) {
    let tb = t_boxes[r];
    let slot = t_slots[r];
    let t = &tracks[slot];
    for (c, &db) in det_boxes.iter().enumerate() {
        let mut cost = metric_pair_cost(config.cost_metric, tb, db);
        if config.mode == TrackerMode::OcSort {
            if t.time_since_update > 1 {
                let obs_c = metric_pair_cost(config.cost_metric, t.last_obs, db);
                if obs_c < cost {
                    cost = obs_c;
                }
            }
            cost += config.ocm_weight * ocm_direction_cost(t.last_obs, db, t.last_dir);
        }
        row[c] = cost;
    }
}

/// Zero-allocation fixed-capacity multi-object tracker.
pub struct FixedTracker<const MAX_TRACKS: usize, const MAX_DETS: usize> {
    pub config: TrackerConfig,
    #[cfg(feature = "alloc")]
    tracks: alloc::vec::Vec<InternalTrack>,
    #[cfg(not(feature = "alloc"))]
    tracks: [InternalTrack; MAX_TRACKS],
    next_id: u64,
    jv: JvWorkspace<MAX_TRACKS, MAX_DETS>,
    row_match: [i32; MAX_TRACKS],
    col_match: [i32; MAX_DETS],
    last_timestamp_us: Option<u64>,
    dt_s: f64,
    #[cfg(feature = "alloc")]
    cost_buf: alloc::vec::Vec<f64>,
    #[cfg(feature = "alloc")]
    obs_cost_buf: alloc::vec::Vec<f64>,
    #[cfg(not(feature = "alloc"))]
    cost_buf: [f64; MAX_NOSTD_PAIRS],
    #[cfg(not(feature = "alloc"))]
    obs_cost_buf: [f64; MAX_NOSTD_PAIRS],
}

impl<const MAX_TRACKS: usize, const MAX_DETS: usize> FixedTracker<MAX_TRACKS, MAX_DETS> {
    /// Construct a tracker after [`TrackerConfig::validate`].
    pub fn try_new(config: TrackerConfig) -> Result<Self, TrackError> {
        config.validate()?;
        Ok(Self::new(config))
    }

    /// Construct a new empty tracker with `config`.
    ///
    /// Prefer [`Self::try_new`]. An unsupported metric is stored, but [`Self::update`]
    /// then fails closed and does not spawn tracks.
    pub fn new(config: TrackerConfig) -> Self {
        Self {
            config,
            #[cfg(feature = "alloc")]
            tracks: alloc::vec![InternalTrack::empty(); MAX_TRACKS],
            #[cfg(not(feature = "alloc"))]
            tracks: [InternalTrack::empty(); MAX_TRACKS],
            next_id: 1,
            jv: JvWorkspace::new(),
            row_match: [-1; MAX_TRACKS],
            col_match: [-1; MAX_DETS],
            last_timestamp_us: None,
            dt_s: DEFAULT_DT_S,
            #[cfg(feature = "alloc")]
            cost_buf: alloc::vec![0.0; MAX_TRACKS.saturating_mul(MAX_DETS)],
            #[cfg(feature = "alloc")]
            obs_cost_buf: alloc::vec![0.0; MAX_TRACKS.saturating_mul(MAX_DETS)],
            #[cfg(not(feature = "alloc"))]
            cost_buf: [0.0; MAX_NOSTD_PAIRS],
            #[cfg(not(feature = "alloc"))]
            obs_cost_buf: [0.0; MAX_NOSTD_PAIRS],
        }
    }

    /// Process one frame of detections (`low_res_frame` enables `MR2-ByteTrack` union rescoring).
    ///
    /// Uses the last supplied `dt`, or [`DEFAULT_DT_S`] when no timestamp was given.
    /// Writes active track snapshots into `out_tracks` and returns the count written.
    pub fn update(
        &mut self,
        detections: &[Detection],
        low_res_frame: bool,
        out_tracks: &mut [TrackSnapshot],
    ) -> usize {
        self.update_with_dt(detections, low_res_frame, self.dt_s, out_tracks)
    }

    /// Process one frame and scale exported velocities with `timestamp_us`.
    pub fn update_at(
        &mut self,
        detections: &[Detection],
        timestamp_us: u64,
        low_res_frame: bool,
        out_tracks: &mut [TrackSnapshot],
    ) -> usize {
        let dt = match self.last_timestamp_us {
            Some(prev) if timestamp_us > prev => (timestamp_us - prev) as f64 / 1_000_000.0,
            _ => DEFAULT_DT_S,
        };
        self.last_timestamp_us = Some(timestamp_us);
        self.update_with_dt(detections, low_res_frame, dt, out_tracks)
    }

    /// Process one frame with an explicit interval `dt_s` in seconds.
    pub fn update_with_dt(
        &mut self,
        detections: &[Detection],
        low_res_frame: bool,
        dt_s: f64,
        out_tracks: &mut [TrackSnapshot],
    ) -> usize {
        self.dt_s = if dt_s.is_finite() && dt_s > 0.0 {
            dt_s
        } else {
            DEFAULT_DT_S
        };

        if self.config.validate().is_err() {
            return 0;
        }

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

        // Partition detections according to mode. Invalid scores and boxes never enter.
        let mut high_idx = [0usize; MAX_DETS];
        let mut high_boxes = [Box2D::default(); MAX_DETS];
        let mut nh = 0usize;
        let mut low_idx = [0usize; MAX_DETS];
        let mut low_boxes = [Box2D::default(); MAX_DETS];
        let mut nl = 0usize;

        for (i, d) in detections[..det_n].iter().enumerate() {
            if !detection_is_valid(d) {
                continue;
            }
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
            // Compact unmatched predictions in place for the second stage.
            let mut nr = 0usize;
            for i in 0..nt {
                let s = t_slots[i];
                if !track_matched[s] {
                    t_slots[nr] = s;
                    t_boxes[nr] = t_boxes[i];
                    nr += 1;
                }
            }
            if nr > 0 {
                self.associate_stage(
                    &t_slots[..nr],
                    &t_boxes[..nr],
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
            t.consecutive_hits = 0;
            if t.time_since_update > self.config.max_lost_frames
                || (self.config.max_lost_frames == u16::MAX && t.time_since_update == u16::MAX)
            {
                t.active = false;
                t.state = TrackState::Removed;
            } else if t.state == TrackState::Confirmed {
                t.state = TrackState::Lost;
            }
        }

        // Spawn new tracks from unmatched high-confidence detections.
        for (i, d) in detections[..det_n].iter().enumerate() {
            if det_matched[i] || !detection_is_valid(d) || d.score < self.config.init_score_thresh {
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
                let kf = TrackFilter::init(d.bbox);
                self.tracks[slot] = InternalTrack {
                    active: true,
                    track_id: id,
                    kf,
                    last_obs_kf: kf,
                    last_obs: d.bbox,
                    last_dir: (0.0, 0.0),
                    score: d.score,
                    class_id: d.class_id,
                    age_frames: 1,
                    hits: 1,
                    consecutive_hits: 1,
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
        let use_len = match nr.checked_mul(nc) {
            Some(v) => v,
            None => return,
        };
        if use_len == 0 {
            return;
        }

        if use_len > self.cost_buf.len() {
            let config = self.config;
            let tracks = &self.tracks;
            if self
                .jv
                .solve_with_rows(
                    nr,
                    nc,
                    thresh,
                    |r, row| {
                        fill_assoc_cost_row(config, tracks, r, t_slots, t_boxes, det_boxes, row);
                    },
                    &mut self.row_match[..nr],
                    &mut self.col_match[..nc],
                )
                .is_err()
            {
                return;
            }
        } else {
            if compute_cost_matrix_into(
                t_boxes,
                det_boxes,
                self.config.cost_metric,
                &mut self.cost_buf[..use_len],
            )
            .is_err()
            {
                return;
            }
            if self.config.mode == TrackerMode::OcSort {
                let mut last_obs = [Box2D::default(); MAX_TRACKS];
                for (r, &slot) in t_slots.iter().enumerate() {
                    last_obs[r] = self.tracks[slot].last_obs;
                }
                if compute_cost_matrix_into(
                    &last_obs[..nr],
                    det_boxes,
                    self.config.cost_metric,
                    &mut self.obs_cost_buf[..use_len],
                )
                .is_err()
                {
                    return;
                }
                for (r, &slot) in t_slots.iter().enumerate() {
                    let t = &self.tracks[slot];
                    for c in 0..nc {
                        if t.time_since_update > 1 {
                            let obs_c = self.obs_cost_buf[r * nc + c];
                            if obs_c < self.cost_buf[r * nc + c] {
                                self.cost_buf[r * nc + c] = obs_c;
                            }
                        }
                        let pen = ocm_direction_cost(t.last_obs, det_boxes[c], t.last_dir);
                        self.cost_buf[r * nc + c] += self.config.ocm_weight * pen;
                    }
                }
            }

            if self
                .jv
                .solve(
                    &self.cost_buf[..use_len],
                    nr,
                    nc,
                    thresh,
                    &mut self.row_match[..nr],
                    &mut self.col_match[..nc],
                )
                .is_err()
            {
                return;
            }
        }
        for (r, &slot) in t_slots.iter().enumerate() {
            let mc = self.row_match[r];
            if mc >= 0 {
                let c = mc as usize;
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
            t.kf = t.last_obs_kf;
            t.kf.apply_virtual_trajectory(t.last_obs, det.bbox, gap);
        } else {
            t.kf.update(det.bbox);
        }
        t.last_obs = det.bbox;
        t.last_obs_kf = t.kf;
        t.score = if self.config.mode == TrackerMode::Mr2Rescored && low_res_frame {
            mr2_rescore_union(t.score, det.score)
        } else {
            det.score
        };
        t.class_id = det.class_id;
        t.hits = t.hits.saturating_add(1);
        t.consecutive_hits = t.consecutive_hits.saturating_add(1);
        t.time_since_update = 0;
        if t.consecutive_hits >= self.config.min_init_hits
            || t.state == TrackState::Confirmed
            || t.state == TrackState::Lost
        {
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
                vx_px_s: velocity_px_s(t.kf.x[4], self.dt_s),
                vy_px_s: velocity_px_s(t.kf.x[5], self.dt_s),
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

/// Convert a per-frame pixel delta into pixels per second without `f32` overflow.
fn velocity_px_s(delta_px: f64, dt_s: f64) -> f32 {
    if delta_px == 0.0 {
        return 0.0;
    }
    let v = delta_px / dt_s;
    v.clamp(-(f32::MAX as f64), f32::MAX as f64) as f32
}
