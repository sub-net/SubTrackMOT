//! Constant-velocity 7-state Kalman filter with OC-SORT virtual trajectory smoothing.
//!
//! State vector: `x = [u, v, s, r, du, dv, ds]` where `(u, v)` is box center in pixels,
//! `s` is box area, and `r = w / h` is aspect ratio.

use crate::cost::Box2D;

/// Constant-velocity Kalman filter for 2D bounding boxes (zero heap allocation).
#[derive(Debug, Clone, Copy)]
pub struct KalmanBox {
    /// State `[u, v, s, r, du, dv, ds]`.
    pub x: [f64; 7],
    /// Covariance matrix (7x7 symmetric).
    pub p: [[f64; 7]; 7],
}

impl KalmanBox {
    /// Initialize from an observed bounding box.
    pub fn init(bbox: Box2D) -> Self {
        let (u, v, s, r) = bbox.to_uysr_f64();
        let mut p = [[0.0f64; 7]; 7];
        p[0][0] = 10.0;
        p[1][1] = 10.0;
        p[2][2] = 10.0;
        p[3][3] = 10.0;
        p[4][4] = 1000.0;
        p[5][5] = 1000.0;
        p[6][6] = 1000.0;
        let mut kf = Self {
            x: [u, v, s, r, 0.0, 0.0, 0.0],
            p,
        };
        kf.sanitize_state();
        kf
    }

    /// Current estimated 2D bounding box.
    #[inline]
    pub fn bbox(&self) -> Box2D {
        bbox_from_state(&self.x)
    }

    /// Advance state and covariance by one time step (`dt = 1.0`).
    pub fn predict(&mut self) {
        self.sanitize_state();
        let prev_x = self.x;
        let prev_p = self.p;
        predict_state(&mut self.x);

        // Compute F * P * F^T + Q where F adds velocity indices (4,5,6) to (0,1,2).
        let mut fp = self.p;
        for j in 0..7 {
            fp[0][j] += self.p[4][j];
            fp[1][j] += self.p[5][j];
            fp[2][j] += self.p[6][j];
        }
        let mut next = fp;
        for i in 0..7 {
            next[i][0] += fp[i][4];
            next[i][1] += fp[i][5];
            next[i][2] += fp[i][6];
        }
        // Process noise Q diagonal.
        next[0][0] += 1.0;
        next[1][1] += 1.0;
        next[2][2] += 1.0;
        next[3][3] += 1.0;
        next[4][4] += 0.01;
        next[5][5] += 0.01;
        next[6][6] += 0.0001;
        self.p = next;
        if !state_finite(&self.x) || !cov_finite(&self.p) {
            self.x = prev_x;
            self.p = prev_p;
            self.sanitize_state();
        }
    }

    /// Update state with a real bounding-box measurement `z = [u, v, s, r]`.
    pub fn update(&mut self, bbox: Box2D) {
        self.sanitize_state();
        if !bbox.x1.is_finite()
            || !bbox.y1.is_finite()
            || !bbox.x2.is_finite()
            || !bbox.y2.is_finite()
        {
            return;
        }
        let prev_x = self.x;
        let prev_p = self.p;
        let (u, v, s, r) = bbox.to_uysr_f64();
        let z = [u, v, s, r];
        if !z.iter().all(|comp| comp.is_finite()) {
            return;
        }
        // Measurement noise R diagonal: [1, 1, 10, 10].
        let r_diag = [1.0f64, 1.0, 10.0, 10.0];

        // Sequential scalar updates across 4 independent observed components (zero 4x4 matrix inversion).
        for k in 0..4 {
            let s_kk = self.p[k][k] + r_diag[k];
            if s_kk <= 1e-12 || !s_kk.is_finite() {
                continue;
            }
            let inv_s = 1.0 / s_kk;
            let innov = z[k] - self.x[k];
            let mut gain = [0.0f64; 7];
            for i in 0..7 {
                gain[i] = self.p[i][k] * inv_s;
                self.x[i] += gain[i] * innov;
            }
            // Joseph form for a scalar measurement H = e_k:
            // P := A P A^T + r k k^T, with A = I - k e_k^T. Products stay unfused.
            joseph_update(&mut self.p, &gain, k, r_diag[k]);
            symmetrize_cov(&mut self.p);
        }
        self.x[2] = self.x[2].max(1e-12);
        self.x[3] = self.x[3].max(1e-12);
        if !state_finite(&self.x) || !cov_finite(&self.p) {
            self.x = prev_x;
            self.p = prev_p;
            self.sanitize_state();
        }
    }

    fn sanitize_state(&mut self) {
        if !self.x[0].is_finite() {
            self.x[0] = 0.0;
        }
        if !self.x[1].is_finite() {
            self.x[1] = 0.0;
        }
        if !self.x[2].is_finite() {
            self.x[2] = 1.0;
        }
        if !self.x[3].is_finite() {
            self.x[3] = 1.0;
        }
        if !self.x[4].is_finite() {
            self.x[4] = 0.0;
        }
        if !self.x[5].is_finite() {
            self.x[5] = 0.0;
        }
        if !self.x[6].is_finite() {
            self.x[6] = 0.0;
        }
        for (i, row) in self.p.iter_mut().enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                if !slot.is_finite() {
                    *slot = if i == j { 10.0 } else { 0.0 };
                }
            }
        }
    }

    /// OC-SORT Observation-Centric Online Smoothing (OOS): replay a linear virtual
    /// trajectory from `z_prev` to `z_curr` across `gap` occluded frames to remove
    /// accumulated covariance drift.
    ///
    /// The caller must restore the last observed filter state before this call.
    /// Replay starts with the first prediction that follows that restored state,
    /// then applies `gap - 1` virtual updates and the real observation.
    pub fn apply_virtual_trajectory(&mut self, z_prev: Box2D, z_curr: Box2D, gap: u16) {
        if gap <= 1 {
            self.update(z_curr);
            return;
        }
        for obs in observations(z_prev, z_curr, gap) {
            self.predict();
            self.update(obs);
        }
    }
}

fn finite_fallback_box() -> Box2D {
    Box2D {
        x1: 0.0,
        y1: 0.0,
        x2: 1.0,
        y2: 1.0,
    }
}

fn state_finite(x: &[f64; 7]) -> bool {
    x.iter().all(|v| v.is_finite())
}

fn cov_finite(p: &[[f64; 7]; 7]) -> bool {
    p.iter().all(|row| row.iter().all(|v| v.is_finite()))
}

fn joseph_update(p: &mut [[f64; 7]; 7], gain: &[f64; 7], k: usize, r: f64) {
    #[cfg(feature = "simd")]
    {
        crate::simd::joseph_rank_one(p, gain, k, r);
    }
    #[cfg(not(feature = "simd"))]
    {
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
}

fn symmetrize_cov(p: &mut [[f64; 7]; 7]) {
    for i in 0..7 {
        for j in 0..i {
            let s = 0.5 * (p[i][j] + p[j][i]);
            p[i][j] = s;
            p[j][i] = s;
        }
    }
}

/// Compute OC-SORT Observation-Centric Momentum (OCM) direction-consistency penalty in `[0.0, 1.0]`.
#[inline]
pub fn ocm_direction_cost(prev_obs: Box2D, curr_obs: Box2D, last_dir: (f64, f64)) -> f64 {
    let (px, py) = prev_obs.center();
    let (cx, cy) = curr_obs.center();
    let dx = (cx - px) as f64;
    let dy = (cy - py) as f64;
    let n1 = libm::hypot(dx, dy);
    let n2 = libm::hypot(last_dir.0, last_dir.1);
    if n1 <= 1e-6 || n2 <= 1e-6 {
        return 0.0;
    }
    let cos_sim = ((dx * last_dir.0 + dy * last_dir.1) / (n1 * n2)).clamp(-1.0, 1.0);
    // Maps cosine similarity [+1, -1] to angle difference [0, pi] normalized to [0, 1].
    libm::acos(cos_sim) / core::f64::consts::PI
}

#[inline]
fn bbox_from_state(x: &[f64; 7]) -> Box2D {
    let cx = x[0];
    let cy = x[1];
    let s = x[2].max(1e-12);
    let r = x[3].max(1e-12);
    if !(cx.is_finite() && cy.is_finite() && s.is_finite() && r.is_finite()) {
        return finite_fallback_box();
    }
    let w = libm::sqrt(s * r);
    let h = libm::sqrt(s / r);
    if !(w.is_finite() && h.is_finite()) {
        return finite_fallback_box();
    }
    let mut x1 = (cx - 0.5 * w) as f32;
    let mut y1 = (cy - 0.5 * h) as f32;
    let mut x2 = (cx + 0.5 * w) as f32;
    let mut y2 = (cy + 0.5 * h) as f32;
    if x1.is_finite() && x2.is_finite() && x2 <= x1 {
        let up = x1.next_up();
        if up.is_finite() {
            x2 = up;
        } else {
            x1 = x2.next_down();
        }
    }
    if y1.is_finite() && y2.is_finite() && y2 <= y1 {
        let up = y1.next_up();
        if up.is_finite() {
            y2 = up;
        } else {
            y1 = y2.next_down();
        }
    }
    let recon = Box2D { x1, y1, x2, y2 };
    if recon.is_valid() {
        recon
    } else {
        finite_fallback_box()
    }
}

#[inline]
fn predict_state(x: &mut [f64; 7]) {
    if x[6] + x[2] <= 0.0 {
        x[6] = 0.0;
    }
    x[0] += x[4];
    x[1] += x[5];
    x[2] = (x[2] + x[6]).max(1e-12);
}

fn observations(z_prev: Box2D, z_curr: Box2D, gap: u16) -> impl Iterator<Item = Box2D> {
    let steps = gap as f64;
    (1..=gap).map(move |step| {
        if step < gap {
            let a = (step as f64) / steps;
            let b = 1.0 - a;
            Box2D {
                x1: (b * z_prev.x1 as f64 + a * z_curr.x1 as f64) as f32,
                y1: (b * z_prev.y1 as f64 + a * z_curr.y1 as f64) as f32,
                x2: (b * z_prev.x2 as f64 + a * z_curr.x2 as f64) as f32,
                y2: (b * z_prev.y2 as f64 + a * z_curr.y2 as f64) as f32,
            }
        } else {
            z_curr
        }
    })
}

// The tracker always starts with diagonal P. Its transition and measurement
// matrices never couple different axes. The two centre axes even share the
// same noise, so one covariance block serves both. Public KalmanBox still
// supports arbitrary, caller-supplied cross-covariances.
#[derive(Clone, Copy)]
struct AxisCov {
    pos: f64,
    cross: f64,
    vel: f64,
}

impl AxisCov {
    const INITIAL: Self = Self {
        pos: 10.0,
        cross: 0.0,
        vel: 1000.0,
    };

    #[inline]
    fn predict(&mut self, noise: f64) {
        let pos = self.pos + self.cross;
        self.cross += self.vel;
        self.pos = pos + self.cross + 1.0;
        self.vel += noise;
    }

    #[inline]
    fn correct(&mut self, noise: f64) -> (f64, f64) {
        let Self { pos, cross, vel } = *self;
        let inv = 1.0 / (pos + noise);
        let k = pos * inv;
        let l = cross * inv;
        // Joseph form, including both off-diagonal entries before averaging.
        // Preserve the dense filter's operation order and rounding.
        let ap00 = pos - k * pos;
        let ap10 = cross - l * pos;
        self.pos = ap00 - ap00 * k + noise * k * k;
        self.vel = (vel - l * cross) - ap10 * l + noise * l * l;
        let xy = (cross - k * cross) - ap00 * l + noise * k * l;
        let yx = ap10 - ap10 * k + noise * l * k;
        self.cross = 0.5 * (yx + xy);
        (k, l)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TrackFilter {
    pub(crate) x: [f64; 7],
    centre: AxisCov,
    area: AxisCov,
    ratio: f64,
}

impl TrackFilter {
    pub(crate) const EMPTY: Self = Self {
        x: [0.0; 7],
        centre: AxisCov::INITIAL,
        area: AxisCov::INITIAL,
        ratio: 10.0,
    };

    pub(crate) fn init(bbox: Box2D) -> Self {
        let (u, v, s, r) = bbox.to_uysr_f64();
        Self {
            x: [u, v, s, r, 0.0, 0.0, 0.0],
            ..Self::EMPTY
        }
    }

    #[inline]
    pub(crate) fn bbox(&self) -> Box2D {
        bbox_from_state(&self.x)
    }

    #[inline]
    pub(crate) fn predict(&mut self) {
        predict_state(&mut self.x);
        self.centre.predict(0.01);
        self.area.predict(0.0001);
        self.ratio += 1.0;
    }

    // Only validated f32 detections and their f64-interpolated observations
    // enter this private filter. Covariances depend only on the frame gaps.
    #[inline]
    pub(crate) fn update(&mut self, bbox: Box2D) {
        let (u, v, s, r) = bbox.to_uysr_f64();
        let (k, l) = self.centre.correct(1.0);
        let (ks, ls) = self.area.correct(10.0);
        let kr = self.ratio * (1.0 / (self.ratio + 10.0));
        let ap = self.ratio - kr * self.ratio;
        self.ratio = ap - ap * kr + 10.0 * kr * kr;
        let x = &mut self.x;
        let du = u - x[0];
        let dv = v - x[1];
        let ds = s - x[2];
        x[0] += k * du;
        x[1] += k * dv;
        x[2] = (x[2] + ks * ds).max(1e-12);
        x[3] = (x[3] + kr * (r - x[3])).max(1e-12);
        x[4] += l * du;
        x[5] += l * dv;
        x[6] += ls * ds;
    }

    pub(crate) fn apply_virtual_trajectory(&mut self, prev: Box2D, curr: Box2D, gap: u16) {
        debug_assert!(gap > 1);
        for obs in observations(prev, curr, gap) {
            self.predict();
            self.update(obs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_blocks_match_dense_joseph_through_misses_and_replay() {
        let mut prev = Box2D {
            x1: -12.,
            y1: 8.,
            x2: 37.,
            y2: 21.,
        };
        let mut dense = KalmanBox::init(prev);
        let mut compact = TrackFilter::init(prev);
        for i in 1..=512 {
            let x = (i * 37 % 127) as f32;
            let y = (i * 13 % 211) as f32;
            let obs = Box2D {
                x1: x,
                y1: y,
                x2: if i % 17 == 0 { x.next_up() } else { x + 32. },
                y2: y + 19.,
            };
            if i % 11 == 0 {
                dense.apply_virtual_trajectory(prev, obs, 7);
                compact.apply_virtual_trajectory(prev, obs, 7);
            } else {
                dense.predict();
                compact.predict();
                if i % 5 != 0 {
                    dense.update(obs);
                    compact.update(obs);
                }
            }
            assert_eq!(dense.x, compact.x);
            assert_eq!(dense.bbox(), compact.bbox());
            for (j, p) in [compact.centre, compact.centre, compact.area]
                .iter()
                .enumerate()
            {
                assert_eq!(
                    [dense.p[j][j], dense.p[j][j + 4], dense.p[j + 4][j + 4]],
                    [p.pos, p.cross, p.vel]
                );
            }
            assert_eq!(dense.p[3][3], compact.ratio);
            prev = obs;
        }
    }
}
