//! Bounding-box overlap (`IoU`, `GIoU`, `DIoU`) and 3D Mahalanobis cost kernels.

use crate::error::TrackError;
use crate::format::CostMetric;

/// Axis-aligned 2D bounding box in top-left pixel coordinates `[x1, y1, x2, y2]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Box2D {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl Box2D {
    /// Width in pixels (clamped non-negative).
    #[inline]
    pub fn width(self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    /// Height in pixels (clamped non-negative).
    #[inline]
    pub fn height(self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    /// Area in square pixels.
    #[inline]
    pub fn area(self) -> f32 {
        self.width() * self.height()
    }

    /// Center `(cx, cy)` in pixels.
    #[inline]
    pub fn center(self) -> (f32, f32) {
        (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))
    }

    /// Return `true` when every edge is finite, the box is not inverted, and
    /// width, height, area, aspect products, and Kalman corners stay finite in `f32`.
    #[inline]
    pub fn is_valid(self) -> bool {
        if !(self.x1.is_finite()
            && self.y1.is_finite()
            && self.x2.is_finite()
            && self.y2.is_finite()
            && self.x2 >= self.x1
            && self.y2 >= self.y1)
        {
            return false;
        }
        let w = self.width();
        let h = self.height();
        let area = w * h;
        let (cx, cy) = self.center();
        if !(w.is_finite() && h.is_finite() && area.is_finite() && cx.is_finite() && cy.is_finite())
        {
            return false;
        }
        if w > 0.0 && h > 0.0 {
            let ratio = w / h;
            if !ratio.is_finite() || !(area * ratio).is_finite() || !(area / ratio).is_finite() {
                return false;
            }
            let recon = Self::from_uysr(cx, cy, area, ratio);
            if !(recon.x1.is_finite()
                && recon.y1.is_finite()
                && recon.x2.is_finite()
                && recon.y2.is_finite())
            {
                return false;
            }
        }
        true
    }

    /// Construct from `[cx, cy, area, aspect_ratio]`.
    #[inline]
    pub fn from_uysr(cx: f32, cy: f32, s: f32, r: f32) -> Self {
        let area = (s.max(1e-6)) as f64;
        let ratio = (r.max(1e-4)) as f64;
        let w = libm::sqrt(area * ratio);
        let h = libm::sqrt(area / ratio);
        let cx = cx as f64;
        let cy = cy as f64;
        Self {
            x1: (cx - 0.5 * w) as f32,
            y1: (cy - 0.5 * h) as f32,
            x2: (cx + 0.5 * w) as f32,
            y2: (cy + 0.5 * h) as f32,
        }
    }

    /// Convert to `(cx, cy, area, aspect_ratio)`.
    #[inline]
    pub fn to_uysr(self) -> (f32, f32, f32, f32) {
        let w = self.width().max(1e-4);
        let h = self.height().max(1e-4);
        (self.x1 + 0.5 * w, self.y1 + 0.5 * h, w * h, w / h)
    }
}

/// Optional metric 3D oriented bounding box.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Box3D {
    pub cx_m: f32,
    pub cy_m: f32,
    pub cz_m: f32,
    pub sx_m: f32,
    pub sy_m: f32,
    pub sz_m: f32,
    pub yaw_rad: f32,
}

impl Box3D {
    /// Return `true` when the center, size, and yaw are finite and sizes are positive.
    #[inline]
    pub fn is_valid(self) -> bool {
        self.cx_m.is_finite()
            && self.cy_m.is_finite()
            && self.cz_m.is_finite()
            && self.sx_m.is_finite()
            && self.sy_m.is_finite()
            && self.sz_m.is_finite()
            && self.yaw_rad.is_finite()
            && self.sx_m > 0.0
            && self.sy_m > 0.0
            && self.sz_m > 0.0
    }
}

/// Intersection-over-Union in `[0.0, 1.0]`.
#[inline]
pub fn iou(a: Box2D, b: Box2D) -> f32 {
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let union = a.area() + b.area() - inter;
    if union <= 1e-12 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

/// Generalized IoU in `[-1.0, 1.0]`.
#[inline]
pub fn giou(a: Box2D, b: Box2D) -> f32 {
    let base = iou(a, b);
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = a.x2.min(b.x2);
    let iy2 = a.y2.min(b.y2);
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let union = a.area() + b.area() - inter;
    let cx1 = a.x1.min(b.x1);
    let cy1 = a.y1.min(b.y1);
    let cx2 = a.x2.max(b.x2);
    let cy2 = a.y2.max(b.y2);
    let c_area = (cx2 - cx1).max(0.0) * (cy2 - cy1).max(0.0);
    if !c_area.is_finite() || c_area <= 1e-12 {
        base
    } else {
        (base - (c_area - union) / c_area).clamp(-1.0, 1.0)
    }
}

/// Distance-IoU in `[-1.0, 1.0]`.
#[inline]
pub fn diou(a: Box2D, b: Box2D) -> f32 {
    let base = iou(a, b);
    let (ax, ay) = a.center();
    let (bx, by) = b.center();
    let dx = ax - bx;
    let dy = ay - by;
    let rho2 = dx * dx + dy * dy;
    let cx1 = a.x1.min(b.x1);
    let cy1 = a.y1.min(b.y1);
    let cx2 = a.x2.max(b.x2);
    let cy2 = a.y2.max(b.y2);
    let cw = (cx2 - cx1).max(0.0);
    let ch = (cy2 - cy1).max(0.0);
    let c2 = cw * cw + ch * ch;
    if !c2.is_finite() || !rho2.is_finite() || c2 <= 1e-12 {
        base
    } else {
        (base - rho2 / c2).clamp(-1.0, 1.0)
    }
}

/// Squared 3D Mahalanobis distance `r^T S^{-1} r` using pure-Rust `3x3` Cholesky factorization.
pub fn mahalanobis_3d_sq(r: [f64; 3], cov: [[f64; 3]; 3]) -> Result<f64, TrackError> {
    // Lower triangular Cholesky: S = L * L^T.
    let mut l = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let mut sum = cov[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if sum <= 1e-15 || !sum.is_finite() {
                    return Err(TrackError::InvalidArgument);
                }
                l[i][j] = libm::sqrt(sum);
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    // Forward substitution: L * y = r.
    let mut y = [0.0f64; 3];
    for i in 0..3 {
        let mut s = r[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    Ok(y[0] * y[0] + y[1] * y[1] + y[2] * y[2])
}

/// Diagonal covariance from the two 3D box sizes (sum of variances).
#[inline]
pub fn box3d_pair_cov(a: Box3D, b: Box3D) -> [[f64; 3]; 3] {
    let vx = (a.sx_m as f64) * (a.sx_m as f64) + (b.sx_m as f64) * (b.sx_m as f64);
    let vy = (a.sy_m as f64) * (a.sy_m as f64) + (b.sy_m as f64) * (b.sy_m as f64);
    let vz = (a.sz_m as f64) * (a.sz_m as f64) + (b.sz_m as f64) * (b.sz_m as f64);
    [[vx, 0.0, 0.0], [0.0, vy, 0.0], [0.0, 0.0, vz]]
}

/// Pairwise 3D Mahalanobis association cost. Invalid boxes yield `+Inf`.
pub fn mahalanobis_3d_cost(a: Box3D, b: Box3D) -> f64 {
    if !a.is_valid() || !b.is_valid() {
        return f64::INFINITY;
    }
    let r = [
        (a.cx_m as f64) - (b.cx_m as f64),
        (a.cy_m as f64) - (b.cy_m as f64),
        (a.cz_m as f64) - (b.cz_m as f64),
    ];
    match mahalanobis_3d_sq(r, box3d_pair_cov(a, b)) {
        Ok(v) if v.is_finite() => v,
        _ => f64::INFINITY,
    }
}

fn require_cost_len(rows: usize, cols: usize, out_costs: &[f64]) -> Result<usize, TrackError> {
    let need = rows.checked_mul(cols).ok_or(TrackError::LimitExceeded)?;
    if out_costs.len() < need {
        return Err(TrackError::OutputTooSmall);
    }
    Ok(need)
}

fn metric_cost_2d(tb: Box2D, db: Box2D, metric: CostMetric) -> Result<f64, TrackError> {
    match metric {
        CostMetric::IoU => Ok((1.0 - iou(tb, db)) as f64),
        CostMetric::GIoU => Ok((0.5 * (1.0 - giou(tb, db))) as f64),
        CostMetric::DIoU => Ok((0.5 * (1.0 - diou(tb, db))) as f64),
        CostMetric::Mahalanobis3d => Err(TrackError::InvalidArgument),
    }
}

/// Compute scalar `f64` pairwise association cost matrix (`rows = tracks`, `cols = dets`).
///
/// For `IoU`, cost is `1.0 - iou`. For `GIoU`/`DIoU`, cost is `0.5 * (1.0 - metric)` so values
/// stay in `[0.0, 1.0]`. `Mahalanobis3d` is rejected here because this entry point has only 2D
/// boxes. Use [`compute_cost_matrix_mahalanobis_3d`] for real 3D association.
pub fn compute_cost_matrix_scalar(
    tracks: &[Box2D],
    dets: &[Box2D],
    metric: CostMetric,
    out_costs: &mut [f64],
) -> Result<(), TrackError> {
    require_cost_len(tracks.len(), dets.len(), out_costs)?;
    if metric == CostMetric::Mahalanobis3d {
        return Err(TrackError::InvalidArgument);
    }
    let cols = dets.len();
    for (r, &tb) in tracks.iter().enumerate() {
        for (c, &db) in dets.iter().enumerate() {
            out_costs[r * cols + c] = metric_cost_2d(tb, db, metric)?;
        }
    }
    Ok(())
}

/// Compute a 3D Mahalanobis cost matrix from metric boxes.
pub fn compute_cost_matrix_mahalanobis_3d(
    tracks: &[Box3D],
    dets: &[Box3D],
    out_costs: &mut [f64],
) -> Result<(), TrackError> {
    require_cost_len(tracks.len(), dets.len(), out_costs)?;
    let cols = dets.len();
    for (r, &tb) in tracks.iter().enumerate() {
        for (c, &db) in dets.iter().enumerate() {
            out_costs[r * cols + c] = mahalanobis_3d_cost(tb, db);
        }
    }
    Ok(())
}

/// Compute batched pairwise association cost matrix (bit-exact with scalar mode).
#[inline]
pub fn compute_cost_matrix_into(
    tracks: &[Box2D],
    dets: &[Box2D],
    metric: CostMetric,
    out_costs: &mut [f64],
) -> Result<(), TrackError> {
    #[cfg(feature = "simd")]
    {
        require_cost_len(tracks.len(), dets.len(), out_costs)?;
        if metric == CostMetric::Mahalanobis3d {
            return Err(TrackError::InvalidArgument);
        }
        crate::simd::cost_matrix_soa(tracks, dets, metric, out_costs)
    }
    #[cfg(not(feature = "simd"))]
    {
        compute_cost_matrix_scalar(tracks, dets, metric, out_costs)
    }
}
