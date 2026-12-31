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

    /// Construct from `[cx, cy, area, aspect_ratio]`.
    #[inline]
    pub fn from_uysr(cx: f32, cy: f32, s: f32, r: f32) -> Self {
        let area = s.max(1e-6);
        let ratio = r.max(1e-4);
        let w = libm::sqrtf(area * ratio);
        let h = area / w;
        Self {
            x1: cx - 0.5 * w,
            y1: cy - 0.5 * h,
            x2: cx + 0.5 * w,
            y2: cy + 0.5 * h,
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
    if c_area <= 1e-12 {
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
    if c2 <= 1e-12 {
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

/// Compute scalar `f64` pairwise association cost matrix (`rows = tracks`, `cols = dets`).
///
/// For `IoU`, cost is `1.0 - iou`. For `GIoU`/`DIoU`, cost is `0.5 * (1.0 - metric)` so values
/// stay in `[0.0, 1.0]`.
pub fn compute_cost_matrix_scalar(
    tracks: &[Box2D],
    dets: &[Box2D],
    metric: CostMetric,
    out_costs: &mut [f64],
) {
    let cols = dets.len();
    for (r, &tb) in tracks.iter().enumerate() {
        for (c, &db) in dets.iter().enumerate() {
            let val = match metric {
                CostMetric::IoU => (1.0 - iou(tb, db)) as f64,
                CostMetric::GIoU => (0.5 * (1.0 - giou(tb, db))) as f64,
                CostMetric::DIoU => (0.5 * (1.0 - diou(tb, db))) as f64,
                CostMetric::Mahalanobis3d => (1.0 - iou(tb, db)) as f64,
            };
            out_costs[r * cols + c] = val;
        }
    }
}

/// Compute batched pairwise association cost matrix (bit-exact with scalar mode).
#[inline]
pub fn compute_cost_matrix_into(
    tracks: &[Box2D],
    dets: &[Box2D],
    metric: CostMetric,
    out_costs: &mut [f64],
) {
    #[cfg(feature = "simd")]
    {
        compute_cost_matrix_simd(tracks, dets, metric, out_costs);
    }
    #[cfg(not(feature = "simd"))]
    {
        compute_cost_matrix_scalar(tracks, dets, metric, out_costs);
    }
}

#[cfg(feature = "simd")]
fn compute_cost_matrix_simd(
    tracks: &[Box2D],
    dets: &[Box2D],
    metric: CostMetric,
    out_costs: &mut [f64],
) {
    let cols = dets.len();
    for (r, &tb) in tracks.iter().enumerate() {
        let row = &mut out_costs[r * cols..(r + 1) * cols];
        let mut c = 0usize;
        while c + 4 <= cols {
            for k in 0..4 {
                let db = dets[c + k];
                row[c + k] = match metric {
                    CostMetric::IoU | CostMetric::Mahalanobis3d => (1.0 - iou(tb, db)) as f64,
                    CostMetric::GIoU => (0.5 * (1.0 - giou(tb, db))) as f64,
                    CostMetric::DIoU => (0.5 * (1.0 - diou(tb, db))) as f64,
                };
            }
            c += 4;
        }
        while c < cols {
            let db = dets[c];
            row[c] = match metric {
                CostMetric::IoU | CostMetric::Mahalanobis3d => (1.0 - iou(tb, db)) as f64,
                CostMetric::GIoU => (0.5 * (1.0 - giou(tb, db))) as f64,
                CostMetric::DIoU => (0.5 * (1.0 - diou(tb, db))) as f64,
            };
            c += 1;
        }
    }
}
