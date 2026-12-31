//! Native rectangular Jonker-Volgenant linear assignment with implicit rejection.
//!
//! Solves `m x n` assignment minimizing matched costs plus `reject_cost` for every
//! unmatched row (without expanding the matrix to `(m + n) x (m + n)`), using `f64` dual
//! variables and caller-reusable `O(m + n)` workspace slices.

use crate::error::TrackError;

/// Maximum rows or columns accepted by the rectangular JV solver.
pub const MAX_JV_DIM: usize = 4096;
/// Absolute bound on finite JV costs and `reject_cost` so reduced costs cannot overflow.
pub const MAX_JV_ABS_COST: f64 = 1.0e12;

/// Validate JV dimensions, buffer lengths, `reject_cost`, and the finite cost domain.
pub fn validate_jv_inputs(
    costs: &[f64],
    rows: usize,
    cols: usize,
    reject_cost: f64,
    out_row_match: &[i32],
    out_col_match: &[i32],
) -> Result<usize, TrackError> {
    if rows > MAX_JV_DIM || cols > MAX_JV_DIM {
        return Err(TrackError::LimitExceeded);
    }
    if !reject_cost.is_finite() || reject_cost.abs() > MAX_JV_ABS_COST {
        return Err(TrackError::InvalidArgument);
    }
    let need = rows.checked_mul(cols).ok_or(TrackError::LimitExceeded)?;
    if costs.len() < need || out_row_match.len() < rows || out_col_match.len() < cols {
        return Err(TrackError::OutputTooSmall);
    }
    for &val in &costs[..need] {
        if val.is_finite() && val.abs() > MAX_JV_ABS_COST {
            return Err(TrackError::InvalidArgument);
        }
    }
    Ok(need)
}

/// Reusable zero-allocation workspace for rectangular Jonker-Volgenant assignment.
pub struct JvWorkspace<const MAX_M: usize, const MAX_N: usize> {
    pub u: [f64; MAX_M],
    pub v: [f64; MAX_N],
    pub min_slack: [f64; MAX_N],
    pub prev_col: [i32; MAX_N],
    pub visited_col: [bool; MAX_N],
}

impl<const MAX_M: usize, const MAX_N: usize> Default for JvWorkspace<MAX_M, MAX_N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_M: usize, const MAX_N: usize> JvWorkspace<MAX_M, MAX_N> {
    /// Construct a zeroed reusable workspace.
    pub const fn new() -> Self {
        Self {
            u: [0.0; MAX_M],
            v: [0.0; MAX_N],
            min_slack: [0.0; MAX_N],
            prev_col: [-1; MAX_N],
            visited_col: [false; MAX_N],
        }
    }

    /// Solve `rows x cols` rectangular assignment with implicit row rejection at `reject_cost`.
    ///
    /// Writes matched column index (or `-1` if rejected/unmatched) into `out_row_match[..rows]`
    /// and matched row index (or `-1`) into `out_col_match[..cols]`.
    /// Returns the total objective cost (matched edge costs + `reject_cost` per unmatched row).
    pub fn solve(
        &mut self,
        costs: &[f64],
        rows: usize,
        cols: usize,
        reject_cost: f64,
        out_row_match: &mut [i32],
        out_col_match: &mut [i32],
    ) -> Result<f64, TrackError> {
        if rows > MAX_M || cols > MAX_N {
            return Err(TrackError::LimitExceeded);
        }
        validate_jv_inputs(costs, rows, cols, reject_cost, out_row_match, out_col_match)?;
        out_row_match[..rows].fill(-1);
        out_col_match[..cols].fill(-1);
        if rows == 0 {
            return Ok(0.0);
        }
        if cols == 0 {
            return Ok((rows as f64) * reject_cost);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            if crate::simd::avx512_available() {
                return Ok(unsafe {
                    self.solve_validated_unchecked(
                        costs,
                        rows,
                        cols,
                        reject_cost,
                        out_row_match,
                        out_col_match,
                    )
                });
            }
        }
        #[cfg(all(
            feature = "simd",
            not(all(target_arch = "x86_64", target_feature = "sse2"))
        ))]
        {
            return Ok(unsafe {
                self.solve_validated_unchecked(
                    costs,
                    rows,
                    cols,
                    reject_cost,
                    out_row_match,
                    out_col_match,
                )
            });
        }

        #[cfg(not(all(
            feature = "simd",
            not(all(target_arch = "x86_64", target_feature = "sse2"))
        )))]
        {
            // Initialize feasible duals: u[r] <= reject_cost, u[r] + v[j] <= C[r, j], v[j] <= 0.
            for (r, ur) in self.u.iter_mut().enumerate().take(rows) {
                let mut min_c = reject_cost;
                let base = r * cols;
                for &val in &costs[base..base + cols] {
                    if val.is_finite() && val < min_c {
                        min_c = val;
                    }
                }
                *ur = min_c;
            }
            self.v[..cols].fill(0.0);

            for i in 0..rows {
                self.min_slack[..cols].fill(f64::INFINITY);
                self.prev_col[..cols].fill(-1);
                self.visited_col[..cols].fill(false);

                let mut cur_row = i;
                let mut prev_from_cur_row: i32 = -1;
                let mut d = 0.0f64;
                let mut best_rej = reject_cost - self.u[i];
                let mut rej_pred_col: i32 = -1;
                let sink_is_reject: bool;
                let sink_col: i32;

                loop {
                    let base = cur_row * cols;
                    let u_cur = self.u[cur_row];
                    let rej_cand = d + (reject_cost - u_cur);
                    if rej_cand < best_rej {
                        best_rej = rej_cand;
                        rej_pred_col = prev_from_cur_row;
                    }

                    jv_expand_slack(
                        &costs[base..base + cols],
                        &self.visited_col[..cols],
                        u_cur,
                        &self.v[..cols],
                        d,
                        prev_from_cur_row,
                        &mut self.min_slack[..cols],
                        &mut self.prev_col[..cols],
                    );
                    let (best_j, best_val) =
                        jv_pick_argmin(&self.min_slack[..cols], &self.visited_col[..cols]);

                    match best_j {
                        Some(j_star) if best_val < best_rej => {
                            self.visited_col[j_star] = true;
                            d = best_val;
                            let matched_r = out_col_match[j_star];
                            if matched_r < 0 {
                                sink_is_reject = false;
                                sink_col = j_star as i32;
                                break;
                            }
                            cur_row = matched_r as usize;
                            prev_from_cur_row = j_star as i32;
                        }
                        _ => {
                            d = best_rej;
                            sink_is_reject = true;
                            sink_col = -1;
                            break;
                        }
                    }
                }

                // Dual update preserving complementary slackness and implicit rejection bounds.
                let delta = d;
                self.u[i] += delta;
                for j in 0..cols {
                    if self.visited_col[j] {
                        let slack = delta - self.min_slack[j];
                        let matched_r = out_col_match[j];
                        if matched_r >= 0 {
                            self.u[matched_r as usize] += slack;
                        }
                        self.v[j] -= slack;
                    }
                }

                // Augment matching along shortest path.
                let mut c = if sink_is_reject {
                    if rej_pred_col >= 0 {
                        let old_r = out_col_match[rej_pred_col as usize] as usize;
                        out_row_match[old_r] = -1;
                    }
                    rej_pred_col
                } else {
                    sink_col
                };
                while c >= 0 {
                    let cu = c as usize;
                    let pc = self.prev_col[cu];
                    let pr = if pc < 0 {
                        i
                    } else {
                        out_col_match[pc as usize] as usize
                    };
                    out_row_match[pr] = c;
                    out_col_match[cu] = pr as i32;
                    c = pc;
                }
            }

            // Compute exact primal objective cost.
            let mut total = 0.0f64;
            for (r, &m) in out_row_match.iter().enumerate().take(rows) {
                if m >= 0 {
                    total += costs[r * cols + (m as usize)];
                } else {
                    total += reject_cost;
                }
            }
            Ok(total)
        }
    }

    /// Solve assignment by evaluating each cost row on demand into `O(MAX_N)` scratch.
    ///
    /// `fill_row(r, row)` must write `cols` costs for track/row `r`. This path does not
    /// need a dense `rows * cols` matrix, so `no_std` trackers can associate past
    /// [`crate::tracker::MAX_NOSTD_PAIRS`].
    pub fn solve_with_rows<F>(
        &mut self,
        rows: usize,
        cols: usize,
        reject_cost: f64,
        mut fill_row: F,
        out_row_match: &mut [i32],
        out_col_match: &mut [i32],
    ) -> Result<f64, TrackError>
    where
        F: FnMut(usize, &mut [f64]),
    {
        if rows > MAX_M || cols > MAX_N {
            return Err(TrackError::LimitExceeded);
        }
        if rows > MAX_JV_DIM || cols > MAX_JV_DIM {
            return Err(TrackError::LimitExceeded);
        }
        if !reject_cost.is_finite() || reject_cost.abs() > MAX_JV_ABS_COST {
            return Err(TrackError::InvalidArgument);
        }
        if out_row_match.len() < rows || out_col_match.len() < cols {
            return Err(TrackError::OutputTooSmall);
        }
        out_row_match[..rows].fill(-1);
        out_col_match[..cols].fill(-1);
        if rows == 0 {
            return Ok(0.0);
        }
        if cols == 0 {
            return Ok((rows as f64) * reject_cost);
        }

        let mut scratch = [0.0f64; MAX_N];
        for (r, ur) in self.u.iter_mut().enumerate().take(rows) {
            fill_row(r, &mut scratch[..cols]);
            let mut min_c = reject_cost;
            for &val in &scratch[..cols] {
                if val.is_finite() && val.abs() > MAX_JV_ABS_COST {
                    return Err(TrackError::InvalidArgument);
                }
                if val.is_finite() && val < min_c {
                    min_c = val;
                }
            }
            *ur = min_c;
        }
        self.v[..cols].fill(0.0);

        for i in 0..rows {
            self.min_slack[..cols].fill(f64::INFINITY);
            self.prev_col[..cols].fill(-1);
            self.visited_col[..cols].fill(false);

            let mut cur_row = i;
            let mut prev_from_cur_row: i32 = -1;
            let mut d = 0.0f64;
            let mut best_rej = reject_cost - self.u[i];
            let mut rej_pred_col: i32 = -1;
            let sink_is_reject: bool;
            let sink_col: i32;

            loop {
                fill_row(cur_row, &mut scratch[..cols]);
                let u_cur = self.u[cur_row];
                let rej_cand = d + (reject_cost - u_cur);
                if rej_cand < best_rej {
                    best_rej = rej_cand;
                    rej_pred_col = prev_from_cur_row;
                }

                jv_expand_slack(
                    &scratch[..cols],
                    &self.visited_col[..cols],
                    u_cur,
                    &self.v[..cols],
                    d,
                    prev_from_cur_row,
                    &mut self.min_slack[..cols],
                    &mut self.prev_col[..cols],
                );
                let (best_j, best_val) =
                    jv_pick_argmin(&self.min_slack[..cols], &self.visited_col[..cols]);

                match best_j {
                    Some(j_star) if best_val < best_rej => {
                        self.visited_col[j_star] = true;
                        d = best_val;
                        let matched_r = out_col_match[j_star];
                        if matched_r < 0 {
                            sink_is_reject = false;
                            sink_col = j_star as i32;
                            break;
                        }
                        cur_row = matched_r as usize;
                        prev_from_cur_row = j_star as i32;
                    }
                    _ => {
                        d = best_rej;
                        sink_is_reject = true;
                        sink_col = -1;
                        break;
                    }
                }
            }

            let delta = d;
            self.u[i] += delta;
            for j in 0..cols {
                if self.visited_col[j] {
                    let slack = delta - self.min_slack[j];
                    let matched_r = out_col_match[j];
                    if matched_r >= 0 {
                        self.u[matched_r as usize] += slack;
                    }
                    self.v[j] -= slack;
                }
            }

            let mut c = if sink_is_reject {
                if rej_pred_col >= 0 {
                    let old_r = out_col_match[rej_pred_col as usize] as usize;
                    out_row_match[old_r] = -1;
                }
                rej_pred_col
            } else {
                sink_col
            };
            while c >= 0 {
                let cu = c as usize;
                let pc = self.prev_col[cu];
                let pr = if pc < 0 {
                    i
                } else {
                    out_col_match[pc as usize] as usize
                };
                out_row_match[pr] = c;
                out_col_match[cu] = pr as i32;
                c = pc;
            }
        }

        let mut total = 0.0f64;
        for (r, &m) in out_row_match.iter().enumerate().take(rows) {
            if m >= 0 {
                fill_row(r, &mut scratch[..cols]);
                total += scratch[m as usize];
            } else {
                total += reject_cost;
            }
        }
        Ok(total)
    }

    /// Hot path after [`validate_jv_inputs`]. Caller guarantees dimensions and lengths.
    #[cfg(feature = "simd")]
    #[cfg_attr(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_feature(enable = "avx512f,avx512bw,avx512vl")
    )]
    unsafe fn solve_validated_unchecked(
        &mut self,
        costs: &[f64],
        rows: usize,
        cols: usize,
        reject_cost: f64,
        out_row_match: &mut [i32],
        out_col_match: &mut [i32],
    ) -> f64 {
        for r in 0..rows {
            let mut min_c = reject_cost;
            let base = r * cols;
            for c in 0..cols {
                let val = unsafe { *costs.get_unchecked(base + c) };
                if val.is_finite() && val < min_c {
                    min_c = val;
                }
            }
            unsafe {
                *self.u.get_unchecked_mut(r) = min_c;
            }
        }
        for c in 0..cols {
            unsafe {
                *self.v.get_unchecked_mut(c) = 0.0;
            }
        }

        for i in 0..rows {
            for c in 0..cols {
                unsafe {
                    *self.min_slack.get_unchecked_mut(c) = f64::INFINITY;
                    *self.prev_col.get_unchecked_mut(c) = -1;
                    *self.visited_col.get_unchecked_mut(c) = false;
                }
            }

            let mut cur_row = i;
            let mut prev_from_cur_row: i32 = -1;
            let mut d = 0.0f64;
            let mut best_rej = reject_cost - unsafe { *self.u.get_unchecked(i) };
            let mut rej_pred_col: i32 = -1;
            let sink_is_reject: bool;
            let sink_col: i32;

            loop {
                let base = cur_row * cols;
                let u_cur = unsafe { *self.u.get_unchecked(cur_row) };
                let rej_cand = d + (reject_cost - u_cur);
                if rej_cand < best_rej {
                    best_rej = rej_cand;
                    rej_pred_col = prev_from_cur_row;
                }

                jv_expand_slack(
                    unsafe { costs.get_unchecked(base..base + cols) },
                    unsafe { self.visited_col.get_unchecked(..cols) },
                    u_cur,
                    unsafe { self.v.get_unchecked(..cols) },
                    d,
                    prev_from_cur_row,
                    unsafe { self.min_slack.get_unchecked_mut(..cols) },
                    unsafe { self.prev_col.get_unchecked_mut(..cols) },
                );
                let (best_j, best_val) =
                    jv_pick_argmin(unsafe { self.min_slack.get_unchecked(..cols) }, unsafe {
                        self.visited_col.get_unchecked(..cols)
                    });

                match best_j {
                    Some(j_star) if best_val < best_rej => {
                        unsafe {
                            *self.visited_col.get_unchecked_mut(j_star) = true;
                        }
                        d = best_val;
                        let matched_r = unsafe { *out_col_match.get_unchecked(j_star) };
                        if matched_r < 0 {
                            sink_is_reject = false;
                            sink_col = j_star as i32;
                            break;
                        }
                        cur_row = matched_r as usize;
                        prev_from_cur_row = j_star as i32;
                    }
                    _ => {
                        d = best_rej;
                        sink_is_reject = true;
                        sink_col = -1;
                        break;
                    }
                }
            }

            let delta = d;
            unsafe {
                *self.u.get_unchecked_mut(i) += delta;
            }
            for j in 0..cols {
                if unsafe { *self.visited_col.get_unchecked(j) } {
                    let slack = delta - unsafe { *self.min_slack.get_unchecked(j) };
                    let matched_r = unsafe { *out_col_match.get_unchecked(j) };
                    if matched_r >= 0 {
                        unsafe {
                            *self.u.get_unchecked_mut(matched_r as usize) += slack;
                        }
                    }
                    unsafe {
                        *self.v.get_unchecked_mut(j) -= slack;
                    }
                }
            }

            let mut c = if sink_is_reject {
                if rej_pred_col >= 0 {
                    let old_r =
                        unsafe { *out_col_match.get_unchecked(rej_pred_col as usize) } as usize;
                    unsafe {
                        *out_row_match.get_unchecked_mut(old_r) = -1;
                    }
                }
                rej_pred_col
            } else {
                sink_col
            };
            while c >= 0 {
                let cu = c as usize;
                let pc = unsafe { *self.prev_col.get_unchecked(cu) };
                let pr = if pc < 0 {
                    i
                } else {
                    unsafe { *out_col_match.get_unchecked(pc as usize) as usize }
                };
                unsafe {
                    *out_row_match.get_unchecked_mut(pr) = c;
                    *out_col_match.get_unchecked_mut(cu) = pr as i32;
                }
                c = pc;
            }
        }

        let mut total = 0.0f64;
        for r in 0..rows {
            let m = unsafe { *out_row_match.get_unchecked(r) };
            if m >= 0 {
                total += unsafe { *costs.get_unchecked(r * cols + m as usize) };
            } else {
                total += reject_cost;
            }
        }
        total
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn jv_expand_slack(
    costs_row: &[f64],
    visited: &[bool],
    u_cur: f64,
    v: &[f64],
    d: f64,
    prev_from_cur_row: i32,
    min_slack: &mut [f64],
    prev_col: &mut [i32],
) {
    #[cfg(feature = "simd")]
    {
        crate::simd::jv_update_slack(
            costs_row,
            visited,
            u_cur,
            v,
            d,
            prev_from_cur_row,
            min_slack,
            prev_col,
        );
    }
    #[cfg(not(feature = "simd"))]
    {
        for j in 0..costs_row.len() {
            if visited[j] {
                continue;
            }
            let c = costs_row[j];
            if c.is_finite() {
                let cand = d + (c - u_cur - v[j]);
                if cand < min_slack[j] {
                    min_slack[j] = cand;
                    prev_col[j] = prev_from_cur_row;
                }
            }
        }
    }
}

#[inline(always)]
fn jv_pick_argmin(min_slack: &[f64], visited: &[bool]) -> (Option<usize>, f64) {
    #[cfg(feature = "simd")]
    {
        crate::simd::jv_argmin_slack(min_slack, visited)
    }
    #[cfg(not(feature = "simd"))]
    {
        let mut best_j: Option<usize> = None;
        let mut best_val = f64::INFINITY;
        for j in 0..min_slack.len() {
            if visited[j] {
                continue;
            }
            if min_slack[j] < best_val {
                best_val = min_slack[j];
                best_j = Some(j);
            }
        }
        (best_j, best_val)
    }
}

/// Convenience `alloc`-backed entry point for arbitrary rectangular dimensions.
#[cfg(feature = "alloc")]
pub fn solve_rect_jv(
    costs: &[f64],
    rows: usize,
    cols: usize,
    reject_cost: f64,
    out_row_match: &mut [i32],
    out_col_match: &mut [i32],
) -> Result<f64, TrackError> {
    use alloc::vec;
    validate_jv_inputs(costs, rows, cols, reject_cost, out_row_match, out_col_match)?;
    out_row_match[..rows].fill(-1);
    out_col_match[..cols].fill(-1);
    if rows == 0 {
        return Ok(0.0);
    }
    if cols == 0 {
        return Ok((rows as f64) * reject_cost);
    }

    let mut u = vec![0.0f64; rows];
    let mut v = vec![0.0f64; cols];
    let mut min_slack = vec![0.0f64; cols];
    let mut prev_col = vec![-1i32; cols];
    let mut visited_col = vec![false; cols];

    for (r, ur) in u.iter_mut().enumerate() {
        let mut min_c = reject_cost;
        for &val in &costs[r * cols..(r + 1) * cols] {
            if val.is_finite() && val < min_c {
                min_c = val;
            }
        }
        *ur = min_c;
    }

    for i in 0..rows {
        min_slack.fill(f64::INFINITY);
        prev_col.fill(-1);
        visited_col.fill(false);

        let mut cur_row = i;
        let mut prev_from_cur_row: i32 = -1;
        let mut d = 0.0f64;
        let mut best_rej = reject_cost - u[i];
        let mut rej_pred_col: i32 = -1;
        let sink_is_reject: bool;
        let sink_col: i32;

        loop {
            let base = cur_row * cols;
            let u_cur = u[cur_row];
            let rej_cand = d + (reject_cost - u_cur);
            if rej_cand < best_rej {
                best_rej = rej_cand;
                rej_pred_col = prev_from_cur_row;
            }

            jv_expand_slack(
                &costs[base..base + cols],
                &visited_col,
                u_cur,
                &v,
                d,
                prev_from_cur_row,
                &mut min_slack,
                &mut prev_col,
            );
            let (best_j, best_val) = jv_pick_argmin(&min_slack, &visited_col);

            match best_j {
                Some(j_star) if best_val < best_rej => {
                    visited_col[j_star] = true;
                    d = best_val;
                    let matched_r = out_col_match[j_star];
                    if matched_r < 0 {
                        sink_is_reject = false;
                        sink_col = j_star as i32;
                        break;
                    }
                    cur_row = matched_r as usize;
                    prev_from_cur_row = j_star as i32;
                }
                _ => {
                    d = best_rej;
                    sink_is_reject = true;
                    sink_col = -1;
                    break;
                }
            }
        }

        let delta = d;
        u[i] += delta;
        for j in 0..cols {
            if visited_col[j] {
                let slack = delta - min_slack[j];
                let matched_r = out_col_match[j];
                if matched_r >= 0 {
                    u[matched_r as usize] += slack;
                }
                v[j] -= slack;
            }
        }

        let mut c = if sink_is_reject {
            if rej_pred_col >= 0 {
                let old_r = out_col_match[rej_pred_col as usize] as usize;
                out_row_match[old_r] = -1;
            }
            rej_pred_col
        } else {
            sink_col
        };
        while c >= 0 {
            let cu = c as usize;
            let pc = prev_col[cu];
            let pr = if pc < 0 {
                i
            } else {
                out_col_match[pc as usize] as usize
            };
            out_row_match[pr] = c;
            out_col_match[cu] = pr as i32;
            c = pc;
        }
    }

    let mut total = 0.0f64;
    for (r, &m) in out_row_match.iter().enumerate().take(rows) {
        if m >= 0 {
            total += costs[r * cols + (m as usize)];
        } else {
            total += reject_cost;
        }
    }
    Ok(total)
}
