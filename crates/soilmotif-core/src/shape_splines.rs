//! Allocation-free spline depth-shape evaluation and depth derivatives.
//!
//! Implements two spline families over flattened `[depth_0, value_0, ...]`
//! control points (`k >= 2` knots with strictly increasing depths):
//!
//! - **Monotone cubic Hermite spline** (Fritsch–Carlson): clamps outside
//!   `[depth_0, depth_{k-1}]` to endpoint values (depth derivative `0.0` outside)
//!   and uses harmonic-mean tangents where neighboring secant slopes share a
//!   strictly positive product.
//! - **Natural restricted cubic spline (RCS)**: solves the natural cubic
//!   spline tridiagonal system (`M[0] = M[k-1] = 0`) and linearly extrapolates
//!   with endpoint secant slopes for `k >= 3`. For `k == 2`, preserves R's
//!   endpoint-clamped value behavior (with matching `0.0` depth derivative
//!   outside `(depth_0, depth_1)`).
//!
//! # Scratch requirements
//!
//! All functions are `#![no_std]`, allocation-free, and accept caller-owned
//! `&mut [f64]` scratch slices with no fixed knot cap:
//!
//! - Monotone evaluation and depth derivatives require
//!   [`monotone_spline_scratch_len`]`(k) = k` elements (for knot tangents
//!   `tangents[0..k]`).
//! - RCS evaluation and depth derivatives require
//!   [`restricted_spline_scratch_len`]`(k) = 2 * k - 1` elements (`k` slots for
//!   second derivatives `m[0..k]`, updated in place from forward-sweep RHS `z`,
//!   plus `k - 1` slots for upper-diagonal Thomas multipliers `mu[0..k - 1]`).
//!
//! # Error semantics
//!
//! All inputs, geometry, scratch capacity, queries, and output capacity are
//! validated before any output or scratch slot is modified. On `Err`, `out` is
//! left untouched.

use crate::shape::{validate_eval_buffers, validate_spline_knots, ShapeError};

/// Minimum scratch slice length (in `f64` elements) required by
/// [`eval_monotone_cubic_spline`] and [`monotone_cubic_spline_depth_deriv`]
/// for `knots` control points (`knots >= 2`).
#[inline]
pub const fn monotone_spline_scratch_len(knots: usize) -> usize {
    knots
}

/// Minimum scratch slice length (in `f64` elements) required by
/// [`eval_restricted_cubic_spline`] and [`restricted_cubic_spline_depth_deriv`]
/// for `knots` control points (`knots >= 2`).
///
/// Allocates `knots` elements for second derivatives `m` (filled in place
/// during forward/back substitution) and `knots - 1` elements for Thomas
/// upper-diagonal multipliers `mu`, totaling `2 * knots - 1`.
#[inline]
pub const fn restricted_spline_scratch_len(knots: usize) -> usize {
    knots.saturating_mul(2).saturating_sub(1)
}

#[inline]
fn knot_depth(control_points: &[f64], index: usize) -> f64 {
    control_points[2 * index]
}

#[inline]
fn knot_value(control_points: &[f64], index: usize) -> f64 {
    control_points[2 * index + 1]
}

fn validate_spline_eval(
    depths: &[f64],
    control_points: &[f64],
    out: &[f64],
    scratch: &[f64],
    scratch_len: fn(usize) -> usize,
) -> Result<usize, ShapeError> {
    let knots = validate_spline_knots(control_points)?;
    if scratch.len() < scratch_len(knots) {
        return Err(ShapeError::ScratchCapacityExceeded);
    }
    validate_eval_buffers(depths, out)?;
    Ok(knots)
}

/// Binary-search the interval `idx` (`0 <= idx <= knots - 2`) with
/// `depth[idx] <= x < depth[idx + 1]` for `depth[0] < x < depth[knots - 1]`.
pub(crate) fn find_spline_interval(control_points: &[f64], knots: usize, x: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = knots - 1;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if knot_depth(control_points, mid) <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Compute Fritsch–Carlson knot tangents into `tangents[..knots]`.
///
/// Uses one-sided secant slopes at endpoints and the weighted harmonic mean
/// where `prev_slope * next_slope > 0.0` (setting `0.0` otherwise).
pub(crate) fn compute_monotone_tangents(
    control_points: &[f64],
    knots: usize,
    tangents: &mut [f64],
) {
    let mut prev_h = knot_depth(control_points, 1) - knot_depth(control_points, 0);
    let mut prev_slope = (knot_value(control_points, 1) - knot_value(control_points, 0)) / prev_h;
    tangents[0] = prev_slope;

    for i in 1..(knots - 1) {
        let next_h = knot_depth(control_points, i + 1) - knot_depth(control_points, i);
        let next_slope =
            (knot_value(control_points, i + 1) - knot_value(control_points, i)) / next_h;
        tangents[i] = if prev_slope * next_slope > 0.0 {
            let w_prev = 2.0 * next_h + prev_h;
            let w_next = next_h + 2.0 * prev_h;
            (w_prev + w_next) / (w_prev / prev_slope + w_next / next_slope)
        } else {
            0.0
        };
        prev_h = next_h;
        prev_slope = next_slope;
    }

    tangents[knots - 1] = prev_slope;
}

/// Solve the natural cubic spline tridiagonal system (`M[0] = M[knots - 1] = 0`)
/// into `m[..knots]` using `mu[..knots - 1]` for upper-diagonal multipliers.
pub(crate) fn solve_natural_cubic_second_derivs(
    control_points: &[f64],
    knots: usize,
    m: &mut [f64],
    mu: &mut [f64],
) {
    m[0] = 0.0;
    mu[0] = 0.0;
    m[knots - 1] = 0.0;

    let mut prev_h = knot_depth(control_points, 1) - knot_depth(control_points, 0);
    let mut prev_slope = (knot_value(control_points, 1) - knot_value(control_points, 0)) / prev_h;

    for i in 1..(knots - 1) {
        let next_h = knot_depth(control_points, i + 1) - knot_depth(control_points, i);
        let next_slope =
            (knot_value(control_points, i + 1) - knot_value(control_points, i)) / next_h;
        let mut l_i = 2.0 * (prev_h + next_h) - prev_h * mu[i - 1];
        if libm::fabs(l_i) < 1e-15 {
            l_i = 1e-15;
        }
        mu[i] = next_h / l_i;
        m[i] = (6.0 * (next_slope - prev_slope) - prev_h * m[i - 1]) / l_i;
        prev_h = next_h;
        prev_slope = next_slope;
    }

    for i in (0..(knots - 1)).rev() {
        m[i] -= mu[i] * m[i + 1];
    }
}

/// Evaluate a Fritsch–Carlson monotone cubic Hermite spline at `depths`.
///
/// Writes `depths.len()` values into `out[..depths.len()]`, leaving any
/// trailing slots untouched. Requires `scratch.len() >= monotone_spline_scratch_len(k)`
/// where `k = control_points.len() / 2`.
pub fn eval_monotone_cubic_spline(
    depths: &[f64],
    control_points: &[f64],
    out: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), ShapeError> {
    let knots = validate_spline_eval(
        depths,
        control_points,
        out,
        scratch,
        monotone_spline_scratch_len,
    )?;
    if depths.is_empty() {
        return Ok(());
    }

    let tangents = &mut scratch[..knots];
    compute_monotone_tangents(control_points, knots, tangents);

    let first_d = knot_depth(control_points, 0);
    let first_v = knot_value(control_points, 0);
    let last_d = knot_depth(control_points, knots - 1);
    let last_v = knot_value(control_points, knots - 1);

    for (slot, &x) in out[..depths.len()].iter_mut().zip(depths) {
        *slot = if x <= first_d {
            first_v
        } else if x >= last_d {
            last_v
        } else {
            let idx = find_spline_interval(control_points, knots, x);
            let d0 = knot_depth(control_points, idx);
            let d1 = knot_depth(control_points, idx + 1);
            let h = d1 - d0;
            let t = (x - d0) / h;
            let t2 = t * t;
            let t3 = t2 * t;

            let y0 = knot_value(control_points, idx);
            let y1 = knot_value(control_points, idx + 1);
            let m0 = tangents[idx];
            let m1 = tangents[idx + 1];

            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;

            h00 * y0 + h10 * h * m0 + h01 * y1 + h11 * h * m1
        };
    }

    Ok(())
}

/// Evaluate the derivative with respect to depth (`df/dx`) of a Fritsch–Carlson
/// monotone cubic Hermite spline at `depths`.
///
/// Outside `(depth_0, depth_{k-1})` (including `x <= depth_0` and
/// `x >= depth_{k-1}`), the spline is clamped to endpoint values so its depth
/// derivative is `0.0`. Requires `scratch.len() >= monotone_spline_scratch_len(k)`.
pub fn monotone_cubic_spline_depth_deriv(
    depths: &[f64],
    control_points: &[f64],
    out: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), ShapeError> {
    let knots = validate_spline_eval(
        depths,
        control_points,
        out,
        scratch,
        monotone_spline_scratch_len,
    )?;
    if depths.is_empty() {
        return Ok(());
    }

    let tangents = &mut scratch[..knots];
    compute_monotone_tangents(control_points, knots, tangents);

    let first_d = knot_depth(control_points, 0);
    let last_d = knot_depth(control_points, knots - 1);

    for (slot, &x) in out[..depths.len()].iter_mut().zip(depths) {
        *slot = if x <= first_d || x >= last_d {
            0.0
        } else {
            let idx = find_spline_interval(control_points, knots, x);
            let d0 = knot_depth(control_points, idx);
            let d1 = knot_depth(control_points, idx + 1);
            let h = d1 - d0;
            let t = (x - d0) / h;

            let y0 = knot_value(control_points, idx);
            let y1 = knot_value(control_points, idx + 1);
            let m0 = tangents[idx];
            let m1 = tangents[idx + 1];

            let dh00_dt = 6.0 * t * (t - 1.0);
            let dh10_dt = 3.0 * t * t - 4.0 * t + 1.0;
            let dh01_dt = 6.0 * t * (1.0 - t);
            let dh11_dt = 3.0 * t * t - 2.0 * t;

            (dh00_dt * y0 + dh10_dt * h * m0 + dh01_dt * y1 + dh11_dt * h * m1) / h
        };
    }

    Ok(())
}

/// Evaluate a natural restricted cubic spline (RCS) at `depths`.
///
/// For `k >= 3` knots, uses natural boundary conditions (`M[0] = M[k-1] = 0`)
/// with secant-slope linear extrapolation beyond `[depth_0, depth_{k-1}]`.
/// For `k == 2` knots, preserves R's endpoint-clamped piecewise linear
/// evaluation. Requires `scratch.len() >= restricted_spline_scratch_len(k)`.
pub fn eval_restricted_cubic_spline(
    depths: &[f64],
    control_points: &[f64],
    out: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), ShapeError> {
    let knots = validate_spline_eval(
        depths,
        control_points,
        out,
        scratch,
        restricted_spline_scratch_len,
    )?;
    if depths.is_empty() {
        return Ok(());
    }

    let first_d = knot_depth(control_points, 0);
    let first_v = knot_value(control_points, 0);
    let last_d = knot_depth(control_points, knots - 1);
    let last_v = knot_value(control_points, knots - 1);

    if knots == 2 {
        let slope = (last_v - first_v) / (last_d - first_d);
        for (slot, &x) in out[..depths.len()].iter_mut().zip(depths) {
            *slot = if x <= first_d {
                first_v
            } else if x >= last_d {
                last_v
            } else {
                first_v + slope * (x - first_d)
            };
        }
        return Ok(());
    }

    let (m, rest) = scratch.split_at_mut(knots);
    let mu = &mut rest[..knots - 1];
    solve_natural_cubic_second_derivs(control_points, knots, m, mu);

    let left_slope =
        (knot_value(control_points, 1) - first_v) / (knot_depth(control_points, 1) - first_d);
    let right_slope = (last_v - knot_value(control_points, knots - 2))
        / (last_d - knot_depth(control_points, knots - 2));

    for (slot, &x) in out[..depths.len()].iter_mut().zip(depths) {
        *slot = if x <= first_d {
            first_v + left_slope * (x - first_d)
        } else if x >= last_d {
            last_v + right_slope * (x - last_d)
        } else {
            let idx = find_spline_interval(control_points, knots, x);
            let d0 = knot_depth(control_points, idx);
            let d1 = knot_depth(control_points, idx + 1);
            let h_i = d1 - d0;
            let a = (d1 - x) / h_i;
            let b = (x - d0) / h_i;
            let y0 = knot_value(control_points, idx);
            let y1 = knot_value(control_points, idx + 1);

            a * y0
                + b * y1
                + (a * a * a - a) / 6.0 * m[idx] * h_i * h_i
                + (b * b * b - b) / 6.0 * m[idx + 1] * h_i * h_i
        };
    }

    Ok(())
}

/// Evaluate the derivative with respect to depth (`df/dx`) of a natural
/// restricted cubic spline (RCS) at `depths`.
///
/// For `k >= 3`, returns the endpoint secant slopes for `x <= depth_0` and
/// `x >= depth_{k-1}` and the analytic cubic derivative on interior intervals.
/// For `k == 2`, matches the endpoint-clamped value evaluator (`0.0` outside
/// `(depth_0, depth_1)` and the secant slope inside). Requires
/// `scratch.len() >= restricted_spline_scratch_len(k)`.
pub fn restricted_cubic_spline_depth_deriv(
    depths: &[f64],
    control_points: &[f64],
    out: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), ShapeError> {
    let knots = validate_spline_eval(
        depths,
        control_points,
        out,
        scratch,
        restricted_spline_scratch_len,
    )?;
    if depths.is_empty() {
        return Ok(());
    }

    let first_d = knot_depth(control_points, 0);
    let first_v = knot_value(control_points, 0);
    let last_d = knot_depth(control_points, knots - 1);
    let last_v = knot_value(control_points, knots - 1);

    if knots == 2 {
        let slope = (last_v - first_v) / (last_d - first_d);
        for (slot, &x) in out[..depths.len()].iter_mut().zip(depths) {
            *slot = if x <= first_d || x >= last_d {
                0.0
            } else {
                slope
            };
        }
        return Ok(());
    }

    let (m, rest) = scratch.split_at_mut(knots);
    let mu = &mut rest[..knots - 1];
    solve_natural_cubic_second_derivs(control_points, knots, m, mu);

    let left_slope =
        (knot_value(control_points, 1) - first_v) / (knot_depth(control_points, 1) - first_d);
    let right_slope = (last_v - knot_value(control_points, knots - 2))
        / (last_d - knot_depth(control_points, knots - 2));

    for (slot, &x) in out[..depths.len()].iter_mut().zip(depths) {
        *slot = if x <= first_d {
            left_slope
        } else if x >= last_d {
            right_slope
        } else {
            let idx = find_spline_interval(control_points, knots, x);
            let d0 = knot_depth(control_points, idx);
            let d1 = knot_depth(control_points, idx + 1);
            let h_i = d1 - d0;
            let a = (d1 - x) / h_i;
            let b = (x - d0) / h_i;
            let da_dx = -1.0 / h_i;
            let db_dx = 1.0 / h_i;
            let slope =
                (knot_value(control_points, idx + 1) - knot_value(control_points, idx)) / h_i;

            slope
                + (3.0 * a * a - 1.0) / 6.0 * da_dx * m[idx] * h_i * h_i
                + (3.0 * b * b - 1.0) / 6.0 * db_dx * m[idx + 1] * h_i * h_i
        };
    }

    Ok(())
}
