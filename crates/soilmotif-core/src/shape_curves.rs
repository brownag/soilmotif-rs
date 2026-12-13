//! Allocation-free value evaluators for the parametric shape families.
//!
//! Every evaluator has the signature
//! `fn(depths: &[f64], params: &[f64], ascending: bool, out: &mut [f64]) -> Result<(), ShapeError>`
//! and follows the contract in [`crate::shape`]: parameters, queries, and
//! output capacity are validated before any write, results occupy
//! `out[..depths.len()]`, and `!ascending` returns `1 - value`.
//!
//! Intentional deviations from the R reference (`R/shape.R`):
//! - `exponential` normalizes in a log-shifted space and returns `0.0` (before
//!   inversion) when the normalization range is zero, instead of `NaN`.
//! - `sigmoid`/`wetting_front` reject `start_depth >= end_depth` with
//!   [`ShapeError::InvalidGeometry`].
//! - `abrupt` rejects negative widths; `peak`/`minimax` reject widths `<= 0`
//!   with [`ShapeError::InvalidWidth`]. `peak` normalizes in log space so it
//!   never yields `0 / 0`.

use crate::shape::{validate_eval_buffers, validate_finite_params, ShapeError, ShapeKind};

const WIDTH_FLOOR: f64 = 1e-6;
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

fn validate(
    kind: ShapeKind,
    depths: &[f64],
    params: &[f64],
    out: &[f64],
) -> Result<(), ShapeError> {
    kind.parameter_count(params)?;
    validate_finite_params(params)?;
    validate_eval_buffers(depths, out)
}

fn depth_range(depths: &[f64]) -> (f64, f64) {
    depths
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &d| {
            (lo.min(d), hi.max(d))
        })
}

fn clamp_to_range(x: f64, lo: f64, hi: f64) -> f64 {
    lo.max(hi.min(x))
}

fn dnorm(x: f64, mean: f64, sd: f64) -> f64 {
    let z = (x - mean) / sd;
    INV_SQRT_2PI / sd * libm::exp(-0.5 * z * z)
}

fn plogis(x: f64, location: f64, scale: f64) -> f64 {
    let z = (x - location) / scale;
    if z >= 0.0 {
        1.0 / (1.0 + libm::exp(-z))
    } else {
        let e = libm::exp(z);
        e / (1.0 + e)
    }
}

fn finish(out: &mut [f64], ascending: bool) {
    if !ascending {
        for v in out.iter_mut() {
            *v = 1.0 - *v;
        }
    }
}

/// Constant profile `[level]`, clamped to `[0, 1]` after inversion.
pub fn eval_uniform(
    depths: &[f64],
    params: &[f64],
    ascending: bool,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    validate(ShapeKind::Uniform, depths, params, out)?;
    let level = if ascending {
        params[0]
    } else {
        1.0 - params[0]
    };
    let level = level.clamp(0.0, 1.0);
    out[..depths.len()].fill(level);
    Ok(())
}

/// Linear ramp `[start_depth, end_depth]` clamped to `[0, 1]`.
pub fn eval_gradational(
    depths: &[f64],
    params: &[f64],
    ascending: bool,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    validate(ShapeKind::Gradational, depths, params, out)?;
    let start = params[0];
    let mut range = params[1] - start;
    if libm::fabs(range) < 1e-10 {
        range = 1.0;
    }
    let out = &mut out[..depths.len()];
    for (o, &d) in out.iter_mut().zip(depths) {
        *o = ((d - start) / range).clamp(0.0, 1.0);
    }
    finish(out, ascending);
    Ok(())
}

/// Depth-normalized exponential `[c0, k]`: `c0 * exp(-k d)` min-max scaled.
pub fn eval_exponential(
    depths: &[f64],
    params: &[f64],
    ascending: bool,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    validate(ShapeKind::Exponential, depths, params, out)?;
    let (c0, k) = (params[0], params[1]);
    let out = &mut out[..depths.len()];
    // Shift exponents by their maximum so the largest term is exactly 1.
    let shift = depths.iter().fold(f64::NEG_INFINITY, |m, &d| m.max(-k * d));
    let e_min = depths
        .iter()
        .fold(f64::INFINITY, |m, &d| m.min(libm::exp(-k * d - shift)));
    let span = 1.0 - e_min;
    for (o, &d) in out.iter_mut().zip(depths) {
        *o = if c0 == 0.0 || !(span > 0.0) {
            0.0
        } else {
            let e = libm::exp(-k * d - shift);
            if c0 > 0.0 {
                (e - e_min) / span
            } else {
                (1.0 - e) / span
            }
        };
    }
    finish(out, ascending);
    Ok(())
}

/// Piecewise-quadratic S-curve `[start_depth, end_depth]`
/// (requires `start_depth < end_depth`).
pub fn eval_sigmoid(
    depths: &[f64],
    params: &[f64],
    ascending: bool,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    validate(ShapeKind::Sigmoid, depths, params, out)?;
    let (a, b) = (params[0], params[1]);
    if a >= b {
        return Err(ShapeError::InvalidGeometry);
    }
    let mid = (a + b) / 2.0;
    let w = b - a;
    let out = &mut out[..depths.len()];
    for (o, &d) in out.iter_mut().zip(depths) {
        *o = if d < a {
            0.0
        } else if d > b {
            1.0
        } else if d < mid {
            let t = (d - a) / w;
            2.0 * t * t
        } else {
            let t = (d - b) / w;
            1.0 - 2.0 * t * t
        };
    }
    finish(out, ascending);
    Ok(())
}

/// Alias of [`eval_sigmoid`].
pub fn eval_wetting_front(
    depths: &[f64],
    params: &[f64],
    ascending: bool,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    eval_sigmoid(depths, params, ascending, out)
}

/// Hard (`width <= 1e-6` or omitted) or logistic step
/// `[depth_discontinuity, width?]`; the discontinuity is clamped to the depth range.
pub fn eval_abrupt(
    depths: &[f64],
    params: &[f64],
    ascending: bool,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    validate(ShapeKind::Abrupt, depths, params, out)?;
    let width = params.get(1).copied().unwrap_or(0.0);
    if width < 0.0 {
        return Err(ShapeError::InvalidWidth);
    }
    let (lo, hi) = depth_range(depths);
    let disc = clamp_to_range(params[0], lo, hi);
    let out = &mut out[..depths.len()];
    let hard = width <= WIDTH_FLOOR;
    for (o, &d) in out.iter_mut().zip(depths) {
        *o = if hard {
            if d >= disc {
                1.0
            } else {
                0.0
            }
        } else {
            plogis(d, disc, width)
        };
    }
    finish(out, ascending);
    Ok(())
}

/// Gaussian peak `[depth_max, width]` normalized to a maximum of 1.
pub fn eval_peak(
    depths: &[f64],
    params: &[f64],
    ascending: bool,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    validate(ShapeKind::Peak, depths, params, out)?;
    if params[1] <= 0.0 {
        return Err(ShapeError::InvalidWidth);
    }
    let width = params[1].max(WIDTH_FLOOR);
    let (lo, hi) = depth_range(depths);
    let mu = clamp_to_range(params[0], lo, hi);
    // dnorm(d) / max(dnorm) == exp(-(z^2 - min z^2) / 2); never 0 / 0.
    let z2_min = depths.iter().fold(f64::INFINITY, |m, &d| {
        let z = (d - mu) / width;
        m.min(z * z)
    });
    let out = &mut out[..depths.len()];
    for (o, &d) in out.iter_mut().zip(depths) {
        let z = (d - mu) / width;
        *o = libm::exp(-0.5 * (z * z - z2_min));
    }
    finish(out, ascending);
    Ok(())
}

/// Valley-and-peak `[depth_min, width_min, depth_max, width_max]`:
/// `(1 - dnorm_valley + dnorm_peak) / 2`, divided by its maximum when `> 1e-10`.
pub fn eval_minimax(
    depths: &[f64],
    params: &[f64],
    ascending: bool,
    out: &mut [f64],
) -> Result<(), ShapeError> {
    validate(ShapeKind::Minimax, depths, params, out)?;
    if params[1] <= 0.0 || params[3] <= 0.0 {
        return Err(ShapeError::InvalidWidth);
    }
    let (lo, hi) = depth_range(depths);
    let mu_min = clamp_to_range(params[0], lo, hi);
    let mu_max = clamp_to_range(params[2], lo, hi);
    let w_min = params[1].max(WIDTH_FLOOR);
    let w_max = params[3].max(WIDTH_FLOOR);
    let combined = |d: f64| (1.0 - dnorm(d, mu_min, w_min) + dnorm(d, mu_max, w_max)) / 2.0;
    let max_c = depths
        .iter()
        .fold(f64::NEG_INFINITY, |m, &d| m.max(combined(d)));
    let out = &mut out[..depths.len()];
    for (o, &d) in out.iter_mut().zip(depths) {
        let c = combined(d);
        *o = if max_c > 1e-10 { c / max_c } else { c };
    }
    finish(out, ascending);
    Ok(())
}
