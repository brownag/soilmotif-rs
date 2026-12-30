//! Physically parameterized depth functions in property units.
//!
//! Four families cover six profile motifs: `Constant` (`[value]`), `Linear`
//! (`[surface, slope]`), `Exponential` (`[baseline, amplitude, length]`,
//! `baseline + amplitude * exp(-z / length)`) and `Gaussian`
//! (`[baseline, amplitude, center, width]`,
//! `baseline + amplitude * exp(-((z - center) / width)^2 / 2)`). Slope and
//! amplitude are signed; `length` and `width` must be greater than zero.
//!
//! Depths, tops and bottoms are physical depths in the caller's units; the
//! functions return values in the property's units. Any finite depth is
//! accepted. Each call handles one profile: `depths` (or `tops`/`bottoms`) and
//! `out` are parallel slices, and results occupy `out[..len]`.
//!
//! Each row is computed from its own inputs only, so a value never depends on
//! the other depths in the query. A row whose depth, top or bottom is NaN or
//! infinite gives `NaN` for that row only; so does `top > bottom`. A
//! zero-thickness interval (`top == bottom`) has `NaN` mean and integral
//! `0.0`. Parameter and buffer errors fail the whole call before any write.
//! Callers track profile limits and missing coverage themselves.
//!
//! Unlike the normalized curve families in [`crate::shape`], which work on a
//! 0–1 scale and may depend on the whole query, these functions are physical
//! and query-independent.
//!
//! Extreme magnitudes are not guarded. If any intermediate value overflows the
//! `f64` range (magnitudes near 1e308), the result is unreliable: it can be
//! non-finite, or finite but wrong, even when the true value is finite.

use core::f64::consts::FRAC_1_SQRT_2;
use libm::{erf, erfc, exp, expm1};

const SQRT_PI_OVER_2: f64 = 1.253_314_137_315_500_3;

/// Depth function family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthFunctionKind {
    /// `[value]`.
    Constant,
    /// `[surface, slope]`.
    Linear,
    /// `[baseline, amplitude, length]`.
    Exponential,
    /// `[baseline, amplitude, center, width]`.
    Gaussian,
}

impl DepthFunctionKind {
    /// Number of flat parameters the family takes.
    pub const fn parameter_count(self) -> usize {
        match self {
            Self::Constant => 1,
            Self::Linear => 2,
            Self::Exponential => 3,
            Self::Gaussian => 4,
        }
    }
}

/// Invalid depth-function call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthFunctionError {
    /// Wrong parameter count, or `tops` and `bottoms` differ in length.
    InvalidDimensions,
    /// A parameter is NaN or infinite.
    NonFiniteInput,
    /// `length` or `width` is zero or negative.
    InvalidScale,
    /// `out` is shorter than the query.
    OutputCapacityExceeded,
}

/// Point values at `depths`.
///
/// A NaN or infinite depth gives `NaN` for that row.
pub fn evaluate(
    kind: DepthFunctionKind,
    depths: &[f64],
    params: &[f64],
    out: &mut [f64],
) -> Result<(), DepthFunctionError> {
    validate(kind, params, depths.len(), out.len())?;
    let out = &mut out[..depths.len()];
    for (o, &z) in out.iter_mut().zip(depths) {
        *o = point(kind, z, params);
    }
    Ok(())
}

/// Interval means over `[tops[i], bottoms[i]]`.
///
/// Rows with a non-finite top or bottom, or `top >= bottom`, give `NaN`.
pub fn interval_mean(
    kind: DepthFunctionKind,
    tops: &[f64],
    bottoms: &[f64],
    params: &[f64],
    out: &mut [f64],
) -> Result<(), DepthFunctionError> {
    check_intervals(kind, tops, bottoms, params, out)?;
    let out = &mut out[..tops.len()];
    for ((o, &a), &b) in out.iter_mut().zip(tops).zip(bottoms) {
        *o = row_mean(kind, a, b, params);
    }
    Ok(())
}

/// Interval integrals (`mean * (bottom - top)`) over the same intervals.
///
/// Rows with a non-finite top or bottom, or `top > bottom`, give `NaN`;
/// zero-thickness rows give `0.0`.
pub fn interval_integral(
    kind: DepthFunctionKind,
    tops: &[f64],
    bottoms: &[f64],
    params: &[f64],
    out: &mut [f64],
) -> Result<(), DepthFunctionError> {
    check_intervals(kind, tops, bottoms, params, out)?;
    let out = &mut out[..tops.len()];
    for ((o, &a), &b) in out.iter_mut().zip(tops).zip(bottoms) {
        *o = row_integral(kind, a, b, params);
    }
    Ok(())
}

/// Parameter gradients of [`evaluate`] at `depths`.
///
/// Layout is point-major: the derivative of row `i` with respect to parameter
/// `j` is `out_grad[i * parameter_count + j]` (see `shape::jacobian_index`).
/// Only `out_grad[..depths.len() * parameter_count]` is written. A NaN or
/// infinite depth gives `NaN` in all of that row's columns. On `Err` nothing
/// is written. Checks and their order match [`evaluate`].
pub fn evaluate_param_gradient(
    kind: DepthFunctionKind,
    depths: &[f64],
    params: &[f64],
    out_grad: &mut [f64],
) -> Result<(), DepthFunctionError> {
    validate_params(kind, params)?;
    let p = kind.parameter_count();
    let n = grad_block(depths.len(), p, out_grad.len())?;
    for (row, &z) in out_grad[..n].chunks_exact_mut(p).zip(depths) {
        point_grad(kind, z, params, row);
    }
    Ok(())
}

/// Parameter gradients of [`interval_mean`] over `[tops[i], bottoms[i]]`.
///
/// Layout and errors as in [`evaluate_param_gradient`]. A row with a
/// non-finite top or bottom, or `top >= bottom` (so a zero-thickness interval),
/// gives `NaN` in all of its columns.
pub fn interval_mean_param_gradient(
    kind: DepthFunctionKind,
    tops: &[f64],
    bottoms: &[f64],
    params: &[f64],
    out_grad: &mut [f64],
) -> Result<(), DepthFunctionError> {
    if tops.len() != bottoms.len() {
        return Err(DepthFunctionError::InvalidDimensions);
    }
    validate_params(kind, params)?;
    let p = kind.parameter_count();
    let n = grad_block(tops.len(), p, out_grad.len())?;
    for ((row, &a), &b) in out_grad[..n].chunks_exact_mut(p).zip(tops).zip(bottoms) {
        mean_grad(kind, a, b, params, row);
    }
    Ok(())
}

fn check_intervals(
    kind: DepthFunctionKind,
    tops: &[f64],
    bottoms: &[f64],
    params: &[f64],
    out: &[f64],
) -> Result<(), DepthFunctionError> {
    if tops.len() != bottoms.len() {
        return Err(DepthFunctionError::InvalidDimensions);
    }
    validate(kind, params, tops.len(), out.len())
}

/// Shared checks, in order: parameter count, finite parameters, scale, output
/// capacity. Runs before any write.
fn validate(
    kind: DepthFunctionKind,
    params: &[f64],
    query_len: usize,
    out_len: usize,
) -> Result<(), DepthFunctionError> {
    validate_params(kind, params)?;
    if out_len < query_len {
        return Err(DepthFunctionError::OutputCapacityExceeded);
    }
    Ok(())
}

/// Parameter checks shared by values and gradients: count, finite, scale.
fn validate_params(kind: DepthFunctionKind, params: &[f64]) -> Result<(), DepthFunctionError> {
    if params.len() != kind.parameter_count() {
        return Err(DepthFunctionError::InvalidDimensions);
    }
    if !params.iter().all(|v| v.is_finite()) {
        return Err(DepthFunctionError::NonFiniteInput);
    }
    let scale = match kind {
        DepthFunctionKind::Exponential => Some(params[2]),
        DepthFunctionKind::Gaussian => Some(params[3]),
        DepthFunctionKind::Constant | DepthFunctionKind::Linear => None,
    };
    if scale.is_some_and(|s| s <= 0.0) {
        return Err(DepthFunctionError::InvalidScale);
    }
    Ok(())
}

/// Length of the gradient block for `rows` rows of `p` parameters, checked
/// against `out_len`.
fn grad_block(rows: usize, p: usize, out_len: usize) -> Result<usize, DepthFunctionError> {
    match rows.checked_mul(p) {
        Some(n) if n <= out_len => Ok(n),
        _ => Err(DepthFunctionError::OutputCapacityExceeded),
    }
}

fn point(kind: DepthFunctionKind, z: f64, p: &[f64]) -> f64 {
    if !z.is_finite() {
        return f64::NAN;
    }
    match kind {
        DepthFunctionKind::Constant => p[0],
        DepthFunctionKind::Linear => p[0] + p[1] * z,
        DepthFunctionKind::Exponential => {
            if p[1] == 0.0 {
                p[0]
            } else {
                p[0] + p[1] * exp(-z / p[2])
            }
        }
        DepthFunctionKind::Gaussian => {
            if p[1] == 0.0 {
                p[0]
            } else {
                let x = (z - p[2]) / p[3];
                p[0] + p[1] * exp(-0.5 * x * x)
            }
        }
    }
}

fn row_mean(kind: DepthFunctionKind, a: f64, b: f64, p: &[f64]) -> f64 {
    if !(a.is_finite() && b.is_finite()) || a >= b {
        return f64::NAN;
    }
    match kind {
        DepthFunctionKind::Constant => p[0],
        DepthFunctionKind::Linear => p[0] + p[1] * (0.5 * a + 0.5 * b),
        DepthFunctionKind::Exponential => exponential_mean(a, b, p),
        DepthFunctionKind::Gaussian => gaussian_mean(a, b, p),
    }
}

fn row_integral(kind: DepthFunctionKind, a: f64, b: f64, p: &[f64]) -> f64 {
    if !(a.is_finite() && b.is_finite()) || a > b {
        return f64::NAN;
    }
    if a == b {
        return 0.0;
    }
    row_mean(kind, a, b, p) * (b - a)
}

fn exponential_mean(a: f64, b: f64, p: &[f64]) -> f64 {
    let (baseline, amplitude, length) = (p[0], p[1], p[2]);
    if amplitude == 0.0 {
        return baseline;
    }
    let t = (b - a) / length;
    let r = if t == 0.0 { 1.0 } else { -expm1(-t) / t };
    baseline + amplitude * exp(-a / length) * r
}

fn gaussian_mean(a: f64, b: f64, p: &[f64]) -> f64 {
    let (baseline, amplitude, center, width) = (p[0], p[1], p[2], p[3]);
    if amplitude == 0.0 {
        return baseline;
    }
    baseline + amplitude * gaussian_unit_mean(a, b, center, width)
}

/// Mean of `exp(-x*x/2)` over `[a, b]` with `x = (z - center) / width`.
fn gaussian_unit_mean(a: f64, b: f64, center: f64, width: f64) -> f64 {
    let t = (b - a) / width;
    let mid = 0.5 * a + 0.5 * b;
    // Below 1e-2 the erf difference loses precision for thin intervals, so the
    // series is used there. Its absolute truncation error is negligible below the
    // switch; the relative error grows in the far tail.
    if t < 1e-2 {
        let x = (mid - center) / width;
        let g = exp(-0.5 * x * x);
        if g == 0.0 {
            // Required: for a far center the bracket is inf and 0 * inf is NaN.
            0.0
        } else {
            let x2 = x * x;
            let t2 = t * t;
            g * (1.0 + (x2 - 1.0) * t2 / 24.0 + (x2 * x2 - 6.0 * x2 + 3.0) * t2 * t2 / 1920.0)
        }
    } else {
        let lower = (a - center) / width * FRAC_1_SQRT_2;
        let upper = (b - center) / width * FRAC_1_SQRT_2;
        // Choose the erfc form that keeps precision in the tails.
        let d = if lower >= 0.0 {
            erfc(lower) - erfc(upper)
        } else if upper <= 0.0 {
            erfc(-upper) - erfc(-lower)
        } else {
            erf(upper) - erf(lower)
        };
        SQRT_PI_OVER_2 * d / t
    }
}

/// Parameter gradient of the point value at `z`, written to `r` (length `p`).
fn point_grad(kind: DepthFunctionKind, z: f64, p: &[f64], r: &mut [f64]) {
    if !z.is_finite() {
        r.fill(f64::NAN);
        return;
    }
    match kind {
        DepthFunctionKind::Constant => r[0] = 1.0,
        DepthFunctionKind::Linear => {
            r[0] = 1.0;
            r[1] = z;
        }
        DepthFunctionKind::Exponential => {
            let e = exp(-z / p[2]);
            r[0] = 1.0;
            r[1] = e;
            // Guard: an exactly zero factor makes the length column zero, not 0 * inf.
            r[2] = if e == 0.0 || p[1] == 0.0 {
                0.0
            } else {
                p[1] * e * (z / p[2]) / p[2]
            };
        }
        DepthFunctionKind::Gaussian => {
            let x = (z - p[2]) / p[3];
            let g = exp(-0.5 * x * x);
            r[0] = 1.0;
            r[1] = g;
            // Guard: a zero bell factor makes the scale columns zero, not 0 * inf.
            if g == 0.0 || p[1] == 0.0 {
                r[2] = 0.0;
                r[3] = 0.0;
            } else {
                r[2] = p[1] * g * x / p[3];
                r[3] = p[1] * g * x * x / p[3];
            }
        }
    }
}

/// Parameter gradient of the interval mean over `[a, b]`, written to `r`
/// (length `p`). Rows with no valid mean are `NaN`.
fn mean_grad(kind: DepthFunctionKind, a: f64, b: f64, p: &[f64], r: &mut [f64]) {
    if !(a.is_finite() && b.is_finite()) || a >= b {
        r.fill(f64::NAN);
        return;
    }
    match kind {
        DepthFunctionKind::Constant => r[0] = 1.0,
        DepthFunctionKind::Linear => {
            r[0] = 1.0;
            r[1] = 0.5 * a + 0.5 * b;
        }
        DepthFunctionKind::Exponential => {
            let (amplitude, length) = (p[1], p[2]);
            let t = (b - a) / length;
            let rr = if t == 0.0 { 1.0 } else { -expm1(-t) / t };
            let big_e = exp(-a / length);
            // s = (1 - e^-t (1 + t)) / t, by series below the switch.
            let s = if t < 1e-2 {
                t * (0.5
                    - t * (1.0 / 3.0
                        - t * (1.0 / 8.0 - t * (1.0 / 30.0 - t * (1.0 / 144.0 - t / 840.0)))))
            } else {
                // Guard: a zero decay factor makes the product 0, not inf * 0.
                let decay = exp(-t);
                let t_decay = if decay == 0.0 { 0.0 } else { t * decay };
                (-expm1(-t) - t_decay) / t
            };
            r[0] = 1.0;
            r[1] = big_e * rr;
            // Guard: an exactly zero factor makes the length column zero.
            r[2] = if big_e == 0.0 || amplitude == 0.0 {
                0.0
            } else {
                amplitude * big_e * ((a / length) * rr + s) / length
            };
        }
        DepthFunctionKind::Gaussian => {
            let (amplitude, center, width) = (p[1], p[2], p[3]);
            let t = (b - a) / width;
            let u = gaussian_unit_mean(a, b, center, width);
            let (uc, uw) = if t < 1e-2 {
                let mid = 0.5 * a + 0.5 * b;
                let x = (mid - center) / width;
                let g = exp(-0.5 * x * x);
                if g == 0.0 {
                    (0.0, 0.0)
                } else {
                    let (y, t2) = (x * x, t * t);
                    let uc = g
                        * x
                        * (1.0
                            + (y - 3.0) * t2 / 24.0
                            + (y * y - 10.0 * y + 15.0) * t2 * t2 / 1920.0);
                    let uw = g
                        * (y + (y * y - 5.0 * y + 2.0) * t2 / 24.0
                            + (y * y * y - 14.0 * y * y + 39.0 * y - 12.0) * t2 * t2 / 1920.0);
                    (uc, uw)
                }
            } else {
                let xa = (a - center) / width;
                let xb = (b - center) / width;
                let ga = exp(-0.5 * xa * xa);
                let gb = exp(-0.5 * xb * xb);
                // Guards, separately for each end: a zero factor gives a zero product.
                let pa = if ga == 0.0 { 0.0 } else { xa * ga };
                let pb = if gb == 0.0 { 0.0 } else { xb * gb };
                ((ga - gb) / t, u - (pb - pa) / t)
            };
            r[0] = 1.0;
            r[1] = u;
            // Guard: the scale columns are exactly zero when the amplitude is zero.
            r[2] = if amplitude == 0.0 {
                0.0
            } else {
                amplitude * uc / width
            };
            r[3] = if amplitude == 0.0 {
                0.0
            } else {
                amplitude * uw / width
            };
        }
    }
}
