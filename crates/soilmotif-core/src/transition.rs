//! Plateau-and-transition profiles for bounded and compositional properties.
//!
//! Each horizon has a flat middle, the plateau. Across a boundary between
//! touching horizons, two quadratic ramps meet with equal value and slope in
//! depth. [`fit`] solves the plateaus so that the curve matches every horizon
//! average in the original units. A profile takes one or more parts, and all
//! parts share the same ramps.
//!
//! On [`Scale::Original`], a curve stays inside the range of its plateaus, and
//! the parts of a composition keep their total at every depth. Where a plateau
//! would leave the limits, the transitions around that horizon are narrowed,
//! down to a step if needed.
//!
//! On [`Scale::LogRatio`], ramps are straight in the logarithms of the parts (or
//! in the logit of a bounded property). Every isometric log-ratio basis gives
//! this same curve, so none is chosen here. It needs averages strictly inside
//! the limits. Transitions are narrowed where a part's plateau would be more
//! than 1000 times above or below its average.
//!
//! A ramp is stored as a fraction of its horizon's thickness. Where bulk density
//! is constant within a horizon, those fractions are the same in depth and in
//! mass, so one fit serves means weighted by depth, fine-earth mass or mineral
//! mass; see [`interval_mean`].
//!
//! The transition width is an assumption unless boundary distinctness was
//! observed. Arrays of parts are row-major, `[horizon * parts + part]`.

use crate::csr::MAX_H;
use libm::{exp, fabs, log};

/// Most parts in one profile.
pub const MAX_PARTS: usize = 16;

/// Halvings of a transition before it becomes a step.
const MAX_HALVINGS: u8 = 10;
const MAX_ITERATIONS: usize = 50;
/// Largest distance of a plateau from its average on the log-ratio scale:
/// ln(1000). Wider transitions than this allows fit only on paper.
const MAX_SHIFT: f64 = 6.907_755_278_982_137;
/// Largest change of a plateau in one iteration, in log units.
const MAX_STEP: f64 = 2.0;

/// 12-point Gauss-Legendre rule on `[0, 1]`: offset from the middle, weight.
const GL12: [(f64, f64); 6] = [
    (0.062_616_704_255_734_46, 0.124_573_522_906_701_39),
    (0.183_915_749_499_090_1, 0.116_746_268_269_177_4),
    (0.293_658_977_143_308_7, 0.101_583_713_361_532_96),
    (0.384_951_337_097_152_34, 0.080_039_164_271_673_11),
    (0.452_058_628_185_237_43, 0.053_469_662_997_659_21),
    (0.490_780_317_123_359_6, 0.023_587_668_193_255_914),
];

/// Limits of a property, in its own units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Domain {
    /// One property between two limits, for example organic matter in 0-100 %.
    Bounded { low: f64, high: f64 },
    /// Two or more parts, each at least 0, that sum to `total`.
    Composition { total: f64 },
}

impl Domain {
    fn limits(self) -> (f64, f64) {
        match self {
            Self::Bounded { low, high } => (low, high),
            Self::Composition { total } => (0.0, total),
        }
    }

    fn is_valid(self, parts: usize) -> bool {
        let (low, high) = self.limits();
        let parts_ok = match self {
            Self::Bounded { .. } => parts == 1,
            Self::Composition { .. } => (2..=MAX_PARTS).contains(&parts),
        };
        parts_ok && low.is_finite() && high.is_finite() && low < high
    }

    fn forward(self, x: &[f64], out: &mut [f64]) {
        for (o, &x) in out.iter_mut().zip(x) {
            *o = match self {
                Self::Bounded { low, high } => log((x - low) / (high - x)),
                Self::Composition { .. } => log(x),
            };
        }
    }

    /// Slope of the log-ratio scale at `got`, and the distance to `target` on it.
    fn compare(self, target: f64, got: f64) -> (f64, f64) {
        match self {
            Self::Bounded { low, high } => (
                (high - low) / ((got - low) * (high - got)),
                log((target - low) / (high - target) * ((high - got) / (got - low))),
            ),
            Self::Composition { .. } => (1.0 / got, log(target / got)),
        }
    }

    /// Change of a value with its own coordinate.
    fn sensitivity(self, y: f64) -> f64 {
        match self {
            Self::Bounded { low, high } => (y - low) * (high - y) / (high - low),
            Self::Composition { .. } => y,
        }
    }

    fn inverse(self, z: &mut [f64]) {
        match self {
            Self::Bounded { low, high } => {
                for z in z {
                    *z = low + (high - low) / (1.0 + exp(-*z));
                }
            }
            Self::Composition { total } => {
                let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0;
                for z in z.iter_mut() {
                    *z = exp(*z - max);
                    sum += *z;
                }
                for z in z {
                    *z *= total / sum;
                }
            }
        }
    }
}

/// Scale on which the ramps are drawn. Averages match in original units on both.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    Original,
    LogRatio,
}

/// Field classes of horizon boundary distinctness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Distinctness {
    VeryAbrupt,
    Abrupt,
    Clear,
    Gradual,
    Diffuse,
}

impl Distinctness {
    pub const ALL: [Self; 5] = [
        Self::VeryAbrupt,
        Self::Abrupt,
        Self::Clear,
        Self::Gradual,
        Self::Diffuse,
    ];

    /// Middle of the class in cm; the lower limit for the open `Diffuse` class.
    pub const fn width_cm(self) -> f64 {
        match self {
            Self::VeryAbrupt => 0.25,
            Self::Abrupt => 1.25,
            Self::Clear => 3.5,
            Self::Gradual => 10.0,
            Self::Diffuse => 15.0,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::VeryAbrupt => "very abrupt",
            Self::Abrupt => "abrupt",
            Self::Clear => "clear",
            Self::Gradual => "gradual",
            Self::Diffuse => "diffuse",
        }
    }
}

/// Requested transition widths.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Widths<'a> {
    /// Fraction of the widest transition that fits, in `[0, 1]`. At 1, each
    /// transition reaches the middle of both horizons.
    pub relative: f64,
    /// Total width in cm of the transition below each horizon, half on each
    /// side, cut to half of each horizon. NaN entries use `relative`.
    pub below_cm: Option<&'a [f64]>,
}

/// Invalid transition-profile call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionError {
    /// Slices disagree in length, are empty, or exceed `MAX_H` or `MAX_PARTS`.
    InvalidDimensions,
    /// A depth or average is NaN or infinite.
    NonFiniteInput { horizon: usize },
    /// A horizon has no thickness, or starts above the bottom of the one before it.
    InvalidGeometry { horizon: usize },
    /// Limits, total or part count do not fit together.
    InvalidDomain,
    /// A relative width is outside `[0, 1]`, or a width in cm is negative or infinite.
    InvalidWidth,
    /// An average is outside the limits.
    OutsideLimits { horizon: usize, part: usize },
    /// The parts of a horizon do not sum to the total.
    NotClosed { horizon: usize },
    /// A log-ratio fit met an average on a limit, such as a zero part.
    AtLimit { horizon: usize, part: usize },
    /// A log-ratio fit did not reach the averages.
    NotConverged,
    /// Plateaus or ramp fractions do not describe a fitted profile.
    InvalidFit,
}

/// A fitted profile.
#[derive(Debug, Clone, Copy)]
pub struct TransitionRef<'a> {
    pub top: &'a [f64],
    pub bottom: &'a [f64],
    /// Plateaus in original units, `[horizon * parts + part]`.
    pub plateau: &'a [f64],
    /// Fraction of each horizon taken by the ramp at its top.
    pub upper: &'a [f64],
    /// Fraction of each horizon taken by the ramp at its bottom.
    pub lower: &'a [f64],
    pub parts: usize,
    pub domain: Domain,
    pub scale: Scale,
}

fn check_geometry(top: &[f64], bottom: &[f64]) -> Result<(), TransitionError> {
    for k in 0..top.len() {
        if !top[k].is_finite() || !bottom[k].is_finite() {
            return Err(TransitionError::NonFiniteInput { horizon: k });
        }
        if bottom[k] <= top[k] || (k > 0 && top[k] < bottom[k - 1]) {
            return Err(TransitionError::InvalidGeometry { horizon: k });
        }
    }
    Ok(())
}

/// Weight of horizon `k` and of horizon `k + 1` in the value where they meet.
fn join_weights(top: &[f64], bottom: &[f64], upper: &[f64], lower: &[f64], k: usize) -> (f64, f64) {
    let a = lower[k] * (bottom[k] - top[k]);
    let b = upper[k + 1] * (bottom[k + 1] - top[k + 1]);
    if a + b > 0.0 {
        (b / (a + b), a / (a + b))
    } else {
        (1.0, 0.0)
    }
}

/// Solve the plateaus for `x`, which holds the targets on entry.
///
/// The matrix is tridiagonal, its rows sum to 1 and its diagonal is at least
/// 2/3, so elimination without pivoting is stable.
fn solve(top: &[f64], bottom: &[f64], upper: &[f64], lower: &[f64], parts: usize, x: &mut [f64]) {
    let n = top.len();
    let mut c = [0.0; MAX_H];
    for k in 0..n {
        let before = if k > 0 {
            upper[k] / 3.0 * join_weights(top, bottom, upper, lower, k - 1).0
        } else {
            0.0
        };
        let after = if k + 1 < n {
            lower[k] / 3.0 * join_weights(top, bottom, upper, lower, k).1
        } else {
            0.0
        };
        let pivot = 1.0 - before - after - if k > 0 { before * c[k - 1] } else { 0.0 };
        c[k] = after / pivot;
        for j in 0..parts {
            let previous = if k > 0 { x[(k - 1) * parts + j] } else { 0.0 };
            x[k * parts + j] = (x[k * parts + j] - before * previous) / pivot;
        }
    }
    for k in (0..n.saturating_sub(1)).rev() {
        for j in 0..parts {
            x[k * parts + j] -= c[k] * x[(k + 1) * parts + j];
        }
    }
}

/// A [`TransitionRef`] with plateaus on the scale of the ramps.
type Curve<'a> = TransitionRef<'a>;

impl Curve<'_> {
    /// Values where horizon `k` meets the next one.
    fn join(&self, k: usize) -> [f64; MAX_PARTS] {
        let (a, b) = join_weights(self.top, self.bottom, self.upper, self.lower, k);
        let mut v = [0.0; MAX_PARTS];
        for (j, v) in v[..self.parts].iter_mut().enumerate() {
            *v = a * self.plateau[k * self.parts + j] + b * self.plateau[(k + 1) * self.parts + j];
        }
        v
    }

    /// Value on a ramp at `g` in `[0, 1]`: 0 at the plateau, 1 at the boundary.
    fn ramp(&self, k: usize, v: &[f64; MAX_PARTS], g: f64) -> [f64; MAX_PARTS] {
        let mut y = [0.0; MAX_PARTS];
        for (j, y) in y[..self.parts].iter_mut().enumerate() {
            let p = self.plateau[k * self.parts + j];
            *y = p + (v[j] - p) * g * g;
        }
        if self.scale == Scale::LogRatio {
            self.domain.inverse(&mut y[..self.parts]);
        }
        y
    }

    /// Averages of horizon `k`, and how they change with the plateaus above it,
    /// of its own, and below it.
    fn responses(&self, k: usize) -> ([f64; MAX_PARTS], [[f64; MAX_PARTS]; 3]) {
        let mut mean = [0.0; MAX_PARTS];
        let mut change = [[0.0; MAX_PARTS]; 3];
        let mut add = |y: [f64; MAX_PARTS], weight: f64, side: usize, share: f64| {
            for j in 0..self.parts {
                let s = weight * self.domain.sensitivity(y[j]);
                mean[j] += weight * y[j];
                change[1][j] += s * (1.0 - share);
                change[side][j] += s * share;
            }
        };
        let (up, low) = (self.upper[k], self.lower[k]);
        add(self.ramp(k, &[0.0; MAX_PARTS], 0.0), 1.0 - up - low, 1, 0.0);
        for (width, side) in [(up, 0), (low, 2)] {
            if width == 0.0 {
                continue;
            }
            let boundary = if side == 0 { k - 1 } else { k };
            let (a, b) = join_weights(self.top, self.bottom, self.upper, self.lower, boundary);
            let other = if side == 0 { a } else { b };
            let v = self.join(boundary);
            for (offset, w) in GL12 {
                for g in [0.5 - offset, 0.5 + offset] {
                    add(self.ramp(k, &v, g), width * w, side, other * g * g);
                }
            }
        }
        (mean, change)
    }

    /// Add the integral over fractions `[a, b]` of horizon `k`, in units of its thickness.
    fn add_integral(&self, k: usize, a: f64, b: f64, weight: f64, out: &mut [f64]) {
        let (up, low) = (self.upper[k], self.lower[k]);
        let flat = b.min(1.0 - low) - a.max(up);
        if flat > 0.0 {
            let y = self.ramp(k, &[0.0; MAX_PARTS], 0.0);
            for (o, y) in out.iter_mut().zip(y) {
                *o += weight * flat * y;
            }
        }
        if a < up {
            self.add_ramp(
                k,
                k - 1,
                1.0 - b.min(up) / up,
                1.0 - a / up,
                weight * up,
                out,
            );
        }
        if b > 1.0 - low {
            let from = 1.0 - (1.0 - a).min(low) / low;
            self.add_ramp(k, k, from, 1.0 - (1.0 - b) / low, weight * low, out);
        }
    }

    fn add_ramp(&self, k: usize, boundary: usize, g0: f64, g1: f64, weight: f64, out: &mut [f64]) {
        let v = self.join(boundary);
        if self.scale == Scale::Original {
            for (j, o) in out.iter_mut().enumerate() {
                let p = self.plateau[k * self.parts + j];
                let area = p * (g1 - g0) + (v[j] - p) * (g1 * g1 * g1 - g0 * g0 * g0) / 3.0;
                *o += weight * area;
            }
            return;
        }
        let (middle, span) = ((g0 + g1) / 2.0, g1 - g0);
        for (offset, w) in GL12 {
            for g in [middle - offset * span, middle + offset * span] {
                let y = self.ramp(k, &v, g);
                for (o, y) in out.iter_mut().zip(y) {
                    *o += weight * span * w * y;
                }
            }
        }
    }
}

/// Fit one profile. Averages go in as `means[horizon * parts + part]`.
///
/// Leave out horizons without data: where one horizon does not touch the next,
/// no transition is drawn and the gap has no values. `plateau` needs room for
/// `top.len() * parts` values, `upper` and `lower` for `top.len()`. Buffers hold
/// no usable result after an error.
///
/// Rows of a composition whose sum is within 1e-6 of the total are rescaled to it.
///
/// Averages match to rounding on [`Scale::Original`]. On [`Scale::LogRatio`] they
/// match to 1e-11 of the range between the limits as [`interval_mean`] computes
/// them, with 12 points per ramp; the error of that rule grows with the jump in
/// log ratio (about 3e-8 of the range for a jump of 6, and 4e-5 for 12).
#[allow(clippy::too_many_arguments)]
pub fn fit(
    top: &[f64],
    bottom: &[f64],
    means: &[f64],
    parts: usize,
    domain: Domain,
    scale: Scale,
    widths: Widths<'_>,
    plateau: &mut [f64],
    upper: &mut [f64],
    lower: &mut [f64],
) -> Result<(), TransitionError> {
    let n = top.len();
    if !domain.is_valid(parts) {
        return Err(TransitionError::InvalidDomain);
    }
    if n == 0
        || n > MAX_H
        || bottom.len() != n
        || means.len() != n * parts
        || plateau.len() < n * parts
        || upper.len() < n
        || lower.len() < n
        || widths.below_cm.is_some_and(|w| w.len() != n)
    {
        return Err(TransitionError::InvalidDimensions);
    }
    check_geometry(top, bottom)?;
    let bad_cm = |w: &f64| *w < 0.0 || w.is_infinite();
    if !(0.0..=1.0).contains(&widths.relative)
        || widths.below_cm.is_some_and(|w| w.iter().any(bad_cm))
    {
        return Err(TransitionError::InvalidWidth);
    }
    let (low, high) = domain.limits();
    // Sums can be off by rounding, for example in parts that were stored as f32.
    let slack = match domain {
        Domain::Composition { total } => 1e-6 * total,
        Domain::Bounded { .. } => 0.0,
    };
    let mut closed = [0.0; MAX_H * MAX_PARTS];
    let closed = &mut closed[..n * parts];
    closed.copy_from_slice(means);
    for (horizon, row) in closed.chunks_exact_mut(parts).enumerate() {
        for (part, &m) in row.iter().enumerate() {
            if !m.is_finite() {
                return Err(TransitionError::NonFiniteInput { horizon });
            }
            if m < low || m > high + slack {
                return Err(TransitionError::OutsideLimits { horizon, part });
            }
        }
        if scale == Scale::LogRatio {
            // Zeros first: they are why another part of the row holds the total.
            let zero = row.iter().position(|&m| m == low);
            if let Some(part) = zero.or_else(|| row.iter().position(|&m| m >= high)) {
                return Err(TransitionError::AtLimit { horizon, part });
            }
        }
        if let Domain::Composition { total } = domain {
            let sum: f64 = row.iter().sum();
            if fabs(sum - total) > slack {
                return Err(TransitionError::NotClosed { horizon });
            }
            for m in row {
                *m = (*m * (total / sum)).min(total);
            }
        }
    }
    let means = &*closed;

    let (p, upper, lower) = (&mut plateau[..n * parts], &mut upper[..n], &mut lower[..n]);
    upper.fill(0.0);
    lower.fill(0.0);
    for k in 0..n - 1 {
        if bottom[k] != top[k + 1] {
            continue;
        }
        let cm = widths.below_cm.map_or(f64::NAN, |w| w[k]);
        let fraction = |h: f64| {
            if cm.is_nan() {
                widths.relative / 2.0
            } else {
                (cm / h).min(1.0) / 2.0
            }
        };
        lower[k] = fraction(bottom[k] - top[k]);
        upper[k + 1] = fraction(bottom[k + 1] - top[k + 1]);
    }

    match scale {
        Scale::Original => {
            let rounding = 1e-12 * (high - low);
            narrow_until_fitted(upper, lower, |upper, lower, bad| {
                p.copy_from_slice(means);
                solve(top, bottom, upper, lower, parts, p);
                for (bad, row) in bad.iter_mut().zip(p.chunks_exact(parts)) {
                    let outside = |&v: &f64| v < low - rounding || v > high + rounding;
                    *bad = row.iter().any(outside);
                }
            })?;
            // Only rounding error is left outside the limits.
            for v in p {
                *v = v.max(low).min(high);
            }
            Ok(())
        }
        Scale::LogRatio => narrow_until_fitted(upper, lower, |upper, lower, bad| {
            solve_log_ratio(top, bottom, means, parts, domain, p, upper, lower, bad);
        }),
    }
}

/// Run `attempt`, which marks the horizons it cannot fit, and halve the
/// transitions around those until none is left.
fn narrow_until_fitted(
    upper: &mut [f64],
    lower: &mut [f64],
    mut attempt: impl FnMut(&[f64], &[f64], &mut [bool]),
) -> Result<(), TransitionError> {
    let n = upper.len();
    let mut halvings = [0u8; MAX_H];
    loop {
        let mut bad = [false; MAX_H];
        attempt(upper, lower, &mut bad[..n]);
        if !bad.contains(&true) {
            return Ok(());
        }
        // Each pass narrows a transition, at most MAX_HALVINGS + 1 times, and a
        // horizon without transitions has its average as plateau.
        let mut narrowed = false;
        for k in 0..n - 1 {
            if (bad[k] || bad[k + 1]) && lower[k] + upper[k + 1] > 0.0 {
                halvings[k] += 1;
                let factor = if halvings[k] <= MAX_HALVINGS {
                    0.5
                } else {
                    0.0
                };
                lower[k] *= factor;
                upper[k + 1] *= factor;
                narrowed = true;
            }
        }
        if !narrowed {
            return Err(TransitionError::NotConverged);
        }
    }
}

/// Newton iteration on the plateaus.
///
/// The response of an average to the plateaus is taken per part, without the
/// effect of the parts on each other through their sum. That leaves one
/// tridiagonal system per part. The omission slows the last digits a little but
/// does not move the solution.
#[allow(clippy::too_many_arguments)]
fn solve_log_ratio(
    top: &[f64],
    bottom: &[f64],
    means: &[f64],
    parts: usize,
    domain: Domain,
    p: &mut [f64],
    upper: &[f64],
    lower: &[f64],
    bad: &mut [bool],
) {
    let (low, high) = domain.limits();
    let n = top.len();
    domain.forward(means, p);
    solve(top, bottom, upper, lower, parts, p);
    for _ in 0..MAX_ITERATIONS {
        let curve = Curve {
            top,
            bottom,
            plateau: p,
            upper,
            lower,
            parts,
            domain,
            scale: Scale::LogRatio,
        };
        // Elimination runs along with the averages, horizon by horizon.
        let mut c = [0.0; MAX_H * MAX_PARTS];
        let mut d = [0.0; MAX_H * MAX_PARTS];
        for (k, target) in means.chunks_exact(parts).enumerate() {
            let (got, [before, own, after]) = curve.responses(k);
            bad[k] = false;
            for j in 0..parts {
                // Also true for NaN.
                bad[k] |= !(fabs(got[j] - target[j]) <= 1e-11 * (high - low));
                let (slope, residual) = domain.compare(target[j], got[j]);
                let (cp, dp) = if k > 0 {
                    (c[(k - 1) * parts + j], d[(k - 1) * parts + j])
                } else {
                    (0.0, 0.0)
                };
                let pivot = slope * (own[j] - before[j] * cp);
                c[k * parts + j] = slope * after[j] / pivot;
                d[k * parts + j] = (residual - slope * before[j] * dp) / pivot;
            }
        }
        if !bad.contains(&true) {
            break;
        }
        let mut largest = 0.0_f64;
        for i in (0..n * parts).rev() {
            if i + parts < n * parts {
                d[i] -= c[i] * d[i + parts];
            }
            largest = largest.max(fabs(d[i]));
        }
        let step = (MAX_STEP / largest).min(1.0);
        for (p, d) in p.iter_mut().zip(d) {
            *p += step * d;
        }
    }
    for ((bad, p), target) in bad
        .iter_mut()
        .zip(p.chunks_exact_mut(parts))
        .zip(means.chunks_exact(parts))
    {
        domain.inverse(p);
        for (&p, &target) in p.iter().zip(target) {
            *bad |= !(fabs(domain.compare(target, p).1) <= MAX_SHIFT);
        }
    }
}

impl TransitionRef<'_> {
    /// Check a fit, including one read back from storage.
    pub fn validate(&self) -> Result<(), TransitionError> {
        let n = self.top.len();
        if !self.domain.is_valid(self.parts) {
            return Err(TransitionError::InvalidDomain);
        }
        if n == 0
            || n > MAX_H
            || self.bottom.len() != n
            || self.plateau.len() != n * self.parts
            || self.upper.len() != n
            || self.lower.len() != n
        {
            return Err(TransitionError::InvalidDimensions);
        }
        check_geometry(self.top, self.bottom)?;
        let (low, high) = self.domain.limits();
        let slack = 1e-6 * (high - low);
        let plateaus_ok = self.plateau.iter().all(|&p| match self.scale {
            Scale::Original => p >= low - slack && p <= high + slack,
            Scale::LogRatio => {
                p > low
                    && (p < high || matches!(self.domain, Domain::Composition { .. }) && p <= high)
            }
        });
        let ramps_ok = (0..n).all(|k| {
            let (u, l) = (self.upper[k], self.lower[k]);
            let touches_above = k > 0 && self.bottom[k - 1] == self.top[k];
            let touches_below = k + 1 < n && self.bottom[k] == self.top[k + 1];
            (0.0..=0.5).contains(&u)
                && (0.0..=0.5).contains(&l)
                && (u == 0.0 || touches_above)
                // Both ramps of a transition, or a step.
                && if touches_below {
                    (l > 0.0) == (self.upper[k + 1] > 0.0)
                } else {
                    l == 0.0
                }
        });
        let sums_ok = match self.domain {
            Domain::Bounded { .. } => true,
            Domain::Composition { total } => self
                .plateau
                .chunks_exact(self.parts)
                .all(|row| fabs(row.iter().sum::<f64>() - total) <= slack),
        };
        if plateaus_ok && ramps_ok && sums_ok {
            Ok(())
        } else {
            Err(TransitionError::InvalidFit)
        }
    }

    fn with_curve<T>(&self, f: impl FnOnce(&Curve<'_>) -> T) -> T {
        let mut z = [0.0; MAX_H * MAX_PARTS];
        let p = match self.scale {
            Scale::Original => self.plateau,
            Scale::LogRatio => {
                self.domain.forward(self.plateau, &mut z);
                &z[..self.plateau.len()]
            }
        };
        f(&Curve {
            plateau: p,
            ..*self
        })
    }
}

/// Point values at `depths`, as `out[depth * parts + part]`.
///
/// Depths that no horizon covers give NaN; nothing is extrapolated. At a step,
/// the value is that of the horizon below.
pub fn evaluate(
    fit: &TransitionRef<'_>,
    depths: &[f64],
    out: &mut [f64],
) -> Result<(), TransitionError> {
    fit.validate()?;
    if out.len() != depths.len() * fit.parts {
        return Err(TransitionError::InvalidDimensions);
    }
    fit.with_curve(|curve| {
        for (&z, row) in depths.iter().zip(out.chunks_exact_mut(fit.parts)) {
            // The last horizon that starts at or above `z`.
            // A horizon keeps its own bottom unless the next one starts there.
            let k = fit.top.iter().rposition(|&t| t <= z);
            let Some(k) = k.filter(|&k| z <= fit.bottom[k]) else {
                row.fill(f64::NAN);
                continue;
            };
            let u = (z - fit.top[k]) / (fit.bottom[k] - fit.top[k]);
            let (up, low) = (fit.upper[k], fit.lower[k]);
            let y = if u < up {
                curve.ramp(k, &curve.join(k - 1), 1.0 - u / up)
            } else if 1.0 - u < low {
                curve.ramp(k, &curve.join(k), 1.0 - (1.0 - u) / low)
            } else {
                curve.ramp(k, &[0.0; MAX_PARTS], 0.0)
            };
            row.copy_from_slice(&y[..fit.parts]);
        }
    });
    Ok(())
}

/// Means over `[tops[i], bottoms[i]]`, as `out[interval * parts + part]`.
///
/// `density` is the mass per unit of depth in each horizon that carries the
/// property, in any unit: for example bulk density times (1 - rock fragments)
/// for organic matter, and that times (1 - organic matter) for sand, silt and
/// clay, which are shares of the mineral soil. `None` weights by depth.
///
/// An interval that is empty, not fully covered by horizons, without mass, or
/// that touches a horizon with a NaN density gives NaN.
pub fn interval_mean(
    fit: &TransitionRef<'_>,
    tops: &[f64],
    bottoms: &[f64],
    density: Option<&[f64]>,
    out: &mut [f64],
) -> Result<(), TransitionError> {
    fit.validate()?;
    if tops.len() != bottoms.len()
        || out.len() != tops.len() * fit.parts
        || density.is_some_and(|d| d.len() != fit.top.len())
    {
        return Err(TransitionError::InvalidDimensions);
    }
    if density.is_some_and(|d| d.iter().any(|&d| d < 0.0 || d.is_infinite())) {
        return Err(TransitionError::InvalidFit);
    }
    fit.with_curve(|curve| {
        for ((&z0, &z1), row) in tops
            .iter()
            .zip(bottoms)
            .zip(out.chunks_exact_mut(fit.parts))
        {
            row.fill(0.0);
            let (mut reached, mut mass) = (z0, 0.0);
            for k in 0..fit.top.len() {
                let (t, b) = (fit.top[k], fit.bottom[k]);
                let (from, to) = (z0.max(t), z1.min(b));
                if !(to > from) {
                    continue;
                }
                if from == reached {
                    reached = to;
                }
                let weight = density.map_or(1.0, |d| d[k]) * (b - t);
                let (f0, f1) = ((from - t) / (b - t), (to - t) / (b - t));
                mass += weight * (f1 - f0);
                curve.add_integral(k, f0, f1, weight, row);
            }
            if reached == z1 && z1 > z0 && mass > 0.0 {
                row.iter_mut().for_each(|v| *v /= mass);
            } else {
                row.fill(f64::NAN);
            }
        }
    });
    Ok(())
}

/// How far the curve goes past the profile's own averages, in each horizon.
///
/// `out[k]` is the largest distance over all parts between the curve in horizon
/// `k` and the range of `means` over the profile, 0 if it stays inside. Ramps are
/// sampled at 16 points, so a narrow extreme can be slightly larger. Use it to
/// compare transition widths and scales on your data.
pub fn overshoot(
    fit: &TransitionRef<'_>,
    means: &[f64],
    out: &mut [f64],
) -> Result<(), TransitionError> {
    fit.validate()?;
    let parts = fit.parts;
    if means.len() != fit.plateau.len() || out.len() != fit.top.len() {
        return Err(TransitionError::InvalidDimensions);
    }
    let mut range = [(f64::INFINITY, f64::NEG_INFINITY); MAX_PARTS];
    for row in means.chunks_exact(parts) {
        for (r, &m) in range.iter_mut().zip(row) {
            *r = (r.0.min(m), r.1.max(m));
        }
    }
    fit.with_curve(|curve| {
        for (k, out) in out.iter_mut().enumerate() {
            *out = 0.0;
            let mut check = |y: [f64; MAX_PARTS]| {
                for (&(lo, hi), &y) in range[..parts].iter().zip(&y) {
                    *out = out.max(lo - y).max(y - hi);
                }
            };
            check(curve.ramp(k, &[0.0; MAX_PARTS], 0.0));
            // On a log-ratio ramp a part can pass both of its ends, so sample it.
            for (width, boundary) in [(fit.upper[k], k.wrapping_sub(1)), (fit.lower[k], k)] {
                if width > 0.0 {
                    let v = curve.join(boundary);
                    for i in 1..=16 {
                        check(curve.ramp(k, &v, f64::from(i) / 16.0));
                    }
                }
            }
        }
    });
    Ok(())
}
