//! Input rules for compositions of any number of parts, and for bounded values.
//!
//! A row is the parts of one horizon, for example sand, silt and clay in
//! percent. [`close_row`] rejects rows that cannot be used, and rescales the
//! others to the exact total. Missing parts are NaN; they are never read as 0.

/// Whether a row can be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowStatus {
    Usable,
    /// A part is NaN or infinite.
    Missing,
    /// A part is negative.
    Negative,
    /// The sum differs from the total by more than the tolerance.
    SumOutOfRange,
    /// A bounded value is outside its limits.
    OutsideLimits,
}

impl RowStatus {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Usable => "usable",
            Self::Missing => "missing",
            Self::Negative => "negative",
            Self::SumOutOfRange => "sum_out_of_range",
            Self::OutsideLimits => "outside_limits",
        }
    }
}

/// Invalid composition call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositionError {
    /// `out` or `replacement` differs in length from the row, or the row is empty.
    InvalidDimensions,
    /// `total` is not positive, `tolerance` is negative or not below `total`,
    /// or replacements are not positive with a sum below `total`.
    InvalidSetting,
}

/// Check one row and write it rescaled to `total`.
///
/// `replacement` gives the value that each zero part takes; the nonzero parts
/// shrink in proportion, so the row still sums to `total` and their ratios do
/// not change. Without it, zeros stay zero. Rows that are not
/// [`RowStatus::Usable`] are written as NaN.
pub fn close_row(
    row: &[f64],
    total: f64,
    tolerance: f64,
    replacement: Option<&[f64]>,
    out: &mut [f64],
) -> Result<RowStatus, CompositionError> {
    if row.is_empty() || out.len() != row.len() {
        return Err(CompositionError::InvalidDimensions);
    }
    if !(total.is_finite() && total > 0.0 && tolerance >= 0.0 && tolerance < total) {
        return Err(CompositionError::InvalidSetting);
    }
    if let Some(r) = replacement {
        if r.len() != row.len() {
            return Err(CompositionError::InvalidDimensions);
        }
        if !r.iter().all(|&d| d > 0.0) || r.iter().sum::<f64>() >= total {
            return Err(CompositionError::InvalidSetting);
        }
    }
    let sum: f64 = row.iter().sum();
    let status = if !row.iter().all(|v| v.is_finite()) {
        RowStatus::Missing
    } else if row.iter().any(|&v| v < 0.0) {
        RowStatus::Negative
    } else if !(libm::fabs(sum - total) <= tolerance + 1e-9 * total)
        // Nothing to rescale, whatever the tolerance.
        || !(total / sum).is_finite()
    {
        RowStatus::SumOutOfRange
    } else {
        RowStatus::Usable
    };
    if status != RowStatus::Usable {
        out.fill(f64::NAN);
        return Ok(status);
    }
    let added = replacement.map_or(0.0, |r| {
        row.iter()
            .zip(r)
            .filter(|(&v, _)| v == 0.0)
            .map(|(_, &d)| d)
            .sum()
    });
    let factor = total / sum * (1.0 - added / total);
    for (i, (o, &v)) in out.iter_mut().zip(row).enumerate() {
        *o = match replacement {
            Some(r) if v == 0.0 => r[i],
            // A part that holds the whole sum can round to just above the total.
            _ => (v * factor).min(total),
        };
    }
    Ok(status)
}

/// Check one value of a property between `low` and `high`.
///
/// `replacement` moves a value on a limit inward by that much. Values that are
/// not [`RowStatus::Usable`] come back as NaN.
pub fn check_bounded(
    value: f64,
    low: f64,
    high: f64,
    replacement: Option<f64>,
) -> (RowStatus, f64) {
    let inward = replacement.unwrap_or(0.0);
    if !value.is_finite() {
        (RowStatus::Missing, f64::NAN)
    } else if value < low || value > high {
        (RowStatus::OutsideLimits, f64::NAN)
    } else if value == low {
        (RowStatus::Usable, low + inward)
    } else if value == high {
        (RowStatus::Usable, high - inward)
    } else {
        (RowStatus::Usable, value)
    }
}

/// Finest decimal step (1, 0.1, 0.01, 0.001 or 0.0001) that the finite values
/// are written in, or `None` if they follow no such step or none is finite.
///
/// A value below half of this step is reported as 0, so half of it is a
/// reasonable replacement for a reported zero. The true precision of the data
/// can be coarser than the step.
pub fn reporting_step(values: &[f64]) -> Option<f64> {
    if !values.iter().any(|v| v.is_finite()) {
        return None;
    }
    [1.0, 10.0, 100.0, 1e3, 1e4].into_iter().find_map(|scale| {
        values
            .iter()
            .filter(|v| v.is_finite())
            .all(|&v| {
                let step = libm::round(v * scale) / scale;
                // The second test is for values that were stored as f32.
                libm::fabs(v - step) <= 1e-12 * libm::fabs(v).max(1.0)
                    || v == f64::from(step as f32)
            })
            .then_some(1.0 / scale)
    })
}
