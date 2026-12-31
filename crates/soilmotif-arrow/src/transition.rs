//! Plateau-and-transition profiles from flat horizon tables.
//!
//! The table has `id`, `top` and `bottom` like [`crate::horizons_to_csr`], and
//! one `Float64` column per part. Unlike there, part values can be null: such a
//! horizon is left out of the fit and keeps no values. Optional nullable columns
//! are `width_below` (cm, the transition below each horizon) and, for
//! mass-weighted means, `bd` (g/cm³), `rf` (0-1) and `om` (percent).

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::{Array, Float64Array, RecordBatch, StringArray};
use arrow_schema::{ArrowError, DataType, Field, Schema};
use soilmotif_core::composition::{close_row, reporting_step, RowStatus};
use soilmotif_core::transition::{
    evaluate, fit, interval_mean, overshoot, Domain, Scale, TransitionError, TransitionRef, Widths,
};

use crate::input::{borrow_f64_column, borrow_id_column, first_null_row, require_column};
use crate::ArrowAdapterError;

/// What a zero part, or a bounded value on a limit, becomes before the fit.
///
/// [`Scale::LogRatio`] cannot use a zero. With many parts the choice can move
/// the curve by several percent, so it is never made silently.
#[derive(Debug, Clone, PartialEq)]
pub enum Replacement {
    /// Keep zeros. A log-ratio fit then stops at the first one.
    None,
    /// One value per part, in the parts' units.
    PerPart(Vec<f64>),
    /// Half of the finest decimal step found in each column.
    HalfReportingStep,
}

/// Settings of [`fit_transitions`].
#[derive(Debug, Clone, PartialEq)]
pub struct TransitionOptions {
    /// Column names of the parts.
    pub parts: Vec<String>,
    pub domain: Domain,
    /// Largest accepted difference between a row's sum and the total.
    pub tolerance: f64,
    pub scale: Scale,
    /// Used where `width_below` is absent or null; see [`Widths::relative`].
    pub relative_width: f64,
    pub replacement: Replacement,
}

/// What an interval mean is weighted by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weighting {
    Depth,
    /// `bd * (1 - rf)`: for shares of the fine earth, such as organic matter.
    FineEarth,
    /// `bd * (1 - rf) * (1 - om / 100)`: for shares of the mineral fine earth,
    /// such as sand, silt and clay.
    Mineral,
}

/// Error from the transition functions.
#[derive(Debug, Clone, PartialEq)]
pub enum TransitionBatchError {
    Input(ArrowAdapterError),
    Setting(String),
    /// The core refused a profile. `row` is the input row where it is known.
    Fit {
        row: usize,
        source: TransitionError,
        message: String,
    },
}

impl fmt::Display for TransitionBatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(e) => e.fmt(f),
            Self::Setting(m) => f.write_str(m),
            Self::Fit { row, message, .. } => write!(f, "row {row}: {message}"),
        }
    }
}

impl std::error::Error for TransitionBatchError {}

impl From<ArrowAdapterError> for TransitionBatchError {
    fn from(e: ArrowAdapterError) -> Self {
        Self::Input(e)
    }
}

impl From<ArrowError> for TransitionBatchError {
    fn from(e: ArrowError) -> Self {
        Self::Input(e.into())
    }
}

fn setting<T>(message: impl Into<String>) -> Result<T, TransitionBatchError> {
    Err(TransitionBatchError::Setting(message.into()))
}

/// Fitted profiles of one table.
#[derive(Debug, Clone)]
pub struct TransitionBatch {
    /// The fitted table. Cloning a `RecordBatch` does not copy its columns.
    batch: RecordBatch,
    options: TransitionOptions,
    /// Value that replaced zeros, per part.
    replacement: Option<Vec<f64>>,
    status: Vec<&'static str>,
    requested_below: Option<Vec<f64>>,
    /// Usable rows, then the same rows' fits. `profiles` slices all of them.
    rows: Vec<usize>,
    profiles: Vec<Range<usize>>,
    first_rows: Vec<usize>,
    used_top: Vec<f64>,
    used_bottom: Vec<f64>,
    plateau: Vec<f64>,
    upper: Vec<f64>,
    lower: Vec<f64>,
    overshoot: Vec<f64>,
}

fn nullable_f64(batch: &RecordBatch, name: &str) -> Result<Vec<f64>, TransitionBatchError> {
    let Some(col) = batch.column_by_name(name) else {
        return setting(format!("missing required column '{name}'"));
    };
    let Some(arr) = col.as_any().downcast_ref::<Float64Array>() else {
        return setting(format!(
            "column '{name}' has type {:?}, expected Float64",
            col.data_type()
        ));
    };
    Ok(match first_null_row(arr) {
        None => arr.values().to_vec(),
        Some(_) => arr.iter().map(|v| v.unwrap_or(f64::NAN)).collect(),
    })
}

fn check_options(o: &TransitionOptions) -> Result<(), TransitionBatchError> {
    let parts = o.parts.len();
    if o.parts
        .iter()
        .enumerate()
        .any(|(i, p)| o.parts[..i].contains(p))
    {
        return setting("part names must differ");
    }
    match o.domain {
        Domain::Bounded { low, high } => {
            if parts != 1 {
                return setting("a bounded property has exactly one column");
            }
            if !(low.is_finite() && high.is_finite() && low < high) {
                return setting("limits must be finite, with low below high");
            }
        }
        Domain::Composition { total } => {
            if !(2..=soilmotif_core::transition::MAX_PARTS).contains(&parts) {
                return setting(format!(
                    "a composition needs 2 to {} parts, got {parts}",
                    soilmotif_core::transition::MAX_PARTS
                ));
            }
            if !(total.is_finite() && total > 0.0 && o.tolerance >= 0.0 && o.tolerance < total) {
                return setting("total must be positive, and tolerance from 0 to below total");
            }
        }
    }
    if !(0.0..=1.0).contains(&o.relative_width) {
        return setting(format!(
            "width must be from 0 to 1, got {}",
            o.relative_width
        ));
    }
    Ok(())
}

fn resolve_replacement(
    o: &TransitionOptions,
    columns: &[Vec<f64>],
) -> Result<Option<Vec<f64>>, TransitionBatchError> {
    let values = match &o.replacement {
        Replacement::None => return Ok(None),
        Replacement::PerPart(v) => v.clone(),
        Replacement::HalfReportingStep => {
            let mut out = Vec::with_capacity(columns.len());
            for (name, column) in o.parts.iter().zip(columns) {
                match reporting_step(column) {
                    Some(step) => out.push(step / 2.0),
                    None => {
                        return setting(format!(
                            "column '{name}' has no decimal reporting step of 0.0001 or more; give its replacement value"
                        ))
                    }
                }
            }
            out
        }
    };
    let room = match o.domain {
        Domain::Bounded { low, high } => (high - low) / 2.0,
        Domain::Composition { total } => total,
    };
    if values.len() != o.parts.len()
        || !values.iter().all(|&v| v > 0.0)
        || values.iter().sum::<f64>() >= room
    {
        return setting(
            "replacement needs one positive value per part, with a sum inside the limits",
        );
    }
    Ok(Some(values))
}

/// Check the input rows, then fit every profile.
///
/// Rows with a missing part, a negative part, a sum outside the tolerance or a
/// value outside the limits are left out; [`TransitionBatch::to_record_batch`]
/// reports the reason for each. Accepted compositions are rescaled to the total.
pub fn fit_transitions(
    batch: &RecordBatch,
    options: &TransitionOptions,
) -> Result<TransitionBatch, TransitionBatchError> {
    check_options(options)?;
    let n_rows = batch.num_rows();
    if n_rows == 0 {
        return Err(ArrowAdapterError::EmptyBatch.into());
    }
    let ids = borrow_id_column(batch)?;
    let top = borrow_f64_column(batch, "top")?;
    let bottom = borrow_f64_column(batch, "bottom")?;
    let columns = options
        .parts
        .iter()
        .map(|p| nullable_f64(batch, p))
        .collect::<Result<Vec<_>, _>>()?;
    let requested_below = match batch.column_by_name("width_below") {
        Some(_) => Some(nullable_f64(batch, "width_below")?),
        None => None,
    };
    if let Some(row) = requested_below
        .iter()
        .flatten()
        .position(|w| *w < 0.0 || w.is_infinite())
    {
        return setting(format!(
            "column 'width_below' is negative or infinite at row {row}"
        ));
    }
    let replacement = resolve_replacement(options, &columns)?;

    let parts = options.parts.len();
    let (mut rows, mut means) = (
        Vec::with_capacity(n_rows),
        Vec::with_capacity(n_rows * parts),
    );
    let mut status = Vec::with_capacity(n_rows);
    let (mut profiles, mut first_rows) = (Vec::new(), Vec::new());
    let (mut row_in, mut row_out) = (vec![0.0; parts], vec![0.0; parts]);
    for row in 0..n_rows {
        let new_profile = row == 0
            || match ids.cmp_rows(row - 1, row) {
                Ordering::Greater => {
                    return Err(ArrowAdapterError::Unsorted { column: "id", row }.into())
                }
                order => order == Ordering::Less,
            };
        if new_profile {
            first_rows.push(row);
            profiles.push(rows.len()..rows.len());
        } else if top[row] < top[row - 1] {
            return Err(ArrowAdapterError::Unsorted { column: "top", row }.into());
        }
        for (v, column) in row_in.iter_mut().zip(&columns) {
            *v = column[row];
        }
        let state = match options.domain {
            Domain::Composition { total } => {
                let r = replacement.as_deref();
                match close_row(&row_in, total, options.tolerance, r, &mut row_out) {
                    Ok(RowStatus::Usable) => "usable",
                    Ok(RowStatus::Missing) => "missing",
                    Ok(RowStatus::Negative) => "negative",
                    Ok(RowStatus::SumOutOfRange) => "sum_out_of_range",
                    Err(e) => return setting(format!("composition settings: {e:?}")),
                }
            }
            Domain::Bounded { low, high } => {
                let v = row_in[0];
                let delta = replacement.as_ref().map_or(0.0, |r| r[0]);
                row_out[0] = if v == low {
                    low + delta
                } else if v == high {
                    high - delta
                } else {
                    v
                };
                if !v.is_finite() {
                    "missing"
                } else if v < low || v > high {
                    "outside_limits"
                } else {
                    "usable"
                }
            }
        };
        status.push(state);
        if state == "usable" {
            rows.push(row);
            means.extend_from_slice(&row_out);
            profiles.last_mut().expect("a profile is open").end = rows.len();
        }
    }

    let m = rows.len();
    let mut out = TransitionBatch {
        batch: batch.clone(),
        options: options.clone(),
        replacement,
        status,
        used_top: rows.iter().map(|&r| top[r]).collect(),
        used_bottom: rows.iter().map(|&r| bottom[r]).collect(),
        requested_below,
        rows,
        profiles,
        first_rows,
        plateau: vec![0.0; m * parts],
        upper: vec![0.0; m],
        lower: vec![0.0; m],
        overshoot: vec![0.0; m],
    };
    let below: Option<Vec<f64>> = out
        .requested_below
        .as_ref()
        .map(|w| out.rows.iter().map(|&r| w[r]).collect());
    for i in 0..out.profiles.len() {
        let s = out.profiles[i].clone();
        if s.is_empty() {
            continue;
        }
        let cells = s.start * parts..s.end * parts;
        let refused = |rows: &[usize], e: TransitionError| {
            let (row, message) = describe(e, &rows[s.clone()], options, &columns);
            TransitionBatchError::Fit {
                row,
                source: e,
                message,
            }
        };
        fit(
            &out.used_top[s.clone()],
            &out.used_bottom[s.clone()],
            &means[cells.clone()],
            parts,
            options.domain,
            options.scale,
            Widths {
                relative: options.relative_width,
                below_cm: below.as_ref().map(|b| &b[s.clone()]),
            },
            &mut out.plateau[cells.clone()],
            &mut out.upper[s.clone()],
            &mut out.lower[s.clone()],
        )
        .map_err(|e| refused(&out.rows, e))?;
        let mut over = vec![0.0; s.len()];
        overshoot(&out.profile(i), &means[cells], &mut over).map_err(|e| refused(&out.rows, e))?;
        out.overshoot[s].copy_from_slice(&over);
    }
    Ok(out)
}

fn describe(
    e: TransitionError,
    rows: &[usize],
    o: &TransitionOptions,
    columns: &[Vec<f64>],
) -> (usize, String) {
    use TransitionError::*;
    match e {
        AtLimit { horizon, part } => {
            let hint = reporting_step(&columns[part]).map_or(String::new(), |s| {
                format!(" (half the reporting step of this column is {})", s / 2.0)
            });
            let row = rows[horizon];
            let message = format!(
                "'{}' is {}, on a limit, which a log-ratio fit cannot use. Give a replacement value{hint}, or fit in original units",
                o.parts[part], columns[part][row]
            );
            (row, message)
        }
        InvalidGeometry { horizon } => (
            rows[horizon],
            "horizon has no thickness or overlaps the one above".into(),
        ),
        NonFiniteInput { horizon } => (rows[horizon], "non-finite depth".into()),
        OutsideLimits { horizon, part } => (
            rows[horizon],
            format!("'{}' is outside the limits", o.parts[part]),
        ),
        NotClosed { horizon } => (rows[horizon], "parts do not sum to the total".into()),
        InvalidDimensions => (
            rows[0],
            format!("profile has {} horizons, more than supported", rows.len()),
        ),
        NotConverged => (
            rows[0],
            "log-ratio fit did not reach the averages; use a narrower width or original units"
                .into(),
        ),
        InvalidDomain | InvalidWidth | InvalidFit => (rows[0], format!("{e:?}")),
    }
}

impl TransitionBatch {
    /// Number of profiles, including those without a usable row.
    pub fn n_profiles(&self) -> usize {
        self.profiles.len()
    }

    fn profile(&self, i: usize) -> TransitionRef<'_> {
        let s = self.profiles[i].clone();
        let parts = self.options.parts.len();
        TransitionRef {
            top: &self.used_top[s.clone()],
            bottom: &self.used_bottom[s.clone()],
            plateau: &self.plateau[s.start * parts..s.end * parts],
            upper: &self.upper[s.clone()],
            lower: &self.lower[s],
            parts,
            domain: self.options.domain,
            scale: self.options.scale,
        }
    }

    fn metadata(&self) -> HashMap<String, String> {
        let o = &self.options;
        let scale = match o.scale {
            Scale::Original => "original",
            Scale::LogRatio => "log_ratio",
        };
        let mut out = HashMap::from([
            ("soilmotif.scale".to_string(), scale.to_string()),
            ("soilmotif.width".to_string(), o.relative_width.to_string()),
        ]);
        if let Some(r) = &self.replacement {
            let pairs: Vec<String> = o
                .parts
                .iter()
                .zip(r)
                .map(|(p, v)| format!("{p}={v}"))
                .collect();
            out.insert("soilmotif.replacement".to_string(), pairs.join(","));
        }
        out
    }

    /// One row per input row: `(id, top, bottom, status, plateau_<part>...,
    /// upper, lower, width_below, width_below_requested, overshoot)`.
    ///
    /// Numbers of rows that were left out are NaN. Compare `width_below` with
    /// `width_below_requested` (cm) to find narrowed transitions. `overshoot` is
    /// described in [`soilmotif_core::transition::overshoot`]. Schema metadata
    /// records the scale, the relative width and any replacement values.
    pub fn to_record_batch(&self) -> Result<RecordBatch, TransitionBatchError> {
        let (n, parts) = (self.batch.num_rows(), self.options.parts.len());
        let ids = borrow_id_column(&self.batch)?;
        let spread = |f: &dyn Fn(usize) -> f64| {
            let mut out = vec![f64::NAN; n];
            for (i, &row) in self.rows.iter().enumerate() {
                out[row] = f(i);
            }
            out
        };
        let h = |i: usize| self.used_bottom[i] - self.used_top[i];
        // The next usable row, if it belongs to the same profile and touches row `i`.
        let mut next = vec![None; self.rows.len()];
        for s in &self.profiles {
            for i in s.start..s.end.saturating_sub(1) {
                if self.used_bottom[i] == self.used_top[i + 1] {
                    next[i] = Some(i + 1);
                }
            }
        }
        let relative = self.options.relative_width;
        let width =
            |i: usize| next[i].map_or(f64::NAN, |j| self.lower[i] * h(i) + self.upper[j] * h(j));
        let requested = |i: usize| {
            let Some(j) = next[i] else { return f64::NAN };
            match self.requested_below.as_ref().map(|w| w[self.rows[i]]) {
                Some(w) if !w.is_nan() => w,
                _ => relative * (h(i) + h(j)) / 2.0,
            }
        };

        let mut names: Vec<String> = Vec::new();
        let mut values: Vec<Vec<f64>> = Vec::new();
        for (j, part) in self.options.parts.iter().enumerate() {
            names.push(format!("plateau_{part}"));
            values.push(spread(&|i| self.plateau[i * parts + j]));
        }
        for (name, column) in [
            ("upper", spread(&|i| self.upper[i])),
            ("lower", spread(&|i| self.lower[i])),
            ("width_below", spread(&width)),
            ("width_below_requested", spread(&requested)),
            ("overshoot", spread(&|i| self.overshoot[i])),
        ] {
            names.push(name.to_string());
            values.push(column);
        }

        let all: Vec<usize> = (0..n).collect();
        let mut fields = vec![
            Field::new("id", ids.data_type(), false),
            Field::new("top", DataType::Float64, false),
            Field::new("bottom", DataType::Float64, false),
            Field::new("status", DataType::Utf8, false),
        ];
        let mut columns: Vec<Arc<dyn Array>> = vec![
            ids.repeat_for_profiles(&all, std::iter::repeat_n(1, n)),
            require_column(&self.batch, "top")?.clone(),
            require_column(&self.batch, "bottom")?.clone(),
            Arc::new(StringArray::from(self.status.clone())),
        ];
        for (name, column) in names.into_iter().zip(values) {
            fields.push(Field::new(name, DataType::Float64, false));
            columns.push(Arc::new(Float64Array::from(column)));
        }
        let schema = Schema::new(fields).with_metadata(self.metadata());
        Ok(RecordBatch::try_new(Arc::new(schema), columns)?)
    }

    /// Values at `depths` for every profile, as `(id, depth, <part>...)`.
    /// Depths without a usable horizon give NaN.
    pub fn evaluate(&self, depths: &[f64]) -> Result<RecordBatch, TransitionBatchError> {
        let mut values =
            vec![f64::NAN; self.n_profiles() * depths.len() * self.options.parts.len()];
        self.for_profiles(&mut values, depths.len(), |i, out| {
            evaluate(&self.profile(i), depths, out)
        })?;
        self.long_batch(&["depth"], &[depths], values)
    }

    /// Means over each `(top, bottom)` interval for every profile, as
    /// `(id, z_top, z_bottom, <part>...)`.
    ///
    /// Intervals that usable horizons do not fully cover give NaN, and so do
    /// those that touch a horizon without the mass columns `weighting` needs.
    pub fn interval_mean(
        &self,
        intervals: &[(f64, f64)],
        weighting: Weighting,
    ) -> Result<RecordBatch, TransitionBatchError> {
        let density = self.density(weighting)?;
        let (tops, bottoms): (Vec<f64>, Vec<f64>) = intervals.iter().copied().unzip();
        let mut values =
            vec![f64::NAN; self.n_profiles() * intervals.len() * self.options.parts.len()];
        self.for_profiles(&mut values, intervals.len(), |i, out| {
            let d = density.as_ref().map(|d| &d[self.profiles[i].clone()]);
            interval_mean(&self.profile(i), &tops, &bottoms, d, out)
        })?;
        self.long_batch(&["z_top", "z_bottom"], &[&tops, &bottoms], values)
    }

    fn density(&self, weighting: Weighting) -> Result<Option<Vec<f64>>, TransitionBatchError> {
        if weighting == Weighting::Depth {
            return Ok(None);
        }
        let read = |name: &str, high: f64| {
            let v = nullable_f64(&self.batch, name)?;
            match v.iter().position(|&v| v < 0.0 || v > high) {
                Some(row) => setting(format!("column '{name}' is out of range at row {row}")),
                None => Ok(v),
            }
        };
        let (bd, rf) = (read("bd", f64::MAX)?, read("rf", 1.0)?);
        let om = match weighting {
            Weighting::Mineral => Some(read("om", 100.0)?),
            _ => None,
        };
        let mass =
            |&r: &usize| bd[r] * (1.0 - rf[r]) * om.as_ref().map_or(1.0, |om| 1.0 - om[r] / 100.0);
        Ok(Some(self.rows.iter().map(mass).collect()))
    }

    fn for_profiles(
        &self,
        values: &mut [f64],
        queries: usize,
        mut f: impl FnMut(usize, &mut [f64]) -> Result<(), TransitionError>,
    ) -> Result<(), TransitionBatchError> {
        if queries == 0 {
            return Ok(());
        }
        let size = queries * self.options.parts.len();
        for (i, out) in values.chunks_exact_mut(size).enumerate() {
            if !self.profiles[i].is_empty() {
                f(i, out).map_err(|source| TransitionBatchError::Fit {
                    row: self.first_rows[i],
                    source,
                    message: format!("{source:?}"),
                })?;
            }
        }
        Ok(())
    }

    fn long_batch(
        &self,
        names: &[&str],
        queries: &[&[f64]],
        values: Vec<f64>,
    ) -> Result<RecordBatch, TransitionBatchError> {
        let (n, m) = (self.n_profiles(), queries[0].len());
        let parts = &self.options.parts;
        let ids = borrow_id_column(&self.batch)?;
        let mut fields = vec![Field::new("id", ids.data_type(), false)];
        let mut columns =
            vec![ids.repeat_for_profiles(&self.first_rows, std::iter::repeat_n(m, n))];
        let mut push = |name: &str, column: Vec<f64>| {
            fields.push(Field::new(name, DataType::Float64, false));
            columns.push(Arc::new(Float64Array::from(column)) as _);
        };
        for (name, q) in names.iter().zip(queries) {
            push(name, q.repeat(n));
        }
        for (j, part) in parts.iter().enumerate() {
            let column = values.iter().skip(j).step_by(parts.len()).copied();
            push(part, column.collect());
        }
        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )?)
    }
}
