//! Core CSR fitting/evaluation/stock execution and Arrow `RecordBatch` export.

use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use soilmotif_core::csr::{self as core_csr, FitRef};
use soilmotif_core::{QuadCoeffs, SplineFidelity};

use crate::input::{CsrBatch, IdColumn};
use crate::ArrowAdapterError;

/// Fitted spline segments and bounds paired with the input profile IDs.
#[derive(Debug, Clone)]
pub struct FitBatch<'a> {
    pub ids: IdColumn<'a>,
    pub profile_rows: Vec<usize>,
    pub segments: Vec<QuadCoeffs>,
    pub bounds: Vec<f32>,
    pub seg_offsets: Vec<usize>,
}

impl FitBatch<'_> {
    /// Number of fitted profiles.
    pub fn n_profiles(&self) -> usize {
        self.seg_offsets.len().saturating_sub(1)
    }

    /// Borrow as a `soilmotif_core::csr::FitRef`.
    pub fn as_fit_ref(&self) -> FitRef<'_> {
        FitRef {
            segments: &self.segments,
            bounds: &self.bounds,
            seg_offsets: &self.seg_offsets,
        }
    }
}

fn f64_col(values: Vec<f64>) -> ArrayRef {
    Arc::new(Float64Array::from(values))
}

fn f64_field(name: &str) -> Field {
    Field::new(name, DataType::Float64, false)
}

/// Fit every profile in `csr` via `soilmotif_core::csr::fit_csr`.
pub fn fit_batch<'a>(
    csr: &CsrBatch<'a>,
    lambda: &[f64],
    fidelity: SplineFidelity,
) -> Result<FitBatch<'a>, ArrowAdapterError> {
    let csr_ref = csr.as_csr_ref();
    let n = csr.n_profiles();
    let cap = core_csr::fit_capacity(&csr_ref);
    let mut segments = vec![QuadCoeffs::default(); cap];
    let mut bounds = vec![0.0f32; cap + n];
    let mut seg_offsets = vec![0usize; n + 1];

    let total_segs = core_csr::fit_csr(
        &csr_ref,
        lambda,
        fidelity,
        &mut segments,
        &mut bounds,
        &mut seg_offsets,
    )
    .map_err(|e| ArrowAdapterError::from_csr(e, Some(&csr_ref), Some(lambda)))?;

    segments.truncate(total_segs);
    bounds.truncate(total_segs + n);
    Ok(FitBatch {
        ids: csr.ids,
        profile_rows: csr.group_offsets[..n].to_vec(),
        segments,
        bounds,
        seg_offsets,
    })
}

/// Export fitted segments as a `RecordBatch` with schema
/// `(id, seg_top, seg_bottom, c0, c1, c2)`, one row per segment.
pub fn fit_to_record_batch(fit: &FitBatch<'_>) -> Result<RecordBatch, ArrowAdapterError> {
    fit.as_fit_ref()
        .validate()
        .map_err(|e| ArrowAdapterError::from_csr(e, None, None))?;

    let n = fit.n_profiles();
    let total_segs = fit.segments.len();

    let id_col = fit.ids.repeat_for_profiles(
        &fit.profile_rows,
        fit.seg_offsets.windows(2).map(|w| w[1] - w[0]),
    );

    let mut seg_top = Vec::with_capacity(total_segs);
    let mut seg_bottom = Vec::with_capacity(total_segs);
    let mut c0 = Vec::with_capacity(total_segs);
    let mut c1 = Vec::with_capacity(total_segs);
    let mut c2 = Vec::with_capacity(total_segs);

    for i in 0..n {
        let (a, b) = (fit.seg_offsets[i], fit.seg_offsets[i + 1]);
        for k in 0..(b - a) {
            let seg = fit.segments[a + k];
            seg_top.push(f64::from(fit.bounds[a + i + k]));
            seg_bottom.push(f64::from(fit.bounds[a + i + k + 1]));
            c0.push(f64::from(seg.c0));
            c1.push(f64::from(seg.c1));
            c2.push(f64::from(seg.c2));
        }
    }

    let schema = Schema::new(vec![
        Field::new("id", fit.ids.data_type(), false),
        f64_field("seg_top"),
        f64_field("seg_bottom"),
        f64_field("c0"),
        f64_field("c1"),
        f64_field("c2"),
    ]);

    Ok(RecordBatch::try_new(
        Arc::new(schema),
        vec![
            id_col,
            f64_col(seg_top),
            f64_col(seg_bottom),
            f64_col(c0),
            f64_col(c1),
            f64_col(c2),
        ],
    )?)
}

/// Evaluate `fit` at `depths` (cm) clamped to `[vlow, vhigh]` and export as a
/// `RecordBatch` with schema `(id, depth, value)`.
///
/// Depths outside a profile's fitted extent produce non-null `f64::NAN`.
pub fn eval_to_record_batch(
    fit: &FitBatch<'_>,
    depths: &[f64],
    vlow: f64,
    vhigh: f64,
) -> Result<RecordBatch, ArrowAdapterError> {
    let n = fit.n_profiles();
    let m = depths.len();
    let total = n.checked_mul(m).ok_or_else(|| {
        ArrowAdapterError::from_csr(
            soilmotif_core::csr::CsrError {
                kind: soilmotif_core::csr::CsrErrorKind::OutputCapacityExceeded,
                profile: 0,
            },
            None,
            None,
        )
    })?;

    let mut values = vec![0.0f64; total];
    core_csr::eval_csr(&fit.as_fit_ref(), depths, vlow, vhigh, &mut values)
        .map_err(|e| ArrowAdapterError::from_csr(e, None, None))?;

    let id_col = fit
        .ids
        .repeat_for_profiles(&fit.profile_rows, std::iter::repeat_n(m, n));
    let mut depth_col = Vec::with_capacity(total);
    for _ in 0..n {
        depth_col.extend_from_slice(depths);
    }

    let schema = Schema::new(vec![
        Field::new("id", fit.ids.data_type(), false),
        f64_field("depth"),
        f64_field("value"),
    ]);

    Ok(RecordBatch::try_new(
        Arc::new(schema),
        vec![id_col, f64_col(depth_col), f64_col(values)],
    )?)
}

/// Integrate carbon stock (Mg C/ha) over `[z_top, z_bottom]` cm for every
/// profile in `csr` and export as a `RecordBatch` with schema
/// `(id, z_top, z_bottom, stock)`.
pub fn stock_to_record_batch(
    csr: &CsrBatch<'_>,
    lambda: &[f64],
    z_top: f64,
    z_bottom: f64,
) -> Result<RecordBatch, ArrowAdapterError> {
    let csr_ref = csr.as_csr_ref();
    let n = csr.n_profiles();
    let mut stocks = vec![0.0f64; n];

    core_csr::stock_csr(&csr_ref, lambda, z_top, z_bottom, &mut stocks)
        .map_err(|e| ArrowAdapterError::from_csr(e, Some(&csr_ref), Some(lambda)))?;

    let id_col = csr
        .ids
        .repeat_for_profiles(&csr.group_offsets[..n], std::iter::repeat_n(1usize, n));

    let schema = Schema::new(vec![
        Field::new("id", csr.ids.data_type(), false),
        f64_field("z_top"),
        f64_field("z_bottom"),
        f64_field("stock"),
    ]);

    Ok(RecordBatch::try_new(
        Arc::new(schema),
        vec![
            id_col,
            f64_col(vec![z_top; n]),
            f64_col(vec![z_bottom; n]),
            f64_col(stocks),
        ],
    )?)
}
