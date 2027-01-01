//! PyO3 Arrow C-Data bridge for `soilmotif-arrow`.

use std::sync::Arc;

use arrow_array::builder::StringBuilder;
use arrow_array::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use arrow_array::ffi_stream::FFI_ArrowArrayStream;
use arrow_array::{
    Array, ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyCapsule;
use soilmotif_arrow::transition::{
    fit_transitions as arrow_fit_transitions, Replacement, TransitionBatch, TransitionBatchError,
    TransitionOptions,
};
use soilmotif_arrow::{
    eval_to_record_batch, export_record_batch, fit_batch as arrow_fit_batch, fit_to_record_batch,
    horizon_density, horizons_to_csr, import_record_batch, import_stream_from_raw,
    interval_mean_to_record_batch, stock_to_record_batch, weighted_interval_mean_to_record_batch,
    ArrowAdapterError, Weighting,
};
use soilmotif_core::transition::{Distinctness, Domain, Scale};
use soilmotif_core::SplineFidelity;

#[derive(FromPyObject)]
enum LambdaArg {
    Scalar(f64),
    PerProfile(Vec<f64>),
}

impl LambdaArg {
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Scalar(v) => std::slice::from_ref(v),
            Self::PerProfile(v) => v.as_slice(),
        }
    }
}

fn adapter_err_to_py(err: ArrowAdapterError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn weighting_from_str(weighting: &str) -> PyResult<Weighting> {
    match weighting {
        "depth" => Ok(Weighting::Depth),
        "fine_earth" => Ok(Weighting::FineEarth),
        "mineral" => Ok(Weighting::Mineral),
        other => Err(PyValueError::new_err(format!(
            "weighting must be 'depth', 'fine_earth' or 'mineral', got '{other}'"
        ))),
    }
}

fn fidelity_from_flag(mass_weighted: bool) -> SplineFidelity {
    if mass_weighted {
        SplineFidelity::MassWeighted
    } else {
        SplineFidelity::Unweighted
    }
}

/// Zero-copy Arrow C-Data PyCapsule exporter for a single `RecordBatch`.
#[pyclass]
struct ArrowBatchCapsule {
    batch: RecordBatch,
}

#[pymethods]
impl ArrowBatchCapsule {
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
        if requested_schema.is_some() {
            return Err(PyValueError::new_err(
                "requested_schema is not supported in __arrow_c_array__",
            ));
        }
        let (ffi_array, ffi_schema) =
            export_record_batch(&self.batch).map_err(adapter_err_to_py)?;
        let schema_cap = PyCapsule::new(py, ffi_schema, Some(c"arrow_schema".to_owned()))?;
        let array_cap = PyCapsule::new(py, ffi_array, Some(c"arrow_array".to_owned()))?;
        Ok((schema_cap, array_cap))
    }
}

fn export_to_pyarrow<'py>(py: Python<'py>, batch: RecordBatch) -> PyResult<Bound<'py, PyAny>> {
    let capsule_obj = Py::new(py, ArrowBatchCapsule { batch })?;
    let pa = py.import("pyarrow")?;
    pa.getattr("record_batch")?.call1((capsule_obj,))
}

fn import_from_py<'py>(py: Python<'py>, obj: &Bound<'py, PyAny>) -> PyResult<RecordBatch> {
    if obj.hasattr("__arrow_c_array__")? {
        let tuple = obj.call_method0("__arrow_c_array__")?;
        let (schema_cap, array_cap): (Bound<'py, PyCapsule>, Bound<'py, PyCapsule>) =
            tuple.extract()?;
        let schema_ptr = schema_cap
            .pointer_checked(Some(c"arrow_schema"))?
            .cast::<FFI_ArrowSchema>();
        let array_ptr = array_cap
            .pointer_checked(Some(c"arrow_array"))?
            .cast::<FFI_ArrowArray>();
        // SAFETY: Both PyCapsules were validated by name (`"arrow_schema"`, `"arrow_array"`).
        // `FFI_ArrowArray::from_raw` moves ownership out of the capsule and sets its
        // `release` callback to `None` so Python GC does not double-free it.
        let batch = unsafe {
            let ffi_array = FFI_ArrowArray::from_raw(array_ptr.as_ptr());
            import_record_batch(ffi_array, schema_ptr.as_ref())
        }
        .map_err(adapter_err_to_py)?;
        return Ok(batch);
    }

    if obj.hasattr("__arrow_c_stream__")? {
        let stream_cap: Bound<'py, PyCapsule> =
            obj.call_method0("__arrow_c_stream__")?.extract()?;
        let stream_ptr = stream_cap
            .pointer_checked(Some(c"arrow_array_stream"))?
            .cast::<FFI_ArrowArrayStream>();
        // SAFETY: `import_stream_from_raw` moves callbacks out of the stream and
        // marks the source capsule released.
        let reader =
            unsafe { import_stream_from_raw(stream_ptr.as_ptr()) }.map_err(adapter_err_to_py)?;
        let mut batches = Vec::new();
        for item in reader {
            let batch = item.map_err(|e| PyValueError::new_err(e.to_string()))?;
            if batch.num_rows() > 0 {
                batches.push(batch);
            }
        }
        return match batches.len() {
            0 => Err(adapter_err_to_py(ArrowAdapterError::EmptyBatch)),
            1 => Ok(batches.pop().expect("single batch")),
            _ => {
                let pa = py.import("pyarrow")?;
                let py_batches: Vec<Bound<'py, PyAny>> = batches
                    .into_iter()
                    .map(|b| export_to_pyarrow(py, b))
                    .collect::<PyResult<_>>()?;
                let combined = pa.call_method1("concat_batches", (py_batches,))?;
                import_from_py(py, &combined)
            }
        };
    }

    Err(PyTypeError::new_err(
        "batch must implement __arrow_c_array__ or __arrow_c_stream__",
    ))
}

fn concat_stock_batches(
    id_type: &DataType,
    batches: &[RecordBatch],
) -> Result<RecordBatch, ArrowAdapterError> {
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let id_col: ArrayRef = match id_type {
        DataType::Int32 => {
            let mut out = Vec::with_capacity(total_rows);
            for b in batches {
                let arr = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .expect("Int32 id column");
                out.extend_from_slice(arr.values());
            }
            Arc::new(Int32Array::from(out))
        }
        DataType::Int64 => {
            let mut out = Vec::with_capacity(total_rows);
            for b in batches {
                let arr = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("Int64 id column");
                out.extend_from_slice(arr.values());
            }
            Arc::new(Int64Array::from(out))
        }
        DataType::Utf8 => {
            let total_bytes: usize = batches
                .iter()
                .map(|b| {
                    let arr = b
                        .column(0)
                        .as_any()
                        .downcast_ref::<StringArray>()
                        .expect("Utf8 id column");
                    (0..arr.len()).map(|i| arr.value(i).len()).sum::<usize>()
                })
                .sum();
            let mut builder = StringBuilder::with_capacity(total_rows, total_bytes);
            for b in batches {
                let arr = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("Utf8 id column");
                for i in 0..arr.len() {
                    builder.append_value(arr.value(i));
                }
            }
            Arc::new(builder.finish())
        }
        other => {
            return Err(ArrowAdapterError::InvalidColumnType {
                column: "id",
                expected: "Int32, Int64, or Utf8",
                actual: other.clone(),
            })
        }
    };

    let mut z_top = Vec::with_capacity(total_rows);
    let mut z_bottom = Vec::with_capacity(total_rows);
    let mut stock = Vec::with_capacity(total_rows);
    for b in batches {
        for (dst, col_idx) in [
            (&mut z_top, 1usize),
            (&mut z_bottom, 2usize),
            (&mut stock, 3usize),
        ] {
            let arr = b
                .column(col_idx)
                .as_any()
                .downcast_ref::<Float64Array>()
                .expect("Float64 stock column");
            dst.extend_from_slice(arr.values());
        }
    }

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", id_type.clone(), false),
        Field::new("z_top", DataType::Float64, false),
        Field::new("z_bottom", DataType::Float64, false),
        Field::new("stock", DataType::Float64, false),
    ]));
    RecordBatch::try_new(
        schema,
        vec![
            id_col,
            Arc::new(Float64Array::from(z_top)),
            Arc::new(Float64Array::from(z_bottom)),
            Arc::new(Float64Array::from(stock)),
        ],
    )
    .map_err(ArrowAdapterError::from)
}

/// Fit equal-area quadratic splines for every profile in `batch`.
///
/// `mass_weighted` changes only how much each horizon resists smoothing, by its
/// fine-earth mass. The curve is still fitted in depth.
#[pyfunction]
#[pyo3(signature = (batch, *, lambda_val=None, mass_weighted=false))]
fn fit_batch<'py>(
    py: Python<'py>,
    batch: &Bound<'py, PyAny>,
    lambda_val: Option<LambdaArg>,
    mass_weighted: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let rb = import_from_py(py, batch)?;
    let fidelity = fidelity_from_flag(mass_weighted);
    let lambda = lambda_val.unwrap_or(LambdaArg::Scalar(0.1));

    let csr = horizons_to_csr(&rb, fidelity).map_err(adapter_err_to_py)?;
    let fit = arrow_fit_batch(&csr, lambda.as_slice(), fidelity).map_err(adapter_err_to_py)?;
    let out = fit_to_record_batch(&fit).map_err(adapter_err_to_py)?;
    export_to_pyarrow(py, out)
}

/// Fit and evaluate equal-area quadratic splines at `depths` (cm).
#[pyfunction]
#[pyo3(signature = (batch, depths, *, lambda_val=None, mass_weighted=false, vlow=None, vhigh=None))]
fn eval_batch<'py>(
    py: Python<'py>,
    batch: &Bound<'py, PyAny>,
    depths: Vec<f64>,
    lambda_val: Option<LambdaArg>,
    mass_weighted: bool,
    vlow: Option<f64>,
    vhigh: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let rb = import_from_py(py, batch)?;
    let fidelity = fidelity_from_flag(mass_weighted);
    let lambda = lambda_val.unwrap_or(LambdaArg::Scalar(0.1));
    let vlow = vlow.unwrap_or_else(|| f64::from(f32::MIN));
    let vhigh = vhigh.unwrap_or_else(|| f64::from(f32::MAX));

    let csr = horizons_to_csr(&rb, fidelity).map_err(adapter_err_to_py)?;
    let fit = arrow_fit_batch(&csr, lambda.as_slice(), fidelity).map_err(adapter_err_to_py)?;
    let out = eval_to_record_batch(&fit, &depths, vlow, vhigh).map_err(adapter_err_to_py)?;
    export_to_pyarrow(py, out)
}

/// Analytical spline mean over `intervals` of `(z_top, z_bottom)` cm per profile.
///
/// `weighting` is `"depth"`, `"fine_earth"` (needs `bd` and `rf`; for organic
/// matter) or `"mineral"` (also needs `om` in percent; for sand, silt and clay).
/// Intervals across a gap, or that touch a horizon without `om`, then give NaN.
/// A null `bd` or `rf` is an error.
///
/// `mass_weighted` is a different setting. It changes only how much each horizon
/// resists smoothing in the fit, and does not weight the mean.
///
/// A mass-weighted mean times the mass is not exactly `stock_batch`, which fits
/// its curve in cumulative mass. A mean of pH is a mean of the pH values, not the
/// pH of the mean acidity.
#[pyfunction]
#[pyo3(signature = (batch, intervals, *, lambda_val=None, mass_weighted=false, weighting="depth"))]
fn interval_mean_batch<'py>(
    py: Python<'py>,
    batch: &Bound<'py, PyAny>,
    intervals: Vec<(f64, f64)>,
    lambda_val: Option<LambdaArg>,
    mass_weighted: bool,
    weighting: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let weighting = weighting_from_str(weighting)?;
    let rb = import_from_py(py, batch)?;
    let fidelity = fidelity_from_flag(mass_weighted);
    let lambda = lambda_val.unwrap_or(LambdaArg::Scalar(0.1));
    let csr = horizons_to_csr(&rb, fidelity).map_err(adapter_err_to_py)?;
    let density = horizon_density(&rb, weighting).map_err(adapter_err_to_py)?;

    let out = if intervals.is_empty() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", csr.ids.data_type(), false),
            Field::new("z_top", DataType::Float64, false),
            Field::new("z_bottom", DataType::Float64, false),
            Field::new("value", DataType::Float64, false),
        ]));
        RecordBatch::new_empty(schema)
    } else {
        let fit = arrow_fit_batch(&csr, lambda.as_slice(), fidelity).map_err(adapter_err_to_py)?;
        match density {
            None => interval_mean_to_record_batch(&fit, &intervals),
            Some(d) => weighted_interval_mean_to_record_batch(&fit, &csr, &d, &intervals),
        }
        .map_err(adapter_err_to_py)?
    };
    export_to_pyarrow(py, out)
}

/// Integrate mass-space carbon stock (Mg C/ha) over `intervals` of `(z_top, z_bottom)` cm.
#[pyfunction]
#[pyo3(signature = (batch, intervals, *, lambda_val=None))]
fn stock_batch<'py>(
    py: Python<'py>,
    batch: &Bound<'py, PyAny>,
    intervals: Vec<(f64, f64)>,
    lambda_val: Option<LambdaArg>,
) -> PyResult<Bound<'py, PyAny>> {
    let rb = import_from_py(py, batch)?;
    let lambda = lambda_val.unwrap_or(LambdaArg::Scalar(0.1));
    let csr = horizons_to_csr(&rb, SplineFidelity::MassWeighted).map_err(adapter_err_to_py)?;

    let out = match intervals.as_slice() {
        [] => {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", csr.ids.data_type(), false),
                Field::new("z_top", DataType::Float64, false),
                Field::new("z_bottom", DataType::Float64, false),
                Field::new("stock", DataType::Float64, false),
            ]));
            RecordBatch::new_empty(schema)
        }
        [(z_top, z_bottom)] => stock_to_record_batch(&csr, lambda.as_slice(), *z_top, *z_bottom)
            .map_err(adapter_err_to_py)?,
        many => {
            let mut per_interval = Vec::with_capacity(many.len());
            for &(z_top, z_bottom) in many {
                per_interval.push(
                    stock_to_record_batch(&csr, lambda.as_slice(), z_top, z_bottom)
                        .map_err(adapter_err_to_py)?,
                );
            }
            concat_stock_batches(&csr.ids.data_type(), &per_interval).map_err(adapter_err_to_py)?
        }
    };
    export_to_pyarrow(py, out)
}

fn transition_err_to_py(err: TransitionBatchError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[derive(FromPyObject)]
enum ReplacementArg {
    Rule(String),
    Same(f64),
    PerPart(Vec<f64>),
}

/// Plateau-and-transition profiles, from `fit_transitions`.
#[pyclass(frozen)]
struct TransitionFit(TransitionBatch);

#[pymethods]
impl TransitionFit {
    /// One row per input row: `status`, plateaus, ramp fractions, transition
    /// widths (cm) and overshoot. Rows that were left out have NaN numbers.
    fn table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let out = self.0.to_record_batch().map_err(transition_err_to_py)?;
        export_to_pyarrow(py, out)
    }

    /// Values at `depths` (cm) per profile. Depths without data give NaN.
    fn evaluate<'py>(&self, py: Python<'py>, depths: Vec<f64>) -> PyResult<Bound<'py, PyAny>> {
        let out = self.0.evaluate(&depths).map_err(transition_err_to_py)?;
        export_to_pyarrow(py, out)
    }

    /// Means over `intervals` of `(z_top, z_bottom)` cm per profile.
    ///
    /// `weighting` is `"depth"`, `"fine_earth"` (needs `bd` and `rf`) or
    /// `"mineral"` (needs `bd`, `rf` and `om` in percent).
    #[pyo3(signature = (intervals, *, weighting="depth"))]
    fn interval_mean<'py>(
        &self,
        py: Python<'py>,
        intervals: Vec<(f64, f64)>,
        weighting: &str,
    ) -> PyResult<Bound<'py, PyAny>> {
        let weighting = weighting_from_str(weighting)?;
        let out = self
            .0
            .interval_mean(&intervals, weighting)
            .map_err(transition_err_to_py)?;
        export_to_pyarrow(py, out)
    }
}

/// Fit plateau-and-transition profiles to the columns named in `parts`.
///
/// Two or more parts are a composition that sums to `total`; rows more than
/// `tolerance` away from it (default 2 % of `total`) are left out. One part is a
/// property between `limits`. `scale` is `"original"` or `"log_ratio"`.
///
/// `width` is the fraction of the widest transition that fits. An optional
/// `width_below` column gives widths in cm instead, per horizon.
///
/// `replacement` is what zeros become before the fit, on either scale: one value,
/// one per part, or `"half_step"` for half of each column's finest decimal step.
/// Without it zeros stay, and a log-ratio fit stops at the first one.
#[pyfunction]
#[pyo3(signature = (batch, parts, *, scale="original", width=0.5, limits=(0.0, 100.0), total=100.0, tolerance=None, replacement=None))]
#[allow(clippy::too_many_arguments)]
fn fit_transitions(
    py: Python<'_>,
    batch: &Bound<'_, PyAny>,
    parts: Vec<String>,
    scale: &str,
    width: f64,
    limits: (f64, f64),
    total: f64,
    tolerance: Option<f64>,
    replacement: Option<ReplacementArg>,
) -> PyResult<TransitionFit> {
    let scale = match scale {
        "original" => Scale::Original,
        "log_ratio" => Scale::LogRatio,
        other => {
            return Err(PyValueError::new_err(format!(
                "scale must be 'original' or 'log_ratio', got '{other}'"
            )))
        }
    };
    let replacement = match replacement {
        None => Replacement::None,
        Some(ReplacementArg::Rule(rule)) if rule == "half_step" => Replacement::HalfReportingStep,
        Some(ReplacementArg::Rule(rule)) => {
            return Err(PyValueError::new_err(format!(
                "replacement must be a number, a list or 'half_step', got '{rule}'"
            )))
        }
        Some(ReplacementArg::Same(v)) => Replacement::PerPart(vec![v; parts.len()]),
        Some(ReplacementArg::PerPart(v)) => Replacement::PerPart(v),
    };
    let domain = if parts.len() == 1 {
        Domain::Bounded {
            low: limits.0,
            high: limits.1,
        }
    } else {
        Domain::Composition { total }
    };
    let options = TransitionOptions {
        parts,
        domain,
        tolerance: tolerance.unwrap_or(0.02 * total),
        scale,
        relative_width: width,
        replacement,
    };
    let rb = import_from_py(py, batch)?;
    arrow_fit_transitions(&rb, &options)
        .map(TransitionFit)
        .map_err(transition_err_to_py)
}

/// Transition width in cm for each field class of boundary distinctness.
#[pyfunction]
fn distinctness_widths() -> Vec<(&'static str, f64)> {
    Distinctness::ALL
        .iter()
        .map(|d| (d.name(), d.width_cm()))
        .collect()
}

#[pymodule]
fn soilmotif_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ArrowBatchCapsule>()?;
    m.add_function(wrap_pyfunction!(fit_batch, m)?)?;
    m.add_function(wrap_pyfunction!(eval_batch, m)?)?;
    m.add_function(wrap_pyfunction!(interval_mean_batch, m)?)?;
    m.add_function(wrap_pyfunction!(stock_batch, m)?)?;
    m.add_class::<TransitionFit>()?;
    m.add_function(wrap_pyfunction!(fit_transitions, m)?)?;
    m.add_function(wrap_pyfunction!(distinctness_widths, m)?)?;
    Ok(())
}
