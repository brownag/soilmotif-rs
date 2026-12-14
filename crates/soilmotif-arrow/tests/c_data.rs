use std::sync::Arc;

use arrow_array::ffi::to_ffi;
use arrow_array::{
    Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray, StructArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Fields, Schema};
use soilmotif_arrow::{
    eval_to_record_batch, export_record_batch, export_stream, fit_batch, fit_to_record_batch,
    horizons_to_csr, import_horizon_batch, import_horizon_stream, import_record_batch,
    import_stream, import_stream_from_raw, stock_to_record_batch, ArrowAdapterError,
};
use soilmotif_core::SplineFidelity;

fn f64_ptr(batch: &RecordBatch, name: &str) -> *const f64 {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
        .as_ptr()
}

fn f64_slice<'a>(batch: &'a RecordBatch, name: &str) -> &'a [f64] {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
        .as_ref()
}

fn i32_ptr(batch: &RecordBatch, name: &str) -> *const i32 {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .as_ptr()
}

fn i64_ptr(batch: &RecordBatch, name: &str) -> *const i64 {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .values()
        .as_ptr()
}

fn make_i32_mass_batch(id_offset: i32) -> RecordBatch {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
        Field::new("bd", DataType::Float64, false),
        Field::new("rf", DataType::Float64, false),
    ]);
    RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int32Array::from(vec![
                id_offset,
                id_offset,
                id_offset,
                id_offset + 10,
                id_offset + 10,
            ])),
            Arc::new(Float64Array::from(vec![0.0, 20.0, 50.0, 0.0, 50.0])),
            Arc::new(Float64Array::from(vec![20.0, 50.0, 100.0, 50.0, 100.0])),
            Arc::new(Float64Array::from(vec![30.0, 12.5, 4.0, 10.0, 10.0])),
            Arc::new(Float64Array::from(vec![1.0, 1.25, 1.5, 1.0, 1.0])),
            Arc::new(Float64Array::from(vec![0.0, 0.5, 0.25, 0.0, 0.0])),
        ],
    )
    .unwrap()
}

fn assert_eval_batch_eq_with_nan(actual: &RecordBatch, expected: &RecordBatch) {
    assert_eq!(actual.schema(), expected.schema());
    assert_eq!(actual.num_rows(), expected.num_rows());
    assert_eq!(
        actual.column_by_name("id").unwrap().as_ref(),
        expected.column_by_name("id").unwrap().as_ref()
    );
    assert_eq!(f64_slice(actual, "depth"), f64_slice(expected, "depth"));
    for (&got, &exp) in f64_slice(actual, "value")
        .iter()
        .zip(f64_slice(expected, "value").iter())
    {
        if exp.is_nan() {
            assert!(got.is_nan(), "expected NaN, got {got}");
        } else {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
    }
}

#[test]
fn c_data_roundtrip_horizons_and_results_zero_copy() {
    let orig_horizons = make_i32_mass_batch(10);
    let (ffi_arr, ffi_schema) = export_record_batch(&orig_horizons).unwrap();
    // SAFETY: `ffi_arr` and `ffi_schema` were just produced by `export_record_batch`.
    let imported_horizons =
        unsafe { import_horizon_batch(ffi_arr, &ffi_schema, SplineFidelity::MassWeighted) }
            .unwrap();

    assert_eq!(imported_horizons, orig_horizons);
    assert_eq!(
        i32_ptr(&imported_horizons, "id"),
        i32_ptr(&orig_horizons, "id")
    );
    for col in ["top", "bottom", "value", "bd", "rf"] {
        assert_eq!(
            f64_ptr(&imported_horizons, col),
            f64_ptr(&orig_horizons, col),
            "buffer copied for column {col}"
        );
    }

    let csr = horizons_to_csr(&imported_horizons, SplineFidelity::MassWeighted).unwrap();
    let fit = fit_batch(&csr, &[0.1], SplineFidelity::MassWeighted).unwrap();
    let fit_rb = fit_to_record_batch(&fit).unwrap();
    let eval_rb = eval_to_record_batch(&fit, &[-1.0, 5.0, 75.0, 150.0], 0.0, 100.0).unwrap();
    let stock_rb = stock_to_record_batch(&csr, &[0.1], 0.0, 100.0).unwrap();

    // Fit batch C Data round-trip
    let (fit_arr, fit_schema) = export_record_batch(&fit_rb).unwrap();
    // SAFETY: `fit_arr` and `fit_schema` were produced by `export_record_batch`.
    let imported_fit = unsafe { import_record_batch(fit_arr, &fit_schema) }.unwrap();
    assert_eq!(imported_fit, fit_rb);
    assert_eq!(i32_ptr(&imported_fit, "id"), i32_ptr(&fit_rb, "id"));
    for col in ["seg_top", "seg_bottom", "c0", "c1", "c2"] {
        assert_eq!(f64_ptr(&imported_fit, col), f64_ptr(&fit_rb, col));
    }

    // Eval batch C Data round-trip (includes NaN values outside fitted extent)
    assert!(f64_slice(&eval_rb, "value").iter().any(|v| v.is_nan()));
    let (eval_arr, eval_schema) = export_record_batch(&eval_rb).unwrap();
    // SAFETY: `eval_arr` and `eval_schema` were produced by `export_record_batch`.
    let imported_eval = unsafe { import_record_batch(eval_arr, &eval_schema) }.unwrap();
    assert_eval_batch_eq_with_nan(&imported_eval, &eval_rb);
    assert_eq!(i32_ptr(&imported_eval, "id"), i32_ptr(&eval_rb, "id"));
    for col in ["depth", "value"] {
        assert_eq!(f64_ptr(&imported_eval, col), f64_ptr(&eval_rb, col));
    }

    // Stock batch C Data round-trip
    let (stock_arr, stock_schema) = export_record_batch(&stock_rb).unwrap();
    // SAFETY: `stock_arr` and `stock_schema` were produced by `export_record_batch`.
    let imported_stock = unsafe { import_record_batch(stock_arr, &stock_schema) }.unwrap();
    assert_eq!(imported_stock, stock_rb);
    assert_eq!(i32_ptr(&imported_stock, "id"), i32_ptr(&stock_rb, "id"));
    for col in ["z_top", "z_bottom", "stock"] {
        assert_eq!(f64_ptr(&imported_stock, col), f64_ptr(&stock_rb, col));
    }
}

#[test]
fn c_data_roundtrip_int64_and_utf8_ids_zero_copy() {
    let i64_schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let i64_batch = RecordBatch::try_new(
        Arc::new(i64_schema),
        vec![
            Arc::new(Int64Array::from(vec![1_i64, 1, 2])),
            Arc::new(Float64Array::from(vec![0.0, 10.0, 0.0])),
            Arc::new(Float64Array::from(vec![10.0, 20.0, 15.0])),
            Arc::new(Float64Array::from(vec![8.0, 4.0, 12.0])),
        ],
    )
    .unwrap();
    let (arr, schema) = export_record_batch(&i64_batch).unwrap();
    // SAFETY: `arr` and `schema` were produced by `export_record_batch`.
    let reimported =
        unsafe { import_horizon_batch(arr, &schema, SplineFidelity::Unweighted) }.unwrap();
    assert_eq!(reimported, i64_batch);
    assert_eq!(i64_ptr(&reimported, "id"), i64_ptr(&i64_batch, "id"));
    for col in ["top", "bottom", "value"] {
        assert_eq!(f64_ptr(&reimported, col), f64_ptr(&i64_batch, col));
    }

    let utf8_schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let utf8_batch = RecordBatch::try_new(
        Arc::new(utf8_schema),
        vec![
            Arc::new(StringArray::from(vec!["p0", "p0", "p1"])),
            Arc::new(Float64Array::from(vec![0.0, 10.0, 0.0])),
            Arc::new(Float64Array::from(vec![10.0, 25.0, 20.0])),
            Arc::new(Float64Array::from(vec![9.0, 3.0, 11.0])),
        ],
    )
    .unwrap();
    let (arr, schema) = export_record_batch(&utf8_batch).unwrap();
    // SAFETY: `arr` and `schema` were produced by `export_record_batch`.
    let reimported =
        unsafe { import_horizon_batch(arr, &schema, SplineFidelity::Unweighted) }.unwrap();
    assert_eq!(reimported, utf8_batch);
    for col in ["top", "bottom", "value"] {
        assert_eq!(f64_ptr(&reimported, col), f64_ptr(&utf8_batch, col));
    }
    let orig_str = utf8_batch
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let imp_str = reimported
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(imp_str.values().as_ptr(), orig_str.values().as_ptr());
    assert_eq!(imp_str.offsets().as_ptr(), orig_str.offsets().as_ptr());
}

#[test]
fn c_stream_roundtrip_horizons_and_results_zero_copy() {
    let b1 = make_i32_mass_batch(10);
    let b2 = make_i32_mass_batch(100);
    let schema = b1.schema();

    let stream = export_stream(vec![b1.clone(), b2.clone()], schema).unwrap();
    // SAFETY: `stream` was just produced by `export_stream`.
    let imported = unsafe { import_horizon_stream(stream, SplineFidelity::MassWeighted) }.unwrap();
    assert_eq!(imported.len(), 2);
    for (got, exp) in imported.iter().zip([&b1, &b2]) {
        assert_eq!(got, exp);
        assert_eq!(i32_ptr(got, "id"), i32_ptr(exp, "id"));
        for col in ["top", "bottom", "value", "bd", "rf"] {
            assert_eq!(f64_ptr(got, col), f64_ptr(exp, col));
        }
    }

    // Export fit result batches as a stream and import via `import_stream_from_raw`.
    let fit1 = {
        let csr = horizons_to_csr(&b1, SplineFidelity::MassWeighted).unwrap();
        let fit = fit_batch(&csr, &[0.1], SplineFidelity::MassWeighted).unwrap();
        fit_to_record_batch(&fit).unwrap()
    };
    let fit2 = {
        let csr = horizons_to_csr(&b2, SplineFidelity::MassWeighted).unwrap();
        let fit = fit_batch(&csr, &[0.5], SplineFidelity::MassWeighted).unwrap();
        fit_to_record_batch(&fit).unwrap()
    };
    let mut out_stream = export_stream(vec![fit1.clone(), fit2.clone()], fit1.schema()).unwrap();
    // SAFETY: `&mut out_stream` is non-null, aligned, and initialized by `export_stream`.
    let reader = unsafe { import_stream_from_raw(&mut out_stream) }.unwrap();
    assert!(out_stream.release().is_none());
    let imported_fits: Vec<RecordBatch> = reader.map(|r| r.unwrap()).collect();
    assert_eq!(imported_fits.len(), 2);
    for (got, exp) in imported_fits.iter().zip([&fit1, &fit2]) {
        assert_eq!(got, exp);
        assert_eq!(i32_ptr(got, "id"), i32_ptr(exp, "id"));
        for col in ["seg_top", "seg_bottom", "c0", "c1", "c2"] {
            assert_eq!(f64_ptr(got, col), f64_ptr(exp, col));
        }
    }
    // Also exercise `import_stream` directly.
    let stream2 = export_stream(vec![fit1.clone()], fit1.schema()).unwrap();
    // SAFETY: `stream2` was produced by `export_stream`.
    let reader2 = unsafe { import_stream(stream2) }.unwrap();
    let batches2: Vec<RecordBatch> = reader2.map(|r| r.unwrap()).collect();
    assert_eq!(batches2, vec![fit1]);
}

#[test]
fn c_data_import_rejects_invalid_inputs_without_panicking() {
    // 1. Non-struct schema
    let arr = Int32Array::from(vec![1, 2, 3]);
    let (ffi_arr, ffi_schema) = to_ffi(&arr.into_data()).unwrap();
    // SAFETY: `ffi_arr` and `ffi_schema` were produced by `to_ffi`.
    let err = unsafe { import_record_batch(ffi_arr, &ffi_schema) }.unwrap_err();
    assert!(matches!(err, ArrowAdapterError::Arrow(_)), "{err}");

    // 2. Top-level nullable StructArray with a null row
    let fields = Fields::from(vec![Field::new("id", DataType::Int32, false)]);
    let child = Arc::new(Int32Array::from(vec![1, 2])) as _;
    let nulls = NullBuffer::from(vec![true, false]);
    let struct_arr = StructArray::new(fields, vec![child], Some(nulls));
    let (ffi_arr, ffi_schema) = to_ffi(&struct_arr.into_data()).unwrap();
    // SAFETY: `ffi_arr` and `ffi_schema` were produced by `to_ffi`.
    let err = unsafe { import_record_batch(ffi_arr, &ffi_schema) }.unwrap_err();
    assert!(matches!(err, ArrowAdapterError::Arrow(_)), "{err}");

    // 3. Unsorted horizon table rejected by `import_horizon_batch`
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let unsorted = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int32Array::from(vec![2, 1])),
            Arc::new(Float64Array::from(vec![0.0, 0.0])),
            Arc::new(Float64Array::from(vec![10.0, 10.0])),
            Arc::new(Float64Array::from(vec![5.0, 4.0])),
        ],
    )
    .unwrap();
    let (ffi_arr, ffi_schema) = export_record_batch(&unsorted).unwrap();
    // SAFETY: `ffi_arr` and `ffi_schema` were produced by `export_record_batch`.
    let err = unsafe { import_horizon_batch(ffi_arr, &ffi_schema, SplineFidelity::Unweighted) }
        .unwrap_err();
    assert_eq!(
        err,
        ArrowAdapterError::Unsorted {
            column: "id",
            row: 1
        }
    );

    // 4. Schema mismatch in `export_stream`
    let b1 = make_i32_mass_batch(10);
    let other_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let err = export_stream(vec![b1], other_schema).unwrap_err();
    assert!(matches!(err, ArrowAdapterError::Arrow(_)), "{err}");

    // 5. Null stream pointer in `import_stream_from_raw`
    // SAFETY: Explicitly testing null-pointer validation.
    let err = unsafe { import_stream_from_raw(std::ptr::null_mut()) }.unwrap_err();
    assert!(matches!(err, ArrowAdapterError::Arrow(_)), "{err}");
}
