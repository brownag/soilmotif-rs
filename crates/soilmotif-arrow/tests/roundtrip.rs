use std::sync::Arc;

use arrow_array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use soilmotif_arrow::{
    eval_to_record_batch, fit_batch, fit_to_record_batch, horizons_to_csr, stock_to_record_batch,
    ArrowAdapterError,
};
use soilmotif_core::csr::{eval_csr, fit_capacity, fit_csr, stock_csr, CsrRef, FitRef};
use soilmotif_core::{QuadCoeffs, SplineFidelity};

fn f64_col<'a>(arr: &'a RecordBatch, name: &str) -> &'a [f64] {
    arr.column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
        .as_ref()
}

fn make_i32_mass_batch() -> RecordBatch {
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
            Arc::new(Int32Array::from(vec![10, 10, 10, 20, 20])),
            Arc::new(Float64Array::from(vec![0.0, 20.0, 50.0, 0.0, 50.0])),
            Arc::new(Float64Array::from(vec![20.0, 50.0, 100.0, 50.0, 100.0])),
            Arc::new(Float64Array::from(vec![30.0, 12.5, 4.0, 10.0, 10.0])),
            Arc::new(Float64Array::from(vec![1.0, 1.25, 1.5, 1.0, 1.0])),
            Arc::new(Float64Array::from(vec![0.0, 0.5, 0.25, 0.0, 0.0])),
        ],
    )
    .unwrap()
}

#[test]
fn zero_copy_pointer_equality_and_sliced_batch() {
    let batch = make_i32_mass_batch();
    let csr = horizons_to_csr(&batch, SplineFidelity::MassWeighted).unwrap();

    assert_eq!(csr.group_offsets, vec![0, 3, 5]);
    assert_eq!(csr.top.as_ptr(), f64_col(&batch, "top").as_ptr());
    assert_eq!(csr.bottom.as_ptr(), f64_col(&batch, "bottom").as_ptr());
    assert_eq!(csr.value.as_ptr(), f64_col(&batch, "value").as_ptr());
    assert_eq!(csr.bd.unwrap().as_ptr(), f64_col(&batch, "bd").as_ptr());
    assert_eq!(csr.rf.unwrap().as_ptr(), f64_col(&batch, "rf").as_ptr());

    // Sliced RecordBatch keeps the same underlying buffer pointers at offset.
    let sliced = batch.slice(3, 2);
    let csr_sliced = horizons_to_csr(&sliced, SplineFidelity::Unweighted).unwrap();
    assert_eq!(csr_sliced.group_offsets, vec![0, 2]);
    // Unweighted still borrows bd and rf when both are present.
    assert_eq!(csr_sliced.top.as_ptr(), unsafe {
        f64_col(&batch, "top").as_ptr().add(3)
    });
    assert_eq!(csr_sliced.bd.unwrap().as_ptr(), unsafe {
        f64_col(&batch, "bd").as_ptr().add(3)
    });
    assert_eq!(csr_sliced.rf.unwrap().as_ptr(), unsafe {
        f64_col(&batch, "rf").as_ptr().add(3)
    });
}

#[test]
fn roundtrip_fit_eval_stock_matches_core_exactly() {
    // Profile 0 (gapped): 0..10, 20..30 -> 3 segments
    // Profile 1 (contiguous): 0..15, 15..40 -> 2 segments
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(StringArray::from(vec!["p_a", "p_a", "p_b", "p_b"])),
            Arc::new(Float64Array::from(vec![0.0, 20.0, 0.0, 15.0])),
            Arc::new(Float64Array::from(vec![10.0, 30.0, 15.0, 40.0])),
            Arc::new(Float64Array::from(vec![12.0, 4.0, 20.0, 8.0])),
        ],
    )
    .unwrap();

    let csr = horizons_to_csr(&batch, SplineFidelity::Unweighted).unwrap();
    assert_eq!(csr.group_offsets, vec![0, 2, 4]);
    assert!(csr.bd.is_none() && csr.rf.is_none());

    let lambda = [0.1, 0.2];
    let fit = fit_batch(&csr, &lambda, SplineFidelity::Unweighted).unwrap();
    let fit_rb = fit_to_record_batch(&fit).unwrap();

    assert_eq!(
        fit_rb
            .schema()
            .fields()
            .iter()
            .map(|f| (f.name().as_str(), f.data_type().clone()))
            .collect::<Vec<_>>(),
        vec![
            ("id", DataType::Utf8),
            ("seg_top", DataType::Float64),
            ("seg_bottom", DataType::Float64),
            ("c0", DataType::Float64),
            ("c1", DataType::Float64),
            ("c2", DataType::Float64),
        ]
    );
    assert_eq!(fit_rb.num_rows(), 5);
    let fit_ids = fit_rb
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert_eq!(
        (0..5).map(|i| fit_ids.value(i)).collect::<Vec<_>>(),
        vec!["p_a", "p_a", "p_a", "p_b", "p_b"]
    );

    // Direct core comparison
    let core_csr = CsrRef {
        top: f64_col(&batch, "top"),
        bottom: f64_col(&batch, "bottom"),
        value: f64_col(&batch, "value"),
        group_offsets: &[0, 2, 4],
        bd: None,
        rf: None,
    };
    let cap = fit_capacity(&core_csr);
    let mut segs = vec![QuadCoeffs::default(); cap];
    let mut bnds = vec![0.0f32; cap + 2];
    let mut offs = vec![0usize; 3];
    let total = fit_csr(
        &core_csr,
        &lambda,
        SplineFidelity::Unweighted,
        &mut segs,
        &mut bnds,
        &mut offs,
    )
    .unwrap();
    assert_eq!(total, 5);
    let core_fit = FitRef {
        segments: &segs[..total],
        bounds: &bnds[..total + 2],
        seg_offsets: &offs,
    };

    assert_eq!(f64_col(&fit_rb, "seg_top"), &[0.0, 10.0, 20.0, 0.0, 15.0]);
    assert_eq!(
        f64_col(&fit_rb, "seg_bottom"),
        &[10.0, 20.0, 30.0, 15.0, 40.0]
    );
    let expected_c0: Vec<f64> = core_fit.segments.iter().map(|s| f64::from(s.c0)).collect();
    let expected_c1: Vec<f64> = core_fit.segments.iter().map(|s| f64::from(s.c1)).collect();
    let expected_c2: Vec<f64> = core_fit.segments.iter().map(|s| f64::from(s.c2)).collect();
    assert_eq!(f64_col(&fit_rb, "c0"), expected_c0.as_slice());
    assert_eq!(f64_col(&fit_rb, "c1"), expected_c1.as_slice());
    assert_eq!(f64_col(&fit_rb, "c2"), expected_c2.as_slice());

    // Eval roundtrip
    let depths = [-1.0, 5.0, 15.0, 35.0];
    let eval_rb = eval_to_record_batch(&fit, &depths, 0.0, 10.0).unwrap();
    assert_eq!(
        eval_rb
            .schema()
            .fields()
            .iter()
            .map(|f| (f.name().as_str(), f.data_type().clone()))
            .collect::<Vec<_>>(),
        vec![
            ("id", DataType::Utf8),
            ("depth", DataType::Float64),
            ("value", DataType::Float64),
        ]
    );
    assert_eq!(eval_rb.num_rows(), 8);
    assert_eq!(eval_rb.column_by_name("value").unwrap().null_count(), 0);

    let mut expected_eval = vec![0.0f64; 8];
    eval_csr(&core_fit, &depths, 0.0, 10.0, &mut expected_eval).unwrap();
    let got_eval = f64_col(&eval_rb, "value");
    for (got, exp) in got_eval.iter().zip(expected_eval.iter()) {
        if exp.is_nan() {
            assert!(got.is_nan());
        } else {
            assert_eq!(got.to_bits(), exp.to_bits());
        }
    }
    assert_eq!(
        f64_col(&eval_rb, "depth"),
        &[-1.0, 5.0, 15.0, 35.0, -1.0, 5.0, 15.0, 35.0]
    );

    // Stock on mass batch (also verifying reuse of Unweighted CsrBatch when bd/rf are present)
    let mass_batch = make_i32_mass_batch();
    let mass_csr = horizons_to_csr(&mass_batch, SplineFidelity::Unweighted).unwrap();
    let stock_rb = stock_to_record_batch(&mass_csr, &[0.1], 0.0, 100.0).unwrap();
    assert_eq!(
        stock_rb
            .schema()
            .fields()
            .iter()
            .map(|f| (f.name().as_str(), f.data_type().clone()))
            .collect::<Vec<_>>(),
        vec![
            ("id", DataType::Int32),
            ("z_top", DataType::Float64),
            ("z_bottom", DataType::Float64),
            ("stock", DataType::Float64),
        ]
    );
    assert_eq!(stock_rb.num_rows(), 2);
    let stock_ids = stock_rb
        .column_by_name("id")
        .unwrap()
        .as_any()
        .downcast_ref::<Int32Array>()
        .unwrap()
        .values()
        .as_ref();
    assert_eq!(stock_ids, &[10, 20]);
    assert_eq!(f64_col(&stock_rb, "z_top"), &[0.0, 0.0]);
    assert_eq!(f64_col(&stock_rb, "z_bottom"), &[100.0, 100.0]);

    let mut expected_stock = [0.0f64; 2];
    stock_csr(
        &mass_csr.as_csr_ref(),
        &[0.1],
        0.0,
        100.0,
        &mut expected_stock,
    )
    .unwrap();
    assert_eq!(f64_col(&stock_rb, "stock"), &expected_stock);
}

#[test]
fn preserves_int64_id_type_across_outputs() {
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
        Field::new("bd", DataType::Float64, false),
        Field::new("rf", DataType::Float64, false),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(Int64Array::from(vec![100_i64, 100, 200])),
            Arc::new(Float64Array::from(vec![0.0, 20.0, 0.0])),
            Arc::new(Float64Array::from(vec![20.0, 50.0, 50.0])),
            Arc::new(Float64Array::from(vec![10.0, 5.0, 8.0])),
            Arc::new(Float64Array::from(vec![1.2, 1.3, 1.1])),
            Arc::new(Float64Array::from(vec![0.0, 0.1, 0.0])),
        ],
    )
    .unwrap();

    let csr = horizons_to_csr(&batch, SplineFidelity::MassWeighted).unwrap();
    let fit = fit_batch(&csr, &[0.1], SplineFidelity::MassWeighted).unwrap();
    let fit_rb = fit_to_record_batch(&fit).unwrap();
    let eval_rb = eval_to_record_batch(&fit, &[5.0, 25.0], 0.0, 100.0).unwrap();
    let stock_rb = stock_to_record_batch(&csr, &[0.1], 0.0, 50.0).unwrap();

    assert_eq!(
        fit_rb
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .as_ref(),
        &[100_i64, 100, 200]
    );
    assert_eq!(
        eval_rb
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .as_ref(),
        &[100_i64, 100, 200, 200]
    );
    assert_eq!(
        stock_rb
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .as_ref(),
        &[100_i64, 200]
    );
}

#[test]
fn validation_errors_name_column_and_row() {
    // 1. Empty batch
    let empty_schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let empty = RecordBatch::new_empty(Arc::new(empty_schema));
    assert!(matches!(
        horizons_to_csr(&empty, SplineFidelity::Unweighted),
        Err(ArrowAdapterError::EmptyBatch)
    ));

    // 2. Missing bd/rf for MassWeighted
    let unweighted_schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let missing_mass = RecordBatch::try_new(
        Arc::new(unweighted_schema),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Float64Array::from(vec![0.0])),
            Arc::new(Float64Array::from(vec![10.0])),
            Arc::new(Float64Array::from(vec![5.0])),
        ],
    )
    .unwrap();
    let err = horizons_to_csr(&missing_mass, SplineFidelity::MassWeighted).unwrap_err();
    assert_eq!(err, ArrowAdapterError::MissingColumn { column: "bd" });
    assert!(err.to_string().contains("bd"));

    // 3. Invalid column type
    let bad_type_schema = Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("top", DataType::Float32, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let bad_type = RecordBatch::try_new(
        Arc::new(bad_type_schema),
        vec![
            Arc::new(Int32Array::from(vec![1])),
            Arc::new(Float32Array::from(vec![0.0])),
            Arc::new(Float64Array::from(vec![10.0])),
            Arc::new(Float64Array::from(vec![5.0])),
        ],
    )
    .unwrap();
    let err = horizons_to_csr(&bad_type, SplineFidelity::Unweighted).unwrap_err();
    assert!(matches!(
        err,
        ArrowAdapterError::InvalidColumnType { column: "top", .. }
    ));
    assert!(err.to_string().contains("top"));

    let bad_id_schema = Schema::new(vec![
        Field::new("id", DataType::Float64, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let bad_id = RecordBatch::try_new(
        Arc::new(bad_id_schema),
        vec![
            Arc::new(Float64Array::from(vec![1.0])),
            Arc::new(Float64Array::from(vec![0.0])),
            Arc::new(Float64Array::from(vec![10.0])),
            Arc::new(Float64Array::from(vec![5.0])),
        ],
    )
    .unwrap();
    let err = horizons_to_csr(&bad_id, SplineFidelity::Unweighted).unwrap_err();
    assert!(matches!(
        err,
        ArrowAdapterError::InvalidColumnType { column: "id", .. }
    ));
    assert!(err.to_string().contains("id"));

    // 4. Null values in id and numeric columns name column and exact row
    let nullable_schema = Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("top", DataType::Float64, true),
        Field::new("bottom", DataType::Float64, true),
        Field::new("value", DataType::Float64, true),
    ]);
    let null_id = RecordBatch::try_new(
        Arc::new(nullable_schema.clone()),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), None])),
            Arc::new(Float64Array::from(vec![0.0, 10.0])),
            Arc::new(Float64Array::from(vec![10.0, 20.0])),
            Arc::new(Float64Array::from(vec![5.0, 4.0])),
        ],
    )
    .unwrap();
    let err = horizons_to_csr(&null_id, SplineFidelity::Unweighted).unwrap_err();
    assert_eq!(
        err,
        ArrowAdapterError::NullValue {
            column: "id",
            row: 1
        }
    );
    assert!(err.to_string().contains("id") && err.to_string().contains("1"));

    let null_value = RecordBatch::try_new(
        Arc::new(nullable_schema.clone()),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 2])),
            Arc::new(Float64Array::from(vec![0.0, 10.0, 0.0])),
            Arc::new(Float64Array::from(vec![10.0, 20.0, 10.0])),
            Arc::new(Float64Array::from(vec![Some(5.0), Some(4.0), None])),
        ],
    )
    .unwrap();
    let err = horizons_to_csr(&null_value, SplineFidelity::Unweighted).unwrap_err();
    assert_eq!(
        err,
        ArrowAdapterError::NullValue {
            column: "value",
            row: 2
        }
    );
    assert!(err.to_string().contains("value") && err.to_string().contains("2"));

    // 5. Unsorted id and unsorted top name column and exact row
    let unsorted_id = RecordBatch::try_new(
        Arc::new(nullable_schema.clone()),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 1])),
            Arc::new(Float64Array::from(vec![0.0, 0.0, 10.0])),
            Arc::new(Float64Array::from(vec![10.0, 10.0, 20.0])),
            Arc::new(Float64Array::from(vec![5.0, 4.0, 3.0])),
        ],
    )
    .unwrap();
    let err = horizons_to_csr(&unsorted_id, SplineFidelity::Unweighted).unwrap_err();
    assert_eq!(
        err,
        ArrowAdapterError::Unsorted {
            column: "id",
            row: 2
        }
    );
    assert!(err.to_string().contains("id") && err.to_string().contains("2"));

    let unsorted_top = RecordBatch::try_new(
        Arc::new(nullable_schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 1])),
            Arc::new(Float64Array::from(vec![10.0, 0.0])),
            Arc::new(Float64Array::from(vec![20.0, 10.0])),
            Arc::new(Float64Array::from(vec![5.0, 4.0])),
        ],
    )
    .unwrap();
    let err = horizons_to_csr(&unsorted_top, SplineFidelity::Unweighted).unwrap_err();
    assert_eq!(
        err,
        ArrowAdapterError::Unsorted {
            column: "top",
            row: 1
        }
    );
    assert!(err.to_string().contains("top") && err.to_string().contains("1"));

    // 6. Unsorted Utf8 id
    let utf8_schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let unsorted_utf8 = RecordBatch::try_new(
        Arc::new(utf8_schema.clone()),
        vec![
            Arc::new(StringArray::from(vec!["b", "a"])),
            Arc::new(Float64Array::from(vec![0.0, 0.0])),
            Arc::new(Float64Array::from(vec![10.0, 10.0])),
            Arc::new(Float64Array::from(vec![5.0, 4.0])),
        ],
    )
    .unwrap();
    let err = horizons_to_csr(&unsorted_utf8, SplineFidelity::Unweighted).unwrap_err();
    assert_eq!(
        err,
        ArrowAdapterError::Unsorted {
            column: "id",
            row: 1
        }
    );

    // 7. Core validation error propagation (NaN value and non-contiguous stock profile)
    let nan_batch = RecordBatch::try_new(
        Arc::new(utf8_schema),
        vec![
            Arc::new(StringArray::from(vec!["p0", "p1"])),
            Arc::new(Float64Array::from(vec![0.0, 0.0])),
            Arc::new(Float64Array::from(vec![10.0, 10.0])),
            Arc::new(Float64Array::from(vec![5.0, f64::NAN])),
        ],
    )
    .unwrap();
    let csr = horizons_to_csr(&nan_batch, SplineFidelity::Unweighted).unwrap();
    let err = fit_batch(&csr, &[0.1], SplineFidelity::Unweighted).unwrap_err();
    assert!(matches!(err, ArrowAdapterError::Core { .. }));
    assert!(err.to_string().contains("profile 1"), "{err}");
}
