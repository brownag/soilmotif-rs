use std::sync::Arc;

use arrow_array::{Float64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use serde_json::Value;
use soilmotif_arrow::{
    eval_to_record_batch, export_record_batch, fit_batch, fit_to_record_batch, horizon_density,
    horizons_to_csr, import_horizon_batch, stock_to_record_batch,
    weighted_interval_mean_to_record_batch, ArrowAdapterError, Weighting,
};
use soilmotif_core::csr::{self, CsrError, CsrRef, FitRef};
use soilmotif_core::QuadCoeffs;
use soilmotif_core::SplineFidelity::{self, MassWeighted, Unweighted};

/// Owned core fit, with output buffers sized as `soilmotif_core::csr` requires.
struct CoreFit {
    segments: Vec<QuadCoeffs>,
    bounds: Vec<f32>,
    seg_offsets: Vec<usize>,
}

impl CoreFit {
    fn n_profiles(&self) -> usize {
        self.seg_offsets.len() - 1
    }

    fn as_ref(&self) -> FitRef<'_> {
        FitRef {
            segments: &self.segments,
            bounds: &self.bounds,
            seg_offsets: &self.seg_offsets,
        }
    }
}

fn core_fit(input: &CsrRef<'_>, lambda: &[f64], fidelity: SplineFidelity) -> CoreFit {
    let n = input.n_profiles();
    let cap = csr::fit_capacity(input);
    let mut segments = vec![QuadCoeffs::default(); cap];
    let mut bounds = vec![0.0f32; cap + n];
    let mut seg_offsets = vec![0usize; n + 1];
    let total = csr::fit_csr(
        input,
        lambda,
        fidelity,
        &mut segments,
        &mut bounds,
        &mut seg_offsets,
    )
    .unwrap();
    segments.truncate(total);
    bounds.truncate(total + n);
    CoreFit {
        segments,
        bounds,
        seg_offsets,
    }
}

fn core_eval(fit: &CoreFit, depths: &[f64], vlow: f64, vhigh: f64) -> Vec<f64> {
    let mut out = vec![0.0; fit.n_profiles() * depths.len()];
    csr::eval_csr(&fit.as_ref(), depths, vlow, vhigh, &mut out).unwrap();
    out
}

fn core_stock(input: &CsrRef<'_>, lambda: &[f64], z_top: f64, z_bottom: f64) -> Vec<f64> {
    let mut out = vec![0.0; input.n_profiles()];
    csr::stock_csr(input, lambda, z_top, z_bottom, &mut out).unwrap();
    out
}

fn golden() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/mpspline_parity.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn f64_col<'a>(batch: &'a RecordBatch, name: &str) -> &'a [f64] {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
        .as_ref()
}

fn build_batch_from_cases(cases: &[Value]) -> (RecordBatch, Vec<f64>, Vec<usize>) {
    let mut ids = Vec::new();
    let mut top = Vec::new();
    let mut bottom = Vec::new();
    let mut value = Vec::new();
    let mut lambda = Vec::with_capacity(cases.len());
    let mut offsets = Vec::with_capacity(cases.len() + 1);
    offsets.push(0);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        for hz in case["inputs"]["horizons"].as_array().unwrap() {
            ids.push(name.to_string());
            top.push(hz["top_cm"].as_f64().unwrap());
            bottom.push(hz["bottom_cm"].as_f64().unwrap());
            value.push(hz["mean"].as_f64().unwrap());
        }
        lambda.push(case["inputs"]["lam"].as_f64().unwrap());
        offsets.push(value.len());
    }

    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(StringArray::from(ids)),
            Arc::new(Float64Array::from(top)),
            Arc::new(Float64Array::from(bottom)),
            Arc::new(Float64Array::from(value)),
        ],
    )
    .unwrap();

    (batch, lambda, offsets)
}

#[test]
fn arrow_parity_matches_core_and_golden_all_cases() {
    let g = golden();
    let cases = g["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);

    let (raw_batch, lambda, offsets) = build_batch_from_cases(cases);
    // Exercise C Data Interface import on the golden batch as well.
    let (ffi_arr, ffi_schema) = export_record_batch(&raw_batch).unwrap();
    // SAFETY: `ffi_arr` and `ffi_schema` were produced by `export_record_batch`.
    let batch = unsafe { import_horizon_batch(ffi_arr, &ffi_schema, Unweighted) }.unwrap();

    let csr = horizons_to_csr(&batch, Unweighted).unwrap();
    assert_eq!(csr.group_offsets, offsets);

    let arrow_fit = fit_batch(&csr, &lambda, Unweighted).unwrap();
    let fit_rb = fit_to_record_batch(&arrow_fit).unwrap();
    let depths: Vec<f64> = (0..213).map(|i| i as f64 + 0.5).collect();
    let eval_rb = eval_to_record_batch(&arrow_fit, &depths, 0.0, 1000.0).unwrap();

    let r_csr = CsrRef {
        top: f64_col(&batch, "top"),
        bottom: f64_col(&batch, "bottom"),
        value: f64_col(&batch, "value"),
        group_offsets: &offsets,
        bd: None,
        rf: None,
    };
    let r_fit = core_fit(&r_csr, &lambda, Unweighted);
    let r_eval = core_eval(&r_fit, &depths, 0.0, 1000.0);

    // 1. Exact bit-for-bit parity between Arrow fit/eval and soilmotif_core::csr.
    assert_eq!(fit_rb.num_rows(), r_fit.segments.len());
    let arrow_seg_top = f64_col(&fit_rb, "seg_top");
    let arrow_seg_bottom = f64_col(&fit_rb, "seg_bottom");
    let arrow_c0 = f64_col(&fit_rb, "c0");
    let arrow_c1 = f64_col(&fit_rb, "c1");
    let arrow_c2 = f64_col(&fit_rb, "c2");

    for i in 0..r_fit.n_profiles() {
        let (a, b) = (r_fit.seg_offsets[i], r_fit.seg_offsets[i + 1]);
        for k in 0..(b - a) {
            let row = a + k;
            let seg = r_fit.segments[row];
            assert_eq!(
                arrow_seg_top[row].to_bits(),
                f64::from(r_fit.bounds[a + i + k]).to_bits()
            );
            assert_eq!(
                arrow_seg_bottom[row].to_bits(),
                f64::from(r_fit.bounds[a + i + k + 1]).to_bits()
            );
            assert_eq!(arrow_c0[row].to_bits(), f64::from(seg.c0).to_bits());
            assert_eq!(arrow_c1[row].to_bits(), f64::from(seg.c1).to_bits());
            assert_eq!(arrow_c2[row].to_bits(), f64::from(seg.c2).to_bits());
        }
    }

    let arrow_eval = f64_col(&eval_rb, "value");
    assert_eq!(arrow_eval.len(), r_eval.len());
    for (idx, (&got, &expected)) in arrow_eval.iter().zip(r_eval.iter()).enumerate() {
        if expected.is_nan() {
            assert!(got.is_nan(), "eval index {idx}: expected NaN, got {got}");
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "eval index {idx}: {got} vs {expected}"
            );
        }
    }

    // 2. Parity against mpspline_parity.json (all jacobs2000 and toy cases).
    // Core casts inputs/coefficients through f32 (ADR 0002), so CSR parity uses 1e-6 + 1e-4 * |ref|
    // as established in the {soilmotif} R package, `src/rust/tests/mpspline.rs`.
    let mut stats = [(0.0f64, 0.0f64, f64::MIN); 2];
    for (p, case) in cases.iter().enumerate() {
        let name = case["name"].as_str().unwrap();
        let pred = case["expected"]["predictions_at_midpoints"]
            .as_array()
            .unwrap();
        let midpoints = case["expected"]["midpoint_depths_cm"].as_array().unwrap();
        assert_eq!(pred.len(), midpoints.len());
        let s = &mut stats[usize::from(name.starts_with("toy"))];
        for (j, (r, d_cm)) in pred.iter().zip(midpoints.iter()).enumerate() {
            assert_eq!(d_cm.as_f64().unwrap(), depths[j]);
            let r = r.as_f64().unwrap();
            let got = arrow_eval[p * depths.len() + j];
            let diff = (got - r).abs();
            assert!(diff.is_finite(), "{name}[{j}]: non-finite diff");
            s.0 = s.0.max(diff);
            s.1 = s.1.max(diff / r.abs().max(1e-12));
            s.2 = s.2.max(diff - (1e-6 + 1e-4 * r.abs()));
        }
    }
    println!(
        "arrow jacobs2000 1cm: max abs {:e} max rel {:e} worst margin {:e}",
        stats[0].0, stats[0].1, stats[0].2
    );
    println!(
        "arrow toy        1cm: max abs {:e} max rel {:e} worst margin {:e}",
        stats[1].0, stats[1].1, stats[1].2
    );
    assert!(
        stats[0].2 <= 0.0 && stats[1].2 <= 0.0,
        "exceeds 1e-6 + 1e-4*ref: jacobs={:?}, toy={:?}",
        stats[0],
        stats[1]
    );
}

#[test]
fn arrow_jacobs2000_single_case_and_mass_stock_parity() {
    let g = golden();
    let jacobs = &g["cases"][0];
    assert_eq!(
        jacobs["name"].as_str().unwrap(),
        "jacobs2000_92-1_clay_lam_0"
    );

    let (batch, lambda, offsets) = build_batch_from_cases(std::slice::from_ref(jacobs));
    let csr = horizons_to_csr(&batch, Unweighted).unwrap();
    let fit = fit_batch(&csr, &lambda, Unweighted).unwrap();
    let depths: Vec<f64> = jacobs["expected"]["midpoint_depths_cm"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let eval_rb = eval_to_record_batch(&fit, &depths, 0.0, 1000.0).unwrap();

    let r_csr = CsrRef {
        top: f64_col(&batch, "top"),
        bottom: f64_col(&batch, "bottom"),
        value: f64_col(&batch, "value"),
        group_offsets: &offsets,
        bd: None,
        rf: None,
    };
    let r_fit = core_fit(&r_csr, &lambda, Unweighted);
    let r_eval = core_eval(&r_fit, &depths, 0.0, 1000.0);
    for (&got, &exp) in f64_col(&eval_rb, "value").iter().zip(r_eval.iter()) {
        assert_eq!(got.to_bits(), exp.to_bits());
    }

    // MassWeighted stock exact bit-for-bit parity against soilmotif_core::csr::stock_csr.
    let stock_schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
        Field::new("bd", DataType::Float64, false),
        Field::new("rf", DataType::Float64, false),
    ]);
    let stock_batch = RecordBatch::try_new(
        Arc::new(stock_schema),
        vec![
            Arc::new(StringArray::from(vec!["p0", "p0", "p0"])),
            Arc::new(Float64Array::from(vec![0.0, 20.0, 50.0])),
            Arc::new(Float64Array::from(vec![20.0, 50.0, 100.0])),
            Arc::new(Float64Array::from(vec![30.0, 12.5, 4.0])),
            Arc::new(Float64Array::from(vec![1.0, 1.25, 1.5])),
            Arc::new(Float64Array::from(vec![0.0, 0.5, 0.25])),
        ],
    )
    .unwrap();
    let stock_csr_batch = horizons_to_csr(&stock_batch, MassWeighted).unwrap();
    let r_stock_csr = CsrRef {
        top: f64_col(&stock_batch, "top"),
        bottom: f64_col(&stock_batch, "bottom"),
        value: f64_col(&stock_batch, "value"),
        group_offsets: &[0, 3],
        bd: Some(f64_col(&stock_batch, "bd")),
        rf: Some(f64_col(&stock_batch, "rf")),
    };
    for lam in [0.0, 0.1, 1.0] {
        let arrow_stock = stock_to_record_batch(&stock_csr_batch, &[lam], 0.0, 100.0).unwrap();
        let r_stock = core_stock(&r_stock_csr, &[lam], 0.0, 100.0);
        assert_eq!(
            f64_col(&arrow_stock, "stock")[0].to_bits(),
            r_stock[0].to_bits()
        );
    }
}

fn mixed_batch(n: usize, gap: bool) -> RecordBatch {
    let mut ids = Vec::new();
    let mut columns = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for i in 0..n {
        for j in 0..1 + i % 5 {
            ids.push(format!("p{i:03}"));
            let top = (j * 12) as f64 + if gap && i == 1 && j == 1 { 2.0 } else { 0.0 };
            let row = [
                top,
                ((j + 1) * 12) as f64,
                33.7 / (1 + i + j) as f64,
                1.1 + j as f64 * 0.1,
                0.07 * j as f64,
            ];
            for (col, value) in columns.iter_mut().zip(row) {
                col.push(value);
            }
        }
    }
    let fields = ["top", "bottom", "value", "bd", "rf"];
    let schema = Schema::new(
        std::iter::once(Field::new("id", DataType::Utf8, false))
            .chain(fields.map(|name| Field::new(name, DataType::Float64, false)))
            .collect::<Vec<_>>(),
    );
    let mut arrays = vec![Arc::new(StringArray::from(ids)) as arrow_array::ArrayRef];
    arrays.extend(columns.map(|col| Arc::new(Float64Array::from(col)) as arrow_array::ArrayRef));
    RecordBatch::try_new(Arc::new(schema), arrays).unwrap()
}

fn assert_exact(got: &[f64], expected: &[f64]) {
    assert_eq!(got.len(), expected.len());
    for (i, (&got, &expected)) in got.iter().zip(expected).enumerate() {
        if expected.is_nan() {
            assert!(got.is_nan(), "row {i}: expected NaN, got {got}");
        } else {
            assert_eq!(
                got.to_bits(),
                expected.to_bits(),
                "row {i}: {got} vs {expected}"
            );
        }
    }
}

fn assert_core_error(actual: ArrowAdapterError, expected: CsrError) {
    match actual {
        ArrowAdapterError::Core { source, .. } => assert_eq!(source, expected),
        other => panic!("expected core error, got {other:?}"),
    }
}

#[test]
fn mixed_group_eval_and_stock_match_scalar_exactly() {
    // 12.0000001 is 12 as f32, so it is the bottom of a profile that ends at 12.
    let depths = [
        f64::NAN,
        -0.1,
        0.0,
        11.0,
        12.0,
        12.0000001,
        13.1,
        14.0,
        24.0,
        91.0,
    ];
    for n in [1, 2, 7, 32, 33, 65] {
        for gap in [false, true] {
            let batch = mixed_batch(n, gap);
            let input = horizons_to_csr(&batch, MassWeighted).unwrap();
            let input_ref = input.as_csr_ref();
            let lambda = vec![0.12; n];
            let fit = fit_batch(&input, &lambda, MassWeighted).unwrap();
            let mut expected = vec![0.0; n * depths.len()];
            csr::eval_csr(&fit.as_fit_ref(), &depths, 0.7, 11.2, &mut expected).unwrap();
            let actual = eval_to_record_batch(&fit, &depths, 0.7, 11.2).unwrap();
            assert_exact(f64_col(&actual, "value"), &expected);

            let mut expected = vec![0.0; n];
            for (a, b) in [(-10.0, 90.0), (2.3, 19.5), (19.5, 2.3), (f64::NAN, 2.0)] {
                let actual = stock_to_record_batch(&input, &lambda, a, b);
                match csr::stock_csr(&input_ref, &lambda, a, b, &mut expected) {
                    Ok(()) => assert_exact(f64_col(&actual.unwrap(), "stock"), &expected),
                    Err(expected) => assert_core_error(actual.unwrap_err(), expected),
                }
            }
        }
    }
}

#[test]
fn weighted_interval_means_are_profile_major() {
    let f64s = |v: [f64; 4]| Arc::new(Float64Array::from(v.to_vec())) as arrow_array::ArrayRef;
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(StringArray::from(vec!["a", "a", "b", "b"])) as arrow_array::ArrayRef,
        ),
        ("top", f64s([0.0, 10.0, 0.0, 10.0])),
        ("bottom", f64s([10.0, 30.0, 10.0, 30.0])),
        ("value", f64s([60.0, 2.0, 30.0, 6.0])),
        ("bd", f64s([0.2, 1.5, 1.0, 1.0])),
        ("rf", f64s([0.0, 0.0, 0.0, 0.5])),
    ])
    .unwrap();
    let csr = horizons_to_csr(&batch, Unweighted).unwrap();
    let fit = fit_batch(&csr, &[0.0], Unweighted).unwrap();
    let density = horizon_density(&batch, Weighting::FineEarth)
        .unwrap()
        .unwrap();
    let intervals = [(0.0, 30.0), (10.0, 30.0)];
    let out = weighted_interval_mean_to_record_batch(&fit, &csr, &density, &intervals).unwrap();
    // Mass per layer: 2 and 30, then 10 and 10.
    for (got, want) in f64_col(&out, "value").iter().zip([5.625, 2.0, 18.0, 6.0]) {
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }
    assert_eq!(f64_col(&out, "z_top"), [0.0, 10.0, 0.0, 10.0]);
}

#[test]
fn eval_preserves_geometry_error_precedence_over_invalid_clamp() {
    let batch = mixed_batch(2, false);
    let input = horizons_to_csr(&batch, Unweighted).unwrap();
    let mut fit = fit_batch(&input, &[0.12], Unweighted).unwrap();
    let second_bounds = fit.seg_offsets[1] + 1;
    fit.bounds[second_bounds + 1] = -1.0;
    let depths = [17.0];
    let expected = csr::eval_csr(&fit.as_fit_ref(), &depths, 5.0, 0.0, &mut [0.0; 2]).unwrap_err();
    let actual = eval_to_record_batch(&fit, &depths, 5.0, 0.0).unwrap_err();
    assert_core_error(actual, expected);
}
