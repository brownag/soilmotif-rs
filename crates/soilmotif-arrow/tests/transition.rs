use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use soilmotif_arrow::transition::{fit_transitions, Replacement, TransitionOptions, Weighting};
use soilmotif_arrow::{horizon_density, ArrowAdapterError};
use soilmotif_core::transition::{Domain, Scale};

fn f64s(v: Vec<Option<f64>>) -> ArrayRef {
    Arc::new(Float64Array::from(v))
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> &'a [f64] {
    let col = batch.column_by_name(name).unwrap();
    col.as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
        .values()
}

/// Profile 1: a missing row in the middle. Profile 2: contiguous, with a zero.
/// Profile 3: no usable row.
fn table() -> RecordBatch {
    RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int64Array::from(vec![1, 1, 1, 2, 2, 3])) as ArrayRef,
        ),
        ("top", f64s([0., 10., 30., 0., 20., 0.].map(Some).to_vec())),
        (
            "bottom",
            f64s([10., 30., 50., 20., 60., 10.].map(Some).to_vec()),
        ),
        (
            "sand",
            f64s(vec![
                Some(60.),
                None,
                Some(20.),
                Some(90.),
                Some(50.),
                Some(0.),
            ]),
        ),
        (
            "silt",
            f64s(vec![
                Some(30.),
                Some(40.),
                Some(50.),
                Some(10.),
                Some(30.),
                Some(0.),
            ]),
        ),
        (
            "clay",
            f64s(vec![
                Some(11.),
                Some(20.),
                Some(30.),
                Some(0.),
                Some(20.5),
                Some(0.),
            ]),
        ),
        (
            "bd",
            f64s([1.0, 1.2, 1.4, 1.0, 1.5, 0.2].map(Some).to_vec()),
        ),
        (
            "rf",
            f64s([0.0, 0.0, 0.5, 0.0, 0.2, 0.0].map(Some).to_vec()),
        ),
        (
            "om",
            f64s(vec![
                Some(5.),
                Some(1.),
                Some(1.),
                Some(10.),
                Some(0.),
                None,
            ]),
        ),
        (
            "width_below",
            f64s(vec![None, None, None, Some(4.), None, None]),
        ),
    ])
    .unwrap()
}

fn options(scale: Scale, replacement: Replacement) -> TransitionOptions {
    TransitionOptions {
        parts: ["sand", "silt", "clay"].map(String::from).to_vec(),
        domain: Domain::Composition { total: 100.0 },
        tolerance: 2.0,
        scale,
        relative_width: 0.5,
        replacement,
    }
}

#[test]
fn reports_unusable_rows_and_keeps_them_out() {
    let batch = table();
    let fit = fit_transitions(
        &batch,
        &options(Scale::LogRatio, Replacement::HalfReportingStep),
    )
    .unwrap();
    let out = fit.to_record_batch().unwrap();
    let status = out.column_by_name("status").unwrap();
    let status = status.as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!(
        status.iter().flatten().collect::<Vec<_>>(),
        [
            "usable",
            "missing",
            "usable",
            "usable",
            "usable",
            "sum_out_of_range"
        ]
    );
    assert!(column(&out, "plateau_clay")[1].is_nan());
    // Rows 0 and 2 do not touch, so no transition is drawn between them.
    assert!(column(&out, "width_below")[0].is_nan());
    assert!((column(&out, "width_below")[3] - 4.0).abs() < 1e-12);
    assert_eq!(column(&out, "width_below_requested")[3], 4.0);
    assert_eq!(
        out.schema().metadata()["soilmotif.replacement"],
        "sand=0.5,silt=0.5,clay=0.05"
    );

    let at = fit.evaluate(&[5.0, 20.0, 40.0]).unwrap();
    let clay = column(&at, "clay");
    assert!((clay[0] - 1100.0 / 101.0).abs() < 1e-6);
    assert!(clay[1].is_nan() && clay[6..].iter().all(|v| v.is_nan()));
}

#[test]
fn weights_interval_means_by_the_chosen_mass() {
    let batch = table();
    let fit = fit_transitions(&batch, &options(Scale::Original, Replacement::None)).unwrap();
    let profile_two = |weighting| {
        let out = fit.interval_mean(&[(0.0, 60.0)], weighting).unwrap();
        column(&out, "silt")[1]
    };
    let silt = 3000.0 / 100.5;
    // Thickness times density of the two horizons.
    for (weighting, a, b) in [
        (Weighting::Depth, 20.0, 40.0),
        (Weighting::FineEarth, 20.0, 48.0),
        (Weighting::Mineral, 18.0, 48.0),
    ] {
        let expected = (10.0 * a + silt * b) / (a + b);
        assert!(
            (profile_two(weighting) - expected).abs() < 1e-9,
            "{weighting:?}"
        );
    }
}

#[test]
fn widths_without_a_column_are_marked_as_assumed() {
    let batch = table();
    let source = |batch: &RecordBatch| {
        let fit = fit_transitions(batch, &options(Scale::Original, Replacement::None)).unwrap();
        let schema = fit.to_record_batch().unwrap().schema();
        schema.metadata().get("soilmotif.width_source").cloned()
    };
    assert_eq!(source(&batch), None);
    let keep: Vec<usize> = (0..batch.num_columns())
        .filter(|&i| batch.schema().field(i).name() != "width_below")
        .collect();
    let without = batch.project(&keep).unwrap();
    assert_eq!(source(&without).as_deref(), Some("assumed"));
    // No value, or only one where no transition is drawn (see row 0 below).
    for first in [None, Some(5.0)] {
        let mut columns = batch.columns().to_vec();
        let i = batch.schema().index_of("width_below").unwrap();
        let mut widths = vec![None; batch.num_rows()];
        widths[0] = first;
        columns[i] = f64s(widths);
        let unused = RecordBatch::try_new(batch.schema(), columns).unwrap();
        assert_eq!(source(&unused).as_deref(), Some("assumed"));
    }
}

#[test]
fn a_zero_stops_a_log_ratio_fit_with_the_row_and_a_suggestion() {
    let e = fit_transitions(&table(), &options(Scale::LogRatio, Replacement::None)).unwrap_err();
    let text = e.to_string();
    assert!(text.starts_with("row 3: 'clay' is 0"), "{text}");
    assert!(text.contains("0.05"), "{text}");
}

#[test]
fn the_zero_is_named_not_the_part_that_holds_the_total() {
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(StringArray::from(vec!["a"])) as Arc<dyn Array>,
        ),
        ("top", Arc::new(Float64Array::from(vec![0.0]))),
        ("bottom", Arc::new(Float64Array::from(vec![10.0]))),
        ("sand", Arc::new(Float64Array::from(vec![98.7]))),
        ("silt", Arc::new(Float64Array::from(vec![0.0]))),
        ("clay", Arc::new(Float64Array::from(vec![0.0]))),
    ])
    .unwrap();
    let e = fit_transitions(&batch, &options(Scale::LogRatio, Replacement::None)).unwrap_err();
    assert!(e.to_string().starts_with("row 0: 'silt' is 0"), "{e}");
}

#[test]
fn a_part_cannot_share_a_name_with_an_output_column() {
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(StringArray::from(vec!["a"])) as Arc<dyn Array>,
        ),
        ("top", Arc::new(Float64Array::from(vec![0.0]))),
        ("bottom", Arc::new(Float64Array::from(vec![10.0]))),
        ("depth", Arc::new(Float64Array::from(vec![5.0]))),
    ])
    .unwrap();
    let options = TransitionOptions {
        parts: vec!["depth".into()],
        domain: Domain::Bounded {
            low: 0.0,
            high: 100.0,
        },
        ..options(Scale::Original, Replacement::None)
    };
    let fit = fit_transitions(&batch, &options).unwrap();
    assert!(fit
        .evaluate(&[5.0])
        .unwrap_err()
        .to_string()
        .contains("'depth'"));
    // Only `evaluate` has a `depth` column.
    assert!(fit.interval_mean(&[(0.0, 5.0)], Weighting::Depth).is_ok());
}

#[test]
fn names_the_profile_of_a_mass_out_of_range() {
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(StringArray::from(vec!["a", "a", "b", "c"])) as _,
        ),
        ("bd", Arc::new(Float64Array::from(vec![1.0; 4])) as _),
        (
            "rf",
            Arc::new(Float64Array::from(vec![0.0, 0.5, 0.1, -0.1])) as _,
        ),
    ])
    .unwrap();
    let Err(ArrowAdapterError::Core { source, message }) =
        horizon_density(&batch, Weighting::FineEarth)
    else {
        panic!("expected a core error");
    };
    assert_eq!(source.profile, 2);
    assert_eq!(message, "column 'rf' is out of range at row 3");
    let no_rf = batch.project(&[0, 1]).unwrap();
    assert!(matches!(
        horizon_density(&no_rf, Weighting::FineEarth),
        Err(ArrowAdapterError::MissingColumn { column: "rf" })
    ));
}
