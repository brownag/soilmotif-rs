mod support;

use proptest::prelude::*;
use serde_json::{json, Value};
use soilmotif_core::depth_function::{
    evaluate, interval_integral, interval_mean, DepthFunctionError, DepthFunctionKind,
};
use std::fs;
use std::path::PathBuf;

const KINDS: [DepthFunctionKind; 4] = [
    DepthFunctionKind::Constant,
    DepthFunctionKind::Linear,
    DepthFunctionKind::Exponential,
    DepthFunctionKind::Gaussian,
];
const SENTINEL: f64 = -12345.678;

#[derive(Clone, Copy, Debug)]
enum Func {
    Evaluate,
    Mean,
    Integral,
}
const FUNCS: [Func; 3] = [Func::Evaluate, Func::Mean, Func::Integral];

/// One call to any of the three functions. `Evaluate` uses `first` as depths and ignores `second`.
fn call(
    func: Func,
    kind: DepthFunctionKind,
    first: &[f64],
    second: &[f64],
    params: &[f64],
    out: &mut [f64],
) -> Result<(), DepthFunctionError> {
    match func {
        Func::Evaluate => evaluate(kind, first, params, out),
        Func::Mean => interval_mean(kind, first, second, params, out),
        Func::Integral => interval_integral(kind, first, second, params, out),
    }
}

/// Run a valid call and return its results.
fn run(
    func: Func,
    kind: DepthFunctionKind,
    first: &[f64],
    second: &[f64],
    params: &[f64],
) -> Vec<f64> {
    let mut out = vec![0.0; first.len()];
    call(func, kind, first, second, params, &mut out).unwrap();
    out
}

fn assert_same_bits(actual: &[f64], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: lengths differ");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{context}: index {i}: {a} vs {e}");
    }
}

fn assert_all_sentinel(out: &[f64], context: &str) {
    let sentinel = vec![SENTINEL; out.len()];
    assert_same_bits(out, &sentinel, context);
}

/// Typical parameters per family, used by the independence and NaN tests.
fn sample_params(kind: DepthFunctionKind) -> Vec<f64> {
    match kind {
        DepthFunctionKind::Constant => vec![30.0],
        DepthFunctionKind::Linear => vec![70.0, -0.5],
        DepthFunctionKind::Exponential => vec![5.0, 40.0, 30.0],
        DepthFunctionKind::Gaussian => vec![10.0, 40.0, 60.0, 10.0],
    }
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn json_kind(name: &str) -> DepthFunctionKind {
    match name {
        "constant" => DepthFunctionKind::Constant,
        "linear" => DepthFunctionKind::Linear,
        "exponential" => DepthFunctionKind::Exponential,
        "gaussian" => DepthFunctionKind::Gaussian,
        other => panic!("unknown depth-function kind `{other}`"),
    }
}

fn csv_kind_params(motif: &str, parameters: &str) -> Option<(DepthFunctionKind, Vec<f64>)> {
    let value = |key: &str| -> f64 {
        parameters
            .split(';')
            .find_map(|pair| {
                let (k, v) = pair.split_once('=')?;
                (k == key).then(|| v.parse::<f64>().unwrap())
            })
            .unwrap_or_else(|| panic!("missing `{key}` in `{parameters}`"))
    };
    Some(match motif {
        "M0" => (DepthFunctionKind::Constant, vec![value("B")]),
        "M1" => (DepthFunctionKind::Linear, vec![value("B"), value("s")]),
        "M2" => (DepthFunctionKind::Linear, vec![value("B"), -value("s")]),
        "M3" => (
            DepthFunctionKind::Exponential,
            vec![value("B"), value("A"), value("L")],
        ),
        "M5" => (
            DepthFunctionKind::Gaussian,
            vec![value("B"), value("A"), value("c"), value("w")],
        ),
        "M6" => (
            DepthFunctionKind::Gaussian,
            vec![value("B"), -value("A"), value("c"), value("w")],
        ),
        _ => return None,
    })
}

#[test]
fn csv_in_scope_rows_match_study_reference() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("tests/golden/motif_reference.csv");
    let text = fs::read_to_string(&path).unwrap();
    let mut lines = text.lines();
    assert_eq!(
        lines.next(),
        Some("motif,case,row,parameters,depth,point,a,b,integral,average")
    );
    let mut rows = 0;
    // Largest scaled error per column: point, integral, average.
    let mut worst = [0.0_f64; 3];
    for line in lines {
        let fields: Vec<&str> = line.split(',').collect();
        assert_eq!(fields.len(), 10, "{line}");
        let Some((kind, params)) = csv_kind_params(fields[0], fields[3]) else {
            continue;
        };
        match fields[0] {
            "M2" => assert_eq!(params[1], -0.5, "{line}"),
            "M6" => assert_eq!(params[1], -40.0, "{line}"),
            _ => {}
        }
        rows += 1;
        let num = |i: usize| fields[i].parse::<f64>().unwrap();
        let depth = num(4);
        let (a, b) = (num(6), num(7));
        let actual = [
            run(Func::Evaluate, kind, &[depth], &[], &params)[0],
            run(Func::Integral, kind, &[a], &[b], &params)[0],
            run(Func::Mean, kind, &[a], &[b], &params)[0],
        ];
        let expected = [num(5), num(8), num(9)];
        for (column, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let scaled = (actual - expected).abs() / expected.abs().max(1.0);
            assert!(
                scaled <= 1e-10,
                "{line}: column {column}: {actual} vs {expected}"
            );
            worst[column] = worst[column].max(scaled);
        }
    }
    assert_eq!(rows, 30);
    eprintln!(
        "largest scaled error over {rows} rows: point {:e}, integral {:e}, average {:e}",
        worst[0], worst[1], worst[2]
    );
}

#[test]
fn replays_depth_function_golden_cases() {
    let document = support::load_golden("depth_functions");
    assert_eq!(document["module"], "depth_functions");
    let cases = document["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 39);
    support::assert_golden_cases(&document, |name, expected, rtol, atol| {
        let case = cases.iter().find(|case| case["name"] == name).unwrap();
        let inputs = &case["inputs"];
        let kind = json_kind(inputs["kind"].as_str().unwrap());
        let params = floats(&inputs["params"]);
        let actual = match case["function"].as_str().unwrap() {
            "evaluate" => json!(run(
                Func::Evaluate,
                kind,
                &floats(&inputs["depths"]),
                &[],
                &params
            )),
            "interval_mean" => json!(run(
                Func::Mean,
                kind,
                &floats(&inputs["tops"]),
                &floats(&inputs["bottoms"]),
                &params
            )),
            "interval_integral" => json!(run(
                Func::Integral,
                kind,
                &floats(&inputs["tops"]),
                &floats(&inputs["bottoms"]),
                &params
            )),
            function => panic!("unknown depth-function golden `{function}`"),
        };
        support::assert_numeric_close(name, "", &actual, expected, rtol, atol);
    });
}

#[test]
fn point_values_are_independent_of_other_depths() {
    let depths = [-5.0, 0.0, 17.5, 40.000001, 60.0, 120.0, 250.0];
    let extra = [1000.0, f64::NAN, -3.0];
    for kind in KINDS {
        let params = sample_params(kind);
        let full = run(Func::Evaluate, kind, &depths, &[], &params);
        for (i, &z) in depths.iter().enumerate() {
            let alone = run(Func::Evaluate, kind, &[z], &[], &params);
            assert_same_bits(&alone, &full[i..=i], "alone");

            let mixed = [extra[0], z, extra[1], extra[2]];
            let mixed_out = run(Func::Evaluate, kind, &mixed, &[], &params);
            assert_same_bits(&mixed_out[1..2], &full[i..=i], "among extras");
        }
        let reversed: Vec<f64> = depths.iter().rev().copied().collect();
        let reversed_out = run(Func::Evaluate, kind, &reversed, &[], &params);
        let mut forward = full.clone();
        forward.reverse();
        assert_same_bits(&reversed_out, &forward, "reversed");
    }
}

#[test]
fn interval_rows_are_independent_of_other_rows() {
    let tops = [0.0, 40.0, 30.0, 90.0];
    let bottoms = [120.0, 40.000001, 60.0, 90.5];
    for kind in KINDS {
        let params = sample_params(kind);
        for func in [Func::Mean, Func::Integral] {
            let full = run(func, kind, &tops, &bottoms, &params);
            for i in 0..tops.len() {
                let alone = run(func, kind, &tops[i..=i], &bottoms[i..=i], &params);
                assert_same_bits(&alone, &full[i..=i], "alone");
                let mixed_tops = [tops[i], 5.0];
                let mixed_bottoms = [bottoms[i], 6.0];
                let mixed = run(func, kind, &mixed_tops, &mixed_bottoms, &params);
                assert_same_bits(&mixed[..1], &full[i..=i], "among other rows");
            }
        }
    }
}

fn bound(kind: DepthFunctionKind, a: f64, b: f64, p: &[f64]) -> f64 {
    match kind {
        DepthFunctionKind::Constant => p[0].abs(),
        DepthFunctionKind::Linear => p[0].abs() + p[1].abs() * a.abs().max(b.abs()),
        DepthFunctionKind::Exponential | DepthFunctionKind::Gaussian => p[0].abs() + p[1].abs(),
    }
}

fn check_integral_split(kind: DepthFunctionKind, p: &[f64], a: f64, b: f64, m: f64) {
    let h = b - a;
    let scale = bound(kind, a, b, p);
    let whole = run(Func::Integral, kind, &[a], &[b], p)[0];
    let left = run(Func::Integral, kind, &[a], &[m], p)[0];
    let right = run(Func::Integral, kind, &[m], &[b], p)[0];
    assert!(
        (whole - (left + right)).abs() <= 1e-12 * h * scale,
        "{kind:?} {p:?} [{a}, {b}] split {m}: {whole} vs {left} + {right}"
    );
}

fn check_mean_split(kind: DepthFunctionKind, p: &[f64], a: f64, b: f64, m: f64) {
    let h = b - a;
    let scale = bound(kind, a, b, p);
    let whole = run(Func::Mean, kind, &[a], &[b], p)[0];
    let left = run(Func::Mean, kind, &[a], &[m], p)[0];
    let right = run(Func::Mean, kind, &[m], &[b], p)[0];
    let recombined = (left * (m - a) + right * (b - m)) / h;
    assert!(
        (whole - recombined).abs() <= 1e-12 * scale,
        "{kind:?} {p:?} [{a}, {b}] split {m}: {whole} vs {recombined}"
    );
}

fn family_params(kind: DepthFunctionKind, v: [f64; 4], s: f64) -> Vec<f64> {
    match kind {
        DepthFunctionKind::Constant => vec![v[0]],
        DepthFunctionKind::Linear => vec![v[0], v[1]],
        DepthFunctionKind::Exponential => vec![v[0], v[1], s],
        DepthFunctionKind::Gaussian => vec![v[0], v[1], v[2], s],
    }
}

proptest! {
    #[test]
    fn integral_is_additive_across_a_split(
        idx in 0usize..4,
        v in prop::array::uniform4(-50.0_f64..50.0),
        s in 0.1_f64..100.0,
        a in 0.0_f64..150.0,
        log_h in -5.0_f64..2.2,
        f in 0.05_f64..0.95,
    ) {
        let kind = KINDS[idx];
        let params = family_params(kind, v, s);
        let b = a + 10f64.powf(log_h);
        check_integral_split(kind, &params, a, b, a + f * (b - a));
    }

    #[test]
    fn mean_recombines_from_split_pieces(
        idx in 0usize..4,
        v in prop::array::uniform4(-50.0_f64..50.0),
        s in 0.1_f64..100.0,
        a in 0.0_f64..150.0,
        log_h in -5.0_f64..2.2,
        f in 0.05_f64..0.95,
    ) {
        let kind = KINDS[idx];
        let params = family_params(kind, v, s);
        let b = a + 10f64.powf(log_h);
        check_mean_split(kind, &params, a, b, a + f * (b - a));
    }
}

#[test]
fn split_across_the_series_switch_is_additive() {
    // Gaussian width 10: the whole interval has t = 0.011 (erf branch); the left
    // piece has t = 0.001 (series branch) and the right piece t = 0.01 (erf branch).
    let params = [10.0, 40.0, 60.0, 10.0];
    let (a, b, m) = (59.99, 60.1, 60.0);
    check_integral_split(DepthFunctionKind::Gaussian, &params, a, b, m);
    check_mean_split(DepthFunctionKind::Gaussian, &params, a, b, m);
}

#[test]
fn thin_intervals_approach_the_midpoint_value() {
    let depths = [0.0, 17.3, 60.0, 120.0];
    for kind in KINDS {
        let params = sample_params(kind);
        for &d in &depths {
            let (a, b) = (d, d + 1e-8);
            let mean = run(Func::Mean, kind, &[a], &[b], &params)[0];
            let point = run(Func::Evaluate, kind, &[0.5 * (a + b)], &[], &params)[0];
            let tolerance = 1e-9 * bound(kind, a, b, &params);
            assert!(
                (mean - point).abs() <= tolerance,
                "{kind:?} at {d}: {mean} vs {point}"
            );
        }
    }
}

#[test]
fn zero_slope_and_zero_amplitude_match_constant() {
    let constant = [30.0];
    let families = [
        (DepthFunctionKind::Linear, vec![30.0, 0.0]),
        (DepthFunctionKind::Exponential, vec![30.0, 0.0, 5.0]),
        (DepthFunctionKind::Gaussian, vec![30.0, 0.0, 60.0, 10.0]),
    ];
    let depths = [0.0, 40.0, 60.0, 120.0];
    let tops = [0.0, 40.0, 30.0];
    let bottoms = [120.0, 40.000001, 90.0];
    for (kind, params) in &families {
        for func in FUNCS {
            let (first, second): (&[f64], &[f64]) = match func {
                Func::Evaluate => (&depths, &[]),
                _ => (&tops, &bottoms),
            };
            let expected = run(func, DepthFunctionKind::Constant, first, second, &constant);
            let actual = run(func, *kind, first, second, params);
            assert_same_bits(&actual, &expected, &format!("{kind:?} {func:?}"));
        }
    }
}

#[test]
fn very_large_scales_give_baseline_plus_amplitude() {
    let exponential = [5.0, 40.0, 1e300];
    let gaussian = [10.0, 40.0, 60.0, 1e300];
    let point = run(
        Func::Evaluate,
        DepthFunctionKind::Exponential,
        &[0.0],
        &[],
        &exponential,
    )[0];
    assert!((point - 45.0).abs() <= 1e-12 * 45.0, "{point}");
    let mean = run(
        Func::Mean,
        DepthFunctionKind::Exponential,
        &[0.0],
        &[120.0],
        &exponential,
    )[0];
    assert!((mean - 45.0).abs() <= 1e-12 * 45.0, "{mean}");
    let g_point = run(
        Func::Evaluate,
        DepthFunctionKind::Gaussian,
        &[60.0],
        &[],
        &gaussian,
    )[0];
    assert!((g_point - 50.0).abs() <= 1e-12 * 50.0, "{g_point}");
    let g_mean = run(
        Func::Mean,
        DepthFunctionKind::Gaussian,
        &[0.0],
        &[120.0],
        &gaussian,
    )[0];
    assert!((g_mean - 50.0).abs() <= 1e-12 * 50.0, "{g_mean}");
}

#[test]
fn tiny_scales_give_baseline() {
    let exponential = [5.0, 40.0, 1e-300];
    let gaussian = [10.0, 40.0, 60.0, 1e-300];
    let e_mean = run(
        Func::Mean,
        DepthFunctionKind::Exponential,
        &[0.0],
        &[120.0],
        &exponential,
    )[0];
    assert_eq!(e_mean, 5.0);
    let e_integral = run(
        Func::Integral,
        DepthFunctionKind::Exponential,
        &[0.0],
        &[120.0],
        &exponential,
    )[0];
    assert_eq!(e_integral, 600.0);
    let g_mean = run(
        Func::Mean,
        DepthFunctionKind::Gaussian,
        &[0.0],
        &[120.0],
        &gaussian,
    )[0];
    assert_eq!(g_mean, 10.0);
    let g_integral = run(
        Func::Integral,
        DepthFunctionKind::Gaussian,
        &[0.0],
        &[120.0],
        &gaussian,
    )[0];
    assert_eq!(g_integral, 1200.0);
}

#[test]
fn underflowing_thickness_gives_the_surface_value() {
    // h / length underflows to 0, so the exponential mean takes the r = 1 branch.
    let mean = run(
        Func::Mean,
        DepthFunctionKind::Exponential,
        &[0.0],
        &[5e-324],
        &[5.0, 40.0, 30.0],
    )[0];
    assert_eq!(mean, 45.0);
}

#[test]
fn midpoint_of_extreme_limits_does_not_overflow() {
    // a + b overflows to inf; the midpoint form 0.5 * a + 0.5 * b stays finite.
    let mean = run(
        Func::Mean,
        DepthFunctionKind::Linear,
        &[1e308],
        &[1.5e308],
        &[0.0, 1e-300],
    )[0];
    assert!((mean - 1.25e8).abs() <= 1e-12 * 1.25e8, "{mean}");
}

#[test]
fn far_center_gives_exact_baseline() {
    let params = [10.0, 40.0, 1e200, 10.0];
    let mean = run(
        Func::Mean,
        DepthFunctionKind::Gaussian,
        &[40.0],
        &[40.00001],
        &params,
    )[0];
    assert_eq!(mean, 10.0);
    let point = run(
        Func::Evaluate,
        DepthFunctionKind::Gaussian,
        &[40.0],
        &[],
        &params,
    )[0];
    assert_eq!(point, 10.0);
}

#[test]
fn wrong_dimensions_are_rejected() {
    for kind in KINDS {
        let params = sample_params(kind);
        let too_few = &params[..params.len() - 1];
        let mut too_many = params.clone();
        too_many.push(1.0);
        for func in FUNCS {
            for bad in [too_few, too_many.as_slice()] {
                let mut out = [SENTINEL; 2];
                let result = call(func, kind, &[0.0, 40.0], &[120.0, 60.0], bad, &mut out);
                assert_eq!(
                    result,
                    Err(DepthFunctionError::InvalidDimensions),
                    "{kind:?} {func:?}"
                );
                assert_all_sentinel(&out, "out after dimension error");
            }
        }
        // `tops` and `bottoms` differ in length.
        for func in [Func::Mean, Func::Integral] {
            let mut out = [SENTINEL; 2];
            let result = call(func, kind, &[0.0, 40.0], &[120.0], &params, &mut out);
            assert_eq!(result, Err(DepthFunctionError::InvalidDimensions));
            assert_all_sentinel(&out, "out after length mismatch");
        }
    }
}

#[test]
fn non_finite_parameters_are_rejected() {
    for kind in KINDS {
        let params = sample_params(kind);
        for index in 0..params.len() {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut changed = params.clone();
                changed[index] = bad;
                for func in FUNCS {
                    let mut out = [SENTINEL; 2];
                    let result = call(func, kind, &[0.0, 40.0], &[120.0, 60.0], &changed, &mut out);
                    assert_eq!(
                        result,
                        Err(DepthFunctionError::NonFiniteInput),
                        "{kind:?} {func:?} {index}"
                    );
                    assert_all_sentinel(&out, "out after non-finite error");
                }
            }
        }
    }
}

#[test]
fn non_positive_scale_is_rejected() {
    let cases: [(DepthFunctionKind, Vec<f64>); 4] = [
        (DepthFunctionKind::Exponential, vec![5.0, 40.0, 0.0]),
        (DepthFunctionKind::Exponential, vec![5.0, 40.0, -1.0]),
        (DepthFunctionKind::Gaussian, vec![10.0, 40.0, 60.0, 0.0]),
        (DepthFunctionKind::Gaussian, vec![10.0, 40.0, 60.0, -1.0]),
    ];
    for (kind, params) in &cases {
        for func in FUNCS {
            let mut out = [SENTINEL; 2];
            let result = call(func, *kind, &[0.0, 40.0], &[120.0, 60.0], params, &mut out);
            assert_eq!(
                result,
                Err(DepthFunctionError::InvalidScale),
                "{kind:?} {params:?}"
            );
            assert_all_sentinel(&out, "out after scale error");
        }
    }
}

#[test]
fn short_output_is_rejected() {
    for kind in KINDS {
        let params = sample_params(kind);
        for func in FUNCS {
            let mut out = [SENTINEL; 1];
            let result = call(func, kind, &[0.0, 40.0], &[120.0, 60.0], &params, &mut out);
            assert_eq!(
                result,
                Err(DepthFunctionError::OutputCapacityExceeded),
                "{kind:?} {func:?}"
            );
            assert_all_sentinel(&out, "out after capacity error");
        }
    }
}

#[test]
fn errors_and_tails_leave_output_untouched() {
    let first = [0.0, 40.0];
    let second = [120.0, 60.0];
    for kind in KINDS {
        let params = sample_params(kind);
        let mut nan_param = params.clone();
        nan_param[0] = f64::NAN;
        let mut bad_params = vec![nan_param];
        if matches!(
            kind,
            DepthFunctionKind::Exponential | DepthFunctionKind::Gaussian
        ) {
            let mut zero_scale = params.clone();
            *zero_scale.last_mut().unwrap() = 0.0;
            bad_params.push(zero_scale);
        }
        bad_params.push(params[..params.len() - 1].to_vec());
        for func in FUNCS {
            for bad in &bad_params {
                let mut out = [SENTINEL; 4];
                assert!(call(func, kind, &first, &second, bad, &mut out).is_err());
                assert_all_sentinel(&out, "full output after error");
            }
            let mut short = [SENTINEL; 1];
            assert!(call(func, kind, &first, &second, &params, &mut short).is_err());
            assert_all_sentinel(&short, "short output after error");

            // Valid call: results fill out[..2] and the tail stays untouched.
            let mut out = [SENTINEL; 5];
            call(func, kind, &first, &second, &params, &mut out).unwrap();
            let expected = run(func, kind, &first, &second, &params);
            assert_same_bits(&out[..2], &expected, "head");
            assert_all_sentinel(&out[2..], "tail");
        }
    }
}

#[test]
fn validation_order_reports_the_first_fault_in_the_table() {
    let first = [0.0, 40.0];
    let second = [120.0, 60.0];
    for func in FUNCS {
        let mut out = [SENTINEL; 2];
        // Non-finite parameter before invalid scale.
        let result = call(
            func,
            DepthFunctionKind::Exponential,
            &first,
            &second,
            &[5.0, f64::NAN, 0.0],
            &mut out,
        );
        assert_eq!(result, Err(DepthFunctionError::NonFiniteInput));

        // Invalid scale before short output.
        let mut short = [SENTINEL; 1];
        let result = call(
            func,
            DepthFunctionKind::Exponential,
            &first,
            &second,
            &[5.0, 40.0, 0.0],
            &mut short,
        );
        assert_eq!(result, Err(DepthFunctionError::InvalidScale));

        // Wrong parameter count before non-finite parameter and short output.
        let result = call(
            func,
            DepthFunctionKind::Exponential,
            &first,
            &second,
            &[f64::NAN, 1.0],
            &mut short,
        );
        assert_eq!(result, Err(DepthFunctionError::InvalidDimensions));
        assert_all_sentinel(&short, "short output after first-fault error");
    }
    // Length mismatch of tops and bottoms before non-finite parameter and short output.
    for func in [Func::Mean, Func::Integral] {
        let mut short = [SENTINEL; 1];
        let result = call(
            func,
            DepthFunctionKind::Exponential,
            &first,
            &[120.0],
            &[f64::NAN, 1.0, 0.0],
            &mut short,
        );
        assert_eq!(result, Err(DepthFunctionError::InvalidDimensions));
    }
}

#[test]
fn empty_query_still_checks_parameters() {
    for kind in KINDS {
        let params = sample_params(kind);
        for func in FUNCS {
            let mut out: Vec<f64> = Vec::new();
            assert_eq!(call(func, kind, &[], &[], &params, &mut out), Ok(()));

            let mut nan = params.clone();
            nan[0] = f64::NAN;
            assert_eq!(
                call(func, kind, &[], &[], &nan, &mut out),
                Err(DepthFunctionError::NonFiniteInput)
            );
            assert_eq!(
                call(func, kind, &[], &[], &params[..params.len() - 1], &mut out),
                Err(DepthFunctionError::InvalidDimensions)
            );
        }
        if matches!(
            kind,
            DepthFunctionKind::Exponential | DepthFunctionKind::Gaussian
        ) {
            let mut zero_scale = params.clone();
            *zero_scale.last_mut().unwrap() = 0.0;
            for func in FUNCS {
                let mut out: Vec<f64> = Vec::new();
                assert_eq!(
                    call(func, kind, &[], &[], &zero_scale, &mut out),
                    Err(DepthFunctionError::InvalidScale)
                );
            }
        }
    }
}

#[test]
fn invalid_rows_are_nan_only() {
    let inf = f64::INFINITY;
    for kind in KINDS {
        let params = sample_params(kind);

        // Depths: NaN, +inf and -inf rows, then valid rows.
        let depths = [f64::NAN, inf, f64::NEG_INFINITY, 40.0, 60.0];
        let out = run(Func::Evaluate, kind, &depths, &[], &params);
        assert!(out[..3].iter().all(|v| v.is_nan()), "{kind:?} {out:?}");
        assert_same_bits(
            &out[3..],
            &run(Func::Evaluate, kind, &depths[3..], &[], &params),
            "valid depths",
        );

        // Intervals: non-finite tops and bottoms, top > bottom, zero thickness, valid.
        // Row 4 is zero thickness (integral 0.0), row 5 is valid, all others are NaN.
        let tops = [
            f64::NAN,
            0.0,
            f64::NEG_INFINITY,
            60.0,
            40.0,
            0.0,
            0.0,
            inf,
            0.0,
            inf,
        ];
        let bottoms = [
            50.0,
            inf,
            0.0,
            40.0,
            40.0,
            120.0,
            f64::NAN,
            50.0,
            f64::NEG_INFINITY,
            inf,
        ];
        let valid = 5;
        let means = run(Func::Mean, kind, &tops, &bottoms, &params);
        for (i, mean) in means.iter().enumerate() {
            if i != valid {
                assert!(mean.is_nan(), "{kind:?} mean row {i}: {mean}");
            }
        }
        assert_same_bits(
            &means[valid..=valid],
            &run(
                Func::Mean,
                kind,
                &tops[valid..=valid],
                &bottoms[valid..=valid],
                &params,
            ),
            "valid mean",
        );

        let integrals = run(Func::Integral, kind, &tops, &bottoms, &params);
        for (i, integral) in integrals.iter().enumerate() {
            match i {
                4 => assert_eq!(integral.to_bits(), 0.0_f64.to_bits(), "zero thickness"),
                _ if i == valid => {}
                _ => assert!(integral.is_nan(), "{kind:?} integral row {i}: {integral}"),
            }
        }
        assert_same_bits(
            &integrals[valid..=valid],
            &run(
                Func::Integral,
                kind,
                &tops[valid..=valid],
                &bottoms[valid..=valid],
                &params,
            ),
            "valid integral",
        );
    }
}

#[test]
fn missing_rows_do_not_change_valid_results() {
    let valid_tops = [0.0, 40.0, 30.0, 90.0];
    let valid_bottoms = [120.0, 60.0, 90.0, 90.5];
    // Interleave missing rows (NaN, infinite, reversed, zero thickness) with the valid ones.
    let tops = [
        f64::NAN,
        0.0,
        f64::INFINITY,
        40.0,
        60.0,
        30.0,
        f64::NEG_INFINITY,
        90.0,
    ];
    let bottoms = [10.0, 120.0, 50.0, 60.0, 40.0, 90.0, 0.0, 90.5];
    let kept = [1, 3, 5, 7];
    for kind in KINDS {
        let params = sample_params(kind);
        let mixed_depths = [
            f64::NAN,
            valid_tops[0],
            f64::INFINITY,
            valid_tops[1],
            valid_tops[2],
            f64::NEG_INFINITY,
            valid_tops[3],
        ];
        let mixed_eval = run(Func::Evaluate, kind, &mixed_depths, &[], &params);
        let valid_eval = run(Func::Evaluate, kind, &valid_tops, &[], &params);
        for (j, i) in [1, 3, 4, 6].into_iter().enumerate() {
            assert_same_bits(&mixed_eval[i..=i], &valid_eval[j..=j], "evaluate");
        }
        for func in [Func::Mean, Func::Integral] {
            let mixed = run(func, kind, &tops, &bottoms, &params);
            let valid = run(func, kind, &valid_tops, &valid_bottoms, &params);
            for (j, &i) in kept.iter().enumerate() {
                assert_same_bits(&mixed[i..=i], &valid[j..=j], "valid row");
            }
        }
    }
}

#[test]
fn zero_amplitude_gives_baseline_when_the_exponential_overflows() {
    // exp(-z / 1e-300) overflows to inf for z = -10, so only the amplitude guard keeps 0 * inf out.
    let params = [30.0, 0.0, 1e-300];
    let point = run(
        Func::Evaluate,
        DepthFunctionKind::Exponential,
        &[-10.0],
        &[],
        &params,
    )[0];
    assert_eq!(point, 30.0);
    let mean = run(
        Func::Mean,
        DepthFunctionKind::Exponential,
        &[-10.0],
        &[20.0],
        &params,
    )[0];
    assert_eq!(mean, 30.0);
    let integral = run(
        Func::Integral,
        DepthFunctionKind::Exponential,
        &[-10.0],
        &[20.0],
        &params,
    )[0];
    assert_eq!(integral, 900.0);
}
