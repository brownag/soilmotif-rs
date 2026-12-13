mod support;

use serde_json::{json, Value};
use soilmotif_core::shape::ShapeError;
use soilmotif_core::shape_splines::{
    eval_monotone_cubic_spline, eval_restricted_cubic_spline, monotone_cubic_spline_depth_deriv,
    monotone_spline_scratch_len, restricted_cubic_spline_depth_deriv,
    restricted_spline_scratch_len,
};
use support::{assert_golden_cases, assert_numeric_close, load_golden};

type EvalFn = fn(&[f64], &[f64], &mut [f64], &mut [f64]) -> Result<(), ShapeError>;

const MONO: (EvalFn, EvalFn, fn(usize) -> usize) = (
    eval_monotone_cubic_spline,
    monotone_cubic_spline_depth_deriv,
    monotone_spline_scratch_len,
);
const RCS: (EvalFn, EvalFn, fn(usize) -> usize) = (
    eval_restricted_cubic_spline,
    restricted_cubic_spline_depth_deriv,
    restricted_spline_scratch_len,
);

fn vector(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn run(f: EvalFn, scratch_len: fn(usize) -> usize, cp: &[f64], xs: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; xs.len()];
    let mut scratch = vec![0.0; scratch_len(cp.len() / 2)];
    f(xs, cp, &mut out, &mut scratch).unwrap();
    out
}

#[test]
fn golden_values_match_r_oracle() {
    let doc = load_golden("shapes_splines");
    let cases = doc["cases"].as_array().unwrap().clone();
    let mut index = 0;
    assert_golden_cases(&doc, |name, expected, rtol, atol| {
        let case = &cases[index];
        index += 1;
        let cp = vector(&case["inputs"]["control_points"]);
        let xs = vector(&case["inputs"]["depths"]);
        let (eval, _, len) = match case["function"].as_str().unwrap() {
            "monotone" => MONO,
            "rcs" => RCS,
            other => panic!("unknown function {other}"),
        };
        let actual = run(eval, len, &cp, &xs);
        assert_numeric_close(
            name,
            "values",
            &json!(actual),
            &expected["values"],
            rtol,
            atol,
        );
    });
    assert_eq!(index, 8);
}

fn knot_sets() -> Vec<Vec<f64>> {
    let mut big = Vec::new();
    for i in 0..32 {
        let d = i as f64 * 3.0 + (i as f64 * 0.7).sin();
        big.push(d);
        big.push((i as f64 * 0.4).cos() * 0.5 + 0.5);
    }
    vec![
        vec![10.0, 0.1, 50.0, 0.9],
        vec![0.0, 0.05, 10.0, 0.2, 30.0, 0.7, 60.0, 0.95],
        vec![0.0, 0.2, 20.0, 0.8, 40.0, 0.3, 70.0, 0.6],
        vec![0.0, 0.1, 15.0, 0.4, 25.0, 0.4, 40.0, 0.8, 70.0, 0.85],
        big,
    ]
}

fn check_deriv_fd(kind: (EvalFn, EvalFn, fn(usize) -> usize), outside_zero: bool) {
    let (eval, deriv, len) = kind;
    for cp in knot_sets() {
        let k = cp.len() / 2;
        let first = cp[0];
        let last = cp[2 * (k - 1)];
        let mut xs = Vec::new();
        for i in 0..(k - 1) {
            let (a, b) = (cp[2 * i], cp[2 * i + 2]);
            for t in [0.13, 0.5, 0.87] {
                xs.push(a + t * (b - a));
            }
        }
        xs.push(first - 7.0);
        xs.push(last + 7.0);
        let analytic = run(deriv, len, &cp, &xs);
        let h = 1e-6;
        let plus: Vec<f64> = xs.iter().map(|x| x + h).collect();
        let minus: Vec<f64> = xs.iter().map(|x| x - h).collect();
        let vp = run(eval, len, &cp, &plus);
        let vm = run(eval, len, &cp, &minus);
        for i in 0..xs.len() {
            let fd = (vp[i] - vm[i]) / (2.0 * h);
            assert!(
                (fd - analytic[i]).abs() < 1e-6,
                "k={k} x={} fd={fd} analytic={}",
                xs[i],
                analytic[i]
            );
        }
        // Exact knots / endpoints.
        let knots: Vec<f64> = (0..k).map(|i| cp[2 * i]).collect();
        let at = run(deriv, len, &cp, &knots);
        if outside_zero || k == 2 {
            assert_eq!(at[0], 0.0);
            assert_eq!(at[k - 1], 0.0);
        } else {
            let left = (cp[3] - cp[1]) / (cp[2] - cp[0]);
            let right = (cp[2 * k - 1] - cp[2 * k - 3]) / (cp[2 * k - 2] - cp[2 * k - 4]);
            assert_eq!(at[0], left);
            assert_eq!(at[k - 1], right);
        }
        assert!(at.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn monotone_depth_derivative_matches_finite_differences() {
    check_deriv_fd(MONO, true);
}

#[test]
fn rcs_depth_derivative_matches_finite_differences() {
    check_deriv_fd(RCS, false);
}

#[test]
fn rcs_k2_is_clamped_with_consistent_derivative() {
    let cp = [10.0, 0.1, 50.0, 0.9];
    let xs = [0.0, 30.0, 80.0];
    assert_eq!(run(RCS.0, RCS.2, &cp, &xs), vec![0.1, 0.5, 0.9]);
    assert_eq!(run(RCS.1, RCS.2, &cp, &xs), vec![0.0, 0.02, 0.0]);
}

#[test]
fn values_interpolate_knots_and_rcs_extrapolates_linearly() {
    for kind in [MONO, RCS] {
        for cp in knot_sets() {
            let k = cp.len() / 2;
            let knots: Vec<f64> = (0..k).map(|i| cp[2 * i]).collect();
            let vals = run(kind.0, kind.2, &cp, &knots);
            for i in 0..k {
                assert!((vals[i] - cp[2 * i + 1]).abs() < 1e-12);
            }
        }
    }
    let cp = [10.0, 0.3, 30.0, 0.6, 50.0, 0.7];
    let v = run(RCS.0, RCS.2, &cp, &[0.0, 60.0]);
    assert!((v[0] - (0.3 - 0.15)).abs() < 1e-14);
    assert!((v[1] - (0.7 + 0.05)).abs() < 1e-14);
}

#[test]
fn scratch_lengths() {
    assert_eq!(monotone_spline_scratch_len(4), 4);
    assert_eq!(restricted_spline_scratch_len(4), 7);
    assert_eq!(restricted_spline_scratch_len(2), 3);
}

fn expect_err(
    f: EvalFn,
    xs: &[f64],
    cp: &[f64],
    out_len: usize,
    scratch_len: usize,
    err: ShapeError,
) {
    let mut out = vec![-7.0; out_len];
    let mut scratch = vec![-9.0; scratch_len];
    assert_eq!(f(xs, cp, &mut out, &mut scratch), Err(err));
    assert!(out.iter().all(|&v| v == -7.0));
}

#[test]
fn errors_leave_outputs_untouched() {
    let good = [0.0, 0.1, 10.0, 0.5, 20.0, 0.9];
    for kind in [MONO, RCS] {
        for f in [kind.0, kind.1] {
            let s = kind.2(3);
            expect_err(
                f,
                &[1.0],
                &[0.0, 0.1, 10.0],
                1,
                s,
                ShapeError::InvalidDimensions,
            );
            expect_err(f, &[1.0], &[0.0, 0.1], 1, s, ShapeError::InvalidDimensions);
            expect_err(
                f,
                &[1.0],
                &[0.0, f64::NAN, 10.0, 0.5],
                1,
                s,
                ShapeError::NonFiniteInput,
            );
            expect_err(
                f,
                &[1.0],
                &[0.0, 0.1, 0.0, 0.5],
                1,
                s,
                ShapeError::InvalidGeometry,
            );
            expect_err(
                f,
                &[1.0],
                &[5.0, 0.1, 1.0, 0.5],
                1,
                s,
                ShapeError::InvalidGeometry,
            );
            expect_err(f, &[f64::INFINITY], &good, 1, s, ShapeError::NonFiniteQuery);
            expect_err(
                f,
                &[1.0, 2.0],
                &good,
                1,
                s,
                ShapeError::OutputCapacityExceeded,
            );
            expect_err(
                f,
                &[1.0],
                &good,
                1,
                s - 1,
                ShapeError::ScratchCapacityExceeded,
            );
        }
    }
}

#[test]
fn empty_queries_and_trailing_slots() {
    let cp = [0.0, 0.1, 10.0, 0.5, 20.0, 0.9];
    for kind in [MONO, RCS] {
        for f in [kind.0, kind.1] {
            let mut out = [-7.0; 3];
            let mut scratch = vec![0.0; kind.2(3)];
            f(&[], &cp, &mut out, &mut scratch).unwrap();
            assert_eq!(out, [-7.0; 3]);
            f(&[5.0], &cp, &mut out, &mut scratch).unwrap();
            assert_ne!(out[0], -7.0);
            assert_eq!(&out[1..], &[-7.0, -7.0]);
        }
    }
}
