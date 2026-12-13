mod support;

use serde_json::{json, Value};
use soilmotif_core::shape::ShapeError;
use soilmotif_core::shape_curves::{
    eval_abrupt, eval_exponential, eval_gradational, eval_minimax, eval_peak, eval_sigmoid,
    eval_uniform, eval_wetting_front,
};

type Eval = fn(&[f64], &[f64], bool, &mut [f64]) -> Result<(), ShapeError>;

const ALL: [(&str, Eval, &[f64]); 8] = [
    ("uniform", eval_uniform, &[0.5]),
    ("gradational", eval_gradational, &[10.0, 50.0]),
    ("exponential", eval_exponential, &[1.0, 0.05]),
    ("sigmoid", eval_sigmoid, &[10.0, 50.0]),
    ("wetting_front", eval_wetting_front, &[10.0, 50.0]),
    ("abrupt", eval_abrupt, &[30.0, 5.0]),
    ("peak", eval_peak, &[30.0, 10.0]),
    ("minimax", eval_minimax, &[20.0, 5.0, 60.0, 10.0]),
];

fn lookup(name: &str) -> Eval {
    ALL.iter()
        .find(|(n, _, _)| *n == name)
        .unwrap_or_else(|| panic!("unknown shape `{name}`"))
        .1
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn eval(f: Eval, depths: &[f64], params: &[f64], ascending: bool) -> Vec<f64> {
    let mut out = vec![0.0; depths.len()];
    f(depths, params, ascending, &mut out).unwrap();
    out
}

const DEPTHS: [f64; 6] = [0.0, 10.0, 25.0, 40.0, 70.0, 100.0];

#[test]
fn r_oracle_golden_values() {
    let doc = support::load_golden("shapes_curves");
    let cases = doc["cases"].as_array().unwrap();
    assert!(cases.len() >= 20);
    let mut index = 0;
    support::assert_golden_cases(&doc, |name, expected, rtol, atol| {
        let case = &cases[index];
        index += 1;
        let f = lookup(case["function"].as_str().unwrap());
        let inputs = &case["inputs"];
        let values = eval(
            f,
            &floats(&inputs["depths"]),
            &floats(&inputs["params"]),
            inputs["ascending"].as_bool().unwrap(),
        );
        support::assert_numeric_close(name, "", &json!({ "values": values }), expected, rtol, atol);
    });
}

#[test]
fn empty_queries_validate_and_succeed() {
    for (name, f, params) in ALL {
        let mut out: [f64; 0] = [];
        assert_eq!(f(&[], params, true, &mut out), Ok(()), "{name}");
        assert_eq!(
            f(&[], &[f64::NAN; 4][..params.len()], true, &mut out),
            Err(ShapeError::NonFiniteInput),
            "{name}"
        );
    }
}

#[test]
fn errors_leave_output_untouched() {
    for (name, f, params) in ALL {
        let mut short = [7.0; 5];
        assert_eq!(
            f(&DEPTHS, params, true, &mut short),
            Err(ShapeError::OutputCapacityExceeded),
            "{name}"
        );
        assert_eq!(short, [7.0; 5], "{name}");

        let mut out = [7.0; 6];
        let bad_query = [0.0, f64::INFINITY];
        assert_eq!(
            f(&bad_query, params, true, &mut out),
            Err(ShapeError::NonFiniteQuery)
        );
        let too_many = [1.0; 5];
        assert_eq!(
            f(&DEPTHS, &too_many, true, &mut out),
            Err(ShapeError::InvalidDimensions)
        );
        assert_eq!(
            f(&DEPTHS, &[], true, &mut out),
            Err(ShapeError::InvalidDimensions)
        );
        assert_eq!(out, [7.0; 6], "{name}");
    }
}

#[test]
fn trailing_output_untouched_and_inversion() {
    for (name, f, params) in ALL {
        let mut out = [9.0; 8];
        f(&DEPTHS, params, true, &mut out).unwrap();
        assert_eq!(&out[6..], &[9.0, 9.0], "{name}");
        let up = eval(f, &DEPTHS, params, true);
        let down = eval(f, &DEPTHS, params, false);
        for (u, d) in up.iter().zip(&down) {
            assert!(u.is_finite() && (u + d - 1.0).abs() < 1e-15, "{name}");
        }
    }
}

#[test]
fn deviation_geometry_and_width_errors() {
    let mut out = [7.0; 6];
    for p in [[50.0, 50.0], [60.0, 20.0]] {
        assert_eq!(
            eval_sigmoid(&DEPTHS, &p, true, &mut out),
            Err(ShapeError::InvalidGeometry)
        );
        assert_eq!(
            eval_wetting_front(&DEPTHS, &p, true, &mut out),
            Err(ShapeError::InvalidGeometry)
        );
    }
    assert_eq!(
        eval_abrupt(&DEPTHS, &[30.0, -1.0], true, &mut out),
        Err(ShapeError::InvalidWidth)
    );
    assert_eq!(
        eval_peak(&DEPTHS, &[30.0, 0.0], true, &mut out),
        Err(ShapeError::InvalidWidth)
    );
    assert_eq!(
        eval_minimax(&DEPTHS, &[20.0, 5.0, 60.0, -2.0], true, &mut out),
        Err(ShapeError::InvalidWidth)
    );
    assert_eq!(out, [7.0; 6]);
}

#[test]
fn deviation_exponential_degenerate_is_zero() {
    for (depths, params) in [
        (&[5.0][..], [1.0, 0.1]),
        (&[3.0, 3.0][..], [2.0, 0.1]),
        (&DEPTHS[..], [0.0, 0.1]),
        (&DEPTHS[..], [1.0, 0.0]),
    ] {
        assert!(eval(eval_exponential, depths, &params, true)
            .iter()
            .all(|&v| v == 0.0));
        assert!(eval(eval_exponential, depths, &params, false)
            .iter()
            .all(|&v| v == 1.0));
    }
    // Extreme decay that overflows/underflows in R stays finite and normalized.
    let v = eval(eval_exponential, &DEPTHS, &[1.0, 50.0], true);
    assert_eq!(v[0], 1.0);
    assert!(v.iter().all(|x| x.is_finite() && (0.0..=1.0).contains(x)));
    let v = eval(eval_exponential, &DEPTHS, &[1.0, -50.0], true);
    assert_eq!(v[5], 1.0);
    assert!(v.iter().all(|x| x.is_finite()));
}

#[test]
fn peak_never_nan_and_clamps_center() {
    // Tiny width: R yields 0/0 when all densities underflow.
    let v = eval(eval_peak, &[0.0, 50.0, 100.0], &[25.0, 1e-9], true);
    assert_eq!(v, vec![1.0, 1.0, 0.0]);
    let v = eval(eval_peak, &DEPTHS, &[-100.0, 15.0], true);
    assert_eq!(v[0], 1.0);
    assert!(v.windows(2).all(|w| w[1] < w[0]));
}

#[test]
fn abrupt_hard_step_and_clamp() {
    let v = eval(eval_abrupt, &DEPTHS, &[25.0], true);
    assert_eq!(v, vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    let v = eval(eval_abrupt, &DEPTHS, &[25.0, 1e-7], false);
    assert_eq!(v, vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    let v = eval(eval_abrupt, &DEPTHS, &[1e6], true);
    assert_eq!(v, vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
    let v = eval(eval_abrupt, &DEPTHS, &[40.0, 10.0], true);
    assert!((v[3] - 0.5).abs() < 1e-15);
}

#[test]
fn uniform_and_gradational_clamps() {
    assert_eq!(eval(eval_uniform, &DEPTHS, &[-0.5], true), vec![0.0; 6]);
    assert_eq!(eval(eval_uniform, &DEPTHS, &[-0.5], false), vec![1.0; 6]);
    let v = eval(eval_gradational, &DEPTHS, &[25.0, 25.0], true);
    assert_eq!(v, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
}
