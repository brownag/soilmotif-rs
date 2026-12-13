mod support;

use serde_json::{json, Value};
use soilmotif_core::shape::ShapeError;
use soilmotif_core::shape_curves::{
    eval_abrupt, eval_exponential, eval_gradational, eval_minimax, eval_peak, eval_sigmoid,
    eval_uniform, eval_wetting_front, grad_abrupt, grad_exponential, grad_gradational,
    grad_minimax, grad_peak, grad_sigmoid, grad_uniform, grad_wetting_front,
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

// ---------------------------------------------------------------------------
// Gradients
// ---------------------------------------------------------------------------

fn grad(f: Eval, depths: &[f64], params: &[f64], asc: bool) -> Vec<f64> {
    let mut out = vec![f64::NAN; depths.len() * params.len()];
    f(depths, params, asc, &mut out).unwrap();
    out
}

/// Central finite difference Jacobian (test-only), h = 1e-6.
fn fd(f: Eval, depths: &[f64], params: &[f64], asc: bool) -> Vec<f64> {
    let p = params.len();
    let mut j = vec![0.0; depths.len() * p];
    for c in 0..p {
        let (mut hi, mut lo) = (params.to_vec(), params.to_vec());
        let h = 1e-6;
        hi[c] += h;
        lo[c] -= h;
        let (a, b) = (eval(f, depths, &hi, asc), eval(f, depths, &lo, asc));
        for i in 0..depths.len() {
            j[i * p + c] = (a[i] - b[i]) / (2.0 * h);
        }
    }
    j
}

#[test]
fn gradients_match_finite_differences() {
    // Smooth, non-tied fixtures: no depth at a kink, no clamping, no ties.
    let depths = [3.0, 12.0, 27.0, 41.0, 58.0, 77.0, 95.0];
    let cases: [(&str, Eval, Eval, &[f64]); 8] = [
        ("uniform", eval_uniform, grad_uniform, &[0.4]),
        (
            "gradational",
            eval_gradational,
            grad_gradational,
            &[10.0, 60.0],
        ),
        (
            "exponential+",
            eval_exponential,
            grad_exponential,
            &[1.0, 0.03],
        ),
        (
            "exponential-",
            eval_exponential,
            grad_exponential,
            &[-1.0, -0.02],
        ),
        ("sigmoid", eval_sigmoid, grad_sigmoid, &[15.0, 80.0]),
        ("abrupt", eval_abrupt, grad_abrupt, &[44.0, 7.0]),
        ("peak", eval_peak, grad_peak, &[50.0, 13.0]),
        (
            "minimax",
            eval_minimax,
            grad_minimax,
            &[25.0, 9.0, 66.0, 14.0],
        ),
    ];
    let mut worst: f64 = 0.0;
    for (name, v, g, params) in cases {
        for asc in [true, false] {
            let (a, n) = (grad(g, &depths, params, asc), fd(v, &depths, params, asc));
            for (x, y) in a.iter().zip(&n) {
                let err = (x - y).abs();
                worst = worst.max(err);
                assert!(err <= 1e-6, "{name} asc={asc}: analytic {x} vs fd {y}");
            }
        }
    }
    println!("worst FD abs error: {worst:e}");
    // wetting_front alias
    assert_eq!(
        grad(grad_wetting_front, &depths, &[15.0, 80.0], true),
        grad(grad_sigmoid, &depths, &[15.0, 80.0], true)
    );
}

#[test]
fn gradient_clamps_uniform_gradational() {
    let d = [0.0, 5.0, 10.0];
    assert_eq!(grad(grad_uniform, &d, &[0.5], true), [1.0; 3]);
    assert_eq!(grad(grad_uniform, &d, &[0.5], false), [-1.0; 3]);
    assert_eq!(grad(grad_uniform, &d, &[1.5], true), [0.0; 3]);
    assert_eq!(grad(grad_uniform, &d, &[-0.5], false), [0.0; 3]);
    // Gradational: t = d/10 -> clamped at 0 and 10, interior at 5.
    let g = grad(grad_gradational, &d, &[0.0, 10.0], true);
    assert_eq!(g, [0.0, 0.0, -0.05, -0.05, 0.0, 0.0]);
    // Degenerate range: r fixed at 1, only d/dstart = -1 strictly inside.
    let g = grad(grad_gradational, &[0.5], &[0.0, 0.0], true);
    assert_eq!(g, [-1.0, 0.0]);
}

#[test]
fn abrupt_hard_step_and_clamped_centers_are_zero() {
    let d = [0.0, 10.0, 20.0, 30.0];
    assert_eq!(grad(grad_abrupt, &d, &[15.0], true), [0.0; 4]);
    assert_eq!(grad(grad_abrupt, &d, &[15.0, 1e-6], false), [0.0; 8]);
    // Clamped discontinuity: center gradient zero, width gradient live.
    let g = grad(grad_abrupt, &d, &[100.0, 5.0], true);
    assert!(g.chunks(2).all(|r| r[0] == 0.0) && g.chunks(2).any(|r| r[1] != 0.0));
    // Peak mu clamped.
    let g = grad(grad_peak, &d, &[-5.0, 10.0], true);
    assert!(g.chunks(2).all(|r| r[0] == 0.0) && g.chunks(2).any(|r| r[1] != 0.0));
    // Minimax: first center clamped, second free.
    let g = grad(grad_minimax, &d, &[-5.0, 8.0, 12.0, 6.0], true);
    assert!(g.chunks(4).all(|r| r[0] == 0.0));
    assert!(g.chunks(4).any(|r| r[2] != 0.0));
    // Floored width has zero width gradient.
    let g = grad(grad_peak, &d, &[10.0, 1e-9], true);
    assert!(g.chunks(2).all(|r| r[1] == 0.0));
}

#[test]
fn extrema_ties_use_first_depth() {
    // Peak: mu midway between two depths -> equal z^2 minima; first (d=0) active.
    let d = [0.0, 10.0, 20.0];
    let (mu, w) = (5.0, 4.0);
    let g = grad(grad_peak, &d, &[mu, w], true);
    let z = |x: f64| (x - mu) / w;
    let (z0, z1) = (z(0.0), z(20.0));
    let v = (-0.5 * (z1 * z1 - z0 * z0)).exp();
    let expect_mu = v * -0.5 * (-2.0 * z1 / w + 2.0 * z0 / w);
    assert!((g[4] - expect_mu).abs() < 1e-12, "{} vs {expect_mu}", g[4]);
    // Exponential: k = 0 collapses ties and span, gradient is zero.
    assert_eq!(grad(grad_exponential, &d, &[1.0, 0.0], true), [0.0; 6]);
    // Exponential with duplicated depths: first max/min occurrence equals FD result.
    let dd = [10.0, 10.0, 30.0, 30.0, 50.0];
    let a = grad(grad_exponential, &dd, &[1.0, 0.04], true);
    let n = fd(eval_exponential, &dd, &[1.0, 0.04], true);
    for (x, y) in a.iter().zip(&n) {
        assert!((x - y).abs() < 1e-6);
    }
}

#[test]
fn invalid_gradient_inputs_leave_output_untouched() {
    const S: f64 = 777.0;
    let d = [0.0, 10.0, 20.0];
    let all: [(Eval, &[f64]); 8] = [
        (grad_uniform, &[0.5]),
        (grad_gradational, &[1.0, 5.0]),
        (grad_exponential, &[1.0, 0.1]),
        (grad_sigmoid, &[1.0, 5.0]),
        (grad_wetting_front, &[1.0, 5.0]),
        (grad_abrupt, &[5.0, 2.0]),
        (grad_peak, &[5.0, 2.0]),
        (grad_minimax, &[1.0, 2.0, 5.0, 2.0]),
    ];
    let check = |f: Eval, depths: &[f64], params: &[f64], len: usize, want: ShapeError| {
        let mut out = vec![S; len];
        assert_eq!(f(depths, params, true, &mut out), Err(want));
        assert!(out.iter().all(|&x| x == S));
    };
    for (f, p) in all {
        let n = d.len() * p.len();
        if p.len() != 2 || p[0] != 5.0 {
            check(f, &d, &p[..p.len() - 1], n, ShapeError::InvalidDimensions);
        }
        check(
            f,
            &d,
            &[p, &[0.0]].concat(),
            n + 9,
            ShapeError::InvalidDimensions,
        );
        let mut nan = p.to_vec();
        nan[0] = f64::NAN;
        check(f, &d, &nan, n, ShapeError::NonFiniteInput);
        check(f, &[0.0, f64::NAN], p, n, ShapeError::NonFiniteQuery);
        check(f, &d, p, n - 1, ShapeError::OutputCapacityExceeded);
    }
    check(
        grad_sigmoid,
        &d,
        &[5.0, 5.0],
        6,
        ShapeError::InvalidGeometry,
    );
    check(grad_abrupt, &d, &[5.0, -1.0], 6, ShapeError::InvalidWidth);
    check(grad_peak, &d, &[5.0, 0.0], 6, ShapeError::InvalidWidth);
    check(
        grad_minimax,
        &d,
        &[1.0, 2.0, 5.0, -2.0],
        12,
        ShapeError::InvalidWidth,
    );
}
