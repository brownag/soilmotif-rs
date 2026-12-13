mod support;

use serde_json::{json, Value};
use soilmotif_core::shape::ShapeError;
use soilmotif_core::shape_splines::{
    eval_monotone_cubic_spline, eval_restricted_cubic_spline, monotone_cubic_spline_depth_deriv,
    monotone_cubic_spline_param_jacobian, monotone_spline_scratch_len,
    restricted_cubic_spline_depth_deriv, restricted_cubic_spline_param_jacobian,
    restricted_spline_jacobian_scratch_len, restricted_spline_scratch_len,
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

// ---- Monotone parameter Jacobian (4.3.2) ----

fn mono_jac(cp: &[f64], xs: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; xs.len() * cp.len()];
    let mut scratch = vec![0.0; cp.len() / 2];
    monotone_cubic_spline_param_jacobian(xs, cp, &mut out, &mut scratch).unwrap();
    out
}

fn mono_val(cp: &[f64], x: f64) -> f64 {
    run(
        eval_monotone_cubic_spline,
        monotone_spline_scratch_len,
        cp,
        &[x],
    )[0]
}

// Measured max |analytic - central FD| (step 1e-6) is between 1e-9 and 1e-8;
// 1e-7 absolute tolerance leaves margin.
const FD_TOL: f64 = 1e-7;

fn check_fd(cp: &[f64], xs: &[f64]) {
    let jac = mono_jac(cp, xs);
    for (i, &x) in xs.iter().enumerate() {
        for j in 0..cp.len() {
            let step = 1e-6;
            let (mut p, mut m) = (cp.to_vec(), cp.to_vec());
            p[j] += step;
            m[j] -= step;
            let fd = (mono_val(&p, x) - mono_val(&m, x)) / (2.0 * step);
            let a = jac[i * cp.len() + j];
            assert!(
                (a - fd).abs() < FD_TOL,
                "cp={cp:?} x={x} j={j}: analytic {a} vs fd {fd}"
            );
        }
    }
}

#[test]
fn monotone_jacobian_matches_finite_differences() {
    let sets: [&[f64]; 4] = [
        &[10.0, 0.1, 50.0, 0.9],
        &[0.0, 0.05, 10.0, 0.2, 30.0, 0.7, 60.0, 0.95],
        &[0.0, 0.1, 15.0, 0.4, 25.0, 0.45, 40.0, 0.8, 70.0, 0.85],
        // mixed: increasing then decreasing (zero-tangent peak at interior knot)
        &[0.0, 0.2, 20.0, 0.8, 40.0, 0.3, 70.0, 0.6],
    ];
    for cp in sets {
        let last = cp[cp.len() - 2];
        // interior, extrapolation both sides, exact interior knots, endpoints off by margin
        let mut xs = vec![-5.0, cp[0] - 1.0, last + 3.0, last + 100.0];
        for k in 0..cp.len() / 2 {
            xs.push(cp[2 * k]);
        }
        for f in [0.13, 0.5, 0.77] {
            for k in 0..cp.len() / 2 - 1 {
                xs.push(cp[2 * k] + f * (cp[2 * k + 2] - cp[2 * k]));
            }
        }
        // Exclude exact endpoints where FD would straddle the clamp.
        xs.retain(|&x| x != cp[0] && x != last);
        check_fd(cp, &xs);
    }
}

#[test]
fn monotone_jacobian_clamp_and_knot_conventions() {
    let cp = [0.0, 0.2, 10.0, 0.5, 30.0, 0.9];
    let k2 = cp.len();
    let j = mono_jac(&cp, &[0.0, -1.0, 30.0, 99.0]);
    let mut e0 = vec![0.0; k2];
    e0[1] = 1.0;
    let mut el = vec![0.0; k2];
    el[k2 - 1] = 1.0;
    assert_eq!(&j[0..k2], &e0[..]);
    assert_eq!(&j[k2..2 * k2], &e0[..]);
    assert_eq!(&j[2 * k2..3 * k2], &el[..]);
    assert_eq!(&j[3 * k2..], &el[..]);

    // Exact interior knot: d f/d d_i = -m_i, d f/d v_i = 1, nothing else.
    let mut t = [0.0; 3];
    compute_tangents_via_scratch(&cp, &mut t);
    let j = mono_jac(&cp, &[10.0]);
    for (p, &v) in j.iter().enumerate() {
        let want = match p {
            2 => -t[1],
            3 => 1.0,
            _ => 0.0,
        };
        assert!((v - want).abs() < 1e-12, "p={p} {v} vs {want}");
    }
}

fn compute_tangents_via_scratch(cp: &[f64], t: &mut [f64; 3]) {
    // m_1 from the depth derivative at the knot (right-interval derivative = m_1).
    let mut d = [0.0];
    let mut s = vec![0.0; cp.len() / 2];
    monotone_cubic_spline_depth_deriv(&[cp[2]], cp, &mut d, &mut s).unwrap();
    t[1] = d[0];
}

#[test]
fn monotone_jacobian_zero_tangent_branch() {
    // Peak and flat-segment knots: tangent at knot 1 is zero, partials zero.
    for (cp, fd_ok) in [
        ([0.0, 0.2, 10.0, 0.8, 30.0, 0.3, 50.0, 0.9], true),
        // flat segment sits exactly on the branch boundary: FD would straddle it
        ([0.0, 0.2, 10.0, 0.5, 30.0, 0.5, 50.0, 0.9], false),
    ] {
        let x = 4.0;
        let a = mono_jac(&cp, &[x]);
        // Hermite terms with m_1 = 0 fixed (and m_0 chain via its own partials).
        let (d0, d1, y0, y1) = (cp[0], cp[2], cp[1], cp[3]);
        let h = d1 - d0;
        let t = (x - d0) / h;
        // d f / d v_1 = h01 + h10 (m_0 = endpoint secant has dm0/dv1 = 1/h);
        // m_1 = 0 contributes nothing.
        let h01 = -2.0 * t * t * t + 3.0 * t * t + (t * t * t - 2.0 * t * t + t);
        // m_1 = 0 locally: perturbing any parameter keeps it 0, so FD agrees.
        assert!((a[3] - h01).abs() < 1e-12, "{} vs {}", a[3], h01);
        let _ = (y0, y1);
        if fd_ok {
            check_fd(&cp, &[x, 20.0, 40.0]);
        }
    }
}

#[test]
fn monotone_jacobian_error_paths_leave_buffers_untouched() {
    let cp = [0.0, 0.1, 10.0, 0.5, 30.0, 0.9];
    let xs = [5.0, 12.0];
    let call = |cp: &[f64], xs: &[f64], out_len: usize, scratch_len: usize| {
        let mut out = vec![-7.0; out_len];
        let mut scratch = vec![-3.0; scratch_len];
        let r = monotone_cubic_spline_param_jacobian(xs, cp, &mut out, &mut scratch);
        assert!(out.iter().all(|&v| v == -7.0));
        assert!(scratch.iter().all(|&v| v == -3.0));
        r
    };
    assert_eq!(
        call(&cp, &xs, 12, 2),
        Err(ShapeError::ScratchCapacityExceeded)
    );
    assert_eq!(
        call(&cp, &xs, 11, 3),
        Err(ShapeError::OutputCapacityExceeded)
    );
    assert_eq!(
        call(&[0.0, 0.1, 0.0, 0.5], &xs, 12, 3),
        Err(ShapeError::InvalidGeometry)
    );
    assert_eq!(
        call(&cp[..5], &xs, 12, 3),
        Err(ShapeError::InvalidDimensions)
    );
    assert_eq!(
        call(&[0.0, f64::NAN, 1.0, 0.5], &xs, 12, 3),
        Err(ShapeError::NonFiniteInput)
    );
    assert_eq!(
        call(&cp, &[1.0, f64::NAN], 12, 3),
        Err(ShapeError::NonFiniteQuery)
    );
}

// ---- Restricted parameter Jacobian (4.4) ----

fn rcs_jac(cp: &[f64], xs: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; xs.len() * cp.len()];
    let mut scratch = vec![0.0; restricted_spline_jacobian_scratch_len(cp.len() / 2)];
    restricted_cubic_spline_param_jacobian(xs, cp, &mut out, &mut scratch).unwrap();
    out
}

fn rcs_val(cp: &[f64], x: f64) -> f64 {
    run(RCS.0, RCS.2, cp, &[x])[0]
}

// Central FD step 1e-6; measured max error is between 1e-10 and 1e-9; 1e-8 leaves margin.
const RCS_FD_TOL: f64 = 1e-8;

fn check_rcs_fd(cp: &[f64], xs: &[f64]) {
    let jac = rcs_jac(cp, xs);
    for (i, &x) in xs.iter().enumerate() {
        for j in 0..cp.len() {
            let step = 1e-6;
            let (mut p, mut m) = (cp.to_vec(), cp.to_vec());
            p[j] += step;
            m[j] -= step;
            let fd = (rcs_val(&p, x) - rcs_val(&m, x)) / (2.0 * step);
            let a = jac[i * cp.len() + j];
            assert!(
                (a - fd).abs() < RCS_FD_TOL,
                "cp={cp:?} x={x} j={j}: analytic {a} vs fd {fd}"
            );
        }
    }
}

#[test]
fn rcs_jacobian_matches_finite_differences() {
    let sets: [&[f64]; 4] = [
        &[10.0, 0.3, 50.0, 0.7],
        &[0.0, 0.1, 10.0, 0.5, 30.0, 0.2],
        &[0.0, 0.1, 5.0, 0.6, 12.0, 0.2, 40.0, 0.9],
        &[
            0.0, 0.1, 4.0, 0.6, 5.0, 0.2, 15.0, 0.9, 22.0, 0.3, 60.0, 0.5,
        ],
    ];
    let xs = [-5.0, 0.3, 1.7, 4.5, 8.0, 13.3, 21.0, 35.0, 55.0, 70.0];
    for cp in sets {
        check_rcs_fd(cp, &xs);
    }
}

#[test]
fn rcs_jacobian_knot_and_extrapolation_conventions() {
    let cp = [0.0, 0.1, 5.0, 0.6, 12.0, 0.2, 40.0, 0.9];
    // Interior knots: row = e_{v_i} and dd_i = -f'(d_i); spline is C2 there.
    for i in 1..3 {
        let x = cp[2 * i];
        let jac = rcs_jac(&cp, &[x]);
        let mut dv = [0.0];
        let mut sc = vec![0.0; restricted_spline_scratch_len(4)];
        restricted_cubic_spline_depth_deriv(&[x], &cp, &mut dv, &mut sc).unwrap();
        for (j, &g) in jac.iter().enumerate() {
            let want = if j == 2 * i + 1 {
                1.0
            } else if j == 2 * i {
                -dv[0]
            } else {
                0.0
            };
            assert!((g - want).abs() < 1e-12, "knot {i} j={j}: {g} vs {want}");
        }
    }
    // Endpoints use the extrapolation branch: dv = 1, dd = -secant slope.
    let jac = rcs_jac(&cp, &[0.0, 40.0]);
    let left = (0.6 - 0.1) / 5.0;
    let right = (0.9 - 0.2) / 28.0;
    assert_eq!(jac[1], 1.0);
    assert!((jac[0] + left).abs() < 1e-15);
    assert_eq!(jac[8 + 7], 1.0);
    assert!((jac[8 + 6] + right).abs() < 1e-15);
    assert!(jac[2..8].iter().all(|&v| v == 0.0));
    assert!(jac[8..14].iter().all(|&v| v == 0.0));
    // k == 2 clamps.
    let cp2 = [10.0, 0.3, 50.0, 0.7];
    assert_eq!(
        rcs_jac(&cp2, &[10.0, 50.0, 70.0]),
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    );
}

#[test]
fn rcs_jacobian_scratch_len_and_error_paths() {
    assert_eq!(restricted_spline_jacobian_scratch_len(2), 5);
    assert_eq!(restricted_spline_jacobian_scratch_len(4), 11);
    let cp = [0.0, 0.1, 10.0, 0.5, 30.0, 0.9];
    let xs = [5.0, 12.0];
    let call = |cp: &[f64], xs: &[f64], out_len: usize, scratch_len: usize| {
        let mut out = vec![-7.0; out_len];
        let mut scratch = vec![-3.0; scratch_len];
        let r = restricted_cubic_spline_param_jacobian(xs, cp, &mut out, &mut scratch);
        assert!(out.iter().all(|&v| v == -7.0));
        assert!(scratch.iter().all(|&v| v == -3.0));
        r
    };
    // The plain RCS scratch length (2k - 1 = 5) is not enough.
    assert_eq!(
        call(&cp, &xs, 12, restricted_spline_scratch_len(3)),
        Err(ShapeError::ScratchCapacityExceeded)
    );
    assert_eq!(
        call(&cp, &xs, 11, 8),
        Err(ShapeError::OutputCapacityExceeded)
    );
    assert_eq!(
        call(&[0.0, 0.1, 0.0, 0.5], &xs, 12, 8),
        Err(ShapeError::InvalidGeometry)
    );
    assert_eq!(
        call(&cp[..5], &xs, 12, 8),
        Err(ShapeError::InvalidDimensions)
    );
    assert_eq!(
        call(&[0.0, f64::NAN, 1.0, 0.5], &xs, 12, 8),
        Err(ShapeError::NonFiniteInput)
    );
    assert_eq!(
        call(&cp, &[1.0, f64::NAN], 12, 8),
        Err(ShapeError::NonFiniteQuery)
    );
}
