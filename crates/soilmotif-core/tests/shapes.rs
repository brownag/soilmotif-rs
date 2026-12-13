use soilmotif_core::shape::{
    eval_shape, shape_depth_deriv, shape_eval_scratch_len, shape_grad_scratch_len,
    shape_param_gradient, ShapeError, ShapeKind,
};
use ShapeKind::*;

const S: f64 = -7.0;
const DEPTHS: [f64; 4] = [0.0, 10.0, 30.0, 55.0];
const SPLINE: [f64; 6] = [0.0, 0.1, 20.0, 0.5, 60.0, 0.9];

/// kind, valid params, wrong-length params, bad-geometry params (if any)
fn table() -> Vec<(ShapeKind, Vec<f64>, Vec<f64>, Option<Vec<f64>>)> {
    vec![
        (Uniform, vec![0.4], vec![0.4, 1.0], None),
        (Gradational, vec![10.0, 50.0], vec![10.0], None),
        (Exponential, vec![0.5, 0.05], vec![0.5], None),
        (
            Sigmoid,
            vec![10.0, 50.0],
            vec![10.0],
            Some(vec![50.0, 10.0]),
        ),
        (
            WettingFront,
            vec![10.0, 50.0],
            vec![10.0],
            Some(vec![50.0, 10.0]),
        ),
        (Abrupt, vec![25.0, 5.0], vec![25.0, 5.0, 1.0], None),
        (Peak, vec![30.0, 10.0], vec![30.0], Some(vec![30.0, -1.0])),
        (
            Minimax,
            vec![10.0, 5.0, 40.0, 8.0],
            vec![10.0, 5.0],
            Some(vec![10.0, 0.0, 40.0, 8.0]),
        ),
        (
            MonotoneCubicSpline,
            SPLINE.to_vec(),
            vec![0.0, 0.1, 20.0],
            Some(vec![20.0, 0.5, 0.0, 0.1]),
        ),
        (
            RestrictedCubicSpline,
            SPLINE.to_vec(),
            vec![0.0, 0.1, 20.0],
            Some(vec![20.0, 0.5, 0.0, 0.1]),
        ),
    ]
}

fn eval(k: ShapeKind, d: &[f64], p: &[f64], asc: bool, out: &mut [f64]) -> Result<(), ShapeError> {
    let mut sc = vec![S; shape_eval_scratch_len(k, p.len())];
    eval_shape(k, d, p, asc, out, &mut sc)
}

fn grad(k: ShapeKind, d: &[f64], p: &[f64], asc: bool, out: &mut [f64]) -> Result<(), ShapeError> {
    let mut sc = vec![S; shape_grad_scratch_len(k, p.len())];
    shape_param_gradient(k, d, p, asc, out, &mut sc)
}

#[test]
fn sizes_trailing_untouched_and_empty_ok() {
    for (k, p, _, _) in table() {
        let mut out = [S; 6];
        eval(k, &DEPTHS, &p, true, &mut out).unwrap();
        assert!(out[..4].iter().all(|v| v.is_finite() && *v != S), "{k:?}");
        assert_eq!(out[4..], [S, S], "{k:?}");

        let n = p.len();
        let mut g = vec![S; 4 * n + 3];
        grad(k, &DEPTHS, &p, true, &mut g).unwrap();
        assert!(g[..4 * n].iter().all(|v| v.is_finite()), "{k:?}");
        assert!(g[4 * n..].iter().all(|v| *v == S), "{k:?}");

        let mut o = [S; 2];
        eval(k, &[], &p, true, &mut o).unwrap();
        grad(k, &[], &p, true, &mut o).unwrap();
        assert_eq!(o, [S, S]);
    }
}

#[test]
fn errors_leave_outputs_untouched() {
    for (k, p, bad_len, bad_geom) in table() {
        let mut nan_p = p.clone();
        nan_p[0] = f64::NAN;
        let mut cases = vec![
            (p.clone(), DEPTHS.to_vec(), ShapeError::NonFiniteQuery),
            (bad_len, DEPTHS.to_vec(), ShapeError::InvalidDimensions),
            (nan_p, DEPTHS.to_vec(), ShapeError::NonFiniteInput),
        ];
        cases[0].1[2] = f64::INFINITY;
        if let Some(g) = bad_geom {
            let e = if k.is_spline() || matches!(k, Sigmoid | WettingFront) {
                ShapeError::InvalidGeometry
            } else {
                ShapeError::InvalidWidth
            };
            cases.push((g, DEPTHS.to_vec(), e));
        }
        for (params, depths, want) in cases {
            let mut out = [S; 4];
            assert_eq!(
                eval(k, &depths, &params, true, &mut out),
                Err(want),
                "{k:?}"
            );
            assert_eq!(out, [S; 4], "{k:?}");
            let mut g = vec![S; 32];
            assert_eq!(grad(k, &depths, &params, true, &mut g), Err(want), "{k:?}");
            assert!(g.iter().all(|v| *v == S), "{k:?}");
        }
        // short output
        let mut out = [S; 3];
        assert_eq!(
            eval(k, &DEPTHS, &p, true, &mut out),
            Err(ShapeError::OutputCapacityExceeded)
        );
        assert_eq!(out, [S; 3]);
        let mut g = vec![S; 4 * p.len() - 1];
        assert_eq!(
            grad(k, &DEPTHS, &p, true, &mut g),
            Err(ShapeError::OutputCapacityExceeded)
        );
        assert!(g.iter().all(|v| *v == S));
    }
}

#[test]
fn scratch_requirements() {
    for k in [MonotoneCubicSpline, RestrictedCubicSpline] {
        let mut out = [S; 4];
        let mut sc = vec![S; shape_eval_scratch_len(k, 6) - 1];
        let want = Err(ShapeError::ScratchCapacityExceeded);
        assert_eq!(
            eval_shape(k, &DEPTHS, &SPLINE, true, &mut out, &mut sc),
            want
        );
        assert_eq!(
            shape_depth_deriv(k, &DEPTHS, &SPLINE, &mut out, &mut sc),
            want
        );
        assert_eq!(out, [S; 4]);
        assert!(sc.iter().all(|v| *v == S));
        let mut g = [S; 24];
        let mut sc = vec![S; shape_grad_scratch_len(k, 6) - 1];
        assert_eq!(
            shape_param_gradient(k, &DEPTHS, &SPLINE, true, &mut g, &mut sc),
            want
        );
        assert!(g.iter().all(|v| *v == S) && sc.iter().all(|v| *v == S));
    }
    assert_eq!(shape_eval_scratch_len(MonotoneCubicSpline, 6), 3);
    assert_eq!(shape_eval_scratch_len(RestrictedCubicSpline, 6), 5);
    assert_eq!(shape_grad_scratch_len(RestrictedCubicSpline, 6), 8);
    // curves accept an empty scratch
    for (k, p, _, _) in table().into_iter().filter(|t| !t.0.is_spline()) {
        assert_eq!(shape_eval_scratch_len(k, p.len()), 0);
        assert_eq!(shape_grad_scratch_len(k, p.len()), 0);
        let mut out = [0.0; 4];
        let mut g = vec![0.0; 4 * p.len()];
        eval_shape(k, &DEPTHS, &p, true, &mut out, &mut []).unwrap();
        shape_param_gradient(k, &DEPTHS, &p, true, &mut g, &mut []).unwrap();
    }
}

#[test]
fn inversion_semantics() {
    for (k, p, _, _) in table() {
        let (mut a, mut b) = ([0.0; 4], [0.0; 4]);
        eval(k, &DEPTHS, &p, true, &mut a).unwrap();
        eval(k, &DEPTHS, &p, false, &mut b).unwrap();
        let (mut ga, mut gb) = (vec![0.0; 4 * p.len()], vec![0.0; 4 * p.len()]);
        grad(k, &DEPTHS, &p, true, &mut ga).unwrap();
        grad(k, &DEPTHS, &p, false, &mut gb).unwrap();
        if k.is_spline() {
            assert_eq!(a, b, "{k:?} ignores ascending");
            assert_eq!(ga, gb, "{k:?} ignores ascending");
        } else {
            for i in 0..4 {
                assert!((a[i] + b[i] - 1.0).abs() < 1e-12, "{k:?}");
            }
            for i in 0..ga.len() {
                assert!((ga[i] + gb[i]).abs() < 1e-12, "{k:?}");
            }
        }
    }
}

#[test]
fn aliases_are_bit_identical() {
    let p = [10.0, 50.0];
    for asc in [true, false] {
        let (mut a, mut b) = ([0.0; 4], [0.0; 4]);
        eval(Sigmoid, &DEPTHS, &p, asc, &mut a).unwrap();
        eval(WettingFront, &DEPTHS, &p, asc, &mut b).unwrap();
        assert_eq!(a, b);
        let (mut a, mut b) = ([0.0; 8], [0.0; 8]);
        grad(Sigmoid, &DEPTHS, &p, asc, &mut a).unwrap();
        grad(WettingFront, &DEPTHS, &p, asc, &mut b).unwrap();
        assert_eq!(a, b);
    }
}

#[test]
fn jacobian_row_layout() {
    for (k, p, _, _) in table() {
        let n = p.len();
        let mut full = vec![0.0; 4 * n];
        grad(k, &DEPTHS, &p, true, &mut full).unwrap();
        // depth-normalized families depend on the whole query set
        if matches!(k, Exponential | Abrupt | Peak | Minimax) {
            continue;
        }
        for (i, d) in DEPTHS.iter().enumerate() {
            let mut row = vec![0.0; n];
            grad(k, &[*d], &p, true, &mut row).unwrap();
            assert_eq!(&full[i * n..(i + 1) * n], &row[..], "{k:?} row {i}");
        }
    }
    // abrupt: 1 or 2 columns
    for p in [&[25.0][..], &[25.0, 5.0][..]] {
        let mut g = vec![S; 4 * p.len() + 1];
        grad(Abrupt, &DEPTHS, p, true, &mut g).unwrap();
        assert_eq!(g[4 * p.len()], S);
    }
}

#[test]
fn depth_deriv_splines_only() {
    for (k, p, _, _) in table() {
        let mut out = [S; 4];
        let mut sc = vec![0.0; shape_eval_scratch_len(k, p.len())];
        let r = shape_depth_deriv(k, &DEPTHS, &p, &mut out, &mut sc);
        if k.is_spline() {
            r.unwrap();
            let mut d = [0.0; 4];
            let mut sc2 = vec![0.0; sc.len()];
            use soilmotif_core::shape_splines as sp;
            if k == MonotoneCubicSpline {
                sp::monotone_cubic_spline_depth_deriv(&DEPTHS, &p, &mut d, &mut sc2).unwrap();
            } else {
                sp::restricted_cubic_spline_depth_deriv(&DEPTHS, &p, &mut d, &mut sc2).unwrap();
            }
            assert_eq!(out, d);
        } else {
            assert_eq!(r, Err(ShapeError::UnsupportedShape), "{k:?}");
            assert_eq!(out, [S; 4]);
        }
    }
}
