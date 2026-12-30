use proptest::prelude::*;
use soilmotif_core::depth_function::DepthFunctionKind::*;
use soilmotif_core::depth_function::{
    evaluate, evaluate_param_gradient, interval_mean, interval_mean_param_gradient,
    DepthFunctionError, DepthFunctionKind,
};

const KINDS: [DepthFunctionKind; 4] = [Constant, Linear, Exponential, Gaussian];
const SENTINEL: f64 = -12345.678;
const TOL_FD: f64 = 1e-6;
const TOL_GL: f64 = 1e-11;
const TOL_THIN: f64 = 1e-6;
const TOL_SPLIT: f64 = 1e-10;

/// 5-point Gauss–Legendre rule on [-1, 1].
const GL_NODES: [f64; 5] = [
    -0.906_179_845_938_664,
    -0.538_469_310_105_683_1,
    0.0,
    0.538_469_310_105_683_1,
    0.906_179_845_938_664,
];
const GL_WEIGHTS: [f64; 5] = [
    0.236_926_885_056_189_1,
    0.478_628_670_499_366_5,
    0.568_888_888_888_888_9,
    0.478_628_670_499_366_5,
    0.236_926_885_056_189_1,
];

/// Three parameter sets per family: positive amplitude, negative amplitude, zero amplitude.
fn param_sets(kind: DepthFunctionKind) -> Vec<Vec<f64>> {
    match kind {
        Constant => vec![vec![2.5], vec![-1.0]],
        Linear => vec![vec![1.5, -0.3], vec![-0.2, 0.0]],
        Exponential => vec![
            vec![0.5, 2.0, 1.5],
            vec![0.2, -1.3, 0.7],
            vec![0.5, 0.0, 1.5],
        ],
        Gaussian => vec![
            vec![1.0, -0.8, 0.4, 0.6],
            vec![-0.4, 1.7, -0.9, 0.35],
            vec![1.0, 0.0, 0.4, 0.6],
        ],
    }
}

/// The scale that sets the switch and panel sizes: length, width, or 1.
fn scale_of(kind: DepthFunctionKind, p: &[f64]) -> f64 {
    match kind {
        Exponential => p[2],
        Gaussian => p[3],
        Constant | Linear => 1.0,
    }
}

fn center_of(kind: DepthFunctionKind, p: &[f64]) -> f64 {
    if kind == Gaussian {
        p[2]
    } else {
        0.0
    }
}

fn point_grad(kind: DepthFunctionKind, z: f64, p: &[f64]) -> Vec<f64> {
    let mut g = vec![SENTINEL; kind.parameter_count()];
    evaluate_param_gradient(kind, &[z], p, &mut g).unwrap();
    g
}

fn mean_grad(kind: DepthFunctionKind, a: f64, b: f64, p: &[f64]) -> Vec<f64> {
    let mut g = vec![SENTINEL; kind.parameter_count()];
    interval_mean_param_gradient(kind, &[a], &[b], p, &mut g).unwrap();
    g
}

fn value(kind: DepthFunctionKind, z: f64, p: &[f64]) -> f64 {
    let mut o = [SENTINEL];
    evaluate(kind, &[z], p, &mut o).unwrap();
    o[0]
}

fn mean(kind: DepthFunctionKind, a: f64, b: f64, p: &[f64]) -> f64 {
    let mut o = [SENTINEL];
    interval_mean(kind, &[a], &[b], p, &mut o).unwrap();
    o[0]
}

/// Central differences of the value (or mean) with respect to each parameter.
fn fd(f: impl Fn(&[f64]) -> f64, p: &[f64]) -> Vec<f64> {
    (0..p.len())
        .map(|j| {
            let h = 1e-5 * p[j].abs().max(1.0);
            let mut hi = p.to_vec();
            let mut lo = p.to_vec();
            hi[j] += h;
            lo[j] -= h;
            (f(&hi) - f(&lo)) / (hi[j] - lo[j])
        })
        .collect()
}

fn scaled(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1.0)
}

/// Largest scaled error over paired entries; NaN if any entry is NaN.
fn max_err(actual: &[f64], expected: &[f64]) -> f64 {
    let mut worst = 0.0_f64;
    for (&a, &e) in actual.iter().zip(expected) {
        let s = scaled(a, e);
        if s.is_nan() {
            return f64::NAN;
        }
        worst = worst.max(s);
    }
    worst
}

/// Composite Gauss–Legendre average of the point gradients over `[a, b]`.
fn gl_mean_grad(kind: DepthFunctionKind, a: f64, b: f64, p: &[f64]) -> Vec<f64> {
    let len = b - a;
    let s = scale_of(kind, p);
    let panels = (len / (0.05 * s)).ceil().max(256.0) as usize;
    let h = len / panels as f64;
    let np = kind.parameter_count();
    let mut acc = vec![0.0; np];
    for k in 0..panels {
        let lo = a + h * k as f64;
        let hi = if k + 1 == panels {
            b
        } else {
            a + h * (k + 1) as f64
        };
        let (mid, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
        for (&x, &w) in GL_NODES.iter().zip(&GL_WEIGHTS) {
            let g = point_grad(kind, mid + half * x, p);
            for j in 0..np {
                acc[j] += w * half * g[j];
            }
        }
    }
    acc.iter().map(|v| v / len).collect()
}

/// Intervals that cover both sides of the t = 1e-2 switch, positive and negative
/// depths, the surface, and the tails of the bell.
fn mean_cases(kind: DepthFunctionKind, p: &[f64]) -> Vec<(f64, f64)> {
    let s = scale_of(kind, p);
    let c = center_of(kind, p);
    let mut v = vec![
        (0.2, 1.7),
        (-1.0, 0.5),
        (-2.0, -0.5),
        (c - 0.3 * s, c + 0.9 * s),
    ];
    for t in [0.00999, 0.01001, 0.3, 2.5] {
        let a = c - 0.3 * s;
        v.push((a, a + t * s));
    }
    if kind == Exponential {
        v.push((25.0 * s, 30.0 * s));
    }
    if kind == Gaussian {
        v.push((c + 6.0 * s, c + 9.0 * s));
        v.push((c - 12.0 * s, c - 8.0 * s));
        v.push((c - s, c + 40.0 * s));
        v.push((c - 40.0 * s, c + s));
    }
    v
}

fn point_depths() -> [f64; 5] {
    [-1.3, 0.0, 0.4, 0.9, 2.2]
}

#[test]
fn gauss_legendre_rule_is_exact_to_degree_nine() {
    for k in 0..=9 {
        let sum: f64 = GL_NODES
            .iter()
            .zip(&GL_WEIGHTS)
            .map(|(&x, &w)| w * x.powi(k))
            .sum();
        let exact = if k % 2 == 1 {
            0.0
        } else {
            2.0 / (k as f64 + 1.0)
        };
        assert!(
            (sum - exact).abs() < 1e-14,
            "degree {k}: {sum:e} vs {exact:e}"
        );
    }
}

#[test]
fn point_gradients_match_central_differences() {
    let mut worst = [0.0_f64; 4];
    for (ki, &kind) in KINDS.iter().enumerate() {
        for p in param_sets(kind) {
            for z in point_depths() {
                let e = max_err(&point_grad(kind, z, &p), &fd(|q| value(kind, z, q), &p));
                assert!(e <= TOL_FD, "{kind:?} {p:?} z={z}: {e:e}");
                worst[ki] = worst[ki].max(e);
            }
        }
    }
    eprintln!("point vs finite differences, worst scaled error {worst:?}");
}

#[test]
fn mean_gradients_match_central_differences() {
    let mut worst = [0.0_f64; 4];
    for (ki, &kind) in KINDS.iter().enumerate() {
        for p in param_sets(kind) {
            for (a, b) in mean_cases(kind, &p) {
                let e = max_err(&mean_grad(kind, a, b, &p), &fd(|q| mean(kind, a, b, q), &p));
                assert!(e <= TOL_FD, "{kind:?} {p:?} [{a}, {b}]: {e:e}");
                worst[ki] = worst[ki].max(e);
            }
        }
    }
    eprintln!("mean vs finite differences, worst scaled error {worst:?}");
}

#[test]
fn mean_gradients_match_gauss_legendre_averages() {
    let mut worst = [0.0_f64; 4];
    for (ki, &kind) in KINDS.iter().enumerate() {
        for p in param_sets(kind) {
            for (a, b) in mean_cases(kind, &p) {
                let e = max_err(&mean_grad(kind, a, b, &p), &gl_mean_grad(kind, a, b, &p));
                assert!(e <= TOL_GL, "{kind:?} {p:?} [{a}, {b}]: {e:e}");
                worst[ki] = worst[ki].max(e);
            }
        }
    }
    eprintln!("mean vs Gauss-Legendre, worst scaled error {worst:?}");
}

#[test]
fn thin_intervals_approach_the_midpoint_gradient() {
    let mut worst = [0.0_f64; 4];
    for (ki, &kind) in KINDS.iter().enumerate() {
        for p in param_sets(kind) {
            let h = 1e-9 * scale_of(kind, &p);
            for m in point_depths() {
                let e = max_err(
                    &mean_grad(kind, m - 0.5 * h, m + 0.5 * h, &p),
                    &point_grad(kind, m, &p),
                );
                assert!(e <= TOL_THIN, "{kind:?} {p:?} m={m}: {e:e}");
                worst[ki] = worst[ki].max(e);
            }
        }
    }
    eprintln!("thin mean vs midpoint point gradient, worst scaled error {worst:?}");
}

#[test]
fn amplitude_column_is_the_unit_value_at_zero_amplitude() {
    // Exponential: e and E*r; Gaussian: G and u.
    let e = point_grad(Exponential, 0.7, &[0.5, 0.0, 1.5]);
    assert!(scaled(e[1], (-0.7_f64 / 1.5).exp()) <= 1e-15);
    assert_eq!(e[2], 0.0);
    let m = mean_grad(Exponential, 0.2, 1.7, &[0.5, 0.0, 1.5]);
    assert!(m[1] > 0.0);
    assert_eq!(m[2], 0.0);
    let g = point_grad(Gaussian, 0.4, &[1.0, 0.0, 0.4, 0.6]);
    assert_eq!(g, vec![1.0, 1.0, 0.0, 0.0]);
    let u = mean_grad(Gaussian, 0.1, 0.7, &[1.0, 0.0, 0.4, 0.6]);
    assert!(u[1] > 0.0);
    assert_eq!(u[2], 0.0);
    assert_eq!(u[3], 0.0);
    // The amplitude column does not depend on the amplitude itself.
    let with_amp = mean_grad(Gaussian, 0.1, 0.7, &[1.0, -0.8, 0.4, 0.6]);
    assert_eq!(u[1].to_bits(), with_amp[1].to_bits());
}

#[test]
fn zero_exponential_factor_gives_zero_columns_not_nan() {
    let g = point_grad(Exponential, 1000.0 * 1.5, &[0.5, 2.0, 1.5]);
    assert_eq!(g, vec![1.0, 0.0, 0.0]);
    let m = mean_grad(Exponential, 2000.0 * 1.5, 2001.0 * 1.5, &[0.5, 2.0, 1.5]);
    assert_eq!(m, vec![1.0, 0.0, 0.0]);
}

#[test]
fn zero_bell_factor_gives_zero_scale_columns() {
    let p = [1.0, -0.8, 0.4, 0.6];
    assert_eq!(
        point_grad(Gaussian, 0.4 + 1e5 * 0.6, &p),
        vec![1.0, 0.0, 0.0, 0.0]
    );
    let m = mean_grad(Gaussian, 0.4 + 1e4 * 0.6, 0.4 + 1e4 * 0.6 + 1.0, &p);
    assert_eq!(m, vec![1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn one_zero_end_factor_is_guarded_separately() {
    // t >= 1e-2 with one end's factor exactly 0 and the other not, both orientations.
    let p = [1.0, 2.0, 0.4, 0.6];
    for (a, b) in [(0.4 - 0.6, 0.4 + 40.0 * 0.6), (0.4 - 40.0 * 0.6, 0.4 + 0.6)] {
        let got = mean_grad(Gaussian, a, b, &p);
        let want = gl_mean_grad(Gaussian, a, b, &p);
        let e = max_err(&got, &want);
        assert!(e <= TOL_GL, "[{a}, {b}]: {e:e}");
    }
    // Closed form when the far end's factor is 0 and the near end is the centre.
    let got = mean_grad(Gaussian, 0.4 - 40.0 * 0.6, 0.4, &p);
    let u = (std::f64::consts::PI / 2.0).sqrt() / 40.0;
    let t = 40.0;
    assert!(scaled(got[1], u) <= 1e-13);
    assert!(scaled(got[2], 2.0 * (-1.0 / t) / 0.6) <= 1e-13);
    assert!(scaled(got[3], 2.0 * u / 0.6) <= 1e-13);
}

#[test]
fn far_center_is_finite_and_zero() {
    let p = [1.0, 2.0, 1e200, 0.6];
    assert_eq!(point_grad(Gaussian, 0.3, &p), vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(mean_grad(Gaussian, 0.0, 1.0, &p), vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(mean_grad(Gaussian, 0.0, 1e-3, &p), vec![1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn x_squared_overflow_is_guarded() {
    // x = z / 1e-200 overflows x * x; the bell factor is 0, so columns are 0.
    let p = [0.0, 1.0, 0.0, 1e-200];
    assert_eq!(point_grad(Gaussian, 1.0, &p), vec![1.0, 0.0, 0.0, 0.0]);
    assert_eq!(point_grad(Gaussian, -1.0, &p), vec![1.0, 0.0, 0.0, 0.0]);
    let m = mean_grad(Gaussian, 1.0, 2.0, &p);
    assert!(m.iter().all(|v| v.is_finite()));
    assert_eq!(m[2], 0.0);
    assert_eq!(m[3], 0.0);
}

#[test]
fn tiny_length_deep_interval_matches_gauss_legendre() {
    let p = [0.5, 2.0, 1e-3];
    let got = mean_grad(Exponential, 0.5, 1.0, &p);
    let want = gl_mean_grad(Exponential, 0.5, 1.0, &p);
    for (g, w) in got.iter().zip(&want) {
        assert!(g.is_finite());
        if *w != 0.0 {
            assert!((g - w).abs() / w.abs() <= 1e-9, "{g:e} vs {w:e}");
        } else {
            assert_eq!(*g, 0.0);
        }
    }
}

#[test]
fn point_and_mean_errors_are_checked_in_order() {
    let mut out = vec![SENTINEL; 2];
    let kind = Exponential;
    // Parameter count before finiteness, scale and capacity.
    assert_eq!(
        evaluate_param_gradient(kind, &[0.1], &[1.0, 2.0], &mut out),
        Err(DepthFunctionError::InvalidDimensions)
    );
    assert_eq!(
        evaluate_param_gradient(kind, &[0.1], &[f64::NAN, 2.0, 1.0], &mut out),
        Err(DepthFunctionError::NonFiniteInput)
    );
    assert_eq!(
        evaluate_param_gradient(kind, &[0.1], &[1.0, 2.0, 0.0], &mut out),
        Err(DepthFunctionError::InvalidScale)
    );
    assert_eq!(
        evaluate_param_gradient(Gaussian, &[0.1], &[1.0, 2.0, 0.0, -1.0], &mut out),
        Err(DepthFunctionError::InvalidScale)
    );
    // Parameters are checked before capacity: invalid scale beats a short buffer.
    assert_eq!(
        evaluate_param_gradient(kind, &[0.1, 0.2, 0.3], &[1.0, 1.0, -1.0], &mut out),
        Err(DepthFunctionError::InvalidScale)
    );
    assert_eq!(
        evaluate_param_gradient(Linear, &[0.1, 0.2], &[1.0, 1.0], &mut out),
        Err(DepthFunctionError::OutputCapacityExceeded)
    );
    // Interval: length mismatch first, then parameters, then capacity.
    assert_eq!(
        interval_mean_param_gradient(kind, &[0.1], &[0.2, 0.3], &[1.0, 2.0], &mut out),
        Err(DepthFunctionError::InvalidDimensions)
    );
    assert_eq!(
        interval_mean_param_gradient(kind, &[0.1], &[0.2], &[f64::INFINITY, 2.0, 1.0], &mut out),
        Err(DepthFunctionError::NonFiniteInput)
    );
    assert_eq!(
        interval_mean_param_gradient(Linear, &[0.1, 0.2], &[0.5, 0.6], &[1.0, 1.0], &mut out),
        Err(DepthFunctionError::OutputCapacityExceeded)
    );
    // Empty query still checks parameters.
    assert_eq!(
        evaluate_param_gradient(Gaussian, &[], &[1.0, 2.0, 0.0, -1.0], &mut []),
        Err(DepthFunctionError::InvalidScale)
    );
    assert_eq!(
        interval_mean_param_gradient(Constant, &[], &[], &[1.0], &mut []),
        Ok(())
    );
}

#[test]
fn errors_leave_the_whole_buffer_untouched() {
    let mut out = vec![SENTINEL; 4];
    let _ = evaluate_param_gradient(Linear, &[0.1, 0.2, 0.3], &[1.0, 1.0], &mut out);
    assert!(out.iter().all(|&v| v == SENTINEL));
    let mut out = vec![SENTINEL; 8];
    let _ = interval_mean_param_gradient(
        Exponential,
        &[0.1, 0.4],
        &[0.2, 0.5],
        &[1.0, 1.0, 0.0],
        &mut out,
    );
    assert!(out.iter().all(|&v| v == SENTINEL));
    let mut out = vec![SENTINEL; 8];
    let _ =
        interval_mean_param_gradient(Exponential, &[0.1, 0.4], &[0.2], &[1.0, 1.0, 1.0], &mut out);
    assert!(out.iter().all(|&v| v == SENTINEL));
}

#[test]
fn success_writes_only_the_block() {
    let p = [1.0, -0.8, 0.4, 0.6];
    let mut out = vec![SENTINEL; 2 * 4 + 3];
    evaluate_param_gradient(Gaussian, &[0.1, 0.9], &p, &mut out).unwrap();
    assert!(out[..8].iter().all(|v| v.is_finite()));
    assert!(out[8..].iter().all(|&v| v == SENTINEL));

    let mut out = vec![SENTINEL; 2 * 4 + 3];
    interval_mean_param_gradient(Gaussian, &[0.1, 0.9], &[0.5, 1.2], &p, &mut out).unwrap();
    assert!(out[..8].iter().all(|v| v.is_finite()));
    assert!(out[8..].iter().all(|&v| v == SENTINEL));
}

#[test]
fn missing_rows_are_nan_and_do_not_change_valid_rows() {
    for &kind in &KINDS {
        for p in param_sets(kind) {
            let np = kind.parameter_count();
            let depths = [0.1, f64::NAN, f64::INFINITY, 0.5];
            let mut out = vec![SENTINEL; depths.len() * np];
            evaluate_param_gradient(kind, &depths, &p, &mut out).unwrap();
            for (i, &z) in depths.iter().enumerate() {
                let row = &out[i * np..(i + 1) * np];
                if z.is_finite() {
                    assert_eq!(row, point_grad(kind, z, &p).as_slice());
                } else {
                    assert!(row.iter().all(|v| v.is_nan()), "{kind:?} row {i}");
                }
            }

            let tops = [0.2, 0.5, f64::NAN, 0.0, 1.0];
            let bottoms = [1.7, 0.5, 1.0, f64::INFINITY, 0.2];
            let mut out = vec![SENTINEL; tops.len() * np];
            interval_mean_param_gradient(kind, &tops, &bottoms, &p, &mut out).unwrap();
            for i in 0..tops.len() {
                let row = &out[i * np..(i + 1) * np];
                if i == 0 {
                    assert_eq!(row, mean_grad(kind, tops[i], bottoms[i], &p).as_slice());
                } else {
                    assert!(row.iter().all(|v| v.is_nan()), "{kind:?} interval {i}");
                }
            }
        }
    }
}

#[test]
fn rows_are_independent_of_their_neighbours() {
    for &kind in &KINDS {
        for p in param_sets(kind) {
            let np = kind.parameter_count();
            let depths = point_depths();
            let mut fwd = vec![0.0; depths.len() * np];
            evaluate_param_gradient(kind, &depths, &p, &mut fwd).unwrap();
            let rev: Vec<f64> = depths.iter().rev().copied().collect();
            let mut back = vec![0.0; depths.len() * np];
            evaluate_param_gradient(kind, &rev, &p, &mut back).unwrap();
            for i in 0..depths.len() {
                let j = depths.len() - 1 - i;
                assert_eq!(&fwd[i * np..(i + 1) * np], &back[j * np..(j + 1) * np]);
            }

            let cases = mean_cases(kind, &p);
            let tops: Vec<f64> = cases.iter().map(|c| c.0).collect();
            let bottoms: Vec<f64> = cases.iter().map(|c| c.1).collect();
            let mut all = vec![0.0; cases.len() * np];
            interval_mean_param_gradient(kind, &tops, &bottoms, &p, &mut all).unwrap();
            for (i, &(a, b)) in cases.iter().enumerate() {
                assert_eq!(
                    &all[i * np..(i + 1) * np],
                    mean_grad(kind, a, b, &p).as_slice()
                );
            }
        }
    }
}

#[test]
fn length_weighted_mean_gradient_recombines_across_a_split() {
    fn check(
        kind: DepthFunctionKind,
        a: f64,
        m: f64,
        b: f64,
        p: &[f64],
    ) -> Result<(), TestCaseError> {
        let whole = mean_grad(kind, a, b, p);
        let left = mean_grad(kind, a, m, p);
        let right = mean_grad(kind, m, b, p);
        for j in 0..p.len() {
            let lhs = (b - a) * whole[j];
            let rhs = (m - a) * left[j] + (b - m) * right[j];
            let e = scaled(rhs, lhs);
            prop_assert!(
                e <= TOL_SPLIT,
                "{kind:?} {p:?} [{a}, {m}, {b}] col {j}: {e:e}"
            );
        }
        Ok(())
    }
    let mut runner = proptest::test_runner::TestRunner::default();
    runner
        .run(
            &(
                0usize..4,
                -3.0f64..3.0,
                0.01f64..3.0,
                0.01f64..3.0,
                prop::collection::vec(-2.0f64..2.0, 3),
                0.05f64..3.0,
                -3.0f64..3.0,
            ),
            |(ki, a, l1, l2, v, s, c)| {
                let kind = KINDS[ki];
                let p = match kind {
                    Constant => vec![v[0]],
                    Linear => vec![v[0], v[1]],
                    Exponential => vec![v[0], v[1], s],
                    Gaussian => vec![v[0], v[1], c, s],
                };
                let m = a + l1;
                check(kind, a, m, m + l2, &p)
            },
        )
        .unwrap();
}

/// Bit-level check that a value is +0.0 (rejects -0.0 and NaN).
fn assert_plus_zero(v: f64, ctx: &str) {
    assert_eq!(v.to_bits(), 0.0_f64.to_bits(), "{ctx}: {v:?}");
}

#[test]
fn mean_exponential_ratio_overflow_gives_zero_length_column() {
    // h / length overflows, so exp(-t) == 0 and the decay product must be 0.
    let mut out = [SENTINEL; 3];
    interval_mean_param_gradient(Exponential, &[0.0], &[100.0], &[1.0, 2.0, 1e-307], &mut out)
        .unwrap();
    assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
    assert_eq!(out[0], 1.0);
    assert_eq!(out[1], 0.0);
    assert_plus_zero(out[2], "length column");
}

#[test]
fn mean_exponential_zero_thickness_ratio_uses_unit_rate() {
    // t underflows to 0: the rate factor is 1, not 0 / 0.
    let g = mean_grad(Exponential, 0.0, 1e-320, &[1.0, 2.0, 1e10]);
    assert_eq!(g[1], 1.0);
    assert!(g[2].is_finite(), "{g:?}");
}

#[test]
fn point_exponential_zero_factor_gives_zero_length_column() {
    // z / length overflows, so e == 0 and the length column is exactly 0.
    let g = point_grad(Exponential, 1.0, &[0.5, 2.0, 1e-310]);
    assert_eq!(g[0], 1.0);
    assert_plus_zero(g[1], "amplitude column");
    assert_plus_zero(g[2], "length column");
}

#[test]
fn point_exponential_zero_amplitude_gives_plus_zero_length_column() {
    // The exponential factor is inf here, so 0 * inf would be NaN.
    let g = point_grad(Exponential, -1e6, &[0.5, 0.0, 1.0]);
    assert_eq!(g[1], f64::INFINITY);
    assert_plus_zero(g[2], "length column");
}

#[test]
fn mean_exponential_zero_factor_gives_zero_columns() {
    // a / length overflows, so E == 0 and both columns are exactly 0.
    let g = mean_grad(Exponential, 1.0, 2.0, &[0.5, 2.0, 1e-310]);
    assert_plus_zero(g[1], "amplitude column");
    assert_plus_zero(g[2], "length column");
}

#[test]
fn mean_exponential_zero_amplitude_gives_plus_zero_length_column() {
    // The exponential factor is inf here, so 0 * inf would be NaN.
    let g = mean_grad(Exponential, -1e6, -1e6 + 1.0, &[0.5, 0.0, 1.0]);
    assert_eq!(g[1], f64::INFINITY);
    assert_plus_zero(g[2], "length column");
}

#[test]
fn point_gaussian_zero_factor_gives_zero_scale_columns() {
    // x overflows, so g == 0 and both scale columns are exactly 0.
    let g = point_grad(Gaussian, 0.4, &[1.0, 2.0, 1e200, 1e-200]);
    assert_eq!(g[0], 1.0);
    assert_plus_zero(g[1], "amplitude column");
    assert_plus_zero(g[2], "center column");
    assert_plus_zero(g[3], "width column");
}

#[test]
fn point_gaussian_zero_amplitude_gives_plus_zero_scale_columns() {
    // x is negative on one side of the centre and positive on the other.
    for z in [0.4 - 0.3, 0.4 + 0.3] {
        let g = point_grad(Gaussian, z, &[1.0, 0.0, 0.4, 0.6]);
        assert_plus_zero(g[2], &format!("center column at {z}"));
        assert_plus_zero(g[3], &format!("width column at {z}"));
    }
}

#[test]
fn mean_gaussian_zero_amplitude_gives_plus_zero_scale_columns() {
    for (a, b) in [(0.4 - 1.0, 0.4 - 0.5), (0.4 + 0.5, 0.4 + 1.0)] {
        let g = mean_grad(Gaussian, a, b, &[1.0, 0.0, 0.4, 0.6]);
        assert_plus_zero(g[2], &format!("center column on [{a}, {b}]"));
        assert_plus_zero(g[3], &format!("width column on [{a}, {b}]"));
    }
}

#[test]
fn mean_gaussian_both_end_factors_zero_give_zero_columns() {
    // Both ends are infinite in x, so both factors are 0 (t stays finite here).
    let g = mean_grad(Gaussian, 0.0, 1.0, &[1.0, 2.0, 1e200, 1e-200]);
    assert!(g.iter().all(|v| v.is_finite()), "{g:?}");
    assert_eq!(g, vec![1.0, 0.0, 0.0, 0.0]);
}

#[test]
fn mean_gaussian_lower_end_factor_zero_alone() {
    // xa is infinite and xb is not, so t = xb - xa is infinite; the limit is 0.
    let g = mean_grad(Gaussian, -1e300, 1e-200, &[1.0, 2.0, 0.0, 1e-200]);
    assert!(g.iter().all(|v| v.is_finite()), "{g:?}");
    assert_eq!(g[1], 0.0);
    assert_eq!(g[2], 0.0);
    assert_eq!(g[3], 0.0);
}

#[test]
fn mean_gaussian_upper_end_factor_zero_alone() {
    // xb is infinite and xa is not, so t is infinite; the limit is 0.
    let g = mean_grad(Gaussian, -1e-200, 1e300, &[1.0, 2.0, 0.0, 1e-200]);
    assert!(g.iter().all(|v| v.is_finite()), "{g:?}");
    assert_eq!(g[1], 0.0);
    assert_eq!(g[2], 0.0);
    assert_eq!(g[3], 0.0);
}

#[test]
fn mean_gaussian_series_zero_factor_gives_zero_columns() {
    // t = 1e-5 uses the series; the midpoint overflows x, so g == 0.
    let g = mean_grad(Gaussian, 0.0, 1e-205, &[1.0, 2.0, 1e200, 1e-200]);
    assert!(g.iter().all(|v| v.is_finite()), "{g:?}");
    assert_eq!(g, vec![1.0, 0.0, 0.0, 0.0]);
}
