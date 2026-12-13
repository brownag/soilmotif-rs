mod support;

use serde_json::{json, Value};
use soilmotif_core::motif::{evaluate, integral, integral_split_gl3, Motif, MotifError};

// Python reference fixture behind both golden cases.
const SMOOTH: Motif<'static> = Motif {
    vals: &[2.0, 7.0, 3.0],
    bounds: &[4.0, 11.0],
    inv_sigma: &[0.4, 0.25],
};
// Steps encoded by the largest supported inverse width.
const STEP: Motif<'static> = Motif {
    vals: &[2.0, 7.0, 3.0],
    bounds: &[4.0, 10.0],
    inv_sigma: &[1e6, 1e6],
};

fn vector(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}

// Independent expectations built from std rather than the libm kernels.
fn logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs {expected} (tolerance {tolerance})"
    );
}

fn assert_relative(actual: f64, expected: f64, rtol: f64) {
    assert_close(actual, expected, rtol * expected.abs().max(1.0));
}

#[test]
fn replays_all_motif_golden_cases() {
    let document = support::load_golden("motif");
    assert_eq!(document["module"], "motif");
    let cases = document["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    support::assert_golden_cases(&document, |name, expected, rtol, atol| {
        let case = cases.iter().find(|case| case["name"] == name).unwrap();
        let inputs = &case["inputs"];
        let vals = vector(&inputs["vals"]);
        let bounds = vector(&inputs["bounds"]);
        let inv_sigma = vector(&inputs["inv_sigma"]);
        let motif = Motif {
            vals: &vals,
            bounds: &bounds,
            inv_sigma: &inv_sigma,
        };
        let actual = match case["function"].as_str().unwrap() {
            "evaluate" => json!(vector(&inputs["z"])
                .iter()
                .map(|&z| evaluate(z, motif).unwrap())
                .collect::<Vec<_>>()),
            "integral" => {
                json!(integral(number(&inputs["z0"]), number(&inputs["z1"]), motif).unwrap())
            }
            function => panic!("unknown motif golden function `{function}`"),
        };
        support::assert_numeric_close(name, "", &actual, expected, rtol, atol);
    });
}

#[test]
fn evaluates_single_values_and_points() {
    let constant = Motif {
        vals: &[1.0],
        bounds: &[],
        inv_sigma: &[],
    };
    assert_eq!(evaluate(2.0, constant), Ok(1.0));

    let motif = Motif {
        vals: &[2.0, 8.0],
        bounds: &[0.0],
        inv_sigma: &[0.5],
    };
    // The arguments ∓50 clamp to ∓20, leaving 2 + 6·σ(∓20) on either side.
    for (z, expected) in [
        (-100.0, 2.0 + 6.0 * logistic(-50.0)),
        (0.0, 5.0),
        (100.0, 2.0 + 6.0 * logistic(50.0)),
    ] {
        assert_close(evaluate(z, motif).unwrap(), expected, 1e-15);
    }
}

#[test]
fn large_inverse_width_approaches_step_means() {
    // The reference compares with the numpy default rtol of 1e-7; the clamped
    // tails leave measured offsets of up to 1.85e-8 from the step means.
    for (z, expected) in [
        (0.0, 2.0),
        (3.99, 2.0),
        (4.01, 7.0),
        (8.0, 7.0),
        (10.01, 3.0),
        (12.0, 3.0),
    ] {
        assert_close(
            evaluate(z, STEP).unwrap(),
            expected,
            1e-12 + 1e-7 * expected,
        );
    }
    // Both integrators approach the stepped stock 2·4 + 7·6 + 3·2. The
    // clamped sigmoid tails leave a measured deficit of 1.072e-7.
    for area in [
        integral(0.0, 12.0, STEP),
        integral_split_gl3(0.0, 12.0, STEP),
    ] {
        assert_close(area.unwrap(), 56.0, 1.1e-7);
    }
}

#[test]
fn exact_integral_matches_finely_subdivided_gl3() {
    let motif = Motif {
        vals: &[1.5, 5.0, 2.0],
        bounds: &[3.0, 8.0],
        inv_sigma: &[0.35, 0.25],
    };
    let (z0, z1) = (0.0, 11.0);
    // Every argument stays unclamped. Subdivide each boundary piece in the
    // test rather than adding a subdivision option to the implementation.
    let mut edges = vec![z0];
    edges.extend(motif.bounds.iter().copied().filter(|&z| z0 < z && z < z1));
    edges.push(z1);
    let mut numerical = 0.0;
    for piece in edges.windows(2) {
        let (left, right) = (piece[0], piece[1]);
        for step in 0..100 {
            let a = left + (right - left) * f64::from(step) / 100.0;
            let b = left + (right - left) * f64::from(step + 1) / 100.0;
            numerical += integral_split_gl3(a, b, motif).unwrap();
        }
    }
    let exact = integral(z0, z1, motif).unwrap();
    assert_relative(exact, numerical, 1e-9);
}

#[test]
fn clamp_tail_integrals_are_analytic() {
    let motif = Motif {
        vals: &[0.0, 1.0],
        bounds: &[2.0],
        inv_sigma: &[0.5],
    };
    let (lower, upper) = (2.0 - 40.0, 2.0 + 40.0);
    let low_rate = logistic(-20.0);
    let high_rate = logistic(20.0);

    // Entirely in each constant tail.
    assert_relative(
        integral(lower - 8.0, lower - 2.0, motif).unwrap(),
        low_rate * 6.0,
        1e-14,
    );
    assert_relative(
        integral(upper + 2.0, upper + 8.0, motif).unwrap(),
        high_rate * 6.0,
        1e-14,
    );
    // Crossing a clamp point combines the softplus section and linear tail.
    assert_relative(
        integral(upper - 4.0, upper + 6.0, motif).unwrap(),
        (softplus(20.0) - softplus(18.0) + high_rate * 3.0) / 0.5,
        1e-14,
    );
    // Crossing the other clamp point: six depths of tail are three in x-space.
    assert_relative(
        integral(lower - 6.0, lower + 4.0, motif).unwrap(),
        (softplus(-18.0) - softplus(-20.0) + low_rate * 3.0) / 0.5,
        1e-14,
    );
    // Crossing both clamp points spans the whole softplus zone and its tails.
    assert_relative(
        integral(lower - 6.0, upper + 6.0, motif).unwrap(),
        (softplus(20.0) - softplus(-20.0)) / 0.5 + 6.0 * (low_rate + high_rate),
        1e-14,
    );
    // Each tail is linear with exactly the slope the evaluator reports.
    for z in [lower - 8.0, upper + 2.0] {
        assert_relative(
            integral(z, z + 6.0, motif).unwrap(),
            6.0 * evaluate(z, motif).unwrap(),
            1e-14,
        );
    }
}

#[test]
fn extreme_depths_and_widths_stay_finite() {
    let motif = Motif {
        vals: &[1.0, 4.0, 2.0],
        bounds: &[0.0, 10.0],
        inv_sigma: &[1e6, 1e6],
    };
    // Far from both transitions the value is 1 + σ(∓20).
    for (z, rate) in [(-1e100, logistic(-20.0)), (1e100, logistic(20.0))] {
        assert_relative(evaluate(z, motif).unwrap(), 1.0 + rate, 1e-15);
    }
    for z in [-1e6, 1e6, -f64::MAX, f64::MAX] {
        assert!(evaluate(z, motif).unwrap().is_finite());
    }
    // The area is the stepped stock 1·10¹⁰⁰ + 4·10 + 2·(10¹⁰⁰ − 10), which
    // rounds to 3e100 at that magnitude.
    assert_relative(integral(-1e100, 1e100, motif).unwrap(), 3.0e100, 1e-14);
    assert_relative(
        integral_split_gl3(-1e100, 1e100, motif).unwrap(),
        3.0e100,
        1e-14,
    );

    // At the largest finite limits, a quarter-valued motif has the area
    // f64::MAX / 2, which the overflowing interval length must not turn
    // into an infinity or a NaN.
    let quarter = Motif {
        vals: &[0.25],
        bounds: &[],
        inv_sigma: &[],
    };
    let half_step = Motif {
        vals: &[0.0, 0.5],
        bounds: &[f64::MAX],
        inv_sigma: &[0.0],
    };
    for motif in [quarter, half_step] {
        assert_relative(
            integral(-f64::MAX, f64::MAX, motif).unwrap(),
            f64::MAX / 2.0,
            1e-15,
        );
        assert_relative(
            integral_split_gl3(-f64::MAX, f64::MAX, motif).unwrap(),
            f64::MAX / 2.0,
            1e-15,
        );
    }
    let jump = Motif {
        vals: &[0.0, 1.0],
        bounds: &[0.0],
        inv_sigma: &[1e6],
    };
    // The half step also holds where the offset from the boundary overflows.
    assert_eq!(evaluate(-f64::MAX, half_step), Ok(0.25));
    assert_eq!(evaluate(f64::MAX, half_step), Ok(0.25));

    // Here the sigmoid argument `(z - 0) * 1e6` overflows x-space. The
    // tails are exact slopes times depths, so the area stays finite where a
    // difference of two primitives would be infinite or `inf - inf`.
    let (low_rate, high_rate) = (logistic(-20.0), logistic(20.0));
    let half_max = f64::MAX / 2.0;
    for (z0, z1, depth, rate) in [
        (-f64::MAX, f64::MAX, f64::MAX, low_rate + high_rate),
        (-f64::MAX, -half_max, half_max, low_rate),
        (half_max, f64::MAX, half_max, high_rate),
    ] {
        assert_relative(integral(z0, z1, jump).unwrap(), rate * depth, 1e-15);
    }
}

#[test]
fn reversed_and_zero_length_intervals_keep_direction() {
    for (z0, z1) in [(0.0, 15.0), (-3.0, 20.0), (4.0, 4.5), (12.0, 3.0)] {
        let forward = integral(z0, z1, SMOOTH).unwrap();
        assert_eq!(integral(z1, z0, SMOOTH), Ok(-forward));
        let quadrature = integral_split_gl3(z0, z1, SMOOTH).unwrap();
        assert_eq!(integral_split_gl3(z1, z0, SMOOTH), Ok(-quadrature));
    }
    for z in [-5.0, 0.0, 4.0, 11.0, 15.0, 40.0] {
        assert_eq!(integral(z, z, SMOOTH), Ok(0.0));
        assert_eq!(integral_split_gl3(z, z, SMOOTH), Ok(0.0));
    }
    // An empty interval is exactly zero even when a value jump overflows.
    let huge = Motif {
        vals: &[-f64::MAX, f64::MAX],
        bounds: &[0.0],
        inv_sigma: &[1.0],
    };
    assert_eq!(integral(1.0, 1.0, huge), Ok(0.0));

    // A zero inverse width is the half step: half of each jump everywhere.
    let half_step = Motif {
        vals: &[0.0, 2.0],
        bounds: &[5.0],
        inv_sigma: &[0.0],
    };
    assert_eq!(evaluate(1.0, half_step), Ok(1.0));
    assert_eq!(evaluate(9.0, half_step), Ok(1.0));
    assert_eq!(integral(1.0, 3.0, half_step), Ok(2.0));
    assert_eq!(integral(3.0, 1.0, half_step), Ok(-2.0));
    assert_eq!(integral_split_gl3(1.0, 3.0, half_step), Ok(2.0));
}

#[test]
fn split_gl3_tracks_the_exact_integral() {
    // A constant is integrated exactly, in either direction.
    let constant = Motif {
        vals: &[3.5],
        bounds: &[],
        inv_sigma: &[],
    };
    assert_eq!(integral_split_gl3(-2.0, 5.0, constant), Ok(24.5));
    assert_eq!(integral_split_gl3(5.0, -2.0, constant), Ok(-24.5));

    // Splitting at the boundaries keeps three-point quadrature close to the
    // exact integral; the measured relative gaps are 1.193e-5 and 2.488e-6.
    assert_relative(
        integral_split_gl3(0.0, 15.0, SMOOTH).unwrap(),
        integral(0.0, 15.0, SMOOTH).unwrap(),
        1.2e-5,
    );
    assert_relative(
        integral_split_gl3(-3.0, 20.0, SMOOTH).unwrap(),
        integral(-3.0, 20.0, SMOOTH).unwrap(),
        2.5e-6,
    );

    // Repeated boundaries only add empty pieces; the measured relative gap
    // over [-1, 9] is 8.27e-5.
    let repeated = Motif {
        vals: &[1.0, 2.0, 4.0],
        bounds: &[3.0, 3.0],
        inv_sigma: &[0.8, 0.0],
    };
    assert_eq!(integral_split_gl3(0.0, 6.0, repeated), Ok(15.0));
    assert_relative(
        integral_split_gl3(-1.0, 9.0, repeated).unwrap(),
        integral(-1.0, 9.0, repeated).unwrap(),
        8.3e-5,
    );
}

#[test]
fn rejects_invalid_parameters_and_queries() {
    use MotifError::*;

    let valid = Motif {
        vals: &[1.0, 2.0],
        bounds: &[0.0],
        inv_sigma: &[1.0],
    };
    let stepped = Motif {
        vals: &[1.0, 2.0, 3.0],
        bounds: &[0.0, 1.0],
        inv_sigma: &[1.0, 1.0],
    };
    for (motif, error) in [
        (
            Motif {
                vals: &[],
                bounds: &[],
                inv_sigma: &[],
            },
            InvalidDimensions,
        ),
        (
            Motif {
                inv_sigma: &[],
                ..valid
            },
            InvalidDimensions,
        ),
        (
            Motif {
                bounds: &[],
                ..valid
            },
            InvalidDimensions,
        ),
        (
            Motif {
                vals: &[1.0],
                ..valid
            },
            InvalidDimensions,
        ),
        (
            Motif {
                inv_sigma: &[1.0],
                ..stepped
            },
            InvalidDimensions,
        ),
        (
            Motif {
                vals: &[1.0, f64::NAN],
                ..valid
            },
            NonFiniteInput,
        ),
        (
            Motif {
                bounds: &[f64::INFINITY],
                ..valid
            },
            NonFiniteInput,
        ),
        (
            Motif {
                inv_sigma: &[f64::NEG_INFINITY],
                ..valid
            },
            NonFiniteInput,
        ),
        (
            Motif {
                inv_sigma: &[-0.1],
                ..valid
            },
            InvalidWidth,
        ),
        (
            Motif {
                bounds: &[1.0, 0.0],
                ..stepped
            },
            InvalidGeometry,
        ),
    ] {
        assert_eq!(evaluate(0.0, motif), Err(error), "{motif:?}");
        assert_eq!(integral(0.0, 1.0, motif), Err(error), "{motif:?}");
        assert_eq!(integral_split_gl3(0.0, 1.0, motif), Err(error), "{motif:?}");
    }
    for query in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(evaluate(query, valid), Err(NonFiniteQuery));
        assert_eq!(integral(query, 1.0, valid), Err(NonFiniteQuery));
        assert_eq!(integral(0.0, query, valid), Err(NonFiniteQuery));
        assert_eq!(integral_split_gl3(query, 1.0, valid), Err(NonFiniteQuery));
        assert_eq!(integral_split_gl3(0.0, query, valid), Err(NonFiniteQuery));
    }
    // A negative zero width is the same half step as a positive zero.
    let negative_zero = Motif {
        inv_sigma: &[-0.0],
        ..valid
    };
    assert_eq!(evaluate(0.0, negative_zero), Ok(1.5));
}
