mod support;

use serde_json::{json, Value};
use soilmotif_core::integrate::{
    integral_gl4_z, stock_fixed_depth_from_mass, stock_mass_space, stock_smooth_split,
    IntegrationError,
};
use soilmotif_core::mapping::{depth_to_mass, horizon_mass, MappingError};
use soilmotif_core::motif::{evaluate, Motif, MotifError};
use soilmotif_core::spline::{fit_equal_area_quad_gapped, fit_equal_area_quad_gapped_with_weights};
use soilmotif_core::{QuadCoeffs, SplineFidelity};

fn quad(c0: f32, c1: f32, c2: f32) -> QuadCoeffs {
    QuadCoeffs { c0, c1, c2 }
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap()
}

fn array(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}

fn coefficients(value: &Value) -> Vec<QuadCoeffs> {
    array(value)
        .iter()
        .map(|row| {
            let [c0, c1, c2] = array(row) else {
                panic!("expected three coefficients");
            };
            quad(number(c0) as f32, number(c1) as f32, number(c2) as f32)
        })
        .collect()
}

fn edges(value: &Value) -> Vec<f32> {
    array(value)
        .iter()
        .map(|edge| number(edge) as f32)
        .collect()
}

#[test]
fn replays_all_integration_goldens() {
    let document = support::load_golden("integrate");
    let cases = array(&document["cases"]);
    assert_eq!(cases.len(), 6);
    support::assert_golden_cases(&document, |name, expected, rtol, atol| {
        let case = cases.iter().find(|case| case["name"] == name).unwrap();
        let inputs = &case["inputs"];
        let actual = match case["function"].as_str().unwrap() {
            "stock_mass_space" => stock_mass_space(
                &coefficients(&inputs["segments_m"]),
                &edges(&inputs["bounds_m"]),
                number(&inputs["m_a"]),
                number(&inputs["m_b"]),
            ),
            "stock_fixed_depth_from_mass" => {
                let bounds_z: Vec<_> = array(&inputs["bounds_z"])
                    .iter()
                    .map(|pair| (number(&pair[0]), number(&pair[1])))
                    .collect();
                let dm: Vec<_> = array(&inputs["dm"]).iter().map(number).collect();
                stock_fixed_depth_from_mass(
                    &coefficients(&inputs["segments_m"]),
                    &edges(&inputs["bounds_m"]),
                    &bounds_z,
                    &dm,
                    number(&inputs["z_a"]),
                    number(&inputs["z_b"]),
                )
            }
            "integral_gl4_z" => integral_gl4_z(
                &coefficients(&inputs["soc_segments_z"]),
                &coefficients(&inputs["bd_segments_z"]),
                &coefficients(&inputs["rf_segments_z"]),
                &edges(&inputs["bounds_z"]),
                number(&inputs["z_a"]),
                number(&inputs["z_b"]),
            ),
            function => panic!("unknown integration golden function `{function}`"),
        }
        .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        let reference = number(expected);
        if reference == 0.0 {
            assert_eq!(actual, 0.0, "{name}");
        } else {
            // The JSON uses f64 coefficients; narrowing them to QuadCoeffs
            // shifted the nonzero stocks by at most 9.54e-9 Mg C/ha.
            let f32_allowance = 2e-8;
            support::assert_numeric_close(
                name,
                "stock",
                &json!(actual),
                expected,
                rtol,
                atol + f32_allowance,
            );
        }
    });
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs {expected} (tolerance {tolerance})"
    );
}

fn composite_gl3_stock(
    soc: Motif<'_>,
    bd: Motif<'_>,
    rf: Motif<'_>,
    lower: f64,
    upper: f64,
    subdivisions: usize,
) -> f64 {
    const NODES: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
    const WEIGHTS: [f64; 3] = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];
    let step = (upper - lower) / subdivisions as f64;
    let mut total = 0.0;
    for index in 0..subdivisions {
        let left = lower + index as f64 * step;
        let right = left + step;
        let half = 0.5 * (right - left);
        let midpoint = 0.5 * right + 0.5 * left;
        let mut sum = 0.0;
        for (node, weight) in NODES.into_iter().zip(WEIGHTS) {
            let z = midpoint + half * node;
            let fine_earth = (1.0 - evaluate(z, rf).unwrap()).clamp(0.0, 1.0);
            sum += weight * evaluate(z, soc).unwrap() * evaluate(z, bd).unwrap() * fine_earth;
        }
        total += half * sum;
    }
    0.1 * total
}

#[test]
fn smooth_motif_stock_splits_at_the_union_of_boundaries() {
    let soc = Motif {
        vals: &[10.0, 20.0, 8.0],
        bounds: &[2.0, 6.0],
        inv_sigma: &[0.08, 0.05],
    };
    let bd = Motif {
        vals: &[1.2, 1.4, 1.1],
        bounds: &[3.0, 7.0],
        inv_sigma: &[0.07, 0.03],
    };
    let rf = Motif {
        vals: &[0.05, 0.1, 0.2],
        bounds: &[1.0, 5.0],
        inv_sigma: &[0.04, 0.09],
    };
    let actual = stock_smooth_split(&soc, &bd, &rf, -1.0, 9.0).unwrap();
    let reference = composite_gl3_stock(soc, bd, rf, -1.0, 9.0, 4096);
    assert!(
        (actual - reference).abs() <= 1e-9 * reference.abs(),
        "{actual} vs {reference} (relative error {})",
        (actual - reference).abs() / reference.abs()
    );
    assert_eq!(stock_smooth_split(&soc, &bd, &rf, 9.0, -1.0), Ok(-actual));
    assert_eq!(stock_smooth_split(&soc, &bd, &rf, 3.0, 3.0), Ok(0.0));

    // Both intervals lie beyond every transition and still integrate the
    // motif's constant clamped tails rather than being clipped away.
    for (lower, upper) in [(-1000.0, -900.0), (900.0, 1000.0)] {
        let midpoint = 0.5 * lower + 0.5 * upper;
        let expected = 0.1
            * (upper - lower)
            * evaluate(midpoint, soc).unwrap()
            * evaluate(midpoint, bd).unwrap()
            * (1.0 - evaluate(midpoint, rf).unwrap()).clamp(0.0, 1.0);
        assert_close(
            stock_smooth_split(&soc, &bd, &rf, lower, upper).unwrap(),
            expected,
            1e-12,
        );
    }
}

#[test]
fn step_limit_motif_stock_matches_per_horizon_constant_stocks() {
    let bounds = [2.0, 6.0];
    let inv_sigma = [1e6, 1e6];
    let soc = Motif {
        vals: &[10.0, 20.0, 30.0],
        bounds: &bounds,
        inv_sigma: &inv_sigma,
    };
    let bd = Motif {
        vals: &[1.0, 1.2, 1.4],
        bounds: &bounds,
        inv_sigma: &inv_sigma,
    };
    let rf = Motif {
        vals: &[0.1, 0.2, 0.3],
        bounds: &bounds,
        inv_sigma: &inv_sigma,
    };
    let expected = 0.1
        * [2.0, 4.0, 2.0]
            .into_iter()
            .zip([10.0, 20.0, 30.0])
            .zip([1.0, 1.2, 1.4])
            .zip([0.1, 0.2, 0.3])
            .map(|(((width, soc), bd), rf)| width * soc * bd * (1.0 - rf))
            .sum::<f64>();
    let actual = stock_smooth_split(&soc, &bd, &rf, 0.0, 8.0).unwrap();
    assert_close(actual, expected, 1e-12);
}

#[test]
fn smooth_motif_stock_rejects_invalid_motifs_and_queries() {
    let good = Motif {
        vals: &[1.0],
        bounds: &[],
        inv_sigma: &[],
    };
    let invalid_dimensions = Motif {
        vals: &[1.0],
        bounds: &[0.0],
        inv_sigma: &[],
    };
    assert_eq!(
        stock_smooth_split(&invalid_dimensions, &good, &good, 0.0, 1.0),
        Err(IntegrationError::Motif(MotifError::InvalidDimensions))
    );
    assert_eq!(
        stock_smooth_split(&good, &good, &good, 0.0, f64::INFINITY),
        Err(IntegrationError::NonFiniteInput)
    );
}

#[test]
fn partial_queries_use_local_offsets_on_both_sides_of_a_knot() {
    let bounds = [0.0, 2.0, 6.0];
    let soc = [quad(2.0, 0.0, 1.0), quad(4.0, 1.0, 0.0)];
    let bd = [quad(1.0, 1.0, 0.0), quad(2.0, 0.5, 0.0)];
    let rf = [quad(0.0, 0.0, 0.0), quad(0.5, 0.0, 0.0)];

    // Local ranges are [0.5, 2] and [0, 3].
    let first_mass = |t: f64| 2.0 * t + t.powi(3) / 3.0;
    let second_mass = 4.0 * 3.0 + 9.0 / 2.0;
    let first_depth = |t: f64| 2.0 * t + t * t + t.powi(3) / 3.0 + t.powi(4) / 4.0;
    let second_depth = 4.0 * 3.0 + 9.0 + 27.0 / 12.0;
    assert_close(
        stock_mass_space(&soc, &bounds, 0.5, 5.0).unwrap(),
        0.1 * (first_mass(2.0) - first_mass(0.5) + second_mass),
        1e-14,
    );
    assert_close(
        integral_gl4_z(&soc, &bd, &rf, &bounds, 0.5, 5.0).unwrap(),
        0.1 * (first_depth(2.0) - first_depth(0.5) + second_depth),
        1e-14,
    );
}

#[test]
fn clips_fine_earth_at_each_gl4_node() {
    let soc = [quad(10.0, 0.0, 0.0)];
    let bd = [quad(1.0, 0.0, 0.0)];
    let rf = [quad(-0.25, 1.0, 0.0)];
    // For 1.25 - z, the four clipped values on [0, 2] are
    // [1, 0.25 + the inner node magnitude, 0, 0].
    let expected =
        0.347_854_845_137_453_85 + 0.652_145_154_862_546_1 * (0.25 + 0.339_981_043_584_856_26);
    assert_close(
        integral_gl4_z(&soc, &bd, &rf, &[0.0, 2.0], 0.0, 2.0).unwrap(),
        expected,
        1e-14,
    );
}

#[test]
fn fixed_depth_crosses_rock_and_independent_mass_knots() {
    let bounds_z = [
        (0.0, 10.0),
        (10.0, 20.0),
        (20.0, 30.0),
        (30.0, 40.0),
        (40.0, 50.0),
        (50.0, 60.0),
        (60.0, 60.0),
    ];
    let dm = [12.0, 12.0, 0.0, 15.0, 15.0, 15.0, 0.0];
    let segments = [quad(10.0, 0.0, 0.0), quad(20.0, 0.0, 0.0)];
    let bounds_m = [0.0, 33.0, 69.0];
    let stock = |a, b| stock_fixed_depth_from_mass(&segments, &bounds_m, &bounds_z, &dm, a, b);

    assert_eq!(stock(20.0, 30.0), Ok(0.0));
    assert_eq!(stock(21.0, 29.0), Ok(0.0));
    // 15 and 40 cm map to 18 and 39 g/cm², straddling the spline knot at 33.
    assert_close(stock(15.0, 40.0).unwrap(), 27.0, 1e-14);

    // The shallow bedrock and the surviving overlap would round away in f32.
    let sliver = 2.0_f64.powi(-30);
    let bedrock = 1.0 + sliver;
    let actual = stock_fixed_depth_from_mass(
        &segments[..1],
        &[0.0, 2.0],
        &[(0.0, bedrock)],
        &[bedrock],
        1.0,
        2.0,
    );
    assert_close(actual.unwrap(), sliver, 1e-14 * sliver);
}

#[test]
fn limits_queries_and_ignores_nonfinite_inactive_rows() {
    let inactive = quad(f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
    let soc = [inactive, quad(10.0, 0.0, 0.0), inactive, inactive];
    let bd = [inactive, quad(2.0, 0.0, 0.0), inactive, inactive];
    let rf = [inactive, quad(0.5, 0.0, 0.0), inactive, inactive];
    let bounds = [0.0, 0.0, 10.0, 10.0, 20.0];
    let bounds_z = [(0.0, 10.0), (10.0, 10.0)];
    let dm = [10.0, 0.0];

    for (a, b, expected) in [
        (-5.0, 2.0, 2.0),
        (8.0, 10.0, 2.0),
        (-5.0, -2.0, 0.0),
        (20.0, 25.0, 0.0),
        (5.0, 5.0, 0.0),
        (8.0, 2.0, 0.0),
    ] {
        for actual in [
            stock_mass_space(&soc, &bounds, a, b),
            stock_fixed_depth_from_mass(&soc, &bounds, &bounds_z, &dm, a, b),
            integral_gl4_z(&soc, &bd, &rf, &bounds, a, b),
        ] {
            assert_close(actual.unwrap(), expected, 1e-14 * expected);
        }
    }
    // Truncate a partially overlapping query at the true bedrock edge.
    assert_close(
        stock_mass_space(&soc[..3], &bounds[..4], 8.0, 30.0).unwrap(),
        2.0,
        1e-14,
    );
    assert_close(
        stock_fixed_depth_from_mass(&soc, &bounds, &bounds_z, &dm, 8.0, 30.0).unwrap(),
        2.0,
        1e-14,
    );
    assert_close(
        integral_gl4_z(&soc[..3], &bd[..3], &rf[..3], &bounds[..4], 8.0, 30.0).unwrap(),
        2.0,
        1e-14,
    );
}

#[test]
fn empty_and_all_rock_profiles_return_zero() {
    let soc = [quad(10.0, 0.0, 0.0)];
    let bd = [quad(2.0, 0.0, 0.0)];
    let rf = [quad(1.0, 0.0, 0.0)];
    for stock in [
        stock_mass_space(&[], &[0.0], -10.0, 20.0),
        stock_fixed_depth_from_mass(&[], &[0.0], &[], &[], -10.0, 20.0),
        integral_gl4_z(&[], &[], &[], &[0.0], -10.0, 20.0),
        stock_mass_space(&soc, &[0.0, 0.0], 0.0, 20.0),
        stock_fixed_depth_from_mass(&soc, &[0.0, 0.0], &[(0.0, 10.0)], &[0.0], 0.0, 20.0),
        integral_gl4_z(&soc, &bd, &rf, &[0.0, 10.0], 0.0, 20.0),
    ] {
        assert_eq!(stock, Ok(0.0));
    }
}

#[test]
fn rejects_invalid_inputs() {
    use IntegrationError::*;

    let good = [quad(1.0, 0.0, 0.0)];
    let bad = [quad(1.0, f32::NAN, 0.0)];
    let bounds = [0.0, 1.0];
    for (actual, error) in [
        (stock_mass_space(&[], &[], 0.0, 0.0), InvalidDimensions),
        (stock_mass_space(&good, &[0.0], 0.0, 0.0), InvalidDimensions),
        (
            stock_mass_space(&good, &[1.0, 0.0], 0.0, 0.0),
            InvalidGeometry,
        ),
        (
            stock_mass_space(&good, &[0.0, f32::INFINITY], 0.0, 0.0),
            NonFiniteInput,
        ),
        (
            stock_mass_space(&good, &bounds, f64::NAN, 1.0),
            NonFiniteInput,
        ),
        (stock_mass_space(&bad, &bounds, 0.0, 1.0), NonFiniteInput),
        (
            integral_gl4_z(&good, &good, &[], &bounds, 1.0, 0.0),
            InvalidDimensions,
        ),
        (
            integral_gl4_z(&good, &good, &good, &bounds, 0.0, f64::INFINITY),
            NonFiniteInput,
        ),
        (
            integral_gl4_z(&good, &bad, &good, &bounds, 0.0, 1.0),
            NonFiniteInput,
        ),
        (
            stock_fixed_depth_from_mass(&good, &bounds, &[(1.0, 2.0)], &[1.0], 0.0, 0.0),
            Mapping(MappingError::InvalidGeometry),
        ),
        (
            stock_fixed_depth_from_mass(&good, &bounds, &[(0.0, 1.0)], &[-1.0], 0.0, 1.0),
            Mapping(MappingError::InvalidMass),
        ),
        (
            stock_fixed_depth_from_mass(&good, &bounds, &[(0.0, 1.0)], &[1.0], 0.0, f64::NAN),
            Mapping(MappingError::NonFiniteInput),
        ),
    ] {
        assert_eq!(actual, Err(error));
    }
}

fn fit(
    domain: &[f32; 8],
    means: &[f32; 7],
    lambda: f32,
    weights: Option<&[f32; 7]>,
) -> ([QuadCoeffs; 7], [f32; 8]) {
    let mut segments = [QuadCoeffs::default(); 7];
    let mut edges = [0.0; 8];
    let tops = &domain[..7];
    let bottoms = &domain[1..];
    let count = match weights {
        Some(weights) => fit_equal_area_quad_gapped_with_weights::<7>(
            tops,
            bottoms,
            means,
            lambda,
            weights,
            &mut segments,
            &mut edges,
        ),
        None => fit_equal_area_quad_gapped::<7>(
            tops,
            bottoms,
            means,
            lambda,
            SplineFidelity::Unweighted,
            &mut segments,
            &mut edges,
        ),
    };
    assert_eq!(count, Ok(segments.len()));
    (segments, edges)
}

#[test]
fn figure_51_stock_drift_and_conservation() {
    // Match the reference fixture: aqp::jacobs2000 pedon 92-1, with
    // synthetic SOC, bulk density and rock-fragment means.
    let depth = [0.0, 18.0, 43.0, 79.0, 130.0, 153.0, 156.0, 213.0];
    let soc = [30.0, 20.0, 12.0, 8.0, 5.0, 4.0, 3.0];
    let bd = [1.10, 1.25, 1.35, 1.45, 1.55, 1.60, 1.65];
    let rf = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14];
    let bounds_z: [(f64, f64); 7] = core::array::from_fn(|i| (depth[i], depth[i + 1]));
    let dm: [f64; 7] =
        core::array::from_fn(|i| horizon_mass(depth[i], depth[i + 1], bd[i], rf[i]).unwrap());
    let observed = 0.1
        * dm.iter()
            .zip(soc)
            .map(|(mass, carbon)| mass * carbon)
            .sum::<f64>();
    assert_close(observed, 269.457, 1e-12);

    let depth_f32 = depth.map(|value| value as f32);
    let soc_f32 = soc.map(|value| value as f32);
    let (soc_z, bounds) = fit(&depth_f32, &soc_f32, 0.0, None);
    let (bd_z, _) = fit(&depth_f32, &bd.map(|value| value as f32), 0.0, None);
    let (rf_z, _) = fit(&depth_f32, &rf.map(|value| value as f32), 0.0, None);
    let from_depth = integral_gl4_z(&soc_z, &bd_z, &rf_z, &bounds, depth[0], depth[7]).unwrap();
    assert!(from_depth - observed < -0.5, "{from_depth} vs {observed}");

    let mass = depth.map(|z| depth_to_mass(z, &bounds_z, &dm).unwrap());
    let mass_f32 = mass.map(|value| value as f32);
    let weights = dm.map(|value| value as f32);
    for (label, lambda, weight, conserves) in [
        ("unweighted λ=0", 0.0, None, true),
        ("unweighted λ=0.1", 0.1, None, false),
        ("mass-weighted λ=0.1", 0.1, Some(&weights), true),
        ("mass-weighted λ=1", 1.0, Some(&weights), true),
    ] {
        let (segments, bounds) = fit(&mass_f32, &soc_f32, lambda, weight);
        let actual = stock_mass_space(&segments, &bounds, mass[0], mass[7]).unwrap();
        let drift = actual - observed;
        if conserves {
            // The public f32 knots and coefficients give relative residuals
            // of 3.99e-8 to 5.15e-8; G3 checks the underlying f64 fit separately.
            let relative_error = drift.abs() / observed;
            assert!(
                relative_error <= 1e-7,
                "{label}: drift {drift}, relative error {relative_error}"
            );
        } else {
            assert!(drift > 0.5, "{label}: {drift}");
        }
    }
}
