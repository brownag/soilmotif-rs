mod support;

use serde_json::{json, Value};
use soilmotif_core::spline::{
    evaluate, fit_equal_area_quad_gapped as fit,
    fit_equal_area_quad_gapped_with_weights as fit_with_weights, SoilMotifError,
};
use soilmotif_core::{ClampPolicy, QuadCoeffs, SplineFidelity};
use support::{assert_numeric_close, load_golden};

const TOPS: [f32; 3] = [0.0, 4.0, 10.0];
const BOTTOMS: [f32; 3] = [2.0, 8.0, 16.0];
const MEANS: [f32; 3] = [3.0, 7.0, 2.0];
// Allow for f32 inputs and stored coefficients, scaled by the terms before
// cancellation in a value, mean, or derivative. The f64 fit has its own bound.
const STORAGE_EPS: f64 = 8.0 * f32::EPSILON as f64;

fn vector(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn assert_stored(case: &Value, field: &str, actual: f64, expected: &Value, scale: f64) {
    let scale = scale.max(1.0).max(expected.as_f64().unwrap().abs());
    assert_numeric_close(
        case["name"].as_str().unwrap(),
        field,
        &json!(actual),
        expected,
        case["rtol"].as_f64().unwrap(),
        case["atol"].as_f64().unwrap() + STORAGE_EPS * scale,
    );
}

fn contributions(segment: QuadCoeffs, offset: f64) -> [f64; 3] {
    [
        f64::from(segment.c0),
        f64::from(segment.c1) * offset,
        f64::from(segment.c2) * offset * offset,
    ]
}

fn magnitude(terms: [f64; 3]) -> f64 {
    terms.into_iter().map(f64::abs).sum()
}

fn mean_terms(segment: QuadCoeffs, top: f32, bottom: f32) -> [f64; 3] {
    let [c0, linear, quadratic] = contributions(segment, f64::from(bottom) - f64::from(top));
    [c0, linear / 2.0, quadratic / 3.0]
}

fn assert_sampled_means(
    case: &Value,
    field: &str,
    segments: &[QuadCoeffs],
    bounds: &[f32],
    tops: &[f32],
    bottoms: &[f32],
) {
    let expected = case["expected"][field].as_array().unwrap();
    assert_eq!(expected.len(), tops.len());
    for (i, (&top, &bottom)) in tops.iter().zip(bottoms).enumerate() {
        let row = bounds.iter().position(|&edge| edge == top).unwrap();
        assert_eq!(bounds[row + 1], bottom, "{}", case["name"]);
        let terms = mean_terms(segments[row], top, bottom);
        assert_stored(
            case,
            &format!("{field}[{i}]"),
            terms.into_iter().sum(),
            &expected[i],
            magnitude(terms),
        );
    }
}

#[test]
fn replays_all_spline_golden_cases() {
    let golden = load_golden("spline");
    let cases = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    for case in cases {
        let input = &case["inputs"];
        let tops = vector(&input["tops"]);
        let bottoms = vector(&input["bottoms"]);
        let means = vector(&input["means"]);
        let lambda = input["lam"].as_f64().unwrap() as f32;
        let mut segments = [QuadCoeffs::default(); 5];
        let mut bounds = [0.0; 6];
        let count = match input["fidelity"].as_str().unwrap() {
            "unweighted" => {
                assert!(input["weights"].is_null());
                fit::<3>(
                    &tops,
                    &bottoms,
                    &means,
                    lambda,
                    SplineFidelity::Unweighted,
                    &mut segments,
                    &mut bounds,
                )
                .unwrap()
            }
            "mass_weighted" => {
                let weights = vector(&input["weights"]);
                let count = fit_with_weights::<3>(
                    &tops,
                    &bottoms,
                    &means,
                    lambda,
                    &weights,
                    &mut segments,
                    &mut bounds,
                )
                .unwrap();
                let mut width_segments = [QuadCoeffs::default(); 5];
                let mut width_bounds = [0.0; 6];
                assert_eq!(
                    fit::<3>(
                        &tops,
                        &bottoms,
                        &means,
                        lambda,
                        SplineFidelity::MassWeighted,
                        &mut width_segments,
                        &mut width_bounds,
                    ),
                    Ok(count)
                );
                assert_eq!(segments, width_segments);
                assert_eq!(bounds, width_bounds);
                count
            }
            mode => panic!("{}: unknown fidelity {mode}", case["name"]),
        };

        let name = case["name"].as_str().unwrap();
        let expected = &case["expected"];
        let coefficients = expected["segments"].as_array().unwrap();
        assert_eq!(count, coefficients.len(), "{name}");
        assert_numeric_close(
            name,
            "bounds",
            &json!(&bounds[..=count]),
            &expected["bounds"],
            0.0,
            0.0,
        );
        for (i, (actual, expected)) in segments[..count].iter().zip(coefficients).enumerate() {
            for (j, actual) in [actual.c0, actual.c1, actual.c2].into_iter().enumerate() {
                assert_stored(
                    case,
                    &format!("segments[{i}][{j}]"),
                    f64::from(actual),
                    &expected[j],
                    1.0,
                );
            }
        }
        assert_sampled_means(
            case,
            "smoothed_means",
            &segments[..count],
            &bounds[..=count],
            &tops,
            &bottoms,
        );
    }
}

#[test]
fn explicit_weights_differing_from_widths_are_used() {
    let mut segments = [QuadCoeffs::default(); 5];
    let mut bounds = [0.0; 6];
    assert_eq!(
        fit_with_weights::<3>(
            &TOPS,
            &BOTTOMS,
            &MEANS,
            0.1,
            &[1.0, 3.0, 8.0],
            &mut segments,
            &mut bounds
        ),
        Ok(5)
    );
    // Python reference fit with [1, 3, 8], rather than coordinate widths [2, 4, 6].
    let case = json!({
        "name": "weights_distinct_from_widths",
        "rtol": 0.0,
        "atol": 0.0,
        "expected": { "smoothed_means": [3.907665269703934, 6.34378802217115, 2.132621332972827] }
    });
    assert_sampled_means(&case, "smoothed_means", &segments, &bounds, &TOPS, &BOTTOMS);
}

#[test]
fn replays_all_py_mpspline_parity_cases() {
    let golden = load_golden("mpspline_parity");
    let cases = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    for case in cases {
        let horizons = case["inputs"]["horizons"].as_array().unwrap();
        let column = |field: &str| -> Vec<f32> {
            horizons
                .iter()
                .map(|row| row[field].as_f64().unwrap() as f32)
                .collect()
        };
        let tops = column("top_cm");
        let bottoms = column("bottom_cm");
        let means = column("mean");
        let lambda = case["inputs"]["lam"].as_f64().unwrap() as f32;
        let mut segments = vec![QuadCoeffs::default(); horizons.len()];
        let mut bounds = vec![0.0; horizons.len() + 1];
        assert_eq!(
            fit::<7>(
                &tops,
                &bottoms,
                &means,
                lambda,
                SplineFidelity::Unweighted,
                &mut segments,
                &mut bounds
            ),
            Ok(horizons.len()),
            "{}",
            case["name"]
        );
        assert_sampled_means(
            case,
            "fitted_horizon_means",
            &segments,
            &bounds,
            &tops,
            &bottoms,
        );

        let expected = &case["expected"];
        let depths = expected["midpoint_depths_cm"].as_array().unwrap();
        let predictions = expected["predictions_at_midpoints"].as_array().unwrap();
        assert_eq!(depths.len(), predictions.len());
        for (i, (depth, expected_value)) in depths.iter().zip(predictions).enumerate() {
            let depth = depth.as_f64().unwrap();
            let active = tops
                .iter()
                .rposition(|&top| f64::from(top) <= depth)
                .unwrap();
            let terms = contributions(segments[active], depth - f64::from(tops[active]));
            let actual = evaluate(&segments, &bounds, depth, ClampPolicy::None).unwrap();
            assert_stored(
                case,
                &format!("predictions_at_midpoints[{i}]"),
                actual,
                expected_value,
                magnitude(terms),
            );
        }
    }
}

#[test]
fn joins_are_continuous_and_end_slopes_are_natural() {
    for fidelity in [SplineFidelity::Unweighted, SplineFidelity::MassWeighted] {
        for (tops, expected_count) in [(TOPS, 5), ([0.0, 2.0, 8.0], 3)] {
            let mut segments = [QuadCoeffs::default(); 5];
            let mut bounds = [0.0; 6];
            let count = fit::<3>(
                &tops,
                &BOTTOMS,
                &MEANS,
                0.1,
                fidelity,
                &mut segments,
                &mut bounds,
            )
            .unwrap();
            assert_eq!(count, expected_count);
            assert_eq!(segments[0].c1, 0.0);
            for i in 0..count {
                let segment = segments[i];
                let width = f64::from(bounds[i + 1]) - f64::from(bounds[i]);
                let terms = contributions(segment, width);
                let linear = f64::from(segment.c1);
                let curve = 2.0 * f64::from(segment.c2) * width;
                if !tops.contains(&bounds[i]) {
                    assert_eq!(segment.c2, 0.0);
                }
                let next_slope = if i + 1 < count {
                    let right = segments[i + 1];
                    let value_scale =
                        magnitude(terms).max(1.0) + f64::from(right.c0).abs().max(1.0);
                    assert!(
                        (terms.into_iter().sum::<f64>() - f64::from(right.c0)).abs()
                            <= STORAGE_EPS * value_scale
                    );
                    f64::from(right.c1)
                } else {
                    0.0
                };
                let slope_scale = (linear.abs() + curve.abs()).max(1.0) + next_slope.abs().max(1.0);
                assert!((linear + curve - next_slope).abs() <= STORAGE_EPS * slope_scale);
            }
        }
    }
}

#[test]
fn evaluation_uses_closed_domain_right_knots_and_optional_clipping() {
    let mut segments = [QuadCoeffs::default(); 1];
    let mut bounds = [0.0; 2];
    assert_eq!(
        fit::<1>(
            &[2.0],
            &[8.0],
            &[4.0],
            0.1,
            SplineFidelity::MassWeighted,
            &mut segments,
            &mut bounds
        ),
        Ok(1)
    );
    let fitted = segments;
    let at = |query, clamp| evaluate(&segments, &bounds, query, clamp);
    for query in [2.0, 8.0] {
        assert_eq!(at(query, ClampPolicy::None), Ok(4.0));
        for (vlow, vhigh, expected) in [(5.0, 6.0, 5.0), (2.0, 3.0, 3.0), (2.0, 2.0, 2.0)] {
            assert_eq!(
                at(query, ClampPolicy::ClampEval { vlow, vhigh }),
                Ok(expected)
            );
        }
    }
    assert_eq!(segments, fitted);
    for query in [1.0, 9.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            at(query, ClampPolicy::None),
            Err(SoilMotifError::InvalidCoordinate)
        );
    }
    for (vlow, vhigh) in [(5.0, 4.0), (f32::NAN, 1.0), (0.0, f32::INFINITY)] {
        assert_eq!(
            at(3.0, ClampPolicy::ClampEval { vlow, vhigh }),
            Err(SoilMotifError::InvalidClampBounds)
        );
    }
    assert_eq!(
        evaluate(&segments, &[], 3.0, ClampPolicy::None),
        Err(SoilMotifError::InvalidDimensions)
    );
    assert_eq!(
        evaluate(&segments, &[2.0, 2.0], 2.0, ClampPolicy::None),
        Err(SoilMotifError::InvalidGeometry)
    );
    assert_eq!(
        evaluate(&segments, &[2.0, f32::INFINITY], 2.0, ClampPolicy::None),
        Err(SoilMotifError::NonFiniteInput)
    );

    let right = QuadCoeffs {
        c0: 12.0,
        c1: 2.0,
        c2: 1.0,
    };
    for (query, expected) in [(8.0, 12.0), (10.0, 20.0)] {
        assert_eq!(
            evaluate(
                &[segments[0], right],
                &[2.0, 8.0, 10.0],
                query,
                ClampPolicy::None
            ),
            Ok(expected)
        );
    }
}

const SENTINEL: QuadCoeffs = QuadCoeffs {
    c0: 100.0,
    c1: 200.0,
    c2: 300.0,
};

#[test]
fn fitting_errors_leave_both_output_slices_untouched() {
    use SoilMotifError::*;

    let mut segments = [SENTINEL; 6];
    let mut bounds = [-10.0; 7];
    let tests: &[(&[f32], &[f32], &[f32], f32, SoilMotifError)] = &[
        (&[], &[], &[], 0.0, InvalidDimensions),
        (&TOPS, &BOTTOMS[..2], &MEANS, 0.0, InvalidDimensions),
        (&TOPS, &BOTTOMS, &MEANS[..2], 0.0, InvalidDimensions),
        (&TOPS, &[0.0, 8.0, 16.0], &MEANS, 0.0, InvalidGeometry),
        (&TOPS, &[5.0, 8.0, 16.0], &MEANS, 0.0, InvalidGeometry),
        (
            &[f32::NAN, 4.0, 10.0],
            &BOTTOMS,
            &MEANS,
            0.0,
            NonFiniteInput,
        ),
        (
            &TOPS,
            &[2.0, 8.0, f32::INFINITY],
            &MEANS,
            0.0,
            NonFiniteInput,
        ),
        (&TOPS, &BOTTOMS, &[3.0, f32::NAN, 2.0], 0.0, NonFiniteInput),
        (&TOPS, &BOTTOMS, &MEANS, -1.0, InvalidLambda),
        (&TOPS, &BOTTOMS, &MEANS, f32::INFINITY, InvalidLambda),
    ];
    for &(tops, bottoms, means, lambda, error) in tests {
        assert_eq!(
            fit::<3>(
                tops,
                bottoms,
                means,
                lambda,
                SplineFidelity::Unweighted,
                &mut segments,
                &mut bounds
            ),
            Err(error)
        );
        assert_eq!(segments, [SENTINEL; 6]);
        assert_eq!(bounds, [-10.0; 7]);
    }
    for weights in [
        &[1.0, 2.0][..],
        &[1.0, 2.0, 0.0],
        &[1.0, -2.0, 3.0],
        &[1.0, f32::NAN, 3.0],
    ] {
        assert_eq!(
            fit_with_weights::<3>(
                &TOPS,
                &BOTTOMS,
                &MEANS,
                0.1,
                weights,
                &mut segments,
                &mut bounds
            ),
            Err(InvalidWeights)
        );
        assert_eq!(segments, [SENTINEL; 6]);
        assert_eq!(bounds, [-10.0; 7]);
    }
    assert_eq!(
        fit::<2>(
            &TOPS,
            &BOTTOMS,
            &MEANS,
            0.0,
            SplineFidelity::Unweighted,
            &mut segments,
            &mut bounds
        ),
        Err(HorizonCapacityExceeded)
    );
    assert_eq!(segments, [SENTINEL; 6]);
    assert_eq!(bounds, [-10.0; 7]);
    assert_eq!(
        fit::<0>(
            &[0.0],
            &[1.0],
            &[1.0],
            0.0,
            SplineFidelity::Unweighted,
            &mut segments,
            &mut bounds
        ),
        Err(HorizonCapacityExceeded)
    );
    assert_eq!(segments, [SENTINEL; 6]);
    assert_eq!(bounds, [-10.0; 7]);
    for (segment_capacity, bound_capacity) in [(4, 6), (5, 5)] {
        assert_eq!(
            fit::<3>(
                &TOPS,
                &BOTTOMS,
                &MEANS,
                0.0,
                SplineFidelity::Unweighted,
                &mut segments[..segment_capacity],
                &mut bounds[..bound_capacity]
            ),
            Err(OutputCapacityExceeded)
        );
        assert_eq!(segments, [SENTINEL; 6]);
        assert_eq!(bounds, [-10.0; 7]);
    }
    // Only the last segment overflows f32, so partial emission would be visible.
    let last_bottom = f32::from_bits(2.0_f32.to_bits() + 1);
    assert_eq!(
        fit::<3>(
            &[0.0, 1.0, 2.0],
            &[1.0, 2.0, last_bottom],
            &[0.0, 0.0, 1e36],
            0.0,
            SplineFidelity::Unweighted,
            &mut segments,
            &mut bounds
        ),
        Err(NonFiniteFit)
    );
    assert_eq!(segments, [SENTINEL; 6]);
    assert_eq!(bounds, [-10.0; 7]);
}

#[test]
fn successful_fits_write_only_the_populated_prefixes() {
    let mut segments = [SENTINEL; 6];
    let mut bounds = [-10.0; 7];
    assert_eq!(
        fit::<3>(
            &TOPS,
            &BOTTOMS,
            &MEANS,
            0.0,
            SplineFidelity::Unweighted,
            &mut segments,
            &mut bounds
        ),
        Ok(5)
    );
    assert_eq!(&bounds, &[0.0, 2.0, 4.0, 8.0, 10.0, 16.0, -10.0]);
    assert_eq!(segments[5], SENTINEL);
    let mut exact_segments = [SENTINEL; 5];
    let mut exact_bounds = [-10.0; 6];
    assert_eq!(
        fit::<3>(
            &TOPS,
            &BOTTOMS,
            &MEANS,
            0.0,
            SplineFidelity::Unweighted,
            &mut exact_segments,
            &mut exact_bounds
        ),
        Ok(5)
    );
    assert_eq!(exact_segments, segments[..5]);
    assert_eq!(exact_bounds, bounds[..6]);
}
