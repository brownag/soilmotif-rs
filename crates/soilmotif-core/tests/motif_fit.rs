use soilmotif_core::motif::{evaluate, integral, Motif, MotifError};
use soilmotif_core::motif_fit::{
    fit_depth_points, fit_horizon_means, fit_motif_1d, MotifFitOptions, MotifFitReport,
    MotifObservations, MotifParams,
};

const OBSERVATION_COUNT: usize = 16;
const DEPTH_POINT_COUNT: usize = 33;
const TRUE_VALUES: [f64; 3] = [5.0, 20.0, 8.0];
const TRUE_BOUNDS: [f64; 2] = [2.4, 5.6];
const TRUE_INV_SIGMA: [f64; 2] = [2.0, 1.5];

fn observations() -> (
    [f64; OBSERVATION_COUNT],
    [f64; OBSERVATION_COUNT],
    [f64; OBSERVATION_COUNT],
) {
    let mut tops = [0.0; OBSERVATION_COUNT];
    let mut bottoms = [0.0; OBSERVATION_COUNT];
    let mut means = [0.0; OBSERVATION_COUNT];
    for index in 0..OBSERVATION_COUNT {
        tops[index] = index as f64 * 0.5;
        bottoms[index] = tops[index] + 0.5;
        means[index] = integral(
            tops[index],
            bottoms[index],
            Motif {
                vals: &TRUE_VALUES,
                bounds: &TRUE_BOUNDS,
                inv_sigma: &TRUE_INV_SIGMA,
            },
        )
        .unwrap()
            / 0.5;
    }
    (tops, bottoms, means)
}

fn depth_point_observations() -> ([f64; DEPTH_POINT_COUNT], [f64; DEPTH_POINT_COUNT]) {
    let mut z = [0.0; DEPTH_POINT_COUNT];
    let mut values = [0.0; DEPTH_POINT_COUNT];
    let motif = Motif {
        vals: &TRUE_VALUES,
        bounds: &TRUE_BOUNDS,
        inv_sigma: &TRUE_INV_SIGMA,
    };
    for index in 0..DEPTH_POINT_COUNT {
        z[index] = index as f64 * 0.25;
        values[index] = evaluate(z[index], motif).unwrap();
    }
    (z, values)
}

fn options(fix_geometry: bool) -> MotifFitOptions {
    MotifFitOptions {
        fix_geometry,
        max_iterations: 200,
        rel_tolerance: 1e-12,
    }
}

fn initial_params() -> MotifParams<3> {
    MotifParams {
        values: [4.5, 19.0, 8.5],
        bounds: [2.35, 5.65, f64::NAN],
        inv_sigma: [1.8, 1.3, f64::NAN],
        len: 3,
    }
}

fn cost(params: &MotifParams<3>, tops: &[f64], bottoms: &[f64], means: &[f64]) -> f64 {
    let motif = Motif {
        vals: &params.values[..params.len],
        bounds: &params.bounds[..params.len - 1],
        inv_sigma: &params.inv_sigma[..params.len - 1],
    };
    tops.iter()
        .zip(bottoms)
        .zip(means)
        .map(|((&top, &bottom), &mean)| {
            let residual = integral(top, bottom, motif).unwrap() / (bottom - top) - mean;
            residual * residual
        })
        .sum()
}

fn depth_point_cost(params: &MotifParams<3>, z: &[f64], values: &[f64]) -> f64 {
    let motif = Motif {
        vals: &params.values[..params.len],
        bounds: &params.bounds[..params.len - 1],
        inv_sigma: &params.inv_sigma[..params.len - 1],
    };
    z.iter()
        .zip(values)
        .map(|(&depth, &observed)| {
            let residual = evaluate(depth, motif).unwrap() - observed;
            residual * residual
        })
        .sum()
}

fn scaled_depth_point_jacobian_rank(z: &[f64]) -> usize {
    const PARAMETER_COUNT: usize = 7;
    let parameters = [
        TRUE_VALUES[0],
        TRUE_VALUES[1],
        TRUE_VALUES[2],
        TRUE_BOUNDS[0],
        TRUE_BOUNDS[1],
        TRUE_INV_SIGMA[0],
        TRUE_INV_SIGMA[1],
    ];
    let mut jacobian = [[0.0; PARAMETER_COUNT]; DEPTH_POINT_COUNT];

    for parameter in 0..PARAMETER_COUNT {
        let step = 1e-5 * parameters[parameter].abs().max(1.0);
        let mut plus = parameters;
        let mut minus = parameters;
        plus[parameter] += step;
        minus[parameter] -= step;
        let plus_values = [plus[0], plus[1], plus[2]];
        let plus_bounds = [plus[3], plus[4]];
        let plus_widths = [plus[5], plus[6]];
        let minus_values = [minus[0], minus[1], minus[2]];
        let minus_bounds = [minus[3], minus[4]];
        let minus_widths = [minus[5], minus[6]];
        for row in 0..z.len() {
            let plus_value = evaluate(
                z[row],
                Motif {
                    vals: &plus_values,
                    bounds: &plus_bounds,
                    inv_sigma: &plus_widths,
                },
            )
            .unwrap();
            let minus_value = evaluate(
                z[row],
                Motif {
                    vals: &minus_values,
                    bounds: &minus_bounds,
                    inv_sigma: &minus_widths,
                },
            )
            .unwrap();
            jacobian[row][parameter] =
                (plus_value - minus_value) / (2.0 * step) * parameters[parameter].abs().max(1.0);
        }
    }

    let mut rank = 0;
    for column in 0..PARAMETER_COUNT {
        let mut pivot = rank;
        for row in rank + 1..z.len() {
            if jacobian[row][column].abs() > jacobian[pivot][column].abs() {
                pivot = row;
            }
        }
        let scale = jacobian
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        if jacobian[pivot][column].abs() <= 1e-10 * scale {
            continue;
        }
        jacobian.swap(rank, pivot);
        let divisor = jacobian[rank][column];
        for entry in column..PARAMETER_COUNT {
            jacobian[rank][entry] /= divisor;
        }
        for row in rank + 1..z.len() {
            let factor = jacobian[row][column];
            for entry in column..PARAMETER_COUNT {
                jacobian[row][entry] -= factor * jacobian[rank][entry];
            }
        }
        rank += 1;
    }
    rank
}

fn assert_params_unchanged(actual: &MotifParams<3>, expected: &MotifParams<3>) {
    assert_eq!(
        actual.values.map(f64::to_bits),
        expected.values.map(f64::to_bits)
    );
    assert_eq!(
        actual.bounds.map(f64::to_bits),
        expected.bounds.map(f64::to_bits)
    );
    assert_eq!(
        actual.inv_sigma.map(f64::to_bits),
        expected.inv_sigma.map(f64::to_bits)
    );
    assert_eq!(actual.len, expected.len);
}

fn scaled_jacobian_rank() -> usize {
    const PARAMETER_COUNT: usize = 7;
    let (tops, bottoms, _) = observations();
    let parameters = [
        TRUE_VALUES[0],
        TRUE_VALUES[1],
        TRUE_VALUES[2],
        TRUE_BOUNDS[0],
        TRUE_BOUNDS[1],
        TRUE_INV_SIGMA[0],
        TRUE_INV_SIGMA[1],
    ];
    let mut jacobian = [[0.0; PARAMETER_COUNT]; OBSERVATION_COUNT];

    for parameter in 0..PARAMETER_COUNT {
        let step = 1e-5 * parameters[parameter].abs().max(1.0);
        let mut plus = parameters;
        let mut minus = parameters;
        plus[parameter] += step;
        minus[parameter] -= step;
        let plus_values = [plus[0], plus[1], plus[2]];
        let plus_bounds = [plus[3], plus[4]];
        let plus_widths = [plus[5], plus[6]];
        let minus_values = [minus[0], minus[1], minus[2]];
        let minus_bounds = [minus[3], minus[4]];
        let minus_widths = [minus[5], minus[6]];
        for row in 0..OBSERVATION_COUNT {
            let plus_mean = integral(
                tops[row],
                bottoms[row],
                Motif {
                    vals: &plus_values,
                    bounds: &plus_bounds,
                    inv_sigma: &plus_widths,
                },
            )
            .unwrap()
                / (bottoms[row] - tops[row]);
            let minus_mean = integral(
                tops[row],
                bottoms[row],
                Motif {
                    vals: &minus_values,
                    bounds: &minus_bounds,
                    inv_sigma: &minus_widths,
                },
            )
            .unwrap()
                / (bottoms[row] - tops[row]);
            jacobian[row][parameter] =
                (plus_mean - minus_mean) / (2.0 * step) * parameters[parameter].abs().max(1.0);
        }
    }

    let mut rank = 0;
    for column in 0..PARAMETER_COUNT {
        let mut pivot = rank;
        for row in rank + 1..OBSERVATION_COUNT {
            if jacobian[row][column].abs() > jacobian[pivot][column].abs() {
                pivot = row;
            }
        }
        let scale = jacobian
            .iter()
            .flat_map(|row| row.iter())
            .fold(0.0_f64, |largest, value| largest.max(value.abs()));
        if jacobian[pivot][column].abs() <= 1e-10 * scale {
            continue;
        }
        jacobian.swap(rank, pivot);
        let divisor = jacobian[rank][column];
        for entry in column..PARAMETER_COUNT {
            jacobian[rank][entry] /= divisor;
        }
        for row in rank + 1..OBSERVATION_COUNT {
            let factor = jacobian[row][column];
            for entry in column..PARAMETER_COUNT {
                jacobian[row][entry] -= factor * jacobian[rank][entry];
            }
        }
        rank += 1;
    }
    rank
}

#[test]
fn fixed_geometry_recovers_values_and_ignores_padding() {
    let (tops, bottoms, means) = observations();
    let mut params = MotifParams {
        values: [0.0, 0.0, 0.0],
        bounds: [TRUE_BOUNDS[0], TRUE_BOUNDS[1], f64::NAN],
        inv_sigma: [TRUE_INV_SIGMA[0], TRUE_INV_SIGMA[1], f64::NAN],
        len: 3,
    };

    let report = fit_horizon_means(&mut params, &tops, &bottoms, &means, options(true)).unwrap();

    assert!(matches!(report, MotifFitReport::Converged { .. }));
    for index in 0..3 {
        assert!(
            (params.values[index] - TRUE_VALUES[index]).abs() <= 1e-8,
            "value {index}: {} vs {}",
            params.values[index],
            TRUE_VALUES[index]
        );
    }
    assert!(params.values[2].is_finite());
    assert!(params.bounds[2].is_nan());
    assert!(params.inv_sigma[2].is_nan());
}

#[test]
fn full_geometry_fixture_is_identifiable_and_recovers_parameters() {
    let (tops, bottoms, means) = observations();
    assert_eq!(scaled_jacobian_rank(), 7);
    let mut params = initial_params();

    let report = fit_horizon_means(&mut params, &tops, &bottoms, &means, options(false)).unwrap();

    let MotifFitReport::Converged {
        cost: final_cost, ..
    } = report
    else {
        panic!("full-geometry fit did not converge: {report:?}");
    };
    assert!(final_cost <= 1e-16, "final cost {final_cost}");
    for index in 0..3 {
        let relative = (params.values[index] - TRUE_VALUES[index]).abs() / TRUE_VALUES[index].abs();
        assert!(relative <= 1e-6, "value {index} relative error {relative}");
    }
    for index in 0..2 {
        assert!(
            (params.bounds[index] - TRUE_BOUNDS[index]).abs() <= 1e-5,
            "bound {index}: {} vs {}",
            params.bounds[index],
            TRUE_BOUNDS[index]
        );
        assert!(
            (params.inv_sigma[index] - TRUE_INV_SIGMA[index]).abs() <= 1e-4,
            "inverse width {index}: {} vs {}",
            params.inv_sigma[index],
            TRUE_INV_SIGMA[index]
        );
    }
    assert!(params.bounds[2].is_nan());
    assert!(params.inv_sigma[2].is_nan());
}

#[test]
fn a_deliberately_perturbed_start_reduces_cost() {
    let (tops, bottoms, means) = observations();
    let mut params = MotifParams {
        values: [6.0, 17.0, 10.0],
        bounds: [2.8, 5.3, f64::NAN],
        inv_sigma: [1.6, 1.2, f64::NAN],
        len: 3,
    };
    let initial_cost = cost(&params, &tops, &bottoms, &means);

    let report = fit_horizon_means(&mut params, &tops, &bottoms, &means, options(false)).unwrap();

    let final_cost = match report {
        MotifFitReport::Converged { cost, .. } | MotifFitReport::MaxIterations { cost, .. } => cost,
    };
    assert!(
        final_cost < initial_cost,
        "{final_cost} was not below {initial_cost}"
    );
}

#[test]
fn invalid_input_does_not_mutate_parameters() {
    let (tops, bottoms, means) = observations();
    let mut params = initial_params();
    let before = params;
    let invalid_bottoms = [bottoms[0], bottoms[1], bottoms[2], f64::NAN];

    let error = fit_horizon_means(
        &mut params,
        &tops[..4],
        &invalid_bottoms,
        &means[..4],
        options(false),
    )
    .unwrap_err();

    assert_eq!(error, MotifError::NonFiniteInput);
    assert_eq!(params.values, before.values);
    assert_eq!(params.bounds[..2], before.bounds[..2]);
    assert!(params.bounds[2].is_nan() && before.bounds[2].is_nan());
    assert_eq!(params.inv_sigma[..2], before.inv_sigma[..2]);
    assert!(params.inv_sigma[2].is_nan() && before.inv_sigma[2].is_nan());
    assert_eq!(params.len, before.len);
}

#[test]
fn zero_iteration_limit_reports_initial_cost_and_len_one_is_valid() {
    let (tops, bottoms, means) = observations();
    let mut params = initial_params();
    let initial_cost = cost(&params, &tops, &bottoms, &means);
    let report = fit_horizon_means(
        &mut params,
        &tops,
        &bottoms,
        &means,
        MotifFitOptions {
            max_iterations: 0,
            ..options(false)
        },
    )
    .unwrap();
    assert_eq!(
        report,
        MotifFitReport::MaxIterations {
            iterations: 0,
            cost: initial_cost
        }
    );

    let mut constant = MotifParams {
        values: [1.0, f64::NAN],
        bounds: [f64::NAN; 2],
        inv_sigma: [f64::NAN; 2],
        len: 1,
    };
    let constant_means = [3.0, 3.0];
    let constant_tops = [0.0, 1.0];
    let constant_bottoms = [1.0, 2.0];
    let report = fit_horizon_means(
        &mut constant,
        &constant_tops,
        &constant_bottoms,
        &constant_means,
        options(false),
    )
    .unwrap();
    assert!(matches!(report, MotifFitReport::Converged { .. }));
    assert!((constant.values[0] - 3.0).abs() <= 1e-8);
    assert!(constant.values[1].is_nan());
}

#[test]
fn capacities_below_two_are_rejected() {
    let mut params = MotifParams::<1> {
        values: [1.0],
        bounds: [0.0],
        inv_sigma: [0.0],
        len: 1,
    };

    assert_eq!(
        fit_horizon_means(&mut params, &[0.0], &[1.0], &[1.0], options(true)),
        Err(MotifError::InvalidDimensions)
    );
}

#[test]
fn depth_points_full_geometry_is_identifiable_and_recovers_parameters() {
    let (z, values) = depth_point_observations();
    assert_eq!(scaled_depth_point_jacobian_rank(&z), 7);
    let mut params = initial_params();

    let report = fit_depth_points(&mut params, &z, &values, options(false)).unwrap();

    let MotifFitReport::Converged {
        cost: final_cost, ..
    } = report
    else {
        panic!("full-geometry depth-point fit did not converge: {report:?}");
    };
    // On the 33-point fixture the scaled Jacobian has rank 7/7; the fit takes
    // 9 iterations (cost 3.66e-25), with max relative value error 6.2e-14,
    // max boundary error 1.2e-13, and max inverse-width error 2.8e-13.
    assert!(final_cost <= 1e-16, "final cost {final_cost}");
    for index in 0..3 {
        let relative = (params.values[index] - TRUE_VALUES[index]).abs() / TRUE_VALUES[index].abs();
        assert!(relative <= 1e-6, "value {index} relative error {relative}");
    }
    for index in 0..2 {
        assert!(
            (params.bounds[index] - TRUE_BOUNDS[index]).abs() <= 1e-5,
            "bound {index}: {} vs {}",
            params.bounds[index],
            TRUE_BOUNDS[index]
        );
        assert!(
            (params.inv_sigma[index] - TRUE_INV_SIGMA[index]).abs() <= 1e-4,
            "inverse width {index}: {} vs {}",
            params.inv_sigma[index],
            TRUE_INV_SIGMA[index]
        );
    }
}

#[test]
fn depth_points_fixed_geometry_recovers_values_and_ignores_padding() {
    let (z, values) = depth_point_observations();
    let mut params = MotifParams {
        values: [0.0, 0.0, 0.0],
        bounds: [TRUE_BOUNDS[0], TRUE_BOUNDS[1], f64::NAN],
        inv_sigma: [TRUE_INV_SIGMA[0], TRUE_INV_SIGMA[1], f64::NAN],
        len: 3,
    };

    let report = fit_depth_points(&mut params, &z, &values, options(true)).unwrap();

    assert!(matches!(report, MotifFitReport::Converged { .. }));
    for index in 0..3 {
        assert!(
            (params.values[index] - TRUE_VALUES[index]).abs() <= 1e-8,
            "value {index}: {} vs {}",
            params.values[index],
            TRUE_VALUES[index]
        );
    }
    assert_eq!(params.bounds[..2], TRUE_BOUNDS);
    assert_eq!(params.inv_sigma[..2], TRUE_INV_SIGMA);
    assert!(params.bounds[2].is_nan());
    assert!(params.inv_sigma[2].is_nan());
}

#[test]
fn dispatcher_routes_both_objectives_and_poor_starts_reduce_cost() {
    let (tops, bottoms, means) = observations();
    let (z, values) = depth_point_observations();
    let mut horizon_params = MotifParams {
        values: [6.0, 17.0, 10.0],
        bounds: [2.8, 5.3, f64::NAN],
        inv_sigma: [1.6, 1.2, f64::NAN],
        len: 3,
    };
    let horizon_initial_cost = cost(&horizon_params, &tops, &bottoms, &means);
    let horizon_report = fit_motif_1d(
        &mut horizon_params,
        MotifObservations::HorizonMeans {
            tops: &tops,
            bottoms: &bottoms,
            means: &means,
        },
        options(false),
    )
    .unwrap();
    let horizon_final_cost = match horizon_report {
        MotifFitReport::Converged { cost, .. } | MotifFitReport::MaxIterations { cost, .. } => cost,
    };
    assert!(
        horizon_final_cost < horizon_initial_cost,
        "{horizon_final_cost} was not below {horizon_initial_cost}"
    );

    let mut point_params = MotifParams {
        values: [6.0, 17.0, 10.0],
        bounds: [2.8, 5.3, f64::NAN],
        inv_sigma: [1.6, 1.2, f64::NAN],
        len: 3,
    };
    let point_initial_cost = depth_point_cost(&point_params, &z, &values);
    let point_report = fit_motif_1d(
        &mut point_params,
        MotifObservations::DepthPoints {
            z: &z,
            values: &values,
        },
        options(false),
    )
    .unwrap();
    let point_final_cost = match point_report {
        MotifFitReport::Converged { cost, .. } | MotifFitReport::MaxIterations { cost, .. } => cost,
    };
    assert!(
        point_final_cost < point_initial_cost,
        "{point_final_cost} was not below {point_initial_cost}"
    );
}

#[test]
fn depth_point_errors_and_zero_iterations_preserve_all_parameters() {
    let (z, values) = depth_point_observations();
    let mut params = initial_params();
    let before = params;
    let mut invalid_z = z;
    invalid_z[3] = f64::NAN;

    assert_eq!(
        fit_depth_points(&mut params, &invalid_z, &values, options(false)),
        Err(MotifError::NonFiniteInput)
    );
    assert_params_unchanged(&params, &before);
    assert_eq!(
        fit_depth_points(&mut params, &z[..2], &values, options(false)),
        Err(MotifError::InvalidDimensions)
    );
    assert_params_unchanged(&params, &before);

    let report = fit_depth_points(
        &mut params,
        &z,
        &values,
        MotifFitOptions {
            max_iterations: 0,
            ..options(false)
        },
    )
    .unwrap();
    assert!(matches!(
        report,
        MotifFitReport::MaxIterations { iterations: 0, .. }
    ));
    assert_params_unchanged(&params, &before);
}
