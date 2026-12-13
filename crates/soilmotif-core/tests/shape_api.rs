use soilmotif_core::shape::{
    jacobian_index, validate_eval_buffers, validate_finite_params, validate_grad_buffers,
    validate_spline_knots, ShapeError, ShapeKind,
};

#[test]
fn sigmoid_and_wetting_front_share_canonical_contract() {
    assert_eq!(ShapeKind::Sigmoid.canonical(), ShapeKind::Sigmoid);
    assert_eq!(ShapeKind::WettingFront.canonical(), ShapeKind::Sigmoid);
    assert_eq!(
        ShapeKind::Sigmoid.min_params(),
        ShapeKind::WettingFront.min_params()
    );
    assert_eq!(
        ShapeKind::Sigmoid.max_params(),
        ShapeKind::WettingFront.max_params()
    );
    assert_eq!(
        ShapeKind::Sigmoid.is_spline(),
        ShapeKind::WettingFront.is_spline()
    );
    assert_eq!(
        ShapeKind::Sigmoid.parameter_count(&[20.0, 60.0]),
        ShapeKind::WettingFront.parameter_count(&[20.0, 60.0])
    );
}

#[test]
fn parameter_layouts_match_all_families() {
    let fixed_cases = [
        (ShapeKind::Uniform, 1usize, Some(1usize)),
        (ShapeKind::Gradational, 2, Some(2)),
        (ShapeKind::Exponential, 2, Some(2)),
        (ShapeKind::Sigmoid, 2, Some(2)),
        (ShapeKind::WettingFront, 2, Some(2)),
        (ShapeKind::Abrupt, 1, Some(2)),
        (ShapeKind::Peak, 2, Some(2)),
        (ShapeKind::Minimax, 4, Some(4)),
        (ShapeKind::MonotoneCubicSpline, 4, None),
        (ShapeKind::RestrictedCubicSpline, 4, None),
    ];

    for (kind, min_len, max_len) in fixed_cases {
        assert_eq!(kind.min_params(), min_len);
        assert_eq!(kind.max_params(), max_len);
        assert_eq!(
            kind.is_spline(),
            matches!(
                kind,
                ShapeKind::MonotoneCubicSpline | ShapeKind::RestrictedCubicSpline
            )
        );

        let too_short = vec![1.0; min_len - 1];
        assert_eq!(
            kind.parameter_count(&too_short),
            Err(ShapeError::InvalidDimensions)
        );

        let valid_min = vec![1.0; min_len];
        assert_eq!(kind.parameter_count(&valid_min), Ok(min_len));

        if let Some(max) = max_len {
            let valid_max = vec![1.0; max];
            assert_eq!(kind.parameter_count(&valid_max), Ok(max));

            let too_long = vec![1.0; max + 1];
            assert_eq!(
                kind.parameter_count(&too_long),
                Err(ShapeError::InvalidDimensions)
            );
        } else {
            let odd = vec![1.0; min_len + 1];
            assert_eq!(
                kind.parameter_count(&odd),
                Err(ShapeError::InvalidDimensions)
            );
            let many_knots = vec![1.0; 128];
            assert_eq!(kind.parameter_count(&many_knots), Ok(128));
        }
    }
}

#[test]
fn eval_buffer_validation_checks_finiteness_and_capacity() {
    let empty: [f64; 0] = [];
    let empty_out: [f64; 0] = [];
    assert_eq!(validate_eval_buffers(&empty, &empty_out), Ok(()));

    let depths = [0.0, 15.0, 30.0];
    let exact = [-999.0; 3];
    assert_eq!(validate_eval_buffers(&depths, &exact), Ok(()));

    let oversized = [-999.0; 5];
    assert_eq!(validate_eval_buffers(&depths, &oversized), Ok(()));

    let short = [-999.0; 2];
    assert_eq!(
        validate_eval_buffers(&depths, &short),
        Err(ShapeError::OutputCapacityExceeded)
    );
    assert_eq!(short, [-999.0; 2]);

    for bad_depth in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad = [0.0, bad_depth, 30.0];
        assert_eq!(
            validate_eval_buffers(&bad, &exact),
            Err(ShapeError::NonFiniteQuery)
        );
        assert_eq!(exact, [-999.0; 3]);
    }
}

#[test]
fn grad_buffer_validation_enforces_row_major_capacity_and_error_precedence() {
    let depths = [5.0, 25.0, 75.0];
    let params = [10.0, 20.0, 80.0, 15.0];
    let grad_exact = vec![-777.0; depths.len() * params.len()];
    assert_eq!(
        validate_grad_buffers(ShapeKind::Minimax, &depths, &params, &grad_exact),
        Ok(4)
    );

    let grad_oversized = vec![-777.0; depths.len() * params.len() + 3];
    assert_eq!(
        validate_grad_buffers(ShapeKind::Minimax, &depths, &params, &grad_oversized),
        Ok(4)
    );

    let grad_short = vec![-777.0; depths.len() * params.len() - 1];
    assert_eq!(
        validate_grad_buffers(ShapeKind::Minimax, &depths, &params, &grad_short),
        Err(ShapeError::OutputCapacityExceeded)
    );
    assert!(grad_short.iter().all(|&v| v == -777.0));

    // Empty queries still validate parameter layout and finiteness.
    assert_eq!(
        validate_grad_buffers(ShapeKind::Minimax, &[], &params, &[]),
        Ok(4)
    );
    assert_eq!(
        validate_grad_buffers(ShapeKind::Minimax, &[], &[10.0, 20.0], &[]),
        Err(ShapeError::InvalidDimensions)
    );
    assert_eq!(
        validate_grad_buffers(ShapeKind::Minimax, &[], &[10.0, f64::NAN, 80.0, 15.0], &[]),
        Err(ShapeError::NonFiniteInput)
    );

    // Non-finite parameter takes precedence over non-finite query and output capacity.
    assert_eq!(
        validate_grad_buffers(ShapeKind::Uniform, &[f64::NAN], &[f64::INFINITY], &[]),
        Err(ShapeError::NonFiniteInput)
    );
    assert_eq!(
        validate_grad_buffers(ShapeKind::Uniform, &[f64::NEG_INFINITY], &[0.5], &[]),
        Err(ShapeError::NonFiniteQuery)
    );
}

#[test]
fn jacobian_index_is_point_major_row_major() {
    let param_count = 4;
    let mut flat = [0usize; 12];
    for depth_idx in 0..3 {
        for param_idx in 0..param_count {
            let slot = jacobian_index(depth_idx, param_idx, param_count);
            flat[slot] = depth_idx * 10 + param_idx;
        }
    }
    assert_eq!(flat, [0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23]);
}

#[test]
fn spline_knot_validation_requires_strict_depths_and_allows_arbitrary_knot_counts() {
    assert_eq!(
        validate_spline_knots(&[]),
        Err(ShapeError::InvalidDimensions)
    );
    assert_eq!(
        validate_spline_knots(&[0.0, 0.5]),
        Err(ShapeError::InvalidDimensions)
    );
    assert_eq!(
        validate_spline_knots(&[0.0, 0.5, 10.0, 0.8, 20.0]),
        Err(ShapeError::InvalidDimensions)
    );

    // Finiteness is checked before depth ordering so NaN depths report NonFiniteInput.
    assert_eq!(
        validate_spline_knots(&[0.0, 0.5, f64::NAN, 0.8]),
        Err(ShapeError::NonFiniteInput)
    );
    assert_eq!(
        validate_finite_params(&[0.0, f64::INFINITY]),
        Err(ShapeError::NonFiniteInput)
    );

    // Duplicate or decreasing knot depths fail geometry validation.
    assert_eq!(
        validate_spline_knots(&[0.0, 0.5, 10.0, 0.6, 10.0, 0.8]),
        Err(ShapeError::InvalidGeometry)
    );
    assert_eq!(
        validate_spline_knots(&[0.0, 0.5, 10.0, 0.6, 5.0, 0.8]),
        Err(ShapeError::InvalidGeometry)
    );

    // Non-monotone knot values are permitted at validation level (Fritsch-Carlson handles extrema).
    assert_eq!(
        validate_spline_knots(&[0.0, 0.2, 5.0, 0.9, 10.0, 0.1]),
        Ok(3)
    );

    // No fixed maximum knot cap (test 64 knots = 128 parameters).
    let mut large = Vec::with_capacity(128);
    for k in 0..64 {
        large.push(k as f64 * 2.5);
        large.push((k as f64) / 63.0);
    }
    assert_eq!(validate_spline_knots(&large), Ok(64));
}

#[test]
fn shape_error_supports_copy_eq_and_all_contract_variants() {
    let errors = [
        ShapeError::InvalidDimensions,
        ShapeError::NonFiniteInput,
        ShapeError::NonFiniteQuery,
        ShapeError::InvalidGeometry,
        ShapeError::InvalidWidth,
        ShapeError::OutputCapacityExceeded,
        ShapeError::ScratchCapacityExceeded,
        ShapeError::UnsupportedShape,
    ];
    for (i, &err) in errors.iter().enumerate() {
        let copied = err;
        assert_eq!(err, copied);
        assert!(!format!("{err:?}").is_empty());
        for (j, &other) in errors.iter().enumerate() {
            assert_eq!(i == j, err == other);
        }
    }
}
