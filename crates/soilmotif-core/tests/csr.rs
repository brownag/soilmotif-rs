use soilmotif_core::csr::{
    eval_csr, fit_capacity, fit_csr, interval_mean_csr, interval_means_csr, stock_csr,
    weighted_interval_mean_csr, CsrError, CsrErrorKind, CsrRef, FitRef, MAX_H,
};
use soilmotif_core::integrate::IntegrationError;
use soilmotif_core::mapping::MappingError;
use soilmotif_core::spline::SoilMotifError;
use soilmotif_core::{QuadCoeffs, SplineFidelity};

fn sample_csr<'a>(
    top: &'a [f64],
    bottom: &'a [f64],
    value: &'a [f64],
    group_offsets: &'a [usize],
    bd: Option<&'a [f64]>,
    rf: Option<&'a [f64]>,
) -> CsrRef<'a> {
    CsrRef {
        top,
        bottom,
        value,
        group_offsets,
        bd,
        rf,
    }
}

#[test]
fn fit_eval_interval_and_gapped_profile_roundtrip() {
    // Profile 0: gapped (0..10, gap 10..20, 20..30)
    // Profile 1: contiguous (0..15, 15..40)
    let top = [0.0, 20.0, 0.0, 15.0];
    let bottom = [10.0, 30.0, 15.0, 40.0];
    let value = [12.0, 4.0, 20.0, 8.0];
    let offsets = [0, 2, 4];
    let csr = sample_csr(&top, &bottom, &value, &offsets, None, None);

    let cap = fit_capacity(&csr);
    assert_eq!(cap, 8);
    let mut segments = vec![QuadCoeffs::default(); cap];
    let mut bounds = vec![0.0f32; cap + csr.n_profiles()];
    let mut seg_offsets = vec![0usize; csr.n_profiles() + 1];

    let total_segs = fit_csr(
        &csr,
        &[0.1, 0.2],
        SplineFidelity::Unweighted,
        &mut segments,
        &mut bounds,
        &mut seg_offsets,
    )
    .unwrap();

    // Profile 0 has 1 gap -> 3 segments; profile 1 has 0 gaps -> 2 segments.
    assert_eq!(seg_offsets, vec![0, 3, 5]);
    assert_eq!(total_segs, 5);
    assert_eq!(bounds[0..4], [0.0, 10.0, 20.0, 30.0]);
    assert_eq!(bounds[4..7], [0.0, 15.0, 40.0]);

    let fit = FitRef {
        segments: &segments[..total_segs],
        bounds: &bounds[..total_segs + csr.n_profiles()],
        seg_offsets: &seg_offsets,
    };
    fit.validate().unwrap();

    // Evaluate at midpoint of gap (15.0), inside profile 1 (35.0), and beyond profile 0 (35.0).
    let depths = [-1.0, 5.0, 15.0, 35.0];
    let mut est = vec![0.0; csr.n_profiles() * depths.len()];
    eval_csr(&fit, &depths, 0.0, 10.0, &mut est).unwrap();
    // Profile 0: -1.0 -> NaN, 5.0 -> clamped <= 10.0, 15.0 -> finite bridge, 35.0 -> NaN
    assert!(est[0].is_nan());
    assert!(est[1].is_finite() && (0.0..=10.0).contains(&est[1]));
    assert!(est[2].is_finite() && (0.0..=10.0).contains(&est[2]));
    assert!(est[3].is_nan());
    // Profile 1: 35.0 is inside 0..40
    assert!(est[4].is_nan());
    assert!(est[5].is_finite() && (0.0..=10.0).contains(&est[5]));
    assert!(est[6].is_finite() && (0.0..=10.0).contains(&est[6]));
    assert!(est[7].is_finite() && (0.0..=10.0).contains(&est[7]));

    // Interval means: [0, 10), [20, 30), [30, 40)
    let breaks = [0.0, 10.0, 20.0, 30.0, 40.0];
    let mut means = vec![0.0; csr.n_profiles() * (breaks.len() - 1)];
    interval_means_csr(&fit, &breaks, 0.0, 100.0, &mut means).unwrap();
    // Unweighted with small lambda ~ preserves sampled horizon means on profile 0
    assert!((means[0] - 12.0).abs() < 0.5);
    assert!(means[1].is_finite()); // bridge 10..20
    assert!((means[2] - 4.0).abs() < 0.5);
    assert!(means[3].is_nan()); // outside 0..30
    assert!(means[4..8].iter().all(|v| v.is_finite()));
}

#[test]
fn mass_weighted_fit_and_stock_conserve_mass() {
    let top = [0.0, 20.0, 50.0, 0.0, 50.0];
    let bottom = [20.0, 50.0, 100.0, 50.0, 100.0];
    let value = [30.0, 12.5, 4.0, 10.0, 10.0];
    let bd = [1.0, 1.25, 1.5, 1.0, 1.0];
    let rf = [0.0, 0.5, 0.25, 0.0, 0.0];
    let offsets = [0, 3, 5];
    let csr = sample_csr(&top, &bottom, &value, &offsets, Some(&bd), Some(&rf));

    let cap = fit_capacity(&csr);
    let mut segments = vec![QuadCoeffs::default(); cap];
    let mut bounds = vec![0.0f32; cap + csr.n_profiles()];
    let mut seg_offsets = vec![0usize; csr.n_profiles() + 1];
    let n_segs = fit_csr(
        &csr,
        &[0.1],
        SplineFidelity::MassWeighted,
        &mut segments,
        &mut bounds,
        &mut seg_offsets,
    )
    .unwrap();
    assert_eq!(n_segs, 5);
    assert_eq!(seg_offsets, vec![0, 3, 5]);

    let mut stocks = vec![0.0; csr.n_profiles()];
    stock_csr(&csr, &[0.1], 0.0, 100.0, &mut stocks).unwrap();
    let expected0: f64 = 0.1
        * (0..3)
            .map(|k| (bottom[k] - top[k]) * bd[k] * (1.0 - rf[k]) * value[k])
            .sum::<f64>();
    let rel0 = (stocks[0] - expected0).abs() / expected0;
    assert!(rel0 <= 1e-7, "relative error {rel0}");
    // Profile 1: 0.1 * 10 g/kg * 1 g/cm3 * 100 cm = 100 Mg C/ha
    assert!((stocks[1] - 100.0).abs() < 1e-5);
}

#[test]
fn covers_all_csr_error_kinds_and_preserves_outputs_on_error() {
    let top = [0.0, 0.0, 10.0];
    let bottom = [10.0, 10.0, 20.0];
    let value = [1.0, 2.0, 3.0];
    let bd = [1.0, 1.1, 1.2];
    let rf = [0.0, 0.1, 0.2];
    let offsets = [0, 1, 3];

    let fit_err = |csr: &CsrRef<'_>, lam: &[f64], fid: SplineFidelity| -> CsrError {
        let cap = fit_capacity(csr).max(4);
        let sentinel_seg = QuadCoeffs {
            c0: -99.0,
            c1: -99.0,
            c2: -99.0,
        };
        let mut segs = vec![sentinel_seg; cap];
        let mut bnds = vec![-99.0f32; cap + csr.n_profiles().max(1)];
        let mut offs = vec![999usize; csr.n_profiles().max(1) + 1];
        let err = fit_csr(csr, lam, fid, &mut segs, &mut bnds, &mut offs).unwrap_err();
        assert!(segs.iter().all(|s| *s == sentinel_seg));
        assert!(bnds.iter().all(|&b| b == -99.0));
        assert!(offs.iter().all(|&o| o == 999));
        err
    };

    // 1. InvalidGroupOffsetsLength
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &value, &[0], None, None),
            &[0.0],
            SplineFidelity::Unweighted
        ),
        CsrError {
            kind: CsrErrorKind::InvalidGroupOffsetsLength,
            profile: 0,
        }
    );

    // 2. ColumnLengthMismatch
    assert_eq!(
        fit_err(
            &sample_csr(&top[..2], &bottom, &value, &offsets, None, None),
            &[0.0],
            SplineFidelity::Unweighted
        ),
        CsrError {
            kind: CsrErrorKind::ColumnLengthMismatch,
            profile: 0,
        }
    );

    // 3. BdLengthMismatch
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &value, &offsets, Some(&bd[..2]), Some(&rf)),
            &[0.0],
            SplineFidelity::MassWeighted
        ),
        CsrError {
            kind: CsrErrorKind::BdLengthMismatch,
            profile: 0,
        }
    );

    // 4. RfLengthMismatch
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &value, &offsets, Some(&bd), Some(&rf[..2])),
            &[0.0],
            SplineFidelity::MassWeighted
        ),
        CsrError {
            kind: CsrErrorKind::RfLengthMismatch,
            profile: 0,
        }
    );

    // 5. OffsetsStartNonZero
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &value, &[1, 3], None, None),
            &[0.0],
            SplineFidelity::Unweighted
        ),
        CsrError {
            kind: CsrErrorKind::OffsetsStartNonZero,
            profile: 0,
        }
    );

    // 6. OffsetsEndMismatch
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &value, &[0, 2], None, None),
            &[0.0],
            SplineFidelity::Unweighted
        ),
        CsrError {
            kind: CsrErrorKind::OffsetsEndMismatch,
            profile: 0,
        }
    );

    // 7. DecreasingOffsets
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &value, &[0, 2, 1, 3], None, None),
            &[0.0],
            SplineFidelity::Unweighted
        ),
        CsrError {
            kind: CsrErrorKind::DecreasingOffsets,
            profile: 1,
        }
    );

    // 8. EmptyProfile
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &value, &[0, 0, 3], None, None),
            &[0.0],
            SplineFidelity::Unweighted
        ),
        CsrError {
            kind: CsrErrorKind::EmptyProfile,
            profile: 0,
        }
    );

    // 9. HorizonCapacityExceeded
    let big_t: Vec<f64> = (0..=MAX_H).map(|i| i as f64).collect();
    let big_b: Vec<f64> = (0..=MAX_H).map(|i| (i + 1) as f64).collect();
    let big_v = vec![1.0; MAX_H + 1];
    assert_eq!(
        fit_err(
            &sample_csr(&big_t, &big_b, &big_v, &[0, MAX_H + 1], None, None),
            &[0.0],
            SplineFidelity::Unweighted
        ),
        CsrError {
            kind: CsrErrorKind::HorizonCapacityExceeded,
            profile: 0,
        }
    );

    // 10. NonFiniteInput
    let mut bad_val = value;
    bad_val[2] = f64::NAN;
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &bad_val, &offsets, None, None),
            &[0.0],
            SplineFidelity::Unweighted
        ),
        CsrError {
            kind: CsrErrorKind::NonFiniteInput,
            profile: 1,
        }
    );

    // 11. InvalidLambdaLength
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &value, &offsets, None, None),
            &[0.0, 1.0, 2.0],
            SplineFidelity::Unweighted
        ),
        CsrError {
            kind: CsrErrorKind::InvalidLambdaLength,
            profile: 0,
        }
    );

    // 12. MissingMassColumns (fit + stock)
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &value, &offsets, None, None),
            &[0.0],
            SplineFidelity::MassWeighted
        ),
        CsrError {
            kind: CsrErrorKind::MissingMassColumns,
            profile: 0,
        }
    );
    let mut stock_out = [0.0; 2];
    assert_eq!(
        stock_csr(
            &sample_csr(&top, &bottom, &value, &offsets, None, None),
            &[0.0],
            0.0,
            10.0,
            &mut stock_out,
        ),
        Err(CsrError {
            kind: CsrErrorKind::MissingMassColumns,
            profile: 0,
        })
    );

    // 13. InconsistentFit
    let bad_fit = FitRef {
        segments: &[QuadCoeffs::default()],
        bounds: &[0.0, 10.0],
        seg_offsets: &[0, 2],
    };
    let mut out = [0.0; 1];
    assert_eq!(
        eval_csr(&bad_fit, &[5.0], 0.0, 10.0, &mut out),
        Err(CsrError {
            kind: CsrErrorKind::InconsistentFit,
            profile: 0,
        })
    );
    assert_eq!(
        interval_means_csr(&bad_fit, &[0.0, 10.0], 0.0, 10.0, &mut out),
        Err(CsrError {
            kind: CsrErrorKind::InconsistentFit,
            profile: 0,
        })
    );

    // 14. NonContiguousStockProfile
    let gap_top = [0.0, 5.0];
    let gap_bot = [10.0, 10.0];
    let gap_val = [1.0, 1.0];
    assert_eq!(
        stock_csr(
            &sample_csr(
                &gap_top,
                &gap_bot,
                &gap_val,
                &[0, 1, 2],
                Some(&bd[..2]),
                Some(&rf[..2]),
            ),
            &[0.0],
            0.0,
            10.0,
            &mut stock_out,
        ),
        Err(CsrError {
            kind: CsrErrorKind::NonContiguousStockProfile,
            profile: 1,
        })
    );

    // 15. ZeroHorizonMass
    let zero_bd = [1.0, 0.0, 1.0];
    assert_eq!(
        stock_csr(
            &sample_csr(&top, &bottom, &value, &offsets, Some(&zero_bd), Some(&rf)),
            &[0.0],
            0.0,
            10.0,
            &mut stock_out,
        ),
        Err(CsrError {
            kind: CsrErrorKind::ZeroHorizonMass,
            profile: 1,
        })
    );

    // 16. OutputCapacityExceeded across all 4 functions
    let valid_csr = sample_csr(&top, &bottom, &value, &offsets, Some(&bd), Some(&rf));
    let mut small_segs = [QuadCoeffs::default(); 2];
    let mut small_bnds = [0.0f32; 5];
    let mut small_offs = [0usize; 3];
    assert_eq!(
        fit_csr(
            &valid_csr,
            &[0.0],
            SplineFidelity::Unweighted,
            &mut small_segs,
            &mut small_bnds,
            &mut small_offs,
        ),
        Err(CsrError {
            kind: CsrErrorKind::OutputCapacityExceeded,
            profile: 0,
        })
    );
    assert_eq!(small_offs, [0, 0, 0]);
    let mut small_stock = [0.0; 1];
    assert_eq!(
        stock_csr(&valid_csr, &[0.0], 0.0, 10.0, &mut small_stock),
        Err(CsrError {
            kind: CsrErrorKind::OutputCapacityExceeded,
            profile: 0,
        })
    );
    let good_fit = FitRef {
        segments: &[QuadCoeffs::default(); 2],
        bounds: &[0.0, 10.0, 0.0, 10.0],
        seg_offsets: &[0, 1, 2],
    };
    let mut tiny_out = [0.0; 1];
    assert_eq!(
        eval_csr(&good_fit, &[5.0], 0.0, 10.0, &mut tiny_out),
        Err(CsrError {
            kind: CsrErrorKind::OutputCapacityExceeded,
            profile: 0,
        })
    );
    assert_eq!(
        interval_means_csr(&good_fit, &[0.0, 10.0], 0.0, 10.0, &mut tiny_out),
        Err(CsrError {
            kind: CsrErrorKind::OutputCapacityExceeded,
            profile: 0,
        })
    );

    // 17. Spline(SoilMotifError): InvalidGeometry & InvalidClampBounds
    let mut bad_bottom = bottom;
    bad_bottom[1] = 0.0; // top >= bottom in profile 1
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bad_bottom, &value, &offsets, None, None),
            &[0.0],
            SplineFidelity::Unweighted
        ),
        CsrError {
            kind: CsrErrorKind::Spline(SoilMotifError::InvalidGeometry),
            profile: 1,
        }
    );
    let mut eval_out = [0.0; 2];
    assert_eq!(
        eval_csr(&good_fit, &[5.0], 10.0, 0.0, &mut eval_out),
        Err(CsrError {
            kind: CsrErrorKind::Spline(SoilMotifError::InvalidClampBounds),
            profile: 0,
        })
    );

    // 18. Mapping(MappingError)
    let mut bad_rf = rf;
    bad_rf[2] = 1.5;
    assert_eq!(
        fit_err(
            &sample_csr(&top, &bottom, &value, &offsets, Some(&bd), Some(&bad_rf)),
            &[0.0],
            SplineFidelity::MassWeighted
        ),
        CsrError {
            kind: CsrErrorKind::Mapping(MappingError::InvalidGeometry),
            profile: 1,
        }
    );

    // 19. Integration(IntegrationError)
    assert_eq!(
        stock_csr(&valid_csr, &[0.0], f64::NAN, 10.0, &mut stock_out),
        Err(CsrError {
            kind: CsrErrorKind::Integration(IntegrationError::Mapping(
                MappingError::NonFiniteInput,
            )),
            profile: 0,
        })
    );
}

#[test]
fn a_profile_covers_its_own_edges() {
    // As f32, 12.3 rounds up and 152.4 rounds down, so the exact edges are just
    // outside the fit. 12.7 rounds down.
    for z0 in [12.3, 12.7] {
        let (top, bottom) = ([z0, 30.0], [30.0, 152.4]);
        let csr = sample_csr(&top, &bottom, &[4.0, 1.0], &[0, 2], None, None);
        let mut segments = [QuadCoeffs::default(); 4];
        let (mut bounds, mut seg_offsets) = ([0.0f32; 5], [0usize; 2]);
        let n = fit_csr(
            &csr,
            &[0.0],
            SplineFidelity::Unweighted,
            &mut segments,
            &mut bounds,
            &mut seg_offsets,
        )
        .unwrap();
        let fit = FitRef {
            segments: &segments[..n],
            bounds: &bounds[..=n],
            seg_offsets: &seg_offsets,
        };

        let mut at = [0.0; 4];
        eval_csr(&fit, &[z0, 152.4, z0 - 1e-3, 152.401], -1e6, 1e6, &mut at).unwrap();
        assert!(at[0].is_finite() && at[1].is_finite());
        assert!(at[2].is_nan() && at[3].is_nan());

        let mut binned = [0.0; 1];
        interval_means_csr(&fit, &[z0, 152.4], -1e6, 1e6, &mut binned).unwrap();
        assert!(binned[0].is_finite());

        let intervals = [(z0, 152.4), (30.0, 152.4), (z0, 30.0), (z0, 152.401)];
        let (mut depth, mut mass) = ([0.0; 4], [0.0; 4]);
        interval_mean_csr(&fit, &intervals, &mut depth).unwrap();
        weighted_interval_mean_csr(&fit, &csr, &[1.5, 1.5], &intervals, &mut mass).unwrap();
        let whole = ((30.0 - z0) * 4.0 + 122.4) / (152.4 - z0);
        for (j, want) in [whole, 1.0, 4.0].into_iter().enumerate() {
            assert!((depth[j] - want).abs() < 1e-5, "{z0} {j}: {}", depth[j]);
            assert!((mass[j] - want).abs() < 1e-5, "{z0} {j}: {}", mass[j]);
        }
        assert!(depth[3].is_nan() && mass[3].is_nan());

        // An interval that starts at a horizon does not touch the one above it.
        weighted_interval_mean_csr(&fit, &csr, &[f64::NAN, 1.5], &intervals, &mut mass).unwrap();
        assert!(mass[0].is_nan() && mass[1].is_finite());

        // Narrower than f32 can tell apart: inside a horizon, and on both sides of an
        // edge. Then past the bottom, where nothing is left.
        let narrow = [(50.0, 50.0000001), (30.0, 30.0000001), (29.9999999, 30.0)];
        let (mut depth, mut mass) = ([0.0; 3], [0.0; 3]);
        interval_mean_csr(&fit, &narrow, &mut depth).unwrap();
        weighted_interval_mean_csr(&fit, &csr, &[1.5, 1.5], &narrow, &mut mass).unwrap();
        for (d, m) in depth.iter().zip(&mass) {
            assert!((d - m).abs() < 1e-6, "{d} vs {m}");
        }
        let past = [(152.4, 152.4000001)];
        weighted_interval_mean_csr(&fit, &csr, &[1.5, 1.5], &past, &mut mass).unwrap();
        assert!(mass[0].is_nan());

        // Horizons that are not those of the fit.
        let other = sample_csr(&top, &[25.0, 152.4], &[4.0, 1.0], &[0, 2], None, None);
        let mut out = [7.0; 4];
        let e = weighted_interval_mean_csr(&fit, &other, &[1.5, 1.5], &intervals, &mut out);
        assert_eq!(e.unwrap_err().kind, CsrErrorKind::InconsistentFit);
        assert_eq!(out, [7.0; 4]);
    }
}

#[test]
fn weighted_interval_means_match_brute_force_and_need_full_mass() {
    // Profile 0 is contiguous, 1 has a gap at 10-20, 2 is a light layer on a dense one.
    let top = [0.0, 12.3, 40.0, 0.0, 20.0, 0.0, 10.0];
    let bottom = [12.3, 40.0, 90.0, 10.0, 30.0, 10.0, 30.0];
    let value = [40.0, 10.0, 3.0, 12.0, 4.0, 60.0, 2.0];
    let density = [0.3, 1.2, 1.5, 1.0, 1.0, 0.2, 1.5];
    let csr = sample_csr(&top, &bottom, &value, &[0, 3, 5, 7], None, None);
    let mut segments = vec![QuadCoeffs::default(); fit_capacity(&csr)];
    let mut bounds = vec![0.0f32; segments.len() + 3];
    let mut seg_offsets = [0usize; 4];
    let n = fit_csr(
        &csr,
        &[0.1, 0.1, 0.0],
        SplineFidelity::Unweighted,
        &mut segments,
        &mut bounds,
        &mut seg_offsets,
    )
    .unwrap();
    let fit = FitRef {
        segments: &segments[..n],
        bounds: &bounds[..n + 3],
        seg_offsets: &seg_offsets,
    };
    let intervals = [
        (0.0, 30.0),
        (5.0, 9.0),
        (8.0, 28.0),
        (0.0, 95.0),
        (9.0, 9.0),
    ];
    let mean = |density: &[f64]| {
        let mut out = vec![0.0; 3 * intervals.len()];
        weighted_interval_mean_csr(&fit, &csr, density, &intervals, &mut out).map(|()| out)
    };
    let got = mean(&density).unwrap();

    // Oracle: sum of value times mass over thin slices of the evaluated curve.
    let slices = 200_000;
    for (profile, rows) in [(0usize, 0..3), (2, 5..7)] {
        for (j, (a, b)) in intervals[..3].iter().enumerate() {
            let dz = (b - a) / slices as f64;
            let depths: Vec<f64> = (0..slices).map(|i| a + (i as f64 + 0.5) * dz).collect();
            let mut curve = vec![0.0; 3 * slices];
            eval_csr(&fit, &depths, -1e6, 1e6, &mut curve).unwrap();
            let (mut mass, mut sum) = (0.0, 0.0);
            for (z, v) in depths.iter().zip(&curve[profile * slices..]) {
                let k = rows.clone().find(|&k| *z < bottom[k]).unwrap();
                mass += density[k];
                sum += density[k] * v;
            }
            let mean = got[profile * intervals.len() + j];
            assert!((mean - sum / mass).abs() < 2e-4, "{profile} {j}: {mean}");
        }
    }
    // (10 cm * 0.2 * 60 + 20 cm * 1.5 * 2) / 32, exact without smoothing.
    assert!((got[10] - 5.625).abs() < 1e-5);
    // Across the gap, past the bottom, and an empty interval.
    assert!(got[5].is_nan() && got[6].is_finite() && got[7].is_nan());
    assert!(got[3].is_nan() && got[4].is_nan());

    // One density everywhere gives the depth-weighted mean.
    let mut plain = vec![0.0; got.len()];
    interval_mean_csr(&fit, &intervals, &mut plain).unwrap();
    for (a, b) in mean(&[2.5; 7]).unwrap()[..3].iter().zip(&plain) {
        assert!((a - b).abs() < 1e-9);
    }

    // A horizon without a density matters only where an interval touches it.
    let mut partial = density;
    partial[1] = f64::NAN;
    let got = mean(&partial).unwrap();
    assert!(got[0].is_nan() && got[1].is_finite() && got[10].is_finite());
    assert!(mean(&[0.0; 7]).unwrap().iter().all(|v| v.is_nan()));

    // Profile 1 as one horizon, and without its last horizon.
    for end in [30.0, 10.0] {
        let bottom = [12.3, 40.0, 90.0, end, 10.0, 30.0];
        let other = sample_csr(
            &[0.0, 12.3, 40.0, 0.0, 0.0, 10.0],
            &bottom,
            &[1.0; 6],
            &[0, 3, 4, 6],
            None,
            None,
        );
        let mut out = vec![0.0; 3 * intervals.len()];
        let e = weighted_interval_mean_csr(&fit, &other, &[1.0; 6], &intervals, &mut out);
        let e = e.unwrap_err();
        assert_eq!((e.kind, e.profile), (CsrErrorKind::InconsistentFit, 1));
    }

    // A bad density in the last profile leaves the whole output as it was.
    let mut bad = density;
    bad[6] = -1.0;
    let mut out = vec![7.0; 3 * intervals.len()];
    let e = weighted_interval_mean_csr(&fit, &csr, &bad, &intervals, &mut out).unwrap_err();
    assert_eq!(
        (e.kind, e.profile),
        (CsrErrorKind::Mapping(MappingError::InvalidMass), 2)
    );
    assert!(out.iter().all(|&v| v == 7.0));
    assert_eq!(
        mean(&density[..6]).unwrap_err().kind,
        CsrErrorKind::ColumnLengthMismatch
    );
}
