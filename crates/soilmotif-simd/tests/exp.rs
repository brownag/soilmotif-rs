use proptest::prelude::*;
use soilmotif_simd::exp::{fast_exp_f32, fast_exp_simd, fast_exp_simd_with};
use soilmotif_simd::{level, SimdError};

const TOL: f64 = 1e-6;

fn rel(a: f32, b: f32) -> f64 {
    let (a, b) = (f64::from(a), f64::from(b));
    ((a - b) / b).abs()
}

fn max_rel(xs: &[f32]) -> f64 {
    let mut out = vec![0.0; xs.len()];
    fast_exp_simd(xs, &mut out).unwrap();
    xs.iter()
        .zip(&out)
        .map(|(&x, &y)| rel(y, libm::expf(x)))
        .fold(0.0, f64::max)
}

#[test]
fn dense_sweep_matches_expf() {
    let wide: Vec<f32> = (-87_000..=88_000)
        .map(|i| (i as f32 * 1e-3).min(88.0))
        .collect();
    let fine: Vec<f32> = (-2_000_000..=2_000_000).map(|i| i as f32 * 1e-5).collect();
    let (a, b) = (max_rel(&wide), max_rel(&fine));
    println!("max rel error: wide {a:e}, fine {b:e}");
    assert!(a <= TOL && b <= TOL);
}

#[test]
fn edge_cases() {
    let xs = [
        0.0,
        f32::NAN,
        f32::NEG_INFINITY,
        -200.0,
        200.0,
        f32::INFINITY,
        -87.3,
    ];
    let mut out = [0.0; 7];
    fast_exp_simd(&xs, &mut out).unwrap();
    assert_eq!(out[0], 1.0);
    assert!(out[1].is_nan());
    assert!(out[2] < 1.3e-38 && out[2] >= 0.0);
    assert!(out[3] < 1.3e-38);
    // Above the clamp: large (finite on the SIMD path, +inf from libm without it).
    assert!(out[4] > 1e38 && out[5] > 1e38);
    assert!(rel(out[6], libm::expf(-87.3)) <= TOL);
    assert_eq!(fast_exp_f32(0.0), 1.0);
    assert_eq!(
        fast_exp_simd(&xs, &mut out[..3]),
        Err(SimdError::LengthMismatch)
    );
}

#[test]
fn with_level_matches_default() {
    let xs: Vec<f32> = (0..37).map(|i| i as f32 * 0.37 - 7.0).collect();
    let (mut a, mut b) = (vec![0.0; 37], vec![0.0; 37]);
    fast_exp_simd(&xs, &mut a).unwrap();
    fast_exp_simd_with(level(), &xs, &mut b).unwrap();
    assert_eq!(a, b);
}

proptest! {
    #[test]
    fn random_inputs_match_expf(xs in proptest::collection::vec(-87.0f32..88.0, 0..70)) {
        prop_assert!(max_rel(&xs) <= TOL);
    }
}
