mod support;

use proptest::prelude::*;
use soilmotif_core::ilr::{ilr_forward, ilr_inverse, IlrError};

fn parts(value: &serde_json::Value) -> [f64; 3] {
    let v: Vec<f64> = value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    [v[0], v[1], v[2]]
}

#[test]
fn golden_forward_cases() {
    let doc = support::load_golden("ilr");
    let cases = doc["cases"].as_array().unwrap().clone();
    support::assert_golden_cases(&doc, |name, expected, rtol, atol| {
        let case = cases.iter().find(|c| c["name"] == name).unwrap();
        assert_eq!(case["function"], "forward");
        let z = ilr_forward(parts(&case["inputs"]["composition"])).unwrap();
        support::assert_numeric_close(name, "", &serde_json::json!(z), expected, rtol, atol);
    });
}

#[test]
fn forward_errors() {
    assert_eq!(ilr_forward([0.0, 0.5, 0.5]), Err(IlrError::NonPositivePart));
    assert_eq!(
        ilr_forward([0.5, -0.1, 0.6]),
        Err(IlrError::NonPositivePart)
    );
    assert_eq!(
        ilr_forward([0.5, 0.5, -0.0]),
        Err(IlrError::NonPositivePart)
    );
    assert_eq!(
        ilr_forward([f64::NAN, 0.5, 0.5]),
        Err(IlrError::NonFiniteInput)
    );
    assert_eq!(
        ilr_forward([0.5, f64::INFINITY, 0.5]),
        Err(IlrError::NonFiniteInput)
    );
}

#[test]
fn inverse_errors() {
    assert_eq!(ilr_inverse([f64::NAN, 0.0]), Err(IlrError::NonFiniteInput));
    assert_eq!(
        ilr_inverse([0.0, f64::NEG_INFINITY]),
        Err(IlrError::NonFiniteInput)
    );
}

#[test]
fn inverse_origin_is_uniform() {
    let x = ilr_inverse([0.0, 0.0]).unwrap();
    for p in x {
        assert!((p - 1.0 / 3.0).abs() < 1e-15);
    }
}

#[test]
fn inverse_finite_and_closed_for_large_coordinates() {
    for z in [
        [1e3, -1e3],
        [-1e6, 1e6],
        [1e300, 1e300],
        [-1e300, 1e300],
        [1e308, -1e308],
    ] {
        let x = ilr_inverse(z).unwrap();
        assert!(x.iter().all(|p| p.is_finite() && *p >= 0.0), "{z:?} {x:?}");
        assert!((x.iter().sum::<f64>() - 1.0).abs() <= 1e-12, "{z:?} {x:?}");
    }
}

// Measured max relative per-part round-trip error over 200k cases (parts down to
// 1e-12 relative to the largest): 1.4e-14. The bound leaves ~70x margin.
const ROUND_TRIP_RTOL: f64 = 1e-12;

proptest! {
    #[test]
    fn round_trip_and_closure(
        raw in prop::array::uniform3(prop_oneof![1e-12f64..1e-9, 1e-9..1.0, 1.0..1e3]),
    ) {
        let total: f64 = raw.iter().sum();
        let x = [raw[0] / total, raw[1] / total, raw[2] / total];
        let back = ilr_inverse(ilr_forward(x).unwrap()).unwrap();
        prop_assert!((back.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
        for (b, a) in back.iter().zip(x) {
            prop_assert!(*b > 0.0);
            prop_assert!((b - a).abs() <= ROUND_TRIP_RTOL * a, "{back:?} vs {x:?}");
        }
    }
}
