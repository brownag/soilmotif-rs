mod support;

use serde_json::Value;
use soilmotif_core::fpca::{integral, BasisTableRef, FpcaError};

fn vector(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn golden_integral_cases() {
    let doc = support::load_golden("fpca");
    let cases = doc["cases"].as_array().unwrap().clone();
    support::assert_golden_cases(&doc, |name, expected, rtol, atol| {
        let case = cases.iter().find(|c| c["name"] == name).unwrap();
        let inputs = &case["inputs"];
        // Flatten the nested K x G table row-major.
        let flat: Vec<f64> = inputs["phi_antideriv_table"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(vector)
            .collect();
        let grid = vector(&inputs["z_grid"]);
        let table = BasisTableRef {
            z_grid: &grid,
            antideriv: &flat,
        };
        let got = integral(
            table,
            &vector(&inputs["scores"]),
            inputs["z0"].as_f64().unwrap(),
            inputs["z1"].as_f64().unwrap(),
        )
        .unwrap();
        support::assert_numeric_close(name, "", &serde_json::json!(got), expected, rtol, atol);
    });
}

const GRID: [f64; 4] = [0.0, 1.0, 3.0, 4.0];
const TABLE: [f64; 8] = [0.0, 1.0, 5.0, 6.0, 0.0, -2.0, -2.0, 4.0];

fn table() -> BasisTableRef<'static> {
    BasisTableRef {
        z_grid: &GRID,
        antideriv: &TABLE,
    }
}

#[test]
fn nonuniform_grid_matches_hand_value() {
    // Row 0: Phi(0.5)=0.5, Phi(2)=3, Phi(4)=6. Row 1: Phi(0.5)=-1, Phi(2)=-2, Phi(4)=4.
    let v = integral(table(), &[2.0, 3.0], 0.5, 2.0).unwrap();
    assert!((v - (2.0 * 2.5 + 3.0 * -1.0)).abs() < 1e-14);
    let full = integral(table(), &[1.0, 1.0], 0.0, 4.0).unwrap();
    assert!((full - 10.0).abs() < 1e-14);
}

#[test]
fn reversed_interval_is_negated() {
    let s = [0.7, -1.3];
    let f = integral(table(), &s, 0.3, 3.5).unwrap();
    let r = integral(table(), &s, 3.5, 0.3).unwrap();
    assert_eq!(f, -r);
    assert!(f != 0.0);
}

#[test]
fn zero_length_and_empty_scores_are_zero() {
    assert_eq!(integral(table(), &[1.0, 2.0], 2.0, 2.0).unwrap(), 0.0);
    let empty = BasisTableRef {
        z_grid: &GRID,
        antideriv: &[],
    };
    assert_eq!(integral(empty, &[], 0.5, 3.0).unwrap(), 0.0);
    assert_eq!(
        integral(empty, &[], 5.0, 3.0),
        Err(FpcaError::EndpointOutOfRange)
    );
}

#[test]
fn endpoint_errors() {
    let s = [1.0, 1.0];
    for (a, b) in [(-0.1, 1.0), (1.0, -0.1), (0.0, 4.1), (4.1, 0.0)] {
        assert_eq!(
            integral(table(), &s, a, b),
            Err(FpcaError::EndpointOutOfRange)
        );
    }
}

#[test]
fn grid_and_dimension_errors() {
    let s = [1.0];
    let t = |z_grid: &'static [f64], antideriv: &'static [f64]| BasisTableRef { z_grid, antideriv };
    assert_eq!(
        integral(t(&[0.0], &[0.0]), &s, 0.0, 0.0),
        Err(FpcaError::InvalidGrid)
    );
    assert_eq!(
        integral(t(&[], &[]), &s, 0.0, 0.0),
        Err(FpcaError::InvalidGrid)
    );
    assert_eq!(
        integral(t(&[0.0, 0.0], &[0.0, 1.0]), &s, 0.0, 0.0),
        Err(FpcaError::InvalidGrid)
    );
    assert_eq!(
        integral(t(&[1.0, 0.0], &[0.0, 1.0]), &s, 0.5, 0.5),
        Err(FpcaError::InvalidGrid)
    );
    assert_eq!(
        integral(t(&[0.0, 1.0], &[0.0, 1.0, 2.0]), &s, 0.0, 1.0),
        Err(FpcaError::InvalidDimensions)
    );
    assert_eq!(
        integral(t(&[0.0, 1.0], &[0.0]), &s, 0.0, 1.0),
        Err(FpcaError::InvalidDimensions)
    );
    assert_eq!(
        integral(t(&[0.0, 1.0], &[0.0, 1.0]), &[], 0.0, 1.0),
        Err(FpcaError::InvalidDimensions)
    );
}

#[test]
fn non_finite_errors() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let ok = [1.0, 1.0];
    assert_eq!(
        integral(table(), &[nan, 1.0], 0.0, 1.0),
        Err(FpcaError::NonFiniteInput)
    );
    assert_eq!(
        integral(table(), &ok, nan, 1.0),
        Err(FpcaError::NonFiniteInput)
    );
    assert_eq!(
        integral(table(), &ok, 0.0, inf),
        Err(FpcaError::NonFiniteInput)
    );
    let mut bad = TABLE;
    bad[3] = inf;
    let t = BasisTableRef {
        z_grid: &GRID,
        antideriv: &bad,
    };
    assert_eq!(integral(t, &ok, 0.0, 1.0), Err(FpcaError::NonFiniteInput));
    let g = [0.0, nan, 2.0, 3.0];
    let t = BasisTableRef {
        z_grid: &g,
        antideriv: &TABLE,
    };
    assert_eq!(integral(t, &ok, 0.0, 1.0), Err(FpcaError::NonFiniteInput));
}
