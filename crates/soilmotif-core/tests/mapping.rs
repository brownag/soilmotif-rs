mod support;

use serde_json::{json, Value};
use soilmotif_core::mapping::{depth_to_mass, horizon_mass, mass_to_depth, MappingError};

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn bounds(value: &Value) -> Vec<(f64, f64)> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| (v[0].as_f64().unwrap(), v[1].as_f64().unwrap()))
        .collect()
}

#[test]
fn replays_all_mapping_goldens() {
    let document = support::load_golden("mapping");
    let cases = document["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 3);
    support::assert_golden_cases(&document, |name, expected, rtol, atol| {
        let case = cases.iter().find(|case| case["name"] == name).unwrap();
        let inputs = &case["inputs"];
        let actual = match case["function"].as_str().unwrap() {
            "depth_to_mass" => {
                let profile = bounds(&inputs["bounds_z"]);
                let dm = numbers(&inputs["dm"]);
                json!(numbers(&inputs["z"])
                    .iter()
                    .map(|&z| depth_to_mass(z, &profile, &dm).unwrap())
                    .collect::<Vec<_>>())
            }
            "mass_to_depth" => {
                let profile = bounds(&inputs["bounds_z"]);
                let dm = numbers(&inputs["dm"]);
                json!(numbers(&inputs["m"])
                    .iter()
                    .map(|&m| mass_to_depth(m, &profile, &dm, 0.0).unwrap())
                    .collect::<Vec<_>>())
            }
            "horizon_mass" => {
                let tops = numbers(&inputs["tops"]);
                let bottoms = numbers(&inputs["bottoms"]);
                let bd = numbers(&inputs["bd"]);
                let rf = numbers(&inputs["rf"]);
                json!(tops
                    .iter()
                    .zip(bottoms.iter().zip(bd.iter().zip(&rf)))
                    .map(|(&top, (&bottom, (&bd, &rf)))| {
                        horizon_mass(top, bottom, bd, rf).unwrap()
                    })
                    .collect::<Vec<_>>())
            }
            function => panic!("unknown mapping golden function `{function}`"),
        };
        support::assert_numeric_close(name, "actual", &actual, expected, rtol, atol);
    });
}

#[test]
fn strict_rock_crossing_padding_and_empty_profile() {
    let profile = [
        (0.0, 10.0),
        (10.0, 20.0),
        (20.0, 30.0),
        (30.0, 40.0),
        (40.0, 50.0),
        (50.0, 60.0),
        (60.0, 60.0),
    ];
    let dm = [12.0, 12.0, 0.0, 15.0, 15.0, 15.0, 0.0];
    assert_eq!(mass_to_depth(24.0, &profile, &dm, 0.0), Ok(20.0));
    assert!((mass_to_depth(24.01, &profile, &dm, 0.0).unwrap() - 30.006666666666668).abs() < 1e-12);
    assert_eq!(mass_to_depth(69.0, &profile, &dm, 0.0), Ok(60.0));
    assert_eq!(depth_to_mass(25.0, &[], &[]), Ok(0.0));
    assert_eq!(mass_to_depth(25.0, &[], &[], 0.0), Ok(0.0));
}

#[test]
fn safe_denominator_selector_handles_large_inactive_mass() {
    let profile = [(0.0, 1.0)];
    let dm = [2.0_f64.powi(54)];
    assert_eq!(mass_to_depth(0.0, &profile, &dm, 2.0_f64.powi(55)), Ok(0.0));
}

#[test]
fn handles_all_rock_padding_and_shallow_bedrock() {
    for (profile, dm) in [
        (&[(0.0, 10.0), (10.0, 20.0)][..], &[0.0, 0.0][..]),
        (&[(0.0, 0.0), (0.0, 0.0)][..], &[0.0, 0.0][..]),
        (
            &[(0.0, 10.0), (10.0, 10.0), (10.0, 10.0)][..],
            &[12.0, 0.0, 0.0][..],
        ),
    ] {
        for z in [-10.0, 0.0, 5.0, 100.0] {
            assert!(depth_to_mass(z, profile, dm).unwrap().is_finite());
        }
        for m in [-1.0, 0.0, 1.0, 100.0] {
            assert!(mass_to_depth(m, profile, dm, 0.0).unwrap().is_finite());
        }
    }
}

#[test]
fn monotone_and_inverse_closure_away_from_rock() {
    let profile = [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 40.0)];
    let dm = [12.0, 12.0, 15.0, 15.0];
    let mut previous = 0.0;
    for i in 0..=40 {
        let z = i as f64;
        let mass = depth_to_mass(z, &profile, &dm).unwrap();
        assert!(mass >= previous);
        let round_trip = depth_to_mass(
            mass_to_depth(mass, &profile, &dm, 0.0).unwrap(),
            &profile,
            &dm,
        )
        .unwrap();
        assert!((round_trip - mass).abs() < 1e-12);
        previous = mass;
    }
}

#[test]
fn rejects_invalid_profiles_and_thresholds() {
    assert_eq!(
        depth_to_mass(1.0, &[(1.0, 2.0)], &[1.0]),
        Err(MappingError::InvalidGeometry)
    );
    assert_eq!(
        depth_to_mass(1.0, &[(0.0, 1.0), (2.0, 3.0)], &[1.0, 1.0]),
        Err(MappingError::InvalidGeometry)
    );
    assert_eq!(
        depth_to_mass(1.0, &[(0.0, 0.0)], &[1.0]),
        Err(MappingError::InvalidMass)
    );
    assert_eq!(
        mass_to_depth(1.0, &[(0.0, 1.0)], &[1.0], -1.0),
        Err(MappingError::InvalidEpsilon)
    );
    assert_eq!(
        mass_to_depth(1.0, &[(0.0, 1.0), (1.0, 2.0)], &[f64::MAX, f64::MAX], 0.0),
        Err(MappingError::AggregateMassOverflow)
    );
}

#[test]
fn horizon_mass_uses_documented_units() {
    assert_eq!(horizon_mass(0.0, 10.0, 1.2, 0.0), Ok(12.0));
    assert_eq!(horizon_mass(20.0, 30.0, 1.5, 1.0), Ok(0.0));
}
