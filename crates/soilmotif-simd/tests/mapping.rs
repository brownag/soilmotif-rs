use proptest::prelude::*;
use soilmotif_core::mapping::{depth_to_mass, mass_to_depth};
use soilmotif_simd::mapping::*;
use soilmotif_simd::{level, SimdError, MAX_H};

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * b.abs().max(1.0)
}

/// Run both kernels for many profiles of identical `h` (padded) against core.
/// `profiles[p] = (bounds, dm)`, `qz/qm[p]` queries.
fn check_batch(profiles: &[(Vec<(f64, f64)>, Vec<f64>)], qz: &[f64], qm: &[f64], eps: f64) {
    let n = profiles.len();
    let h = profiles.iter().map(|p| p.1.len()).max().unwrap_or(0);
    let (mut top, mut bot, mut dm) = (vec![0.0; h * n], vec![0.0; h * n], vec![0.0; h * n]);
    for (p, (b, d)) in profiles.iter().enumerate() {
        let last = b.last().map_or(0.0, |x| x.1);
        for j in 0..h {
            let (t, bo, m) = b.get(j).map_or((last, last, 0.0), |x| (x.0, x.1, d[j]));
            (top[j * n + p], bot[j * n + p], dm[j * n + p]) = (t, bo, m);
        }
    }
    let soa = ProfileSoa {
        n,
        h,
        top: &top,
        bottom: &bot,
        dm: &dm,
    };
    let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
    depth_to_mass_batch(&soa, qz, &mut a).unwrap();
    mass_to_depth_batch(&soa, qm, eps, &mut b).unwrap();
    let (mut a2, mut b2) = (vec![0.0; n], vec![0.0; n]);
    depth_to_mass_batch_with(level(), &soa, qz, &mut a2).unwrap();
    mass_to_depth_batch_with(level(), &soa, qm, eps, &mut b2).unwrap();
    assert_eq!((&a, &b), (&a2, &b2));
    for (p, (bz, d)) in profiles.iter().enumerate() {
        let want = depth_to_mass(qz[p], bz, d).unwrap();
        assert!(
            a[p].is_finite() && close(a[p], want),
            "d2m {p}: {} vs {want}",
            a[p]
        );
        let want = mass_to_depth(qm[p], bz, d, eps).unwrap();
        assert!(
            b[p].is_finite() && close(b[p], want),
            "m2d {p}: {} vs {want}",
            b[p]
        );
    }
}

fn nums(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn goldens() {
    let g: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/golden/mapping.json")).unwrap();
    let mut seen = 0;
    for c in g["cases"].as_array().unwrap() {
        let f = c["function"].as_str().unwrap();
        if f != "depth_to_mass" && f != "mass_to_depth" {
            continue;
        }
        let i = &c["inputs"];
        let bounds: Vec<(f64, f64)> = i["bounds_z"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| (b[0].as_f64().unwrap(), b[1].as_f64().unwrap()))
            .collect();
        let dm = nums(&i["dm"]);
        let expected = nums(&c["expected"]);
        let q = nums(&i[if f == "depth_to_mass" { "z" } else { "m" }]);
        let profile = (bounds, dm);
        // One profile per query; n = q.len() profiles sharing the same horizons.
        let profiles = vec![profile; q.len()];
        let eps = c["inputs"]["eps"].as_f64().unwrap_or(0.0);
        let n = q.len();
        let h = profiles[0].1.len();
        let rep = |f: fn(&(f64, f64)) -> f64| -> Vec<f64> {
            (0..h)
                .flat_map(|j| (0..n).map(move |_| j))
                .map(|j| f(&profiles[0].0[j]))
                .collect()
        };
        let (top, bot) = (rep(|b| b.0), rep(|b| b.1));
        let dmv: Vec<f64> = (0..h)
            .flat_map(|j| (0..n).map(move |_| j))
            .map(|j| profiles[0].1[j])
            .collect();
        let soa = ProfileSoa {
            n,
            h,
            top: &top,
            bottom: &bot,
            dm: &dmv,
        };
        let mut out = vec![0.0; n];
        if f == "depth_to_mass" {
            depth_to_mass_batch(&soa, &q, &mut out).unwrap();
        } else {
            mass_to_depth_batch(&soa, &q, eps, &mut out).unwrap();
        }
        let (rtol, atol) = (c["rtol"].as_f64().unwrap(), c["atol"].as_f64().unwrap());
        for (o, e) in out.iter().zip(&expected) {
            assert!(
                (o - e).abs() <= atol + rtol.max(1e-12) * e.abs().max(1.0),
                "{}: {o} vs {e}",
                c["name"]
            );
        }
        let (zq, mq) = if f == "depth_to_mass" {
            (q.clone(), vec![0.0; n])
        } else {
            (vec![0.0; n], q.clone())
        };
        check_batch(&profiles, &zq, &mq, eps);
        seen += 1;
    }
    assert!(seen >= 2);
}

#[test]
fn rock_padding_and_shallow_bedrock() {
    let rock = (
        vec![(0.0, 10.0), (10.0, 20.0), (20.0, 20.0)],
        vec![0.0, 0.0, 0.0],
    );
    let shallow = (vec![(0.0, 5.0), (5.0, 5.0)], vec![3.0, 0.0]);
    let normal = (vec![(0.0, 10.0), (10.0, 30.0)], vec![10.0, 20.0]);
    let ps = vec![rock, shallow, normal];
    check_batch(&ps, &[0.0, 100.0, 15.0], &[0.0, 100.0, 15.0], 0.0);
    check_batch(&ps, &[7.0, 5.0, 30.0], &[1.0, 3.0, 0.0], 1e-3);
}

#[test]
fn nan_propagates() {
    let (top, bot, dm) = ([0.0; 2], [10.0; 2], [5.0; 2]);
    let soa = ProfileSoa {
        n: 2,
        h: 1,
        top: &top,
        bottom: &bot,
        dm: &dm,
    };
    let mut out = [0.0; 2];
    depth_to_mass_batch(&soa, &[f64::NAN, 5.0], &mut out).unwrap();
    assert!(out[0].is_nan() && out[1] == 2.5);
    mass_to_depth_batch(&soa, &[1.0, f64::NAN], 0.0, &mut out).unwrap();
    assert!(out[1].is_nan() && out[0] == 2.0);
}

#[test]
fn errors() {
    let v = [0.0; 4];
    let soa = ProfileSoa {
        n: 2,
        h: 2,
        top: &v,
        bottom: &v,
        dm: &v,
    };
    let mut out = [0.0; 2];
    assert_eq!(
        depth_to_mass_batch(&soa, &[0.0], &mut out),
        Err(SimdError::LengthMismatch)
    );
    assert_eq!(
        mass_to_depth_batch(&soa, &[0.0; 2], 0.0, &mut out[..1]),
        Err(SimdError::LengthMismatch)
    );
    let big = vec![0.0; (MAX_H + 1) * 2];
    let soa = ProfileSoa {
        n: 2,
        h: MAX_H + 1,
        top: &big,
        bottom: &big,
        dm: &big,
    };
    assert_eq!(
        depth_to_mass_batch(&soa, &[0.0; 2], &mut out),
        Err(SimdError::TooManyHorizons)
    );
}

fn profile() -> impl Strategy<Value = (Vec<(f64, f64)>, Vec<f64>, f64, f64)> {
    (
        prop::collection::vec((0.0f64..40.0, prop_oneof![Just(0.0), 0.0f64..30.0]), 1..=12),
        0.0f64..1.0,
        0.0f64..1.0,
    )
        .prop_map(|(hs, a, b)| {
            let (mut z, mut bounds, mut dm) = (0.0, vec![], vec![]);
            for (t, m) in hs {
                bounds.push((z, z + t));
                z += t;
                dm.push(m);
            }
            let tm: f64 = dm.iter().sum();
            (bounds, dm, a * (z + 5.0), b * (tm + 5.0))
        })
}

proptest! {
    #[test]
    fn matches_core(ps in prop::collection::vec(profile(), 0..70), eps in prop_oneof![Just(0.0), 0.0f64..2.0]) {
        let profiles: Vec<_> = ps.iter().map(|p| (p.0.clone(), p.1.clone())).collect();
        let qz: Vec<f64> = ps.iter().map(|p| p.2).collect();
        let qm: Vec<f64> = ps.iter().map(|p| p.3).collect();
        check_batch(&profiles, &qz, &qm, eps);
    }
}
