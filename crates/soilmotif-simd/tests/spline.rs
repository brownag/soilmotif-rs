use proptest::prelude::*;
use serde_json::Value;
use soilmotif_core::integrate::stock_mass_space;
use soilmotif_core::spline::evaluate;
use soilmotif_core::{ClampPolicy, QuadCoeffs};
use soilmotif_simd::spline::{
    eval_batch, eval_batch_with, stock_batch, stock_batch_with, SplineSoa,
};
use soilmotif_simd::{level, SimdError, MAX_H};

/// Parity tolerance: kernels widen f32 bounds/coefficients exactly (ADR 0002) and
/// differ from core only by f64 FMA / operation order.
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * b.abs().max(1.0)
}

/// One profile: edges (nseg + 1) and one coefficient row per segment.
type Profile = (Vec<f32>, Vec<QuadCoeffs>);

struct Owned {
    n: usize,
    h: usize,
    nseg: Vec<u32>,
    bounds: Vec<f32>,
    c: [Vec<f32>; 3],
}

impl Owned {
    /// h-major SoA; padding repeats the last edge with `pad` coefficients.
    fn new(profiles: &[Profile], h: usize, pad: f32) -> Self {
        let n = profiles.len();
        let mut o = Owned {
            n,
            h,
            nseg: profiles.iter().map(|p| p.1.len() as u32).collect(),
            bounds: vec![0.0; (h + 1) * n],
            c: [vec![pad; h * n], vec![pad; h * n], vec![pad; h * n]],
        };
        for (p, (b, segs)) in profiles.iter().enumerate() {
            for j in 0..=h {
                o.bounds[j * n + p] = b[j.min(b.len() - 1)];
            }
            for (j, q) in segs.iter().enumerate() {
                o.c[0][j * n + p] = q.c0;
                o.c[1][j * n + p] = q.c1;
                o.c[2][j * n + p] = q.c2;
            }
        }
        o
    }
    fn soa(&self) -> SplineSoa<'_> {
        SplineSoa {
            n: self.n,
            h: self.h,
            nseg: &self.nseg,
            bounds: &self.bounds,
            c0: &self.c[0],
            c1: &self.c[1],
            c2: &self.c[2],
        }
    }
}

fn check_eval(profiles: &[Profile], h: usize, xs: &[f64]) {
    let o = Owned::new(profiles, h, 0.0);
    let mut out = vec![0.0; xs.len()];
    eval_batch(&o.soa(), xs, &mut out).unwrap();
    for (p, (b, segs)) in profiles.iter().enumerate() {
        let want = evaluate(segs, b, xs[p], ClampPolicy::None).unwrap();
        assert!(
            close(out[p], want),
            "eval p={p} x={} {} vs {want}",
            xs[p],
            out[p]
        );
    }
}

fn check_stock(profiles: &[Profile], h: usize, pad: f32, a: &[f64], b: &[f64]) {
    let o = Owned::new(profiles, h, pad);
    let mut out = vec![0.0; a.len()];
    stock_batch(&o.soa(), a, b, &mut out).unwrap();
    for (p, (e, segs)) in profiles.iter().enumerate() {
        let want = stock_mass_space(segs, e, a[p], b[p]).unwrap();
        assert!(close(out[p], want), "stock p={p} {} vs {want}", out[p]);
    }
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn quads(v: &Value) -> Vec<QuadCoeffs> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let r = nums(r);
            QuadCoeffs {
                c0: r[0] as f32,
                c1: r[1] as f32,
                c2: r[2] as f32,
            }
        })
        .collect()
}

fn cases(json: &str) -> Vec<Value> {
    let d: Value = serde_json::from_str(json).unwrap();
    d["cases"].as_array().unwrap().clone()
}

#[test]
fn integrate_goldens() {
    let json = include_str!("../../../tests/golden/integrate.json");
    for c in cases(json) {
        if c["function"] != "stock_mass_space" {
            continue;
        }
        let i = &c["inputs"];
        let segs = quads(&i["segments_m"]);
        let edges: Vec<f32> = nums(&i["bounds_m"]).iter().map(|&v| v as f32).collect();
        let (a, b) = (i["m_a"].as_f64().unwrap(), i["m_b"].as_f64().unwrap());
        let want = c["expected"].as_f64().unwrap();
        let h = segs.len();
        let (o_segs, o_edges) = (segs.clone(), edges.clone());
        let o = Owned::new(&[(edges, segs)], h, 0.0);
        let mut out = [0.0];
        stock_batch(&o.soa(), &[a], &[b], &mut out).unwrap();
        // Goldens hold f64 coefficients; narrowing to f32 shifts nonzero stocks by
        // <= 9.54e-9 (same 2e-8 allowance as core's integrate test). Exact parity
        // is against core on the same f32 inputs.
        assert!(
            (out[0] - want).abs() <= 1e-12 + 1e-12 * want.abs() + 2e-8,
            "{}",
            c["name"]
        );
        let core = stock_mass_space(&o_segs, &o_edges, a, b).unwrap();
        assert!(
            close(out[0], core),
            "{}: {} vs core {core}",
            c["name"],
            out[0]
        );
    }
}

#[test]
fn spline_golden_fits_match_core_evaluate() {
    let json = include_str!("../../../tests/golden/spline.json");
    for c in cases(json) {
        let e = &c["expected"];
        let segs = quads(&e["segments"]);
        let edges: Vec<f32> = nums(&e["bounds"]).iter().map(|&v| v as f32).collect();
        // Knots, midpoints and both ends (the last edge is in the closed domain).
        let mut xs: Vec<f64> = edges.iter().map(|&v| f64::from(v)).collect();
        xs.extend(
            edges
                .windows(2)
                .map(|w| (f64::from(w[0]) + f64::from(w[1])) / 2.0),
        );
        let prof: Vec<Profile> = xs.iter().map(|_| (edges.clone(), segs.clone())).collect();
        check_eval(&prof, segs.len() + 2, &xs);
        let ones = vec![0.0; xs.len()];
        let top = f64::from(*edges.last().unwrap());
        check_stock(&prof, segs.len(), 0.0, &ones, &vec![top; xs.len()]);
    }
}

fn profile(h: usize) -> impl Strategy<Value = Profile> {
    (1..=h).prop_flat_map(|k| {
        (
            0.0f32..5.0,
            prop::collection::vec(0.05f32..20.0, k),
            prop::collection::vec((-50.0f32..50.0, -10.0f32..10.0, -1.0f32..1.0), k),
        )
            .prop_map(|(t, w, c)| {
                let mut edges = vec![t];
                for d in w {
                    edges.push(edges.last().unwrap() + d);
                }
                let segs = c
                    .into_iter()
                    .map(|(c0, c1, c2)| QuadCoeffs { c0, c1, c2 })
                    .collect();
                (edges, segs)
            })
    })
}

proptest! {
    #[test]
    fn matches_core(
        h in prop::sample::select(vec![1usize, 2, 3, 4, 5, 6, 7, 8, 12]),
        seed in prop::collection::vec((0.0f64..1.0, -0.2f64..1.2, -0.2f64..1.2), 0..40),
        profs in prop::collection::vec(profile(12), 40),
    ) {
        // Truncate each generated profile to at most h segments.
        let profiles: Vec<Profile> = profs
            .iter()
            .take(seed.len())
            .map(|(e, s)| {
                let k = s.len().min(h);
                (e[..=k].to_vec(), s[..k].to_vec())
            })
            .collect();
        let at = |p: usize, f: f64| {
            let (e, _) = &profiles[p];
            f64::from(e[0]) + f * f64::from(e[e.len() - 1] - e[0])
        };
        let xs: Vec<f64> = (0..profiles.len()).map(|p| at(p, seed[p].0)).collect();
        check_eval(&profiles, h, &xs);
        let a: Vec<f64> = (0..profiles.len()).map(|p| at(p, seed[p].1)).collect();
        let b: Vec<f64> = (0..profiles.len()).map(|p| at(p, seed[p].2)).collect();
        check_stock(&profiles, h, 0.0, &a, &b);
    }
}

#[test]
fn edges() {
    let prof: Profile = (
        vec![0.0, 1.0, 3.0],
        vec![
            QuadCoeffs {
                c0: 1.0,
                c1: 2.0,
                c2: 3.0
            };
            2
        ],
    );
    let o = Owned::new(&[prof.clone(), prof.clone(), prof.clone()], 3, f32::NAN);
    let s = o.soa();
    // NaN padding in unused segments never leaks into stock.
    let mut out = [0.0; 3];
    stock_batch(&s, &[0.0; 3], &[9.0; 3], &mut out).unwrap();
    assert!(out.iter().all(|v| v.is_finite()));
    // NaN x gives NaN.
    eval_batch(&s, &[f64::NAN, 0.5, 3.0], &mut out).unwrap();
    assert!(out[0].is_nan() && out[1].is_finite() && out[2].is_finite());
    // `_with(level())` equals the default entry.
    let mut o2 = [0.0; 3];
    eval_batch_with(level(), &s, &[0.1, 0.5, 3.0], &mut o2).unwrap();
    eval_batch(&s, &[0.1, 0.5, 3.0], &mut out).unwrap();
    assert_eq!(out, o2);
    stock_batch_with(level(), &s, &[0.0; 3], &[2.0; 3], &mut o2).unwrap();
    stock_batch(&s, &[0.0; 3], &[2.0; 3], &mut out).unwrap();
    assert_eq!(out, o2);
    // Length mismatch.
    assert_eq!(
        eval_batch(&s, &[0.0; 2], &mut out),
        Err(SimdError::LengthMismatch)
    );
    assert_eq!(
        stock_batch(&s, &[0.0; 3], &[0.0; 2], &mut out),
        Err(SimdError::LengthMismatch)
    );
}

#[test]
fn zero_horizons_write_zero_after_length_validation() {
    let profiles = vec![(vec![0.0], vec![]); 3];
    let o = Owned::new(&profiles, 0, 0.0);
    let s = o.soa();
    let xs = [0.0; 3];
    let masses_a = [0.0; 3];
    let masses_b = [1.0; 3];
    let mut out = [f64::NAN; 3];

    eval_batch(&s, &xs, &mut out).unwrap();
    assert_eq!(out, [0.0; 3]);
    out.fill(f64::NAN);
    eval_batch_with(level(), &s, &xs, &mut out).unwrap();
    assert_eq!(out, [0.0; 3]);

    out.fill(f64::NAN);
    stock_batch(&s, &masses_a, &masses_b, &mut out).unwrap();
    assert_eq!(out, [0.0; 3]);
    out.fill(f64::NAN);
    stock_batch_with(level(), &s, &masses_a, &masses_b, &mut out).unwrap();
    assert_eq!(out, [0.0; 3]);

    assert_eq!(
        eval_batch_with(level(), &s, &xs, &mut out[..2]),
        Err(SimdError::LengthMismatch)
    );
    assert_eq!(
        stock_batch_with(level(), &s, &masses_a, &masses_b, &mut out[..2]),
        Err(SimdError::LengthMismatch)
    );
}

#[test]
fn n_zero_and_too_many_horizons() {
    let empty = SplineSoa {
        n: 0,
        h: 2,
        nseg: &[],
        bounds: &[],
        c0: &[],
        c1: &[],
        c2: &[],
    };
    assert_eq!(eval_batch(&empty, &[], &mut []), Ok(()));
    let z = SplineSoa {
        n: 0,
        h: 0,
        ..empty
    };
    assert_eq!(eval_batch(&z, &[], &mut []), Ok(()));
    let big = SplineSoa { h: MAX_H + 1, ..z };
    assert_eq!(
        eval_batch(&big, &[], &mut []),
        Err(SimdError::TooManyHorizons)
    );
    assert_eq!(
        stock_batch(&big, &[], &[], &mut []),
        Err(SimdError::TooManyHorizons)
    );
}
