//! Reference math for `soilmotif.draws.v1` stock quantiles, following README.md.
//!
//! The shape is evaluated with `soilmotif_core::shape::eval_shape`; the integral uses the same
//! 4-point Gauss-Legendre rule as `soilmotif-core`'s private `integrate::gl4`.

use std::fs;
use std::path::Path;

use soilmotif_core::shape::{eval_shape, ShapeKind};

/// Gauss-Legendre 4-point (node, weight) pairs, copied from `gl4` in `crates/soilmotif-core/src/integrate.rs`.
const GL4: [(f64, f64); 4] = [
    (-0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
    (-0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
    (0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
    (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
];

const QUANTILES: [f64; 3] = [0.1, 0.5, 0.9];

/// A loaded case. `params` is `[P][N][2]`, `mask` is `[P][N]`, `pixels` is `[P][5]`.
#[derive(Debug, Clone)]
pub struct Case {
    pub p: usize,
    pub n: usize,
    pub z_a: f64,
    pub z_b: f64,
    pub ascending: bool,
    pub params: Vec<f64>,
    pub mask: Vec<u32>,
    pub pixels: Vec<f64>,
}

/// Load a case directory, validating lengths and finiteness of the bounds.
pub fn load(dir: &Path) -> Result<Case, String> {
    let meta_path = dir.join("case.json");
    let meta: serde_json::Value = serde_json::from_slice(
        &fs::read(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?,
    )
    .map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let field = |k: &str| meta.get(k).ok_or_else(|| format!("case.json: missing {k}"));
    let p = field("P")?
        .as_u64()
        .ok_or("case.json: P is not an integer")? as usize;
    let n = field("N")?
        .as_u64()
        .ok_or("case.json: N is not an integer")? as usize;
    let z_a = field("z_a")?
        .as_f64()
        .ok_or("case.json: z_a is not a number")?;
    let z_b = field("z_b")?
        .as_f64()
        .ok_or("case.json: z_b is not a number")?;
    let ascending = field("ascending")?
        .as_bool()
        .ok_or("case.json: ascending is not a bool")?;
    if !z_a.is_finite() || !z_b.is_finite() {
        return Err("case.json: z_a and z_b must be finite".into());
    }
    let params = read_f64(&dir.join("params.f64"), p * n * 2)?;
    let pixels = read_f64(&dir.join("pixels.f64"), p * 5)?;
    let mask = read_u32(&dir.join("mask.u32"), p * n)?;
    Ok(Case {
        p,
        n,
        z_a,
        z_b,
        ascending,
        params,
        mask,
        pixels,
    })
}

fn read_bytes(path: &Path, bytes_expected: usize) -> Result<Vec<u8>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() != bytes_expected {
        return Err(format!(
            "{}: {} bytes, expected {bytes_expected}",
            path.display(),
            bytes.len()
        ));
    }
    Ok(bytes)
}

fn read_f64(path: &Path, count: usize) -> Result<Vec<f64>, String> {
    let bytes = read_bytes(path, count * 8)?;
    Ok(bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn read_u32(path: &Path, count: usize) -> Result<Vec<u32>, String> {
    let bytes = read_bytes(path, count * 4)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Integral over `[lo, hi]` of `value(d) = obs_min + f(d) * (obs_max - obs_min)` (or `obs_min`
/// when the observed range is below 1e-10), where `f` is the `wetting_front` shape on
/// `[start, end]`. The interval is cut at `start`, `(start + end) / 2` and `end`; GL4 is applied
/// to each piece. Empty or reversed intervals give 0.
pub fn draw_integral(
    start: f64,
    end: f64,
    lo: f64,
    hi: f64,
    ascending: bool,
    obs_min: f64,
    obs_max: f64,
) -> Result<f64, String> {
    if !(hi > lo) {
        return Ok(0.0);
    }
    let mid = (start + end) / 2.0;
    let mut cuts = [lo, hi, start, mid, end].map(|x| x.clamp(lo, hi));
    cuts.sort_by(f64::total_cmp);
    let range = obs_max - obs_min;
    let tiny = range < 1e-10;
    let mut total = 0.0;
    for pair in cuts.windows(2) {
        let (x0, x1) = (pair[0], pair[1]);
        if !(x1 > x0) {
            continue;
        }
        let width = x1 - x0;
        let half = width / 2.0;
        let mut nodes = [0.0; 4];
        for (slot, (node, _)) in nodes.iter_mut().zip(GL4) {
            *slot = x0 + half * (1.0 + node);
        }
        let mut f = [0.0; 4];
        eval_shape(
            ShapeKind::WettingFront,
            &nodes,
            &[start, end],
            ascending,
            &mut f,
            &mut [],
        )
        .map_err(|e| format!("eval_shape: {e:?}"))?;
        let mut sum = 0.0;
        for (fk, (_, weight)) in f.iter().zip(GL4) {
            let value = if tiny { obs_min } else { obs_min + range * fk };
            sum += weight * value;
        }
        total += width * (sum / 2.0);
    }
    Ok(total)
}

/// Linear quantile of sorted values, as in `linear_quantile` in
/// `src/rust/tests/uncertainty_contract.rs` in the {soilmotif} R package.
pub fn linear_quantile(sorted: &[f64], q: f64) -> f64 {
    assert!(!sorted.is_empty());
    assert!((0.0..=1.0).contains(&q));
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// `[p10, p50, p90]` for pixel `p`. `stocks` is scratch space reused across pixels.
pub fn pixel_quantiles(case: &Case, p: usize, stocks: &mut Vec<f64>) -> Result<[f64; 3], String> {
    let nan = [f64::NAN; 3];
    let px = &case.pixels[p * 5..p * 5 + 5];
    let (obs_min, obs_max, bd, rf, z_max) = (px[0], px[1], px[2], px[3], px[4]);
    if !px.iter().all(|x| x.is_finite()) {
        return Ok(nan);
    }
    let lo = case.z_a.max(0.0);
    let hi = case.z_b.min(z_max);
    let factor = 0.1 * bd * (1.0 - rf).clamp(0.0, 1.0);
    stocks.clear();
    for n in 0..case.n {
        if case.mask[p * case.n + n] != 1 {
            continue;
        }
        let start = case.params[(p * case.n + n) * 2];
        let end = case.params[(p * case.n + n) * 2 + 1];
        if !start.is_finite() || !end.is_finite() || start >= end {
            continue;
        }
        let integral = draw_integral(start, end, lo, hi, case.ascending, obs_min, obs_max)?;
        stocks.push(factor * integral);
    }
    if stocks.is_empty() {
        return Ok(nan);
    }
    stocks.sort_by(f64::total_cmp);
    Ok(QUANTILES.map(|q| linear_quantile(stocks, q)))
}

/// Quantiles for every pixel, `[P][3]` row-major.
pub fn quantiles(case: &Case) -> Result<Vec<f64>, String> {
    let mut out = Vec::with_capacity(case.p * 3);
    let mut scratch = Vec::with_capacity(case.n);
    for p in 0..case.p {
        out.extend_from_slice(&pixel_quantiles(case, p, &mut scratch)?);
    }
    Ok(out)
}

/// Load `dir`, compute quantiles and write `dir/quantiles.f64`.
pub fn run(dir: &Path) -> Result<String, String> {
    let case = load(dir)?;
    let q = quantiles(&case)?;
    let bytes: Vec<u8> = q.iter().flat_map(|v| v.to_le_bytes()).collect();
    let out = dir.join("quantiles.f64");
    fs::write(&out, bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    let nan_pixels = q.chunks_exact(3).filter(|t| t[0].is_nan()).count();
    Ok(format!(
        "wrote {} P={} N={} nan_pixels={nan_pixels}",
        out.display(),
        case.p,
        case.n
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Closed-form antiderivative `S` of the sigmoid `s` on `[a, b]` (0 below, 1 above),
    /// derived independently of the implementation: `S' = s`.
    fn sigmoid_antiderivative(d: f64, a: f64, b: f64) -> f64 {
        let w = b - a;
        let mid = (a + b) / 2.0;
        if d <= a {
            0.0
        } else if d <= mid {
            2.0 * (d - a).powi(3) / (3.0 * w * w)
        } else if d <= b {
            w / 12.0 + (d - mid) - 2.0 * ((d - b).powi(3) - (mid - b).powi(3)) / (3.0 * w * w)
        } else {
            w / 2.0 + (d - b)
        }
    }

    fn assert_close(got: f64, want: f64, what: &str) {
        let tol = 1e-12 * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= tol,
            "{what}: got {got:e}, want {want:e}"
        );
    }

    #[test]
    fn integral_matches_closed_form() {
        // (start, end) draws and [lo, hi] intervals: cuts inside, straddling and outside.
        let draws = [
            (5.0, 25.0),
            (0.0, 60.0),
            (-30.0, 30.0),
            (120.0, 200.0),
            (20.0, 80.0),
        ];
        let intervals = [
            (0.0, 100.0),
            (10.0, 100.0),
            (-10.0, 100.0),
            (30.0, 70.0),
            (-50.0, -20.0),
            (90.0, 150.0),
        ];
        for &(a, b) in &draws {
            for &(lo, hi) in &intervals {
                let s_int = sigmoid_antiderivative(hi, a, b) - sigmoid_antiderivative(lo, a, b);
                for ascending in [true, false] {
                    // With obs_min = 0 and obs_max = 1 the value is exactly f.
                    let want = if ascending { s_int } else { (hi - lo) - s_int };
                    let got = draw_integral(a, b, lo, hi, ascending, 0.0, 1.0).unwrap();
                    assert_close(
                        got,
                        want,
                        &format!("[{a},{b}] over [{lo},{hi}] asc={ascending}"),
                    );
                }
            }
        }
    }

    #[test]
    fn quantile_small_n() {
        assert_eq!(linear_quantile(&[7.0], 0.1), 7.0);
        assert_eq!(linear_quantile(&[7.0], 0.9), 7.0);
        let two = [1.0, 3.0];
        assert_close(linear_quantile(&two, 0.1), 1.2, "n=2 p10");
        assert_close(linear_quantile(&two, 0.5), 2.0, "n=2 p50");
        assert_close(linear_quantile(&two, 0.9), 2.8, "n=2 p90");
        let eight: Vec<f64> = (0..8).map(f64::from).collect();
        assert_close(linear_quantile(&eight, 0.5), 3.5, "n=8 p50");
        assert_close(linear_quantile(&eight, 0.9), 6.3, "n=8 p90");
    }

    /// One pixel, one draw set; `z_a` below zero must clamp to 0 (`lo = max(z_a, 0)`).
    fn one_pixel(z_a: f64, z_max: f64, rf: f64, draws: &[(f64, f64, u32)]) -> Case {
        Case {
            p: 1,
            n: draws.len(),
            z_a,
            z_b: 100.0,
            ascending: false,
            params: draws.iter().flat_map(|&(s, e, _)| [s, e]).collect(),
            mask: draws.iter().map(|d| d.2).collect(),
            pixels: vec![0.5, 4.0, 1.2, rf, z_max],
        }
    }

    fn q1(case: &Case) -> [f64; 3] {
        pixel_quantiles(case, 0, &mut Vec::new()).unwrap()
    }

    #[test]
    fn negative_z_a_clamps_to_zero() {
        let draws = [(-30.0, 30.0, 1), (20.0, 80.0, 1)];
        let clamped = q1(&one_pixel(-10.0, 200.0, 0.1, &draws));
        let zero = q1(&one_pixel(0.0, 200.0, 0.1, &draws));
        assert_eq!(clamped, zero);
        // Same answer as integrating over [0, 100] explicitly.
        let want: Vec<f64> = draws
            .iter()
            .map(|&(s, e, _)| {
                0.1 * 1.2 * 0.9 * draw_integral(s, e, 0.0, 100.0, false, 0.5, 4.0).unwrap()
            })
            .collect();
        assert_close(clamped[1], (want[0] + want[1]) / 2.0, "p50 of two draws");
    }

    #[test]
    fn rule_rf_clamp_and_reversed_interval() {
        let draws = [(5.0, 25.0, 1), (10.0, 40.0, 1)];
        assert_eq!(
            q1(&one_pixel(10.0, 200.0, -0.25, &draws)),
            q1(&one_pixel(10.0, 200.0, 0.0, &draws))
        );
        assert_eq!(q1(&one_pixel(10.0, 200.0, 1.5, &draws)), [0.0, 0.0, 0.0]);
        // z_max below z_a: reversed interval gives zero stock.
        assert_eq!(q1(&one_pixel(10.0, 5.0, 0.1, &draws)), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn rule_masks_and_non_finite() {
        let ok = (5.0, 25.0, 1);
        assert!(q1(&one_pixel(0.0, 200.0, 0.1, &[(5.0, 25.0, 0)]))
            .iter()
            .all(|x| x.is_nan()));
        // A non-finite or reversed draw is excluded: result equals the single valid draw.
        let alone = q1(&one_pixel(0.0, 200.0, 0.1, &[ok]));
        let with_bad = q1(&one_pixel(
            0.0,
            200.0,
            0.1,
            &[ok, (f64::NAN, 25.0, 1), (40.0, 30.0, 1)],
        ));
        assert_eq!(alone, with_bad);
        let mut nonfinite_prop = one_pixel(0.0, 200.0, 0.1, &[ok]);
        nonfinite_prop.pixels[0] = f64::NAN;
        assert!(q1(&nonfinite_prop).iter().all(|x| x.is_nan()));
    }

    #[test]
    fn rule_tiny_obs_range_is_constant() {
        let case = {
            let mut c = one_pixel(0.0, 200.0, 0.1, &[(5.0, 25.0, 1)]);
            c.pixels[0] = 2.0;
            c.pixels[1] = 2.0 + 5e-11;
            c
        };
        // value = obs_min over [0, 100]: stock = 0.1 * bd * (1 - rf) * obs_min * 100.
        assert_close(
            q1(&case)[1],
            0.1 * 1.2 * 0.9 * 2.0 * 100.0,
            "tiny obs range",
        );
    }
}
