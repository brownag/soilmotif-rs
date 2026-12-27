//! Runtime-dispatched `f64` SIMD baseline for per-pixel stock quantiles.
//!
//! Lanes are draws. A pixel's counted draws are compacted into SoA scratch, the stock of each
//! draw is integrated with the same piecewise GL4 rule as `oracle::draw_integral`, and the
//! quantiles come from `select_nth_unstable_by` on successively smaller partitions.

use fearless_simd::prelude::*;
use fearless_simd::{Level, Simd};

use crate::oracle::Case;

/// Gauss-Legendre 4-point (node, weight) pairs, as in `oracle.rs` (private there).
const GL4: [(f64, f64); 4] = [
    (-0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
    (-0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
    (0.339_981_043_584_856_26, 0.652_145_154_862_546_1),
    (0.861_136_311_594_052_6, 0.347_854_845_137_453_85),
];

const QUANTILES: [f64; 3] = [0.1, 0.5, 0.9];

/// Per-thread scratch: SoA draws and per-draw stocks, each of length `n` (the draw count).
pub struct Scratch {
    start: Vec<f64>,
    end: Vec<f64>,
    stock: Vec<f64>,
}

impl Scratch {
    /// Allocates and writes every element, so pages are touched before any timed run.
    pub fn new(n: usize) -> Self {
        let v = || {
            let mut x = Vec::with_capacity(n);
            x.resize(n, 0.0);
            x
        };
        Scratch {
            start: v(),
            end: v(),
            stock: v(),
        }
    }
}

/// Per-pixel scalars shared by all lanes.
#[derive(Clone, Copy)]
struct Pix {
    lo: f64,
    hi: f64,
    obs_min: f64,
    range: f64,
    factor: f64,
    ascending: bool,
}

/// Lane count of `level` for `f64`.
pub fn lanes(level: Level) -> usize {
    fearless_simd::dispatch!(level, simd => lanes_of(simd))
}

fn lanes_of<S: Simd>(_simd: S) -> usize {
    <S::f64s as SimdBase<S>>::LEN
}

/// Quantiles for all pixels of `case` into `out` (`[P][3]`), split over `scratch.len()` threads.
/// Thread spawn and every per-pixel step run inside this call; buffers come from the caller.
pub fn query(case: &Case, level: Level, scratch: &mut [Scratch], out: &mut [f64]) {
    let chunk = case.p.div_ceil(scratch.len().max(1)).max(1);
    std::thread::scope(|s| {
        for (t, (sc, o)) in scratch
            .iter_mut()
            .zip(out.chunks_mut(chunk * 3))
            .enumerate()
        {
            let p0 = t * chunk;
            let p1 = (p0 + chunk).min(case.p);
            s.spawn(move || {
                fearless_simd::dispatch!(level, simd => run_chunk(simd, case, p0, p1, o, sc));
            });
        }
    });
}

#[inline(always)]
fn run_chunk<S: Simd>(
    simd: S,
    case: &Case,
    p0: usize,
    p1: usize,
    out: &mut [f64],
    sc: &mut Scratch,
) {
    for p in p0..p1 {
        let q = pixel(simd, case, p, sc);
        out[(p - p0) * 3..(p - p0) * 3 + 3].copy_from_slice(&q);
    }
}

#[inline(always)]
fn pixel<S: Simd>(simd: S, case: &Case, p: usize, sc: &mut Scratch) -> [f64; 3] {
    let nan = [f64::NAN; 3];
    let px = &case.pixels[p * 5..p * 5 + 5];
    let (obs_min, obs_max, bd, rf, z_max) = (px[0], px[1], px[2], px[3], px[4]);
    if !px.iter().all(|x| x.is_finite()) {
        return nan;
    }
    // Compact counted draws to the front; invalid draws are overwritten (k <= j < n).
    let base = p * case.n;
    let mut k = 0;
    for j in 0..case.n {
        let s = case.params[(base + j) * 2];
        let e = case.params[(base + j) * 2 + 1];
        let valid = (case.mask[base + j] == 1) & s.is_finite() & e.is_finite() & (s < e);
        sc.start[k] = s;
        sc.end[k] = e;
        k += valid as usize;
    }
    if k == 0 {
        return nan;
    }
    let lo = case.z_a.max(0.0);
    let hi = case.z_b.min(z_max).max(lo);
    let factor = 0.1 * bd * (1.0 - rf).clamp(0.0, 1.0);
    let r = obs_max - obs_min;
    let pix = Pix {
        lo,
        hi,
        obs_min,
        range: if r < 1e-10 { 0.0 } else { r },
        factor,
        ascending: case.ascending,
    };
    let Scratch { start, end, stock } = sc;
    stock_lanes(simd, &pix, &start[..k], &end[..k], &mut stock[..k]);
    quantiles(&mut stock[..k])
}

#[inline(always)]
fn clamp_v<S: Simd>(x: S::f64s, lo: S::f64s, hi: S::f64s) -> S::f64s {
    let x = x.simd_lt(lo).select(lo, x);
    x.simd_gt(hi).select(hi, x)
}

/// Stock of each counted draw (`a[j] < b[j]`, finite), `out[j] = factor * integral`.
#[inline(always)]
fn stock_lanes<S: Simd>(simd: S, pix: &Pix, a: &[f64], b: &[f64], out: &mut [f64]) {
    let k = a.len();
    let lanes = <S::f64s as SimdBase<S>>::LEN;
    let zero = S::f64s::splat(simd, 0.0);
    let one = S::f64s::splat(simd, 1.0);
    let two = S::f64s::splat(simd, 2.0);
    let lo_v = S::f64s::splat(simd, pix.lo);
    let hi_v = S::f64s::splat(simd, pix.hi);
    let omin = S::f64s::splat(simd, pix.obs_min);
    let range = S::f64s::splat(simd, pix.range);
    let factor = S::f64s::splat(simd, pix.factor);
    let asc = pix.ascending;
    // Value of the draw at shape `s` (`s` = 0 below start, 1 above end, as in `eval_sigmoid`).
    let value = |s: S::f64s| {
        let f = if asc { s } else { one - s };
        omin + range * f
    };
    let mut j0 = 0;
    while j0 < k {
        // Tail lanes repeat the last draw; stores are truncated to `k`.
        let av = S::f64s::from_fn(simd, |i| a[(j0 + i).min(k - 1)]);
        let bv = S::f64s::from_fn(simd, |i| b[(j0 + i).min(k - 1)]);
        let w = bv - av;
        let mid = (av + bv) / two;
        // Cuts lo <= cs <= cm <= ce <= hi (start <= mid <= end before clamping).
        let cs = clamp_v::<S>(av, lo_v, hi_v);
        let cm = clamp_v::<S>(mid, lo_v, hi_v);
        let ce = clamp_v::<S>(bv, lo_v, hi_v);

        // Piece below start: s = 0, constant value.
        let w1 = cs - lo_v;
        let c1 = w1.simd_gt(zero).select(w1 * value(zero), zero);

        // Piece [start, mid]: s = 2t^2, t = (d - start) / w.
        let w2 = cm - cs;
        let mut sum2 = zero;
        for (node, weight) in GL4 {
            let d = cs + (w2 / two) * (one + S::f64s::splat(simd, node));
            let t = (d - av) / w;
            let s = (two * t) * t;
            sum2 = sum2 + S::f64s::splat(simd, weight) * value(s);
        }
        let c2 = w2.simd_gt(zero).select(w2 * (sum2 / two), zero);

        // Piece [mid, end]: s = 1 - 2t^2, t = (d - end) / w.
        let w3 = ce - cm;
        let mut sum3 = zero;
        for (node, weight) in GL4 {
            let d = cm + (w3 / two) * (one + S::f64s::splat(simd, node));
            let t = (d - bv) / w;
            let s = one - (two * t) * t;
            sum3 = sum3 + S::f64s::splat(simd, weight) * value(s);
        }
        let c3 = w3.simd_gt(zero).select(w3 * (sum3 / two), zero);

        // Piece above end: s = 1, constant value.
        let w4 = hi_v - ce;
        let c4 = w4.simd_gt(zero).select(w4 * value(one), zero);

        let total = zero + c1 + c2 + c3 + c4;
        let stock = factor * total;
        let take = lanes.min(k - j0);
        out[j0..j0 + take].copy_from_slice(&stock.as_slice()[..take]);
        j0 += lanes;
    }
}

/// `[p10, p50, p90]` of `stock` (reordered in place). Uses the oracle's linear rule.
///
/// For each quantile, `lo = floor(pos)` and `hi = ceil(pos)` are needed (equal when `pos` is
/// integral, so `n = 1` gives `lo = hi = 0`). The needed indices are sorted; each is selected on
/// the partition right of the previous one, so later selections see only the remaining tail.
#[inline(always)]
fn quantiles(stock: &mut [f64]) -> [f64; 3] {
    let k = stock.len();
    let mut need = [0usize; 6];
    let mut m = 0;
    let mut frac = [0.0f64; 3];
    let mut bounds = [(0usize, 0usize); 3];
    for (qi, &q) in QUANTILES.iter().enumerate() {
        let pos = q * (k - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        frac[qi] = pos - lo as f64;
        bounds[qi] = (lo, hi);
        need[m] = lo;
        need[m + 1] = hi;
        m += 2;
    }
    need[..m].sort_unstable();
    let mut picked = [(0usize, 0.0f64); 6];
    let mut np = 0;
    let mut start = 0;
    for &idx in &need[..m] {
        if idx < start {
            continue; // duplicate of an index already selected
        }
        let (_, v, _) = stock[start..].select_nth_unstable_by(idx - start, f64::total_cmp);
        picked[np] = (idx, *v);
        np += 1;
        start = idx + 1;
    }
    let at = |i: usize| {
        picked[..np]
            .iter()
            .find(|(j, _)| *j == i)
            .expect("selected")
            .1
    };
    let mut out = [0.0f64; 3];
    for qi in 0..3 {
        let (lo, hi) = bounds[qi];
        out[qi] = at(lo) * (1.0 - frac[qi]) + at(hi) * frac[qi];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle;

    fn assert_close(got: f64, want: f64, what: &str) {
        let tol = 1e-12 + 1e-12 * want.abs();
        assert!(
            (got - want).abs() <= tol,
            "{what}: got {got:e}, want {want:e}"
        );
    }

    #[test]
    fn quantile_selection_matches_oracle() {
        for n in [1usize, 2, 3, 8, 13] {
            let sorted: Vec<f64> = (0..n).map(|i| 3.0 * i as f64 + (i as f64).sin()).collect();
            let mut shuffled = sorted.clone();
            shuffled.reverse();
            let got = quantiles(&mut shuffled);
            for (g, q) in got.iter().zip(QUANTILES) {
                assert_eq!(*g, oracle::linear_quantile(&sorted, q), "n={n} q={q}");
            }
        }
    }

    #[test]
    fn near_degenerate_draw_matches_oracle() {
        let case = Case {
            p: 1,
            n: 1,
            z_a: 0.0,
            z_b: 100.0,
            ascending: false,
            params: vec![0.0, 5e-324],
            mask: vec![1],
            pixels: vec![0.5, 4.0, 1.2, 0.1, 200.0],
        };
        let want = oracle::pixel_quantiles(&case, 0, &mut Vec::new()).unwrap();
        let mut sc = Scratch::new(1);
        let mut got = [0.0f64; 3];
        fearless_simd::dispatch!(Level::new(), simd => run_chunk(simd, &case, 0, 1, &mut got, &mut sc));
        for (g, w) in got.iter().zip(want) {
            assert_close(*g, w, "degenerate draw");
        }
    }
}
