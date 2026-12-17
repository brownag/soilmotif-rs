//! SIMD vs scalar kernel throughput (`Throughput::Bytes` = input bytes read).
//!
//! The scalar baseline is `fearless_simd`'s `Fallback` level, which runs the same
//! generic kernels on scalar lanes. LLVM may still auto-vectorise it, so the
//! scalar numbers can include auto-vectorisation.
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use soilmotif_simd::exp::fast_exp_simd_with;
use soilmotif_simd::mapping::{depth_to_mass_batch_with, mass_to_depth_batch_with, ProfileSoa};
use soilmotif_simd::spline::{eval_batch_with, stock_batch_with, SplineSoa};
use soilmotif_simd::{level, Level};
use std::hint::black_box;
use std::mem::size_of_val;

const N: usize = 65536;
const H: usize = 8;

#[cfg(feature = "simd")]
fn scalar() -> Level {
    Level::fallback()
}
// Without `simd` the unit `Level` is already scalar.
#[cfg(not(feature = "simd"))]
fn scalar() -> Level {
    level()
}

/// Deterministic uniform [0, 1).
fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

fn pair(c: &mut Criterion, name: &str, bytes: usize, mut f: impl FnMut(Level)) {
    let mut g = c.benchmark_group(name);
    g.throughput(Throughput::Bytes(bytes as u64));
    g.bench_function("simd", |b| b.iter(|| f(level())));
    g.bench_function("scalar", |b| b.iter(|| f(scalar())));
    g.finish();
}

fn kernels(c: &mut Criterion) {
    eprintln!("level() = {:?}", level());
    let mut s = 1u64;
    let x32: Vec<f32> = (0..N).map(|_| (lcg(&mut s) * 20.0 - 10.0) as f32).collect();
    let mut o32 = vec![0f32; N];
    pair(c, "fast_exp_simd", size_of_val(&x32[..]), |l| {
        fast_exp_simd_with(l, black_box(&x32), &mut o32).unwrap()
    });

    // Spline: H segments of width 10 per profile, h-major.
    let bounds: Vec<f32> = (0..(H + 1) * N).map(|i| (i / N) as f32 * 10.0).collect();
    let nseg = vec![H as u32; N];
    let mut coef = || -> Vec<f32> { (0..H * N).map(|_| lcg(&mut s) as f32).collect() };
    let (c0, c1, c2) = (coef(), coef(), coef());
    let sp = SplineSoa {
        n: N,
        h: H,
        nseg: &nseg,
        bounds: &bounds,
        c0: &c0,
        c1: &c1,
        c2: &c2,
    };
    let sp_bytes = size_of_val(&nseg[..])
        + size_of_val(&bounds[..])
        + size_of_val(&c0[..])
        + size_of_val(&c1[..])
        + size_of_val(&c2[..]);
    let x: Vec<f64> = (0..N).map(|_| lcg(&mut s) * 80.0).collect();
    let ma: Vec<f64> = (0..N).map(|_| lcg(&mut s) * 40.0).collect();
    let mb: Vec<f64> = ma.iter().map(|a| a + 40.0 * lcg(&mut s)).collect();
    let mut o = vec![0f64; N];
    pair(c, "eval_batch", sp_bytes + size_of_val(&x[..]), |l| {
        eval_batch_with(l, &sp, black_box(&x), &mut o).unwrap()
    });
    pair(c, "stock_batch", sp_bytes + size_of_val(&ma[..]) * 2, |l| {
        stock_batch_with(l, &sp, black_box(&ma), &mb, &mut o).unwrap()
    });

    // Mapping: H horizons of 10 cm, 1 g/cm2 each.
    let top: Vec<f64> = (0..H * N).map(|i| (i / N) as f64 * 10.0).collect();
    let bottom: Vec<f64> = top.iter().map(|t| t + 10.0).collect();
    let dm = vec![1.0f64; H * N];
    let p = ProfileSoa {
        n: N,
        h: H,
        top: &top,
        bottom: &bottom,
        dm: &dm,
    };
    let p_bytes = size_of_val(&top[..]) * 3;
    let m: Vec<f64> = (0..N).map(|_| lcg(&mut s) * 8.0).collect();
    pair(
        c,
        "depth_to_mass_batch",
        p_bytes + size_of_val(&x[..]),
        |l| depth_to_mass_batch_with(l, &p, black_box(&x), &mut o).unwrap(),
    );
    pair(
        c,
        "mass_to_depth_batch",
        p_bytes + size_of_val(&m[..]),
        |l| mass_to_depth_batch_with(l, &p, black_box(&m), 1e-9, &mut o).unwrap(),
    );
}

criterion_group!(benches, kernels);
criterion_main!(benches);
