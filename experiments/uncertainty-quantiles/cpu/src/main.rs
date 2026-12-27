//! CPU f64 oracle and SIMD baseline for per-pixel stock quantiles from `soilmotif.draws.v1` cases.
//!
//! Usage:
//! - `uncertainty-quantiles-cpu oracle <case-dir>` writes `<case-dir>/quantiles.f64`.
//! - `uncertainty-quantiles-cpu check <case-dir>` compares the SIMD path with the in-process oracle.
//! - `uncertainty-quantiles-cpu bench <case-dir> --pixels P --draws N --threads T --repeats R`
//!   prints JSON timings. Input is replicated physically; the case directory is only read.

mod oracle;
mod simd;

use std::env;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use fearless_simd::Level;

use oracle::Case;

const USAGE: &str = "usage: uncertainty-quantiles-cpu oracle <case-dir>\n       uncertainty-quantiles-cpu check <case-dir>\n       uncertainty-quantiles-cpu bench <case-dir> --pixels P --draws N --threads T --repeats R";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("oracle") if args.len() == 3 => oracle::run(Path::new(&args[2])),
        Some("check") if args.len() == 3 => check(Path::new(&args[2])),
        Some("bench") if args.len() >= 3 => bench(&args),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(summary) => {
            println!("{summary}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Keep only the first `n` draws of every pixel (`n <= case.n`).
fn truncate(case: &Case, n: usize) -> Case {
    let mut params = Vec::with_capacity(case.p * n * 2);
    let mut mask = Vec::with_capacity(case.p * n);
    for p in 0..case.p {
        let base = p * case.n;
        params.extend_from_slice(&case.params[base * 2..(base + n) * 2]);
        mask.extend_from_slice(&case.mask[base..base + n]);
    }
    Case {
        p: case.p,
        n,
        z_a: case.z_a,
        z_b: case.z_b,
        ascending: case.ascending,
        params,
        mask,
        pixels: case.pixels.clone(),
    }
}

/// Same tolerance as the plan: `|a - b| <= 1e-12 + 1e-12 * |b|`, NaN only matches NaN.
fn agrees(got: f64, want: f64) -> bool {
    if want.is_nan() || got.is_nan() {
        return want.is_nan() && got.is_nan();
    }
    (got - want).abs() <= 1e-12 + 1e-12 * want.abs()
}

fn check(dir: &Path) -> Result<String, String> {
    let case = oracle::load(dir)?;
    let level = Level::new();
    let mut lines = vec![format!(
        "{}: level={} lanes={} P={} N={}",
        dir.display(),
        level_name(level),
        simd::lanes(level),
        case.p,
        case.n
    )];
    let mut counts = Vec::new();
    let mut total_bad = 0usize;
    let mut ns: Vec<usize> = [1usize, 7, 13, 509, case.n]
        .into_iter()
        .filter(|&n| n <= case.n)
        .collect();
    ns.sort_unstable();
    ns.dedup();
    for n in ns {
        let sub = truncate(&case, n);
        // Computed in-process; the stored quantiles.f64 is not trusted.
        let want = oracle::quantiles(&sub)?;
        let mut outs: Vec<Vec<f64>> = Vec::new();
        for threads in [1usize, 3] {
            let mut scratch: Vec<simd::Scratch> =
                (0..threads).map(|_| simd::Scratch::new(n)).collect();
            let mut out = vec![0.0f64; sub.p * 3];
            simd::query(&sub, level, &mut scratch, &mut out);
            let mism = out
                .iter()
                .zip(&want)
                .filter(|(g, w)| !agrees(**g, **w))
                .count();
            total_bad += mism;
            counts.push(format!("n={n} t={threads}: mismatches={mism}"));
            outs.push(out);
        }
        let bit_diff = outs[0]
            .iter()
            .zip(&outs[1])
            .filter(|(a, b)| a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()))
            .count();
        total_bad += bit_diff;
        counts.push(format!("n={n} 1-vs-3-thread bit diffs={bit_diff}"));
    }
    lines.extend(counts);
    lines.push(format!("total_failures={total_bad}"));
    if total_bad > 0 {
        return Err(lines.join("\n"));
    }
    Ok(lines.join("\n"))
}

fn level_name(level: Level) -> String {
    let dbg = format!("{level:?}");
    dbg.split('(').next().unwrap_or_default().to_string()
}

fn flag(args: &[String], name: &str) -> Result<usize, String> {
    let i = args
        .iter()
        .position(|a| a == name)
        .ok_or_else(|| format!("missing {name}"))?;
    let value = args
        .get(i + 1)
        .ok_or_else(|| format!("missing value for {name}"))?;
    value.parse().map_err(|e| format!("{name}: {e}"))
}

fn bench(args: &[String]) -> Result<String, String> {
    let base = oracle::load(Path::new(&args[2]))?;
    let pixels = flag(args, "--pixels")?;
    let draws = flag(args, "--draws")?;
    let threads = flag(args, "--threads")?;
    let repeats = flag(args, "--repeats")?;
    if pixels == 0 || draws == 0 || draws > base.n || threads == 0 || repeats == 0 {
        return Err(format!("need P>0, 0<N<={}, T>0, R>0", base.n));
    }

    // Physical replication, outside the timer: pixel p copies base pixel p % base.p.
    let mut params = Vec::with_capacity(pixels * draws * 2);
    let mut mask = Vec::with_capacity(pixels * draws);
    let mut px = Vec::with_capacity(pixels * 5);
    for p in 0..pixels {
        let bp = p % base.p;
        let b = bp * base.n;
        params.extend_from_slice(&base.params[b * 2..(b + draws) * 2]);
        mask.extend_from_slice(&base.mask[b..b + draws]);
        px.extend_from_slice(&base.pixels[bp * 5..bp * 5 + 5]);
    }
    let case = Case {
        p: pixels,
        n: draws,
        z_a: base.z_a,
        z_b: base.z_b,
        ascending: base.ascending,
        params,
        mask,
        pixels: px,
    };
    // Scratch and output are allocated and written before any timed run.
    let level = Level::new();
    let mut scratch: Vec<simd::Scratch> = (0..threads).map(|_| simd::Scratch::new(draws)).collect();
    let mut out = Vec::with_capacity(pixels * 3);
    out.resize(pixels * 3, 0.0f64);

    // Each timed run covers thread spawn, deinterleave, kernel, quantiles and output writes.
    let t0 = Instant::now();
    simd::query(&case, level, &mut scratch, &mut out);
    let first_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut warm = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t0 = Instant::now();
        simd::query(&case, level, &mut scratch, &mut out);
        warm.push(t0.elapsed().as_secs_f64() * 1e3);
        std::hint::black_box(&out);
    }
    let runs: Vec<String> = warm.iter().map(|v| format!("{v:.4}")).collect();
    let mut sorted = warm.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    Ok(format!(
        "{{\"level\": \"{}\", \"lanes\": {}, \"pixels\": {pixels}, \"draws\": {draws}, \"threads\": {threads}, \"repeats\": {repeats}, \"first_run_ms\": {first_ms:.4}, \"warm_median_ms\": {median:.4}, \"warm_ms\": [{}]}}",
        level_name(level),
        simd::lanes(level),
        runs.join(", ")
    ))
}
