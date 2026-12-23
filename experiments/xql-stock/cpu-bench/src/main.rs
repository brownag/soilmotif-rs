use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use soilmotif_duckdb::zarr_scan::{Params, Row, Source};
use soilmotif_simd::mapping::{depth_to_mass_batch, mass_to_depth_batch, ProfileSoa};
use soilmotif_simd::spline::{stock_batch, SplineSoa};
use soilmotif_zarr::schema::{
    EncodingKind, FidelityKind, PropertyEntry, PropertySpec, SoilmotifMetadata, SCHEMA_VERSION_V1,
};
use soilmotif_zarr::writer::{write_soilmotif_store, SoilmotifGridData, WriterConfig};
use zarrs_filesystem::FilesystemStore;

const H: usize = 4;
const Z_A: f64 = 0.0;
const Z_B: f64 = 30.0;
const EPS: f64 = 1e-12;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

struct SyntheticSoa {
    n: usize,
    top: Vec<f64>,
    bottom: Vec<f64>,
    dm: Vec<f64>,
    nseg: Vec<u32>,
    bounds: Vec<f32>,
    c0: Vec<f32>,
    c1: Vec<f32>,
    c2: Vec<f32>,
}

fn build_synthetic_soa(n: usize) -> SyntheticSoa {
    let mut top = vec![0.0_f64; H * n];
    let mut bottom = vec![0.0_f64; H * n];
    let mut dm = vec![0.0_f64; H * n];
    let nseg = vec![H as u32; n];
    let mut bounds = vec![0.0_f32; (H + 1) * n];
    let mut c0 = vec![0.0_f32; H * n];
    let mut c1 = vec![0.0_f32; H * n];
    let mut c2 = vec![0.0_f32; H * n];

    let z_edges = [0.0_f64, 15.0, 40.0, 75.0, 100.0];
    let bd = [1.20_f64, 1.35, 1.48, 1.55];

    for p in 0..n {
        let jitter = ((p.wrapping_mul(2654435761) & 0xFF) as f64) / 255.0;
        let scale = 0.90 + 0.20 * jitter;
        let mut m_cum = 0.0_f64;
        bounds[p] = 0.0_f32;
        for j in 0..H {
            let z0 = z_edges[j];
            let z1 = z_edges[j + 1];
            let d_m = (z1 - z0) * bd[j] * scale;
            top[j * n + p] = z0;
            bottom[j * n + p] = z1;
            dm[j * n + p] = d_m;
            m_cum += d_m;
            bounds[(j + 1) * n + p] = m_cum as f32;
            c0[j * n + p] = (18.0 - 3.5 * j as f64 + 2.0 * jitter) as f32;
            c1[j * n + p] = (-0.08 + 0.01 * j as f64) as f32;
            c2[j * n + p] = 0.0005_f32;
        }
    }

    SyntheticSoa {
        n,
        top,
        bottom,
        dm,
        nseg,
        bounds,
        c0,
        c1,
        c2,
    }
}

fn run_simd_chunk(
    soa: &SyntheticSoa,
    start: usize,
    end: usize,
    m_a: &mut [f64],
    m_b: &mut [f64],
    stock: &mut [f64],
    eq_z: &mut [f64],
) {
    let cn = end - start;
    // Slice h-major chunks into contiguous local buffers for exact SoA layout
    let mut top = vec![0.0_f64; H * cn];
    let mut bottom = vec![0.0_f64; H * cn];
    let mut dm = vec![0.0_f64; H * cn];
    let mut bounds = vec![0.0_f32; (H + 1) * cn];
    let mut c0 = vec![0.0_f32; H * cn];
    let mut c1 = vec![0.0_f32; H * cn];
    let mut c2 = vec![0.0_f32; H * cn];
    for j in 0..H {
        let src = j * soa.n + start;
        let dst = j * cn;
        top[dst..dst + cn].copy_from_slice(&soa.top[src..src + cn]);
        bottom[dst..dst + cn].copy_from_slice(&soa.bottom[src..src + cn]);
        dm[dst..dst + cn].copy_from_slice(&soa.dm[src..src + cn]);
        c0[dst..dst + cn].copy_from_slice(&soa.c0[src..src + cn]);
        c1[dst..dst + cn].copy_from_slice(&soa.c1[src..src + cn]);
        c2[dst..dst + cn].copy_from_slice(&soa.c2[src..src + cn]);
    }
    for j in 0..=H {
        let src = j * soa.n + start;
        let dst = j * cn;
        bounds[dst..dst + cn].copy_from_slice(&soa.bounds[src..src + cn]);
    }
    let z_a = vec![Z_A; cn];
    let z_b = vec![Z_B; cn];
    let prof = ProfileSoa {
        n: cn,
        h: H,
        top: &top,
        bottom: &bottom,
        dm: &dm,
    };
    let spl = SplineSoa {
        n: cn,
        h: H,
        nseg: &soa.nseg[start..end],
        bounds: &bounds,
        c0: &c0,
        c1: &c1,
        c2: &c2,
    };
    depth_to_mass_batch(&prof, &z_a, m_a).unwrap();
    depth_to_mass_batch(&prof, &z_b, m_b).unwrap();
    stock_batch(&spl, m_a, m_b, stock).unwrap();
    mass_to_depth_batch(&prof, m_b, EPS, eq_z).unwrap();
}

fn run_simd_single(
    soa: &SyntheticSoa,
    z_a: &[f64],
    z_b: &[f64],
    m_a: &mut [f64],
    m_b: &mut [f64],
    stock: &mut [f64],
    eq_z: &mut [f64],
) {
    let prof = ProfileSoa {
        n: soa.n,
        h: H,
        top: &soa.top,
        bottom: &soa.bottom,
        dm: &soa.dm,
    };
    let spl = SplineSoa {
        n: soa.n,
        h: H,
        nseg: &soa.nseg,
        bounds: &soa.bounds,
        c0: &soa.c0,
        c1: &soa.c1,
        c2: &soa.c2,
    };
    depth_to_mass_batch(&prof, z_a, m_a).unwrap();
    depth_to_mass_batch(&prof, z_b, m_b).unwrap();
    stock_batch(&spl, m_a, m_b, stock).unwrap();
    mass_to_depth_batch(&prof, m_b, EPS, eq_z).unwrap();
}

fn cmd_simd_sweep(sizes: &[usize], repeats: usize, threads: usize) {
    println!("{{");
    println!("  \"threads\": {threads},");
    println!("  \"repeats\": {repeats},");
    println!("  \"results\": [");
    for (idx, &n) in sizes.iter().enumerate() {
        let soa = build_synthetic_soa(n);
        let z_a = vec![Z_A; n];
        let z_b = vec![Z_B; n];
        let mut m_a = vec![0.0_f64; n];
        let mut m_b = vec![0.0_f64; n];
        let mut stock = vec![0.0_f64; n];
        let mut eq_z = vec![0.0_f64; n];

        // 1T first + warm repeats
        let t0 = Instant::now();
        run_simd_single(&soa, &z_a, &z_b, &mut m_a, &mut m_b, &mut stock, &mut eq_z);
        black_box(&stock);
        let t1_first = t0.elapsed().as_secs_f64() * 1e3;

        let mut t1_warm = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let t0 = Instant::now();
            run_simd_single(&soa, &z_a, &z_b, &mut m_a, &mut m_b, &mut stock, &mut eq_z);
            black_box(&stock);
            t1_warm.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let t1_med = median(t1_warm);

        // Multi-threaded (pre-partitioned per-thread SoA tiles to avoid copy overhead)
        let n_chunks = threads.min(n).max(1);
        let chunk_size = (n + n_chunks - 1) / n_chunks;
        let sub_soas: Vec<SyntheticSoa> = (0..n_chunks)
            .map(|c| {
                let s = c * chunk_size;
                let e = (s + chunk_size).min(n);
                build_synthetic_soa(e.saturating_sub(s))
            })
            .filter(|s| s.n > 0)
            .collect();

        let run_mt = || {
            std::thread::scope(|scope| {
                for sub in &sub_soas {
                    scope.spawn(move || {
                        let za = vec![Z_A; sub.n];
                        let zb = vec![Z_B; sub.n];
                        let mut ma = vec![0.0_f64; sub.n];
                        let mut mb = vec![0.0_f64; sub.n];
                        let mut st = vec![0.0_f64; sub.n];
                        let mut ez = vec![0.0_f64; sub.n];
                        run_simd_single(sub, &za, &zb, &mut ma, &mut mb, &mut st, &mut ez);
                        black_box(&st);
                    });
                }
            });
        };

        let t0 = Instant::now();
        run_mt();
        let mt_first = t0.elapsed().as_secs_f64() * 1e3;

        let mut mt_warm = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let t0 = Instant::now();
            run_mt();
            mt_warm.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mt_med = median(mt_warm);

        // Keep run_simd_chunk referenced to avoid dead_code warning
        let _ = run_simd_chunk as fn(&SyntheticSoa, usize, usize, &mut [f64], &mut [f64], &mut [f64], &mut [f64]);

        let comma = if idx + 1 < sizes.len() { "," } else { "" };
        println!(
            "    {{\"n\": {n}, \"cpu_1t_first_ms\": {t1_first:.4}, \"cpu_1t_warm_med_ms\": {t1_med:.4}, \"cpu_mt_first_ms\": {mt_first:.4}, \"cpu_mt_warm_med_ms\": {mt_med:.4}}}{comma}"
        );
    }
    println!("  ]");
    println!("}}");
}

fn dir_size_bytes(path: &PathBuf) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                total += dir_size_bytes(&p);
            } else if let Ok(meta) = entry.metadata() {
                total += meta.len();
            }
        }
    }
    total
}

fn cmd_zarr_nvme(dir: PathBuf, ny: usize, nx: usize, repeats: usize) {
    let n = ny * nx;
    if !dir.join("zarr.json").exists() {
        fs::create_dir_all(&dir).expect("create nvme store dir");
        let y: Vec<f64> = (0..ny).map(|i| 45.0 - 0.001 * i as f64).collect();
        let x: Vec<f64> = (0..nx).map(|i| -120.0 + 0.001 * i as f64).collect();
        let z_max = vec![100.0_f32; n];
        let mut m_max = vec![0.0_f32; n];
        let mut boundary_z = vec![0.0_f32; (H - 1) * n];
        let mut boundary_m = vec![0.0_f32; (H - 1) * n];
        let mut c0 = vec![0.0_f32; H * n];
        let mut c1 = vec![0.0_f32; H * n];
        let mut c2 = vec![0.0_f32; H * n];

        let z_edges = [0.0_f64, 15.0, 40.0, 75.0, 100.0];
        let bd = [1.20_f64, 1.35, 1.48, 1.55];
        for p in 0..n {
            let jitter = ((p.wrapping_mul(2654435761) & 0xFF) as f64) / 255.0;
            let scale = 0.90 + 0.20 * jitter;
            let mut m_cum = 0.0_f64;
            for j in 0..H {
                let d_m = (z_edges[j + 1] - z_edges[j]) * bd[j] * scale;
                m_cum += d_m;
                if j < H - 1 {
                    boundary_z[j * n + p] = z_edges[j + 1] as f32;
                    boundary_m[j * n + p] = m_cum as f32;
                }
                c0[j * n + p] = (18.0 - 3.5 * j as f64 + 2.0 * jitter) as f32;
                c1[j * n + p] = (-0.08 + 0.01 * j as f64) as f32;
                c2[j * n + p] = 0.0005_f32;
            }
            m_max[p] = m_cum as f32;
        }

        let mut properties = BTreeMap::new();
        properties.insert(
            "soc".to_string(),
            PropertyEntry::Scalar(PropertySpec {
                units: "g kg-1".to_string(),
                vlow: 0.0,
                vhigh: 600.0,
                arrays: vec![
                    "soc_c0".to_string(),
                    "soc_c1".to_string(),
                    "soc_c2".to_string(),
                ],
            }),
        );
        let metadata = SoilmotifMetadata {
            schema_version: SCHEMA_VERSION_V1.to_string(),
            encoding: EncodingKind::PiecewiseQuadMassSpace,
            coordinate_space: "mass".to_string(),
            max_horizons: H,
            padding_rule: "repeat_last_boundary".to_string(),
            lambda: 0.1,
            fidelity: FidelityKind::MassWeighted,
            properties,
            basis_tables: None,
        };

        let mut arrays = BTreeMap::new();
        arrays.insert("soc_c0".to_string(), c0.as_slice());
        arrays.insert("soc_c1".to_string(), c1.as_slice());
        arrays.insert("soc_c2".to_string(), c2.as_slice());

        let data = SoilmotifGridData {
            metadata: &metadata,
            y: &y,
            x: &x,
            z_max: &z_max,
            m_max: &m_max,
            boundary_m: Some(&boundary_m),
            boundary_z: Some(&boundary_z),
            arrays,
        };
        let storage = Arc::new(FilesystemStore::new(&dir).expect("open fs store"));
        write_soilmotif_store(storage, &data, &WriterConfig::default())
            .expect("write sharded zarr store");
    }

    let size_bytes = dir_size_bytes(&dir);
    let source = Source::open(dir.to_str().unwrap()).expect("open zarr source");
    let params = Params {
        depth: true,
        property: "soc".into(),
        a: Z_A,
        b: Z_B,
        y_min: f64::NEG_INFINITY,
        y_max: f64::INFINITY,
        x_min: f64::NEG_INFINITY,
        x_max: f64::INFINITY,
    };
    let tiles = source.plan(&params).expect("plan tiles");

    // First decode
    let t0 = Instant::now();
    let decoded: Vec<_> = tiles
        .iter()
        .map(|t| source.decode_tile(&params, t).unwrap())
        .collect();
    let decode_first_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut decode_warm = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t0 = Instant::now();
        for t in &tiles {
            black_box(source.decode_tile(&params, t).unwrap());
        }
        decode_warm.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let decode_warm_med_ms = median(decode_warm);

    let mut rows = Vec::<Row>::new();
    let mut math_warm = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t0 = Instant::now();
        for (t, d) in tiles.iter().zip(&decoded) {
            source.compute_tile(&params, t, d, &mut rows).unwrap();
            black_box(&rows);
        }
        math_warm.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let math_warm_med_ms = median(math_warm);

    let mut full_warm = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let t0 = Instant::now();
        for t in &tiles {
            source.read_tile(&params, t, &mut rows).unwrap();
            black_box(&rows);
        }
        full_warm.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let full_warm_med_ms = median(full_warm);

    println!(
        "{{\"store\": \"{}\", \"ny\": {ny}, \"nx\": {nx}, \"pixels\": {n}, \"tiles\": {}, \"disk_bytes\": {size_bytes}, \"decode_first_ms\": {decode_first_ms:.4}, \"decode_warm_med_ms\": {decode_warm_med_ms:.4}, \"math_warm_med_ms\": {math_warm_med_ms:.4}, \"full_warm_med_ms\": {full_warm_med_ms:.4}}}",
        dir.display(),
        tiles.len()
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: xql-stock-cpu-bench <simd-sweep|zarr-nvme> ...");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "simd-sweep" => {
            let sizes: Vec<usize> = args
                .get(2)
                .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
                .unwrap_or_else(|| vec![441, 7200, 65536, 262144, 1048576, 4194304, 16777216]);
            let repeats: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(5);
            let threads: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);
            cmd_simd_sweep(&sizes, repeats, threads);
        }
        "zarr-nvme" => {
            let dir = PathBuf::from(args.get(2).expect("store dir"));
            let ny: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(1024);
            let nx: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1024);
            let repeats: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(5);
            cmd_zarr_nvme(dir, ny, nx, repeats);
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}
