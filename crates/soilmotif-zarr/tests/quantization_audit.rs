use std::sync::Arc;

use serde_json::Value;
use soilmotif_core::ilr::{ilr_forward, ilr_inverse};
use soilmotif_core::integrate::stock_mass_space;
use soilmotif_core::spline::{evaluate, fit_equal_area_quad_gapped};
use soilmotif_core::{ClampPolicy, QuadCoeffs, SplineFidelity};
use soilmotif_zarr::quantize::{
    decode_f32_bytes, encode_f32_bytes, fixed_scale_offset_for_range, quantize_f32,
    zarrs_data_type, zarrs_fill_value, zarrs_sharding_codec, DEFAULT_ZSTD_LEVEL,
};
use soilmotif_zarr::{CodecSpec, DefaultPrecisionBudget};
use zarrs::array::{ArrayBuilder, ArraySubset};
use zarrs::storage::store::MemoryStore;

const MAX_H: usize = 16;

struct FixtureCase {
    name: String,
    tops: Vec<f32>,
    bottoms: Vec<f32>,
    means: Vec<f32>,
    lambda: f32,
    midpoints: Vec<f64>,
}

#[derive(Default, Clone, Copy)]
struct ErrorStats {
    max_abs_c0: f64,
    max_rel_c0: f64,
    max_abs_c1: f64,
    max_rel_c1: f64,
    max_abs_c2: f64,
    max_rel_c2: f64,
    max_abs_eval: f64,
    max_rel_eval: f64,
    max_abs_stock: f64,
    max_rel_stock: f64,
}

impl ErrorStats {
    fn update_rel(max_abs: &mut f64, max_rel: &mut f64, got: f64, reference: f64) {
        let abs = (got - reference).abs();
        *max_abs = max_abs.max(abs);
        if reference.abs() > 1e-9 {
            *max_rel = max_rel.max(abs / reference.abs());
        }
    }
}

fn load_mpspline_cases() -> Vec<FixtureCase> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/golden/mpspline_parity.json"
    );
    let root: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    root["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let horizons = case["inputs"]["horizons"].as_array().unwrap();
            let mut tops = Vec::with_capacity(horizons.len());
            let mut bottoms = Vec::with_capacity(horizons.len());
            let mut means = Vec::with_capacity(horizons.len());
            for hz in horizons {
                tops.push(hz["top_cm"].as_f64().unwrap() as f32);
                bottoms.push(hz["bottom_cm"].as_f64().unwrap() as f32);
                means.push(hz["mean"].as_f64().unwrap() as f32);
            }
            let midpoints = case["expected"]["midpoint_depths_cm"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            FixtureCase {
                name: case["name"].as_str().unwrap().to_string(),
                tops,
                bottoms,
                means,
                lambda: case["inputs"]["lam"].as_f64().unwrap() as f32,
                midpoints,
            }
        })
        .collect()
}

fn fit_case(case: &FixtureCase, fidelity: SplineFidelity) -> (Vec<QuadCoeffs>, Vec<f32>) {
    let mut segments = vec![QuadCoeffs::default(); MAX_H * 2];
    let mut bounds = vec![0.0_f32; MAX_H * 2 + 1];
    let n_seg = fit_equal_area_quad_gapped::<MAX_H>(
        &case.tops,
        &case.bottoms,
        &case.means,
        case.lambda,
        fidelity,
        &mut segments,
        &mut bounds,
    )
    .expect("core spline fit");
    segments.truncate(n_seg);
    bounds.truncate(n_seg + 1);
    (segments, bounds)
}

struct FittedPool {
    fits: Vec<(String, SplineFidelity, Vec<QuadCoeffs>, Vec<f32>, Vec<f64>)>,
    c0_fso: CodecSpec,
    c1_fso: CodecSpec,
    c2_fso: CodecSpec,
}

fn build_fitted_pool(cases: &[FixtureCase]) -> FittedPool {
    let mut fits = Vec::new();
    let (mut min_c0, mut max_c0) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_c1, mut max_c1) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_c2, mut max_c2) = (f64::INFINITY, f64::NEG_INFINITY);

    for case in cases {
        for fidelity in [SplineFidelity::Unweighted, SplineFidelity::MassWeighted] {
            let (segs, bounds) = fit_case(case, fidelity);
            let max_depth = f64::from(*bounds.last().unwrap());
            let valid_midpoints: Vec<f64> = case
                .midpoints
                .iter()
                .copied()
                .filter(|&d| d >= f64::from(bounds[0]) && d <= max_depth)
                .collect();
            for s in &segs {
                min_c0 = min_c0.min(f64::from(s.c0));
                max_c0 = max_c0.max(f64::from(s.c0));
                min_c1 = min_c1.min(f64::from(s.c1));
                max_c1 = max_c1.max(f64::from(s.c1));
                min_c2 = min_c2.min(f64::from(s.c2));
                max_c2 = max_c2.max(f64::from(s.c2));
            }
            fits.push((case.name.clone(), fidelity, segs, bounds, valid_midpoints));
        }
    }

    FittedPool {
        fits,
        c0_fso: fixed_scale_offset_for_range(min_c0, max_c0).unwrap(),
        c1_fso: fixed_scale_offset_for_range(min_c1, max_c1).unwrap(),
        c2_fso: fixed_scale_offset_for_range(min_c2, max_c2).unwrap(),
    }
}

fn audit_budget(
    pool: &FittedPool,
    c0_codec: CodecSpec,
    c1_codec: CodecSpec,
    c2_codec: CodecSpec,
) -> ErrorStats {
    let mut stats = ErrorStats::default();

    for (_name, _fidelity, ref_segs, bounds, midpoints) in &pool.fits {
        let q_segs: Vec<QuadCoeffs> = ref_segs
            .iter()
            .map(|s| {
                let c0 = quantize_f32(s.c0, c0_codec).unwrap();
                let c1 = quantize_f32(s.c1, c1_codec).unwrap();
                let c2 = quantize_f32(s.c2, c2_codec).unwrap();
                ErrorStats::update_rel(
                    &mut stats.max_abs_c0,
                    &mut stats.max_rel_c0,
                    f64::from(c0),
                    f64::from(s.c0),
                );
                ErrorStats::update_rel(
                    &mut stats.max_abs_c1,
                    &mut stats.max_rel_c1,
                    f64::from(c1),
                    f64::from(s.c1),
                );
                ErrorStats::update_rel(
                    &mut stats.max_abs_c2,
                    &mut stats.max_rel_c2,
                    f64::from(c2),
                    f64::from(s.c2),
                );
                QuadCoeffs { c0, c1, c2 }
            })
            .collect();

        for &d in midpoints {
            let ref_v = evaluate(ref_segs, bounds, d, ClampPolicy::None).unwrap();
            let q_v = evaluate(&q_segs, bounds, d, ClampPolicy::None).unwrap();
            ErrorStats::update_rel(&mut stats.max_abs_eval, &mut stats.max_rel_eval, q_v, ref_v);
        }

        let top = f64::from(bounds[0]);
        let bot = f64::from(*bounds.last().unwrap());
        for (a, b) in [(top, bot), (0.0, 30.0_f64.min(bot))] {
            let ref_stock = stock_mass_space(ref_segs, bounds, a, b).unwrap();
            let q_stock = stock_mass_space(&q_segs, bounds, a, b).unwrap();
            ErrorStats::update_rel(
                &mut stats.max_abs_stock,
                &mut stats.max_rel_stock,
                q_stock,
                ref_stock,
            );
        }
    }

    stats
}

fn zarr_roundtrip_1d(values: &[f32], codec: CodecSpec, path: &str) -> Vec<f32> {
    let n = values.len() as u64;
    let store = Arc::new(MemoryStore::new());
    let subchunk = vec![std::num::NonZeroU64::new(n).unwrap()];
    let sharding = zarrs_sharding_codec(codec, subchunk.clone(), DEFAULT_ZSTD_LEVEL).unwrap();
    let array = ArrayBuilder::new(
        vec![n],
        subchunk,
        zarrs_data_type(codec),
        zarrs_fill_value(codec),
    )
    .array_to_bytes_codec(Arc::new(sharding))
    .build(store, path)
    .unwrap();
    array.store_metadata().unwrap();
    let encoded = encode_f32_bytes(values, codec).unwrap();
    array.store_chunk(&[0], encoded).unwrap();
    let decoded = array
        .retrieve_array_subset(&ArraySubset::new_with_ranges(&[0..n]))
        .unwrap();
    decode_f32_bytes(decoded, codec).unwrap()
}

#[test]
fn quantization_audit_jacobs2000_and_toy() {
    let cases = load_mpspline_cases();
    assert_eq!(cases.len(), 6);
    let pool = build_fitted_pool(&cases);

    let budget = DefaultPrecisionBudget::DEFAULT;
    let configs = [
        (
            "all_f32",
            CodecSpec::Float32,
            CodecSpec::Float32,
            CodecSpec::Float32,
        ),
        (
            "all_f16",
            CodecSpec::Float16,
            CodecSpec::Float16,
            CodecSpec::Float16,
        ),
        (
            "all_bf16",
            CodecSpec::BFloat16,
            CodecSpec::BFloat16,
            CodecSpec::BFloat16,
        ),
        ("all_fso_i16", pool.c0_fso, pool.c1_fso, pool.c2_fso),
        (
            "c0_f16_only",
            CodecSpec::Float16,
            CodecSpec::Float32,
            CodecSpec::Float32,
        ),
        (
            "c1_f16_only",
            CodecSpec::Float32,
            CodecSpec::Float16,
            CodecSpec::Float32,
        ),
        (
            "c2_f16_only",
            CodecSpec::Float32,
            CodecSpec::Float32,
            CodecSpec::Float16,
        ),
        (
            "c2_bf16_only",
            CodecSpec::Float32,
            CodecSpec::Float32,
            CodecSpec::BFloat16,
        ),
        ("default_budget", budget.c0, budget.c1, budget.c2),
    ];

    println!(
        "\n{:<15} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "config",
        "c0_abs",
        "c0_rel",
        "c1_abs",
        "c1_rel",
        "c2_abs",
        "c2_rel",
        "eval_abs",
        "eval_rel",
        "stock_abs",
        "stock_rel"
    );
    println!("{}", "-".repeat(125));

    let mut default_stats = ErrorStats::default();
    for (label, c0, c1, c2) in configs {
        let s = audit_budget(&pool, c0, c1, c2);
        println!(
            "{:<15} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e}",
            label,
            s.max_abs_c0,
            s.max_rel_c0,
            s.max_abs_c1,
            s.max_rel_c1,
            s.max_abs_c2,
            s.max_rel_c2,
            s.max_abs_eval,
            s.max_rel_eval,
            s.max_abs_stock,
            s.max_rel_stock
        );
        if label == "default_budget" {
            default_stats = s;
        }
    }

    // Verify zarrs sharded codec round-trip matches scalar quantization bit-for-bit on jacobs2000.
    let jacobs_segs = &pool.fits[0].2;
    let c0_vals: Vec<f32> = jacobs_segs.iter().map(|s| s.c0).collect();
    let c1_vals: Vec<f32> = jacobs_segs.iter().map(|s| s.c1).collect();
    let c2_vals: Vec<f32> = jacobs_segs.iter().map(|s| s.c2).collect();
    let c0_rt = zarr_roundtrip_1d(&c0_vals, budget.c0, "/jacobs/c0");
    let c1_rt = zarr_roundtrip_1d(&c1_vals, budget.c1, "/jacobs/c1");
    let c2_rt = zarr_roundtrip_1d(&c2_vals, budget.c2, "/jacobs/c2");
    for (i, s) in jacobs_segs.iter().enumerate() {
        assert_eq!(
            c0_rt[i].to_bits(),
            quantize_f32(s.c0, budget.c0).unwrap().to_bits()
        );
        assert_eq!(
            c1_rt[i].to_bits(),
            quantize_f32(s.c1, budget.c1).unwrap().to_bits()
        );
        assert_eq!(
            c2_rt[i].to_bits(),
            quantize_f32(s.c2, budget.c2).unwrap().to_bits()
        );
    }

    // Verify DefaultPrecisionBudget ILR coordinate quantization on golden texture compositions.
    let ilr_path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/golden/ilr.json");
    let ilr_json: Value =
        serde_json::from_str(&std::fs::read_to_string(ilr_path).unwrap()).unwrap();
    let mut max_ilr_part_abs = 0.0_f64;
    for case in ilr_json["cases"].as_array().unwrap() {
        let comp = case["inputs"]["composition"].as_array().unwrap();
        let x = [
            comp[0].as_f64().unwrap(),
            comp[1].as_f64().unwrap(),
            comp[2].as_f64().unwrap(),
        ];
        let z = ilr_forward(x).unwrap();
        let z_q = [
            f64::from(quantize_f32(z[0] as f32, budget.ilr).unwrap()),
            f64::from(quantize_f32(z[1] as f32, budget.ilr).unwrap()),
        ];
        let x_ref = ilr_inverse(z).unwrap();
        let x_q = ilr_inverse(z_q).unwrap();
        for (a, b) in x_q.iter().zip(x_ref.iter()) {
            max_ilr_part_abs = max_ilr_part_abs.max((a - b).abs());
        }
    }
    println!("default_budget ilr closure max part abs error: {max_ilr_part_abs:.3e}");

    // Explicit tolerance assertions for DefaultPrecisionBudget::DEFAULT.
    assert_eq!(default_stats.max_abs_c2, 0.0, "c2 is stored lossless f32");
    assert!(
        default_stats.max_rel_c0 <= 5e-4,
        "c0 rel err too high: {}",
        default_stats.max_rel_c0
    );
    assert!(
        default_stats.max_rel_c1 <= 5e-4,
        "c1 rel err too high: {}",
        default_stats.max_rel_c1
    );
    assert!(
        default_stats.max_rel_eval <= 1e-3,
        "eval rel err too high: {}",
        default_stats.max_rel_eval
    );
    assert!(
        default_stats.max_rel_stock <= 5e-4,
        "stock rel err too high: {}",
        default_stats.max_rel_stock
    );
    assert!(
        max_ilr_part_abs <= 1e-3,
        "ilr composition error too high: {max_ilr_part_abs}"
    );
}
