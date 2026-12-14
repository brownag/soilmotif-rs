use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::Value;
use soilmotif_core::fpca::integral as fpca_integral;
use soilmotif_core::ilr::{ilr_forward, ilr_inverse};
use soilmotif_core::integrate::{stock_fixed_depth_from_mass, stock_mass_space};
use soilmotif_core::mapping::horizon_mass;
use soilmotif_core::spline::fit_equal_area_quad_gapped;
use soilmotif_core::{QuadCoeffs, SplineFidelity};
use soilmotif_zarr::quantize::quantize_f32;
use soilmotif_zarr::{
    write_soilmotif_store, BasisTableSpec, CodecSpec, DefaultPrecisionBudget, EncodingKind,
    FidelityKind, PropertyEntry, PropertySpec, SoilmotifGridData, SoilmotifMetadata,
    SoilmotifReader, TextureIlrSpec, WriterConfig, DEFAULT_SUBCHUNK_SHAPE, SCHEMA_VERSION_V1,
};
use tempfile::TempDir;
use zarrs::array::ArrayShardedExt;
use zarrs::config::UseConsolidatedMetadata;
use zarrs::filesystem::FilesystemStore;
use zarrs::group::Group;

const H: usize = 4;
const NY: usize = 80;
const NX: usize = 90;

fn build_mass_space_metadata() -> SoilmotifMetadata {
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
    properties.insert(
        "texture_ilr".to_string(),
        PropertyEntry::TextureIlr(TextureIlrSpec {
            simplex: vec!["sand".to_string(), "silt".to_string(), "clay".to_string()],
            basis: "helmert_3".to_string(),
            arrays: vec![
                "ilr1_c0".to_string(),
                "ilr1_c1".to_string(),
                "ilr1_c2".to_string(),
                "ilr2_c0".to_string(),
                "ilr2_c1".to_string(),
                "ilr2_c2".to_string(),
            ],
        }),
    );

    SoilmotifMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        encoding: EncodingKind::PiecewiseQuadMassSpace,
        coordinate_space: "fine_earth_mass_g_cm2".to_string(),
        max_horizons: H,
        padding_rule: "zero_thickness_at_max".to_string(),
        lambda: 0.1,
        fidelity: FidelityKind::MassWeighted,
        properties,
        basis_tables: None,
    }
}

struct SyntheticGrid {
    y: Vec<f64>,
    x: Vec<f64>,
    z_max: Vec<f32>,
    m_max: Vec<f32>,
    boundary_m: Vec<f32>,
    boundary_z: Vec<f32>,
    soc_c0: Vec<f32>,
    soc_c1: Vec<f32>,
    soc_c2: Vec<f32>,
    ilr1_c0: Vec<f32>,
    ilr1_c1: Vec<f32>,
    ilr1_c2: Vec<f32>,
    ilr2_c0: Vec<f32>,
    ilr2_c1: Vec<f32>,
    ilr2_c2: Vec<f32>,
    pixel_ref_stock_esm: Vec<f64>,
    pixel_ref_stock_fd: Vec<f64>,
}

fn generate_synthetic_grid() -> SyntheticGrid {
    let n_pix = NY * NX;
    let y: Vec<f64> = (0..NY).map(|iy| 45.0 - iy as f64 * 0.01).collect();
    let x: Vec<f64> = (0..NX).map(|ix| -120.0 + ix as f64 * 0.01).collect();

    let mut z_max = vec![0.0_f32; n_pix];
    let mut m_max = vec![0.0_f32; n_pix];
    let mut boundary_m = vec![0.0_f32; (H - 1) * n_pix];
    let mut boundary_z = vec![0.0_f32; (H - 1) * n_pix];

    let mut soc_c0 = vec![0.0_f32; H * n_pix];
    let mut soc_c1 = vec![0.0_f32; H * n_pix];
    let mut soc_c2 = vec![0.0_f32; H * n_pix];

    let mut ilr1_c0 = vec![0.0_f32; H * n_pix];
    let mut ilr1_c1 = vec![0.0_f32; H * n_pix];
    let mut ilr1_c2 = vec![0.0_f32; H * n_pix];
    let mut ilr2_c0 = vec![0.0_f32; H * n_pix];
    let mut ilr2_c1 = vec![0.0_f32; H * n_pix];
    let mut ilr2_c2 = vec![0.0_f32; H * n_pix];

    let mut pixel_ref_stock_esm = Vec::with_capacity(n_pix);
    let mut pixel_ref_stock_fd = Vec::with_capacity(n_pix);

    let mut seg_buf = [QuadCoeffs::default(); 16];
    let mut bnd_buf = [0.0_f32; 17];

    for iy in 0..NY {
        for ix in 0..NX {
            let p = iy * NX + ix;
            let fx = (ix as f64) / (NX as f64);
            let fy = (iy as f64) / (NY as f64);

            // Depth bounds per horizon (contiguous 0..z_max)
            let dz = [
                12.0 + 4.0 * fy,
                18.0 + 6.0 * fx,
                30.0 + 5.0 * fy,
                40.0 + 10.0 * fx,
            ];
            let mut z_cur = 0.0_f64;
            let mut bz = Vec::with_capacity(H);
            let mut dm_vec = Vec::with_capacity(H);
            let mut m_tops = Vec::with_capacity(H);
            let mut m_bots = Vec::with_capacity(H);
            let mut m_cur = 0.0_f64;

            for h in 0..H {
                let top = z_cur;
                let bot = z_cur + dz[h];
                z_cur = bot;
                bz.push((top, bot));

                let bd = 1.05 + 0.12 * (h as f64) + 0.08 * fx;
                let rf = 0.03 * (h as f64) + 0.02 * fy;
                let dm = horizon_mass(top, bot, bd, rf).expect("valid horizon mass");
                dm_vec.push(dm);
                m_tops.push(m_cur as f32);
                m_cur += dm;
                m_bots.push(m_cur as f32);
            }

            z_max[p] = z_cur as f32;
            m_max[p] = m_cur as f32;
            for h in 0..(H - 1) {
                boundary_m[h * n_pix + p] = m_bots[h];
                boundary_z[h * n_pix + p] = bz[h].1 as f32;
            }

            let soc_means = [
                (38.0 + 12.0 * fx + 6.0 * fy) as f32,
                (22.0 + 8.0 * fx) as f32,
                (11.0 + 4.0 * fy) as f32,
                (4.5 + 2.0 * fx) as f32,
            ];
            let n_seg = fit_equal_area_quad_gapped::<8>(
                &m_tops,
                &m_bots,
                &soc_means,
                0.1,
                SplineFidelity::MassWeighted,
                &mut seg_buf,
                &mut bnd_buf,
            )
            .expect("fit SOC spline");
            assert_eq!(n_seg, H);
            for h in 0..H {
                soc_c0[h * n_pix + p] = seg_buf[h].c0;
                soc_c1[h * n_pix + p] = seg_buf[h].c1;
                soc_c2[h * n_pix + p] = seg_buf[h].c2;
            }

            let esm_stock = stock_mass_space(&seg_buf[..H], &bnd_buf[..=H], 0.0, 30.0)
                .expect("reference ESM stock");
            let fd_stock =
                stock_fixed_depth_from_mass(&seg_buf[..H], &bnd_buf[..=H], &bz, &dm_vec, 0.0, 30.0)
                    .expect("reference FD stock");
            pixel_ref_stock_esm.push(esm_stock);
            pixel_ref_stock_fd.push(fd_stock);

            // Texture ILR (sand, silt, clay) -> 2 ILR coordinates
            let mut ilr1_means = [0.0_f32; H];
            let mut ilr2_means = [0.0_f32; H];
            for h in 0..H {
                let sand = 0.45 - 0.05 * (h as f64) + 0.1 * fx;
                let clay = 0.20 + 0.04 * (h as f64) + 0.05 * fy;
                let silt = 1.0 - sand - clay;
                let [z1, z2] = ilr_forward([sand, silt, clay]).expect("valid simplex");
                ilr1_means[h] = z1 as f32;
                ilr2_means[h] = z2 as f32;
            }
            fit_equal_area_quad_gapped::<8>(
                &m_tops,
                &m_bots,
                &ilr1_means,
                0.1,
                SplineFidelity::MassWeighted,
                &mut seg_buf,
                &mut bnd_buf,
            )
            .expect("fit ilr1");
            for h in 0..H {
                ilr1_c0[h * n_pix + p] = seg_buf[h].c0;
                ilr1_c1[h * n_pix + p] = seg_buf[h].c1;
                ilr1_c2[h * n_pix + p] = seg_buf[h].c2;
            }
            fit_equal_area_quad_gapped::<8>(
                &m_tops,
                &m_bots,
                &ilr2_means,
                0.1,
                SplineFidelity::MassWeighted,
                &mut seg_buf,
                &mut bnd_buf,
            )
            .expect("fit ilr2");
            for h in 0..H {
                ilr2_c0[h * n_pix + p] = seg_buf[h].c0;
                ilr2_c1[h * n_pix + p] = seg_buf[h].c1;
                ilr2_c2[h * n_pix + p] = seg_buf[h].c2;
            }
        }
    }

    SyntheticGrid {
        y,
        x,
        z_max,
        m_max,
        boundary_m,
        boundary_z,
        soc_c0,
        soc_c1,
        soc_c2,
        ilr1_c0,
        ilr1_c1,
        ilr1_c2,
        ilr2_c0,
        ilr2_c1,
        ilr2_c2,
        pixel_ref_stock_esm,
        pixel_ref_stock_fd,
    }
}

#[test]
fn multi_horizon_gridded_roundtrip_and_stock_integration() {
    let dir = TempDir::new().expect("temp dir");
    let store = Arc::new(FilesystemStore::new(dir.path()).expect("filesystem store"));

    let meta = build_mass_space_metadata();
    let grid = generate_synthetic_grid();

    let mut arrays = BTreeMap::new();
    arrays.insert("soc_c0".to_string(), grid.soc_c0.as_slice());
    arrays.insert("soc_c1".to_string(), grid.soc_c1.as_slice());
    arrays.insert("soc_c2".to_string(), grid.soc_c2.as_slice());
    arrays.insert("ilr1_c0".to_string(), grid.ilr1_c0.as_slice());
    arrays.insert("ilr1_c1".to_string(), grid.ilr1_c1.as_slice());
    arrays.insert("ilr1_c2".to_string(), grid.ilr1_c2.as_slice());
    arrays.insert("ilr2_c0".to_string(), grid.ilr2_c0.as_slice());
    arrays.insert("ilr2_c1".to_string(), grid.ilr2_c1.as_slice());
    arrays.insert("ilr2_c2".to_string(), grid.ilr2_c2.as_slice());

    let data = SoilmotifGridData {
        metadata: &meta,
        y: &grid.y,
        x: &grid.x,
        z_max: &grid.z_max,
        m_max: &grid.m_max,
        boundary_m: Some(&grid.boundary_m),
        boundary_z: Some(&grid.boundary_z),
        arrays,
    };

    // Default inner subchunk (1, 64, 64), outer shard (4, 64, 64) so 80x90 spans 2x2 shards.
    let config = WriterConfig::default().with_outer_shard_shape([H as u64, 64, 64]);
    assert_eq!(config.subchunk_shape, DEFAULT_SUBCHUNK_SHAPE);
    write_soilmotif_store(store.clone(), &data, &config).expect("write soilmotif store");

    // 1. Verify root zarr.json contains consolidated_metadata + soilmotif attributes.
    let root_zarr_json =
        std::fs::read_to_string(dir.path().join("zarr.json")).expect("root zarr.json");
    let root_val: Value = serde_json::from_str(&root_zarr_json).expect("parse root zarr.json");
    assert_eq!(root_val["zarr_format"], 3);
    assert_eq!(root_val["node_type"], "group");
    assert!(root_val["attributes"]["soilmotif"].is_object());
    assert_eq!(root_val["consolidated_metadata"]["kind"], "inline");
    let cons_map = root_val["consolidated_metadata"]["metadata"]
        .as_object()
        .expect("consolidated metadata map");
    for expected_key in [
        "y",
        "x",
        "horizon",
        "z_max",
        "m_max",
        "boundary_m",
        "boundary_z",
        "soc_c0",
        "soc_c1",
        "soc_c2",
        "ilr1_c0",
        "ilr2_c2",
    ] {
        assert!(
            cons_map.contains_key(expected_key),
            "missing '{expected_key}' in consolidated_metadata"
        );
    }

    // 2. Open with SoilmotifReader using UseConsolidatedMetadata::Auto and Must.
    let reader = SoilmotifReader::open(store.clone()).expect("open reader");
    assert!(reader.used_consolidated_metadata());
    assert_eq!(reader.metadata(), &meta);
    assert_eq!(reader.shape_yx(), (NY, NX));
    assert_eq!(reader.n_horizons(), H);
    assert_eq!(reader.y(), grid.y.as_slice());
    assert_eq!(reader.x(), grid.x.as_slice());
    assert_eq!(reader.horizon(), &[0, 1, 2, 3]);
    assert!(reader.has_boundary_m());
    assert!(reader.has_boundary_z());

    let reader_must = SoilmotifReader::open_with_policy(store, UseConsolidatedMetadata::Must)
        .expect("open with Must");
    assert!(reader_must.used_consolidated_metadata());

    // 3. Verify dimension_names and sharding metadata on arrays.
    let soc_c0_arr = reader.array("soc_c0").expect("soc_c0 array");
    assert!(soc_c0_arr.is_sharded());
    let dim_names: Vec<Option<&str>> = soc_c0_arr
        .dimension_names()
        .as_ref()
        .expect("dimension_names set")
        .iter()
        .map(|d| d.as_deref())
        .collect();
    assert_eq!(dim_names, vec![Some("horizon"), Some("y"), Some("x")]);
    let sub_shape: Vec<u64> = soc_c0_arr
        .subchunk_grid()
        .chunk_shape(&[0, 0, 0])
        .unwrap()
        .unwrap()
        .iter()
        .map(|v| v.get())
        .collect();
    assert_eq!(sub_shape, vec![1, 64, 64]);

    let z_max_arr = reader.array("z_max").expect("z_max array");
    assert!(z_max_arr.is_sharded());
    let z_max_dims: Vec<Option<&str>> = z_max_arr
        .dimension_names()
        .as_ref()
        .expect("z_max dimension_names")
        .iter()
        .map(|d| d.as_deref())
        .collect();
    assert_eq!(z_max_dims, vec![Some("y"), Some("x")]);

    // 4. Read tiles across shard/subchunk boundaries and verify shard index caching.
    assert_eq!(reader.shard_index_cache_len("soc_c0"), Some(0));

    let tiles = [(0_u64..64, 0_u64..64), (64..80, 64..90), (32..75, 40..85)];
    let budget = DefaultPrecisionBudget::DEFAULT;

    let mut max_rel_esm = 0.0_f64;
    let mut max_rel_fd = 0.0_f64;

    for (y_range, x_range) in tiles {
        let support = reader
            .read_support_tile(y_range.clone(), x_range.clone())
            .expect("read support tile");
        let soc = reader
            .read_property_tile("soc", y_range.clone(), x_range.clone())
            .expect("read soc tile");
        let ilr = reader
            .read_property_tile("texture_ilr", y_range.clone(), x_range.clone())
            .expect("read ilr tile");

        let tile_ny = (y_range.end - y_range.start) as usize;
        let tile_nx = (x_range.end - x_range.start) as usize;
        let tile_pix = tile_ny * tile_nx;

        let bnd_m_tile = support.boundary_m.as_ref().expect("boundary_m tile");
        let bnd_z_tile = support.boundary_z.as_ref().expect("boundary_z tile");

        for ty in 0..tile_ny {
            for tx in 0..tile_nx {
                let gy = y_range.start as usize + ty;
                let gx = x_range.start as usize + tx;
                let g_idx = gy * NX + gx;
                let t_idx = ty * tile_nx + tx;

                assert_eq!(support.z_max[t_idx].to_bits(), grid.z_max[g_idx].to_bits());
                assert_eq!(support.m_max[t_idx].to_bits(), grid.m_max[g_idx].to_bits());

                // Verify SoA horizon_slice matches quantized original coefficients bit-for-bit.
                let mut segs = Vec::with_capacity(H);
                let mut bounds_m = Vec::with_capacity(H + 1);
                let mut bounds_z = Vec::with_capacity(H);
                let mut dm = Vec::with_capacity(H);
                bounds_m.push(0.0_f32);

                for h in 0..H {
                    let c0_plane = soc.horizon_slice("soc_c0", h).expect("c0 slice");
                    let c1_plane = soc.horizon_slice("soc_c1", h).expect("c1 slice");
                    let c2_plane = soc.horizon_slice("soc_c2", h).expect("c2 slice");

                    let c0 = c0_plane[t_idx];
                    let c1 = c1_plane[t_idx];
                    let c2 = c2_plane[t_idx];

                    let exp_c0 = quantize_f32(grid.soc_c0[h * (NY * NX) + g_idx], budget.c0)
                        .expect("quantize c0");
                    let exp_c1 = quantize_f32(grid.soc_c1[h * (NY * NX) + g_idx], budget.c1)
                        .expect("quantize c1");
                    let exp_c2 = quantize_f32(grid.soc_c2[h * (NY * NX) + g_idx], budget.c2)
                        .expect("quantize c2");

                    assert_eq!(c0.to_bits(), exp_c0.to_bits());
                    assert_eq!(c1.to_bits(), exp_c1.to_bits());
                    assert_eq!(c2.to_bits(), exp_c2.to_bits());
                    segs.push(QuadCoeffs { c0, c1, c2 });

                    let ilr1_c0 = ilr.horizon_slice("ilr1_c0", h).unwrap()[t_idx];
                    let exp_ilr1_c0 =
                        quantize_f32(grid.ilr1_c0[h * (NY * NX) + g_idx], budget.ilr).unwrap();
                    assert_eq!(ilr1_c0.to_bits(), exp_ilr1_c0.to_bits());
                    let ilr2_c0 = ilr.horizon_slice("ilr2_c0", h).unwrap()[t_idx];
                    let [s, si, cl] = ilr_inverse([f64::from(ilr1_c0), f64::from(ilr2_c0)])
                        .expect("valid ilr inverse");
                    assert!((s + si + cl - 1.0).abs() < 1e-12);

                    if h + 1 < H {
                        let bm = bnd_m_tile[h * tile_pix + t_idx];
                        let bz_top = if h == 0 {
                            0.0
                        } else {
                            f64::from(bnd_z_tile[(h - 1) * tile_pix + t_idx])
                        };
                        let bz_bot = f64::from(bnd_z_tile[h * tile_pix + t_idx]);
                        let prev_m = f64::from(*bounds_m.last().unwrap());
                        bounds_m.push(bm);
                        bounds_z.push((bz_top, bz_bot));
                        dm.push(f64::from(bm) - prev_m);
                    } else {
                        let bz_top = f64::from(bnd_z_tile[(h - 1) * tile_pix + t_idx]);
                        let prev_m = f64::from(*bounds_m.last().unwrap());
                        bounds_m.push(support.m_max[t_idx]);
                        bounds_z.push((bz_top, f64::from(support.z_max[t_idx])));
                        dm.push(f64::from(support.m_max[t_idx]) - prev_m);
                    }
                }

                // Compare soilmotif-core stock integration against unquantized reference.
                let esm = stock_mass_space(&segs, &bounds_m, 0.0, 30.0).expect("ESM stock");
                let fd = stock_fixed_depth_from_mass(&segs, &bounds_m, &bounds_z, &dm, 0.0, 30.0)
                    .expect("FD stock");
                let ref_esm = grid.pixel_ref_stock_esm[g_idx];
                let ref_fd = grid.pixel_ref_stock_fd[g_idx];

                max_rel_esm = max_rel_esm.max((esm - ref_esm).abs() / ref_esm.abs());
                max_rel_fd = max_rel_fd.max((fd - ref_fd).abs() / ref_fd.abs());
            }
        }
    }

    eprintln!("roundtrip measured max_rel_esm={max_rel_esm:.3e}, max_rel_fd={max_rel_fd:.3e}");
    assert!(
        max_rel_esm < 1e-3,
        "ESM stock max relative error {max_rel_esm} exceeded 1e-3 budget"
    );
    assert!(
        max_rel_fd < 1e-3,
        "FD stock max relative error {max_rel_fd} exceeded 1e-3 budget"
    );

    // 5. Verify shard index cache populated and reused (at most 4 shards in a 2x2 shard grid).
    let cached_shards = reader.shard_index_cache_len("soc_c0").expect("cache len");
    assert_eq!(cached_shards, 4);

    // Re-reading a subchunk inside shard [0, 0, 0] keeps cache size at 4 and matches tile values.
    let sub0 = reader
        .read_subchunk("soc_c0", &[0, 0, 0])
        .expect("read subchunk [0,0,0]");
    assert_eq!(sub0.len(), 64 * 64);
    assert_eq!(reader.shard_index_cache_len("soc_c0"), Some(4));
    let tile0 = reader
        .read_array_tile("soc_c0", 0..1, 0..64, 0..64)
        .expect("read tile 0..64");
    assert_eq!(sub0.len(), tile0.len());
    for (a, b) in sub0.iter().zip(tile0.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // Edge subchunk [0, 1, 1] is padded with NaN outside [0..80, 0..90].
    let edge_sub = reader
        .read_subchunk("soc_c0", &[0, 1, 1])
        .expect("read edge subchunk");
    assert_eq!(edge_sub.len(), 64 * 64);
    assert!(edge_sub[0].is_finite());
    assert!(edge_sub[64 * 64 - 1].is_nan());
}

#[test]
fn fpca_basis_tables_and_fallback_without_consolidated_metadata() {
    let dir = TempDir::new().expect("temp dir");
    let store = Arc::new(FilesystemStore::new(dir.path()).expect("filesystem store"));

    let mut properties = BTreeMap::new();
    properties.insert(
        "soc".to_string(),
        PropertyEntry::Scalar(PropertySpec {
            units: "g kg-1".to_string(),
            vlow: 0.0,
            vhigh: 600.0,
            arrays: vec!["soc_pc1".to_string(), "soc_pc2".to_string()],
        }),
    );

    let mut basis_tables = BTreeMap::new();
    basis_tables.insert(
        "soc".to_string(),
        BasisTableSpec {
            z_grid: vec![0.0, 10.0, 20.0],
            phi: vec![1.0, 1.0, 1.0, 0.0, 1.0, 2.0],
            big_phi: vec![0.0, 10.0, 20.0, 0.0, 5.0, 20.0],
        },
    );

    let meta = SoilmotifMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        encoding: EncodingKind::Fpca,
        coordinate_space: "depth_cm".to_string(),
        max_horizons: 1,
        padding_rule: "zero_thickness_at_max".to_string(),
        lambda: 0.0,
        fidelity: FidelityKind::Unweighted,
        properties,
        basis_tables: Some(basis_tables),
    };

    let y = [10.0_f64, 20.0];
    let x = [30.0_f64, 40.0, 50.0];
    let z_max = [20.0_f32; 6];
    let m_max = [25.0_f32; 6];
    let pc1 = [2.0_f32, 3.0, 4.0, 1.5, 2.5, 3.5];
    let pc2 = [1.0_f32, 0.5, -0.5, 0.25, 1.25, -1.0];

    let mut arrays = BTreeMap::new();
    arrays.insert("soc_pc1".to_string(), pc1.as_slice());
    arrays.insert("soc_pc2".to_string(), pc2.as_slice());

    let data = SoilmotifGridData {
        metadata: &meta,
        y: &y,
        x: &x,
        z_max: &z_max,
        m_max: &m_max,
        boundary_m: None,
        boundary_z: None,
        arrays,
    };

    let config = WriterConfig::default().with_outer_shard_shape([1, 64, 64]);
    write_soilmotif_store(store.clone(), &data, &config).expect("write fpca store");

    let reader = SoilmotifReader::open(store.clone()).expect("open fpca store");
    assert!(reader.used_consolidated_metadata());
    let table_ref = reader
        .basis_table("soc")
        .expect("valid basis table")
        .expect("soc basis table");
    let tile = reader
        .read_property_tile("soc", 0..2, 0..3)
        .expect("read fpca score tile");
    let pc1_got = tile.horizon_slice("soc_pc1", 0).unwrap();
    let pc2_got = tile.horizon_slice("soc_pc2", 0).unwrap();

    for i in 0..6 {
        let ref_int = fpca_integral(
            table_ref,
            &[f64::from(pc1[i]), f64::from(pc2[i])],
            0.0,
            20.0,
        )
        .expect("ref fpca integral");
        let got_int = fpca_integral(
            table_ref,
            &[f64::from(pc1_got[i]), f64::from(pc2_got[i])],
            0.0,
            20.0,
        )
        .expect("got fpca integral");
        assert!((got_int - ref_int).abs() < 0.05);
    }

    // Strip consolidated_metadata from root group to test UseConsolidatedMetadata::Auto fallback vs Must error.
    let mut root_group = Group::open(store.clone(), "/").expect("open root group");
    root_group.set_consolidated_metadata(None);
    root_group.store_metadata().expect("store stripped root");

    let err = SoilmotifReader::open_with_policy(store.clone(), UseConsolidatedMetadata::Must)
        .err()
        .expect("Must should fail without consolidated_metadata");
    assert!(err.to_string().contains("consolidated_metadata"));

    let fallback_reader = SoilmotifReader::open_with_policy(store, UseConsolidatedMetadata::Auto)
        .expect("Auto should fall back without consolidated_metadata");
    assert!(!fallback_reader.used_consolidated_metadata());
    let fallback_tile = fallback_reader
        .read_property_tile("soc", 0..2, 0..3)
        .expect("fallback tile read");
    assert_eq!(fallback_tile, tile);
}

#[test]
fn writer_rejects_invalid_shard_shapes_and_missing_arrays() {
    let dir = TempDir::new().expect("temp dir");
    let store = Arc::new(FilesystemStore::new(dir.path()).expect("filesystem store"));
    let meta = build_mass_space_metadata();

    let y = [0.0_f64, 1.0];
    let x = [0.0_f64, 1.0];
    let z_max = [100.0_f32; 4];
    let m_max = [120.0_f32; 4];
    let empty_arrays = BTreeMap::new();
    let data_missing = SoilmotifGridData {
        metadata: &meta,
        y: &y,
        x: &x,
        z_max: &z_max,
        m_max: &m_max,
        boundary_m: None,
        boundary_z: None,
        arrays: empty_arrays,
    };
    let err = write_soilmotif_store(store.clone(), &data_missing, &WriterConfig::default())
        .expect_err("missing arrays rejected");
    assert!(err.to_string().contains("missing parameter array"));

    // Non-multiple outer shard shape rejected.
    let zeros = vec![0.0_f32; H * 4];
    let mut full_arrays = BTreeMap::new();
    for name in [
        "soc_c0", "soc_c1", "soc_c2", "ilr1_c0", "ilr1_c1", "ilr1_c2", "ilr2_c0", "ilr2_c1",
        "ilr2_c2",
    ] {
        full_arrays.insert(name.to_string(), zeros.as_slice());
    }
    let data_valid = SoilmotifGridData {
        metadata: &meta,
        y: &y,
        x: &x,
        z_max: &z_max,
        m_max: &m_max,
        boundary_m: None,
        boundary_z: None,
        arrays: full_arrays,
    };
    let bad_config = WriterConfig::default()
        .with_subchunk_shape([1, 64, 64])
        .with_outer_shard_shape([H as u64, 100, 100]);
    let err = write_soilmotif_store(store, &data_valid, &bad_config)
        .expect_err("non-multiple shard shape rejected");
    assert!(err.to_string().contains("multiple"));

    let _ = CodecSpec::Float32;
}
