//! Multi-tile `soilmotif.v1` fixture for `read_soilmotif_zarr` tests.
//!
//! Usage: `zarr_fixture <out_dir> [ny nx [writer-default|single|grouped]]`.
//! Writes `store/` (H=4, one 32x32 tile per shard file when no layout is named).
//! Without dimensions, also writes `store_noz/` (no `boundary_z`) and
//! `expected.csv` computed with the core kernels from the values read back from `store/`.
//! Sized fixtures are intended for benchmarks and omit those additional outputs.
//! Coordinates are k/100 so SQL decimal literals equal the stored f64 exactly.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use soilmotif_core::integrate::stock_mass_space;
use soilmotif_core::mapping::{depth_to_mass, horizon_mass, mass_to_depth};
use soilmotif_core::spline::fit_equal_area_quad_gapped;
use soilmotif_core::{QuadCoeffs, SplineFidelity};
use soilmotif_zarr::{
    write_soilmotif_store, EncodingKind, FidelityKind, PropertyEntry, PropertySpec,
    SoilmotifGridData, SoilmotifMetadata, SoilmotifReader, WriterConfig, SCHEMA_VERSION_V1,
};
use zarrs::filesystem::FilesystemStore;

const H: usize = 4;
const NY: usize = 80;
const NX: usize = 90;
const TILE: u64 = 32;
const USAGE: &str = "usage: zarr_fixture <out_dir> [ny nx [writer-default|single|grouped]]";

fn main() {
    let mut args = std::env::args().skip(1);
    let out = std::path::PathBuf::from(args.next().expect(USAGE));
    let (ny, nx, standard_fixture, layout) = match (args.next(), args.next(), args.next()) {
        (None, None, None) => (NY, NX, true, None),
        (Some(ny), Some(nx), layout) => (
            ny.parse().expect("ny must be a positive integer"),
            nx.parse().expect("nx must be a positive integer"),
            false,
            layout,
        ),
        _ => panic!("{USAGE}"),
    };
    assert!(args.next().is_none(), "{USAGE}");
    assert!(ny > 0 && nx > 0, "ny and nx must be positive");
    let defaults = WriterConfig::default();
    let config = match layout.as_deref() {
        None => defaults
            .with_subchunk_shape([H as u64, TILE, TILE])
            .with_outer_shard_shape([H as u64, TILE, TILE]),
        Some("writer-default") => defaults,
        Some("single") => {
            let shape = defaults.subchunk_shape;
            defaults.with_outer_shard_shape(shape)
        }
        Some("grouped") => defaults.with_outer_shard_shape([H as u64, 128, 128]),
        Some(_) => panic!("{USAGE}"),
    };
    let n = ny * nx;
    let y: Vec<f64> = (0..ny).map(|i| (4500 - i as i64) as f64 / 100.0).collect();
    let x: Vec<f64> = (0..nx)
        .map(|i| (-12000 + i as i64) as f64 / 100.0)
        .collect();
    let (mut z_max, mut m_max) = (vec![0f32; n], vec![0f32; n]);
    let (mut bnd_m, mut bnd_z) = (vec![0f32; (H - 1) * n], vec![0f32; (H - 1) * n]);
    let mut c = vec![vec![0f32; H * n]; 3];
    let (mut seg, mut edges) = ([QuadCoeffs::default(); 16], [0f32; 17]);
    for iy in 0..ny {
        for ix in 0..nx {
            let p = iy * nx + ix;
            let (fx, fy) = (ix as f64 / nx as f64, iy as f64 / ny as f64);
            let dz = [
                12.0 + 4.0 * fy,
                18.0 + 6.0 * fx,
                30.0 + 5.0 * fy,
                40.0 + 10.0 * fx,
            ];
            let (mut zc, mut mc) = (0.0, 0.0);
            let (mut tops, mut bots) = (vec![], vec![]);
            for h in 0..H {
                let bd = 1.05 + 0.12 * h as f64 + 0.08 * fx;
                let rf = 0.03 * h as f64 + 0.02 * fy;
                let dm = horizon_mass(zc, zc + dz[h], bd, rf).unwrap();
                zc += dz[h];
                tops.push(mc as f32);
                mc += dm;
                bots.push(mc as f32);
                if h + 1 < H {
                    bnd_m[h * n + p] = mc as f32;
                    bnd_z[h * n + p] = zc as f32;
                }
            }
            z_max[p] = zc as f32;
            m_max[p] = mc as f32;
            let means = [
                (38.0 + 12.0 * fx + 6.0 * fy) as f32,
                (22.0 + 8.0 * fx) as f32,
                (11.0 + 4.0 * fy) as f32,
                (4.5 + 2.0 * fx) as f32,
            ];
            fit_equal_area_quad_gapped::<8>(
                &tops,
                &bots,
                &means,
                0.1,
                SplineFidelity::MassWeighted,
                &mut seg,
                &mut edges,
            )
            .unwrap();
            for h in 0..H {
                c[0][h * n + p] = seg[h].c0;
                c[1][h * n + p] = seg[h].c1;
                c[2][h * n + p] = seg[h].c2;
            }
        }
    }
    // Nodata pixels: NaN column depth (iy=5, ix=5) and NaN coefficients (iy=40, ix=40).
    if ny > 5 && nx > 5 {
        m_max[5 * nx + 5] = f32::NAN;
    }
    if ny > 40 && nx > 40 {
        for h in 0..H {
            c[0][h * n + 40 * nx + 40] = f32::NAN;
        }
    }

    let mut properties = BTreeMap::new();
    properties.insert(
        "soc".to_string(),
        PropertyEntry::Scalar(PropertySpec {
            units: "g kg-1".into(),
            vlow: 0.0,
            vhigh: 600.0,
            arrays: ["soc_c0", "soc_c1", "soc_c2"].map(String::from).to_vec(),
        }),
    );
    let metadata = SoilmotifMetadata {
        schema_version: SCHEMA_VERSION_V1.into(),
        encoding: EncodingKind::PiecewiseQuadMassSpace,
        coordinate_space: "fine_earth_mass_g_cm2".into(),
        max_horizons: H,
        padding_rule: "zero_thickness_at_max".into(),
        lambda: 0.1,
        fidelity: FidelityKind::MassWeighted,
        properties,
        basis_tables: None,
    };
    let stores = if standard_fixture {
        vec![("store", true), ("store_noz", false)]
    } else {
        vec![("store", true)]
    };
    for (name, with_z) in stores {
        let dir = out.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let store = Arc::new(FilesystemStore::new(&dir).unwrap());
        let mut arrays: BTreeMap<String, &[f32]> = BTreeMap::new();
        for (k, v) in ["soc_c0", "soc_c1", "soc_c2"].iter().zip(&c) {
            arrays.insert((*k).into(), v.as_slice());
        }
        let data = SoilmotifGridData {
            metadata: &metadata,
            y: &y,
            x: &x,
            z_max: &z_max,
            m_max: &m_max,
            boundary_m: Some(&bnd_m),
            boundary_z: with_z.then_some(bnd_z.as_slice()),
            arrays,
        };
        write_soilmotif_store(store, &data, &config).expect("write store");
    }

    if !standard_fixture {
        return;
    }

    // Expected values from the stored (quantized) data via the core kernels.
    let reader =
        SoilmotifReader::open(Arc::new(FilesystemStore::new(out.join("store")).unwrap())).unwrap();
    let sup = reader
        .read_support_tile(0..ny as u64, 0..nx as u64)
        .unwrap();
    let prop = reader
        .read_property_tile("soc", 0..ny as u64, 0..nx as u64)
        .unwrap();
    let (bm, bz) = (sup.boundary_m.unwrap(), sup.boundary_z.unwrap());
    let mut csv = String::from("y,x,stock_esm,mass_esm,depth_esm,stock_all,mass_all,stock_depth\n");
    for iy in 0..ny {
        for ix in 0..nx {
            let p = iy * nx + ix;
            write!(csv, "{},{}", y[iy], x[ix]).unwrap();
            if !sup.m_max[p].is_finite() || prop.horizon_slice("soc_c0", 0).unwrap()[p].is_nan() {
                csv.push_str(",,,,,,\n");
                continue;
            }
            let segs: Vec<QuadCoeffs> = (0..H)
                .map(|h| {
                    let g = |a: &str| prop.horizon_slice(a, h).unwrap()[p];
                    QuadCoeffs {
                        c0: g("soc_c0"),
                        c1: g("soc_c1"),
                        c2: g("soc_c2"),
                    }
                })
                .collect();
            let mut m: Vec<f32> = vec![0.0];
            m.extend((0..H - 1).map(|h| bm[h * n + p]));
            m.push(sup.m_max[p]);
            let mut z: Vec<f32> = vec![0.0];
            z.extend((0..H - 1).map(|h| bz[h * n + p]));
            z.push(sup.z_max[p]);
            let dm: Vec<f64> = m
                .windows(2)
                .map(|w| f64::from(w[1]) - f64::from(w[0]))
                .collect();
            let bz_pairs: Vec<(f64, f64)> = z
                .windows(2)
                .map(|w| (f64::from(w[0]), f64::from(w[1])))
                .collect();
            let mmax = f64::from(sup.m_max[p]);
            // esm 5..30
            let s1 = stock_mass_space(&segs, &m, 5.0, 30.0).unwrap();
            let m1 = 30f64.min(mmax) - 5.0;
            let d1 = mass_to_depth(30f64.min(mmax), &bz_pairs, &dm, 0.0).unwrap();
            // esm 0..1e6 (clipped to the profile)
            let s2 = stock_mass_space(&segs, &m, 0.0, 1e6).unwrap();
            // depth 0..30 cm
            let ma = depth_to_mass(0.0, &bz_pairs, &dm).unwrap();
            let mb = depth_to_mass(30.0, &bz_pairs, &dm).unwrap();
            let s3 = stock_mass_space(&segs, &m, ma, mb).unwrap();
            writeln!(
                csv,
                ",{s1:.17e},{m1:.17e},{d1:.17e},{s2:.17e},{mmax:.17e},{s3:.17e}"
            )
            .unwrap();
        }
    }
    std::fs::write(out.join("expected.csv"), csv).unwrap();
}
