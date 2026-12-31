//! `plateau_transition` stores for `read_soilmotif_transition` tests.
//!
//! Usage: `transition_fixture <out_dir>`. Writes `original/` and `log_ratio/`
//! (2x2 tiles, one shard file each), `no_mass/` (no `boundary_m`), and
//! `profiles.csv` with the horizons of each pixel, so that SQL can fit them again.
//! Coordinates are k/100 so SQL decimal literals equal the stored f64 exactly.
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use soilmotif_core::transition::{fit, Domain, Widths};
use soilmotif_zarr::{
    write_soilmotif_store, DomainSpec, EncodingKind, FidelityKind, PropertyEntry, ScaleKind,
    SoilmotifGridData, SoilmotifMetadata, TransitionSpec, WidthSource, WriterConfig,
    SCHEMA_VERSION_V1,
};
use zarrs::filesystem::FilesystemStore;

const H: usize = 3;
const PARTS: [&str; 3] = ["sand", "silt", "clay"];
const NY: usize = 40;
const NX: usize = 50;
const N: usize = NY * NX;
const TILE: u64 = 32;
/// Pixel without data, and pixel whose middle horizon has none.
const EMPTY: usize = 3 * NX + 4;
const GAP: usize = 5 * NX + 6;

struct Horizon {
    top: f64,
    bottom: f64,
    /// Fine-earth mass per cm.
    density: f64,
    means: [f64; 3],
}

fn horizons(p: usize) -> Vec<Horizon> {
    let (fy, fx) = ((p / NX) as f64, (p % NX) as f64);
    let bottoms = [10.0 + fy, 60.0 + fx, 150.0];
    let clay = [8.0 + 0.5 * fx, 30.0 + 0.5 * fy, 15.0];
    let sand = [60.0 - 0.5 * fx, 40.0 - 0.5 * fy, 70.0];
    (0..H)
        .map(|h| Horizon {
            top: if h == 0 { 0.0 } else { bottoms[h - 1] },
            bottom: bottoms[h],
            density: 1.0 + 0.25 * h as f64,
            means: [sand[h], 100.0 - sand[h] - clay[h], clay[h]],
        })
        .collect()
}

fn write(dir: &std::path::Path, scale: ScaleKind, with_mass: bool) {
    let mut arrays = vec![vec![f32::NAN; H * N]; PARTS.len() + 2];
    let mut boundary = [vec![0.0f32; (H - 1) * N], vec![0.0f32; (H - 1) * N]];
    let (mut z_max, mut m_max) = (vec![0.0f32; N], vec![0.0f32; N]);
    for p in 0..N {
        let all = horizons(p);
        let mut mass = 0.0;
        for (h, horizon) in all.iter().enumerate() {
            mass += horizon.density * (horizon.bottom - horizon.top);
            let (z, m) = if h + 1 < H {
                let [z, m] = &mut boundary;
                (&mut z[h * N + p], &mut m[h * N + p])
            } else {
                (&mut z_max[p], &mut m_max[p])
            };
            (*z, *m) = (horizon.bottom as f32, mass as f32);
        }
        let used: Vec<usize> = (0..H).filter(|&h| usable(p, h)).collect();
        if used.is_empty() {
            continue;
        }
        let column = |f: &dyn Fn(&Horizon) -> f64| used.iter().map(|&h| f(&all[h])).collect();
        let (top, bottom): (Vec<f64>, Vec<f64>) = (column(&|h| h.top), column(&|h| h.bottom));
        let means: Vec<f64> = used.iter().flat_map(|&h| all[h].means).collect();
        let mut plateau = vec![0.0; means.len()];
        let mut ramps = [vec![0.0; used.len()], vec![0.0; used.len()]];
        let [upper, lower] = &mut ramps;
        let widths = Widths {
            relative: 0.5,
            below_cm: None,
        };
        let domain = Domain::Composition { total: 100.0 };
        fit(
            &top,
            &bottom,
            &means,
            PARTS.len(),
            domain,
            scale.into(),
            widths,
            &mut plateau,
            upper,
            lower,
        )
        .expect("fit");
        for (i, &h) in used.iter().enumerate() {
            for j in 0..PARTS.len() {
                arrays[j][h * N + p] = plateau[i * PARTS.len() + j] as f32;
            }
            for (j, ramp) in ramps.iter().enumerate() {
                arrays[PARTS.len() + j][h * N + p] = ramp[i] as f32;
            }
        }
    }
    let names: Vec<String> = PARTS
        .into_iter()
        .chain(["texture_upper", "texture_lower"])
        .map(String::from)
        .collect();
    let metadata = SoilmotifMetadata {
        schema_version: SCHEMA_VERSION_V1.into(),
        encoding: EncodingKind::PlateauTransition,
        coordinate_space: "depth_cm".into(),
        max_horizons: H,
        padding_rule: "zero_thickness_at_max".into(),
        lambda: 0.0,
        fidelity: FidelityKind::Unweighted,
        properties: BTreeMap::from([(
            "texture".to_string(),
            PropertyEntry::Transition(TransitionSpec {
                units: "percent".into(),
                parts: PARTS.map(String::from).to_vec(),
                domain: DomainSpec::Composition { total: 100.0 },
                scale,
                width_source: WidthSource::Assumed,
                replacement: None,
                arrays: names.clone(),
            }),
        )]),
        basis_tables: None,
    };
    std::fs::create_dir_all(dir).unwrap();
    let data = SoilmotifGridData {
        metadata: &metadata,
        y: &(0..NY)
            .map(|i| (4500 - i as i64) as f64 / 100.0)
            .collect::<Vec<_>>(),
        x: &(0..NX)
            .map(|i| (-12000 + i as i64) as f64 / 100.0)
            .collect::<Vec<_>>(),
        z_max: &z_max,
        m_max: &m_max,
        boundary_m: with_mass.then_some(boundary[1].as_slice()),
        boundary_z: Some(&boundary[0]),
        arrays: names
            .into_iter()
            .zip(arrays.iter().map(Vec::as_slice))
            .collect(),
    };
    let config = WriterConfig::default()
        .with_subchunk_shape([H as u64, TILE, TILE])
        .with_outer_shard_shape([H as u64, TILE, TILE]);
    write_soilmotif_store(Arc::new(FilesystemStore::new(dir).unwrap()), &data, &config)
        .expect("write store");
}

fn usable(pixel: usize, horizon: usize) -> bool {
    pixel != EMPTY && (pixel != GAP || horizon != 1)
}

fn main() {
    let out = std::env::args()
        .nth(1)
        .expect("usage: transition_fixture <out_dir>");
    let out = std::path::Path::new(&out);
    write(&out.join("original"), ScaleKind::Original, true);
    write(&out.join("log_ratio"), ScaleKind::LogRatio, true);
    write(&out.join("no_mass"), ScaleKind::Original, false);
    let mut csv = String::from("y,x,horizon,top,bottom,density,sand,silt,clay\n");
    for p in 0..N {
        let (y, x) = (4500 - (p / NX) as i64, -12000 + (p % NX) as i64);
        for (h, horizon) in horizons(p).iter().enumerate() {
            let (y, x) = (y as f64 / 100.0, x as f64 / 100.0);
            let Horizon {
                top,
                bottom,
                density,
                means: [sand, silt, clay],
            } = horizon;
            write!(csv, "{y},{x},{h},{top},{bottom},{density}").unwrap();
            if usable(p, h) {
                writeln!(csv, ",{sand},{silt},{clay}").unwrap();
            } else {
                csv.push_str(",,,\n");
            }
        }
    }
    std::fs::write(out.join("profiles.csv"), csv).unwrap();
}
