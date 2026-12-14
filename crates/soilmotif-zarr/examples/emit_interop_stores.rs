//! Emit two small synthetic `soilmotif.v1` Zarr v3 stores for cross-language interop checks:
//! - `<out_dir>/unsharded_f32.zarr` (unsharded `float32`, uncompressed `bytes` LE)
//! - `<out_dir>/sharded_f16_zstd.zarr` (default `sharding_indexed` + `float16`/`float32` + `zstd`)

use std::collections::BTreeMap;
use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;

use soilmotif_zarr::{
    write_soilmotif_store, EncodingKind, FidelityKind, PropertyEntry, PropertySpec,
    SoilmotifGridData, SoilmotifMetadata, WriterConfig, SCHEMA_VERSION_V1,
};
use zarrs::array::codec::BytesCodec;
use zarrs::array::{data_type, ArrayBuilder, DataType, FillValue, IntoArrayBytes};
use zarrs::filesystem::FilesystemStore;
use zarrs::group::GroupBuilder;
use zarrs::metadata::NodeMetadata;
use zarrs::metadata_ext::group::consolidated_metadata::{
    ConsolidatedMetadata, ConsolidatedMetadataKind,
};

const H: usize = 2;
const NY: usize = 2;
const NX: usize = 3;

fn build_metadata() -> SoilmotifMetadata {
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

fn write_unsharded_array<T>(
    storage: &Arc<FilesystemStore>,
    name: &str,
    shape: Vec<u64>,
    dt: DataType,
    fill_value: FillValue,
    dim_names: &[&str],
    values: &[T],
) -> Result<NodeMetadata, Box<dyn Error>>
where
    T: Clone,
    Vec<T>: IntoArrayBytes<'static>,
{
    let mut builder = ArrayBuilder::new(shape.clone(), shape.clone(), dt.clone(), fill_value);
    builder
        .array_to_bytes_codec(Arc::new(BytesCodec::little()))
        .bytes_to_bytes_codecs(vec![])
        .dimension_names(Some(dim_names.iter().copied()));
    let array = builder.build(storage.clone(), &format!("/{name}"))?;
    array.store_metadata()?;

    let chunk_idx = vec![0_u64; shape.len()];
    let bytes = values.to_vec().into_array_bytes(&dt)?;
    array.store_chunk(&chunk_idx, bytes)?;

    Ok(NodeMetadata::Array(array.metadata().clone()))
}

fn write_unsharded_f32_store(
    out_path: &Path,
    data: &SoilmotifGridData<'_>,
) -> Result<(), Box<dyn Error>> {
    data.metadata.validate()?;
    fs::create_dir_all(out_path)?;
    let storage = Arc::new(FilesystemStore::new(out_path)?);

    let ny = data.y.len() as u64;
    let nx = data.x.len() as u64;
    let nh = data.metadata.max_horizons as u64;
    let horizon_coords: Vec<i32> = (0..data.metadata.max_horizons).map(|h| h as i32).collect();

    let mut consolidated = ConsolidatedMetadata {
        metadata: Default::default(),
        kind: ConsolidatedMetadataKind::Inline,
    };

    consolidated.metadata.insert(
        "y".to_string(),
        write_unsharded_array(
            &storage,
            "y",
            vec![ny],
            data_type::float64(),
            FillValue::from(f64::NAN),
            &["y"],
            data.y,
        )?,
    );
    consolidated.metadata.insert(
        "x".to_string(),
        write_unsharded_array(
            &storage,
            "x",
            vec![nx],
            data_type::float64(),
            FillValue::from(f64::NAN),
            &["x"],
            data.x,
        )?,
    );
    consolidated.metadata.insert(
        "horizon".to_string(),
        write_unsharded_array(
            &storage,
            "horizon",
            vec![nh],
            data_type::int32(),
            FillValue::from(-1_i32),
            &["horizon"],
            &horizon_coords,
        )?,
    );

    for (name, values) in [("z_max", data.z_max), ("m_max", data.m_max)] {
        consolidated.metadata.insert(
            name.to_string(),
            write_unsharded_array(
                &storage,
                name,
                vec![ny, nx],
                data_type::float32(),
                FillValue::from(f32::NAN),
                &["y", "x"],
                values,
            )?,
        );
    }

    for (name, values) in &data.arrays {
        consolidated.metadata.insert(
            name.clone(),
            write_unsharded_array(
                &storage,
                name,
                vec![nh, ny, nx],
                data_type::float32(),
                FillValue::from(f32::NAN),
                &["horizon", "y", "x"],
                *values,
            )?,
        );
    }

    let attrs = data.metadata.to_group_attributes()?;
    let mut root_group = GroupBuilder::new().attributes(attrs).build(storage, "/")?;
    root_group.set_consolidated_metadata(Some(consolidated));
    root_group.store_metadata()?;

    Ok(())
}

fn run(out_dir: &Path) -> Result<(), Box<dyn Error>> {
    fs::create_dir_all(out_dir)?;

    let metadata = build_metadata();
    let y = [45.0_f64, 44.99];
    let x = [-120.0_f64, -119.99, -119.98];
    let z_max = [30.0_f32, 32.0, 34.0, 28.0, 35.0, 36.0];
    let m_max = [36.0_f32, 38.4, 40.8, 33.6, 42.0, 43.2];

    #[rustfmt::skip]
    let soc_c0 = [
        32.0_f32, 34.0, 35.0, 30.0, 29.0, 31.0,
        18.0, 19.0, 20.0, 16.0, 15.0, 17.0,
    ];
    #[rustfmt::skip]
    let soc_c1 = [
        -0.20_f32, -0.25, -0.22, -0.18, -0.15, -0.19,
        -0.10, -0.12, -0.11, -0.09, -0.08, -0.095,
    ];
    #[rustfmt::skip]
    let soc_c2 = [
        0.010_f32, 0.012, 0.011, 0.008, 0.009, 0.010,
        0.004, 0.005, 0.0045, 0.003, 0.003, 0.0035,
    ];

    let mut arrays = BTreeMap::new();
    arrays.insert("soc_c0".to_string(), soc_c0.as_slice());
    arrays.insert("soc_c1".to_string(), soc_c1.as_slice());
    arrays.insert("soc_c2".to_string(), soc_c2.as_slice());

    let data = SoilmotifGridData {
        metadata: &metadata,
        y: &y,
        x: &x,
        z_max: &z_max,
        m_max: &m_max,
        boundary_m: None,
        boundary_z: None,
        arrays,
    };

    let unsharded_dir = out_dir.join("unsharded_f32.zarr");
    write_unsharded_f32_store(&unsharded_dir, &data)?;

    let sharded_dir = out_dir.join("sharded_f16_zstd.zarr");
    fs::create_dir_all(&sharded_dir)?;
    let sharded_storage = Arc::new(FilesystemStore::new(&sharded_dir)?);
    let sharded_config = WriterConfig::default()
        .with_subchunk_shape([1, NY as u64, NX as u64])
        .with_outer_shard_shape([H as u64, NY as u64, NX as u64]);
    write_soilmotif_store(sharded_storage, &data, &sharded_config)?;

    println!("{}", unsharded_dir.display());
    println!("{}", sharded_dir.display());
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 || args[1].is_empty() || args[1] == "-h" || args[1] == "--help" {
        eprintln!("Usage: {} <out_dir>", args[0]);
        process::exit(2);
    }
    let out_dir = PathBuf::from(&args[1]);
    if let Err(err) = run(&out_dir) {
        eprintln!("emit_interop_stores failed: {err}");
        process::exit(1);
    }
}
