use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;

use zarrs::array::codec::{BytesCodec, ZstdCodec};
use zarrs::array::{
    data_type, Array, ArrayBuilder, ArraySubset, ChunkShape, FillValue, IntoArrayBytes,
};
use zarrs::group::GroupBuilder;
use zarrs::metadata::NodeMetadata;
use zarrs::metadata_ext::group::consolidated_metadata::{
    ConsolidatedMetadata, ConsolidatedMetadataKind,
};
use zarrs::node::NodePath;
use zarrs::storage::ReadableWritableStorageTraits;

use crate::error::ZarrError;
use crate::quantize::{
    encode_f32_bytes, stored_value, validate_codec, zarrs_data_type, zarrs_fill_value,
    zarrs_sharding_codec, DefaultPrecisionBudget, DEFAULT_ZSTD_LEVEL,
};
use crate::schema::{CodecSpec, EncodingKind, PropertyEntry, SoilmotifMetadata};
use crate::transition::{TransitionPixel, TransitionSpec};

/// Default inner subchunk shape `(horizon, y, x)` for `soilmotif.v1` 3D arrays.
pub const DEFAULT_SUBCHUNK_SHAPE: [u64; 3] = [1, 64, 64];

/// Default outer spatial shard extent `(y, x)`.
pub const DEFAULT_SHARD_SPATIAL_SHAPE: [u64; 2] = [512, 512];

/// Configuration for writing a sharded `soilmotif.v1` Zarr v3 store.
#[derive(Debug, Clone, PartialEq)]
pub struct WriterConfig {
    /// Inner subchunk shape `(horizon, y, x)`. Defaults to `(1, 64, 64)`.
    pub subchunk_shape: [u64; 3],
    /// Optional outer shard shape `(horizon, y, x)`.
    ///
    /// When `None`, defaults to `[H, 512, 512]` (rounded up per axis to a multiple
    /// of `subchunk_shape`). When `Some`, every axis must be a positive multiple
    /// of the corresponding `subchunk_shape` axis.
    pub outer_shard_shape: Option<[u64; 3]>,
    /// Zstd compression level. Defaults to `DEFAULT_ZSTD_LEVEL` (`3`).
    pub zstd_level: i32,
    /// Default quantization precision budget by array role (`c0`, `c1`, `c2`, `ilr`).
    pub budget: DefaultPrecisionBudget,
    /// Explicit per-array [`CodecSpec`] overrides keyed by array name.
    pub array_codecs: BTreeMap<String, CodecSpec>,
}

impl Default for WriterConfig {
    fn default() -> Self {
        Self {
            subchunk_shape: DEFAULT_SUBCHUNK_SHAPE,
            outer_shard_shape: None,
            zstd_level: DEFAULT_ZSTD_LEVEL,
            budget: DefaultPrecisionBudget::DEFAULT,
            array_codecs: BTreeMap::new(),
        }
    }
}

impl WriterConfig {
    /// Set the inner subchunk shape `(horizon, y, x)`.
    #[must_use]
    pub fn with_subchunk_shape(mut self, subchunk_shape: [u64; 3]) -> Self {
        self.subchunk_shape = subchunk_shape;
        self
    }

    /// Set the outer shard shape `(horizon, y, x)`.
    #[must_use]
    pub fn with_outer_shard_shape(mut self, outer_shard_shape: [u64; 3]) -> Self {
        self.outer_shard_shape = Some(outer_shard_shape);
        self
    }

    /// Set the Zstd compression level.
    #[must_use]
    pub fn with_zstd_level(mut self, zstd_level: i32) -> Self {
        self.zstd_level = zstd_level;
        self
    }

    /// Set the default quantization precision budget.
    #[must_use]
    pub fn with_budget(mut self, budget: DefaultPrecisionBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Override the [`CodecSpec`] for a specific array name.
    #[must_use]
    pub fn with_array_codec(mut self, array_name: impl Into<String>, codec: CodecSpec) -> Self {
        self.array_codecs.insert(array_name.into(), codec);
        self
    }

    /// Resolve and validate `(subchunk_shape, outer_shard_shape)` for `max_horizons`.
    pub fn resolve_shapes(&self, max_horizons: usize) -> Result<([u64; 3], [u64; 3]), ZarrError> {
        if max_horizons == 0 {
            return Err(ZarrError::InvalidMetadata(
                "max_horizons must be >= 1".to_string(),
            ));
        }
        for (axis, &dim) in self.subchunk_shape.iter().enumerate() {
            if dim == 0 {
                return Err(ZarrError::InvalidMetadata(format!(
                    "subchunk_shape[{axis}] must be >= 1, got 0"
                )));
            }
        }
        let shard_shape = match self.outer_shard_shape {
            Some(shard) => {
                for axis in 0..3 {
                    if shard[axis] == 0 {
                        return Err(ZarrError::InvalidMetadata(format!(
                            "outer_shard_shape[{axis}] must be >= 1, got 0"
                        )));
                    }
                    if shard[axis] % self.subchunk_shape[axis] != 0 {
                        return Err(ZarrError::InvalidMetadata(format!(
                            "outer_shard_shape[{axis}] ({}) must be a multiple of subchunk_shape[{axis}] ({})",
                            shard[axis], self.subchunk_shape[axis]
                        )));
                    }
                }
                shard
            }
            None => [
                round_up_multiple(max_horizons as u64, self.subchunk_shape[0]),
                round_up_multiple(DEFAULT_SHARD_SPATIAL_SHAPE[0], self.subchunk_shape[1]),
                round_up_multiple(DEFAULT_SHARD_SPATIAL_SHAPE[1], self.subchunk_shape[2]),
            ],
        };
        Ok((self.subchunk_shape, shard_shape))
    }

    /// Resolve the [`CodecSpec`] for a parameter array.
    #[must_use]
    pub fn codec_for_array(&self, array_name: &str, is_ilr: bool) -> CodecSpec {
        if let Some(&codec) = self.array_codecs.get(array_name) {
            return codec;
        }
        if array_name.ends_with("_c2") {
            self.budget.c2
        } else if is_ilr {
            self.budget.ilr
        } else if array_name.ends_with("_c0") {
            self.budget.c0
        } else if array_name.ends_with("_c1") {
            self.budget.c1
        } else {
            self.budget.ilr
        }
    }
}

/// Gridded `soilmotif.v1` arrays to write into a Zarr v3 store.
///
/// All 2D buffers are row-major `(y, x)` of length `y.len() * x.len()`.
/// All 3D parameter buffers are row-major `(horizon, y, x)` of length
/// `metadata.max_horizons * y.len() * x.len()`.
/// Optional `boundary_m` and `boundary_z` buffers are row-major
/// `(max_horizons - 1, y, x)`.
#[derive(Debug, Clone)]
pub struct SoilmotifGridData<'a> {
    pub metadata: &'a SoilmotifMetadata,
    pub y: &'a [f64],
    pub x: &'a [f64],
    pub z_max: &'a [f32],
    pub m_max: &'a [f32],
    pub boundary_m: Option<&'a [f32]>,
    pub boundary_z: Option<&'a [f32]>,
    pub arrays: BTreeMap<String, &'a [f32]>,
}

/// Write a sharded `soilmotif.v1` Zarr v3 Group at `/` with mandatory root `consolidated_metadata`.
pub fn write_soilmotif_store<TStorage: ?Sized + ReadableWritableStorageTraits + 'static>(
    storage: Arc<TStorage>,
    data: &SoilmotifGridData<'_>,
    config: &WriterConfig,
) -> Result<(), ZarrError> {
    data.metadata.validate()?;

    let ny = data.y.len();
    let nx = data.x.len();
    let nh = data.metadata.max_horizons;
    if ny == 0 || nx == 0 {
        return Err(ZarrError::InvalidMetadata(format!(
            "grid dimensions (ny={ny}, nx={nx}) must both be >= 1"
        )));
    }
    let n_pixels = ny
        .checked_mul(nx)
        .ok_or_else(|| ZarrError::InvalidMetadata("grid pixel count overflow".to_string()))?;
    let n_vox = nh
        .checked_mul(n_pixels)
        .ok_or_else(|| ZarrError::InvalidMetadata("grid voxel count overflow".to_string()))?;

    if data.z_max.len() != n_pixels || data.m_max.len() != n_pixels {
        return Err(ZarrError::InvalidMetadata(format!(
            "z_max ({}) and m_max ({}) must have length ny * nx ({n_pixels})",
            data.z_max.len(),
            data.m_max.len()
        )));
    }

    let expected_bnd_len = (nh - 1) * n_pixels;
    if let Some(bnd_m) = data.boundary_m {
        if bnd_m.len() != expected_bnd_len {
            return Err(ZarrError::InvalidMetadata(format!(
                "boundary_m length ({}) must equal (max_horizons - 1) * ny * nx ({expected_bnd_len})",
                bnd_m.len()
            )));
        }
    }
    if let Some(bnd_z) = data.boundary_z {
        if bnd_z.len() != expected_bnd_len {
            return Err(ZarrError::InvalidMetadata(format!(
                "boundary_z length ({}) must equal (max_horizons - 1) * ny * nx ({expected_bnd_len})",
                bnd_z.len()
            )));
        }
    }

    if data.metadata.encoding == EncodingKind::PlateauTransition
        && nh > 1
        && data.boundary_z.is_none()
    {
        return Err(ZarrError::InvalidMetadata(
            "encoding plateau_transition needs boundary_z".to_string(),
        ));
    }

    let declared_arrays = collect_declared_arrays(data.metadata)?;
    for (name, _) in &declared_arrays {
        let Some(buf) = data.arrays.get(name) else {
            return Err(ZarrError::InvalidMetadata(format!(
                "missing parameter array '{name}' declared in soilmotif metadata"
            )));
        };
        if buf.len() != n_vox {
            return Err(ZarrError::InvalidMetadata(format!(
                "parameter array '{name}' length ({}) must equal max_horizons * ny * nx ({n_vox})",
                buf.len()
            )));
        }
    }
    for name in data.arrays.keys() {
        if !declared_arrays.contains_key(name) {
            return Err(ZarrError::InvalidMetadata(format!(
                "undeclared parameter array '{name}' not listed in soilmotif.properties"
            )));
        }
    }

    let mut codecs = BTreeMap::new();
    for (name, entry) in &declared_arrays {
        let codec = match entry {
            PropertyEntry::Scalar(_) => config.codec_for_array(name, false),
            PropertyEntry::TextureIlr(_) => config.codec_for_array(name, true),
            PropertyEntry::Transition(_) => match config.array_codecs.get(name) {
                Some(&codec) => codec,
                None => CodecSpec::Float32,
            },
        };
        validate_codec(codec)?;
        codecs.insert(name.clone(), codec);
    }
    for (name, entry) in &data.metadata.properties {
        if let PropertyEntry::Transition(spec) = entry {
            check_transition(name, spec, data, &codecs)?;
        }
    }

    // Nothing is written before this point, so refused values leave a store as it was.
    let (subchunk_3d, shard_3d) = config.resolve_shapes(nh)?;
    let subchunk_2d = to_chunk_shape(&[subchunk_3d[1], subchunk_3d[2]])?;
    let shard_2d = vec![shard_3d[1], shard_3d[2]];
    let subchunk_3d_shape = to_chunk_shape(&subchunk_3d)?;
    let shard_3d_vec = shard_3d.to_vec();

    let mut consolidated = ConsolidatedMetadata {
        metadata: Default::default(),
        kind: ConsolidatedMetadataKind::Inline,
    };

    // 1D coordinate arrays: y, x, horizon
    let y_arr = write_1d_f64_array(storage.clone(), "y", data.y, "y", config.zstd_level)?;
    consolidated.metadata.insert(
        "y".to_string(),
        NodeMetadata::Array(y_arr.metadata().clone()),
    );

    let x_arr = write_1d_f64_array(storage.clone(), "x", data.x, "x", config.zstd_level)?;
    consolidated.metadata.insert(
        "x".to_string(),
        NodeMetadata::Array(x_arr.metadata().clone()),
    );

    let horizon_coords: Vec<i32> = (0..nh).map(|h| h as i32).collect();
    let h_arr = write_1d_i32_array(
        storage.clone(),
        "horizon",
        &horizon_coords,
        "horizon",
        config.zstd_level,
    )?;
    consolidated.metadata.insert(
        "horizon".to_string(),
        NodeMetadata::Array(h_arr.metadata().clone()),
    );

    // 2D support arrays: z_max, m_max
    for (name, values) in [("z_max", data.z_max), ("m_max", data.m_max)] {
        let arr = write_sharded_f32_array(
            storage.clone(),
            name,
            &[ny as u64, nx as u64],
            &shard_2d,
            &subchunk_2d,
            &["y", "x"],
            values,
            CodecSpec::Float32,
            config.zstd_level,
        )?;
        consolidated.metadata.insert(
            name.to_string(),
            NodeMetadata::Array(arr.metadata().clone()),
        );
    }

    // Optional 3D interior boundary arrays: boundary_m, boundary_z of shape (H - 1, y, x)
    if nh > 1 {
        let bnd_shard_h = round_up_multiple((nh - 1) as u64, subchunk_3d[0]);
        let bnd_shard = vec![bnd_shard_h, shard_3d[1], shard_3d[2]];
        for (name, opt_values) in [
            ("boundary_m", data.boundary_m),
            ("boundary_z", data.boundary_z),
        ] {
            if let Some(values) = opt_values {
                let arr = write_sharded_f32_array(
                    storage.clone(),
                    name,
                    &[(nh - 1) as u64, ny as u64, nx as u64],
                    &bnd_shard,
                    &subchunk_3d_shape,
                    &["boundary", "y", "x"],
                    values,
                    CodecSpec::Float32,
                    config.zstd_level,
                )?;
                consolidated.metadata.insert(
                    name.to_string(),
                    NodeMetadata::Array(arr.metadata().clone()),
                );
            }
        }
    }

    // 3D parameter arrays: (horizon, y, x)
    for name in declared_arrays.into_keys() {
        let values = data.arrays[&name];
        let codec = codecs[&name];
        let arr = write_sharded_f32_array(
            storage.clone(),
            &name,
            &[nh as u64, ny as u64, nx as u64],
            &shard_3d_vec,
            &subchunk_3d_shape,
            &["horizon", "y", "x"],
            values,
            codec,
            config.zstd_level,
        )?;
        consolidated
            .metadata
            .insert(name, NodeMetadata::Array(arr.metadata().clone()));
    }

    // Root Group with soilmotif attributes and mandatory consolidated_metadata
    let attrs = data.metadata.to_group_attributes()?;
    let mut root_group = GroupBuilder::new().attributes(attrs).build(storage, "/")?;
    root_group.set_consolidated_metadata(Some(consolidated));
    root_group.store_metadata()?;

    Ok(())
}

fn round_up_multiple(value: u64, factor: u64) -> u64 {
    value.div_ceil(factor) * factor
}

fn to_chunk_shape(dims: &[u64]) -> Result<ChunkShape, ZarrError> {
    dims.iter()
        .enumerate()
        .map(|(axis, &d)| {
            NonZeroU64::new(d).ok_or_else(|| {
                ZarrError::InvalidMetadata(format!("chunk dimension [{axis}] must be >= 1, got 0"))
            })
        })
        .collect::<Result<Vec<_>, _>>()
}

/// Check the profiles as a reader will get them back from `codecs`.
///
/// A codec can store a missing horizon as a number, cut a value off at the end of
/// its range, or move one to where [`TransitionSpec::pixel`] refuses the profile.
fn check_transition(
    property: &str,
    spec: &TransitionSpec,
    data: &SoilmotifGridData<'_>,
    codecs: &BTreeMap<String, CodecSpec>,
) -> Result<(), ZarrError> {
    let (nh, n_pixels) = (data.metadata.max_horizons, data.z_max.len());
    let arrays: Vec<_> = spec
        .arrays
        .iter()
        .map(|name| (name, data.arrays[name], codecs[name]))
        .collect();
    let mut buffer = TransitionPixel::default();
    for pixel in 0..n_pixels {
        let stored = |i: usize, h: usize| {
            let (name, values, codec) = arrays[i];
            let v = values[h * n_pixels + pixel];
            let back = stored_value(v, codec);
            if let CodecSpec::FixedScaleOffsetI16 { scale, .. } = codec {
                // Rounding moves a value by half a step. NaN fails this test too.
                if !(f64::from((back - v).abs()) <= 1.0 / scale.abs()) {
                    return Err(format!("the codec of '{name}' would store {v} as {back}"));
                }
            }
            Ok(back)
        };
        let edge = |inner: Option<&[f32]>, last: &[f32], h: usize| {
            if h + 1 < nh {
                inner.map_or(f32::NAN, |v| v[h * n_pixels + pixel])
            } else {
                last[pixel]
            }
        };
        let refuse = |why: String| {
            ZarrError::InvalidMetadata(format!(
                "property '{property}' as its codecs store it, pixel {pixel}: {why}"
            ))
        };
        let profile = spec.profile(
            nh,
            stored,
            |h| Ok(edge(data.boundary_z, data.z_max, h)),
            |h| edge(data.boundary_m, data.m_max, h),
            &mut buffer,
        );
        if let Some((_, density)) = profile.map_err(refuse)? {
            if density.iter().any(|&d| d < 0.0 || d.is_infinite()) {
                return Err(refuse("mass decreases with depth or is infinite".into()));
            }
        }
    }
    Ok(())
}

/// Coordinate and support arrays, which a parameter array would overwrite, and the
/// metadata file of the group.
const RESERVED_ARRAYS: [&str; 8] = [
    "y",
    "x",
    "horizon",
    "z_max",
    "m_max",
    "boundary_m",
    "boundary_z",
    "zarr.json",
];

fn collect_declared_arrays(
    metadata: &SoilmotifMetadata,
) -> Result<BTreeMap<String, &PropertyEntry>, ZarrError> {
    let mut out = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for (prop_name, entry) in &metadata.properties {
        let arrays = entry.arrays();
        if arrays.is_empty() {
            return Err(ZarrError::InvalidMetadata(format!(
                "property '{prop_name}' declares zero arrays"
            )));
        }
        for name in arrays {
            if name.is_empty()
                || RESERVED_ARRAYS.contains(&name.as_str())
                || NodePath::new(&format!("/{name}")).is_err()
            {
                return Err(ZarrError::InvalidMetadata(format!(
                    "property '{prop_name}': '{name}' cannot be the name of a parameter array"
                )));
            }
            if !seen.insert(name.clone()) {
                return Err(ZarrError::InvalidMetadata(format!(
                    "duplicate parameter array '{name}' across properties"
                )));
            }
            out.insert(name.clone(), entry);
        }
    }
    Ok(out)
}

fn write_1d_f64_array<TStorage: ?Sized + ReadableWritableStorageTraits + 'static>(
    storage: Arc<TStorage>,
    name: &str,
    values: &[f64],
    dim_name: &str,
    zstd_level: i32,
) -> Result<Array<TStorage>, ZarrError> {
    let len = values.len() as u64;
    let dt = data_type::float64();
    let mut builder =
        ArrayBuilder::new(vec![len], vec![len], dt.clone(), FillValue::from(f64::NAN));
    builder
        .array_to_bytes_codec(Arc::new(BytesCodec::little()))
        .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(zstd_level, false))])
        .dimension_names(Some([dim_name]));
    let array = builder.build(storage, &format!("/{name}"))?;
    array.store_metadata()?;
    let bytes = values.to_vec().into_array_bytes(&dt).map_err(|err| {
        ZarrError::InvalidMetadata(format!("failed to encode 1D f64 array '{name}': {err}"))
    })?;
    array.store_chunk(&[0], bytes)?;
    Ok(array)
}

fn write_1d_i32_array<TStorage: ?Sized + ReadableWritableStorageTraits + 'static>(
    storage: Arc<TStorage>,
    name: &str,
    values: &[i32],
    dim_name: &str,
    zstd_level: i32,
) -> Result<Array<TStorage>, ZarrError> {
    let len = values.len() as u64;
    let dt = data_type::int32();
    let mut builder = ArrayBuilder::new(vec![len], vec![len], dt.clone(), FillValue::from(-1_i32));
    builder
        .array_to_bytes_codec(Arc::new(BytesCodec::little()))
        .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(zstd_level, false))])
        .dimension_names(Some([dim_name]));
    let array = builder.build(storage, &format!("/{name}"))?;
    array.store_metadata()?;
    let bytes = values.to_vec().into_array_bytes(&dt).map_err(|err| {
        ZarrError::InvalidMetadata(format!("failed to encode 1D i32 array '{name}': {err}"))
    })?;
    array.store_chunk(&[0], bytes)?;
    Ok(array)
}

#[allow(clippy::too_many_arguments)]
fn write_sharded_f32_array<TStorage: ?Sized + ReadableWritableStorageTraits + 'static>(
    storage: Arc<TStorage>,
    name: &str,
    shape: &[u64],
    shard_shape: &[u64],
    subchunk_shape: &ChunkShape,
    dim_names: &[&str],
    values: &[f32],
    codec: CodecSpec,
    zstd_level: i32,
) -> Result<Array<TStorage>, ZarrError> {
    let sharding = zarrs_sharding_codec(codec, subchunk_shape.clone(), zstd_level)?;
    let mut builder = ArrayBuilder::new(
        shape.to_vec(),
        shard_shape.to_vec(),
        zarrs_data_type(codec),
        zarrs_fill_value(codec),
    );
    builder
        .array_to_bytes_codec(Arc::new(sharding))
        .dimension_names(Some(dim_names.iter().copied()));
    let array = builder.build(storage, &format!("/{name}"))?;
    array.store_metadata()?;

    let subset = ArraySubset::new_with_shape(shape.to_vec());
    let encoded = encode_f32_bytes(values, codec)?;
    array.store_array_subset(&subset, encoded)?;
    Ok(array)
}
