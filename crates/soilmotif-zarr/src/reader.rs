use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use soilmotif_core::fpca::BasisTableRef;
use zarrs::array::{
    data_type, Array, ArrayBytes, ArrayCreateError, ArrayShardedReadableExt,
    ArrayShardedReadableExtCache, ArraySubset, CodecOptions,
};
use zarrs::config::{global_config, UseConsolidatedMetadata};
use zarrs::group::Group;
use zarrs::metadata::NodeMetadata;
use zarrs::metadata_ext::group::consolidated_metadata::ConsolidatedMetadata;
use zarrs::storage::ReadableStorageTraits;

use crate::error::ZarrError;
use crate::quantize::decode_f32_bytes;
use crate::schema::{BasisTableSpec, CodecSpec, PropertyEntry, SoilmotifMetadata};

struct CachedArray<TStorage: ?Sized + ReadableStorageTraits + 'static> {
    array: Array<TStorage>,
    cache: ArrayShardedReadableExtCache,
    codec: CodecSpec,
}

impl<TStorage: ?Sized + ReadableStorageTraits + 'static> CachedArray<TStorage> {
    fn new(array: Array<TStorage>) -> Result<Self, ZarrError> {
        let codec = codec_for_array_dtype(&array)?;
        let cache = ArrayShardedReadableExtCache::new(&array);
        Ok(Self {
            array,
            cache,
            codec,
        })
    }

    fn read_subset(&self, ranges: &[Range<u64>]) -> Result<Vec<f32>, ZarrError> {
        validate_ranges(self.array.shape(), ranges, self.array.path().as_str())?;
        let subset = ArraySubset::new_with_ranges(ranges);
        let bytes = self
            .array
            .retrieve_array_subset_sharded_opt::<ArrayBytes<'static>>(
                &self.cache,
                &subset,
                &CodecOptions::default(),
            )?;
        decode_f32_bytes(bytes, self.codec)
    }

    fn read_subchunk(&self, subchunk_indices: &[u64]) -> Result<Vec<f32>, ZarrError> {
        let bytes = self.array.retrieve_subchunk_opt::<ArrayBytes<'static>>(
            &self.cache,
            subchunk_indices,
            &CodecOptions::default(),
        )?;
        decode_f32_bytes(bytes, self.codec)
    }
}

/// 2D support and optional 3D interior boundary buffers for a spatial tile `(y, x)`.
#[derive(Debug, Clone, PartialEq)]
pub struct SupportTile {
    pub ny: usize,
    pub nx: usize,
    pub z_max: Vec<f32>,
    pub m_max: Vec<f32>,
    /// Contiguous SoA `(boundary, y, x)` buffer of shape `(H - 1, ny, nx)` when present.
    pub boundary_m: Option<Vec<f32>>,
    /// Contiguous SoA `(boundary, y, x)` buffer of shape `(H - 1, ny, nx)` when present.
    pub boundary_z: Option<Vec<f32>>,
}

/// Contiguous SoA `(horizon, y, x)` buffers for all parameter arrays of a property.
#[derive(Debug, Clone, PartialEq)]
pub struct PropertyTile {
    pub n_horizons: usize,
    pub ny: usize,
    pub nx: usize,
    pub arrays: BTreeMap<String, Vec<f32>>,
}

impl PropertyTile {
    /// Borrow the contiguous 2D spatial plane `(ny * nx)` for `array_name` at horizon `h`.
    #[must_use]
    pub fn horizon_slice(&self, array_name: &str, h: usize) -> Option<&[f32]> {
        if h >= self.n_horizons {
            return None;
        }
        let plane_len = self.ny * self.nx;
        let start = h * plane_len;
        let end = start + plane_len;
        self.arrays
            .get(array_name)
            .and_then(|buf| buf.get(start..end))
    }
}

/// Cached Zarr v3 reader for `soilmotif.v1` stores.
///
/// Requires only [`ReadableStorageTraits`] (no directory listing), resolving array
/// metadata from root `consolidated_metadata` when permitted by
/// [`UseConsolidatedMetadata`] and caching shard indexes per open array via
/// [`ArrayShardedReadableExtCache`].
pub struct SoilmotifReader<TStorage: ?Sized + ReadableStorageTraits + 'static> {
    metadata: SoilmotifMetadata,
    used_consolidated_metadata: bool,
    y: Vec<f64>,
    x: Vec<f64>,
    horizon: Vec<i32>,
    z_max: CachedArray<TStorage>,
    m_max: CachedArray<TStorage>,
    boundary_m: Option<CachedArray<TStorage>>,
    boundary_z: Option<CachedArray<TStorage>>,
    param_arrays: BTreeMap<String, CachedArray<TStorage>>,
}

impl<TStorage: ?Sized + ReadableStorageTraits + 'static> SoilmotifReader<TStorage> {
    /// Open a `soilmotif.v1` Zarr v3 store at `/` using the global `zarrs`
    /// [`UseConsolidatedMetadata`] policy (defaults to [`UseConsolidatedMetadata::Auto`]).
    pub fn open(storage: Arc<TStorage>) -> Result<Self, ZarrError> {
        let policy = global_config().use_consolidated_metadata();
        Self::open_with_policy(storage, policy)
    }

    /// Open a `soilmotif.v1` Zarr v3 store at `/` with an explicit [`UseConsolidatedMetadata`] policy.
    pub fn open_with_policy(
        storage: Arc<TStorage>,
        policy: UseConsolidatedMetadata,
    ) -> Result<Self, ZarrError> {
        let root_group = Group::open(storage.clone(), "/")?;
        let metadata = SoilmotifMetadata::from_group_attributes(root_group.attributes())?;

        let consolidated = match policy {
            UseConsolidatedMetadata::Never => None,
            UseConsolidatedMetadata::Auto => root_group.consolidated_metadata(),
            UseConsolidatedMetadata::Must => {
                Some(root_group.consolidated_metadata().ok_or_else(|| {
                    ZarrError::InvalidMetadata(
                        "consolidated_metadata required by policy but missing on root group"
                            .to_string(),
                    )
                })?)
            }
        };
        let used_consolidated_metadata = consolidated.is_some();

        let y_arr = open_array(&storage, consolidated.as_ref(), "y")?;
        let x_arr = open_array(&storage, consolidated.as_ref(), "x")?;
        let h_arr = open_array(&storage, consolidated.as_ref(), "horizon")?;

        let y = read_1d_vec::<_, f64>(&y_arr, "y")?;
        let x = read_1d_vec::<_, f64>(&x_arr, "x")?;
        let horizon = read_1d_vec::<_, i32>(&h_arr, "horizon")?;

        let ny = y.len() as u64;
        let nx = x.len() as u64;
        let nh = metadata.max_horizons as u64;
        if ny == 0 || nx == 0 {
            return Err(ZarrError::InvalidMetadata(format!(
                "coordinate arrays must be non-empty (ny={ny}, nx={nx})"
            )));
        }
        if horizon.len() as u64 != nh {
            return Err(ZarrError::InvalidMetadata(format!(
                "horizon coordinate length ({}) does not match max_horizons ({nh})",
                horizon.len()
            )));
        }

        let z_max_arr = open_array(&storage, consolidated.as_ref(), "z_max")?;
        validate_shape(&z_max_arr, &[ny, nx], "z_max")?;
        let z_max = CachedArray::new(z_max_arr)?;

        let m_max_arr = open_array(&storage, consolidated.as_ref(), "m_max")?;
        validate_shape(&m_max_arr, &[ny, nx], "m_max")?;
        let m_max = CachedArray::new(m_max_arr)?;

        let boundary_m = if metadata.max_horizons > 1 {
            open_optional_array(&storage, consolidated.as_ref(), "boundary_m")?
                .map(|arr| {
                    validate_shape(&arr, &[nh - 1, ny, nx], "boundary_m")?;
                    CachedArray::new(arr)
                })
                .transpose()?
        } else {
            None
        };

        let boundary_z = if metadata.max_horizons > 1 {
            open_optional_array(&storage, consolidated.as_ref(), "boundary_z")?
                .map(|arr| {
                    validate_shape(&arr, &[nh - 1, ny, nx], "boundary_z")?;
                    CachedArray::new(arr)
                })
                .transpose()?
        } else {
            None
        };

        let mut param_arrays = BTreeMap::new();
        for entry in metadata.properties.values() {
            let arrays = match entry {
                PropertyEntry::Scalar(spec) => &spec.arrays,
                PropertyEntry::TextureIlr(spec) => &spec.arrays,
            };
            for name in arrays {
                if param_arrays.contains_key(name) {
                    continue;
                }
                let arr = open_array(&storage, consolidated.as_ref(), name)?;
                validate_shape(&arr, &[nh, ny, nx], name)?;
                param_arrays.insert(name.clone(), CachedArray::new(arr)?);
            }
        }

        Ok(Self {
            metadata,
            used_consolidated_metadata,
            y,
            x,
            horizon,
            z_max,
            m_max,
            boundary_m,
            boundary_z,
            param_arrays,
        })
    }

    /// Validated `soilmotif.v1` group metadata.
    #[must_use]
    pub fn metadata(&self) -> &SoilmotifMetadata {
        &self.metadata
    }

    /// Optional `fpca` basis tables from group metadata.
    #[must_use]
    pub fn basis_tables(&self) -> Option<&BTreeMap<String, BasisTableSpec>> {
        self.metadata.basis_tables.as_ref()
    }

    /// Borrow a validated `soilmotif_core::fpca::BasisTableRef` for `property`, if present.
    pub fn basis_table(&self, property: &str) -> Result<Option<BasisTableRef<'_>>, ZarrError> {
        let Some(tables) = &self.metadata.basis_tables else {
            return Ok(None);
        };
        let Some(spec) = tables.get(property) else {
            return Ok(None);
        };
        spec.as_core_ref().map(Some)
    }

    /// Whether root `consolidated_metadata` was used when opening this store.
    #[must_use]
    pub fn used_consolidated_metadata(&self) -> bool {
        self.used_consolidated_metadata
    }

    /// 1D `y` coordinate vector.
    #[must_use]
    pub fn y(&self) -> &[f64] {
        &self.y
    }

    /// 1D `x` coordinate vector.
    #[must_use]
    pub fn x(&self) -> &[f64] {
        &self.x
    }

    /// 1D `horizon` coordinate vector.
    #[must_use]
    pub fn horizon(&self) -> &[i32] {
        &self.horizon
    }

    /// Spatial grid dimensions `(ny, nx)`.
    #[must_use]
    pub fn shape_yx(&self) -> (usize, usize) {
        (self.y.len(), self.x.len())
    }

    /// Number of horizons (`max_horizons`).
    #[must_use]
    pub fn n_horizons(&self) -> usize {
        self.metadata.max_horizons
    }

    /// Whether optional 3D `boundary_m` is present in the store.
    #[must_use]
    pub fn has_boundary_m(&self) -> bool {
        self.boundary_m.is_some()
    }

    /// Whether optional 3D `boundary_z` is present in the store.
    #[must_use]
    pub fn has_boundary_z(&self) -> bool {
        self.boundary_z.is_some()
    }

    /// Borrow the underlying `zarrs::array::Array` for a 2D support or 3D array by name.
    #[must_use]
    pub fn array(&self, array_name: &str) -> Option<&Array<TStorage>> {
        self.get_cached_array(array_name).map(|c| &c.array)
    }

    /// Return the number of cached shard indexes for `array_name`, or `None` if unknown.
    #[must_use]
    pub fn shard_index_cache_len(&self, array_name: &str) -> Option<usize> {
        self.get_cached_array(array_name).map(|c| c.cache.len())
    }

    /// Read a `(horizon, y, x)` subset from a 3D array (`param`, `boundary_m`, or `boundary_z`)
    /// into a contiguous SoA `Vec<f32>` buffer.
    pub fn read_array_tile(
        &self,
        array_name: &str,
        h_range: Range<u64>,
        y_range: Range<u64>,
        x_range: Range<u64>,
    ) -> Result<Vec<f32>, ZarrError> {
        let cached = self.get_3d_array(array_name).ok_or_else(|| {
            ZarrError::InvalidMetadata(format!("unknown 3D array '{array_name}'"))
        })?;
        cached.read_subset(&[h_range, y_range, x_range])
    }

    /// Read a single inner subchunk by 3D subchunk indices `[sh, sy, sx]` into `Vec<f32>`.
    ///
    /// Edge subchunks extending past the array bounds are padded with the array fill value.
    pub fn read_subchunk(
        &self,
        array_name: &str,
        subchunk_indices: &[u64; 3],
    ) -> Result<Vec<f32>, ZarrError> {
        let cached = self.get_3d_array(array_name).ok_or_else(|| {
            ZarrError::InvalidMetadata(format!("unknown 3D array '{array_name}'"))
        })?;
        cached.read_subchunk(subchunk_indices)
    }

    /// Read 2D support arrays (`z_max`, `m_max`) and optional 3D interior boundaries
    /// (`boundary_m`, `boundary_z`) for spatial tile `y_range x x_range`.
    pub fn read_support_tile(
        &self,
        y_range: Range<u64>,
        x_range: Range<u64>,
    ) -> Result<SupportTile, ZarrError> {
        let z_max = self
            .z_max
            .read_subset(&[y_range.clone(), x_range.clone()])?;
        let m_max = self
            .m_max
            .read_subset(&[y_range.clone(), x_range.clone()])?;
        let ny = (y_range.end - y_range.start) as usize;
        let nx = (x_range.end - x_range.start) as usize;

        let bnd_h = (self.metadata.max_horizons - 1) as u64;
        let boundary_m = self
            .boundary_m
            .as_ref()
            .map(|arr| arr.read_subset(&[0..bnd_h, y_range.clone(), x_range.clone()]))
            .transpose()?;
        let boundary_z = self
            .boundary_z
            .as_ref()
            .map(|arr| arr.read_subset(&[0..bnd_h, y_range.clone(), x_range.clone()]))
            .transpose()?;

        Ok(SupportTile {
            ny,
            nx,
            z_max,
            m_max,
            boundary_m,
            boundary_z,
        })
    }

    /// Read all parameter arrays of `property` across all horizons `0..max_horizons`
    /// for spatial tile `y_range x x_range` into contiguous SoA `Vec<f32>` buffers.
    pub fn read_property_tile(
        &self,
        property: &str,
        y_range: Range<u64>,
        x_range: Range<u64>,
    ) -> Result<PropertyTile, ZarrError> {
        let entry = self.metadata.properties.get(property).ok_or_else(|| {
            ZarrError::InvalidMetadata(format!("unknown soilmotif property '{property}'"))
        })?;
        let array_names = match entry {
            PropertyEntry::Scalar(spec) => &spec.arrays,
            PropertyEntry::TextureIlr(spec) => &spec.arrays,
        };

        let nh = self.metadata.max_horizons;
        let h_range = 0..(nh as u64);
        let ny = y_range.end.saturating_sub(y_range.start) as usize;
        let nx = x_range.end.saturating_sub(x_range.start) as usize;

        let mut arrays = BTreeMap::new();
        for name in array_names {
            let data =
                self.read_array_tile(name, h_range.clone(), y_range.clone(), x_range.clone())?;
            arrays.insert(name.clone(), data);
        }

        Ok(PropertyTile {
            n_horizons: nh,
            ny,
            nx,
            arrays,
        })
    }

    fn get_3d_array(&self, name: &str) -> Option<&CachedArray<TStorage>> {
        match name {
            "boundary_m" => self.boundary_m.as_ref(),
            "boundary_z" => self.boundary_z.as_ref(),
            _ => self.param_arrays.get(name),
        }
    }

    fn get_cached_array(&self, name: &str) -> Option<&CachedArray<TStorage>> {
        match name {
            "z_max" => Some(&self.z_max),
            "m_max" => Some(&self.m_max),
            _ => self.get_3d_array(name),
        }
    }
}

fn lookup_consolidated<'a>(
    consolidated: &'a ConsolidatedMetadata,
    name: &str,
) -> Option<&'a NodeMetadata> {
    consolidated
        .metadata
        .get(name)
        .or_else(|| consolidated.metadata.get(&format!("/{name}")))
}

fn open_array<TStorage: ?Sized + ReadableStorageTraits + 'static>(
    storage: &Arc<TStorage>,
    consolidated: Option<&ConsolidatedMetadata>,
    name: &str,
) -> Result<Array<TStorage>, ZarrError> {
    let path = format!("/{name}");
    if let Some(cons) = consolidated {
        let Some(node_md) = lookup_consolidated(cons, name) else {
            return Err(ZarrError::InvalidMetadata(format!(
                "array '{name}' missing from consolidated_metadata"
            )));
        };
        let NodeMetadata::Array(arr_md) = node_md else {
            return Err(ZarrError::InvalidMetadata(format!(
                "node '{name}' in consolidated_metadata is not an array"
            )));
        };
        return Ok(Array::new_with_metadata(
            storage.clone(),
            &path,
            arr_md.clone(),
        )?);
    }
    Ok(Array::open(storage.clone(), &path)?)
}

fn open_optional_array<TStorage: ?Sized + ReadableStorageTraits + 'static>(
    storage: &Arc<TStorage>,
    consolidated: Option<&ConsolidatedMetadata>,
    name: &str,
) -> Result<Option<Array<TStorage>>, ZarrError> {
    let path = format!("/{name}");
    if let Some(cons) = consolidated {
        let Some(node_md) = lookup_consolidated(cons, name) else {
            return Ok(None);
        };
        let NodeMetadata::Array(arr_md) = node_md else {
            return Err(ZarrError::InvalidMetadata(format!(
                "node '{name}' in consolidated_metadata is not an array"
            )));
        };
        return Ok(Some(Array::new_with_metadata(
            storage.clone(),
            &path,
            arr_md.clone(),
        )?));
    }
    match Array::open(storage.clone(), &path) {
        Ok(arr) => Ok(Some(arr)),
        Err(ArrayCreateError::MissingMetadata) => Ok(None),
        Err(err) => Err(err.into()),
    }
}

fn read_1d_vec<
    TStorage: ?Sized + ReadableStorageTraits + 'static,
    T: zarrs::array::ElementOwned,
>(
    array: &Array<TStorage>,
    name: &str,
) -> Result<Vec<T>, ZarrError> {
    if array.dimensionality() != 1 {
        return Err(ZarrError::InvalidMetadata(format!(
            "coordinate array '{name}' must be 1D, got {}D",
            array.dimensionality()
        )));
    }
    let subset = ArraySubset::new_with_shape(array.shape().to_vec());
    Ok(array.retrieve_array_subset::<Vec<T>>(&subset)?)
}

fn validate_shape<TStorage: ?Sized + ReadableStorageTraits + 'static>(
    array: &Array<TStorage>,
    expected: &[u64],
    name: &str,
) -> Result<(), ZarrError> {
    if array.shape() != expected {
        return Err(ZarrError::InvalidMetadata(format!(
            "array '{name}' has shape {:?}, expected {expected:?}",
            array.shape()
        )));
    }
    Ok(())
}

fn validate_ranges(shape: &[u64], ranges: &[Range<u64>], name: &str) -> Result<(), ZarrError> {
    if shape.len() != ranges.len() {
        return Err(ZarrError::InvalidMetadata(format!(
            "tile dimensionality ({}) does not match array '{name}' dimensionality ({})",
            ranges.len(),
            shape.len()
        )));
    }
    for (axis, (r, &dim)) in ranges.iter().zip(shape.iter()).enumerate() {
        if r.start >= r.end || r.end > dim {
            return Err(ZarrError::InvalidMetadata(format!(
                "invalid range {}..{} for axis {axis} (size {dim}) of '{name}'",
                r.start, r.end
            )));
        }
    }
    Ok(())
}

fn codec_for_array_dtype<TStorage: ?Sized + ReadableStorageTraits + 'static>(
    array: &Array<TStorage>,
) -> Result<CodecSpec, ZarrError> {
    let dt = array.data_type();
    if *dt == data_type::float32() {
        Ok(CodecSpec::Float32)
    } else if *dt == data_type::float16() {
        Ok(CodecSpec::Float16)
    } else if *dt == data_type::bfloat16() {
        Ok(CodecSpec::BFloat16)
    } else {
        Err(ZarrError::InvalidMetadata(format!(
            "unsupported array data type {dt:?} for '{}'",
            array.path()
        )))
    }
}
