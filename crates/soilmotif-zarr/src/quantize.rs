use std::sync::Arc;

use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use zarrs::array::codec::{
    BytesCodec, CodecChain, Crc32cCodec, FixedScaleOffsetCodec, FixedScaleOffsetCodecConfiguration,
    FixedScaleOffsetCodecConfigurationNumcodecs, ShardingCodec, ShardingCodecBuilder, ZstdCodec,
};
use zarrs::array::data_type;
use zarrs::array::{
    ArrayBytes, ArrayToArrayCodecTraits, ChunkShape, DataType, ElementOwned, FillValue,
    IntoArrayBytes,
};

use crate::error::ZarrError;
use crate::schema::CodecSpec;

/// Default Zstd compression level used by codec builders.
pub const DEFAULT_ZSTD_LEVEL: i32 = 3;

/// Default quantization precision budget for `soilmotif.v1` parameter arrays.
///
/// Grounded in the `quantization_audit` measurements against `tests/golden/`
/// (`jacobs2000` and `toy`):
/// - `c0` and `c1` use IEEE 754 `float16` (2x storage savings, <= ~5e-4 relative
///   coefficient error and sub-0.1% evaluation/stock error).
/// - `c2` uses `float32` so quadratic curvature across thin vs. thick horizons
///   does not accumulate `(width^2)` distortion (`SPEC.md:280`).
/// - `ilr` uses `float16` (ILR coordinates are signed, bounded within `[-10, 10]`,
///   and map smoothly through softmax).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DefaultPrecisionBudget {
    pub c0: CodecSpec,
    pub c1: CodecSpec,
    pub c2: CodecSpec,
    pub ilr: CodecSpec,
}

impl DefaultPrecisionBudget {
    /// Recommended default precision budget for `soilmotif.v1` stores.
    pub const DEFAULT: Self = Self {
        c0: CodecSpec::Float16,
        c1: CodecSpec::Float16,
        c2: CodecSpec::Float32,
        ilr: CodecSpec::Float16,
    };
}

impl Default for DefaultPrecisionBudget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Validate a [`CodecSpec`] before quantizing or building `zarrs` codecs.
pub fn validate_codec(codec: CodecSpec) -> Result<(), ZarrError> {
    if let CodecSpec::FixedScaleOffsetI16 { offset, scale } = codec {
        if !offset.is_finite() || !(offset as f32).is_finite() {
            return Err(ZarrError::InvalidMetadata(format!(
                "fixed_scale_offset_i16 offset must be finite in f32, got {offset}"
            )));
        }
        let scale_f32 = scale as f32;
        if !scale.is_finite() || !scale_f32.is_finite() || scale_f32 == 0.0 {
            return Err(ZarrError::InvalidMetadata(format!(
                "fixed_scale_offset_i16 scale must be finite and non-zero in f32, got {scale}"
            )));
        }
    }
    Ok(())
}

/// Derive a symmetric [`CodecSpec::FixedScaleOffsetI16`] covering `[min_val, max_val]`.
///
/// Matches `numcodecs.fixedscaleoffset` where encoding computes
/// `round((x - offset) * scale)` as `i16`.
pub fn fixed_scale_offset_for_range(min_val: f64, max_val: f64) -> Result<CodecSpec, ZarrError> {
    if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
        return Err(ZarrError::InvalidMetadata(format!(
            "invalid range [{min_val}, {max_val}] for fixed_scale_offset_i16"
        )));
    }
    let offset = 0.5 * (min_val + max_val);
    let half_span = 0.5 * (max_val - min_val);
    // Keep slight headroom inside [-32768, 32767] after f64->f32 rounding.
    let scale = if half_span == 0.0 {
        1.0
    } else {
        32760.0 / half_span
    };
    let spec = CodecSpec::FixedScaleOffsetI16 { offset, scale };
    validate_codec(spec)?;
    Ok(spec)
}

/// Round-trip quantize a single `f32` value under `codec`.
///
/// For [`CodecSpec::FixedScaleOffsetI16`], matches `zarrs`'s `FixedScaleOffsetCodec`
/// (`dtype = "f4"`, `astype = "i2"`): `q = ((x - offset) * scale).round() as i16`,
/// decoded as `(q as f32 / scale) + offset`.
pub fn quantize_f32(value: f32, codec: CodecSpec) -> Result<f32, ZarrError> {
    validate_codec(codec)?;
    Ok(quantize_f32_unchecked(value, codec))
}

#[inline]
fn quantize_f32_unchecked(value: f32, codec: CodecSpec) -> f32 {
    match codec {
        CodecSpec::Float32 => value,
        CodecSpec::Float16 => f16::from_f32(value).to_f32(),
        CodecSpec::BFloat16 => bf16::from_f32(value).to_f32(),
        CodecSpec::FixedScaleOffsetI16 { offset, scale } => {
            let offset = offset as f32;
            let scale = scale as f32;
            let quantized = ((value - offset) * scale).round() as i16;
            (f32::from(quantized) / scale) + offset
        }
    }
}

/// Round-trip quantize a slice of `f32` values into a new `Vec<f32>`.
pub fn quantize_slice(values: &[f32], codec: CodecSpec) -> Result<Vec<f32>, ZarrError> {
    validate_codec(codec)?;
    Ok(values
        .iter()
        .map(|&v| quantize_f32_unchecked(v, codec))
        .collect())
}

/// Round-trip quantize a mutable slice of `f32` values in place.
pub fn quantize_in_place(values: &mut [f32], codec: CodecSpec) -> Result<(), ZarrError> {
    validate_codec(codec)?;
    for value in values {
        *value = quantize_f32_unchecked(*value, codec);
    }
    Ok(())
}

/// Logical Zarr v3 [`DataType`] for a [`CodecSpec`].
///
/// [`CodecSpec::FixedScaleOffsetI16`] uses logical `float32` paired with an
/// array-to-array `numcodecs.fixedscaleoffset` codec that stores `i2` on disk.
#[must_use]
pub fn zarrs_data_type(codec: CodecSpec) -> DataType {
    match codec {
        CodecSpec::Float32 | CodecSpec::FixedScaleOffsetI16 { .. } => data_type::float32(),
        CodecSpec::Float16 => data_type::float16(),
        CodecSpec::BFloat16 => data_type::bfloat16(),
    }
}

/// Default `NaN` [`FillValue`] matching [`zarrs_data_type`].
///
/// Note: when [`CodecSpec::FixedScaleOffsetI16`] encodes `f32::NAN` through
/// `zarrs`, the integer cast maps `NaN` to `0_i16`, which decodes as `offset`.
#[must_use]
pub fn zarrs_fill_value(codec: CodecSpec) -> FillValue {
    match codec {
        CodecSpec::Float32 | CodecSpec::FixedScaleOffsetI16 { .. } => FillValue::from(f32::NAN),
        CodecSpec::Float16 => FillValue::from(f16::NAN),
        CodecSpec::BFloat16 => FillValue::from(bf16::NAN),
    }
}

/// Build the `zarrs` array-to-array codec pipeline for `codec`.
pub fn zarrs_array_to_array_codecs(
    codec: CodecSpec,
) -> Result<Vec<Arc<dyn ArrayToArrayCodecTraits>>, ZarrError> {
    validate_codec(codec)?;
    match codec {
        CodecSpec::Float32 | CodecSpec::Float16 | CodecSpec::BFloat16 => Ok(Vec::new()),
        CodecSpec::FixedScaleOffsetI16 { offset, scale } => {
            let config = FixedScaleOffsetCodecConfiguration::Numcodecs(
                FixedScaleOffsetCodecConfigurationNumcodecs {
                    offset: offset as f32,
                    scale: scale as f32,
                    dtype: "f4".to_string(),
                    astype: Some("i2".to_string()),
                },
            );
            let fso = FixedScaleOffsetCodec::new_with_configuration(&config).map_err(|err| {
                ZarrError::InvalidMetadata(format!(
                    "failed to build numcodecs.fixedscaleoffset codec: {err}"
                ))
            })?;
            Ok(vec![Arc::new(fso)])
        }
    }
}

/// Build an unsharded `zarrs` [`CodecChain`] (`[fso?] -> bytes(LE) -> zstd`).
pub fn zarrs_codec_chain(codec: CodecSpec, zstd_level: i32) -> Result<CodecChain, ZarrError> {
    let a2a = zarrs_array_to_array_codecs(codec)?;
    Ok(CodecChain::new(
        a2a,
        Arc::new(BytesCodec::little()),
        vec![Arc::new(ZstdCodec::new(zstd_level, false))],
    ))
}

/// Build a `zarrs` [`ShardingCodec`] (`[fso?] -> bytes(LE) -> zstd`, `crc32c` LE index).
pub fn zarrs_sharding_codec(
    codec: CodecSpec,
    subchunk_shape: ChunkShape,
    zstd_level: i32,
) -> Result<ShardingCodec, ZarrError> {
    let a2a = zarrs_array_to_array_codecs(codec)?;
    let data_type = zarrs_data_type(codec);
    let mut builder = ShardingCodecBuilder::new(subchunk_shape, &data_type);
    builder
        .array_to_array_codecs(a2a)
        .array_to_bytes_codec(Arc::new(BytesCodec::little()))
        .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(zstd_level, false))])
        .index_array_to_bytes_codec(Arc::new(BytesCodec::little()))
        .index_bytes_to_bytes_codecs(vec![Arc::new(Crc32cCodec::new())]);
    Ok(builder.build())
}

/// Value that a reader gets back for `value`.
pub(crate) fn stored_value(value: f32, codec: CodecSpec) -> f32 {
    match codec {
        CodecSpec::Float32 => value,
        CodecSpec::Float16 => f16::from_f32(value).to_f32(),
        CodecSpec::BFloat16 => bf16::from_f32(value).to_f32(),
        // `as i16` reads NaN as 0, like the codec.
        CodecSpec::FixedScaleOffsetI16 { offset, scale } => {
            let (offset, scale) = (offset as f32, scale as f32);
            f32::from(((value - offset) * scale).round() as i16) / scale + offset
        }
    }
}

/// Encode an `f32` slice into [`ArrayBytes`] matching [`zarrs_data_type(codec)`].
pub fn encode_f32_bytes(
    values: &[f32],
    codec: CodecSpec,
) -> Result<ArrayBytes<'static>, ZarrError> {
    validate_codec(codec)?;
    let dt = zarrs_data_type(codec);
    let bytes = match codec {
        CodecSpec::Float32 | CodecSpec::FixedScaleOffsetI16 { .. } => {
            values.to_vec().into_array_bytes(&dt)
        }
        CodecSpec::Float16 => {
            let half_vals: Vec<f16> = values.iter().copied().map(f16::from_f32).collect();
            half_vals.into_array_bytes(&dt)
        }
        CodecSpec::BFloat16 => {
            let bf_vals: Vec<bf16> = values.iter().copied().map(bf16::from_f32).collect();
            bf_vals.into_array_bytes(&dt)
        }
    }
    .map_err(|err| {
        ZarrError::InvalidMetadata(format!("failed to encode f32 slice as {dt:?}: {err}"))
    })?;
    Ok(bytes)
}

/// Decode [`ArrayBytes`] of [`zarrs_data_type(codec)`] into `Vec<f32>`.
pub fn decode_f32_bytes(bytes: ArrayBytes<'_>, codec: CodecSpec) -> Result<Vec<f32>, ZarrError> {
    validate_codec(codec)?;
    let dt = zarrs_data_type(codec);
    let out = match codec {
        CodecSpec::Float32 | CodecSpec::FixedScaleOffsetI16 { .. } => {
            f32::from_array_bytes(&dt, bytes)
        }
        CodecSpec::Float16 => {
            f16::from_array_bytes(&dt, bytes).map(|v| v.into_iter().map(f16::to_f32).collect())
        }
        CodecSpec::BFloat16 => {
            bf16::from_array_bytes(&dt, bytes).map(|v| v.into_iter().map(bf16::to_f32).collect())
        }
    }
    .map_err(|err| {
        ZarrError::InvalidMetadata(format!("failed to decode ArrayBytes from {dt:?}: {err}"))
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use zarrs::array::{ArrayBuilder, ArraySubset};
    use zarrs::storage::store::MemoryStore;

    use super::*;

    #[test]
    fn scalar_quantization_matches_zarrs_sharded_roundtrip() {
        let input = vec![0.0_f32, 1.25, -3.5, 42.125, 0.003_906_25, -0.000_122_070_31];
        let fso = fixed_scale_offset_for_range(-5.0, 50.0).expect("valid fso range");
        let codecs = [
            CodecSpec::Float32,
            CodecSpec::Float16,
            CodecSpec::BFloat16,
            fso,
        ];

        for (idx, codec) in codecs.into_iter().enumerate() {
            let expected = quantize_slice(&input, codec).expect("scalar quantize");

            let store = Arc::new(MemoryStore::new());
            let subchunk_shape = vec![NonZeroU64::new(1).unwrap(), NonZeroU64::new(6).unwrap()];
            let sharding = zarrs_sharding_codec(codec, subchunk_shape.clone(), DEFAULT_ZSTD_LEVEL)
                .expect("sharding");
            let array = ArrayBuilder::new(
                vec![1, 6],
                subchunk_shape,
                zarrs_data_type(codec),
                zarrs_fill_value(codec),
            )
            .array_to_bytes_codec(Arc::new(sharding))
            .build(store, &format!("/arr_{idx}"))
            .expect("build array");
            array.store_metadata().expect("store metadata");

            let encoded = encode_f32_bytes(&input, codec).expect("encode f32");
            array
                .store_chunk(&[0, 0], encoded)
                .expect("store sharded chunk");

            let subset = ArraySubset::new_with_ranges(&[0..1, 0..6]);
            let decoded_bytes = array
                .retrieve_array_subset(&subset)
                .expect("retrieve subset");
            let actual = decode_f32_bytes(decoded_bytes, codec).expect("decode f32");

            assert_eq!(actual.len(), expected.len());
            for (j, (&got, &exp)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "codec {codec:?} element {j}: got {got} vs {exp}"
                );
            }
        }
    }

    #[test]
    fn reject_invalid_fixed_scale_offset_params() {
        assert!(validate_codec(CodecSpec::FixedScaleOffsetI16 {
            offset: f64::NAN,
            scale: 1.0,
        })
        .is_err());
        assert!(validate_codec(CodecSpec::FixedScaleOffsetI16 {
            offset: 0.0,
            scale: 0.0,
        })
        .is_err());
        assert!(validate_codec(CodecSpec::FixedScaleOffsetI16 {
            offset: 0.0,
            scale: 1e-46, // underflows to 0.0 in f32
        })
        .is_err());
        assert!(fixed_scale_offset_for_range(10.0, 5.0).is_err());
    }

    #[test]
    fn codec_chain_and_in_place_helpers_work() {
        let budget = DefaultPrecisionBudget::default();
        assert_eq!(budget, DefaultPrecisionBudget::DEFAULT);

        let fso = fixed_scale_offset_for_range(0.0, 100.0).expect("fso");
        let chain = zarrs_codec_chain(fso, DEFAULT_ZSTD_LEVEL).expect("codec chain");
        assert_eq!(chain.array_to_array_codecs().len(), 1);
        assert_eq!(chain.bytes_to_bytes_codecs().len(), 1);

        let mut buf = vec![0.0_f32, 12.345, 99.9];
        let expected = quantize_slice(&buf, budget.c0).expect("slice");
        quantize_in_place(&mut buf, budget.c0).expect("in_place");
        assert_eq!(buf, expected);
    }
}
