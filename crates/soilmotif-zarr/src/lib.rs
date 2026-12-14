//! Zarr v3 storage adapter for `soilmotif-core` following the `soilmotif.v1` convention.

pub mod error;
pub mod quantize;
pub mod schema;

pub use error::ZarrError;
pub use quantize::DefaultPrecisionBudget;
pub use schema::{
    BasisTableSpec, CodecSpec, EncodingKind, FidelityKind, PropertyEntry, PropertySpec,
    SoilmotifMetadata, TextureIlrSpec, SCHEMA_VERSION_V1, SOILMOTIF_ATTR_KEY,
};
