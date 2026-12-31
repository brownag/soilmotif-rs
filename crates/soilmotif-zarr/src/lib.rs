//! Zarr v3 storage adapter for `soilmotif-core` following the `soilmotif.v1` convention.

pub mod error;
pub mod quantize;
pub mod reader;
pub mod schema;
pub mod transition;
pub mod writer;

pub use error::ZarrError;
pub use quantize::DefaultPrecisionBudget;
pub use reader::{PropertyTile, SoilmotifReader, SupportTile};
pub use schema::{
    BasisTableSpec, CodecSpec, EncodingKind, FidelityKind, PropertyEntry, PropertySpec,
    SoilmotifMetadata, TextureIlrSpec, SCHEMA_VERSION_V1, SOILMOTIF_ATTR_KEY,
};
pub use transition::{DomainSpec, ScaleKind, TransitionPixel, TransitionSpec, WidthSource};
pub use writer::{
    write_soilmotif_store, SoilmotifGridData, WriterConfig, DEFAULT_SHARD_SPATIAL_SHAPE,
    DEFAULT_SUBCHUNK_SHAPE,
};
