use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use soilmotif_core::fpca::BasisTableRef;
use soilmotif_core::SplineFidelity;

use crate::error::ZarrError;
use crate::transition::TransitionSpec;

/// Current `soilmotif.v1` schema version string.
pub const SCHEMA_VERSION_V1: &str = "1.0";

/// Attribute key under Zarr v3 root group `attributes`.
pub const SOILMOTIF_ATTR_KEY: &str = "soilmotif";

/// Root `soilmotif.v1` group metadata stored under `attributes.soilmotif`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoilmotifMetadata {
    pub schema_version: String,
    pub encoding: EncodingKind,
    pub coordinate_space: String,
    pub max_horizons: usize,
    pub padding_rule: String,
    pub lambda: f64,
    pub fidelity: FidelityKind,
    pub properties: BTreeMap<String, PropertyEntry>,
    pub basis_tables: Option<BTreeMap<String, BasisTableSpec>>,
}

impl SoilmotifMetadata {
    /// Validate structural invariants of `soilmotif.v1` metadata.
    pub fn validate(&self) -> Result<(), ZarrError> {
        if self.schema_version != SCHEMA_VERSION_V1 {
            return Err(ZarrError::InvalidMetadata(format!(
                "unsupported schema_version '{}', expected '{SCHEMA_VERSION_V1}'",
                self.schema_version
            )));
        }
        if self.max_horizons == 0 {
            return Err(ZarrError::InvalidMetadata(
                "max_horizons must be >= 1".to_string(),
            ));
        }
        if !self.lambda.is_finite() || self.lambda < 0.0 {
            return Err(ZarrError::InvalidMetadata(format!(
                "lambda must be finite and >= 0, got {}",
                self.lambda
            )));
        }
        for (name, entry) in &self.properties {
            let is_transition = matches!(entry, PropertyEntry::Transition(_));
            if is_transition != (self.encoding == EncodingKind::PlateauTransition) {
                return Err(ZarrError::InvalidMetadata(format!(
                    "property '{name}' does not match encoding {:?}",
                    self.encoding
                )));
            }
            match entry {
                PropertyEntry::Transition(spec) => spec.validate(name)?,
                // JSON has no number for infinity or NaN.
                PropertyEntry::Scalar(spec)
                    if !(spec.vlow.is_finite() && spec.vhigh.is_finite()) =>
                {
                    return Err(ZarrError::InvalidMetadata(format!(
                        "property '{name}': vlow and vhigh must be finite"
                    )));
                }
                _ => (),
            }
        }
        if let Some(tables) = &self.basis_tables {
            for (name, table) in tables {
                table.validate().map_err(|err| match err {
                    ZarrError::InvalidBasisTable(msg) => {
                        ZarrError::InvalidBasisTable(format!("property '{name}': {msg}"))
                    }
                    other => other,
                })?;
            }
        }
        Ok(())
    }

    /// Wrap this metadata into a Zarr v3 group `attributes` map under `"soilmotif"`.
    pub fn to_group_attributes(
        &self,
    ) -> Result<serde_json::Map<String, serde_json::Value>, ZarrError> {
        let mut attrs = serde_json::Map::new();
        attrs.insert(SOILMOTIF_ATTR_KEY.to_string(), serde_json::to_value(self)?);
        Ok(attrs)
    }

    /// Extract and validate `SoilmotifMetadata` from Zarr v3 group `attributes`.
    pub fn from_group_attributes(
        attrs: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<Self, ZarrError> {
        let raw = attrs.get(SOILMOTIF_ATTR_KEY).ok_or_else(|| {
            ZarrError::InvalidMetadata(format!("missing '{SOILMOTIF_ATTR_KEY}' group attribute"))
        })?;
        let meta: Self = serde_json::from_value(raw.clone())?;
        meta.validate()?;
        Ok(meta)
    }
}

/// Depth-function encoding stored in the Zarr group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EncodingKind {
    PiecewiseQuadMassSpace,
    Fpca,
    /// Plateaus and ramp fractions per horizon. `lambda` and `fidelity` have no
    /// meaning here and are written as `0` and `unweighted`.
    PlateauTransition,
}

/// Spline fidelity weighting mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FidelityKind {
    Unweighted,
    MassWeighted,
}

impl From<SplineFidelity> for FidelityKind {
    fn from(value: SplineFidelity) -> Self {
        match value {
            SplineFidelity::Unweighted => Self::Unweighted,
            SplineFidelity::MassWeighted => Self::MassWeighted,
        }
    }
}

impl From<FidelityKind> for SplineFidelity {
    fn from(value: FidelityKind) -> Self {
        match value {
            FidelityKind::Unweighted => Self::Unweighted,
            FidelityKind::MassWeighted => Self::MassWeighted,
        }
    }
}

/// Property definition entry inside `attributes.soilmotif.properties`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PropertyEntry {
    Transition(TransitionSpec),
    TextureIlr(TextureIlrSpec),
    Scalar(PropertySpec),
}

impl PropertyEntry {
    /// Names of the 3D arrays that hold this property.
    #[must_use]
    pub fn arrays(&self) -> &[String] {
        match self {
            Self::Transition(spec) => &spec.arrays,
            Self::TextureIlr(spec) => &spec.arrays,
            Self::Scalar(spec) => &spec.arrays,
        }
    }
}

/// Metadata for a scalar soil property (e.g., `"soc"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropertySpec {
    pub units: String,
    pub vlow: f64,
    pub vhigh: f64,
    pub arrays: Vec<String>,
}

/// Metadata for a 3-part compositional ILR property (e.g., `"texture_ilr"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureIlrSpec {
    pub simplex: Vec<String>,
    pub basis: String,
    pub arrays: Vec<String>,
}

/// Shared fPCA eigenfunctions (`phi`) and antiderivatives (`Phi`) for `fpca` encodings.
///
/// Both `phi` and `big_phi` (`"Phi"` in JSON) are stored row-major as `K x G`,
/// where `G = z_grid.len() >= 2` and `K >= 1` is the number of basis functions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasisTableSpec {
    pub z_grid: Vec<f64>,
    pub phi: Vec<f64>,
    #[serde(rename = "Phi")]
    pub big_phi: Vec<f64>,
}

impl BasisTableSpec {
    /// Validate grid monotonicity, finiteness, and `K x G` dimensions, returning `(K, G)`.
    pub fn validate(&self) -> Result<(usize, usize), ZarrError> {
        let g = self.z_grid.len();
        if g < 2 {
            return Err(ZarrError::InvalidBasisTable(
                "z_grid must contain at least 2 points".to_string(),
            ));
        }
        if !self.z_grid.iter().all(|v| v.is_finite()) {
            return Err(ZarrError::InvalidBasisTable(
                "z_grid contains non-finite values".to_string(),
            ));
        }
        if !self.z_grid.windows(2).all(|w| w[0] < w[1]) {
            return Err(ZarrError::InvalidBasisTable(
                "z_grid must be strictly increasing".to_string(),
            ));
        }
        if self.phi.len() != self.big_phi.len() {
            return Err(ZarrError::InvalidBasisTable(format!(
                "phi length ({}) must equal Phi length ({})",
                self.phi.len(),
                self.big_phi.len()
            )));
        }
        if self.big_phi.is_empty() {
            return Err(ZarrError::InvalidBasisTable(
                "basis table must contain at least one basis function".to_string(),
            ));
        }
        if self.big_phi.len() % g != 0 {
            return Err(ZarrError::InvalidBasisTable(format!(
                "table length ({}) is not a multiple of z_grid length ({g})",
                self.big_phi.len()
            )));
        }
        if !self.phi.iter().chain(&self.big_phi).all(|v| v.is_finite()) {
            return Err(ZarrError::InvalidBasisTable(
                "basis table contains non-finite values".to_string(),
            ));
        }
        Ok((self.big_phi.len() / g, g))
    }

    /// Borrow this table as a `soilmotif_core::fpca::BasisTableRef` after validation.
    pub fn as_core_ref(&self) -> Result<BasisTableRef<'_>, ZarrError> {
        self.validate()?;
        Ok(BasisTableRef {
            z_grid: &self.z_grid,
            antideriv: &self.big_phi,
        })
    }
}

/// Array storage element / quantization codec specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CodecSpec {
    Float32,
    Float16,
    #[serde(rename = "bfloat16")]
    BFloat16,
    FixedScaleOffsetI16 {
        offset: f64,
        scale: f64,
    },
}
