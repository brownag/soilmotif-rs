//! Plateau-and-transition properties: metadata and per-pixel access.

use serde::{Deserialize, Serialize};
use soilmotif_core::transition::{Domain, Scale, TransitionRef, MAX_PARTS};

use crate::error::ZarrError;
use crate::reader::{PropertyTile, SupportTile};

/// Limits of a stored property.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DomainSpec {
    Bounded { low: f64, high: f64 },
    Composition { total: f64 },
}

impl From<DomainSpec> for Domain {
    fn from(d: DomainSpec) -> Self {
        match d {
            DomainSpec::Bounded { low, high } => Self::Bounded { low, high },
            DomainSpec::Composition { total } => Self::Composition { total },
        }
    }
}

/// Scale on which the ramps are drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleKind {
    Original,
    LogRatio,
}

impl From<ScaleKind> for Scale {
    fn from(s: ScaleKind) -> Self {
        match s {
            ScaleKind::Original => Self::Original,
            ScaleKind::LogRatio => Self::LogRatio,
        }
    }
}

/// Where the transition widths come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WidthSource {
    /// A default, not based on data.
    Assumed,
    /// Predicted from other data, such as series descriptions.
    Estimated,
    /// Described in the field for these profiles.
    Observed,
}

/// Metadata for one property or composition in a `plateau_transition` store.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransitionSpec {
    pub units: String,
    pub parts: Vec<String>,
    pub domain: DomainSpec,
    pub scale: ScaleKind,
    pub width_source: WidthSource,
    /// Value that replaced zeros before the fit, per part.
    #[serde(default)]
    pub replacement: Option<Vec<f64>>,
    /// Plateau arrays in the order of `parts`, then the ramp fractions at the
    /// top and at the bottom of each horizon.
    pub arrays: Vec<String>,
}

/// Horizons of one pixel, reused between pixels.
#[derive(Debug, Clone, Default)]
pub struct TransitionPixel {
    top: Vec<f64>,
    bottom: Vec<f64>,
    plateau: Vec<f64>,
    upper: Vec<f64>,
    lower: Vec<f64>,
    density: Vec<f64>,
}

impl TransitionSpec {
    pub(crate) fn validate(&self, name: &str) -> Result<(), ZarrError> {
        let n = self.parts.len();
        let parts_ok = match self.domain {
            DomainSpec::Bounded { low, high } => n == 1 && low < high,
            DomainSpec::Composition { total } => (2..=MAX_PARTS).contains(&n) && total > 0.0,
        };
        if !parts_ok {
            return Err(ZarrError::InvalidMetadata(format!(
                "property '{name}': domain does not fit {n} part(s)"
            )));
        }
        if self.arrays.len() != n + 2 {
            return Err(ZarrError::InvalidMetadata(format!(
                "property '{name}' needs {} arrays (one per part, then two ramp fractions), got {}",
                n + 2,
                self.arrays.len()
            )));
        }
        if self.replacement.as_ref().is_some_and(|r| r.len() != n) {
            return Err(ZarrError::InvalidMetadata(format!(
                "property '{name}' needs one replacement value per part"
            )));
        }
        Ok(())
    }

    /// Profile of `pixel` (`iy * nx + ix`) in a tile, ready for
    /// `soilmotif_core::transition`, or `None` where the pixel has no data.
    ///
    /// Horizons without thickness or with a NaN plateau are left out. The second
    /// value is the mass per cm of each horizon, from `boundary_m` and `m_max`,
    /// for mass-weighted means. It is NaN where the store has no mass.
    ///
    /// Depths come from `f32`: a profile to 152.4 cm ends at 152.39999. Round query
    /// depths to `f32` too, or an interval to the bottom is not fully covered.
    pub fn pixel<'b>(
        &self,
        support: &SupportTile,
        tile: &PropertyTile,
        pixel: usize,
        buffer: &'b mut TransitionPixel,
    ) -> Result<Option<(TransitionRef<'b>, &'b [f64])>, ZarrError> {
        let missing =
            |name: &str| ZarrError::InvalidMetadata(format!("tile lacks '{name}' for this pixel"));
        let (nh, n_pixels) = (tile.n_horizons, tile.ny * tile.nx);
        let at = |name: &str, h: usize| {
            tile.horizon_slice(name, h)
                .and_then(|s| s.get(pixel))
                .map(|&v| f64::from(v))
                .ok_or_else(|| missing(name))
        };
        // Lower edge of horizon `h`; the last one is stored on its own.
        let edge = |inner: &Option<Vec<f32>>, last: &[f32], h: usize| {
            let v = if h + 1 < nh {
                inner.as_ref()?.get(h * n_pixels + pixel)
            } else {
                last.get(pixel)
            };
            v.map(|&v| f64::from(v))
        };
        let b = buffer;
        for v in [
            &mut b.top,
            &mut b.bottom,
            &mut b.plateau,
            &mut b.upper,
            &mut b.lower,
            &mut b.density,
        ] {
            v.clear();
        }
        let (plateaus, ramps) = self.arrays.split_at(self.parts.len());
        let (mut top, mut mass_top) = (0.0, 0.0);
        for h in 0..nh {
            let bottom = edge(&support.boundary_z, &support.z_max, h);
            let bottom = bottom.ok_or_else(|| missing("boundary_z or z_max"))?;
            let mass_bottom = edge(&support.boundary_m, &support.m_max, h).unwrap_or(f64::NAN);
            let start = b.plateau.len();
            for name in plateaus {
                b.plateau.push(at(name, h)?);
            }
            if bottom > top && b.plateau[start..].iter().all(|v| !v.is_nan()) {
                b.top.push(top);
                b.bottom.push(bottom);
                b.upper.push(at(&ramps[0], h)?);
                b.lower.push(at(&ramps[1], h)?);
                b.density.push((mass_bottom - mass_top) / (bottom - top));
            } else {
                b.plateau.truncate(start);
            }
            (top, mass_top) = (bottom, mass_bottom);
        }
        if b.top.is_empty() {
            return Ok(None);
        }
        let fit = TransitionRef {
            top: &b.top,
            bottom: &b.bottom,
            plateau: &b.plateau,
            upper: &b.upper,
            lower: &b.lower,
            parts: self.parts.len(),
            domain: self.domain.into(),
            scale: self.scale.into(),
        };
        fit.validate().map_err(|e| {
            ZarrError::InvalidMetadata(format!("pixel {pixel} holds no valid profile: {e:?}"))
        })?;
        Ok(Some((fit, &b.density)))
    }
}
