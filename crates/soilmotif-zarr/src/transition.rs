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
        // JSON has no number for infinity or NaN.
        let parts_ok = match self.domain {
            DomainSpec::Bounded { low, high } => {
                n == 1 && low < high && low.is_finite() && high.is_finite()
            }
            DomainSpec::Composition { total } => {
                (2..=MAX_PARTS).contains(&n) && total > 0.0 && total.is_finite()
            }
        };
        if !parts_ok {
            return Err(ZarrError::InvalidMetadata(format!(
                "property '{name}': domain does not fit {n} part(s)"
            )));
        }
        if (1..n).any(|i| self.parts[..i].contains(&self.parts[i])) {
            return Err(ZarrError::InvalidMetadata(format!(
                "property '{name}': part names must differ"
            )));
        }
        self.check_arrays()
            .map_err(|e| ZarrError::InvalidMetadata(format!("property '{name}' {e}")))?;
        let bad = |r: &Vec<f64>| r.len() != n || r.iter().any(|v| !v.is_finite());
        if self.replacement.as_ref().is_some_and(bad) {
            return Err(ZarrError::InvalidMetadata(format!(
                "property '{name}' needs one finite replacement value per part"
            )));
        }
        Ok(())
    }

    fn check_arrays(&self) -> Result<(), String> {
        let (need, got) = (self.parts.len() + 2, self.arrays.len());
        if need == got {
            return Ok(());
        }
        Err(format!(
            "needs {need} arrays (one per part, then two ramp fractions), got {got}"
        ))
    }

    /// Profile of `pixel` (`iy * nx + ix`) in a tile, ready for
    /// `soilmotif_core::transition`, or `None` where the pixel has no data.
    ///
    /// Horizons without thickness or with a NaN plateau are left out. Parts that
    /// a codec rounded are rescaled to the total. The second value is the mass per cm of each horizon, from `boundary_m` and `m_max`,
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
        let missing = |name: &str| format!("tile lacks '{name}'");
        let (nh, n_pixels) = (tile.n_horizons, tile.ny * tile.nx);
        // Lower edge of horizon `h`; the last one is stored on its own.
        let edge = |inner: &Option<Vec<f32>>, last: &[f32], h: usize| {
            if h + 1 < nh {
                inner.as_ref()?.get(h * n_pixels + pixel).copied()
            } else {
                last.get(pixel).copied()
            }
        };
        self.profile(
            nh,
            |i, h| {
                let name = &self.arrays[i];
                let plane = tile.horizon_slice(name, h);
                let value = plane.and_then(|s| s.get(pixel));
                value.copied().ok_or_else(|| missing(name))
            },
            |h| {
                edge(&support.boundary_z, &support.z_max, h)
                    .ok_or_else(|| missing("boundary_z or z_max"))
            },
            |h| edge(&support.boundary_m, &support.m_max, h).unwrap_or(f32::NAN),
            buffer,
        )
        .map_err(|e| ZarrError::InvalidMetadata(format!("pixel {pixel}: {e}")))
    }

    /// Profile of one pixel from `value(array, horizon)`, and the depth and mass at
    /// the bottom of each horizon.
    pub(crate) fn profile<'b>(
        &self,
        horizons: usize,
        value: impl Fn(usize, usize) -> Result<f32, String>,
        depth: impl Fn(usize) -> Result<f32, String>,
        mass: impl Fn(usize) -> f32,
        b: &'b mut TransitionPixel,
    ) -> Result<Option<(TransitionRef<'b>, &'b [f64])>, String> {
        self.check_arrays()?;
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
        let parts = self.parts.len();
        let value = |i, h| value(i, h).map(f64::from);
        let (mut top, mut mass_top) = (0.0, 0.0);
        let mut depths_ok = true;
        for h in 0..horizons {
            let (bottom, mass_bottom) = (f64::from(depth(h)?), f64::from(mass(h)));
            // Also false for NaN.
            depths_ok &= bottom >= top;
            if bottom > top {
                let start = b.plateau.len();
                for i in 0..parts {
                    b.plateau.push(value(i, h)?);
                }
                if b.plateau[start..].iter().all(|v| !v.is_nan()) {
                    if let DomainSpec::Composition { total } = self.domain {
                        close_rounded(&mut b.plateau[start..], total)?;
                    }
                    b.top.push(top);
                    b.bottom.push(bottom);
                    b.upper.push(value(parts, h)?);
                    b.lower.push(value(parts + 1, h)?);
                    b.density.push((mass_bottom - mass_top) / (bottom - top));
                } else {
                    b.plateau.truncate(start);
                }
            }
            (top, mass_top) = (bottom, mass_bottom);
        }
        if b.top.is_empty() {
            return Ok(None);
        }
        if !depths_ok {
            return Err("depths decrease or are missing in a profile with data".into());
        }
        let fit = TransitionRef {
            top: &b.top,
            bottom: &b.bottom,
            plateau: &b.plateau,
            upper: &b.upper,
            lower: &b.lower,
            parts,
            domain: self.domain.into(),
            scale: self.scale.into(),
        };
        fit.validate()
            .map_err(|e| format!("no valid profile: {e:?}"))?;
        Ok(Some((fit, &b.density)))
    }
}

/// Rescale parts to `total` if their sum is off by no more than a narrow codec
/// can cause. `bfloat16` moves a value by up to 0.2 %.
fn close_rounded(parts: &mut [f64], total: f64) -> Result<(), String> {
    let sum: f64 = parts.iter().sum();
    if !((sum - total).abs() <= 0.01 * total) {
        return Err(format!("parts sum to {sum}, not to {total}"));
    }
    for p in parts {
        *p = (*p * (total / sum)).min(total);
    }
    Ok(())
}
