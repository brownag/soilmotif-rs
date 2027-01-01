//! `read_soilmotif_transition` table function for `plateau_transition` stores.
//!
//! One row per pixel in the required bbox (inclusive on pixel-center coordinates):
//! `y`, `x`, then one DOUBLE column per part. NULL where the profile does not
//! cover the depth. Only tiles that intersect the bbox are read.
#![cfg_attr(not(feature = "extension"), allow(dead_code))]

use std::collections::BTreeMap;

use soilmotif_core::transition::{evaluate, interval_mean, Domain, TransitionError, TransitionRef};
use soilmotif_zarr::{
    DomainSpec, PropertyEntry, PropertyTile, SoilmotifReader, TransitionPixel, TransitionSpec,
};
use zarrs::storage::ReadableStorageTraits;

use crate::zarr_scan::{decode_tile, BoxErr, DecodedTile, Params, Tile};

const F: &str = "read_soilmotif_transition";

fn err(msg: impl std::fmt::Display) -> BoxErr {
    format!("soilmotif: {F}: {msg}").into()
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Want {
    At(f64),
    Mean { a: f64, b: f64, by_mass: bool },
}

impl Want {
    /// Depths are rounded to `f32`, like those in the store. Otherwise an interval
    /// to the exact bottom of a profile, such as 152.4 cm, can end below it.
    fn new(
        z: Option<f64>,
        z_a: Option<f64>,
        z_b: Option<f64>,
        by_mass: bool,
    ) -> Result<Self, BoxErr> {
        let [z, z_a, z_b] = [z, z_a, z_b].map(|z| z.map(|z| f64::from(z as f32)));
        match (z, z_a, z_b) {
            (Some(_), None, None) if by_mass => {
                Err(err("weighting applies to an interval, not to one depth"))
            }
            (Some(z), None, None) => Ok(Self::At(z)),
            (None, a, Some(b)) if a.unwrap_or(0.0) < b => Ok(Self::Mean {
                a: a.unwrap_or(0.0),
                b,
                by_mass,
            }),
            (None, _, Some(_)) => Err(err("z_a must be above z_b")),
            _ => Err(err("give a depth z, or an interval z_a and z_b")),
        }
    }
}

pub(crate) struct Query {
    params: Params,
    spec: TransitionSpec,
    want: Want,
    /// Property of the store with the organic matter to take off the mass.
    organic: Option<(String, TransitionSpec)>,
}

/// `y`, `x`, then the parts. SQL does not tell `Clay` from `clay`.
fn column_names(parts: &[String]) -> Result<Vec<&str>, BoxErr> {
    let mut names = vec!["y", "x"];
    for part in parts {
        if names.iter().any(|n| n.eq_ignore_ascii_case(part)) {
            return Err(err(format!(
                "two result columns would have the name '{part}'"
            )));
        }
        names.push(part);
    }
    Ok(names)
}

/// Rows of one tile as `[y, x, part, ...]`, one after the other.
pub(crate) fn rows<S: ?Sized + ReadableStorageTraits + 'static>(
    r: &SoilmotifReader<S>,
    q: &Query,
    t: &Tile,
) -> Result<Vec<f64>, BoxErr> {
    let tile = decode_tile(r, &q.params, t)?;
    let organic = match &q.organic {
        Some((property, _)) => {
            let [y, x] = [&t.y, &t.x].map(|r| r.start as u64..r.end as u64);
            Some(r.read_property_tile(property, y, x).map_err(err)?)
        }
        None => None,
    };
    tile_rows(
        &tile,
        organic.as_ref(),
        &r.y()[t.y.clone()],
        &r.x()[t.x.clone()],
        q,
    )
}

fn tile_rows(
    tile: &DecodedTile,
    organic: Option<&PropertyTile>,
    y: &[f64],
    x: &[f64],
    q: &Query,
) -> Result<Vec<f64>, BoxErr> {
    let parts = q.spec.parts.len();
    let mut out = Vec::with_capacity(y.len() * x.len() * (parts + 2));
    let mut buffer = TransitionPixel::default();
    let (mut organic_buffer, mut mineral) = (TransitionPixel::default(), Vec::new());
    let mut values = vec![0.0; parts];
    for (iy, &y) in y.iter().enumerate() {
        for (ix, &x_at) in x.iter().enumerate() {
            let at_pixel = |e: &dyn std::fmt::Display| err(format!("pixel (y={y}, x={x_at}): {e}"));
            let pixel = iy * x.len() + ix;
            let profile = q
                .spec
                .pixel(&tile.support, &tile.property, pixel, &mut buffer)
                .map_err(|e| at_pixel(&e))?;
            values.fill(f64::NAN);
            if let Some((profile, density)) = profile {
                match q.want {
                    Want::At(z) => evaluate(&profile, &[z], &mut values),
                    Want::Mean { a, b, by_mass } => {
                        let density = match q.organic.as_ref().zip(organic) {
                            Some(((_, spec), organic)) => {
                                let organic = spec
                                    .pixel(&tile.support, organic, pixel, &mut organic_buffer)
                                    .map_err(|e| at_pixel(&e))?;
                                mineral_density(&profile, density, organic, &mut mineral)
                                    .map_err(|e| at_pixel(&format!("{e:?}")))?;
                                Some(mineral.as_slice())
                            }
                            None => by_mass.then_some(density),
                        };
                        interval_mean(&profile, &[a], &[b], density, &mut values)
                    }
                }
                .map_err(|e| at_pixel(&format!("{e:?}")))?;
            }
            out.extend([y, x_at]);
            out.extend_from_slice(&values);
        }
    }
    Ok(out)
}

/// The property with the organic matter, which only mineral mass needs.
fn organic_property(
    weighting: &str,
    name: Option<String>,
    properties: &BTreeMap<String, PropertyEntry>,
) -> Result<Option<(String, TransitionSpec)>, BoxErr> {
    if weighting != "mineral" {
        return match name {
            Some(_) => Err(err("organic_matter applies only to weighting 'mineral'")),
            None => Ok(None),
        };
    }
    let name = name.unwrap_or_else(|| "om".into());
    let Some(PropertyEntry::Transition(spec)) = properties.get(&name) else {
        return Err(err(format!(
            "weighting 'mineral' needs organic matter, and the store has no property '{name}'"
        )));
    };
    // The upper limit tells whether values are percent or fractions.
    if ![100.0, 1.0]
        .map(|high| DomainSpec::Bounded { low: 0.0, high })
        .contains(&spec.domain)
    {
        return Err(err(format!(
            "organic matter '{name}' needs limits 0 to 100 (percent) or 0 to 1"
        )));
    }
    Ok(Some((name, spec.clone())))
}

/// Fine-earth density of each horizon, less its mean share of organic matter.
/// NaN where the horizon has no organic matter value.
fn mineral_density(
    profile: &TransitionRef<'_>,
    fine_earth: &[f64],
    organic: Option<(TransitionRef<'_>, &[f64])>,
    out: &mut Vec<f64>,
) -> Result<(), TransitionError> {
    out.clear();
    out.resize(fine_earth.len(), f64::NAN);
    if let Some((organic, _)) = organic {
        interval_mean(&organic, profile.top, profile.bottom, None, out)?;
        let Domain::Bounded { high, .. } = organic.domain else {
            return Err(TransitionError::InvalidDomain);
        };
        for (v, fine_earth) in out.iter_mut().zip(fine_earth) {
            // `clamp` keeps NaN, `max` would turn it into 0.
            *v = fine_earth * (1.0 - *v / high).clamp(0.0, 1.0);
        }
    }
    Ok(())
}

#[cfg(feature = "extension")]
pub fn register(con: &duckdb::Connection) -> Result<(), Box<dyn std::error::Error>> {
    vtab::register(con)
}

#[cfg(feature = "extension")]
mod vtab {
    use std::sync::Mutex;

    use duckdb::core::{DataChunkHandle, LogicalTypeHandle, LogicalTypeId};
    use duckdb::vtab::{BindInfo, InitInfo, TableFunctionInfo, VTab};
    use soilmotif_zarr::{EncodingKind, PropertyEntry};

    use super::{column_names, err, organic_property, Query, Want, F};
    use crate::zarr_scan::vtab::{f64_param, str_param};
    use crate::zarr_scan::{BoxErr, Params, Source, Tile};

    /// Errors of the shared scan code name the other table function.
    fn relabel(e: BoxErr) -> BoxErr {
        e.to_string().replacen("read_soilmotif_zarr", F, 1).into()
    }

    pub struct Bind {
        query: Query,
        source: Source,
        tiles: Vec<Tile>,
    }

    #[derive(Default)]
    pub struct Cursor {
        next_tile: usize,
        rows: Vec<f64>,
        next_value: usize,
    }

    pub struct ReadSoilmotifTransition;

    fn bind(b: &BindInfo) -> Result<Bind, BoxErr> {
        let need = |n: &str| {
            f64_param(b, n)?.ok_or_else(|| err(format!("missing required parameter {n}")))
        };
        let (y_min, y_max) = (need("y_min")?, need("y_max")?);
        let (x_min, x_max) = (need("x_min")?, need("x_max")?);
        if y_min > y_max || x_min > x_max {
            return Err(err("bbox requires y_min <= y_max and x_min <= x_max"));
        }
        let weighting = str_param(b, "weighting", "depth");
        if !["depth", "fine_earth", "mineral"].contains(&weighting.as_str()) {
            return Err(err(format!(
                "unknown weighting '{weighting}' (depth|fine_earth|mineral)"
            )));
        }
        let by_mass = weighting != "depth";
        let want = Want::new(
            f64_param(b, "z")?,
            f64_param(b, "z_a")?,
            f64_param(b, "z_b")?,
            by_mass,
        )?;
        let property = str_param(b, "property", "");
        let params = Params {
            depth: true,
            property: property.clone(),
            a: 0.0,
            b: 0.0,
            y_min,
            y_max,
            x_min,
            x_max,
        };
        let source = Source::open(&b.get_parameter(0).to_string())?;
        let (metadata, has_mass, tiles) = source.overview(&params)?;
        if metadata.encoding != EncodingKind::PlateauTransition {
            return Err(err("only encoding plateau_transition is supported"));
        }
        let Some(PropertyEntry::Transition(spec)) = metadata.properties.get(&property) else {
            let names: Vec<_> = metadata.properties.keys().map(String::as_str).collect();
            return Err(err(format!(
                "unknown property '{property}' (store holds {})",
                names.join(", ")
            )));
        };
        if by_mass && metadata.max_horizons > 1 && !has_mass {
            return Err(err("store lacks boundary_m, needed for weighting by mass"));
        }
        let spec = spec.clone();
        let organic = b
            .get_named_parameter("organic_matter")
            .filter(|v| !v.is_null())
            .map(|v| v.to_string());
        let organic = organic_property(&weighting, organic, &metadata.properties)?;
        for name in column_names(&spec.parts)? {
            b.add_result_column(name, LogicalTypeId::Double.into());
        }
        Ok(Bind {
            query: Query {
                params,
                spec,
                want,
                organic,
            },
            source,
            tiles,
        })
    }

    impl VTab for ReadSoilmotifTransition {
        type InitData = Mutex<Cursor>;
        type BindData = Bind;

        fn bind(b: &BindInfo) -> Result<Bind, BoxErr> {
            bind(b).map_err(relabel)
        }

        fn init(i: &InitInfo) -> Result<Self::InitData, BoxErr> {
            i.set_max_threads(1);
            Ok(Mutex::default())
        }

        fn func(f: &TableFunctionInfo<Self>, out: &mut DataChunkHandle) -> Result<(), BoxErr> {
            let bind = f.get_bind_data();
            let mut cursor = f.get_init_data().lock().map_err(|_| err("poisoned lock"))?;
            let width = bind.query.spec.parts.len() + 2;
            let mut columns: Vec<_> = (0..width).map(|c| out.flat_vector(c)).collect();
            let capacity = columns[0].capacity();
            let mut n = 0;
            while n < capacity {
                if cursor.next_value == cursor.rows.len() {
                    let Some(tile) = bind.tiles.get(cursor.next_tile) else {
                        break;
                    };
                    cursor.rows = bind
                        .source
                        .transition_rows(&bind.query, tile)
                        .map_err(relabel)?;
                    cursor.next_value = 0;
                    cursor.next_tile += 1;
                    continue;
                }
                let row = &cursor.rows[cursor.next_value..cursor.next_value + width];
                for (column, &value) in columns.iter_mut().zip(row) {
                    if value.is_nan() {
                        column.set_null(n);
                    } else {
                        // SAFETY: every column is a DOUBLE vector and n < capacity.
                        unsafe { column.as_mut_slice::<f64>()[n] = value };
                    }
                }
                cursor.next_value += width;
                n += 1;
            }
            out.set_len(n);
            Ok(())
        }

        fn parameters() -> Option<Vec<LogicalTypeHandle>> {
            Some(vec![LogicalTypeId::Varchar.into()])
        }

        fn named_parameters() -> Option<Vec<(String, LogicalTypeHandle)>> {
            let text =
                ["property", "weighting", "organic_matter"].map(|n| (n, LogicalTypeId::Varchar));
            let number = ["z", "z_a", "z_b", "y_min", "y_max", "x_min", "x_max"]
                .map(|n| (n, LogicalTypeId::Double));
            Some(
                text.into_iter()
                    .chain(number)
                    .map(|(n, t)| (n.to_string(), t.into()))
                    .collect(),
            )
        }
    }

    pub(super) fn register(con: &duckdb::Connection) -> Result<(), Box<dyn std::error::Error>> {
        con.register_table_function::<ReadSoilmotifTransition>(F)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use soilmotif_core::transition::Scale;
    use soilmotif_zarr::{ScaleKind, SupportTile, WidthSource};

    use super::*;

    /// Two pixels to 152.4 cm, the second without data.
    fn rows_for(want: Want) -> Vec<f64> {
        let arrays = ["om", "upper", "lower"].map(String::from);
        let bottom = vec![152.4_f32; 2];
        let tile = DecodedTile {
            support: SupportTile {
                ny: 1,
                nx: 2,
                m_max: bottom.clone(),
                z_max: bottom,
                boundary_m: None,
                boundary_z: None,
            },
            property: PropertyTile {
                n_horizons: 1,
                ny: 1,
                nx: 2,
                arrays: BTreeMap::from([
                    (arrays[0].clone(), vec![2.5, f32::NAN]),
                    (arrays[1].clone(), vec![0.0; 2]),
                    (arrays[2].clone(), vec![0.0; 2]),
                ]),
            },
        };
        let query = Query {
            params: Params {
                depth: true,
                property: "om".into(),
                a: 0.0,
                b: 0.0,
                y_min: 45.0,
                y_max: 45.0,
                x_min: -120.0,
                x_max: -119.0,
            },
            spec: TransitionSpec {
                units: "percent".into(),
                parts: vec!["om".into()],
                domain: DomainSpec::Bounded {
                    low: 0.0,
                    high: 100.0,
                },
                scale: ScaleKind::Original,
                width_source: WidthSource::Assumed,
                replacement: None,
                arrays: arrays.to_vec(),
            },
            want,
            organic: None,
        };
        tile_rows(&tile, None, &[45.0], &[-120.0, -119.0], &query).unwrap()
    }

    #[test]
    fn a_profile_covers_its_own_bottom() {
        let at = Want::new(Some(152.4), None, None, false).unwrap();
        let mean = Want::new(None, Some(100.0), Some(152.4), false).unwrap();
        let all = Want::new(None, None, Some(152.4), true).unwrap();
        for want in [at, mean, all] {
            let rows = rows_for(want);
            assert_eq!(rows[..3], [45.0, -120.0, 2.5], "{want:?}");
            assert!(rows[3..5] == [45.0, -119.0] && rows[5].is_nan());
        }
        assert!(rows_for(Want::At(152.5))[2].is_nan());
    }

    #[test]
    fn mineral_mass_is_fine_earth_without_organic_matter() {
        let profile = |plateau, high| TransitionRef {
            top: &[0.0, 10.0],
            bottom: &[10.0, 30.0],
            plateau,
            upper: &[0.0; 2],
            lower: &[0.0; 2],
            parts: 1,
            domain: Domain::Bounded { low: 0.0, high },
            scale: Scale::Original,
        };
        let texture = profile(&[20.0, 30.0], 100.0);
        let mut out = Vec::new();
        for (om, high) in &[([60.0, 2.0], 100.0), ([0.6, 0.02], 1.0)] {
            let organic = Some((profile(om, *high), &[][..]));
            mineral_density(&texture, &[0.5, 1.5], organic, &mut out).unwrap();
            assert!((out[0] - 0.2).abs() < 1e-12 && (out[1] - 1.47).abs() < 1e-12);
        }
        mineral_density(&texture, &[0.5, 1.5], None, &mut out).unwrap();
        assert!(out.len() == 2 && out.iter().all(|d| d.is_nan()));
    }

    #[test]
    fn only_mineral_mass_takes_an_organic_matter_property() {
        let entry = |low, high| {
            PropertyEntry::Transition(TransitionSpec {
                units: String::new(),
                parts: vec!["om".into()],
                domain: DomainSpec::Bounded { low, high },
                scale: ScaleKind::Original,
                width_source: WidthSource::Assumed,
                replacement: None,
                arrays: vec![],
            })
        };
        let store = BTreeMap::from([
            ("om".to_string(), entry(0.0, 100.0)),
            ("share".to_string(), entry(0.0, 1.0)),
            ("ph".to_string(), entry(0.0, 14.0)),
        ]);
        let find = |weighting, name: Option<&str>| {
            organic_property(weighting, name.map(String::from), &store)
                .map(|found| found.map(|(name, _)| name))
                .map_err(|e| e.to_string())
        };
        assert_eq!(find("mineral", None), Ok(Some("om".into())));
        assert_eq!(find("mineral", Some("share")), Ok(Some("share".into())));
        assert_eq!(find("fine_earth", None), Ok(None));
        for (weighting, name, message) in [
            ("mineral", "ph", "needs limits"),
            ("mineral", "humus", "no property 'humus'"),
            ("fine_earth", "om", "only to weighting 'mineral'"),
            ("depth", "om", "only to weighting 'mineral'"),
        ] {
            assert!(find(weighting, Some(name)).unwrap_err().contains(message));
        }
    }

    #[test]
    fn result_columns_have_different_names() {
        let names = |parts: [&str; 2]| {
            let parts = parts.map(String::from);
            column_names(&parts)
                .map(|n| n.join(","))
                .map_err(|e| e.to_string())
        };
        assert_eq!(names(["sand", "clay"]).unwrap(), "y,x,sand,clay");
        assert!(names(["sand", "Y"]).unwrap_err().contains("'Y'"));
        assert!(names(["sand", "Sand"]).is_err());
    }

    #[test]
    fn a_query_is_one_depth_or_one_interval() {
        let bad = |z, a, b, by_mass| Want::new(z, a, b, by_mass).unwrap_err().to_string();
        assert!(bad(None, None, None, false).contains("give a depth z"));
        assert!(bad(Some(1.0), None, Some(2.0), false).contains("give a depth z"));
        assert!(bad(None, Some(30.0), Some(30.0), false).contains("above z_b"));
        assert!(bad(Some(1.0), None, None, true).contains("weighting"));
    }
}
