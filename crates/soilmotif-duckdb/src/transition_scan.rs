//! `read_soilmotif_transition` table function for `plateau_transition` stores.
//!
//! One row per pixel in the required bbox (inclusive on pixel-center coordinates):
//! `y`, `x`, then one DOUBLE column per part. NULL where the profile does not
//! cover the depth. Only tiles that intersect the bbox are read.
#![cfg(feature = "extension")]

use std::sync::Mutex;

use duckdb::core::{DataChunkHandle, LogicalTypeHandle, LogicalTypeId};
use duckdb::vtab::{BindInfo, InitInfo, TableFunctionInfo, VTab};
use soilmotif_core::transition::{evaluate, interval_mean};
use soilmotif_zarr::{
    EncodingKind, PropertyEntry, SoilmotifReader, TransitionPixel, TransitionSpec,
};
use zarrs::storage::ReadableStorageTraits;

use crate::zarr_scan::vtab::{f64_param, str_param};
use crate::zarr_scan::{decode_tile, BoxErr, Params, Source, Tile};

const F: &str = "read_soilmotif_transition";

fn err(msg: impl std::fmt::Display) -> BoxErr {
    format!("soilmotif: {F}: {msg}").into()
}

/// Errors of the shared scan code name the other table function.
fn relabel(e: BoxErr) -> BoxErr {
    e.to_string().replacen("read_soilmotif_zarr", F, 1).into()
}

enum Want {
    At(f64),
    Mean { a: f64, b: f64, by_mass: bool },
}

pub(crate) struct Query {
    params: Params,
    spec: TransitionSpec,
    want: Want,
}

/// Rows of one tile as `[y, x, part, ...]`, one after the other.
pub(crate) fn rows<S: ?Sized + ReadableStorageTraits + 'static>(
    r: &SoilmotifReader<S>,
    q: &Query,
    t: &Tile,
) -> Result<Vec<f64>, BoxErr> {
    let tile = decode_tile(r, &q.params, t)?;
    let parts = q.spec.parts.len();
    let mut out = Vec::with_capacity(t.y.len() * t.x.len() * (parts + 2));
    let mut buffer = TransitionPixel::default();
    let mut values = vec![0.0; parts];
    for (iy, &y) in r.y()[t.y.clone()].iter().enumerate() {
        for (ix, &x) in r.x()[t.x.clone()].iter().enumerate() {
            let at_pixel = |e: &dyn std::fmt::Display| err(format!("pixel (y={y}, x={x}): {e}"));
            let pixel = iy * t.x.len() + ix;
            let profile = q
                .spec
                .pixel(&tile.support, &tile.property, pixel, &mut buffer)
                .map_err(|e| at_pixel(&e))?;
            values.fill(f64::NAN);
            if let Some((profile, density)) = profile {
                match q.want {
                    Want::At(z) => evaluate(&profile, &[z], &mut values),
                    Want::Mean { a, b, by_mass } => {
                        let density = by_mass.then_some(density);
                        interval_mean(&profile, &[a], &[b], density, &mut values)
                    }
                }
                .map_err(|e| at_pixel(&format!("{e:?}")))?;
            }
            out.extend([y, x]);
            out.extend_from_slice(&values);
        }
    }
    Ok(out)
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
    let need =
        |n: &str| f64_param(b, n)?.ok_or_else(|| err(format!("missing required parameter {n}")));
    let (y_min, y_max) = (need("y_min")?, need("y_max")?);
    let (x_min, x_max) = (need("x_min")?, need("x_max")?);
    if y_min > y_max || x_min > x_max {
        return Err(err("bbox requires y_min <= y_max and x_min <= x_max"));
    }
    let by_mass = match str_param(b, "weighting", "depth").as_str() {
        "depth" => false,
        "fine_earth" => true,
        w => return Err(err(format!("unknown weighting '{w}' (depth|fine_earth)"))),
    };
    let want = match (
        f64_param(b, "z")?,
        f64_param(b, "z_a")?,
        f64_param(b, "z_b")?,
    ) {
        (Some(_), None, None) if by_mass => {
            return Err(err("weighting applies to an interval, not to one depth"))
        }
        (Some(z), None, None) => Want::At(z),
        (None, a, Some(z_b)) if a.unwrap_or(0.0) < z_b => Want::Mean {
            a: a.unwrap_or(0.0),
            b: z_b,
            by_mass,
        },
        (None, _, Some(_)) => return Err(err("z_a must be above z_b")),
        _ => return Err(err("give a depth z, or an interval z_a and z_b")),
    };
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
    for name in ["y", "x"]
        .into_iter()
        .chain(spec.parts.iter().map(String::as_str))
    {
        b.add_result_column(name, LogicalTypeId::Double.into());
    }
    Ok(Bind {
        query: Query { params, spec, want },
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
        let text = ["property", "weighting"].map(|n| (n, LogicalTypeId::Varchar));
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

pub fn register(con: &duckdb::Connection) -> Result<(), Box<dyn std::error::Error>> {
    con.register_table_function::<ReadSoilmotifTransition>(F)?;
    Ok(())
}
