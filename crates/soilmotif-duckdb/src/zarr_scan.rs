//! `read_soilmotif_zarr` table function.
//!
//! Contract: see planning/tasks/12.1.1.todo.md. Required bbox
//! (`y_min`, `y_max`, `x_min`, `x_max`, inclusive on pixel-centre coordinates); an empty
//! intersection yields zero rows. Only subchunk tiles that can intersect the bbox are read.
//!
//! Output units: `soc_stock_mg_ha` Mg C/ha, `fine_earth_mass_g_cm2` g/cm2, `equiv_depth_cm` cm.
#![cfg_attr(not(feature = "extension"), allow(dead_code))]

use std::sync::Arc;

use soilmotif_core::integrate::{stock_mass_space, IntegrationError};
use soilmotif_core::mapping::{depth_to_mass, mass_to_depth};
use soilmotif_core::QuadCoeffs;
use soilmotif_zarr::{EncodingKind, PropertyEntry, PropertyTile, SoilmotifReader, SupportTile};
use zarrs::array::ArrayShardedExt;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::ReadableStorageTraits;
use zarrs_http::HTTPStore;

type BoxErr = Box<dyn std::error::Error>;

fn err(msg: impl std::fmt::Display) -> BoxErr {
    format!("soilmotif: read_soilmotif_zarr: {msg}").into()
}

/// Bound named parameters.
#[derive(Debug, Clone)]
pub struct Params {
    /// `true` for `mode = 'depth'` (interval is `[a, b]` cm), else mass `[a, b]` g/cm2.
    pub depth: bool,
    pub property: String,
    pub a: f64,
    pub b: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub x_min: f64,
    pub x_max: f64,
}

/// Pixel index ranges of one tile, already clipped to the bbox.
#[derive(Debug, Clone)]
pub struct Tile {
    pub y: std::ops::Range<usize>,
    pub x: std::ops::Range<usize>,
}

/// One output row; `vals` is `None` for nodata (NULL stock, mass and depth).
pub struct Row {
    pub y: f64,
    pub x: f64,
    pub vals: Option<[f64; 3]>,
}

/// Contiguous index range of `coords` inside `[lo, hi]`, restricted to `window`.
fn axis_range(
    coords: &[f64],
    window: std::ops::Range<usize>,
    lo: f64,
    hi: f64,
) -> Option<std::ops::Range<usize>> {
    let mut first = None;
    let mut last = 0;
    for i in window {
        if coords[i] >= lo && coords[i] <= hi {
            first.get_or_insert(i);
            last = i;
        }
    }
    first.map(|f| f..last + 1)
}

/// Validate the store against the contract and list the tiles that intersect the bbox.
#[doc(hidden)]
pub fn plan<S: ?Sized + ReadableStorageTraits + 'static>(
    r: &SoilmotifReader<S>,
    p: &Params,
) -> Result<Vec<Tile>, BoxErr> {
    let md = r.metadata();
    if md.encoding != EncodingKind::PiecewiseQuadMassSpace {
        return Err(err("only encoding piecewise_quad_mass_space is supported"));
    }
    let Some(PropertyEntry::Scalar(spec)) = md.properties.get(&p.property) else {
        return Err(err(format!("unknown scalar property '{}'", p.property)));
    };
    for name in &spec.arrays {
        if r.array(name).is_none() {
            return Err(err(format!("store lacks {name}")));
        }
    }
    if md.max_horizons > 1 {
        if !r.has_boundary_m() {
            return Err(err("store lacks boundary_m"));
        }
        if !r.has_boundary_z() {
            return Err(err("store lacks boundary_z"));
        }
    }
    let shape = r
        .array("z_max")
        .and_then(|a| {
            a.subchunk_shape()
                .map(|s| s.iter().map(|n| n.get()).collect::<Vec<_>>())
        })
        .filter(|s| s.len() == 2)
        .ok_or_else(|| err("z_max has no 2D subchunk grid"))?;
    let (ch_y, ch_x) = (shape[0] as usize, shape[1] as usize);
    let (ny, nx) = r.shape_yx();
    let mut tiles = Vec::new();
    for y0 in (0..ny).step_by(ch_y) {
        let Some(yr) = axis_range(r.y(), y0..(y0 + ch_y).min(ny), p.y_min, p.y_max) else {
            continue;
        };
        for x0 in (0..nx).step_by(ch_x) {
            if let Some(xr) = axis_range(r.x(), x0..(x0 + ch_x).min(nx), p.x_min, p.x_max) {
                tiles.push(Tile {
                    y: yr.clone(),
                    x: xr,
                });
            }
        }
    }
    Ok(tiles)
}

/// A tile after support and property arrays have been read from storage.
#[doc(hidden)]
pub struct DecodedTile {
    support: SupportTile,
    property: PropertyTile,
}

/// Read support and property arrays for one tile without doing per-pixel math.
#[doc(hidden)]
pub fn decode_tile<S: ?Sized + ReadableStorageTraits + 'static>(
    r: &SoilmotifReader<S>,
    p: &Params,
    t: &Tile,
) -> Result<DecodedTile, BoxErr> {
    let (yr, xr) = (
        t.y.start as u64..t.y.end as u64,
        t.x.start as u64..t.x.end as u64,
    );
    let support = r.read_support_tile(yr.clone(), xr.clone()).map_err(err)?;
    let property = r.read_property_tile(&p.property, yr, xr).map_err(err)?;
    Ok(DecodedTile { support, property })
}

/// Compute the rows for a tile whose arrays have already been decoded.
#[doc(hidden)]
pub fn compute_tile<S: ?Sized + ReadableStorageTraits + 'static>(
    r: &SoilmotifReader<S>,
    p: &Params,
    t: &Tile,
    decoded: &DecodedTile,
    out: &mut Vec<Row>,
) -> Result<(), BoxErr> {
    let sup = &decoded.support;
    let prop = &decoded.property;
    let Some(PropertyEntry::Scalar(spec)) = r.metadata().properties.get(&p.property) else {
        return Err(err("property is not scalar"));
    };
    let nh = r.n_horizons();
    let planes: Vec<[&[f32]; 3]> = (0..nh)
        .map(|h| {
            let g = |i: usize| prop.horizon_slice(&spec.arrays[i], h).unwrap_or(&[]);
            [g(0), g(1), g(2)]
        })
        .collect();
    let (ny, nx) = (sup.ny, sup.nx);
    let npix = ny * nx;
    let mut segs = vec![QuadCoeffs::default(); nh];
    let mut bm = vec![0.0f32; nh + 1];
    let mut bz = vec![0.0f32; nh + 1];
    let mut scratch = PixelScratch::new(nh);
    out.clear();
    for iy in 0..ny {
        for ix in 0..nx {
            let q = iy * nx + ix;
            let (y, x) = (r.y()[t.y.start + iy], r.x()[t.x.start + ix]);
            let (m_max, z_max) = (sup.m_max[q], sup.z_max[q]);
            let mut vals = None;
            if m_max.is_finite() && z_max.is_finite() {
                for h in 0..nh {
                    segs[h] = QuadCoeffs {
                        c0: planes[h][0][q],
                        c1: planes[h][1][q],
                        c2: planes[h][2][q],
                    };
                    if h + 1 < nh {
                        bm[h + 1] = sup.boundary_m.as_ref().map_or(0.0, |b| b[h * npix + q]);
                        bz[h + 1] = sup.boundary_z.as_ref().map_or(0.0, |b| b[h * npix + q]);
                    }
                }
                bm[nh] = m_max;
                bz[nh] = z_max;
                vals = pixel(p, &segs, &bm, &bz, &mut scratch)
                    .map_err(|e| err(format!("pixel (y={y}, x={x}): {e}")))?;
            }
            out.push(Row { y, x, vals });
        }
    }
    Ok(())
}

/// Read one tile and compute its rows.
fn read_tile<S: ?Sized + ReadableStorageTraits + 'static>(
    r: &SoilmotifReader<S>,
    p: &Params,
    t: &Tile,
    out: &mut Vec<Row>,
) -> Result<(), BoxErr> {
    let decoded = decode_tile(r, p, t)?;
    compute_tile(r, p, t, &decoded, out)
}

/// Reusable per-tile working buffers for [`pixel`], sized once for `nh` horizons.
#[doc(hidden)]
pub struct PixelScratch {
    dm: Vec<f64>,
    bounds_z: Vec<(f64, f64)>,
}

impl PixelScratch {
    /// Allocate scratch for `nh` horizons.
    #[doc(hidden)]
    pub fn new(nh: usize) -> Self {
        Self {
            dm: Vec::with_capacity(nh),
            bounds_z: Vec::with_capacity(nh),
        }
    }
}

/// Stock, integrated mass and equivalent depth of one pixel; `None` when non-finite (nodata).
#[doc(hidden)]
pub fn pixel(
    p: &Params,
    segs: &[QuadCoeffs],
    bm: &[f32],
    bz: &[f32],
    scratch: &mut PixelScratch,
) -> Result<Option<[f64; 3]>, String> {
    if bm.iter().chain(bz).any(|v| !v.is_finite()) {
        return Ok(None);
    }
    scratch.dm.clear();
    scratch
        .dm
        .extend(bm.windows(2).map(|w| f64::from(w[1]) - f64::from(w[0])));
    scratch.bounds_z.clear();
    scratch
        .bounds_z
        .extend(bz.windows(2).map(|w| (f64::from(w[0]), f64::from(w[1]))));
    let dm = &scratch.dm;
    let bounds_z = &scratch.bounds_z;
    let (ma, mb) = if p.depth {
        let map = |z| depth_to_mass(z, bounds_z, dm).map_err(|e| format!("{e:?}"));
        (map(p.a)?, map(p.b)?)
    } else {
        (p.a, p.b)
    };
    let stock = match stock_mass_space(segs, bm, ma, mb) {
        Ok(v) => v,
        Err(IntegrationError::NonFiniteInput) => return Ok(None),
        Err(e) => return Err(format!("{e:?}")),
    };
    let upper = mb.min(f64::from(bm[bm.len() - 1])).max(0.0);
    let mass = (upper - ma.max(0.0)).max(0.0);
    let depth = mass_to_depth(upper, bounds_z, dm, 0.0).map_err(|e| format!("{e:?}"))?;
    Ok(Some([stock, mass, depth]))
}

/// Store opened over one of the two transports.
pub enum Source {
    Fs(SoilmotifReader<FilesystemStore>),
    Http(SoilmotifReader<HTTPStore>),
}

impl Source {
    pub fn open(path: &str) -> Result<Self, BoxErr> {
        if path.starts_with("http://") || path.starts_with("https://") {
            let store = HTTPStore::new(path).map_err(|e| err(format!("open {path}: {e}")))?;
            Ok(Self::Http(
                SoilmotifReader::open(Arc::new(store))
                    .map_err(|e| err(format!("open {path}: {e}")))?,
            ))
        } else {
            let store = FilesystemStore::new(path).map_err(|e| err(format!("open {path}: {e}")))?;
            Ok(Self::Fs(
                SoilmotifReader::open(Arc::new(store))
                    .map_err(|e| err(format!("open {path}: {e}")))?,
            ))
        }
    }

    pub fn plan(&self, p: &Params) -> Result<Vec<Tile>, BoxErr> {
        match self {
            Self::Fs(r) => plan(r, p),
            Self::Http(r) => plan(r, p),
        }
    }

    pub fn read_tile(&self, p: &Params, t: &Tile, out: &mut Vec<Row>) -> Result<(), BoxErr> {
        match self {
            Self::Fs(r) => read_tile(r, p, t, out),
            Self::Http(r) => read_tile(r, p, t, out),
        }
    }

    #[doc(hidden)]
    pub fn decode_tile(&self, p: &Params, t: &Tile) -> Result<DecodedTile, BoxErr> {
        match self {
            Self::Fs(r) => decode_tile(r, p, t),
            Self::Http(r) => decode_tile(r, p, t),
        }
    }

    #[doc(hidden)]
    pub fn compute_tile(
        &self,
        p: &Params,
        t: &Tile,
        decoded: &DecodedTile,
        out: &mut Vec<Row>,
    ) -> Result<(), BoxErr> {
        match self {
            Self::Fs(r) => compute_tile(r, p, t, decoded, out),
            Self::Http(r) => compute_tile(r, p, t, decoded, out),
        }
    }
}

#[cfg(feature = "extension")]
mod vtab {
    use std::sync::Mutex;

    use duckdb::core::{DataChunkHandle, LogicalTypeHandle, LogicalTypeId};
    use duckdb::vtab::{BindInfo, InitInfo, TableFunctionInfo, VTab};

    use super::*;

    pub struct Bind {
        params: Params,
        source: Source,
        tiles: Vec<Tile>,
    }

    /// Streaming cursor: one tile buffered at a time.
    pub struct Init {
        state: Mutex<(usize, Vec<Row>, usize)>, // (next tile, rows of current tile, row cursor)
    }

    pub struct ReadSoilmotifZarr;

    fn f64_param(b: &BindInfo, name: &str) -> Result<Option<f64>, BoxErr> {
        match b.get_named_parameter(name) {
            Some(v) if !v.is_null() => {
                let d = v.to_double();
                if d.is_finite() {
                    Ok(Some(d))
                } else {
                    Err(err(format!("{name} must be finite")))
                }
            }
            _ => Ok(None),
        }
    }

    fn str_param(b: &BindInfo, name: &str, default: &str) -> String {
        match b.get_named_parameter(name) {
            Some(v) if !v.is_null() => v.to_string(),
            _ => default.to_string(),
        }
    }

    impl VTab for ReadSoilmotifZarr {
        type InitData = Init;
        type BindData = Bind;

        fn bind(b: &BindInfo) -> Result<Bind, BoxErr> {
            let path = b.get_parameter(0).to_string();
            let need = |n: &str| {
                f64_param(b, n)?.ok_or_else(|| err(format!("missing required parameter {n}")))
            };
            let (y_min, y_max) = (need("y_min")?, need("y_max")?);
            let (x_min, x_max) = (need("x_min")?, need("x_max")?);
            if y_min > y_max || x_min > x_max {
                return Err(err("bbox requires y_min <= y_max and x_min <= x_max"));
            }
            let depth = match str_param(b, "mode", "esm").as_str() {
                "esm" => false,
                "depth" => true,
                m => return Err(err(format!("unknown mode '{m}' (esm|depth)"))),
            };
            let (a, bb) = if depth {
                (f64_param(b, "z_a")?.unwrap_or(0.0), need("z_b")?)
            } else {
                (f64_param(b, "m_a")?.unwrap_or(0.0), need("m_b")?)
            };
            if a > bb {
                return Err(err("interval start must be <= end"));
            }
            let params = Params {
                depth,
                property: str_param(b, "property", "soc"),
                a,
                b: bb,
                y_min,
                y_max,
                x_min,
                x_max,
            };
            let source = Source::open(&path)?;
            let tiles = source.plan(&params)?;
            for (name, ty) in [
                ("y", LogicalTypeId::Double),
                ("x", LogicalTypeId::Double),
                ("soc_stock_mg_ha", LogicalTypeId::Double),
                ("fine_earth_mass_g_cm2", LogicalTypeId::Double),
                ("equiv_depth_cm", LogicalTypeId::Double),
            ] {
                b.add_result_column(name, LogicalTypeHandle::from(ty));
            }
            Ok(Bind {
                params,
                source,
                tiles,
            })
        }

        fn init(i: &InitInfo) -> Result<Init, BoxErr> {
            i.set_max_threads(1);
            Ok(Init {
                state: Mutex::new((0, Vec::new(), 0)),
            })
        }

        fn func(f: &TableFunctionInfo<Self>, out: &mut DataChunkHandle) -> Result<(), BoxErr> {
            let (bind, init) = (f.get_bind_data(), f.get_init_data());
            let mut st = init.state.lock().map_err(|_| err("poisoned lock"))?;
            let cap = out.flat_vector(0).capacity();
            let mut n = 0;
            let mut cols: Vec<_> = (0..5).map(|c| out.flat_vector(c)).collect();
            while n < cap {
                if st.2 >= st.1.len() {
                    if st.0 >= bind.tiles.len() {
                        break;
                    }
                    let tile = &bind.tiles[st.0];
                    bind.source.read_tile(&bind.params, tile, &mut st.1)?;
                    st.0 += 1;
                    st.2 = 0;
                    continue;
                }
                let row = &st.1[st.2];
                // SAFETY: columns 0..5 are DOUBLE vectors of capacity `cap`; n < cap.
                unsafe {
                    cols[0].as_mut_slice::<f64>()[n] = row.y;
                    cols[1].as_mut_slice::<f64>()[n] = row.x;
                }
                match row.vals {
                    Some(v) => {
                        for (k, val) in v.iter().enumerate() {
                            unsafe { cols[2 + k].as_mut_slice::<f64>()[n] = *val };
                        }
                    }
                    None => (0..3).for_each(|k| cols[2 + k].set_null(n)),
                }
                st.2 += 1;
                n += 1;
            }
            out.set_len(n);
            Ok(())
        }

        fn parameters() -> Option<Vec<LogicalTypeHandle>> {
            Some(vec![LogicalTypeHandle::from(LogicalTypeId::Varchar)])
        }

        fn named_parameters() -> Option<Vec<(String, LogicalTypeHandle)>> {
            let d = || LogicalTypeHandle::from(LogicalTypeId::Double);
            let s = || LogicalTypeHandle::from(LogicalTypeId::Varchar);
            Some(vec![
                ("mode".into(), s()),
                ("property".into(), s()),
                ("m_a".into(), d()),
                ("m_b".into(), d()),
                ("z_a".into(), d()),
                ("z_b".into(), d()),
                ("y_min".into(), d()),
                ("y_max".into(), d()),
                ("x_min".into(), d()),
                ("x_max".into(), d()),
            ])
        }
    }
}

#[cfg(feature = "extension")]
pub fn register(con: &duckdb::Connection) -> Result<(), Box<dyn std::error::Error>> {
    con.register_table_function::<vtab::ReadSoilmotifZarr>("read_soilmotif_zarr")?;
    Ok(())
}
