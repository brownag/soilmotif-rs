//! `read_soilmotif_zarr` table function.
//!
//! Required bbox
//! (`y_min`, `y_max`, `x_min`, `x_max`, inclusive on pixel-centre coordinates); an empty
//! intersection yields zero rows. Only subchunk tiles that can intersect the bbox are read.
//!
//! Output units: `soc_stock_mg_ha` Mg C/ha, `fine_earth_mass_g_cm2` g/cm2, `equiv_depth_cm` cm.
#![cfg_attr(not(feature = "extension"), allow(dead_code))]

use std::sync::Arc;

use soilmotif_core::integrate::{stock_mass_space, IntegrationError};
use soilmotif_core::mapping::{depth_to_mass, mass_to_depth};
use soilmotif_core::QuadCoeffs;
#[cfg(feature = "simd")]
use soilmotif_simd::{
    mapping::{depth_to_mass_batch, mass_to_depth_batch, ProfileSoa},
    spline::{stock_batch, SplineSoa},
    MAX_H,
};
#[cfg(feature = "extension")]
use soilmotif_zarr::SoilmotifMetadata;
use soilmotif_zarr::{EncodingKind, PropertyEntry, PropertyTile, SoilmotifReader, SupportTile};
use zarrs::array::ArrayShardedExt;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::ReadableStorageTraits;
use zarrs_http::HTTPStore;

pub(crate) type BoxErr = Box<dyn std::error::Error>;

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

/// Index ranges of `coords` inside `[lo, hi]`, restricted to `window`. Sorted
/// coordinates give at most one.
fn axis_ranges(
    coords: &[f64],
    window: std::ops::Range<usize>,
    lo: f64,
    hi: f64,
) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    for i in window.filter(|&i| coords[i] >= lo && coords[i] <= hi) {
        match out.last_mut() {
            Some(last) if last.end == i => last.end += 1,
            _ => out.push(i..i + 1),
        }
    }
    out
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
    tiles(r, p)
}

/// Tiles that intersect the bbox.
pub(crate) fn tiles<S: ?Sized + ReadableStorageTraits + 'static>(
    r: &SoilmotifReader<S>,
    p: &Params,
) -> Result<Vec<Tile>, BoxErr> {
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
    let axis = |coords: &[f64], n: usize, step: usize, lo: f64, hi: f64| {
        (0..n)
            .step_by(step)
            .flat_map(|i| axis_ranges(coords, i..(i + step).min(n), lo, hi))
            .collect::<Vec<_>>()
    };
    let x_ranges = axis(r.x(), nx, ch_x, p.x_min, p.x_max);
    for y in axis(r.y(), ny, ch_y, p.y_min, p.y_max) {
        tiles.extend(x_ranges.iter().map(|x| Tile {
            y: y.clone(),
            x: x.clone(),
        }));
    }
    Ok(tiles)
}

/// A tile after support and property arrays have been read from storage.
#[doc(hidden)]
pub struct DecodedTile {
    pub(crate) support: SupportTile,
    pub(crate) property: PropertyTile,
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
    let Some(PropertyEntry::Scalar(spec)) = r.metadata().properties.get(&p.property) else {
        return Err(err("property is not scalar"));
    };
    compute_rows(
        p,
        decoded,
        &spec.arrays,
        &r.y()[t.y.start..t.y.start + decoded.support.ny],
        &r.x()[t.x.start..t.x.start + decoded.support.nx],
        out,
    )
}

fn compute_rows(
    p: &Params,
    decoded: &DecodedTile,
    arrays: &[String],
    ys: &[f64],
    xs: &[f64],
    out: &mut Vec<Row>,
) -> Result<(), BoxErr> {
    let sup = &decoded.support;
    let prop = &decoded.property;
    let nh = prop.n_horizons;
    #[cfg(feature = "simd")]
    let batch = batch_values(p, sup, prop, arrays);
    let npix = sup.ny * sup.nx;
    let planes: Vec<[&[f32]; 3]> = (0..nh)
        .map(|h| {
            let g = |i: usize| prop.horizon_slice(&arrays[i], h).unwrap_or(&[]);
            [g(0), g(1), g(2)]
        })
        .collect();
    let mut segs = vec![QuadCoeffs::default(); nh];
    let mut bm = vec![0.0f32; nh + 1];
    let mut bz = vec![0.0f32; nh + 1];
    let mut scratch = PixelScratch::new(nh);
    out.clear();
    for (iy, &y) in ys.iter().enumerate() {
        for (ix, &x) in xs.iter().enumerate() {
            let q = iy * sup.nx + ix;
            #[cfg(feature = "simd")]
            if let Some(vals) = batch.as_ref().and_then(|batch| batch.value(q)) {
                out.push(Row {
                    y,
                    x,
                    vals: Some(vals),
                });
                continue;
            }
            // Resolve exceptional lanes here so core decides NULL versus error
            // in the same order as the scalar scan, including across pixels.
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

#[cfg(feature = "simd")]
struct BatchValues {
    nseg: Vec<u32>,
    stock: Vec<f64>,
    mass: Vec<f64>,
    depth: Vec<f64>,
}

#[cfg(feature = "simd")]
impl BatchValues {
    fn value(&self, q: usize) -> Option<[f64; 3]> {
        (self.nseg[q] != 0).then(|| [self.stock[q], self.mass[q], self.depth[q]])
    }
}

#[cfg(feature = "simd")]
fn batch_values(
    p: &Params,
    sup: &SupportTile,
    prop: &PropertyTile,
    arrays: &[String],
) -> Option<BatchValues> {
    let h = prop.n_horizons;
    if !(1..=MAX_H).contains(&h) || !p.a.is_finite() || !p.b.is_finite() {
        return None;
    }
    let n = sup.ny.checked_mul(sup.nx)?;
    if sup.m_max.len() != n || sup.z_max.len() != n {
        return None;
    }
    let hn = h.checked_mul(n)?;
    let edges_len = hn.checked_add(n)?;
    let coefficients = |i: usize| prop.arrays.get(&arrays[i]).filter(|a| a.len() == hn);
    let (c0, c1, c2) = (coefficients(0)?, coefficients(1)?, coefficients(2)?);

    let mut bm = vec![0.0f32; edges_len];
    let mut bz = vec![0.0f64; edges_len];
    if let Some(interior) = &sup.boundary_m {
        bm.get_mut(n..hn)?.copy_from_slice(interior.get(..hn - n)?);
    }
    if let Some(interior) = &sup.boundary_z {
        for (dst, &src) in bz[n..hn].iter_mut().zip(interior.get(..hn - n)?) {
            *dst = f64::from(src);
        }
    }
    bm[hn..].copy_from_slice(&sup.m_max);
    for (dst, &src) in bz[hn..].iter_mut().zip(&sup.z_max) {
        *dst = f64::from(src);
    }

    let mut dm = vec![0.0; hn];
    let mut nseg = vec![h as u32; n];
    // The checks only decide eligibility. In particular, a NaN coefficient
    // can be valid outside the overlap, so let pixel decide those cases.
    for j in 0..h {
        let start = j * n;
        let end = start + n;
        for (q, used) in nseg.iter_mut().enumerate() {
            let k = start + q;
            let mass = f64::from(bm[end + q]) - f64::from(bm[k]);
            let bottom = bz[end + q];
            dm[k] = mass;
            if !mass.is_finite()
                || mass < 0.0
                || !bottom.is_finite()
                || bottom < bz[k]
                || (bottom == bz[k] && mass != 0.0)
                || !c0[k].is_finite()
                || !c1[k].is_finite()
                || !c2[k].is_finite()
            {
                *used = 0;
            }
        }
    }
    for (q, &used) in nseg.iter().enumerate() {
        if used == 0 {
            for j in 0..h {
                let k = j * n + q;
                bm[k + n] = 0.0;
                bz[k + n] = 0.0;
                dm[k] = 0.0;
            }
        }
    }
    let profiles = ProfileSoa {
        n,
        h,
        top: &bz[..hn],
        bottom: &bz[n..],
        dm: &dm,
    };
    let spline = SplineSoa {
        n,
        h,
        nseg: &nseg,
        bounds: &bm,
        c0,
        c1,
        c2,
    };
    let mut ma = vec![p.a; n];
    let mut mb = vec![p.b; n];
    if p.depth {
        let mut z = vec![p.a; n];
        depth_to_mass_batch(&profiles, &z, &mut ma).ok()?;
        z.fill(p.b);
        depth_to_mass_batch(&profiles, &z, &mut mb).ok()?;
    }
    let mut stock = vec![0.0; n];
    stock_batch(&spline, &ma, &mb, &mut stock).ok()?;
    for ((a, b), &m_max) in ma.iter_mut().zip(&mut mb).zip(&bm[hn..]) {
        let upper = b.min(f64::from(m_max)).max(0.0);
        *a = (upper - a.max(0.0)).max(0.0);
        *b = upper;
    }
    let mut depth = vec![0.0; n];
    mass_to_depth_batch(&profiles, &mb, 0.0, &mut depth).ok()?;
    Some(BatchValues {
        nseg,
        stock,
        mass: ma,
        depth,
    })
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
        let map = |z| depth_to_mass(z, bounds_z, dm).map_err(|e| e.to_string());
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
    let depth = mass_to_depth(upper, bounds_z, dm, 0.0).map_err(|e| e.to_string())?;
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

    /// Read one tile of a `plateau_transition` store and compute its rows.
    #[cfg(feature = "extension")]
    pub(crate) fn transition_rows(
        &self,
        q: &crate::transition_scan::Query,
        t: &Tile,
    ) -> Result<Vec<f64>, BoxErr> {
        match self {
            Self::Fs(r) => crate::transition_scan::rows(r, q, t),
            Self::Http(r) => crate::transition_scan::rows(r, q, t),
        }
    }

    /// Metadata, whether the store holds `boundary_m`, and the tiles in the bbox.
    #[cfg(feature = "extension")]
    pub(crate) fn overview(
        &self,
        p: &Params,
    ) -> Result<(&SoilmotifMetadata, bool, Vec<Tile>), BoxErr> {
        match self {
            Self::Fs(r) => Ok((r.metadata(), r.has_boundary_m(), tiles(r, p)?)),
            Self::Http(r) => Ok((r.metadata(), r.has_boundary_m(), tiles(r, p)?)),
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
mod decode_pool;

#[cfg(feature = "decode-test-hooks")]
mod decode_test_hooks {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::{err, BoxErr};

    #[derive(Clone)]
    pub(super) struct Trace {
        control: PathBuf,
        events: PathBuf,
    }

    impl Trace {
        pub(super) fn start(label: &str, policy: &str) -> Result<Option<Self>, BoxErr> {
            if label.is_empty() {
                return Ok(None);
            }
            if !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            {
                return Err(err("invalid decode test label"));
            }
            static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let control = PathBuf::from(std::env::var("SOILMOTIF_DECODE_TEST_DIR")?).join(label);
            let events = control.join(id.to_string());
            fs::create_dir_all(&events)?;
            let trace = Self { control, events };
            trace.event(policy);
            Ok(Some(trace))
        }

        pub(super) fn event(&self, event: &str) {
            static NEXT_EVENT: AtomicUsize = AtomicUsize::new(0);
            let order = NEXT_EVENT.fetch_add(1, Ordering::Relaxed);
            fs::File::create(self.events.join(format!("{order:08}-{event}")))
                .expect("write decode test event");
        }

        pub(super) fn barrier(&self) -> Result<(), BoxErr> {
            if !self.control.join("hold").exists() {
                return Ok(());
            }
            self.event("arrived");
            let deadline = Instant::now() + Duration::from_secs(15);
            while !self.control.join("resume").exists() {
                if Instant::now() >= deadline {
                    return Err(err("decode test barrier timed out"));
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok(())
        }

        pub(super) fn inject(&self, stage: &str, index: usize) -> Result<(), String> {
            let point = format!("{stage}-{index}");
            if self.control.join(&point).exists() {
                self.event(&point);
                return Err(format!("injected decode test fault: {point}"));
            }
            Ok(())
        }
    }
}

#[cfg(feature = "extension")]
pub(crate) mod vtab {
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use duckdb::core::{DataChunkHandle, LogicalTypeHandle, LogicalTypeId};
    use duckdb::vtab::{BindInfo, InitInfo, TableFunctionInfo, VTab};

    use super::decode_pool::{self, Admission, Policy};
    use super::*;

    pub struct Bind {
        params: Params,
        source: Source,
        tiles: Vec<Tile>,
        policy: Policy,
        #[cfg(feature = "decode-test-hooks")]
        test_label: String,
    }

    pub struct Init {
        state: Mutex<Cursor>,
    }

    #[derive(Default)]
    struct Cursor {
        next_tile: usize,
        rows: Vec<Row>,
        next_row: usize,
        decoded: VecDeque<Result<DecodedTile, String>>,
        admission: Option<Admission<'static>>,
        #[cfg(feature = "decode-test-hooks")]
        trace: Option<decode_test_hooks::Trace>,
    }

    impl Cursor {
        fn read_next_tile(&mut self, bind: &Bind) -> Result<(), BoxErr> {
            let tile = &bind.tiles[self.next_tile];
            if let Some(admission) = &self.admission {
                #[cfg(feature = "decode-test-hooks")]
                if self.next_tile == 0 {
                    if let Some(trace) = &self.trace {
                        trace.barrier()?;
                    }
                }
                if self.decoded.is_empty() {
                    #[cfg(feature = "decode-test-hooks")]
                    let trace = self.trace.as_ref();
                    self.decoded =
                        admission.decode_window(self.next_tile, bind.tiles.len(), |index| {
                            #[cfg(feature = "decode-test-hooks")]
                            if let Some(trace) = trace {
                                trace.inject("decode", index)?;
                            }
                            bind.source
                                .decode_tile(&bind.params, &bind.tiles[index])
                                .map_err(|e| e.to_string())
                        });
                }
                let decoded = self.decoded.pop_front().expect("nonempty decode window")?;
                #[cfg(feature = "decode-test-hooks")]
                if let Some(trace) = &self.trace {
                    trace.inject("compute", self.next_tile)?;
                }
                bind.source
                    .compute_tile(&bind.params, tile, &decoded, &mut self.rows)?;
            } else {
                bind.source.read_tile(&bind.params, tile, &mut self.rows)?;
            }
            self.next_tile += 1;
            self.next_row = 0;
            Ok(())
        }
    }

    pub struct ReadSoilmotifZarr;

    pub(crate) fn f64_param(b: &BindInfo, name: &str) -> Result<Option<f64>, BoxErr> {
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

    pub(crate) fn str_param(b: &BindInfo, name: &str, default: &str) -> String {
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
            let policy = if path.starts_with("http://") || path.starts_with("https://") {
                Policy::Serial
            } else {
                match str_param(b, "decode_policy", "serial").as_str() {
                    "serial" => Policy::Serial,
                    "shared" => Policy::Shared,
                    "borrow" => Policy::Borrow,
                    p => {
                        return Err(err(format!(
                            "unknown decode_policy '{p}' (serial|shared|borrow)"
                        )))
                    }
                }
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
                policy,
                #[cfg(feature = "decode-test-hooks")]
                test_label: str_param(b, "decode_test_label", ""),
            })
        }

        fn init(i: &InitInfo) -> Result<Init, BoxErr> {
            i.set_max_threads(1);
            // SAFETY: DuckDB passes the Bind created by this table function
            // and keeps it alive for the init callback.
            let bind = unsafe { &*i.get_bind_data::<Bind>() };
            #[cfg(feature = "decode-test-hooks")]
            let trace = decode_test_hooks::Trace::start(
                &bind.test_label,
                match bind.policy {
                    Policy::Serial => "serial",
                    Policy::Shared => "shared",
                    Policy::Borrow => "borrow",
                },
            )?;
            let admission = decode_pool::admit(
                bind.policy,
                !bind.tiles.is_empty(),
                #[cfg(feature = "decode-test-hooks")]
                trace.as_ref(),
            )?;
            #[cfg(feature = "decode-test-hooks")]
            if let Some(trace) = trace.as_ref().filter(|_| admission.is_none()) {
                trace.event("fallback");
            }
            Ok(Init {
                state: Mutex::new(Cursor {
                    admission,
                    #[cfg(feature = "decode-test-hooks")]
                    trace,
                    ..Cursor::default()
                }),
            })
        }

        fn func(f: &TableFunctionInfo<Self>, out: &mut DataChunkHandle) -> Result<(), BoxErr> {
            let (bind, init) = (f.get_bind_data(), f.get_init_data());
            let mut st = init.state.lock().map_err(|_| err("poisoned lock"))?;
            let cap = out.flat_vector(0).capacity();
            let mut n = 0;
            let mut cols: Vec<_> = (0..5).map(|c| out.flat_vector(c)).collect();
            while n < cap {
                if st.next_row >= st.rows.len() {
                    if st.next_tile >= bind.tiles.len() {
                        break;
                    }
                    if let Err(e) = st.read_next_tile(bind) {
                        st.decoded.clear();
                        st.admission = None;
                        return Err(e);
                    }
                    continue;
                }
                let row = &st.rows[st.next_row];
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
                st.next_row += 1;
                n += 1;
            }
            if st.next_tile == bind.tiles.len() && st.next_row == st.rows.len() {
                st.admission = None;
            }
            out.set_len(n);
            #[cfg(feature = "decode-test-hooks")]
            if let Some(trace) = st.trace.as_ref().filter(|_| n > 0) {
                trace.event(&format!("chunk-{n}"));
            }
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
                ("decode_policy".into(), s()),
                #[cfg(feature = "decode-test-hooks")]
                ("decode_test_label".into(), s()),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct Pixel<const H: usize> {
        // Bottom edges only; all profiles start at zero.
        bm: [f32; H],
        bz: [f32; H],
        segs: [QuadCoeffs; H],
    }

    const COEFFS: QuadCoeffs = QuadCoeffs {
        c0: 3.125,
        c1: -0.03125,
        c2: 0.015625,
    };
    const MISSING: QuadCoeffs = QuadCoeffs {
        c0: f32::NAN,
        ..COEFFS
    };
    const ROCK: Pixel<4> = Pixel {
        bm: [5.0, 5.0, 13.5, 13.5],
        bz: [6.5, 8.25, 20.0, 20.0],
        segs: [COEFFS; 4],
    };

    #[test]
    fn only_coordinates_in_the_bbox_are_read() {
        assert_eq!(axis_ranges(&[3.0, 2.0, 1.0, 0.0], 0..4, 1.0, 2.0), [1..3]);
        // Unsorted coordinates do not bring in the pixels between two matches.
        assert_eq!(axis_ranges(&[0.0, 10.0, 1.0], 0..3, 0.0, 1.0), [0..1, 2..3]);
        assert_eq!(axis_ranges(&[0.0, 1.0, 2.0], 1..3, 0.0, 1.0), [1..2]);
        assert!(axis_ranges(&[f64::NAN, 5.0], 0..2, 0.0, 1.0).is_empty());
    }

    fn params(depth: bool, a: f64, b: f64) -> Params {
        Params {
            depth,
            a,
            b,
            property: "soc".into(),
            y_min: 0.0,
            y_max: 0.0,
            x_min: 0.0,
            x_max: 0.0,
        }
    }

    fn check<const H: usize>(
        p: &Params,
        pixels: &[Pixel<H>],
        eligible: &[bool],
    ) -> (Vec<Row>, Option<String>) {
        let n = pixels.len();
        let arrays = ["c0", "c1", "c2"].map(String::from);
        let coefficients: [fn(QuadCoeffs) -> f32; 3] = [|c| c.c0, |c| c.c1, |c| c.c2];
        let support = SupportTile {
            ny: 1,
            nx: n,
            m_max: pixels.iter().map(|p| p.bm[H - 1]).collect(),
            z_max: pixels.iter().map(|p| p.bz[H - 1]).collect(),
            boundary_m: (H > 1).then(|| {
                (0..H - 1)
                    .flat_map(|j| pixels.iter().map(move |p| p.bm[j]))
                    .collect()
            }),
            boundary_z: (H > 1).then(|| {
                (0..H - 1)
                    .flat_map(|j| pixels.iter().map(move |p| p.bz[j]))
                    .collect()
            }),
        };
        let property = PropertyTile {
            ny: 1,
            nx: n,
            n_horizons: H,
            arrays: arrays
                .iter()
                .cloned()
                .zip(coefficients.into_iter().map(|coefficient| {
                    (0..H)
                        .flat_map(|j| pixels.iter().map(move |p| coefficient(p.segs[j])))
                        .collect()
                }))
                .collect(),
        };
        #[cfg(feature = "simd")]
        {
            let batch = batch_values(p, &support, &property, &arrays);
            if H > MAX_H || !p.a.is_finite() || !p.b.is_finite() {
                assert!(batch.is_none());
            } else {
                let batch = batch.expect("supported tile should batch");
                for (q, &expected) in eligible.iter().enumerate() {
                    assert_eq!(batch.value(q).is_some(), expected, "pixel {q}");
                }
            }
        }
        #[cfg(not(feature = "simd"))]
        let _ = eligible;

        let xs: Vec<_> = (0..n).map(|q| q as f64 + 0.25).collect();
        let mut rows = Vec::new();
        let actual_error = compute_rows(
            p,
            &DecodedTile { support, property },
            &arrays,
            &[10.5],
            &xs,
            &mut rows,
        )
        .err()
        .map(|e| e.to_string());

        let mut scratch = PixelScratch::new(H);
        let mut expected_count = 0;
        let mut expected_error = None;
        for (q, input) in pixels.iter().enumerate() {
            let bm: Vec<_> = std::iter::once(0.0).chain(input.bm).collect();
            let bz: Vec<_> = std::iter::once(0.0).chain(input.bz).collect();
            match pixel(p, &input.segs, &bm, &bz, &mut scratch) {
                Ok(expected) => {
                    let row = &rows[q];
                    assert_eq!((row.y, row.x), (10.5, xs[q]));
                    assert_eq!(
                        row.vals.map(|v| v.map(f64::to_bits)),
                        expected.map(|v| v.map(f64::to_bits)),
                        "pixel {q}"
                    );
                    expected_count += 1;
                }
                Err(e) => {
                    expected_error = Some(format!(
                        "soilmotif: read_soilmotif_zarr: pixel (y=10.5, x={}): {e}",
                        xs[q]
                    ));
                    break;
                }
            }
        }
        assert_eq!(rows.len(), expected_count);
        assert_eq!(actual_error, expected_error);
        (rows, actual_error)
    }

    #[test]
    fn scan_matches_scalar_for_valid_batches() {
        let mut pixels = [ROCK; 9];
        pixels[2] = Pixel {
            bm: [1.0, 33_554_432.0, 33_554_432.0, 33_554_432.0],
            bz: [3.0, 10.75, 10.75, 10.75],
            ..ROCK
        };
        let cases = [
            params(true, 0.25, 9.125),
            params(true, -2.0, 70.0),
            params(false, 0.0, 5.0),
            params(false, 0.0, f64::from_bits(5.0f64.to_bits() + 1)),
            params(false, 5.0, 5.0),
            params(false, 8.0, 4.0),
            params(false, -10.0, -2.0),
            params(false, 50.0, f64::MAX),
        ];
        for p in cases {
            let (_, error) = check(&p, &pixels, &[true; 9]);
            assert!(error.is_none());
        }
        let one = Pixel {
            bm: [7.0],
            bz: [11.75],
            segs: [COEFFS],
        };
        check(&params(true, 0.125, 8.5), &[one], &[true]);
        let large = Pixel {
            bm: [7.0; 65],
            bz: [11.75; 65],
            segs: [COEFFS; 65],
        };
        check(&params(false, 0.0, 6.0), &[large], &[]);
        check(&params(true, f64::INFINITY, 6.0), &[one], &[]);
        check(&params(false, 0.0, f64::NAN), &[one], &[]);
    }

    #[test]
    fn scan_preserves_nodata_and_first_error_order() {
        let pixels = [
            ROCK,
            Pixel {
                bm: [5.0, 5.0, 13.5, f32::INFINITY],
                ..ROCK
            },
            Pixel {
                bz: [6.5, f32::NAN, 20.0, 20.0],
                ..ROCK
            },
            Pixel {
                segs: [COEFFS, MISSING, COEFFS, MISSING],
                ..ROCK
            },
            Pixel {
                segs: [COEFFS, COEFFS, MISSING, COEFFS],
                ..ROCK
            },
            Pixel {
                bz: [6.5, 4.0, 20.0, 20.0],
                segs: [MISSING; 4],
                ..ROCK
            },
            Pixel {
                bm: [5.0, 4.0, 13.5, 13.5],
                segs: [MISSING; 4],
                ..ROCK
            },
            Pixel {
                bz: [0.0, 8.25, 20.0, 20.0],
                ..ROCK
            },
        ];
        let eligible = [true, false, false, false, false, false, false, false];
        let (rows, error) = check(&params(false, 0.0, 13.5), &pixels, &eligible);
        assert_eq!(
            rows.iter().map(|r| r.vals.is_some()).collect::<Vec<_>>(),
            [true, false, false, true, false, false]
        );
        assert!(error.unwrap().ends_with("x=6.25): InvalidGeometry"));
        let (rows, error) = check(&params(true, 0.0, 20.0), &pixels, &eligible);
        assert_eq!(rows.len(), 5);
        assert!(error.unwrap().ends_with(
            "x=5.25): invalid horizon geometry, bulk density, or rock-fragment fraction"
        ));
        let (_, error) = check(&params(false, 0.0, 13.5), &pixels[7..], &[false]);
        assert!(error.unwrap().ends_with(
            "x=0.25): mass thickness must be nonnegative and zero for zero-thickness horizons"
        ));
        let (rows, _) = check(&params(false, 0.0, 5.0), &pixels[4..5], &[false]);
        assert!(
            rows[0].vals.is_some(),
            "non-finite coefficient is outside the interval"
        );
    }
}
