use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use soilmotif_core::ilr::ilr_forward;
use soilmotif_core::mapping::horizon_mass;
use soilmotif_core::spline::fit_equal_area_quad_gapped;
use soilmotif_core::{QuadCoeffs, SplineFidelity};
use soilmotif_zarr::{
    write_soilmotif_store, BasisTableSpec, DefaultPrecisionBudget, EncodingKind, FidelityKind,
    PropertyEntry, PropertySpec, SoilmotifGridData, SoilmotifMetadata, SoilmotifReader,
    TextureIlrSpec, WriterConfig, SCHEMA_VERSION_V1,
};
use tempfile::TempDir;
use zarrs::config::UseConsolidatedMetadata;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::{ReadableStorageTraits, StoreKey};
use zarrs_http::HTTPStore;

const H: usize = 4;
const NY: usize = 80;
const NX: usize = 90;

#[derive(Default)]
struct ServerMetrics {
    get_200: AtomicUsize,
    head_200: AtomicUsize,
    partial_206: AtomicUsize,
    not_found_404: AtomicUsize,
}

struct LoopbackHttpServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    metrics: Arc<ServerMetrics>,
    handle: Option<JoinHandle<()>>,
}

impl LoopbackHttpServer {
    fn start(root: PathBuf) -> Self {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind 127.0.0.1:0");
        let addr = listener.local_addr().expect("local addr");
        let stop = Arc::new(AtomicBool::new(false));
        let metrics = Arc::new(ServerMetrics::default());

        let stop_bg = Arc::clone(&stop);
        let metrics_bg = Arc::clone(&metrics);
        let handle = thread::spawn(move || {
            for stream_res in listener.incoming() {
                if stop_bg.load(Ordering::Acquire) {
                    break;
                }
                if let Ok(stream) = stream_res {
                    handle_connection(stream, &root, &metrics_bg);
                }
            }
        });

        Self {
            addr,
            stop,
            metrics,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn metrics(&self) -> &ServerMetrics {
        &self.metrics
    }
}

impl Drop for LoopbackHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(self.addr);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn handle_connection(mut stream: TcpStream, root: &Path, metrics: &ServerMetrics) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut reader = BufReader::new(&stream);

    let mut request_line = String::new();
    match reader.read_line(&mut request_line) {
        Ok(0) | Err(_) => return,
        Ok(_) => {}
    }

    let mut parts = request_line
        .trim_end_matches(['\r', '\n'])
        .split_whitespace();
    let Some(method) = parts.next() else {
        let _ = write_status_only(&mut stream, "400 Bad Request", &[]);
        return;
    };
    let Some(raw_target) = parts.next() else {
        let _ = write_status_only(&mut stream, "400 Bad Request", &[]);
        return;
    };

    let mut range_header: Option<String> = None;
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let trimmed = line.trim_end_matches(['\r', '\n']);
                if trimmed.is_empty() {
                    break;
                }
                if let Some((name, val)) = trimmed.split_once(':') {
                    if name.trim().eq_ignore_ascii_case("range") {
                        range_header = Some(val.trim().to_string());
                    }
                }
            }
        }
    }

    if method != "GET" && method != "HEAD" {
        let _ = write_status_only(
            &mut stream,
            "405 Method Not Allowed",
            &[("Allow", "GET, HEAD")],
        );
        return;
    }

    let Some(file_path) = resolve_store_path(root, raw_target) else {
        let _ = write_status_only(&mut stream, "400 Bad Request", &[]);
        return;
    };

    if !file_path.is_file() {
        metrics.not_found_404.fetch_add(1, Ordering::Relaxed);
        let _ = write_status_only(&mut stream, "404 Not Found", &[]);
        return;
    }

    let meta = match fs::metadata(&file_path) {
        Ok(m) => m,
        Err(_) => {
            metrics.not_found_404.fetch_add(1, Ordering::Relaxed);
            let _ = write_status_only(&mut stream, "404 Not Found", &[]);
            return;
        }
    };
    let total_len = meta.len();

    if method == "HEAD" {
        metrics.head_200.fetch_add(1, Ordering::Relaxed);
        let len_str = total_len.to_string();
        let _ = write_status_only(
            &mut stream,
            "200 OK",
            &[("Accept-Ranges", "bytes"), ("Content-Length", &len_str)],
        );
        return;
    }

    let Ok(bytes) = fs::read(&file_path) else {
        let _ = write_status_only(&mut stream, "500 Internal Server Error", &[]);
        return;
    };

    if let Some(range_spec) = range_header {
        match parse_byte_range(&range_spec, total_len) {
            ParsedRange::Single(start, end) => {
                metrics.partial_206.fetch_add(1, Ordering::Relaxed);
                let s = start as usize;
                let e = end as usize;
                let slice = &bytes[s..=e];
                let content_range = format!("bytes {start}-{end}/{total_len}");
                let _ = write_response(
                    &mut stream,
                    "206 Partial Content",
                    &[
                        ("Accept-Ranges", "bytes"),
                        ("Content-Range", &content_range),
                    ],
                    slice,
                );
                return;
            }
            ParsedRange::Multi => {
                // RFC 9110 permits serving the full representation for multi-range requests,
                // which `zarrs_http` slices directly.
                metrics.get_200.fetch_add(1, Ordering::Relaxed);
                let _ =
                    write_response(&mut stream, "200 OK", &[("Accept-Ranges", "bytes")], &bytes);
                return;
            }
            ParsedRange::Unsatisfiable => {
                let content_range = format!("bytes */{total_len}");
                let _ = write_status_only(
                    &mut stream,
                    "416 Range Not Satisfiable",
                    &[("Content-Range", &content_range)],
                );
                return;
            }
        }
    }

    metrics.get_200.fetch_add(1, Ordering::Relaxed);
    let _ = write_response(&mut stream, "200 OK", &[("Accept-Ranges", "bytes")], &bytes);
}

enum ParsedRange {
    Single(u64, u64),
    Multi,
    Unsatisfiable,
}

fn parse_byte_range(header: &str, total_len: u64) -> ParsedRange {
    let Some(spec) = header.strip_prefix("bytes=") else {
        return ParsedRange::Unsatisfiable;
    };
    let spec = spec.trim();
    if spec.contains(',') {
        return ParsedRange::Multi;
    }
    if total_len == 0 {
        return ParsedRange::Unsatisfiable;
    }
    let Some((start_str, end_str)) = spec.split_once('-') else {
        return ParsedRange::Unsatisfiable;
    };
    let start_str = start_str.trim();
    let end_str = end_str.trim();

    if start_str.is_empty() {
        let Ok(suffix) = end_str.parse::<u64>() else {
            return ParsedRange::Unsatisfiable;
        };
        if suffix == 0 {
            return ParsedRange::Unsatisfiable;
        }
        let start = total_len.saturating_sub(suffix);
        return ParsedRange::Single(start, total_len - 1);
    }

    let Ok(start) = start_str.parse::<u64>() else {
        return ParsedRange::Unsatisfiable;
    };
    if start >= total_len {
        return ParsedRange::Unsatisfiable;
    }

    let end = if end_str.is_empty() {
        total_len - 1
    } else {
        let Ok(parsed_end) = end_str.parse::<u64>() else {
            return ParsedRange::Unsatisfiable;
        };
        if parsed_end < start {
            return ParsedRange::Unsatisfiable;
        }
        parsed_end.min(total_len - 1)
    };

    ParsedRange::Single(start, end)
}

fn resolve_store_path(root: &Path, raw_target: &str) -> Option<PathBuf> {
    let path_only = raw_target.split('?').next().unwrap_or("");
    let trimmed = path_only.trim_start_matches('/');
    if trimmed.is_empty() || trimmed.contains('\0') || trimmed.contains('\\') {
        return None;
    }
    let rel = Path::new(trimmed);
    let mut joined = root.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => joined.push(seg),
            _ => return None,
        }
    }
    Some(joined)
}

fn write_status_only(
    stream: &mut TcpStream,
    status: &str,
    headers: &[(&str, &str)],
) -> std::io::Result<()> {
    let mut has_content_len = false;
    let mut head = format!("HTTP/1.1 {status}\r\n");
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("content-length") {
            has_content_len = true;
        }
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    if !has_content_len {
        head.push_str("Content-Length: 0\r\n");
    }
    head.push_str("Connection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> std::io::Result<()> {
    let mut head = format!("HTTP/1.1 {status}\r\n");
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    head.push_str("Connection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn build_mass_space_metadata() -> SoilmotifMetadata {
    let mut properties = BTreeMap::new();
    properties.insert(
        "soc".to_string(),
        PropertyEntry::Scalar(PropertySpec {
            units: "g kg-1".to_string(),
            vlow: 0.0,
            vhigh: 600.0,
            arrays: vec![
                "soc_c0".to_string(),
                "soc_c1".to_string(),
                "soc_c2".to_string(),
            ],
        }),
    );
    properties.insert(
        "texture_ilr".to_string(),
        PropertyEntry::TextureIlr(TextureIlrSpec {
            simplex: vec!["sand".to_string(), "silt".to_string(), "clay".to_string()],
            basis: "helmert_3".to_string(),
            arrays: vec![
                "ilr1_c0".to_string(),
                "ilr1_c1".to_string(),
                "ilr1_c2".to_string(),
                "ilr2_c0".to_string(),
                "ilr2_c1".to_string(),
                "ilr2_c2".to_string(),
            ],
        }),
    );

    SoilmotifMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        encoding: EncodingKind::PiecewiseQuadMassSpace,
        coordinate_space: "fine_earth_mass_g_cm2".to_string(),
        max_horizons: H,
        padding_rule: "zero_thickness_at_max".to_string(),
        lambda: 0.1,
        fidelity: FidelityKind::MassWeighted,
        properties,
        basis_tables: None,
    }
}

struct SyntheticGrid {
    y: Vec<f64>,
    x: Vec<f64>,
    z_max: Vec<f32>,
    m_max: Vec<f32>,
    boundary_m: Vec<f32>,
    boundary_z: Vec<f32>,
    soc_c0: Vec<f32>,
    soc_c1: Vec<f32>,
    soc_c2: Vec<f32>,
    ilr1_c0: Vec<f32>,
    ilr1_c1: Vec<f32>,
    ilr1_c2: Vec<f32>,
    ilr2_c0: Vec<f32>,
    ilr2_c1: Vec<f32>,
    ilr2_c2: Vec<f32>,
}

fn generate_synthetic_grid() -> SyntheticGrid {
    let n_pix = NY * NX;
    let y: Vec<f64> = (0..NY).map(|iy| 45.0 - iy as f64 * 0.01).collect();
    let x: Vec<f64> = (0..NX).map(|ix| -120.0 + ix as f64 * 0.01).collect();

    let mut z_max = vec![0.0_f32; n_pix];
    let mut m_max = vec![0.0_f32; n_pix];
    let mut boundary_m = vec![0.0_f32; (H - 1) * n_pix];
    let mut boundary_z = vec![0.0_f32; (H - 1) * n_pix];

    let mut soc_c0 = vec![0.0_f32; H * n_pix];
    let mut soc_c1 = vec![0.0_f32; H * n_pix];
    let mut soc_c2 = vec![0.0_f32; H * n_pix];

    let mut ilr1_c0 = vec![0.0_f32; H * n_pix];
    let mut ilr1_c1 = vec![0.0_f32; H * n_pix];
    let mut ilr1_c2 = vec![0.0_f32; H * n_pix];
    let mut ilr2_c0 = vec![0.0_f32; H * n_pix];
    let mut ilr2_c1 = vec![0.0_f32; H * n_pix];
    let mut ilr2_c2 = vec![0.0_f32; H * n_pix];

    let mut seg_buf = [QuadCoeffs::default(); 16];
    let mut bnd_buf = [0.0_f32; 17];

    for iy in 0..NY {
        for ix in 0..NX {
            let p = iy * NX + ix;
            let fx = (ix as f64) / (NX as f64);
            let fy = (iy as f64) / (NY as f64);

            let dz = [
                12.0 + 4.0 * fy,
                18.0 + 6.0 * fx,
                30.0 + 5.0 * fy,
                40.0 + 10.0 * fx,
            ];
            let mut z_cur = 0.0_f64;
            let mut m_tops = Vec::with_capacity(H);
            let mut m_bots = Vec::with_capacity(H);
            let mut m_cur = 0.0_f64;

            for h in 0..H {
                let top = z_cur;
                let bot = z_cur + dz[h];
                z_cur = bot;

                let bd = 1.05 + 0.12 * (h as f64) + 0.08 * fx;
                let rf = 0.03 * (h as f64) + 0.02 * fy;
                let dm = horizon_mass(top, bot, bd, rf).expect("valid horizon mass");
                m_tops.push(m_cur as f32);
                m_cur += dm;
                m_bots.push(m_cur as f32);
                if h + 1 < H {
                    boundary_m[h * n_pix + p] = m_cur as f32;
                    boundary_z[h * n_pix + p] = bot as f32;
                }
            }
            z_max[p] = z_cur as f32;
            m_max[p] = m_cur as f32;

            let soc_means = [
                (38.0 + 12.0 * fx + 6.0 * fy) as f32,
                (22.0 + 8.0 * fx) as f32,
                (11.0 + 4.0 * fy) as f32,
                (4.5 + 2.0 * fx) as f32,
            ];
            fit_equal_area_quad_gapped::<8>(
                &m_tops,
                &m_bots,
                &soc_means,
                0.1,
                SplineFidelity::MassWeighted,
                &mut seg_buf,
                &mut bnd_buf,
            )
            .expect("fit soc");
            for h in 0..H {
                soc_c0[h * n_pix + p] = seg_buf[h].c0;
                soc_c1[h * n_pix + p] = seg_buf[h].c1;
                soc_c2[h * n_pix + p] = seg_buf[h].c2;
            }

            let mut ilr1_means = [0.0_f32; H];
            let mut ilr2_means = [0.0_f32; H];
            for h in 0..H {
                let sand = 0.45 - 0.05 * (h as f64) + 0.1 * fx;
                let clay = 0.20 + 0.04 * (h as f64) + 0.05 * fy;
                let silt = 1.0 - sand - clay;
                let [z1, z2] = ilr_forward([sand, silt, clay]).expect("valid simplex");
                ilr1_means[h] = z1 as f32;
                ilr2_means[h] = z2 as f32;
            }
            fit_equal_area_quad_gapped::<8>(
                &m_tops,
                &m_bots,
                &ilr1_means,
                0.1,
                SplineFidelity::MassWeighted,
                &mut seg_buf,
                &mut bnd_buf,
            )
            .expect("fit ilr1");
            for h in 0..H {
                ilr1_c0[h * n_pix + p] = seg_buf[h].c0;
                ilr1_c1[h * n_pix + p] = seg_buf[h].c1;
                ilr1_c2[h * n_pix + p] = seg_buf[h].c2;
            }
            fit_equal_area_quad_gapped::<8>(
                &m_tops,
                &m_bots,
                &ilr2_means,
                0.1,
                SplineFidelity::MassWeighted,
                &mut seg_buf,
                &mut bnd_buf,
            )
            .expect("fit ilr2");
            for h in 0..H {
                ilr2_c0[h * n_pix + p] = seg_buf[h].c0;
                ilr2_c1[h * n_pix + p] = seg_buf[h].c1;
                ilr2_c2[h * n_pix + p] = seg_buf[h].c2;
            }
        }
    }

    SyntheticGrid {
        y,
        x,
        z_max,
        m_max,
        boundary_m,
        boundary_z,
        soc_c0,
        soc_c1,
        soc_c2,
        ilr1_c0,
        ilr1_c1,
        ilr1_c2,
        ilr2_c0,
        ilr2_c1,
        ilr2_c2,
    }
}

fn assert_f32_slices_bit_equal(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (idx, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}: bit mismatch at index {idx} ({a:?} vs {b:?})"
        );
    }
}

#[test]
fn http_store_consolidated_and_subchunk_reads_match_local_bit_for_bit() {
    let dir = TempDir::new().expect("temp dir");
    let local_store = Arc::new(FilesystemStore::new(dir.path()).expect("filesystem store"));

    let meta = build_mass_space_metadata();
    let grid = generate_synthetic_grid();

    let mut arrays = BTreeMap::new();
    arrays.insert("soc_c0".to_string(), grid.soc_c0.as_slice());
    arrays.insert("soc_c1".to_string(), grid.soc_c1.as_slice());
    arrays.insert("soc_c2".to_string(), grid.soc_c2.as_slice());
    arrays.insert("ilr1_c0".to_string(), grid.ilr1_c0.as_slice());
    arrays.insert("ilr1_c1".to_string(), grid.ilr1_c1.as_slice());
    arrays.insert("ilr1_c2".to_string(), grid.ilr1_c2.as_slice());
    arrays.insert("ilr2_c0".to_string(), grid.ilr2_c0.as_slice());
    arrays.insert("ilr2_c1".to_string(), grid.ilr2_c1.as_slice());
    arrays.insert("ilr2_c2".to_string(), grid.ilr2_c2.as_slice());

    let data = SoilmotifGridData {
        metadata: &meta,
        y: &grid.y,
        x: &grid.x,
        z_max: &grid.z_max,
        m_max: &grid.m_max,
        boundary_m: Some(&grid.boundary_m),
        boundary_z: Some(&grid.boundary_z),
        arrays,
    };

    let config = WriterConfig::default()
        .with_outer_shard_shape([H as u64, 64, 64])
        .with_budget(DefaultPrecisionBudget::DEFAULT);
    write_soilmotif_store(local_store.clone(), &data, &config).expect("write store");

    let server = LoopbackHttpServer::start(dir.path().to_path_buf());
    let http_store = Arc::new(HTTPStore::new(&server.base_url()).expect("create HTTPStore"));

    let local_reader = SoilmotifReader::open(local_store).expect("open local reader");
    let http_reader_auto =
        SoilmotifReader::open(http_store.clone()).expect("open http reader (Auto)");
    assert!(http_reader_auto.used_consolidated_metadata());

    let http_reader = SoilmotifReader::open_with_policy(http_store, UseConsolidatedMetadata::Must)
        .expect("open http reader (Must)");
    assert!(http_reader.used_consolidated_metadata());
    assert_eq!(http_reader.metadata(), local_reader.metadata());
    assert_eq!(http_reader.shape_yx(), local_reader.shape_yx());
    assert_eq!(http_reader.n_horizons(), local_reader.n_horizons());
    assert_eq!(http_reader.y(), local_reader.y());
    assert_eq!(http_reader.x(), local_reader.x());
    assert_eq!(http_reader.horizon(), local_reader.horizon());
    assert_eq!(http_reader.has_boundary_m(), local_reader.has_boundary_m());
    assert_eq!(http_reader.has_boundary_z(), local_reader.has_boundary_z());

    // Subchunk reads (interior and NaN-padded edge subchunks across shard boundaries).
    for array_name in ["soc_c0", "soc_c1", "soc_c2", "ilr1_c0", "boundary_m"] {
        for subchunk_idx in [[0_u64, 0, 0], [2, 0, 1], [0, 1, 1]] {
            let local_sub = local_reader
                .read_subchunk(array_name, &subchunk_idx)
                .expect("local read_subchunk");
            let http_sub = http_reader
                .read_subchunk(array_name, &subchunk_idx)
                .expect("http read_subchunk");
            assert_f32_slices_bit_equal(
                &http_sub,
                &local_sub,
                &format!("{array_name} subchunk {subchunk_idx:?}"),
            );
        }
    }

    // Spatial tiles spanning multiple shards/subchunks.
    for (y_range, x_range) in [(0_u64..64, 0_u64..64), (32..75, 40..85), (64..80, 64..90)] {
        let local_sup = local_reader
            .read_support_tile(y_range.clone(), x_range.clone())
            .expect("local support tile");
        let http_sup = http_reader
            .read_support_tile(y_range.clone(), x_range.clone())
            .expect("http support tile");
        assert_f32_slices_bit_equal(&http_sup.z_max, &local_sup.z_max, "z_max");
        assert_f32_slices_bit_equal(&http_sup.m_max, &local_sup.m_max, "m_max");
        assert_f32_slices_bit_equal(
            http_sup.boundary_m.as_ref().unwrap(),
            local_sup.boundary_m.as_ref().unwrap(),
            "boundary_m",
        );
        assert_f32_slices_bit_equal(
            http_sup.boundary_z.as_ref().unwrap(),
            local_sup.boundary_z.as_ref().unwrap(),
            "boundary_z",
        );

        for prop in ["soc", "texture_ilr"] {
            let local_prop = local_reader
                .read_property_tile(prop, y_range.clone(), x_range.clone())
                .expect("local prop tile");
            let http_prop = http_reader
                .read_property_tile(prop, y_range.clone(), x_range.clone())
                .expect("http prop tile");
            assert_eq!(
                http_prop.arrays.keys().collect::<Vec<_>>(),
                local_prop.arrays.keys().collect::<Vec<_>>()
            );
            for (name, expected_buf) in &local_prop.arrays {
                assert_f32_slices_bit_equal(
                    &http_prop.arrays[name],
                    expected_buf,
                    &format!("{prop}/{name} ({y_range:?}, {x_range:?})"),
                );
            }
        }
    }

    // Single-horizon subset read via read_array_tile.
    let local_h1 = local_reader
        .read_array_tile("soc_c2", 1..2, 10..70, 20..88)
        .expect("local array tile");
    let http_h1 = http_reader
        .read_array_tile("soc_c2", 1..2, 10..70, 20..88)
        .expect("http array tile");
    assert_f32_slices_bit_equal(&http_h1, &local_h1, "soc_c2 h=1 tile");

    // Shard index cache populated identically (2x2 shard grid => 4 cached shard indexes).
    assert_eq!(http_reader.shard_index_cache_len("soc_c0"), Some(4));
    assert_eq!(
        http_reader.shard_index_cache_len("soc_c0"),
        local_reader.shard_index_cache_len("soc_c0")
    );

    // Confirm HTTP HEAD and 206 Partial Content byte-range requests were exercised.
    assert!(
        server.metrics().head_200.load(Ordering::Relaxed) > 0,
        "expected HTTP HEAD requests to be issued"
    );
    assert!(
        server.metrics().partial_206.load(Ordering::Relaxed) > 0,
        "expected HTTP 206 Partial Content responses to be exercised"
    );
    assert!(
        server.metrics().get_200.load(Ordering::Relaxed) > 0,
        "expected HTTP 200 GET responses for metadata/coordinate arrays"
    );
}

#[test]
fn http_store_fpca_and_missing_key_404() {
    let dir = TempDir::new().expect("temp dir");
    let local_store = Arc::new(FilesystemStore::new(dir.path()).expect("filesystem store"));

    let mut properties = BTreeMap::new();
    properties.insert(
        "soc".to_string(),
        PropertyEntry::Scalar(PropertySpec {
            units: "g kg-1".to_string(),
            vlow: 0.0,
            vhigh: 600.0,
            arrays: vec!["soc_pc1".to_string(), "soc_pc2".to_string()],
        }),
    );

    let mut basis_tables = BTreeMap::new();
    basis_tables.insert(
        "soc".to_string(),
        BasisTableSpec {
            z_grid: vec![0.0, 10.0, 20.0],
            phi: vec![1.0, 1.0, 1.0, 0.0, 1.0, 2.0],
            big_phi: vec![0.0, 10.0, 20.0, 0.0, 5.0, 20.0],
        },
    );

    let meta = SoilmotifMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        encoding: EncodingKind::Fpca,
        coordinate_space: "depth_cm".to_string(),
        max_horizons: 1,
        padding_rule: "zero_thickness_at_max".to_string(),
        lambda: 0.0,
        fidelity: FidelityKind::Unweighted,
        properties,
        basis_tables: Some(basis_tables),
    };

    let y = [10.0_f64, 20.0];
    let x = [30.0_f64, 40.0, 50.0];
    let z_max = [20.0_f32; 6];
    let m_max = [25.0_f32; 6];
    let pc1 = [2.0_f32, 3.0, 4.0, 1.5, 2.5, 3.5];
    let pc2 = [1.0_f32, 0.5, -0.5, 0.25, 1.25, -1.0];

    let mut arrays = BTreeMap::new();
    arrays.insert("soc_pc1".to_string(), pc1.as_slice());
    arrays.insert("soc_pc2".to_string(), pc2.as_slice());

    let data = SoilmotifGridData {
        metadata: &meta,
        y: &y,
        x: &x,
        z_max: &z_max,
        m_max: &m_max,
        boundary_m: None,
        boundary_z: None,
        arrays,
    };

    let config = WriterConfig::default().with_outer_shard_shape([1, 64, 64]);
    write_soilmotif_store(local_store.clone(), &data, &config).expect("write fpca store");

    let server = LoopbackHttpServer::start(dir.path().to_path_buf());
    let http_store = Arc::new(HTTPStore::new(&server.base_url()).expect("create HTTPStore"));

    // Missing keys must return Ok(None) via 404.
    let missing_key: StoreKey = "does_not_exist/zarr.json".try_into().unwrap();
    assert!(http_store.get(&missing_key).unwrap().is_none());
    assert!(http_store.size_key(&missing_key).unwrap().is_none());
    assert!(server.metrics().not_found_404.load(Ordering::Relaxed) >= 2);

    let local_reader = SoilmotifReader::open(local_store).expect("open local fpca");
    let http_reader = SoilmotifReader::open_with_policy(http_store, UseConsolidatedMetadata::Must)
        .expect("open http fpca");
    assert!(http_reader.used_consolidated_metadata());
    assert_eq!(http_reader.basis_tables(), local_reader.basis_tables());

    let local_tile = local_reader
        .read_property_tile("soc", 0..2, 0..3)
        .expect("local fpca tile");
    let http_tile = http_reader
        .read_property_tile("soc", 0..2, 0..3)
        .expect("http fpca tile");
    for name in ["soc_pc1", "soc_pc2"] {
        assert_f32_slices_bit_equal(&http_tile.arrays[name], &local_tile.arrays[name], name);
    }
}
