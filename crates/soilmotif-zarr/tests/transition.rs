use std::collections::BTreeMap;
use std::sync::Arc;

use soilmotif_core::transition::{evaluate, fit, interval_mean, Domain, Scale, Widths};
use soilmotif_zarr::{
    write_soilmotif_store, CodecSpec, DomainSpec, EncodingKind, FidelityKind, PropertyEntry,
    ScaleKind, SoilmotifGridData, SoilmotifMetadata, SoilmotifReader, TransitionPixel,
    TransitionSpec, WidthSource, WriterConfig, SCHEMA_VERSION_V1,
};
use tempfile::TempDir;
use zarrs::filesystem::FilesystemStore;

const H: usize = 3;
const PARTS: usize = 3;
const PIXELS: usize = 4;

fn metadata(scale: ScaleKind) -> SoilmotifMetadata {
    let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    SoilmotifMetadata {
        schema_version: SCHEMA_VERSION_V1.to_string(),
        encoding: EncodingKind::PlateauTransition,
        coordinate_space: "depth_cm".to_string(),
        max_horizons: H,
        padding_rule: "zero_thickness_at_max".to_string(),
        lambda: 0.0,
        fidelity: FidelityKind::Unweighted,
        properties: BTreeMap::from([(
            "texture".to_string(),
            PropertyEntry::Transition(TransitionSpec {
                units: "percent".to_string(),
                parts: names(&["sand", "silt", "clay"]),
                domain: DomainSpec::Composition { total: 100.0 },
                scale,
                width_source: WidthSource::Assumed,
                replacement: None,
                arrays: names(&["sand", "silt", "clay", "texture_upper", "texture_lower"]),
            }),
        )]),
        basis_tables: None,
    }
}

/// Horizons of each pixel: contiguous, padded, missing in the middle, no data.
fn profiles() -> [Vec<Option<[f64; PARTS]>>; PIXELS] {
    let (a, b, c) = ([60., 30., 10.], [35., 30., 35.], [80., 15., 5.]);
    [
        vec![Some(a), Some(b), Some(c)],
        vec![Some(c), Some(a)],
        vec![Some(b), None, Some(c)],
        vec![None, None, None],
    ]
}

#[test]
fn stored_profiles_give_the_fitted_values_back() {
    let bounds = [20.0, 50.0, 100.0];
    for (kind, scale) in [
        (ScaleKind::Original, Scale::Original),
        (ScaleKind::LogRatio, Scale::LogRatio),
    ] {
        let mut arrays = vec![vec![f32::NAN; H * PIXELS]; PARTS + 2];
        let mut boundary_z = vec![0.0_f32; (H - 1) * PIXELS];
        let mut z_max = vec![0.0_f32; PIXELS];
        let depths = [0.0, 12.0, 19.0, 24.0, 47.0, 49.9];
        let mut expected = Vec::new();
        for (x, horizons) in profiles().iter().enumerate() {
            z_max[x] = bounds[horizons.len() - 1] as f32;
            for h in 0..H - 1 {
                boundary_z[h * PIXELS + x] = (bounds[h] as f32).min(z_max[x]);
            }
            let used: Vec<usize> = (0..horizons.len())
                .filter(|&h| horizons[h].is_some())
                .collect();
            if used.is_empty() {
                expected.push(None);
                continue;
            }
            let top: Vec<f64> = used
                .iter()
                .map(|&h| if h == 0 { 0.0 } else { bounds[h - 1] })
                .collect();
            let bottom: Vec<f64> = used.iter().map(|&h| bounds[h]).collect();
            let means: Vec<f64> = used.iter().flat_map(|&h| horizons[h].unwrap()).collect();
            let n = used.len();
            let (mut p, mut upper, mut lower) = (vec![0.0; n * PARTS], vec![0.0; n], vec![0.0; n]);
            let domain = Domain::Composition { total: 100.0 };
            let widths = Widths {
                relative: 0.5,
                below_cm: None,
            };
            fit(
                &top, &bottom, &means, PARTS, domain, scale, widths, &mut p, &mut upper, &mut lower,
            )
            .unwrap();
            for (i, &h) in used.iter().enumerate() {
                let cell = h * PIXELS + x;
                for j in 0..PARTS {
                    arrays[j][cell] = p[i * PARTS + j] as f32;
                }
                arrays[PARTS][cell] = upper[i] as f32;
                arrays[PARTS + 1][cell] = lower[i] as f32;
            }
            let profile = soilmotif_core::transition::TransitionRef {
                top: &top,
                bottom: &bottom,
                plateau: &p,
                upper: &upper,
                lower: &lower,
                parts: PARTS,
                domain,
                scale,
            };
            let mut values = vec![0.0; depths.len() * PARTS];
            evaluate(&profile, &depths, &mut values).unwrap();
            expected.push(Some((values, top, bottom, means)));
        }

        let md = metadata(kind);
        let PropertyEntry::Transition(spec) = &md.properties["texture"] else {
            unreachable!()
        };
        let mut data = SoilmotifGridData {
            metadata: &md,
            y: &[0.0],
            x: &[0.0, 1.0, 2.0, 3.0],
            z_max: &z_max,
            m_max: &z_max,
            boundary_m: Some(&boundary_z),
            boundary_z: None,
            arrays: spec
                .arrays
                .iter()
                .cloned()
                .zip(arrays.iter().map(Vec::as_slice))
                .collect(),
        };
        let dir = TempDir::new().unwrap();
        let storage = Arc::new(FilesystemStore::new(dir.path()).unwrap());
        let config = WriterConfig::default();
        assert!(write_soilmotif_store(storage.clone(), &data, &config).is_err());
        data.boundary_z = Some(&boundary_z);
        write_soilmotif_store(storage.clone(), &data, &config).unwrap();

        let reader = SoilmotifReader::open(storage).unwrap();
        assert_eq!(reader.metadata(), &md);
        let support = reader.read_support_tile(0..1, 0..PIXELS as u64).unwrap();
        let tile = reader
            .read_property_tile("texture", 0..1, 0..PIXELS as u64)
            .unwrap();
        let mut buffer = TransitionPixel::default();
        for (x, expected) in expected.iter().enumerate() {
            let got = spec.pixel(&support, &tile, x, &mut buffer).unwrap();
            let (Some((got, density)), Some((values, top, bottom, means))) = (got, expected) else {
                assert!(expected.is_none(), "pixel {x}");
                continue;
            };
            // 1.0 g/cm2 per cm in every horizon; see `boundary_m`.
            assert!(density.iter().all(|d| (d - 1.0).abs() < 1e-6));
            let mut back = vec![0.0; values.len()];
            evaluate(&got, &depths, &mut back).unwrap();
            for (a, b) in back.iter().zip(values) {
                assert!(
                    (a - b).abs() < 2e-5 || (a.is_nan() && b.is_nan()),
                    "{a} {b}"
                );
            }
            let mut mean = vec![0.0; means.len()];
            interval_mean(&got, top, bottom, None, &mut mean).unwrap();
            for (a, b) in mean.iter().zip(means) {
                assert!((a - b).abs() < 2e-5, "{a} {b}");
            }
        }
    }
}

#[test]
fn metadata_rejects_a_property_of_another_encoding() {
    let mut md = metadata(ScaleKind::Original);
    assert!(md.validate().is_ok());
    md.encoding = EncodingKind::PiecewiseQuadMassSpace;
    assert!(md.validate().is_err());
}

/// Write one pixel of a bounded log-ratio property and read it back.
fn write_bounded(om: &[f32], codec: Option<CodecSpec>) -> Result<bool, String> {
    let mut md = metadata(ScaleKind::LogRatio);
    md.max_horizons = om.len();
    let arrays = ["om", "om_upper", "om_lower"].map(String::from);
    let spec = TransitionSpec {
        units: "percent".to_string(),
        parts: vec!["om".to_string()],
        domain: DomainSpec::Bounded {
            low: 0.0,
            high: 100.0,
        },
        scale: ScaleKind::LogRatio,
        width_source: WidthSource::Assumed,
        replacement: None,
        arrays: arrays.to_vec(),
    };
    md.properties = BTreeMap::from([("om".into(), PropertyEntry::Transition(spec.clone()))]);
    let ramps = vec![0.0; om.len()];
    let edges: Vec<f32> = (1..om.len()).map(|h| h as f32 * 10.0).collect();
    let bottom = [om.len() as f32 * 10.0];
    let data = SoilmotifGridData {
        metadata: &md,
        y: &[0.0],
        x: &[0.0],
        z_max: &bottom,
        m_max: &bottom,
        boundary_m: None,
        boundary_z: Some(&edges),
        arrays: arrays.iter().cloned().zip([om, &ramps, &ramps]).collect(),
    };
    let dir = TempDir::new().unwrap();
    let storage = Arc::new(FilesystemStore::new(dir.path()).unwrap());
    let mut config = WriterConfig::default();
    if let Some(codec) = codec {
        config.array_codecs.insert("om".into(), codec);
    }
    write_soilmotif_store(storage.clone(), &data, &config).map_err(|e| e.to_string())?;
    let reader = SoilmotifReader::open(storage).unwrap();
    let support = reader.read_support_tile(0..1, 0..1).unwrap();
    let tile = reader.read_property_tile("om", 0..1, 0..1).unwrap();
    let mut buffer = TransitionPixel::default();
    let profile = spec.pixel(&support, &tile, 0, &mut buffer).unwrap();
    Ok(profile.is_some_and(|(p, _)| p.top.len() == om.iter().filter(|v| !v.is_nan()).count()))
}

#[test]
fn values_that_a_codec_would_change_in_meaning_are_refused() {
    let i16_codec = CodecSpec::FixedScaleOffsetI16 {
        offset: 50.0,
        scale: 600.0,
    };
    // What is written can be read, with every horizon that has data.
    for codec in [None, Some(CodecSpec::Float16), Some(i16_codec)] {
        assert_eq!(write_bounded(&[60.0, 2.5], codec), Ok(true));
    }
    assert_eq!(write_bounded(&[60.0, f32::NAN, 2.5], None), Ok(true));
    let refused = |om: &[f32], codec, text: &str| {
        let e = write_bounded(om, codec).unwrap_err();
        assert!(e.contains(text), "{e}");
    };
    refused(&[60.0, f32::NAN, 2.5], Some(i16_codec), "missing horizons");
    refused(&[60.0, 99.99], Some(CodecSpec::Float16), "on a limit");
    refused(&[60.0, 100.0], None, "on a limit");
}
