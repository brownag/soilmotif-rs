use std::collections::BTreeMap;
use std::sync::Arc;

use soilmotif_core::transition::{evaluate, fit, interval_mean, Domain, Scale, Widths};
use soilmotif_zarr::{
    quantize::fixed_scale_offset_for_range, write_soilmotif_store, CodecSpec, DomainSpec,
    EncodingKind, FidelityKind, PropertyEntry, ScaleKind, SoilmotifGridData, SoilmotifMetadata,
    SoilmotifReader, TransitionPixel, TransitionSpec, WidthSource, WriterConfig, SCHEMA_VERSION_V1,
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

/// One pixel of organic matter, with one codec for the plateaus and one for the ramps.
struct Om<'a> {
    scale: ScaleKind,
    limits: (f64, f64),
    plateau: &'a [f32],
    /// Horizons at the end without thickness.
    padding: usize,
    /// Ramp fraction on both sides of the first boundary.
    ramp: f32,
    codecs: [Option<CodecSpec>; 2],
}

const LOG_RATIO: Om<'static> = Om {
    scale: ScaleKind::LogRatio,
    limits: (0.0, 100.0),
    plateau: &[60.0, 2.5],
    padding: 0,
    ramp: 0.0,
    codecs: [None; 2],
};

impl Om<'_> {
    fn spec(&self) -> TransitionSpec {
        TransitionSpec {
            units: "percent".to_string(),
            parts: vec!["om".to_string()],
            domain: DomainSpec::Bounded {
                low: self.limits.0,
                high: self.limits.1,
            },
            scale: self.scale,
            width_source: WidthSource::Assumed,
            replacement: None,
            arrays: ["om", "om_upper", "om_lower"].map(String::from).to_vec(),
        }
    }

    fn write(&self, dir: &TempDir) -> Result<(), String> {
        let n = self.plateau.len();
        let spec = self.spec();
        let mut md = metadata(self.scale);
        md.max_horizons = n;
        md.properties = BTreeMap::from([("om".into(), PropertyEntry::Transition(spec.clone()))]);
        let (mut upper, mut lower) = (vec![0.0; n], vec![0.0; n]);
        if n > 1 {
            (lower[0], upper[1]) = (self.ramp, self.ramp);
        }
        let edge = |h: usize| h.min(n - self.padding) as f32 * 10.0;
        let edges: Vec<f32> = (1..n).map(edge).collect();
        let bottom = [edge(n)];
        let data = SoilmotifGridData {
            metadata: &md,
            y: &[0.0],
            x: &[0.0],
            z_max: &bottom,
            m_max: &bottom,
            boundary_m: None,
            boundary_z: Some(&edges),
            arrays: spec
                .arrays
                .into_iter()
                .zip([self.plateau, &upper, &lower])
                .collect(),
        };
        let mut config = WriterConfig::default();
        for (name, codec) in [("om", 0), ("om_upper", 1), ("om_lower", 1)] {
            if let Some(codec) = self.codecs[codec] {
                config.array_codecs.insert(name.into(), codec);
            }
        }
        let storage = Arc::new(FilesystemStore::new(dir.path()).unwrap());
        write_soilmotif_store(storage, &data, &config).map_err(|e| e.to_string())
    }

    /// Plateaus of the usable horizons, as a reader gets them.
    fn read(&self, dir: &TempDir) -> Vec<f64> {
        let storage = Arc::new(FilesystemStore::new(dir.path()).unwrap());
        let reader = SoilmotifReader::open(storage).unwrap();
        let support = reader.read_support_tile(0..1, 0..1).unwrap();
        let tile = reader.read_property_tile("om", 0..1, 0..1).unwrap();
        let mut buffer = TransitionPixel::default();
        let profile = self.spec().pixel(&support, &tile, 0, &mut buffer).unwrap();
        profile.unwrap().0.plateau.to_vec()
    }
}

const fn i16_codec(offset: f64, scale: f64) -> Option<CodecSpec> {
    Some(CodecSpec::FixedScaleOffsetI16 { offset, scale })
}

#[test]
fn a_store_that_is_written_can_be_read() {
    let mut cases = vec![
        LOG_RATIO,
        Om {
            plateau: &[60.0, f32::NAN, 2.5],
            ..LOG_RATIO
        },
        Om {
            codecs: [i16_codec(50.0, 600.0), i16_codec(0.0, 60000.0)],
            ramp: 0.5,
            ..LOG_RATIO
        },
        Om {
            codecs: [Some(CodecSpec::Float16); 2],
            ramp: 0.33,
            ..LOG_RATIO
        },
    ];
    // Codecs fitted to the range of the ramps do not always keep 0 as 0.
    for i in 1..=50_u8 {
        let ramp = f32::from(i) / 100.0;
        let codec = fixed_scale_offset_for_range(0.0, f64::from(ramp)).unwrap();
        cases.push(Om {
            ramp,
            codecs: [None, Some(codec)],
            ..LOG_RATIO
        });
    }
    // Padding can hold anything.
    for padded in [&[60.0, 2.5, 0.0], &[60.0, 2.5, f32::NAN]] {
        let codec = fixed_scale_offset_for_range(2.5, 60.0).unwrap();
        cases.insert(
            0,
            Om {
                plateau: padded,
                padding: 1,
                codecs: [Some(codec), None],
                ..LOG_RATIO
            },
        );
    }
    let mut written = 0;
    for (i, om) in cases.iter().enumerate() {
        let dir = TempDir::new().unwrap();
        match om.write(&dir) {
            Ok(()) => {
                written += 1;
                let used = om.plateau.len() - om.padding;
                let expected = om.plateau[..used].iter().filter(|v| !v.is_nan());
                for (a, &b) in om.read(&dir).iter().zip(expected.clone()) {
                    assert!((a - f64::from(b)).abs() < 0.05, "case {i}: {a} {b}");
                }
                assert_eq!(om.read(&dir).len(), expected.count());
            }
            Err(e) => assert!(
                i >= 6 && e.contains("'om' as its codecs store it"),
                "case {i}: {e}"
            ),
        }
    }
    assert_eq!(written, 6 + 47);
}

#[test]
fn a_refused_store_is_not_touched() {
    let dir = TempDir::new().unwrap();
    LOG_RATIO.write(&dir).unwrap();
    let f16 = Some(CodecSpec::Float16);
    let bounded = |plateau, limits, codecs| Om {
        scale: ScaleKind::Original,
        limits,
        plateau,
        codecs,
        ..LOG_RATIO
    };
    let refused = [
        // A missing horizon as a number, and a value past the end of the range.
        bounded(
            &[60.0, f32::NAN, 2.5],
            (0.0, 100.0),
            [i16_codec(50.0, 600.0), None],
        ),
        bounded(&[60.0], (0.0, 100.0), [i16_codec(0.0, 655.0), None]),
        // Outside the limits after rounding.
        bounded(&[9.99], (3.3, 9.99), [f16, None]),
        // On a limit, where a log ratio has no value.
        Om {
            plateau: &[60.0, 99.99],
            codecs: [f16, None],
            ..LOG_RATIO
        },
        Om {
            plateau: &[60.0, 100.0],
            ..LOG_RATIO
        },
        // Ramps where horizons do not touch.
        Om {
            codecs: [None, i16_codec(0.25, 1001.0)],
            ..LOG_RATIO
        },
    ];
    for (i, om) in refused.iter().enumerate() {
        assert!(om.write(&dir).is_err(), "case {i}");
        assert_eq!(LOG_RATIO.read(&dir), [60.0, 2.5], "case {i}");
    }
}

/// One pixel of texture to 30 cm.
struct Texture {
    values: [[f32; H]; PARTS + 2],
    boundary_z: [f32; H - 1],
    z_max: f32,
    boundary_m: [f32; H - 1],
    m_max: f32,
    codec: Option<CodecSpec>,
    /// New name for the first ramp array.
    name: &'static str,
    edit: fn(&mut TransitionSpec),
}

const TEXTURE: Texture = Texture {
    values: [[60.0; H], [30.0; H], [10.0; H], [0.0; H], [0.0; H]],
    boundary_z: [10.0, 20.0],
    z_max: 30.0,
    boundary_m: [10.0, 25.0],
    m_max: 40.0,
    codec: None,
    name: "texture_upper",
    edit: |_| (),
};

impl Texture {
    fn write(&self, dir: &TempDir) -> Result<(), String> {
        let mut md = metadata(ScaleKind::Original);
        let Some(PropertyEntry::Transition(spec)) = md.properties.get_mut("texture") else {
            unreachable!()
        };
        spec.arrays[PARTS] = self.name.to_string();
        (self.edit)(spec);
        let arrays = spec.arrays.clone();
        let mut config = WriterConfig::default();
        for name in &arrays[..PARTS] {
            if let Some(codec) = self.codec {
                config.array_codecs.insert(name.clone(), codec);
            }
        }
        let data = SoilmotifGridData {
            metadata: &md,
            y: &[0.0],
            x: &[0.0],
            z_max: &[self.z_max],
            m_max: &[self.m_max],
            boundary_m: Some(&self.boundary_m),
            boundary_z: Some(&self.boundary_z),
            arrays: arrays
                .into_iter()
                .zip(self.values.iter().map(|v| v.as_slice()))
                .collect(),
        };
        let storage = Arc::new(FilesystemStore::new(dir.path()).unwrap());
        write_soilmotif_store(storage, &data, &config).map_err(|e| e.to_string())
    }

    /// Plateaus of all horizons, as a reader gets them.
    fn read(dir: &TempDir) -> Vec<f64> {
        let storage = Arc::new(FilesystemStore::new(dir.path()).unwrap());
        let reader = SoilmotifReader::open(storage).unwrap();
        let PropertyEntry::Transition(spec) = &reader.metadata().properties["texture"] else {
            unreachable!()
        };
        let support = reader.read_support_tile(0..1, 0..1).unwrap();
        let tile = reader.read_property_tile("texture", 0..1, 0..1).unwrap();
        let mut buffer = TransitionPixel::default();
        let profile = spec.pixel(&support, &tile, 0, &mut buffer).unwrap();
        profile.unwrap().0.plateau.to_vec()
    }
}

#[test]
fn texture_that_no_reader_could_use_is_refused() {
    let dir = TempDir::new().unwrap();
    TEXTURE.write(&dir).unwrap();
    let nan = f32::NAN;
    let refused = [
        // Mass that decreases with depth, or is infinite.
        (
            "m1",
            Texture {
                boundary_m: [10.0, 45.0],
                ..TEXTURE
            },
        ),
        (
            "m2",
            Texture {
                m_max: f32::INFINITY,
                ..TEXTURE
            },
        ),
        // Depths that decrease or are missing beside data.
        (
            "z1",
            Texture {
                z_max: 15.0,
                ..TEXTURE
            },
        ),
        (
            "z2",
            Texture {
                boundary_z: [10.0, nan],
                ..TEXTURE
            },
        ),
        (
            "z3",
            Texture {
                boundary_z: [nan, 20.0],
                ..TEXTURE
            },
        ),
        (
            "z4",
            Texture {
                z_max: nan,
                ..TEXTURE
            },
        ),
        // Parts that do not sum to the total.
        (
            "s1",
            Texture {
                values: [[60.0; H], [30.0; H], [15.0; H], [0.0; H], [0.0; H]],
                ..TEXTURE
            },
        ),
        // Names of other arrays, and names that Zarr does not allow.
        (
            "n1",
            Texture {
                name: "z_max",
                ..TEXTURE
            },
        ),
        (
            "n2",
            Texture {
                name: "y",
                ..TEXTURE
            },
        ),
        (
            "n3",
            Texture {
                name: "u/",
                ..TEXTURE
            },
        ),
        (
            "n4",
            Texture {
                name: "a//b",
                ..TEXTURE
            },
        ),
        (
            "n5",
            Texture {
                name: "__x",
                ..TEXTURE
            },
        ),
        (
            "n6",
            Texture {
                name: "",
                ..TEXTURE
            },
        ),
        (
            "n7",
            Texture {
                name: "zarr.json",
                ..TEXTURE
            },
        ),
        // Numbers that JSON cannot hold, and repeated parts.
        (
            "j1",
            Texture {
                edit: |s| s.replacement = Some(vec![0.5, f64::NAN, 0.5]),
                ..TEXTURE
            },
        ),
        (
            "j2",
            Texture {
                values: [[nan; H]; PARTS + 2],
                edit: |s| {
                    s.domain = DomainSpec::Composition {
                        total: f64::INFINITY,
                    }
                },
                ..TEXTURE
            },
        ),
        (
            "j3",
            Texture {
                edit: |s| s.parts[1] = "sand".into(),
                ..TEXTURE
            },
        ),
    ];
    let mut accepted = Vec::new();
    for (case, texture) in refused {
        if texture.write(&dir).is_ok()
            || std::panic::catch_unwind(|| Texture::read(&dir)).ok()
                != Some([60.0, 30.0, 10.0].repeat(H))
        {
            accepted.push(case);
            let _ = std::fs::remove_dir_all(dir.path());
            std::fs::create_dir_all(dir.path()).unwrap();
            TEXTURE.write(&dir).unwrap();
        }
    }
    assert!(accepted.is_empty(), "written or changed: {accepted:?}");
    // No mass, and no data, are not errors.
    Texture {
        boundary_m: [nan; 2],
        m_max: nan,
        ..TEXTURE
    }
    .write(&dir)
    .unwrap();
    Texture {
        values: [[nan; H]; PARTS + 2],
        z_max: 0.0,
        ..TEXTURE
    }
    .write(&dir)
    .unwrap();
}

/// A narrow codec rounds each part. The reader gives parts that sum to the total.
#[test]
fn parts_from_a_narrow_codec_sum_to_the_total() {
    let third = [100.0 / 3.0; H];
    for codec in [
        None,
        Some(CodecSpec::Float16),
        Some(CodecSpec::BFloat16),
        i16_codec(50.0, 600.0),
    ] {
        let dir = TempDir::new().unwrap();
        let values = [third, third, third, [0.0; H], [0.0; H]];
        Texture {
            values,
            codec,
            ..TEXTURE
        }
        .write(&dir)
        .unwrap();
        for row in Texture::read(&dir).chunks(PARTS) {
            assert!(
                (row.iter().sum::<f64>() - 100.0).abs() < 1e-9,
                "{codec:?} {row:?}"
            );
            assert!((row[0] - 100.0 / 3.0).abs() < 0.1, "{codec:?} {row:?}");
        }
    }
}

#[test]
fn a_spec_with_too_few_arrays_is_an_error_not_a_panic() {
    let dir = TempDir::new().unwrap();
    LOG_RATIO.write(&dir).unwrap();
    let storage = Arc::new(FilesystemStore::new(dir.path()).unwrap());
    let reader = SoilmotifReader::open(storage).unwrap();
    let support = reader.read_support_tile(0..1, 0..1).unwrap();
    let tile = reader.read_property_tile("om", 0..1, 0..1).unwrap();
    for n in 0..3 {
        let mut spec = LOG_RATIO.spec();
        spec.arrays.truncate(n);
        let mut buffer = TransitionPixel::default();
        assert!(spec.pixel(&support, &tile, 0, &mut buffer).is_err());
    }
}
