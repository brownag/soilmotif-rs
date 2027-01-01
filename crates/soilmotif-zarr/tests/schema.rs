use std::collections::BTreeMap;
use std::error::Error;

use serde_json::Value;
use soilmotif_core::fpca::integral;
use soilmotif_core::SplineFidelity;
use soilmotif_zarr::{
    BasisTableSpec, CodecSpec, EncodingKind, FidelityKind, PropertyEntry, PropertySpec,
    SoilmotifMetadata, TextureIlrSpec, ZarrError, SCHEMA_VERSION_V1,
};
use zarrs::group::GroupMetadataV3;

const SPEC_SOILMOTIF_V1_GROUP_JSON: &str = r#"{
  "zarr_format": 3,
  "node_type": "group",
  "attributes": {
    "soilmotif": {
      "schema_version": "1.0",
      "encoding": "piecewise_quad_mass_space",
      "coordinate_space": "fine_earth_mass_g_cm2",
      "max_horizons": 6,
      "padding_rule": "zero_thickness_at_max",
      "lambda": 0.1,
      "fidelity": "mass_weighted",
      "properties": {
        "soc": {
          "units": "g kg-1",
          "vlow": 0.0,
          "vhigh": 600.0,
          "arrays": ["soc_c0", "soc_c1", "soc_c2"]
        },
        "texture_ilr": {
          "simplex": ["sand", "silt", "clay"],
          "basis": "helmert_3",
          "arrays": ["ilr1_c0", "ilr1_c1", "ilr1_c2", "ilr2_c0", "ilr2_c1", "ilr2_c2"]
        }
      },
      "basis_tables": null
    }
  }
}"#;

#[test]
fn spec_soilmotif_v1_group_roundtrip() {
    let group_meta: GroupMetadataV3 =
        serde_json::from_str(SPEC_SOILMOTIF_V1_GROUP_JSON).expect("parse SPEC GroupMetadataV3");
    let meta = SoilmotifMetadata::from_group_attributes(&group_meta.attributes)
        .expect("parse soilmotif.v1 attributes");

    assert_eq!(meta.schema_version, SCHEMA_VERSION_V1);
    assert_eq!(meta.encoding, EncodingKind::PiecewiseQuadMassSpace);
    assert_eq!(meta.coordinate_space, "fine_earth_mass_g_cm2");
    assert_eq!(meta.max_horizons, 6);
    assert_eq!(meta.padding_rule, "zero_thickness_at_max");
    assert_eq!(meta.lambda, 0.1);
    assert_eq!(meta.fidelity, FidelityKind::MassWeighted);
    assert_eq!(
        SplineFidelity::from(meta.fidelity),
        SplineFidelity::MassWeighted
    );
    assert!(meta.basis_tables.is_none());

    // JSON would store this limit as null, which no reader accepts.
    let mut unbounded = meta.clone();
    if let Some(PropertyEntry::Scalar(soc)) = unbounded.properties.get_mut("soc") {
        soc.vhigh = f64::INFINITY;
    }
    assert!(unbounded.validate().is_err());

    assert_eq!(
        meta.properties.get("soc"),
        Some(&PropertyEntry::Scalar(PropertySpec {
            units: "g kg-1".to_string(),
            vlow: 0.0,
            vhigh: 600.0,
            arrays: vec![
                "soc_c0".to_string(),
                "soc_c1".to_string(),
                "soc_c2".to_string()
            ],
        }))
    );
    assert_eq!(
        meta.properties.get("texture_ilr"),
        Some(&PropertyEntry::TextureIlr(TextureIlrSpec {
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
        }))
    );

    let reencoded_attrs = meta.to_group_attributes().expect("serialize attributes");
    let roundtrip_group = GroupMetadataV3::new().with_attributes(reencoded_attrs);
    let actual_value = serde_json::to_value(&roundtrip_group).expect("to_value");
    let expected_value: Value =
        serde_json::from_str(SPEC_SOILMOTIF_V1_GROUP_JSON).expect("parse expected Value");

    assert_eq!(actual_value, expected_value);
}

#[test]
fn fpca_basis_tables_roundtrip_and_core_integration() {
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
    // 2 basis functions over z_grid = [0.0, 10.0, 20.0]:
    // phi_0(z) = 1.0          -> Phi_0(z) = z
    // phi_1(z) = 0.1 * z      -> Phi_1(z) = 0.05 * z^2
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
        max_horizons: 4,
        padding_rule: "zero_thickness_at_max".to_string(),
        lambda: 0.0,
        fidelity: FidelityKind::Unweighted,
        properties,
        basis_tables: Some(basis_tables),
    };

    let mut attrs = meta
        .to_group_attributes()
        .expect("serialize fpca attributes");
    let soilmotif_json = attrs.get("soilmotif").expect("soilmotif key");
    assert_eq!(soilmotif_json["encoding"], "fpca");
    assert!(soilmotif_json["basis_tables"]["soc"]["Phi"].is_array());
    assert!(soilmotif_json["basis_tables"]["soc"]["phi"].is_array());

    let decoded = SoilmotifMetadata::from_group_attributes(&attrs).expect("decode fpca attributes");
    assert_eq!(decoded, meta);

    let table = decoded
        .basis_tables
        .as_ref()
        .expect("basis_tables present")
        .get("soc")
        .expect("soc basis table");
    assert_eq!(table.validate().expect("valid basis table"), (2, 3));

    let core_ref = table.as_core_ref().expect("core BasisTableRef");
    let stock = integral(core_ref, &[2.0, 1.0], 0.0, 20.0).expect("fpca integral");
    assert!((stock - 60.0).abs() < 1e-12);

    let table_json = &mut attrs.get_mut("soilmotif").expect("soilmotif key")["basis_tables"]["soc"];
    table_json["phi"] = Value::Array(vec![]);
    table_json["Phi"] = Value::Array(vec![]);
    let err = SoilmotifMetadata::from_group_attributes(&attrs).unwrap_err();
    assert!(matches!(err, ZarrError::InvalidBasisTable(msg) if msg.starts_with("property 'soc':")));
}

#[test]
fn empty_fpca_basis_table_is_invalid() {
    let table = BasisTableSpec {
        z_grid: vec![0.0, 10.0, 20.0],
        phi: vec![],
        big_phi: vec![],
    };
    let err = table.validate().unwrap_err();
    assert!(matches!(err, ZarrError::InvalidBasisTable(_)));
}

#[test]
fn codec_spec_json_roundtrip() {
    let codecs = [
        CodecSpec::Float32,
        CodecSpec::Float16,
        CodecSpec::BFloat16,
        CodecSpec::FixedScaleOffsetI16 {
            offset: -10.0,
            scale: 0.01,
        },
    ];

    let json = serde_json::to_string(&codecs).expect("serialize codecs");
    assert!(json.contains("\"float32\""));
    assert!(json.contains("\"float16\""));
    assert!(json.contains("\"bfloat16\""));
    assert!(json.contains("\"fixed_scale_offset_i16\""));

    let decoded: Vec<CodecSpec> = serde_json::from_str(&json).expect("deserialize codecs");
    assert_eq!(decoded, codecs);
}

#[test]
fn error_and_validation_checks() {
    let bad_json = serde_json::from_str::<SoilmotifMetadata>("{not json").unwrap_err();
    let err = ZarrError::from(bad_json);
    assert!(err.source().is_some());
    assert!(err.to_string().contains("JSON error"));

    let bad_table = BasisTableSpec {
        z_grid: vec![0.0, 10.0, 10.0],
        phi: vec![1.0, 1.0, 1.0],
        big_phi: vec![0.0, 10.0, 20.0],
    };
    let err = bad_table.validate().unwrap_err();
    assert!(matches!(err, ZarrError::InvalidBasisTable(_)));
    assert!(err.source().is_none());
}
