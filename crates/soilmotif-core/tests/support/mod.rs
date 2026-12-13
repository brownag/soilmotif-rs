//! Shared test support for the checked-in golden vectors.

use serde_json::Value;
use std::fs;
use std::path::PathBuf;

fn golden_path(module: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("tests/golden")
        .join(format!("{module}.json"))
}

/// Load a module's checked-in golden document.
pub fn load_golden(module: &str) -> Value {
    let path = golden_path(module);
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("failed to read {}: {error}", path.display()));
    serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("failed to parse {}: {error}", path.display()))
}

/// Compare JSON values recursively using the tolerances stored in each case.
pub fn assert_golden_cases(document: &Value, mut check: impl FnMut(&str, &Value, f64, f64)) {
    let cases = document["cases"]
        .as_array()
        .expect("golden document field `cases` must be an array");
    for case in cases {
        let name = case["name"]
            .as_str()
            .expect("golden case field `name` must be a string");
        let expected = &case["expected"];
        let rtol = case["rtol"]
            .as_f64()
            .unwrap_or_else(|| panic!("golden case `{name}` field `rtol` must be numeric"));
        let atol = case["atol"]
            .as_f64()
            .unwrap_or_else(|| panic!("golden case `{name}` field `atol` must be numeric"));
        check(name, expected, rtol, atol);
    }
}

/// Assert numeric JSON structures match using `atol + rtol * abs(expected)`.
pub fn assert_numeric_close(
    case_name: &str,
    field: &str,
    actual: &Value,
    expected: &Value,
    rtol: f64,
    atol: f64,
) {
    match (actual, expected) {
        (Value::Number(actual), Value::Number(expected)) => {
            let actual = actual
                .as_f64()
                .unwrap_or_else(|| panic!("case `{case_name}` field `{field}`: actual is not f64"));
            let expected = expected.as_f64().unwrap_or_else(|| {
                panic!("case `{case_name}` field `{field}`: expected is not f64")
            });
            let tolerance = atol + rtol * expected.abs();
            assert!(
                (actual - expected).abs() <= tolerance,
                "case `{case_name}` field `{field}`: actual {actual}, expected {expected}, tolerance {tolerance}"
            );
        }
        (Value::Array(actual), Value::Array(expected)) => {
            assert_eq!(
                actual.len(),
                expected.len(),
                "case `{case_name}` field `{field}`: array lengths differ"
            );
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert_numeric_close(
                    case_name,
                    &format!("{field}[{index}]"),
                    actual,
                    expected,
                    rtol,
                    atol,
                );
            }
        }
        (Value::Object(actual), Value::Object(expected)) => {
            for (key, expected) in expected {
                let nested_field = if field.is_empty() {
                    key.clone()
                } else {
                    format!("{field}.{key}")
                };
                let actual = actual.get(key).unwrap_or_else(|| {
                    panic!("case `{case_name}` field `{nested_field}`: missing actual value")
                });
                assert_numeric_close(case_name, &nested_field, actual, expected, rtol, atol);
            }
        }
        _ => assert_eq!(
            actual, expected,
            "case `{case_name}` field `{field}`: value differs"
        ),
    }
}

#[test]
fn loads_and_compares_checked_in_spline_golden() {
    let document = load_golden("spline");
    assert_eq!(document["module"], "spline");
    assert_golden_cases(&document, |name, expected, rtol, atol| {
        assert_numeric_close(name, "", expected, expected, rtol, atol);
    });
}

#[test]
fn compares_numeric_values_using_expected_magnitude() {
    assert_numeric_close(
        "tolerance_case",
        "value",
        &serde_json::json!(100.0005),
        &serde_json::json!(100.0),
        1e-5,
        0.0,
    );
}

#[test]
#[should_panic(expected = "case `diagnostic_case` field `expected.value`")]
fn reports_case_and_field_on_numeric_mismatch() {
    assert_numeric_close(
        "diagnostic_case",
        "expected.value",
        &serde_json::json!(2.0),
        &serde_json::json!(1.0),
        0.0,
        0.0,
    );
}
