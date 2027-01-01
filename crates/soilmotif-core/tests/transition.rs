mod support;

use proptest::prelude::*;
use serde_json::{json, Value};
use soilmotif_core::composition::{check_bounded, close_row, reporting_step, RowStatus};
use soilmotif_core::transition::{
    evaluate, fit, interval_mean, overshoot, Domain, Scale, TransitionError, TransitionRef, Widths,
};

const PERCENT: Domain = Domain::Composition { total: 100.0 };
const HALF: Widths<'static> = Widths {
    relative: 0.5,
    below_cm: None,
};

struct Owned {
    top: Vec<f64>,
    bottom: Vec<f64>,
    parts: usize,
    domain: Domain,
    scale: Scale,
    plateau: Vec<f64>,
    upper: Vec<f64>,
    lower: Vec<f64>,
}

impl Owned {
    fn new(
        top: &[f64],
        bottom: &[f64],
        means: &[f64],
        domain: Domain,
        scale: Scale,
        widths: Widths<'_>,
    ) -> Result<Self, TransitionError> {
        let n = top.len();
        let mut o = Self {
            top: top.to_vec(),
            bottom: bottom.to_vec(),
            parts: means.len() / n,
            domain,
            scale,
            plateau: vec![0.0; means.len()],
            upper: vec![0.0; n],
            lower: vec![0.0; n],
        };
        fit(
            top,
            bottom,
            means,
            o.parts,
            domain,
            scale,
            widths,
            &mut o.plateau,
            &mut o.upper,
            &mut o.lower,
        )?;
        Ok(o)
    }

    fn view(&self) -> TransitionRef<'_> {
        TransitionRef {
            top: &self.top,
            bottom: &self.bottom,
            plateau: &self.plateau,
            upper: &self.upper,
            lower: &self.lower,
            parts: self.parts,
            domain: self.domain,
            scale: self.scale,
        }
    }

    fn at(&self, depths: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; depths.len() * self.parts];
        evaluate(&self.view(), depths, &mut out).unwrap();
        out
    }

    fn mean(&self, z0: f64, z1: f64, density: Option<&[f64]>) -> Vec<f64> {
        let mut out = vec![0.0; self.parts];
        interval_mean(&self.view(), &[z0], &[z1], density, &mut out).unwrap();
        out
    }
}

fn floats(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(floats).collect(),
        _ => vec![v.as_f64().unwrap()],
    }
}

fn rows(flat: &[f64], parts: usize) -> Value {
    json!(flat.chunks(parts).collect::<Vec<_>>())
}

#[test]
fn matches_the_python_reference() {
    let document = support::load_golden("transition");
    for case in document["cases"].as_array().unwrap() {
        let (name, i) = (case["name"].as_str().unwrap(), &case["inputs"]);
        let d = &i["domain"];
        let domain = if d[0] == "composition" {
            Domain::Composition {
                total: d[1].as_f64().unwrap(),
            }
        } else {
            Domain::Bounded {
                low: d[1].as_f64().unwrap(),
                high: d[2].as_f64().unwrap(),
            }
        };
        let scale = if i["scale"] == "original" {
            Scale::Original
        } else {
            Scale::LogRatio
        };
        // The reference lists one width per boundary; the last horizon has none.
        let below = (!i["widths"].is_null()).then(|| {
            let mut w = floats(&i["widths"]);
            w.push(f64::NAN);
            w
        });
        let f = Owned::new(
            &floats(&i["top"]),
            &floats(&i["bottom"]),
            &floats(&i["means"]),
            domain,
            scale,
            Widths {
                relative: i["relative"].as_f64().unwrap(),
                below_cm: below.as_deref(),
            },
        )
        .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        let (z, density) = (floats(&i["interval"]), floats(&i["density"]));
        let actual = json!({
            "plateau": rows(&f.plateau, f.parts),
            "upper": f.upper,
            "lower": f.lower,
            "values": rows(&f.at(&floats(&i["depths"])), f.parts),
            "mean_depth": f.mean(z[0], z[1], None),
            "mean_mass": f.mean(z[0], z[1], Some(&density)),
        });
        support::assert_numeric_close(
            name,
            "",
            &actual,
            &case["expected"],
            case["rtol"].as_f64().unwrap(),
            case["atol"].as_f64().unwrap(),
        );
    }
}

#[test]
fn a_zero_is_kept_in_original_units_and_refused_in_log_ratios() {
    let means = [90.0, 10.0, 0.0, 50.0, 30.0, 20.0];
    let (top, bottom) = ([0.0, 10.0], [10.0, 30.0]);
    let f = Owned::new(&top, &bottom, &means, PERCENT, Scale::Original, HALF).unwrap();
    assert_eq!((f.plateau[2], f.lower[0], f.upper[1]), (0.0, 0.0, 0.0));
    assert_eq!(
        Owned::new(&top, &bottom, &means, PERCENT, Scale::LogRatio, HALF).err(),
        Some(TransitionError::AtLimit {
            horizon: 0,
            part: 2
        })
    );
}

#[test]
fn nothing_is_extrapolated_or_bridged() {
    let means = [20.0, 30.0, 50.0, 40.0, 40.0, 20.0];
    for scale in [Scale::Original, Scale::LogRatio] {
        let f = Owned::new(&[5.0, 30.0], &[20.0, 40.0], &means, PERCENT, scale, HALF).unwrap();
        for z in [4.9, 25.0, 40.1, f64::NAN] {
            assert!(f.at(&[z]).iter().all(|v| v.is_nan()), "{z}");
        }
        assert!((f.at(&[20.0])[0] - 20.0).abs() < 1e-9);
        for (a, b) in [
            (0.0, 10.0),
            (10.0, 35.0),
            (35.0, 41.0),
            (10.0, 10.0),
            (22.0, 28.0),
        ] {
            assert!(f.mean(a, b, None)[0].is_nan(), "{a} {b}");
        }
        assert!(f.mean(6.0, 9.0, Some(&[1.0, f64::NAN]))[0].is_finite());
        assert!(f.mean(31.0, 35.0, Some(&[1.0, f64::NAN]))[0].is_nan());
        assert!(f.mean(6.0, 9.0, Some(&[0.0, 1.0]))[0].is_nan());
    }
}

#[test]
fn invalid_calls_name_the_horizon() {
    let run = |top: &[f64], bottom: &[f64], means: &[f64], widths| {
        Owned::new(top, bottom, means, PERCENT, Scale::Original, widths).err()
    };
    use TransitionError::*;
    let ok = [50.0, 50.0, 50.0, 50.0];
    assert_eq!(
        run(&[0.0, 5.0], &[10.0, 20.0], &ok, HALF),
        Some(InvalidGeometry { horizon: 1 })
    );
    assert_eq!(
        run(&[0.0, 10.0], &[10.0, 20.0], &[50.0, 50.0, 50.0, 49.0], HALF),
        Some(NotClosed { horizon: 1 })
    );
    assert_eq!(
        run(
            &[0.0, 10.0],
            &[10.0, 20.0],
            &[50.0, 50.0, -1.0, 101.0],
            HALF
        ),
        Some(OutsideLimits {
            horizon: 1,
            part: 0
        })
    );
    let wide = Widths {
        relative: 1.1,
        below_cm: None,
    };
    assert_eq!(
        run(&[0.0], &[10.0], &[50.0, 50.0], wide),
        Some(InvalidWidth)
    );
}

#[test]
fn composition_input_rules() {
    let mut out = [0.0; 3];
    let mut run =
        |row: [f64; 3], r: Option<&[f64]>| (close_row(&row, 100.0, 2.0, r, &mut out).unwrap(), out);
    assert_eq!(run([60.0, 40.0, 2.0], None).0, RowStatus::Usable);
    assert_eq!(run([60.0, 40.0, 2.1], None).0, RowStatus::SumOutOfRange);
    assert_eq!(run([0.0; 3], None).0, RowStatus::SumOutOfRange);
    assert_eq!(run([101.0, -1.0, 0.0], None).0, RowStatus::Negative);
    let (status, row) = run([50.0, f64::NAN, 50.0], None);
    assert!(status == RowStatus::Missing && row.iter().all(|v| v.is_nan()));
    let (_, row) = run([90.0, 10.0, 0.0], Some(&[0.05; 3]));
    assert_eq!(row[2], 0.05);
    assert!((row.iter().sum::<f64>() - 100.0).abs() < 1e-12);
    assert!((row[0] / row[1] - 9.0).abs() < 1e-12);

    // Rescaling never goes past the total, for any accepted sum.
    for total in [1.0, 100.0, 1000.0] {
        for i in 9800..=10200 {
            let mut out = [0.0; 3];
            let row = [f64::from(i) * total / 10000.0, 0.0, 0.0];
            close_row(&row, total, 0.02 * total, None, &mut out).unwrap();
            assert!(
                (out[0] - total).abs() < 1e-12 * total && out[0] <= total,
                "{row:?}"
            );
        }
    }

    let bounded = |v, r| check_bounded(v, 0.0, 14.0, r);
    assert_eq!(bounded(0.0, Some(0.05)), (RowStatus::Usable, 0.05));
    assert_eq!(bounded(14.0, Some(0.5)), (RowStatus::Usable, 13.5));
    assert_eq!(bounded(0.0, None), (RowStatus::Usable, 0.0));
    assert_eq!(bounded(14.1, None).0, RowStatus::OutsideLimits);
    assert_eq!(bounded(f64::NAN, None).0, RowStatus::Missing);

    assert_eq!(reporting_step(&[1.0, f64::NAN, 25.0]), Some(1.0));
    assert_eq!(reporting_step(&[1.0, f64::from(33.4_f32)]), Some(0.1));
    assert_eq!(reporting_step(&[0.01, 80.0]), Some(0.01));
    assert_eq!(reporting_step(&[1.0 / 3.0]), None);
    assert_eq!(reporting_step(&[500_000.25]), Some(0.01));
    assert_eq!(reporting_step(&[f64::from(99.99_f32)]), Some(0.01));
    assert_eq!(reporting_step(&[1234.0001]), Some(0.0001));
    assert_eq!(reporting_step(&[500_000.0001]), Some(0.0001));
    assert_eq!(reporting_step(&[100.0 - 33.4]), Some(0.1));
    assert_eq!(reporting_step(&[f64::NAN]), None);
}

/// Sums that are off by rounding, such as parts stored as `f32`, fit on both scales.
#[test]
fn rows_with_rounded_sums_fit() {
    let third = f64::from(100.0_f32 / 3.0);
    let rows: [[f64; 3]; 3] = [
        [33.33333, 33.33333, 33.33333],
        [third; 3],
        [
            f64::from(0.7_f32) * 100.0,
            f64::from(0.2_f32) * 100.0,
            f64::from(0.1_f32) * 100.0,
        ],
    ];
    let domain = Domain::Composition { total: 100.0 };
    for scale in [Scale::Original, Scale::LogRatio] {
        for row in rows {
            let means = [[60.0, 30.0, 10.0], row].concat();
            let f = Owned::new(&[0.0, 10.0], &[10.0, 40.0], &means, domain, scale, HALF).unwrap();
            for (a, b) in f.mean(10.0, 40.0, None).iter().zip(row) {
                assert!((a - b).abs() < 1e-4, "{scale:?} {a} {b}");
            }
            assert!((f.at(&[12.0]).iter().sum::<f64>() - 100.0).abs() < 1e-9);
        }
    }
    let whole = [100.0 * (1.0 + 4.0 * f64::EPSILON), 0.0, 0.0];
    assert!(Owned::new(&[0.0], &[10.0], &whole, domain, Scale::Original, HALF).is_ok());
}

/// No tolerance makes a row without any part usable.
#[test]
fn an_empty_row_is_never_usable() {
    let mut out = [0.0; 3];
    let status = close_row(&[0.0; 3], 100.0, 100.0 - 1e-9, None, &mut out).unwrap();
    assert_eq!(status, RowStatus::SumOutOfRange);
    assert!(out.iter().all(|v| v.is_nan()));
}

/// Stored fits can be changed by a codec, or come from elsewhere.
#[test]
fn a_fit_that_breaks_the_model_is_refused() {
    let domain = Domain::Composition { total: 100.0 };
    let check = |plateau: &[f64], upper: &[f64], lower: &[f64]| {
        let fit = TransitionRef {
            top: &[0.0, 10.0],
            bottom: &[10.0, 30.0],
            plateau,
            upper,
            lower,
            parts: 2,
            domain,
            scale: Scale::Original,
        };
        fit.validate()
    };
    let ok = [60.0, 40.0, 30.0, 70.0];
    assert_eq!(check(&ok, &[0.0, 0.2], &[0.3, 0.0]), Ok(()));
    assert_eq!(check(&ok, &[0.0; 2], &[0.0; 2]), Ok(()));
    let bad = Err(TransitionError::InvalidFit);
    // A ramp on one side only would leave a kink.
    assert_eq!(check(&ok, &[0.0, 0.2], &[0.0; 2]), bad);
    assert_eq!(check(&ok, &[0.0; 2], &[0.3, 0.0]), bad);
    // Parts that do not sum to the total.
    assert_eq!(check(&[60.0, 40.03, 30.0, 70.0], &[0.0; 2], &[0.0; 2]), bad);
}

proptest! {
    /// Averages match, values stay possible, and parts sum to the total, on both
    /// scales and for any widths.
    #[test]
    fn fitted_curves_are_possible(
        raw in proptest::collection::vec((1.0_f64..60.0, proptest::collection::vec(0.05_f64..100.0, 4)), 1..8),
        relative in 0.0_f64..=1.0,
        log_ratio: bool,
    ) {
        let (mut top, mut bottom, mut means, mut z) = (vec![], vec![], vec![], 0.0);
        for (h, row) in &raw {
            top.push(z);
            z += h;
            bottom.push(z);
            let sum: f64 = row.iter().sum();
            means.extend(row.iter().map(|v| v * 100.0 / sum));
        }
        let scale = if log_ratio { Scale::LogRatio } else { Scale::Original };
        let f = Owned::new(&top, &bottom, &means, PERCENT, scale, Widths { relative, below_cm: None }).unwrap();
        for k in 0..top.len() {
            for (a, b) in f.mean(top[k], bottom[k], None).iter().zip(&means[k * 4..]) {
                prop_assert!((a - b).abs() < 2e-7, "{a} {b}");
            }
        }
        let depths: Vec<f64> = (0..=200).map(|i| (z * f64::from(i) / 200.0).min(z)).collect();
        for row in f.at(&depths).chunks(4) {
            prop_assert!(row.iter().all(|&v| (0.0..=100.0 + 1e-9).contains(&v)));
            prop_assert!((row.iter().sum::<f64>() - 100.0).abs() < 1e-8);
        }
        let mut over = vec![0.0; top.len()];
        overshoot(&f.view(), &means, &mut over).unwrap();
        prop_assert!(over.iter().all(|&v| (0.0..100.0).contains(&v)));
    }
}
