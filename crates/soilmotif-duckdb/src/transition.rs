//! Plateau-and-transition profiles as scalar SQL functions.
//!
//! `sm_fit_transition`, `sm_transition_at`, `sm_transition_mean` and
//! `sm_reporting_step`. NULL arguments give NULL; an empty list means "not given".

#[cfg(feature = "extension")]
pub fn register(con: &duckdb::Connection) -> Result<(), Box<dyn std::error::Error>> {
    con.register_scalar_function::<imp::FitTransition>("sm_fit_transition")?;
    con.register_scalar_function::<imp::TransitionAt>("sm_transition_at")?;
    con.register_scalar_function::<imp::TransitionMean>("sm_transition_mean")?;
    con.register_scalar_function::<imp::ReportingStep>("sm_reporting_step")?;
    Ok(())
}

/// The fit itself, without DuckDB types.
#[cfg_attr(not(feature = "extension"), allow(dead_code))]
mod profile {
    use soilmotif_core::composition::{check_bounded, close_row, RowStatus};
    use soilmotif_core::transition::{
        fit, overshoot, Domain, Scale, TransitionError, TransitionRef, Widths, MAX_PARTS,
    };

    /// Accepted distance of a sum from the total, as a share of the total.
    const TOLERANCE: f64 = 0.02;

    pub(super) type Values = Vec<Option<f64>>;

    pub(super) fn domain(parts: usize, low: f64, high: f64) -> Result<Domain, String> {
        if !(low.is_finite() && high.is_finite() && low < high) {
            return Err("low must be below high".into());
        }
        match parts {
            1 => Ok(Domain::Bounded { low, high }),
            2..=MAX_PARTS if low == 0.0 => Ok(Domain::Composition { total: high }),
            2..=MAX_PARTS => Err("low must be 0 for two or more parts, which sum to high".into()),
            _ => Err(format!("needs 1 to {MAX_PARTS} parts, got {parts}")),
        }
    }

    pub(super) fn scale(name: &str) -> Result<Scale, String> {
        match name {
            "original" => Ok(Scale::Original),
            "log_ratio" => Ok(Scale::LogRatio),
            other => Err(format!("unknown scale '{other}' (original|log_ratio)")),
        }
    }

    pub(super) struct Settings<'a> {
        pub(super) scale: &'a str,
        pub(super) width: f64,
        pub(super) width_below: &'a [Option<f64>],
        pub(super) replacement: &'a [f64],
        pub(super) low: f64,
        pub(super) high: f64,
    }

    /// Lists run over all input horizons; those left out have NULL numbers.
    pub(super) struct Fitted {
        pub(super) top: Values,
        pub(super) bottom: Values,
        pub(super) plateau: Vec<Values>,
        pub(super) upper: Values,
        pub(super) lower: Values,
        pub(super) overshoot: Values,
        pub(super) status: Vec<&'static str>,
        pub(super) low: f64,
        pub(super) high: f64,
        pub(super) scale: String,
    }

    pub(super) fn describe(e: TransitionError, used: &[usize]) -> String {
        use TransitionError::*;
        let horizon = |k: usize| used[k] + 1;
        match e {
            AtLimit { horizon: k, part } => format!(
                "horizon {}, part {}: a value on a limit, such as 0, cannot be used in a log-ratio fit. Give a replacement value, or use scale 'original'",
                horizon(k),
                part + 1
            ),
            InvalidGeometry { horizon: k } => format!(
                "horizon {} has no thickness or overlaps the one above",
                horizon(k)
            ),
            InvalidDimensions => format!("{} horizons are more than supported", used.len()),
            NonFiniteInput { horizon: k } => format!("horizon {} has a non-finite depth", horizon(k)),
            NotConverged => {
                "the log-ratio fit did not reach the averages; use a narrower width or scale 'original'"
                    .into()
            }
            InvalidFit => "not a valid fit: a value is outside the limits, the parts do not sum to the total, or the ramps do not match".into(),
            other => format!("{other:?}"),
        }
    }

    pub(super) fn fit_profile(
        top: Vec<f64>,
        bottom: Vec<f64>,
        parts: &[Values],
        o: &Settings<'_>,
    ) -> Result<Fitted, String> {
        let (n, d) = (top.len(), parts.len());
        if n == 0 {
            return Err("empty list".into());
        }
        if bottom.len() != n || parts.iter().any(|p| p.len() != n) {
            return Err("list lengths differ".into());
        }
        if !o.width_below.is_empty() && o.width_below.len() != n {
            return Err("width_below needs one value per horizon".into());
        }
        let bad_cm = |w: &f64| *w < 0.0 || w.is_infinite();
        if !(0.0..=1.0).contains(&o.width) || o.width_below.iter().flatten().any(bad_cm) {
            return Err("width must be from 0 to 1, and widths in cm not negative".into());
        }
        let (domain, scale) = (domain(d, o.low, o.high)?, scale(o.scale)?);
        let replacement = match o.replacement {
            [] => None,
            &[one] => Some(vec![one; d]),
            many if many.len() == d => Some(many.to_vec()),
            _ => return Err("replacement needs one value, or one per part".into()),
        };
        if let Some(r) = &replacement {
            let room = if d == 1 {
                (o.high - o.low) / 2.0
            } else {
                o.high
            };
            if !r.iter().all(|&v| v > 0.0) || r.iter().sum::<f64>() >= room {
                return Err("replacement must be positive and inside the limits".into());
            }
        }

        let mut status = Vec::with_capacity(n);
        let (mut used, mut means) = (Vec::new(), Vec::new());
        let mut closed = vec![0.0; d];
        for k in 0..n {
            let row: Vec<f64> = parts.iter().map(|p| p[k].unwrap_or(f64::NAN)).collect();
            let state = match domain {
                Domain::Composition { total } => {
                    let r = replacement.as_deref();
                    close_row(&row, total, TOLERANCE * total, r, &mut closed)
                        .map_err(|e| format!("{e:?}"))?
                }
                Domain::Bounded { low, high } => {
                    let r = replacement.as_ref().map(|r| r[0]);
                    let (state, value) = check_bounded(row[0], low, high, r);
                    closed[0] = value;
                    state
                }
            };
            status.push(state.name());
            if state == RowStatus::Usable {
                used.push(k);
                means.extend_from_slice(&closed);
            }
        }

        let pick = |v: &[f64]| used.iter().map(|&k| v[k]).collect::<Vec<_>>();
        let (t, b) = (pick(&top), pick(&bottom));
        let m = used.len();
        let (mut p, mut upper, mut lower) = (vec![0.0; m * d], vec![0.0; m], vec![0.0; m]);
        let mut over = vec![0.0; m];
        if m > 0 {
            let below: Option<Vec<f64>> = (!o.width_below.is_empty()).then(|| {
                used.iter()
                    .map(|&k| o.width_below[k].unwrap_or(f64::NAN))
                    .collect()
            });
            let widths = Widths {
                relative: o.width,
                below_cm: below.as_deref(),
            };
            fit(
                &t, &b, &means, d, domain, scale, widths, &mut p, &mut upper, &mut lower,
            )
            .map_err(|e| describe(e, &used))?;
            let profile = TransitionRef {
                top: &t,
                bottom: &b,
                plateau: &p,
                upper: &upper,
                lower: &lower,
                parts: d,
                domain,
                scale,
            };
            overshoot(&profile, &means, &mut over).map_err(|e| describe(e, &used))?;
        }
        let spread = |f: &dyn Fn(usize) -> f64| {
            let mut out = vec![None; n];
            for (i, &k) in used.iter().enumerate() {
                out[k] = Some(f(i));
            }
            out
        };
        Ok(Fitted {
            plateau: (0..d).map(|j| spread(&|i| p[i * d + j])).collect(),
            upper: spread(&|i| upper[i]),
            lower: spread(&|i| lower[i]),
            overshoot: spread(&|i| over[i]),
            top: top.into_iter().map(Some).collect(),
            bottom: bottom.into_iter().map(Some).collect(),
            status,
            low: o.low,
            high: o.high,
            scale: o.scale.to_string(),
        })
    }
}

#[cfg(feature = "extension")]
mod imp {
    use duckdb::core::{DataChunkHandle, Inserter, ListVector, LogicalTypeHandle, LogicalTypeId};
    use duckdb::vscalar::{ScalarFunctionSignature, VScalar};
    use duckdb::vtab::arrow::WritableVector;
    use soilmotif_core::composition::reporting_step;
    use soilmotif_core::transition::{evaluate, interval_mean, Domain, Scale, TransitionRef};

    use super::profile::{describe, domain, fit_profile, scale, Fitted, Settings, Values};
    use crate::scalar::imp::{
        doubles, fail, list_of, lists_checked, no_nulls, strings, texts, ty, values, write_list,
        Res,
    };

    fn nested() -> LogicalTypeHandle {
        LogicalTypeHandle::list(&list_of(LogicalTypeId::Double))
    }

    fn fit_type() -> LogicalTypeHandle {
        use LogicalTypeId::{Double, Varchar};
        LogicalTypeHandle::struct_type(&[
            ("top", list_of(Double)),
            ("bottom", list_of(Double)),
            ("plateau", nested()),
            ("upper", list_of(Double)),
            ("lower", list_of(Double)),
            ("overshoot", list_of(Double)),
            ("status", list_of(Varchar)),
            ("low", ty(Double)),
            ("high", ty(Double)),
            ("scale", ty(Varchar)),
        ])
    }

    /// `out[row][outer][inner]`.
    fn nested_lists(lv: &ListVector, n: usize) -> Vec<Option<Vec<Option<Values>>>> {
        let inner = lists_checked::<f64>(&lv.list_child(), lv.len());
        (0..n)
            .map(|i| {
                (!lv.row_is_null(i as u64)).then(|| {
                    let (off, len) = lv.get_entry(i);
                    inner[off..off + len].to_vec()
                })
            })
            .collect()
    }

    /// Write lists whose elements can be NULL.
    fn write_values(lv: &mut ListVector, rows: &[Option<&Values>]) {
        let filled: Vec<_> = rows
            .iter()
            .map(|r| r.map(|v| v.iter().map(|x| x.unwrap_or(0.0)).collect()))
            .collect();
        write_list::<f64>(lv, &filled);
        let all: Vec<_> = rows.iter().flatten().flat_map(|v| v.iter()).collect();
        if !all.is_empty() {
            let mut child = lv.child(all.len());
            for (k, v) in all.iter().enumerate() {
                if v.is_none() {
                    child.set_null(k);
                }
            }
        }
    }

    /// Give each row its share of `lens` consecutive child elements.
    fn set_entries(lv: &mut ListVector, lens: impl Iterator<Item = Option<usize>>) {
        let mut off = 0;
        for (i, len) in lens.enumerate() {
            match len {
                Some(len) => {
                    lv.set_entry(i, off, len);
                    off += len;
                }
                None => lv.set_null(i),
            }
        }
    }

    fn write_nested(lv: &mut ListVector, fits: &[Option<Fitted>]) {
        let parts: Vec<_> = fits
            .iter()
            .flatten()
            .flat_map(|f| &f.plateau)
            .map(Some)
            .collect();
        lv.set_len(parts.len());
        write_values(&mut lv.list_child(), &parts);
        set_entries(lv, fits.iter().map(|f| f.as_ref().map(|f| f.plateau.len())));
    }

    fn write_status(lv: &mut ListVector, fits: &[Option<Fitted>]) {
        let all: Vec<_> = fits.iter().flatten().flat_map(|f| &f.status).collect();
        lv.set_len(all.len());
        let child = lv.child(all.len());
        for (k, status) in all.into_iter().enumerate() {
            child.insert(k, *status);
        }
        set_entries(lv, fits.iter().map(|f| f.as_ref().map(|f| f.status.len())));
    }

    pub struct FitTransition;
    impl VScalar for FitTransition {
        type State = ();
        fn invoke(_: &(), input: &mut DataChunkHandle, out: &mut dyn WritableVector) -> Res<()> {
            const F: &str = "sm_fit_transition";
            let (n, args) = (input.len(), input.num_columns());
            let top = lists_checked::<f64>(&input.list_vector(0), n);
            let bottom = lists_checked::<f64>(&input.list_vector(1), n);
            let parts = nested_lists(&input.list_vector(2), n);
            let scales = (args > 3).then(|| strings(input, 3));
            let widths = (args > 3).then(|| doubles(input, 4));
            let below = (args > 5).then(|| lists_checked::<f64>(&input.list_vector(5), n));
            let replace = (args > 5).then(|| lists_checked::<f64>(&input.list_vector(6), n));
            let limits = (args > 5).then(|| (doubles(input, 7), doubles(input, 8)));

            let mut fits: Vec<Option<Fitted>> = Vec::with_capacity(n);
            for i in 0..n {
                // A NULL in any argument gives NULL.
                let row = || {
                    Some((
                        top[i].as_ref()?,
                        bottom[i].as_ref()?,
                        parts[i].as_ref()?,
                        match &scales {
                            Some(s) => s[i].as_deref()?,
                            None => "original",
                        },
                        match &widths {
                            Some(w) => w[i]?,
                            None => 0.5,
                        },
                        match &below {
                            Some(w) => w[i].as_deref()?,
                            None => &[],
                        },
                        match &replace {
                            Some(r) => r[i].as_deref()?,
                            None => &[],
                        },
                        match &limits {
                            Some((low, high)) => (low[i]?, high[i]?),
                            None => (0.0, 100.0),
                        },
                    ))
                };
                let Some((t, b, p, scale, width, width_below, r, (low, high))) = row() else {
                    fits.push(None);
                    continue;
                };
                let parts: Vec<Values> = p
                    .iter()
                    .cloned()
                    .collect::<Option<_>>()
                    .ok_or_else(|| fail(F, i, "NULL list in parts"))?;
                let settings = Settings {
                    scale,
                    width,
                    width_below,
                    replacement: &no_nulls(F, i, "replacement", r)?,
                    low,
                    high,
                };
                let (t, b) = (no_nulls(F, i, "tops", t)?, no_nulls(F, i, "bottoms", b)?);
                let fitted = fit_profile(t, b, &parts, &settings).map_err(|e| fail(F, i, e))?;
                fits.push(Some(fitted));
            }

            let mut sv = out.struct_vector();
            type Column = fn(&Fitted) -> &Values;
            let columns: [(usize, Column); 5] = [
                (0, |f| &f.top),
                (1, |f| &f.bottom),
                (3, |f| &f.upper),
                (4, |f| &f.lower),
                (5, |f| &f.overshoot),
            ];
            for (child, get) in columns {
                let rows: Vec<_> = fits.iter().map(|x| x.as_ref().map(get)).collect();
                write_values(&mut sv.list_vector_child(child), &rows);
            }
            write_nested(&mut sv.list_vector_child(2), &fits);
            write_status(&mut sv.list_vector_child(6), &fits);
            for (child, get) in [(7, (|f| f.low) as fn(&Fitted) -> f64), (8, |f| f.high)] {
                let mut v = sv.child(child, n);
                // SAFETY: DOUBLE child with capacity for `n` rows.
                let v = unsafe { v.as_mut_slice_with_len::<f64>(n) };
                for (v, f) in v.iter_mut().zip(&fits) {
                    *v = f.as_ref().map_or(0.0, get);
                }
            }
            let scales = sv.child(9, n);
            for (i, f) in fits.iter().enumerate() {
                match f {
                    Some(f) => scales.insert(i, f.scale.as_str()),
                    None => {
                        // DuckDB reads fields without a look at the struct, so an unset
                        // string field would be a wild pointer.
                        for child in 7..=9 {
                            sv.child(child, n).set_null(i);
                        }
                        sv.set_null(i);
                    }
                }
            }
            Ok(())
        }
        fn signatures() -> Vec<ScalarFunctionSignature> {
            use LogicalTypeId::{Double, Varchar};
            let lists = || vec![list_of(Double), list_of(Double), nested()];
            let mut five = lists();
            five.extend([ty(Varchar), ty(Double)]);
            let mut nine = lists();
            nine.extend([
                ty(Varchar),
                ty(Double),
                list_of(Double),
                list_of(Double),
                ty(Double),
                ty(Double),
            ]);
            [lists(), five, nine]
                .into_iter()
                .map(|p| ScalarFunctionSignature::exact(p, fit_type()))
                .collect()
        }
    }

    /// A fit from SQL. Horizons that were left out stay out.
    struct Stored {
        used: Vec<usize>,
        horizons: usize,
        top: Vec<f64>,
        bottom: Vec<f64>,
        plateau: Vec<f64>,
        upper: Vec<f64>,
        lower: Vec<f64>,
        parts: usize,
        domain: Domain,
        scale: Scale,
    }

    impl Stored {
        fn profile(&self) -> TransitionRef<'_> {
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
    }

    /// Fits in column 0. NULL for a NULL fit and for one without a usable horizon.
    fn stored(func: &str, input: &DataChunkHandle) -> Res<Vec<Option<Stored>>> {
        let n = input.len();
        let sv = input.struct_vector(0);
        let list = |k: usize| lists_checked::<f64>(&sv.list_vector_child(k), n);
        let (top, bottom, upper, lower) = (list(0), list(1), list(3), list(4));
        let plateau = nested_lists(&sv.list_vector_child(2), n);
        let number = |k: usize| values(&sv.child(k, n), n);
        let (low, high) = (number(7), number(8));
        let scales = texts(&sv.child(9, n), n);
        (0..n)
            .map(|i| {
                if sv.row_is_null(i as u64) {
                    return Ok(None);
                }
                let row = || {
                    let plateau: Vec<&Values> = plateau[i]
                        .as_ref()?
                        .iter()
                        .map(Option::as_ref)
                        .collect::<Option<_>>()?;
                    let (top, bottom) = (top[i].as_ref()?, bottom[i].as_ref()?);
                    let (upper, lower) = (upper[i].as_ref()?, lower[i].as_ref()?);
                    let horizons = top.len();
                    let same = [bottom, upper, lower].iter().all(|v| v.len() == horizons)
                        && plateau.iter().all(|v| v.len() == horizons);
                    if !same {
                        return None;
                    }
                    let used: Vec<usize> = (0..horizons).filter(|&k| upper[k].is_some()).collect();
                    let pick = |v: &Values| used.iter().map(|&k| v[k]).collect::<Option<Vec<_>>>();
                    Some(Stored {
                        top: pick(top)?,
                        bottom: pick(bottom)?,
                        upper: pick(upper)?,
                        lower: pick(lower)?,
                        plateau: used
                            .iter()
                            .flat_map(|&k| plateau.iter().map(move |p| p[k]))
                            .collect::<Option<_>>()?,
                        parts: plateau.len(),
                        domain: domain(plateau.len(), low[i]?, high[i]?).ok()?,
                        scale: scale(scales[i].as_deref()?).ok()?,
                        horizons,
                        used,
                    })
                };
                let fit = row().ok_or_else(|| fail(func, i, "not a fit from sm_fit_transition"))?;
                Ok((!fit.used.is_empty()).then_some(fit))
            })
            .collect()
    }

    /// Write one value per part, or NULL where the fit does not cover the depth.
    fn write_parts(out: &mut dyn WritableVector, rows: Vec<Option<Vec<f64>>>) {
        let rows: Vec<_> = rows
            .into_iter()
            .map(|r| r.filter(|v| v.iter().all(|v| !v.is_nan())))
            .collect();
        write_list(&mut out.list_vector(), &rows);
    }

    pub struct TransitionAt;
    impl VScalar for TransitionAt {
        type State = ();
        fn invoke(_: &(), input: &mut DataChunkHandle, out: &mut dyn WritableVector) -> Res<()> {
            const F: &str = "sm_transition_at";
            let (fits, depth) = (stored(F, input)?, doubles(input, 1));
            let rows = fits.iter().zip(depth).enumerate().map(|(i, row)| {
                let (Some(fit), Some(z)) = row else {
                    return Ok(None);
                };
                let mut v = vec![0.0; fit.parts];
                evaluate(&fit.profile(), &[z], &mut v)
                    .map_err(|e| fail(F, i, describe(e, &fit.used)))?;
                Ok(Some(v))
            });
            write_parts(out, rows.collect::<Res<_>>()?);
            Ok(())
        }
        fn signatures() -> Vec<ScalarFunctionSignature> {
            use LogicalTypeId::Double;
            vec![ScalarFunctionSignature::exact(
                vec![fit_type(), ty(Double)],
                list_of(Double),
            )]
        }
    }

    pub struct TransitionMean;
    impl VScalar for TransitionMean {
        type State = ();
        fn invoke(_: &(), input: &mut DataChunkHandle, out: &mut dyn WritableVector) -> Res<()> {
            const F: &str = "sm_transition_mean";
            let n = input.len();
            let (fits, a, b) = (stored(F, input)?, doubles(input, 1), doubles(input, 2));
            let density =
                (input.num_columns() > 3).then(|| lists_checked::<f64>(&input.list_vector(3), n));
            let mut rows = Vec::with_capacity(n);
            for i in 0..n {
                let (Some(fit), Some(a), Some(b)) = (&fits[i], a[i], b[i]) else {
                    rows.push(None);
                    continue;
                };
                let density = match density.as_ref().map(|d| &d[i]) {
                    None => None,
                    Some(None) => {
                        rows.push(None);
                        continue;
                    }
                    Some(Some(d)) if d.len() != fit.horizons => {
                        return Err(fail(F, i, "density needs one value per horizon"));
                    }
                    Some(Some(d)) => {
                        let d: Vec<f64> =
                            fit.used.iter().map(|&k| d[k].unwrap_or(f64::NAN)).collect();
                        if d.iter().any(|&d| d < 0.0 || d.is_infinite()) {
                            return Err(fail(F, i, "density must be finite and not negative"));
                        }
                        Some(d)
                    }
                };
                let mut v = vec![0.0; fit.parts];
                interval_mean(&fit.profile(), &[a], &[b], density.as_deref(), &mut v)
                    .map_err(|e| fail(F, i, describe(e, &fit.used)))?;
                rows.push(Some(v));
            }
            write_parts(out, rows);
            Ok(())
        }
        fn signatures() -> Vec<ScalarFunctionSignature> {
            use LogicalTypeId::Double;
            let three = || vec![fit_type(), ty(Double), ty(Double)];
            let mut four = three();
            four.push(list_of(Double));
            [three(), four]
                .into_iter()
                .map(|p| ScalarFunctionSignature::exact(p, list_of(Double)))
                .collect()
        }
    }

    pub struct ReportingStep;
    impl VScalar for ReportingStep {
        type State = ();
        fn invoke(_: &(), input: &mut DataChunkHandle, out: &mut dyn WritableVector) -> Res<()> {
            let n = input.len();
            let lists = lists_checked::<f64>(&input.list_vector(0), n);
            let mut fv = out.flat_vector();
            for (i, list) in lists.iter().enumerate() {
                let step = list
                    .as_ref()
                    .and_then(|l| reporting_step(&l.iter().flatten().copied().collect::<Vec<_>>()));
                match step {
                    // SAFETY: DOUBLE output with capacity for `n` rows.
                    Some(step) => unsafe { fv.as_mut_slice_with_len::<f64>(n)[i] = step },
                    None => fv.set_null(i),
                }
            }
            Ok(())
        }
        fn signatures() -> Vec<ScalarFunctionSignature> {
            use LogicalTypeId::Double;
            vec![ScalarFunctionSignature::exact(
                vec![list_of(Double)],
                ty(Double),
            )]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::profile::{fit_profile, Fitted, Settings};

    fn run(parts: &[&[Option<f64>]], scale: &str, replacement: &[f64]) -> Result<Fitted, String> {
        let n = parts[0].len();
        let edge = |k: usize| k as f64 * 10.0;
        let settings = Settings {
            scale,
            width: 0.5,
            width_below: &[],
            replacement,
            low: 0.0,
            high: 100.0,
        };
        let parts: Vec<_> = parts.iter().map(|p| p.to_vec()).collect();
        let (top, bottom) = ((0..n).map(edge), (1..=n).map(edge));
        fit_profile(top.collect(), bottom.collect(), &parts, &settings)
    }

    #[test]
    fn unusable_horizons_keep_their_place() {
        let f = run(
            &[
                &[Some(60.0), None, Some(50.0), Some(98.7)],
                &[Some(40.0), Some(50.0), Some(20.0), Some(0.0)],
            ],
            "original",
            &[],
        )
        .unwrap();
        assert_eq!(
            f.status,
            ["usable", "missing", "sum_out_of_range", "usable"]
        );
        assert_eq!(f.plateau[0], [Some(60.0), None, None, Some(100.0)]);
        assert_eq!(f.upper, [Some(0.0), None, None, Some(0.0)]);
        assert_eq!(f.top[1], Some(10.0));
    }

    #[test]
    fn settings_are_checked_when_no_horizon_is_usable() {
        for (width, below, ok) in [
            (0.5, [Some(4.0), None], true),
            (1.5, [None, None], false),
            (f64::NAN, [None, None], false),
            (0.5, [Some(-1.0), None], false),
            (0.5, [None, Some(f64::INFINITY)], false),
        ] {
            for value in [None, Some(5.0)] {
                let settings = Settings {
                    scale: "original",
                    width,
                    width_below: &below,
                    replacement: &[],
                    low: 0.0,
                    high: 100.0,
                };
                let parts = [vec![value, None]];
                let f = fit_profile(vec![0.0, 10.0], vec![10.0, 20.0], &parts, &settings);
                assert_eq!(f.is_ok(), ok, "{width} {below:?} {value:?}");
            }
        }
    }

    #[test]
    fn errors_count_horizons_from_one() {
        let zero: &[&[Option<f64>]] = &[&[Some(60.0), Some(100.0)], &[Some(40.0), Some(0.0)]];
        let text = |r: Result<Fitted, String>| r.map(|_| ()).unwrap_err();
        assert!(text(run(zero, "log_ratio", &[])).starts_with("horizon 2, part 2"));
        assert!(run(zero, "log_ratio", &[0.5]).is_ok());
        assert!(text(run(zero, "ilr", &[])).contains("unknown scale 'ilr'"));
        assert!(text(run(zero, "original", &[60.0])).contains("replacement"));
    }
}
