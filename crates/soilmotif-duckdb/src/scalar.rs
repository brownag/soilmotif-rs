//! Scalar SQL functions (task 12.2.1).
//!
//! `sm_fit_mass_spline`,
//! `sm_integrate_mass_stock`, `sm_ilr_forward`, `sm_ilr_inverse`. NULL in gives NULL
//! out; invalid input raises `soilmotif: <function>: <reason> (row N)`.

#[cfg(feature = "extension")]
pub fn register(con: &duckdb::Connection) -> Result<(), Box<dyn std::error::Error>> {
    con.register_scalar_function::<imp::FitMassSpline>("sm_fit_mass_spline")?;
    con.register_scalar_function::<imp::IntegrateMassStock>("sm_integrate_mass_stock")?;
    con.register_scalar_function::<imp::IlrForward>("sm_ilr_forward")?;
    con.register_scalar_function::<imp::IlrInverse>("sm_ilr_inverse")?;
    Ok(())
}

#[cfg(feature = "extension")]
pub(crate) mod imp {
    use duckdb::core::{DataChunkHandle, FlatVector, ListVector, LogicalTypeHandle, LogicalTypeId};
    use duckdb::ffi::duckdb_string_t;
    use duckdb::types::DuckString;
    use duckdb::vscalar::{ScalarFunctionSignature, VScalar};
    use duckdb::vtab::arrow::WritableVector;
    use soilmotif_core::csr::MAX_H;
    use soilmotif_core::ilr::{ilr_forward, ilr_inverse};
    use soilmotif_core::integrate::{stock_fixed_depth_from_mass, stock_mass_space};
    use soilmotif_core::mapping::horizon_mass;
    use soilmotif_core::spline::{
        fit_equal_area_quad_gapped, fit_equal_area_quad_gapped_with_weights,
    };
    use soilmotif_core::{QuadCoeffs, SplineFidelity};
    use std::error::Error;

    pub(crate) type Res<T> = Result<T, Box<dyn Error>>;

    pub(crate) fn fail(func: &str, row: usize, reason: impl std::fmt::Display) -> Box<dyn Error> {
        format!("soilmotif: {func}: {reason} (row {row})").into()
    }

    pub(crate) fn ty(id: LogicalTypeId) -> LogicalTypeHandle {
        id.into()
    }
    pub(crate) fn list_of(id: LogicalTypeId) -> LogicalTypeHandle {
        LogicalTypeHandle::list(&ty(id))
    }
    fn spline_type() -> LogicalTypeHandle {
        use LogicalTypeId::{Double, Float};
        LogicalTypeHandle::struct_type(&[
            ("bounds_m", list_of(Float)),
            ("c0", list_of(Float)),
            ("c1", list_of(Float)),
            ("c2", list_of(Float)),
            ("bounds_z", list_of(Double)),
            ("dm", list_of(Double)),
        ])
    }

    // ---- input helpers ----

    pub(crate) fn doubles(input: &DataChunkHandle, col: usize) -> Vec<Option<f64>> {
        values(&input.flat_vector(col), input.len())
    }

    pub(crate) fn values(v: &FlatVector, n: usize) -> Vec<Option<f64>> {
        let s = unsafe { v.as_slice_with_len::<f64>(n) };
        (0..n)
            .map(|i| (!v.row_is_null(i as u64)).then_some(s[i]))
            .collect()
    }

    pub(crate) fn strings(input: &DataChunkHandle, col: usize) -> Vec<Option<String>> {
        texts(&input.flat_vector(col), input.len())
    }

    pub(crate) fn texts(v: &FlatVector, n: usize) -> Vec<Option<String>> {
        let s = unsafe { v.as_slice_with_len::<duckdb_string_t>(n) };
        (0..n)
            .map(|i| {
                (!v.row_is_null(i as u64))
                    .then(|| DuckString::new(&mut { s[i] }).as_str().to_string())
            })
            .collect()
    }

    /// Per row: `None` for a NULL list, else its elements (`None` for NULL elements).
    pub(crate) fn lists_checked<T: Copy>(lv: &ListVector, n: usize) -> Vec<Option<Vec<Option<T>>>> {
        let total = lv.len();
        let child = (total > 0).then(|| lv.child(total));
        (0..n)
            .map(|i| {
                if lv.row_is_null(i as u64) {
                    return None;
                }
                let (off, len) = lv.get_entry(i);
                match child.as_ref() {
                    Some(c) => {
                        let s = unsafe { c.as_slice_with_len::<T>(total) };
                        Some(
                            (off..off + len)
                                .map(|k| (!c.row_is_null(k as u64)).then_some(s[k]))
                                .collect(),
                        )
                    }
                    None => Some(Vec::new()),
                }
            })
            .collect()
    }

    pub(crate) fn no_nulls<T: Copy>(
        func: &str,
        row: usize,
        what: &str,
        v: &[Option<T>],
    ) -> Res<Vec<T>> {
        v.iter()
            .map(|x| x.ok_or_else(|| fail(func, row, format!("NULL element in {what}"))))
            .collect()
    }

    // ---- output helpers ----

    pub(crate) fn write_list<T: Copy>(lv: &mut ListVector, rows: &[Option<Vec<T>>]) {
        let total: usize = rows.iter().flatten().map(Vec::len).sum();
        lv.set_len(total);
        let mut off = 0;
        if total > 0 {
            let mut child = lv.child(total);
            let out = unsafe { child.as_mut_slice_with_len::<T>(total) };
            for r in rows.iter().flatten() {
                out[off..off + r.len()].copy_from_slice(r);
                off += r.len();
            }
        }
        off = 0;
        for (i, r) in rows.iter().enumerate() {
            match r {
                Some(r) => {
                    lv.set_entry(i, off, r.len());
                    off += r.len();
                }
                None => lv.set_null(i),
            }
        }
    }

    fn write_struct_f64<const K: usize>(out: &mut dyn WritableVector, rows: &[Option<[f64; K]>]) {
        let mut sv = out.struct_vector();
        for k in 0..K {
            let mut c = sv.child(k, rows.len());
            let s = unsafe { c.as_mut_slice_with_len::<f64>(rows.len()) };
            for (i, r) in rows.iter().enumerate() {
                if let Some(r) = r {
                    s[i] = r[k];
                }
            }
            for (i, r) in rows.iter().enumerate() {
                if r.is_none() {
                    c.set_null(i);
                }
            }
        }
        for (i, r) in rows.iter().enumerate() {
            if r.is_none() {
                sv.set_null(i);
            }
        }
    }

    // ---- ILR ----

    pub struct IlrForward;
    impl VScalar for IlrForward {
        type State = ();
        fn invoke(_: &(), input: &mut DataChunkHandle, out: &mut dyn WritableVector) -> Res<()> {
            let cols: Vec<_> = (0..3).map(|c| doubles(input, c)).collect();
            let rows = (0..input.len())
                .map(|i| match (cols[0][i], cols[1][i], cols[2][i]) {
                    (Some(a), Some(b), Some(c)) => ilr_forward([a, b, c])
                        .map(Some)
                        .map_err(|e| fail("sm_ilr_forward", i, e)),
                    _ => Ok(None),
                })
                .collect::<Res<Vec<_>>>()?;
            write_struct_f64(out, &rows);
            Ok(())
        }
        fn signatures() -> Vec<ScalarFunctionSignature> {
            use LogicalTypeId::Double;
            vec![ScalarFunctionSignature::exact(
                vec![ty(Double), ty(Double), ty(Double)],
                LogicalTypeHandle::struct_type(&[("z1", ty(Double)), ("z2", ty(Double))]),
            )]
        }
    }

    pub struct IlrInverse;
    impl VScalar for IlrInverse {
        type State = ();
        fn invoke(_: &(), input: &mut DataChunkHandle, out: &mut dyn WritableVector) -> Res<()> {
            let cols: Vec<_> = (0..2).map(|c| doubles(input, c)).collect();
            let rows = (0..input.len())
                .map(|i| match (cols[0][i], cols[1][i]) {
                    (Some(a), Some(b)) => ilr_inverse([a, b])
                        .map(Some)
                        .map_err(|e| fail("sm_ilr_inverse", i, e)),
                    _ => Ok(None),
                })
                .collect::<Res<Vec<_>>>()?;
            write_struct_f64(out, &rows);
            Ok(())
        }
        fn signatures() -> Vec<ScalarFunctionSignature> {
            use LogicalTypeId::Double;
            vec![ScalarFunctionSignature::exact(
                vec![ty(Double), ty(Double)],
                LogicalTypeHandle::struct_type(&[
                    ("x0", ty(Double)),
                    ("x1", ty(Double)),
                    ("x2", ty(Double)),
                ]),
            )]
        }
    }

    // ---- spline fit ----

    struct Fit {
        bounds_m: Vec<f32>,
        c: [Vec<f32>; 3],
        bounds_z: Vec<f64>,
        dm: Vec<f64>,
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_row(
        i: usize,
        tops: &[Option<f32>],
        bottoms: &[Option<f32>],
        soc: &[Option<f32>],
        bd: &[Option<f32>],
        rf: &[Option<f32>],
        lambda: f64,
        fidelity: &str,
    ) -> Res<Fit> {
        const F: &str = "sm_fit_mass_spline";
        let h = tops.len();
        if h == 0 {
            return Err(fail(F, i, "empty list"));
        }
        if [bottoms.len(), soc.len(), bd.len(), rf.len()]
            .iter()
            .any(|&l| l != h)
        {
            return Err(fail(F, i, "list lengths differ"));
        }
        if h > MAX_H {
            return Err(fail(F, i, format!("more than {MAX_H} horizons")));
        }
        if !lambda.is_finite() || lambda < 0.0 {
            return Err(fail(F, i, "lambda must be finite and >= 0"));
        }
        let weighted = match fidelity {
            "mass_weighted" => true,
            "unweighted" => false,
            other => return Err(fail(F, i, format!("unknown fidelity '{other}'"))),
        };
        let tops = no_nulls(F, i, "tops", tops)?;
        let bottoms = no_nulls(F, i, "bottoms", bottoms)?;
        let soc = no_nulls(F, i, "soc", soc)?;
        let bd = no_nulls(F, i, "bd", bd)?;
        let rf = no_nulls(F, i, "rf", rf)?;

        let mut edges = [0.0f32; MAX_H + 1];
        let mut val = [0.0f32; MAX_H];
        let mut w = [0.0f32; MAX_H];
        let mut dm = Vec::with_capacity(h);
        let mut bounds_z = Vec::with_capacity(h + 1);
        let mut cum = 0.0f64;
        for k in 0..h {
            let (t, b) = (f64::from(tops[k]), f64::from(bottoms[k]));
            let expect_top = if k == 0 {
                0.0
            } else {
                f64::from(bottoms[k - 1])
            };
            if !(t.is_finite() && b.is_finite()) || t != expect_top {
                return Err(fail(
                    F,
                    i,
                    format!("profile not contiguous from 0 at horizon {k}"),
                ));
            }
            if b <= t {
                return Err(fail(F, i, format!("non-positive thickness at horizon {k}")));
            }
            if !(bd[k].is_finite() && bd[k] > 0.0) {
                return Err(fail(
                    F,
                    i,
                    format!("bd must be finite and > 0 at horizon {k}"),
                ));
            }
            if !soc[k].is_finite() {
                return Err(fail(F, i, format!("non-finite soc at horizon {k}")));
            }
            let m = horizon_mass(t, b, f64::from(bd[k]), f64::from(rf[k]))
                .map_err(|e| fail(F, i, format!("{e:?} at horizon {k}")))?;
            bounds_z.push(t);
            dm.push(m);
            cum += m;
            edges[k + 1] = cum as f32;
            val[k] = soc[k];
            w[k] = m as f32;
        }
        bounds_z.push(f64::from(bottoms[h - 1]));
        let mut seg = [QuadCoeffs::default(); MAX_H];
        let mut bnd = [0.0f32; MAX_H + 1];
        let lam = lambda as f32;
        let count = if weighted {
            fit_equal_area_quad_gapped_with_weights::<MAX_H>(
                &edges[..h],
                &edges[1..=h],
                &val[..h],
                lam,
                &w[..h],
                &mut seg[..h],
                &mut bnd[..=h],
            )
        } else {
            fit_equal_area_quad_gapped::<MAX_H>(
                &edges[..h],
                &edges[1..=h],
                &val[..h],
                lam,
                SplineFidelity::Unweighted,
                &mut seg[..h],
                &mut bnd[..=h],
            )
        }
        .map_err(|e| fail(F, i, format!("{e:?}")))?;
        Ok(Fit {
            bounds_m: bnd[..=count].to_vec(),
            c: [
                seg[..count].iter().map(|s| s.c0).collect(),
                seg[..count].iter().map(|s| s.c1).collect(),
                seg[..count].iter().map(|s| s.c2).collect(),
            ],
            bounds_z,
            dm,
        })
    }

    pub struct FitMassSpline;
    impl VScalar for FitMassSpline {
        type State = ();
        fn invoke(_: &(), input: &mut DataChunkHandle, out: &mut dyn WritableVector) -> Res<()> {
            let n = input.len();
            let l: Vec<_> = (0..5)
                .map(|c| lists_checked::<f32>(&input.list_vector(c), n))
                .collect();
            let lambda = doubles(input, 5);
            let fid = strings(input, 6);
            let mut fits: Vec<Option<Fit>> = Vec::with_capacity(n);
            for i in 0..n {
                let (Some(t), Some(b), Some(s), Some(d), Some(r), Some(la), Some(f)) = (
                    &l[0][i], &l[1][i], &l[2][i], &l[3][i], &l[4][i], lambda[i], &fid[i],
                ) else {
                    fits.push(None);
                    continue;
                };
                fits.push(Some(fit_row(i, t, b, s, d, r, la, f)?));
            }
            let mut sv = out.struct_vector();
            let col = |f: &dyn Fn(&Fit) -> Vec<f32>| -> Vec<Option<Vec<f32>>> {
                fits.iter().map(|x| x.as_ref().map(f)).collect()
            };
            let cold = |f: &dyn Fn(&Fit) -> Vec<f64>| -> Vec<Option<Vec<f64>>> {
                fits.iter().map(|x| x.as_ref().map(f)).collect()
            };
            write_list(&mut sv.list_vector_child(0), &col(&|f| f.bounds_m.clone()));
            for k in 0..3 {
                write_list(&mut sv.list_vector_child(k + 1), &col(&|f| f.c[k].clone()));
            }
            write_list(&mut sv.list_vector_child(4), &cold(&|f| f.bounds_z.clone()));
            write_list(&mut sv.list_vector_child(5), &cold(&|f| f.dm.clone()));
            for (i, f) in fits.iter().enumerate() {
                if f.is_none() {
                    sv.set_null(i);
                }
            }
            Ok(())
        }
        fn signatures() -> Vec<ScalarFunctionSignature> {
            use LogicalTypeId::{Double, Float, Varchar};
            vec![ScalarFunctionSignature::exact(
                vec![
                    list_of(Float),
                    list_of(Float),
                    list_of(Float),
                    list_of(Float),
                    list_of(Float),
                    ty(Double),
                    ty(Varchar),
                ],
                spline_type(),
            )]
        }
    }

    // ---- integration ----

    pub struct IntegrateMassStock;
    impl VScalar for IntegrateMassStock {
        type State = ();
        fn invoke(_: &(), input: &mut DataChunkHandle, out: &mut dyn WritableVector) -> Res<()> {
            const F: &str = "sm_integrate_mass_stock";
            let n = input.len();
            let sv = input.struct_vector(0);
            let f32s: Vec<_> = [0, 1, 2, 3]
                .map(|k| lists_checked::<f32>(&sv.list_vector_child(k), n))
                .into();
            let f64s: Vec<_> = [4, 5]
                .map(|k| lists_checked::<f64>(&sv.list_vector_child(k), n))
                .into();
            let (a, b, space) = (doubles(input, 1), doubles(input, 2), strings(input, 3));
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                let (Some(a), Some(b), Some(space)) = (a[i], b[i], &space[i]) else {
                    vals.push(None);
                    continue;
                };
                if sv.row_is_null(i as u64) {
                    vals.push(None);
                    continue;
                }
                let depth = match space.as_str() {
                    "depth_cm" => true,
                    "mass_g_cm2" => false,
                    other => return Err(fail(F, i, format!("unknown space '{other}'"))),
                };
                let get = |v: &Vec<Option<Vec<Option<f32>>>>, name: &str| -> Res<Vec<f32>> {
                    let l = v[i]
                        .as_ref()
                        .ok_or_else(|| fail(F, i, format!("NULL {name}")))?;
                    no_nulls(F, i, name, l)
                };
                let bm = get(&f32s[0], "bounds_m")?;
                let (c0, c1, c2) = (
                    get(&f32s[1], "c0")?,
                    get(&f32s[2], "c1")?,
                    get(&f32s[3], "c2")?,
                );
                if bm.is_empty()
                    || [c0.len(), c1.len(), c2.len()]
                        .iter()
                        .any(|&l| l + 1 != bm.len())
                {
                    return Err(fail(F, i, "spline list lengths inconsistent"));
                }
                let segs: Vec<_> = (0..c0.len())
                    .map(|k| QuadCoeffs {
                        c0: c0[k],
                        c1: c1[k],
                        c2: c2[k],
                    })
                    .collect();
                let r = if depth {
                    let g = |k: usize, name: &str| -> Res<Vec<f64>> {
                        let l = f64s[k]
                            .get(i)
                            .and_then(|x| x.as_ref())
                            .ok_or_else(|| fail(F, i, format!("NULL {name}")))?;
                        no_nulls(F, i, name, l)
                    };
                    let (bz, dm) = (g(0, "bounds_z")?, g(1, "dm")?);
                    if bz.len() != dm.len() + 1 {
                        return Err(fail(F, i, "bounds_z must have len(dm)+1 entries"));
                    }
                    let pairs: Vec<_> = bz.windows(2).map(|w| (w[0], w[1])).collect();
                    stock_fixed_depth_from_mass(&segs, &bm, &pairs, &dm, a, b)
                        .map_err(|e| fail(F, i, format!("{e:?}")))?
                } else {
                    stock_mass_space(&segs, &bm, a, b).map_err(|e| fail(F, i, format!("{e:?}")))?
                };
                vals.push(Some(r));
            }
            let mut fv = out.flat_vector();
            for (i, v) in vals.iter().enumerate() {
                match v {
                    Some(v) => unsafe { fv.as_mut_slice_with_len::<f64>(n)[i] = *v },
                    None => fv.set_null(i),
                }
            }
            Ok(())
        }
        fn signatures() -> Vec<ScalarFunctionSignature> {
            use LogicalTypeId::{Double, Varchar};
            vec![ScalarFunctionSignature::exact(
                vec![spline_type(), ty(Double), ty(Double), ty(Varchar)],
                ty(Double),
            )]
        }
    }
}
