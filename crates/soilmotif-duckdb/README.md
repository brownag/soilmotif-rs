# soilmotif-duckdb

DuckDB loadable extension (v1 C API, unsigned) exposing the `soilmotif-core` kernels and the `soilmotif.v1` Zarr reader to SQL. Requires Rust 1.91 and DuckDB 2.0.x (tested on 2.0.1, linux_amd64).

## Build

```sh
make -C crates/soilmotif-duckdb debug     # or: release
```

This builds `libsoilmotif_duckdb.so` with `--features extension` and stamps it into `crates/soilmotif-duckdb/build/{debug,release}/soilmotif.duckdb_extension` (platform `linux_amd64`, C API `v1.2.0`). `PYTHON=` selects the interpreter used for stamping. Normal `cargo test` builds do not use the `extension` feature.

The default `simd` feature batches tile math in `read_soilmotif_zarr`. Profiles that cannot use the batch path are evaluated by the scalar scan. To build the scalar-only extension, run `cargo build --locked -p soilmotif-duckdb --no-default-features --features extension` and stamp the resulting library as in the Makefile.

## Load

The artifact is unsigned, so DuckDB must allow unsigned extensions:

```python
import duckdb
con = duckdb.connect(config={"allow_unsigned_extensions": True})
con.execute("LOAD '/path/to/soilmotif.duckdb_extension'")
```

Signed community extensions load in the same connection, e.g. `INSTALL zarr FROM community; LOAD zarr;` (community `zarr` v0.2.2).

## Functions

Units: stock Mg C/ha, fine-earth mass g/cm2, depth cm. Invalid input raises `soilmotif: <function>: <reason>`; NULL arguments give NULL.

| Function | Result |
| --- | --- |
| `sm_fit_mass_spline(tops, bottoms, soc, bd, rf LIST<FLOAT>, lambda DOUBLE, fidelity VARCHAR)` | `STRUCT(bounds_m, c0, c1, c2, bounds_z, dm)`; `fidelity` is `'mass_weighted'` or `'unweighted'` |
| `sm_integrate_mass_stock(spline, a DOUBLE, b DOUBLE, space VARCHAR)` | DOUBLE stock (Mg C/ha); `space` is `'depth_cm'` or `'mass_g_cm2'` |
| `sm_ilr_forward(x0, x1, x2 DOUBLE)` | `STRUCT(z1, z2)` (sand, silt, clay) |
| `sm_ilr_inverse(z1, z2 DOUBLE)` | `STRUCT(x0, x1, x2)` |
| `read_soilmotif_zarr(path, mode := 'esm', property := 'soc', m_a := 0.0, m_b, y_min, y_max, x_min, x_max)` | table `(y, x, soc_stock_mg_ha, fine_earth_mass_g_cm2, equiv_depth_cm)`, all DOUBLE |

`read_soilmotif_zarr` reads a local directory or an `http(s)://` store. `mode := 'depth'` takes `z_a`/`z_b` (cm) instead of `m_a`/`m_b`. The bbox is required and inclusive on pixel centres; only intersecting tiles are fetched. The store must hold `z_max`, `m_max`, the property arrays, `boundary_m` (and `boundary_z` for depth output); only `piecewise_quad_mass_space` is supported. Row order is unspecified.

## Joining with community `zarr`

`read_zarr(path, array_path := 'soc_c0')` returns `(horizon, y, x, soc_c0)`, which joins to `read_soilmotif_zarr` on `(y, x)`; see `tests/sql/interop.test`. The sharded float16 default store is not readable by `zarr` v0.2.2 (G21); use the unsharded float32 store from `emit_interop_stores`. The test locates the community extension through `SET extension_directory`, taken from the `DUCKDB_EXT_DIR` environment variable (default `~/.duckdb/extensions`).

## Round trip with xarray-sql

`scripts/check-xarray-roundtrip.py` (opt-in, G15) runs `read_soilmotif_zarr` over a partial (21x21) and the full (80x90) bbox of the generated fixture, locally and over a loopback HTTP server, and converts each Arrow result with `xarray_sql.to_dataset(rel, template=ds)`, where `ds` is the fixture store opened with xarray. It asserts the `(y, x)` dims, coordinates and shape, stock, mass and depth against `expected.csv` (`|a-b| <= 1e-9*max(1,|b|)`), NaN at the nodata pixels, and local equal to HTTP; it prints `OK:` on success and `SKIP:` (exit 0) if a dependency, the extension or the fixture binary is missing.

```sh
python3.12 -m venv .venv && .venv/bin/pip install duckdb==2.0.1 xarray-sql==0.8.0 xarray zarr pyarrow numpy
make -C crates/soilmotif-duckdb debug && cargo build --locked --example zarr_fixture -p soilmotif-duckdb
.venv/bin/python crates/soilmotif-duckdb/scripts/check-xarray-roundtrip.py   # --extension PATH to override
```

## Tests

```sh
make -C crates/soilmotif-duckdb test TEST=tests/sql/load.test      # also scalar, zarr_scan, interop
python3 scripts/check-duckdb-zarr.py --install                     # G11 check, from the repository root
cargo +stable test -p soilmotif-duckdb --locked
python3 crates/soilmotif-duckdb/scripts/check-xarray-roundtrip.py  # G15 check, from the repository root
```

`make test` runs `scripts/run-slt.py` with the `duckdb` Python module (`PYTHON=` to choose it); a per-test `tests/support/<name>/setup.py` provides fixtures and loopback HTTP servers. Run the SQL tests serially. For `interop.test`, set `DUCKDB_EXT_DIR` when `zarr` is installed outside `~/.duckdb/extensions`.

## Provenance and license

Build and stamping follow `duckdb/extension-template-rs` (`c517ec1d417cf4ed7a1d6e9925eecf7e53b001d9`, MIT) and the `duckdb/extension-ci-tools` footer format (`scripts/append_extension_metadata.py` at `b8d325c37e82160886579880707493bd358c0e62`, MIT; HEAD `d825e5372663f052ed5ecabe08f78f8139a7547b` when read). The template is a pattern, not vendored; `scripts/stamp-extension.py` is a re-implementation that carries the MIT attribution in its header. The extension uses `duckdb` / `libduckdb-sys` `=1.20001.0` (MIT).
