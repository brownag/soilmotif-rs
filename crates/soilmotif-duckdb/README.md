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
| `sm_fit_transition(tops, bottoms LIST<DOUBLE>, parts LIST<LIST<DOUBLE>> [, scale VARCHAR, width DOUBLE [, width_below, replacement LIST<DOUBLE>, low, high DOUBLE]])` | `STRUCT(top, bottom, plateau, upper, lower, overshoot, status, low, high, scale)`; see [transition profiles](#transition-profiles) |
| `sm_transition_at(fit, depth DOUBLE)` | `LIST<DOUBLE>`, one value per part |
| `sm_transition_mean(fit, top, bottom DOUBLE [, density LIST<DOUBLE>])` | `LIST<DOUBLE>`, one mean per part |
| `sm_reporting_step(values LIST<DOUBLE>)` | DOUBLE, the finest decimal step in the values |
| `read_soilmotif_zarr(path, mode := 'esm', property := 'soc', m_a := 0.0, m_b, y_min, y_max, x_min, x_max, decode_policy := 'serial')` | table `(y, x, soc_stock_mg_ha, fine_earth_mass_g_cm2, equiv_depth_cm)`, all DOUBLE |
| `read_soilmotif_transition(path, property, z, y_min, y_max, x_min, x_max)`, or `z_a := 0.0, z_b, weighting := 'depth'` instead of `z` | table `(y, x, <one column per part>)`, all DOUBLE |

`read_soilmotif_zarr` reads a local directory or an `http(s)://` store. `mode := 'depth'` takes `z_a`/`z_b` (cm) instead of `m_a`/`m_b`. The bbox is required and inclusive on pixel centres; only intersecting tiles are fetched. The store must hold `z_max`, `m_max`, the property arrays, `boundary_m` (and `boundary_z` for depth output); only `piecewise_quad_mass_space` is supported here. Row order is unspecified.

### Transition profiles

One plateau per horizon, with a ramp across each boundary. Horizon averages are kept, and values stay inside their limits.

```sql
WITH fits AS (
    SELECT id, sm_fit_transition(
        list(top ORDER BY top), list(bottom ORDER BY top),
        [list(sand ORDER BY top), list(silt ORDER BY top), list(clay ORDER BY top)]
    ) AS fit
    FROM horizons GROUP BY id
)
SELECT id, sm_transition_at(fit, 25) AS at_25_cm, sm_transition_mean(fit, 0, 30) AS mean_0_30_cm
FROM fits;
```

- `parts`: one list per part. One part must lie between `low` and `high`. Two to 16 parts must sum to `high`, within 2 %, with `low` 0. The defaults are 0 and 100. For pH: `sm_fit_transition(tops, bottoms, [ph], 'original', 0.5, [], [], 0, 14)`.
- `scale`: `'original'` (default) or `'log_ratio'`.
- `width`: share of each horizon taken by its two ramps, 0 to 1. The default 0.5 is an assumption, not an observed distinctness. `width_below` gives the width in cm of the transition below each horizon instead; NULL keeps `width`.
- `replacement`: one value, or one per part, for values on a limit, on either scale. A log-ratio fit stops at a 0 without one. Half the reporting step is a common choice: `SELECT sm_reporting_step(list(clay)) / 2 FROM horizons`.
- `status`: `usable`, `missing`, `negative`, `sum_out_of_range` or `outside_limits` for each horizon. Only usable horizons are fitted; the others hold NULL.
- `density`: mass per cm of each horizon, for means weighted by mass. For sand, silt and clay use the mineral mass, such as `bd * (1 - rock) * (1 - om)`.

A depth or interval that usable horizons do not fully cover gives NULL. An empty list means "not given".

`read_soilmotif_transition` reads `plateau_transition` stores the same way as `read_soilmotif_zarr`: local or `http(s)://`, with a required bbox. `weighting := 'fine_earth'` weights an interval by the mass in the store, for organic matter and carbon. `weighting := 'mineral'` is for sand, silt and clay: it takes off the organic matter of each horizon, from the property `om` of the same store, or from another property with `organic_matter := 'name'`. That property needs limits 0 to 100 (percent) or 0 to 1. A horizon without an organic matter value gives NULL for intervals that touch it. Depths are compared as float32, as they are stored.

Means of pH are means of the pH values, not the pH of the mean acidity.

### Opt in to parallel local decode

Set `SOILMOTIF_DECODE_WORKERS` to a positive integer before starting the
process that loads DuckDB. For example, start an application with
`SOILMOTIF_DECODE_WORKERS=2 python app.py`, then opt in for a local scan:

```sql
SELECT * FROM read_soilmotif_zarr(
    '/path/to/store', m_a := 5.0, m_b := 30.0,
    y_min := 44.0, y_max := 45.0, x_min := -120.0, x_max := -119.0,
    decode_policy := 'shared'
);
```

Use `decode_policy := 'borrow'` in the same query to request exclusive use
of the pool. A borrow request falls back to serial when the pool is busy.
Shared scans use the same process-wide pool and fall back to serial while
it is borrowed. The budget caps extension-owned decode workers, separately
from DuckDB's `threads` setting and the process's CPU allocation. Unset or
zero disables the pool. The default policy is `serial`; HTTP scans always
decode serially.

On a measured 2000×2000 fixture,
both opt-in policies helped isolated full scans. Under concurrent load, the
effect depended on the store layout, CPU allocation and worker budget.
Compare both client latency and whole-batch time against `serial` with your
own workload. The writer default performed well in the local tmpfs and
delayed loopback tests; benchmark your own transport and bounding boxes
before changing layout.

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
