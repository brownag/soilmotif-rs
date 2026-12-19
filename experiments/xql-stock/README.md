# XQL / CPU Fixed-Depth Stock Baseline

Reproduces the DuckDB `read_soilmotif_zarr` fixed-depth stock query on the multi-tile
`zarr_fixture` store for a narrow bounding box (`21x21`) and the full store bounding box
(`80x90`), and exports coordinate-aligned inputs and CPU reference outputs for downstream
GPU parity work.

## Profile Representation and Operation

In `crates/soilmotif-duckdb/src/zarr_scan.rs`:

- **Encoding**: `piecewise_quad_mass_space` (`soilmotif.v1` Zarr v3 store).
- **Operation**: `read_soilmotif_zarr(store, mode := 'depth', property := 'soc', z_a := 0.0, z_b := 30.0, y_min, y_max, x_min, x_max)`.
  Maps the depth interval `[z_a, z_b]` (cm) to cumulative fine-earth mass space via `depth_to_mass`, integrates the piecewise quadratic SOC profile (`soc_c0`, `soc_c1`, `soc_c2`) via `stock_mass_space`, and computes equivalent depth via `mass_to_depth`.
- **SIMD vs. scalar path**: The default DuckDB extension uses `soilmotif_simd` (`depth_to_mass_batch`, `mass_to_depth_batch`, `stock_batch`) for eligible tiles/lanes and falls back to the scalar `soilmotif_core` `pixel` kernel for exceptional lanes (non-finite `m_max`/`z_max`, negative/zero-thickness intervals, or non-finite coefficients).
- **Coordinate order**: Output rows and exported `.npz` arrays are ordered `y DESC, x ASC` (`(y, x)` for 2D arrays, `(horizon, y, x)` for 3D arrays).
- **Dtypes**:
  - `y`, `x`: `float64`
  - `z_max`, `m_max`, `boundary_z`, `boundary_m`: `float32`
  - `soc_c0`, `soc_c1`, `soc_c2`: `float64`
  - `soc_stock_mg_ha`, `fine_earth_mass_g_cm2`, `equiv_depth_cm`: `float64`
- **Units**:
  - `z_a`, `z_b`, `z_max`, `boundary_z`, `equiv_depth_cm`: `cm`
  - `m_max`, `boundary_m`, `fine_earth_mass_g_cm2`: `g/cm2`
  - `soc_stock_mg_ha`: `Mg C/ha`
- **Missing-data rules**: Non-finite `m_max` or `z_max` (or invalid/exceptional profile lanes rejected by the scalar kernel) emit SQL `NULL` (exported as `NaN`). In the `full` (`80x90`) bbox, `1` pixel has non-finite `z_max`/`m_max` and `2` pixels emit `NULL`/`NaN` in total (matching `expected.csv`).
- **Shallow bedrock / empty intervals**: In the default `zarr_fixture` with `z_b = 30.0`, `shallow_bedrock_count` (`z_max < z_b`) is `0` and `zero_mass_count` (`m_max == 0`) is `0`.

## Tolerance

Outputs are validated against `expected.csv` column `stock_depth`:

```text
abs(a - b) <= 1e-9 * max(1.0, abs(b))
```

with exact `NaN`/`NULL` agreement.

## Replay Commands

```sh
python3 experiments/xql-stock/baseline.py --help
python3 experiments/xql-stock/baseline.py --out-dir /tmp/opencode/soilmotif-xql-stock
```

Scratch outputs (not committed):

- `/tmp/opencode/soilmotif-xql-stock/fixture/` (generated Zarr v3 store and `expected.csv`)
- `/tmp/opencode/soilmotif-xql-stock/narrow.npz` (`21x21`, 441 pixels)
- `/tmp/opencode/soilmotif-xql-stock/full.npz` (`80x90`, 7200 pixels)
- `/tmp/opencode/soilmotif-xql-stock/metadata.json`

## Baseline Run (2026-12-19)

- **Host**: Linux `7.0.0-44-generic` `x86_64`, Python `3.12.3`, DuckDB `1.5.4`, NumPy `2.5.3`, Zarr `3.4.0`.
- **Fixture identity**:
  - `expected.csv` SHA-256: `e80ab3678f52050f28f6285b2a53092c34fd541356e3db595daa44e570e32b61`
  - `store/zarr.json` SHA-256: `09e672ca94655f4b4e26c0f63368afd302e5009a5f3e92d3e8c32625d1b90d00`
- **Results**:
  - `narrow` (`44.80..45.00, -120.00..-119.80`): `21x21`, `441` rows, `1` NaN, `0` mismatches, first-run `6.49 ms`, warm median `3.84 ms` (min `3.76 ms`, max `4.50 ms`).
  - `full` (`44.21..45.00, -120.00..-119.11`): `80x90`, `7200` rows, `2` NaN, `0` mismatches, first-run `26.00 ms`, warm median `25.92 ms` (min `24.65 ms`, max `32.47 ms`).
- **Cache note**: OS page cache cannot be dropped unprivileged; `first_run_s` reflects the initial DuckDB execution in-process rather than a guaranteed cold-disk read.
