# soilmotif-zarr

Zarr v3 storage adapter for [`soilmotif-core`](../soilmotif-core), implementing the `soilmotif.v1` convention on `zarrs` (`0.23.x`).

> **MSRV:** `crates/soilmotif-zarr` requires Rust **1.91 or later** (`rust-version = "1.91"`), driven by `zarrs 0.23`. It is excluded from the workspace's `+1.81.0` and `+1.88.0` checks and tested under the default `stable` toolchain (see [AGENTS.md](../../AGENTS.md)).

## `soilmotif.v1` Group and Array Layout

A `soilmotif.v1` store is a Zarr v3 root Group (`/`) with mandatory inline `consolidated_metadata` in root `zarr.json` and a `soilmotif` metadata object under group `attributes`:

- **Group attribute (`attributes.soilmotif`, `schema_version = "1.0"`):**
  - `encoding`: `"piecewise_quad_mass_space"`, `"fpca"` or `"plateau_transition"` (`EncodingKind`).
  - `coordinate_space`, `max_horizons` (`H >= 1`), `padding_rule`, `lambda`, `fidelity` (`"unweighted"` or `"mass_weighted"`).
  - `properties`: map of scalar (`PropertySpec`: `units`, `vlow`, `vhigh`, `arrays`) and 3-part compositional ILR (`TextureIlrSpec`: `simplex`, `basis`, `arrays`) entries.
  - `basis_tables`: `null` for `piecewise_quad_mass_space`; for `fpca`, a map of `BasisTableSpec` (`z_grid`, row-major `K x G` `phi` and `Phi` antiderivative tables) cached once by readers.
- **1D coordinate arrays** (unsharded single chunk, `bytes` LE + `zstd`, explicit `dimension_names`):
  - `/y` (`float64`, shape `(ny,)`, `["y"]`)
  - `/x` (`float64`, shape `(nx,)`, `["x"]`)
  - `/horizon` (`int32`, shape `(H,)`, `["horizon"]`, values `0..H`)
- **2D support arrays** (sharded, `Float32`):
  - `/z_max` (`float32`, shape `(ny, nx)`, `["y", "x"]`)
  - `/m_max` (`float32`, shape `(ny, nx)`, `["y", "x"]`)
- **Optional 3D interior boundary arrays** (when `H > 1` and provided; sharded, `Float32`):
  - `/boundary_m` (`float32`, shape `(H - 1, ny, nx)`, `["boundary", "y", "x"]`)
  - `/boundary_z` (`float32`, shape `(H - 1, ny, nx)`, `["boundary", "y", "x"]`)
- **3D SoA parameter arrays** (all names declared in `properties[*].arrays`; sharded):
  - Shape `(H, ny, nx)` with `dimension_names = ["horizon", "y", "x"]` (e.g. `soc_c0`, `soc_c1`, `soc_c2`, `ilr1_c0..ilr2_c2`).
  - Placing `horizon` outermost keeps each `(ny, nx)` horizon plane contiguous in memory so `PropertyTile::horizon_slice` borrows `&[f32]` directly without a transpose.

### `plateau_transition` Properties

Each entry in `properties` is a `TransitionSpec`:

- `units`, `parts`, `scale` (`"original"` or `"log_ratio"`), `width_source` (`"assumed"`, `"estimated"` or `"observed"`), and `replacement` (the value that replaced zeros, per part, or `null`).
- `domain`: `{"kind": "composition", "total": 100.0}` or `{"kind": "bounded", "low": 0.0, "high": 100.0}`.
- `arrays`: one plateau array per part in original units, then the ramp fractions at the top and at the bottom of each horizon. All are `(H, ny, nx)` and `Float32` unless a codec is set for the array.

`boundary_z` is required when `H > 1`. NaN plateaus mark horizons without data. Pad `boundary_z` with `z_max`: missing or decreasing depths are refused beside data. Readers rescale parts to the total, because a narrow codec rounds them; a sum more than 1 % off is an error. The writer checks each profile as its codecs would store it, and refuses the store before it writes anything if the reader could not use one. `lambda` and `fidelity` have no meaning here; write `0` and `"unweighted"`. `TransitionSpec::pixel` returns a pixel as a `soilmotif_core::transition::TransitionRef`, for point values and interval means. Round query depths to `f32`, as they are stored.

## Sharding, Caching, and Codec Defaults

`WriterConfig::default()` configures `ShardingCodecBuilder` (`sharding_indexed`) as follows:

| Parameter | Default | Notes |
| --- | --- | --- |
| Inner subchunk shape | `[1, 64, 64]` (`DEFAULT_SUBCHUNK_SHAPE`) | 4,096 elements per horizon plane (`16 KiB` in `f32`, `8 KiB` in `f16`); `horizon = 1` lets shallow queries fetch only upper horizons |
| Outer shard shape | `[round_up(H, subchunk_h), 512, 512]` (`DEFAULT_SHARD_SPATIAL_SHAPE = [512, 512]`) | Configurable via `WriterConfig::with_outer_shard_shape`; each axis must be a positive multiple of `subchunk_shape` |
| Inner chunk codecs | `[fso?] -> bytes (LE) -> zstd (level 3)` | `DEFAULT_ZSTD_LEVEL = 3`; `numcodecs.fixedscaleoffset` (`f4 -> i2`) added when using `CodecSpec::FixedScaleOffsetI16` |
| Shard index codecs | `bytes (LE) -> crc32c` | Cached per open array in `SoilmotifReader` via `ArrayShardedReadableExtCache` |
| Metadata consolidation | Mandatory inline `consolidated_metadata` | `SoilmotifReader::open` uses `UseConsolidatedMetadata::Auto` and requires only `ReadableStorageTraits` (no directory listing) |

### Default Quantization Precision Budget

`DefaultPrecisionBudget::DEFAULT` assigns array element codecs by role (overridable via `WriterConfig::with_budget` or `WriterConfig::with_array_codec`):

- **`c0`:** `float16` (`CodecSpec::Float16`)
- **`c1`:** `float16` (`CodecSpec::Float16`)
- **`c2`:** `float32` (`CodecSpec::Float32`) — kept lossless in `f32` so quadratic curvature across thin vs. thick horizons does not accumulate `width^2` distortion.
- **`ilr`:** `float16` (`CodecSpec::Float16`) — ILR coordinates are bounded and map smoothly through inverse-ILR softmax.

> **Gotcha (`FixedScaleOffsetI16`):** `numcodecs.fixedscaleoffset` (`dtype = "f4"`, `astype = "i2"`) encodes `round((x - offset) * scale)` as `i16`. Unlike `Float16` and `BFloat16`, which preserve `NaN`, encoding `f32::NAN` through `FixedScaleOffsetI16` casts to `0_i16` and decodes as `offset`.

## Quantization Error Audit (8.2.1)

Measured against `tests/golden/mpspline_parity.json` (`jacobs2000` and `toy`, both `Unweighted` and `MassWeighted` fits) and `tests/golden/ilr.json`:

```sh
cargo test -p soilmotif-zarr --test quantization_audit --locked -- --nocapture
```

| Config | `c0_abs` | `c0_rel` | `c1_abs` | `c1_rel` | `c2_abs` | `c2_rel` | `eval_abs` | `eval_rel` | `stock_abs` | `stock_rel` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `all_f32` | `0.000e0` | `0.000e0` | `0.000e0` | `0.000e0` | `0.000e0` | `0.000e0` | `0.000e0` | `0.000e0` | `0.000e0` | `0.000e0` |
| `all_f16` | `1.539e-2` | `3.692e-4` | `4.690e-4` | `3.710e-4` | `1.498e-5` | `4.505e-4` | `2.472e-2` | `9.756e-4` | `1.562e-1` | `3.240e-4` |
| `all_bf16` | `1.160e-1` | `2.866e-3` | `3.490e-3` | `3.405e-3` | `1.115e-4` | `3.238e-3` | `1.873e-1` | `1.117e-2` | `1.089e0` | `1.634e-3` |
| `all_fso_i16` | `3.739e-4` | `5.425e-4` | `1.761e-5` | `1.629e-3` | `6.100e-7` | `1.819e-3` | `2.005e-3` | `2.262e-3` | `6.516e-3` | `3.973e-4` |
| `c0_f16_only` | `1.539e-2` | `3.692e-4` | `0.000e0` | `0.000e0` | `0.000e0` | `0.000e0` | `1.539e-2` | `5.919e-4` | `1.749e-1` | `2.389e-4` |
| `c1_f16_only` | `0.000e0` | `0.000e0` | `4.690e-4` | `3.710e-4` | `0.000e0` | `0.000e0` | `1.665e-2` | `8.856e-4` | `4.203e-2` | `1.449e-4` |
| `c2_f16_only` | `0.000e0` | `0.000e0` | `0.000e0` | `0.000e0` | `1.498e-5` | `4.505e-4` | `9.376e-3` | `7.204e-4` | `2.715e-2` | `8.908e-5` |
| `c2_bf16_only` | `0.000e0` | `0.000e0` | `0.000e0` | `0.000e0` | `1.115e-4` | `3.238e-3` | `1.181e-1` | `4.110e-3` | `2.476e-1` | `6.466e-4` |
| `default_budget` | `1.539e-2` | `3.692e-4` | `4.690e-4` | `3.710e-4` | `0.000e0` | `0.000e0` | `2.152e-2` | `7.862e-4` | `1.329e-1` | `2.864e-4` |

- `default_budget` ILR closure max part absolute error (`tests/golden/ilr.json`): `9.390e-4`.
- Enforced `quantization_audit` assertions for `DefaultPrecisionBudget::DEFAULT`: `c2` abs error `== 0.0`, `c0` rel `<= 5e-4`, `c1` rel `<= 5e-4`, `eval` rel `<= 1e-3`, `stock` rel `<= 5e-4`, and ILR closure part abs `<= 1e-3`.

## Checking Interoperability with `duckdb-zarr`

Run the crate's Rust test suite (including `zarrs_http` loopback-HTTP byte-range round-trip) with:

```sh
cargo test -p soilmotif-zarr --locked
```

To check interoperability with `xqlsystems/duckdb-zarr` when DuckDB is installed, run from the repository root:

```sh
python3 scripts/check-duckdb-zarr.py
```

The script auto-detects `duckdb` (Python module or CLI). If `duckdb` is not installed, it exits `0` with a skip message; when present, it verifies `duckdb-zarr` can open a local and loopback-HTTP `soilmotif.v1` store using root `consolidated_metadata`.
