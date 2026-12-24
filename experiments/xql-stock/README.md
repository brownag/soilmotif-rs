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

## Vulkan Compute Harness and Parity (`gpu.py`)

- **Shader**: `experiments/xql-stock/stock.comp` (GLSL 450, `GL_ARB_gpu_shader_fp64`, `local_size_x = 64`). Implements `depth_to_mass`, `stock_mass_space`, and `mass_to_depth` in one compute dispatch per batch, matching `soilmotif_simd` and `soilmotif_duckdb::zarr_scan::batch_values`.
- **Runner**: `experiments/xql-stock/gpu.py` uses `ctypes` against system `libvulkan.so.1` (no extra GPU Python package). By default it selects the first discrete GPU with `shaderFloat64`; use `--device-index` or `--device-match` to override.
- **Pinned dependencies**: `experiments/xql-stock/requirements.txt` (`numpy==2.5.3`).
- **Loader/driver & compiler checks**:
  - `python3 experiments/xql-stock/gpu.py --help` (no GPU required)
  - `glslc --target-env=vulkan1.3 -O experiments/xql-stock/stock.comp -o /tmp/opencode/soilmotif-xql-stock/stock.spv` (fallback: `glslangValidator -V --target-env vulkan1.3`)
  - `vulkaninfo --summary` (confirm `libvulkan.so.1` and a `shaderFloat64`-capable device)
- **Transferable source/fixture recipe**:
  1. Generate `narrow.npz` and `full.npz` with `python3 experiments/xql-stock/baseline.py --out-dir /tmp/opencode/soilmotif-xql-stock`.
  2. Run `python3 experiments/xql-stock/gpu.py --out-dir /tmp/opencode/soilmotif-xql-stock`.
  3. All scratch files, compiled `.spv`, and `gpu_parity.json` stay under `/tmp/opencode/soilmotif-xql-stock/`.

### R9700 Parity Run (2026-12-19)

- **Device**: `AMD Radeon AI PRO R9700 (RADV GFX1201)` (`0x7551`), Mesa 25.2.8 (RADV).
- **Command**: `python3 experiments/xql-stock/gpu.py --out-dir /tmp/opencode/soilmotif-xql-stock` (exit 0).
- **Results** (tolerance `1e-9 * max(1.0, |b|)` + exact `NaN`, coordinate order, and `nodata_mask` equality):
  - `narrow` (`n=441`): `0` mismatches, `max_rel_stock=3.03e-16`, `read=2.07 ms`, `up=0.06 ms`, `disp=1.04 ms`, `down=0.06 ms`.
  - `full` (`n=7200`): `0` mismatches, `max_rel_stock=4.66e-16`, `read=0.88 ms`, `up=0.16 ms`, `disp=0.13 ms`, `down=0.52 ms`.
  - `synthetic/shallow_and_edge`: `0` mismatches, `max_rel_stock=0.00e+00`.
  - `synthetic/empty_equal`: `0` mismatches, `max_rel_stock=0.00e+00`.
  - `synthetic/empty_reversed`: `0` mismatches, `max_rel_stock=0.00e+00`.
- **Report**: `/tmp/opencode/soilmotif-xql-stock/gpu_parity.json`.

## R9700 Crossover Measurement (2026-12-19)

- **Host & storage**: AMD Ryzen 9 9950X (16 cores / 32 threads), `/dev/nvme1n1p2` ext4 (297G free), `/tmp` tmpfs (54G free).
- **GPU**: `AMD Radeon AI PRO R9700 (RADV GFX1201)` (`0x7551`), Mesa 25.2.8 (RADV), Vulkan 1.4.318. The integrated GPU (`0x13c0`, `RADV RAPHAEL_MENDOCINO`) was not used for these numbers.
- **Commands**:
  - `python3 experiments/xql-stock/baseline.py --out-dir /tmp/opencode/soilmotif-xql-stock` (exit 0)
  - `python3 experiments/xql-stock/gpu.py --out-dir /tmp/opencode/soilmotif-xql-stock` (exit 0, parity verified)
  - Repeated 1 first + 5 warm in-process runs of `VulkanStockRunner` against `narrow.npz` and `full.npz` saved to `/tmp/opencode/soilmotif-xql-stock/crossover.json`.
- **Timings (first-run / warm median, 5 warm repeats; unprivileged host cannot drop OS page cache)**:

| Bbox | Pixels | CPU first (ms) | CPU warm med (ms) | GPU first wall (ms) | GPU warm med wall (ms) | GPU warm med breakdown (read / up / disp / down, ms) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `narrow` (21x21) | 441 | 5.90 | 4.13 | 3.13 | 0.69 | 0.32 / 0.04 / 0.12 / 0.05 |
| `full` (80x90) | 7200 | 25.71 | 24.22 | 2.38 | 2.03 | 0.79 / 0.17 / 0.14 / 0.58 |

- **Crossover finding**: No CPU-to-GPU crossover is observed across `441..7200` pixels; the R9700 replay is faster than the DuckDB CPU baseline at both `narrow` and `full` sizes.
- **Boundary caveat**: `baseline.py` times full DuckDB `read_soilmotif_zarr` over the Zarr v3 store, whereas `gpu.py` reads pre-exported `.npz` files from `/tmp` tmpfs and excludes one-time shader compile / Vulkan device init. Raw data: `/tmp/opencode/soilmotif-xql-stock/crossover.json`.

## Large-Scale Sweep & NVMe Zarr v3 Scan (`sweep.py` + `cpu-bench`, 2026-12-19)

To test true apples-to-apples compute + transfer crossover up to 16.7M pixels and end-to-end NVMe Zarr v3 scan latency, `experiments/xql-stock/sweep.py` pairs a standalone `--release` Rust benchmark (`experiments/xql-stock/cpu-bench/`, using `soilmotif-simd` + `soilmotif-zarr` + `soilmotif-duckdb`) with `VulkanStockRunner` on the R9700 (`0x7551`).

### Replay Commands

```sh
CARGO_TARGET_DIR=/tmp/opencode/soilmotif-xql-stock/cpu-bench-target \
  cargo build --release --manifest-path experiments/xql-stock/cpu-bench/Cargo.toml
python3 experiments/xql-stock/sweep.py
```

Raw output: `/tmp/opencode/soilmotif-xql-stock/large_sweep.json`. NVMe fixture: `/var/tmp/soilmotif-xql-stock/nvme_1024x1024.zarr` (`593 KB` on `/dev/nvme1n1p2` ext4, 256 tiles).

### Apples-to-Apples Compute + Transfer Sweep (5 warm repeats, median ms, `h=4`, `f64`)

| Pixels | CPU SIMD 1T (ms) | CPU SIMD 16T (ms) | R9700 disp (ms) | R9700 up+disp+down (ms) | Speedup vs 1T (total) | Speedup vs 16T (total) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 441 | 0.006 | 0.162 | 0.167 | 0.244 | 0.03x | 0.66x |
| 7,200 | 0.078 | 0.159 | 0.119 | 0.706 | 0.11x | 0.22x |
| 65,536 | 0.849 | 0.250 | 0.784 | 6.977 | 0.12x | 0.04x |
| 262,144 | 4.514 | 1.133 | 4.023 | 27.954 | 0.16x | 0.04x |
| 1,048,576 | 18.721 | 10.930 | 13.184 | 114.070 | 0.16x | 0.10x |
| 4,194,304 | 80.324 | 52.489 | 48.870 | 533.980 | 0.15x | 0.10x |
| 16,777,216 | 302.544 | 202.096 | 191.454 | 2082.937 | 0.15x | 0.10x |

### End-to-End NVMe Zarr v3 Sharded Scan (`1024x1024` = 1,048,576 pixels, 5 warm repeats)

| Stage / Path | Warm Median (ms) | First Run (ms) | Notes |
| --- | ---: | ---: | --- |
| Rust `Source::decode_tile` (`--release`) | 56.23 | 60.35 | NVMe Zarr v3 sharded `f16` + zstd decode (256 tiles) |
| Rust `Source::compute_tile` (`--release`) | 36.23 | — | `soilmotif-simd` + `Row` materialization |
| Rust `Source::read_tile` (`--release`, full) | 94.46 | — | End-to-end Rust decode + compute |
| DuckDB `read_soilmotif_zarr` (`debug` ext) | 2174.76 | 2160.12 | Debug extension build + SQL aggregate (`avg_stock=63.2109`) |

### Key Takeaways

1. **Compute-only parity/crossover**: R9700 `fp64` dispatch (`13.2 ms` at 1M, `48.9 ms` at 4M, `191.5 ms` at 16.7M) is ~1.5–1.6× faster than single-threaded `soilmotif-simd` and slightly faster than 16-threaded `soilmotif-simd` at `>= 4M` pixels (`48.9` vs `52.5 ms`, `191.5` vs `202.1 ms`).
2. **Transfer-bound end-to-end**: With `HOST_VISIBLE | HOST_COHERENT` buffers, device-to-host readback (`81.7 ms` at 1M, `1628.7 ms` at 16.7M) is ~78% of total GPU time, making total GPU time ~6–10× slower than CPU SIMD. Even with staged DMA, fixed-depth stock integration has low arithmetic intensity per byte, so single-query PCIe offload does not beat a 16-core AVX-512 CPU.
3. **Storage decode dominates**: On a 1M-pixel sharded NVMe store, Zarr v3 decode (`56.2 ms`) already takes 60% of total Rust scan time (`94.5 ms`). GPU acceleration is only compelling when data stays resident on-GPU across multi-query/fitting/uncertainty workloads (e.g., G42) or when decode itself is parallelized/offloaded.
