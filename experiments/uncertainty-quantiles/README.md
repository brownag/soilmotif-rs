# Uncertainty-map stock quantiles (Plan 21, G42)

Per-pixel depth-integrated stock quantiles (`p10`, `p50`, `p90`) from `soilmotif.draws.v1`
parameter draws, `wetting_front` shape only. This directory holds the case generator and the
CPU `f64` oracle. The GPU path and the sweep are later tasks.

## Input contract

Little-endian raw files in one case directory. `P` = pixels, `N` = draws per pixel.

| File | Type and layout |
|---|---|
| `params.f64` | `[P][N][2]`: `start_depth`, `end_depth` (row-major per pixel) |
| `mask.u32` | `[P][N]`: 1 = valid draw |
| `pixels.f64` | `[P][5]`: `obs_min`, `obs_max`, `bd`, `rf`, `z_max` |
| `case.json` | `P`, `N`, `z_a`, `z_b`, `ascending`, `source` |

Output `quantiles.f64` is `[P][3]` (`p10`, `p50`, `p90`) in Mg C/ha.

Rules:

- Draw stock = `0.1 * bd * clamp(1 - rf, 0, 1) * integral(value dz)` over
  `[max(z_a, 0), min(z_b, z_max)]`. An empty or reversed interval gives 0.
- `value = obs_min + f * (obs_max - obs_min)`, with `f` from `wetting_front` (`ascending`
  flips it to `1 - f`). When `obs_max - obs_min < 1e-10`, `value = obs_min`.
- The interval is cut at `start`, `(start + end) / 2` and `end`; GL4 is applied to each piece.
  The integrand is quadratic on each piece, so GL4 is exact up to rounding.
- A draw counts only if its mask is 1, both parameters are finite and `start < end`.
- A pixel with no counted draws, or any non-finite pixel property, gives NaN x 3.
- Quantile: `pos = q * (n - 1)`, `sorted[floor(pos)] * (1 - frac) + sorted[ceil(pos)] * frac`,
  `n` = counted draws. Same as `linear_quantile` in
  `crates/soilmotif-r/tests/uncertainty_contract.rs`. Because of rounding, `p50` and `p90` can
  differ by one ulp in either direction when the draws are equal; the formula is unchanged.

## Cases

`cases.py --out-dir D` writes four case directories and `D/SHA256SUMS`:

- `golden/`: `tests/golden/uncertainty_draws.json` as one pixel (`bd = 1.3`, `rf = 0.1`,
  `z_max = 200`, `z_a = 0`, `z_b = 100`, `ascending = false`). The golden file has no reference
  quantiles, so the check is finiteness and ordering.
- `edge/` (`z_a = 10`, `z_b = 100`, `ascending = false`) and `edge_ascending/` (`z_a = -10`,
  `z_b = 100`, `ascending = true`): 13 pixels, one per contract rule, with `N = 13`:
  0 `rf_negative`, 1 `rf_above_one`, 2 `zmax_below_zb`, 3 `zmax_le_za` (`z_max = 5`, strictly
  reversed against `z_a = 10`; a short `[0, 5]` interval in `edge_ascending`), 4 `obs_range_tiny`,
  5 `all_masked`, 6 `nonfinite_param`, 7 `start_ge_end`, 8 `one_counted_draw`,
  9 `nonfinite_pixel`, 10 `cuts_inside`, 11 `cuts_outside`, 12 `plain`.
- `base/`: 4,096 pixels x 512 draws from `numpy.random.default_rng(21)`. About 5% of draws are
  masked; 10% of pixels have a shallow `z_max` in `[3, 90)`, the rest `200`.

The generator is deterministic: two runs give identical SHA-256 sums.

## Replay

Python runs through `uv` (system `python3` has no NumPy):

```sh
uv run --no-project --with numpy==2.5.3 python experiments/uncertainty-quantiles/cases.py --out-dir "$CASES"
```

Oracle (writes `quantiles.f64` into each case directory):

```sh
cargo run --release --manifest-path experiments/uncertainty-quantiles/cpu/Cargo.toml --locked -- oracle "$CASES/golden"
```

Tests:

```sh
cargo test --release --manifest-path experiments/uncertainty-quantiles/cpu/Cargo.toml --locked
cargo fmt --manifest-path experiments/uncertainty-quantiles/cpu/Cargo.toml -- --check
```

`CASES` and `CARGO_TARGET_DIR` should point under `/tmp/opencode/soilmotif-uncertainty-quantiles/`.
