# Uncertainty-map stock quantiles (Plan 21, G42)

Per-pixel depth-integrated stock quantiles (`p10`, `p50`, `p90`) from `soilmotif.draws.v1`
parameter draws, `wetting_front` shape only. This directory holds the case generator, the CPU
`f64` oracle and SIMD baseline, the Vulkan `f64` kernel (authoritative) with an `f32` variant
(reported only), and the sweep driver. The 780M sweep is below; the R9700 sweep is at the end.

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

## Vulkan kernel and timers

- `uncertainty.comp`: one workgroup per pixel, draws staged in shared memory and bitonic-sorted.
  Built as `f64` (default, authoritative) or with `-DUSE_F32`. Literals are object macros, so the
  `f64` SPIR-V is byte-identical with the build before the `f32` variant was added.
- `gpu.py --precision f64|f32`: `f64` is gated at the declared tolerance; `f32` is reported as
  error against the oracle and never gated. Draws are resident in `DEVICE_LOCAL` buffers; readback
  staging is `HOST_CACHED`.
- Timers. `upload_s` covers command recording, staging map and memcpy, buffer copies and the fence
  wait. Buffer allocation, fence creation and the `f32` narrowing of inputs are outside it.
  `dispatch_s` covers command recording, submit and wait. `readback_s` covers the copy, its wait,
  an invalidate where needed, and the host copy; for `f32` the widening into the `f64` host array
  is inside it.
- Resident query = dispatch + readback of one repeat. Round trip = median upload + median resident query.
- Shared memory is 4,100 B (`f64`) and 2,052 B (`f32`), under the 16,384 B Vulkan minimum.

## 780M sweep

Host `thinkpad-P14S`: Ryzen 7 PRO 8840HS (AVX-512, SIMD level `Avx512`), Radeon 780M (RADV
PHOENIX, driver `104865800`, Vulkan API 1.4.318). Code at commit `a762ecf`, clean tree.
Thread counts `1, 8, 16` (8 physical cores, 16 logical). One first run and 5 warm repeats for CPU
and GPU; each GPU first run is checked before timing. Median in ms; the CPU column is the fastest
warm median over thread counts, with the thread count in parentheses. All 12 points measured; `f64` mismatches 0 on the first 4,096 pixels of every point, and every 4,096-pixel block of
every point is bitwise equal to the first block. Sweep wall time 182 s. Raw JSON (not committed):
`/tmp/opencode/soilmotif-uncertainty-quantiles/s-21.3.1/sweep-780m.json`.

| N | pixels | CPU query ms (threads) | f64 upload ms | f64 dispatch ms | f64 readback ms | f64 resident ms | f64 round trip ms | f64 break-even | f32 resident ms | f32 max abs err |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4,096 | 0.428 (8) | 0.535 | 1.062 | 0.092 | 1.154 | 1.689 | null | 0.304 | 1.423e-05 |
| 32 | 65,536 | 4.251 (16) | 8.544 | 13.814 | 0.683 | 14.517 | 23.060 | null | 2.577 | 1.423e-05 |
| 32 | 262,144 | 16.570 (16) | 33.666 | 23.984 | 1.286 | 25.269 | 58.936 | null | 10.169 | 1.423e-05 |
| 32 | 1,048,576 | 64.566 (16) | 134.159 | 81.236 | 4.054 | 85.264 | 219.423 | null | 24.661 | 1.423e-05 |
| 128 | 4,096 | 1.206 (8) | 2.257 | 3.310 | 0.097 | 3.404 | 5.661 | null | 0.602 | 1.643e-05 |
| 128 | 65,536 | 13.406 (16) | 37.493 | 21.488 | 0.605 | 22.077 | 59.570 | null | 5.539 | 1.643e-05 |
| 128 | 262,144 | 54.126 (16) | 147.250 | 60.029 | 1.299 | 61.410 | 208.660 | null | 14.957 | 1.643e-05 |
| 128 | 1,048,576 | 214.056 (16) | 557.617 | 248.821 | 3.734 | 252.587 | 810.204 | null | 36.338 | 1.643e-05 |
| 512 | 4,096 | 3.326 (16) | 8.079 | 12.063 | 0.478 | 12.575 | 20.655 | null | 2.099 | 1.616e-05 |
| 512 | 65,536 | 54.878 (8) | 131.903 | 60.904 | 0.553 | 61.405 | 193.308 | null | 17.691 | 1.616e-05 |
| 512 | 262,144 | 189.757 (16) | 515.948 | 243.616 | 1.208 | 244.824 | 760.772 | null | 45.518 | 1.616e-05 |
| 512 | 1,048,576 | 758.929 (16) | 2090.623 | 993.739 | 4.917 | 998.656 | 3089.279 | null | 176.788 | 1.616e-05 |

Upload and readback on the 780M share system memory, so they say nothing about PCIe. These
numbers are not a verdict.

## f32 error

Across the 12 points (first 4,096 pixels against the oracle), maximum absolute error is
1.643e-05 and maximum relative error is 3.550e-07. NaN-pattern mismatches: 0. Per validation
case (780M): golden 5.24e-6 abs / 1.48e-7 rel; edge 3.66e-6 / 1.14e-7; edge_ascending 5.65e-6 /
1.43e-7; base 1.62e-5 / 2.93e-7.

## G41 rule and outcome

Fixed before measuring. Compare R9700 `f64` with the fastest CPU thread count on the same host.
GO if some measured row with `N >= 128` and `pixels >= 262144` has a resident query at least 2x
faster than the CPU query (`cpu / resident >= 2`) and break-even `ceil(upload / (cpu - resident))`
is at most 10. Otherwise NO-GO. The rule needs the full 12-point grid: if the largest point does not
fit in memory, the sweep exits with an error before measuring anything, and a partial grid gives no
verdict. `f32` is never used. The verdict line is printed only when
the device name contains `R9700`; otherwise the line reads "not a verdict".

780M outcome: NO-GO rule result, printed as "not a verdict" (device is not R9700). Deciding rows
are the four in-scope rows; the CPU/resident speed ratios are N=128, 262,144 px: 0.88, N=128, 1,048,576 px: 0.85, N=512, 262,144 px: 0.78, N=512, 1,048,576 px: 0.76. None reaches 2x.
No row reaches break-even, because no row is faster than the CPU.

R9700 outcome: see "R9700 results" at the end. The G41 verdict there is NO-GO.

## Replay on the R9700 host

Precondition met: the branch was on the host at `a5ec69f`. Host, driver and toolchain are in
"R9700 results". The SHA256SUMS block below is the laptop's input checksum list.

```sh
set -o pipefail  # keep the sweep exit code through tee
export S=/tmp/opencode/soilmotif-uncertainty-quantiles CASES=/tmp/opencode/soilmotif-uncertainty-quantiles/cases
export BIN=$S/target-21.4.1/release/uncertainty-quantiles-cpu
CARGO_TARGET_DIR=$S/target-21.4.1 cargo build --release --manifest-path experiments/uncertainty-quantiles/cpu/Cargo.toml --locked
uv run --no-project --with numpy==2.5.3 python experiments/uncertainty-quantiles/cases.py --out-dir "$CASES"
# checksum comparison against the block below (hash lines only)
sed -n '/SHA256SUMS-BEGIN/,/SHA256SUMS-END/p' experiments/uncertainty-quantiles/README.md | grep -E '^[0-9a-f]{64} ' | diff "$CASES/SHA256SUMS" - && echo SHA256SUMS match
for c in golden edge edge_ascending base; do "$BIN" oracle "$CASES/$c"; done
for c in golden edge edge_ascending base; do uv run --no-project --with numpy==2.5.3 python experiments/uncertainty-quantiles/gpu.py --case-dir "$CASES/$c" --device-match R9700; done
uv run --no-project --with numpy==2.5.3 python experiments/uncertainty-quantiles/sweep.py --self-test
uv run --no-project --with numpy==2.5.3 python experiments/uncertainty-quantiles/sweep.py --base-dir "$CASES/base" --cpu-bin "$BIN" --device-match R9700 --out "$S/sweep-r9700.json" | tee "$S/sweep-r9700.log"
```

Result: 12 measured rows, `f64` mismatches 0, and `G41 verdict: NO-GO`. See
"R9700 results" at the end. The 780M table above is not a substitute for these numbers.

SHA256SUMS of the laptop's regenerated cases (inputs only):

<!-- SHA256SUMS-BEGIN -->
```text
a6ca7b51927b9daac606352fd07efa3678d0eb1215090b8c03396b5aa0feb923  base/case.json
4adc52b82b6a52353945d7c3ef797a587ac4b6d603e50657c1a06267acd35702  base/mask.u32
41b227616d28457a0aa68aa83f82039f27b779e4982cc3b7c0754334447aa34d  base/params.f64
7b138ddd432b8d232e7ac4819c5aec4a5f5dfc1fd35619fb465449830d07289d  base/pixels.f64
ce94574f3ec154a5a995daa97a2899687943e2516336ebba6cce0ed891d1799b  edge/case.json
f8693b01b7867e0cd28e0df9ab735706e4f046dd43cbacab6d770eebcadf7118  edge/mask.u32
e7546311201846d6bf7871bdce1927641399414456d8f61dbd782880f10776bc  edge/params.f64
460d38a475ea8d18f7ede72b0f2de32a2347167fd2d83078e1616229e33a1346  edge/pixels.f64
4690203fd58a7e650bf370bae8f1d901e5e82a6e1c6fae5966cbeaaff60403fd  edge_ascending/case.json
f8693b01b7867e0cd28e0df9ab735706e4f046dd43cbacab6d770eebcadf7118  edge_ascending/mask.u32
e7546311201846d6bf7871bdce1927641399414456d8f61dbd782880f10776bc  edge_ascending/params.f64
460d38a475ea8d18f7ede72b0f2de32a2347167fd2d83078e1616229e33a1346  edge_ascending/pixels.f64
0af9f98f94ff866e9b0bbc630003541d2cb4d48dfc4466df7d508354430d47ee  golden/case.json
1645dafaadd8b1075dbb65a6a961a05d28e40d93da92293ce602dca244e85d6b  golden/mask.u32
bd4a9c52426629ae38607c7e165c97a06ed67a584d674f39677d366e0dc55ac3  golden/params.f64
b9c6e8c33a8c9ec31e0283d2bc1e1ad250dc86d6f2981a4d92c64426affaf2bd  golden/pixels.f64
```
<!-- SHA256SUMS-END -->

## R9700 results

- Host: AMD Ryzen 9 9950X (16 cores, 32 threads), kernel 7.0.0-44-generic. CPU
  governor `powersave`. VRAM was freed before the sweep (84 MB used, GPU idle).
- Device: `AMD Radeon AI PRO R9700 (RADV GFX1201)`, Mesa 25.2.8, driver 104865800, Vulkan API
  1.4.318, device-local heap 32,061,259,776 B.
- Toolchain: rustc and cargo 1.99.1, glslc shaderc 2023.8-1build1, uv 0.11.7, NumPy 2.5.3.
- Code: commit `a5ec69f`, clean tree. The last code change was `3aae3df`.
- Cases regenerated; `SHA256SUMS` matched the block above. Crate tests: 8 passed. `fmt --check`
  passed. Oracle exit 0 on all four cases.
- Parity on the R9700, `f64`: golden, edge, edge_ascending and base each had 0 mismatches.
  Maximum error 2.842e-14 (base). Sweep self-test passed.
- Sweep: run once, exit 0, 12 of 12 points measured. The sweep's own `f64` parity had 0
  mismatches on 4,096 checked pixels per point. Every block was bitwise equal to the first.
  Log: `$S/sweep-r9700.log`. Raw JSON: `$S/sweep-r9700.json` (not committed).
- CPU: thread counts 1, 16 and 32; SIMD level `Avx512`. Each CPU column is the fastest warm
  median over those counts.
- Table (`sweep.py --markdown`):

| N | pixels | CPU query ms (threads) | f64 upload ms | f64 dispatch ms | f64 readback ms | f64 resident ms | f64 round trip ms | f64 break-even | f32 resident ms | f32 max abs err |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 4,096 | 0.323 (16) | 0.436 | 0.140 | 0.050 | 0.191 | 0.627 | 4 | 0.114 | 1.931e-05 |
| 32 | 65,536 | 1.985 (32) | 5.845 | 2.157 | 0.174 | 2.332 | 8.177 | null | 0.332 | 1.931e-05 |
| 32 | 262,144 | 9.758 (32) | 25.177 | 5.355 | 0.634 | 5.926 | 31.103 | 7 | 1.210 | 1.931e-05 |
| 32 | 1,048,576 | 31.355 (32) | 91.699 | 21.444 | 2.493 | 23.937 | 115.636 | 13 | 5.320 | 1.931e-05 |
| 128 | 4,096 | 0.605 (16) | 1.383 | 0.540 | 0.052 | 0.593 | 1.976 | 113 | 0.113 | 1.643e-05 |
| 128 | 65,536 | 5.087 (32) | 21.979 | 4.767 | 0.174 | 4.936 | 26.915 | 146 | 0.702 | 1.643e-05 |
| 128 | 262,144 | 20.574 (32) | 88.354 | 17.645 | 0.605 | 18.206 | 106.560 | 38 | 2.419 | 1.643e-05 |
| 128 | 1,048,576 | 82.172 (32) | 381.927 | 56.792 | 2.578 | 59.370 | 441.297 | 17 | 9.875 | 1.643e-05 |
| 512 | 4,096 | 1.193 (32) | 5.442 | 1.981 | 0.054 | 2.033 | 7.475 | null | 0.278 | 1.508e-05 |
| 512 | 65,536 | 15.842 (32) | 88.363 | 18.654 | 0.207 | 18.861 | 107.224 | null | 2.821 | 1.508e-05 |
| 512 | 262,144 | 64.926 (32) | 359.116 | 74.376 | 0.948 | 75.307 | 434.424 | null | 11.287 | 1.508e-05 |
| 512 | 1,048,576 | 253.633 (32) | 1734.994 | 169.581 | 3.018 | 172.600 | 1907.594 | 22 | 44.853 | 1.508e-05 |

**Verdict: G41 NO-GO.** The G41 scope is `N >= 128` and `pixels >= 262,144`. Deciding rows
(CPU/resident ratio; break-even from the table):

- N=128, 262,144 px: 1.13 (break-even 38)
- N=128, 1,048,576 px: 1.38 (break-even 17)
- N=512, 262,144 px: 0.86 (break-even null)
- N=512, 1,048,576 px: 1.47 (break-even 22)

All four fail the 2x speed test, and none meets break-even of 10 or less. The log's
`break_even: None` on these rows only means the rule stopped at the speed test. Use the table
values.

Noise: resident-query min to max was 52.71 to 69.92 ms at N=128, 1,048,576 px, and 159.70 to
284.42 ms at N=512, 1,048,576 px. The slowest CPU repeat over the fastest GPU repeat is at most
1.61x (N=512, 1,048,576 px). The verdict does not depend on this noise.

Observation, not investigated: `f64` dispatch time per draw-pixel is not constant across sizes.
At N=512 it is 0.554 ns at 262,144 px and 0.316 ns at 1,048,576 px.

`f32` (reported only; not used in the verdict; there is no `f32` CPU baseline): maximum absolute
error over the 12 points is 1.931e-05, and maximum relative error is 3.550e-07. The "f32 error"
section above is about the 780M and keeps its numbers.
