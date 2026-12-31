# soilmotif-simd

SIMD batch kernels for soilmotif, built on `fearless_simd`, with a scalar fallback. `no_std` (uses `libm`; `soilmotif-core` is the only workspace dependency).

Rust 1.89 or later.

## Example

```rust
use soilmotif_simd::exp::fast_exp_simd;

fn main() {
    let x = [-1.0f32, 0.0, 1.0];
    let mut out = [0.0f32; 3];
    fast_exp_simd(&x, &mut out).unwrap();
    println!("{out:?}");
}
```

Output:

```text
[0.36787945, 1.0, 2.7182817]
```

## API

Each kernel `name(..)` calls `name_with(level(), ..)`; the `_with` form takes an explicit `Level`. All return `Result<(), SimdError>` (`LengthMismatch`, `TooManyHorizons` for `h > MAX_H`); data errors never panic.

| Function | Computes |
| --- | --- |
| `exp::fast_exp_simd[_with]` | `exp(x)` on `f32` slices |
| `spline::eval_batch[_with]` | quadratic spline value per profile (`ClampPolicy::None`) |
| `spline::stock_batch[_with]` | stock integral over `[m_a, m_b]` per profile |
| `mapping::depth_to_mass_batch[_with]` | cumulative mass at depth |
| `mapping::mass_to_depth_batch[_with]` | depth at cumulative mass (with `eps`) |

Profiles are passed as `SplineSoa` / `ProfileSoa`: h-major structure of arrays, element `(horizon j, profile p)` at `[j * n + p]`. `level()` returns the best level for the CPU.

## Dispatch

With `simd`, `name_with` makes one `dispatch!` into a generic kernel. Lanes are profiles. `h` in `1..=8` uses a const-generic (unrolled) kernel; `9..=MAX_H` shares the body with a runtime `h`. Without `simd`, a scalar per-profile loop runs and `Level` is a unit type.

## Features

- `simd` (default): enables `fearless_simd`.
- `std` (default): runtime CPU detection on x86/aarch64. Without `std`, `level()` uses the static baseline (wasm32 detects at build time).
- `--no-default-features` is `no_std` and scalar-only.

## Tolerances

Against `soilmotif-core` on identical inputs: `|a - b| <= 1e-12 * max(1, |b|)`. `fast_exp_simd` has a maximum relative error of 1.19e-7 against `libm::expf`.

## Caveats

- `fast_exp_simd` clamps its input to `[-87.3, 88.3]`. Results outside that range are wrong (for example `exp(-100)` returns `exp(-87.3)`); there is no `inf` and no denormal output. This is fine for a sigmoid.
- `eval_batch` outside the profile domain uses the edge segment (no error, unlike core). NaN input gives NaN.
- Kernels do not validate profiles (monotonic bounds, finite values, coherent geometry); validate upstream.
- With `h = 0` and `n > 0`, the spline and mapping kernels write 0 to every output.

## Benchmarks

The benches are not in the published package; run them from a repository checkout.

`cargo bench -p soilmotif-simd --bench kernels -- --quick` compares `level()` with `Level::fallback()` (dev-dependency feature `force_support_fallback`). The scalar numbers may include LLVM auto-vectorisation, because the fallback path is compiled with the ambient target features.

## License

MIT. See the `LICENSE` file in this crate.
