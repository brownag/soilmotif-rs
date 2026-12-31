# soilmotif-simd

SIMD batch kernels for soil profile splines, stock integrals and depth-to-mass mapping. The kernels use `fearless_simd` and fall back to a scalar loop when no vector level is available. The crate builds as `no_std`.

Rust 1.89 or later.

## Features

- `simd` (default): compiles the `fearless_simd` kernels. Without it, the scalar loop runs.
- `std` (default): runtime CPU detection on x86 and aarch64. Without it, the crate uses the build-time baseline.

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

Inputs to `fast_exp_simd` are clamped to `[-87.3, 88.3]`.

## License

MIT. See the `LICENSE` file in this crate.
