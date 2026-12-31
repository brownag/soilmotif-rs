# soilmotif-core

Scalar spline routines for soil profiles. The crate fits an equal-area quadratic spline to horizon means. It then evaluates the spline at a depth, or takes the mean over an interval. Batch functions work on compressed rows of many profiles. Outputs go into slices that the caller allocates.

The crate builds as `no_std`. It has no Cargo features.

Rust 1.81 or later.

## Example

```rust
use soilmotif_core::spline::{evaluate, fit_equal_area_quad_gapped, interval_mean};
use soilmotif_core::{ClampPolicy, QuadCoeffs, SplineFidelity};

fn main() {
    // Three horizons: top and bottom depths (cm) and the horizon mean.
    let tops = [0.0f32, 20.0, 50.0];
    let bottoms = [20.0f32, 50.0, 100.0];
    let means = [30.0f32, 12.5, 4.0];

    let mut segments = [QuadCoeffs::default(); 8];
    let mut bounds = [0.0f32; 9];
    let n = fit_equal_area_quad_gapped::<8>(
        &tops,
        &bottoms,
        &means,
        0.1,
        SplineFidelity::Unweighted,
        &mut segments,
        &mut bounds,
    )
    .unwrap();

    let at_10 = evaluate(&segments[..n], &bounds[..=n], 10.0, ClampPolicy::None).unwrap();
    let mean_0_30 = interval_mean(&segments[..n], &bounds[..=n], 0.0, 30.0).unwrap();
    println!("segments: {n}");
    println!("value at 10 cm: {at_10:.4}");
    println!("mean over 0-30 cm: {mean_0_30:.4}");
}
```

Output:

```text
segments: 3
value at 10 cm: 30.5197
mean over 0-30 cm: 26.0723
```

## License

MIT. See the `LICENSE` file in this crate.
