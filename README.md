# soilmotif-rs

`soilmotif-rs` is a Rust library for modeling soil properties continuously with depth. Soil surveys often report one value per sampled horizon. A continuous profile lets you estimate a property at a particular depth or integrate it over an interval whose boundaries cut across those horizons.

## What you can do

- Fit equal-area splines to horizon observations, including profiles with unsampled gaps, or fit smooth sigmoid staircases to model gradual transitions.
- Convert between geometric depth and cumulative fine-earth mass, and calculate soil organic carbon stocks for fixed-depth or equivalent-soil-mass intervals. Mass-weighted spline fitting in mass coordinates preserves the whole-profile stock when smoothing.
- Model three-part compositions such as sand, silt, and clay in two isometric log-ratio (ILR) coordinates, then transform them back to proportions.
- Integrate profiles represented by functional principal component scores using tabulated basis antiderivatives.

## Use from Rust

Add `soilmotif-core` from crates.io to your project's `Cargo.toml`:

```toml
[dependencies]
soilmotif-core = "0.1"
```

For example, convert a sand, silt, and clay composition to ILR coordinates and back:

```rust
use soilmotif_core::ilr::{ilr_forward, ilr_inverse};

fn main() {
    let texture = [0.55, 0.30, 0.15]; // Sand, silt, clay fractions.
    let coordinates = ilr_forward(texture).expect("positive texture fractions");
    let recovered = ilr_inverse(coordinates).expect("finite ILR coordinates");

    assert!((recovered[0] - texture[0]).abs() < 1e-12);
}
```

The library provides scalar numerical routines (Rust 1.81 or later). The R package [{soilmotif}](https://github.com/brownag/soilmotif) has its own binding crate and uses the published core crates; a core change reaches it through a new crates.io release. The Arrow adapter `crates/soilmotif-arrow` and Python adapter `crates/soilmotif-py` require Rust 1.89 or later. Arrow adapts flat sorted Arrow horizon tables to core CSR spline and stock kernels and returns `RecordBatch` results with Arrow C Data Interface import and export. Arrow uses SIMD for compatible evaluation and stock batches by default; disable Arrow's default features for a scalar build. The Zarr v3 adapter [`crates/soilmotif-zarr`](crates/soilmotif-zarr/README.md) (Rust 1.91 or later) reads and writes sharded `soilmotif.v1` stores with a measured quantization precision budget and root `consolidated_metadata`. The DuckDB extension is in [`crates/soilmotif-duckdb`](crates/soilmotif-duckdb/README.md) (Rust 1.91 or later).

For build, test, and repository navigation instructions, see [AGENTS.md](AGENTS.md).

## License

The crates in this repository are MIT licensed. See [LICENSE](LICENSE).
