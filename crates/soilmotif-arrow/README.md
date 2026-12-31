# soilmotif-arrow

Arrow adapter for soil horizon tables. It borrows the `Float64` columns of a horizon `RecordBatch` without copying them, fits a spline for each profile, and returns evaluations and stocks as `RecordBatch`es. Batches can also be passed across the Arrow C Data Interface.

The Arrow types come from `arrow-array` and `arrow-schema` version 60. A `RecordBatch` from another Arrow version is a different type and will not work with this crate.

Rust 1.89 or later.

## Input

The table needs these columns:

- `id`: `Int32`, `Int64` or `Utf8`.
- `top`, `bottom`, `value`: `Float64`.

Rows for each `id` must be sorted by depth. `Unweighted` fits need no more columns. `MassWeighted` fits also need `bd` and `rf` (`Float64`).

## Interval means

`interval_mean_to_record_batch` weights by depth. For means weighted by mass, pass the mass per cm from `horizon_density` to `weighted_interval_mean_to_record_batch`: `Weighting::FineEarth` for organic matter and carbon, `Weighting::Mineral` (with `om` in percent) for sand, silt and clay.

- `MassWeighted` is a different setting. It changes only how much each horizon resists smoothing in the fit, not the mean.
- A weighted mean of carbon times the mass is not exactly the result of `stock_to_record_batch`, which fits its curve in cumulative mass.
- A mean of pH is a mean of the pH values, not the pH of the mean acidity.

## Compositions and bounded properties

`transition::fit_transitions` fits sand, silt and clay, or any 2 to 16 parts, or one property between limits. Values stay possible at every depth and match the horizon averages. The table has one nullable `Float64` column per part instead of `value`. Rows that cannot be used are left out, and `TransitionBatch::to_record_batch` gives the reason for each. An optional `width_below` column sets transition widths in cm. Interval means can be weighted by depth, by fine-earth mass (`bd`, `rf`) or by mineral mass (`bd`, `rf`, `om` in percent).

## Features

- `simd` (default): uses `soilmotif-simd` for compatible evaluation and stock batches. Disable default features for scalar-only evaluation.

## Example

Dependencies: `soilmotif-arrow`, `soilmotif-core`, `arrow-array = "60"` and `arrow-schema = "60"`.

```rust
use std::sync::Arc;

use arrow_array::{Float64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use soilmotif_arrow::{eval_to_record_batch, fit_batch, horizons_to_csr};
use soilmotif_core::SplineFidelity::Unweighted;

fn main() {
    // One profile with three horizons. Rows are sorted by top depth.
    let schema = Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("top", DataType::Float64, false),
        Field::new("bottom", DataType::Float64, false),
        Field::new("value", DataType::Float64, false),
    ]);
    let batch = RecordBatch::try_new(
        Arc::new(schema),
        vec![
            Arc::new(StringArray::from(vec!["p1", "p1", "p1"])),
            Arc::new(Float64Array::from(vec![0.0, 20.0, 50.0])),
            Arc::new(Float64Array::from(vec![20.0, 50.0, 100.0])),
            Arc::new(Float64Array::from(vec![30.0, 12.5, 4.0])),
        ],
    )
    .unwrap();

    let csr = horizons_to_csr(&batch, Unweighted).unwrap();
    let fit = fit_batch(&csr, &[0.1], Unweighted).unwrap();
    let out = eval_to_record_batch(&fit, &[10.0, 30.0], 0.0, 1000.0).unwrap();
    let values = out
        .column_by_name("value")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    println!("values at 10 and 30 cm: {:?}", values.values());
}
```

Output:

```text
values at 10 and 30 cm: ScalarBuffer([30.519667863845825, 14.852408520877361])
```

## License

MIT. See the `LICENSE` file in this crate.
