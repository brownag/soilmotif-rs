---
id: "0010"
title: "Core CSR Batch API with Zero-Copy Flat-Table Arrow Adapter"
status: "Proposed"
date: 2026-12-13
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_7"
---

# 10. Core CSR Batch API with Zero-Copy Flat-Table Arrow Adapter

## Context
In Plan 6, batch CSR spline fitting, evaluation, interval means, and stock integration lived inside `soilmotif-r` using `Vec` allocations and `String` errors (`MpsplineError`). Adding an Arrow adapter (`soilmotif-arrow`) for columnar hosts (DuckDB, nanoarrow, Python, Zarr) would either duplicate the batch loops or force Arrow to depend on the R adapter. Meanwhile, Arrow inputs could be modeled either as nested `List<Struct>` columns or as flat, sorted horizon tables.

## Decision
Batch CSR spline and stock kernels live in `soilmotif_core::csr` (`no_std`, allocation-free) over borrowed input slices (`CsrRef<'a>`, `FitRef<'a>`), caller-owned output slices sized via `fit_capacity(&CsrRef)`, and a `Copy` error struct (`CsrError { kind, profile }`). Both `soilmotif-r::mpspline` and `soilmotif-arrow` are thin adapters over `soilmotif_core::csr`:
* `soilmotif-r` allocates `Vec` buffers and maps `CsrError` to its existing `MpsplineError` text.
* `soilmotif-arrow` accepts flat `RecordBatch`es sorted by `(id, top)` with non-null `Float64` numeric columns (`top`, `bottom`, `value`, and optionally `bd`, `rf`) and `Int32`/`Int64`/`Utf8` `id`s. It borrows numeric buffers as `&[f64]` with zero copies, derives `group_offsets` from `id` runs, exports `Fit`/`Eval`/`Stock` results as `RecordBatch`es preserving the input `id` type, and exposes `unsafe` Arrow C Data Interface (`FFI_ArrowArray`/`FFI_ArrowSchema`/`FFI_ArrowArrayStream`) import/export.

## Consequences
* Every host adapter (R, Arrow, future Zarr/DuckDB) shares one verified `no_std` batch implementation, guaranteeing bit-for-bit parity between `soilmotif-r` and `soilmotif-arrow`.
* Zero-copy borrowing on flat sorted tables eliminates input copies across the C Data Interface, at the cost of requiring callers to sort by `(id, top)` and rejecting nulls upfront with column/row errors.
* `FitRef::bounds` and `QuadCoeffs` remain `f32` in core (ADR 0002) and widen to `Float64` at the Arrow `RecordBatch` output boundary.

## Notes
* 2026-12-13: Implemented in Plan 7 (`e1c81ca`, `a118055`, `091c1f8`). `soilmotif-arrow` parity tests (`tests/parity.rs`) verify bit-for-bit equality against `soilmotif-r::mpspline` and golden parity within `1e-6 + 1e-4 * |ref|` on `tests/golden/mpspline_parity.json`.
