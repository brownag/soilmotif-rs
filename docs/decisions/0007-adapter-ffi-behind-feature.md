---
id: "0007"
title: "Adapter Crates Keep Host FFI Behind a Feature over Plain-Rust Logic"
status: "Accepted"
date: 2026-12-13
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_6"
---

# 7. Adapter Crates Keep Host FFI Behind a Feature over Plain-Rust Logic

## Context
Adapter crates expose the core to host runtimes (R now; DuckDB and others later). Host FFI wrappers reference symbols that only exist inside the host process, so code that mixes wrappers with logic cannot be tested with `cargo test`.

## Decision
Keep input validation, layout conversion, and batching over core calls in plain Rust where they can be tested without a host runtime. Host wrappers convert host types, manage host-boundary ownership, call the plain functions, and map errors. When a crate supports both host-free and host-linked builds, gate its host entry points behind an opt-in crate feature. A dedicated binding crate can depend directly on its runtime binding library, as `soilmotif-py` does with PyO3.

## Consequences
* Plain Rust adapter logic can be tested without a host runtime; host tests verify wrapper behavior.
* Host wrappers must stay focused on the boundary so runtime-independent behavior remains testable.

## Notes
* 2026-12-13: `soilmotif-r` uses savvy 0.11 with feature `ffi = ["dep:savvy"]`; wrappers live in `src/ffi.rs` and a `#[cfg(feature = "ffi")] mod ffi` inside `src/mpspline.rs`. The R build passes `--features ffi`.
* 2026-12-13: Numeric wrapper arguments accept integer or double (`NumericSexp`/`NumericScalar`).
* Plan 17: The default R package build enables `ffi` on Rust 1.81. The opt-in `arrow` feature implies `ffi`, adds the nanoarrow stream boundary, and uses Rust 1.89. The stream boundary hands batching to plain Rust reader logic.
* 2026-12-31: `soilmotif-r` is now developed in {soilmotif} at `src/rust/` (ADR 0014). It keeps this structure. Its default build needs Rust 1.85, and the `arrow` feature still needs 1.89.
