---
id: "0007"
title: "Adapter Crates Keep Host FFI Behind a Feature over Plain-Rust Logic"
status: "Proposed"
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
Each adapter crate implements its logic (input validation, layout conversion, batching over core calls) as plain Rust functions that `cargo test` covers. Host wrappers are thin and are compiled only behind an opt-in crate feature that the host build enables. They convert host types, call the plain functions, and map errors.

## Consequences
* Adapter logic is tested in the workspace without a host runtime; wrapper behavior is verified by the host's own test suite.
* Every exported function has two layers, and wrappers must stay thin or their bugs escape `cargo test`.

## Notes
* 2026-12-13: `soilmotif-r` uses savvy 0.11 with feature `ffi = ["dep:savvy"]`; wrappers live in `src/ffi.rs` and a `#[cfg(feature = "ffi")] mod ffi` inside `src/mpspline.rs`. The R build passes `--features ffi`.
* 2026-12-13: Numeric wrapper arguments accept integer or double (`NumericSexp`/`NumericScalar`).
