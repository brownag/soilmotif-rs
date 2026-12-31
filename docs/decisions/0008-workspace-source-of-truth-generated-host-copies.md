---
id: "0008"
title: "soilmotif-rs Is the Source of Truth; Host Packages Carry Generated Copies"
status: "Accepted"
date: 2026-12-13
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_6"
---

# 8. soilmotif-rs Is the Source of Truth; Host Packages Carry Generated Copies

## Context
Host packages must ship every Rust source they build (CRAN requires an offline, self-contained source package), but the core and its adapters are developed and tested in this workspace. Two editable copies of the same crate would drift.

## Decision
The core and its binding crates are developed only in the soilmotif-rs workspace. A sync script in this repository generates the host's Rust sources, standalone workspace manifests, and matching lockfiles, with a shared pin to the source commit. The generated copies are never edited by hand; changes flow only from soilmotif-rs to the host.

## Consequences
* One place to change and test Rust code; host packages build offline with locked versions.
* Every Rust change needs a sync and wrapper regeneration in the host package, and the host's history contains generated diffs.
* A published upstream could later replace the copy with a git or registry dependency without changing the one-way flow.

## Notes
* Plan 17: `scripts/sync-r-package.sh <pkg>` generates the Arrow-capable workspace in `<pkg>/src/rust/` (core, R, Arrow, and SIMD) and the default FFI workspace in `<pkg>/src/rust/ffi/` (core and R without Arrow dependencies). Each has its own `Cargo.toml` and `Cargo.lock`; `src/rust/SOURCE_COMMIT` pins both.
* In {soilmotif}, run `savvy-cli update . src/rust/soilmotif-r` after every sync and vendor third-party crates after the last sync (ADR 0009).
* 2026-12-31: ADR 0014 (Proposed) would replace this record. The sync script and the generated copies are already gone.
