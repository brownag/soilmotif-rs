---
id: "0011"
title: "Per-Crate MSRV Policy with MSRV-Aware Fallback Resolution"
status: "Proposed"
date: 2026-12-13
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_7"
---

# 11. Per-Crate MSRV Policy with MSRV-Aware Fallback Resolution

## Context
`soilmotif-core` and `soilmotif-r` target Rust 1.81 to remain compatible with CRAN's conservative `rustc` floor. However, modern ecosystem crates needed by optional adapters require newer toolchains (e.g., `arrow-*` 60.2.0 requires Rust 1.88; `zarrs` 0.23 requires Rust 1.91). Raising the workspace MSRV would break CRAN compatibility for `{soilmotif}`, while pinning ancient Arrow versions would forfeit current C Data Interface support and maintenance.

## Decision
The workspace, `soilmotif-core`, and `soilmotif-r` remain at `rust-version = "1.81"`. Adapter crates that require newer toolchains declare their own higher `rust-version` (e.g., `crates/soilmotif-arrow/Cargo.toml` sets `rust-version = "1.88"` and pins `arrow-*` to `"60"`). Workspace lockfile updates use `CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS=fallback` so shared transitive dependencies stay compatible with 1.81, and `scripts/sync-r-package.sh` excludes non-R adapters when syncing into `{soilmotif}`. CI gates run in two parts: 1.81 excluding higher-MSRV adapters, plus the adapter's own toolchain.

## Consequences
* `{soilmotif}` and `soilmotif-core` preserve Rust 1.81 compatibility and CRAN offline vendoring without blocking modern Arrow or Zarr adapters in the same workspace.
* Developers and CI must install both toolchains (`1.81.0` and `1.88.0`) and run the two-part `RS-GATES` command.
* Every manifest change must run `LOCK-UPDATE` with the fallback resolver and verify `cargo +1.81.0 build -p soilmotif-r --features ffi --locked` to catch accidental MSRV creep in shared transitive crates.

## Notes
* 2026-12-13: Established in Plan 7 (`a118055`, `8a496a6`). Documented in `AGENTS.md` under `Infrastructure`.
* 2026-12-31: `soilmotif-r` left this workspace and requires Rust 1.85 (ADR 0014). `soilmotif-core` stays at 1.81, and its tests are now the 1.81 check. The sync script no longer exists.
