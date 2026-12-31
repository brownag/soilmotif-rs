---
id: "0009"
title: "Host Packages Vendor Third-Party Crates as a Generated Build Artifact"
status: "Accepted"
date: 2026-12-13
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_6"
---

# 9. Host Packages Vendor Third-Party Crates as a Generated Build Artifact

## Context
CRAN-style host packages must build offline, with bounded parallelism, from the source tarball alone. The generated copy of the workspace crates (ADR 0008) still depends on third-party crates from crates.io. Committing those sources would bloat host history and drift from the pruned lockfile.

## Decision
After the last sync, the host package vendors third-party crates for each locked Rust workspace into separate Cargo directory sources (default FFI and opt-in Arrow), each with its own source configuration. One generated `vendor.tar.xz` contains both directory sources and configs and ships in a single R source tarball. The archive and configs are not committed. At install, configure unpacks the archive when present, selects the workspace and its matching source configuration, and builds with `--locked --offline -j 2`. Without the archive it uses an online development build. The vendoring script generates the package's third-party authors file from both configurations.

## Consequences
* Source tarballs install offline with locked versions, and host git history stays free of vendored code.
* A clean clone must run sync, wrapper regeneration and vendoring, in that order, before building a release tarball. A sync wipes the archive.
* Every new third-party dependency in a binding crate grows the tarball and the authors file, so dependencies in adapter crates must be kept lean.

## Notes
* In {soilmotif}, run `make sync`, then `make vendor` (`tools/vendor-rust.sh`), then `R CMD build`. `inst/AUTHORS` is generated and transliterated to ASCII.
* Plan 17: Configure selects `src/rust/ffi` for the default Rust 1.81 FFI build and `src/rust` for the opt-in Rust 1.89 Arrow build. Makevars runs Cargo from the selected workspace so it uses that workspace's `.cargo/config.toml`. Both modes were installed offline from the same R source tarball.
* 2026-12-13: Plan 6 removed tokio and OpenBLAS from the legacy adapter partly to keep the vendored set small.
* 2026-12-13: Plan 7 (G19b, `7eecfb1`, `f15b703`) dropped `nalgebra`, `serde`, and `argmin` default features from `soilmotif-r`, cutting `cargo tree -p soilmotif-r --features ffi -e normal` from 155 to 80 lines (-29 lockfile packages) and trimming `{soilmotif}/inst/AUTHORS` by 260 lines.
* 2026-12-31: {soilmotif} has one Cargo manifest, lockfile and vendored directory for both the default and Arrow builds, and no sync step (ADR 0014). A single setup became possible when its minimum moved to Rust 1.85, whose Cargo can read edition 2024 crates in the Arrow dependency tree. A release tarball needs only `make vendor`; the archive now also contains the core crates.
