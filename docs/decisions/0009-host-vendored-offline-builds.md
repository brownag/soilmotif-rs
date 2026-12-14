---
id: "0009"
title: "Host Packages Vendor Third-Party Crates as a Generated Build Artifact"
status: "Proposed"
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
After the last sync, the host package vendors every third-party crate into one compressed archive with a vendoring script. The archive and its cargo source config are generated build artifacts: they ship in the source tarball but are not committed. At install, the package's configure step unpacks the archive when present and builds `--locked --offline -j 2`. Without the archive it does an ordinary online development build. Third-party crate authorship is generated into the package's authors file at the same time.

## Consequences
* Source tarballs install offline with locked versions, and host git history stays free of vendored code.
* A clean clone must run sync, wrapper regeneration and vendoring, in that order, before building a release tarball. A sync wipes the archive.
* Every new third-party dependency in a binding crate grows the tarball and the authors file, so dependencies in adapter crates must be kept lean.

## Notes
* 2026-12-13: In {soilmotif}, run `make sync`, then `make vendor` (`tools/vendor-rust.sh`), then `R CMD build`. The archive is `src/rust/vendor.tar.xz`, about 7 MB. `inst/AUTHORS` is generated and transliterated to ASCII. Cargo finds `.cargo/config.toml` from its working directory, so Makevars runs cargo from `src/rust`.
* 2026-12-13: Plan 6 removed tokio and OpenBLAS from the legacy adapter partly to keep the vendored set small.
* 2026-12-13: Plan 7 (G19b, `6398c77`, `d89fab9`) dropped `nalgebra`, `serde`, and `argmin` default features from `soilmotif-r`, cutting `cargo tree -p soilmotif-r --features ffi -e normal` from 155 to 80 lines (-29 lockfile packages) and trimming `{soilmotif}/inst/AUTHORS` by 260 lines.
