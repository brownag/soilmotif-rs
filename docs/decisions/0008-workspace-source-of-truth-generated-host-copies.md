---
id: "0008"
title: "soilmotif-rs Is the Source of Truth; Host Packages Carry Generated Copies"
status: "Proposed"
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
The core and its binding crates are developed only in the soilmotif-rs workspace. A host package receives a generated copy of the crates it needs, written by a sync script in this repository, with a standalone workspace manifest, a lockfile pruned from this workspace's lock, and a pin to the source commit. The copy is never edited by hand; changes flow only from soilmotif-rs to the host.

## Consequences
* One place to change and test Rust code; host packages build offline with locked versions.
* Every Rust change needs a sync and wrapper regeneration in the host package, and the host's history contains generated diffs.
* A published upstream could later replace the copy with a git or registry dependency without changing the one-way flow.

## Notes
* 2026-12-13: `scripts/sync-r-package.sh <pkg>` writes `<pkg>/src/rust/` (`soilmotif-core`, `soilmotif-r`, generated `Cargo.toml` with the release profile, pruned `Cargo.lock`, `SOURCE_COMMIT`). In {soilmotif}, run `savvy-cli update . src/rust/soilmotif-r` after every sync.
* 2026-12-13: soilmotif-rs has no remote yet; vendoring third-party crates for CRAN happens in the host package after the last sync.
