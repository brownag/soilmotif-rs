---
id: "0014"
title: "Host Packages Depend on Released Core Crates and Own Their Binding Crate"
status: "Accepted"
date: 2026-12-31
authors:
  - "Andrew Gene Brown"
supersedes: "0008"
superseded_by: null
source_context: "First crates.io release of the core crates"
---

# 14. Host Packages Depend on Released Core Crates and Own Their Binding Crate

## Context
Host packages carried generated copies of the core and its adapters because no released version existed to depend on (ADR 0008). Every Rust change then needed a sync, and the host's history filled with copied code. The core crates are now published, so a host can name a version like any other dependency.

A binding crate serves one host. It changes with that host's functions, documentation and tests, not with the core.

## Decision
The core and the adapters that several hosts can share are developed here and released to a public registry. A host package depends on released versions and commits no copy of their source.

A crate that binds the core to a single host package lives in that package's repository, as its only copy. It is not published. Host offline builds get the core the same way as every other dependency, from the host's vendored archive (ADR 0009).

## Consequences
* Each piece of code has one home, and a host's history shows only its own changes.
* A core change reaches a host through a release and a version update. Trying an unreleased core needs a local override that is never committed.
* Released versions are permanent, and the public API of the released crates follows semantic versioning. A breaking change needs a new minor version while they are at 0.x.
* The tests here no longer cover a host's binding crate. A core change that breaks a host is found when that host updates.

## Notes
* 2026-12-31: `soilmotif-core`, `soilmotif-simd` and `soilmotif-arrow` 0.1.0 are released under the MIT license. The other adapters are marked `publish = false`.
* 2026-12-31: `soilmotif-r` moved to `src/rust/` in {soilmotif}. The sync script was removed.
* 2026-12-31: The Python and DuckDB crates are still built in this workspace. No separate host package exists for them.
