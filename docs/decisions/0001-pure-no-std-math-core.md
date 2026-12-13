---
id: "0001"
title: "Pure no_std Math Core Isolated from Adapter Crates"
status: "Proposed"
date: 2026-12-12
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "SPEC Workspace Topology; EXECUTION_PLAN_1"
---

# 1. Pure no_std Math Core Isolated from Adapter Crates

## Context
The same math must run inside an R package, DuckDB extensions, storage tooling, and wasm32. Each host brings heavy or conflicting dependencies and its own toolchain constraints.

## Decision
All math lives in one `no_std` core crate with minimal dependencies. Host integrations are separate adapter crates that depend on the core; the core never depends on them.

## Consequences
* Host dependencies never reach the core or other hosts' builds; the core runs without `std`.
* The core gives up `std`/`alloc` conveniences; adapters convert host data into core inputs.

## Notes
* 2026-12-12: Workspace MSRV pinned at Rust 1.80; revisit when binding crates land.
* 2026-12-13: MSRV bumped to 1.81 (savvy 0.11 floor; `soilmotif-r` is the first binding crate).
* 2026-12-12: `libm` is the only runtime dependency.
