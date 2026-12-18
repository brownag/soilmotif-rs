---
id: "0006"
title: "Typed Enum Dispatch for Shape Families"
status: "Accepted"
date: 2026-12-13
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_4"
---

# 6. Typed Enum Dispatch for Shape Families

## Context
Callers choose a shape family at runtime. Dispatching on names would mean string parsing in the core and would hide missing cases until runtime.

## Decision
Shape families are selected by a typed enum with exhaustive matching. Mapping user-facing names to the enum is the adapters' job.

## Consequences
* No parsing or allocation in the core; adding a family forces every dispatch site to handle it.
* Adapters maintain the name-to-enum mapping; one shared signature carries arguments some families ignore.

## Notes
* 2026-12-13: `ShapeKind` with `eval_shape`, `shape_param_gradient`, `shape_depth_deriv`; `Sigmoid` and `WettingFront` share an implementation.
