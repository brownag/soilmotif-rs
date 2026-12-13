---
id: "0003"
title: "Allocation-Free APIs over Caller-Owned Buffers"
status: "Proposed"
date: 2026-12-12
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_2, EXECUTION_PLAN_3, EXECUTION_PLAN_4"
---

# 3. Allocation-Free APIs over Caller-Owned Buffers

## Context
Core functions run in tight per-profile and per-pixel loops and inside hosts that manage their own memory. Without allocation, the core needs one consistent way to take inputs, return results, and report errors.

## Decision
Core functions do not allocate. Callers own all output and working memory and pass it in as slices. Every input and buffer is validated before anything is written, so a failed call leaves caller memory unchanged.

## Consequences
* Adapters can reuse buffers across calls; error paths are safe to retry.
* Signatures are longer and callers must size buffers correctly.

## Notes
* 2026-12-12: Bounded working memory uses const-generic stack capacity (`MAX_H`) in the spline fitter and motif fitter.
* 2026-12-13: Unbounded working memory (spline shapes) uses caller scratch sized by public `const fn`s, with no fixed cap. Jacobians are flat point-major row-major.
