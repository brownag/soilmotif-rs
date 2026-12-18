---
id: "0003"
title: "Allocation-Free APIs over Caller-Owned Buffers"
status: "Accepted"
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
Core functions do not allocate on the heap. Callers own the output buffers and supply scratch when the operation requires it; bounded scratch can live on the stack. APIs perform their documented preflight checks before writing outputs. For example, `fit_csr` leaves outputs untouched on validation or capacity errors. A failure after batch processing starts can leave earlier results or visitor side effects visible; consult the operation's documented guarantees before retrying.

## Consequences
* Adapters can reuse buffers across calls. Retrying after a late failure requires accounting for any results or side effects already produced.
* Signatures are longer and callers must size buffers correctly.

## Notes
* 2026-12-12: Bounded working memory uses const-generic stack capacity (`MAX_H`) in the spline fitter and motif fitter.
* 2026-12-13: Unbounded working memory (spline shapes) uses caller scratch sized by public `const fn`s, with no fixed cap. Jacobians are flat point-major row-major.
