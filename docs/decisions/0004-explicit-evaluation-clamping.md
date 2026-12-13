---
id: "0004"
title: "Clamping Is an Explicit Evaluation Choice, Never Applied to Fits"
status: "Proposed"
date: 2026-12-12
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "SPEC Gapped Splines; EXECUTION_PLAN_2, EXECUTION_PLAN_4"
---

# 4. Clamping Is an Explicit Evaluation Choice, Never Applied to Fits

## Context
Physical bounds are useful for presentation, but clamping fitted values silently changes integrals and breaks conservation and exact derivatives.

## Decision
Fits, stored coefficients, and kernel outputs are never clamped implicitly. Clamping is something a caller explicitly asks for at evaluation time.

## Consequences
* Integrals and gradients stay consistent with returned values; clamping is visible at the call site.
* Unclamped outputs can leave physical ranges unless callers opt in.

## Notes
* 2026-12-12: Spline evaluation exposes `ClampPolicy` (`None`, `ClampEval`).
* 2026-12-13: Shape spline evaluators return unclamped values.
