---
id: "0004"
title: "Clamping Is an Explicit Evaluation Choice, Never Applied to Fits"
status: "Accepted"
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
Fitting does not clip fitted values or stored coefficients to presentation bounds. Callers request that clipping explicitly at evaluation time. This policy does not change bounds intrinsic to a model or physical calculation, such as saturation in a motif sigmoid or the physical bounds of the fine-earth fraction.

## Consequences
* Fits, integrals, and gradients retain their numerical meaning; optional presentation clipping is visible at the evaluation call site.
* Unclamped outputs can leave physical ranges unless callers opt in.

## Notes
* 2026-12-12: Spline evaluation exposes `ClampPolicy` (`None`, `ClampEval`).
* 2026-12-13: Shape spline evaluators return unclamped values.
* CSR spline evaluation and interval means take explicit evaluation bounds.
