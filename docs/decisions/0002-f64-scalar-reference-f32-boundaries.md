---
id: "0002"
title: "Scalar f64 Kernels as the Numerical Reference; f32 Only at Storage and SIMD Boundaries"
status: "Proposed"
date: 2026-12-12
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "GOALS 2026-12-12; EXECUTION_PLAN_2, EXECUTION_PLAN_3"
---

# 2. Scalar f64 Kernels as the Numerical Reference; f32 Only at Storage and SIMD Boundaries

## Context
Gridded workloads need fast SIMD kernels and compact storage, which favor f32. Spline solves and conservation guarantees lose meaningful precision in f32, and fast kernels need an exact reference to be verified against.

## Decision
Core computation is scalar f64 and is built first. f32 appears only where data is stored or exchanged and in future SIMD kernels, which must match the scalar f64 path.

## Consequences
* Precise conservation and a stable reference for optimization work.
* Two precision regimes: tests must separate f64 math error from f32 storage error.

## Notes
* 2026-12-12: Spline coefficients are exported as f32 (`QuadCoeffs`); fitting solves run in f64.
* 2026-12-12: SIMD target is `fearless_simd` (G8), not yet implemented.
