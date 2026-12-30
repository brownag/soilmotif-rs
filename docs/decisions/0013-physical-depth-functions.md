---
id: "0013"
title: "Physical Depth Functions Are a Separate API from Normalized Shapes"
status: "Proposed"
date: 2026-12-30
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_23"
---

# 13. Physical Depth Functions Are a Separate API from Normalized Shapes

## Context
Normalized shapes describe profile form on a 0–1 scale, and some depend on which depths are queried in the same call. Quantities in property units need a fixed value at each depth and exact interval means, which normalized shapes cannot supply.

## Decision
Physical depth functions are a separate API from normalized shapes. They use property units and physical depth scales. The value at a depth depends only on that depth and the function's parameters. Each family defines its interval mean and interval integral. The core accepts any finite depth and leaves profile limits to callers. A missing row gives a missing result for that row only. An invalid profile fails the call.

## Consequences
* Two depth-function APIs coexist, and callers choose between them.
* Normalized shape behavior is unchanged.
* Each new family must define an interval mean as well as a point value.
* Callers track missing coverage themselves.

## Notes
* 2026-12-30: Families are `Constant`, `Linear`, `Exponential` and `Gaussian`, with flat parameter slices `[value]`, `[surface, slope]`, `[baseline, amplitude, length]` and `[baseline, amplitude, center, width]`. Slope and amplitude are signed; `length` and `width` must be greater than zero.
* 2026-12-30: A zero-thickness interval has no defined mean, so its mean is missing and its integral is `0.0`.
* 2026-12-30: `Exponential` takes decay length rather than rate. Length and width share depth units, and a fitter can still work in `1 / length`.
