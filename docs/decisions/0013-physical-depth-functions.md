---
id: "0013"
title: "Physical Depth Functions Are the Base; Normalization Is a Separate Step"
status: "Proposed"
date: 2026-12-30
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_23"
---

# 13. Physical Depth Functions Are the Base; Normalization Is a Separate Step

## Context
A soil property has a value in its own units at each depth, whatever other depths are asked for. The first shape families instead describe form on a 0–1 scale, and some take that scale from the queried depths, so their values change with the query and have no fixed interval mean.

## Decision
A depth function is defined in property units over physical depth. Its value at a depth depends only on that depth and its parameters, and each family defines its interval mean and integral. The core accepts any finite depth and leaves profile limits to callers. A missing row gives a missing result for that row only; an invalid profile fails the call.

Normalization is an optional step on top: a physical function rescaled over a depth range the caller states. New normalized features are built this way and never take their scale from the query. Existing normalized shapes keep their current behavior and are not rebuilt on this base.

## Consequences
* New families are added once, in physical units, and any normalized form follows from them.
* Existing query-scaled shapes remain as a compatibility surface until they are deliberately retired. Until then some family names mean different things in the two APIs, so adapters must give them distinct names.
* Each new family needs an interval mean as well as a point value.
* Callers track missing coverage themselves.

## Notes
* 2026-12-30: The base is `depth_function`, with `Constant` `[value]`, `Linear` `[surface, slope]`, `Exponential` `[baseline, amplitude, length]` and `Gaussian` `[baseline, amplitude, center, width]`. Slope and amplitude are signed; `length` and `width` must be greater than zero.
* 2026-12-30: A zero-thickness interval has a missing mean and an integral of `0.0`.
* 2026-12-30: `Exponential` takes decay length rather than rate, so it shares depth units with `width`.
* 2026-12-30: The normalization step is not implemented. Shape splines and the `motif` staircase already return values in the caller's units and can join the base when their interval means are needed there.
