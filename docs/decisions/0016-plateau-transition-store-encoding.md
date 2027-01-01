---
id: "0016"
title: "Transition Profiles Are Stored as Plateaus and Ramp Fractions in soilmotif.v1"
status: "Accepted"
date: 2026-12-31
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "Storage for plateau-and-transition profiles"
---

# 16. Transition Profiles Are Stored as Plateaus and Ramp Fractions in soilmotif.v1

## Context
A plateau-and-transition profile (ADR 0015) could be stored as up to three quadratics per horizon. That triples the parameter arrays, has no exact form on the log-ratio scale, and hides the assumptions behind the curve.

## Decision
`soilmotif.v1` gains the encoding `plateau_transition`. A property stores one plateau array per part, in original units on both scales, and two arrays of ramp fractions shared by its parts. `boundary_z` is required. The property metadata records the parts, limits, scale, replacement values, and whether widths were assumed, estimated or observed.

`schema_version` stays `1.0`. Existing stores do not change, and older readers refuse the new encoding by name.

## Consequences
* Three parts take 5 values per horizon instead of 9 or more, and `n` parts take `n + 2`.
* Plateaus can be read directly as percentages, but they are not horizon averages.
* Arrays default to `float32`. A narrower codec has to be requested per array; its effect on sums and averages has not been measured.
* `lambda` and `fidelity` are required by the schema but have no meaning for this encoding.
* Readers of the older encodings, including the DuckDB scan, need their own support for it.
