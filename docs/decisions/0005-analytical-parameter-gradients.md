---
id: "0005"
title: "Analytical Parameter Gradients, Separate from Depth Derivatives"
status: "Proposed"
date: 2026-12-13
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_4"
---

# 5. Analytical Parameter Gradients, Separate from Depth Derivatives

## Context
Shape fitting needs gradients with respect to shape parameters. Numerical differentiation is slow, step-size sensitive, and unreliable at kinks.

## Decision
Parameter gradients are analytical. A family without a tractable analytical gradient does not get one until it is derived; numerical differentiation is used only to test. Gradients with respect to parameters and derivatives with respect to depth are separate APIs.

## Consequences
* Fast, accurate gradients with no extra dependency.
* Each derivation must be maintained alongside its evaluator; new families need a derivation before they support gradient-based fitting.

## Notes
* 2026-12-13: All current shape families have gradients. Piecewise behavior follows the value evaluator's branch; conventions are recorded in `planning/STATE_4.md`.
* 2026-12-13: Natural cubic spline gradients use a per-query adjoint solve.
