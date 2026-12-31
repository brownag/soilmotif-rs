---
id: "0015"
title: "Bounded and Compositional Properties Use Plateau-and-Transition Profiles"
status: "Proposed"
date: 2026-12-31
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "Impossible values and jumps in curves fitted to SSURGO texture and organic matter"
---

# 15. Bounded and Compositional Properties Use Plateau-and-Transition Profiles

## Context
The equal-area spline can give values below 0 or above 100 %, and its curves for sand, silt and clay need not stay possible together. Clamping at evaluation (ADR 0004) hides this, but breaks the horizon averages and the sum. Smoothing does not help: once every average is matched exactly, a smooth curve with one quadratic per horizon is unique, so λ has no effect.

## Decision
A profile has one plateau per horizon. Two quadratic ramps join neighboring plateaus with equal value and slope. All parts of a composition share the ramps. The plateaus are solved so that every horizon average is matched in the original units. A composition can have 2 to 16 parts.

The caller chooses the scale of the ramps:

* **Original units (default).** Values stay within the range of the plateaus, and parts sum to the total at every depth. A plateau outside the limits narrows the transitions around it, down to a step.
* **Log ratio.** Ramps are straight in the logarithms of the parts, or in the logit of one bounded property. This is the curve that any isometric log-ratio basis gives, so no basis is chosen or stored. Averages are integrated numerically. Transitions are narrowed where a plateau would be more than 1000 times above or below its average.

Assumptions are stated, never silent:

* A log-ratio fit stops at a zero unless the caller gives a replacement value or asks for one from the column's reporting step.
* Transition width is an assumption unless boundary distinctness was observed. The default is half of the widest transition that fits. Callers can give a width in cm for each boundary.
* Rows with a missing part, or a sum more than 2 from 100, are left out and reported. Accepted rows are rescaled to the total.

Ramps are stored as fractions of the horizon thickness, so one fit serves means weighted by depth, fine-earth mass or mineral mass.

## Consequences
* Curves are possible at every depth without clamping, and averages still match.
* A zero beside a nonzero average is a step in original units. Fine particle-size splits have many of these.
* In a log-ratio fit, a part can pass both of its neighbors inside a transition, and overshoot is not always smaller than in original units.
* The curve within a horizon is still an assumption. Horizon averages alone cannot show which scale or width is closer to the soil.
* The equal-area spline stays available and unchanged.

## Notes
* Half-width fits of SSURGO DE001, dominant components, worst overshoot past the averages of the profile: sand, silt and clay 6.6 points in original units and 10.1 in log ratios; eight particle-size classes 3.7 and 10.4.
* In the eight-class fits, zeros replaced by 0.01 instead of 0.05 moved a curve by up to 16 points, and by 1e-6 up to 41. With three parts the change was below 0.1. A smaller replacement is not a neutral choice.
* Without the limit of 1000, wide transitions beside a thin and very different horizon needed plateaus as low as 1e-40 %, or no solution was found.
* Log-ratio means use 12 Gauss-Legendre points per ramp. The error grows with the jump in log ratio: about 3e-8 of the range for a jump of 6, and 4e-5 for a jump of 12.
