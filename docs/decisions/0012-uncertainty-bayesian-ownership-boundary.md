---
id: "0012"
title: "Uncertainty, Bootstrap, and Bayesian Ownership Boundary and G42 Draw Contract"
status: "Accepted"
date: "2026-12-27"
authors:
  - "Andrew Gene Brown"
supersedes: null
superseded_by: null
source_context: "EXECUTION_PLAN_20"
---

# 12. Uncertainty, Bootstrap, and Bayesian Ownership Boundary and G42 Draw Contract

## Context

`{soilmotif}` exposes three uncertainty and Bayesian workflows across R (`R/uncertainty.R`, `R/bayesian.R`, `R/fit.R`, `R/fit-rust-wrappers.R`, `R/broom-methods.R`, `R/plot.R`, `R/ggplot-helpers.R`) and `crates/soilmotif-r/src/` (`uncertainty.rs`, `optimizer.rs`, `ffi.rs`):

1. Single-profile uncertainty via `sm_optim(..., uncertainty_method = ...)` calling `optimize_with_uncertainty_rust` (Hessian, Fisher information, and leave-one-out jackknife).
2. Adaptive residual bootstrap via `sm_optim_bootstrap(...)` calling `bootstrap_engine_rust` (parametric, AR(1) sieve, and block bootstrap).
3. Bayesian prior generation via `sm_to_priors`, `sm_to_brms_priors`, and `sm_to_stan_priors` over fitted or bootstrapped results.

Under ADRs 0001–0003 and 0007, `soilmotif-core` must remain `#![no_std]` and allocation-free over caller-owned buffers, while host FFI stays behind `soilmotif-r`'s `ffi` feature over plain-Rust adapter logic. At the same time, downstream GPU/CPU stock-quantile work (`G42`) requires a canonical parameter-draw contract so uncertainty draws produced by `soilmotif-r` can be evaluated directly against `soilmotif-core` without redefining inputs or scaling semantics.

An audit of `{soilmotif}` (`feat/rust-core` `3811adc`) and `crates/soilmotif-r/src/` shows where each responsibility belongs and surfaces bounded legacy quirks in `uncertainty.rs`, `ffi.rs`, and the R wrappers that need cleanup before `{soilmotif}` release (`G45`) and `G42`.

## Decision

1. **Ownership boundary:**
   * **Keep in R (`{soilmotif}`):** R input validation, S3 class construction and summaries (`bootstrap_result`, `print`, `summary`), `broom` tidiers (`tidy`, `glance`, `augment`), visualization (`plot`, `sm_extract_plot_data`, `sm_prepare_ggplot_data`, `sm_plot_bootstrap_params`), and Bayesian prior formatting (`R/bayesian.R`). None of these are numerical bottlenecks, and keeping them in R avoids coupling Rust crates to R S3 conventions or `brms`/`rstan` string syntax.
   * **Keep in Adapter Rust (`soilmotif-r`):** All RNG-driven bootstrap resampling (`rand`, `rand_pcg`), `rayon`-parallel resampling/jackknife loops, `argmin`-coupled optimization and finite-difference Hessian inversion (`compute_hessian_standard_errors`, `optimize_with_uncertainty`, `sieve_bootstrap`, `parametric_bootstrap`, `block_bootstrap`) live in plain Rust modules (`uncertainty.rs`, `optimizer.rs`) so they remain testable via `cargo test` without an R runtime (ADR 0007). Savvy wrappers (`ffi.rs`) remain thin feature-gated boundary converters.
   * **Keep in Core (`soilmotif-core`):** Pure `#![no_std]`, allocation-free scalar `f64` math kernels (`shape::eval_shape`, `shape::shape_param_gradient`, `motif::*`, `spline::*`, `integrate::*`, `csr::*`) that adapters and `G42` evaluate per parameter draw (ADRs 0001–0003). No RNG, `rayon`, heap allocation, Hessian matrix inversion, or bootstrap loops enter `soilmotif-core`.
2. **Bounded cleanup:** Fix the concrete legacy quirks inventoried below in `uncertainty.rs`/`ffi.rs` (Task 20.2.1) and the scoped R wrapper bugs in `R/uncertainty.R`/`R/fit-rust-wrappers.R` (Task 20.4.1), while keeping general optimizer rewrites and unrelated R refactors out of scope.
3. **Canonical `G42` draw contract:** Standardize parameter-draw exchange and golden verification on the `f64` schema defined below, backed by the deterministic golden fixture ([`tests/golden/uncertainty_draws.json`](../../tests/golden/uncertainty_draws.json)) and Rust contract test ([`crates/soilmotif-r/tests/uncertainty_contract.rs`](../../crates/soilmotif-r/tests/uncertainty_contract.rs)).

### Routine-by-Routine Ownership Matrix

| Entry point / routine | Location | Ownership | Rationale & ADR alignment |
|---|---|---|---|
| `sm_to_priors`, `sm_to_brms_priors`, `sm_to_stan_priors` | `R/bayesian.R:41,118,164` | **Keep in R** | Pure R summary/string formatting for `brms` and `rstan`; no heavy numerical loop; requires no R dependency in Rust (ADR 0001). |
| `sm_optim_bootstrap`, `.validate_bootstrap_inputs`, `.process_bootstrap_result`, `.compute_bootstrap_summary` | `R/uncertainty.R:116,244,348,452` | **Keep in R** | R-side input validation, config marshaling, S3 `bootstrap_result` assembly, and diagnostic summaries over `bootstrap_engine_rust`. |
| `print.bootstrap_result`, `summary.bootstrap_result` | `R/uncertainty.R:508,564` | **Keep in R** | R S3 presentation methods. |
| `tidy.*`, `glance.*`, `augment.*` (`soilmotif_optimization`, `bootstrap_result`) | `R/broom-methods.R:24-351` | **Keep in R** | R `broom` S3 generics/methods and `data.frame` shaping. |
| `plot.soilmotif_optimization`, `sm_extract_plot_data`, `sm_plot_bootstrap_params`, `sm_prepare_ggplot_data` | `R/plot.R:33,145,267`, `R/ggplot-helpers.R:37` | **Keep in R** | Base R / `ggplot2` visualization and CI ribbon prep. |
| `sm_optim` (`optimize_with_uncertainty_rust` caller) | `R/fit.R:391,460-523` | **Keep in R** | R dispatch wrapper; currently validates `"profile_likelihood"` and `"bootstrap"` (`R/fit.R:461`) which Rust silently treats as `"none"` (deferred post-Plan-20 cleanup). |
| `bootstrap_engine_rust` (duplicate) | `R/fit-rust-wrappers.R:659` | **Remove in R (Task 20.4.1)** | Duplicates and shadows savvy-generated `R/000-wrappers.R:57`; matches prior duplicate removal noted at `R/fit-rust-wrappers.R:674-677`. |
| `bootstrap_engine_rust`, `optimize_with_uncertainty_rust` (generated R wrappers) | `R/000-wrappers.R:57,199` | **Keep in R (generated)** | Generated by `savvy-cli update` from `soilmotif-r` (ADR 0008); never hand-edited. |
| `optimize_with_uncertainty_rust`, `bootstrap_engine_rust` (FFI) | `crates/soilmotif-r/src/ffi.rs:363,430` | **Adapter Rust (`soilmotif-r`, `ffi`)** | Thin `savvy` boundary marshaling behind `#[cfg(feature = "ffi")]` (ADR 0007). |
| `optimize_with_uncertainty`, `compute_jackknife_uncertainty`, `compute_parameter_correlations`, `optimize_fast_bootstrap_wide`, `ShapeCostFunction::hessian` | `crates/soilmotif-r/src/optimizer.rs:875,1020,1122,635,176` | **Adapter Rust (`soilmotif-r`)** | Uses `argmin`, `rayon`, `Vec`, `String`, and `Arc<dyn ObjectiveFunction>`; host-free testable plain Rust (ADRs 0001, 0003, 0007). |
| `compute_hessian_standard_errors`, `invert_hessian`, `compute_correlations` | `crates/soilmotif-r/src/uncertainty.rs:34,86,152` | **Adapter Rust (`soilmotif-r`)** | Allocates `Vec<Vec<f64>>` and `String` errors; coupled to `optimizer.rs` Hessian/Fisher paths (ADRs 0001, 0003). |
| `fit_ar1_model`, `resample_ar1_innovations`, `reconstruct_residuals_from_innovations`, `resample_blocks`, `compute_aic` | `crates/soilmotif-r/src/uncertainty.rs:190,234,275,1007,1131` | **Adapter Rust (`soilmotif-r`)** | Bootstrap residual modeling and `rand` resampling helpers using `Vec` (ADRs 0001, 0003). |
| `sieve_bootstrap`, `parametric_bootstrap`, `block_bootstrap`, `perform_initial_optimization`, `perform_bootstrap_iteration` | `crates/soilmotif-r/src/uncertainty.rs:292,557,747,1028,1087` | **Adapter Rust (`soilmotif-r`)** | Uses `rand_pcg::Pcg64`, `rayon`, `Vec`, and `optimizer.rs`; plain-Rust testable without `ffi` (ADRs 0001, 0003, 0007). |
| `shape::eval_shape`, `shape::shape_param_gradient`, `motif::*`, `spline::*`, `integrate::*`, `csr::*` | `crates/soilmotif-core/src/` | **Core (`soilmotif-core`)** | Pure `#![no_std]`, allocation-free `f64` scalar math kernels evaluated per draw by `soilmotif-r` and `G42` (ADRs 0001–0003). |

### Bounded Inventory of Legacy Quirks

#### Scoped to Task 20.2.1 (`crates/soilmotif-r/src/uncertainty.rs` and `ffi.rs`)

1. **Hardcoded `ascending = false`:** `sieve_bootstrap` (`uncertainty.rs:335`, plus its AR(1) fallback call to `parametric_bootstrap` at `L374`), `parametric_bootstrap` (`L608`), `block_bootstrap` (`L787`), and `perform_initial_optimization` (`L1047`, `L1054`) hardcode `ascending = false`, and `ffi.rs::bootstrap_engine_rust` (`L430`) does not parse `ascending` from `config`. **Fix:** Plumb `ascending: bool` through all five functions and parse optional `"ascending"` in `ffi.rs::bootstrap_engine_rust`, defaulting to `false` when omitted from the R `config` list for backward compatibility.
2. **`block_bootstrap` `failed_indices` bug:** At `uncertainty.rs:983`, `block_bootstrap` pushes `param_samples.len() as i32` (the count of successful draws seen so far) instead of the 0-based bootstrap iteration index `i as i32` (as `sieve_bootstrap` does at `L520` and `parametric_bootstrap` does at `L714`). **Fix:** Enumerate `bootstrap_results` and push `i as i32`.
3. **Ignored bootstrap parameters and stale comments:** `perform_initial_optimization` (`uncertainty.rs:1034-1036`) accepts `_optimizer`, `_fallback_strategy`, and `_max_retries` but ignores them and unconditionally calls `optimizer::optimize_fast_bootstrap_wide` (whose doc comment at `L1039` still says "21 points per dimension (441 total for 2D)" while `optimizer.rs:659` runs 51 points per dimension). Separately, `parametric_bootstrap` (`L583`) and `block_bootstrap` (`L769`) contain stale `let _ = seed;` statements even though `seed` is used in the iteration loop. **Fix:** Remove stale `let _ = seed;` and doc mismatches; explicitly document (or conservatively wire without changing default grid-search behavior or rewriting `optimizer.rs`) the `_optimizer`/`_fallback_strategy`/`_max_retries` parameters using only existing `optimizer.rs` entry points.
4. **Zero Rust unit tests in `uncertainty.rs`:** `uncertainty.rs` has no `#[cfg(test)]` tests. **Fix:** Add deterministic plain-Rust unit tests (compiling without `ffi` per ADR 0007) covering `compute_hessian_standard_errors` (well-conditioned + empty/non-square/singular rejection), `optimizer::optimize_with_uncertainty` (Hessian, Fisher, Jackknife, invalid method), and fixed-seed `parametric_bootstrap`, `sieve_bootstrap`, and `block_bootstrap` (exact seed repeatability, `ascending = true` vs `false`, finite outputs, and `failed_indices` correctness).
5. **FFI error-list consistency check (`ffi.rs:373-381`):** `optimize_with_uncertainty_rust`'s failure closure returns `std_errors` as an empty integer vector (`OwnedIntegerSexp::new(0)`) instead of `reals(&[])` and omits `converged`/`final_cost`. Keep `optimize_with_uncertainty_rust`'s public signature stable and fix or document only within `ffi.rs` if safe for existing `R/fit.R` callers.

#### Scoped to Task 20.4.1 (`{soilmotif}` host package)

1. **Duplicate wrapper in `R/fit-rust-wrappers.R:659`:** Remove `bootstrap_engine_rust()` from `R/fit-rust-wrappers.R` so callers use the savvy-generated wrapper in `R/000-wrappers.R:57` directly (matching the prior cleanup note at `R/fit-rust-wrappers.R:674-677`).
2. **Plumb `ascending` in `R/uncertainty.R::sm_optim_bootstrap`:** Add `ascending = FALSE` (preserving exact backward-compatible numerical behavior for existing callers while letting callers pass `ascending = TRUE`), forward it in `config`, and regenerate `man/sm_optim_bootstrap.Rd` via `make document`.
3. **Docstring/default alignment in `R/uncertainty.R`:** Align the roxygen `@param sieve_threshold` note (`R/uncertainty.R:22` says `default: 20` while the signature at `L125` defaults to `10000L`) and document `"block"` / `ascending` accurately.
4. **Deterministic R behavior checks:** Add fixed-seed repeatability (`parametric`, `sieve`, `block`), `ascending = TRUE` vs `FALSE`, and Hessian/Fisher/Jackknife checks in `tests/testthat/test-uncertainty.R`, plus deterministic bootstrap-to-priors checks (`sm_to_priors`, `sm_to_brms_priors`, `sm_to_stan_priors`) in `tests/testthat/test-bayesian.R`.

#### Deferred Post-Plan-20 Host Cleanup (out of Task 20.4.1 scope)

1. **`R/fit.R:461-477` unsupported `uncertainty_method` names:** `sm_optim()` validates `c("none", "hessian", "fisher", "jackknife", "profile_likelihood", "bootstrap")`, whereas `optimizer.rs:1008` silently treats `"profile_likelihood"` and `"bootstrap"` as `"none"` (returning `NULL` uncertainty fields while R labels `uncertainty_method` with the requested string). Rejecting or warning on unimplemented methods in `R/fit.R` is deferred out of Task 20.4.1 so `R/fit.R` stays untouched in Plan 20.
2. **`R/uncertainty.R:425-432` `original_fit` placeholder:** `.process_bootstrap_result` populates `original_fit$params` with `initial_params` and `NA_real_` diagnostics rather than returning the initial Rust optimization fit.
3. **`R/bayesian.R:55` parameter naming:** `sm_to_priors()` assigns generic `param_1..param_k` names to `bootstrap_result` draws rather than family-specific parameter names.

### Canonical `G42` Parameter-Draw Schema

Downstream `G42` stock-quantile experiments consume parameter draws produced by `soilmotif-r` (or serialized golden/fixture JSON) and evaluate per-draw depth profiles and stocks against `soilmotif-core` (`f64` scalar reference) without redefining scaling or depth conventions.

| Field | Type / Layout | Semantics & Units |
|---|---|---|
| `schema_version` | `string` (`"soilmotif.draws.v1"`) | Contract version identifier. |
| `draw_index` | `u32[]` (length `n_draws`) | 0-based draw index `0..n_draws` matching bootstrap iteration order (invalid draws keep their index and are flagged in `valid_mask`). |
| `param_names` | `string[]` (length `n_params`) | Ordered parameter names matching `soilmotif_core::shape::ShapeKind` layout (see table below). |
| `param_values` | flat row-major `f64[n_draws * n_params]` (or `f64[][]`) | Row-major `[n_draws][n_params]` parameter values in `f64` (the canonical fixture uses a flat array indexed by `draw_index * n_params + param_idx`); invalid draws store `NaN` or sentinel values masked by `valid_mask`. |
| `shape_family` | `string` | Canonical shape name mapped to `soilmotif_core::shape::ShapeKind` (`"uniform"`, `"gradational"`, `"exponential"`, `"sigmoid"` / `"wetting_front"`, `"abrupt"`, `"peak"`, `"minimax"`, `"monotone_cubic_spline"`, `"restricted_cubic_spline"`). |
| `ascending` | `bool` | Depth-direction flag passed directly to `soilmotif_core::shape::eval_shape` / `soilmotif_r::shape_functions::eval_shape`. |
| `obs_min`, `obs_max` | `f64`, `f64` | Linear proportional scaling bounds (`scale_method = "proportional"`). Normalized shape output `f` in `[0, 1]` maps to `obs_min + f * (obs_max - obs_min)`; when `obs_max - obs_min < 1e-10`, all depths take constant `obs_min`. |
| `scale_method` | `string` (`"proportional"`) | Explicit scaling rule (`"proportional"` matching `uncertainty.rs` and `R/fit.R` with `use_rust = TRUE`). |
| `depths` | `f64[]` (length `n_depths`) | Evaluation depth grid, strictly increasing downward. |
| `depth_units` | `string` (`"cm"`) | Units for `depths` and depth-domain shape parameters. |
| `value_units` | `string` (e.g. `"g C/kg"`, `"%"`) | Units of `obs_min`, `obs_max`, and scaled profile values. |
| `stock_units` | `string` (`"Mg C/ha"`, optional if non-stock property) | Units when `G42` integrates scaled property profiles with bulk density (`g/cm^3`) and fine-earth fraction (`1 - rf`) via `soilmotif_core::integrate` (`0.1` scale factor). |
| `dtype` | `string` (`"f64"`) | Authoritative numerical precision per ADR 0002; `f32` storage/GPU narrowing is permitted only at the transfer/storage boundary with explicit error accounting. |
| `layout` | `string` (`"row_major"`) | Memory layout for `param_values` (`draw_index * n_params + param_idx`). |
| `seed` | `u64` or `null` | Base PRNG seed (`Pcg64`, iteration `i` seeded via `seed + i`). |
| `method` | `string` (`"parametric"`, `"sieve"`, `"block"`) | Bootstrap generator method. |
| `valid_mask` | `bool[]` (length `n_draws`) | `true` iff the draw converged with all finite `f64` parameters; `G42` quantile reductions exclude `false` entries. |
| `atol`, `rtol` | `f64`, `f64` (`1e-12`, `1e-12`) | Deterministic CPU `f64` replay and `soilmotif-core` evaluation parity tolerance per ADR 0002 under fixed `seed`, verified against [`tests/golden/uncertainty_draws.json`](../../tests/golden/uncertainty_draws.json) in [`crates/soilmotif-r/tests/uncertainty_contract.rs`](../../crates/soilmotif-r/tests/uncertainty_contract.rs). |
| `inputs` | `object` (optional fixture replay metadata) | Self-contained bootstrap inputs (`observed`, `initial_params`, `objective`, `optimizer`, `fallback_strategy`, `max_retries`, `n_bootstrap`) for deterministic golden replay tests; `G42` consumers ignore if absent. |

Canonical `param_names` by `ShapeKind` (`crates/soilmotif-core/src/shape.rs:41-51`):

* `Uniform` (1): `["level"]`
* `Gradational` (2): `["start_depth", "end_depth"]`
* `Exponential` (2): `["c0", "k"]`
* `Sigmoid` / `WettingFront` (2): `["start_depth", "end_depth"]`
* `Abrupt` (1 or 2): `["depth_discontinuity"]` or `["depth_discontinuity", "transition_width"]`
* `Peak` (2): `["depth_max", "width"]`
* `Minimax` (4): `["depth_min", "width_min", "depth_max", "width_max"]`
* `MonotoneCubicSpline` / `RestrictedCubicSpline` (`2 * k`, `k >= 2`): `["depth_0", "value_0", ..., "depth_{k-1}", "value_{k-1}"]`

## Consequences

* `soilmotif-core` stays `#![no_std]` and allocation-free without RNG, `rayon`, or R dependencies (ADRs 0001 and 0003).
* All uncertainty and bootstrap engines stay testable in plain Rust (`cargo test -p soilmotif-r --locked`) without R or `ffi` (ADR 0007).
* R keeps S3 presentation, `broom` methods, plotting, and `brms`/`rstan` prior formatting.
* `G42` has a single unambiguous `f64` parameter-draw schema (`obs_min`/`obs_max` scaling, `ascending`, units, and `valid_mask`) verified against `soilmotif-core` before GPU quantile work begins.

## Notes

* 2026-12-27: Drafted in Plan 20 Task 20.1.1 from direct inspection of `crates/soilmotif-r/src/{uncertainty,optimizer,ffi}.rs`, `crates/soilmotif-core/src/shape.rs`, and `{soilmotif}` (`3811adc`) `R/{bayesian,uncertainty,fit,fit-rust-wrappers,000-wrappers,broom-methods,plot,ggplot-helpers,util}.R`.
* 2026-12-27: Added deterministic golden draw fixture ([`tests/golden/uncertainty_draws.json`](../../tests/golden/uncertainty_draws.json), 8-draw fixed-seed `wetting_front` parametric bootstrap) and Rust contract test ([`crates/soilmotif-r/tests/uncertainty_contract.rs`](../../crates/soilmotif-r/tests/uncertainty_contract.rs)) verifying `soilmotif.draws.v1` schema fields, `soilmotif-r` sequential/parallel replay, and `soilmotif-core` quantile evaluation at `atol = 1e-12`, `rtol = 1e-12` in Task 20.3.1.
