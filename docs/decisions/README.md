# Architecture Decision Records

Only decisions that are costly to reverse. Each record states the decision and its review status; implementation specifics are in the notes. Ordered by importance to the Rust core, then by date.

| ID | Title | Status | Date | Supersedes | Superseded By |
|---|---|---|---|---|---|
| [0001](0001-pure-no-std-math-core.md) | Pure no_std Math Core Isolated from Adapter Crates | Accepted | 2026-12-12 | - | - |
| [0002](0002-f64-scalar-reference-f32-boundaries.md) | Scalar f64 Kernels as the Numerical Reference; f32 Only at Storage and SIMD Boundaries | Accepted | 2026-12-12 | - | - |
| [0003](0003-allocation-free-caller-owned-buffers.md) | Allocation-Free APIs over Caller-Owned Buffers | Accepted | 2026-12-12 | - | - |
| [0004](0004-explicit-evaluation-clamping.md) | Clamping Is an Explicit Evaluation Choice, Never Applied to Fits | Accepted | 2026-12-12 | - | - |
| [0005](0005-analytical-parameter-gradients.md) | Analytical Parameter Gradients, Separate from Depth Derivatives | Accepted | 2026-12-13 | - | - |
| [0006](0006-typed-enum-shape-dispatch.md) | Typed Enum Dispatch for Shape Families | Accepted | 2026-12-13 | - | - |
| [0007](0007-adapter-ffi-behind-feature.md) | Adapter Crates Keep Host FFI Behind a Feature over Plain-Rust Logic | Accepted | 2026-12-13 | - | - |
| [0008](0008-workspace-source-of-truth-generated-host-copies.md) | soilmotif-rs Is the Source of Truth; Host Packages Carry Generated Copies | Superseded | 2026-12-13 | - | 0014 |
| [0009](0009-host-vendored-offline-builds.md) | Host Packages Vendor Third-Party Crates as a Generated Build Artifact | Accepted | 2026-12-13 | - | - |
| [0010](0010-core-csr-batch-api-and-zero-copy-arrow-adapter.md) | Core CSR Batch API with Zero-Copy Flat-Table Arrow Adapter | Proposed | 2026-12-13 | - | - |
| [0011](0011-per-crate-msrv-with-fallback-resolver.md) | Per-Crate MSRV Policy with MSRV-Aware Fallback Resolution | Proposed | 2026-12-13 | - | - |
| [0012](0012-uncertainty-bayesian-ownership-boundary.md) | Uncertainty, Bootstrap, and Bayesian Ownership Boundary and G42 Draw Contract | Accepted | 2026-12-27 | - | - |
| [0013](0013-physical-depth-functions.md) | Physical Depth Functions Are the Base; Normalization Is a Separate Step | Proposed | 2026-12-30 | - | - |
| [0014](0014-host-packages-depend-on-released-core-crates.md) | Host Packages Depend on Released Core Crates and Own Their Binding Crate | Accepted | 2026-12-31 | 0008 | - |
| [0015](0015-plateau-transition-profiles.md) | Bounded and Compositional Properties Use Plateau-and-Transition Profiles | Accepted | 2026-12-31 | - | - |
| [0016](0016-plateau-transition-store-encoding.md) | Transition Profiles Are Stored as Plateaus and Ramp Fractions in soilmotif.v1 | Accepted | 2026-12-31 | - | - |
