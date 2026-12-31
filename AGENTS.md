# AGENTS.md

## Quick start

Run from the repository root:

```sh
cargo build --workspace --locked
cargo test --workspace --locked
cargo fmt --all -- --check
uv run --project reference pytest reference/tests -q
```

For a focused Rust check, run `cargo test -p soilmotif-core --test <test-target> --locked`, using a filename stem from `crates/soilmotif-core/tests/`.

## Find things

| Path | What to find |
| --- | --- |
| `Cargo.toml` | Workspace members and Rust toolchain requirements |
| `crates/soilmotif-core/src/lib.rs` | Public Rust modules and shared types |
| `crates/soilmotif-r/` | R adapter (savvy); wrappers sit behind the `ffi` feature, so `cargo test` runs without it |
| `crates/soilmotif-arrow/` | Arrow adapter (Rust >= 1.89); zero-copy flat sorted tables to core CSR and `RecordBatch` / C Data Interface, with default SIMD for compatible batches |
| `crates/soilmotif-zarr/` | Zarr v3 adapter (Rust >= 1.91); `soilmotif.v1` sharded storage, quantization budget, and consolidated metadata |
| `crates/soilmotif-duckdb/` | Loadable DuckDB extension (Rust >= 1.91, `extension` feature; v1 C API); `make -C crates/soilmotif-duckdb debug` and `make -C crates/soilmotif-duckdb test TEST=tests/sql/load.test` |
| `crates/soilmotif-simd/` | `no_std` fearless_simd SoA batch kernels (Rust >= 1.89); `fast_exp_simd` plus spline/stock and depth/mass kernels; `simd` and `std` are default features |
| `scripts/sync-r-package.sh` | Copies core and `soilmotif-r` into a host package's `src/rust/` |
| `crates/soilmotif-core/tests/` | Rust integration tests and fixture readers |
| `reference/soilmotif_ref/` | Python numerical reference and fixture generators |
| `reference/tests/` | Python reference tests |
| `tests/golden/` | Shared numerical fixtures |
| `planning/` | A separate private Git repository, ignored here: goals, execution plans, task records, and design notes. Clones and worktrees of this repository do not contain it |

## Workflows

For numerical changes, check the corresponding reference implementation and fixture provenance. Regenerate affected fixtures with their documented generator where available, inspect the resulting diffs, then run the relevant reference and Rust tests.

Never add `planning/` to this repository. Commit planning changes with `git -C planning`, and keep plan, wave, goal and task numbers out of new code, documentation and commit messages here. For work organized into planning waves, use the execution plan for scope and acceptance checks, `planning/tasks/` for task records, and the matching state file for verification results.

For R changes, edit only here, then in {soilmotif} run `make sync` (sync script, then `savvy-cli update . src/rust/soilmotif-r`) and `tools/vendor-rust.sh` after the last sync. Never hand-edit the copied `src/rust/`.

## Infrastructure

- The workspace minimum is Rust 1.81 (`crates/soilmotif-arrow`, `crates/soilmotif-py`, and `crates/soilmotif-simd` require Rust 1.89; `crates/soilmotif-zarr` and `crates/soilmotif-duckdb` require Rust 1.91). Gates: `CARGO_RESOLVER_INCOMPATIBLE_RUST_VERSIONS=fallback cargo +1.81.0 test --workspace --exclude soilmotif-arrow --exclude soilmotif-zarr --exclude soilmotif-duckdb --exclude soilmotif-py --exclude soilmotif-simd --locked && cargo +1.89.0 test -p soilmotif-arrow -p soilmotif-py --locked && cargo +1.89.0 test -p soilmotif-arrow --no-default-features --locked && cargo +1.89.0 test -p soilmotif-simd --locked && cargo +stable test -p soilmotif-simd --no-default-features --locked && cargo +stable test -p soilmotif-zarr --locked && cargo +stable test -p soilmotif-duckdb --locked && cargo +1.81.0 fmt --all -- --check && cargo +1.81.0 build -p soilmotif-core --no-default-features --target wasm32-unknown-unknown --locked && cargo +1.89.0 build -p soilmotif-simd --target wasm32-unknown-unknown --no-default-features --features simd --locked`.
- Verify the `no_std` build with `cargo +1.81.0 build -p soilmotif-core --target wasm32-unknown-unknown --locked` after installing that Rust target.
- The Python reference requires Python 3.12 or later. Its dependencies and lockfile are under `reference/`.

## References

- [Architecture decision records](docs/decisions/README.md), notably 0007 (FFI behind a feature) and 0008 (generated host copies)
