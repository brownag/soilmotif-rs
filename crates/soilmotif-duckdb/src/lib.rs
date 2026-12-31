//! Loadable DuckDB extension for soilmotif (v1 C API). Build with `--features extension`.

pub mod scalar;
pub mod transition;
pub mod transition_scan;
pub mod zarr_scan;

#[cfg(feature = "extension")]
use duckdb::{duckdb_entrypoint_c_api, Connection};

#[cfg(feature = "extension")]
#[duckdb_entrypoint_c_api(ext_name = "soilmotif", min_duckdb_version = "v1.2.0")]
pub fn extension_entrypoint(con: Connection) -> Result<(), Box<dyn std::error::Error>> {
    scalar::register(&con)?;
    zarr_scan::register(&con)?;
    transition::register(&con)?;
    transition_scan::register(&con)?;
    Ok(())
}
