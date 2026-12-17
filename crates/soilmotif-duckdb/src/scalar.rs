//! Scalar SQL functions (filled by task 12.2.1).
//!
//! Contract: see planning/tasks/12.1.1.todo.md. `sm_fit_mass_spline`,
//! `sm_integrate_mass_stock`, `sm_ilr_forward`, `sm_ilr_inverse`. NULL in gives NULL
//! out; invalid input raises `soilmotif: <function>: <reason>`.

#[cfg(feature = "extension")]
pub fn register(_con: &duckdb::Connection) -> Result<(), Box<dyn std::error::Error>> {
    Ok(())
}
