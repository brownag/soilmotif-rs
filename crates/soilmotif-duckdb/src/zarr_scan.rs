//! `read_soilmotif_zarr` table function (filled by task 12.2.2).
//!
//! Contract: see planning/tasks/12.1.1.todo.md. Required bbox
//! (`y_min`, `y_max`, `x_min`, `x_max`, inclusive); empty intersection yields zero rows.

#[cfg(feature = "extension")]
pub fn register(_con: &duckdb::Connection) -> Result<(), Box<dyn std::error::Error>> {
    Ok(())
}
