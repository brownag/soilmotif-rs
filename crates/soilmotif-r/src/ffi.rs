//! savvy wrappers exposed to R.

use savvy::savvy;

/// Check that the Rust backend is available.
///
/// @export
#[savvy]
fn check_rust_backend() -> savvy::Result<savvy::Sexp> {
    let mut out = savvy::OwnedStringSexp::new(1)?;
    out.set_elt(0, "Rust backend available")?;
    Ok(out.into())
}
