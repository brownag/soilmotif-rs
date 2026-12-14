use std::fmt;

/// Error returned when validating `soilmotif.v1` metadata or reading/writing Zarr stores.
#[derive(Debug)]
pub enum ZarrError {
    /// Invalid or missing `soilmotif.v1` metadata.
    InvalidMetadata(String),
    /// Invalid fPCA basis table geometry or non-finite values.
    InvalidBasisTable(String),
    /// Error from `soilmotif-core`.
    Core(String),
    /// JSON serialization or deserialization failure.
    Json(serde_json::Error),
    /// I/O error.
    Io(std::io::Error),
    /// Underlying `zarrs` storage backend error.
    Storage(zarrs::storage::StorageError),
    /// Error opening or creating a Zarr group.
    GroupCreate(zarrs::group::GroupCreateError),
    /// Error opening or creating a Zarr array.
    ArrayCreate(zarrs::array::ArrayCreateError),
    /// Error reading from or writing to a Zarr array.
    Array(zarrs::array::ArrayError),
    /// Error creating a Zarr node.
    NodeCreate(zarrs::node::NodeCreateError),
}

impl fmt::Display for ZarrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMetadata(msg) => write!(f, "invalid soilmotif metadata: {msg}"),
            Self::InvalidBasisTable(msg) => write!(f, "invalid fPCA basis table: {msg}"),
            Self::Core(msg) => write!(f, "soilmotif-core error: {msg}"),
            Self::Json(err) => write!(f, "JSON error: {err}"),
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::Storage(err) => write!(f, "Zarr storage error: {err}"),
            Self::GroupCreate(err) => write!(f, "Zarr group creation error: {err}"),
            Self::ArrayCreate(err) => write!(f, "Zarr array creation error: {err}"),
            Self::Array(err) => write!(f, "Zarr array error: {err}"),
            Self::NodeCreate(err) => write!(f, "Zarr node error: {err}"),
        }
    }
}

impl std::error::Error for ZarrError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidMetadata(_) | Self::InvalidBasisTable(_) | Self::Core(_) => None,
            Self::Json(err) => Some(err),
            Self::Io(err) => Some(err),
            Self::Storage(err) => Some(err),
            Self::GroupCreate(err) => Some(err),
            Self::ArrayCreate(err) => Some(err),
            Self::Array(err) => Some(err),
            Self::NodeCreate(err) => Some(err),
        }
    }
}

impl From<serde_json::Error> for ZarrError {
    fn from(err: serde_json::Error) -> Self {
        Self::Json(err)
    }
}

impl From<std::io::Error> for ZarrError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<zarrs::storage::StorageError> for ZarrError {
    fn from(err: zarrs::storage::StorageError) -> Self {
        Self::Storage(err)
    }
}

impl From<zarrs::group::GroupCreateError> for ZarrError {
    fn from(err: zarrs::group::GroupCreateError) -> Self {
        Self::GroupCreate(err)
    }
}

impl From<zarrs::array::ArrayCreateError> for ZarrError {
    fn from(err: zarrs::array::ArrayCreateError) -> Self {
        Self::ArrayCreate(err)
    }
}

impl From<zarrs::array::ArrayError> for ZarrError {
    fn from(err: zarrs::array::ArrayError) -> Self {
        Self::Array(err)
    }
}

impl From<zarrs::node::NodeCreateError> for ZarrError {
    fn from(err: zarrs::node::NodeCreateError) -> Self {
        Self::NodeCreate(err)
    }
}
