use std::path::PathBuf;

/// Session configuration for cuML SQL.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CumlSqlConfig {
    /// Directory `cuml_forest_predict` resolves its `model` argument under.
    /// Without it, `cuml_forest_predict` reports `model_root_unconfigured`.
    pub model_store: Option<CumlModelStoreConfig>,
}

/// Models root, file-size limit, and parsed-model cache of `cuml_forest_predict`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CumlModelStoreConfig {
    /// Existing directory. A `model` argument must resolve to a regular file
    /// beneath it; symlinks are followed only when they are relative and stay
    /// beneath it. The directory must not be writable by untrusted users.
    pub root: PathBuf,
    /// Model files larger than this are rejected with `model_too_large`
    /// before parsing.
    pub max_model_bytes: u64,
    /// Host memory for parsed models, shared by every query of the session
    /// state that installs this store. The least recently used models leave
    /// first. A model larger than the limit is parsed for every query that
    /// names it, so zero turns the cache off.
    pub cache_limit_bytes: u64,
}

impl CumlModelStoreConfig {
    /// Default maximum model-file size in bytes (256 MiB).
    pub const DEFAULT_MAX_MODEL_BYTES: u64 = 256 * 1024 * 1024;

    /// Default host-memory limit of the parsed-model cache in bytes (1 GiB).
    pub const DEFAULT_CACHE_LIMIT_BYTES: u64 = 1024 * 1024 * 1024;

    /// Declares a model directory with [`Self::DEFAULT_MAX_MODEL_BYTES`] as
    /// its file-size limit and [`Self::DEFAULT_CACHE_LIMIT_BYTES`] as its
    /// cache limit.
    ///
    /// Session installation validates the directory. Planning a model-backed
    /// call validates the requested file.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            root: root.into(),
            max_model_bytes: Self::DEFAULT_MAX_MODEL_BYTES,
            cache_limit_bytes: Self::DEFAULT_CACHE_LIMIT_BYTES,
        }
    }
}
