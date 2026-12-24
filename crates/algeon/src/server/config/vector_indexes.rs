use super::{ConfigSources, GpuDeviceProfile, Result, VectorIndexStoreConfig, file::ServerVectorIndexesFileConfig};

/// Validates the `[vector_indexes]` table. The backend creates the directory
/// and rejects it at startup when it cannot write there. An index is loaded
/// into the cache share of a GPU, so one profile must have such a share.
pub(super) fn vector_indexes_config(
    file: &ServerVectorIndexesFileConfig,
    profiles: &[GpuDeviceProfile],
    sources: &ConfigSources,
) -> Result<Option<VectorIndexStoreConfig>> {
    let Some(directory) = &file.directory else {
        if file.limit_bytes.is_some() {
            return Err(sources.invalid("vector_indexes.limit_bytes", "requires vector_indexes.directory"));
        }
        return Ok(None);
    };
    if directory.as_os_str().is_empty() {
        return Err(sources.invalid("vector_indexes.directory", "must not be empty"));
    }
    let mut config = VectorIndexStoreConfig::new(directory);
    match file.limit_bytes {
        Some(0) => return Err(sources.invalid("vector_indexes.limit_bytes", "must be greater than zero")),
        Some(limit_bytes) => config = config.with_limit_bytes(limit_bytes),
        None => {},
    }
    if profiles.iter().all(|profile| profile.cache_cap_bytes() == 0) {
        return Err(sources
            .invalid("vector_indexes.directory", "requires a device profile with cache_cap_bytes greater than zero"));
    }
    Ok(Some(config))
}
