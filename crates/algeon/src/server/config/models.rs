use super::{ConfigSources, CumlModelStoreConfig, Result, file::ServerModelsFileConfig};

/// Validates the `[models]` table. The root must exist and be a directory at
/// startup, so a misconfigured root fails the server before it accepts
/// connections.
pub(super) fn models_config(
    file: &ServerModelsFileConfig,
    sources: &ConfigSources,
) -> Result<Option<CumlModelStoreConfig>> {
    let Some(root) = &file.root else {
        for (field, value) in
            [("models.max_model_bytes", file.max_model_bytes), ("models.cache_limit_bytes", file.cache_limit_bytes)]
        {
            if value.is_some() {
                return Err(sources.invalid(field, "requires models.root"));
            }
        }
        return Ok(None);
    };
    let max_model_bytes = file.max_model_bytes.unwrap_or(CumlModelStoreConfig::DEFAULT_MAX_MODEL_BYTES);
    if max_model_bytes == 0 {
        return Err(sources.invalid("models.max_model_bytes", "must be greater than zero"));
    }
    let root = root.canonicalize().map_err(|error| {
        sources.invalid_with_source("models.root", format!("`{}` cannot be resolved", root.display()), error)
    })?;
    if !root.is_dir() {
        return Err(sources.invalid("models.root", format!("`{}` is not a directory", root.display())));
    }
    let cache_limit_bytes = file.cache_limit_bytes.unwrap_or(CumlModelStoreConfig::DEFAULT_CACHE_LIMIT_BYTES);
    Ok(Some(CumlModelStoreConfig { root, max_model_bytes, cache_limit_bytes }))
}
