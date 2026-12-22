//! Vector-algorithm execution boundary.
//!
//! The feature-enabled path runs the vector algorithms (kNN, pairwise distance,
//! Top-K, K-means and PCA) through the runtime-bound safe cuVS crate. The disabled
//! implementation is intentionally GPU-free.

#[cfg(feature = "cuvs")]
mod assembly;
#[cfg(not(feature = "cuvs"))]
mod disabled;
#[cfg(feature = "cuvs")]
mod enabled;
#[cfg(feature = "cuvs")]
mod resident_index;

#[cfg(not(feature = "cuvs"))]
pub(in crate::exec) use disabled::vector_algorithm_execution_unavailable;
#[cfg(feature = "cuvs")]
pub(in crate::exec) use enabled::{execute_vector_algorithm, validate_vector_algorithm_execution};
#[cfg(all(feature = "cuvs", feature = "test-hooks"))]
pub use enabled::{set_vector_after_index_build_hook_for_tests, set_vector_pool_coverage_hook_for_tests};
use query_planning::{
    error::Result,
    plan::{ResidentVectorIndexKey, SourceRowsetFingerprint, VectorAlgorithmParams},
};

/// Key of the index that `params` builds over `source` with the linked cuVS.
///
/// Returns `None` when the call builds no index.
#[cfg(feature = "cuvs")]
pub fn resident_vector_index_key(
    source: SourceRowsetFingerprint,
    params: &VectorAlgorithmParams,
) -> Result<Option<ResidentVectorIndexKey>> {
    Ok(ResidentVectorIndexKey::new(source, params, enabled::native_cuvs_version()?))
}

/// Without the `cuvs` feature no call can build an index.
#[cfg(not(feature = "cuvs"))]
pub fn resident_vector_index_key(
    _source: SourceRowsetFingerprint,
    _params: &VectorAlgorithmParams,
) -> Result<Option<ResidentVectorIndexKey>> {
    Ok(None)
}
