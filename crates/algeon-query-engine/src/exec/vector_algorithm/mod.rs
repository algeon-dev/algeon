//! Vector-algorithm execution boundary.
//!
//! The feature-enabled path runs the vector algorithms (kNN, pairwise distance,
//! Top-K, K-means and PCA) through the runtime-bound safe cuVS crate. The disabled
//! implementation is intentionally GPU-free.

#[cfg(feature = "test-hooks")]
use std::sync::{Mutex, PoisonError};

#[cfg(feature = "cuvs")]
mod assembly;
#[cfg(not(feature = "cuvs"))]
mod disabled;
#[cfg(feature = "cuvs")]
mod enabled;
#[cfg(feature = "cuvs")]
mod resident_index;
#[cfg(feature = "cuvs")]
mod row_filter;

#[cfg(not(feature = "cuvs"))]
pub(in crate::exec) use disabled::vector_algorithm_execution_unavailable;
#[cfg(feature = "cuvs")]
pub(in crate::exec) use enabled::{execute_vector_algorithm, validate_vector_algorithm_execution};
#[cfg(all(feature = "cuvs", feature = "test-hooks"))]
pub use enabled::{set_vector_after_index_build_hook_for_tests, set_vector_pool_coverage_hook_for_tests};
#[cfg(not(feature = "cuvs"))]
use query_planning::error::{QueryError, QueryErrorCode};
#[cfg(feature = "cuvs")]
use query_planning::plan::VectorAlgorithm;
use query_planning::{
    backend::BackendCapabilities,
    error::Result,
    plan::{
        DenseVectorBinding, ResidentVectorIndexKey, SourceRowsetFingerprint, VectorAlgorithmParams,
        VectorIndexCacheBypass, VectorRelationBinding,
    },
};
use query_runtime::{
    metrics::VectorRowFilterCounts,
    runtime::{
        cache::resident_vector_index::{ResidentVectorIndexBuildClaim, ResidentVectorIndexLease},
        resident::GpuResultHandle,
    },
};

use crate::{
    exec::{ExecutionContext, cudf_query_error},
    rapids_backend::rapids_backend,
};

const SIZE_OPERATION: &str = "query_engine.vector_algorithm.dataset_size";

/// Counts the rows that the Boolean `column` of a row filter relation keeps.
#[cfg(feature = "cuvs")]
pub fn vector_row_filter_counts(
    context: &ExecutionContext,
    handle: &GpuResultHandle,
    column: &str,
) -> Result<VectorRowFilterCounts> {
    let relation = handle.read_on(context)?;
    row_filter::KeptRows::evaluate(context, relation.frame(), column).map(|kept_rows| kept_rows.counts())
}

/// Without the `cuvs` feature no search can take a row filter.
#[cfg(not(feature = "cuvs"))]
pub fn vector_row_filter_counts(
    _context: &ExecutionContext,
    _handle: &GpuResultHandle,
    _column: &str,
) -> Result<VectorRowFilterCounts> {
    Err(QueryError::new(
        QueryErrorCode::UnsupportedOperator,
        "query_engine.vector_algorithm.row_filter",
        "a vector search row filter requires the cuvs Cargo feature",
    )
    .with_fact("reason", "required_feature_disabled"))
}

/// Vector elements that one searched matrix can hold, which is the limit of one
/// cuDF column.
pub fn vector_shard_element_limit() -> u64 {
    #[cfg(feature = "test-hooks")]
    if let Some(limit) = *SHARD_ELEMENT_LIMIT.lock().unwrap_or_else(PoisonError::into_inner) {
        return limit;
    }
    rapids_backend().max_column_elements()
}

#[cfg(feature = "test-hooks")]
static SHARD_ELEMENT_LIMIT: Mutex<Option<u64>> = Mutex::new(None);

/// Lowers the element limit of a kNN dataset shard for the plans made from now
/// on, so that a small dataset is searched in several shards.
#[cfg(feature = "test-hooks")]
pub fn set_vector_shard_element_limit_for_tests(limit: Option<u64>) {
    *SHARD_ELEMENT_LIMIT.lock().unwrap_or_else(PoisonError::into_inner) = limit;
}

/// Rejects an index call with more lists than the dataset has rows. A single
/// search checks this itself; only the caller of a search in shards knows the
/// rows of all shards.
#[cfg(feature = "cuvs")]
pub fn validate_vector_index_lists(params: &VectorAlgorithmParams, dataset_rows: u64) -> Result<()> {
    let (algorithm, n_lists) = match params {
        VectorAlgorithmParams::IvfFlat(params) => (VectorAlgorithm::IvfFlat, params.n_lists),
        VectorAlgorithmParams::IvfPq(params) => (VectorAlgorithm::IvfPq, params.n_lists),
        _ => return Ok(()),
    };
    if dataset_rows == 0 {
        return Ok(());
    }
    enabled::require_lists_within_dataset(algorithm, usize::try_from(dataset_rows).unwrap_or(usize::MAX), Some(n_lists))
}

/// Without the `cuvs` feature no search runs.
#[cfg(not(feature = "cuvs"))]
pub fn validate_vector_index_lists(_params: &VectorAlgorithmParams, _dataset_rows: u64) -> Result<()> {
    Ok(())
}

/// Device bytes that `dataset_rows` vectors like those of `queries` take.
pub fn vector_dataset_bytes(
    context: &ExecutionContext,
    queries: &GpuResultHandle,
    queries_binding: &VectorRelationBinding,
    dataset_rows: u64,
) -> Result<u64> {
    let relation = queries.read_on(context)?;
    let frame = relation.frame();
    let columns = match &queries_binding.vector {
        DenseVectorBinding::VectorColumn(column) => std::slice::from_ref(column),
        DenseVectorBinding::Columns(columns) => columns.as_slice(),
    };
    let mut query_bytes = 0;
    for column in columns {
        query_bytes += frame
            .series(column)
            .and_then(|series| series.device_allocated_size_bytes())
            .map_err(|error| cudf_query_error(SIZE_OPERATION, "failed to measure the query vectors", error))?
            as u64;
    }
    Ok(query_bytes.div_ceil((frame.num_rows() as u64).max(1)).saturating_mul(dataset_rows))
}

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

/// What became of a claimed index that may be in the index directory.
pub enum StoredIndexLoad {
    /// The index was loaded and published.
    Loaded(ResidentVectorIndexLease),
    /// The directory has no usable index, so the caller builds one.
    Missing(ResidentVectorIndexBuildClaim),
    /// The cache cannot hold the stored index now.
    Bypass(VectorIndexCacheBypass),
}

/// Loads the claimed index of `build` from the index directory.
#[cfg(feature = "cuvs")]
pub fn load_resident_vector_index(
    context: &ExecutionContext,
    claim: ResidentVectorIndexBuildClaim,
    build: &VectorAlgorithmParams,
) -> Result<StoredIndexLoad> {
    resident_index::load_stored_index(context, claim, build)
}

/// Without the `cuvs` feature no index can be loaded.
#[cfg(not(feature = "cuvs"))]
pub fn load_resident_vector_index(
    _context: &ExecutionContext,
    claim: ResidentVectorIndexBuildClaim,
    _build: &VectorAlgorithmParams,
) -> Result<StoredIndexLoad> {
    Ok(StoredIndexLoad::Missing(claim))
}
