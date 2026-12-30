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
mod params;
#[cfg(feature = "cuvs")]
mod resident_index;
#[cfg(feature = "cuvs")]
mod row_filter;
mod short_queries;
#[cfg(feature = "cuvs")]
mod tensor;

use arrow::datatypes::DataType;
use cudf::{TypeId, ops::col};
#[cfg(feature = "cuvs")]
use cuvs::CuvsResources;
#[cfg(not(feature = "cuvs"))]
pub(in crate::exec) use disabled::vector_algorithm_execution_unavailable;
#[cfg(feature = "cuvs")]
pub(in crate::exec) use enabled::{execute_vector_algorithm, validate_vector_algorithm_execution};
#[cfg(all(feature = "cuvs", feature = "test-hooks"))]
pub use enabled::{set_vector_after_index_build_hook_for_tests, set_vector_pool_coverage_hook_for_tests};
#[cfg(feature = "cuvs")]
use query_planning::plan::VectorAlgorithm;
use query_planning::{
    backend::BackendCapabilities,
    error::{QueryError, QueryErrorCode, Result},
    plan::{
        DenseVectorBinding, ResidentVectorIndexKey, SourceRowsetFingerprint, VectorAlgorithmParams,
        VectorRelationBinding,
    },
};
#[cfg(feature = "cuvs")]
use query_runtime::observability::RuntimeOperatorStageIdentity;
use query_runtime::{
    metrics::VectorRowFilterCounts,
    runtime::{
        cache::resident_vector_index::{ResidentVectorIndexBuildClaim, ResidentVectorIndexLease},
        resident::GpuResultHandle,
    },
};
pub use short_queries::ShortVectorQueries;

#[cfg(feature = "cuvs")]
use crate::exec::NodeId;
use crate::{
    exec::{ExecutionContext, cudf_query_error},
    rapids_backend::rapids_backend,
};

#[cfg(feature = "cuvs")]
const EXECUTE_OPERATION: &str = "query_engine.vector_algorithm.execute";
#[cfg(feature = "cuvs")]
const NATIVE_OPERATION: &str = "query_engine.vector_algorithm.native";
const SIZE_OPERATION: &str = "query_engine.vector_algorithm.dataset_size";

#[cfg(feature = "cuvs")]
fn vector_identity(
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
) -> RuntimeOperatorStageIdentity {
    RuntimeOperatorStageIdentity::new()
        .with_node_id(node_id.to_string())
        .with_vector_algorithm(algorithm.as_str())
        .with_execution_binding_id(resources.binding_id().get())
        .with_device_ordinal(resources.device().ordinal())
        .with_native_version(native_version.0, native_version.1, native_version.2)
}

/// Counts the rows that the Boolean `column` of a row filter relation keeps.
#[cfg(feature = "cuvs")]
pub fn vector_row_filter_counts(
    context: &ExecutionContext,
    handle: &GpuResultHandle,
    column: &str,
) -> Result<VectorRowFilterCounts> {
    let relation = handle.read_on(context)?;
    let counts = row_filter::KeptRows::evaluate(context, relation.frame(), column)?.counts();
    #[cfg(feature = "test-hooks")]
    if let Some(hook) = AFTER_ROW_FILTER_HOOK.lock().unwrap_or_else(PoisonError::into_inner).take() {
        hook();
    }
    Ok(counts)
}

#[cfg(all(feature = "cuvs", feature = "test-hooks"))]
type AfterRowFilterHook = Box<dyn FnOnce() + Send>;

#[cfg(all(feature = "cuvs", feature = "test-hooks"))]
static AFTER_ROW_FILTER_HOOK: Mutex<Option<AfterRowFilterHook>> = Mutex::new(None);

/// Runs `hook` once, after the next search has read its row filter relation
/// and before it reads its dataset.
#[cfg(all(feature = "cuvs", feature = "test-hooks"))]
pub fn set_vector_after_row_filter_hook_for_tests(hook: impl FnOnce() + Send + 'static) {
    *AFTER_ROW_FILTER_HOOK.lock().unwrap_or_else(PoisonError::into_inner) = Some(Box::new(hook));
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

/// Device memory that some rows of a kNN dataset take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorRowsMemory {
    /// The columns of the rows. Identifiers without a fixed width do not count.
    pub row_bytes: u64,
    /// The Float32 matrix of the vectors that an exact search compares.
    pub matrix_bytes: u64,
}

fn fixed_width(data_type: &DataType) -> u64 {
    data_type.primitive_width().unwrap_or(0) as u64
}

impl VectorRowsMemory {
    /// Memory of rows whose columns take `row_bytes` and hold no vector.
    pub const fn without_vectors(row_bytes: u64) -> Self {
        Self { row_bytes, matrix_bytes: 0 }
    }

    /// This memory with other columns of the same rows, which take `bytes`.
    pub const fn with_column_bytes(self, bytes: u64) -> Self {
        Self { row_bytes: self.row_bytes.saturating_add(bytes), ..self }
    }

    /// Memory that a read of the rows takes. The scan concatenates its chunks,
    /// so it holds the rows twice at the end.
    pub const fn read_bytes(self) -> u64 {
        self.row_bytes.saturating_mul(2)
    }

    /// Memory that an exact search over the rows takes. It converts integer
    /// vectors to Float32 after the read.
    pub const fn exact_search_bytes(self) -> u64 {
        let converted = self.row_bytes.saturating_add(self.matrix_bytes);
        if converted > self.read_bytes() { converted } else { self.read_bytes() }
    }
}

/// Measures `rows` dataset rows whose vectors have the dimension and element
/// type of `queries` and whose identifiers have the type `row_id`.
pub fn vector_rows_memory(
    context: &ExecutionContext,
    queries: &GpuResultHandle,
    queries_binding: &VectorRelationBinding,
    row_id: &DataType,
    rows: u64,
) -> Result<VectorRowsMemory> {
    let width = fixed_width;
    let column_type = |column: &str| {
        queries.schema().field_with_name(column).map(|field| field.data_type().clone()).map_err(|error| {
            QueryError::new(QueryErrorCode::InvalidPlan, SIZE_OPERATION, "a query vector column is missing")
                .with_source(error)
        })
    };
    let (dimension, vector_bytes) = match &queries_binding.vector {
        DenseVectorBinding::Columns(columns) => {
            let bytes = columns.iter().map(|column| Ok(width(&column_type(column)?))).sum::<Result<u64>>()?;
            (columns.len() as u64, bytes)
        },
        DenseVectorBinding::VectorColumn(column) => match column_type(column)? {
            DataType::FixedSizeList(element, dimension) => {
                let dimension = dimension.max(0) as u64;
                (dimension, width(element.data_type()) * dimension)
            },
            DataType::List(element) | DataType::LargeList(element) => {
                let dimension = longest_list(context, queries, column)?;
                (dimension, width(element.data_type()) * dimension)
            },
            _ => (0, 0),
        },
    };
    Ok(VectorRowsMemory {
        row_bytes: rows.saturating_mul(vector_bytes + width(row_id)),
        matrix_bytes: rows.saturating_mul(dimension * size_of::<f32>() as u64),
    })
}

fn longest_list(context: &ExecutionContext, queries: &GpuResultHandle, column: &str) -> Result<u64> {
    let relation = queries.read_on(context)?;
    if relation.num_rows() == 0 {
        return Ok(0);
    }
    let runtime = context.runtime()?;
    col(column)
        .list()
        .len()
        .eval_in(relation.frame(), runtime.exec())
        .and_then(|lengths| lengths.on(runtime.exec()).astype(TypeId::Int64))
        .and_then(|lengths| lengths.on(runtime.exec()).max_value::<i64>())
        .map(|length| length.unwrap_or(0).max(0) as u64)
        .map_err(|error| cudf_query_error(SIZE_OPERATION, "failed to measure the query vectors", error))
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
    /// The directory has no index that can be loaded now, so the caller builds
    /// one.
    Missing(ResidentVectorIndexBuildClaim),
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
