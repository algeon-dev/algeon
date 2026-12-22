//! cuVS indexes that outlive the query that builds them.
//!
//! The build packs the dataset into the cache scope and trains the index
//! there, so the entry owns every buffer it needs. A search reads the entry
//! through the attempt's own cuVS resources, which charges its temporaries to
//! the query.

use std::sync::Arc;

use cudf::Series;
use cuvs::{
    CagraElement, CagraIndex, CagraSearchParams, CuvsResources, DeviceBuffer, IvfElement, IvfFlatIndex,
    IvfFlatSearchParams, IvfPqIndex, IvfPqSearchParams, MatrixLayout, OwnedMatrix, ValidatedDeviceTensor,
};
use query_planning::{
    error::QueryErrorKind,
    plan::{
        QueryPlan, VectorAlgorithm, VectorAlgorithmParams, VectorCagraBuildAlgo, VectorIndexCacheBypass,
        VectorIndexSearch, VectorIvfFlatParams, VectorIvfPqParams, VectorRelationBinding,
    },
};
use query_runtime::runtime::cache::resident_vector_index::{
    ResidentVectorIndexBuildClaim, ResidentVectorIndexInsertTransaction, ResidentVectorIndexLease,
    ResidentVectorIndexReservation,
};

use super::enabled::{
    EXECUTE_OPERATION, NATIVE_OPERATION, after_index_build, cagra_index_params, cagra_search_algo,
    ivf_flat_index_params, ivf_pq_index_params, observe_native, with_owned_relation_matrix,
};
use crate::exec::{
    ExecutionContext, NodeId, QueryError, QueryErrorCode, Result, cudf_query_error, cuvs_query_error,
    dense_relation::{
        DenseRelationInputs, VECTOR_OPERATIONS, matrix_bytes_for, relation_id_series_for, relation_input_for,
    },
};

/// Upper estimate of the vectors, lists and row ids that a build holds at
/// once, per dataset byte. cuVS additionally trains on a Float32 copy.
///
/// The estimates of this file cover the scope peaks measured with cuVS 26.12
/// for 2,048 to 1,000,000 Float32 rows of 8 to 768 dimensions, and for 16 to
/// 20,000 rows of 2 to 128 dimensions in 1 to 1,024 lists. For NN-descent they
/// cover 40 to 1,000,000 Float32 and Int8 rows of 2 to 128 dimensions with
/// graph degrees of 8 to 64.
const BUILD_BYTES_PER_DATASET_BYTE: u64 = 3;
const CAGRA_BUILD_BYTES_PER_DATASET_BYTE: u64 = 2;
/// cuVS stores an inverted list in blocks of this many rows, so many short
/// lists take more memory than the vectors in them.
const IVF_LIST_BLOCK_ROWS: u64 = 32;
/// Buffers of an IVF build that do not follow the dataset size.
const IVF_BUILD_BASE_BYTES: u64 = 1 << 20;
/// Workspace of the IVF-PQ search that finds the neighbors of a CAGRA graph.
/// cuVS sizes it for a fixed query batch, so it does not follow the row count.
const CAGRA_IVF_PQ_WORKSPACE_BYTES: u64 = 384 << 20;
const CAGRA_IVF_PQ_WORKSPACE_BYTES_PER_DEGREE: u64 = 4 << 20;
/// NN-descent keeps 32 neighbors with their distances, a lock, two list sizes
/// and a norm per dataset row on the device, whatever the graph degree is.
/// cuVS frees them before it stores the graph.
const CAGRA_NN_DESCENT_BYTES_PER_ROW: u64 = 280;

/// One cached index with the row identifiers its neighbor ordinals select.
pub(super) struct ResidentIndex<T: CagraElement + IvfElement> {
    index: AnnIndex<T>,
    pub(super) row_ids: Series,
    pub(super) rows: usize,
    pub(super) dimension: usize,
}

enum AnnIndex<T: CagraElement + IvfElement> {
    IvfFlat(IvfFlatIndex<T>),
    IvfPq(IvfPqIndex<T>),
    Cagra(CagraIndex<'static, T>),
}

impl<T: CagraElement + IvfElement> ResidentIndex<T> {
    pub(super) fn search_into(
        &self,
        resources: &CuvsResources,
        queries: &ValidatedDeviceTensor<'_, T>,
        k: usize,
        search: VectorIndexSearch,
        neighbors: &mut DeviceBuffer<i64>,
        distances: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        match (&self.index, search) {
            (AnnIndex::IvfFlat(index), VectorIndexSearch::IvfFlat { n_probes }) => index
                .search_into(resources, queries, k, IvfFlatSearchParams { n_probes }, neighbors, distances)
                .map(|_| ()),
            (AnnIndex::IvfPq(index), VectorIndexSearch::IvfPq { n_probes }) => index
                .search_into(resources, queries, k, IvfPqSearchParams { n_probes }, neighbors, distances)
                .map(|_| ()),
            (
                AnnIndex::Cagra(index),
                VectorIndexSearch::Cagra { itopk_size, search_width, max_iterations, search_algo },
            ) => {
                let params = CagraSearchParams {
                    itopk_size: itopk_size as usize,
                    search_width: search_width as usize,
                    max_iterations: max_iterations as usize,
                    search_algo: cagra_search_algo(search_algo),
                };
                index.search_into(resources, queries, k, params, neighbors, distances).map(|_| ())
            },
            _ => return Err(mismatched_index()),
        }
        .map_err(|error| cuvs_query_error(NATIVE_OPERATION, "failed to search the resident kNN index", error))
    }
}

/// Reads the index of `lease` for searches on the attempt runtime.
pub(super) fn resident_index<'a, T: CagraElement + IvfElement>(
    context: &ExecutionContext,
    lease: &'a ResidentVectorIndexLease,
) -> Result<&'a ResidentIndex<T>> {
    lease.read(&context.shared_runtime()?)?.downcast_ref::<ResidentIndex<T>>().ok_or_else(mismatched_index)
}

fn mismatched_index() -> QueryError {
    QueryError::new(
        QueryErrorCode::InternalInvariantViolation,
        EXECUTE_OPERATION,
        "the resident vector index does not match the search that selected it",
    )
    .with_fact("reason", "resident_vector_index_mismatch")
}

pub(super) struct ResidentIndexBuild<'a> {
    pub(super) context: &'a ExecutionContext,
    pub(super) plan: &'a QueryPlan,
    pub(super) node_id: NodeId,
    pub(super) algorithm: VectorAlgorithm,
    pub(super) params: &'a VectorAlgorithmParams,
    pub(super) dataset: &'a VectorRelationBinding,
    pub(super) inputs: DenseRelationInputs<'a>,
    pub(super) native_version: (u16, u16, u16),
}

impl ResidentIndexBuild<'_> {
    /// Builds and publishes the claimed index, or reports why the cache cannot
    /// hold it. On any error the claim is abandoned.
    pub(super) fn run<T: CagraElement + IvfElement>(
        &self,
        claim: ResidentVectorIndexBuildClaim,
    ) -> Result<std::result::Result<ResidentVectorIndexLease, VectorIndexCacheBypass>> {
        let dataset = relation_input_for(&VECTOR_OPERATIONS, self.inputs, self.dataset.input, self.node_id, "dataset")?;
        let dataset_bytes = dataset.device_allocated_size_bytes()?;
        let transaction =
            match claim.reserve(dataset_bytes, self.build_bytes::<T>(dataset_bytes, dataset.num_rows()))? {
                ResidentVectorIndexReservation::Reserved(transaction) => transaction,
                ResidentVectorIndexReservation::Bypass(reason) => return Ok(Err(reason)),
            };
        match self.build_in_scope::<T>(&transaction) {
            Ok(index) => transaction.commit(Arc::new(index)).map(Ok),
            Err(error) if error.kind() == QueryErrorKind::ResourceExhausted => transaction.abort_exhausted().map(Err),
            Err(error) => {
                transaction.abort()?;
                Err(error)
            },
        }
    }

    fn build_bytes<T>(&self, dataset_bytes: u64, rows: usize) -> u64 {
        let training_bytes = dataset_bytes.saturating_mul((size_of::<f32>() / size_of::<T>()) as u64);
        match self.params {
            VectorAlgorithmParams::Cagra(params) => {
                let graph_bytes = (rows as u64)
                    .saturating_mul(u64::from(params.graph_degree) + u64::from(params.intermediate_graph_degree))
                    .saturating_mul(size_of::<u32>() as u64);
                let graph_build_bytes = match params.build_algo {
                    VectorCagraBuildAlgo::IvfPq => graph_bytes.saturating_add(
                        CAGRA_IVF_PQ_WORKSPACE_BYTES
                            + u64::from(params.intermediate_graph_degree) * CAGRA_IVF_PQ_WORKSPACE_BYTES_PER_DEGREE,
                    ),
                    VectorCagraBuildAlgo::NnDescent => {
                        graph_bytes.max((rows as u64).saturating_mul(CAGRA_NN_DESCENT_BYTES_PER_ROW))
                    },
                };
                dataset_bytes
                    .saturating_mul(CAGRA_BUILD_BYTES_PER_DATASET_BYTE)
                    .saturating_add(training_bytes)
                    .saturating_add(graph_build_bytes)
            },
            VectorAlgorithmParams::IvfFlat(VectorIvfFlatParams { n_lists, .. })
            | VectorAlgorithmParams::IvfPq(VectorIvfPqParams { n_lists, .. }) => {
                let list_block_bytes = dataset_bytes.div_ceil((rows as u64).max(1)).saturating_mul(IVF_LIST_BLOCK_ROWS);
                dataset_bytes
                    .saturating_mul(BUILD_BYTES_PER_DATASET_BYTE)
                    .saturating_add(training_bytes)
                    .saturating_add(list_block_bytes.saturating_mul(u64::from(*n_lists)))
                    .saturating_add(IVF_BUILD_BASE_BYTES)
            },
            _ => dataset_bytes,
        }
    }

    fn build_in_scope<T: CagraElement + IvfElement>(
        &self,
        transaction: &ResidentVectorIndexInsertTransaction,
    ) -> Result<ResidentIndex<T>> {
        let runtime = transaction.runtime()?;
        let resources = CuvsResources::for_runtime(Arc::clone(&runtime)).map_err(|error| {
            cuvs_query_error(EXECUTE_OPERATION, "failed to create cuVS resources in the index-cache scope", error)
        })?;
        let _pool_coverage = resources.stream_pool_coverage(None).map_err(|error| {
            cuvs_query_error(EXECUTE_OPERATION, "failed to cover cuVS stream pool allocations", error)
        })?;
        let dataset = relation_input_for(&VECTOR_OPERATIONS, self.inputs, self.dataset.input, self.node_id, "dataset")?;
        let row_ids = relation_id_series_for(&VECTOR_OPERATIONS, &self.dataset.row_id, dataset, "dataset")?
            .copy_into_runtime(&runtime)
            .map_err(|error| {
                cudf_query_error(EXECUTE_OPERATION, "failed to copy dataset row ids into the index-cache scope", error)
            })?;
        with_owned_relation_matrix::<T, _>(
            self.context,
            self.plan,
            self.node_id,
            self.algorithm,
            "dataset",
            self.dataset,
            self.inputs,
            &resources,
            self.native_version,
            MatrixLayout::RowMajor,
            |vectors, dimension| {
                let rows = vectors.rows();
                let bytes = matrix_bytes_for::<T>(&VECTOR_OPERATIONS, rows, dimension, self.node_id, "dataset")?;
                let index = observe_native(
                    self.context,
                    self.node_id,
                    self.algorithm,
                    &resources,
                    self.native_version,
                    "build_index",
                    rows,
                    bytes,
                    None,
                    None,
                    || {
                        self.context.check_cancellation("query_engine.vector_algorithm.before_index_build")?;
                        let index = self.build_index(&resources, vectors)?;
                        after_index_build(self.context)?;
                        Ok(index)
                    },
                )?;
                Ok(ResidentIndex { index, row_ids, rows, dimension })
            },
        )
    }

    fn build_index<T: CagraElement + IvfElement>(
        &self,
        resources: &CuvsResources,
        vectors: OwnedMatrix<T>,
    ) -> Result<AnnIndex<T>> {
        match self.params {
            VectorAlgorithmParams::IvfFlat(params) => vectors
                .as_validated_tensor(resources)
                .and_then(|vectors| IvfFlatIndex::build(resources, &vectors, ivf_flat_index_params(params)))
                .map(AnnIndex::IvfFlat),
            VectorAlgorithmParams::IvfPq(params) => vectors
                .as_validated_tensor(resources)
                .and_then(|vectors| IvfPqIndex::build(resources, &vectors, ivf_pq_index_params(params)))
                .map(AnnIndex::IvfPq),
            VectorAlgorithmParams::Cagra(params) => {
                CagraIndex::build_owned(resources, vectors, cagra_index_params(params)).map(AnnIndex::Cagra)
            },
            _ => return Err(mismatched_index()),
        }
        .map_err(|error| cuvs_query_error(NATIVE_OPERATION, "failed to build the resident kNN index", error))
    }
}
