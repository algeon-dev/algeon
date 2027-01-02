//! cuVS indexes that outlive the query that builds them.
//!
//! The build packs the dataset into the cache scope and trains the index
//! there, so the entry owns every buffer it needs. A search reads the entry
//! through the attempt's own cuVS resources, which charges its temporaries to
//! the query.

use std::{fs::File, path::Path, sync::Arc};

use arrow::{
    error::ArrowError,
    ipc::{reader::FileReader, writer::FileWriter},
};
use cudf::{DataFrame, ReadGrant, ReadPublication, Runtime, Series, TypeId};
use cuvs::{
    CagraElement, CagraIndex, CuvsResources, DeviceBuffer, IndexShape, IvfElement, IvfFlatIndex, IvfPqIndex,
    MatrixLayout, OwnedMatrix, RowFilter, StreamPoolCoverage, ValidatedDeviceTensor,
};
use query_planning::{
    error::QueryErrorKind,
    plan::{
        QueryPlan, VectorAlgorithm, VectorAlgorithmParams, VectorCagraBuildAlgo, VectorIndexCacheBypass,
        VectorIndexSearch, VectorIvfFlatParams, VectorIvfPqParams, VectorRelationBinding,
    },
};
use query_runtime::runtime::{
    cache::resident_vector_index::{
        IndexFiles, ResidentVectorIndexBuildClaim, ResidentVectorIndexInsertTransaction, ResidentVectorIndexLease,
        ResidentVectorIndexReservation, RetainedVectorIndex, StoredIndexContents, StoredVectorIndex,
    },
    resident::ResidentReads,
};

use super::{
    EXECUTE_OPERATION, NATIVE_OPERATION, StoredIndexLoad,
    enabled::{after_index_build, observe_native},
    params::{
        cagra_index_params, cagra_search_params, ivf_flat_index_params, ivf_flat_search_params, ivf_pq_index_params,
        ivf_pq_search_params,
    },
    tensor::with_owned_relation_matrix,
};
use crate::exec::{
    ExecutionContext, NodeId, QueryError, QueryErrorCode, Result, cudf_query_error, cuvs_query_error,
    dense_relation::{
        DenseRelationInputs, VECTOR_OPERATIONS, matrix_bytes_for, rejects_relation_rows, relation_id_series_for,
        relation_input_for,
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

const STORE_OPERATION: &str = "query_engine.vector_algorithm.index_store";
const ROW_ID_COLUMN: &str = "row_id";
/// Memory above the size of the stored index that loading it may take. For one
/// million 128-dimensional vectors, a load held at most 4 KiB more than the
/// index, in proportion to the number of lists.
const LOAD_EXTRA_BYTES: u64 = 1 << 20;

/// One cached index with the row identifiers its neighbor ordinals select.
pub(super) struct ResidentIndex<T: CagraElement + IvfElement> {
    index: AnnIndex<T>,
    pub(super) row_ids: Series,
    /// Lets the searches, which run on other streams, read `row_ids`.
    reads: ReadPublication,
    pub(super) rows: usize,
    pub(super) dimension: usize,
}

enum AnnIndex<T: CagraElement + IvfElement> {
    IvfFlat(IvfFlatIndex<T>),
    IvfPq(IvfPqIndex<T>),
    Cagra(CagraIndex<'static, T>),
}

impl<T: CagraElement + IvfElement> ResidentIndex<T> {
    /// Publishes `row_ids`, a column of the cache scope `runtime`, once the
    /// scope's stream has finished it.
    fn publish(runtime: &Runtime, index: AnnIndex<T>, row_ids: Series, rows: usize, dimension: usize) -> Result<Self> {
        runtime.synchronize().map_err(|error| {
            cudf_query_error(EXECUTE_OPERATION, "failed to complete a kNN index in the index-cache scope", error)
        })?;
        let reads = ReadPublication::builder(runtime).series(&row_ids).publish_synchronized();
        Ok(Self { index, row_ids, reads, rows, dimension })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "native cuVS call parameters are fixed by the FFI signature and stay explicit"
    )]
    pub(super) fn search_into(
        &self,
        resources: &CuvsResources,
        queries: &ValidatedDeviceTensor<'_, T>,
        k: usize,
        search: VectorIndexSearch,
        filter: Option<&RowFilter<'_>>,
        neighbors: &mut DeviceBuffer<i64>,
        distances: &mut DeviceBuffer<f32>,
    ) -> Result<()> {
        match (&self.index, search) {
            (AnnIndex::IvfFlat(index), VectorIndexSearch::IvfFlat { n_probes }) => {
                let params = ivf_flat_search_params(n_probes, self.rows);
                index.search_into(resources, queries, k, params, filter, neighbors, distances).map(|_| ())
            },
            (AnnIndex::IvfPq(index), VectorIndexSearch::IvfPq { n_probes }) => {
                let params = ivf_pq_search_params(n_probes, self.rows);
                index.search_into(resources, queries, k, params, filter, neighbors, distances).map(|_| ())
            },
            (
                AnnIndex::Cagra(index),
                VectorIndexSearch::Cagra { itopk_size, search_width, max_iterations, search_algo },
            ) => {
                let params = cagra_search_params(itopk_size, search_width, max_iterations, search_algo);
                index.search_into(resources, queries, k, params, filter, neighbors, distances).map(|_| ())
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

impl<T: CagraElement + IvfElement> RetainedVectorIndex for ResidentIndex<T> {
    fn read_grant(&self, reader: &Runtime) -> Result<Option<ReadGrant>> {
        self.reads.grant(reader).map(Some).map_err(|error| {
            cudf_query_error(EXECUTE_OPERATION, "failed to let a search read the row ids of a kNN index", error)
        })
    }

    fn write(&self, reader: &Arc<Runtime>, files: &IndexFiles<'_>) -> Result<StoredIndexContents> {
        let resources = cache_resources(reader)?;
        let _pool_coverage = cache_pool_coverage(&resources)?;
        write_row_ids(&self.row_ids, &files.row_ids_path())?;
        let path = files.index_path();
        match &self.index {
            AnnIndex::IvfFlat(index) => index.serialize(&resources, &path),
            AnnIndex::IvfPq(index) => index.serialize(&resources, &path),
            AnnIndex::Cagra(index) => index.serialize(&resources, &path),
        }
        .map_err(|error| cuvs_query_error(STORE_OPERATION, "failed to write the resident kNN index", error))?;
        Ok(StoredIndexContents { element: T::TYPE_ID.name().to_string(), rows: self.rows, columns: self.dimension })
    }
}

fn cache_resources(runtime: &Arc<Runtime>) -> Result<CuvsResources> {
    CuvsResources::for_runtime(Arc::clone(runtime)).map_err(|error| {
        cuvs_query_error(EXECUTE_OPERATION, "failed to create cuVS resources in the index-cache scope", error)
    })
}

fn cache_pool_coverage(resources: &CuvsResources) -> Result<StreamPoolCoverage> {
    resources
        .stream_pool_coverage(None)
        .map_err(|error| cuvs_query_error(EXECUTE_OPERATION, "failed to cover cuVS stream pool allocations", error))
}

fn write_row_ids(row_ids: &Series, path: &Path) -> Result<()> {
    let batch = DataFrame::from_series([(ROW_ID_COLUMN, row_ids.clone())])
        .and_then(|frame| frame.to_record_batch())
        .map_err(|error| cudf_query_error(STORE_OPERATION, "failed to read the row ids of a kNN index", error))?;
    File::create_new(path)
        .map_err(ArrowError::from)
        .and_then(|file| {
            let mut writer = FileWriter::try_new_buffered(file, batch.schema_ref())?;
            writer.write(&batch)?;
            writer.finish()
        })
        .map_err(|error| row_id_file_error("failed to write the row ids of a kNN index", error))
}

fn read_row_ids(runtime: &Runtime, path: &Path) -> Result<Series> {
    let batches = File::open(path)
        .map_err(ArrowError::from)
        .and_then(|file| FileReader::try_new_buffered(file, None)?.collect::<std::result::Result<Vec<_>, _>>())
        .map_err(|error| row_id_file_error("failed to read the row ids of a stored kNN index", error))?;
    DataFrame::from_record_batches(runtime, &batches)
        .and_then(|frame| frame.series(ROW_ID_COLUMN))
        .map_err(|error| cudf_query_error(STORE_OPERATION, "failed to load the row ids of a kNN index", error))
}

fn row_id_file_error(message: &'static str, error: ArrowError) -> QueryError {
    QueryError::new(QueryErrorCode::Internal, STORE_OPERATION, message).with_source(error)
}

/// Loads the claimed index from the index directory. A stored index that does
/// not load is removed, and the caller builds it as if it were missing.
pub(super) fn load_stored_index(
    context: &ExecutionContext,
    claim: ResidentVectorIndexBuildClaim,
    build: &VectorAlgorithmParams,
) -> Result<StoredIndexLoad> {
    let Some(stored) = claim.stored_index(context.cancellation())? else {
        return Ok(StoredIndexLoad::Missing(claim));
    };
    let bytes = stored.resident_bytes();
    let transaction = match claim.reserve_load(bytes, bytes.saturating_add(LOAD_EXTRA_BYTES))? {
        Ok(transaction) => transaction,
        Err(claim) => return Ok(StoredIndexLoad::Missing(claim)),
    };
    let element = stored.contents().element.as_str();
    let loaded = if element == TypeId::Float32.name() {
        load_in_scope::<f32>(&transaction, &stored, build)
    } else if element == TypeId::Int8.name() {
        load_in_scope::<i8>(&transaction, &stored, build)
    } else if element == TypeId::UInt8.name() {
        load_in_scope::<u8>(&transaction, &stored, build)
    } else {
        Err(mismatched_index())
    };
    match loaded {
        Ok(index) => {
            let lease = transaction.commit_loaded(index)?;
            context.check_cancellation("query_engine.vector_algorithm.after_index_load")?;
            Ok(StoredIndexLoad::Loaded(lease))
        },
        Err(error) => {
            let claim = transaction.release_claim()?;
            // The file is intact when only the memory for it was missing.
            if error.kind() != QueryErrorKind::ResourceExhausted {
                stored.discard(&error);
            }
            Ok(StoredIndexLoad::Missing(claim))
        },
    }
}

fn load_in_scope<T: CagraElement + IvfElement>(
    transaction: &ResidentVectorIndexInsertTransaction,
    stored: &StoredVectorIndex,
    build: &VectorAlgorithmParams,
) -> Result<Arc<dyn RetainedVectorIndex>> {
    let runtime = transaction.runtime()?;
    let resources = cache_resources(&runtime)?;
    let _pool_coverage = cache_pool_coverage(&resources)?;
    let StoredIndexContents { rows, columns, .. } = *stored.contents();
    let row_ids = read_row_ids(&runtime, &stored.row_ids_path())?;
    if row_ids.len() != rows {
        return Err(mismatched_index());
    }
    let path = stored.index_path();
    let shape = IndexShape { rows, columns };
    // SAFETY: the index directory verified that the file holds the bytes that
    // `write` produced for this key. The key and the writer's build determine
    // the cuVS build, the algorithm and the metric, and `write` recorded the
    // element type and the shape.
    let index = unsafe {
        match build {
            VectorAlgorithmParams::IvfFlat(_) => {
                IvfFlatIndex::deserialize(&resources, &path, shape).map(AnnIndex::IvfFlat)
            },
            VectorAlgorithmParams::IvfPq(_) => IvfPqIndex::deserialize(&resources, &path, shape).map(AnnIndex::IvfPq),
            VectorAlgorithmParams::Cagra(_) => CagraIndex::deserialize(&resources, &path, shape).map(AnnIndex::Cagra),
            _ => return Err(mismatched_index()),
        }
    }
    .map_err(|error| cuvs_query_error(STORE_OPERATION, "failed to load the stored kNN index", error))?;
    Ok(Arc::new(ResidentIndex::<T>::publish(&runtime, index, row_ids, rows, columns)?))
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
    /// Whether a query-local search can validate the selected rows after a
    /// whole-dataset index rejects the relation.
    pub(super) filtered: bool,
    pub(super) native_version: (u16, u16, u16),
}

impl ResidentIndexBuild<'_> {
    /// Builds and publishes the claimed index, or reports why the cache cannot
    /// hold it, with the bytes that were evicted for the attempt. On any error
    /// the claim is abandoned.
    pub(super) fn run<T: CagraElement + IvfElement>(
        &self,
        claim: ResidentVectorIndexBuildClaim,
    ) -> Result<std::result::Result<ResidentVectorIndexLease, (VectorIndexCacheBypass, u64)>> {
        let dataset = relation_input_for(&VECTOR_OPERATIONS, self.inputs, self.dataset.input, self.node_id, "dataset")?;
        let dataset_bytes = dataset.device_allocated_size_bytes()?;
        let transaction =
            match claim.reserve(dataset_bytes, self.build_bytes::<T>(dataset_bytes, dataset.num_rows()))? {
                ResidentVectorIndexReservation::Reserved(transaction) => transaction,
                ResidentVectorIndexReservation::Bypass(reason) => return Ok(Err((reason, 0))),
            };
        let evicted_bytes = transaction.evicted_bytes();
        let bypass = |reason| Err((reason, evicted_bytes));
        match self.build_in_scope::<T>(&transaction) {
            Ok(index) => transaction.commit(Arc::new(index)).map(Ok),
            Err(error) if error.kind() == QueryErrorKind::ResourceExhausted => {
                transaction.abort_exhausted().map(bypass)
            },
            Err(error) if self.filtered && rejects_relation_rows(&error) => transaction.abort_unindexable().map(bypass),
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
        let resources = cache_resources(&runtime)?;
        let _pool_coverage = cache_pool_coverage(&resources)?;
        let dataset = relation_input_for(&VECTOR_OPERATIONS, self.inputs, self.dataset.input, self.node_id, "dataset")?;
        // The build reads the dataset on the stream of the cache scope, which
        // the query's own grants do not cover.
        ResidentReads::of([dataset]).read_on(&runtime, || {
            let row_ids = relation_id_series_for(&VECTOR_OPERATIONS, &self.dataset.row_id, dataset, "dataset")?
                .copy_into_runtime(&runtime)
                .map_err(|error| {
                    cudf_query_error(
                        EXECUTE_OPERATION,
                        "failed to copy dataset row ids into the index-cache scope",
                        error,
                    )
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
                    ResidentIndex::publish(&runtime, index, row_ids, rows, dimension)
                },
            )
        })?
    }

    fn build_index<T: CagraElement + IvfElement>(
        &self,
        resources: &CuvsResources,
        vectors: OwnedMatrix<T>,
    ) -> Result<AnnIndex<T>> {
        let rows = vectors.rows();
        match self.params {
            VectorAlgorithmParams::IvfFlat(params) => vectors
                .as_validated_tensor(resources)
                .and_then(|vectors| IvfFlatIndex::build(resources, &vectors, ivf_flat_index_params(params, rows)))
                .map(AnnIndex::IvfFlat),
            VectorAlgorithmParams::IvfPq(params) => vectors
                .as_validated_tensor(resources)
                .and_then(|vectors| IvfPqIndex::build(resources, &vectors, ivf_pq_index_params(params, rows)))
                .map(AnnIndex::IvfPq),
            VectorAlgorithmParams::Cagra(params) => {
                CagraIndex::build_owned(resources, vectors, cagra_index_params(params)).map(AnnIndex::Cagra)
            },
            _ => return Err(mismatched_index()),
        }
        .map_err(|error| cuvs_query_error(NATIVE_OPERATION, "failed to build the resident kNN index", error))
    }
}
