//! Plan selection and dataset shards of nearest-neighbor calls.
//!
//! A call over a retained index reads the index in place of its dataset, and a
//! call over a filtered dataset can search the index of the whole table. A
//! dataset whose vectors exceed one device matrix is searched shard by shard:
//! the device holds the rows of one shard at a time, each shard has its own
//! index in the cache, and a last plan merges the neighbors of all shards. The
//! ordinals that tie the shards together are defined in
//! [`vector_dataset_shards`].

use std::sync::Arc;

use arrow::datatypes::SchemaRef;
use datafusion::{
    common::{DataFusionError, Result as DataFusionResult},
    execution::context::TaskContext,
    physical_plan::ExecutionPlan,
};
use query_engine::exec::{
    QueryExecutionRequest, ResidentVectorIndexUse, StoredIndexLoad, VectorSearchShard, admit_query_plan,
    execute_query_plan, load_resident_vector_index,
    output::{QueryExecutionOutcome, QueryOutput},
    resident_vector_index_key, validate_vector_index_lists, vector_dataset_bytes, vector_row_filter_counts,
    vector_shard_element_limit,
};
use query_planning::{
    admission::AdmittedPlan,
    error::{QueryError, QueryErrorCode, Result as QueryEngineResult},
    plan::{
        QueryPlan, QueryPlanBuilder, ResidentVectorIndexKey, SourceRowsetFingerprint, VectorAlgorithmParams,
        VectorAlgorithmSpec, VectorIndexCacheBypass, vector_dataset_fingerprint, vector_dataset_shards,
        vector_shard_merge_plan, vector_shard_prefers_exact_search,
    },
};
use query_runtime::{
    metrics::{VectorIndexCacheOutcome, VectorIndexCacheRow, VectorRowFilterCounts, VectorShardPosition},
    runtime::{
        ExecutionContext,
        cache::resident_vector_index::{
            GpuResidentVectorIndexCache, ResidentVectorIndexBuildClaim, ResidentVectorIndexLookup,
        },
        resident::{GpuResidentInputMap, GpuResultHandle},
    },
};

use super::{
    RelationFunctionExec, RelationFunctionSink, RelationFunctionSpec, add_projected_relation_source, plan_for_sink,
    relation_execution_error,
};
use crate::{
    error::{Error, Result},
    native_exec::{
        AlgeonNativeExec, AlgeonNativeMetrics, GpuTableFunctionCall,
        child_inputs::{NativeChildBinding, StagedNativeChildren, UploadedNativeChildren},
    },
};

/// A nearest-neighbor call whose dataset can be split.
pub(crate) struct SplittableSearch {
    pub(crate) params: VectorAlgorithmParams,
    /// Children that hold the dataset: the argument, and the dataset without
    /// its predicates when the planner derived one.
    pub(crate) dataset_inputs: Vec<usize>,
}

/// The shards of one dataset child, in dataset order.
#[derive(Clone, Debug)]
pub(super) struct DatasetShards {
    pub(super) shards: Vec<DatasetShard>,
    /// Merges the results of all shards, which it reads as `merge_inputs`.
    pub(super) merge_plan: QueryPlan,
    merge_inputs: Vec<String>,
}

#[derive(Clone, Debug)]
pub(super) struct DatasetShard {
    /// The dataset child, reading only the rows of this shard.
    pub(super) producer: Arc<dyn ExecutionPlan>,
    /// Rows of the shard before the predicates of the child.
    source_rows: u64,
    /// Identity of the rows for the index cache.
    rowset: std::result::Result<SourceRowsetFingerprint, VectorIndexCacheBypass>,
}

impl DatasetShards {
    /// Splits the dataset that `input` produces, or returns `None` when it is
    /// searched as a whole.
    pub(super) fn plan(
        input: &dyn ExecutionPlan,
        params: &VectorAlgorithmParams,
        result_input_name: &str,
        output_schema: &SchemaRef,
    ) -> Result<Option<Self>> {
        const OPERATION: &str = "algeon_datafusion.relation_function.dataset_shards";
        let planning_error = |error| Error::from_native(OPERATION, "failed to split a vector search dataset", error);
        let (Some(native), Some((dataset, k, metric))) = (
            input.downcast_ref::<AlgeonNativeExec>().filter(|native| !native.materializes_host()),
            params.neighbor_search(),
        ) else {
            return Ok(None);
        };
        let Some(shards) = vector_dataset_shards(native.native_plan(), dataset, vector_shard_element_limit())
            .map_err(planning_error)?
        else {
            return Ok(None);
        };
        let merge_inputs =
            (0..shards.len()).map(|shard| format!("{result_input_name}_shard_{shard}")).collect::<Vec<_>>();
        let merge_plan =
            vector_shard_merge_plan(merge_inputs.iter().cloned(), k, metric, output_schema).map_err(planning_error)?;
        let shards = shards
            .into_iter()
            .map(|shard| {
                Ok(DatasetShard {
                    rowset: vector_dataset_fingerprint(&shard.plan, dataset, |_| None),
                    source_rows: shard.source_rows,
                    producer: Arc::new(native.with_narrowed_sources(shard.plan)?),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self { shards, merge_plan, merge_inputs }))
    }

    pub(super) fn producers(&self) -> Vec<Arc<dyn ExecutionPlan>> {
        self.shards.iter().map(|shard| Arc::clone(&shard.producer)).collect()
    }

    fn position(&self, index: usize) -> VectorShardPosition {
        VectorShardPosition { index: index as u64, count: self.shards.len() as u64 }
    }
}

/// A call whose index can outlive the query.
pub(crate) struct ResidentIndexCall {
    /// Identity of the indexed rows, or why no key can name them.
    pub(crate) dataset: std::result::Result<SourceRowsetFingerprint, VectorIndexCacheBypass>,
    /// Child that produces the indexed rows.
    pub(crate) dataset_input: usize,
    /// Build settings of the index.
    pub(crate) build_params: VectorAlgorithmParams,
    /// The search of a retained index, without the relation that it covers.
    pub(crate) search: IndexCallPlan,
    /// The plans of a call that selects part of the indexed rows. Without one,
    /// the call as planned builds the index.
    pub(crate) row_filter: Option<FilteredIndexCall>,
}

/// One native plan of an index call.
pub(crate) struct IndexCallPlan {
    /// Children that the plan reads, in the order of its relation inputs.
    pub(crate) inputs: Vec<usize>,
    pub(crate) spec: VectorAlgorithmSpec,
}

/// The plans of an index call over a filtered relation. The index covers the
/// rows before the filter.
pub(crate) struct FilteredIndexCall {
    /// Child that evaluates the predicate for every indexed row.
    pub(crate) filter_input: usize,
    /// Boolean column of that child.
    pub(crate) column: String,
    /// Builds the index and searches it with the filter.
    pub(crate) build: IndexCallPlan,
    /// Compares the queries with every row that passes the filter.
    pub(crate) exact: IndexCallPlan,
}

impl ResidentIndexCall {
    /// The plans that can replace the call as planned.
    pub(super) fn alternatives(&self) -> impl Iterator<Item = &IndexCallPlan> {
        let filtered = self.row_filter.iter().flat_map(|filtered| [&filtered.build, &filtered.exact]);
        std::iter::once(&self.search).chain(filtered).filter(|_| self.dataset.is_ok())
    }
}

/// What the plans of one call read and write while they run.
pub(super) struct CallExecution<'a> {
    pub(super) context: &'a ExecutionContext,
    pub(super) task_context: Arc<TaskContext>,
    pub(super) staged: StagedNativeChildren,
    pub(super) uploaded: UploadedNativeChildren,
    /// Receives what every plan before the last one recorded.
    pub(super) metrics: &'a AlgeonNativeMetrics,
    /// Counts the rows that the plans read and their index cache lookups.
    pub(super) function_call: &'a mut GpuTableFunctionCall,
}

/// How a call reads its dataset, decided before it reads any of it.
enum CallPlan<'a> {
    /// The same plan for every shard, without the index cache.
    Direct(DirectSearch<'a>),
    /// A cached index for every shard.
    Indexed(IndexedSearch<'a>),
}

/// The default is the call as planned.
#[derive(Clone, Copy, Default)]
struct DirectSearch<'a> {
    plan: Option<&'a IndexCallPlan>,
    /// Why an index call does not use the cache, with the rows that its filter keeps.
    bypass: Option<(VectorIndexCacheBypass, Option<VectorRowFilterCounts>)>,
}

struct IndexedSearch<'a> {
    call: &'a ResidentIndexCall,
    dataset: &'a SourceRowsetFingerprint,
    cache: GpuResidentVectorIndexCache,
    row_filter: Option<VectorRowFilterCounts>,
    /// Neighbors that a filtered search must return.
    ///
    /// It promises `k` neighbors per query, or every row that passes the
    /// filter. An index search can miss them when those rows lie far from the
    /// query, and then the exact plan runs too.
    promised_neighbors: Option<u64>,
}

/// The index of one searched rowset.
enum IndexLookup {
    Use(ResidentVectorIndexUse),
    Bypass(VectorIndexCacheBypass),
    /// The query cannot read the whole rowset, but maybe the rows that pass its filter.
    ReadKeptRows(VectorIndexCacheBypass),
}

/// One execution of a native plan of the call.
struct PlanRun<'a> {
    /// `None` runs the call as planned.
    plan: Option<&'a IndexCallPlan>,
    vector_index: Option<ResidentVectorIndexUse>,
    shard: Option<VectorSearchShard>,
    bypass: Option<VectorIndexCacheRow>,
}

#[expect(private_bounds, reason = "the family spec uses crate-local lowering bindings")]
impl<S: RelationFunctionSpec> RelationFunctionExec<S> {
    /// Runs the relation plan over the staged inputs, which are uploaded when
    /// a plan reads them. The caller finalizes the outcome for its sink.
    pub(super) async fn search(
        &self,
        call: &mut CallExecution<'_>,
        index_call: Option<&ResidentIndexCall>,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<QueryExecutionOutcome> {
        let plan = match index_call {
            Some(index_call) => self.choose_call_plan(call, index_call).await?,
            None => CallPlan::Direct(DirectSearch::default()),
        };
        let direct = match plan {
            CallPlan::Direct(direct) => direct,
            CallPlan::Indexed(search) => match self.search_indexes(call, &search, sink).await? {
                Ok(outcome) if search.is_complete(&outcome) => return Ok(outcome),
                Ok(outcome) => {
                    self.finalize(call, outcome)?;
                    DirectSearch {
                        plan: search.call.row_filter.as_ref().map(|filtered| &filtered.exact),
                        bypass: Some((VectorIndexCacheBypass::IncompleteSearch, search.row_filter)),
                    }
                },
                Err(reason) => DirectSearch { plan: None, bypass: Some((reason, search.row_filter)) },
            },
        };
        self.search_directly(call, direct, sink).await
    }

    async fn choose_call_plan<'a>(
        &self,
        call: &mut CallExecution<'_>,
        index_call: &'a ResidentIndexCall,
    ) -> DataFusionResult<CallPlan<'a>> {
        let bypass = |reason| Ok(CallPlan::Direct(DirectSearch { plan: None, bypass: Some((reason, None)) }));
        let dataset = match &index_call.dataset {
            Ok(dataset) => dataset,
            Err(reason) => return bypass(*reason),
        };
        let Some(cache) = call.context.resident_vector_index_cache() else {
            return bypass(VectorIndexCacheBypass::CacheDisabled);
        };
        call.upload(&index_call.search.inputs, None).await?;
        let mut search = IndexedSearch { call: index_call, dataset, cache, row_filter: None, promised_neighbors: None };
        if let Some(filtered) = &index_call.row_filter {
            let rows = self.row_filter_counts(call, filtered)?;
            let rule = index_call.build_params.exact_search_rule();
            if rule.is_some_and(|rule| rule.prefers_exact_search(rows.matching_rows, rows.dataset_rows)) {
                return Ok(CallPlan::Direct(DirectSearch {
                    plan: Some(&filtered.exact),
                    bypass: Some((VectorIndexCacheBypass::SelectiveFilter, Some(rows))),
                }));
            }
            search.row_filter = Some(rows);
            search.promised_neighbors = search
                .queries(call)
                .map(|(queries, k)| (queries.num_rows() as u64).saturating_mul(rows.matching_rows.min(k as u64)));
        }
        Ok(CallPlan::Indexed(search))
    }

    /// Runs one plan over the whole dataset, or over each shard and then the
    /// merge.
    async fn search_directly(
        &self,
        call: &mut CallExecution<'_>,
        direct: DirectSearch<'_>,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<QueryExecutionOutcome> {
        let mut bypass = direct.bypass.map(|(reason, row_filter)| VectorIndexCacheRow {
            outcome: VectorIndexCacheOutcome::Bypass(reason),
            shard: None,
            row_filter,
        });
        let planned_inputs = self.planned_inputs();
        let inputs = direct.plan.map_or(planned_inputs.as_slice(), |plan| plan.inputs.as_slice());
        let Some((dataset_input, dataset)) =
            inputs.iter().find_map(|input| Some((*input, self.dataset_shards.get(input)?)))
        else {
            let run = PlanRun { plan: direct.plan, vector_index: None, shard: None, bypass };
            return self.run_plan(call, run, sink).await;
        };
        let mut neighbors = Vec::with_capacity(dataset.shards.len());
        let mut first_row = 0;
        for index in 0..dataset.shards.len() {
            let shard = VectorSearchShard { position: dataset.position(index), first_row };
            let run = PlanRun { plan: direct.plan, vector_index: None, shard: Some(shard), bypass: bypass.take() };
            let outcome = self.run_plan(call, run, RelationFunctionSink::GpuResident).await?;
            neighbors.push(self.finalize(call, outcome)?);
            first_row += call.uploaded.handle(dataset_input).map_or(0, GpuResultHandle::num_rows) as u64;
            call.uploaded.release(dataset_input);
        }
        if direct.plan.is_none() {
            self.validate_index_lists(first_row)?;
        }
        self.merge_neighbors(call, dataset, neighbors, sink)
    }

    /// Searches the cached index of the dataset, or of each shard and then
    /// merges. Returns the reason when the call must run as planned.
    async fn search_indexes(
        &self,
        call: &mut CallExecution<'_>,
        search: &IndexedSearch<'_>,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<std::result::Result<QueryExecutionOutcome, VectorIndexCacheBypass>> {
        let index_call = search.call;
        let build_plan = index_call.row_filter.as_ref().map(|filtered| &filtered.build);
        let Some(dataset) = self.dataset_shards.get(&index_call.dataset_input) else {
            let dataset_rows = search.row_filter.map(|rows| rows.dataset_rows);
            let vector_index = match self.look_up_index(call, search, search.dataset, dataset_rows).await? {
                IndexLookup::Use(vector_index) => vector_index,
                IndexLookup::Bypass(reason) | IndexLookup::ReadKeptRows(reason) => return Ok(Err(reason)),
            };
            let plan = if matches!(vector_index, ResidentVectorIndexUse::Search { .. }) {
                Some(&index_call.search)
            } else {
                build_plan
            };
            let run = PlanRun { plan, vector_index: Some(vector_index), shard: None, bypass: None };
            return self.run_plan(call, run, sink).await.map(Ok);
        };
        let mut neighbors = Vec::with_capacity(dataset.shards.len());
        // Without these pins, the build of one shard could evict another, and
        // every query over a dataset above the cache share would rebuild all.
        let mut pins = Vec::with_capacity(dataset.shards.len());
        let mut first_row = 0;
        for (index, part) in dataset.shards.iter().enumerate() {
            let shard = VectorSearchShard { position: dataset.position(index), first_row };
            let lookup = match &part.rowset {
                _ if vector_shard_prefers_exact_search(part.source_rows) => {
                    IndexLookup::Bypass(VectorIndexCacheBypass::SmallShard)
                },
                Ok(rowset) => {
                    let rows = search.row_filter.map(|_| part.source_rows);
                    self.look_up_index(call, search, rowset, rows).await?
                },
                Err(reason) => IndexLookup::Bypass(*reason),
            };
            let mut run = PlanRun { plan: build_plan, vector_index: None, shard: Some(shard), bypass: None };
            match lookup {
                IndexLookup::Use(vector_index) => {
                    if matches!(vector_index, ResidentVectorIndexUse::Search { .. }) {
                        run.plan = Some(&index_call.search);
                    }
                    run.vector_index = Some(vector_index);
                },
                IndexLookup::Bypass(reason) => {
                    run.bypass = Some(VectorIndexCacheRow {
                        outcome: VectorIndexCacheOutcome::Bypass(reason),
                        shard: Some(shard.position),
                        row_filter: search.row_filter,
                    });
                },
                IndexLookup::ReadKeptRows(reason) => return Ok(Err(reason)),
            }
            let outcome = self.run_plan(call, run, RelationFunctionSink::GpuResident).await?;
            neighbors.push(self.finalize(call, outcome)?);
            if let Ok(rowset) = &part.rowset {
                let key = self.index_key(search, rowset)?;
                pins.extend(search.cache.retain(&key).map_err(|error| relation_execution_error(&self.spec, error))?);
            }
            if let Some(rows) = call.uploaded.handle(index_call.dataset_input) {
                self.require_shard_rows(part, rows.num_rows() as u64)?;
            }
            call.uploaded.release(index_call.dataset_input);
            first_row += part.source_rows;
        }
        self.validate_index_lists(first_row)?;
        self.merge_neighbors(call, dataset, neighbors, sink).map(Ok)
    }

    /// Merges the neighbors of all shards into those of the whole dataset.
    fn merge_neighbors(
        &self,
        call: &CallExecution<'_>,
        dataset: &DatasetShards,
        neighbors: Vec<GpuResultHandle>,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<QueryExecutionOutcome> {
        let inputs = dataset.merge_inputs.iter().cloned().zip(neighbors).collect::<GpuResidentInputMap>();
        let admitted = self.admit(call.context, &plan_for_sink(&dataset.merge_plan, sink))?;
        Ok(execute_query_plan(call.context, QueryExecutionRequest::admitted(&admitted).with_owned_gpu_inputs(inputs)))
    }

    async fn run_plan(
        &self,
        call: &mut CallExecution<'_>,
        run: PlanRun<'_>,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<QueryExecutionOutcome> {
        let planned_inputs = self.planned_inputs();
        let inputs = run.plan.map_or(planned_inputs.as_slice(), |plan| plan.inputs.as_slice());
        call.upload(inputs, run.shard).await?;
        call.uploaded.retain(inputs);
        let bindings = call.uploaded.bindings(inputs);
        let host_plan = match run.plan {
            Some(plan) => index_call_host_plan(&self.spec, &plan.spec, &bindings, &self.output_schema)?,
            None => self.spec.lower(&bindings, Arc::clone(&self.output_schema))?,
        };
        // The relation plan exists only after its inputs are uploaded, so it is
        // admitted here, once; a refusal is a typed error, never a CPU rerun.
        let admitted = self.admit(call.context, &plan_for_sink(&host_plan, sink))?;
        let mut request = QueryExecutionRequest::admitted(&admitted).with_gpu_inputs(&call.uploaded.inputs);
        if let Some(vector_index) = run.vector_index {
            request = request.with_vector_index(vector_index);
        }
        if let Some(shard) = run.shard {
            request = request.with_vector_shard(shard);
        }
        let outcome = execute_query_plan(call.context, request);
        let recorder = outcome.metrics().recorder();
        if let Some(bypass) = run.bypass {
            recorder.record_vector_index_cache(bypass);
        }
        for upload in call.uploaded.host_to_device_uploads.drain(..) {
            recorder.record_host_to_device_upload(upload.rows, upload.bytes);
        }
        // Counted per plan, so that a call that fails or is cancelled keeps the
        // lookups of the shards that it did search.
        call.function_call.record_vector_index_lookups(&outcome.metrics().snapshot().vector_index_cache_rows);
        Ok(outcome)
    }

    fn admit(&self, context: &ExecutionContext, plan: &QueryPlan) -> Result<Arc<AdmittedPlan>> {
        admit_query_plan(plan, context.statistical_aggregate_execution_mode(), context.planning_policy())
            .map_err(|error| relation_execution_error(&self.spec, error))
    }

    /// Records the metrics of a plan that is not the last one of the call, and
    /// returns its device result.
    fn finalize(&self, call: &CallExecution<'_>, outcome: QueryExecutionOutcome) -> Result<GpuResultHandle> {
        call.metrics
            .finalize_query_outcome(outcome)
            .and_then(|output| match output {
                QueryOutput::GpuResident(result) => Ok(result),
                QueryOutput::HostArrow(_) => Err(QueryError::new(
                    QueryErrorCode::InternalInvariantViolation,
                    S::TEXT.operations.execute,
                    "an intermediate relation function result is not on the device",
                )),
            })
            .map_err(|error| relation_execution_error(&self.spec, error))
    }

    /// Finds the index of `rowset`, or claims its build.
    ///
    /// The indexed relation is uploaded last and only when the index is
    /// missing. The other inputs can contain a call that uses the same index,
    /// so they must finish before this call claims its build.
    ///
    /// `filtered_rows` is the row count of `rowset` when the call keeps only
    /// part of it.
    async fn look_up_index(
        &self,
        call: &CallExecution<'_>,
        search: &IndexedSearch<'_>,
        rowset: &SourceRowsetFingerprint,
        filtered_rows: Option<u64>,
    ) -> DataFusionResult<IndexLookup> {
        let execution_error = |error| DataFusionError::from(relation_execution_error(&self.spec, error));
        let key = self.index_key(search, rowset)?;
        let lookup =
            search.cache.checkout_or_claim(&key, call.context.cancellation()).await.map_err(execution_error)?;
        let claim = match lookup {
            ResidentVectorIndexLookup::Hit(index) => {
                return Ok(IndexLookup::Use(ResidentVectorIndexUse::Search { index, loaded: false }));
            },
            ResidentVectorIndexLookup::Bypass(reason) => return Ok(IndexLookup::Bypass(reason)),
            ResidentVectorIndexLookup::Build(claim) => claim,
        };
        let claim = match load_resident_vector_index(call.context, claim, &search.call.build_params)
            .map_err(execution_error)?
        {
            StoredIndexLoad::Loaded(index) => {
                return Ok(IndexLookup::Use(ResidentVectorIndexUse::Search { index, loaded: true }));
            },
            StoredIndexLoad::Bypass(reason) => return Ok(IndexLookup::Bypass(reason)),
            StoredIndexLoad::Missing(claim) => claim,
        };
        if let Some(rows) = filtered_rows
            && let Some(reason) = self.oversized_rowset(call, search, &claim, rows)?
        {
            return claim.bypass(reason).map(IndexLookup::ReadKeptRows).map_err(execution_error);
        }
        Ok(IndexLookup::Use(ResidentVectorIndexUse::Build(claim)))
    }

    /// Why the query cannot read the `rows` rows of an indexed rowset to build
    /// the index of a filtered call. The rows that pass the filter may still
    /// fit, so the check precedes the upload of the rowset.
    fn oversized_rowset(
        &self,
        call: &CallExecution<'_>,
        search: &IndexedSearch<'_>,
        claim: &ResidentVectorIndexBuildClaim,
        rows: u64,
    ) -> Result<Option<VectorIndexCacheBypass>> {
        let Some((queries, _k)) = search.queries(call) else {
            return Ok(None);
        };
        let Some(binding) = search.call.search.spec.params.relation_bindings().next() else {
            return Ok(None);
        };
        let bytes = vector_dataset_bytes(call.context, queries, binding, rows)
            .map_err(|error| relation_execution_error(&self.spec, error))?;
        Ok(if bytes > claim.cache_share_bytes() {
            Some(VectorIndexCacheBypass::EntryLargerThanCacheShare)
        } else if bytes > call.context.device_budget_bytes() {
            Some(VectorIndexCacheBypass::DatasetLargerThanQueryMemory)
        } else {
            None
        })
    }

    fn row_filter_counts(
        &self,
        call: &CallExecution<'_>,
        filtered: &FilteredIndexCall,
    ) -> Result<VectorRowFilterCounts> {
        call.uploaded
            .handle(filtered.filter_input)
            .ok_or_else(|| {
                QueryError::new(
                    QueryErrorCode::InternalInvariantViolation,
                    S::TEXT.operations.execute,
                    "the row filter relation is not on the device",
                )
            })
            .and_then(|handle| vector_row_filter_counts(call.context, handle, &filtered.column))
            .map_err(|error| relation_execution_error(&self.spec, error))
    }

    fn index_key(
        &self,
        search: &IndexedSearch<'_>,
        rowset: &SourceRowsetFingerprint,
    ) -> Result<ResidentVectorIndexKey> {
        resident_vector_index_key(rowset.clone(), &search.call.build_params)
            .and_then(|key| {
                key.ok_or_else(|| {
                    QueryError::new(
                        QueryErrorCode::InternalInvariantViolation,
                        S::TEXT.operations.execute,
                        "a reusable index call has no index key",
                    )
                })
            })
            .map_err(|error| relation_execution_error(&self.spec, error))
    }

    /// The footers fixed the row counts that place the shards in the dataset,
    /// so a shard with other rows would shift the ordinals after it.
    fn require_shard_rows(&self, shard: &DatasetShard, rows: u64) -> Result<()> {
        if rows == shard.source_rows {
            return Ok(());
        }
        Err(relation_execution_error(
            &self.spec,
            QueryError::new(
                QueryErrorCode::InternalInvariantViolation,
                S::TEXT.operations.execute,
                "a dataset shard does not have the rows that its Parquet footers state",
            )
            .with_fact("shard_rows", rows)
            .with_fact("footer_rows", shard.source_rows)
            .with_fact("reason", "vector_shard_row_count_mismatch"),
        ))
    }

    fn validate_index_lists(&self, dataset_rows: u64) -> Result<()> {
        self.spec
            .splittable_search()
            .map_or(Ok(()), |search| validate_vector_index_lists(&search.params, dataset_rows))
            .map_err(|error| relation_execution_error(&self.spec, error))
    }
}

impl CallExecution<'_> {
    async fn upload(&mut self, inputs: &[usize], shard: Option<VectorSearchShard>) -> DataFusionResult<()> {
        let part = shard.map(|shard| shard.position.index as usize);
        let rows_before = self.uploaded.relation_rows;
        let result = self.staged.upload(inputs, part, self.context, &self.task_context, &mut self.uploaded).await;
        // Counted here, and also after a failure, because a call can end
        // between two shards.
        self.function_call.add_input_rows(self.uploaded.relation_rows - rows_before);
        result
    }
}

impl IndexedSearch<'_> {
    /// The query relation on the device and the neighbors per query.
    fn queries<'c>(&self, call: &'c CallExecution<'_>) -> Option<(&'c GpuResultHandle, usize)> {
        let VectorAlgorithmParams::ResidentIndexSearch(search) = &self.call.search.spec.params else {
            return None;
        };
        let input = self.call.search.inputs.get(search.queries.input)?;
        Some((call.uploaded.handle(*input)?, search.k))
    }

    /// A failed search is not incomplete: its error reaches the caller.
    fn is_complete(&self, outcome: &QueryExecutionOutcome) -> bool {
        let found = match outcome.result() {
            Ok(QueryOutput::GpuResident(neighbors)) => neighbors.num_rows(),
            Ok(QueryOutput::HostArrow(neighbors)) => neighbors.num_rows(),
            Err(_) => return true,
        };
        self.promised_neighbors.is_none_or(|promised| found as u64 >= promised)
    }
}

/// Plans one form of an index call over the relations in `bindings`.
pub(super) fn index_call_host_plan<S: RelationFunctionSpec>(
    spec: &S,
    call: &VectorAlgorithmSpec,
    bindings: &[NativeChildBinding],
    output_schema: &SchemaRef,
) -> Result<QueryPlan> {
    let mut builder = QueryPlanBuilder::new();
    bindings
        .iter()
        .map(|binding| add_projected_relation_source(&mut builder, binding))
        .collect::<QueryEngineResult<Vec<_>>>()
        .and_then(|inputs| builder.add_vector_algorithm(inputs, call.clone()))
        .and_then(|root| builder.finish_with_host_sink_schema(root, Arc::clone(output_schema)))
        .map_err(|error| relation_execution_error(spec, error))
}
