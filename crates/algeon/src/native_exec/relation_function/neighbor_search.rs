//! Plan selection and dataset shards of nearest-neighbor calls.
//!
//! A call over a retained index reads the index in place of its dataset, and a
//! call over a filtered dataset can search the index of the whole table. A
//! dataset whose vectors exceed one device matrix is searched shard by shard:
//! the device holds the rows of one shard at a time, each shard has its own
//! index in the cache, and a last plan merges the neighbors of all shards. The
//! ordinals that tie the shards together are defined in
//! [`vector_dataset_shards`].
//!
//! **One version of the files.** Planning records the identity of each source
//! file. It also chooses the row groups to read, places the shards and names the
//! index for the files with these identities. No plan of a call can therefore
//! answer from a file that changed since: a search checks the identities after
//! each read and before it uses the rows, and a changed file ends the call with
//! [`ErrorCode::SourceChanged`]. A read that fails is checked too, because a
//! changed file can lack the planned row groups.
//!
//! **Dataset columns.** The result can repeat columns of the dataset. A plan
//! that reads the dataset takes them from there. An index does not hold them, so
//! a search of a retained index reads them for the indexed rows, after it found
//! the index. That relation has the rowset of the index: row `i` of it is row `i`
//! of the index, and its shards are those of the dataset.
//!
//! **Neighbors.** A search over a filtered dataset returns `min(k, rows that
//! pass)` neighbors per query or an error. Queries for which an index search
//! finds fewer are searched again exactly.

use std::{mem, sync::Arc};

use arrow::{
    datatypes::{DataType, SchemaRef},
    record_batch::RecordBatch,
};
use datafusion::{
    common::{DataFusionError, Result as DataFusionResult},
    datasource::source::DataSourceExec,
    execution::context::TaskContext,
    physical_plan::ExecutionPlan,
};
use query_engine::exec::{
    QueryExecutionRequest, ResidentVectorIndexUse, ShortVectorQueries, StoredIndexLoad, VectorRowsMemory,
    VectorSearchShard, admit_query_plan, execute_query_plan, load_resident_vector_index,
    output::{QueryExecutionOutcome, QueryOutput},
    resident_vector_index_key, validate_vector_index_lists, vector_row_filter_counts, vector_rows_memory,
    vector_shard_element_limit,
};
use query_planning::{
    admission::AdmittedPlan,
    error::{QueryError, QueryErrorCode, Result as QueryEngineResult},
    plan::{
        QueryPlan, QueryPlanBuilder, ResidentVectorIndexKey, SourceRowsetFingerprint, VectorAlgorithmParams,
        VectorAlgorithmSpec, VectorIndexCacheBypass, VectorRelationBinding, vector_dataset_column_bytes,
        vector_dataset_column_shards, vector_dataset_fingerprint, vector_dataset_rows, vector_dataset_shards,
        vector_shard_merge_plan, vector_shard_prefers_exact_search,
    },
};
use query_runtime::{
    metrics::{
        VectorExactSearch, VectorIndexCacheOutcome, VectorIndexCacheRow, VectorRowFilterCounts, VectorShardPosition,
    },
    runtime::{
        ExecutionContext,
        cache::resident_vector_index::{
            GpuResidentVectorIndexCache, ResidentVectorIndexLease, ResidentVectorIndexLookup,
        },
        resident::{GpuResidentInputMap, GpuResultHandle},
    },
};

use super::{
    RelationFunctionExec, RelationFunctionSink, RelationFunctionSpec, add_projected_relation_source, plan_for_sink,
    relation_execution_error,
};
use crate::{
    cuvs_sql::CuvsAlgoExec,
    error::{DataFusionErrorExt, Error, ErrorCode, ErrorKind, FailedStatement, Result, classify},
    native::source_files_are_unchanged,
    native_exec::{
        AlgeonNativeExec, AlgeonNativeMetrics, GpuTableFunctionCall,
        child_inputs::{NativeChildBinding, StagedNativeChildren, UploadedNativeChildren},
        gpu_resident_producer,
    },
};

/// A nearest-neighbor call whose dataset can be split.
pub(crate) struct SplittableSearch {
    pub(crate) params: VectorAlgorithmParams,
    /// Children that hold the dataset: the argument, and the dataset without
    /// its predicates when the planner derived one.
    pub(crate) dataset_inputs: Vec<usize>,
    /// Children that hold the dataset columns of a search of a retained index,
    /// each with the child whose rows it can have.
    pub(crate) dataset_columns: Vec<(usize, usize)>,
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

    /// Splits `columns`, which has the rows of the dataset child that these
    /// shards split, at the same rows.
    pub(super) fn of_columns(
        &self,
        columns: &dyn ExecutionPlan,
        dataset: &dyn ExecutionPlan,
        params: &VectorAlgorithmParams,
    ) -> Result<Option<Self>> {
        const OPERATION: &str = "algeon_datafusion.relation_function.dataset_column_shards";
        let (Some(native), Some(dataset), Some((binding, _k, _metric))) = (
            columns.downcast_ref::<AlgeonNativeExec>().filter(|native| !native.materializes_host()),
            dataset.downcast_ref::<AlgeonNativeExec>(),
            params.neighbor_search(),
        ) else {
            return Ok(None);
        };
        let shards = vector_dataset_column_shards(
            native.native_plan(),
            dataset.native_plan(),
            binding,
            vector_shard_element_limit(),
        )
        .map_err(|error| Error::from_native(OPERATION, "failed to split the columns of a vector dataset", error))?;
        let Some(shards) = shards else {
            return Ok(None);
        };
        let shards = shards
            .into_iter()
            .zip(&self.shards)
            .map(|(columns, shard)| {
                let producer: Arc<dyn ExecutionPlan> = Arc::new(native.with_narrowed_sources(columns.plan)?);
                Ok(DatasetShard { producer, ..shard.clone() })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self { shards, ..self.clone() }))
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
    /// Child that holds the dataset columns which the result repeats, for the
    /// search of a retained index.
    pub(crate) dataset_columns: Option<usize>,
    /// Build settings of the index.
    pub(crate) build_params: VectorAlgorithmParams,
    /// The search of a retained index, without the relation that it covers.
    pub(crate) search: IndexCallPlan,
    /// The plans of a call that selects part of the indexed rows. Without one,
    /// the call as planned builds the index.
    pub(crate) row_filter: Option<FilteredIndexCall>,
    /// The exact search of a call over a filtered dataset, with or without a
    /// usable index.
    pub(crate) exact: Option<ExactSearchCall>,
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
}

/// Compares the queries with every row that passes the filter.
pub(crate) struct ExactSearchCall {
    /// Reads the relation arguments of the call.
    pub(crate) plan: IndexCallPlan,
    /// Child that produces the rows that pass the filter.
    pub(crate) dataset_input: usize,
    /// Child that produces the queries.
    pub(crate) queries_input: usize,
    pub(crate) queries: VectorRelationBinding,
    /// Neighbors per query.
    pub(crate) k: usize,
    /// Type of the dataset row identifiers.
    pub(crate) neighbor_id_type: DataType,
    /// Types of the dataset columns that the result repeats.
    pub(crate) passthrough_types: Vec<DataType>,
}

impl ExactSearchCall {
    /// Neighbors that each query gets when `matching_rows` rows pass the filter.
    fn promised_neighbors(&self, matching_rows: u64) -> u32 {
        // One matrix or a merge holds fewer rows than `u32::MAX` per query.
        u32::try_from(matching_rows.min(self.k as u64)).unwrap_or(u32::MAX)
    }
}

impl ResidentIndexCall {
    /// Children of the search that it reads whether or not the index exists.
    pub(super) fn inputs_before_lookup(&self) -> Vec<usize> {
        self.search.inputs.iter().copied().filter(|input| Some(*input) != self.dataset_columns).collect()
    }

    /// Whether the call looks for its index in the cache of `context`.
    pub(super) fn uses_cache(&self, context: &ExecutionContext) -> bool {
        self.dataset.is_ok() && context.resident_vector_index_cache().is_some()
    }

    /// The index cache row of a call that a changed source file ended.
    pub(super) const fn source_changed_row() -> VectorIndexCacheRow {
        CacheBypass { reason: VectorIndexCacheBypass::SourceChanged, row_filter: None }.row(None)
    }

    /// The plans that can replace the call as planned.
    pub(super) fn alternatives(&self) -> impl Iterator<Item = &IndexCallPlan> {
        let build = self.row_filter.iter().map(|filtered| &filtered.build);
        std::iter::once(&self.search)
            .chain(build)
            .filter(|_| self.dataset.is_ok())
            .chain(self.exact.iter().map(|exact| &exact.plan))
    }
}

/// The plan that puts the repeated search of some queries in place of their
/// first one. The two inputs have no query in common.
#[derive(Clone, Debug)]
pub(super) struct RepeatedSearchMerge {
    pub(super) plan: QueryPlan,
    inputs: [String; 2],
}

impl RepeatedSearchMerge {
    pub(super) fn plan(
        params: &VectorAlgorithmParams,
        result_input_name: &str,
        output_schema: &SchemaRef,
    ) -> Result<Option<Self>> {
        let Some((_dataset, k, metric)) = params.neighbor_search() else {
            return Ok(None);
        };
        let inputs = ["complete", "repeated"].map(|part| format!("{result_input_name}_{part}"));
        let plan = vector_shard_merge_plan(inputs.iter().cloned(), k, metric, output_schema).map_err(|error| {
            Error::from_native(
                "algeon_datafusion.relation_function.repeated_search",
                "failed to plan the merge of a repeated vector search",
                error,
            )
        })?;
        Ok(Some(Self { plan, inputs }))
    }
}

/// What the plans of one call read and write while they run.
pub(super) struct CallExecution<'a> {
    context: &'a ExecutionContext,
    task_context: Arc<TaskContext>,
    staged: StagedNativeChildren,
    uploaded: UploadedNativeChildren,
    /// Children that were read, with the shard, since the last check of their
    /// source files.
    unchecked_reads: Vec<(usize, Option<VectorSearchShard>)>,
    /// Child that only holds columns which the result repeats.
    dataset_columns: Option<usize>,
    /// Receives what every plan before the last one recorded.
    metrics: &'a AlgeonNativeMetrics,
    /// Counts the rows that the plans read and their index cache lookups.
    function_call: &'a mut GpuTableFunctionCall,
}

impl<'a> CallExecution<'a> {
    pub(super) fn new(
        context: &'a ExecutionContext,
        task_context: Arc<TaskContext>,
        staged: StagedNativeChildren,
        index_call: Option<&ResidentIndexCall>,
        metrics: &'a AlgeonNativeMetrics,
        function_call: &'a mut GpuTableFunctionCall,
    ) -> Self {
        Self {
            context,
            task_context,
            staged,
            uploaded: UploadedNativeChildren::default(),
            unchecked_reads: Vec::new(),
            dataset_columns: index_call.and_then(|call| call.dataset_columns),
            metrics,
            function_call,
        }
    }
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
    /// Compares the queries with all rows of the dataset argument.
    exact: Option<&'a ExactSearchCall>,
    /// The call over a filtered dataset, which is searched exactly when few
    /// rows are left.
    filtered: Option<&'a ResidentIndexCall>,
    /// Why an index call does not use the cache.
    bypass: Option<CacheBypass>,
}

/// Why an index call runs without the cache, with the rows that its filter
/// keeps if they were counted.
#[derive(Clone, Copy)]
struct CacheBypass {
    reason: VectorIndexCacheBypass,
    row_filter: Option<VectorRowFilterCounts>,
}

impl CacheBypass {
    const fn row(self, exact_search: Option<VectorExactSearch>) -> VectorIndexCacheRow {
        VectorIndexCacheRow {
            outcome: VectorIndexCacheOutcome::Bypass(self.reason),
            shard: None,
            row_filter: self.row_filter,
            exact_search,
            evicted_bytes: 0,
        }
    }
}

struct IndexedSearch<'a> {
    call: &'a ResidentIndexCall,
    dataset: &'a SourceRowsetFingerprint,
    cache: GpuResidentVectorIndexCache,
    /// The rows that a filter over the index keeps.
    row_filter: Option<VectorRowFilterCounts>,
    /// Rows that the queries can match when the call has a filter. Without
    /// `row_filter`, the index covers exactly these rows.
    matching_rows: Option<u64>,
    /// Why the search of a filtered dataset uses its index.
    exact_search: Option<VectorExactSearch>,
}

/// The index of one searched rowset.
enum IndexLookup {
    Use(ResidentVectorIndexUse),
    Bypass(VectorIndexCacheBypass),
}

/// What a finished search read.
struct SearchedRows {
    /// Rows of the dataset that the queries could match.
    rows: u64,
    /// Whether the queries were compared with all of them.
    exact: bool,
}

/// One execution of a native plan of the call.
#[derive(Default)]
struct PlanRun<'a> {
    /// `None` runs the call as planned.
    plan: Option<&'a IndexCallPlan>,
    vector_index: Option<ResidentVectorIndexUse>,
    shard: Option<VectorSearchShard>,
    exact_search: Option<VectorExactSearch>,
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
        let Some(index_call) = index_call else {
            return Ok(self.search_directly(call, DirectSearch::default(), sink).await?.0);
        };
        let direct = match self.choose_call_plan(call, index_call).await? {
            CallPlan::Direct(direct) => direct,
            CallPlan::Indexed(search) => match self.search_indexes(call, &search, sink).await? {
                Ok(outcome) => {
                    let Some((exact, rows)) = index_call.exact.as_ref().zip(search.matching_rows) else {
                        return Ok(outcome);
                    };
                    return self.complete_search(call, exact, outcome, rows, search.row_filter, sink).await;
                },
                Err(reason) => DirectSearch {
                    exact: None,
                    filtered: Some(index_call),
                    bypass: Some(CacheBypass { reason, row_filter: search.row_filter }),
                },
            },
        };
        let (outcome, searched) = self.search_directly(call, direct, sink).await?;
        match &index_call.exact {
            Some(exact) if !searched.exact => {
                let row_filter = direct.bypass.and_then(|bypass| bypass.row_filter);
                self.complete_search(call, exact, outcome, searched.rows, row_filter, sink).await
            },
            _ => Ok(outcome),
        }
    }

    async fn choose_call_plan<'a>(
        &self,
        call: &mut CallExecution<'_>,
        index_call: &'a ResidentIndexCall,
    ) -> DataFusionResult<CallPlan<'a>> {
        let bypass = |reason, row_filter| {
            Ok(CallPlan::Direct(DirectSearch {
                exact: None,
                filtered: Some(index_call),
                bypass: Some(CacheBypass { reason, row_filter }),
            }))
        };
        let dataset = match &index_call.dataset {
            Ok(dataset) => dataset,
            Err(reason) => return bypass(*reason, None),
        };
        let Some(cache) = call.context.resident_vector_index_cache() else {
            return bypass(VectorIndexCacheBypass::CacheDisabled, None);
        };
        self.read(call, &index_call.inputs_before_lookup(), None).await?;
        let mut search = IndexedSearch {
            call: index_call,
            dataset,
            cache,
            row_filter: None,
            matching_rows: None,
            exact_search: None,
        };
        let Some(exact) = &index_call.exact else {
            return Ok(CallPlan::Indexed(search));
        };
        let rule = index_call.build_params.exact_search_rule();
        let (matching_rows, few_rows) = match &index_call.row_filter {
            Some(filtered) => {
                let rows = self.row_filter_counts(call, filtered)?;
                search.row_filter = Some(rows);
                let few = rule.is_some_and(|rule| rule.prefers_exact_search(rows.matching_rows, rows.dataset_rows));
                (rows.matching_rows, few)
            },
            // The predicate selected whole files, and the index covers their rows.
            None => {
                let rows = self.argument_rows(call, exact).await?;
                (rows, rule.is_some_and(|rule| rule.prefers_exact_search_over_new_index(rows)))
            },
        };
        search.matching_rows = Some(matching_rows);
        let is_read = call.uploaded.handle(exact.dataset_input).is_some();
        let exact_bytes = self
            .vectors_memory(call, exact, matching_rows)?
            .with_column_bytes(self.dataset_column_bytes(index_call, exact, matching_rows))
            .exact_search_bytes();
        search.exact_search = Some(if !few_rows {
            VectorExactSearch::ManyRows
        } else if is_read || exact_bytes <= self.free_query_memory(call)? {
            let bypass = CacheBypass { reason: VectorIndexCacheBypass::SelectiveFilter, row_filter: search.row_filter };
            return Ok(CallPlan::Direct(DirectSearch { exact: Some(exact), filtered: None, bypass: Some(bypass) }));
        } else {
            VectorExactSearch::ExceedsQueryMemory
        });
        Ok(CallPlan::Indexed(search))
    }

    /// Rows of the filtered dataset argument, which are read when the Parquet
    /// footers do not state their number.
    async fn argument_rows(&self, call: &mut CallExecution<'_>, exact: &ExactSearchCall) -> DataFusionResult<u64> {
        if let Some(rows) = self.native_plan_of(exact.dataset_input, None).and_then(vector_dataset_rows) {
            return Ok(rows);
        }
        self.read(call, &[exact.dataset_input], None).await?;
        Ok(call.uploaded.handle(exact.dataset_input).map_or(0, |dataset| dataset.num_rows() as u64))
    }

    /// Runs one plan over the whole dataset, or over each shard and then the
    /// merge.
    async fn search_directly(
        &self,
        call: &mut CallExecution<'_>,
        direct: DirectSearch<'_>,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<(QueryExecutionOutcome, SearchedRows)> {
        let inputs = self.planned_inputs();
        // The dataset can need the memory of the relations of an index search.
        call.uploaded.retain(&inputs);
        let split = inputs.iter().find_map(|input| Some((*input, self.dataset_shards.get(input)?)));
        let Some((dataset_input, dataset)) = split else {
            self.read(call, &inputs, None).await?;
            let exact = direct.exact.or_else(|| direct.exact_for_few_rows(call));
            let run = PlanRun {
                plan: exact.map(|exact| &exact.plan),
                bypass: direct.bypass.map(|bypass| bypass.row(direct.exact_search(exact))),
                ..PlanRun::default()
            };
            let rows = direct.dataset_rows(call).unwrap_or(0);
            let outcome = self.run_plan(call, run, sink).await?;
            return Ok((outcome, SearchedRows { rows, exact: exact.is_some() }));
        };
        // Each shard decides on its own whether few of its rows are left.
        let mut bypass =
            direct.bypass.map(|bypass| bypass.row(direct.exact.is_some().then_some(VectorExactSearch::Used)));
        let mut neighbors = Vec::with_capacity(dataset.shards.len());
        let mut first_row = 0;
        for index in 0..dataset.shards.len() {
            let shard = VectorSearchShard { position: dataset.position(index), first_row };
            self.read(call, &inputs, Some(shard)).await?;
            let exact = direct.exact.or_else(|| direct.exact_for_few_rows(call));
            let run = PlanRun {
                plan: exact.map(|exact| &exact.plan),
                shard: Some(shard),
                bypass: bypass.take(),
                ..PlanRun::default()
            };
            let outcome = self.run_plan(call, run, RelationFunctionSink::GpuResident).await?;
            neighbors.push(self.finalize(call, outcome)?);
            first_row += call.uploaded.handle(dataset_input).map_or(0, GpuResultHandle::num_rows) as u64;
            call.uploaded.release(dataset_input);
        }
        // A filter can leave fewer rows than the call has lists.
        if direct.filtered.is_none_or(|filtered| filtered.exact.is_none()) && direct.exact.is_none() {
            self.validate_index_lists(first_row)?;
        }
        let outcome = self.merge_neighbors(call, dataset, neighbors, sink)?;
        Ok((outcome, SearchedRows { rows: first_row, exact: direct.exact.is_some() }))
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
        let Some(dataset) = self.dataset_shards.get(&index_call.dataset_input) else {
            let dataset_rows = search.row_filter.map(|rows| rows.dataset_rows);
            let lookup = self.look_up_index(call, search, search.dataset, dataset_rows, None).await?;
            return match lookup {
                Ok(IndexLookup::Use(vector_index)) => {
                    let run = PlanRun { vector_index: Some(vector_index), ..PlanRun::default() };
                    self.run_index_plan(call, search, run, sink).await
                },
                Ok(IndexLookup::Bypass(reason)) | Err(reason) => Ok(Err(reason)),
            };
        };
        // Without these pins, the build of one shard could evict an index that
        // a later shard needs, and every query over a dataset above the cache
        // share would rebuild all.
        let mut pins = Vec::with_capacity(2 * dataset.shards.len());
        for part in &dataset.shards {
            pins.extend(self.retained_index(search, part)?);
        }
        let mut neighbors = Vec::with_capacity(dataset.shards.len());
        let mut first_row = 0;
        for (index, part) in dataset.shards.iter().enumerate() {
            let shard = VectorSearchShard { position: dataset.position(index), first_row };
            let rowset = match &part.rowset {
                Ok(rowset) => rowset,
                Err(reason) => return Ok(Err(*reason)),
            };
            let filtered_rows = search.row_filter.map(|_| part.source_rows);
            let lookup = if vector_shard_prefers_exact_search(part.source_rows) {
                let key = self.index_key(search, rowset)?;
                let read = self.read_index_dataset(call, search, &key, filtered_rows, Some(shard)).await?;
                read.map(|()| IndexLookup::Bypass(VectorIndexCacheBypass::SmallShard))
            } else {
                self.look_up_index(call, search, rowset, filtered_rows, Some(shard)).await?
            };
            let mut run = PlanRun { shard: Some(shard), ..PlanRun::default() };
            match lookup {
                Ok(IndexLookup::Use(vector_index)) => run.vector_index = Some(vector_index),
                Ok(IndexLookup::Bypass(reason)) => {
                    run.bypass = Some(VectorIndexCacheRow {
                        outcome: VectorIndexCacheOutcome::Bypass(reason),
                        shard: Some(shard.position),
                        row_filter: search.row_filter,
                        exact_search: search.exact_search,
                        evicted_bytes: 0,
                    });
                },
                Err(reason) => return Ok(Err(reason)),
            }
            let outcome = match self.run_index_plan(call, search, run, RelationFunctionSink::GpuResident).await? {
                Ok(outcome) => outcome,
                Err(reason) => return Ok(Err(reason)),
            };
            neighbors.push(self.finalize(call, outcome)?);
            pins.extend(self.retained_index(search, part)?);
            if let Some(rows) = call.uploaded.handle(index_call.dataset_input) {
                self.require_shard_rows(part, rows.num_rows() as u64)?;
            }
            call.uploaded.release(index_call.dataset_input);
            if let Some(columns) = index_call.dataset_columns {
                call.uploaded.release(columns);
            }
            first_row += part.source_rows;
        }
        self.validate_index_lists(first_row)?;
        self.merge_neighbors(call, dataset, neighbors, sink).map(Ok)
    }

    /// Runs the plan that searches the index of `run`, or builds it. The
    /// relations of the plan are on the device. Returns the reason when the
    /// build of a filtered call runs out of query memory.
    async fn run_index_plan<'a>(
        &self,
        call: &mut CallExecution<'_>,
        search: &IndexedSearch<'a>,
        mut run: PlanRun<'a>,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<std::result::Result<QueryExecutionOutcome, VectorIndexCacheBypass>> {
        let build = search.call.row_filter.as_ref().map(|filtered| &filtered.build);
        let reads_dataset = !matches!(run.vector_index, Some(ResidentVectorIndexUse::Search { .. }));
        run.plan = if reads_dataset { build } else { Some(&search.call.search) };
        run.exact_search = search.exact_search;
        let outcome = self.run_plan(call, run, sink).await?;
        let exhausted = outcome.result().err().is_some_and(|error| {
            matches!(
                error.code(),
                QueryErrorCode::QueryMemoryLimitExceeded
                    | QueryErrorCode::DeviceOutOfMemory
                    | QueryErrorCode::DeviceAllocationFailed
            )
        });
        if !exhausted || !reads_dataset || search.row_filter.is_none() {
            return Ok(Ok(outcome));
        }
        // Records the metrics of the failed plan, whose error the caller answers.
        // The dataset was read, so its size is not what the next query must avoid.
        let _exhausted = self.finalize(call, outcome);
        call.uploaded.release(search.call.dataset_input);
        Ok(Err(VectorIndexCacheBypass::DatasetLargerThanQueryMemory))
    }

    /// Returns `outcome` when every query has the neighbors that a search among
    /// `matching_rows` rows promises. Otherwise searches the other queries
    /// again exactly.
    async fn complete_search(
        &self,
        call: &mut CallExecution<'_>,
        exact: &ExactSearchCall,
        outcome: QueryExecutionOutcome,
        matching_rows: u64,
        row_filter: Option<VectorRowFilterCounts>,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<QueryExecutionOutcome> {
        let promised = exact.promised_neighbors(matching_rows);
        let (Some(merge), Some(queries)) =
            (&self.repeated_search_merge, call.uploaded.handle(exact.queries_input).cloned())
        else {
            return Ok(outcome);
        };
        let found = match outcome.result() {
            Ok(QueryOutput::GpuResident(neighbors)) => neighbors.num_rows(),
            Ok(QueryOutput::HostArrow(neighbors)) => neighbors.num_rows(),
            // The error reaches the caller.
            Err(_) => return Ok(outcome),
        };
        if found as u64 >= u64::from(promised) * queries.num_rows() as u64 {
            return Ok(outcome);
        }
        let execution_error = |error| DataFusionError::from(relation_execution_error(&self.spec, error));
        let neighbors = self.finalize(call, outcome)?;
        let short =
            ShortVectorQueries::select(call.context, &neighbors, &queries, promised).map_err(execution_error)?;
        // The selection holds the neighbors that stay, and the exact search needs the memory.
        drop(neighbors);
        call.uploaded.replace(exact.queries_input, short.queries.clone());
        let bypass = CacheBypass { reason: VectorIndexCacheBypass::IncompleteSearch, row_filter };
        let repeated = DirectSearch { exact: Some(exact), filtered: None, bypass: Some(bypass) };
        let repeated = self
            .search_directly(call, repeated, RelationFunctionSink::GpuResident)
            .await
            .and_then(|(outcome, _searched)| Ok(self.finalize(call, outcome)?))
            .map_err(|error| self.repeated_search_error(error, short.queries.num_rows()))?;
        let repeated = short.renumber(call.context, &repeated).map_err(execution_error)?;
        let inputs = merge.inputs.iter().cloned().zip([short.complete_neighbors, repeated]).collect();
        self.run_merge(call, &merge.plan, inputs, sink)
    }

    /// A search that ran out of memory after the index search came back short
    /// does not return the neighbors that were found.
    fn repeated_search_error(&self, error: DataFusionError, queries: usize) -> DataFusionError {
        if !exceeds_query_memory(&error) {
            return error;
        }
        let Some(adapter) = error.find_algeon_error() else {
            return error;
        };
        let code = adapter.code();
        let facts = adapter.facts().clone();
        Error::new(
            code,
            S::TEXT.operations.execute,
            format!(
                "{}: the index search found too few neighbors for {queries} queries, and the exact search for them ran \
                 out of memory; search more of the index (n_probes, itopk_size), filter more rows out, or raise \
                 default_query_limit_bytes",
                self.spec.operation_name()
            ),
        )
        .with_preserved_facts(facts)
        .with_log_safe_fact("reason", "incomplete_vector_search")
        .with_source(error)
        .into()
    }

    /// Merges the neighbors of all shards into those of the whole dataset.
    fn merge_neighbors(
        &self,
        call: &CallExecution<'_>,
        dataset: &DatasetShards,
        neighbors: Vec<GpuResultHandle>,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<QueryExecutionOutcome> {
        let inputs = dataset.merge_inputs.iter().cloned().zip(neighbors).collect();
        self.run_merge(call, &dataset.merge_plan, inputs, sink)
    }

    fn run_merge(
        &self,
        call: &CallExecution<'_>,
        plan: &QueryPlan,
        inputs: GpuResidentInputMap,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<QueryExecutionOutcome> {
        let admitted = self.admit(call.context, &plan_for_sink(plan, sink))?;
        Ok(execute_query_plan(call.context, QueryExecutionRequest::admitted(&admitted).with_owned_gpu_inputs(inputs)))
    }

    /// Runs one plan over its relations, which are on the device, and releases
    /// the other ones.
    async fn run_plan(
        &self,
        call: &mut CallExecution<'_>,
        run: PlanRun<'_>,
        sink: RelationFunctionSink,
    ) -> DataFusionResult<QueryExecutionOutcome> {
        self.require_planned_sources(call).await?;
        let planned_inputs = self.planned_inputs();
        let inputs = run.plan.map_or(planned_inputs.as_slice(), |plan| plan.inputs.as_slice());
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
        if let Some(exact_search) = run.exact_search {
            request = request.with_vector_exact_search(exact_search);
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

    /// Finds the index of `rowset`, or claims its build and puts the relations
    /// of the build on the device. Returns the reason when the call must run as
    /// planned.
    ///
    /// The indexed relation is uploaded last and only when the index is
    /// missing. The other inputs can contain a call that uses the same index,
    /// so they must finish before this call claims its build.
    ///
    /// `filtered_rows` is the row count of `rowset` when the call keeps only
    /// part of it.
    async fn look_up_index(
        &self,
        call: &mut CallExecution<'_>,
        search: &IndexedSearch<'_>,
        rowset: &SourceRowsetFingerprint,
        filtered_rows: Option<u64>,
        shard: Option<VectorSearchShard>,
    ) -> DataFusionResult<std::result::Result<IndexLookup, VectorIndexCacheBypass>> {
        let execution_error = |error| DataFusionError::from(relation_execution_error(&self.spec, error));
        let key = self.index_key(search, rowset)?;
        let lookup =
            search.cache.checkout_or_claim(&key, call.context.cancellation()).await.map_err(execution_error)?;
        let claim = match lookup {
            ResidentVectorIndexLookup::Hit(index) => {
                let found = ResidentVectorIndexUse::Search { index, loaded: false };
                return self.with_dataset_columns(call, search, &key, filtered_rows, shard, found).await;
            },
            ResidentVectorIndexLookup::Bypass(reason) => {
                let Some(shard) = shard else {
                    return Ok(Ok(IndexLookup::Bypass(reason)));
                };
                let read = self.read_index_dataset(call, search, &key, filtered_rows, Some(shard)).await?;
                return Ok(read.map(|()| IndexLookup::Bypass(reason)));
            },
            ResidentVectorIndexLookup::Build(claim) => claim,
        };
        let claim = match load_resident_vector_index(call.context, claim, &search.call.build_params)
            .map_err(execution_error)?
        {
            StoredIndexLoad::Loaded(index) => {
                let found = ResidentVectorIndexUse::Search { index, loaded: true };
                return self.with_dataset_columns(call, search, &key, filtered_rows, shard, found).await;
            },
            StoredIndexLoad::Missing(claim) => claim,
        };
        let reason = match filtered_rows.zip(search.call.exact.as_ref()) {
            Some((rows, exact)) if self.vectors_memory(call, exact, rows)?.row_bytes > claim.cache_share_bytes() => {
                VectorIndexCacheBypass::EntryLargerThanCacheShare
            },
            _ => match self.read_index_dataset(call, search, &key, filtered_rows, shard).await? {
                Ok(()) => return Ok(Ok(IndexLookup::Use(ResidentVectorIndexUse::Build(claim)))),
                Err(reason) => reason,
            },
        };
        claim.bypass(reason).map(Err).map_err(execution_error)
    }

    /// Reads the dataset columns that the result repeats for the search of
    /// `found`, the index `key`. Returns the reason when the call must run as
    /// planned, because a filtered call cannot hold the columns of the
    /// `filtered_rows` rows before its filter.
    async fn with_dataset_columns(
        &self,
        call: &mut CallExecution<'_>,
        search: &IndexedSearch<'_>,
        key: &ResidentVectorIndexKey,
        filtered_rows: Option<u64>,
        shard: Option<VectorSearchShard>,
        found: ResidentVectorIndexUse,
    ) -> DataFusionResult<std::result::Result<IndexLookup, VectorIndexCacheBypass>> {
        let Some(columns) = search.call.dataset_columns else {
            return Ok(Ok(IndexLookup::Use(found)));
        };
        let read_bytes = filtered_rows.zip(search.call.exact.as_ref()).map(|(rows, exact)| {
            VectorRowsMemory::without_vectors(self.dataset_column_bytes(search.call, exact, rows)).read_bytes()
        });
        let read = self.read_indexed_rows(call, search, key, columns, &[columns], shard, read_bytes).await?;
        Ok(read.map(|()| IndexLookup::Use(found)))
    }

    /// Puts the relations on the device that the build of the index `key` reads.
    /// Returns the reason when the call must run as planned, because a filtered
    /// call cannot hold the rows before its filter, of which there are
    /// `filtered_rows`. The rows that pass may still fit.
    async fn read_index_dataset(
        &self,
        call: &mut CallExecution<'_>,
        search: &IndexedSearch<'_>,
        key: &ResidentVectorIndexKey,
        filtered_rows: Option<u64>,
        shard: Option<VectorSearchShard>,
    ) -> DataFusionResult<std::result::Result<(), VectorIndexCacheBypass>> {
        let index_call = search.call;
        let read_bytes = match filtered_rows.zip(index_call.exact.as_ref()) {
            Some((rows, exact)) => Some(
                self.vectors_memory(call, exact, rows)?
                    .with_column_bytes(self.dataset_column_bytes(index_call, exact, rows))
                    .read_bytes(),
            ),
            None => None,
        };
        let planned_inputs = self.planned_inputs();
        let inputs =
            index_call.row_filter.as_ref().map_or(planned_inputs.as_slice(), |filtered| &filtered.build.inputs);
        self.read_indexed_rows(call, search, key, index_call.dataset_input, inputs, shard, read_bytes).await
    }

    /// Reads `inputs`, of which only `relation` is not on the device yet. It has
    /// one row for each row that the index `key` covers.
    ///
    /// A filtered call has another plan and states the memory that it expects
    /// the read to take. When the read does not fit, the call gets the reason
    /// to use that plan, and later queries do not repeat the read with as
    /// little free memory.
    #[expect(clippy::too_many_arguments, reason = "the read names its place in the search and its fallback")]
    async fn read_indexed_rows(
        &self,
        call: &mut CallExecution<'_>,
        search: &IndexedSearch<'_>,
        key: &ResidentVectorIndexKey,
        relation: usize,
        inputs: &[usize],
        shard: Option<VectorSearchShard>,
        filtered_read_bytes: Option<u64>,
    ) -> DataFusionResult<std::result::Result<(), VectorIndexCacheBypass>> {
        let Some(read_bytes) = filtered_read_bytes else {
            return self.read(call, inputs, shard).await.map(Ok);
        };
        let execution_error = |error| DataFusionError::from(relation_execution_error(&self.spec, error));
        let relation = self.native_plan_of(relation, shard).map(QueryPlan::execution_fingerprint);
        let free_bytes = self.free_query_memory(call)?;
        let failed_before = match relation {
            Some(relation) => search.cache.is_known_not_to_fit(key, relation, free_bytes).map_err(execution_error)?,
            None => false,
        };
        if failed_before || read_bytes > free_bytes {
            return Ok(Err(VectorIndexCacheBypass::DatasetLargerThanQueryMemory));
        }
        match self.read(call, inputs, shard).await {
            Err(error) if exceeds_query_memory(&error) => {
                // Other failures depend on what else runs on the device.
                if let Some(relation) = relation
                    && classify(&error, FailedStatement::Other) == ErrorCode::QueryMemoryLimitExceeded
                {
                    search.cache.remember_unfit_read(key, relation, free_bytes).map_err(execution_error)?;
                }
                Ok(Err(VectorIndexCacheBypass::DatasetLargerThanQueryMemory))
            },
            result => result.map(Ok),
        }
    }

    /// Puts the children at `inputs` on the device, and of a split child the
    /// part at `shard`. The next plan checks their source files.
    async fn read(
        &self,
        call: &mut CallExecution<'_>,
        inputs: &[usize],
        shard: Option<VectorSearchShard>,
    ) -> DataFusionResult<()> {
        let is_read = |input: &usize| {
            self.is_producer_input(*input)
                && (self.dataset_shards.contains_key(input) || call.uploaded.handle(*input).is_none())
        };
        let read = inputs.iter().copied().filter(is_read).map(|input| (input, shard)).collect::<Vec<_>>();
        call.unchecked_reads.extend(&read);
        match call.upload(inputs, shard).await {
            Err(error) => Err(self.read_error(&call.task_context, &read, error).await),
            Ok(()) => Ok(()),
        }
    }

    /// The rows of a completed host read still belong to the planned files.
    /// A failed read keeps its cause when the files have not changed.
    pub(super) async fn check_host_read(
        &self,
        task_context: &TaskContext,
        input: usize,
        read: DataFusionResult<Vec<RecordBatch>>,
    ) -> DataFusionResult<Vec<RecordBatch>> {
        if !self.searches_neighbors() {
            return read;
        }
        match read {
            Ok(batches) => {
                self.require_planned_source(task_context, input, None).await?;
                Ok(batches)
            },
            Err(error) => Err(self.read_error(task_context, &[(input, None)], error).await),
        }
    }

    /// The error of a failed read of `inputs`, which names a changed source file
    /// as the cause.
    pub(super) async fn read_error(
        &self,
        task_context: &TaskContext,
        inputs: &[(usize, Option<VectorSearchShard>)],
        error: DataFusionError,
    ) -> DataFusionError {
        let code = classify(&error, FailedStatement::Other);
        let has_other_cause = matches!(code.kind(), ErrorKind::Cancelled | ErrorKind::ResourceExhausted)
            || matches!(code, ErrorCode::SourceChanged | ErrorCode::DeviceFault | ErrorCode::CleanupFailed);
        if has_other_cause || !self.searches_neighbors() {
            return error;
        }
        for (input, shard) in inputs {
            if matches!(self.source_is_unchanged(task_context, *input, *shard).await, Ok(false)) {
                return self.source_changed().with_source(error).into();
            }
        }
        error
    }

    /// Fails when a source file of the relations that were read since the last
    /// check is not the one that was planned.
    async fn require_planned_sources(&self, call: &mut CallExecution<'_>) -> DataFusionResult<()> {
        let reads = mem::take(&mut call.unchecked_reads);
        if !self.searches_neighbors() {
            return Ok(());
        }
        for (input, shard) in reads {
            self.require_planned_source(&call.task_context, input, shard).await?;
        }
        Ok(())
    }

    async fn require_planned_source(
        &self,
        task_context: &TaskContext,
        input: usize,
        shard: Option<VectorSearchShard>,
    ) -> DataFusionResult<()> {
        if self.source_is_unchanged(task_context, input, shard).await? {
            Ok(())
        } else {
            Err(self.source_changed().into())
        }
    }

    pub(super) fn is_producer_input(&self, input: usize) -> bool {
        gpu_resident_producer(self.inputs[input].as_ref()).is_some()
    }

    fn searches_neighbors(&self) -> bool {
        self.spec.splittable_search().is_some()
    }

    fn source_changed(&self) -> Error {
        Error::new(
            ErrorCode::SourceChanged,
            S::TEXT.operations.execute,
            format!(
                "{}: a source file changed after the query was planned; run the query again, and first create the \
                 table again if objects under its prefix were overwritten",
                self.spec.operation_name()
            ),
        )
    }

    /// Whether the files of a child still have the identities of its plan. A
    /// child without such files has nothing that can change.
    async fn source_is_unchanged(
        &self,
        task_context: &TaskContext,
        input: usize,
        shard: Option<VectorSearchShard>,
    ) -> DataFusionResult<bool> {
        let runtime_env = task_context.runtime_env();
        let mut pending = vec![self.producer_of(input, shard).as_ref()];
        while let Some(plan) = pending.pop() {
            // A nested kNN call checks which sources it reads when a retained
            // index can answer without reading its dataset.
            if plan.downcast_ref::<CuvsAlgoExec>().is_some_and(CuvsAlgoExec::searches_neighbors) {
                continue;
            }
            if let Some(native) = plan.downcast_ref::<AlgeonNativeExec>()
                && !source_files_are_unchanged(native.native_plan(), &runtime_env).await?
            {
                return Ok(false);
            }
            if let Some(scan) = plan.downcast_ref::<DataSourceExec>()
                && !self.host_parquet_files.scan_is_unchanged(scan, &runtime_env).await?
            {
                return Ok(false);
            }
            pending.extend(plan.children().into_iter().map(AsRef::as_ref));
        }
        Ok(true)
    }

    /// The child at `input`, or its part at `shard` when it is split.
    fn producer_of(&self, input: usize, shard: Option<VectorSearchShard>) -> &Arc<dyn ExecutionPlan> {
        shard
            .and_then(|shard| self.dataset_shards.get(&input)?.shards.get(shard.position.index as usize))
            .map_or(&self.inputs[input], |part| &part.producer)
    }

    fn native_plan_of(&self, input: usize, shard: Option<VectorSearchShard>) -> Option<&QueryPlan> {
        self.producer_of(input, shard).downcast_ref::<AlgeonNativeExec>().map(AlgeonNativeExec::native_plan)
    }

    fn retained_index(
        &self,
        search: &IndexedSearch<'_>,
        shard: &DatasetShard,
    ) -> Result<Option<ResidentVectorIndexLease>> {
        let Ok(rowset) = &shard.rowset else {
            return Ok(None);
        };
        let key = self.index_key(search, rowset)?;
        search.cache.retain(&key).map_err(|error| relation_execution_error(&self.spec, error))
    }

    /// Memory of the vectors and identifiers of `rows` dataset rows.
    fn vectors_memory(&self, call: &CallExecution<'_>, exact: &ExactSearchCall, rows: u64) -> Result<VectorRowsMemory> {
        let Some(queries) = call.uploaded.handle(exact.queries_input) else {
            return Ok(VectorRowsMemory::without_vectors(0));
        };
        vector_rows_memory(call.context, queries, &exact.queries, &exact.neighbor_id_type, rows)
            .map_err(|error| relation_execution_error(&self.spec, error))
    }

    /// Memory of the dataset columns that the result repeats, for `rows` rows.
    /// The Parquet footers give the size of strings and lists.
    fn dataset_column_bytes(&self, index_call: &ResidentIndexCall, exact: &ExactSearchCall, rows: u64) -> u64 {
        index_call
            .dataset_columns
            .and_then(|columns| vector_dataset_column_bytes(self.native_plan_of(columns, None)?, rows))
            .unwrap_or_else(|| {
                let row_bytes = exact.passthrough_types.iter().filter_map(DataType::primitive_width).sum::<usize>();
                rows.saturating_mul(row_bytes as u64)
            })
    }

    /// Memory that the query can allocate beside the relations that it holds.
    fn free_query_memory(&self, call: &CallExecution<'_>) -> Result<u64> {
        let held_bytes = call
            .context
            .attempt_allocation_domain_usage()
            .map_err(|error| relation_execution_error(&self.spec, error))?
            .map_or(0, |usage| usage.current_bytes);
        Ok(call.context.device_budget_bytes().saturating_sub(held_bytes))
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
        // between two shards. The function does not compute with columns that
        // the result only repeats, so they add no input row.
        if inputs.iter().any(|input| Some(*input) != self.dataset_columns) {
            self.function_call.add_input_rows(self.uploaded.relation_rows - rows_before);
        }
        result
    }
}

impl<'a> DirectSearch<'a> {
    /// The exact search, when the filter left so few rows on the device that a
    /// new index over them is worth less.
    fn exact_for_few_rows(&self, call: &CallExecution<'_>) -> Option<&'a ExactSearchCall> {
        let filtered = self.filtered?;
        let rows = self.dataset_rows(call)?;
        let rule = filtered.build_params.exact_search_rule()?;
        filtered.exact.as_ref().filter(|_| rule.prefers_exact_search_over_new_index(rows))
    }

    /// Rows of the dataset argument on the device, when the call has a filter.
    fn dataset_rows(&self, call: &CallExecution<'_>) -> Option<u64> {
        let exact = self.exact.or_else(|| self.filtered?.exact.as_ref())?;
        call.uploaded.handle(exact.dataset_input).map(|dataset| dataset.num_rows() as u64)
    }

    /// What the index cache row says about the choice of `exact`.
    fn exact_search(&self, exact: Option<&ExactSearchCall>) -> Option<VectorExactSearch> {
        match exact {
            Some(_) => Some(VectorExactSearch::Used),
            None => self.filtered.and_then(|call| call.exact.as_ref()).map(|_| VectorExactSearch::ManyRows),
        }
    }
}

/// Whether a relation did not fit on the device.
fn exceeds_query_memory(error: &DataFusionError) -> bool {
    matches!(
        classify(error, FailedStatement::Other),
        ErrorCode::QueryMemoryLimitExceeded | ErrorCode::DeviceOutOfMemory | ErrorCode::DeviceAllocationFailed
    )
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
