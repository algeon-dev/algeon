//! Shared relation-function execution over DataFusion physical children.

use std::{collections::BTreeMap, sync::Arc};

use arrow::datatypes::SchemaRef;
use cudf::frame::dataframe::HostBatchCursorConfig;
use datafusion::{
    common::{DataFusionError, Result as DataFusionResult, tree_node::TreeNodeRecursion},
    execution::context::TaskContext,
    physical_expr::{EquivalenceProperties, LexOrdering, OrderingRequirements, Partitioning, PhysicalExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, Distribution, ExecutionPlan, InputDistributionRequirements, PlanProperties,
        SendableRecordBatchStream,
        execution_plan::{Boundedness, EmissionType},
        metrics::{ExecutionPlanMetricsSet, MetricsSet},
    },
};
use futures::future::BoxFuture;
use query_engine::exec::{
    output::{QueryExecutionOutcome, QueryOutput},
    preflight_query_plan,
};
use query_planning::{
    admission::AttemptCapabilityEvidence,
    error::QueryError,
    expr::Expr as NativeExpr,
    plan::{NodeId, PlanFingerprint, ProjectionOutput, QueryPlan, QueryPlanBuilder},
    source::{GpuResidentSource, SourceNode},
};
use query_runtime::runtime::{ExecutionCancellation, ExecutionContext, resident::GpuResultHandle};

use crate::{
    error::{DataFusionErrorExt, Error, ErrorCode, Result},
    native::PlannedHostParquetFiles,
    native_exec::{
        AlgeonNativeMetrics, GpuResidentProducer, GpuTableFunctionCall, NativeExecutionConfig,
        NativeExecutionMetricsCapture, NativeHostOutputCursor,
        admission::QueryAdmissionTicket,
        child_inputs::{
            DEFAULT_MULTI_CHILD_HOST_STAGING_BYTES, NativeChildBinding, NativeChildInputSpec, StagedNativeChildren,
            stage_native_children,
        },
        gpu_function_occurrence_from_task_context, gpu_resident_producer, native_host_output_stream,
        prepared_gpu_resident_producer_admission_tickets, producer_bound_capability_evidence, run_gpu_execution_task,
    },
};

mod neighbor_search;

use neighbor_search::{CallExecution, DatasetShards, RepeatedSearchMerge, index_call_host_plan};
pub(crate) use neighbor_search::{
    ExactSearchCall, FilteredIndexCall, IndexCallPlan, ResidentIndexCall, SplittableSearch,
};

#[derive(Debug, Clone, Copy)]
pub(crate) enum RelationFunctionSink {
    HostArrow,
    DeferredHostArrow,
    GpuResident,
}

pub struct RelationFunctionOperations {
    pub execute: &'static str,
    pub execute_gpu: &'static str,
    pub gpu_execution_pool: &'static str,
    pub host_batch_cursor: &'static str,
    pub preflight: &'static str,
    pub with_new_children: &'static str,
}

pub struct RelationFunctionMessages {
    pub preflight_failed: &'static str,
    pub staged_inputs_missing: &'static str,
    pub staged_inputs_poisoned: &'static str,
    pub staged_inputs_consumed: &'static str,
    pub execution_failed: &'static str,
    pub gpu_partition: &'static str,
    pub unexpected_host_result: &'static str,
    pub child_count: &'static str,
    pub host_partition: &'static str,
    pub gpu_pool_closed: &'static str,
    pub deferred_result: &'static str,
    pub cursor_failed: &'static str,
}

pub struct RelationFunctionText {
    pub operations: RelationFunctionOperations,
    pub messages: RelationFunctionMessages,
}

pub(crate) trait RelationFunctionSpec: Clone + std::fmt::Debug + Send + Sync + 'static {
    const EXEC_NAME: &'static str;
    const HOST_OUTPUT_MEMORY_CONSUMER: &'static str;
    fn operation_name(&self) -> &'static str;
    /// Number of relation arguments, which are the first children.
    fn binding_count(&self) -> usize;
    /// Number of children that the planner derived from the arguments and
    /// appended to them.
    fn derived_input_count(&self) -> usize {
        0
    }
    /// Returns this specification without the derived children that `inputs`, as
    /// lowered, do not support, and the positions of the remaining children.
    fn without_unusable_inputs(&self, _inputs: &[Arc<dyn ExecutionPlan>]) -> Option<(Self, Vec<usize>)> {
        None
    }
    /// Roles follow child order and contain one entry per child.
    fn roles(&self) -> Vec<&'static str>;
    /// Returns unique schema indices in ID, feature, and target order.
    ///
    /// `index` must name a child. A child schema that does not satisfy its
    /// binding contract returns an error.
    fn required_projection(&self, index: usize, schema: SchemaRef) -> Result<Vec<usize>>;
    /// Lowers the function over its relation arguments into a native plan with
    /// a host Arrow sink; every other sink is derived from that plan.
    fn lower(&self, bindings: &[NativeChildBinding], schema: SchemaRef) -> Result<QueryPlan>;
    /// The reusable index that this call builds over one of `inputs`, or
    /// `None` for a call that builds none.
    fn resident_index(
        &self,
        _inputs: &[Arc<dyn ExecutionPlan>],
        _output_schema: &SchemaRef,
    ) -> Option<ResidentIndexCall> {
        None
    }
    /// The nearest-neighbor call that this specification describes, or `None`
    /// for a function whose inputs are never split.
    fn splittable_search(&self) -> Option<SplittableSearch> {
        None
    }
    /// The input columns that the result repeats, as EXPLAIN shows them.
    fn passthrough_display(&self) -> Option<String> {
        None
    }
    fn feature_available(&self) -> bool;
    fn feature_disabled(&self) -> Error;
    fn invalid_child_count(&self) -> Error;
    const TEXT: RelationFunctionText;
}

/// A plan that execution can choose instead of the call as planned.
#[derive(Clone, Debug)]
struct AlternativePlan {
    host_plan: QueryPlan,
    inputs: Vec<usize>,
}

#[derive(Clone, Debug)]
/// Shared DataFusion execution wrapper specialized by cuVS and cuML call specifications.
///
/// It preserves validated input ordering, stages input relations, and executes
/// one native call under the attempt's admission authority. Specialized public
/// aliases provide the application-facing operation types.
pub struct RelationFunctionExec<S> {
    spec: S,
    inputs: Vec<Arc<dyn ExecutionPlan>>,
    input_names: Vec<String>,
    input_projections: Vec<Vec<usize>>,
    /// Declared order of each input relation. `row_ordinal` numbers input
    /// rows in arrival order, so DataFusion must deliver this order.
    input_orderings: Vec<Option<LexOrdering>>,
    output_schema: SchemaRef,
    native_host_plan: QueryPlan,
    alternatives: Vec<AlternativePlan>,
    host_parquet_files: PlannedHostParquetFiles,
    /// Shards of the dataset children that exceed one device matrix, by child
    /// position.
    dataset_shards: BTreeMap<usize, DatasetShards>,
    /// Merge of a search over a filtered dataset that ran again for some queries.
    repeated_search_merge: Option<RepeatedSearchMerge>,
    native_execution_config: NativeExecutionConfig,
    gpu_result_input_name: String,
    prepared_staged_inputs: Option<Arc<std::sync::Mutex<Option<StagedNativeChildren>>>>,
    metrics_capture: Option<NativeExecutionMetricsCapture>,
    metrics: ExecutionPlanMetricsSet,
    cache: Arc<PlanProperties>,
}

#[expect(private_bounds, reason = "the family spec uses crate-local lowering bindings")]
impl<S: RelationFunctionSpec> RelationFunctionExec<S> {
    pub(crate) fn try_new_with_names(
        spec: S,
        inputs: Vec<Arc<dyn ExecutionPlan>>,
        output_schema: SchemaRef,
        native_execution_config: NativeExecutionConfig,
        input_names: Vec<String>,
        input_orderings: Vec<Option<LexOrdering>>,
        gpu_result_input_name: String,
    ) -> DataFusionResult<Self> {
        if inputs.len() != spec.binding_count() + spec.derived_input_count()
            || input_names.len() != inputs.len()
            || input_orderings.len() != inputs.len()
        {
            return Err(spec.invalid_child_count().into());
        }
        let input_projections = inputs
            .iter()
            .enumerate()
            .map(|(index, input)| spec.required_projection(index, input.schema()))
            .collect::<Result<Vec<_>>>()?;
        let bindings = planned_bindings(&spec, &inputs, &input_names, &input_projections)?;
        let native_host_plan = spec.lower(&bindings[..spec.binding_count()], Arc::clone(&output_schema))?;
        preflight_query_plan(&native_host_plan).map_err(|error| {
            Error::from_native(S::TEXT.operations.preflight, S::TEXT.messages.preflight_failed, error)
        })?;
        let index_call = spec.resident_index(&inputs, &output_schema);
        let alternatives = index_call
            .iter()
            .flat_map(ResidentIndexCall::alternatives)
            .map(|plan| {
                let bindings = plan.inputs.iter().map(|input| bindings[*input].clone()).collect::<Vec<_>>();
                index_call_host_plan(&spec, &plan.spec, &bindings, &output_schema)
                    .map(|host_plan| AlternativePlan { host_plan, inputs: plan.inputs.clone() })
            })
            .collect::<Result<Vec<_>>>()?;
        let repeated_search_merge = match &index_call {
            Some(call) if call.exact.is_some() => {
                RepeatedSearchMerge::plan(&call.build_params, &gpu_result_input_name, &output_schema)?
            },
            _ => None,
        };
        let mut dataset_shards = BTreeMap::new();
        let mut host_parquet_files = PlannedHostParquetFiles::default();
        if let Some(search) = spec.splittable_search() {
            host_parquet_files = PlannedHostParquetFiles::capture(&inputs);
            for input in search.dataset_inputs {
                let shards = DatasetShards::plan(
                    inputs[input].as_ref(),
                    &search.params,
                    &gpu_result_input_name,
                    &output_schema,
                )?;
                dataset_shards.extend(shards.map(|shards| (input, shards)));
            }
            for (columns, dataset) in search.dataset_columns {
                let Some(shards) = dataset_shards.get(&dataset) else { continue };
                let shards = shards.of_columns(inputs[columns].as_ref(), inputs[dataset].as_ref(), &search.params)?;
                dataset_shards.extend(shards.map(|shards| (columns, shards)));
            }
        }
        let cache = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(Arc::clone(&output_schema)),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        let metrics_capture = native_execution_config.new_metrics_capture();
        Ok(Self {
            spec,
            inputs,
            input_names,
            input_projections,
            input_orderings,
            output_schema,
            native_host_plan,
            alternatives,
            host_parquet_files,
            dataset_shards,
            repeated_search_merge,
            native_execution_config,
            gpu_result_input_name,
            prepared_staged_inputs: None,
            metrics_capture,
            metrics: ExecutionPlanMetricsSet::new(),
            cache,
        })
    }

    pub(crate) fn spec(&self) -> &S {
        &self.spec
    }

    pub(crate) fn native_plan(&self) -> &QueryPlan {
        &self.native_host_plan
    }

    fn planned_inputs(&self) -> Vec<usize> {
        (0..self.spec.binding_count()).collect()
    }

    /// Host-staged children are uploaded inside this function's own scope, so
    /// only GPU-resident producer children contribute evidence and occurrences.
    /// Execution selects a plan after admission, so the evidence admits every
    /// alternative and the call itself. Readers take the last scope as the
    /// scope of the output.
    ///
    /// A plan over a split dataset has one scope per shard, because each scope
    /// names the producer of its inputs, and the scope of the merge.
    fn capability_evidence_for_sink(&self, sink: RelationFunctionSink) -> Result<AttemptCapabilityEvidence> {
        let bound = |plan: &QueryPlan, inputs: &[usize], part: Option<(usize, &Arc<dyn ExecutionPlan>)>| {
            let producer_inputs = inputs
                .iter()
                .map(|input| match part {
                    Some((dataset, producer)) if dataset == *input => (&self.input_names[*input], producer.as_ref()),
                    _ => (&self.input_names[*input], self.inputs[*input].as_ref()),
                })
                .filter(|(_, input)| gpu_resident_producer(*input).is_some())
                .map(|(input_name, input)| (input_name.clone(), input));
            producer_bound_capability_evidence(plan, producer_inputs)
        };
        let evidence = |host_plan: &QueryPlan, inputs: &[usize]| {
            let split = inputs.iter().find_map(|input| Some((*input, self.dataset_shards.get(input)?)));
            let Some((dataset_input, dataset)) = split else {
                return vec![bound(&plan_for_sink(host_plan, sink), inputs, None)];
            };
            let shard_plan = plan_for_sink(host_plan, RelationFunctionSink::GpuResident);
            dataset
                .shards
                .iter()
                .map(|shard| bound(&shard_plan, inputs, Some((dataset_input, &shard.producer))))
                .chain([Ok(AttemptCapabilityEvidence::for_query_plan(&plan_for_sink(&dataset.merge_plan, sink)))])
                .collect()
        };
        // Another plan can follow: the next shard, or the merge of a repeated search.
        let intermediate_searches = self
            .alternatives
            .iter()
            .filter(|_| !self.dataset_shards.is_empty() || self.repeated_search_merge.is_some())
            .map(|plan| bound(&plan_for_sink(&plan.host_plan, RelationFunctionSink::GpuResident), &plan.inputs, None));
        let repeated_search_merge = self
            .repeated_search_merge
            .iter()
            .map(|merge| Ok(AttemptCapabilityEvidence::for_query_plan(&plan_for_sink(&merge.plan, sink))));
        intermediate_searches
            .chain(repeated_search_merge)
            .chain(self.alternatives.iter().flat_map(|plan| evidence(&plan.host_plan, &plan.inputs)))
            .chain(evidence(&self.native_host_plan, &self.planned_inputs()))
            .collect::<std::result::Result<Vec<_>, _>>()
            .and_then(AttemptCapabilityEvidence::aggregate)
            .map_err(|error| {
                Error::from_native(
                    "algeon_datafusion.relation_function.admission_evidence",
                    "failed to derive capability evidence for a relation function and its GPU-resident inputs",
                    error,
                )
            })
    }

    fn child_specs(&self) -> Vec<NativeChildInputSpec> {
        self.inputs
            .iter()
            .zip(&self.input_names)
            .zip(&self.input_projections)
            .zip(self.spec.roles().iter())
            .map(|(((plan, input_name), projection), role)| NativeChildInputSpec {
                input_name: input_name.clone(),
                role,
                plan: Arc::clone(plan),
                projection: projection.clone(),
            })
            .collect()
    }

    fn reject_unavailable_execution(&self) -> Result<()> {
        if !self.spec.feature_available() {
            return Err(self.spec.feature_disabled());
        }
        Ok(())
    }

    fn take_prepared_staged_inputs(&self) -> Result<StagedNativeChildren> {
        let slot = self.prepared_staged_inputs.as_ref().ok_or_else(|| {
            Error::new(
                ErrorCode::InvalidExecutionPlan,
                S::TEXT.operations.execute_gpu,
                S::TEXT.messages.staged_inputs_missing,
            )
            .with_log_safe_fact("staged_input_state", "not_prepared")
        })?;
        slot.lock()
            .map_err(|_| {
                Error::new(
                    ErrorCode::InvalidExecutionPlan,
                    S::TEXT.operations.execute_gpu,
                    S::TEXT.messages.staged_inputs_poisoned,
                )
                .with_log_safe_fact("staged_input_state", "poisoned")
            })?
            .take()
            .ok_or_else(|| {
                Error::new(
                    ErrorCode::InvalidExecutionPlan,
                    S::TEXT.operations.execute_gpu,
                    S::TEXT.messages.staged_inputs_consumed,
                )
                .with_log_safe_fact("staged_input_state", "already_consumed")
            })
    }

    /// Prepares the inputs, and each shard of a split dataset, before the
    /// caller acquires the native context.
    async fn stage_inputs(
        &self,
        task_context: Arc<TaskContext>,
        cancellation: &ExecutionCancellation,
    ) -> DataFusionResult<StagedNativeChildren> {
        let read_context = task_context.as_ref();
        let mut staged = stage_native_children(
            self.child_specs(),
            Arc::clone(&task_context),
            cancellation,
            DEFAULT_MULTI_CHILD_HOST_STAGING_BYTES,
            move |input, read| self.check_host_read(read_context, input, read),
        )
        .await?;
        for (input, dataset) in &self.dataset_shards {
            staged.split(*input, dataset.producers(), &task_context).await?;
        }
        Ok(staged)
    }

    /// Children that every plan of this execution reads. Their producers run
    /// before the call starts, except those of a split dataset; what only some
    /// plans read is read inside the call.
    fn inputs_of_every_plan(
        &self,
        native_context: &ExecutionContext,
        index_call: Option<&ResidentIndexCall>,
    ) -> Vec<usize> {
        match index_call {
            Some(call) if call.uses_cache(native_context) => call.inputs_before_lookup(),
            _ => self.planned_inputs(),
        }
    }

    /// Runs the producer inputs that every plan reads, then this function's
    /// call. Its failures finish the call; on success the caller finishes it
    /// once it has finalized the outcome for its sink.
    async fn execute_staged(
        &self,
        native_context: &ExecutionContext,
        task_context: Arc<TaskContext>,
        mut staged: StagedNativeChildren,
        sink: RelationFunctionSink,
        metrics: &AlgeonNativeMetrics,
    ) -> DataFusionResult<(QueryExecutionOutcome, GpuTableFunctionCall)> {
        self.reject_unavailable_execution()?;
        let index_call = self.spec.resident_index(&self.inputs, &self.output_schema);
        let shared_inputs = self.inputs_of_every_plan(native_context, index_call.as_ref());
        let mut prepared = staged.execute_producers(&shared_inputs, native_context, &task_context).await;
        if let Err(error) = prepared {
            if is_source_change(&error) {
                return Err(error);
            }
            let inputs = shared_inputs
                .iter()
                .copied()
                .filter(|input| self.is_producer_input(*input))
                .map(|input| (input, None))
                .collect::<Vec<_>>();
            let error = self.read_error(&task_context, &inputs, error).await;
            if !is_source_change(&error) {
                return Err(error);
            }
            // The call ends like one that finds the change after its reads.
            prepared = Err(error);
        }
        let mut function_call =
            GpuTableFunctionCall::start(&self.native_execution_config, self.spec.operation_name(), metrics.clone());
        let result = match prepared {
            Ok(()) => {
                let index_call = index_call.as_ref();
                let mut execution =
                    CallExecution::new(native_context, task_context, staged, index_call, metrics, &mut function_call);
                self.search(&mut execution, index_call, sink).await
            },
            Err(error) => Err(error),
        };
        match result {
            Ok(outcome) => Ok((outcome, function_call)),
            Err(error) => {
                if is_source_change(&error) && index_call.is_some_and(|call| call.uses_cache(native_context)) {
                    let row = ResidentIndexCall::source_changed_row();
                    metrics.record_vector_index_cache_row(&row);
                    function_call.record_vector_index_lookups(&[row]);
                }
                function_call.finish(Err(&error));
                Err(error)
            },
        }
    }

    /// Plan-time index reuse as EXPLAIN shows it, with the condition under
    /// which a search over a filtered dataset compares all rows that pass.
    fn index_cache_display(&self, index_call: &ResidentIndexCall) -> String {
        let (index_cache, memory) = match index_call.dataset {
            Ok(_) => ("eligible".to_string(), " AND rows_fit_query_memory"),
            // The rows are on the device before the choice.
            Err(reason) => (format!("bypass({reason})"), ""),
        };
        match index_call.build_params.exact_search_rule().filter(|_| index_call.exact.is_some()) {
            Some(rule) => format!("{index_cache}, exact_search_if={rule}{memory}"),
            None => index_cache,
        }
    }

    /// Fields that EXPLAIN shows for some calls: repeated input columns, index
    /// reuse, and the number of shards of a split dataset.
    fn call_display(&self) -> Vec<(&'static str, String)> {
        let index_call = self.spec.resident_index(&self.inputs, &self.output_schema);
        let dataset = match &index_call {
            Some(call) if call.dataset.is_ok() => self.dataset_shards.get(&call.dataset_input),
            _ => self.planned_inputs().iter().find_map(|input| self.dataset_shards.get(input)),
        };
        self.spec
            .passthrough_display()
            .into_iter()
            .map(|columns| ("passthrough_columns", columns))
            .chain(index_call.iter().map(|call| ("index_cache", self.index_cache_display(call))))
            .chain(dataset.map(|dataset| ("dataset_shards", dataset.shards.len().to_string())))
            .collect()
    }

    async fn execute_gpu_result_with_context_impl(
        &self,
        native_context: &ExecutionContext,
        partition: usize,
        task_context: Arc<TaskContext>,
    ) -> DataFusionResult<(String, GpuResultHandle)> {
        if partition != 0 {
            return Err(Error::new(
                ErrorCode::InvalidExecutionPlan,
                S::TEXT.operations.execute_gpu,
                S::TEXT.messages.gpu_partition,
            )
            .with_fact("partition", partition)
            .into());
        }
        let staged = self.take_prepared_staged_inputs()?;
        let metrics = AlgeonNativeMetrics::new_with_capture(&self.metrics, partition, self.metrics_capture.clone());
        let _elapsed_compute = metrics.baseline.elapsed_compute().timer();
        let (outcome, call) = self
            .execute_staged(native_context, task_context, staged, RelationFunctionSink::GpuResident, &metrics)
            .await?;
        let handle = metrics
            .finalize_query_outcome(outcome)
            .map_err(|error| DataFusionError::from(relation_execution_error(&self.spec, error)))
            .and_then(|output| match output {
                QueryOutput::GpuResident(handle) => Ok(handle),
                _ => Err(Error::new(
                    ErrorCode::InvalidExecutionPlan,
                    S::TEXT.operations.execute_gpu,
                    S::TEXT.messages.unexpected_host_result,
                )
                .with_log_safe_fact("result_sink", "host_arrow")
                .into()),
            });
        call.finish(handle.as_ref().map(|handle| row_count(handle.num_rows())));
        Ok((self.gpu_result_input_name.clone(), handle?))
    }
}

fn is_source_change(error: &DataFusionError) -> bool {
    error.find_algeon_error().is_some_and(|error| error.code() == ErrorCode::SourceChanged)
}

fn row_count(rows: usize) -> u64 {
    u64::try_from(rows).unwrap_or(u64::MAX)
}

impl<S: RelationFunctionSpec> GpuResidentProducer for RelationFunctionExec<S> {
    fn gpu_result_input_name(&self) -> &str {
        &self.gpu_result_input_name
    }

    fn gpu_result_capability_evidence(&self) -> Result<AttemptCapabilityEvidence> {
        self.capability_evidence_for_sink(RelationFunctionSink::GpuResident)
    }

    fn host_result_capability_evidence(&self) -> Result<AttemptCapabilityEvidence> {
        self.capability_evidence_for_sink(RelationFunctionSink::HostArrow)
    }

    fn reusable_gpu_result_scope(&self) -> Result<Option<PlanFingerprint>> {
        Ok(Some(plan_for_sink(&self.native_host_plan, RelationFunctionSink::GpuResident).execution_fingerprint()))
    }

    fn alternative_gpu_result_scopes(&self) -> Vec<PlanFingerprint> {
        self.alternatives
            .iter()
            .map(|plan| &plan.host_plan)
            .chain(self.dataset_shards.values().map(|dataset| &dataset.merge_plan))
            .chain(self.repeated_search_merge.iter().map(|merge| &merge.plan))
            .map(|plan| plan_for_sink(plan, RelationFunctionSink::GpuResident).execution_fingerprint())
            .collect()
    }

    fn without_unusable_inputs(&self) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let Some((spec, inputs)) = self.spec.without_unusable_inputs(&self.inputs) else {
            return Ok(None);
        };
        let mut reduced = Self::try_new_with_names(
            spec,
            inputs.iter().map(|input| Arc::clone(&self.inputs[*input])).collect(),
            Arc::clone(&self.output_schema),
            self.native_execution_config.clone(),
            inputs.iter().map(|input| self.input_names[*input].clone()).collect(),
            inputs.iter().map(|input| self.input_orderings[*input].clone()).collect(),
            self.gpu_result_input_name.clone(),
        )
        .map_err(|error| {
            Error::new(
                ErrorCode::InvalidExecutionPlan,
                S::TEXT.operations.with_new_children,
                "a relation function does not plan without its derived inputs",
            )
            .with_source(error)
        })?;
        reduced.host_parquet_files.preserve(&self.host_parquet_files);
        Ok(Some(Arc::new(reduced)))
    }

    fn native_relation_input_names(&self) -> Option<&[String]> {
        Some(&self.input_names)
    }

    fn host_result_query_plan(&self) -> Result<Option<QueryPlan>> {
        Ok(Some(self.native_plan().clone()))
    }

    fn execution_metrics(&self) -> Option<&ExecutionPlanMetricsSet> {
        Some(&self.metrics)
    }

    fn prepared_admission_tickets(&self) -> Vec<Arc<QueryAdmissionTicket>> {
        let mut tickets = Vec::new();
        for input in &self.inputs {
            for ticket in prepared_gpu_resident_producer_admission_tickets(input.as_ref()) {
                if !tickets.iter().any(|existing| Arc::ptr_eq(existing, &ticket)) {
                    tickets.push(ticket);
                }
            }
        }
        tickets
    }

    fn prepare_execution_plan<'a>(
        &'a self,
        _plan: Arc<dyn ExecutionPlan>,
        task_context: Arc<TaskContext>,
    ) -> BoxFuture<'a, DataFusionResult<Arc<dyn ExecutionPlan>>> {
        Box::pin(async move {
            self.reject_unavailable_execution()?;
            let cancellation =
                self.native_execution_config.attempt_cancellation(&task_context, S::TEXT.operations.execute)?;
            let staged = self.stage_inputs(task_context, &cancellation).await?;
            let mut prepared = self.clone();
            prepared.prepared_staged_inputs = Some(Arc::new(std::sync::Mutex::new(Some(staged))));
            Ok(Arc::new(prepared) as Arc<dyn ExecutionPlan>)
        })
    }

    fn execute_gpu_result_with_context<'a>(
        &'a self,
        native_context: &'a ExecutionContext,
        partition: usize,
        task_context: Arc<TaskContext>,
    ) -> BoxFuture<'a, DataFusionResult<(String, GpuResultHandle)>> {
        Box::pin(
            async move { self.execute_gpu_result_with_context_impl(native_context, partition, task_context).await },
        )
    }
}

impl<S: RelationFunctionSpec> DisplayAs for RelationFunctionExec<S> {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let fields = self.call_display();
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(
                    f,
                    "{}: operation={}, input_count={}, input_boundary=gpu_resident_or_host_staged, output_boundary=device_resident_or_device_to_host, gpu_result_input={}",
                    S::EXEC_NAME,
                    self.spec.operation_name(),
                    self.inputs.len(),
                    self.gpu_result_input_name,
                )?;
                fields.iter().try_for_each(|(name, value)| write!(f, ", {name}={value}"))
            },
            DisplayFormatType::TreeRender => {
                writeln!(f, "operation={}", self.spec.operation_name())?;
                writeln!(f, "input_count={}", self.inputs.len())?;
                writeln!(f, "input_boundary=gpu_resident_or_host_staged")?;
                writeln!(f, "output_boundary=device_resident_or_device_to_host")?;
                writeln!(f, "gpu_result_input={}", self.gpu_result_input_name)?;
                fields.iter().try_for_each(|(name, value)| writeln!(f, "{name}={value}"))
            },
        }
    }
}

impl<S: RelationFunctionSpec> ExecutionPlan for RelationFunctionExec<S> {
    fn name(&self) -> &str {
        S::EXEC_NAME
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.cache
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        self.inputs.iter().collect()
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false; self.inputs.len()]
    }

    fn required_input_ordering(&self) -> Vec<Option<OrderingRequirements>> {
        self.input_orderings.iter().map(|ordering| ordering.clone().map(OrderingRequirements::from)).collect()
    }

    /// An ordered input must arrive as one partition to keep its order across
    /// partitions. Unordered inputs keep the partition-order concatenation of
    /// host staging, which is more stable than the completion-order interleave
    /// of a coalesce.
    fn input_distribution_requirements(&self) -> InputDistributionRequirements {
        InputDistributionRequirements::new(
            self.input_orderings
                .iter()
                .map(|ordering| match ordering {
                    Some(_) => Distribution::SinglePartition,
                    None => Distribution::UnspecifiedDistribution,
                })
                .collect(),
        )
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        if children.len() != self.inputs.len() {
            return Err(Error::new(
                ErrorCode::InvalidChildCount,
                S::TEXT.operations.with_new_children,
                S::TEXT.messages.child_count,
            )
            .with_fact("expected_child_count", self.inputs.len())
            .with_fact("actual_child_count", children.len())
            .into());
        }
        let mut rebuilt = Self::try_new_with_names(
            self.spec.clone(),
            children,
            Arc::clone(&self.output_schema),
            self.native_execution_config.clone(),
            self.input_names.clone(),
            self.input_orderings.clone(),
            self.gpu_result_input_name.clone(),
        )?;
        rebuilt.host_parquet_files.preserve(&self.host_parquet_files);
        Ok(Arc::new(rebuilt))
    }

    fn execute(&self, partition: usize, task_context: Arc<TaskContext>) -> DataFusionResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(Error::new(
                ErrorCode::InvalidExecutionPlan,
                S::TEXT.operations.execute,
                S::TEXT.messages.host_partition,
            )
            .with_fact("partition", partition)
            .into());
        }
        self.reject_unavailable_execution()?;

        let schema = Arc::clone(&self.output_schema);
        let output_schema = Arc::clone(&schema);
        let exec = self.clone();
        let execution_config = self.native_execution_config.clone();
        let account_memory_pool = execution_config.host_output_memory_pool_accounting();
        let metrics = AlgeonNativeMetrics::new_with_capture(&self.metrics, partition, self.metrics_capture.clone());
        let stream = native_host_output_stream(
            S::HOST_OUTPUT_MEMORY_CONSUMER,
            schema,
            Arc::clone(&task_context),
            account_memory_pool,
            async move {
                let cancellation = execution_config.attempt_cancellation(&task_context, S::TEXT.operations.execute)?;
                let staged = exec.stage_inputs(Arc::clone(&task_context), &cancellation).await?;
                let host_occurrence = match execution_config.query_admission_ticket_for_task_context(&task_context) {
                    Some(ticket) => {
                        let occurrence_id =
                            gpu_function_occurrence_from_task_context(&task_context, &exec.gpu_result_input_name)?
                                .unwrap_or_else(|| exec.gpu_result_input_name.clone());
                        ticket.begin_host_occurrence(
                            &task_context,
                            &occurrence_id,
                            &exec.gpu_result_input_name,
                            exec.native_plan(),
                        )?
                    },
                    None => None,
                };
                let context_lease = execution_config
                    .execution_context_async(Arc::clone(&task_context))
                    .await
                    .map_err(DataFusionError::from)?;
                let gpu_executor = context_lease.context().gpu_executor().map_err(|error| {
                    DataFusionError::from(Error::from_native(
                        S::TEXT.operations.gpu_execution_pool,
                        S::TEXT.messages.gpu_pool_closed,
                        error,
                    ))
                })?;
                let observation = context_lease.context().runtime_observation().clone();
                let cursor_executor = gpu_executor.clone();
                let cursor_observation = observation.clone();
                run_gpu_execution_task(
                    gpu_executor,
                    observation,
                    S::TEXT.operations.gpu_execution_pool,
                    move |gpu_stream_scope| async move {
                        let context = context_lease.context().with_runtime_gpu_stream_scope(gpu_stream_scope);
                        let execution_task_context =
                            context_lease.task_context().map(Arc::clone).unwrap_or_else(|| Arc::clone(&task_context));
                        let _elapsed_compute = metrics.baseline.elapsed_compute().timer();
                        let (outcome, call) = exec
                            .execute_staged(
                                &context,
                                execution_task_context,
                                staged,
                                RelationFunctionSink::DeferredHostArrow,
                                &metrics,
                            )
                            .await?;
                        let result = metrics
                            .finalize_query_outcome_for_deferred_host(outcome, context_lease)
                            .map_err(|error| DataFusionError::from(relation_execution_error(exec.spec(), error)))
                            .and_then(|(output, deferred_metrics)| match output {
                                QueryOutput::GpuResident(handle) => Ok((handle, deferred_metrics)),
                                _ => Err(Error::new(
                                    ErrorCode::InvalidExecutionPlan,
                                    S::TEXT.operations.execute,
                                    S::TEXT.messages.deferred_result,
                                )
                                .with_log_safe_fact("result_sink", "host_arrow")
                                .into()),
                            });
                        call.finish(result.as_ref().map(|(handle, _)| row_count(handle.num_rows())));
                        let (handle, deferred_metrics) = result?;
                        let cursor = handle
                            .into_host_batch_cursor_with_host_schema(
                                output_schema,
                                context.cancellation().clone(),
                                HostBatchCursorConfig::default(),
                            )
                            .map_err(|error| {
                                DataFusionError::from(Error::from_native(
                                    S::TEXT.operations.host_batch_cursor,
                                    S::TEXT.messages.cursor_failed,
                                    error,
                                ))
                            })?;
                        let cursor =
                            NativeHostOutputCursor::new(cursor, cursor_executor, cursor_observation, deferred_metrics);
                        if let Some(host_occurrence) = host_occurrence {
                            // The GPU result is now complete and owned by the
                            // host cursor. DataFusion may validly stop polling
                            // that cursor after LIMIT without invalidating the
                            // producer occurrence.
                            host_occurrence.complete();
                        }
                        Ok::<NativeHostOutputCursor, DataFusionError>(cursor)
                    },
                )
                .await
            },
        );
        Ok(stream)
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

fn planned_bindings<S: RelationFunctionSpec>(
    spec: &S,
    inputs: &[Arc<dyn ExecutionPlan>],
    input_names: &[String],
    input_projections: &[Vec<usize>],
) -> DataFusionResult<Vec<NativeChildBinding>> {
    inputs
        .iter()
        .zip(input_names)
        .zip(input_projections)
        .zip(spec.roles().iter())
        .map(|(((input, input_name), projection), role)| {
            if gpu_resident_producer(input.as_ref()).is_some() {
                return Ok(NativeChildBinding {
                    input_name: input_name.clone(),
                    role,
                    schema: input.schema(),
                    projection: projection.clone(),
                });
            }
            let schema = Arc::new(input.schema().project(projection).map_err(DataFusionError::from)?);
            Ok(NativeChildBinding {
                input_name: input_name.clone(),
                role,
                projection: (0..schema.fields().len()).collect(),
                schema,
            })
        })
        .collect()
}

fn plan_for_sink(host_plan: &QueryPlan, sink: RelationFunctionSink) -> QueryPlan {
    match sink {
        RelationFunctionSink::HostArrow => host_plan.clone(),
        RelationFunctionSink::DeferredHostArrow => host_plan.clone_with_deferred_host_materialization_sink(),
        RelationFunctionSink::GpuResident => host_plan.clone_with_gpu_resident_sink(),
    }
}

pub(crate) fn add_projected_relation_source(
    builder: &mut QueryPlanBuilder,
    child: &NativeChildBinding,
) -> std::result::Result<NodeId, QueryError> {
    let source = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new(
        child.input_name.clone(),
        Arc::clone(&child.schema),
    )));
    Ok(
        if child.projection.len() == child.schema.fields().len()
            && child.projection.iter().copied().eq(0..child.schema.fields().len())
        {
            source
        } else {
            let outputs = child
                .projection
                .iter()
                .map(|index| {
                    let field = child.schema.field(*index);
                    ProjectionOutput::new(NativeExpr::column(field.name()), field.as_ref().clone())
                })
                .collect();
            builder.add_projection(source, outputs)?
        },
    )
}

fn relation_execution_error<S: RelationFunctionSpec>(spec: &S, error: QueryError) -> Error {
    Error::from_native_with_blocking_diagnostics(
        S::TEXT.operations.execute,
        format!("{}: {}", spec.operation_name(), S::TEXT.messages.execution_failed),
        error,
    )
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::memory::MemorySourceConfig;

    use super::*;
    use crate::native_exec::SourceChunking;

    #[derive(Clone, Debug)]
    struct CountingSpec {
        lower_calls: Arc<AtomicUsize>,
    }

    impl RelationFunctionSpec for CountingSpec {
        const EXEC_NAME: &'static str = "CountingRelationFunctionExec";
        const HOST_OUTPUT_MEMORY_CONSUMER: &'static str = "CountingRelationFunctionExec[host-output-staging]";
        const TEXT: RelationFunctionText = RelationFunctionText {
            operations: RelationFunctionOperations {
                execute: "test.execute",
                execute_gpu: "test.execute_gpu",
                gpu_execution_pool: "test.gpu_execution_pool",
                host_batch_cursor: "test.host_batch_cursor",
                preflight: "test.preflight",
                with_new_children: "test.with_new_children",
            },
            messages: RelationFunctionMessages {
                preflight_failed: "preflight failed",
                staged_inputs_missing: "staged inputs missing",
                staged_inputs_poisoned: "staged inputs poisoned",
                staged_inputs_consumed: "staged inputs consumed",
                execution_failed: "execution failed",
                gpu_partition: "gpu partition",
                unexpected_host_result: "unexpected host result",
                child_count: "child count",
                host_partition: "host partition",
                gpu_pool_closed: "gpu pool closed",
                deferred_result: "deferred result",
                cursor_failed: "cursor failed",
            },
        };

        fn operation_name(&self) -> &'static str {
            "counting"
        }

        fn binding_count(&self) -> usize {
            1
        }

        fn roles(&self) -> Vec<&'static str> {
            vec!["input"]
        }

        fn required_projection(&self, _index: usize, schema: SchemaRef) -> Result<Vec<usize>> {
            Ok((0..schema.fields().len()).collect())
        }

        fn lower(&self, bindings: &[NativeChildBinding], schema: SchemaRef) -> Result<QueryPlan> {
            self.lower_calls.fetch_add(1, Ordering::SeqCst);
            let mut builder = QueryPlanBuilder::new();
            let root = add_projected_relation_source(&mut builder, &bindings[0]).unwrap();
            Ok(builder.finish_with_host_sink_schema(root, schema).unwrap())
        }

        fn feature_available(&self) -> bool {
            true
        }

        fn feature_disabled(&self) -> Error {
            Error::new(ErrorCode::Internal, "test.feature_disabled", "feature disabled")
        }

        fn invalid_child_count(&self) -> Error {
            Error::new(ErrorCode::Internal, "test.invalid_child_count", "invalid child count")
        }
    }

    #[test]
    fn planning_queries_reuse_the_lowered_host_plan() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let input = MemorySourceConfig::try_new_exec(&[vec![]], Arc::clone(&schema), None).expect("memory source");
        let lower_calls = Arc::new(AtomicUsize::new(0));
        let exec = RelationFunctionExec::try_new_with_names(
            CountingSpec { lower_calls: Arc::clone(&lower_calls) },
            vec![input as Arc<dyn ExecutionPlan>],
            Arc::clone(&schema),
            NativeExecutionConfig::new(
                SourceChunking::try_new(64 * 1024 * 1024, 2, 3, 1).expect("valid source chunking"),
            ),
            vec!["input".to_string()],
            vec![None],
            "counting_result".to_string(),
        )
        .expect("relation function exec");

        exec.gpu_result_capability_evidence().expect("GPU-result evidence");
        exec.host_result_capability_evidence().expect("host-result evidence");
        let host_plan = exec.host_result_query_plan().expect("host plan").expect("relation host plan");

        assert_eq!(&host_plan, exec.native_plan());
        assert_eq!(lower_calls.load(Ordering::SeqCst), 1);
    }
}
