//! GPU execution ownership for compiled native pipelines. The cases create a
//! process-owned GPU backend and drive the crate's compiled scheduler and
//! executors directly.

use std::{
    cell::RefCell,
    collections::BTreeSet,
    fs::{self, File},
    ops::Deref,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::{SystemTime, UNIX_EPOCH},
};

use arrow::{
    array::{Array, ArrayRef, Int32Array, Int64Array, StringArray},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use fixtures_parquet::*;
use fixtures_plans::*;
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};
use query_planning::{
    admission::{
        AdmittedPlan, AttemptCapabilityEvidence, CompiledBoundedPipelineSupport, admit,
        compiled_bounded_pipeline_support, compiled_bounded_query_plan_support,
    },
    capability::{JoinForm, JoinStrategy, Rejection},
    dynamic_filter::DynamicFilterProducer,
    error::{QueryErrorCode, Result},
    execution_contracts::SourceChunkPlanningMode,
    expr::{
        AggregateExpr, AggregateFunction, AggregateSpec, BinaryOp, CaseWhen, ColumnRef, Expr, GroupingSetsSpec,
        LimitSpec, LiteralValue, SortExpr, SortSpec,
    },
    mode::StatisticalAggregateExecutionMode,
    optimizer::{JoinBuildSideSelectionOptions, NativeOptimizerOptions, optimize_query_plan},
    pipeline::{
        AggregateInputHints, CompiledPipeline, JoinPlan, PipelineBarrier, PipelineBarrierId, PipelineBarrierKind,
        PipelineEdge, PipelineEdgeId, PipelineEdgeKind, PipelineTask, PipelineTaskId, PipelineTaskKind,
        ResidentDataForm, ResidentLifetime, ResidentResource, ResidentResourceId, ResourceSharing, SinkBoundary,
        SinkBoundaryKind, SourceOutput, SourceReadPlan, TaskPhysical, compile_pipeline,
    },
    plan::{
        JoinKey, JoinNullEquality, JoinOutputColumn, JoinSide, JoinSpec, JoinType, NodeId, PlanNode, ProjectionOutput,
        QueryPlan, QueryPlanBuilder, WindowFunction, WindowSpec,
    },
    policy::PlanningPolicy,
    source::{
        GpuResidentSource, LiteralBatchSource, LocalParquetFile, LocalParquetSource as NativeLocalParquetSource,
        PartitionColumn, SourceNode,
    },
};
use query_runtime::{
    attempt::{AttemptOwner, BeginAttemptRequest},
    metrics::QueryMetrics,
    observability::{AttemptDisposition, AttemptQueryId, RuntimeObservationConfig, RuntimeObservationHandle},
    runtime::{
        AdmittedQueryContext, ExecutionContext, GpuBackendConfig, GpuBackendCore, GpuBackendDeviceConfig,
        GpuBackendDeviceInstallationBounds, GpuBackendDeviceProfile, GpuMemoryOwnership, QueryAdmissionRequest,
        QueryExecutionConfig, QueryHandle, QueueBounds, resident::GpuResidentInputMap,
    },
};
use remaining_topologies::{
    AggregateOverJoinSubplanTopKVariant, ResidentGroupedAggregateInputPostJoinAggregateTopKVariant,
    aggregate_over_join_subplan_topk_plan_inner, resident_grouped_aggregate_input_post_join_aggregate_topk_plan_inner,
    resident_grouped_aggregate_subquery_filter_plan,
};

use super::{CompiledGpuTaskExecutor, CompiledPipelineScheduler};
use crate::{
    exec::{
        QueryExecutionRequest, admit_query_plan, execute_query_plan as execute_engine_query_plan,
        materialize_gpu_result_to_host,
        output::{QueryExecutionResult, QueryOutput},
    },
    rapids_backend::rapids_analysis_context,
};

fn bounded_pipeline_admission(plan: &QueryPlan) -> Result<Option<Arc<AdmittedPlan>>> {
    Ok(admit(
        plan,
        StatisticalAggregateExecutionMode::default(),
        PlanningPolicy::default(),
        rapids_analysis_context(PlanningPolicy::default()),
    )?
    .admission()
    .cloned())
}

fn bounded_pipeline_rejection_projection(plan: &QueryPlan) -> Result<Option<Rejection>> {
    Ok(admit(
        plan,
        StatisticalAggregateExecutionMode::default(),
        PlanningPolicy::default(),
        rapids_analysis_context(PlanningPolicy::default()),
    )?
    .rejection()
    .cloned())
}

fn projection_outputs(expressions: Vec<Expr>, schema: Arc<Schema>) -> Vec<ProjectionOutput> {
    assert_eq!(expressions.len(), schema.fields().len(), "projection outputs must match schema");
    expressions
        .into_iter()
        .zip(schema.fields().iter())
        .map(|(expr, field)| ProjectionOutput::new(expr, field.as_ref().clone()))
        .collect()
}

mod final_aggregate_fanout;
pub(in crate::exec::bounded) mod fixtures_parquet;
#[expect(dead_code, reason = "fixture constructors cover more plan shapes than these cases use")]
mod fixtures_plans;
mod gpu_execution;
mod join_cancellation;
mod lane_execution;
mod rank_bound_sort;
#[path = "../../../../tests/support/remaining_topologies.rs"]
// Shared with the CPU contract target; these cases call three constructors.
#[expect(dead_code, reason = "compiled scheduler cases use three constructors from the shared topology fixtures")]
mod remaining_topologies;
mod source_read_lease;

static PIPELINE_BACKEND: Mutex<Option<GpuBackendCore>> = Mutex::new(None);

fn build_suite_backend() -> Result<GpuBackendCore> {
    let policy = QueryExecutionConfig {
        max_source_chunk_bytes: 1024 * 1024,
        max_row_groups_per_chunk: 1,
        max_retry_attempts: 1,
        min_retry_chunk_row_groups: 1,
        // Throughput planning would coalesce the fixtures' row groups into one
        // chunk; these cases exercise multi-chunk streaming.
        source_chunk_planning_mode: SourceChunkPlanningMode::Conservative,
        ..QueryExecutionConfig::default()
    };
    // One backend owns the suite; each exact-plan context acquires its own handle.
    // The suite runs one query at a time while allowing four source work
    // lanes within that attempt.
    let device = GpuBackendDeviceConfig::new(
        GpuBackendDeviceProfile::new(0)
            .with_max_active_attempts(1)
            .with_source_work_per_attempt(4)
            .with_installation_bounds(GpuBackendDeviceInstallationBounds::new(5, 2, 1)),
        GpuMemoryOwnership::WholeDeviceExclusive,
    );
    GpuBackendCore::new(
        GpuBackendConfig::new(vec![device], policy, QueueBounds::default()).validate().expect("valid backend config"),
    )
}

fn ensure_suite_backend(backend: &mut Option<GpuBackendCore>) -> Result<()> {
    if backend.is_none() {
        *backend = Some(build_suite_backend()?);
    }
    Ok(())
}

// The shared execution cases spell their suite request as
// `suite_backend::Runtime::new()`. In this integration target that name intentionally
// resolves to an inert request token. It serializes backend ownership for the
// whole test and can only create contexts through the public backend/session
// route below; it never constructs or exposes a raw cuDF runtime.
mod suite_backend {
    use super::*;

    pub(super) struct Runtime {
        backend: RefCell<MutexGuard<'static, Option<GpuBackendCore>>>,
    }

    impl Runtime {
        pub(super) fn new() -> std::result::Result<Self, String> {
            let backend = PIPELINE_BACKEND.lock().unwrap_or_else(PoisonError::into_inner);
            Ok(Self { backend: RefCell::new(backend) })
        }

        pub(super) fn acquire_context_for_plan(self: &Arc<Self>, plan: &QueryPlan) -> Result<PipelineTestContext> {
            admit_query_plan(plan, StatisticalAggregateExecutionMode::default(), PlanningPolicy::default())?;
            let evidence = AttemptCapabilityEvidence::for_query_plan(plan);
            self.acquire_context_with_evidence_items([evidence])
        }

        pub(super) fn acquire_context_for_plan_with_observation(
            self: &Arc<Self>,
            plan: &QueryPlan,
            observation: RuntimeObservationConfig,
        ) -> Result<(PipelineTestContext, RuntimeObservationHandle)> {
            admit_query_plan(plan, StatisticalAggregateExecutionMode::default(), PlanningPolicy::default())?;
            let evidence = AttemptCapabilityEvidence::for_query_plan(plan);
            let mut backend = self.backend.borrow_mut();
            ensure_suite_backend(&mut backend)?;
            let session = backend.as_ref().expect("suite backend is installed").session_capability();
            let attempt = session
                .begin_attempt(BeginAttemptRequest {
                    query_id: Some(AttemptQueryId::new("observed-compiled-pipeline").expect("valid attempt query id")),
                    observation,
                    ..BeginAttemptRequest::default()
                })?
                .owner;
            attempt.handle().set_disposition(AttemptDisposition::Native).expect("a new attempt accepts a disposition");
            let binding = attempt.admission_binding();
            let observation = binding.observation_handle();
            let handle = session.admit_query_with_request(
                QueryAdmissionRequest::new(binding).with_query_plan_capability_evidence(evidence),
            )?;
            let context = handle.acquire_context()?;
            Ok((
                PipelineTestContext { context, _handle: handle, _attempt: Some(attempt), _request: Arc::clone(self) },
                observation,
            ))
        }

        pub(super) fn acquire_context_for_compiled_executor_test(
            self: &Arc<Self>,
            plan: &QueryPlan,
        ) -> Result<PipelineTestContext> {
            let evidence = AttemptCapabilityEvidence::for_query_plan(plan);
            self.acquire_context_with_evidence_items([evidence])
        }

        pub(super) fn acquire_capped_context_for_compiled_executor_test(
            self: &Arc<Self>,
            plan: &QueryPlan,
            query_cap_bytes: u64,
        ) -> Result<PipelineTestContext> {
            let evidence = AttemptCapabilityEvidence::for_query_plan(plan);
            self.acquire_context_with_request(
                QueryAdmissionRequest::test_attempt()
                    .with_query_plan_capability_evidence(evidence)
                    .with_query_cap_bytes(query_cap_bytes),
            )
        }

        pub(super) fn acquire_context_with_evidence_items(
            self: &Arc<Self>,
            evidence_items: impl IntoIterator<Item = AttemptCapabilityEvidence>,
        ) -> Result<PipelineTestContext> {
            let evidence = AttemptCapabilityEvidence::aggregate(evidence_items)?;
            self.acquire_context_with_request(
                QueryAdmissionRequest::test_attempt().with_query_plan_capability_evidence(evidence),
            )
        }

        fn acquire_context_with_request(
            self: &Arc<Self>,
            request: QueryAdmissionRequest,
        ) -> Result<PipelineTestContext> {
            let mut backend = self.backend.borrow_mut();
            ensure_suite_backend(&mut backend)?;
            let handle = backend
                .as_ref()
                .expect("suite backend is installed")
                .session_capability()
                .admit_query_with_request(request)?;
            let context = handle.acquire_context()?;
            Ok(PipelineTestContext { context, _handle: handle, _attempt: None, _request: Arc::clone(self) })
        }
    }
}

struct PipelineTestContext {
    context: AdmittedQueryContext,
    _handle: QueryHandle,
    // Declared after `_handle`: dropping the owner commits `Dropped` and releases the grant.
    _attempt: Option<AttemptOwner>,
    _request: Arc<suite_backend::Runtime>,
}

impl Deref for PipelineTestContext {
    type Target = ExecutionContext;

    fn deref(&self) -> &Self::Target {
        self.context.context()
    }
}

fn execute_query_plan(context: &PipelineTestContext, plan: &QueryPlan) -> Result<QueryExecutionResult> {
    let execution_context = context.context.context();
    let admitted = admit_query_plan(
        plan,
        execution_context.statistical_aggregate_execution_mode(),
        execution_context.planning_policy(),
    )?;
    let outcome = execute_engine_query_plan(execution_context, QueryExecutionRequest::admitted(&admitted));
    let (result, metrics, _observation) = outcome.into_parts();
    result.map(|output| QueryExecutionResult::new(output, metrics.snapshot()))
}

fn execute_query_plan_with_gpu_inputs(
    context: &PipelineTestContext,
    plan: &QueryPlan,
    gpu_inputs: &GpuResidentInputMap,
) -> Result<QueryExecutionResult> {
    let execution_context = context.context.context();
    let admitted = admit_query_plan(
        plan,
        execution_context.statistical_aggregate_execution_mode(),
        execution_context.planning_policy(),
    )?;
    let outcome = execute_engine_query_plan(
        execution_context,
        QueryExecutionRequest::admitted(&admitted).with_gpu_inputs(gpu_inputs),
    );
    let (result, metrics, _observation) = outcome.into_parts();
    result.map(|output| QueryExecutionResult::new(output, metrics.snapshot()))
}

type Int32Triple = (Option<i32>, Option<i32>, Option<i32>);
type Int32Quad = (Option<i32>, Option<i32>, Option<i32>, Option<i32>);

fn int32_values(batch: &RecordBatch, column: usize) -> Vec<Option<i32>> {
    let array = batch.column(column).as_any().downcast_ref::<Int32Array>().unwrap();
    (0..array.len()).map(|index| if array.is_null(index) { None } else { Some(array.value(index)) }).collect()
}

fn int64_values(batch: &RecordBatch, column: usize) -> Vec<Option<i64>> {
    let array = batch.column(column).as_any().downcast_ref::<Int64Array>().unwrap();
    (0..array.len()).map(|index| if array.is_null(index) { None } else { Some(array.value(index)) }).collect()
}

fn int32_int64_pairs_sorted(
    batch: &RecordBatch,
    left_column: usize,
    right_column: usize,
) -> Vec<(Option<i32>, Option<i64>)> {
    let mut pairs =
        int32_values(batch, left_column).into_iter().zip(int64_values(batch, right_column)).collect::<Vec<_>>();
    pairs.sort();
    pairs
}

fn string_int64_pairs_sorted(
    batch: &RecordBatch,
    left_column: usize,
    right_column: usize,
) -> Vec<(Option<String>, Option<i64>)> {
    let array = batch.column(left_column).as_any().downcast_ref::<StringArray>().unwrap();
    let left = (0..array.len())
        .map(|index| if array.is_null(index) { None } else { Some(array.value(index).to_string()) })
        .collect::<Vec<_>>();
    let mut pairs = left.into_iter().zip(int64_values(batch, right_column)).collect::<Vec<_>>();
    pairs.sort();
    pairs
}

fn int32_triples_sorted(
    batch: &RecordBatch,
    first_column: usize,
    second_column: usize,
    third_column: usize,
) -> Vec<Int32Triple> {
    let mut rows = int32_values(batch, first_column)
        .into_iter()
        .zip(int32_values(batch, second_column))
        .zip(int32_values(batch, third_column))
        .map(|((first, second), third)| (first, second, third))
        .collect::<Vec<_>>();
    rows.sort();
    rows
}

fn int32_quads_sorted(
    batch: &RecordBatch,
    first_column: usize,
    second_column: usize,
    third_column: usize,
    fourth_column: usize,
) -> Vec<Int32Quad> {
    let mut rows = int32_values(batch, first_column)
        .into_iter()
        .zip(int32_values(batch, second_column))
        .zip(int32_values(batch, third_column))
        .zip(int32_values(batch, fourth_column))
        .map(|(((first, second), third), fourth)| (first, second, third, fourth))
        .collect::<Vec<_>>();
    rows.sort();
    rows
}

fn assert_task_kind_count(pipeline: &CompiledPipeline, kind: PipelineTaskKind, expected: usize) {
    assert_eq!(
        pipeline.tasks().iter().filter(|task| task.kind() == kind).count(),
        expected,
        "unexpected count for {kind:?} tasks"
    );
}

// The request holds the suite backend's lock guard, so it stays on the test
// thread; the `Arc` only lets that thread's contexts keep it alive.
#[expect(clippy::arc_with_non_send_sync, reason = "the suite request never leaves its test thread")]
fn shared_runtime(runtime: suite_backend::Runtime) -> Arc<suite_backend::Runtime> {
    Arc::new(runtime)
}

fn bounded_context(runtime: Arc<suite_backend::Runtime>, plan: &QueryPlan) -> PipelineTestContext {
    runtime.acquire_context_for_plan(plan).unwrap()
}

fn bounded_observed_context(
    runtime: Arc<suite_backend::Runtime>,
    plan: &QueryPlan,
) -> (PipelineTestContext, RuntimeObservationHandle) {
    runtime.acquire_context_for_plan_with_observation(plan, RuntimeObservationConfig::native_execution()).unwrap()
}

fn compiled_executor_context(runtime: Arc<suite_backend::Runtime>, plan: &QueryPlan) -> PipelineTestContext {
    runtime.acquire_context_for_compiled_executor_test(plan).unwrap()
}

fn capped_compiled_executor_context(
    runtime: Arc<suite_backend::Runtime>,
    plan: &QueryPlan,
    query_cap_bytes: u64,
) -> PipelineTestContext {
    runtime.acquire_capped_context_for_compiled_executor_test(plan, query_cap_bytes).unwrap()
}

fn bounded_context_for_evidence_items(
    runtime: Arc<suite_backend::Runtime>,
    evidence_items: impl IntoIterator<Item = AttemptCapabilityEvidence>,
) -> PipelineTestContext {
    runtime.acquire_context_with_evidence_items(evidence_items).unwrap()
}

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("{prefix}-{}-{nonce}", std::process::id()));
    fs::create_dir_all(&path).unwrap();
    path
}

#[test]
fn compiled_case_panic_releases_its_attempt_without_poisoning_the_next_case() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int32Array::from(vec![1]))]).unwrap();
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(schema, vec![batch])));
    let plan = builder.finish_with_host_sink(source).unwrap();
    let panic = catch_unwind(AssertUnwindSafe(|| {
        let runtime = shared_runtime(suite_backend::Runtime::new().unwrap());
        let _context = bounded_context(runtime, &plan);
        panic!("case panic after acquiring the single attempt slot");
    }));
    assert!(panic.is_err());

    let runtime = shared_runtime(suite_backend::Runtime::new().expect("the next case recovers the suite lock"));
    let context = bounded_context(runtime, &plan);
    let result = execute_query_plan(&context, &plan).expect("the next case executes on the same healthy backend");
    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize the next case output");
    };
    assert_eq!(int32_values(batch, 0), vec![Some(1)]);
    let usage = context.attempt_allocation_domain_usage().unwrap().unwrap();
    assert_eq!(usage.current_bytes, 0, "the next attempt releases its GPU state");
    assert_eq!(usage.current_allocations, 0);
}
