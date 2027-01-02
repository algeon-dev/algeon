//! Resident chunk-lane execution and source-work ownership regressions.
//!
//! These cases own the whole device while native event and stream hooks are
//! active; the `gpu_exclusive` module name selects the exclusive nextest lane.

use std::{
    cell::RefCell,
    collections::HashMap,
    fs::File,
    panic::resume_unwind,
    path::{Path, PathBuf},
    sync::{Arc, Barrier, Condvar, Mutex, MutexGuard, mpsc},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use arrow::{
    array::{Array, ArrayRef, Int32Array, Int64Array},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use cudf::{
    DataFrame, Runtime, Series,
    testing::{
        device_copy::device_to_device_copy_count_for_test,
        event::{EventSynchronizeFault, event_synchronize_count_for_test, reset_event_observation_for_test},
        memory::PhysicalAllocationFault,
        stream::StreamSynchronizeBlock,
        stream_gate::HeldStream,
        stream_submissions::{self, StreamSubmission, StreamSubmissionKind},
    },
};
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};
use query_planning::{
    admission::{AttemptCapabilityEvidence, admit},
    capability::JoinStrategy,
    chunk::{SourceChunk, SourceChunkBatch, plan_source_chunk_batches},
    error::{QueryError, QueryErrorCode, Result},
    execution_contracts::SourceChunkPlanningMode,
    expr::{AggregateExpr, AggregateFunction, AggregateSpec, BinaryOp, ColumnRef, Expr, LimitSpec, LiteralValue},
    mode::StatisticalAggregateExecutionMode,
    pipeline::{CompiledPipeline, PipelineTaskKind, ResidentDataForm},
    plan::{
        FilterNode, JoinKey, JoinNode, JoinOutputColumn, JoinSide, JoinSpec, JoinType, NodeId, ProjectionOutput,
        QueryPlan, QueryPlanBuilder,
    },
    policy::PlanningPolicy,
    source::{GpuResidentSource, LiteralBatchSource, LocalParquetFile, LocalParquetSource, SourceNode},
};
use query_runtime::{
    attempt::{AttemptOwner, BeginAttemptRequest},
    metrics::QueryMetrics,
    native_error::cudf_query_error,
    observability::{
        AttemptCleanupDisposition, AttemptDisposition, AttemptOutcome, AttemptQueryId, PlanExecutionId,
        RuntimeObservationConfig, RuntimeObservationOwner, RuntimeObservationPayload, RuntimePlanExecutionLifecycle,
        RuntimeTaskId, RuntimeTimelineEvent, RuntimeWorkerId, StreamLeaseLifecycleState,
    },
    runtime::{
        AdmittedQueryContext, AttemptBatchUsage, ExecutionCancellation, ExecutionContext, GpuBackendConfig,
        GpuBackendCore, GpuBackendDeviceConfig, GpuBackendDeviceInstallationBounds, GpuBackendDeviceProfile,
        GpuBackendSession, GpuExecutionJobKind, GpuMemoryOwnership, NextUse, PoolBlockingWork, QueryAdmissionRequest,
        QueryExecutionConfig, QueryHandle, QueueBounds, Spare,
        resident::{GpuResidentInputMap, GpuResultHandle},
    },
};
use tokio::runtime::Builder as TokioRuntimeBuilder;

use super::{
    AggregateLaneDispatch, LaneDispatchSupport, LaneHandoff, LaneOutput, SharedReadWork, SharedReads,
    run_resident_lane_borrow,
};
use crate::{
    exec::{
        ExecutionMetrics, QueryExecutionRequest, admit_query_plan,
        bounded::{
            BoundedExecutionAttempt, BoundedJoinBuildInputStream, BoundedJoinBuildStreamOutcome, GpuDataFrame,
            JoinBuildInputMode, JoinOutputConsumer, ResidentGpuFrame,
            compiled::{CompiledGpuTaskExecutor, CompiledPipelineScheduler, ResidentFrameStreamPayload},
            consume_bounded_join_build_input_stream, execute_bounded_compiled_join_build_from_resident_frame,
            execute_bounded_compiled_join_materialize, execute_bounded_compiled_join_probe_from_frame_stream,
            execute_bounded_gpu_resident_source,
        },
        execute_query_plan, materialize_gpu_result_to_host,
        output::QueryOutput,
        retry::run_step,
    },
    rapids_backend::rapids_analysis_context,
};

/// What a lane backend is built for.
#[derive(Clone, Copy, PartialEq, Eq)]
struct LaneBackendShape {
    lanes: usize,
    /// Host memory the stored batches of one attempt may take. Zero keeps them on the device.
    host_spill_limit_bytes: u64,
}

/// The installed backend with the shape it was built for.
static LANE_BACKEND: Mutex<Option<(LaneBackendShape, GpuBackendCore)>> = Mutex::new(None);

fn build_lane_backend(shape: LaneBackendShape) -> Result<GpuBackendCore> {
    let LaneBackendShape { lanes, host_spill_limit_bytes } = shape;
    let policy = QueryExecutionConfig {
        max_source_chunk_bytes: 1024 * 1024,
        max_row_groups_per_chunk: 1,
        max_retry_attempts: 1,
        min_retry_chunk_row_groups: 1,
        // Lane tests need one chunk per row group to give each lane work.
        source_chunk_planning_mode: SourceChunkPlanningMode::Conservative,
        ..QueryExecutionConfig::default()
    };
    // One fork per lane backs that many execution lanes; one execution worker
    // per lane, beside the worker reserved for lifecycle jobs, lets all lanes
    // run at once, each on its own worker.
    let device = GpuBackendDeviceConfig::new(
        GpuBackendDeviceProfile::new(0)
            .with_max_active_attempts(1)
            .with_installation_bounds(GpuBackendDeviceInstallationBounds::new(lanes + 2, lanes + 1, 2))
            .with_source_work_per_attempt(lanes)
            .with_host_spill_limit_bytes(host_spill_limit_bytes),
        GpuMemoryOwnership::WholeDeviceExclusive,
    );
    GpuBackendCore::new(
        GpuBackendConfig::new(vec![device], policy, QueueBounds::default()).validate().expect("valid backend config"),
    )
}

fn ensure_lane_backend(
    backend: &mut Option<(LaneBackendShape, GpuBackendCore)>,
    shape: LaneBackendShape,
) -> Result<&GpuBackendCore> {
    if let Some((_, previous)) = backend.take_if(|(installed, _)| *installed != shape) {
        // A backend owns the whole device until its close completes, and a
        // drop only signals that close.
        previous.close_and_wait(Duration::from_secs(30))?;
    }
    if backend.is_none() {
        *backend = Some((shape, build_lane_backend(shape)?));
    }
    Ok(&backend.as_ref().expect("lane backend is installed").1)
}

struct LaneBackendGuard {
    backend: RefCell<MutexGuard<'static, Option<(LaneBackendShape, GpuBackendCore)>>>,
    shape: LaneBackendShape,
}

impl LaneBackendGuard {
    fn acquire() -> Result<Self> {
        Self::acquire_with_lanes(2)
    }

    fn acquire_with_lanes(lanes: usize) -> Result<Self> {
        Self::acquire_with_shape(LaneBackendShape { lanes, host_spill_limit_bytes: 0 })
    }

    fn acquire_with_shape(shape: LaneBackendShape) -> Result<Self> {
        let backend = LANE_BACKEND.lock().expect("lane backend lock is not poisoned");
        Ok(Self { backend: RefCell::new(backend), shape })
    }

    fn admit(&self, plan: &QueryPlan, cap_bytes: Option<u64>) -> Result<LaneTestContext> {
        self.admit_with_cancellation(plan, cap_bytes, ExecutionCancellation::new())
    }

    /// Admits `plan` and acquires its root context with `cancellation`, so a
    /// test can bound the run with a deadline.
    fn admit_with_cancellation(
        &self,
        plan: &QueryPlan,
        cap_bytes: Option<u64>,
        cancellation: ExecutionCancellation,
    ) -> Result<LaneTestContext> {
        admit_query_plan(plan, StatisticalAggregateExecutionMode::default(), PlanningPolicy::default())?;
        let evidence = AttemptCapabilityEvidence::for_query_plan(plan);
        let mut backend = self.backend.borrow_mut();
        let backend = ensure_lane_backend(&mut backend, self.shape)?;
        let mut request = QueryAdmissionRequest::test_attempt().with_query_plan_capability_evidence(evidence);
        if let Some(cap) = cap_bytes {
            request = request.with_query_cap_bytes(cap);
        }
        let handle = backend.session_capability().admit_query_with_request(request)?;
        let context = handle.acquire_context_with_cancellation(cancellation)?;
        Ok(LaneTestContext { context, _handle: handle, _attempt: None })
    }

    /// Admits `plan` under an attempt identified as `query_id`, so a test's own
    /// observation scope for that query id applies to the admitted context.
    fn admit_as(&self, plan: &QueryPlan, query_id: &str) -> Result<LaneTestContext> {
        admit_query_plan(plan, StatisticalAggregateExecutionMode::default(), PlanningPolicy::default())?;
        let evidence = AttemptCapabilityEvidence::for_query_plan(plan);
        let mut backend = self.backend.borrow_mut();
        let session = ensure_lane_backend(&mut backend, self.shape)?.session_capability();
        let attempt = session
            .begin_attempt(BeginAttemptRequest {
                query_id: Some(AttemptQueryId::new(query_id)?),
                ..BeginAttemptRequest::default()
            })?
            .owner;
        attempt.handle().set_disposition(AttemptDisposition::Native).expect("a new attempt accepts a disposition");
        let request =
            QueryAdmissionRequest::new(attempt.admission_binding()).with_query_plan_capability_evidence(evidence);
        let handle = session.admit_query_with_request(request)?;
        let context = handle.acquire_context()?;
        Ok(LaneTestContext { context, _handle: handle, _attempt: Some(attempt) })
    }
}

struct LaneTestContext {
    context: AdmittedQueryContext,
    _handle: QueryHandle,
    _attempt: Option<AttemptOwner>,
}

fn int32_values(batch: &RecordBatch, column: usize) -> Vec<Option<i32>> {
    let array = batch.column(column).as_any().downcast_ref::<Int32Array>().unwrap();
    (0..array.len()).map(|index| if array.is_null(index) { None } else { Some(array.value(index)) }).collect()
}

fn int64_values(batch: &RecordBatch, column: usize) -> Vec<Option<i64>> {
    let array = batch.column(column).as_any().downcast_ref::<Int64Array>().unwrap();
    (0..array.len()).map(|index| if array.is_null(index) { None } else { Some(array.value(index)) }).collect()
}

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("{prefix}-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn write_key_value_parquet(path: &Path, keys: &[i32], values: &[i64]) {
    assert_eq!(keys.len(), values.len());
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(keys.to_vec())), Arc::new(Int64Array::from(values.to_vec()))],
    )
    .unwrap();
    let file = File::create(path).unwrap();
    let props = WriterProperties::builder().set_max_row_group_row_count(Some(2)).build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

/// Splits this run's acquired stream leases into lane leases (acquired with
/// no source worker in scope) and nested source-worker leases.
fn count_acquired_stream_leases(events: &[RuntimeTimelineEvent]) -> (usize, usize) {
    let mut lane_leases = 0usize;
    let mut source_worker_leases = 0usize;
    for event in events {
        if let RuntimeObservationPayload::StreamLease(lease) = &event.payload
            && matches!(lease.lifecycle, StreamLeaseLifecycleState::Acquired { .. })
        {
            if lease.scope.source_worker_id.is_some() {
                source_worker_leases += 1;
            } else {
                lane_leases += 1;
            }
        }
    }
    (lane_leases, source_worker_leases)
}

/// Writes one branch as several row groups of `rows_per_row_group` rows each,
/// so chunk planning emits one chunk per row group and each chunk is large
/// enough that generic source batching cannot merge them.
fn write_row_grouped_key_value_parquet(path: &Path, keys: &[i32], values: &[i64], rows_per_row_group: usize) {
    assert_eq!(keys.len(), values.len());
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(keys.to_vec())), Arc::new(Int64Array::from(values.to_vec()))],
    )
    .unwrap();
    let file = File::create(path).unwrap();
    let props = WriterProperties::builder().set_max_row_group_row_count(Some(rows_per_row_group)).build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn literal_union_plan() -> QueryPlan {
    let schema = Arc::new(Schema::new(vec![Field::new("order_key", DataType::Int32, false)]));
    let left_batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef])
            .expect("left literal batch");
    let right_batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int32Array::from(vec![3])) as ArrayRef])
        .expect("right literal batch");
    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(Arc::clone(&schema), vec![left_batch])));
    let left = builder
        .add_projection(
            left,
            vec![ProjectionOutput::new(Expr::column("order_key"), Field::new("order_key", DataType::Int32, false))],
        )
        .unwrap();
    let right =
        builder.add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(Arc::clone(&schema), vec![right_batch])));
    let right = builder
        .add_projection(
            right,
            vec![ProjectionOutput::new(Expr::column("order_key"), Field::new("order_key", DataType::Int32, false))],
        )
        .unwrap();
    let union = builder.add_union(vec![left, right], Arc::clone(&schema)).unwrap();
    builder.finish_with_host_sink(union).unwrap()
}

fn parquet_union_plan(left_path: &Path, right_path: &Path, schema: &Arc<Schema>) -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let left = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::new(
        left_path,
        Arc::clone(schema),
        vec!["k".into(), "v".into()],
    )));
    let left = builder
        .add_projection(
            left,
            vec![
                ProjectionOutput::new(Expr::column("k"), Field::new("k", DataType::Int32, false)),
                ProjectionOutput::new(Expr::column("v"), Field::new("v", DataType::Int64, true)),
            ],
        )
        .unwrap();
    let right = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::new(
        right_path,
        Arc::clone(schema),
        vec!["k".into(), "v".into()],
    )));
    let right = builder
        .add_projection(
            right,
            vec![
                ProjectionOutput::new(Expr::column("k"), Field::new("k", DataType::Int32, false)),
                ProjectionOutput::new(Expr::column("v"), Field::new("v", DataType::Int64, true)),
            ],
        )
        .unwrap();
    let union = builder.add_union(vec![left, right], Arc::clone(schema)).unwrap();
    let limit = builder.add_limit(union, LimitSpec::fetch(10)).unwrap();
    builder.finish_with_host_sink(limit).unwrap()
}

fn admitted_pipeline(plan: &QueryPlan) -> CompiledPipeline {
    let decision = admit(
        plan,
        StatisticalAggregateExecutionMode::default(),
        PlanningPolicy::default(),
        rapids_analysis_context(PlanningPolicy::default()),
    )
    .expect("bounded admission should not error");
    let admission = decision.admission().expect("lane union uses the compiled admission");
    admission.pipeline().clone()
}

/// A tiny immutable cap fails the query with a typed error, and the next
/// query on the same backend still admits and executes: the failure neither
/// commits partial outputs nor poisons shared device state.
#[test]
fn lane_small_cap_typed_failure_isolates_the_next_query() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-lane-small-cap");
    let left_path = dir.join("left.parquet");
    let right_path = dir.join("right.parquet");
    let left_keys: Vec<i32> = (0..100_000).collect();
    let left_values: Vec<i64> = (0..100_000).map(|key| i64::from(key) * 10).collect();
    let right_keys: Vec<i32> = (100_000..200_000).collect();
    let right_values: Vec<i64> = (100_000..200_000).map(|key| i64::from(key) * 10).collect();
    // Each source chunk must exceed the cap before the trailing limit can reduce it.
    write_row_grouped_key_value_parquet(&left_path, &left_keys, &left_values, left_keys.len());
    write_row_grouped_key_value_parquet(&right_path, &right_keys, &right_values, right_keys.len());
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let plan = parquet_union_plan(&left_path, &right_path, &schema);

    // The capped attempt drops here: its ledger grant releases with the
    // handle, so the next admission proves the failure left nothing held.
    let error = {
        let capped = backend.admit(&plan, Some(65_536)).expect("tiny cap still admits");
        let admitted_plan = admit_query_plan(
            &plan,
            capped.context.context().statistical_aggregate_execution_mode(),
            capped.context.context().planning_policy(),
        )
        .expect("lane union admits");
        match execute_query_plan(capped.context.context(), QueryExecutionRequest::admitted(&admitted_plan))
            .into_parts()
            .0
        {
            Ok(_) => panic!("tiny cap must fail lane execution"),
            Err(error) => error,
        }
    };
    assert!(
        matches!(
            error.code(),
            QueryErrorCode::QueryMemoryLimitExceeded
                | QueryErrorCode::MemoryReservationFailed
                | QueryErrorCode::RapidsTemporaryFailure
        ),
        "small-cap failure is typed, got {:?}",
        error.code()
    );

    let healthy = backend.admit(&plan, None).expect("next query still admits after a lane failure");
    let admitted_plan = admit_query_plan(
        &plan,
        healthy.context.context().statistical_aggregate_execution_mode(),
        healthy.context.context().planning_policy(),
    )
    .expect("next query plan admits");
    let output = execute_query_plan(healthy.context.context(), QueryExecutionRequest::admitted(&admitted_plan))
        .into_parts()
        .0
        .expect("next query executes after a lane failure");
    let QueryOutput::HostArrow(batch) = output else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 10, "the isolated query executes with its limit after a lane failure");
}

/// The serial compiled executor reports typed cancellation when its query epoch is retired.
#[test]
fn serial_compiled_released_attempt_refuses_execution() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let plan = literal_union_plan();
    let pipeline = admitted_pipeline(&plan);

    let context = {
        let test_context = backend.admit(&plan, None).expect("lane union admits");
        let context: ExecutionContext = test_context.context.context().clone();
        context
    };
    // The handle dropped with the block above; the cloned view outlives it.

    let metrics = ExecutionMetrics::detached("lane-released");
    let metrics_context = metrics.scope_context(&context).expect("metrics scope applies");
    let gpu_inputs = GpuResidentInputMap::new();
    let scheduler = CompiledPipelineScheduler::new(&pipeline).expect("pipeline should be schedulable");
    let mut executor = CompiledGpuTaskExecutor::new(
        &metrics_context,
        &plan,
        PlanningPolicy::default(),
        &pipeline,
        &gpu_inputs,
        &metrics,
    )
    .unwrap();

    match scheduler.run(&mut executor) {
        Ok(_) => panic!("released attempt must not dispatch"),
        Err(error) => {
            assert_eq!(error.code(), QueryErrorCode::Cancelled, "a retired query epoch reports cancellation");
        },
    }
}

/// Cancellation before execution prevents the serial scheduler from running a task.
#[test]
fn serial_compiled_cancelled_attempt_stops_before_any_task_runs() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let plan = literal_union_plan();
    let pipeline = admitted_pipeline(&plan);

    let test_context = backend.admit(&plan, None).expect("lane union admits");
    let context: &ExecutionContext = test_context.context.context();
    context.cancellation().cancel();

    let metrics = ExecutionMetrics::detached("lane-cancel");
    let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
    let gpu_inputs = GpuResidentInputMap::new();
    let scheduler = CompiledPipelineScheduler::new(&pipeline).expect("pipeline should be schedulable");
    let mut executor = CompiledGpuTaskExecutor::new(
        &metrics_context,
        &plan,
        PlanningPolicy::default(),
        &pipeline,
        &gpu_inputs,
        &metrics,
    )
    .unwrap();

    let error = match scheduler.run(&mut executor) {
        Ok(_) => panic!("cancelled attempt must not dispatch"),
        Err(error) => error,
    };
    assert_eq!(error.code(), QueryErrorCode::Cancelled, "cancellation is typed");
}

/// The production permit chain, run as DataFusion runs it: a root
/// query job holds its own root-class pool permit for the whole plan while
/// the lanes underneath it run as auxiliary work, each on one attempt work
/// lease.
///
/// The backend's `S_d` equals the lane width, so the run has enough
/// attempt auxiliary capacity for its lanes and none to spare, and its root
/// class has exactly one slot. A lane that took a root permit, or any work
/// under a lane that took a second attempt auxiliary permit, would fail
/// with `ServiceOverloaded` or deadlock, and the run would not complete.
///
/// The stream-lease observation pins the permit shape without timing: every
/// lease this run acquires is a lane lease, which `try_acquire_attempt_work_lease`
/// records with no source worker in its scope.
#[test]
fn root_query_job_dispatches_lanes_within_the_attempt_auxiliary_envelope() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-resident-root-chain");
    let path = dir.join("input.parquet");
    write_row_grouped_key_value_parquet(
        &path,
        &(0..800).collect::<Vec<i32>>(),
        &(0..800).map(i64::from).collect::<Vec<i64>>(),
        200,
    );
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let plan = row_grouped_count_plan(&path, &schema).clone_with_gpu_resident_sink();
    let test_context = backend.admit(&plan, None).expect("lane union admits");
    let route =
        test_context.context.context().attempt_stream_provider_route().expect("admitted context carries a fork route");
    assert_eq!(route.lane_capacity(), 2, "the fork pool backs exactly the lane width this test pins");

    // `execute_query_plan` records the plan execution into the attempt's
    // own observation, after the root lease its context binding acquired.
    let context: ExecutionContext = test_context.context.context().clone();
    let attempt_observation = context.runtime_observation().clone();
    let run_start = attempt_observation.live_snapshot().expect("observation is live").events().len();

    let admitted_plan =
        admit_query_plan(&plan, context.statistical_aggregate_execution_mode(), context.planning_policy())
            .expect("lane root chain plan admits");
    let executor = context.gpu_executor().expect("admitted context exposes its device executor");
    let observation = context.runtime_observation().clone();
    let runtime = TokioRuntimeBuilder::new_current_thread().enable_all().build().expect("test runtime");
    // As DataFusion runs it: the root query job holds a root-class
    // permit for the whole plan while the lanes run underneath it.
    let output = runtime
        .block_on(executor.run_observed_scoped(
            GpuExecutionJobKind::QueryExecution,
            observation,
            move |scope| async move {
                let context = context.with_runtime_gpu_stream_scope(scope);
                execute_query_plan(&context, QueryExecutionRequest::admitted(&admitted_plan)).into_parts().0
            },
        ))
        .expect("the root query job runs")
        .expect("the lanes run inside the attempt envelope instead of saturating a job class");

    let QueryOutput::GpuResident(output) = output else {
        panic!("resident root retains its output");
    };
    let batch =
        materialize_gpu_result_to_host(output, &mut QueryMetrics::default()).expect("resident root materializes");
    assert_eq!(int64_values(&batch, 0), vec![Some(800)], "resident chunks count every source row once");

    let snapshot = attempt_observation.live_snapshot().expect("observation remains live");
    let (lane_leases, source_worker_leases) = count_acquired_stream_leases(&snapshot.events()[run_start..]);
    assert_eq!(lane_leases, 2, "one attempt work lease per lane backs the whole run");
    assert_eq!(source_worker_leases, 0, "no lane leases a nested attempt auxiliary permit of its own attempt");
}

/// Cancellation while two resident chunk workers hold completed outputs drains both.
/// No chunk is committed after the cancellation check.
#[test]
fn resident_chunk_cancellation_drains_workers_without_committing() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-resident-chunk-cancel");
    let path = dir.join("input.parquet");
    write_row_grouped_key_value_parquet(
        &path,
        &(0..800).collect::<Vec<i32>>(),
        &(0..800).map(i64::from).collect::<Vec<i64>>(),
        200,
    );
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let plan = row_grouped_count_plan(&path, &schema).clone_with_gpu_resident_sink();
    let pipeline = admitted_pipeline(&plan);

    let test_context = backend.admit_as(&plan, "lane-running-cancel").expect("lane union admits");
    let context: &ExecutionContext = test_context.context.context();
    let route = context.attempt_stream_provider_route().expect("admitted context carries a fork route");
    let width = route.lane_capacity();
    assert_eq!(width, 2, "this test gates both lanes of a width-2 run");

    let owner =
        RuntimeObservationOwner::new("lane-running-cancel", None, RuntimeObservationConfig::bounded(512, 512 * 1024));
    let lifecycle = RuntimePlanExecutionLifecycle::from_owner(owner, PlanExecutionId::new("lane-cancel-plan"));
    let scope = lifecycle.execution_scope();
    let observed_context = context.with_runtime_execution_scope(scope.clone()).expect("observation scope applies");

    let metrics = ExecutionMetrics::detached("lane-running-cancel");
    let metrics_context = metrics.scope_context(&observed_context).expect("metrics scope applies");
    let gpu_inputs = GpuResidentInputMap::new();
    let scheduler = CompiledPipelineScheduler::new(&pipeline).expect("pipeline should be schedulable");
    let entered = Arc::new(std::sync::Barrier::new(width + 1));
    let release = Arc::new(std::sync::Barrier::new(width + 1));
    let gated_chunks = Arc::new(std::sync::atomic::AtomicUsize::new(width));
    let gate_entered = Arc::clone(&entered);
    let gate_release = Arc::clone(&release);
    let support = LaneDispatchSupport::new(
        route,
        metrics_context,
        plan,
        PlanningPolicy::default(),
        pipeline.clone(),
        gpu_inputs,
        metrics.clone(),
    )
    .with_aggregate_chunk_completion_gate(Arc::new(move |_ordinal, _lane, _fork_index| {
        if gated_chunks.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) > 0 {
            gate_entered.wait();
            gate_release.wait();
        }
    }));

    let cancellation = context.cancellation().clone();
    let canceller = std::thread::spawn(move || {
        entered.wait();
        cancellation.cancel();
        release.wait();
    });

    let error = match run_resident_lane_borrow(&scheduler, Some(&scope), &support) {
        Ok(_) => panic!("a cancelled attempt must not commit its lane completions"),
        Err(error) => error,
    };
    canceller.join().expect("the cancelling thread joins");
    assert_eq!(error.code(), QueryErrorCode::Cancelled, "cancellation is typed");
    assert_eq!(metrics.snapshot().source_chunks_committed, 0, "cancelled chunk outputs never commit");
    lifecycle.finish(AttemptOutcome::Cancelled);
}

/// A cancelled attempt whose terminal commit releases the query handle while
/// two lane jobs still run keeps its cleanup clean. Both jobs fail with
/// `Cancelled` after the release; each lane's post-error fence still runs on
/// its own stream, and the sibling job's work error is a secondary outcome,
/// not a failed cleanup step.
#[test]
fn lane_work_failing_after_handle_release_records_no_cleanup_failure() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let plan = literal_union_plan();
    let LaneTestContext { context: admitted, _handle: handle, _attempt: attempt } =
        backend.admit_as(&plan, "lane-released-work-failure").expect("lane attempt admits");
    let attempt = attempt.expect("admit_as begins an attempt");
    let completion = attempt.completion();
    let root: ExecutionContext = admitted.context().clone();
    let execution_lifecycle =
        root.begin_runtime_execution_observation(PlanExecutionId::new("lane-released-work-failure-plan"));
    let context =
        root.with_runtime_execution_scope(execution_lifecycle.execution_scope()).expect("observation scope applies");
    let width = context.attempt_stream_provider_route().expect("admitted context carries a fork route").lane_capacity();
    assert_eq!(width, 2, "this test holds both lanes of a width-2 run inside their work");

    let entered = Arc::new(Barrier::new(width + 1));
    let release = Arc::new(Barrier::new(width + 1));
    // As a client cancel does: the token fires and the terminal commit
    // requests the grant release, which closes the query epoch while both
    // lanes are still inside their work.
    let canceller = {
        let entered = Arc::clone(&entered);
        let release = Arc::clone(&release);
        let cancellation = context.cancellation().clone();
        std::thread::spawn(move || {
            entered.wait();
            cancellation.cancel();
            attempt.commit_terminal(AttemptOutcome::Cancelled).expect("the cancel terminalizes the attempt");
            release.wait();
            attempt
        })
    };

    let metrics = ExecutionMetrics::detached("lane-released-work-failure");
    let error = {
        let mut execution = BoundedExecutionAttempt::new(&context, context.device_budget_bytes(), &metrics);
        let mut remaining = width;
        AggregateLaneDispatch::with_available_lanes(&mut execution, |dispatch, execution| {
            assert_eq!(dispatch.width(), width, "both lanes are free at run start");
            dispatch.execute_work(
                execution,
                &mut remaining,
                |remaining, _| {
                    if *remaining == 0 {
                        return Ok(None);
                    }
                    *remaining -= 1;
                    Ok(Some(()))
                },
                move |execution, ()| {
                    entered.wait();
                    release.wait();
                    execution.context().check_cancellation("query_engine.test.lane_work_after_handle_release")
                },
                |_, _, ()| panic!("a cancelled run commits no lane output"),
            )
        })
        .expect_err("lane work observes the cancellation")
    };
    let attempt = canceller.join().expect("the cancelling thread joins");
    assert_eq!(error.code(), QueryErrorCode::Cancelled, "the first lane's cancellation is the primary error");

    execution_lifecycle.finish(AttemptOutcome::Cancelled);
    drop(context);
    drop(root);
    drop(admitted);
    drop(handle);
    let report = completion.wait_timeout(Duration::from_secs(30)).expect("the cancelled attempt publishes its report");
    assert_eq!(
        report.cleanup_failure_count, 0,
        "lane work errors are not cleanup failures; first recorded: {:?}",
        report.first_cleanup_failure
    );
    assert_eq!(report.cleanup_disposition, AttemptCleanupDisposition::Completed);
    drop(attempt);
}

/// A source read issued from an attempt work lease runs inline on that
/// lease's own context and stream, and it does not lease a nested worker.
///
/// This is the invariant that keeps the permit chain acyclic: the caller
/// already holds this attempt's auxiliary permit behind its lease, so a
/// nested work lease would make a permit holder consume a second permit of
/// the same attempt. This test deliberately holds only one of the backend's
/// two attempt auxiliary permits, so a nested lease would still succeed.
/// The assertion below then fails on the observation, and no timeout is
/// involved.
///
/// The plan is a grouped aggregate, because that is the shape whose chunk
/// execution reaches `ScheduledLocalParquetRead`. The work-lease context is what
/// a lane passes to its task executor, so the guard is exercised at the boundary
/// that owns it.
///
/// The stream-lease observation separates the two dispatch shapes without
/// timing: a work lease taken for a nested source worker records that worker
/// in its scope, so an inline read leaves zero source-worker leases while a
/// leased worker per chunk would leave one each.
#[test]
fn source_read_from_an_attempt_work_lease_runs_inline_instead_of_leasing_a_nested_worker() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-lane-inline-source-read");
    let path = dir.join("keys.parquet");
    // One chunk per row group (the backend plans conservative chunks of one
    // row group), and each row group must exceed the 1 MiB source-batch target on
    // its own or batching would merge them into a single direct read.
    const ROWS_PER_ROW_GROUP: usize = 200_000;
    const ROW_GROUPS: usize = 3;
    const ROWS: usize = ROWS_PER_ROW_GROUP * ROW_GROUPS;
    const GROUPS: i32 = 4;
    let keys: Vec<i32> = (0..ROWS).map(|row| (row as i32) % GROUPS).collect();
    let values: Vec<i64> = (0..ROWS).map(|row| row as i64).collect();
    write_row_grouped_key_value_parquet(&path, &keys, &values, ROWS_PER_ROW_GROUP);

    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("total", DataType::Int64, true),
    ]));
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::new(
        &path,
        Arc::clone(&schema),
        vec!["k".into(), "v".into()],
    )));
    let aggregate = builder
        .add_aggregate(
            source,
            AggregateSpec::new(
                vec![Expr::column("k")],
                vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("v"), "total")],
            ),
            Arc::clone(&output_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(aggregate).unwrap();

    let test_context = backend.admit_as(&plan, "lane-inline-source-read").expect("grouped aggregate admits");
    let route =
        test_context.context.context().attempt_stream_provider_route().expect("admitted context carries a fork route");
    let lane_capacity = route.lane_capacity();
    assert_eq!(lane_capacity, 2, "this backend backs exactly two attempt work leases");

    let owner = RuntimeObservationOwner::new(
        "lane-inline-source-read",
        None,
        RuntimeObservationConfig::bounded(4096, 4 * 1024 * 1024),
    );
    let lifecycle = RuntimePlanExecutionLifecycle::from_owner(owner.clone(), PlanExecutionId::new("lane-inline-plan"));
    let context: ExecutionContext = test_context
        .context
        .context()
        .with_runtime_execution_scope(lifecycle.execution_scope())
        .expect("observation scope applies");

    // Hold one lane's work lease, as the dispatcher passes one to a
    // lane job. The attempt's remaining auxiliary permit is left free on
    // purpose: a regression that leased a nested worker would acquire it and
    // be observed. The free permit lets that lease succeed, so the test does
    // not block forever.
    let lane_lease = context
        .try_acquire_attempt_work_lease(|| None)
        .expect("lane work lease acquires without error")
        .expect("the attempt's first auxiliary permit is free");
    let lane_context = lane_lease.context().clone();
    assert!(lane_context.is_attempt_work_lease_context(), "a lane context is a work-lease context");

    let admitted_plan =
        admit_query_plan(&plan, lane_context.statistical_aggregate_execution_mode(), lane_context.planning_policy())
            .expect("lane source read plan admits");
    let outcome = execute_query_plan(&lane_context, QueryExecutionRequest::admitted(&admitted_plan));
    let (result, metrics, _observation) = outcome.into_parts();
    let metrics = metrics.snapshot();
    let output = result.expect("a source read from a work lease completes inline instead of deadlocking");
    let QueryOutput::HostArrow(batch) = output else {
        panic!("host sink should materialize one RecordBatch");
    };
    let mut totals: Vec<(Option<i32>, Option<i64>)> =
        int32_values(&batch, 0).into_iter().zip(int64_values(&batch, 1)).collect();
    totals.sort();
    let expected: Vec<(Option<i32>, Option<i64>)> = (0..GROUPS)
        .map(|group| {
            let total = (0..ROWS).filter(|row| (*row as i32) % GROUPS == group).map(|row| row as i64).sum();
            (Some(group), Some(total))
        })
        .collect();
    assert_eq!(totals, expected, "every row of every chunk reaches the aggregate exactly once");

    // Batched chunk work has one source read, so logical row-group coverage
    // comes from the source facts; no source-worker lifecycle event supplies it.
    assert_eq!(metrics.source_chunks_attempted, ROW_GROUPS as u64);
    assert_eq!(metrics.source_chunks_committed, ROW_GROUPS as u64);
    let snapshot = owner.live_snapshot().expect("observation remains live");
    let (_, source_worker_leases) = count_acquired_stream_leases(snapshot.events());
    assert_eq!(
        source_worker_leases, 0,
        "a read issued from a work lease runs inline on that lease instead of leasing a nested worker"
    );
    lifecycle.finish(AttemptOutcome::Succeeded);
    drop(lane_lease);
}

/// A join leaf read through the source scheduler on the attempt's root
/// context, while that same context holds every attempt auxiliary permit,
/// runs its required reads inline and skips its prefetches.
///
/// This is the TPC-H q17 shape: the root coordinator leases every free permit
/// for its lanes, then streams a join leaf on its own thread. A required read
/// that waited for a permit would wait on its own caller. The root context's
/// deadline turns that wait into a `Cancelled` error instead of a hung test,
/// so a regression fails the `expect` on the result.
///
/// Each leaf has one chunk per row group, and each row group exceeds the
/// source-batch target, so no batch merges chunks and the backend's default
/// two reads in flight route both leaves through the scheduler.
#[test]
fn join_leaf_source_reads_from_a_root_holding_every_auxiliary_permit_run_inline() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-root-held-permits-join-leaf");
    let left_path = dir.join("left.parquet");
    let right_path = dir.join("right.parquet");
    const ROWS_PER_ROW_GROUP: usize = 200_000;
    const ROW_GROUPS: usize = 3;
    const ROWS: usize = ROWS_PER_ROW_GROUP * ROW_GROUPS;
    // Right keys are sparse multiples of `KEY_STRIDE`, spread over every left
    // row group, so no row group is pruned and the join output stays small.
    const KEY_STRIDE: usize = 1000;
    let left_keys: Vec<i32> = (0..ROWS).map(|row| row as i32).collect();
    let left_values: Vec<i64> = (0..ROWS).map(|row| row as i64).collect();
    let right_keys: Vec<i32> = (0..ROWS).map(|row| (row * KEY_STRIDE) as i32).collect();
    let right_values: Vec<i64> = (0..ROWS).map(|row| row as i64 * 3).collect();
    write_row_grouped_key_value_parquet(&left_path, &left_keys, &left_values, ROWS_PER_ROW_GROUP);
    write_row_grouped_key_value_parquet(&right_path, &right_keys, &right_values, ROWS_PER_ROW_GROUP);

    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("left_v", DataType::Int64, true),
        Field::new("right_v", DataType::Int64, true),
    ]));
    let mut builder = QueryPlanBuilder::new();
    let left = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::new(
        &left_path,
        Arc::clone(&schema),
        vec!["k".into(), "v".into()],
    )));
    let right = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::new(
        &right_path,
        Arc::clone(&schema),
        vec!["k".into(), "v".into()],
    )));
    let join = builder
        .add_join(
            left,
            right,
            JoinSpec::new(
                JoinType::Inner,
                vec![JoinKey::new(ColumnRef::input(0, "k", "left_k"), ColumnRef::input(1, "k", "right_k"))],
            )
            .with_output_projection(vec![
                JoinOutputColumn::left(ColumnRef::input(0, "k", "left_k"), "k"),
                JoinOutputColumn::left(ColumnRef::input(0, "v", "left_v"), "left_v"),
                JoinOutputColumn::right(ColumnRef::input(1, "v", "right_v"), "right_v"),
            ])
            .with_build_side(JoinSide::Right),
            Arc::clone(&output_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(join).unwrap();

    let cancellation = ExecutionCancellation::with_deadline(Some(Instant::now() + Duration::from_secs(30)));
    let test_context = backend.admit_with_cancellation(&plan, None, cancellation).expect("hash join admits");
    let context: ExecutionContext = test_context.context.context().clone();
    let lane_capacity =
        context.attempt_stream_provider_route().expect("admitted context carries a fork route").lane_capacity();

    // As the lane dispatcher does on the root coordinator: lease every
    // attempt auxiliary permit and hold the leases for the whole run.
    let mut lane_leases = Vec::new();
    while let Some(lease) = context.try_acquire_attempt_work_lease(|| None).expect("lane lease reports no error") {
        lane_leases.push(lease);
    }
    assert_eq!(lane_leases.len(), lane_capacity, "the root holds every attempt auxiliary permit");

    let attempt_observation = context.runtime_observation().clone();
    let run_start = attempt_observation.live_snapshot().expect("observation is live").events().len();
    let admitted_plan =
        admit_query_plan(&plan, context.statistical_aggregate_execution_mode(), context.planning_policy())
            .expect("hash join plan admits");
    let (result, metrics, _observation) =
        execute_query_plan(&context, QueryExecutionRequest::admitted(&admitted_plan)).into_parts();
    let metrics = metrics.snapshot();
    let output = result.expect("join leaf reads run inline instead of waiting for a permit the root holds");
    let QueryOutput::HostArrow(batch) = output else {
        panic!("host sink should materialize one RecordBatch");
    };
    let mut rows: Vec<(Option<i32>, Option<i64>, Option<i64>)> = int32_values(&batch, 0)
        .into_iter()
        .zip(int64_values(&batch, 1))
        .zip(int64_values(&batch, 2))
        .map(|((key, left_value), right_value)| (key, left_value, right_value))
        .collect();
    rows.sort();
    let expected: Vec<(Option<i32>, Option<i64>, Option<i64>)> = (0..ROWS)
        .filter(|row| row * KEY_STRIDE < ROWS)
        .map(|row| (Some((row * KEY_STRIDE) as i32), Some((row * KEY_STRIDE) as i64), Some(row as i64 * 3)))
        .collect();
    assert_eq!(rows, expected, "every matching key joins exactly once");

    assert_eq!(metrics.source_chunks_planned, (2 * ROW_GROUPS) as u64, "each leaf plans one chunk per row group");
    assert_eq!(metrics.source_chunks_committed, metrics.source_chunks_planned);
    assert_eq!(metrics.source_read_prefetches_started, 0, "no prefetch starts without a free permit");
    assert_eq!(
        metrics.source_read_prefetches_skipped,
        (2 * (ROW_GROUPS - 1)) as u64,
        "each leaf's scheduler skips the prefetch ahead of every chunk after its first"
    );
    let snapshot = attempt_observation.live_snapshot().expect("observation remains live");
    let (run_lane_leases, source_worker_leases) = count_acquired_stream_leases(&snapshot.events()[run_start..]);
    assert_eq!(
        (run_lane_leases, source_worker_leases),
        (0, 0),
        "with every permit held, no read leases a worker of its own"
    );
    drop(lane_leases);
}

/// The reviewer's scenario at the owner level: a source-worker-style lease
/// held live while the dispatcher's lane leases are taken.
///
/// Before every alias claimed a fork for its lifetime, a source worker and a
/// second island's fragment context attached with no claim at all and were
/// served forks dynamically from whatever looked unclaimed; a lane attaching
/// afterwards was then handed a fork whose kernels that live caller had
/// launched moments earlier. Permit counting could not exclude it, because
/// the unregistered holders consumed permits without consuming forks.
///
/// Now every live caller owns one fixed fork: the source-worker lease, each
/// lane lease, and the attempt root all hold pairwise-distinct streams, and
/// none of the lease forks is the root's reserved one. The backend's `S_d` is
/// the lane width, so the source worker and the lanes together exhaust the
/// auxiliary pool and the assertion covers the full width.
#[test]
fn every_live_attempt_caller_holds_a_distinct_fork_including_the_root() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let plan = literal_union_plan();
    let test_context = backend.admit(&plan, None).expect("lane union admits");
    let context: &ExecutionContext = test_context.context.context();
    let route = context.attempt_stream_provider_route().expect("admitted context carries a fork route");
    let capacity = route.lane_capacity();
    assert_eq!(capacity, 2, "this backend backs exactly two attempt auxiliary callers");
    assert_eq!(
        context.attempt_claimed_fork_index(),
        None,
        "the attempt root claims no auxiliary fork; it runs on the route's reserved one"
    );

    // A scheduled source read takes its lease this way, naming the
    // worker it runs for. Before this fix that call registered no claim.
    let source_worker_lease = context
        .try_acquire_attempt_work_lease(|| {
            Some((
                RuntimeTaskId::new("fork-isolation-source-task"),
                RuntimeWorkerId::new("fork-isolation-source-worker"),
            ))
        })
        .expect("the source-worker lease acquires without error")
        .expect("the attempt's first auxiliary permit is free");
    let lane_lease = context
        .try_acquire_attempt_work_lease(|| None)
        .expect("a lane lease acquires without error")
        .expect("the attempt's second auxiliary permit is free");

    let held: Vec<usize> = [source_worker_lease.context(), lane_lease.context()]
        .iter()
        .map(|context| context.attempt_claimed_fork_index().expect("every attempt work lease holds one auxiliary fork"))
        .collect();
    assert_eq!(
        held.iter().collect::<std::collections::BTreeSet<_>>().len(),
        held.len(),
        "a source worker and a lane never share a fork, saw {held:?}"
    );

    let root_fork = route.reserved_root_fork_identity();
    let lease_forks: Vec<usize> = held
        .iter()
        .map(|index| route.auxiliary_fork_identity(*index).expect("a claimed index is inside the auxiliary pool"))
        .collect();
    assert!(
        lease_forks.iter().all(|fork| *fork != root_fork),
        "no lease is served the root's reserved fork, saw {lease_forks:?} against {root_fork}"
    );

    // Releasing one lease frees only its fork, and the next caller takes
    // it back without ever colliding with the still-live holder.
    let surviving = held[0];
    drop(lane_lease);
    let replacement = context
        .try_acquire_attempt_work_lease(|| None)
        .expect("the freed permit is reusable")
        .expect("the released permit is free again");
    assert_ne!(
        replacement.context().attempt_claimed_fork_index(),
        Some(surviving),
        "a freed index never overlaps the fork the live source-worker lease still holds"
    );

    drop(replacement);
    drop(source_worker_lease);
}

fn union_output_data_form(pipeline: &CompiledPipeline, task_kind: PipelineTaskKind) -> ResidentDataForm {
    let producer = pipeline
        .tasks()
        .iter()
        .find(|task| task.kind() == task_kind)
        .expect("pipeline contains the asserted task")
        .id();
    let outputs = pipeline
        .resources()
        .iter()
        .filter(|resource| resource.producer() == producer)
        .map(|resource| resource.data_form())
        .collect::<Vec<ResidentDataForm>>();
    assert_eq!(outputs.len(), 1, "the asserted task produces exactly one resource");
    outputs[0]
}

fn literal_union_count_plan() -> QueryPlan {
    use query_planning::expr::{AggregateExpr, AggregateFunction, AggregateSpec};
    let schema = Arc::new(Schema::new(vec![Field::new("order_key", DataType::Int32, false)]));
    let left_batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef])
            .expect("left literal batch");
    let right_batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int32Array::from(vec![3])) as ArrayRef])
        .expect("right literal batch");
    let count_schema = Arc::new(Schema::new(vec![Field::new("rows", DataType::Int64, false)]));
    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(Arc::clone(&schema), vec![left_batch])));
    let right =
        builder.add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(Arc::clone(&schema), vec![right_batch])));
    let union = builder.add_union(vec![left, right], Arc::clone(&schema)).unwrap();
    let aggregate = builder
        .add_aggregate(
            union,
            AggregateSpec::new(
                Vec::new(),
                vec![AggregateExpr::new(AggregateFunction::Count, Expr::column("order_key"), "rows")],
            ),
            count_schema,
        )
        .unwrap();
    builder.finish_with_host_sink(aggregate).unwrap()
}

/// A union feeding a streaming aggregate declares frame-stream output and preserves its count.
/// A union feeding a frame-only limit retains the frame output contract.
#[test]
fn union_streaming_output_contract_matches_its_consumer_form() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let plan = literal_union_count_plan();
    let pipeline = admitted_pipeline(&plan);

    assert_eq!(
        union_output_data_form(&pipeline, PipelineTaskKind::Union),
        ResidentDataForm::FrameStream,
        "a union with one stream-consuming aggregate must not declare a full concat output"
    );

    let limited = {
        let dir = unique_temp_dir("query-engine-union-frame-contract");
        let left_path = dir.join("left.parquet");
        let right_path = dir.join("right.parquet");
        write_key_value_parquet(&left_path, &[1, 2], &[10, 20]);
        write_key_value_parquet(&right_path, &[3, 4], &[30, 40]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int32, false),
            Field::new("v", DataType::Int64, true),
        ]));
        parquet_union_plan(&left_path, &right_path, &schema)
    };
    assert_eq!(
        union_output_data_form(&admitted_pipeline(&limited), PipelineTaskKind::Union),
        ResidentDataForm::Frame,
        "a union feeding a frame-only limit keeps the concat output"
    );

    let test_context = backend.admit(&plan, None).expect("lane union aggregate admits");
    let context: &ExecutionContext = test_context.context.context();
    let run = || {
        let metrics = ExecutionMetrics::detached("lane-union-stream");
        let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
        let gpu_inputs = GpuResidentInputMap::new();
        let scheduler = CompiledPipelineScheduler::new(&pipeline).expect("pipeline should be schedulable");
        let mut executor = CompiledGpuTaskExecutor::new(
            &metrics_context,
            &plan,
            PlanningPolicy::default(),
            &pipeline,
            &gpu_inputs,
            &metrics,
        )
        .unwrap();
        let state = scheduler.run(&mut executor).expect("streamed union aggregate executes serially");
        assert_eq!(state.live_resource_count(), 0);
        let batch = executor.take_host_output().expect("compiled host sink should materialize");
        int64_values(&batch, 0)
    };
    let expected = vec![Some(3)];
    assert_eq!(run(), expected, "serial baseline counts every branch row once");
}

fn row_grouped_count_plan(path: &Path, schema: &Arc<Schema>) -> QueryPlan {
    use query_planning::expr::{AggregateExpr, AggregateFunction, AggregateSpec};
    let count_schema = Arc::new(Schema::new(vec![Field::new("rows", DataType::Int64, false)]));
    let mut builder = QueryPlanBuilder::new();
    // A row group declared larger than any batch target is read as its own batch.
    let row_groups = 4;
    let file = LocalParquetFile::new(path)
        .with_file_size_bytes(std::fs::metadata(path).unwrap().len())
        .with_row_group_bytes(vec![1 << 40; row_groups])
        .with_projected_row_group_bytes(vec![1 << 40; row_groups], vec![1 << 40; row_groups])
        .with_row_group_decoded_bytes(vec![1 << 40; row_groups])
        .with_row_group_rows(vec![200; row_groups]);
    let scan = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::from_files(
        vec![file],
        Arc::clone(schema),
        vec!["k".into(), "v".into()],
    )));
    let aggregate = builder
        .add_aggregate(
            scan,
            AggregateSpec::new(
                Vec::new(),
                vec![AggregateExpr::new(AggregateFunction::Count, Expr::column("v"), "rows")],
            ),
            count_schema,
        )
        .unwrap();
    builder.finish_with_host_sink(aggregate).unwrap()
}

/// A streaming union feeds wide branch frames into a narrow aggregate without a concat output.
#[test]
fn wide_union_branches_stream_into_narrow_aggregate_without_concat() {
    use arrow::array::StringArray;
    use query_planning::{
        expr::{AggregateExpr, AggregateFunction, AggregateSpec},
        pipeline::{PipelineTaskKind, ResidentDataForm},
    };

    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int32, false),
        Field::new("w1", DataType::Int64, true),
        Field::new("w2", DataType::Int64, true),
        Field::new("w3", DataType::Utf8, true),
        Field::new("w4", DataType::Int64, true),
        Field::new("w5", DataType::Int64, true),
        Field::new("w6", DataType::Utf8, true),
        Field::new("w7", DataType::Int64, true),
    ]));
    let branch = |keys: Vec<i32>| {
        let n = keys.len();
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(keys)) as ArrayRef,
                Arc::new(Int64Array::from(vec![1_i64; n])) as ArrayRef,
                Arc::new(Int64Array::from(vec![2_i64; n])) as ArrayRef,
                Arc::new(StringArray::from(vec!["wide-unused-column-payload"; n])) as ArrayRef,
                Arc::new(Int64Array::from(vec![3_i64; n])) as ArrayRef,
                Arc::new(Int64Array::from(vec![4_i64; n])) as ArrayRef,
                Arc::new(StringArray::from(vec!["another-unused-wide-payload"; n])) as ArrayRef,
                Arc::new(Int64Array::from(vec![5_i64; n])) as ArrayRef,
            ],
        )
        .expect("wide literal branch")
    };
    let count_schema = Arc::new(Schema::new(vec![Field::new("rows", DataType::Int64, false)]));
    let mut builder = QueryPlanBuilder::new();
    let left = builder
        .add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(Arc::clone(&schema), vec![branch(vec![1, 2])])));
    let right = builder
        .add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(Arc::clone(&schema), vec![branch(vec![3, 4])])));
    let union = builder.add_union(vec![left, right], Arc::clone(&schema)).unwrap();
    let aggregate = builder
        .add_aggregate(
            union,
            AggregateSpec::new(
                Vec::new(),
                vec![AggregateExpr::new(AggregateFunction::Count, Expr::column("key"), "rows")],
            ),
            count_schema,
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(aggregate).unwrap();
    let pipeline = admitted_pipeline(&plan);

    assert_eq!(
        union_output_data_form(&pipeline, PipelineTaskKind::Union),
        ResidentDataForm::FrameStream,
        "wide union branches must chain, not concat, for a stream consumer"
    );

    let test_context = backend.admit(&plan, None).expect("wide union aggregate admits");
    let context: &ExecutionContext = test_context.context.context();
    let run = || {
        let metrics = ExecutionMetrics::detached("lane-wide-union-stream");
        let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
        let gpu_inputs = GpuResidentInputMap::new();
        let scheduler = CompiledPipelineScheduler::new(&pipeline).expect("pipeline should be schedulable");
        let mut executor = CompiledGpuTaskExecutor::new(
            &metrics_context,
            &plan,
            PlanningPolicy::default(),
            &pipeline,
            &gpu_inputs,
            &metrics,
        )
        .unwrap();
        let state = scheduler.run(&mut executor).expect("streamed union aggregate executes serially");
        assert_eq!(state.live_resource_count(), 0);
        let batch = executor.take_host_output().expect("compiled host sink should materialize");
        int64_values(&batch, 0)
    };
    let expected = vec![Some(4)];
    assert_eq!(run(), expected);
}

/// A failed resident chunk readiness event reports its ordinal and lane before any chunk commits.
/// The next admitted query completes after cleanup.
#[test]
fn chunk_readiness_sync_failure_attributes_head_ordinal_and_commits_nothing() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-chunk-readiness-failure");
    let path = dir.join("input.parquet");
    write_row_grouped_key_value_parquet(
        &path,
        &(0..800).collect::<Vec<i32>>(),
        &(0..800).map(i64::from).collect::<Vec<i64>>(),
        200,
    );
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let plan = row_grouped_count_plan(&path, &schema).clone_with_gpu_resident_sink();
    let pipeline = admitted_pipeline(&plan);

    let error = {
        let test_context = backend.admit(&plan, None).expect("lane aggregate admits");
        let context: ExecutionContext = test_context.context.context().clone();
        let route = context.attempt_stream_provider_route().expect("admitted context carries a fork route");
        assert_eq!(route.lane_capacity(), 2);

        let metrics = ExecutionMetrics::detached("lane-readiness-failure");
        let metrics_context = metrics.scope_context(&context).expect("metrics scope applies");
        let gpu_inputs = GpuResidentInputMap::new();
        let scheduler = CompiledPipelineScheduler::new(&pipeline).expect("pipeline should be schedulable");
        let support = LaneDispatchSupport::new(
            Arc::clone(&route),
            metrics_context,
            plan.clone(),
            PlanningPolicy::default(),
            pipeline.clone(),
            gpu_inputs,
            metrics.clone(),
        )
        .with_requested_lanes(2);
        let _fault = EventSynchronizeFault::inject();
        let error = match run_resident_lane_borrow(&scheduler, None, &support) {
            Ok(_) => panic!("a failed head readiness must abort the lane run"),
            Err(error) => error,
        };
        assert_eq!(metrics.snapshot().source_chunks_committed, 0, "readiness fails before any chunk commits");
        error
    };
    // The failed attempt's grant releases with its handle, so the next admission proves the
    // failure left nothing held.
    assert_eq!(
        error.operation(),
        "query_engine.compiled.chunk_readiness_sync",
        "late lane failure is attributed at completion, got {}",
        error.operation()
    );
    assert_eq!(error.fact_value("chunk_ordinal"), Some("0"), "the head ordinal fails first");
    assert!(error.fact_value("execution_lane").is_some(), "the failing lane is attached");

    // The failure neither commits partials nor poisons the backend: the next admission runs.
    let healthy = backend.admit(&plan, None).expect("next query still admits after a readiness failure");
    let admitted_plan = admit_query_plan(
        &plan,
        healthy.context.context().statistical_aggregate_execution_mode(),
        healthy.context.context().planning_policy(),
    )
    .expect("next query plan admits");
    let output = execute_query_plan(healthy.context.context(), QueryExecutionRequest::admitted(&admitted_plan))
        .into_parts()
        .0
        .expect("next query executes after a readiness failure");
    let QueryOutput::GpuResident(output) = output else {
        panic!("resident sink retains the healthy output");
    };
    let batch = materialize_gpu_result_to_host(output, &mut QueryMetrics::default())
        .expect("healthy resident output materializes");
    assert_eq!(int64_values(&batch, 0), vec![Some(800)]);
}

/// Resident chunk workers record readiness and reach completion while stream synchronization
/// is blocked. The coordinator completes after the test releases that synchronization hook.
#[test]
fn lane_workers_complete_chunks_without_stream_synchronize() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-lane-no-worker-sync");
    let path = dir.join("input.parquet");
    write_row_grouped_key_value_parquet(
        &path,
        &(0..800).collect::<Vec<i32>>(),
        &(0..800).map(i64::from).collect::<Vec<i64>>(),
        200,
    );
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let plan = row_grouped_count_plan(&path, &schema).clone_with_gpu_resident_sink();
    let pipeline = admitted_pipeline(&plan);

    let test_context = backend.admit(&plan, None).expect("lane aggregate admits");
    let owned_context: ExecutionContext = test_context.context.context().clone();
    let route = owned_context.attempt_stream_provider_route().expect("admitted context carries a fork route");
    let arrivals = Arc::new(Mutex::new(Vec::new()));
    let arrivals_in = Arc::clone(&arrivals);
    let support_route = Arc::clone(&route);
    let _block = StreamSynchronizeBlock::engage();
    let worker = std::thread::spawn(move || {
        let metrics = ExecutionMetrics::detached("lane-no-worker-sync");
        let metrics_context = metrics.scope_context(&owned_context).expect("metrics scope applies");
        let scheduler = CompiledPipelineScheduler::new(&pipeline).expect("pipeline should be schedulable");
        let support = LaneDispatchSupport::new(
            support_route,
            metrics_context,
            plan.clone(),
            PlanningPolicy::default(),
            pipeline.clone(),
            GpuResidentInputMap::new(),
            metrics,
        )
        .with_requested_lanes(2)
        .with_aggregate_chunk_completion_gate(Arc::new(move |ordinal, lane, fork| {
            arrivals_in.lock().expect("arrival mutex").push((ordinal, lane, fork));
        }));
        let (completed, output) =
            run_resident_lane_borrow(&scheduler, None, &support).expect("resident chunks complete after unblock");
        assert_eq!(completed, pipeline.tasks().len());
        let batch =
            materialize_gpu_result_to_host(output, &mut QueryMetrics::default()).expect("resident output materializes");
        int64_values(&batch, 0)
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        {
            let observed = arrivals.lock().expect("arrival mutex");
            if observed.len() >= 2 {
                break;
            }
        }
        if std::time::Instant::now() > deadline {
            panic!(
                "both lane workers must record readiness while stream synchronize is blocked; \
                 a worker stuck in a stream synchronize means the old host-fence protocol is back"
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    drop(_block);
    let rows = worker.join().expect("lane run thread joins");
    assert_eq!(rows, vec![Some(800)], "every source row counts exactly once");
    let observed = arrivals.lock().expect("arrival mutex");
    assert!(observed.len() >= 2);
    assert_ne!(observed[0].0, observed[1].0, "completions carry distinct chunk ordinals");
}

/// The serial scheduler exposes host output after its sink commits.
/// The attempt retains its grant, and its auxiliary leases remain available.
#[test]
fn host_sink_handoff_never_reports_success_early_or_releases_its_grant() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let plan = literal_union_count_plan();
    let pipeline = admitted_pipeline(&plan);

    let test_context = backend.admit(&plan, None).expect("lane union aggregate admits");
    let context: &ExecutionContext = test_context.context.context();
    let route = context.attempt_stream_provider_route().expect("admitted context carries a fork route");
    let capacity = route.lane_capacity();
    assert_eq!(capacity, 2);

    let metrics = ExecutionMetrics::detached("lane-sink-handoff");
    let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
    let gpu_inputs = GpuResidentInputMap::new();
    let scheduler = CompiledPipelineScheduler::new(&pipeline).expect("pipeline should be schedulable");
    let mut executor = CompiledGpuTaskExecutor::new(
        &metrics_context,
        &plan,
        PlanningPolicy::default(),
        &pipeline,
        &gpu_inputs,
        &metrics,
    )
    .unwrap();
    assert!(executor.take_host_output().is_err(), "host output is absent before the sink task commits it");

    let state = scheduler.run(&mut executor).expect("lane run should execute");
    assert_eq!(state.live_resource_count(), 0);
    let batch = executor.take_host_output().expect("host output exists only after the sink commits");
    assert_eq!(int64_values(&batch, 0), vec![Some(3)]);
    drop(executor);
    drop(state);
    // The serial host run leaves the attempt auxiliary capacity available.
    let mut reacquired = Vec::new();
    for _ in 0..capacity {
        reacquired.push(
            context
                .try_acquire_attempt_work_lease(|| None)
                .expect("lease reacquire reports no error")
                .expect("a released lane permit is reusable"),
        );
    }
    assert_eq!(reacquired.len(), capacity);
}

/// Parquet union branches feeding an aggregate or a join probe stay deferred
/// `SourceStream` resources through `Union`, keeping source-adjacent partial
/// aggregation and lazy streaming join probes without materializing branches.
#[test]
fn parquet_union_streams_source_branches_through_aggregate_and_join_probe() {
    use query_planning::{
        expr::{AggregateExpr, AggregateFunction, AggregateSpec, ColumnRef},
        pipeline::{SourceOutput, TaskPhysical},
        plan::{JoinKey, JoinOutputColumn, JoinSide, JoinSpec, JoinType, ProjectionOutput},
        source::LocalParquetFile,
    };

    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-parquet-union-source-stream");
    let left_path = dir.join("branch_a.parquet");
    let right_path = dir.join("branch_b.parquet");
    write_row_grouped_key_value_parquet(&left_path, &[1, 2, 1, 2], &[10, 20, 30, 40], 2);
    write_row_grouped_key_value_parquet(&right_path, &[2, 3, 3, 1], &[50, 60, 70, 80], 2);

    let branch_schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let union_schema =
        Arc::new(Schema::new(vec![Field::new("uk", DataType::Int32, false), Field::new("uv", DataType::Int64, true)]));

    let parquet_source = |path: &Path| {
        SourceNode::LocalParquet(LocalParquetSource::from_files(
            vec![LocalParquetFile::new(path).with_file_size_bytes(std::fs::metadata(path).unwrap().len())],
            Arc::clone(&branch_schema),
            vec!["k".into(), "v".into()],
        ))
    };

    // 1. Union -> Projection -> Aggregate keeps SourceStream + AggregateInputStream.
    let agg_plan = {
        let mut builder = QueryPlanBuilder::new();
        let left = builder.add_source(parquet_source(&left_path));
        let right = builder.add_source(parquet_source(&right_path));
        let union = builder.add_union(vec![left, right], Arc::clone(&union_schema)).unwrap();
        let proj = builder
            .add_projection(
                union,
                vec![ProjectionOutput::new(Expr::column("uv"), Field::new("uv", DataType::Int64, true))],
            )
            .unwrap();
        let sum_schema = Arc::new(Schema::new(vec![Field::new("total", DataType::Int64, true)]));
        let agg = builder
            .add_aggregate(
                proj,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("uv"), "total")],
                ),
                sum_schema,
            )
            .unwrap();
        builder.finish_with_host_sink(agg).unwrap()
    };
    let agg_pipeline = admitted_pipeline(&agg_plan);
    assert_eq!(
        union_output_data_form(&agg_pipeline, PipelineTaskKind::Union),
        ResidentDataForm::SourceStream,
        "parquet union feeding projection + aggregate must stay a SourceStream"
    );
    let agg_source_outputs = agg_pipeline
        .tasks()
        .iter()
        .filter(|task| task.kind() == PipelineTaskKind::SourceRead)
        .map(|task| match task.physical() {
            TaskPhysical::SourceRead(read) => matches!(read.output, SourceOutput::AggregateInputStream { .. }),
            _ => false,
        })
        .collect::<Vec<_>>();
    assert_eq!(agg_source_outputs, vec![true, true], "both union source branches must plan AggregateInputStream");

    {
        let test_context = backend.admit(&agg_plan, None).expect("parquet union aggregate admits");
        let metrics = ExecutionMetrics::detached("parquet-union-source-agg");
        let metrics_context = metrics.scope_context(test_context.context.context()).expect("metrics scope applies");
        let gpu_inputs = GpuResidentInputMap::new();
        let scheduler = CompiledPipelineScheduler::new(&agg_pipeline).expect("pipeline schedulable");
        let mut executor = CompiledGpuTaskExecutor::new(
            &metrics_context,
            &agg_plan,
            PlanningPolicy::default(),
            &agg_pipeline,
            &gpu_inputs,
            &metrics,
        )
        .unwrap();
        let state = scheduler.run(&mut executor).expect("parquet union aggregate executes");
        assert_eq!(state.live_resource_count(), 0);
        let batch = executor.take_host_output().expect("compiled host sink materializes");
        assert_eq!(int64_values(&batch, 0), vec![Some(360)]);
    }

    // 2. Union -> JoinProbe keeps SourceStream + JoinLeafStream and matches exact join sum.
    let join_plan = {
        let mut builder = QueryPlanBuilder::new();
        let build_schema = Arc::new(Schema::new(vec![Field::new("bk", DataType::Int32, false)]));
        let build_batch =
            RecordBatch::try_new(Arc::clone(&build_schema), vec![Arc::new(Int32Array::from(vec![1, 3])) as ArrayRef])
                .unwrap();
        let build = builder.add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(
            Arc::clone(&build_schema),
            vec![build_batch],
        )));
        let left = builder.add_source(parquet_source(&left_path));
        let right = builder.add_source(parquet_source(&right_path));
        let union = builder.add_union(vec![left, right], Arc::clone(&union_schema)).unwrap();
        let join_out_schema = Arc::new(Schema::new(vec![Field::new("uv", DataType::Int64, true)]));
        let join = builder
            .add_join(
                build,
                union,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(ColumnRef::input(0, "bk", "bk"), ColumnRef::input(1, "uk", "uk"))],
                )
                .with_build_side(JoinSide::Left)
                .with_output_projection(vec![JoinOutputColumn::new(
                    JoinSide::Right,
                    ColumnRef::input(1, "uv", "uv"),
                    "uv",
                )]),
                join_out_schema,
            )
            .unwrap();
        let sum_schema = Arc::new(Schema::new(vec![Field::new("total", DataType::Int64, true)]));
        let agg = builder
            .add_aggregate(
                join,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("uv"), "total")],
                ),
                sum_schema,
            )
            .unwrap();
        builder.finish_with_host_sink(agg).unwrap()
    };
    let join_pipeline = admitted_pipeline(&join_plan);
    assert_eq!(
        union_output_data_form(&join_pipeline, PipelineTaskKind::Union),
        ResidentDataForm::SourceStream,
        "parquet union feeding join probe must stay a SourceStream"
    );
    let join_source_outputs = join_pipeline
        .tasks()
        .iter()
        .filter(|task| task.kind() == PipelineTaskKind::SourceRead)
        .map(|task| match task.physical() {
            TaskPhysical::SourceRead(read) => matches!(read.output, SourceOutput::JoinLeafStream { .. }),
            _ => false,
        })
        .collect::<Vec<_>>();
    assert_eq!(join_source_outputs, vec![true, true], "both union probe branches must plan JoinLeafStream");

    let test_context = backend.admit(&join_plan, None).expect("parquet union join admits");
    let metrics = ExecutionMetrics::detached("parquet-union-source-join");
    let metrics_context = metrics.scope_context(test_context.context.context()).expect("metrics scope applies");
    let gpu_inputs = GpuResidentInputMap::new();
    let scheduler = CompiledPipelineScheduler::new(&join_pipeline).expect("pipeline schedulable");
    let mut executor = CompiledGpuTaskExecutor::new(
        &metrics_context,
        &join_plan,
        PlanningPolicy::default(),
        &join_pipeline,
        &gpu_inputs,
        &metrics,
    )
    .unwrap();
    let state = scheduler.run(&mut executor).expect("parquet union join executes");
    assert_eq!(state.live_resource_count(), 0);
    let batch = executor.take_host_output().expect("compiled host sink materializes");
    // Matching keys 1 (10+30+80=120) and 3 (60+70=130) => 250.
    assert_eq!(int64_values(&batch, 0), vec![Some(250)]);
}

/// A streamed Parquet union whose branches have every row group pruned still
/// gives each join consumer an empty frame with the union schema, as a single
/// pruned leaf does: a LEFT JOIN keeps its probe rows against an empty union
/// build, and an empty union probe joins to nothing.
#[test]
fn parquet_union_with_every_row_group_pruned_reaches_joins_as_an_empty_input() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-parquet-union-all-pruned");
    let left_path = dir.join("branch_a.parquet");
    let right_path = dir.join("branch_b.parquet");
    write_row_grouped_key_value_parquet(&left_path, &[1, 2, 1, 2], &[10, 20, 30, 40], 2);
    write_row_grouped_key_value_parquet(&right_path, &[2, 3, 3, 1], &[50, 60, 70, 80], 2);
    let branch_schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let union_schema =
        Arc::new(Schema::new(vec![Field::new("uk", DataType::Int32, false), Field::new("uv", DataType::Int64, true)]));
    let pruned_source = |path: &Path| {
        SourceNode::LocalParquet(LocalParquetSource::from_files(
            vec![
                LocalParquetFile::new(path)
                    .with_file_size_bytes(std::fs::metadata(path).unwrap().len())
                    .with_row_group_rows(vec![2, 2])
                    .with_row_groups(Vec::new()),
            ],
            Arc::clone(&branch_schema),
            vec!["k".into(), "v".into()],
        ))
    };
    let literal_keys = |builder: &mut QueryPlanBuilder| {
        let schema = Arc::new(Schema::new(vec![Field::new("bk", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int32Array::from(vec![1, 3])) as ArrayRef])
            .unwrap();
        builder.add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(schema, vec![batch])))
    };
    // SUM over one output column of `join_type` between the literal keys and
    // the pruned union; `union_builds` puts the union on the build side.
    let join_sum_plan = |join_type: JoinType, union_builds: bool, output: JoinOutputColumn, output_type: DataType| {
        let mut builder = QueryPlanBuilder::new();
        let keys = literal_keys(&mut builder);
        let left = builder.add_source(pruned_source(&left_path));
        let right = builder.add_source(pruned_source(&right_path));
        let union = builder.add_union(vec![left, right], Arc::clone(&union_schema)).unwrap();
        let output_field = Field::new("out", output_type, true);
        let join = builder
            .add_join(
                keys,
                union,
                JoinSpec::new(
                    join_type,
                    vec![JoinKey::new(ColumnRef::input(0, "bk", "bk"), ColumnRef::input(1, "uk", "uk"))],
                )
                .with_build_side(if union_builds { JoinSide::Right } else { JoinSide::Left })
                .with_output_projection(vec![output]),
                Arc::new(Schema::new(vec![output_field])),
            )
            .unwrap();
        let sum_schema = Arc::new(Schema::new(vec![Field::new("total", DataType::Int64, true)]));
        let agg = builder
            .add_aggregate(
                join,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("out"), "total")],
                ),
                sum_schema,
            )
            .unwrap();
        builder.finish_with_host_sink(agg).unwrap()
    };
    let run = |plan: &QueryPlan, label: &str| {
        let pipeline = admitted_pipeline(plan);
        assert_eq!(
            union_output_data_form(&pipeline, PipelineTaskKind::Union),
            ResidentDataForm::SourceStream,
            "{label}: the pruned union must stay a SourceStream"
        );
        let test_context = backend.admit(plan, None).expect("pruned union join admits");
        let metrics = ExecutionMetrics::detached("parquet-union-all-pruned");
        let metrics_context = metrics.scope_context(test_context.context.context()).expect("metrics scope applies");
        let gpu_inputs = GpuResidentInputMap::new();
        let scheduler = CompiledPipelineScheduler::new(&pipeline).expect("pipeline schedulable");
        let mut executor = CompiledGpuTaskExecutor::new(
            &metrics_context,
            plan,
            PlanningPolicy::default(),
            &pipeline,
            &gpu_inputs,
            &metrics,
        )
        .unwrap();
        let state = scheduler.run(&mut executor).unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(state.live_resource_count(), 0);
        let batch = executor.take_host_output().expect("compiled host sink materializes");
        int64_values(&batch, 0)
    };

    // The probe side keeps both literal keys (1 + 3) against the empty build.
    let probe_key = || JoinOutputColumn::new(JoinSide::Left, ColumnRef::input(0, "bk", "bk"), "out");
    let left_join_build = join_sum_plan(JoinType::Left, true, probe_key(), DataType::Int32);
    assert_eq!(run(&left_join_build, "left join, union build"), vec![Some(4)]);
    let inner_join_build = join_sum_plan(JoinType::Inner, true, probe_key(), DataType::Int32);
    assert_eq!(run(&inner_join_build, "inner join, union build"), vec![None]);
    let union_value = JoinOutputColumn::new(JoinSide::Right, ColumnRef::input(1, "uv", "uv"), "out");
    let inner_join_probe = join_sum_plan(JoinType::Inner, false, union_value, DataType::Int64);
    assert_eq!(run(&inner_join_probe, "inner join, union probe"), vec![None]);
}

/// Writes `files` one-row-group Parquet files of `rows` key/value rows, the
/// layout a Spark writer leaves on S3, and returns a source that declares
/// `row_group_bytes` for each, so every file is one chunk and several chunks
/// share a batch.
fn single_row_group_files_source(
    dir: &Path,
    files: usize,
    rows: usize,
    row_group_bytes: u64,
    schema: &Arc<Schema>,
) -> (Vec<PathBuf>, LocalParquetSource) {
    let paths = (0..files).map(|index| dir.join(format!("part-{index}.parquet"))).collect::<Vec<_>>();
    let files = paths
        .iter()
        .enumerate()
        .map(|(index, path)| {
            let first = i32::try_from(index * rows).unwrap();
            let keys = (first..).take(rows).collect::<Vec<i32>>();
            let values = keys.iter().copied().map(i64::from).collect::<Vec<i64>>();
            write_row_grouped_key_value_parquet(path, &keys, &values, rows);
            LocalParquetFile::new(path)
                .with_file_size_bytes(std::fs::metadata(path).unwrap().len())
                .with_row_group_bytes(vec![row_group_bytes])
                .with_projected_row_group_bytes(vec![row_group_bytes], vec![row_group_bytes])
                .with_row_group_decoded_bytes(vec![row_group_bytes])
                .with_row_group_rows(vec![rows as u64])
        })
        .collect();
    (paths, LocalParquetSource::from_files(files, Arc::clone(schema), vec!["k".into(), "v".into()]))
}

/// Chunk bytes that fit four chunks into one batch, well inside device
/// headroom so read-ahead admits.
fn read_ahead_chunk_bytes(context: &ExecutionContext) -> u64 {
    let policy = context.memory_control_policy();
    (policy.max_source_chunk_bytes.min(policy.device_budget_bytes / 16) / 4).max(1)
}

/// Multi-chunk join-leaf read-ahead prefetches subsequent batches across
/// auxiliary permits and releases any pending prefetch cleanly on early stop.
#[test]
fn multi_chunk_join_leaf_read_ahead_prefetches_and_releases_on_early_stop() {
    use query_planning::plan::NodeId;

    use crate::exec::bounded::{
        BoundedExecutionAttempt, join::bounded_join_leaf_local_parquet_source_frame_stream,
        plan_bounded_join_leaf_local_parquet_source_stream,
    };

    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-join-leaf-read-ahead");
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let (paths, _) = single_row_group_files_source(&dir, 1, 100, 1, &schema);
    let plan = row_grouped_count_plan(&paths[0], &schema);
    let test_context = backend.admit(&plan, None).expect("multi-file plan admits");
    let context: &ExecutionContext = test_context.context.context();
    let capacity = context.attempt_stream_provider_route().expect("fork route").lane_capacity();
    let source_node_id = NodeId::from_index_for_test(0);
    let (_, source) = single_row_group_files_source(&dir, 12, 100, read_ahead_chunk_bytes(context), &schema);

    // 1. Full drain with read-ahead reads every batch (1,200 rows) and records prefetches.
    let metrics = ExecutionMetrics::detached("join-leaf-read-ahead-full");
    let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
    let mut execution = BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
    let leaf =
        plan_bounded_join_leaf_local_parquet_source_stream(&metrics_context, &source, source_node_id, false, &metrics)
            .expect("leaf plans");
    assert_eq!(leaf.chunk_count(), 12);
    let mut stream = bounded_join_leaf_local_parquet_source_frame_stream(&execution, leaf);
    let (mut rows, mut frames) = (0usize, 0usize);
    while let Some(frame) = stream.next_frame(&mut execution) {
        rows += frame.expect("batch reads cleanly").frame.num_rows();
        frames += 1;
    }
    stream.release_all(&mut execution);
    assert_eq!(rows, 1_200, "full drain yields every row once");
    assert!((2..12).contains(&frames), "batches must hold several chunks, got {frames} frames for 12 chunks");
    assert!(
        metrics.snapshot().source_read_prefetches_completed >= 1,
        "multi-chunk read-ahead should complete at least one prefetched batch"
    );

    // 2. Early stop after 1 batch releases pending read-ahead and frees all auxiliary permits.
    let metrics = ExecutionMetrics::detached("join-leaf-read-ahead-early-stop");
    let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
    let mut execution = BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
    let leaf =
        plan_bounded_join_leaf_local_parquet_source_stream(&metrics_context, &source, source_node_id, false, &metrics)
            .expect("leaf plans");
    let mut stream = bounded_join_leaf_local_parquet_source_frame_stream(&execution, leaf);
    let first = stream.next_frame(&mut execution).expect("first batch").expect("first batch ok");
    assert!(first.frame.num_rows() > 100, "the first batch holds several one-row-group chunks");
    drop(first);
    stream.release_all(&mut execution);
    drop(execution);

    let mut reacquired = Vec::new();
    for _ in 0..capacity {
        reacquired.push(
            context
                .try_acquire_attempt_work_lease(|| None)
                .expect("lease reacquire ok")
                .expect("early stop released every auxiliary permit"),
        );
    }
    assert_eq!(reacquired.len(), capacity);
}

/// Materializing a filtered join leaf reads its batches ahead of the filter. Under a cap that
/// holds one planned batch's read but not two, the leaf cuts the batches so that two reads fit:
/// every row arrives once, and no read is discarded or retried.
#[test]
fn filtered_join_leaf_materialization_reads_ahead_within_the_cap() {
    use query_planning::plan::NodeId;

    use crate::exec::bounded::{
        BoundedExecutionAttempt, materialize_bounded_join_leaf_local_parquet_source_stream,
        plan_bounded_join_leaf_local_parquet_source_stream,
    };

    const FILES: usize = 12;
    const KEPT_ROWS: i32 = 1_000;

    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let source_node_id = NodeId::from_index_for_test(0);
    // A 250,000-row file decodes to 3 MB and holds 3 MB of pages while it does. The tight case
    // declares those sizes, so the leaf sees that two reads of a planned batch exceed the cap.
    for (label, rows, cap_bytes) in [("roomy", 2_000, None), ("tight", 250_000, Some(32 * 1024 * 1024))] {
        let dir = unique_temp_dir("query-engine-filtered-join-leaf-read-ahead");
        let (paths, _) = single_row_group_files_source(&dir, 1, rows, 1, &schema);
        let plan = row_grouped_count_plan(&paths[0], &schema);
        let test_context = backend.admit(&plan, cap_bytes).expect("multi-file plan admits");
        let context: &ExecutionContext = test_context.context.context();
        let file_bytes = if cap_bytes.is_some() { 13 * rows as u64 } else { read_ahead_chunk_bytes(context) };
        let (_, source) = single_row_group_files_source(&dir, FILES, rows, file_bytes, &schema);
        let metrics = ExecutionMetrics::detached("filtered-join-leaf-read-ahead");
        let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
        let mut execution =
            BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
        // The last rows of the leaf, so a batch lost or read twice changes the count.
        let first_kept = i32::try_from(FILES * rows).unwrap() - KEPT_ROWS;
        let leaf = plan_bounded_join_leaf_local_parquet_source_stream(
            &metrics_context,
            &source,
            source_node_id,
            false,
            &metrics,
        )
        .expect("leaf plans")
        .with_filter_stage(
            NodeId::from_index_for_test(1),
            FilterNode {
                input: source_node_id,
                predicate: Expr::binary(
                    Expr::column("k"),
                    BinaryOp::GtEq,
                    Expr::literal(LiteralValue::Int32(first_kept)),
                ),
            },
        );

        let frame = materialize_bounded_join_leaf_local_parquet_source_stream(&mut execution, leaf)
            .unwrap_or_else(|error| panic!("{label}: {error}"));

        assert_eq!(frame.frame.num_rows(), KEPT_ROWS as usize, "{label}");
        let facts = metrics.snapshot();
        assert!(facts.source_read_prefetches_started > 0, "{label}: the filtered leaf must read ahead");
        assert_eq!(facts.source_read_prefetches_abandoned, 0, "{label}: no read ahead exceeds the cap");
        assert_eq!(facts.retry_count, 0, "{label}: no required read exceeds the cap");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// The batches a join leaf over `source` reads, cut the way its pull stream
/// cuts them: up to four of the fixture's chunks per batch.
fn read_ahead_test_batches(context: &ExecutionContext, chunks: &[SourceChunk]) -> Vec<SourceChunkBatch> {
    let batches = plan_source_chunk_batches(chunks, Some(4 * read_ahead_chunk_bytes(context)));
    assert!(batches.len() >= 3 && batches.iter().all(|batch| batch.chunk_count() > 1));
    batches
}

/// A read-ahead that fails to start the next batch while it holds the
/// current one joins the current read before returning the failure, and a
/// prefetched batch whose decode fails returns that failure instead of
/// reading the batch again inline.
#[test]
fn join_leaf_read_ahead_joins_its_pending_read_and_keeps_non_retryable_failures() {
    use query_planning::plan::NodeId;

    use crate::exec::bounded::{
        BoundedExecutionAttempt, JOIN_LEAF_READ_AHEAD_BOUNDARY, SourceReadAhead, SourceReadSizing,
        plan_bounded_join_leaf_local_parquet_source_stream,
    };

    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-join-leaf-read-ahead-failures");
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let (paths, _) = single_row_group_files_source(&dir, 1, 100, 1, &schema);
    let plan = row_grouped_count_plan(&paths[0], &schema);
    let source_node_id = NodeId::from_index_for_test(0);
    let sizing = SourceReadSizing::new(1);

    // 1. Cancellation while the next batch's read starts.
    {
        let cancellation = ExecutionCancellation::new();
        let test_context =
            backend.admit_with_cancellation(&plan, None, cancellation.clone()).expect("multi-file plan admits");
        let context: &ExecutionContext = test_context.context.context();
        let (_, source) = single_row_group_files_source(&dir, 12, 100, read_ahead_chunk_bytes(context), &schema);
        let metrics = ExecutionMetrics::detached("join-leaf-read-ahead-cancel");
        let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
        let execution = BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
        let leaf = plan_bounded_join_leaf_local_parquet_source_stream(
            &metrics_context,
            &source,
            source_node_id,
            false,
            &metrics,
        )
        .expect("leaf plans");
        let batches = read_ahead_test_batches(context, leaf.chunks());
        let read_ahead = SourceReadAhead::try_new(&execution, JOIN_LEAF_READ_AHEAD_BOUNDARY)
            .expect("prefetch is enabled on the attempt root");
        let current = read_ahead
            .take_and_prefetch_next(&execution, &source, &batches[0].chunks, Some(batches[1].clone()), 0, &sizing)
            .expect("nothing is pending for the first batch");
        assert!(current.is_none(), "the first batch is read inline by the caller");
        assert_eq!(metrics.snapshot().source_read_prefetches_started, 1);

        cancellation.cancel();
        let error = match read_ahead.take_and_prefetch_next(
            &execution,
            &source,
            &batches[1].chunks,
            Some(batches[2].clone()),
            0,
            &sizing,
        ) {
            Ok(_) => panic!("starting the next batch must observe the cancellation"),
            Err(error) => error,
        };
        assert_eq!(error.code(), QueryErrorCode::Cancelled);
        assert_eq!(
            metrics.snapshot().source_read_prefetches_abandoned,
            1,
            "the pending read of the second batch must be joined and discarded, not dropped"
        );
    }

    // 2. A prefetched batch whose readiness fails.
    let test_context = backend.admit(&plan, None).expect("multi-file plan admits");
    let context: &ExecutionContext = test_context.context.context();
    let (_, source) = single_row_group_files_source(&dir, 12, 100, read_ahead_chunk_bytes(context), &schema);
    let metrics = ExecutionMetrics::detached("join-leaf-read-ahead-readiness-failure");
    let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
    let execution = BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
    let leaf =
        plan_bounded_join_leaf_local_parquet_source_stream(&metrics_context, &source, source_node_id, false, &metrics)
            .expect("leaf plans");
    let batches = read_ahead_test_batches(context, leaf.chunks());
    let read_ahead = SourceReadAhead::try_new(&execution, JOIN_LEAF_READ_AHEAD_BOUNDARY)
        .expect("prefetch is enabled on the attempt root");
    read_ahead
        .take_and_prefetch_next(&execution, &source, &batches[0].chunks, Some(batches[1].clone()), 0, &sizing)
        .expect("nothing is pending for the first batch");
    assert_eq!(metrics.snapshot().source_read_prefetches_started, 1);
    let error = {
        let _fault = EventSynchronizeFault::inject();
        let result = read_ahead.take_and_prefetch_next(&execution, &source, &batches[1].chunks, None, 0, &sizing);
        match result {
            Ok(_) => panic!("a failed readiness of the prefetched batch must be returned"),
            Err(error) => error,
        }
    };
    assert_eq!(error.operation(), "query_engine.source_scheduler.readiness_sync");
    assert_eq!(metrics.snapshot().source_read_prefetches_abandoned, 0);
    drop(read_ahead);
    drop(execution);

    let capacity = context.attempt_stream_provider_route().expect("fork route").lane_capacity();
    let reacquired = (0..capacity)
        .map(|_| context.try_acquire_attempt_work_lease(|| None).expect("lease reacquire ok"))
        .collect::<Vec<_>>();
    assert!(reacquired.iter().all(Option::is_some), "the failed prefetch released its auxiliary permit");
}

/// A read-ahead that exhausts the device leaves its batch to the inline read and
/// ends the read-ahead, so optional work does not fail the query.
#[test]
fn join_leaf_read_ahead_that_exhausts_the_device_leaves_its_batch_to_the_inline_read() {
    use query_planning::plan::NodeId;

    use crate::exec::bounded::{
        BoundedExecutionAttempt, JOIN_LEAF_READ_AHEAD_BOUNDARY, SourceReadAhead, SourceReadSizing,
        plan_bounded_join_leaf_local_parquet_source_stream,
    };

    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-join-leaf-read-ahead-exhausted");
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let (paths, _) = single_row_group_files_source(&dir, 1, 100, 1, &schema);
    let test_context =
        backend.admit(&row_grouped_count_plan(&paths[0], &schema), None).expect("multi-file plan admits");
    let context: &ExecutionContext = test_context.context.context();
    let (_, source) = single_row_group_files_source(&dir, 12, 100, read_ahead_chunk_bytes(context), &schema);
    let metrics = ExecutionMetrics::detached("join-leaf-read-ahead-exhausted");
    let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
    let execution = BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
    let leaf = plan_bounded_join_leaf_local_parquet_source_stream(
        &metrics_context,
        &source,
        NodeId::from_index_for_test(0),
        false,
        &metrics,
    )
    .expect("leaf plans");
    let batches = read_ahead_test_batches(context, leaf.chunks());
    let read_ahead = SourceReadAhead::try_new(&execution, JOIN_LEAF_READ_AHEAD_BOUNDARY)
        .expect("prefetch is enabled on the attempt root");
    let domain = context.attempt_allocation_domain_usage().expect("domain usage reads").expect("admitted attempt");
    let fault = PhysicalAllocationFault::inject(domain.domain_id);
    let sizing = SourceReadSizing::new(1);
    let take = |batch: usize, next: Option<usize>| {
        read_ahead
            .take_and_prefetch_next(
                &execution,
                &source,
                &batches[batch].chunks,
                next.map(|next| batches[next].clone()),
                0,
                &sizing,
            )
            .unwrap_or_else(|error| panic!("batch {batch}: {error}"))
    };

    assert!(take(0, Some(1)).is_none(), "the first batch is read inline by the caller");
    assert!(take(1, None).is_none(), "the batch whose read-ahead failed is read inline by the caller");
    drop(fault);
    read_ahead.resume();
    assert!(take(1, Some(2)).is_none());
    assert!(take(2, None).is_none(), "no read starts ahead after the device was exhausted");
    let facts = metrics.snapshot();
    assert_eq!((facts.source_read_prefetches_started, facts.source_read_prefetches_abandoned), (1, 1));
}

/// A read-ahead that a query-cap retry released starts no read until its consumer resumes it,
/// so the retries of one unit do not restart the read whose memory they took back. One that
/// its owner released stays stopped.
#[test]
fn join_leaf_read_ahead_released_by_a_retry_waits_for_its_consumer_to_resume() {
    use query_planning::plan::NodeId;

    use crate::exec::bounded::{
        BoundedExecutionAttempt, JOIN_LEAF_READ_AHEAD_BOUNDARY, SourceReadAhead, SourceReadSizing,
        plan_bounded_join_leaf_local_parquet_source_stream,
    };

    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let dir = unique_temp_dir("query-engine-join-leaf-read-ahead-paused");
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let (paths, _) = single_row_group_files_source(&dir, 1, 100, 1, &schema);
    let test_context =
        backend.admit(&row_grouped_count_plan(&paths[0], &schema), None).expect("multi-file plan admits");
    let context: &ExecutionContext = test_context.context.context();
    let (_, source) = single_row_group_files_source(&dir, 12, 100, read_ahead_chunk_bytes(context), &schema);
    let metrics = ExecutionMetrics::detached("join-leaf-read-ahead-paused");
    let metrics_context = metrics.scope_context(context).expect("metrics scope applies");
    let execution = BoundedExecutionAttempt::new(&metrics_context, metrics_context.device_budget_bytes(), &metrics);
    let leaf = plan_bounded_join_leaf_local_parquet_source_stream(
        &metrics_context,
        &source,
        NodeId::from_index_for_test(0),
        false,
        &metrics,
    )
    .expect("leaf plans");
    let batches = read_ahead_test_batches(context, leaf.chunks());
    let read_ahead = SourceReadAhead::try_new(&execution, JOIN_LEAF_READ_AHEAD_BOUNDARY)
        .expect("prefetch is enabled on the attempt root");
    let sizing = SourceReadSizing::new(1);
    let take = |batch: usize, next: usize| {
        read_ahead
            .take_and_prefetch_next(
                &execution,
                &source,
                &batches[batch].chunks,
                Some(batches[next].clone()),
                0,
                &sizing,
            )
            .unwrap_or_else(|error| panic!("batch {batch}: {error}"))
    };
    let started_and_abandoned = || {
        let facts = metrics.snapshot();
        (facts.source_read_prefetches_started, facts.source_read_prefetches_abandoned)
    };

    assert!(take(0, 1).is_none(), "the first batch is read inline by the caller");
    assert_eq!(started_and_abandoned(), (1, 0));
    assert!(execution.context().release_read_ahead(), "the retry takes the pending read back");
    assert!(take(0, 1).is_none(), "the retried batch is read inline by the caller");
    assert_eq!(started_and_abandoned(), (1, 1), "a retry of the same batch starts no read ahead");

    read_ahead.resume();
    assert!(take(1, 2).is_none());
    assert_eq!(started_and_abandoned(), (2, 1), "the read-ahead starts again after a batch completed");
    assert!(execution.context().release_read_ahead(), "a later retry takes the resumed read back");
    assert_eq!(started_and_abandoned(), (2, 2));

    read_ahead.resume();
    assert!(take(1, 2).is_none());
    assert_eq!(started_and_abandoned(), (3, 2));
    assert!(read_ahead.release());
    read_ahead.resume();
    assert!(take(1, 2).is_none());
    assert_eq!(started_and_abandoned(), (3, 3), "a read-ahead its owner released stays stopped");
}

const WINDOW_LANES: usize = 4;
/// Bounds every wait of the window tests, so a scheduling regression fails the
/// test and does not hang it.
const WINDOW_WAIT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WindowEvent {
    /// The coordinator asked for the next chunk.
    Pulled,
    /// A chunk's work entered on the lane stream with this identity.
    Started { ordinal: usize, stream: usize },
    /// The test lets the chunk's work continue.
    Released(usize),
    /// The chunk's work left its closure, by return or by panic.
    Finished(usize),
    /// The coordinator joined the chunk's job and holds its output.
    Joined(usize),
    /// `commit` was called with the output that holds this ordinal.
    Committed(usize),
    /// The chunk's output was dropped, committed or not.
    OutputDropped(usize),
    /// The jobs that saturated the pool may return.
    SaturationReleased,
}

/// Ordered record of one window's events. The coordinator, the lanes and the
/// controlling thread append to it and wait on it.
#[derive(Default)]
struct WindowLog {
    events: Mutex<Vec<WindowEvent>>,
    changed: Condvar,
}

impl WindowLog {
    fn record(&self, event: WindowEvent) {
        self.events.lock().expect("window log lock is not poisoned").push(event);
        self.changed.notify_all();
    }

    fn snapshot(&self) -> Vec<WindowEvent> {
        self.events.lock().expect("window log lock is not poisoned").clone()
    }

    #[track_caller]
    fn wait_until(&self, expectation: &str, reached: impl Fn(&[WindowEvent]) -> bool) {
        let events = self.events.lock().expect("window log lock is not poisoned");
        let (events, timeout) = self
            .changed
            .wait_timeout_while(events, WINDOW_WAIT, |events| !reached(events))
            .expect("window log lock is not poisoned");
        let seen = events.clone();
        // A panic while the guard is held would poison the log for the lanes
        // and the coordinator, which still have to drain.
        drop(events);
        assert!(!timeout.timed_out(), "timed out waiting until {expectation}; events: {seen:?}");
    }

    #[track_caller]
    fn wait_for(&self, event: WindowEvent) {
        self.wait_until(&format!("{event:?} is recorded"), |events| events.contains(&event));
    }

    #[track_caller]
    fn wait_for_starts(&self, ordinals: &[usize]) {
        self.wait_until(&format!("chunks {ordinals:?} started"), |events| {
            let started = started_chunks(events);
            ordinals.iter().all(|ordinal| started.iter().any(|(chunk, _)| chunk == ordinal))
        });
    }
}

/// Records `event` when dropped, including during an unwind.
struct RecordOnDrop {
    log: Arc<WindowLog>,
    event: WindowEvent,
}

impl Drop for RecordOnDrop {
    fn drop(&mut self) {
        self.log.record(self.event);
    }
}

/// A one-row frame that holds its chunk's ordinal. The frame is declared first
/// so that its buffers are released before the drop is recorded.
struct WindowOutput {
    frame: GpuDataFrame,
    _dropped: RecordOnDrop,
}

impl LaneOutput for WindowOutput {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        Ok(Self { frame: handoff.frame(self.frame)?, _dropped: self._dropped })
    }
}

/// Started chunks with their lane stream, in start order.
fn started_chunks(events: &[WindowEvent]) -> Vec<(usize, usize)> {
    events
        .iter()
        .filter_map(|event| match event {
            WindowEvent::Started { ordinal, stream } => Some((*ordinal, *stream)),
            _ => None,
        })
        .collect()
}

fn committed_chunks(events: &[WindowEvent]) -> Vec<usize> {
    events
        .iter()
        .filter_map(|event| match event {
            WindowEvent::Committed(ordinal) => Some(*ordinal),
            _ => None,
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CoordinatedFault {
    None,
    /// `commit` of chunk 0 returns an error.
    FailFirstCommit,
    /// The work of chunk 0 panics once released.
    PanicInFirstChunk,
    /// The pool's execution class is full when chunk 4 is submitted.
    SaturatePoolBeforeFifthChunk,
}

/// Fills the execution class of lane jobs with jobs that wait until `log` records
/// `SaturationReleased`, so the next submission is refused.
fn saturate_execution_class(context: &ExecutionContext, log: &Arc<WindowLog>) -> Result<Vec<PoolBlockingWork<()>>> {
    let pool = context.gpu_executor()?;
    let mut jobs = Vec::new();
    loop {
        let job_log = Arc::clone(log);
        match pool.submit_blocking(GpuExecutionJobKind::AttemptWork, context.runtime_observation().clone(), move || {
            job_log.wait_for(WindowEvent::SaturationReleased)
        }) {
            Ok(job) => jobs.push(job),
            Err(_) => return Ok(jobs),
        }
        assert!(jobs.len() <= WINDOW_LANES, "the execution class is bounded");
    }
}

/// Runs six chunks through a four-lane window. Each chunk blocks on its lane
/// until `control`, on its own thread, records its release. Returns the result
/// with the events recorded up to the moment `execute_work` returned.
fn run_four_lane_window(
    context: &ExecutionContext,
    fault: CoordinatedFault,
    control: impl FnOnce(&WindowLog) + Send,
) -> (Result<()>, Vec<WindowEvent>) {
    let route = context.attempt_stream_provider_route().expect("admitted context carries a fork route");
    assert_eq!(route.lane_capacity(), WINDOW_LANES, "these tests hold four lanes at once");

    let metrics = ExecutionMetrics::detached("lane-window");
    let log = Arc::new(WindowLog::default());
    let mut saturating_jobs = Vec::new();
    let (result, events) = std::thread::scope(|scope| {
        let control_log = Arc::clone(&log);
        scope.spawn(move || control(&control_log));

        let mut execution = BoundedExecutionAttempt::new(context, context.device_budget_bytes(), &metrics);
        let coordinator =
            (context.runtime().expect("the attempt is open").stream().identity(), std::thread::current().id());
        stream_submissions::start();
        let result = AggregateLaneDispatch::with_available_lanes(&mut execution, |dispatch, execution| {
            let joined_log = Arc::clone(&log);
            let dispatch = dispatch
                .clone()
                .with_joined_observer(Arc::new(move |ordinal| joined_log.record(WindowEvent::Joined(ordinal))));
            let work_log = Arc::clone(&log);
            let mut next_ordinal = 0;
            // Every chunk slices its row out of this frame, which stays on the
            // coordinator's stream.
            let parent = execution
                .context()
                .runtime()?
                .series(&[0_i64, 1, 2, 3, 4, 5])
                .and_then(|series| DataFrame::from_series([("ordinal", series)]))
                .map(GpuDataFrame::new)
                .map_err(|error| {
                    cudf_query_error("query_engine.test.lane_window", "failed to build the parent frame", error)
                })?;
            let reads = SharedReads::publish(execution, |publication| publication.frame(parent.frame()))?;
            let lane_parent = parent;
            dispatch.execute_work(
                execution,
                &mut next_ordinal,
                |next_ordinal, execution| {
                    log.record(WindowEvent::Pulled);
                    let ordinal = *next_ordinal;
                    if ordinal == 6 {
                        return Ok(None);
                    }
                    *next_ordinal += 1;
                    if fault == CoordinatedFault::SaturatePoolBeforeFifthChunk && ordinal == 4 {
                        saturating_jobs = saturate_execution_class(execution.context(), &log)?;
                    }
                    Ok(Some(reads.with(ordinal)))
                },
                move |execution, chunk: SharedReadWork<usize>| {
                    let ordinal = chunk.work;
                    let runtime = execution.context().runtime()?;
                    work_log.record(WindowEvent::Started { ordinal, stream: runtime.stream().identity() });
                    let _finished = RecordOnDrop { log: Arc::clone(&work_log), event: WindowEvent::Finished(ordinal) };
                    // The read is queued before the chunk blocks, so a chunk
                    // that fails or is discarded has already read the parent.
                    let frame = lane_parent.frame().on(runtime.exec()).slice(ordinal, 1).map_err(|error| {
                        cudf_query_error("query_engine.test.lane_window", "failed to slice the parent frame", error)
                    })?;
                    work_log.wait_for(WindowEvent::Released(ordinal));
                    if fault == CoordinatedFault::PanicInFirstChunk && ordinal == 0 {
                        panic!("injected lane panic");
                    }
                    Ok(WindowOutput {
                        frame: GpuDataFrame::new(frame),
                        _dropped: RecordOnDrop {
                            log: Arc::clone(&work_log),
                            event: WindowEvent::OutputDropped(ordinal),
                        },
                    })
                },
                |_, execution, output| {
                    let coordinator = execution.context().runtime()?;
                    let frame = output.frame.frame();
                    assert!(frame.uses_stream(coordinator.stream()), "a committed frame is on the coordinator stream");
                    let values =
                        frame.series("ordinal").and_then(|series| series.to_vec_strict::<i64>()).map_err(|error| {
                            cudf_query_error("query_engine.test.lane_window", "failed to read the chunk frame", error)
                        })?;
                    let [ordinal] = values[..] else { panic!("a chunk frame holds one row, got {values:?}") };
                    log.record(WindowEvent::Committed(ordinal as usize));
                    if fault == CoordinatedFault::FailFirstCommit && ordinal == 0 {
                        return Err(QueryError::new(
                            QueryErrorCode::Internal,
                            "query_engine.test.injected_commit_failure",
                            "injected commit failure",
                        ));
                    }
                    Ok(())
                },
            )
        });
        let submissions = stream_submissions::finish();
        let foreign = submissions
            .iter()
            .filter(|entry| entry.stream == coordinator.0 && entry.thread != coordinator.1)
            .collect::<Vec<_>>();
        assert!(foreign.is_empty(), "a lane submitted to the coordinator's stream: {foreign:?}");
        let publications = submissions
            .iter()
            .filter(|entry| entry.stream == coordinator.0 && entry.kind == StreamSubmissionKind::Publish)
            .count();
        assert_eq!(publications, 1, "the chunks read one publication of the parent");
        (result, log.snapshot())
    });
    log.record(WindowEvent::SaturationReleased);
    for job in saturating_jobs {
        job.join().expect("a saturating job returns once released");
    }

    let coordinator = context.runtime().expect("the attempt is still open").stream().identity();
    let started = started_chunks(&events);
    assert!(started.iter().all(|(_, stream)| *stream != coordinator), "lanes run beside the coordinator stream");
    let mut started_ordinals = started.iter().map(|(ordinal, _)| *ordinal).collect::<Vec<_>>();
    started_ordinals.sort_unstable();
    let mut finished_ordinals = events
        .iter()
        .filter_map(|event| match event {
            WindowEvent::Finished(ordinal) => Some(*ordinal),
            _ => None,
        })
        .collect::<Vec<_>>();
    finished_ordinals.sort_unstable();
    assert_eq!(started_ordinals, finished_ordinals, "every started job is joined before the window returns");
    // The coordinator submits to a lane's stream when it takes the lane's
    // output, or frees it. Until then the lane takes no new work.
    let mut last_on_stream = HashMap::new();
    for (position, event) in events.iter().enumerate() {
        let WindowEvent::Started { ordinal, stream } = event else { continue };
        if let Some(earlier) = last_on_stream.insert(*stream, *ordinal) {
            let settled = events[..position].iter().any(|event| {
                *event == WindowEvent::Committed(earlier) || *event == WindowEvent::OutputDropped(earlier)
            });
            assert!(
                settled,
                "chunk {ordinal} started on the lane of chunk {earlier}, whose output the coordinator still held"
            );
        }
    }
    (result, events)
}

fn stream_of(started: &[(usize, usize)], ordinal: usize) -> usize {
    started.iter().find(|(chunk, _)| *chunk == ordinal).expect("the chunk started").1
}

/// A lane whose output waits for a smaller ordinal takes no new work until
/// that output commits. Chunks 1 and 3 finish first and wait for chunk 0. Once
/// 0 and 1 commit, chunks 4 and 5 must run on those two lanes: chunk 3 still
/// waits for chunk 2, and the coordinator has yet to submit to its stream.
#[test]
fn a_lane_takes_new_work_only_after_its_output_commits() {
    let backend = LaneBackendGuard::acquire_with_lanes(WINDOW_LANES).expect("lane backend lock acquires");
    let admitted = backend.admit(&literal_union_plan(), None).expect("lane attempt admits");
    let (result, events) = run_four_lane_window(admitted.context.context(), CoordinatedFault::None, |log| {
        log.wait_for_starts(&[0, 1, 2, 3]);
        for ordinal in [1, 3] {
            log.record(WindowEvent::Released(ordinal));
            log.wait_for(WindowEvent::Joined(ordinal));
        }
        log.record(WindowEvent::Released(0));
        log.wait_for_starts(&[4, 5]);
        for ordinal in [4, 5, 2] {
            log.record(WindowEvent::Released(ordinal));
        }
    });
    result.expect("every chunk commits");
    assert_eq!(committed_chunks(&events), (0..6).collect::<Vec<_>>(), "outputs commit in dispatch order");

    let started = started_chunks(&events);
    let mut initial_streams = (0..WINDOW_LANES).map(|ordinal| stream_of(&started, ordinal)).collect::<Vec<_>>();
    initial_streams.sort_unstable();
    initial_streams.dedup();
    assert_eq!(initial_streams.len(), WINDOW_LANES, "the initial chunks run on distinct lane streams");

    let mut reused = [stream_of(&started, 4), stream_of(&started, 5)];
    let mut committed = [stream_of(&started, 0), stream_of(&started, 1)];
    reused.sort_unstable();
    committed.sort_unstable();
    assert_eq!(
        reused,
        committed,
        "chunks 4 and 5 run on the lanes of committed chunks 0 and 1; chunk 2 still runs on {} and chunk 3 is uncommitted on {}",
        stream_of(&started, 2),
        stream_of(&started, 3)
    );
}

/// Runs a query on `backend` after an attempt whose dispatch failed.
fn assert_next_query_runs(backend: &LaneBackendGuard) {
    let plan = literal_union_plan();
    // One attempt is active at a time, so this admission also proves that the
    // failed attempt returned its grant.
    let healthy = backend.admit(&plan, None).expect("next query admits after a failed dispatch");
    let admitted_plan = admit_query_plan(
        &plan,
        healthy.context.context().statistical_aggregate_execution_mode(),
        healthy.context.context().planning_policy(),
    )
    .expect("next query plan admits");
    let output = execute_query_plan(healthy.context.context(), QueryExecutionRequest::admitted(&admitted_plan))
        .into_parts()
        .0
        .expect("next query executes after a failed dispatch");
    let QueryOutput::HostArrow(batch) = output else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(int32_values(&batch, 0), vec![Some(1), Some(2), Some(3)]);
}

/// Fails a four-lane window while chunks 1 and 3 are joined and chunk 2 still
/// runs, then runs a query on the same backend.
///
/// `trigger` causes the failure and returns a guard that stays alive until
/// chunk 2 is released. Chunk 2 is released only once the abort has dropped the
/// output of chunk 3, so the window always has a running job left to join.
/// Returns the error and the committed ordinals.
fn fail_four_lane_window<G>(
    fault: CoordinatedFault,
    expected_pulls: usize,
    trigger: impl FnOnce(&WindowLog, &ExecutionCancellation) -> G + Send,
) -> (QueryError, Vec<usize>) {
    let backend = LaneBackendGuard::acquire_with_lanes(WINDOW_LANES).expect("lane backend lock acquires");
    let plan = literal_union_plan();
    let (error, events) = {
        let admitted = backend.admit(&plan, None).expect("lane attempt admits");
        let context = admitted.context.context();
        let cancellation = context.cancellation().clone();
        let (result, events) = run_four_lane_window(context, fault, move |log| {
            log.wait_for_starts(&[0, 1, 2, 3]);
            for ordinal in [1, 3] {
                log.record(WindowEvent::Released(ordinal));
                log.wait_for(WindowEvent::Joined(ordinal));
            }
            let _guard = trigger(log, &cancellation);
            log.wait_for(WindowEvent::OutputDropped(3));
            log.record(WindowEvent::Released(2));
        });
        (result.expect_err("the window fails"), events)
    };

    let mut started = started_chunks(&events).iter().map(|(ordinal, _)| *ordinal).collect::<Vec<_>>();
    started.sort_unstable();
    assert_eq!(started, [0, 1, 2, 3], "no chunk starts after the failure, and none starts twice");
    let pulls = events.iter().filter(|event| **event == WindowEvent::Pulled).count();
    assert_eq!(pulls, expected_pulls, "the coordinator pulls no input after the failure");

    assert_next_query_runs(&backend);

    (error, committed_chunks(&events))
}

/// A run is cancelled after two lanes took new work. Chunk 3 still waits for
/// chunk 2 then, and its lane stays without work until the coordinator has
/// dropped its output. No committed chunk runs again.
#[test]
fn a_failure_after_lanes_took_new_work_keeps_the_lane_of_an_uncommitted_output_idle() {
    let backend = LaneBackendGuard::acquire_with_lanes(WINDOW_LANES).expect("lane backend lock acquires");
    let (error, events) = {
        let admitted = backend.admit(&literal_union_plan(), None).expect("lane attempt admits");
        let context = admitted.context.context();
        let cancellation = context.cancellation().clone();
        let (result, events) = run_four_lane_window(context, CoordinatedFault::None, move |log| {
            log.wait_for_starts(&[0, 1, 2, 3]);
            for ordinal in [1, 3] {
                log.record(WindowEvent::Released(ordinal));
                log.wait_for(WindowEvent::Joined(ordinal));
            }
            log.record(WindowEvent::Released(0));
            log.wait_for_starts(&[4, 5]);
            cancellation.cancel();
            for ordinal in [4, 5, 2] {
                log.record(WindowEvent::Released(ordinal));
            }
        });
        (result.expect_err("the window fails"), events)
    };
    assert_eq!(error.code(), QueryErrorCode::Cancelled);
    assert_eq!(committed_chunks(&events), [0, 1], "the chunks committed before the cancellation commit once");
    let mut started = started_chunks(&events).iter().map(|(ordinal, _)| *ordinal).collect::<Vec<_>>();
    started.sort_unstable();
    assert_eq!(started, (0..6).collect::<Vec<_>>(), "no chunk starts twice");
    assert_next_query_runs(&backend);
}

/// A failed commit is not retried, and the outputs behind it never commit.
#[test]
fn commit_failure_discards_later_outputs_and_joins_running_lanes() {
    let (error, committed) = fail_four_lane_window(CoordinatedFault::FailFirstCommit, 4, |log, _| {
        log.record(WindowEvent::Released(0));
    });
    assert_eq!(error.operation(), "query_engine.test.injected_commit_failure");
    assert_eq!(committed, [0], "only the failing commit was attempted");
}

/// A lane panic reaches the caller as the pool's typed error.
#[test]
fn lane_panic_discards_completed_outputs_and_joins_running_lanes() {
    let (error, committed) = fail_four_lane_window(CoordinatedFault::PanicInFirstChunk, 4, |log, _| {
        log.record(WindowEvent::Released(0));
    });
    assert_eq!(error.code(), QueryErrorCode::Internal);
    assert_eq!(error.fact_value("reason"), Some("job_panicked"));
    assert!(committed.is_empty(), "nothing commits past the panicked head chunk");
}

/// Cancellation stops the window even when the head chunk completes after it.
#[test]
fn cancellation_discards_completed_outputs_and_joins_running_lanes() {
    let (error, committed) = fail_four_lane_window(CoordinatedFault::None, 4, |log, cancellation| {
        cancellation.cancel();
        log.record(WindowEvent::Released(0));
    });
    assert_eq!(error.code(), QueryErrorCode::Cancelled);
    assert!(committed.is_empty(), "no output commits after cancellation");
}

/// A failed readiness fence of the head chunk carries its ordinal, although
/// chunks 1 and 3 completed before it.
#[test]
fn readiness_failure_discards_completed_outputs_and_joins_running_lanes() {
    let (error, committed) = fail_four_lane_window(CoordinatedFault::None, 4, |log, _| {
        let fault = EventSynchronizeFault::inject();
        log.record(WindowEvent::Released(0));
        fault
    });
    assert_eq!(error.operation(), "query_engine.compiled.chunk_readiness_sync");
    assert_eq!(error.fact_value("chunk_ordinal"), Some("0"));
    assert!(committed.is_empty(), "no output commits after the head fence fails");
}

/// A refused submission keeps the commits made before it and discards the
/// output that still waits for chunk 2.
#[test]
fn refused_submission_discards_completed_outputs_and_joins_running_lanes() {
    let (error, committed) = fail_four_lane_window(CoordinatedFault::SaturatePoolBeforeFifthChunk, 5, |log, _| {
        log.record(WindowEvent::Released(0));
    });
    assert_eq!(error.code(), QueryErrorCode::ServiceOverloaded);
    assert_eq!(error.fact_value("reason"), Some("gpu_execution_pool_class_saturated"));
    assert_eq!(committed, [0, 1], "the chunks before the refused submission commit once");
}

/// A lane that panics after it has read the parent leaves reads that nobody
/// saw complete. While its stream cannot be drained either, the parent is
/// never freed and the device takes no more work.
#[test]
fn a_lane_that_cannot_be_drained_keeps_the_published_parent_and_closes_the_device() {
    use cudf::{
        DeviceId,
        runtime::{DeviceHealthStatus, device_health_snapshot},
        testing::stream::StreamSynchronizeFault,
    };

    let backend = LaneBackendGuard::acquire_with_lanes(WINDOW_LANES).expect("lane backend lock acquires");
    let fault = Mutex::new(None);
    {
        let admitted = backend.admit(&literal_union_plan(), None).expect("lane attempt admits");
        let (result, _) =
            run_four_lane_window(admitted.context.context(), CoordinatedFault::PanicInFirstChunk, |log| {
                log.wait_for_starts(&[0, 1, 2, 3]);
                *fault.lock().expect("fault slot") = Some(StreamSynchronizeFault::inject());
                for ordinal in 0..WINDOW_LANES {
                    log.record(WindowEvent::Released(ordinal));
                }
            });
        let error = result.expect_err("the window fails");
        assert_eq!(error.fact_value("reason"), Some("job_panicked"));
        // The attempt ends here, while no stream can be synchronized.
    }

    let deadline = Instant::now() + Duration::from_secs(20);
    while device_health_snapshot(DeviceId::DEFAULT).status() != DeviceHealthStatus::Unhealthy {
        assert!(Instant::now() < deadline, "the reads that cannot be proven complete close the device");
        std::thread::yield_now();
    }
    drop(fault);
    assert!(device_health_snapshot(DeviceId::DEFAULT).quarantined_teardown_count() > 0, "the parent is kept");
    backend.admit(&literal_union_plan(), None).map(drop).expect_err("the device admits no further attempt");
}

/// Names one lane input's columns. A series given twice is one column under two names.
fn lane_input(columns: &[(&str, &Series)]) -> ResidentGpuFrame {
    let frame = DataFrame::from_series(columns.iter().map(|(name, series)| (*name, (*series).clone())))
        .expect("lane input frame");
    let bytes = frame.host_layout_bytes().expect("lane input layout") as u64;
    ResidentGpuFrame::with_device_bytes(GpuDataFrame::new(frame), bytes)
}

fn series(runtime: &Runtime, values: std::ops::Range<i64>) -> Series {
    runtime.series(&values.collect::<Vec<_>>()).expect("lane input column")
}

fn allocations(frame: &DataFrame) -> Vec<usize> {
    frame.backing_allocation_pointers().expect("device buffers are observable")
}

fn int64_columns(frame: &DataFrame) -> Vec<Vec<i64>> {
    let batch = frame.to_record_batch().expect("frame downloads");
    (0..batch.num_columns())
        .map(|column| int64_values(&batch, column).into_iter().map(|value| value.expect("no NULL")).collect())
        .collect()
}

/// Bytes of frozen resident outputs the backend's device still charges.
fn frozen_resident_bytes(backend: &GpuBackendSession) -> u64 {
    backend.diagnostics().expect("backend diagnostics").ledgers[0].frozen_resident_bytes
}

/// The output of an attempt that has ended, as a later query receives it, and the stream that
/// produced it.
fn other_querys_output(
    guard: &LaneBackendGuard,
    output: impl FnOnce(&Runtime) -> GpuDataFrame,
) -> (GpuResultHandle, usize) {
    let producer = guard.admit(&literal_union_plan(), None).expect("producer attempt admits");
    let context = producer.context.context();
    let runtime = context.runtime().expect("producer runtime");
    let output = resident_output(context, output(&runtime));
    producer._handle.commit_test_attempt(AttemptOutcome::Succeeded);
    (output, runtime.stream().identity())
}

/// Binds `frame` of int64 columns as an output of `context`'s attempt, the way the compiled
/// executor does.
fn resident_output(context: &ExecutionContext, frame: GpuDataFrame) -> GpuResultHandle {
    let owner = context
        .memory_grant()
        .expect("producer grant access")
        .expect("producer grant")
        .retain_resident_owner_for_test(frame.device_allocated_size_bytes().expect("output bytes"))
        .expect("the output fits the producer cap");
    let names = frame.frame().column_names();
    let fields = names.iter().map(|name| Field::new(*name, DataType::Int64, false)).collect::<Vec<_>>();
    let schema = Arc::new(Schema::new(fields));
    GpuResultHandle::new_with_resident_owner(context, frame, schema, owner).expect("resident output owner")
}

/// A lane reads another query's resident output in place. Neither the lane nor the coordinator
/// submits an event to the producer's stream, and the output stays charged until the coordinator
/// has seen the lane's reads complete, although every handle is gone while they still run.
#[test]
fn a_lane_reads_another_querys_resident_output_without_its_stream() {
    let guard = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let plan = literal_union_plan();
    let (output, producer_stream) = other_querys_output(&guard, |runtime| {
        let frame = lane_input(&[("v", &series(runtime, 0..1_000))]).frame;
        // The first launch of a kernel can wait for every stream, so the slice the lane makes on
        // a held stream runs once before.
        drop(frame.frame().on(runtime.exec()).slice(0, 10).expect("the producer slices its output"));
        frame
    });
    // One attempt is active at a time, so this admission follows the producer's release.
    let admitted = guard.admit(&plan, None).expect("reader attempt admits");
    let backend = guard.backend.borrow().as_ref().expect("lane backend is installed").1.session_capability();
    let deadline = Instant::now() + Duration::from_secs(10);
    while frozen_resident_bytes(&backend) == 0 {
        assert!(Instant::now() < deadline, "the producer's output freezes");
        std::thread::yield_now();
    }
    let frozen = frozen_resident_bytes(&backend);

    let context: &ExecutionContext = admitted.context.context();
    let metrics = ExecutionMetrics::detached("lane-resident-input");
    let mut execution = BoundedExecutionAttempt::new(context, context.device_budget_bytes(), &metrics);
    let frame = output.into_gpu_frame();
    let device_bytes = frame.device_allocated_size_bytes().expect("output bytes");
    let mut input = Some(ResidentGpuFrame::with_device_bytes(frame, device_bytes));
    let mut committed = Vec::new();
    let (held, holding) = mpsc::channel();
    let coordinator =
        (context.runtime().expect("coordinator runtime").stream().identity(), std::thread::current().id());
    assert_ne!(coordinator.0, producer_stream, "the output keeps its stream out of the pool");
    reset_event_observation_for_test();
    stream_submissions::start();
    std::thread::scope(|scope| {
        let backend = &backend;
        let observer = scope.spawn(move || {
            let held: HeldStream = holding.recv().expect("the lane holds its stream");
            let deadline = Instant::now() + Duration::from_secs(20);
            while event_synchronize_count_for_test() == 0 {
                assert!(Instant::now() < deadline, "the coordinator waits for the lane's work");
                std::thread::yield_now();
            }
            let charged = frozen_resident_bytes(backend);
            held.release();
            charged
        });
        AggregateLaneDispatch::with_available_lanes(&mut execution, |dispatch, execution| {
            dispatch.execute_work(
                execution,
                &mut committed,
                |_, _| Ok(input.take()),
                move |execution, input| {
                    let lane = execution.context().runtime()?;
                    let worker = (lane.stream().identity(), std::thread::current().id());
                    assert!(worker.0 != coordinator.0 && worker.1 != coordinator.1, "the work runs on a lane");
                    held.send(HeldStream::new(&lane)).expect("the observer receives the held stream");
                    let slice = input.frame.frame().on(lane.exec()).slice(0, 10).expect("the lane slices the output");
                    // The last frame that names the output goes before the lane has read it.
                    drop(input);
                    Ok(GpuDataFrame::new(slice))
                },
                |committed, _, output| {
                    committed.extend(int64_columns(output.frame()));
                    Ok(())
                },
            )
        })
        .expect("the work runs on a lane");
        assert_eq!(observer.join().expect("observer thread"), frozen, "a queued read keeps the output charged");
    });
    let log = stream_submissions::finish();
    assert_eq!(committed, [(0..10).collect::<Vec<_>>()]);
    assert_eq!(frozen_resident_bytes(&backend), 0, "the committed chunk was the last reader");
    // The release of the output, once its last reader is done, is the one submission its stream takes.
    let on_producer_stream = log
        .iter()
        .filter(|entry| entry.stream == producer_stream && entry.kind != StreamSubmissionKind::Free)
        .collect::<Vec<_>>();
    assert!(on_producer_stream.is_empty(), "the dispatch used the producer's stream: {on_producer_stream:?}");
}

/// Reads `output` as the input of `execution`'s query, the way a resident source does.
fn read_as_input(execution: &mut BoundedExecutionAttempt<'_>, output: GpuResultHandle) -> ResidentGpuFrame {
    let source = GpuResidentSource::new("input", Arc::clone(output.schema()));
    let inputs = GpuResidentInputMap::from_iter([("input".to_string(), output)]);
    execute_bounded_gpu_resident_source(execution, &source, &inputs).expect("the query reads its resident input")
}

/// What the streams saw while lanes ran. Host waits are not compared: the
/// count is process-wide, and the cleanup of an earlier attempt's stream adds
/// to it from its own thread.
struct LaneReads {
    /// Reads of another stream's storage that a grant covered.
    leased: usize,
    log: Vec<StreamSubmission>,
}

impl LaneReads {
    fn observe<T>(work: impl FnOnce() -> T) -> (T, Self) {
        let leased = stream_submissions::leased_read_count();
        stream_submissions::start();
        let output = work();
        let log = stream_submissions::finish();
        let leased = stream_submissions::leased_read_count() - leased;
        (output, Self { leased, log })
    }

    /// Everything submitted to `stream` except the release of its storage.
    fn submissions_to(&self, stream: usize) -> Vec<&StreamSubmission> {
        self.log.iter().filter(|entry| entry.stream == stream && entry.kind != StreamSubmissionKind::Free).collect()
    }
}

/// How the build input of a hash join reaches the build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HashBuildInput {
    Frame,
    /// A stream of one frame, which the build keeps whole.
    FrameStream,
}

/// Joins four probe chunks on lanes with one hash build over `build`. Returns the joined rows,
/// what the build did and what the probe did.
fn probe_hash_build_on_lanes(
    execution: &mut BoundedExecutionAttempt<'_>,
    build: ResidentGpuFrame,
    input: HashBuildInput,
) -> (Vec<Vec<i64>>, LaneReads, LaneReads) {
    const CHUNKS: i64 = 4;
    const CHUNK_ROWS: i64 = 100;
    let node_id = NodeId::from_index_for_test(2);
    let node = JoinNode {
        inputs: [NodeId::from_index_for_test(0), NodeId::from_index_for_test(1)],
        spec: JoinSpec::new(
            JoinType::Inner,
            vec![JoinKey::new(ColumnRef::input(0, "k", "k"), ColumnRef::input(1, "k", "k"))],
        )
        .with_build_side(JoinSide::Right)
        .with_output_projection(vec![
            JoinOutputColumn::left(ColumnRef::input(0, "k", "k"), "k"),
            JoinOutputColumn::right(ColumnRef::input(1, "v", "v"), "v"),
        ]),
    };
    let build = match input {
        HashBuildInput::Frame => build,
        HashBuildInput::FrameStream => {
            let outcome = consume_bounded_join_build_input_stream(
                execution,
                node_id,
                &node,
                BoundedJoinBuildInputStream::Frames(ResidentFrameStreamPayload::new(vec![build])),
                JoinBuildInputMode::KeyedHash,
                &mut |_, _| Ok(None),
            );
            let Ok(BoundedJoinBuildStreamOutcome::Materialized(build)) = outcome else {
                panic!("an undecided build stays one frame");
            };
            build
        },
    };
    let (build, build_reads) = LaneReads::observe(|| {
        execute_bounded_compiled_join_build_from_resident_frame(
            execution,
            node_id,
            &node,
            None,
            JoinStrategy::ReusableHashEqui,
            PlanningPolicy::default().keyed_hash_join,
            build,
        )
        .expect("the hash build runs")
    });
    let runtime = execution.context().runtime().expect("coordinator runtime");
    let chunks = (0..CHUNKS)
        .map(|chunk| lane_input(&[("k", &series(&runtime, chunk * CHUNK_ROWS..(chunk + 1) * CHUNK_ROWS))]))
        .collect();
    let (probe, reads) = LaneReads::observe(|| {
        AggregateLaneDispatch::with_available_lanes(execution, |dispatch, execution| {
            assert!(dispatch.width() >= 2, "the chunks run on lanes");
            execute_bounded_compiled_join_probe_from_frame_stream(
                execution,
                node_id,
                &node,
                build,
                ResidentFrameStreamPayload::new(chunks),
                JoinOutputConsumer::Frame,
                Some(dispatch),
            )
        })
        .expect("the probe runs on lanes")
    });
    let joined = execute_bounded_compiled_join_materialize(execution, node_id, &node, probe, None)
        .expect("the join output materializes");
    (int64_columns(joined.frame.frame()), build_reads, reads)
}

/// The build input of the hash joins below: keys `0..rows` and values from 5,000 up.
fn hash_build_columns(runtime: &Runtime, rows: i64) -> ResidentGpuFrame {
    lane_input(&[
        ("k", &series(runtime, 0..rows)),
        ("unused", &series(runtime, 0..rows)),
        ("v", &series(runtime, 5_000..5_000 + rows)),
    ])
}

/// Joins with a build of `rows` rows that the coordinator produced, then with the same build as
/// `output` of another query. The two joins agree in rows and leased reads, and nothing
/// but the release of the output is submitted to the stream that produced it.
fn assert_hash_join_leaves_the_producers_stream_alone(
    guard: &LaneBackendGuard,
    input: HashBuildInput,
    rows: i64,
    (output, producer_stream): (GpuResultHandle, usize),
) {
    let joined = rows.min(400);
    let expected = [(0..joined).collect::<Vec<_>>(), (5_000..5_000 + joined).collect()];
    let admitted = guard.admit(&literal_union_plan(), None).expect("reader attempt admits");
    let context: &ExecutionContext = admitted.context.context();
    let metrics = ExecutionMetrics::detached("lane-hash-build");
    let mut execution = BoundedExecutionAttempt::new(context, context.device_budget_bytes(), &metrics);
    let coordinator = context.runtime().expect("coordinator runtime");
    assert_ne!(coordinator.stream().identity(), producer_stream, "the output keeps its stream out of the pool");

    let (own_rows, _, own) = probe_hash_build_on_lanes(&mut execution, hash_build_columns(&coordinator, rows), input);
    assert_eq!(own_rows, expected);
    let build = read_as_input(&mut execution, output);
    let (foreign_rows, build_reads, foreign) = probe_hash_build_on_lanes(&mut execution, build, input);
    assert_eq!(foreign_rows, expected);

    let submitted = foreign.submissions_to(producer_stream);
    assert!(submitted.is_empty(), "{input:?}: the probe used the producer's stream: {submitted:?}");
    let submitted = build_reads.submissions_to(producer_stream);
    assert!(submitted.is_empty(), "{input:?}: the build used the producer's stream: {submitted:?}");
    assert!(own.leased > 0, "{input:?}: the lanes read the coordinator's build under a grant");
    assert_eq!(
        foreign.leased, own.leased,
        "{input:?}: as many reads are leased as over the coordinator's own build, so none fell back to a host wait"
    );
}

/// The build of a hash join can hold columns of another query's resident output. The lanes that
/// probe it read those columns under grants, as they read a build the coordinator produced.
#[test]
fn hash_probe_lanes_read_another_querys_build_without_its_stream() {
    let guard = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    for input in [HashBuildInput::Frame, HashBuildInput::FrameStream] {
        let output = other_querys_output(&guard, |runtime| hash_build_columns(runtime, 1_000).frame);
        assert_hash_join_leaves_the_producers_stream_alone(&guard, input, 1_000, output);
    }
}

/// An empty output holds no device memory, so no resident owner publishes it or could grant a read,
/// and its stream can serve another query. The reader takes empty columns of its own.
#[test]
fn hash_probe_lanes_read_another_querys_empty_build_without_its_stream() {
    let guard = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let (empty, _stream_holder, producer_stream) = {
        let producer = guard.admit(&literal_union_plan(), None).expect("producer attempt admits");
        let context = producer.context.context();
        let runtime = context.runtime().expect("producer runtime");
        let empty = resident_output(context, hash_build_columns(&runtime, 0).frame);
        // A second output keeps the stream out of the pool, so the reader gets another one.
        let holder = resident_output(context, hash_build_columns(&runtime, 1).frame);
        producer._handle.commit_test_attempt(AttemptOutcome::Succeeded);
        (empty, holder, runtime.stream().identity())
    };
    assert_hash_join_leaves_the_producers_stream_alone(&guard, HashBuildInput::Frame, 0, (empty, producer_stream));
}

/// What the work of a lane saw of its input.
#[derive(Debug)]
struct LaneView {
    on_lane_stream: bool,
    on_coordinator_stream: bool,
    allocations: Vec<usize>,
    columns: Vec<Vec<i64>>,
    /// Device copies the process made between the dispatch and this work.
    device_copies: usize,
}

/// Runs one work item that owns `input` on a lane of `context`.
fn view_on_a_lane(context: &ExecutionContext, input: ResidentGpuFrame) -> LaneView {
    let metrics = ExecutionMetrics::detached("lane-input-handoff");
    let mut execution = BoundedExecutionAttempt::new(context, context.device_budget_bytes(), &metrics);
    let coordinator = context.runtime().expect("coordinator runtime").stream().clone();
    let copies_before = device_to_device_copy_count_for_test();
    let (view, viewed) = mpsc::channel();
    AggregateLaneDispatch::with_available_lanes(&mut execution, |dispatch, execution| {
        dispatch.execute_work(
            execution,
            &mut Some(input),
            |input, _| Ok(input.take()),
            move |execution, input| {
                let device_copies = device_to_device_copy_count_for_test() - copies_before;
                let lane = execution.context().runtime()?;
                let frame = input.frame.frame();
                view.send(LaneView {
                    on_lane_stream: frame.uses_stream(lane.stream()),
                    on_coordinator_stream: frame.uses_stream(&coordinator),
                    allocations: allocations(frame),
                    columns: int64_columns(frame),
                    device_copies,
                })
                .expect("the test receives the view");
                Ok(())
            },
            |_, _, ()| Ok(()),
        )
    })
    .expect("the work runs on a lane");
    viewed.try_recv().expect("the work ran once")
}

/// A frame its work owns alone reaches the lane in its own buffers, one column listed under two
/// names included. A column that the caller still shares is copied once, and the caller's frame
/// keeps the original on the coordinator stream. A frame on a stream of neither side stays there.
#[test]
fn a_lane_takes_over_the_buffers_its_input_owns_alone_and_copies_shared_ones() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    let admitted = backend.admit(&literal_union_plan(), None).expect("lane attempt admits");
    let context: &ExecutionContext = admitted.context.context();
    let coordinator = context.runtime().expect("coordinator runtime");
    let (a, b) = ((0..1_000).collect::<Vec<i64>>(), (5_000..6_000).collect::<Vec<i64>>());

    let input = lane_input(&[("a", &series(&coordinator, 0..1_000)), ("b", &series(&coordinator, 5_000..6_000))]);
    let original = allocations(input.frame.frame());
    assert_eq!(original.len(), 2);
    let view = view_on_a_lane(context, input);
    assert!(view.on_lane_stream && !view.on_coordinator_stream, "{view:?}");
    assert_eq!((view.device_copies, &view.allocations), (0, &original), "an owned frame keeps its buffers");
    assert_eq!(view.columns, [a.clone(), b.clone()]);

    let twice = {
        let column = series(&coordinator, 0..1_000);
        lane_input(&[("a", &column), ("again", &column)])
    };
    let original = allocations(twice.frame.frame());
    assert_eq!(original.len(), 1);
    let view = view_on_a_lane(context, twice);
    assert!(view.on_lane_stream && !view.on_coordinator_stream, "{view:?}");
    assert_eq!((view.device_copies, &view.allocations), (0, &original), "two names of one owned column are one owner");
    assert_eq!(view.columns, [a.clone(), a.clone()]);

    // The caller keeps column `a`, which the input lists twice, and not `b`.
    let (kept, input, owned) = {
        let (shared, owned) = (series(&coordinator, 0..1_000), series(&coordinator, 5_000..6_000));
        let owned_allocations = allocations(lane_input(&[("b", &owned)]).frame.frame());
        let input = lane_input(&[("a", &shared), ("again", &shared), ("b", &owned)]);
        (lane_input(&[("a", &shared)]), input, owned_allocations)
    };
    let original = allocations(kept.frame.frame());
    let view = view_on_a_lane(context, input);
    assert!(view.on_lane_stream && !view.on_coordinator_stream, "{view:?}");
    assert_eq!(view.device_copies, 1, "the input had a shared column");
    assert_eq!(view.allocations.len(), 2, "the shared column is copied once for both of its names");
    assert!(view.allocations.contains(&owned[0]), "the column the input owns alone keeps its buffer");
    assert!(!view.allocations.contains(&original[0]), "the lane holds a copy of the shared column");
    assert_eq!(view.columns, [a.clone(), a.clone(), b]);
    let kept = kept.frame.frame();
    assert!(kept.uses_stream(coordinator.stream()), "the caller's frame stays on the coordinator stream");
    assert_eq!((allocations(kept), int64_columns(kept)), (original, vec![a.clone()]));

    let elsewhere = Runtime::new().expect("a runtime on a stream of its own");
    let input = lane_input(&[("a", &series(&elsewhere, 0..1_000))]);
    let original = allocations(input.frame.frame());
    let view = view_on_a_lane(context, input);
    assert!(!view.on_lane_stream && !view.on_coordinator_stream, "{view:?}");
    assert_eq!((view.device_copies, view.allocations, view.columns), (0, original, vec![a]));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FailureAfterHandoff {
    /// The pool refuses the job whose input was just moved.
    RefusedSubmission,
    /// The coordinator fails to pull the input after the moved one.
    NextInput,
}

/// A dispatch that fails once an input moved to its lane returns the failure and releases the input.
/// The frame that shared a column with the input stays readable, and the next query runs.
#[test]
fn a_dispatch_that_fails_after_the_handoff_releases_its_input() {
    let backend = LaneBackendGuard::acquire().expect("lane backend lock acquires");
    for failure in [FailureAfterHandoff::RefusedSubmission, FailureAfterHandoff::NextInput] {
        let admitted = backend.admit(&literal_union_plan(), None).expect("lane attempt admits");
        let context: &ExecutionContext = admitted.context.context();
        let coordinator = context.runtime().expect("coordinator runtime");
        let shared = series(&coordinator, 0..1_000);
        let mut inputs = Some(vec![
            lane_input(&[("owned", &series(&coordinator, 5_000..6_000))]),
            lane_input(&[("shared", &shared)]),
        ]);

        let metrics = ExecutionMetrics::detached("lane-input-failure");
        let mut execution = BoundedExecutionAttempt::new(context, context.device_budget_bytes(), &metrics);
        let log = Arc::new(WindowLog::default());
        let mut saturating_jobs = Vec::new();
        let copies_before = device_to_device_copy_count_for_test();
        let error = AggregateLaneDispatch::with_available_lanes(&mut execution, |dispatch, execution| {
            dispatch.execute_work(
                execution,
                &mut inputs,
                |inputs, execution| {
                    if failure == FailureAfterHandoff::RefusedSubmission {
                        saturating_jobs = saturate_execution_class(execution.context(), &log)?;
                    }
                    inputs.take().map(Some).ok_or_else(|| {
                        QueryError::new(
                            QueryErrorCode::Internal,
                            "query_engine.test.injected_input_failure",
                            "injected input failure",
                        )
                    })
                },
                |_, inputs: Vec<ResidentGpuFrame>| {
                    assert_eq!(int64_columns(inputs[0].frame.frame()), [(5_000..6_000).collect::<Vec<_>>()]);
                    Ok(())
                },
                |_, _, ()| panic!("a failed dispatch commits nothing"),
            )
        })
        .expect_err("the dispatch fails");
        log.record(WindowEvent::SaturationReleased);
        for job in saturating_jobs {
            job.join().expect("a saturating job returns once released");
        }

        match failure {
            FailureAfterHandoff::RefusedSubmission => assert_eq!(error.code(), QueryErrorCode::ServiceOverloaded),
            FailureAfterHandoff::NextInput => {
                assert_eq!(error.operation(), "query_engine.test.injected_input_failure");
            },
        }
        assert_eq!(
            device_to_device_copy_count_for_test() - copies_before,
            1,
            "{failure:?}: the input had moved, which copied its shared column"
        );
        assert_eq!(int64_columns(lane_input(&[("shared", &shared)]).frame.frame()), [(0..1_000).collect::<Vec<_>>()]);
        drop((shared, coordinator));
        drop(admitted);
        assert_next_query_runs(&backend);
    }
}

/// Runs `test` on its own thread and aborts the process when it does not return in time. A lane job
/// that waits for an answer that never comes cannot be joined, and a process that exits with such a
/// job waits for it, so a panic would report the failure and then hang.
fn within_window_wait(test: impl FnOnce() + Send + 'static) {
    let (finished, is_finished) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        test();
        let _ = finished.send(());
    });
    if is_finished.recv_timeout(2 * WINDOW_WAIT) == Err(mpsc::RecvTimeoutError::Timeout) {
        eprintln!("a lane job or its coordinator still waits after {:?}", 2 * WINDOW_WAIT);
        std::process::abort();
    }
    if let Err(panic) = thread.join() {
        resume_unwind(panic);
    }
}

/// What the coordinator does while a lane job asks it for room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoordinatorState {
    /// It waits for the job to complete.
    AwaitsCompletion,
    /// The query cap rejected a step of its own, which waits for a job of the attempt to end.
    AwaitsJobEndInStep,
    /// It fails to pull the next input and joins the job.
    Aborts,
}

const ROOM_STAGE: &str = "query_engine.test.lane_room";

fn cap_rejection(failed_allocation_bytes: u64) -> QueryError {
    QueryError::new(QueryErrorCode::QueryMemoryLimitExceeded, ROOM_STAGE, "query cap rejected the step")
        .with_failed_allocation_bytes(failed_allocation_bytes)
}

/// The query cap rejects a step of a lane job once while the coordinator stores a batch on its own
/// stream. An eviction on the lane's stream moves nothing, so only the coordinator can move the
/// batch. It does so wherever it waits, and the step runs again. A coordinator that aborts moves
/// nothing, and the step fails without holding up the join.
fn a_rejected_lane_step_asks_its_coordinator_for_room(state: CoordinatorState) {
    let shape = LaneBackendShape { lanes: 2, host_spill_limit_bytes: 64 << 20 };
    let backend = LaneBackendGuard::acquire_with_shape(shape).expect("lane backend lock acquires");
    let admitted = backend.admit(&literal_union_plan(), None).expect("lane attempt admits");
    let context: &ExecutionContext = admitted.context.context();
    let store = context.attempt_batches();
    let input = lane_input(&[("v", &series(&context.runtime().expect("coordinator runtime"), 0..1_000))]);
    let bytes = input.device_bytes();
    let waiting = store.insert(input.frame, bytes, NextUse::new(0, 0));

    let metrics = ExecutionMetrics::detached("lane-room");
    let mut execution = BoundedExecutionAttempt::new(context, context.device_budget_bytes(), &metrics);
    // What the store held at each run of the lane's step.
    let lane_runs = Arc::new(Mutex::new(Vec::<AttemptBatchUsage>::new()));
    let (rejects, lane_rejects) = mpsc::channel();
    let mut coordinator_runs = 0;
    let result = AggregateLaneDispatch::with_available_lanes(&mut execution, |dispatch, execution| {
        let lane_runs = Arc::clone(&lane_runs);
        dispatch.execute_work(
            execution,
            &mut 0,
            |pulls, execution| {
                *pulls += 1;
                if *pulls == 1 {
                    return Ok(Some(()));
                }
                if state == CoordinatorState::AwaitsCompletion {
                    return Ok(None);
                }
                lane_rejects.recv_timeout(WINDOW_WAIT).expect("the lane's step is rejected");
                if state == CoordinatorState::Aborts {
                    return Err(QueryError::new(QueryErrorCode::Internal, ROOM_STAGE, "injected input failure"));
                }
                // The rejection names no bytes, so only the end of the lane's job lets it run again.
                run_step(execution, ROOM_STAGE, |_| {
                    coordinator_runs += 1;
                    if coordinator_runs == 1 { Err(cap_rejection(0)) } else { Ok(None) }
                })
            },
            move |execution, ()| {
                run_step(execution, ROOM_STAGE, |execution| {
                    let store = execution.context().attempt_batches();
                    let first = {
                        let mut runs = lane_runs.lock().expect("lane runs lock is not poisoned");
                        runs.push(store.usage());
                        runs.len() == 1
                    };
                    if !first {
                        return Ok(());
                    }
                    let spare = Spare::UsedBefore(NextUse::new(0, 0));
                    let own = execution.context().evict_attempt_batches(u64::MAX, spare, execution.metrics())?;
                    assert_eq!(own.freed_bytes, 0, "no stored batch is bound to the lane's stream");
                    // Only some coordinator states listen.
                    let _ = rejects.send(());
                    Err(cap_rejection(bytes))
                })
            },
            |_, _, ()| Ok(()),
        )
    });

    let lane_runs = lane_runs.lock().expect("lane runs lock is not poisoned");
    let device_bytes = lane_runs.iter().map(|usage| usage.stored_bytes).collect::<Vec<_>>();
    let spilled = metrics.snapshot().host_spilled_batches;
    if state == CoordinatorState::Aborts {
        let error = result.expect_err("the input failure ends the dispatch");
        assert_eq!(error.code(), QueryErrorCode::Internal);
        assert_eq!((device_bytes, spilled), (vec![bytes], 0), "an aborting coordinator moves nothing");
        assert_eq!(store.usage().stored_bytes, bytes);
    } else {
        result.expect("the step fits once the batch moved");
        assert_eq!((device_bytes, spilled), (vec![bytes, 0], 1), "the step runs again once the batch moved");
        assert!(lane_runs[1].host_bytes >= bytes, "the batch waits in host memory: {lane_runs:?}");
    }
    assert_eq!(coordinator_runs, if state == CoordinatorState::AwaitsJobEndInStep { 2 } else { 0 });
    let pin = waiting.pin(&metrics).expect("the batch is read back");
    assert_eq!(int64_columns(pin.frame().frame()), [(0..1_000).collect::<Vec<_>>()]);
}

#[test]
fn a_coordinator_awaiting_a_completion_makes_room_for_a_lane() {
    within_window_wait(|| a_rejected_lane_step_asks_its_coordinator_for_room(CoordinatorState::AwaitsCompletion));
}

#[test]
fn a_coordinator_whose_own_step_waits_makes_room_for_a_lane() {
    within_window_wait(|| a_rejected_lane_step_asks_its_coordinator_for_room(CoordinatorState::AwaitsJobEndInStep));
}

#[test]
fn an_aborting_coordinator_releases_a_lane_that_asks_for_room() {
    within_window_wait(|| a_rejected_lane_step_asks_its_coordinator_for_room(CoordinatorState::Aborts));
}

/// A top-k whose input leaves no room to sort it whole splits it into ranges,
/// and each lane sorts its range out of the one parent. The coordinator
/// publishes the parent once, and no lane records an event on its stream,
/// makes it wait or frees its storage. A parent that is another query's
/// resident output is read the same way, and nothing but its release is
/// submitted to the stream that produced it.
#[test]
fn the_lanes_of_a_topk_slice_one_published_parent() {
    use query_planning::{
        expr::{SortExpr, SortSpec},
        plan::{LimitNode, SortNode},
    };

    use crate::exec::bounded::final_sort::execute_final_sort_node_with_retry;

    const ROWS: i64 = 60_000;
    let backend = LaneBackendGuard::acquire_with_lanes(WINDOW_LANES).expect("lane backend lock acquires");
    // Descending keys put the rows the top-k keeps into the last range.
    let keys = |runtime: &Runtime| {
        let keys = runtime.series(&(0..ROWS).rev().collect::<Vec<_>>()).expect("top-k keys");
        lane_input(&[("k", &keys)])
    };
    let (output, producer_stream) = other_querys_output(&backend, |runtime| keys(runtime).frame);
    let plan = literal_union_plan();
    let admitted = backend.admit(&plan, None).expect("lane attempt admits");
    let context = admitted.context.context();
    let runtime = context.runtime().expect("coordinator runtime");
    let coordinator = (runtime.stream().identity(), std::thread::current().id());
    assert_ne!(coordinator.0, producer_stream, "the output keeps its stream out of the pool");
    let sort = SortNode {
        input: NodeId::from_index_for_test(0),
        spec: SortSpec::new(vec![SortExpr::new(Expr::column("k"), false, false)]),
    };
    let limit = LimitNode { input: NodeId::from_index_for_test(1), spec: LimitSpec::fetch(5) };
    let metrics = ExecutionMetrics::detached("topk-lane-parent");
    let topk = |input: ResidentGpuFrame| {
        // Two inputs' worth of room holds two thirds of the rows in one sort, so the top-k must split.
        let mut execution = BoundedExecutionAttempt::new(context, input.device_bytes() * 3, &metrics);
        let (output, reads) = LaneReads::observe(|| {
            AggregateLaneDispatch::with_available_lanes(&mut execution, |dispatch, execution| {
                execute_final_sort_node_with_retry(
                    execution,
                    NodeId::from_index_for_test(1),
                    &sort,
                    Some(&limit),
                    input,
                    Some(dispatch),
                )
            })
            .expect("the top-k runs on lanes")
        });
        assert_eq!(int64_columns(output.frame.frame()), [vec![0, 1, 2, 3, 4]]);
        let foreign = reads
            .log
            .iter()
            .filter(|entry| entry.stream == coordinator.0 && entry.thread != coordinator.1)
            .collect::<Vec<_>>();
        assert!(foreign.is_empty(), "a lane submitted to the coordinator's stream: {foreign:?}");
        let publications = reads
            .log
            .iter()
            .filter(|entry| entry.stream == coordinator.0 && entry.kind == StreamSubmissionKind::Publish)
            .count();
        assert_eq!(publications, 1, "every range reads one publication of the parent");
        reads
    };

    let own = topk(keys(&runtime));
    assert!(own.leased >= 2, "at least two lanes slice the parent under its publication");

    let mut execution = BoundedExecutionAttempt::new(context, context.device_budget_bytes(), &metrics);
    let foreign = topk(read_as_input(&mut execution, output));
    let submitted = foreign.submissions_to(producer_stream);
    assert!(submitted.is_empty(), "the top-k used the producer's stream: {submitted:?}");
    assert_eq!(
        foreign.leased, own.leased,
        "as many reads are leased as over the coordinator's own parent, so none fell back to a host wait"
    );
}
