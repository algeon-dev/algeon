use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use algeon::{
    attempt::AttemptOptions, native_exec::below_native_admission, native_report::bench_support::ParityRowOrdering,
};
use arrow::datatypes::SchemaRef;
use datafusion::execution::runtime_env::RuntimeEnv;
use futures::TryStreamExt;
use query_runtime::observability::SealedRuntimeObservationSnapshot;

use super::{
    AdapterError, AlgeonSessionStateBuilderExt, CandidateOutcomeKind, DataFusionError, DataFusionErrorExt,
    DataFusionResult, ExecutionPlan, FinalPlanDisposition, MetricsSet, NativeDataFusionExecutionMetrics,
    NativeDataFusionPlanningReport, NativeDataFusionPlanningRow, NativeDataFusionPlanningWorkloadItem,
    NativeOptimizerConfig, NativeTpchBenchmarkConfig, NativeTpchRuntimeResources, NativeTpchTimingMetrics, RecordBatch,
    SessionConfig, SessionContext, SessionStateBuilder, TaskContext, TpchQuery,
    artifacts::{ObservedExecution, PendingObservation, write_measured_plan},
    collect,
    dataset::BenchmarkTables,
    get_record_batch_memory_size, plan_error, plan_with_native_diagnostics, tpch_report_session_config, validation,
};
use crate::report_workload::tpch::tpch_tuned_cpu_session_config;

pub(super) type ObservationCapture = Arc<Mutex<Option<SealedRuntimeObservationSnapshot>>>;

#[derive(Debug, Clone)]
pub(super) struct QueryMeasurement {
    pub(super) output_batches: usize,
    pub(super) output_rows: usize,
    pub(super) output_bytes: usize,
    pub(super) output_fingerprint: String,
    pub(super) output: QueryOutput,
}

/// Output of one measured iteration, kept until the report row compares the
/// CPU and native values. Each run keeps only its last iteration's output.
#[derive(Debug, Clone)]
pub(super) struct QueryOutput {
    pub(super) schema: SchemaRef,
    pub(super) row_ordering: ParityRowOrdering,
    pub(super) batches: Vec<RecordBatch>,
}

#[derive(Debug, Clone)]
pub(super) struct TimedQueryRun {
    /// `collect` only, per measured iteration.
    pub(super) execution_samples: Vec<Duration>,
    /// Session construction through table registration, per measured iteration.
    pub(super) setup_samples: Vec<Duration>,
    /// `ctx.sql` through the physical plan, per measured iteration.
    pub(super) planning_samples: Vec<Duration>,
    pub(super) final_measurement: QueryMeasurement,
}

impl TimedQueryRun {
    /// Planning plus execution per measured iteration, excluding setup.
    pub(super) fn wall_samples(&self) -> Vec<Duration> {
        sum_samples(&self.planning_samples, &self.execution_samples)
    }
}

fn sum_samples(planning: &[Duration], execution: &[Duration]) -> Vec<Duration> {
    planning.iter().zip(execution).map(|(planning, execution)| *planning + *execution).collect()
}

#[derive(Clone)]
pub(super) struct PlannedCpuQuery {
    _ctx: SessionContext,
    plan: Arc<dyn ExecutionPlan>,
    execution_runtime_env: Option<Arc<RuntimeEnv>>,
    row_ordering: ParityRowOrdering,
    setup: Duration,
    planning: Duration,
}

#[derive(Debug, Clone)]
pub(super) struct CpuRunFailure {
    pub(super) runtime_started: bool,
    pub(super) message: String,
    pub(super) details: Box<FailureDetails>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct FailureDetails {
    pub(super) code: Option<String>,
    pub(super) kind: Option<String>,
    pub(super) status: Option<String>,
    pub(super) operation: Option<String>,
    pub(super) facts: BTreeMap<String, String>,
}

impl FailureDetails {
    pub(super) fn from_datafusion_error(error: &DataFusionError) -> Self {
        error.find_algeon_error().map(Self::from_adapter_error).unwrap_or_default()
    }

    fn from_adapter_error(error: &AdapterError) -> Self {
        Self {
            code: Some(error.code().as_str().to_string()),
            kind: Some(error.kind().as_str().to_string()),
            status: Some(error.status().as_str().to_string()),
            operation: Some(error.operation().to_string()),
            facts: error.facts().iter().map(|(key, value)| (key.to_string(), value.to_string())).collect(),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct TimedNativeQueryRun {
    /// `collect` only, per measured iteration.
    pub(super) execution_samples: Vec<Duration>,
    /// Session construction through table registration, per measured iteration.
    pub(super) setup_samples: Vec<Duration>,
    /// `ctx.sql` through native physical planning, per measured iteration.
    pub(super) planning_samples: Vec<Duration>,
    /// Whole bench iteration including setup and output measurement.
    pub(super) iteration_wall_samples: Vec<Duration>,
    pub(super) final_measurement: QueryMeasurement,
    pub(super) metrics: NativeDataFusionExecutionMetrics,
    pub(super) timing_metrics: NativeTpchTimingMetrics,
}

impl TimedNativeQueryRun {
    /// Planning plus execution per measured iteration, excluding setup.
    pub(super) fn wall_samples(&self) -> Vec<Duration> {
        sum_samples(&self.planning_samples, &self.execution_samples)
    }
}

#[derive(Debug, Clone)]
pub(super) struct NativeRunFailure {
    pub(super) runtime_started: bool,
    pub(super) message: String,
    pub(super) details: Box<FailureDetails>,
}

#[derive(Debug, Clone)]
pub(super) struct PlannedNativeQuery {
    pub(super) plan: Arc<dyn ExecutionPlan>,
    pub(super) planning_row: NativeDataFusionPlanningRow,
    pub(super) row_ordering: ParityRowOrdering,
    pub(super) setup: Duration,
    pub(super) planning: Duration,
}

pub(super) async fn plan_native_query(
    tables: &BenchmarkTables,
    query: &TpchQuery,
    config: &NativeTpchBenchmarkConfig,
    resources: &NativeTpchRuntimeResources,
) -> DataFusionResult<PlannedNativeQuery> {
    let setup_started = Instant::now();
    let optimizer_config = native_optimizer_config(config, resources);
    let builder = SessionStateBuilder::new_with_default_features()
        .with_config(tables.session_config(native_session_config(config)))
        .with_runtime_env(tables.runtime_env()?);
    let builder = resources.install_on(builder)?;
    let state = builder.with_algeon_native(optimizer_config).build();
    let ctx = SessionContext::new_with_state(state);
    let scale = tables.register(&ctx).await?;
    let setup = setup_started.elapsed();
    let planning_started = Instant::now();
    let df = ctx.sql(&query.sql(scale)).await?;
    let (state, logical) = df.into_parts();
    let row_ordering = validation::row_ordering(&logical);
    let (plan, diagnostics) = plan_with_native_diagnostics(&state, &logical).await?;
    let planning = planning_started.elapsed();
    let planning_report = NativeDataFusionPlanningReport::collect([NativeDataFusionPlanningWorkloadItem::new(
        query.id,
        Arc::clone(&plan),
        diagnostics,
    )]);
    let planning_row = select_benchmark_planning_row(query.id, planning_report.rows)?;
    Ok(PlannedNativeQuery { plan, planning_row, row_ordering, setup, planning })
}

pub(super) fn native_optimizer_config(
    config: &NativeTpchBenchmarkConfig,
    resources: &NativeTpchRuntimeResources,
) -> NativeOptimizerConfig {
    let base = resources.optimizer_config().unwrap_or_else(|| {
        NativeOptimizerConfig::default()
            .with_native_execution_config(config.native_execution_config_with_resources(resources))
    });
    config.native_execution.configure_native_optimizer(base).expect("native TPC-H benchmark installs the native rule")
}

pub(super) fn native_session_config(config: &NativeTpchBenchmarkConfig) -> SessionConfig {
    let mut session_config = tpch_report_session_config();
    if let Some(pushdown_filters) = config.parquet_pushdown_filters {
        session_config.options_mut().execution.parquet.pushdown_filters = pushdown_filters;
    }
    session_config
}

pub(super) fn select_benchmark_planning_row(
    query_id: &str,
    rows: Vec<NativeDataFusionPlanningRow>,
) -> DataFusionResult<NativeDataFusionPlanningRow> {
    match rows.len() {
        0 => Err(plan_error(format!("native planning report was empty for {query_id}"))),
        1 => {
            let row = rows.into_iter().next().expect("single planning row must exist");
            if row.query_id != query_id {
                return Err(plan_error(format!(
                    "native TPC-H benchmark planning row query_id mismatch; requested {query_id}, observed {}",
                    row.query_id
                )));
            }
            Ok(row)
        },
        count => {
            let mut whole_native_rows = Vec::new();
            for row in rows {
                if row.query_id != query_id {
                    return Err(plan_error(format!(
                        "native TPC-H benchmark planning row query_id mismatch; requested {query_id}, observed {}",
                        row.query_id
                    )));
                }
                if row.outcome == Some(CandidateOutcomeKind::Selected)
                    && row.final_disposition == Some(FinalPlanDisposition::Native)
                    && row.native_plan_fragment_count == Some(1)
                    && row.host_datafusion_boundary_count == Some(0)
                    && !row.rejected_before_execution
                {
                    whole_native_rows.push(row);
                }
            }
            match whole_native_rows.len() {
                1 => Ok(whole_native_rows.pop().expect("one whole-native planning row should be present")),
                accepted_count => Err(plan_error(format!(
                    "native TPC-H benchmark requires exactly one whole-native accepted planning row when a query report has multiple rows; {query_id} produced {count} rows and {accepted_count} whole-native accepted rows"
                ))),
            }
        },
    }
}

pub(super) fn validate_decision_grade_native_planning_row(
    query_id: &str,
    row: &NativeDataFusionPlanningRow,
) -> DataFusionResult<()> {
    if row.outcome == Some(CandidateOutcomeKind::Selected)
        && row.final_disposition != Some(FinalPlanDisposition::Native)
    {
        return Err(plan_error(format!(
            "native TPC-H benchmark requires final_disposition=native for accepted query {query_id}; observed {}",
            row.final_disposition.map_or("none", FinalPlanDisposition::as_str)
        )));
    }
    if row.outcome == Some(CandidateOutcomeKind::Selected) {
        if row.rejected_before_execution {
            return Err(plan_error(format!(
                "native TPC-H benchmark accepted planning row for {query_id} must not set rejected_before_execution=true"
            )));
        }
        if row.reason_code.as_deref().is_some_and(|reason_code| !reason_code.is_empty()) {
            return Err(plan_error(format!(
                "native TPC-H benchmark accepted planning row for {query_id} must not include a rejection reason_code"
            )));
        }
        if row.unsupported_category.as_deref().is_some_and(|unsupported_category| !unsupported_category.is_empty()) {
            return Err(plan_error(format!(
                "native TPC-H benchmark accepted planning row for {query_id} must not include an unsupported_category"
            )));
        }
    }
    Ok(())
}

pub(super) fn validate_decision_grade_native_not_selected_row(
    query_id: &str,
    row: &NativeDataFusionPlanningRow,
) -> DataFusionResult<()> {
    let Some(outcome) = row.outcome else {
        return Err(plan_error(format!(
            "native TPC-H benchmark terminal planning result for {query_id} must be reported as a planning failure"
        )));
    };
    if outcome == CandidateOutcomeKind::Selected {
        return Err(plan_error(format!(
            "native TPC-H benchmark not-selected planning row for {query_id} must not report outcome=selected"
        )));
    }
    if row.rejected_before_execution {
        return Err(plan_error(format!(
            "native TPC-H benchmark not-selected planning row for {query_id} must not set rejected_before_execution=true"
        )));
    }
    if row.reason_code.as_deref().is_none_or(str::is_empty) {
        return Err(plan_error(format!(
            "native TPC-H benchmark not-selected planning row for {query_id} must include a stable reason_code"
        )));
    }
    if outcome == CandidateOutcomeKind::NotSupported && row.unsupported_category.as_deref().is_none_or(str::is_empty) {
        return Err(plan_error(format!(
            "native TPC-H benchmark not-supported planning row for {query_id} must include a stable unsupported_category"
        )));
    }
    if outcome == CandidateOutcomeKind::NotSelectedByCost && row.unsupported_category.is_some() {
        return Err(plan_error(format!(
            "native TPC-H benchmark cost-not-selected planning row for {query_id} must not include an unsupported_category"
        )));
    }
    if matches!(row.final_disposition, Some(FinalPlanDisposition::Native) | None) {
        return Err(plan_error(format!(
            "native TPC-H benchmark not-selected planning row for {query_id} must preserve an executable DataFusion or mixed final disposition"
        )));
    }
    Ok(())
}

fn validate_replanned_native_row(
    query_id: &str,
    expected: &NativeDataFusionPlanningRow,
    actual: &NativeDataFusionPlanningRow,
) -> DataFusionResult<()> {
    validate_decision_grade_native_planning_row(query_id, actual)?;
    if actual != expected {
        return Err(plan_error(format!(
            "native TPC-H benchmark planning row changed during execution for {query_id}; refusing to merge metrics with a different planning contract"
        )));
    }
    Ok(())
}

pub(super) async fn run_cpu_query_iterations(
    tables: &BenchmarkTables,
    query: &TpchQuery,
    config: &NativeTpchBenchmarkConfig,
) -> Result<TimedQueryRun, CpuRunFailure> {
    for _ in 0..config.warmup_iterations {
        let planned = plan_cpu_query(tables, query, config).await?;
        let _ = collect_cpu_plan_once(planned).await?;
    }

    let mut execution_samples = Vec::with_capacity(config.iterations);
    let mut setup_samples = Vec::with_capacity(config.iterations);
    let mut planning_samples = Vec::with_capacity(config.iterations);
    let mut final_measurement = None;
    for _ in 0..config.iterations {
        let planned = plan_cpu_query(tables, query, config).await?;
        setup_samples.push(planned.setup);
        planning_samples.push(planned.planning);
        let schema = planned.plan.schema();
        let row_ordering = planned.row_ordering.clone();
        let started = Instant::now();
        let batches = collect_cpu_plan_once(planned).await?;
        execution_samples.push(started.elapsed());
        final_measurement = Some(measure_output(schema, row_ordering, batches).map_err(cpu_started)?);
    }
    Ok(TimedQueryRun {
        execution_samples,
        setup_samples,
        planning_samples,
        final_measurement: final_measurement.expect("validated benchmark config requires iterations"),
    })
}

pub(super) async fn run_native_query_iterations(
    tables: &BenchmarkTables,
    query: &TpchQuery,
    config: &NativeTpchBenchmarkConfig,
    expected_planning_row: &NativeDataFusionPlanningRow,
    resources: &NativeTpchRuntimeResources,
    artifact_dir: Option<&std::path::Path>,
    pending_observations: &mut Vec<PendingObservation>,
) -> Result<TimedNativeQueryRun, NativeRunFailure> {
    let execution_runtime_env = tables.execution_runtime_env();
    for _ in 0..config.warmup_iterations {
        let planned = plan_native_query(tables, query, config, resources).await.map_err(native_not_started)?;
        if planned.planning_row.outcome == Some(CandidateOutcomeKind::Selected) {
            validate_replanned_native_row(query.id, expected_planning_row, &planned.planning_row)
                .map_err(native_not_started)?;
            let capture = artifact_dir.map(|_| ObservationCapture::default());
            let _ = collect_observed_native_plan(
                query.id,
                planned.plan,
                resources,
                capture.as_ref(),
                execution_runtime_env.as_ref(),
                pending_observations,
            )
            .await?;
        } else {
            return Err(NativeRunFailure {
                runtime_started: false,
                message: format!("{} stopped being a native accepted query during warmup", query.id),
                details: Box::default(),
            });
        }
    }

    let mut execution_samples = Vec::with_capacity(config.iterations);
    let mut setup_samples = Vec::with_capacity(config.iterations);
    let mut planning_samples = Vec::with_capacity(config.iterations);
    let mut iteration_wall_samples = Vec::with_capacity(config.iterations);
    let mut final_measurement = None;
    let mut measured_metrics = Vec::with_capacity(config.iterations);
    for iteration in 0..config.iterations {
        let iteration_started = Instant::now();
        let observation_capture = artifact_dir.map(|_| ObservationCapture::default());
        let planned = plan_native_query(tables, query, config, resources).await.map_err(native_not_started)?;
        setup_samples.push(planned.setup);
        planning_samples.push(planned.planning);
        if planned.planning_row.outcome != Some(CandidateOutcomeKind::Selected) {
            return Err(NativeRunFailure {
                runtime_started: false,
                message: format!("{} stopped being a native accepted query during execution", query.id),
                details: Box::default(),
            });
        }
        validate_replanned_native_row(query.id, expected_planning_row, &planned.planning_row)
            .map_err(native_not_started)?;
        let schema = planned.plan.schema();
        let started = Instant::now();
        let (batches, metrics) = collect_observed_native_plan(
            query.id,
            Arc::clone(&planned.plan),
            resources,
            observation_capture.as_ref(),
            execution_runtime_env.as_ref(),
            pending_observations,
        )
        .await?;
        execution_samples.push(started.elapsed());
        final_measurement =
            Some(measure_output(schema, planned.row_ordering.clone(), batches).map_err(native_started)?);
        iteration_wall_samples.push(iteration_started.elapsed());
        measured_metrics.push(metrics);
        if iteration == 0
            && let (Some(dir), Some(capture)) = (artifact_dir, observation_capture)
        {
            write_measured_plan(dir, query.id, &planned, planning_samples[0]).map_err(native_started)?;
            pending_observations.push(PendingObservation {
                query_id: query.id.to_string(),
                execution: ObservedExecution::FirstMeasured,
                capture,
            });
        }
    }
    let metrics = aggregate_native_execution_metrics(&measured_metrics);
    let timing_metrics = NativeTpchTimingMetrics::mean_from_metrics(&measured_metrics);
    Ok(TimedNativeQueryRun {
        execution_samples,
        setup_samples,
        planning_samples,
        iteration_wall_samples,
        final_measurement: final_measurement.expect("validated benchmark config requires iterations"),
        metrics,
        timing_metrics,
    })
}

fn aggregate_native_execution_metrics(metrics: &[MetricsSet]) -> NativeDataFusionExecutionMetrics {
    metrics
        .iter()
        .map(NativeDataFusionExecutionMetrics::from_metrics)
        .reduce(|mut aggregate, current| {
            aggregate.merge_from(current);
            aggregate
        })
        .unwrap_or_default()
}

fn native_started(error: DataFusionError) -> NativeRunFailure {
    let details = Box::new(FailureDetails::from_datafusion_error(&error));
    NativeRunFailure { runtime_started: true, message: error.to_string(), details }
}

fn native_not_started(error: DataFusionError) -> NativeRunFailure {
    let details = Box::new(FailureDetails::from_datafusion_error(&error));
    NativeRunFailure { runtime_started: false, message: error.to_string(), details }
}

/// Runs `query` once on DataFusion CPU over the reference tables, outside the
/// timed iterations, for the parity check against the reference answer.
pub(super) async fn run_reference_query(
    reference: &BenchmarkTables,
    query: &TpchQuery,
    config: &NativeTpchBenchmarkConfig,
) -> Result<QueryMeasurement, CpuRunFailure> {
    let planned = plan_cpu_query(reference, query, config).await?;
    let schema = planned.plan.schema();
    let row_ordering = planned.row_ordering.clone();
    let batches = collect_cpu_plan_once(planned).await?;
    measure_output(schema, row_ordering, batches).map_err(cpu_started)
}

async fn plan_cpu_query(
    tables: &BenchmarkTables,
    query: &TpchQuery,
    config: &NativeTpchBenchmarkConfig,
) -> Result<PlannedCpuQuery, CpuRunFailure> {
    let setup_started = Instant::now();
    let runtime_env = tables.runtime_env().map_err(cpu_not_started)?;
    let ctx = SessionContext::new_with_config_rt(tables.session_config(cpu_session_config(config)), runtime_env);
    let scale = tables.register(&ctx).await.map_err(cpu_not_started)?;
    let setup = setup_started.elapsed();
    let planning_started = Instant::now();
    let df = ctx.sql(&query.sql(scale)).await.map_err(cpu_not_started)?;
    let row_ordering = validation::row_ordering(df.logical_plan());
    let plan = df.create_physical_plan().await.map_err(cpu_not_started)?;
    let planning = planning_started.elapsed();
    let execution_runtime_env = tables.execution_runtime_env();
    Ok(PlannedCpuQuery { _ctx: ctx, plan, execution_runtime_env, row_ordering, setup, planning })
}

async fn collect_cpu_plan_once(planned: PlannedCpuQuery) -> Result<Vec<RecordBatch>, CpuRunFailure> {
    let PlannedCpuQuery { _ctx, plan, execution_runtime_env, .. } = planned;
    collect(plan, execution_task_context(execution_runtime_env.as_ref())).await.map_err(cpu_started)
}

/// The default task context, with `runtime_env` in place of the default
/// runtime when the tables need it at execution: Iceberg scans open their
/// `s3://` files through the session's object store registry.
fn execution_task_context(runtime_env: Option<&Arc<RuntimeEnv>>) -> Arc<TaskContext> {
    let context = TaskContext::default();
    Arc::new(match runtime_env {
        Some(runtime_env) => context.with_runtime(Arc::clone(runtime_env)),
        None => context,
    })
}

/// Runs `plan` once and keeps the observation capture of a failed execution in
/// `pending_observations`. Every execution is captured when artifacts are
/// enabled, because which one fails is only known afterwards.
pub(super) async fn collect_observed_native_plan(
    query_id: &str,
    plan: Arc<dyn ExecutionPlan>,
    resources: &NativeTpchRuntimeResources,
    capture: Option<&ObservationCapture>,
    runtime_env: Option<&Arc<RuntimeEnv>>,
    pending_observations: &mut Vec<PendingObservation>,
) -> Result<(Vec<RecordBatch>, MetricsSet), NativeRunFailure> {
    collect_native_plan_once(plan, resources, capture, runtime_env).await.map_err(|error| {
        pending_observations.extend(capture.map(|capture| PendingObservation {
            query_id: query_id.to_string(),
            execution: ObservedExecution::Failed,
            capture: Arc::clone(capture),
        }));
        native_started(error)
    })
}

/// Runs `plan` once. A plain `collect` runs it as an internal attempt; a run
/// that captures its sealed observation runs it in an explicit attempt.
async fn collect_native_plan_once(
    plan: Arc<dyn ExecutionPlan>,
    resources: &NativeTpchRuntimeResources,
    observation_capture: Option<&ObservationCapture>,
    runtime_env: Option<&Arc<RuntimeEnv>>,
) -> DataFusionResult<(Vec<RecordBatch>, MetricsSet)> {
    let batches = match (observation_capture, resources.backend()) {
        (Some(capture), Some(backend)) => {
            let attempt = backend.begin_attempt(AttemptOptions::default()).map_err(DataFusionError::from)?;
            let capture = Arc::clone(capture);
            attempt.register_sealed_report_observer(move |_report, snapshot| {
                if let Ok(mut slot) = capture.lock() {
                    *slot = Some(snapshot);
                }
            });
            let ctx = match runtime_env {
                Some(runtime_env) => SessionContext::new_with_config_rt(SessionConfig::new(), Arc::clone(runtime_env)),
                None => SessionContext::new(),
            };
            let stream = attempt.execute_physical_plan(Arc::clone(&plan), &ctx)?;
            stream.try_collect().await?
        },
        _ => collect(Arc::clone(&plan), execution_task_context(runtime_env)).await?,
    };
    let metrics = below_native_admission(&plan).metrics().unwrap_or_default();
    Ok((batches, metrics))
}

pub(super) fn cpu_session_config(config: &NativeTpchBenchmarkConfig) -> SessionConfig {
    let session_config =
        match std::env::var("ALGEON_TPCH_CPU_PROFILE").as_deref().map(str::to_ascii_lowercase).as_deref() {
            Ok("untuned") | Ok("report") => tpch_report_session_config(),
            _ => tpch_tuned_cpu_session_config(),
        };
    match config.cpu_target_partitions {
        Some(target_partitions) => session_config.with_target_partitions(target_partitions),
        None => session_config,
    }
}

fn measure_output(
    schema: SchemaRef,
    row_ordering: ParityRowOrdering,
    batches: Vec<RecordBatch>,
) -> DataFusionResult<QueryMeasurement> {
    Ok(QueryMeasurement {
        output_batches: batches.len(),
        output_rows: batches.iter().map(RecordBatch::num_rows).sum(),
        output_bytes: batches.iter().map(get_record_batch_memory_size).sum(),
        output_fingerprint: validation::fingerprint_batches(&schema, &row_ordering, &batches)?,
        output: QueryOutput { schema, row_ordering, batches },
    })
}

fn cpu_started(error: DataFusionError) -> CpuRunFailure {
    let details = Box::new(FailureDetails::from_datafusion_error(&error));
    CpuRunFailure { runtime_started: true, message: error.to_string(), details }
}

fn cpu_not_started(error: DataFusionError) -> CpuRunFailure {
    let details = Box::new(FailureDetails::from_datafusion_error(&error));
    CpuRunFailure { runtime_started: false, message: error.to_string(), details }
}
