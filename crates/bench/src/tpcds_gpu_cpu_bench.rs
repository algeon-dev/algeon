// Minimal benchmark runner for TPC-DS used to compare algeon native
// GPU execution against tuned CPU DataFusion.
//
// Run one invocation per engine: native_gpu or cpu_datafusion. Each invocation
// runs every requested query through DataFusion `(warmups + iterations)` times
// and prints one TSV row per iteration. As in the TPC-H benchmark, every
// iteration plans and executes in a new session, whose construction and table
// registration run before the timer starts.

use std::{
    error::Error,
    io::{self, Write},
    sync::Arc,
    time::{Duration, Instant},
};

use algeon::{
    backend::GpuBackend,
    error::DataFusionErrorExt,
    native_exec::{AlgeonNativeExec, NATIVE_ALGEON_DATAFUSION_METRIC_NAMES},
    native_report::{NativeDataFusionExecutionMetrics, NativeTaskOperatorMetricRow, NativeTaskRuntimeMetricRow},
    planner::{NativePlanningDiagnostics, plan_with_native_diagnostics},
    report::CandidateOutcome,
};
use arrow::record_batch::RecordBatch;
use datafusion::{
    common::utils::memory::get_record_batch_memory_size,
    error::DataFusionError,
    execution::SessionStateBuilder,
    physical_plan::{
        ExecutionPlan,
        metrics::{MetricValue, MetricsSet},
    },
    prelude::SessionContext,
};
use query_planning::mode::StatisticalAggregateExecutionMode;
use query_runtime::runtime::GpuDeviceMemoryLimit;
use workloads::tpcds::{TPCDS_QUERIES, TpcdsQuery};

use crate::{
    report_workload::{
        RelationalExecutionSelection,
        tpcds::{
            ALGEON_TPCDS_NATIVE_STATISTICAL_AGGREGATE_EXECUTION_MODE_ENV, TpcdsNativeProfileSettings,
            TpcdsQueryTimeout, collect_within, register_tpcds_tables_with_native_metadata,
            tpcds_native_analytics_optimizer_config_with_profile_settings,
            tpcds_native_profile_settings_and_device_memory_limit_from_env, tpcds_native_profile_settings_with_env,
            tpcds_native_report_session_config, tpcds_query_timeout_from_env,
        },
    },
    tpch_benchmark::validation::{fingerprint_batches, row_ordering},
};

mod config;
mod report;

use config::{build_runtime, build_session};
use report::{NativeTimingMetrics, TSV_HEADER, print_metadata, print_progress, print_row};
pub async fn run() -> Result<(), Box<dyn Error>> {
    let cfg = BenchConfig::from_env()?;
    eprintln!(
        "[tpcds_gpu_cpu_bench] engine={} root={} queries={} warmups={} iterations={} native_profile={} native_device_budget_bytes={} native_host_spill_limit_bytes={} native_max_source_chunk_bytes={} native_max_row_groups_per_chunk={} native_source_chunk_planning_mode={} relational_execution={}",
        cfg.engine.as_str(),
        cfg.root.display(),
        cfg.queries.iter().map(|q| q.id).collect::<Vec<_>>().join(","),
        cfg.warmups,
        cfg.iterations,
        cfg.native_profile.profile_name,
        cfg.native_profile.device_budget_bytes,
        cfg.native_profile.host_spill_limit_bytes,
        cfg.native_profile.max_source_chunk_bytes,
        cfg.native_profile.max_row_groups_per_chunk,
        cfg.native_profile.source_chunk_planning_mode.as_str(),
        cfg.relational_execution.as_str(),
    );

    let runtime = build_runtime(&cfg)?;

    print_metadata(&cfg);
    println!("{TSV_HEADER}");
    // A query that reaches the time limit is not run again: its row ends the query.
    'queries: for query in &cfg.queries {
        for warmup_index in 0..cfg.warmups {
            print_progress(&cfg, query, warmup_index, true, "start");
            let outcome = run_once(&runtime, query).await?;
            print_row(query, warmup_index, true, &outcome, cfg.engine);
            print_progress(&cfg, query, warmup_index, true, outcome.outcome);
            if outcome.failure_code == Some(QUERY_TIMEOUT) {
                continue 'queries;
            }
        }
        for iteration in 0..cfg.iterations {
            print_progress(&cfg, query, iteration, false, "start");
            let outcome = run_once(&runtime, query).await?;
            print_row(query, iteration, false, &outcome, cfg.engine);
            print_progress(&cfg, query, iteration, false, outcome.outcome);
            if outcome.failure_code == Some(QUERY_TIMEOUT) {
                continue 'queries;
            }
        }
    }
    runtime.close()?;
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Engine {
    NativeGpu,
    CpuDataFusion,
}

impl Engine {
    fn as_str(self) -> &'static str {
        match self {
            Engine::NativeGpu => "native_gpu",
            Engine::CpuDataFusion => "cpu_datafusion",
        }
    }
}

struct BenchRuntime {
    root: std::path::PathBuf,
    /// Installed on every session of a native run; `None` for the CPU engine.
    backend: Option<GpuBackend>,
}

impl BenchRuntime {
    fn close(self) -> Result<(), Box<dyn Error>> {
        if let Some(backend) = self.backend {
            backend.close_and_wait(Duration::from_secs(30)).map_err(|error| Box::new(error) as Box<dyn Error>)?;
        }
        Ok(())
    }
}

struct BenchConfig {
    engine: Engine,
    root: std::path::PathBuf,
    queries: Vec<&'static TpcdsQuery>,
    warmups: usize,
    iterations: usize,
    native_profile: TpcdsNativeProfileSettings,
    native_device_memory_limit: GpuDeviceMemoryLimit,
    relational_execution: RelationalExecutionSelection,
}

struct IterOutcome {
    /// `SessionContext::sql` through physical planning; empty when no query ran.
    planning: Option<Duration>,
    /// `collect` only; empty when planning failed or the query did not run.
    execution: Option<Duration>,
    outcome: &'static str,
    planning_outcome: String,
    output_batches: Option<usize>,
    output_rows: Option<usize>,
    output_bytes: Option<usize>,
    /// Exact fingerprint of the collected output under the query's ORDER BY.
    output_fingerprint: Option<String>,
    retry_count: Option<u64>,
    native_runtime_started: bool,
    native_metrics: Option<Box<NativeDataFusionExecutionMetrics>>,
    timing_metrics: NativeTimingMetrics,
    failure: Option<String>,
    /// Stable Algeon error code of `failure`, when it carries one.
    failure_code: Option<&'static str>,
}

impl IterOutcome {
    /// Planning plus execution, the boundary DataFusion's dfbench times.
    fn wall(&self) -> Option<Duration> {
        self.planning.map(|planning| planning + self.execution.unwrap_or_default())
    }
}

/// Runs one iteration in a new session. Planning and execution failures are
/// outcomes; a session that cannot be set up or an output that cannot be
/// fingerprinted is an error.
async fn run_once(runtime: &BenchRuntime, query: &TpcdsQuery) -> Result<IterOutcome, Box<dyn Error>> {
    let ctx = build_session(runtime).await?;
    Ok(run_in_session(&ctx, runtime.backend.is_some(), query, tpcds_query_timeout_from_env()).await?)
}

async fn run_in_session(
    ctx: &SessionContext,
    native_rule_installed: bool,
    query: &TpcdsQuery,
    time_limit: Option<Duration>,
) -> Result<IterOutcome, DataFusionError> {
    let started_plan = Instant::now();
    let df = match ctx.sql(query.sql).await {
        Ok(df) => df,
        Err(err) => {
            return Ok(IterOutcome {
                planning: Some(started_plan.elapsed()),
                execution: None,
                outcome: "sql_planning_failed",
                planning_outcome: String::from("sql_to_logical_plan_failed"),
                output_batches: None,
                output_rows: None,
                output_bytes: None,
                output_fingerprint: None,
                retry_count: None,
                native_runtime_started: false,
                native_metrics: None,
                timing_metrics: NativeTimingMetrics::default(),
                failure: Some(failure_text(&err)),
                failure_code: failure_code(&err),
            });
        },
    };
    let ordering = row_ordering(df.logical_plan());
    let planned = if native_rule_installed {
        let (state, logical) = df.into_parts();
        plan_with_native_diagnostics(&state, &logical).await.map(|(plan, diagnostics)| (plan, Some(diagnostics)))
    } else {
        df.create_physical_plan().await.map(|plan| (plan, None))
    };
    let planning = started_plan.elapsed();
    let (plan, diagnostics) = match planned {
        Ok(planned) => planned,
        Err(err) => {
            return Ok(IterOutcome {
                planning: Some(planning),
                execution: None,
                outcome: "physical_planning_failed",
                planning_outcome: String::from("physical_planning_failed"),
                output_batches: None,
                output_rows: None,
                output_bytes: None,
                output_fingerprint: None,
                retry_count: None,
                native_runtime_started: false,
                native_metrics: None,
                timing_metrics: NativeTimingMetrics::default(),
                failure: Some(failure_text(&err)),
                failure_code: failure_code(&err),
            });
        },
    };
    let planning_outcome = planning_summary(diagnostics.as_ref());
    let native_runtime_started = plan_contains_native_runtime(plan.as_ref());
    if native_rule_installed && !native_runtime_started {
        return Ok(IterOutcome {
            planning: None,
            execution: None,
            outcome: "native_rejected_not_run",
            planning_outcome,
            output_batches: None,
            output_rows: None,
            output_bytes: None,
            output_fingerprint: None,
            retry_count: None,
            native_runtime_started: false,
            native_metrics: None,
            timing_metrics: NativeTimingMetrics::default(),
            failure: None,
            failure_code: None,
        });
    }

    // Operators read the batch size from the task context, so it must come from
    // the session the plan was made in.
    let task_ctx = ctx.task_ctx();
    let started = Instant::now();
    let collected = collect_within(Arc::clone(&plan), task_ctx, started_plan, time_limit).await;
    let execution = started.elapsed();

    Ok(match collected {
        Ok(batches) => {
            let output_batches = batches.len();
            let output_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
            let output_bytes: usize = batches.iter().map(get_record_batch_memory_size).sum();
            let output_fingerprint = fingerprint_batches(&plan.schema(), &ordering, &batches)?;
            let metrics = plan_metrics_recursive(plan.as_ref());
            let native_metrics = native_metrics_from_metrics(Some(&metrics));
            let timing_metrics = NativeTimingMetrics::from_metrics(Some(&metrics));
            IterOutcome {
                planning: Some(planning),
                execution: Some(execution),
                outcome: "succeeded",
                planning_outcome,
                output_batches: Some(output_batches),
                output_rows: Some(output_rows),
                output_bytes: Some(output_bytes),
                output_fingerprint: Some(output_fingerprint),
                retry_count: metric_sum(Some(&metrics), "retry_count"),
                native_runtime_started,
                native_metrics,
                timing_metrics,
                failure: None,
                failure_code: None,
            }
        },
        Err(err) => IterOutcome {
            planning: Some(planning),
            execution: Some(execution),
            outcome: "execution_failed",
            planning_outcome,
            output_batches: None,
            output_rows: None,
            output_bytes: None,
            output_fingerprint: None,
            retry_count: None,
            native_runtime_started,
            native_metrics: None,
            timing_metrics: NativeTimingMetrics::default(),
            failure: Some(failure_text(&err)),
            failure_code: failure_code(&err),
        },
    })
}

/// The failure for the TSV. The full error with its sources goes to stderr, because the outer message
/// does not name the operation that failed.
fn failure_text(error: &DataFusionError) -> String {
    eprintln!("[tpcds_gpu_cpu_bench] failure={error:?}");
    error.to_string()
}

/// `failure_code` of a query that reached the time limit.
const QUERY_TIMEOUT: &str = "query_timeout";

/// The Algeon error code, `resources_exhausted` when the CPU path ran out of its memory limit, or
/// `query_timeout`.
fn failure_code(error: &DataFusionError) -> Option<&'static str> {
    if let Some(error) = error.find_algeon_error() {
        return Some(error.code().as_str());
    }
    match error.find_root() {
        DataFusionError::ResourcesExhausted(_) => Some("resources_exhausted"),
        DataFusionError::External(error) if error.is::<TpcdsQueryTimeout>() => Some(QUERY_TIMEOUT),
        _ => None,
    }
}

fn plan_contains_native_runtime(plan: &dyn ExecutionPlan) -> bool {
    plan.downcast_ref::<AlgeonNativeExec>().is_some()
        || plan.children().into_iter().any(|child| plan_contains_native_runtime(child.as_ref()))
}

fn plan_metrics_recursive(plan: &dyn ExecutionPlan) -> MetricsSet {
    let mut metrics = MetricsSet::new();
    append_plan_metrics(&mut metrics, plan);
    metrics
}

fn append_plan_metrics(metrics: &mut MetricsSet, plan: &dyn ExecutionPlan) {
    if let Some(plan_metrics) = plan.metrics() {
        for metric in plan_metrics.iter() {
            metrics.push(Arc::clone(metric));
        }
    }
    for child in plan.children() {
        append_plan_metrics(metrics, child.as_ref());
    }
}

fn native_metrics_from_metrics(metrics: Option<&MetricsSet>) -> Option<Box<NativeDataFusionExecutionMetrics>> {
    let metrics = metrics?;
    metrics
        .iter()
        .any(|metric| NATIVE_ALGEON_DATAFUSION_METRIC_NAMES.contains(&metric.value().name()))
        .then(|| Box::new(NativeDataFusionExecutionMetrics::from_metrics(metrics)))
}

fn planning_summary(diagnostics: Option<&NativePlanningDiagnostics>) -> String {
    diagnostics
        .map(|diag| {
            let selected = diag.report.selected_count();
            let not_selected = diag.report.not_selected_count();
            let reasons = diag
                .report
                .outcomes()
                .iter()
                .filter_map(|outcome| match outcome {
                    CandidateOutcome::NotSupported { capability_reason, .. } => Some(capability_reason.code()),
                    CandidateOutcome::NotSelectedByCost { cost_reason, .. } => Some(cost_reason.code()),
                    CandidateOutcome::Selected { .. } => None,
                })
                .collect::<Vec<_>>();
            let reasons_text = reasons.join(",");
            if reasons_text.is_empty() {
                format!("selected={selected} not_selected={not_selected}")
            } else {
                format!("selected={selected} not_selected={not_selected} reasons={reasons_text}")
            }
        })
        .unwrap_or_else(|| String::from("cpu_only"))
}

fn metric_sum(metrics: Option<&MetricsSet>, name: &str) -> Option<u64> {
    let metrics = metrics?;
    let mut total: Option<u64> = None;
    for metric in metrics.iter() {
        if metric.value().name() == name {
            let value = match metric.value() {
                MetricValue::Count { count, .. } => count.value() as u64,
                MetricValue::Gauge { gauge, .. } => gauge.value() as u64,
                _ => continue,
            };
            total = Some(total.unwrap_or(0).saturating_add(value));
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use datafusion::prelude::{SessionConfig, SessionContext};
    use workloads::tpcds::TpcdsQuery;

    use super::run_in_session;

    #[tokio::test]
    async fn execution_uses_the_batch_size_of_the_session() {
        let query = TpcdsQuery {
            id: "batch",
            sql: "SELECT v, count(*) FROM (VALUES (1), (2), (3)) t(v) GROUP BY v ORDER BY v",
        };
        let run = async |batch_size| {
            let config = SessionConfig::new().with_target_partitions(1).with_batch_size(batch_size);
            run_in_session(&SessionContext::new_with_config(config), false, &query, None).await.unwrap()
        };
        let (single, whole) = (run(1).await, run(8192).await);

        assert_eq!((single.output_batches, whole.output_batches), (Some(3), Some(1)));
        assert_eq!(single.output_fingerprint, whole.output_fingerprint);
        assert!(whole.output_fingerprint.is_some_and(|fingerprint| fingerprint.starts_with("output-fnv1a64:")));
    }

    #[tokio::test]
    async fn a_query_past_the_time_limit_is_dropped_with_its_own_failure_code() {
        let query = TpcdsQuery { id: "long", sql: "SELECT sum(value) FROM generate_series(1, 1000000000000)" };
        let limit = Some(Duration::from_millis(50));
        let outcome = run_in_session(&SessionContext::new(), false, &query, limit).await.unwrap();

        assert_eq!((outcome.outcome, outcome.failure_code), ("execution_failed", Some("query_timeout")));
        assert!(outcome.output_fingerprint.is_none());
    }
}
