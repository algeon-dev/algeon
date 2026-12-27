use algeon::error::ErrorCode;
use query_runtime::observability::{
    AttemptOutcome, QueryBoundaryKind, RuntimeObservationConfig, RuntimeObservationOwner, RuntimeObservationPayload,
};

use super::*;
use crate::tpch_benchmark::{
    artifacts::ObservedExecution, config::DEFAULT_PARITY_FLOAT_TOLERANCE, reports::bounded_status,
};

#[tokio::test]
async fn failed_execution_keeps_its_observation_apart_from_the_first_measured_one() {
    let ctx = SessionContext::new();
    let plan = ctx
        .sql("SELECT 1 / (x - x) FROM (VALUES (1), (2)) AS t(x)")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let capture = execution::ObservationCapture::default();
    let mut pending = Vec::new();

    execution::collect_observed_native_plan(
        "q09",
        plan,
        &NativeTpchRuntimeResources::unavailable(),
        Some(&capture),
        None,
        &mut pending,
    )
    .await
    .expect_err("the division by zero must fail the execution");

    let failed = pending.pop().expect("a failed execution keeps its capture");
    assert_eq!(failed.execution, ObservedExecution::Failed);

    // The backend seals the attempt after the failure is returned. The record
    // exceeds the one-byte limit, so this observation is truncated.
    let owner = RuntimeObservationOwner::new("q09", None, RuntimeObservationConfig::bounded(1, 1));
    owner.handle().record(|| RuntimeObservationPayload::QueryBoundary { boundary: QueryBoundaryKind::Failed });
    *capture.lock().unwrap() = owner.seal(AttemptOutcome::Dropped);

    let dir = unique_temp_dir("algeon-tpch-failed-observation-test");
    failed.write(&dir).expect("write the failed observation");
    assert!(!dir.join("q09.observation.jsonl").exists());
    let text = fs::read_to_string(dir.join("q09.failed.observation.jsonl")).expect("read the failed observation");
    let footer = text.lines().last().unwrap();
    assert!(footer.contains("\"terminal\":{\"kind\":\"dropped\"}"), "{footer}");
    assert!(footer.contains("\"truncated\":true"), "{footer}");
    fs::remove_dir_all(dir).expect("remove observation directory");
}

#[test]
fn accepted_row_preserves_native_not_started_failure_status() {
    let row = NativeTpchBenchmarkRow::accepted(
        "q01",
        accepted_planning_row("q01"),
        Ok(timed_cpu_run("output-fnv1a64:0000000000000001")),
        Err(execution::NativeRunFailure {
            runtime_started: false,
            message: "native planning failed\nwith details".to_string(),
            details: Box::default(),
        }),
        validation::ParityCheck::without_reference(DEFAULT_PARITY_FLOAT_TOLERANCE),
    );

    assert!(row.cpu_runtime_started);
    assert!(!row.native_runtime_started);
    assert_eq!(row.runtime_outcome, NativeDataFusionRuntimeOutcome::Failed);
    assert_eq!(row.runtime_failure.as_deref(), Some("native planning failed with details"));
    assert_eq!(row.parity_status, validation::ParityStatus::NativeFailed);
    assert_eq!(row.cpu_output_rows, Some(4));
    assert_eq!(row.native_output_rows, None);
    assert_eq!(row.output_fingerprint, None);
    assert_eq!(bounded_status(&row), "bounded_accepted_native_failed");
}

#[test]
fn accepted_row_distinguishes_cpu_planning_failure_from_started_runtime() {
    let row = NativeTpchBenchmarkRow::accepted(
        "q01",
        accepted_planning_row("q01"),
        Err(execution::CpuRunFailure {
            runtime_started: false,
            message: "cpu physical planning failed\tbefore execution".to_string(),
            details: Box::default(),
        }),
        Ok(timed_native_run("output-fnv1a64:0000000000000001")),
        validation::ParityCheck::without_reference(DEFAULT_PARITY_FLOAT_TOLERANCE),
    );

    assert!(!row.cpu_runtime_started);
    assert!(row.native_runtime_started);
    assert_eq!(row.runtime_outcome, NativeDataFusionRuntimeOutcome::Succeeded);
    assert_eq!(row.cpu_failure.as_deref(), Some("cpu physical planning failed before execution"));
    assert_eq!(row.runtime_failure, None);
    assert_eq!(row.parity_status, validation::ParityStatus::CpuFailed);
    assert_eq!(row.cpu_output_rows, None);
    assert_eq!(row.native_output_rows, Some(4));
    assert_eq!(row.output_fingerprint, None);
    assert_eq!(bounded_status(&row), "bounded_accepted_cpu_failed");
}

#[test]
fn accepted_row_reports_fingerprint_mismatch_without_canonical_output_fingerprint() {
    let row = NativeTpchBenchmarkRow::accepted(
        "q01",
        accepted_planning_row("q01"),
        Ok(timed_cpu_run("output-fnv1a64:0000000000000001")),
        Ok(timed_native_run("output-fnv1a64:0000000000000002")),
        validation::ParityCheck::without_reference(DEFAULT_PARITY_FLOAT_TOLERANCE),
    );

    assert!(row.cpu_runtime_started);
    assert!(row.native_runtime_started);
    assert_eq!(row.runtime_outcome, NativeDataFusionRuntimeOutcome::Succeeded);
    assert_eq!(row.parity_status, validation::ParityStatus::Mismatched);
    assert_eq!(row.cpu_output_fingerprint.as_deref(), Some("output-fnv1a64:0000000000000001"));
    assert_eq!(row.native_output_fingerprint.as_deref(), Some("output-fnv1a64:0000000000000002"));
    assert_eq!(row.output_fingerprint, None);
    assert_eq!(bounded_status(&row), "bounded_accepted_parity_mismatched");
}

#[test]
fn native_runtime_failure_preserves_adapter_error_facts() {
    let adapter_error = AdapterError::new(
        ErrorCode::MemoryReservationFailed,
        "algeon_datafusion.native_exec.execute",
        "algeon native query execution failed",
    )
    .with_fact("native_code", "memory_reservation_failed")
    .with_fact("native_kind", "resource_exhausted")
    .with_fact("native_status", "temporary")
    .with_fact("native_operation", "query_engine.memory.reserve")
    .with_fact("memory_boundary", "final_sort")
    .with_fact("requested_bytes", 2048)
    .with_fact("granted_bytes", 1024);
    let datafusion_error = DataFusionError::from(adapter_error);
    let details = execution::FailureDetails::from_datafusion_error(&datafusion_error);

    assert_eq!(details.code.as_deref(), Some("memory_reservation_failed"));
    assert_eq!(details.kind.as_deref(), Some("resource_exhausted"));
    assert_eq!(details.status.as_deref(), Some("temporary"));
    assert_eq!(details.operation.as_deref(), Some("algeon_datafusion.native_exec.execute"));
    assert_eq!(details.facts.get("memory_boundary").map(String::as_str), Some("final_sort"));
    assert_eq!(details.facts.get("requested_bytes").map(String::as_str), Some("2048"));

    let row = NativeTpchBenchmarkRow::accepted(
        "q01",
        accepted_planning_row("q01"),
        Ok(timed_cpu_run("output-fnv1a64:0000000000000001")),
        Err(execution::NativeRunFailure {
            runtime_started: true,
            message: datafusion_error.to_string(),
            details: Box::new(details),
        }),
        validation::ParityCheck::without_reference(DEFAULT_PARITY_FLOAT_TOLERANCE),
    );
    let report = NativeTpchBenchmarkReport {
        metadata: benchmark_metadata().into(),
        config: NativeTpchBenchmarkConfig {
            query_ids: vec!["q01".to_string()],
            ..NativeTpchBenchmarkConfig::default()
        },
        devices: Vec::new(),
        rows: vec![row],
    };
    let text = report.to_tsv();
    let mut lines = text.lines().filter(|line| !line.starts_with('#'));
    let header = lines.next().expect("benchmark report should contain a TSV header");
    let row = lines.next().expect("benchmark report should contain a data row");
    let header_fields = header.split('\t').collect::<Vec<_>>();
    let row_fields = row.split('\t').collect::<Vec<_>>();
    let facts = row_fields[header_index(&header_fields, "runtime_failure_facts")];

    assert_eq!(row_fields[header_index(&header_fields, "runtime_outcome")], "failed");
    assert_eq!(row_fields[header_index(&header_fields, "runtime_failure_code")], "memory_reservation_failed");
    assert_eq!(row_fields[header_index(&header_fields, "runtime_failure_kind")], "resource_exhausted");
    assert_eq!(row_fields[header_index(&header_fields, "runtime_failure_status")], "temporary");
    assert_eq!(
        row_fields[header_index(&header_fields, "runtime_failure_operation")],
        "algeon_datafusion.native_exec.execute"
    );
    assert!(facts.contains("memory_boundary=final_sort"));
    assert!(facts.contains("native_operation=query_engine.memory.reserve"));
    assert!(facts.contains("requested_bytes=2048"));
}

#[test]
fn planning_failure_preserves_adapter_error_facts() {
    let adapter_error = AdapterError::new(
        ErrorCode::InvalidExecutionPlan,
        "algeon_datafusion.native_planner",
        "native physical planning failed",
    )
    .with_fact("query_id", "q01")
    .with_fact("planner_stage", "native_lowering");
    let row = NativeTpchBenchmarkRow::planning_failure("q01", DataFusionError::from(adapter_error));

    assert_eq!(row.reason_code.as_deref(), Some("physical_planning_failed"));
    assert_eq!(row.unsupported_category.as_deref(), Some("planning"));
    assert!(!row.cpu_runtime_started);
    assert!(!row.native_runtime_started);
    assert_eq!(row.runtime_outcome, NativeDataFusionRuntimeOutcome::NotStarted);
    assert_eq!(row.runtime_failure_details.code.as_deref(), Some("invalid_execution_plan"));
    assert_eq!(row.runtime_failure_details.kind.as_deref(), Some("planning"));
    assert_eq!(row.runtime_failure_details.status.as_deref(), Some("permanent"));
    assert_eq!(row.runtime_failure_details.operation.as_deref(), Some("algeon_datafusion.native_planner"));
    assert_eq!(row.runtime_failure_details.facts.get("planner_stage").map(String::as_str), Some("native_lowering"));
    assert_eq!(bounded_status(&row), "bounded_planning_failed");
}

#[test]
fn cpu_runtime_failure_preserves_adapter_error_facts() {
    let adapter_error =
        AdapterError::new(ErrorCode::InvalidExecutionPlan, "algeon_datafusion.cpu_collect", "cpu collection failed")
            .with_fact("query_id", "q01")
            .with_fact("stage", "collect");
    let datafusion_error = DataFusionError::from(adapter_error);
    let details = execution::FailureDetails::from_datafusion_error(&datafusion_error);
    let row = NativeTpchBenchmarkRow::accepted(
        "q01",
        accepted_planning_row("q01"),
        Err(execution::CpuRunFailure {
            runtime_started: true,
            message: datafusion_error.to_string(),
            details: Box::new(details),
        }),
        Ok(timed_native_run("output-fnv1a64:0000000000000001")),
        validation::ParityCheck::without_reference(DEFAULT_PARITY_FLOAT_TOLERANCE),
    );
    let report = NativeTpchBenchmarkReport {
        metadata: benchmark_metadata().into(),
        config: NativeTpchBenchmarkConfig {
            query_ids: vec!["q01".to_string()],
            ..NativeTpchBenchmarkConfig::default()
        },
        devices: Vec::new(),
        rows: vec![row],
    };
    let text = report.to_tsv();
    let mut lines = text.lines().filter(|line| !line.starts_with('#'));
    let header = lines.next().expect("benchmark report should contain a TSV header");
    let row = lines.next().expect("benchmark report should contain a data row");
    let header_fields = header.split('\t').collect::<Vec<_>>();
    let row_fields = row.split('\t').collect::<Vec<_>>();
    let facts = row_fields[header_index(&header_fields, "cpu_failure_facts")];

    assert_eq!(row_fields[header_index(&header_fields, "parity_status")], "cpu_failed");
    assert_eq!(row_fields[header_index(&header_fields, "cpu_failure_code")], "invalid_execution_plan");
    assert_eq!(row_fields[header_index(&header_fields, "cpu_failure_kind")], "planning");
    assert_eq!(row_fields[header_index(&header_fields, "cpu_failure_status")], "permanent");
    assert_eq!(row_fields[header_index(&header_fields, "cpu_failure_operation")], "algeon_datafusion.cpu_collect");
    assert!(facts.contains("stage=collect"));
    assert!(facts.contains("query_id=q01"));
}
