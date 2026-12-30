use std::{any::Any, sync::Arc};

use arrow::{
    array::{Array, AsArray},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use datafusion::{
    common::{
        DataFusionError, Result as DataFusionResult,
        config::{ConfigEntry, ConfigExtension, ExtensionOptions},
    },
    execution::SessionStateBuilder,
    physical_expr::expressions::col,
    physical_plan::{
        ExecutionPlan,
        projection::{ProjectionExec, ProjectionExpr},
    },
    prelude::{SessionConfig, SessionContext},
};
#[cfg(feature = "cugraph")]
use query_planning::source::GpuResidentSource;
use query_planning::{
    capability::{Reason, Rejection, RejectionOwner},
    plan::{NativePlanCostReason, QueryPlanBuilder},
    source::{LocalParquetSource, SourceNode},
};
#[cfg(feature = "cugraph")]
use query_planning::{expr::Expr, plan::ProjectionOutput};
use serde_json::{Value, json};

use super::{physical::candidate_outcomes_from_report, sql::coverage_batch, *};
use crate::{
    capability::CapabilityReason,
    error::{ClientDetail, Error, ErrorCode, client::MASKED_INTERNAL_ERROR_MESSAGE},
    final_plan_observation::observe_final_plan,
    native_exec::{AlgeonNativeExec, NativeExecutionConfig},
    native_report::FinalPlanDisposition,
    planner::{GpuExecutionMode, NativeOptimizerConfig},
    report::{CandidateOutcome, GpuCandidate, NotSupportedDetail, PlanBlocker, PlanningReport, SinglePartitionOutcome},
    session::AlgeonSessionStateBuilderExt,
};

fn test_execution_config() -> NativeExecutionConfig {
    NativeExecutionConfig::default()
}

fn bounded_optimizer_config() -> NativeOptimizerConfig {
    NativeOptimizerConfig::default()
        .with_native_execution_config(NativeExecutionConfig::default())
        .with_execution_mode(GpuExecutionMode::NativePreferred)
}

fn validation_context(config: NativeOptimizerConfig) -> SessionContext {
    let state = SessionStateBuilder::new_with_default_features().with_algeon_native(config).build();
    SessionContext::new_with_state(state)
}

/// Mimics an invocation-only adapter extension such as an attempt admission
/// binding. It deliberately exposes no declarative configuration entries.
#[derive(Debug, Clone)]
struct InvocationOnlyExtension;

impl ConfigExtension for InvocationOnlyExtension {
    const PREFIX: &'static str = "algeon_datafusion_test_invocation";
}

impl ExtensionOptions for InvocationOnlyExtension {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn cloned(&self) -> Box<dyn ExtensionOptions> {
        Box::new(self.clone())
    }

    fn set(&mut self, _key: &str, _value: &str) -> DataFusionResult<()> {
        unreachable!("invocation-only extensions expose no settings")
    }

    fn entries(&self) -> Vec<ConfigEntry> {
        Vec::new()
    }
}

fn one_column_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("key", DataType::Int64, false)]))
}

fn native_exec_leaf() -> Arc<dyn ExecutionPlan> {
    let schema = one_column_schema();
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::new(
        "/tmp/query-gpu-coverage-not-read.parquet",
        schema,
        vec!["key".to_string()],
    )));
    Arc::new(
        AlgeonNativeExec::try_new_host_for_test(
            builder.finish_with_host_sink(source).unwrap(),
            test_execution_config(),
        )
        .unwrap(),
    )
}

#[cfg(feature = "cugraph")]
/// A native edge relation in the form that planning produces for a graph input: a
/// GPU-resident producer the graph reads on the device.
fn native_edge_producer() -> Arc<dyn ExecutionPlan> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("src", DataType::Int64, false),
        Field::new("dst", DataType::Int64, false),
    ]));
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::new(
        "/tmp/query-gpu-coverage-edges-not-read.parquet",
        schema,
        vec!["src".to_string(), "dst".to_string()],
    )));
    let plan = builder.finish_with_host_sink(source).unwrap().clone_with_gpu_resident_sink();
    Arc::new(AlgeonNativeExec::try_new_producer_for_test("query_gpu_coverage_edges", plan).unwrap())
}

#[cfg(feature = "cugraph")]
fn composed_exec_with_child(child: Arc<dyn ExecutionPlan>, input_name: impl Into<String>) -> Arc<dyn ExecutionPlan> {
    let schema = one_column_schema();
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new(input_name, schema)));
    Arc::new(
        AlgeonNativeExec::try_new_composed_for_test(
            builder.finish_with_host_sink(source).unwrap(),
            vec![child],
            test_execution_config(),
        )
        .unwrap(),
    )
}

#[tokio::test]
async fn validate_query_rejects_multiple_statements_but_not_semicolon_literal() {
    let state = SessionStateBuilder::new()
        .with_algeon_native(NativeOptimizerConfig::default().with_native_execution_config(test_execution_config()))
        .build();
    let ctx = SessionContext::new_with_state(state);

    let literal = validate_query(&ctx, "SELECT ';' AS marker").await.unwrap();
    assert!(literal.rejection().is_none());

    let literal_function_name =
        validate_query(&ctx, "SELECT 'algeon_explain_coverage(''SELECT 1'')' AS marker").await.unwrap();
    assert!(literal_function_name.rejection().is_none());

    let empty = validate_query(&ctx, "").await.unwrap();
    assert!(matches!(
        empty.planning_outcome,
        QueryGpuPlanningOutcome::Rejected(ref rejection)
            if rejection.phase == QueryGpuRejectionPhase::Parsing && rejection.reason_code == "empty_sql"
    ));
    let empty_json = empty.to_json();
    assert_eq!(empty_json["planning_outcome"]["status"], "rejected");
    assert_eq!(empty_json["planning_outcome"]["rejection"]["reason_code"], "empty_sql");
    assert!(empty_json.get("overall").is_none());

    let rejected = validate_query(&ctx, "SELECT ';' AS marker; SELECT 1").await.unwrap();
    assert!(matches!(
        rejected.planning_outcome,
        QueryGpuPlanningOutcome::Rejected(ref rejection)
            if rejection.phase == QueryGpuRejectionPhase::Parsing && rejection.reason_code == "multi_statement_unsupported"
    ));

    let recursive_exists =
        validate_query(&ctx, "SELECT EXISTS (SELECT 1 FROM algeon_explain_coverage('SELECT 1')) AS recursive")
            .await
            .unwrap();
    assert!(matches!(
        recursive_exists.planning_outcome,
        QueryGpuPlanningOutcome::Rejected(ref rejection)
            if rejection.phase == QueryGpuRejectionPhase::Parsing && rejection.reason_code == "coverage_validator_recursion_unsupported"
    ));

    let recursive_array =
        validate_query(&ctx, "SELECT ARRAY[(SELECT count(*) FROM algeon_explain_coverage('SELECT 1'))] AS recursive")
            .await
            .unwrap();
    assert!(matches!(
        recursive_array.planning_outcome,
        QueryGpuPlanningOutcome::Rejected(ref rejection)
            if rejection.phase == QueryGpuRejectionPhase::Parsing && rejection.reason_code == "coverage_validator_recursion_unsupported"
    ));

    let recursive_pipe_where =
        validate_query(&ctx, "SELECT 1 |> WHERE EXISTS (SELECT 1 FROM algeon_explain_coverage('SELECT 1'))")
            .await
            .unwrap();
    assert!(matches!(
        recursive_pipe_where.planning_outcome,
        QueryGpuPlanningOutcome::Rejected(ref rejection)
            if rejection.phase == QueryGpuRejectionPhase::Parsing && rejection.reason_code == "coverage_validator_recursion_unsupported"
    ));

    let recursive_pipe_select = validate_query(
        &ctx,
        "SELECT 1 |> SELECT (SELECT count(*) FROM algeon_explain_coverage('SELECT 1')) AS recursive",
    )
    .await
    .unwrap();
    assert!(matches!(
        recursive_pipe_select.planning_outcome,
        QueryGpuPlanningOutcome::Rejected(ref rejection)
            if rejection.phase == QueryGpuRejectionPhase::Parsing && rejection.reason_code == "coverage_validator_recursion_unsupported"
    ));

    let recursive_unnest =
        validate_query(&ctx, "SELECT * FROM UNNEST(ARRAY[(SELECT count(*) FROM algeon_explain_coverage('SELECT 1'))])")
            .await
            .unwrap();
    assert!(matches!(
        recursive_unnest.planning_outcome,
        QueryGpuPlanningOutcome::Rejected(ref rejection)
            if rejection.phase == QueryGpuRejectionPhase::Parsing && rejection.reason_code == "coverage_validator_recursion_unsupported"
    ));

    let recursive_named_window = validate_query(
        &ctx,
        "SELECT row_number() OVER w AS rn \
             FROM (SELECT 1 AS x) t \
             WINDOW w AS (PARTITION BY (SELECT count(*) FROM algeon_explain_coverage('SELECT 1')))",
    )
    .await
    .unwrap();
    assert!(matches!(
        recursive_named_window.planning_outcome,
        QueryGpuPlanningOutcome::Rejected(ref rejection)
            if rejection.phase == QueryGpuRejectionPhase::Parsing && rejection.reason_code == "coverage_validator_recursion_unsupported"
    ));
}

#[tokio::test]
async fn validate_query_preflight_uses_session_sql_dialect() {
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(SessionConfig::new().set_str("datafusion.sql_parser.dialect", "postgresql"))
        .with_algeon_native(NativeOptimizerConfig::default().with_native_execution_config(test_execution_config()))
        .build();

    let rejection = preflight_single_query(&state, "SELECT $$algeon_explain_coverage('SELECT 1')$$ AS marker");
    assert!(rejection.is_ok(), "postgresql dollar-quoted literal should not be rejected: {rejection:?}");
}

#[tokio::test]
async fn validate_query_reports_capability_misses_without_terminal_rejection() {
    let ctx = validation_context(bounded_optimizer_config());

    let cpu = validate_query(&ctx, "SELECT random() AS r").await.unwrap();
    assert_eq!(cpu.gpu_path(), "cpu");
    assert!(cpu.validated_under.native_optimizer_rule_installed);
    assert_eq!(cpu.validated_under.optimizer_config_source, "installed_session_rule");
    let cpu_cov = cpu.final_plan_coverage().expect("cpu final plan coverage");
    assert_eq!(cpu_cov.disposition(), FinalPlanDisposition::DataFusion);
    assert_eq!(cpu_cov.native_fragment_count(), 0);
    assert!(cpu.candidate_outcomes.iter().any(|outcome| outcome.selection == CandidateOutcomeKind::NotSupported
        && outcome.reason_code.as_deref() == Some(CapabilityReason::UnsupportedExpression.code())
        && outcome.reason_kind == Some(QueryGpuCandidateReasonKind::Expression)
        && outcome.remedy.as_ref().is_some_and(|remedy| remedy.code == "rewrite_expression")));

    let unsupported = validate_query(&ctx, "SELECT CAST('1' AS DECIMAL(39, 0)) AS values").await.unwrap();
    assert_eq!(unsupported.gpu_path(), "cpu");
    let unsup_cov = unsupported.final_plan_coverage().expect("unsupported final plan coverage");
    assert_eq!(unsup_cov.disposition(), FinalPlanDisposition::DataFusion);
    assert_eq!(unsup_cov.native_fragment_count(), 0);
    assert_eq!(unsup_cov.datafusion_boundary_count(), 0);
    assert!(unsupported.candidate_outcomes.iter().any(|outcome| outcome.selection
        == CandidateOutcomeKind::NotSupported
        && outcome.reason_code.as_deref() == Some(CapabilityReason::UnsupportedType.code())
        && outcome.reason_kind == Some(QueryGpuCandidateReasonKind::ArrowType)
        && outcome.remedy.as_ref().is_some_and(|remedy| remedy.code == "exclude_unsupported_type")));
}

#[test]
fn candidate_outcomes_classify_cost_decisions_as_cost() {
    let report = PlanningReport::from_outcomes([CandidateOutcome::NotSelectedByCost {
        candidate: GpuCandidate::new("ProjectionExec", 1),
        cost_reason: NativePlanCostReason::NoColumnData,
    }]);

    let outcomes = candidate_outcomes_from_report(&report);

    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].selection, CandidateOutcomeKind::NotSelectedByCost);
    assert_eq!(outcomes[0].reason_kind, Some(QueryGpuCandidateReasonKind::Cost));
    assert_eq!(outcomes[0].category.as_deref(), Some("cost"));
    assert_eq!(outcomes[0].reason_code.as_deref(), Some("native_no_column_data_not_selected_by_cost"));
    assert_eq!(outcomes[0].remedy.as_ref().map(|remedy| remedy.code), Some("keep_cpu_without_column_data"));
}

#[test]
fn candidate_outcomes_retain_shape_families_for_unsupported_candidates() {
    let report = PlanningReport::from_outcomes([CandidateOutcome::NotSupported {
        candidate: GpuCandidate::new("UnsupportedNativePhysicalPlan", 1),
        capability_reason: CapabilityReason::UnsupportedExpression,
        detail: NotSupportedDetail::default(),
    }]);

    let outcomes = candidate_outcomes_from_report(&report);

    assert_eq!(outcomes.len(), 1);
    assert_eq!(outcomes[0].selection, CandidateOutcomeKind::NotSupported);
    assert_eq!(outcomes[0].candidate_family, "unsupported_native_physical_plan");
    assert_eq!(outcomes[0].reason_kind, Some(QueryGpuCandidateReasonKind::Expression));
}

/// The contract names a limit, and no one change to the query avoids it.
#[test]
fn a_plan_that_a_compiled_contract_refuses_has_no_remedy() {
    let refused = |reason| CandidateOutcome::NotSupported {
        candidate: GpuCandidate::new("HashJoinExec", 1),
        capability_reason: CapabilityReason::NativeCompiledPipelineUnsupported,
        detail: NotSupportedDetail {
            admission: Some(Rejection::new(RejectionOwner::Plan, reason, [])),
            ..NotSupportedDetail::default()
        },
    };
    let report = PlanningReport::from_outcomes([
        refused(Reason::UnsupportedJoinResidualExpressionCapability),
        refused(Reason::UnsupportedJoinNodeCapability),
    ]);

    let outcomes = candidate_outcomes_from_report(&report);

    let codes = outcomes.iter().map(|outcome| outcome.remedy.as_ref().map(|remedy| remedy.code));
    assert_eq!(codes.collect::<Vec<_>>(), [None, None]);
    // `reason` is the candidate's, so the contract that refused it has another
    // key.
    for outcome in &outcomes {
        let blocking = outcome.blocking.as_ref().unwrap().to_json();
        assert!(blocking["contract_reason"].is_string() && blocking["reason"].is_null(), "{blocking}");
    }
}

#[test]
fn candidate_outcomes_name_the_engine_gap_when_one_partition_keeps_the_rejection() {
    let rejected = |single_partition| CandidateOutcome::NotSupported {
        candidate: GpuCandidate::new("FinalAggregateExec", 1),
        capability_reason: CapabilityReason::NativeDistributedAggregateUnsupported,
        detail: NotSupportedDetail { single_partition, ..NotSupportedDetail::default() },
    };
    let report = PlanningReport::from_outcomes([
        rejected(SinglePartitionOutcome::Lowers),
        rejected(SinglePartitionOutcome::StillRejected),
    ]);

    let remedies = candidate_outcomes_from_report(&report)
        .into_iter()
        .map(|outcome| outcome.remedy.map(|remedy| (remedy.code, remedy.kind)))
        .collect::<Vec<_>>();

    assert_eq!(
        remedies,
        [
            Some(("set_target_partitions_one", QueryGpuRemedyKind::ConfigAction)),
            Some(("unsupported_operator_gap", QueryGpuRemedyKind::EngineGap)),
        ]
    );
}

#[tokio::test]
async fn validate_query_preserves_the_installed_final_plan_policy() {
    let ctx = validation_context(bounded_optimizer_config().with_execution_mode(GpuExecutionMode::NativeRequired));
    let coverage = validate_query(&ctx, "SELECT random() AS r").await.unwrap();

    let rejection = coverage.rejection().expect("rejection");
    assert_eq!(rejection.phase, QueryGpuRejectionPhase::PhysicalPlanning);
    assert_eq!(coverage.gpu_path(), "rejected");
    assert!(
        coverage
            .candidate_outcomes
            .iter()
            .any(|outcome| outcome.reason_code.as_deref() == Some("unsupported_expression"))
    );
    let blocked = coverage
        .candidate_outcomes
        .iter()
        .find(|outcome| outcome.selection == CandidateOutcomeKind::NotSupported)
        .and_then(|outcome| outcome.blocking.as_ref())
        .expect("the first not-supported candidate names its blocking subject");
    // The execution message ends with a pointer to this report, so the report
    // omits it.
    assert_eq!(
        rejection.detail,
        format!(
            "native_required mode rejected a plan that needs DataFusion CPU: GPU execution does not support {}",
            blocked.text()
        ),
        "coverage={coverage:?}"
    );
    assert_eq!(coverage.validated_under.final_plan_requirements, ["no_datafusion_cpu"]);
}

#[tokio::test]
async fn validate_query_without_a_native_rule_fails_closed_with_structured_error() {
    let ctx = SessionContext::new();

    let error = validate_query(&ctx, "SELECT random() AS r").await.unwrap_err();

    assert_eq!(error.code(), ErrorCode::InvalidRequest);
    assert_eq!(error.operation(), "algeon_datafusion.gpu_coverage.validation_config");
    assert_eq!(error.fact_value("reason"), Some("native_optimizer_rule_not_installed"));
}

#[tokio::test]
async fn validate_query_metadata_uses_effective_session_optimizer_options() {
    let optimizer_config = NativeOptimizerConfig::default()
        .with_native_execution_config(test_execution_config())
        .with_execution_mode(GpuExecutionMode::NativeRequired);
    let mut session_config = SessionConfig::new();
    // The deleted pipeline-mode session key is rejected; the single bounded
    // path projects the canonical execution-mode label.
    assert!(session_config.options_mut().set("algeon_datafusion.native.pipeline_execution_mode", "adaptive").is_err());
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(session_config)
        .with_algeon_native(optimizer_config)
        .build();
    let ctx = SessionContext::new_with_state(state);

    let coverage = validate_query(&ctx, "SELECT 1 AS value").await.unwrap();

    assert_eq!(coverage.validated_under.execution_mode.as_deref(), Some("bounded"));
    assert_eq!(coverage.validated_under.final_plan_requirements, ["no_datafusion_cpu"]);
}

#[tokio::test]
async fn validate_query_session_fingerprint_ignores_invocation_local_extensions() {
    let state = SessionStateBuilder::new_with_default_features().with_algeon_native(bounded_optimizer_config()).build();
    let baseline =
        validate_query(&SessionContext::new_with_state(state.clone()), "SELECT random() AS r").await.unwrap();

    let mut invocation_builder = SessionStateBuilder::new_from_existing(state);
    invocation_builder
        .config()
        .get_or_insert_with(Default::default)
        .options_mut()
        .extensions
        .insert(InvocationOnlyExtension);
    let invocation =
        validate_query(&SessionContext::new_with_state(invocation_builder.build()), "SELECT random() AS r")
            .await
            .unwrap();

    assert_eq!(
        baseline.validated_under.session_config_fingerprint, invocation.validated_under.session_config_fingerprint,
        "opaque invocation state must not change coverage evidence"
    );
}

#[tokio::test]
async fn validate_query_concurrent_calls_report_their_own_planning_diagnostics() {
    let ctx = validation_context(bounded_optimizer_config());

    let (native, cpu) = tokio::join!(
        validate_query(&ctx, "SELECT x AS value FROM (VALUES (1)) AS t(x)"),
        validate_query(&ctx, "SELECT random() AS r")
    );
    let native = native.unwrap();
    let cpu = cpu.unwrap();

    assert_eq!(native.gpu_path(), "native");
    assert_eq!(native.final_plan_coverage().unwrap().disposition(), FinalPlanDisposition::Native);
    assert!(native.candidate_outcomes.iter().any(|outcome| {
        outcome.selection == CandidateOutcomeKind::Selected
            && outcome.reason_code.is_none()
            && outcome.reason_kind.is_none()
            && !outcome.candidate_family.is_empty()
    }));
    assert!(native.input_physical_plan_root.is_some(), "coverage={native:?}");
    assert!(native.input_physical_plan_shape.is_some(), "coverage={native:?}");
    assert!(native.to_json()["candidate_outcomes"].as_array().is_some_and(|outcomes| {
        outcomes.iter().any(|outcome| {
            outcome["outcome"].as_str() == Some("selected")
                && outcome["reason_code"].is_null()
                && outcome["reason_kind"].is_null()
                && outcome["candidate_family"].as_str().is_some_and(|family| !family.is_empty())
                && outcome["category"].is_null()
                && outcome["remedy_code"].is_null()
                && outcome["remedy_kind"].is_null()
                && outcome["remedy"].is_null()
                && outcome["blocking"].is_null()
        })
    }));
    assert_eq!(cpu.gpu_path(), "cpu");
    assert!(cpu.candidate_outcomes.iter().any(|outcome| {
        outcome.reason_code.as_deref() == Some("unsupported_expression") && !outcome.candidate_family.is_empty()
    }));
    let blocking = cpu
        .candidate_outcomes
        .iter()
        .find_map(|outcome| outcome.blocking.as_ref())
        .expect("the unsupported random() candidate names what blocked it");
    assert_eq!((blocking.kind(), blocking.text()), ("scalar_function", "scalar function random in `random()`"));
    assert!(cpu.to_json()["candidate_outcomes"].as_array().is_some_and(|outcomes| {
        outcomes.iter().any(|outcome| outcome["blocking"]["function"].as_str() == Some("random"))
    }));
}

#[test]
fn planning_io_phase_marks_planning_did_io_without_retained_diagnostics() {
    let error = DataFusionError::External(Box::new(Error::new(
        ErrorCode::SourceTemporaryFailure,
        "algeon_datafusion.test",
        "temporary source failure",
    )));
    let phase = classify_physical_planning_error(&error);

    assert_eq!(phase, QueryGpuRejectionPhase::PlanningIo);
    assert!(planning_did_io_for_physical_error(phase));
    assert!(!planning_did_io_for_physical_error(QueryGpuRejectionPhase::PhysicalPlanning));
}

#[test]
fn coverage_preflight_ignores_retired_rejection_facts() {
    let retired_facts: [(&'static str, &'static str); 2] = [
        ("fallback_reason", "iceberg_table_format_unavailable"),
        ("leaf_guard_first_rejection", "unsupported_legacy_leaf"),
    ];

    for (retired_key, retired_value) in retired_facts {
        let error = DataFusionError::External(Box::new(
            Error::new(ErrorCode::UnsupportedOperator, "algeon_datafusion.test", "unsupported operator")
                .with_fact(retired_key, retired_value),
        ));

        let rejection = QueryGpuRejection::from_datafusion_error(QueryGpuRejectionPhase::PhysicalPlanning, &error);

        assert_eq!(rejection.reason_code, ErrorCode::UnsupportedOperator.as_str(), "retired fact `{retired_key}`");
        assert_eq!(
            classify_physical_planning_error(&error),
            QueryGpuRejectionPhase::PhysicalPlanning,
            "retired fact `{retired_key}` must not change coverage phase"
        );
    }
}

/// A rejection shows what the Flight status shows for the same failure: the
/// code `classify` assigns, and the static message for failures whose raw text
/// the server withholds.
#[tokio::test]
async fn rejection_matches_the_code_and_masking_of_the_flight_status() {
    let foreign = DataFusionError::Execution("reader failed on /private/customer.parquet".to_string());
    let rejection = QueryGpuRejection::from_datafusion_error(QueryGpuRejectionPhase::PhysicalPlanning, &foreign);
    assert_eq!(rejection.reason_code, ErrorCode::Internal.as_str());
    assert_eq!(rejection.detail, MASKED_INTERNAL_ERROR_MESSAGE);

    let typed = DataFusionError::External(Box::new(Error::new(
        ErrorCode::Internal,
        "algeon_datafusion.test",
        "invariant broke at /private/customer.parquet",
    )));
    let rejection = QueryGpuRejection::from_datafusion_error(QueryGpuRejectionPhase::PhysicalPlanning, &typed);
    assert_eq!(rejection.reason_code, ErrorCode::Internal.as_str());
    assert_eq!(rejection.detail, MASKED_INTERNAL_ERROR_MESSAGE);

    let ctx = validation_context(bounded_optimizer_config());
    let coverage = validate_query(&ctx, "SELEC 1").await.unwrap();
    let rejection = coverage.rejection().expect("a syntax error is a rejection");
    assert_eq!(rejection.phase, QueryGpuRejectionPhase::Parsing);
    assert_eq!(rejection.reason_code, ErrorCode::SqlParse.as_str());
    assert!(rejection.detail.starts_with("invalid SQL statement: "), "{}", rejection.detail);
}

/// A failure whose raw text the server withholds keeps that text on the
/// rejection for in-process callers. No serialized projection carries it.
#[tokio::test]
async fn masked_rejection_keeps_its_raw_text_in_process_only() {
    const RAW_PATH: &str = "/private/customer.parquet";
    let foreign = DataFusionError::Execution(format!("reader failed on {RAW_PATH}"));
    let typed = DataFusionError::External(Box::new(Error::new(
        ErrorCode::Internal,
        "algeon_datafusion.test",
        format!("invariant broke at {RAW_PATH}"),
    )));

    for error in [foreign, typed] {
        let rejection = QueryGpuRejection::from_datafusion_error(QueryGpuRejectionPhase::PhysicalPlanning, &error);
        assert_eq!(rejection.detail, MASKED_INTERNAL_ERROR_MESSAGE);
        assert!(rejection.trusted_diagnostic.contains(RAW_PATH), "{}", rejection.trusted_diagnostic);

        let coverage = QueryGpuCoverage::rejected(validated_under_for_tests(), rejection);
        let rejection = coverage.rejection().expect("a rejected coverage carries its rejection");
        assert_eq!(rejection.detail, MASKED_INTERNAL_ERROR_MESSAGE);
        assert!(rejection.trusted_diagnostic.contains(RAW_PATH), "{}", rejection.trusted_diagnostic);

        assert!(!coverage.to_json().to_string().contains(RAW_PATH));
        let batch = coverage_batch(&coverage, ExplainGpuOutputMode::Rows, None).unwrap();
        for column in batch.columns().iter().filter_map(|column| column.as_string_opt::<i32>()) {
            assert!(column.iter().flatten().all(|value| !value.contains(RAW_PATH)), "{column:?}");
        }
    }

    let ctx = validation_context(bounded_optimizer_config());
    let empty = validate_query(&ctx, "").await.unwrap();
    let rejection = empty.rejection().expect("empty SQL is a rejection");
    assert_eq!(rejection.trusted_diagnostic, rejection.detail);
}

/// The one row of `coverage` and the `rejection` object of its
/// `coverage_json`, after a check that both state the same subject and remedy.
fn rejected_summary(coverage: &QueryGpuCoverage) -> (RecordBatch, Value) {
    assert_eq!(coverage.gpu_path(), "rejected");
    let batch = coverage_batch(coverage, ExplainGpuOutputMode::Rows, None).unwrap();
    let rejection = coverage.to_json()["planning_outcome"]["rejection"].clone();
    let detail: Value = serde_json::from_str(summary_text(&batch, "detail_json").unwrap()).unwrap();
    assert_eq!(detail["blocking"], rejection["blocking"]);
    assert_eq!(summary_text(&batch, "reason_code"), rejection["reason_code"].as_str());
    assert_eq!(summary_text(&batch, "blocking"), rejection["blocking"]["text"].as_str());
    for column in ["remedy_code", "remedy_kind", "remedy"] {
        assert_eq!(summary_text(&batch, column), rejection[column].as_str(), "{column}");
    }
    (batch, rejection)
}

fn summary_text<'a>(batch: &'a RecordBatch, column: &str) -> Option<&'a str> {
    let values = batch.column_by_name(column).unwrap().as_string::<i32>();
    values.is_valid(0).then(|| values.value(0))
}

/// A name DataFusion cannot resolve is a typed subject. No fixed sentence is
/// right for every such query, so it has no remedy. A failure whose text the
/// server withholds states neither.
#[tokio::test]
async fn unresolved_columns_name_their_subject_without_a_remedy() {
    let ctx = validation_context(bounded_optimizer_config());
    for table in ["left_ids", "right_ids"] {
        ctx.sql(&format!("CREATE TABLE {table} AS VALUES (1), (2)")).await.unwrap().collect().await.unwrap();
    }
    for (sql, code, reason, column) in [
        ("SELECT missing FROM left_ids", "field_not_found", "column_not_found", "missing"),
        ("SELECT l.nope FROM left_ids AS l", "field_not_found", "column_not_found", "l.nope"),
        ("SELECT column1 FROM left_ids, right_ids", "datafusion_planning", "ambiguous_column", "column1"),
    ] {
        let coverage = validate_query(&ctx, sql).await.unwrap();
        let (batch, rejection) = rejected_summary(&coverage);
        assert_eq!(batch.num_rows(), 1, "{sql}");
        assert_eq!(rejection["reason_code"], code, "{sql}");
        assert_eq!(
            rejection["blocking"],
            json!({"kind": "column_reference", "text": format!("column `{column}`"), "reason": reason, "column": column}),
            "{sql}"
        );
        assert!(rejection["remedy_code"].is_null(), "{sql}");
    }

    // The name pasted into another query names the same column.
    for (name, column) in [
        ("null", "\"null\""),
        ("true", "\"true\""),
        ("from", "\"from\""),
        ("current_date", "\"current_date\""),
        ("cube", "\"cube\""),
        ("rollup", "\"rollup\""),
        ("interval", "\"interval\""),
        ("distinct", "\"distinct\""),
        ("not", "\"not\""),
        ("all", "\"all\""),
        ("exists", "\"exists\""),
        ("Upper", "\"Upper\""),
        ("a.b", "\"a.b\""),
        ("in\"side", "\"in\"\"side\""),
        ("", "\"\""),
        ("missing", "missing"),
        ("value", "value"),
    ] {
        let quoted = format!("\"{}\"", name.replace('"', "\"\""));
        for (qualifier, table) in [("", ""), ("l.", ""), ("\"from\".", " JOIN left_ids AS \"from\" ON true")] {
            let column = format!("{qualifier}{column}");
            for reference in [&format!("{qualifier}{quoted}"), &column] {
                let sql = format!(
                    "SELECT {reference}, 1 FROM left_ids AS l{table} WHERE {reference} IS NULL GROUP BY {reference}"
                );
                let coverage = validate_query(&ctx, &sql).await.unwrap();
                let (_, rejection) = rejected_summary(&coverage);
                assert_eq!(rejection["blocking"]["column"], column.as_str(), "{sql}: {rejection}");
            }
        }
    }

    let masked = DataFusionError::External(Box::new(
        Error::new(ErrorCode::Internal, "algeon_datafusion.test", "invariant broke")
            .with_client_detail(ClientDetail::RelationFieldName {
                function_name: "cugraph_bfs".into(),
                relation_role: "edges".into(),
                field: "src".to_string(),
            })
            .with_remedy(PROVIDE_RELATION_COLUMN),
    ));
    let rejection = QueryGpuRejection::from_datafusion_error(QueryGpuRejectionPhase::PhysicalPlanning, &masked);
    let (_, rejection) = rejected_summary(&QueryGpuCoverage::rejected(validated_under_for_tests(), rejection));
    assert!(rejection["blocking"].is_null() && rejection["remedy"].is_null(), "{rejection}");
}

/// A query that plans runs. The subject and the remedy of a candidate that
/// another candidate covers stay on the candidate row.
#[test]
fn a_planned_summary_does_not_ask_for_a_rewrite() {
    let plan = native_exec_leaf();
    let candidates = candidate_outcomes_from_report(&PlanningReport::from_outcomes([CandidateOutcome::NotSupported {
        candidate: GpuCandidate::new("ScalarSubqueryExec", 1),
        capability_reason: CapabilityReason::UnsupportedOperator,
        detail: NotSupportedDetail {
            blocker: Some(Box::new(PlanBlocker::Operator("ScalarSubqueryExec".to_string()))),
            ..NotSupportedDetail::default()
        },
    }]));
    let observation = observe_final_plan(plan.as_ref());
    let coverage = QueryGpuCoverage::planned(
        validated_under_for_tests(),
        plan.as_ref(),
        observation,
        candidates,
        Vec::new(),
        None,
    );
    assert_eq!(coverage.gpu_path(), "native");
    let batch = coverage_batch(&coverage, ExplainGpuOutputMode::Rows, None).unwrap();
    for column in ["blocking", "remedy_code", "remedy_kind", "remedy"] {
        let values = batch.column_by_name(column).unwrap();
        assert!(values.is_null(0) && values.is_valid(1), "{column}: {values:?}");
    }
}

#[test]
fn generic_cpu_parent_over_native_fragment_is_partial() {
    let child = native_exec_leaf();
    let schema = child.schema();
    let plan = Arc::new(
        ProjectionExec::try_new(
            [ProjectionExpr { expr: col("key", &schema).unwrap(), alias: "key".to_string() }],
            child,
        )
        .unwrap(),
    ) as Arc<dyn ExecutionPlan>;

    let observation = observe_final_plan(plan.as_ref());
    let coverage = QueryGpuCoverage::planned(
        validated_under_for_tests(),
        plan.as_ref(),
        observation,
        Vec::new(),
        Vec::new(),
        None,
    );

    assert_eq!(coverage.gpu_path(), "partial_native");
    let plan_cov = coverage.final_plan_coverage().unwrap();
    assert_eq!(plan_cov.disposition(), FinalPlanDisposition::Mixed);
    assert_eq!(plan_cov.datafusion_boundary_count(), 1);
}

#[cfg(feature = "cugraph")]
mod cugraph {
    use std::{collections::BTreeSet, path::Path};

    use arrow::array::{ArrayRef, Int64Array};
    use datafusion::{
        common::config::ConfigOptions,
        datasource::{MemTable, memory::MemorySourceConfig, object_store::ObjectStoreUrl},
        object_store::{ObjectStore, memory::InMemory},
        physical_optimizer::PhysicalOptimizerRule,
        physical_plan::coop::CooperativeExec,
        prelude::ParquetReadOptions,
    };
    use query_planning::mode::StatisticalAggregateExecutionMode;

    use super::*;
    use crate::{
        cugraph_sql::{
            CugraphAlgoExec, CugraphAlgorithm, CugraphAlgorithmParams, CugraphAlgorithmSpec,
            CugraphGraphConstructionPolicy, CugraphGraphOptions, CugraphSqlConfig, CugraphTriangleCountAllParams,
            result_schema_for_params,
        },
        error::DataFusionErrorExt,
        gpu_coverage::remedy::{RUN_TIME_REMEDIES, rejection_remedies},
        planner::{AlgeonNativePhysicalOptimizerRule, FinalPlanDisposition, classify_final_plan},
    };

    fn edge_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("src", DataType::Int64, false),
            Field::new("dst", DataType::Int64, false),
        ]))
    }

    fn memory_edge_source() -> Arc<dyn ExecutionPlan> {
        let schema = edge_schema();
        let src = Arc::new(Int64Array::from(vec![1_i64, 2])) as ArrayRef;
        let dst = Arc::new(Int64Array::from(vec![2_i64, 3])) as ArrayRef;
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![src, dst]).unwrap();
        MemorySourceConfig::try_new_exec(&[vec![batch]], schema, None).unwrap()
    }

    fn purchases_context() -> SessionContext {
        let state = SessionStateBuilder::new_with_default_features()
            .with_algeon_native(bounded_optimizer_config())
            .try_with_cugraph_sql(CugraphSqlConfig::default())
            .unwrap()
            .build();
        let ctx = SessionContext::new_with_state(state);
        for (table, columns) in [("purchases", vec!["buyer", "item", "quantity"]), ("products", vec!["id"])] {
            let fields = columns.into_iter().map(|column| Field::new(column, DataType::Int64, false));
            let schema = Arc::new(Schema::new(fields.collect::<Vec<_>>()));
            let batch = RecordBatch::new_empty(Arc::clone(&schema));
            ctx.register_table(table, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
        }
        ctx
    }

    /// The remedy names no column of the query, so two queries that share one
    /// have the same sentence, and each states its own facts.
    #[tokio::test]
    async fn a_rejected_call_states_a_fixed_remedy_and_its_own_facts() {
        const COUNTED_EDGES: &str = "WITH purchase_edges AS (
             SELECT buyer AS src, item AS dst, COUNT(*) AS weight FROM purchases GROUP BY buyer, item)";
        const RECOMMEND: &str = "SELECT p.vertex, p.value FROM cugraph_personalized_pagerank(
             edges => (SELECT src, dst, {weight} FROM purchase_edges),
             personalization => (SELECT 123 AS vertex, 1 AS value), duplicate_edges => 'sum', directed => false) AS p
             JOIN products AS i ON i.id = p.vertex WHERE p.vertex <> 123 ORDER BY p.value DESC, p.vertex LIMIT 20";
        let cast_to_double =
            Some(("cast_to_double", "Cast the input column to DOUBLE if precision loss is acceptable."));
        let ctx = purchases_context();
        for (sql, code, remedy, blocking) in [
            (
                format!("{COUNTED_EDGES} {}", RECOMMEND.replace("{weight}", "weight")),
                "unsupported_type",
                cast_to_double,
                json!({
                    "kind": "relation_field",
                    "text": "field `edges.weight` of cugraph_personalized_pagerank with Arrow type `Int64`",
                    "reason": "unsupported_weight_dtype",
                    "function_name": "cugraph_personalized_pagerank",
                    "relation_role": "edges",
                    "field": "weight",
                    "actual_type": "Int64",
                    "expected_types": ["Float32", "Float64"],
                    "precision_loss_possible": true,
                }),
            ),
            (
                "SELECT * FROM cugraph_personalized_pagerank(
                     edges => (SELECT buyer AS src, item AS dst FROM purchases),
                     personalization => (SELECT buyer AS vertex, CAST(1 AS DECIMAL(5, 0)) AS value FROM purchases))"
                    .to_string(),
                "unsupported_type",
                cast_to_double,
                json!({
                    "kind": "relation_field",
                    "text": "field `personalization.value` of cugraph_personalized_pagerank with Arrow type `Decimal128(5, 0)`",
                    "reason": "unsupported_value_dtype",
                    "function_name": "cugraph_personalized_pagerank",
                    "relation_role": "personalization",
                    "field": "value",
                    "actual_type": "Decimal128(5, 0)",
                    "expected_types": ["Float32", "Float64"],
                    "precision_loss_possible": false,
                }),
            ),
            // Matching the other vertices would not make this one accepted.
            (
                "SELECT * FROM cugraph_personalized_pagerank(
                     edges => (SELECT buyer AS src, item AS dst FROM purchases),
                     personalization => (SELECT CAST(buyer AS DOUBLE) AS vertex, 1 AS value FROM purchases))"
                    .to_string(),
                "unsupported_type",
                None,
                json!({
                    "kind": "relation_field",
                    "text": "field `personalization.vertex` of cugraph_personalized_pagerank with Arrow type `Float64`",
                    "reason": "unsupported_vertex_dtype",
                    "function_name": "cugraph_personalized_pagerank",
                    "relation_role": "personalization",
                    "field": "vertex",
                    "actual_type": "Float64",
                    "expected_types": ["Int32", "Int64"],
                    "precision_loss_possible": true,
                }),
            ),
            // No type is accepted, so none is listed.
            (
                "SELECT * FROM cugraph_bfs(
                     edges => (SELECT CAST(buyer AS VARCHAR) AS src, CAST(item AS VARCHAR) AS dst,
                               quantity AS edge_id FROM purchases), source_vertex => 'a')"
                    .to_string(),
                "required_gpu_operation_unsupported",
                None,
                json!({
                    "kind": "relation_field",
                    "text": "field `edges.edge_id` of cugraph_bfs with Arrow type `Int64`",
                    "reason": "edge_id_with_mapped_vertices",
                    "function_name": "cugraph_bfs",
                    "relation_role": "edges",
                    "field": "edge_id",
                    "actual_type": "Int64",
                }),
            ),
            // A parameter without a type is not the cause here, so a cast of it
            // is no remedy.
            (
                "SELECT * FROM cugraph_bfs(
                     edges => (SELECT CAST(buyer AS VARCHAR) AS src, CAST(item AS VARCHAR) AS dst,
                               $1 AS edge_id FROM purchases), source_vertex => 'a')"
                    .to_string(),
                "required_gpu_operation_unsupported",
                None,
                json!({
                    "kind": "relation_field",
                    "text": "field `edges.edge_id` of cugraph_bfs, a statement parameter without a type",
                    "reason": "edge_id_with_mapped_vertices",
                    "function_name": "cugraph_bfs",
                    "relation_role": "edges",
                    "field": "edge_id",
                }),
            ),
            // No cast makes text a weight in every query.
            (
                "SELECT * FROM cugraph_pagerank(
                     edges => (SELECT buyer AS src, item AS dst, 'heavy' AS weight FROM purchases))"
                    .to_string(),
                "unsupported_type",
                None,
                json!({
                    "kind": "relation_field",
                    "text": "field `edges.weight` of cugraph_pagerank with Arrow type `Utf8`",
                    "reason": "unsupported_weight_dtype",
                    "function_name": "cugraph_pagerank",
                    "relation_role": "edges",
                    "field": "weight",
                    "actual_type": "Utf8",
                    "expected_types": ["Float32", "Float64"],
                }),
            ),
            (
                "SELECT * FROM cugraph_pagerank(edges => (SELECT buyer AS src, item FROM purchases))".to_string(),
                "field_not_found",
                Some(("provide_relation_column", "Give the relation a column with the required name.")),
                json!({
                    "kind": "relation_field",
                    "text": "field `edges.dst` of cugraph_pagerank",
                    "reason": "column_not_found",
                    "function_name": "cugraph_pagerank",
                    "relation_role": "edges",
                    "field": "dst",
                }),
            ),
            (
                "SELECT * FROM cugraph_pagerank(
                     edges => (SELECT buyer AS src, item AS dst, quantity AS wt FROM purchases))"
                    .to_string(),
                "invalid_request",
                Some((
                    "rename_or_remove_column",
                    "Rename the column to a name that the relation accepts, or remove it from the relation.",
                )),
                json!({
                    "kind": "relation_field",
                    "text": "field `edges.wt` of cugraph_pagerank",
                    "reason": "unrecognized_relation_column",
                    "function_name": "cugraph_pagerank",
                    "relation_role": "edges",
                    "field": "wt",
                }),
            ),
            (
                "SELECT * FROM cugraph_pagerank(
                     edges => (SELECT buyer AS src, CAST(item AS VARCHAR) AS dst FROM purchases))"
                    .to_string(),
                "unsupported_type",
                Some(("match_vertex_types", "Give every vertex column and vertex option of the call the same type.")),
                json!({
                    "kind": "relation_field",
                    "text": "field `edges.dst` of cugraph_pagerank with Arrow type `Utf8View`",
                    "reason": "vertex_dtype_mismatch",
                    "function_name": "cugraph_pagerank",
                    "relation_role": "edges",
                    "field": "dst",
                    "actual_type": "Utf8View",
                    "expected_types": ["Int32", "Int64"],
                }),
            ),
            (
                "SELECT * FROM cugraph_pagerank(edges => (SELECT buyer AS src, item AS dst FROM purchases))
                 JOIN cugraph_pagerank(edges => (SELECT item AS src, buyer AS dst FROM purchases)) ON true"
                    .to_string(),
                "datafusion_planning",
                Some(("alias_each_call", "Give each call of the GPU function its own alias.")),
                json!({
                    "kind": "repeated_function_call",
                    "text": "repeated call of cugraph_pagerank without an alias",
                    "reason": "function_alias_required",
                    "function_name": "cugraph_pagerank",
                }),
            ),
            // One alias for two calls, and relations that are no calls, whose
            // name a function has or could have.
            (
                "SELECT * FROM cugraph_pagerank(edges => (SELECT buyer AS src, item AS dst FROM purchases)) AS p
                 JOIN cugraph_pagerank(edges => (SELECT item AS src, buyer AS dst FROM purchases)) AS p ON true"
                    .to_string(),
                "datafusion_planning",
                None,
                Value::Null,
            ),
            (
                "WITH cugraph_scores AS (SELECT buyer FROM purchases)
                 SELECT * FROM cugraph_scores JOIN cugraph_scores ON true"
                    .to_string(),
                "datafusion_planning",
                None,
                Value::Null,
            ),
            (
                "WITH cugraph_pagerank AS (SELECT buyer FROM purchases)
                 SELECT * FROM cugraph_pagerank JOIN cugraph_pagerank ON true"
                    .to_string(),
                "datafusion_planning",
                None,
                Value::Null,
            ),
            // The subject is one line, and the field has the name as it is.
            (
                "SELECT \"No Such\nCol\" FROM purchases".to_string(),
                "field_not_found",
                None,
                json!({
                    "kind": "column_reference",
                    "text": "column `\"No Such\\nCol\"`",
                    "reason": "column_not_found",
                    "column": "\"No Such\nCol\"",
                }),
            ),
            (
                "SELECT p.\"Buyer\" FROM purchases AS p".to_string(),
                "field_not_found",
                None,
                json!({
                    "kind": "column_reference",
                    "text": "column `p.\"Buyer\"`",
                    "reason": "column_not_found",
                    "column": "p.\"Buyer\"",
                }),
            ),
        ] {
            let coverage = validate_query(&ctx, &sql).await.unwrap();
            let (batch, rejection) = rejected_summary(&coverage);
            assert_eq!(batch.num_rows(), 1, "a call that fails to plan has no candidate: {sql}");
            assert_eq!(rejection["reason_code"], code, "{sql}: {rejection}");
            assert_eq!(rejection["blocking"], blocking, "{sql}");
            assert_eq!(rejection["remedy_code"].as_str().zip(rejection["remedy"].as_str()), remedy, "{sql}");
            assert_eq!(rejection["remedy_kind"].as_str(), remedy.map(|_| "user_action"), "{sql}");
        }

        // The summary of the first query names all that its correction needs.
        let corrected = RECOMMEND.replace("{weight}", "CAST(weight AS DOUBLE) AS weight");
        ctx.state().create_logical_plan(&format!("{COUNTED_EDGES} {corrected}")).await.unwrap();
    }

    /// The settings that a configuration remedy changes.
    #[derive(Debug, Clone, Copy)]
    struct Settings {
        target_partitions: usize,
        exact_statistics: bool,
    }

    const FOUR_PARTITIONS: Settings = Settings { target_partitions: 4, exact_statistics: false };
    const ONE_PARTITION: Settings = Settings { target_partitions: 1, ..FOUR_PARTITIONS };

    /// A session with `items`, the same rows in three partitions, `edges`, and
    /// the Parquet tables that a source remedy asks to change.
    async fn remedy_context(settings: Settings, directory: &Path) -> SessionContext {
        let statistics = if settings.exact_statistics {
            StatisticalAggregateExecutionMode::DataFusionExactHostWelford
        } else {
            StatisticalAggregateExecutionMode::GpuNativeTolerant
        };
        let execution = NativeExecutionConfig::default().with_statistical_aggregate_execution_mode(statistics);
        let mut config = SessionConfig::new().with_target_partitions(settings.target_partitions);
        // A partitioned join gives a grouping above it several partitions.
        config.options_mut().optimizer.hash_join_single_partition_threshold = 0;
        config.options_mut().optimizer.hash_join_single_partition_threshold_rows = 0;
        let state = SessionStateBuilder::new_with_default_features()
            .with_config(config)
            .with_algeon_native(bounded_optimizer_config().with_native_execution_config(execution))
            .try_with_cugraph_sql(CugraphSqlConfig::default())
            .unwrap()
            .build();
        let ctx = SessionContext::new_with_state(state);
        let batches = SessionContext::new()
            .sql(
                "SELECT k, v, CAST(v AS DOUBLE) AS d, CAST('2026-01-01' AS DATE) AS day,
                        arrow_cast('x', 'BinaryView') AS bin, CAST(v AS DECIMAL(39, 0)) AS wide
                 FROM (VALUES (1, 10), (1, 20), (2, 30), (2, NULL)) AS t(k, v)",
            )
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        for (table, partitions) in [("items", 1), ("partitioned_items", 3)] {
            let items = MemTable::try_new(batches[0].schema(), vec![batches.clone(); partitions]).unwrap();
            ctx.register_table(table, Arc::new(items)).unwrap();
        }

        let memory = ObjectStoreUrl::parse("memory://staged").unwrap();
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        ctx.register_object_store(memory.as_ref(), store);
        let writer = SessionContext::new();
        for (table, files) in [
            ("edges", ["SELECT 1 AS src, 2 AS dst", "SELECT 2 AS src, 3 AS dst"]),
            ("one_schema", ["SELECT 1 AS a, 2 AS b", "SELECT 3 AS a, 4 AS b"]),
            ("two_schemas", ["SELECT 1 AS a, 2 AS b", "SELECT 4 AS b, 3 AS a"]),
        ] {
            let path = directory.join(table);
            std::fs::create_dir_all(&path).unwrap();
            for (index, rows) in files.into_iter().enumerate() {
                let file = path.join(format!("part-{index}.parquet"));
                let copy = format!("COPY ({rows}) TO '{}' STORED AS PARQUET", file.display());
                writer.sql(&copy).await.unwrap().collect().await.unwrap();
            }
            ctx.register_parquet(table, path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
        }
        std::fs::write(directory.join("one.csv"), "a,b\n1,2\n").unwrap();
        std::fs::write(directory.join("one.json"), "{\"a\": 1, \"b\": 2}\n").unwrap();
        let files = directory.display();
        for statement in [
            format!("CREATE EXTERNAL TABLE one_csv STORED AS CSV LOCATION '{files}/one.csv'"),
            format!("CREATE EXTERNAL TABLE one_json STORED AS JSON LOCATION '{files}/one.json'"),
            format!("CREATE EXTERNAL TABLE sorted STORED AS PARQUET WITH ORDER (a) LOCATION '{files}/one_schema'"),
            format!("COPY (SELECT 1 AS a, '7' AS p) TO '{files}/parts/' STORED AS PARQUET PARTITIONED BY (p)"),
            format!("CREATE EXTERNAL TABLE parts STORED AS PARQUET PARTITIONED BY (p) LOCATION '{files}/parts/'"),
        ] {
            ctx.sql(&statement).await.unwrap().collect().await.unwrap();
        }
        ctx.sql("COPY (SELECT 1 AS a, 2 AS b) TO 'memory://staged/remote.parquet' STORED AS PARQUET")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        ctx.register_parquet("remote", "memory://staged/remote.parquet", ParquetReadOptions::default()).await.unwrap();
        ctx
    }

    /// The remedy codes that `EXPLAIN GPU` of `sql` gives, on the summary and
    /// on the candidates.
    async fn remedy_codes(settings: Settings, directory: &Path, sql: &str) -> (Vec<&'static str>, QueryGpuCoverage) {
        let coverage = validate_query(&remedy_context(settings, directory).await, sql).await.unwrap();
        let candidates = coverage.candidate_outcomes.iter();
        let codes = candidates
            .filter(|outcome| outcome.selection == CandidateOutcomeKind::NotSupported)
            .map(|outcome| outcome.remedy)
            .chain([coverage.rejection().and_then(|rejection| rejection.remedy)])
            .flatten()
            .map(|remedy| remedy.code)
            .collect();
        (codes, coverage)
    }

    /// Each row has a query that gets the remedy, and the query and settings of
    /// an agent that followed its sentence. The corrected query runs on the
    /// GPU, so it gets no other remedy either.
    #[tokio::test]
    async fn a_query_that_follows_its_remedy_is_not_rejected_again() {
        const PAGERANK: &str = "SELECT * FROM cugraph_pagerank(edges => (SELECT {columns} FROM edges))";
        const NEEDS_A_REMOTE_STORE: [&str; 1] = ["cache_remote_footers"];
        // DataFusion pushes only filters that native lowering reads or that it
        // rejects by their expression.
        const NO_SQL_REACHES: [&str; 1] = ["disable_parquet_pushdown"];
        let pagerank = |columns: &str| PAGERANK.replace("{columns}", columns);
        let unchanged = |sql: &str| (sql.to_string(), sql.to_string());
        let edited = |rejected: &str, corrected: &str| (rejected.to_string(), corrected.to_string());
        let same = FOUR_PARTITIONS;
        let cases = [
            ("rewrite_expression", edited("SELECT v + 1, to_hex(v) FROM items", "SELECT v + 1 FROM items"), same, same),
            (
                "unsupported_operator_gap",
                edited("SELECT k, corr(d, d) FROM items GROUP BY k", "SELECT k, sum(d) FROM items GROUP BY k"),
                same,
                same,
            ),
            (
                "cast_or_exclude_type",
                edited(
                    "SELECT date_part('hour', day) FROM items",
                    "SELECT date_part('hour', CAST(day AS TIMESTAMP)) FROM items",
                ),
                same,
                same,
            ),
            ("exclude_unsupported_type", edited("SELECT k + 1, bin FROM items", "SELECT k + 1 FROM items"), same, same),
            (
                "exclude_unsupported_type",
                edited("SELECT k + 1, CAST(wide AS DOUBLE) FROM items", "SELECT k + 1 FROM items"),
                same,
                same,
            ),
            (
                "filter_out_nulls",
                edited(
                    "SELECT k, array_agg(v) IGNORE NULLS FROM items GROUP BY k",
                    "SELECT k, array_agg(v) FILTER (WHERE v IS NOT NULL) FROM items GROUP BY k",
                ),
                ONE_PARTITION,
                ONE_PARTITION,
            ),
            ("set_target_partitions_one", unchanged("SELECT k, median(d) FROM items GROUP BY k"), same, ONE_PARTITION),
            (
                "use_tolerant_statistical_mode",
                unchanged(
                    "SELECT x.k, stddev(x.d) FROM items x JOIN (SELECT DISTINCT k FROM items) y ON x.k = y.k
                     GROUP BY x.k",
                ),
                Settings { exact_statistics: true, ..same },
                same,
            ),
            ("unify_file_schemas", edited("SELECT a FROM two_schemas", "SELECT a FROM one_schema"), same, same),
            ("store_as_parquet", edited("SELECT a FROM one_csv", "SELECT a FROM one_schema"), same, same),
            (
                "engine_gap",
                edited("SELECT a FROM sorted ORDER BY a LIMIT 1", "SELECT a FROM one_schema ORDER BY a LIMIT 1"),
                same,
                same,
            ),
            ("stage_local_parquet", edited("SELECT a FROM remote", "SELECT a FROM one_schema"), same, same),
            (
                "cast_to_double",
                (pagerank("src, dst, src AS weight"), pagerank("src, dst, CAST(src AS DOUBLE) AS weight")),
                same,
                same,
            ),
            (
                "cast_parameter",
                (pagerank("src, dst, $1 AS weight"), pagerank("src, dst, CAST($1 AS DOUBLE) AS weight")),
                same,
                same,
            ),
            ("provide_relation_column", (pagerank("src"), pagerank("src, dst")), same, same),
            (
                "rename_or_remove_column",
                (pagerank("src, dst, 0.5 AS wt"), pagerank("src, dst, 0.5 AS weight")),
                same,
                same,
            ),
            ("match_vertex_types", (pagerank("src, CAST(dst AS VARCHAR) AS dst"), pagerank("src, dst")), same, same),
            (
                "alias_each_call",
                {
                    let call = pagerank("src, dst").replace("SELECT * FROM cugraph", "cugraph");
                    edited(
                        &format!("SELECT count(*) FROM {call} JOIN {call} ON true"),
                        &format!("SELECT count(*) FROM {call} AS p JOIN {call} AS q ON p.vertex = q.vertex"),
                    )
                },
                same,
                same,
            ),
        ];

        let directory = tempfile::tempdir().unwrap();
        for (code, (rejected, corrected), before, after) in &cases {
            let (codes, coverage) = remedy_codes(*before, directory.path(), rejected).await;
            assert!(codes.contains(code), "{rejected}: {codes:?}: {}", coverage.to_json());
            let (codes, coverage) = remedy_codes(*after, directory.path(), corrected).await;
            assert_eq!(codes, [""; 0], "{corrected}: {}", coverage.to_json());
            // A parameter has a value only when the statement runs.
            if !corrected.contains('$') {
                assert_eq!(coverage.gpu_path(), "native", "{corrected}: {}", coverage.to_json());
            }
        }

        let declared = rejection_remedies().into_iter().map(|remedy| remedy.code).collect::<BTreeSet<_>>();
        let followed = cases.iter().map(|(code, ..)| *code);
        // The engine rejects the values of these calls while they run, and the
        // Flight SQL tests follow the remedies.
        let followed = followed.chain(RUN_TIME_REMEDIES.map(|remedy| remedy.code));
        let known = followed.chain(NEEDS_A_REMOTE_STORE).chain(NO_SQL_REACHES).collect::<BTreeSet<_>>();
        assert_eq!(known, declared, "a new remedy needs a query here that follows it");
    }

    /// The subject is what the query has to change, by the name that the user
    /// knows, and the remedy is right for it.
    #[tokio::test]
    async fn a_rejection_names_the_part_of_the_query_that_blocks_it() {
        let directory = tempfile::tempdir().unwrap();
        let mut defects = Vec::new();
        for (sql, subject, remedy, corrected) in [
            (
                "SELECT * FROM one_csv",
                "CSV scan of 1 object in `file:///`",
                Some("store_as_parquet"),
                "SELECT * FROM one_schema",
            ),
            (
                "SELECT * FROM one_json",
                "JSON scan of 1 object in `file:///`",
                Some("store_as_parquet"),
                "SELECT * FROM one_schema",
            ),
            (
                "SELECT CAST(p AS BIGINT) FROM parts",
                "source column `p` with Arrow type `Dictionary(UInt16, Utf8)`",
                Some("exclude_unsupported_type"),
                "SELECT a FROM parts",
            ),
            (
                "SELECT 1 FROM items, edges",
                "a cross join of which the query reads no column",
                Some("unsupported_operator_gap"),
                "SELECT items.k FROM items, edges",
            ),
            (
                "SELECT count(*) FROM items CROSS JOIN edges WHERE v > 1",
                "a cross join of which the query reads no column",
                Some("unsupported_operator_gap"),
                "SELECT count(k) FROM items CROSS JOIN edges WHERE v > 1",
            ),
            (
                "SELECT avg(CAST(v AS DECIMAL(38, 10))) FROM items",
                "aggregate function avg with the result type Decimal256(42, 14)",
                Some("cast_or_exclude_type"),
                "SELECT avg(CAST(v AS DOUBLE)) FROM items",
            ),
            (
                "SELECT k, median(v) FROM items GROUP BY ROLLUP(k)",
                "aggregate function median in a grouping set aggregate",
                Some("unsupported_operator_gap"),
                "SELECT k, median(v) FROM items GROUP BY k",
            ),
            (
                "SELECT count(DISTINCT bin) FROM items",
                "source column `bin` with Arrow type `BinaryView`",
                Some("exclude_unsupported_type"),
                "SELECT count(DISTINCT v) FROM items",
            ),
            (
                "SELECT count(k) FROM items, gpu_list_functions() WHERE v > 1",
                "metadata function gpu_list_functions",
                Some("unsupported_operator_gap"),
                "SELECT count(k) FROM items WHERE v > 1",
            ),
        ] {
            let coverage = validate_query(&remedy_context(ONE_PARTITION, directory.path()).await, sql).await.unwrap();
            let blocked = coverage
                .candidate_outcomes
                .iter()
                .find(|outcome| outcome.selection == CandidateOutcomeKind::NotSupported);
            let text =
                blocked.and_then(|outcome| outcome.blocking.as_ref()).map(|blocking| blocking.text().to_string());
            let code = blocked.and_then(|outcome| outcome.remedy).map(|remedy| remedy.code);
            if (text.as_deref(), code) != (Some(subject), remedy) {
                defects.push(format!("{sql}: {text:?}, {code:?}"));
            }
            let coverage =
                validate_query(&remedy_context(ONE_PARTITION, directory.path()).await, corrected).await.unwrap();
            if coverage.gpu_path() != "native" {
                defects.push(format!("{corrected}: {}", coverage.to_json()));
            }
        }
        assert!(defects.is_empty(), "{defects:#?}");
    }

    /// An in-memory table keeps its partitions, so the setting does not remove
    /// the partial stage above it.
    #[tokio::test]
    async fn a_partitioned_memory_table_is_not_told_to_set_one_partition() {
        let directory = tempfile::tempdir().unwrap();
        let sql = "SELECT k, median(d) FROM partitioned_items GROUP BY k";
        for settings in [ONE_PARTITION, FOUR_PARTITIONS] {
            let (codes, coverage) = remedy_codes(settings, directory.path(), sql).await;
            assert_eq!(codes, ["unsupported_operator_gap"], "{settings:?}: {}", coverage.to_json());
        }
    }

    /// A `FILTER` clause does not replace `IGNORE NULLS` in a `DISTINCT` call,
    /// which has no native form with a filter.
    #[tokio::test]
    async fn a_distinct_call_is_not_told_to_use_a_filter() {
        let directory = tempfile::tempdir().unwrap();
        for settings in [ONE_PARTITION, FOUR_PARTITIONS] {
            let sql = "SELECT array_agg(DISTINCT v) IGNORE NULLS FROM items";
            let (codes, coverage) = remedy_codes(settings, directory.path(), sql).await;
            assert!(!codes.is_empty() && !codes.contains(&"filter_out_nulls"), "{codes:?}: {}", coverage.to_json());

            let sql = "SELECT array_agg(DISTINCT v) FILTER (WHERE v IS NOT NULL) FROM items";
            let (_, coverage) = remedy_codes(settings, directory.path(), sql).await;
            let blocked = coverage.candidate_outcomes.iter().filter_map(|outcome| outcome.blocking.as_ref());
            let texts = blocked.map(|blocking| blocking.text().to_string()).collect::<Vec<_>>();
            assert!(
                texts.iter().any(|text| text.contains("array_agg with DISTINCT and FILTER")),
                "{settings:?}: {texts:?}: {}",
                coverage.to_json()
            );
        }
    }

    /// Float64 keeps every `DECIMAL(10, 0)`, and Float32 rounds 16777217.
    #[tokio::test]
    async fn a_cast_that_only_one_accepted_type_rounds_can_lose_precision() {
        let sql = "SELECT * FROM cugraph_pagerank(edges => (
            SELECT buyer AS src, item AS dst, CAST(16777217 AS DECIMAL(10, 0)) AS weight FROM purchases))";
        let coverage = validate_query(&purchases_context(), sql).await.unwrap();
        let (_, rejection) = rejected_summary(&coverage);
        let blocking = &rejection["blocking"];
        assert_eq!(blocking["actual_type"], "Decimal128(10, 0)");
        assert_eq!(blocking["expected_types"], json!(["Float32", "Float64"]));
        assert_eq!(blocking["precision_loss_possible"], true, "{blocking}");
        assert_eq!(rejection["remedy_code"], "cast_to_double");
    }

    fn cugraph_spec() -> CugraphAlgorithmSpec {
        let params = CugraphAlgorithmParams::TriangleCountAll(CugraphTriangleCountAllParams);
        CugraphAlgorithmSpec {
            algorithm: CugraphAlgorithm::TriangleCountAll,
            has_weight: false,
            has_edge_id: false,
            graph_options: CugraphGraphOptions {
                directed: false,
                renumber: true,
                construction_policy: CugraphGraphConstructionPolicy::PythonCugraph,
                ..Default::default()
            },
            output_schema: result_schema_for_params(CugraphAlgorithm::TriangleCountAll, &params),
            params,
        }
    }

    fn cugraph_exec(edge_source: Arc<dyn ExecutionPlan>) -> Arc<CugraphAlgoExec> {
        Arc::new(
            CugraphAlgoExec::try_new(cugraph_spec(), edge_source, Vec::new(), None, None, test_execution_config())
                .unwrap(),
        )
    }

    fn composed_cugraph_edge_plan() -> Arc<dyn ExecutionPlan> {
        let child = cugraph_exec(memory_edge_source());
        let input_name = child.coverage_gpu_result_input_name().to_string();
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new(input_name, child.schema())));
        let projected = builder
            .add_projection(
                source,
                vec![
                    ProjectionOutput::new(Expr::column("vertex"), Field::new("src", DataType::Int64, false)),
                    ProjectionOutput::new(Expr::column("triangle_count"), Field::new("dst", DataType::Int64, false)),
                ],
            )
            .unwrap();
        Arc::new(
            AlgeonNativeExec::try_new_composed_for_test(
                builder.finish_with_host_sink(projected).unwrap(),
                vec![child],
                test_execution_config(),
            )
            .unwrap(),
        )
    }

    fn composed_cugraph_plan(edge_source: Arc<dyn ExecutionPlan>) -> Arc<dyn ExecutionPlan> {
        let cugraph = cugraph_exec(edge_source);
        let input_name = cugraph.coverage_gpu_result_input_name().to_string();
        composed_exec_with_child(cugraph, input_name)
    }

    fn assert_reject_cpu_policy_rejects_mixed_plan(plan: Arc<dyn ExecutionPlan>) {
        assert_eq!(classify_final_plan(plan.as_ref()), FinalPlanDisposition::Mixed);
        let rule = AlgeonNativePhysicalOptimizerRule::new(
            NativeOptimizerConfig::default().with_execution_mode(GpuExecutionMode::NativeRequired),
        );

        let error = rule
            .optimize(plan, &ConfigOptions::default())
            .expect_err("the reject policy must reject a mixed final plan");
        let error = error.find_algeon_error().expect("typed adapter error");

        assert_eq!(error.code(), ErrorCode::FinalPlanRequirementUnsatisfied);
        assert_eq!(error.fact_value("observed_final_plan_disposition"), Some("mixed"));
    }

    #[test]
    fn final_observation_recursively_unwraps_cooperative_native_inputs() {
        let single_wrapped: Arc<dyn ExecutionPlan> = Arc::new(CooperativeExec::new(native_edge_producer()));
        assert_eq!(classify_final_plan(cugraph_exec(single_wrapped).as_ref()), FinalPlanDisposition::Native);

        let inner_wrapped: Arc<dyn ExecutionPlan> = Arc::new(CooperativeExec::new(native_edge_producer()));
        let nested_wrapped: Arc<dyn ExecutionPlan> = Arc::new(CooperativeExec::new(inner_wrapped));
        assert_eq!(classify_final_plan(cugraph_exec(nested_wrapped).as_ref()), FinalPlanDisposition::Native);
    }

    #[test]
    fn reject_cpu_policy_rejects_composed_cugraph_cpu_edge_path() {
        assert_reject_cpu_policy_rejects_mixed_plan(composed_cugraph_plan(memory_edge_source()));
    }

    #[test]
    fn reject_cpu_policy_accepts_nested_cooperative_cugraph_input() {
        let inner: Arc<dyn ExecutionPlan> = Arc::new(CooperativeExec::new(native_edge_producer()));
        let nested: Arc<dyn ExecutionPlan> = Arc::new(CooperativeExec::new(inner));
        let plan = composed_cugraph_plan(nested);
        assert_eq!(classify_final_plan(plan.as_ref()), FinalPlanDisposition::Native);
        let rule = AlgeonNativePhysicalOptimizerRule::new(
            NativeOptimizerConfig::default().with_execution_mode(GpuExecutionMode::NativeRequired),
        );
        rule.optimize(plan, &ConfigOptions::default())
            .expect("the reject policy must accept a recursively native graph input");
    }

    #[test]
    fn reject_cpu_policy_rejects_cugraph_composed_child_with_cpu_producer() {
        assert_reject_cpu_policy_rejects_mixed_plan(cugraph_exec(composed_cugraph_edge_plan()));
    }

    #[test]
    fn bare_cugraph_with_native_child_is_native() {
        let plan: Arc<dyn ExecutionPlan> = cugraph_exec(native_edge_producer());
        let observation = observe_final_plan(plan.as_ref());
        let coverage = QueryGpuCoverage::planned(
            validated_under_for_tests(),
            plan.as_ref(),
            observation,
            Vec::new(),
            super::physical::cugraph_calls(plan.as_ref()),
            None,
        );

        assert_eq!(coverage.gpu_path(), "native");
        let plan_cov = coverage.final_plan_coverage().unwrap();
        assert_eq!(plan_cov.disposition(), FinalPlanDisposition::Native);
        assert_eq!(plan_cov.native_fragment_count(), 1);
        assert_eq!(plan_cov.explicit_gpu_island_count(), 1);
        assert_eq!(plan_cov.datafusion_boundary_count(), 0);
        assert!(coverage.cugraph_calls[0].inputs_native);
    }

    #[test]
    fn wrapped_cugraph_with_cpu_collected_child_is_partial_not_false_native() {
        let cugraph = cugraph_exec(memory_edge_source());
        let input_name = cugraph.coverage_gpu_result_input_name().to_string();
        let plan = composed_exec_with_child(cugraph, input_name);
        let observation = observe_final_plan(plan.as_ref());
        let coverage = QueryGpuCoverage::planned(
            validated_under_for_tests(),
            plan.as_ref(),
            observation,
            Vec::new(),
            super::physical::cugraph_calls(plan.as_ref()),
            None,
        );

        assert_eq!(coverage.gpu_path(), "partial_native");
        let plan_cov = coverage.final_plan_coverage().unwrap();
        assert_eq!(plan_cov.disposition(), FinalPlanDisposition::Mixed);
        assert_eq!(plan_cov.native_fragment_count(), 1);
        assert_eq!(plan_cov.explicit_gpu_island_count(), 1);
        assert!(plan_cov.datafusion_boundary_count() > 0);
        let call = &coverage.cugraph_calls[0];
        assert!(!call.inputs_native, "{call:?}");
        assert!(call.notes.iter().any(|note| note.contains("host Arrow")), "{call:?}");
    }

    #[test]
    fn wrapped_cugraph_with_native_child_stays_full() {
        let cugraph = cugraph_exec(native_edge_producer());
        let input_name = cugraph.coverage_gpu_result_input_name().to_string();
        let plan = composed_exec_with_child(cugraph, input_name);
        let observation = observe_final_plan(plan.as_ref());
        let coverage = QueryGpuCoverage::planned(
            validated_under_for_tests(),
            plan.as_ref(),
            observation,
            Vec::new(),
            super::physical::cugraph_calls(plan.as_ref()),
            None,
        );

        assert_eq!(coverage.gpu_path(), "native");
        let plan_cov = coverage.final_plan_coverage().unwrap();
        assert_eq!(plan_cov.disposition(), FinalPlanDisposition::Native);
        assert_eq!(plan_cov.datafusion_boundary_count(), 0);
        assert!(!coverage.runtime_caveats.is_empty());
    }
}

fn validated_under_for_tests() -> QueryGpuValidatedUnder {
    QueryGpuValidatedUnder {
        native_optimizer_rule_installed: true,
        optimizer_config_source: "test".to_string(),
        execution_mode: Some("bounded".to_string()),
        final_plan_requirements: Vec::new(),
        session_config_fingerprint: "test".to_string(),
        optimizer_fingerprint: "test".to_string(),
        catalog_snapshot: "test".to_string(),
    }
}
