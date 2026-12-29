//! SQL surface for query-level GPU coverage validation.

use std::sync::Arc;

use arrow::{
    array::{ArrayRef, Int64Array, StringArray},
    datatypes::{DataType, Field, Schema, SchemaRef},
    record_batch::RecordBatch,
};
use datafusion::{
    catalog::{Session, TableFunction, TableFunctionImpl, TableProvider},
    common::{DataFusionError, Result, ScalarValue},
    datasource::{MemTable, TableType},
    execution::{SessionState, context::SessionContext},
    logical_expr::Expr,
    physical_plan::ExecutionPlan,
};

use crate::{
    error::{Error, ErrorCode},
    gpu_coverage::{
        ALGEON_EXPLAIN_COVERAGE_FUNCTION, ExplainGpuOutputMode, QueryGpuCoverage, QueryGpuPlanningOutcome,
        coverage_validator_recursion_error, gpu_coverage_validation_in_progress, validate_query,
    },
    physical_plan::cpu_physical_boundary,
    planner::FinalPlanDisposition,
    report::Blocking,
};

/// Return the metadata UDTF that exposes [`validate_query`].
pub(crate) fn gpu_coverage_table_function() -> Arc<TableFunction> {
    Arc::new(TableFunction::new(ALGEON_EXPLAIN_COVERAGE_FUNCTION.to_string(), Arc::new(GpuCoverageTableFunction)))
}

#[derive(Debug)]
struct GpuCoverageTableFunction;

impl TableFunctionImpl for GpuCoverageTableFunction {
    fn call(&self, args: &[Expr]) -> Result<Arc<dyn TableProvider>> {
        if args.len() != 1 {
            return Err(plan_error(format!("{ALGEON_EXPLAIN_COVERAGE_FUNCTION} expects one SQL string argument")));
        }
        Ok(Arc::new(GpuCoverageProvider { sql: literal_string_arg(args, 0, "sql")? }))
    }
}

#[derive(Debug, Clone)]
struct GpuCoverageProvider {
    sql: String,
}

#[async_trait::async_trait]
impl TableProvider for GpuCoverageProvider {
    fn schema(&self) -> SchemaRef {
        coverage_schema()
    }

    fn table_type(&self) -> TableType {
        TableType::Temporary
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let session_state = state.as_any().downcast_ref::<SessionState>().ok_or_else(|| {
            plan_error(format!("{ALGEON_EXPLAIN_COVERAGE_FUNCTION} requires a DataFusion SessionState for validation"))
        })?;
        if gpu_coverage_validation_in_progress(session_state) {
            return Err(DataFusionError::from(coverage_validator_recursion_error()));
        }
        let ctx = SessionContext::new_with_state(session_state.clone());
        let coverage = validate_query(&ctx, &self.sql).await.map_err(DataFusionError::from)?;
        let table = MemTable::try_new(
            coverage_schema(),
            vec![vec![coverage_batch(&coverage, ExplainGpuOutputMode::Rows, None)?]],
        )?;
        let input = table.scan(state, projection, filters, limit).await?;
        Ok(cpu_physical_boundary(input, ALGEON_EXPLAIN_COVERAGE_FUNCTION))
    }
}

/// Shared Arrow schema for `algeon_explain_coverage` and Flight SQL `EXPLAIN GPU`.
///
/// The summary row carries complete machine-readable evidence in
/// `coverage_json`. A candidate row and the summary row of a rejected query
/// have their reason, remedy and blocking subject in columns of their own.
pub fn coverage_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("query_id", DataType::Utf8, true),
        Field::new("row_kind", DataType::Utf8, false),
        Field::new("gpu_path", DataType::Utf8, false),
        Field::new("gpu_fragments", DataType::Int64, true),
        Field::new("cpu_boundaries", DataType::Int64, true),
        Field::new("physical_root", DataType::Utf8, true),
        Field::new("post_native_plan_root", DataType::Utf8, true),
        Field::new("candidate_shape", DataType::Utf8, true),
        Field::new("candidate_family", DataType::Utf8, true),
        Field::new("outcome", DataType::Utf8, false),
        Field::new("reason_code", DataType::Utf8, true),
        Field::new("unsupported_category", DataType::Utf8, true),
        Field::new("remedy_code", DataType::Utf8, true),
        Field::new("remedy_kind", DataType::Utf8, true),
        Field::new("remedy", DataType::Utf8, true),
        Field::new("blocking", DataType::Utf8, true),
        Field::new("detail_json", DataType::Utf8, true),
        Field::new("coverage_json", DataType::Utf8, true),
    ]))
}

/// Project shared coverage evidence into the public multi-row Arrow shape.
pub fn coverage_batch(
    coverage: &QueryGpuCoverage,
    output_mode: ExplainGpuOutputMode,
    query_id: Option<&str>,
) -> Result<RecordBatch> {
    let (gpu_path_str, gpu_fragments_val, cpu_boundaries_val, outcome_str, reason_code_val, summary_detail) =
        match &coverage.planning_outcome {
            QueryGpuPlanningOutcome::Planned(plan_cov) => {
                let path = match plan_cov.disposition() {
                    FinalPlanDisposition::Native => "native",
                    FinalPlanDisposition::Mixed => "partial_native",
                    FinalPlanDisposition::DataFusion => "cpu",
                };
                let frags = plan_cov.native_fragment_count() + plan_cov.explicit_gpu_island_count();
                let boundaries = plan_cov.datafusion_boundary_count();
                let outcome = match plan_cov.disposition() {
                    FinalPlanDisposition::Native | FinalPlanDisposition::Mixed => "accepted_replaced",
                    FinalPlanDisposition::DataFusion => "retained_datafusion",
                };
                let detail = serde_json::json!({
                    "planning_outcome": "planned",
                    "final_disposition": plan_cov.disposition().as_str(),
                    "confidence": "plan_time_only",
                    "planning_did_io": coverage.planning_did_io,
                    "runtime_caveat_count": coverage.runtime_caveats.len(),
                })
                .to_string();
                (
                    path,
                    Some(usize_to_i64(frags, "gpu_fragments")?),
                    Some(usize_to_i64(boundaries, "cpu_boundaries")?),
                    outcome,
                    None,
                    detail,
                )
            },
            QueryGpuPlanningOutcome::Rejected(rejection) => {
                let mut detail = serde_json::json!({
                    "planning_outcome": "rejected",
                    "reason_code": rejection.reason_code,
                    "detail": rejection.detail,
                    "blocking": rejection.blocking.as_ref().map(Blocking::to_json),
                    "confidence": "plan_time_only",
                    "planning_did_io": coverage.planning_did_io,
                    "runtime_caveat_count": coverage.runtime_caveats.len(),
                });
                rejection.insert_facts(&mut detail);
                let reason_code = Some(rejection.reason_code.clone());
                ("rejected", None, None, "rejected_before_execution", reason_code, detail.to_string())
            },
        };

    let mut query_ids = vec![query_id.map(str::to_string)];
    let mut row_kind = vec!["summary".to_string()];
    let mut gpu_path = vec![gpu_path_str.to_string()];
    let mut gpu_fragments_column = vec![gpu_fragments_val];
    let mut cpu_boundaries = vec![cpu_boundaries_val];
    let mut physical_root = vec![coverage.input_physical_plan_root.clone()];
    let mut post_native_plan_root = vec![coverage.physical_plan_root.clone()];
    let mut candidate_shape = vec![None];
    let mut candidate_family = vec![None];
    let mut outcome = vec![outcome_str.to_string()];
    let mut reason_code = vec![reason_code_val];
    let mut unsupported_category = vec![None];
    // A planned query runs, whatever its candidates report, so only a rejected
    // summary names a subject and a remedy.
    let summary_remedy = coverage.rejection().and_then(|rejection| rejection.remedy);
    let summary_blocking = coverage.rejection().and_then(|rejection| rejection.blocking.as_ref());
    let mut remedy_code = vec![summary_remedy.map(|remedy| remedy.code.to_string())];
    let mut remedy_kind = vec![summary_remedy.map(|remedy| remedy.kind.as_str().to_string())];
    let mut remedy = vec![summary_remedy.map(|remedy| remedy.guidance.to_string())];
    let mut blocking = vec![summary_blocking.map(|blocking| blocking.text().to_string())];
    let mut detail_json = vec![Some(summary_detail)];
    let mut coverage_json = vec![Some(coverage.to_json().to_string())];

    if output_mode == ExplainGpuOutputMode::Rows {
        for candidate in &coverage.candidate_outcomes {
            query_ids.push(query_id.map(str::to_string));
            row_kind.push("candidate".to_string());
            gpu_path.push(gpu_path_str.to_string());
            gpu_fragments_column.push(None);
            cpu_boundaries.push(None);
            physical_root.push(None);
            post_native_plan_root.push(None);
            candidate_shape.push(Some(candidate.detail.clone()));
            candidate_family.push(Some(candidate.candidate_family.clone()));
            outcome.push(candidate.selection.as_str().to_string());
            reason_code.push(candidate.reason_code.clone());
            unsupported_category.push(candidate.category.clone());
            remedy_code.push(candidate.remedy.map(|remedy| remedy.code.to_string()));
            remedy_kind.push(candidate.remedy.map(|remedy| remedy.kind.as_str().to_string()));
            remedy.push(candidate.remedy.map(|remedy| remedy.guidance.to_string()));
            blocking.push(candidate.blocking.as_ref().map(|blocking| blocking.text().to_string()));
            detail_json.push(Some(
                serde_json::json!({
                    "detail": candidate.detail,
                    "blocking": candidate.blocking.as_ref().map(Blocking::to_json),
                })
                .to_string(),
            ));
            coverage_json.push(None);
        }
    }

    RecordBatch::try_new(
        coverage_schema(),
        vec![
            optional_strings(query_ids),
            strings(row_kind),
            strings(gpu_path),
            optional_int64s(gpu_fragments_column),
            optional_int64s(cpu_boundaries),
            optional_strings(physical_root),
            optional_strings(post_native_plan_root),
            optional_strings(candidate_shape),
            optional_strings(candidate_family),
            strings(outcome),
            optional_strings(reason_code),
            optional_strings(unsupported_category),
            optional_strings(remedy_code),
            optional_strings(remedy_kind),
            optional_strings(remedy),
            optional_strings(blocking),
            optional_strings(detail_json),
            optional_strings(coverage_json),
        ],
    )
    .map_err(Into::into)
}

fn literal_string_arg(args: &[Expr], index: usize, name: &str) -> Result<String> {
    match args.get(index) {
        Some(Expr::Literal(value, _)) => match value {
            ScalarValue::Utf8(Some(value))
            | ScalarValue::LargeUtf8(Some(value))
            | ScalarValue::Utf8View(Some(value)) => Ok(value.clone()),
            _ => Err(plan_error(format!("{name} must be a non-null string literal"))),
        },
        Some(_) => Err(plan_error(format!("{name} must be a literal"))),
        None => Err(plan_error(format!("missing {name} argument"))),
    }
}

fn usize_to_i64(value: usize, field: &'static str) -> Result<i64> {
    i64::try_from(value).map_err(|_| {
        Error::new(
            ErrorCode::Internal,
            "algeon_datafusion.gpu_coverage.sql.row",
            "coverage row count exceeded Int64 range",
        )
        .with_fact("field", field)
        .into()
    })
}

fn plan_error(message: impl Into<String>) -> DataFusionError {
    Error::new(ErrorCode::InvalidRequest, "algeon_datafusion.gpu_coverage.sql.plan", message).into()
}

fn strings(values: Vec<String>) -> ArrayRef {
    Arc::new(StringArray::from(values))
}

fn optional_strings(values: Vec<Option<String>>) -> ArrayRef {
    Arc::new(StringArray::from(values))
}

fn optional_int64s(values: Vec<Option<i64>>) -> ArrayRef {
    Arc::new(Int64Array::from(values))
}

#[cfg(test)]
mod tests {
    use arrow::array::Array;
    use cudf::testing;
    use datafusion::execution::SessionStateBuilder;
    use tokio::runtime::Builder as TestRuntimeBuilder;

    use super::*;
    use crate::{
        backend::InstalledTestGpuBackend, native_exec::NativeExecutionConfig, physical_plan::DataFusionCpuBoundaryExec,
        planner::NativeOptimizerConfig, session::AlgeonSessionStateBuilderExt,
    };

    fn test_optimizer_config() -> NativeOptimizerConfig {
        NativeOptimizerConfig::default().with_native_execution_config(NativeExecutionConfig::default())
    }

    fn string_value(batch: &RecordBatch, column: usize, row: usize) -> &str {
        batch.column(column).as_any().downcast_ref::<StringArray>().expect("expected StringArray").value(row)
    }

    #[tokio::test]
    async fn native_session_builder_registers_coverage_table_function() {
        let state =
            SessionStateBuilder::new_with_default_features().with_algeon_native(test_optimizer_config()).build();
        assert!(state.table_functions().contains_key(ALGEON_EXPLAIN_COVERAGE_FUNCTION));
    }

    #[test]
    fn sql_cases_1() {
        testing::run_named_cases(&[
            ("coverage_table_function_returns_summary_candidate_rows_and_json", || {
                TestRuntimeBuilder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("case runtime")
                    .block_on(coverage_table_function_returns_summary_candidate_rows_and_json())
            }),
            ("coverage_table_function_promotes_candidate_remedies_to_columns", || {
                TestRuntimeBuilder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("case runtime")
                    .block_on(coverage_table_function_promotes_candidate_remedies_to_columns())
            }),
            ("coverage_table_function_rejects_recursive_validation", || {
                TestRuntimeBuilder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("case runtime")
                    .block_on(coverage_table_function_rejects_recursive_validation())
            }),
            ("coverage_table_function_rejects_view_indirect_recursive_validation", || {
                TestRuntimeBuilder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("case runtime")
                    .block_on(coverage_table_function_rejects_view_indirect_recursive_validation())
            }),
            ("coverage_table_function_physical_plan_applies_cpu_boundary", || {
                TestRuntimeBuilder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("case runtime")
                    .block_on(coverage_table_function_physical_plan_applies_cpu_boundary())
            }),
        ]);
    }

    async fn coverage_table_function_returns_summary_candidate_rows_and_json() {
        let backend = InstalledTestGpuBackend::new();
        let state = backend.install_on(SessionStateBuilder::new_with_default_features()).unwrap().build();
        let ctx = SessionContext::new_with_state(state);

        let batches = ctx
            .sql(
                "SELECT query_id, row_kind, gpu_path, coverage_json \
                 FROM algeon_explain_coverage('SELECT x FROM (VALUES (1)) AS t(x)') \
                 WHERE row_kind = 'summary'",
            )
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(batches.len(), 1);
        let batch = &batches[0];
        assert_eq!(batch.num_rows(), 1);
        let query_id = batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
        assert!(query_id.is_null(0), "embedded UDTF has no server query id");
        assert_eq!(string_value(batch, 1, 0), "summary");
        assert_eq!(string_value(batch, 2, 0), "native");
        let json: serde_json::Value = serde_json::from_str(string_value(batch, 3, 0)).unwrap();
        assert_eq!(json["planning_outcome"]["status"], "planned");
        assert_eq!(json["planning_outcome"]["final_plan"]["disposition"], "native");
        assert!(json["planning_outcome"]["rejection"].is_null());
        assert_eq!(json["validated_under"]["native_optimizer_rule_installed"], true);
        assert_eq!(json["validated_under"]["final_plan_requirements"], serde_json::json!([]));
    }

    async fn coverage_table_function_promotes_candidate_remedies_to_columns() {
        let backend = InstalledTestGpuBackend::new();
        let state = backend.install_on(SessionStateBuilder::new_with_default_features()).unwrap().build();
        let ctx = SessionContext::new_with_state(state);

        let batches = ctx
            .sql(
                "SELECT row_kind, reason_code, remedy_code, remedy_kind, remedy, blocking, detail_json \
                 FROM algeon_explain_coverage('SELECT random() AS r') \
                 WHERE row_kind = 'candidate' AND reason_code = 'unsupported_expression'",
            )
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let batch = &batches[0];
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(string_value(batch, 0, 0), "candidate");
        assert_eq!(string_value(batch, 1, 0), "unsupported_expression");
        assert_eq!(string_value(batch, 2, 0), "rewrite_expression");
        assert_eq!(string_value(batch, 3, 0), "user_action");
        assert!(!string_value(batch, 4, 0).is_empty());
        assert_eq!(string_value(batch, 5, 0), "scalar function random in `random()`");
        let detail: serde_json::Value = serde_json::from_str(string_value(batch, 6, 0)).unwrap();
        assert_eq!(detail["blocking"]["kind"], "scalar_function");
        assert_eq!(detail["blocking"]["function"], "random");
        assert_eq!(detail["blocking"]["expression"], "random()");
    }

    async fn coverage_table_function_rejects_recursive_validation() {
        let backend = InstalledTestGpuBackend::new();
        let state = backend.install_on(SessionStateBuilder::new_with_default_features()).unwrap().build();
        let ctx = SessionContext::new_with_state(state);

        let batches = ctx
            .sql(
                "SELECT row_kind, reason_code, gpu_fragments, cpu_boundaries, coverage_json \
                 FROM algeon_explain_coverage('SELECT * FROM algeon_explain_coverage(''SELECT 1'')') \
                 WHERE row_kind = 'summary'",
            )
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let batch = &batches[0];
        assert_eq!(string_value(batch, 0, 0), "summary");
        assert_eq!(string_value(batch, 1, 0), "coverage_validator_recursion_unsupported");
        let gpu_fragments = batch.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
        let cpu_boundaries = batch.column(3).as_any().downcast_ref::<Int64Array>().unwrap();
        assert!(gpu_fragments.is_null(0), "rejected plans report null fragments, not zero");
        assert!(cpu_boundaries.is_null(0), "rejected plans report null boundaries, not zero");
        let json: serde_json::Value = serde_json::from_str(string_value(batch, 4, 0)).unwrap();
        assert_eq!(json["planning_outcome"]["status"], "rejected");
        assert!(json["planning_outcome"]["final_plan"].is_null());
        assert_eq!(json["planning_outcome"]["rejection"]["reason_code"], "coverage_validator_recursion_unsupported");
    }

    async fn coverage_table_function_rejects_view_indirect_recursive_validation() {
        let backend = InstalledTestGpuBackend::new();
        let state = backend.install_on(SessionStateBuilder::new_with_default_features()).unwrap().build();
        let ctx = SessionContext::new_with_state(state);

        ctx.sql(
            "CREATE VIEW coverage_recursive_view AS \
             SELECT * FROM algeon_explain_coverage('SELECT * FROM coverage_recursive_view')",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

        let batches = ctx
            .sql(
                "SELECT row_kind, reason_code, coverage_json \
                 FROM algeon_explain_coverage('SELECT * FROM coverage_recursive_view') \
                 WHERE row_kind = 'summary'",
            )
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let batch = &batches[0];
        assert_eq!(string_value(batch, 0, 0), "summary");
        assert_eq!(string_value(batch, 1, 0), "coverage_validator_recursion_unsupported");
        let json: serde_json::Value = serde_json::from_str(string_value(batch, 2, 0)).unwrap();
        assert_eq!(json["planning_outcome"]["status"], "rejected");
        assert!(json["planning_outcome"]["final_plan"].is_null());
        assert_eq!(json["planning_outcome"]["rejection"]["reason_code"], "coverage_validator_recursion_unsupported");
    }

    async fn coverage_table_function_physical_plan_applies_cpu_boundary() {
        let backend = InstalledTestGpuBackend::new();
        let state = backend.install_on(SessionStateBuilder::new_with_default_features()).unwrap().build();
        let ctx = SessionContext::new_with_state(state);
        let df = ctx.sql("SELECT * FROM algeon_explain_coverage('SELECT 1')").await.unwrap();
        let plan = df.create_physical_plan().await.unwrap();
        assert!(
            plan.downcast_ref::<DataFusionCpuBoundaryExec>().is_some(),
            "expected DataFusionCpuBoundaryExec at physical root, got {}",
            plan.name()
        );
    }
}
