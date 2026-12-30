//! Planning of a SQL statement, with a typed rejection for a relation that
//! calls one GPU function more than once without an alias.

use datafusion::{
    common::Result as DataFusionResult, execution::SessionState, logical_expr::LogicalPlan, sql::parser::Statement,
};

use super::{native::Invocation, query_order::statement_can_sort};
use crate::{error::client::repeated_call_failure, gpu_functions::repeated_gpu_function};

/// Plans `statement` as [`SessionState::statement_to_plan`] does.
///
/// DataFusion reports two relations with the same qualifier as a duplicate
/// column. When the qualifier is a GPU function that the statement calls twice
/// without an alias, the error names the function and has a remedy.
///
/// The invocation of `state` learns whether the statement can sort rows.
pub(crate) async fn plan_statement(state: &SessionState, statement: Statement) -> DataFusionResult<LogicalPlan> {
    let parsed = statement.clone();
    let plan = state.statement_to_plan(statement).await.map_err(|error| {
        match repeated_gpu_function(&error, &parsed, state) {
            Some(function) => repeated_call_failure(error, &function).into(),
            None => error,
        }
    })?;
    if let Some(invocation) = Invocation::of_options(state.config_options()) {
        invocation.record_query_can_sort(statement_can_sort(state, &parsed, &plan)?);
    }
    Ok(plan)
}

/// Parses and plans `sql` as [`SessionState::create_logical_plan`] does, with
/// the errors of [`plan_statement`].
pub(crate) async fn plan_sql(state: &SessionState, sql: &str) -> DataFusionResult<LogicalPlan> {
    let dialect = state.config_options().sql_parser.dialect;
    let statement = state.sql_to_statement(sql, &dialect)?;
    plan_statement(state, statement).await
}
