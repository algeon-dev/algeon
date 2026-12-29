//! Planning of a parsed statement, with a typed rejection for a relation that
//! calls one GPU function more than once without an alias.

use std::ops::ControlFlow;

use datafusion::{
    common::{DataFusionError, Result as DataFusionResult, TableReference},
    execution::SessionState,
    logical_expr::LogicalPlan,
    sql::{
        parser::{CopyToSource, Statement},
        planner::IdentNormalizer,
        sqlparser::ast::{Ident, ObjectName, ObjectNamePart, TableFactor, Visit, Visitor},
    },
};

use super::{GpuFunctionCatalog, unknown_function::is_installed_gpu_function};
use crate::{
    error::client::{repeated_call_failure, repeated_qualifier},
    planner::native::Invocation,
    query_order::statement_can_sort,
};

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

/// The installed GPU function whose repeated calls made `error`.
///
/// A CTE, a table or an alias can have the name of a function, so `None` is
/// the answer unless every relation of `statement` with the shared qualifier
/// is a call without an alias.
fn repeated_gpu_function(error: &DataFusionError, statement: &Statement, state: &SessionState) -> Option<String> {
    let TableReference::Bare { table } = repeated_qualifier(error)? else {
        return None;
    };
    let catalog = state.config().get_extension::<GpuFunctionCatalog>()?;
    if !is_installed_gpu_function(&catalog, table) {
        return None;
    }
    let mut relations = RelationsNamed {
        name: table,
        normalizer: IdentNormalizer::new(state.config_options().sql_parser.enable_ident_normalization),
        calls_without_alias: 0,
        has_other: false,
    };
    relations.visit_statement(statement);
    (relations.calls_without_alias > 1 && !relations.has_other).then(|| table.to_string())
}

/// Counts the relations of a statement whose columns have the qualifier `name`.
struct RelationsNamed<'a> {
    name: &'a str,
    normalizer: IdentNormalizer,
    calls_without_alias: usize,
    /// Whether a relation that is not such a call has the name, or can have it.
    has_other: bool,
}

impl RelationsNamed<'_> {
    fn visit_statement(&mut self, statement: &Statement) {
        // The visitor never breaks.
        let _ = match statement {
            Statement::Statement(statement) => statement.visit(self),
            Statement::Explain(explain) => {
                self.visit_statement(&explain.statement);
                ControlFlow::Continue(())
            },
            Statement::CopyTo(copy) => match &copy.source {
                CopyToSource::Query(query) => query.visit(self),
                CopyToSource::Relation(_) => ControlFlow::Continue(()),
            },
            _ => ControlFlow::Continue(()),
        };
    }

    fn is_name(&self, ident: &Ident) -> bool {
        self.normalizer.normalize(ident.clone()) == self.name
    }

    fn ends_in_name(&self, object: &ObjectName) -> bool {
        object.0.last().and_then(ObjectNamePart::as_ident).is_some_and(|ident| self.is_name(ident))
    }
}

impl Visitor for RelationsNamed<'_> {
    type Break = ();

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<Self::Break> {
        let (alias, call) = match factor {
            TableFactor::Table { name, alias, args, .. } => {
                (alias, self.ends_in_name(name).then_some(args.is_some() && name.0.len() == 1))
            },
            TableFactor::Function { name, alias, .. } => (alias, self.ends_in_name(name).then_some(name.0.len() == 1)),
            TableFactor::Derived { alias, .. }
            | TableFactor::NestedJoin { alias, .. }
            | TableFactor::UNNEST { alias, .. } => (alias, None),
            _ => {
                self.has_other = true;
                return ControlFlow::Continue(());
            },
        };
        match (alias, call) {
            (Some(alias), _) => self.has_other |= self.is_name(&alias.name),
            (None, Some(true)) => self.calls_without_alias += 1,
            (None, Some(false)) => self.has_other = true,
            (None, None) => {},
        }
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};
    use datafusion::{datasource::empty::EmptyTable, execution::SessionStateBuilder, prelude::SessionContext};

    use super::*;
    use crate::{
        cugraph_sql::CugraphSqlConfig,
        error::{ClientDetail, DataFusionErrorExt, QueryFailure},
        session::AlgeonSessionStateBuilderExt,
    };

    /// The advice needs two calls without an alias. The name of a relation is
    /// no evidence of a call.
    #[tokio::test]
    async fn only_repeated_calls_without_an_alias_ask_for_one() {
        let state = SessionStateBuilder::new_with_default_features()
            .try_with_cugraph_sql(CugraphSqlConfig::default())
            .unwrap()
            .build();
        let ctx = SessionContext::new_with_state(state);
        let columns = ["src", "dst"].map(|name| Field::new(name, DataType::Int64, false));
        let edges = Arc::new(EmptyTable::new(Arc::new(Schema::new(columns.to_vec()))));
        ctx.register_table("edges", Arc::clone(&edges) as _).unwrap();
        ctx.register_table("cugraph_edges", edges).unwrap();
        let state = ctx.state();
        let call = "cugraph_pagerank(edges => (SELECT src, dst FROM edges))";

        for sql in [
            format!("SELECT * FROM {call} CROSS JOIN {call}"),
            format!("SELECT * FROM {call} CROSS JOIN {}", call.replace("cugraph_pagerank", "CUGRAPH_PageRank")),
            format!("SELECT * FROM (SELECT * FROM {call} CROSS JOIN {call}) AS p"),
            format!("EXPLAIN SELECT * FROM {call} CROSS JOIN {call}"),
        ] {
            let error = plan_sql(&state, &sql).await.expect_err(&sql);
            let detail = error.find_algeon_error().expect(&sql).client_detail();
            assert!(
                matches!(detail, Some(ClientDetail::RepeatedFunctionCall { function_name, .. })
                    if function_name == "cugraph_pagerank"),
                "{sql}: {detail:?}"
            );
            let message = QueryFailure::from(error).client_message();
            assert!(message.contains("give each call its own alias, such as cugraph_pagerank(...) AS a"), "{message}");
        }

        for sql in [
            format!("SELECT * FROM {call} AS p CROSS JOIN {call} AS p"),
            format!("SELECT * FROM {call} AS cugraph_pagerank CROSS JOIN {call}"),
            format!("SELECT * FROM (SELECT * FROM {call}) AS cugraph_pagerank CROSS JOIN {call}"),
            "SELECT * FROM cugraph_edges CROSS JOIN cugraph_edges".to_string(),
            "WITH cugraph_scores AS (SELECT src FROM edges) SELECT * FROM cugraph_scores CROSS JOIN cugraph_scores"
                .to_string(),
            "WITH cugraph_pagerank AS (SELECT src FROM edges)
             SELECT * FROM cugraph_pagerank CROSS JOIN cugraph_pagerank"
                .to_string(),
        ] {
            let error = plan_sql(&state, &sql).await.expect_err(&sql);
            assert!(error.find_algeon_error().is_none(), "{sql}: {error:?}");
            assert!(repeated_qualifier(&error).is_some(), "{sql}: {error:?}");
            let message = QueryFailure::from(error).client_message();
            assert!(!message.contains("alias"), "{sql}: {message}");
        }

        let aliased = format!("SELECT a.vertex, b.vertex FROM {call} AS a CROSS JOIN {call} AS b");
        plan_sql(&state, &aliased).await.unwrap();
    }
}
