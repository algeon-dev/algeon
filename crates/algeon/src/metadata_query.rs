//! Queries over metadata that the Flight SQL server runs on DataFusion in every
//! execution mode.
//!
//! The execution path and coverage validation decide with these functions, so
//! `EXPLAIN GPU` reports what running the statement does.

use std::{ops::ControlFlow, sync::Arc};

use datafusion::{
    common::{TableReference, tree_node::TreeNodeRecursion},
    execution::{SessionState, SessionStateBuilder},
    logical_expr::LogicalPlan,
    prelude::SessionContext,
    sql::{
        parser::Statement,
        sqlparser::ast::{
            Ident, ObjectName, ObjectNamePart, Query as SqlQuery, Select, Statement as SqlStatement, TableFactor,
            Visit, Visitor,
        },
    },
};

use crate::{
    build_info::{ALGEON_VERSION_FUNCTION, is_algeon_version_table_source},
    error::{Error, ErrorCode, Result},
    gpu_functions::{
        GPU_DESCRIBE_FUNCTION_FUNCTION, GPU_LIST_FUNCTIONS_FUNCTION, GPU_VALIDATE_CALL_FUNCTION,
        is_builtin_gpu_metadata_table_source,
    },
    session::{ALGEON_NATIVE_COUNT_ONLY_PHYSICAL_OPTIMIZER_RULE_NAME, ALGEON_NATIVE_PHYSICAL_OPTIMIZER_RULE_NAME},
};

/// Marks the planning context of a Flight SQL query. An embedded session plans
/// metadata queries with the Algeon rules, which reject them under
/// `native_required`.
struct RunsMetadataOnDataFusion;

/// Marks `context`, which belongs to one Flight SQL query.
pub(crate) fn run_metadata_on_datafusion(context: &SessionContext) {
    context.state_ref().write().config_mut().set_extension(Arc::new(RunsMetadataOnDataFusion));
}

/// Whether running `statement` in the session of `state` plans it on DataFusion
/// because it reads metadata alone.
pub(crate) fn runs_on_datafusion(state: &SessionState, statement: &Statement) -> bool {
    let Statement::Statement(statement) = statement else {
        return false;
    };
    matches!(statement.as_ref(), SqlStatement::Query(query) if query_sources_are_metadata(query))
        && state.config().get_extension::<RunsMetadataOnDataFusion>().is_some()
}

/// `state` without the Algeon rules, which plans a metadata statement.
pub(crate) fn metadata_session_state(state: SessionState) -> SessionState {
    let rules = state
        .physical_optimizers()
        .iter()
        .filter(|rule| {
            !matches!(
                rule.name(),
                ALGEON_NATIVE_COUNT_ONLY_PHYSICAL_OPTIMIZER_RULE_NAME | ALGEON_NATIVE_PHYSICAL_OPTIMIZER_RULE_NAME
            )
        })
        .cloned()
        .collect();
    SessionStateBuilder::new_from_existing(state).with_physical_optimizer_rules(rules).build()
}

/// Checks that `plan` and its subqueries read metadata and no other source. A
/// table can have the name of a metadata function, so the planned sources decide.
pub(crate) fn verify_metadata_query(plan: &LogicalPlan, operation: &'static str) -> Result<()> {
    metadata_scan_rejection(plan).map_or(Ok(()), |reason| Err(metadata_proof_error(operation, reason)))
}

pub(crate) fn metadata_proof_error(operation: &'static str, reason: &'static str) -> Error {
    Error::new(
        ErrorCode::InvalidRequest,
        operation,
        "statement no longer satisfies the metadata execution-domain proof",
    )
    .with_log_safe_fact("reason", reason)
}

fn metadata_scan_rejection(plan: &LogicalPlan) -> Option<&'static str> {
    let mut rejection = None;
    let mut saw_metadata_scan = false;
    plan.apply_with_subqueries(|node| {
        match node {
            LogicalPlan::TableScan(scan)
                if table_reference_is_information_schema(&scan.table_name)
                    || is_builtin_gpu_metadata_table_source(&scan.source)
                    || is_algeon_version_table_source(&scan.source) =>
            {
                saw_metadata_scan = true;
            },
            LogicalPlan::TableScan(_) => rejection = Some("non_metadata_scan"),
            LogicalPlan::Dml(_) => rejection = Some("dml"),
            LogicalPlan::Copy(_) => rejection = Some("copy"),
            LogicalPlan::Ddl(_) => rejection = Some("ddl"),
            LogicalPlan::Extension(_) => rejection = Some("extension"),
            _ => {},
        }
        Ok(if rejection.is_some() { TreeNodeRecursion::Stop } else { TreeNodeRecursion::Continue })
    })
    .expect("metadata logical-plan inspection is infallible");

    rejection.or((!saw_metadata_scan).then_some("missing_metadata_scan"))
}

/// Whether `query` reads metadata and no other source, in its subqueries and
/// common table expressions too, and writes no table. The name of a view does not tell what it reads,
/// so a query over a view is not a metadata query.
pub(crate) fn query_sources_are_metadata(query: &SqlQuery) -> bool {
    let mut proof = MetadataSourceCandidateProof::default();
    let _ = query.visit(&mut proof);
    proof.saw_metadata && !proof.rejected
}

#[derive(Default)]
struct MetadataSourceCandidateProof {
    saw_metadata: bool,
    rejected: bool,
    /// The queries around the visited node, the innermost one last.
    enclosing: Vec<EnclosingQuery>,
}

/// The common table expressions of one query. The visitor walks their bodies
/// before the rest of the query, and a body sees only the ones before it.
struct EnclosingQuery {
    names: Vec<String>,
    visited: usize,
}

impl MetadataSourceCandidateProof {
    /// Whether `name` stands for a common table expression, whose body the
    /// visitor has checked. A recursive reference has no checked body.
    fn names_a_cte(&self, name: &ObjectName) -> bool {
        let [ObjectNamePart::Identifier(name)] = name.0.as_slice() else {
            return false;
        };
        let name = normalized(name);
        self.enclosing.iter().any(|query| query.names.iter().take(query.visited).any(|cte| *cte == name))
    }
}

/// The name by which DataFusion finds a common table expression.
fn normalized(name: &Ident) -> String {
    if name.quote_style.is_some() { name.value.clone() } else { name.value.to_ascii_lowercase() }
}

impl Visitor for MetadataSourceCandidateProof {
    type Break = ();

    fn pre_visit_query(&mut self, query: &SqlQuery) -> ControlFlow<Self::Break> {
        let ctes = query.with.iter().flat_map(|with| &with.cte_tables);
        let names = ctes.map(|cte| normalized(&cte.alias.name)).collect();
        self.enclosing.push(EnclosingQuery { names, visited: 0 });
        ControlFlow::Continue(())
    }

    fn pre_visit_select(&mut self, select: &Select) -> ControlFlow<Self::Break> {
        // `SELECT ... INTO` creates a table.
        if select.into.is_some() {
            self.rejected = true;
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &SqlQuery) -> ControlFlow<Self::Break> {
        self.enclosing.pop();
        if let Some(parent) = self.enclosing.last_mut() {
            parent.visited += 1;
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<Self::Break> {
        let source_is_metadata = match factor {
            TableFactor::Table { name, args: None, .. } if self.names_a_cte(name) => return ControlFlow::Continue(()),
            TableFactor::Table { name, args: None, .. } => object_name_is_information_schema(name),
            TableFactor::Table { name, args: Some(_), .. } | TableFactor::Function { name, .. } => {
                object_name_is_builtin_metadata_function(name)
            },
            // Their queries and expressions are visited on their own.
            TableFactor::Derived { .. }
            | TableFactor::UNNEST { .. }
            | TableFactor::NestedJoin { .. }
            | TableFactor::Pivot { .. }
            | TableFactor::Unpivot { .. } => return ControlFlow::Continue(()),
            _ => false,
        };
        if source_is_metadata {
            self.saw_metadata = true;
            ControlFlow::Continue(())
        } else {
            self.rejected = true;
            ControlFlow::Break(())
        }
    }
}

fn object_name_is_information_schema(name: &ObjectName) -> bool {
    name.0
        .iter()
        .rev()
        .nth(1)
        .and_then(ObjectNamePart::as_ident)
        .is_some_and(|ident| ident.value.eq_ignore_ascii_case("information_schema"))
}

fn object_name_is_builtin_metadata_function(name: &ObjectName) -> bool {
    name.0.last().and_then(ObjectNamePart::as_ident).is_some_and(|ident| {
        [
            GPU_LIST_FUNCTIONS_FUNCTION,
            GPU_DESCRIBE_FUNCTION_FUNCTION,
            GPU_VALIDATE_CALL_FUNCTION,
            ALGEON_VERSION_FUNCTION,
        ]
        .iter()
        .any(|function| ident.value.eq_ignore_ascii_case(function))
    })
}

fn table_reference_is_information_schema(reference: &TableReference) -> bool {
    match reference {
        TableReference::Partial { schema, .. } | TableReference::Full { schema, .. } => {
            schema.as_ref() == "information_schema"
        },
        TableReference::Bare { .. } => false,
    }
}

#[cfg(test)]
mod tests {
    use datafusion::prelude::{SessionConfig, SessionContext};

    use super::verify_metadata_query;

    #[tokio::test]
    async fn a_table_in_a_subquery_is_not_metadata() {
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_information_schema(true));
        ctx.sql("CREATE TABLE t AS VALUES (1)").await.unwrap().collect().await.unwrap();
        for (sql, metadata) in [
            ("SELECT (SELECT count(*) FROM information_schema.tables) AS n", true),
            ("SELECT 1 WHERE EXISTS (SELECT 1 FROM information_schema.tables)", true),
            ("SELECT table_name FROM information_schema.tables WHERE EXISTS (SELECT 1 FROM t)", false),
            ("SELECT table_name, (SELECT count(*) FROM t) FROM information_schema.tables", false),
            ("SELECT (SELECT 1)", false),
        ] {
            let plan = ctx.sql(sql).await.unwrap().into_unoptimized_plan();
            assert_eq!(verify_metadata_query(&plan, "test").is_ok(), metadata, "{sql}: {plan}");
        }
    }
}
