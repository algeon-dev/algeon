//! Queries over metadata that the Flight SQL server runs on DataFusion in every
//! execution mode.
//!
//! The execution path and coverage validation decide with these functions, so
//! `EXPLAIN GPU` reports what running the statement does.

use std::{ops::ControlFlow, sync::Arc};

use datafusion::{
    common::{
        TableReference,
        tree_node::{TreeNode, TreeNodeRecursion},
    },
    execution::{SessionState, SessionStateBuilder},
    logical_expr::LogicalPlan,
    prelude::SessionContext,
    sql::{
        parser::Statement,
        sqlparser::ast::{
            ObjectName, ObjectNamePart, Query as SqlQuery, Statement as SqlStatement, TableFactor, Visit, Visitor,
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

/// Checks that `plan` does nothing but scan metadata. A table can have the name
/// of a metadata function, so the planned sources decide.
pub(crate) fn verify_metadata_query(plan: &LogicalPlan, operation: &'static str) -> Result<()> {
    metadata_scan_rejection(plan).map_or(Ok(()), |reason| Err(metadata_proof_error(operation, reason)))
}

pub(crate) fn metadata_proof_error(operation: &'static str, reason: &'static str) -> Error {
    Error::new(
        ErrorCode::InvalidRequest,
        operation,
        "statement no longer satisfies the metadata execution-domain proof",
    )
    .with_log_safe_fact("metadata_proof_rejection", reason)
}

fn metadata_scan_rejection(plan: &LogicalPlan) -> Option<&'static str> {
    let mut rejection = None;
    let mut saw_metadata_scan = false;
    plan.apply(|node| {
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

pub(crate) fn query_sources_are_metadata(query: &SqlQuery) -> bool {
    let mut proof = MetadataSourceCandidateProof::default();
    let _ = query.visit(&mut proof);
    proof.saw_source && !proof.rejected
}

#[derive(Default)]
struct MetadataSourceCandidateProof {
    saw_source: bool,
    rejected: bool,
}

impl Visitor for MetadataSourceCandidateProof {
    type Break = ();

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<Self::Break> {
        let source_is_metadata = match factor {
            TableFactor::Table { name, args: None, .. } => object_name_is_information_schema(name),
            TableFactor::Table { name, args: Some(_), .. } | TableFactor::Function { name, .. } => {
                object_name_is_builtin_metadata_function(name)
            },
            TableFactor::Derived { .. }
            | TableFactor::NestedJoin { .. }
            | TableFactor::Pivot { .. }
            | TableFactor::Unpivot { .. } => return ControlFlow::Continue(()),
            _ => false,
        };
        self.saw_source = true;
        if source_is_metadata {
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
