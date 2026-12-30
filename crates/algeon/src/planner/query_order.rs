//! Whether a statement can give an order to the rows of a limit.
//!
//! DataFusion reports the declared order of a table also in a query that sorts
//! nothing. A limit in such a query can return any rows, so lowering adds no
//! sort for it. The logical plan alone does not tell: during SQL planning,
//! DataFusion removes the `ORDER BY` of a subquery, a CTE or a view that has no
//! `LIMIT` of its own (`enable_subquery_sort_elimination`), also when the outer
//! query has one. The statement still shows it.

use std::{collections::BTreeSet, ops::ControlFlow};

use datafusion::{
    common::{Result as DataFusionResult, tree_node::TreeNodeRecursion},
    datasource::{MemTable, listing::ListingTable, source_as_provider},
    execution::SessionState,
    logical_expr::LogicalPlan,
    sql::{
        parser::Statement,
        sqlparser::ast::{Query, Visit, Visitor},
    },
};

/// Whether `statement`, which `plan` was planned from, can sort rows: it has an
/// `ORDER BY` outside a function call, or it reads something other than a table
/// of files or batches. A view or another table provider can hold a query of
/// its own.
pub(crate) fn statement_can_sort(
    state: &SessionState,
    statement: &Statement,
    plan: &LogicalPlan,
) -> DataFusionResult<bool> {
    if has_order_by(statement) {
        return Ok(true);
    }
    let mut scanned = BTreeSet::new();
    let mut only_plain_tables = true;
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::TableScan(scan) = node {
            only_plain_tables &= source_as_provider(&scan.source)
                .is_ok_and(|provider| provider.is::<ListingTable>() || provider.is::<MemTable>());
            scanned.insert(scan.table_name.to_string());
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    // The plan has the query of a view in place of a scan with its name.
    let references = state.resolve_table_references(statement)?;
    Ok(!only_plain_tables || references.iter().any(|reference| !scanned.contains(&reference.to_string())))
}

fn has_order_by(statement: &Statement) -> bool {
    match statement {
        Statement::Statement(statement) => statement.visit(&mut OrderBy).is_break(),
        Statement::Explain(explain) => has_order_by(&explain.statement),
        // These run on DataFusion or plan no query.
        _ => true,
    }
}

/// Breaks at a query with an `ORDER BY`.
struct OrderBy;

impl Visitor for OrderBy {
    type Break = ();

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<Self::Break> {
        if query.order_by.is_some() || !query.pipe_operators.is_empty() {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}
