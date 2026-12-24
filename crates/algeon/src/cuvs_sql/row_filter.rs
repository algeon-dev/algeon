//! Relations that an index search reads in place of its dataset.
//!
//! An index covers a whole table, so a call over `SELECT id, v FROM t WHERE p`
//! can use the index of `t` when `p` is evaluated apart from the scan. This
//! module derives two relations from the dataset argument: the same relation
//! without its predicates, and one Boolean column with the value of `p` for
//! every row of `t`.
//!
//! An index holds no other columns of `t`. When the result repeats some, a
//! third relation has them for every row of `t`.
//!
//! Whether the relations read the same rows in the same order is decided later,
//! on the lowered native plans.

use std::sync::Arc;

use arrow::datatypes::{DataType, Field};
use datafusion::{
    catalog::Session,
    common::{Column, DFSchema, Result, tree_node::TreeNode},
    execution::{SessionState, SessionStateBuilder},
    logical_expr::{
        Expr, LogicalPlan, LogicalPlanBuilder, Projection, SubqueryAlias, TableScan, Union, lit, utils::conjunction,
    },
    physical_plan::ExecutionPlan,
    physical_planner::PhysicalPlanner,
};

use crate::native::contains_fallible_operation;

/// The two relations that replace a filtered dataset in an index search.
pub(crate) struct RowFilterRelations {
    /// The dataset argument without its predicates.
    pub(crate) dataset: Arc<dyn ExecutionPlan>,
    /// The value of the predicates for each row of `dataset`.
    pub(crate) kept_rows: Arc<dyn ExecutionPlan>,
}

impl RowFilterRelations {
    /// Roles of the two relations, in child order.
    pub(crate) const ROLES: [&'static str; 2] = ["indexed_dataset", "row_filter"];
    /// The Boolean column of `kept_rows`.
    pub(crate) const KEPT_COLUMN: &'static str = "__algeon_kept_row";

    /// Plans both relations for `dataset`, an optimized relation argument.
    /// Returns `None` when the dataset has no predicate, uses operators other
    /// than scans, filters, projections and unions, or cannot evaluate its
    /// projections safely on the unfiltered rows.
    pub(super) async fn plan(
        planner: &dyn PhysicalPlanner,
        dataset: &LogicalPlan,
        session: &dyn Session,
    ) -> Result<Option<Self>> {
        let Some(session) = session.as_any().downcast_ref::<SessionState>() else {
            return Ok(None);
        };
        if !has_predicate(dataset) {
            return Ok(None);
        }
        let (Some(whole), Some(kept)) = (without_predicates(dataset)?, KeptRows::derive(dataset, session)?) else {
            return Ok(None);
        };
        let kept = LogicalPlanBuilder::from(kept.plan)
            .project([Expr::Column(kept.column).alias(Self::KEPT_COLUMN)])?
            .build()?;
        let dataset = derived_relation(planner, whole, session).await?;
        let kept_rows = derived_relation(planner, kept, session).await?;
        Ok(Some(Self { dataset, kept_rows }))
    }
}

/// Role of the relations in [`DatasetColumnRelations`].
pub(super) const DATASET_COLUMNS_ROLE: &str = "dataset_columns";

/// The dataset columns that the result repeats, for the rows that an index can
/// cover.
#[derive(Default)]
pub(crate) struct DatasetColumnRelations {
    /// The columns of a filtered dataset without its predicates.
    pub(crate) whole: Option<Arc<dyn ExecutionPlan>>,
    /// The columns of the dataset argument.
    pub(crate) argument: Option<Arc<dyn ExecutionPlan>>,
}

impl DatasetColumnRelations {
    /// Plans the relations with `columns` of `dataset`, an optimized relation
    /// argument. There are none for a dataset that is not built from scans,
    /// filters, column projections and unions.
    pub(super) async fn plan(
        planner: &dyn PhysicalPlanner,
        dataset: &LogicalPlan,
        columns: impl Iterator<Item = &String> + Clone,
        whole_index: bool,
        session: &dyn Session,
    ) -> Result<Self> {
        let Some(session) = session.as_any().downcast_ref::<SessionState>() else {
            return Ok(Self::default());
        };
        let Some(whole) = without_predicates(dataset)? else {
            return Ok(Self::default());
        };
        let select = |relation: LogicalPlan| {
            let schema = Arc::clone(relation.schema());
            let columns = columns
                .clone()
                .map(|column| schema.qualified_field_with_unqualified_name(column).map(Column::from).map(Expr::Column))
                .collect::<Result<Vec<_>>>()?;
            LogicalPlanBuilder::from(relation).project(columns)?.build()
        };
        let whole = if whole_index { Some(derived_relation(planner, select(whole)?, session).await?) } else { None };
        let argument = Some(derived_relation(planner, select(dataset.clone())?, session).await?);
        Ok(Self { whole, argument })
    }
}

/// The physical optimizer runs on the finished plan of the query, which
/// contains the derived relations.
async fn derived_relation(
    planner: &dyn PhysicalPlanner,
    relation: LogicalPlan,
    session: &SessionState,
) -> Result<Arc<dyn ExecutionPlan>> {
    let session =
        SessionStateBuilder::new_from_existing(session.clone()).with_physical_optimizer_rules(Vec::new()).build();
    planner.create_physical_plan(&session.optimize(&relation)?, &session).await
}

/// Whether a predicate below `plan` selects its rows.
pub(super) fn has_predicate(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Filter(_) => true,
        LogicalPlan::TableScan(scan) => !scan.filters.is_empty(),
        _ => plan.inputs().into_iter().any(has_predicate),
    }
}

/// `plan` with every predicate removed, or `None` when an operator of `plan`
/// does more than select rows and columns.
fn without_predicates(plan: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    Ok(match plan {
        LogicalPlan::TableScan(scan) => unlimited_scan(scan, scan.projection.clone())?,
        LogicalPlan::Filter(filter) => without_predicates(&filter.input)?,
        LogicalPlan::Projection(projection) => match without_predicates(&projection.input)? {
            Some(input) => {
                Some(LogicalPlan::Projection(Projection::try_new(projection.expr.clone(), Arc::new(input))?))
            },
            None => None,
        },
        LogicalPlan::SubqueryAlias(alias) => match without_predicates(&alias.input)? {
            Some(input) => {
                Some(LogicalPlan::SubqueryAlias(SubqueryAlias::try_new(Arc::new(input), alias.alias.clone())?))
            },
            None => None,
        },
        LogicalPlan::Union(union) => {
            let mut inputs = Vec::with_capacity(union.inputs.len());
            for input in &union.inputs {
                let Some(input) = without_predicates(input)? else {
                    return Ok(None);
                };
                inputs.push(Arc::new(input));
            }
            Some(LogicalPlan::Union(Union { inputs, schema: Arc::clone(&union.schema) }))
        },
        _ => None,
    })
}

/// The rows of a scan without its filters. A scan with a row limit returns
/// `None`: which rows it reads depends on the filters.
fn unlimited_scan(scan: &TableScan, projection: Option<Vec<usize>>) -> Result<Option<LogicalPlan>> {
    if scan.fetch.is_some() {
        return Ok(None);
    }
    LogicalPlanBuilder::scan(scan.table_name.clone(), Arc::clone(&scan.source), projection)?.build().map(Some)
}

/// A relation without predicates that carries their value in a column after
/// the columns of the original relation.
struct KeptRows {
    plan: LogicalPlan,
    column: Column,
}

impl KeptRows {
    fn derive(plan: &LogicalPlan, session: &SessionState) -> Result<Option<Self>> {
        match plan {
            // Filters can read columns outside the projection of the scan.
            LogicalPlan::TableScan(scan) => {
                let predicate = conjunction(scan.filters.clone()).unwrap_or_else(|| lit(true));
                match unlimited_scan(scan, None)? {
                    Some(rows) if is_row_predicate(&predicate) => {
                        let columns = scan.projected_schema.columns().into_iter().map(Expr::Column).collect();
                        Self::project(rows, columns, predicate).map(Some)
                    },
                    _ => Ok(None),
                }
            },
            LogicalPlan::Filter(filter) => match Self::derive(&filter.input, session)? {
                Some(input) if is_row_predicate(&filter.predicate) => {
                    let predicate = Expr::Column(input.column.clone()).and(filter.predicate.clone());
                    let columns = input.plan.schema().columns().into_iter().filter(|column| *column != input.column);
                    let expressions = columns.map(Expr::Column).collect();
                    Self::project(input.plan, expressions, predicate).map(Some)
                },
                _ => Ok(None),
            },
            LogicalPlan::Projection(projection) => match Self::derive(&projection.input, session)? {
                Some(input) if can_widen_projection(projection, session) => {
                    let kept = Expr::Column(input.column);
                    Self::project(input.plan, projection.expr.clone(), kept).map(Some)
                },
                _ => Ok(None),
            },
            LogicalPlan::SubqueryAlias(alias) => match Self::derive(&alias.input, session)? {
                Some(input) => {
                    let column = Column::new(Some(alias.alias.clone()), RowFilterRelations::KEPT_COLUMN);
                    let plan = SubqueryAlias::try_new(Arc::new(input.plan), alias.alias.clone())?;
                    Ok(Some(Self { plan: LogicalPlan::SubqueryAlias(plan), column }))
                },
                None => Ok(None),
            },
            LogicalPlan::Union(union) => {
                let mut inputs = Vec::with_capacity(union.inputs.len());
                for input in &union.inputs {
                    let Some(input) = Self::derive(input, session)? else {
                        return Ok(None);
                    };
                    inputs.push(Arc::new(input.plan));
                }
                // A union binds its inputs by position, and every input ends with its kept column.
                let kept = Field::new(RowFilterRelations::KEPT_COLUMN, DataType::Boolean, true);
                let fields = union
                    .schema
                    .iter()
                    .map(|(qualifier, field)| (qualifier.cloned(), Arc::clone(field)))
                    .chain([(None, Arc::new(kept))])
                    .collect();
                let schema = Arc::new(DFSchema::new_with_metadata(fields, union.schema.metadata().clone())?);
                Ok(Some(Self {
                    plan: LogicalPlan::Union(Union { inputs, schema }),
                    column: Self::unqualified_column(),
                }))
            },
            _ => Ok(None),
        }
    }

    fn unqualified_column() -> Column {
        Column::from_name(RowFilterRelations::KEPT_COLUMN)
    }

    fn project(plan: LogicalPlan, mut expressions: Vec<Expr>, predicate: Expr) -> Result<Self> {
        expressions.push(predicate.alias(RowFilterRelations::KEPT_COLUMN));
        let plan = LogicalPlanBuilder::from(plan).project(expressions)?.build()?;
        Ok(Self { plan, column: Self::unqualified_column() })
    }
}

/// Removing a filter must not evaluate a checked expression on an excluded row.
fn can_widen_projection(projection: &Projection, session: &SessionState) -> bool {
    let widened = has_predicate(&projection.input);
    let schema = projection.input.schema();
    projection.expr.iter().all(|expr| {
        !expr.is_volatile()
            && (!widened
                || session
                    .create_physical_expr(expr.clone(), schema)
                    .is_ok_and(|expr| !contains_fallible_operation(&expr, schema.inner())))
    })
}

/// Whether the value of `predicate` depends only on the row it is evaluated for.
fn is_row_predicate(predicate: &Expr) -> bool {
    !predicate.is_volatile()
        && !predicate.contains_outer()
        && !predicate
            .exists(|expression| {
                Ok(matches!(expression, Expr::Exists(_) | Expr::InSubquery(_) | Expr::ScalarSubquery(_)))
            })
            .unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use datafusion::prelude::SessionContext;

    use super::KeptRows;

    /// The value of a predicate that is evaluated apart from the scan must not
    /// depend on that evaluation, on other rows or on another relation.
    #[tokio::test]
    async fn only_a_predicate_over_one_row_is_evaluated_apart_from_the_scan() {
        let ctx = SessionContext::new();
        ctx.sql("CREATE TABLE t (id BIGINT, price BIGINT)").await.expect("create t").collect().await.expect("t");
        for (predicate, splits) in [
            ("price > 3", true),
            ("price > 3 AND id IS NOT NULL OR price IN (1, 2)", true),
            ("now() > '2020-01-01T00:00:00Z'", true),
            ("random() < 0.5", false),
            ("price > 3 AND random() < 0.5", false),
            ("price > (SELECT avg(price) FROM t)", false),
            ("id IN (SELECT price FROM t)", false),
            ("EXISTS (SELECT 1 FROM t AS other WHERE other.id = t.price)", false),
        ] {
            for sql in [
                format!("SELECT id FROM t WHERE {predicate}"),
                format!("SELECT id FROM t WHERE id > 0 UNION ALL SELECT id FROM t WHERE {predicate}"),
            ] {
                let plan = ctx.state().create_logical_plan(&sql).await.expect("logical plan");
                assert_eq!(KeptRows::derive(&plan, &ctx.state()).expect("derive").is_some(), splits, "{sql}");
            }
        }
    }
}
