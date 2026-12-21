//! Moves an [`ExcludedRowsExpr`] filter onto the native Parquet source.
//!
//! The CPU plan removes excluded rows in a `FilterExec` that reads two hidden
//! scan columns: a per-file ordinal partition value and the Parquet row
//! number. The native source removes them from each decoded chunk instead, by
//! file position, so before normalization each file of the scan takes its
//! bitmap as an [`ExcludedRows`] file extension and the filter keeps only its
//! other conjuncts. Neither hidden column is read afterwards: no remaining
//! conjunct reads them and the parent projection drops them. The rewritten
//! tree exists only for lowering; DataFusion keeps executing the original.

use std::sync::Arc;

use datafusion::{
    common::{
        ScalarValue,
        tree_node::{Transformed, TreeNode},
    },
    datasource::{
        physical_plan::{FileGroup, ParquetSource},
        source::DataSourceExec,
    },
    error::Result as DataFusionResult,
    physical_expr::{PhysicalExpr, conjunction, split_conjunction},
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions,
        expressions::Column,
        filter::{FilterExec, FilterExecBuilder},
        limit::GlobalLimitExec,
        projection::ProjectionExec,
        repartition::RepartitionExec,
    },
};
use parquet::arrow::RowNumber;
use query_planning::source::ExcludedRows;

use crate::native_exec::ExcludedRowsExpr;

/// Rewrites every filter whose predicate has one [`ExcludedRowsExpr`]
/// conjunct over a Parquet scan. A shape this cannot read is left unchanged,
/// so lowering rejects the unknown expression and DataFusion runs the filter.
pub(super) fn attach_excluded_rows(plan: Arc<dyn ExecutionPlan>) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    plan.transform_up(|node| {
        let Some(filter) = node.downcast_ref::<FilterExec>() else {
            return Ok(Transformed::no(node));
        };
        Ok(match rewrite_filter(filter)? {
            Some(rewritten) => Transformed::yes(rewritten),
            None => Transformed::no(node),
        })
    })
    .map(|transformed| transformed.data)
}

fn rewrite_filter(filter: &FilterExec) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
    let conjuncts = split_conjunction(filter.predicate());
    let mut excluded = conjuncts.iter().filter_map(|conjunct| conjunct.downcast_ref::<ExcludedRowsExpr>());
    let (Some(expr), None) = (excluded.next(), excluded.next()) else {
        return Ok(None);
    };
    let Some(input) = with_excluded_rows_on_scan(filter.input(), expr)? else {
        return Ok(None);
    };
    let rest = conjuncts
        .iter()
        .filter(|conjunct| conjunct.downcast_ref::<ExcludedRowsExpr>().is_none())
        .map(|conjunct| Arc::clone(conjunct))
        .collect::<Vec<_>>();
    if !rest.is_empty() {
        let filter = FilterExecBuilder::from(filter).with_predicate(conjunction(rest)).with_input(input).build()?;
        return Ok(Some(Arc::new(filter)));
    }
    let mut plan = input;
    if let Some(projection) = filter.projection() {
        let schema = plan.schema();
        let columns = projection.iter().map(|&index| {
            let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(schema.field(index).name(), index));
            (column, schema.field(index).name().clone())
        });
        plan = Arc::new(ProjectionExec::try_new(columns, plan)?);
    }
    // Lowering reads a filter's fetch as a fetch of the whole result, and a
    // global limit keeps that reading. The rewritten tree is only lowered, so
    // the limit's single-partition input requirement never runs.
    if let Some(fetch) = filter.fetch() {
        plan = Arc::new(GlobalLimitExec::new(plan, 0, Some(fetch)));
    }
    Ok(Some(plan))
}

/// The filter input with each scan file carrying its bitmap, through
/// repartitioning. `None` when the input is not a Parquet
/// scan that produces `expr`'s two columns as a partition column and the
/// row-number virtual column.
fn with_excluded_rows_on_scan(
    input: &Arc<dyn ExecutionPlan>,
    expr: &ExcludedRowsExpr,
) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
    if input.downcast_ref::<RepartitionExec>().is_some() {
        let [child] = input.children()[..] else {
            return Ok(None);
        };
        return match with_excluded_rows_on_scan(child, expr)? {
            Some(child) => Ok(Some(
                Arc::clone(input)
                    .replace_children(vec![child], ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute))?,
            )),
            None => Ok(None),
        };
    }
    let Some(scan) = input.downcast_ref::<DataSourceExec>() else {
        return Ok(None);
    };
    let Some((file_scan, _)) = scan.downcast_to_file_source::<ParquetSource>() else {
        return Ok(None);
    };
    let (Some(file), Some(row)) = (expr.file().downcast_ref::<Column>(), expr.row().downcast_ref::<Column>()) else {
        return Ok(None);
    };
    let output = scan.schema();
    let table_schema = file_scan.file_source().table_schema();
    let names_output = |column: &Column| output.fields().get(column.index()).is_some_and(|f| f.name() == column.name());
    let Some(partition) = table_schema.table_partition_cols().iter().position(|field| field.name() == file.name())
    else {
        return Ok(None);
    };
    let row_is_virtual = table_schema
        .virtual_columns()
        .iter()
        .any(|field| field.name() == row.name() && field.try_extension_type::<RowNumber>().is_ok());
    if !names_output(file) || !names_output(row) || !row_is_virtual {
        return Ok(None);
    }
    let mut groups = Vec::with_capacity(file_scan.file_groups.len());
    for group in &file_scan.file_groups {
        let mut files = Vec::with_capacity(group.len());
        for file in group.iter() {
            let Some(ScalarValue::UInt32(Some(ordinal))) = file.partition_values.get(partition) else {
                return Ok(None);
            };
            let mut file = file.clone();
            if let Some(excluded) = expr.excluded_rows(*ordinal) {
                let merged = match file.extensions.get::<ExcludedRows>() {
                    Some(existing) => ExcludedRows::from_bitmap(existing.bitmap() | excluded.bitmap())
                        .expect("union of non-empty excluded row bitmaps is non-empty"),
                    None => excluded.clone(),
                };
                file = file.with_extension::<ExcludedRows>(merged);
            }
            files.push(file);
        }
        let mut rebuilt = FileGroup::new(files);
        if let Some(statistics) = group.file_statistics(None) {
            rebuilt = rebuilt.with_statistics(Arc::new(statistics.clone()));
        }
        groups.push(rebuilt);
    }
    let mut config = file_scan.clone();
    config.file_groups = groups;
    Ok(Some(DataSourceExec::from_data_source(config)))
}
