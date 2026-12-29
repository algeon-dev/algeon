//! Keeps the keys of a planned row order in the output of a hash join.
//!
//! DataFusion drops the sort of `ORDER BY id LIMIT 20` above a hash join whose
//! probe side is already ordered by `id`, because its join emits rows in probe
//! order. When `id` is not selected, a later rule can prune it from the join's
//! output, or from the scan below. The native join does not keep that order, so
//! lowering sorts above it and needs the key. Before normalization, each join
//! whose rows are read in order takes the keys it lost as additional output
//! columns, and a projection above it drops them again. The rewritten tree
//! exists only for lowering; DataFusion keeps executing the original.

use std::{collections::BTreeSet, sync::Arc};

use arrow::datatypes::Schema;
use datafusion::{
    datasource::{
        physical_plan::{FileScanConfigBuilder, FileSource, ParquetSource},
        source::DataSourceExec,
    },
    error::Result as DataFusionResult,
    logical_expr::JoinType,
    physical_expr::{
        LexOrdering, PhysicalExpr,
        projection::{ProjectionExpr, ProjectionExprs},
        utils::collect_columns,
        window::StandardWindowExpr,
    },
    physical_plan::{
        ChildrenPropertiesMode, ExecutionPlan, InputOrderMode, ReplaceChildrenOptions,
        aggregates::AggregateExec,
        expressions::Column,
        filter::{FilterExec, FilterExecBuilder},
        joins::HashJoinExec,
        limit::{GlobalLimitExec, LocalLimitExec},
        projection::ProjectionExec,
        repartition::RepartitionExec,
        sorts::sort_preserving_merge::SortPreservingMergeExec,
        windows::{BoundedWindowAggExec, WindowAggExec},
    },
};

use crate::{native::ResultOrder, native_exec::gpu_resident_producer_input_name};

/// Rewrites every hash join of `plan` whose rows a window function, a limit
/// unless the query sorts nothing or, under [`ResultOrder::Required`], the
/// parent of `plan` reads in order.
pub(super) fn keep_order_keys_of_joins(
    plan: Arc<dyn ExecutionPlan>,
    result_order: ResultOrder,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    rewrite(plan, result_order == ResultOrder::Required, result_order.limits_read_order())
}

/// Whether `plan` is a window that numbers its input rows without an
/// `ORDER BY`, so the result follows the order DataFusion planned for them.
/// In linear mode that order does not group the partitions, and lowering sorts
/// by the partition keys instead.
pub(super) fn window_numbers_planned_rows(plan: &dyn ExecutionPlan) -> bool {
    let window_exprs = if let Some(window) = plan.downcast_ref::<WindowAggExec>() {
        window.window_expr()
    } else if let Some(window) = plan.downcast_ref::<BoundedWindowAggExec>()
        && window.input_order_mode == InputOrderMode::Sorted
    {
        window.window_expr()
    } else {
        return false;
    };
    window_exprs.iter().any(|expr| expr.order_by().is_empty() && expr.as_any().is::<StandardWindowExpr>())
}

fn rewrite(
    plan: Arc<dyn ExecutionPlan>,
    read_in_order: bool,
    limits_read_order: bool,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    if gpu_resident_producer_input_name(plan.as_ref()).is_some() {
        return Ok(plan);
    }
    let read_in_order = read_in_order || (limits_read_order && plan.fetch().is_some());
    let is_limit = plan.is::<GlobalLimitExec>() || plan.is::<LocalLimitExec>();
    let reads_input = (limits_read_order && is_limit)
        || window_numbers_planned_rows(plan.as_ref())
        // An aggregate returns the order of its keys, which it outputs. A merge
        // becomes a native sort.
        || (read_in_order
            && !plan.is::<AggregateExec>()
            && !plan.is::<SortPreservingMergeExec>()
            && !plan.is::<HashJoinExec>());
    let children = plan.children().into_iter().cloned().collect::<Vec<_>>();
    let maintained = plan.maintains_input_order();
    let mut changed = false;
    let mut rewritten = Vec::with_capacity(children.len());
    for (index, child) in children.into_iter().enumerate() {
        let maintained = maintained.get(index).copied().unwrap_or(false);
        let child_rewritten = rewrite(Arc::clone(&child), reads_input && maintained, limits_read_order)?;
        changed |= !Arc::ptr_eq(&child, &child_rewritten);
        rewritten.push(child_rewritten);
    }
    let plan = if changed { with_children(plan, rewritten)? } else { plan };
    if !read_in_order || !plan.is::<HashJoinExec>() {
        return Ok(plan);
    }
    let widened = with_order_keys(&plan)?;
    if Arc::ptr_eq(&plan, &widened) {
        return Ok(plan);
    }
    Ok(Arc::new(ProjectionExec::try_new(leading_columns(plan.schema().as_ref()), widened)?))
}

/// The columns of `schema` read from an input that has them first.
pub(super) fn leading_columns(schema: &Schema) -> Vec<ProjectionExpr> {
    schema.fields().iter().enumerate().map(|(index, field)| column(index, field.name())).collect()
}

fn with_children(
    plan: Arc<dyn ExecutionPlan>,
    children: Vec<Arc<dyn ExecutionPlan>>,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    plan.replace_children(children, ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute))
}

fn column(index: usize, name: &str) -> ProjectionExpr {
    ProjectionExpr::new(Arc::new(Column::new(name, index)), name)
}

/// The positions of the columns that `orderings` read.
fn columns_of<'a>(orderings: impl IntoIterator<Item = &'a LexOrdering>) -> BTreeSet<usize> {
    orderings
        .into_iter()
        .flat_map(|ordering| ordering.iter())
        .flat_map(|key| collect_columns(&key.expr))
        .map(|column| column.index())
        .collect()
}

/// `plan` with the keys of its row order that its output lacks, placed behind
/// its columns. Returns the same plan when it lacks none.
fn with_order_keys(plan: &Arc<dyn ExecutionPlan>) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    if let Some(scan) = plan.downcast_ref::<DataSourceExec>() {
        let widened = scan_with_order_keys(scan)?;
        return Ok(widened
            .filter(|widened| widened.schema().fields().len() > plan.schema().fields().len())
            .unwrap_or_else(|| Arc::clone(plan)));
    }
    if let Some(join) = plan.downcast_ref::<HashJoinExec>() {
        return join_with_order_keys(plan, join);
    }
    let children = plan.children();
    let ([input], [true]) = (children.as_slice(), plan.maintains_input_order().as_slice()) else {
        return Ok(Arc::clone(plan));
    };
    let widened = with_order_keys(input)?;
    if let Some(projection) = plan.downcast_ref::<ProjectionExec>() {
        let mut outputs = projection.expr().to_vec();
        let lost = lost_keys(widened.as_ref(), |key| outputs.iter().any(|output| is_column(&output.expr, key)));
        let lost = lost.into_iter().map(|key| column(key, widened.schema().field(key).name())).collect::<Vec<_>>();
        if lost.is_empty() {
            return Ok(Arc::clone(plan));
        }
        outputs.extend(lost);
        return Ok(Arc::new(ProjectionExec::try_new(outputs, widened)?));
    }
    if let Some(filter) = plan.downcast_ref::<FilterExec>() {
        // A builder projection composes with the one before, so clear it first.
        let unprojected =
            FilterExecBuilder::from(filter).with_input(Arc::clone(&widened)).apply_projection(None)?.build()?;
        let projection =
            filter.projection().as_deref().map(|projection| with_lost_keys(projection.to_vec(), &unprojected));
        if Arc::ptr_eq(input, &widened) && projection.as_deref() == filter.projection().as_deref() {
            return Ok(Arc::clone(plan));
        }
        let builder = FilterExecBuilder::from(filter).with_input(widened).apply_projection(None)?;
        return Ok(Arc::new(builder.apply_projection(projection)?.build()?));
    }
    // These output their input columns only. DataFusion pushes no projection
    // below a window or an unnest, so the input of either still has the key.
    if !Arc::ptr_eq(input, &widened)
        && (plan.is::<RepartitionExec>() || plan.is::<GlobalLimitExec>() || plan.is::<LocalLimitExec>())
    {
        return with_children(Arc::clone(plan), vec![widened]);
    }
    Ok(Arc::clone(plan))
}

fn is_column(expr: &Arc<dyn PhysicalExpr>, index: usize) -> bool {
    expr.downcast_ref::<Column>().is_some_and(|column| column.index() == index)
}

/// The columns that order the rows of `plan` and that an output with the
/// columns `is_output` accepts lacks. The output has a key when it has a column
/// equal to it in every row: after a join on `d.did = q.id`, DataFusion states
/// an order by `q.id` as one by `d.did`, and reads it from either.
fn lost_keys(plan: &dyn ExecutionPlan, is_output: impl Fn(usize) -> bool) -> Vec<usize> {
    let equal = plan.properties().equivalence_properties().eq_group();
    let schema = plan.schema();
    columns_of(plan.properties().output_ordering())
        .into_iter()
        .filter(|key| {
            let key_column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(schema.field(*key).name(), *key));
            let mut equal_columns = equal
                .get_equivalence_class(&key_column)
                .into_iter()
                .flat_map(|class| class.iter())
                .filter_map(|expr| expr.downcast_ref::<Column>());
            !is_output(*key) && !equal_columns.any(|column| is_output(column.index()))
        })
        .collect()
}

fn with_lost_keys(mut projection: Vec<usize>, plan: &dyn ExecutionPlan) -> Vec<usize> {
    let lost = lost_keys(plan, |key| projection.contains(&key));
    projection.extend(lost);
    projection
}

/// A hash join emits rows in the order of its probe side, the right input, for
/// the join types that do not add unmatched rows of the left input at the end.
/// An inner or right join returns the matches of one probe row in the order of
/// the left input, so DataFusion appends the keys of that order.
fn join_with_order_keys(
    plan: &Arc<dyn ExecutionPlan>,
    join: &HashJoinExec,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    let left = match join.join_type() {
        JoinType::Inner | JoinType::Right => with_order_keys(join.left())?,
        JoinType::RightSemi | JoinType::RightAnti | JoinType::RightMark => Arc::clone(join.left()),
        _ => return Ok(Arc::clone(plan)),
    };
    let right = with_order_keys(join.right())?;
    let left_width = join.left().schema().fields().len();
    let right_width = join.right().schema().fields().len();
    // The outputs of the join before its projection, and how many columns the
    // wider inputs add in front of the outputs from `moved` on.
    let (join_outputs, moved, added) = match join.join_type() {
        JoinType::Inner | JoinType::Right => {
            (left_width + right_width, left_width, left.schema().fields().len() - left_width)
        },
        // The mark column follows the columns of the right input.
        JoinType::RightMark => (right_width + 1, right_width, right.schema().fields().len() - right_width),
        _ => (right_width, right_width, 0),
    };
    let outputs = join
        .projection
        .as_deref()
        .map_or_else(|| (0..join_outputs).collect(), <[usize]>::to_vec)
        .into_iter()
        .map(|index| if index < moved { index } else { index + added })
        .collect::<Vec<_>>();
    let widened = join.builder().with_new_children(vec![left, right])?.with_projection(None).build()?;
    let projection = with_lost_keys(outputs.clone(), &widened);
    if projection == outputs {
        return Ok(Arc::clone(plan));
    }
    widened.builder().with_projection(Some(projection)).build_exec()
}

/// A Parquet scan that also reads the keys of its declared order, placed behind
/// its columns. Its source reads each file forward.
pub(super) fn scan_with_order_keys(scan: &DataSourceExec) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
    let Some((config, source)) = scan.downcast_to_file_source::<ParquetSource>() else {
        return Ok(None);
    };
    let Some(projection) = source.projection() else {
        return Ok(None);
    };
    let table = config.file_source().table_schema();
    let mut outputs = projection.iter().cloned().collect::<Vec<_>>();
    let lost = columns_of(&config.output_ordering)
        .into_iter()
        .filter(|key| !outputs.iter().any(|output| is_column(&output.expr, *key)))
        .map(|key| column(key, table.table_schema().field(key).name()))
        .collect::<Vec<_>>();
    outputs.extend(lost);

    // A projection composes with the one a source already has, so the wider one
    // needs a new source.
    let mut widened =
        ParquetSource::new(table.clone()).with_table_parquet_options(source.table_parquet_options().clone());
    if let Some(factory) = source.parquet_file_reader_factory() {
        widened = widened.with_parquet_file_reader_factory(Arc::clone(factory));
    }
    if let Some(predicate) = source.filter() {
        widened = widened.with_predicate(predicate);
    }
    let Some(widened) = widened.try_pushdown_projection(&ProjectionExprs::new(outputs))? else {
        return Ok(None);
    };
    let config = FileScanConfigBuilder::from(config.clone())
        .with_source(widened)
        // Lowering does not read the declared partitioning.
        .with_output_partitioning(None)
        .build();
    Ok(Some(DataSourceExec::from_data_source(config)))
}
