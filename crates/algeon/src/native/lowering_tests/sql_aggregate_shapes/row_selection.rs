//! `first_value`, `last_value` and `DISTINCT ON`: which end of which order each
//! call reads, for the plans DataFusion makes over unsorted and sorted input.

use datafusion::{
    common::tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    functions_aggregate::first_last::{first_value_udaf, last_value_udaf},
    logical_expr::SortExpr as LogicalSortExpr,
    prelude::col as logical_col,
};
use query_planning::expr::SortExpr;

use super::*;
use crate::native::ParquetReadStrategyConfig;

/// The physical plan of `sql` over two files, one per partition when there is
/// more than one partition. `sorted_by` is the order the table declares.
async fn events_plan(partitions: usize, sorted_by: Vec<LogicalSortExpr>, sql: &str) -> Arc<dyn ExecutionPlan> {
    let dir = unique_temp_dir("algeon-row-selection-shapes");
    for file in 0..partitions.min(2) {
        write_numeric_parquet_file(&dir.join(format!("{file}.parquet")));
    }
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(partitions));
    let order = if sorted_by.is_empty() { Vec::new() } else { vec![sorted_by] };
    let options = ParquetReadOptions { file_sort_order: order, ..Default::default() };
    ctx.register_parquet("events", dir.to_str().unwrap(), options).await.unwrap();
    ctx.sql(sql).await.unwrap().create_physical_plan().await.unwrap()
}

fn aggregates(plan: &Arc<dyn ExecutionPlan>) -> Vec<Arc<dyn ExecutionPlan>> {
    let mut found = Vec::new();
    plan.apply(|node| {
        if node.downcast_ref::<AggregateExec>().is_some() {
            found.push(Arc::clone(node));
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    found
}

/// The order an aggregate reads its input in, and its calls.
fn native_shape(plan: Arc<dyn ExecutionPlan>) -> String {
    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();
    assert_eq!(result.not_selected_count(), 0, "{:?}", result.report.outcomes());
    let plan = result.selected_plan();
    let [aggregate] = native_aggregate_nodes(plan)[..] else { panic!("expected one native aggregate") };
    let mut input = aggregate.input;
    let order = loop {
        match &plan.nodes().iter().find(|node| node.id == input).unwrap().kind {
            PlanNode::Projection(projection) => input = projection.input,
            PlanNode::Sort(sort) => {
                let key = |key: &SortExpr| {
                    let direction = if key.descending { "DESC" } else { "ASC" };
                    let nulls = if key.nulls_first { "FIRST" } else { "LAST" };
                    format!("{} {direction} NULLS {nulls}", key.expr)
                };
                break sort.spec.expressions.iter().map(key).collect::<Vec<_>>().join(", ");
            },
            _ => break "input order".to_string(),
        }
    };
    let calls = aggregate.spec.aggr_exprs.iter().map(|call| {
        let nulls = if call.ignore_nulls { " IGNORE NULLS" } else { "" };
        let filter = if call.filter.is_some() { " FILTER" } else { "" };
        format!("{:?}({}){nulls}{filter}", call.function, call.expr)
    });
    format!("{order}: {}", calls.collect::<Vec<_>>().join(", "))
}

/// DataFusion reverses a call to `last_value` over the reversed clause when
/// the input is sorted that way, in both stages or only in the partial one.
/// The native aggregate is the same for every plan of a query.
#[tokio::test]
async fn row_selection_keeps_its_order_over_every_input_layout() {
    let ascending = |name: &str| logical_col(name).sort(true, false);
    let reversed_input =
        || vec![ascending("key"), logical_col("m01").sort(true, true), logical_col("m00").sort(false, true)];
    let queries = [
        (
            "SELECT DISTINCT ON (key) key, payload, m01 FROM events ORDER BY key, m01 DESC NULLS LAST, m00",
            "key ASC NULLS LAST, m01 DESC NULLS LAST, m00 ASC NULLS LAST: \
             FirstValue(key), FirstValue(payload), FirstValue(m01)",
        ),
        (
            "SELECT DISTINCT ON (key) key, payload, m01 FROM events",
            "input order: FirstValue(key), FirstValue(payload), FirstValue(m01)",
        ),
        (
            "SELECT key, last_value(payload ORDER BY m01) IGNORE NULLS, sum(m00), first_value(m00) FROM events GROUP BY key",
            "m01 ASC NULLS LAST: LastValue(payload) IGNORE NULLS, Sum(m00), FirstValue(m00)",
        ),
        (
            "SELECT first_value(payload ORDER BY m01), first_value(payload ORDER BY m01 DESC), \
             last_value(m00 ORDER BY m01 DESC, m00) FROM events",
            "m01 DESC NULLS FIRST, m00 ASC NULLS LAST: LastValue(payload), FirstValue(payload), LastValue(m00)",
        ),
        (
            "SELECT key, array_agg(m00 ORDER BY m01), first_value(payload ORDER BY m01 DESC, m00) FROM events GROUP BY key",
            "m01 ASC NULLS LAST, m00 DESC NULLS FIRST: ArrayAgg(m00), LastValue(payload)",
        ),
    ];
    for (sql, expected) in queries {
        for partitions in [1, 4] {
            for sorted_by in [vec![], reversed_input(), vec![ascending("m01")]] {
                let layout = format!("{sql} over {partitions} partitions sorted by {sorted_by:?}");
                // A collected list has no partial stage. Without an order in the query the rows
                // follow the input, and a scan of several sorted partitions fixes no row order.
                if partitions > 1
                    && (sql.contains("array_agg") || expected.starts_with("input order") && !sorted_by.is_empty())
                {
                    continue;
                }
                assert_eq!(native_shape(events_plan(partitions, sorted_by, sql).await), expected, "{layout}");
            }
        }
    }

    for (partitions, stages) in [(1, vec![true]), (4, vec![false, true])] {
        let plan = events_plan(partitions, reversed_input(), queries[0].0).await;
        let reversed = aggregates(&plan)
            .iter()
            .map(|stage| {
                stage.downcast_ref::<AggregateExec>().unwrap().aggr_expr().iter().all(|expr| expr.is_reversed())
            })
            .collect::<Vec<_>>();
        assert_eq!(reversed, stages, "DataFusion no longer reverses the stage that reads the sorted input");
    }
}

/// The stages collapse only when they select the same row of the group.
#[tokio::test]
async fn row_selection_stages_that_differ_are_rejected() {
    let sql = "SELECT key, first_value(m00 ORDER BY m01) AS f FROM events GROUP BY key";
    let plan = events_plan(4, vec![], sql).await;
    let [_, partial] = &aggregates(&plan)[..] else { panic!("expected two stages") };
    let input = partial.downcast_ref::<AggregateExec>().unwrap().input().schema();
    let final_stage = |function: Arc<AggregateUDF>, argument: &str, descending: bool, ignore_nulls: bool| {
        let expr = |name| col(name, &input).unwrap();
        let order = PhysicalSortExpr::new(expr("m01"), ArrowSortOptions::new(descending, descending));
        let plan = Arc::clone(&plan).transform_down(|node| {
            let stage = node.downcast_ref::<AggregateExec>();
            let Some(stage) = stage.filter(|stage| matches!(stage.mode(), AggregateMode::FinalPartitioned)) else {
                return Ok(Transformed::no(node));
            };
            let call = AggregateExprBuilder::new(Arc::clone(&function), vec![expr(argument)])
                .schema(Arc::clone(&input))
                .order_by(vec![order.clone()])
                .with_ignore_nulls(ignore_nulls)
                .alias(stage.aggr_expr()[0].name())
                .build()?;
            Ok(Transformed::yes(Arc::new(stage.with_new_aggr_exprs(vec![Arc::new(call)])) as _))
        });
        plan.unwrap().data
    };

    assert_eq!(
        native_shape(final_stage(first_value_udaf(), "m00", false, false)),
        "m01 ASC NULLS LAST: FirstValue(m00)"
    );
    for (stage, blocker) in [
        (final_stage(first_value_udaf(), "m00", true, false), "OrderBy"),
        (final_stage(first_value_udaf(), "m00", false, true), "IgnoreNulls"),
        (final_stage(last_value_udaf(), "m00", false, false), "UnsupportedFunction"),
        (final_stage(first_value_udaf(), "m01", false, false), "the stages differ in aggregate arguments"),
    ] {
        let result = lower_physical_plan_to_native(stage, &ParquetReadStrategyConfig::default()).unwrap();
        assert_distributed_aggregate_rejection(&result, CapabilityReason::NativeDistributedAggregateUnsupported);
        let outcome = format!("{:?}", result.report.outcomes());
        assert!(outcome.contains(blocker), "expected {blocker} in {outcome}");
    }
}
