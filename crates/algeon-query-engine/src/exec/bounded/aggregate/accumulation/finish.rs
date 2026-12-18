//! Output of an accumulation from its merged states.
//!
//! A group lives in one state partition, so each merged state is finalized alone and the output is
//! their concatenation in partition order. For the same reason a row outside its own partition's
//! top `k` cannot be in the output's top `k`, and a later top-k lets each partition drop such rows
//! before the concatenation.

use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use query_planning::{
    capability::{AggregateExecutionStage, aggregate_strategy_capability_decision},
    expr::{SortExpr, SortSpec, alias_wrapped_column},
};
use query_runtime::{
    observability::{
        RuntimeOperatorStageGuard, RuntimeOperatorStageIdentity, RuntimeOperatorStageKind, stage_context_from_execution,
    },
    runtime::StoredBatch,
};

use super::{
    AggregateTarget,
    states::{MergeFacts, MergedStates},
};
use crate::exec::{
    bounded::{
        BoundedExecutionAttempt, BoundedUnaryStage, Expr, LimitNode, ResidentGpuFrame, Result, SortNode,
        aggregate::{SourceAggregateTopK, final_merge::finalize_merged_state, hash_partition::concatenate_rows},
        compiled::{CompiledGpuResource, GroupKeyState, ResidentFrameStreamPayload, ResidentFrameStreamSource},
        execute_final_sort_node_with_retry, lower_column_expr, topk_candidate_rows,
    },
    operators::record_grouped_aggregate_strategy_decision,
    retry::run_step,
};

/// Finalizes `merged` into one frame, or into a stream of one frame per partition when
/// `preserve_output_stream` is set and no top-k prunes the partitions.
pub(super) fn finish_merged_states(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &Arc<AggregateTarget>,
    merged: MergedStates,
    topk: Option<&SourceAggregateTopK<'_>>,
    preserve_output_stream: bool,
) -> Result<CompiledGpuResource> {
    let MergedStates { partition_count, partitions, facts } = merged;
    let non_empty_partition_count = partitions.len();
    if facts.partials > 1 {
        execution.metrics().record_final_merge_attempt(facts.max_fan_in);
        execution.metrics().record_final_merge_level();
    }
    let topk = topk.map(|topk| PartitionTopK::of(target, topk)).transpose()?.flatten();
    let state_rows = partitions.iter().map(|(_, state)| state.num_rows() as u64).sum::<u64>();
    let streamed = preserve_output_stream && topk.is_none();

    if streamed {
        let record = MergeRecord { partition_count, non_empty_partition_count, streamed, facts };
        record.write(execution, target, state_rows, None, facts.merge_time);
        let retained_bytes = partitions.iter().map(|(_, state)| state.device_bytes()).sum();
        let stream = MergedStateStream {
            target: Arc::clone(target),
            states: partitions.into_iter().map(|(_, state)| Arc::new(state)).collect(),
        };
        return Ok(CompiledGpuResource::frame_stream_payload(ResidentFrameStreamPayload::from_producer(
            // The states are not finalized yet, so only the allocator's cap bounds an output frame.
            Some(execution.device_budget_bytes()),
            Some(retained_bytes),
            state_rows,
            target.output_schema.fields().len(),
            Box::new(stream),
        )));
    }

    let timer = Instant::now();
    let mut pruned = PrunedRows::default();
    let mut outputs = Vec::with_capacity(non_empty_partition_count);
    for (partition, state) in partitions {
        let output = finalize_stored_state(execution, target, &state)?;
        // The state leaves the store before the top-k prune allocates.
        drop(state);
        outputs.push(match &topk {
            Some(topk) => topk.prune(execution, target, partition, output, &mut pruned)?,
            None => output,
        });
    }
    let output = if outputs.len() == 1 {
        outputs.remove(0)
    } else {
        let outputs = outputs.into_iter().map(|output| output.frame).collect::<Vec<_>>();
        run_step(execution, FINALIZE_STAGE, |execution| {
            concatenate_rows(execution, target.node_id, "partitioned_final_aggregate_output_concat", &outputs)
        })?
    };
    let record = MergeRecord { partition_count, non_empty_partition_count, streamed, facts };
    record.write(
        execution,
        target,
        output.frame.num_rows() as u64,
        topk.as_ref().map(|topk| (topk.keep_rows, pruned)),
        facts.merge_time + timer.elapsed(),
    );
    Ok(CompiledGpuResource::new(output))
}

/// Operation of a wait between runs of a finalization step.
const FINALIZE_STAGE: &str = "query_engine.exec.bounded.aggregate_finalize_step";

/// The output rows of one stored merged state, finalized in one step under a pin. The state stays
/// stored until the caller drops its handle.
fn finalize_stored_state(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    state: &StoredBatch,
) -> Result<ResidentGpuFrame> {
    run_step(execution, FINALIZE_STAGE, |execution| {
        let pin = state.pin(execution.metrics())?;
        finalize_merged_state(execution, target, pin.frame().clone())
    })
}

/// Finalizes one merged state per pull. Aliases share the states, and a state leaves the batch
/// store when the last alias that still holds it lets go.
struct MergedStateStream {
    target: Arc<AggregateTarget>,
    states: VecDeque<Arc<StoredBatch>>,
}

impl ResidentFrameStreamSource for MergedStateStream {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        let state = self.states.front()?;
        let output = execution
            .context()
            .check_cancellation("query_engine.aggregate.final_partition")
            .and_then(|()| finalize_stored_state(execution, &self.target, state))
            .map_err(|error| error.with_fact_if_absent("node_id", self.target.node_id));
        if output.is_ok() {
            self.states.pop_front();
        }
        Some(output)
    }

    fn release(&mut self, _execution: &mut BoundedExecutionAttempt<'_>) {
        self.states.clear();
    }

    fn alias(&self) -> Option<Box<dyn ResidentFrameStreamSource>> {
        Some(Box::new(Self { target: Arc::clone(&self.target), states: self.states.clone() }))
    }

    /// The merge groups by the output's key names, so the merged states already carry every
    /// distinct key. Only their aggregate columns still change.
    fn complete_group_key_state(&self) -> Option<GroupKeyState<'_>> {
        Some(GroupKeyState::Stored(self.states.iter().map(|state| &**state).collect()))
    }
}

/// A later sort and limit, rewritten to the aggregate's output columns.
struct PartitionTopK<'a> {
    sort: SortNode,
    limit: &'a LimitNode,
    keep_rows: usize,
}

#[derive(Debug, Clone, Copy, Default)]
struct PrunedRows {
    partitions: usize,
    input_rows: u64,
    output_rows: u64,
}

impl<'a> PartitionTopK<'a> {
    /// `None` when no partition can be pruned: a global aggregate has one row, a limit with an
    /// offset is left to the final sort, and a sort key that a projection computes is no column of
    /// the aggregate.
    fn of(target: &AggregateTarget, topk: &SourceAggregateTopK<'a>) -> Result<Option<Self>> {
        let (_, limit) = topk.limit;
        if target.is_global() || limit.spec.skip != 0 {
            return Ok(None);
        }
        let mut expressions = Vec::with_capacity(topk.sort.spec.expressions.len());
        for sort in &topk.sort.spec.expressions {
            let column = lower_column_expr(&sort.expr, "query_engine.final_merge.topk_sort")?;
            let column = topk.post_aggregate_stages.iter().rev().try_fold(column, |column, stage| {
                let BoundedUnaryStage::Projection { node } = stage;
                let output = node.outputs.iter().find(|output| *output.field.name() == column)?;
                alias_wrapped_column(&output.expr).map(|column| column.name().to_string())
            });
            let Some(column) = column.filter(|column| target.output_schema.field_with_name(column).is_ok()) else {
                return Ok(None);
            };
            expressions.push(SortExpr::new(Expr::column(column), sort.descending, sort.nulls_first));
        }
        let keep_rows = topk_candidate_rows(limit.spec)?;
        Ok((keep_rows > 0).then(|| Self {
            sort: SortNode { input: topk.sort.input, spec: SortSpec::new(expressions) },
            limit,
            keep_rows,
        }))
    }

    fn prune(
        &self,
        execution: &mut BoundedExecutionAttempt<'_>,
        target: &AggregateTarget,
        partition: usize,
        rows: ResidentGpuFrame,
        pruned: &mut PrunedRows,
    ) -> Result<ResidentGpuFrame> {
        let input_rows = rows.frame.num_rows() as u64;
        let (observation, plan_execution_id, parent_span_id) = stage_context_from_execution(execution.context());
        let stage = RuntimeOperatorStageGuard::start(
            observation,
            plan_execution_id,
            parent_span_id,
            RuntimeOperatorStageKind::PartitionLocalTopK,
            RuntimeOperatorStageIdentity::new()
                .with_node_id(target.node_id.to_string())
                .with_partition_index(partition)
                .with_input_rows(input_rows),
        );
        let kept =
            execute_final_sort_node_with_retry(execution, target.node_id, &self.sort, Some(self.limit), rows, None);
        match kept {
            Ok(kept) => {
                let output_rows = kept.frame.num_rows() as u64;
                stage.finish(Some(output_rows), None);
                pruned.partitions += 1;
                pruned.input_rows += input_rows;
                pruned.output_rows += output_rows;
                Ok(kept)
            },
            Err(error) => {
                stage.fail(&error);
                Err(error.with_fact_if_absent("partitioned_final_merge_topk_partition", partition))
            },
        }
    }
}

struct MergeRecord {
    partition_count: usize,
    non_empty_partition_count: usize,
    streamed: bool,
    facts: MergeFacts,
}

impl MergeRecord {
    /// Writes the final-merge strategy decision of a grouped aggregate. A global aggregate has no
    /// strategy to choose and writes none.
    fn write(
        self,
        execution: &BoundedExecutionAttempt<'_>,
        target: &AggregateTarget,
        output_rows: u64,
        topk: Option<(usize, PrunedRows)>,
        elapsed: Duration,
    ) {
        if target.is_global() {
            return;
        }
        let Self { partition_count, non_empty_partition_count, streamed, facts } = self;
        let (keep_rows, pruned) = topk.map_or((None, PrunedRows::default()), |(keep, pruned)| (Some(keep), pruned));
        let mut decision = aggregate_strategy_capability_decision(
            &target.aggregate.spec,
            target.input_schema.as_ref(),
            AggregateExecutionStage::FinalMerge,
        );
        decision.facts.extend([
            ("partitioned_merge_partition_count", partition_count.to_string()),
            ("partitioned_merge_non_empty_partition_count", non_empty_partition_count.to_string()),
            ("partitioned_merge_max_partition_fan_in", facts.max_fan_in.to_string()),
            ("partitioned_merge_partials", facts.partials.to_string()),
            ("partitioned_merge_folds", facts.folds.to_string()),
            ("partitioned_merge_max_pending_partials", facts.max_pending_partials.to_string()),
            ("partitioned_merge_streamed_finalization", streamed.to_string()),
            ("partitioned_merge_topk_pruned", keep_rows.is_some().to_string()),
            ("partitioned_merge_topk_keep_rows", keep_rows.map_or_else(|| "none".to_string(), |rows| rows.to_string())),
            ("partitioned_merge_topk_partition_count", pruned.partitions.to_string()),
            ("partitioned_merge_topk_input_rows", pruned.input_rows.to_string()),
            ("partitioned_merge_topk_output_rows", pruned.output_rows.to_string()),
        ]);
        record_grouped_aggregate_strategy_decision(
            execution.metrics(),
            Some(target.node_id.to_string()),
            AggregateExecutionStage::FinalMerge,
            facts.input_rows,
            output_rows,
            decision,
            Duration::ZERO,
            Duration::ZERO,
            elapsed,
            Duration::ZERO,
            elapsed,
            None,
        );
    }
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::{DataType, Field, Schema};
    use query_planning::{
        expr::{AggregateExpr, AggregateFunction, AggregateSpec, BinaryOp, LimitSpec, LiteralValue},
        plan::{PlanNode, ProjectionOutput, QueryPlanBuilder},
        source::{GpuResidentSource, SourceNode},
    };

    use super::*;

    /// The sort columns of the per-partition top-k of
    /// `SELECT tenant, <output> FROM t GROUP BY tenant ORDER BY <output> DESC LIMIT 3 OFFSET <skip>`
    /// over the aggregate outputs `tenant`, `hi_sum` and `n`, or `None` without one.
    fn pruning_sort_columns(output: ProjectionOutput, skip: usize) -> Option<Vec<String>> {
        let schema = |names: &[(&str, DataType)]| {
            let fields = names.iter().map(|(name, data_type)| Field::new(*name, data_type.clone(), true));
            Arc::new(Schema::new(fields.collect::<Vec<_>>()))
        };
        let input_schema = schema(&[("tenant", DataType::Utf8), ("hi", DataType::Int64)]);
        let output_schema = schema(&[("tenant", DataType::Utf8), ("hi_sum", DataType::Int64), ("n", DataType::Int64)]);
        let spec = AggregateSpec::new(
            vec![Expr::column("tenant")],
            vec![
                AggregateExpr::new(AggregateFunction::Sum, Expr::column("hi"), "hi_sum"),
                AggregateExpr::new(AggregateFunction::Count, Expr::column("hi"), "n"),
            ],
        );
        let order_by = SortExpr::new(Expr::column(output.field.name().clone()), true, false);
        let tenant = ProjectionOutput::new(Expr::column("tenant"), Field::new("tenant", DataType::Utf8, true));

        let mut builder = QueryPlanBuilder::new();
        let resident = GpuResidentSource::new("input", Arc::clone(&input_schema));
        let source = builder.add_source(SourceNode::GpuResident(resident));
        let aggregate_id = builder.add_aggregate(source, spec, Arc::clone(&output_schema)).expect("aggregate");
        let projection = builder.add_projection(aggregate_id, vec![tenant, output]).expect("projection");
        let sort = builder.add_sort(projection, SortSpec::new(vec![order_by])).expect("sort");
        let limit = builder.add_limit(sort, LimitSpec::new(skip, 3)).expect("limit");
        let plan = builder.finish_gpu_resident(limit).expect("plan");

        let kind = |id| &plan.node(id).expect("plan node").kind;
        let (
            PlanNode::Aggregate(aggregate),
            PlanNode::Projection(projection),
            PlanNode::Sort(sort),
            PlanNode::Limit(limit_node),
        ) = (kind(aggregate_id), kind(projection), kind(sort), kind(limit))
        else {
            panic!("the plan has the nodes it was built from");
        };
        let target =
            AggregateTarget::new(aggregate_id, aggregate, &input_schema, &output_schema).expect("aggregate target");
        let topk = SourceAggregateTopK {
            post_aggregate_stages: vec![BoundedUnaryStage::Projection { node: projection }],
            sort,
            limit: (limit, limit_node),
        };
        PartitionTopK::of(&target, &topk).expect("top-k of plain columns").map(|topk| {
            let columns = topk.sort.spec.expressions.iter();
            columns.map(|sort| lower_column_expr(&sort.expr, "test").expect("sort column")).collect()
        })
    }

    #[test]
    fn partitions_are_pruned_only_by_a_sort_key_that_renames_an_aggregate_output() {
        let renamed = || {
            ProjectionOutput::new(
                Expr::column("hi_sum").alias("hi_count"),
                Field::new("hi_count", DataType::Int64, true),
            )
        };
        assert_eq!(pruning_sort_columns(renamed(), 0), Some(vec!["hi_sum".to_string()]));
        assert_eq!(pruning_sort_columns(renamed(), 1), None);

        // `100.0 * hi_sum / n AS pct` exists only after the merge, so the partitions keep every
        // group and the sort over the projection selects the rows.
        let ratio = Expr::binary(
            Expr::binary(
                Expr::literal(LiteralValue::Float64(100.0)),
                BinaryOp::Multiply,
                Expr::cast(Expr::column("hi_sum"), DataType::Float64),
            ),
            BinaryOp::Divide,
            Expr::cast(Expr::column("n"), DataType::Float64),
        );
        let computed = ProjectionOutput::new(ratio.alias("pct"), Field::new("pct", DataType::Float64, true));
        assert_eq!(pruning_sort_columns(computed, 0), None);
    }
}
