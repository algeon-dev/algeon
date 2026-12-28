//! Bounded aggregates of the compiled pipeline.
//!
//! `stream.rs` takes an input that arrives in pieces, and
//! `execute_compiled_bounded_aggregate_from_frame` takes one resident frame. Both lead to one of
//! these:
//!
//! - `accumulation.rs` for every aggregate whose partial states merge. Input slices, partial
//!   states and merged states wait as batches of the attempt, and `source.rs` feeds it from a
//!   Parquet leaf across execution lanes.
//! - `whole_input.rs` for an aggregate that needs every row of a group at once.
//! - One kernel call over a frame that fits one aggregate partition.
//!
//! `hash_partition.rs` cuts rows and states into partitions, `final_merge.rs` holds the kernels
//! that merge and finalize partial states, and `sizing.rs` bounds the size of a partial state.
//!
//! No step here reserves memory. The attempt's device budget is a batching input that sizes
//! batches, partitions and fan-in, and the query allocator enforces the grant when a step
//! allocates. Admission terms (attempt, grant) are defined in
//! `website/docs/design/memory-and-query-lifetime.mdx#from-capability-validation-to-admission`.

use arrow::datatypes::{DataType as ArrowDataType, SchemaRef as ArrowSchemaRef};
use query_planning::pipeline::AggregateInputHints;
use query_runtime::observability::{
    RuntimeObservationRecordClass, RuntimeOperatorStageGuard, RuntimeOperatorStageIdentity, RuntimeOperatorStageKind,
    RuntimePlanNodeId, RuntimeTaskId, RuntimeTopologyRecord, TaskDefinitionRow, stage_context_from_execution,
};

use super::{
    AggregateFunction, AggregateNode, AggregateSpec, AvgStateAliases, BoundedExecutionAttempt,
    BoundedJoinLeafLocalParquetSourceStream, BoundedPartitionTargetPolicy, BoundedSourceBatchingPolicy,
    CudfSortOptions, Exec, ExecutionContext, Expr, Field, GpuDataFrame, LimitNode, MemoryControlPolicy, NodeId,
    ProjectionNode, QueryError, QueryErrorCode, ResidentGpuFrame, Result, SortNode, SourceChunk, SourceChunkBatch,
    SourceChunkPlanningPolicy, aggregate_spec_has_avg, aggregate_spec_requires_whole_input,
    attach_budget_token_failure_facts, budgeted_value, cast_count_output_columns_with_budget,
    compiled::{CompiledGpuResource, ResidentFrameStreamPayload},
    cudf_query_error, execute_aggregate_with_budget_for_node, execute_bounded_unary, execute_bounded_union,
    execute_datafusion_exact_host_aggregate_batch, execute_global_aggregate_with_budget,
    execute_groupby_aggregate_with_budget_observed, execution_budget_token_for_boundary,
    final_global_aggregate_state_output_schema, finalize_avg_output_columns_with_budget,
    global_valid_count_state_alias, lower_aggregate_spec_keys, lower_column_expr, lower_final_aggregate_spec,
    lower_named_column_expr, materialize_datafusion_exact_host_aggregate_input, observe_device_memory_bytes,
    partial_global_aggregate_output_schema, prepare_aggregate_input_frame,
    prepare_datafusion_exact_host_aggregate_input_frame, record_batch_memory_size, run_budgeted,
    should_execute_datafusion_exact_floating_statistical_aggregate, upload_datafusion_exact_host_aggregate_output,
    validate_aggregate_output_names,
};
use crate::exec::operators::final_global_aggregate_spec;

mod accumulation;
mod final_merge;
mod final_merge_policy;
mod hash_partition;
mod plan;
pub(crate) mod sizing;
mod source;
mod stream;
mod whole_input;

use accumulation::{AggregateAccumulation, AggregateTarget, InputShare};
pub(super) use final_merge::reduce_merge_fan_in;
use hash_partition::aggregate_partition_count;
pub(super) use plan::{BoundedUnaryStage, SourceAggregateTopK};
pub(in crate::exec::bounded) use stream::{
    execute_compiled_bounded_aggregate_from_source_stream, execute_compiled_bounded_aggregate_from_source_streams,
    execute_compiled_bounded_aggregate_from_stream,
};
use whole_input::{aggregate_frame_by_partition, aggregates_by_partition};

use crate::materialization_sizing::{PartialAggregateShape, partial_aggregate_upper_bound_bytes};

/// Caps the row groups per source chunk for grouped aggregates over a string key when stages sit
/// between the source and the aggregate. The byte target derived from the grant is left unchanged,
/// and the cap is recorded as the planning reason
/// `source_adjacent_grouped_aggregate_downstream_cap`.
pub(in crate::exec::bounded) fn apply_source_adjacent_aggregate_chunk_caps(
    mut policy: SourceChunkPlanningPolicy,
    hints: AggregateInputHints,
) -> SourceChunkPlanningPolicy {
    let batching_policy = BoundedSourceBatchingPolicy::default();
    if hints.grouped_string_key {
        policy.max_row_groups_per_chunk = policy
            .max_row_groups_per_chunk
            .min(batching_policy.source_adjacent_grouped_aggregate_max_operator_row_groups());
        policy.mark_downstream_cap("source_adjacent_grouped_aggregate_downstream_cap");
    }
    policy
}

/// Aggregates one resident frame.
///
/// A grouped input larger than one aggregate partition is cut by its group keys: through the
/// accumulation when its partial states merge, otherwise as whole partitions. Anything else runs
/// in one stage. `preserve_output_stream` allows an accumulated output to stay a stream of one
/// frame per partition.
pub(in crate::exec::bounded) fn execute_compiled_bounded_aggregate_from_frame(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
    input: ResidentGpuFrame,
    preserve_output_stream: bool,
) -> Result<CompiledGpuResource> {
    let spec = &aggregate.spec;
    let partition_count = if spec.group_exprs.is_empty()
        || should_execute_datafusion_exact_floating_statistical_aggregate(execution.context(), spec)
    {
        1
    } else {
        aggregate_partition_count(execution.context(), input.device_bytes())
    };
    if partition_count > 1 && !aggregate_spec_requires_whole_input(spec) {
        let target = AggregateTarget::new(node_id, aggregate, input_schema, output_schema)?;
        let mut accumulation = AggregateAccumulation::new(execution, &target)?;
        accumulation.push_frame(execution, input, InputShare { part: 1, whole: 1 })?;
        return accumulation.finish(execution, None, preserve_output_stream);
    }
    let output = if partition_count > 1 && aggregates_by_partition(aggregate) {
        aggregate_frame_by_partition(execution, node_id, aggregate, input_schema, output_schema, input, partition_count)
    } else {
        aggregate_frame_in_one_stage(execution, node_id, aggregate, input_schema, output_schema, input.frame)
    };
    output.map(CompiledGpuResource::new)
}

/// Runs the aggregate over the whole frame at once: on the host for a floating statistical
/// aggregate in DataFusion-exact mode, otherwise under a budget token for `compiled_aggregate`.
fn aggregate_frame_in_one_stage(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
    input: GpuDataFrame,
) -> Result<ResidentGpuFrame> {
    if should_execute_datafusion_exact_floating_statistical_aggregate(execution.context(), &aggregate.spec) {
        return execute_compiled_bounded_exact_host_aggregate_from_frame(
            execution,
            node_id,
            aggregate,
            input_schema,
            output_schema,
            input,
        );
    }
    run_budgeted(execution, node_id, "compiled_aggregate", input, |context, input, token, metrics| {
        execute_aggregate_with_budget_for_node(
            context,
            Some(node_id),
            aggregate,
            input_schema,
            input,
            output_schema,
            token,
            metrics,
        )
    })
}

/// DataFusion-exact floating statistical aggregate. The prepared device input is copied to a host
/// Arrow batch, accumulated on the host in DataFusion's order, and the result is uploaded again.
/// The device input is consumed by the copy.
fn execute_compiled_bounded_exact_host_aggregate_from_frame(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
    input: GpuDataFrame,
) -> Result<ResidentGpuFrame> {
    let stage = "compiled_exact_host_welford_aggregate";
    let token = match execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        stage,
        "query_engine.bounded.aggregate.exact_host_welford.budget_token",
        "failed to create bounded exact host-Welford aggregate budget token",
    ) {
        Ok(token) => token,
        Err(error) => {
            return Err(error.with_fact_if_absent("node_id", node_id));
        },
    };

    let (prepared, spec, prepared_input_schema) = match prepare_aggregate_input_frame(
        execution.context(),
        input.into_frame(),
        input_schema,
        &aggregate.spec,
        Some(&token),
        execution.metrics(),
    ) {
        Ok(prepared) => prepared,
        Err(error) => {
            return Err(error.with_fact_if_absent("node_id", node_id));
        },
    };
    let prepared = GpuDataFrame::new(prepared);
    let (exact_input, exact_input_schema) = match prepare_datafusion_exact_host_aggregate_input_frame(
        execution.context(),
        prepared,
        &prepared_input_schema,
        execution.metrics(),
    ) {
        Ok(input) => input,
        Err(error) => {
            return Err(error.with_fact_if_absent("node_id", node_id));
        },
    };
    observe_device_memory_bytes(&exact_input, execution.metrics())
        .map_err(|error| error.with_fact_if_absent("node_id", node_id))?;
    let batch =
        match materialize_datafusion_exact_host_aggregate_input(execution.context(), exact_input, exact_input_schema) {
            Ok(batch) => batch,
            Err(error) => {
                return Err(error.with_fact_if_absent("node_id", node_id));
            },
        };

    let output_batch = execute_datafusion_exact_host_aggregate_batch(
        Some(node_id),
        &spec,
        &batch,
        output_schema,
        execution.metrics(),
        None,
    )?;
    let _ = record_batch_memory_size(&output_batch);
    let frame = match upload_datafusion_exact_host_aggregate_output(execution.context(), &output_batch)
        .map(GpuDataFrame::new)
    {
        Ok(frame) => frame,
        Err(error) => {
            return Err(error.with_fact_if_absent("node_id", node_id));
        },
    };
    let output_bytes = match observe_device_memory_bytes(&frame, execution.metrics()) {
        Ok(bytes) => bytes,
        Err(error) => {
            return Err(error.with_fact_if_absent("node_id", node_id));
        },
    };
    Ok(ResidentGpuFrame::with_device_bytes(frame, output_bytes))
}

/// Aggregates zero rows: a zero-row frame in the input schema goes through the single-stage path,
/// so a global aggregate returns its identity row and grouping sets their grand-total row.
fn execute_compiled_bounded_aggregate_from_empty_input(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
) -> Result<ResidentGpuFrame> {
    let input = execution.context().runtime()?.empty_dataframe_from_arrow_schema(input_schema).map_err(|error| {
        cudf_query_error(
            "query_engine.bounded.aggregate.empty_input",
            "failed to build zero-row aggregate input",
            error,
        )
        .with_fact("node_id", node_id)
    })?;
    aggregate_frame_in_one_stage(execution, node_id, aggregate, input_schema, output_schema, GpuDataFrame::new(input))
}

/// Correlates source-owned partial kernels with the chunk attempt and lane
/// whose stream executes them, without adding a second observation schema.
pub(in crate::exec::bounded) fn start_aggregate_chunk_stage(
    execution: &BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    chunk_index: usize,
    attempt: usize,
    input_rows: u64,
) -> RuntimeOperatorStageGuard {
    let (observation, plan_execution_id, parent_span_id) = stage_context_from_execution(execution.context());
    let fork =
        execution.context().attempt_claimed_fork_index().map_or_else(|| "root".to_string(), |fork| fork.to_string());
    let task_id = RuntimeTaskId::new(format!("aggregate.{node_id}.chunk{chunk_index}.fork{fork}",));
    if let Some(plan_execution_id) = &plan_execution_id {
        observation.record_topology(RuntimeObservationRecordClass::TaskDefinition, || {
            RuntimeTopologyRecord::TaskDefinition(TaskDefinitionRow {
                plan_execution_id: plan_execution_id.clone(),
                task_id: task_id.clone(),
                plan_node_id: Some(RuntimePlanNodeId::new(node_id.to_string())),
                task_kind: "aggregate_chunk".to_string(),
            })
        });
    }
    RuntimeOperatorStageGuard::start(
        observation,
        plan_execution_id,
        parent_span_id,
        RuntimeOperatorStageKind::PartialAggregate,
        RuntimeOperatorStageIdentity::new()
            .with_node_id(node_id.to_string())
            .with_task_id(task_id)
            .with_chunk_index(chunk_index)
            .with_attempt(attempt as u32)
            .with_input_rows(input_rows),
    )
}

#[cfg(test)]
mod tests {
    use query_planning::execution_contracts::SourceChunkPlanningMode;

    use super::*;

    fn throughput_like_policy() -> SourceChunkPlanningPolicy {
        let mut policy = SourceChunkPlanningPolicy::new(Some(32 * 1024 * 1024 * 1024), 1024);
        // Mirror ParquetThroughput widening without needing a real source.
        policy.max_row_groups_per_chunk = 1024;
        policy.mark_downstream_cap("parquet_throughput_admitted");
        let _ = SourceChunkPlanningMode::ParquetThroughput;
        policy
    }

    #[test]
    fn string_key_row_group_cap_preserves_grant_derived_byte_target() {
        let policy = apply_source_adjacent_aggregate_chunk_caps(
            throughput_like_policy(),
            AggregateInputHints { adjacent_stages: true, grouped_string_key: true },
        );

        assert_eq!(
            policy.max_row_groups_per_chunk,
            BoundedSourceBatchingPolicy::DEFAULT_SOURCE_ADJACENT_GROUPED_AGGREGATE_MAX_OPERATOR_ROW_GROUPS
        );
        assert_eq!(policy.max_source_chunk_bytes, Some(32 * 1024 * 1024 * 1024));
        assert_eq!(policy.source_chunk_planning_reason(), "source_adjacent_grouped_aggregate_downstream_cap");
    }
}
