//! Aggregates that need every row of a group at once.
//!
//! A percentile, a collected list or string, an exact DISTINCT count and a floating statistical
//! aggregate have no partial state that merges with another one through the aggregate itself. Their
//! input is joined into one frame first. When that frame is larger than one aggregate partition it
//! is cut by the group keys, and each partition is aggregated alone, because it holds every row of
//! its groups. Grouping sets are the exception: a set that rolls a key up gathers its groups from
//! several partitions.
//!
//! GPU-native floating statistical aggregates over resident frames avoid the joined input. Their
//! moment states merge through a kernel of their own.

use arrow::datatypes::SchemaRef as ArrowSchemaRef;
use query_planning::naming::unique_name_with_suffix_from;

use super::{
    AggregateNode, BoundedExecutionAttempt, CudfSortOptions, GpuDataFrame, NodeId, ResidentFrameStreamPayload,
    ResidentGpuFrame, Result, aggregate_frame_in_one_stage, aggregate_spec_requires_whole_input, budgeted_value,
    cudf_query_error, execute_bounded_union, execute_compiled_bounded_aggregate_from_empty_input,
    execute_compiled_bounded_aggregate_from_frame, execution_budget_token_for_boundary,
    hash_partition::{concatenate_rows, hash_partition_rows},
    lower_aggregate_spec_keys, observe_device_memory_bytes, run_budgeted,
};
use crate::exec::{
    bounded::compiled::CompiledGpuResource,
    operators::{
        execute_gpu_native_statistical_final_merge_with_budget,
        execute_gpu_native_statistical_partial_aggregate_with_budget,
    },
};

/// Joins `frames` and aggregates them as one input.
pub(super) fn aggregate_whole_input(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
    frames: Vec<ResidentGpuFrame>,
    preserve_output_stream: bool,
) -> Result<CompiledGpuResource> {
    if frames.is_empty() {
        return execute_compiled_bounded_aggregate_from_empty_input(
            execution,
            node_id,
            aggregate,
            input_schema,
            output_schema,
        )
        .map(CompiledGpuResource::new);
    }
    let input = execute_bounded_union(execution, node_id, frames)?;
    execute_compiled_bounded_aggregate_from_frame(
        execution,
        node_id,
        aggregate,
        input_schema,
        output_schema,
        input,
        preserve_output_stream,
    )
}

/// Whether a partition cut by the group keys can be aggregated alone although the aggregate needs
/// every row of a group.
pub(super) fn aggregates_by_partition(aggregate: &AggregateNode) -> bool {
    aggregate_spec_requires_whole_input(&aggregate.spec) && aggregate.spec.grouping_sets.is_none()
}

/// Cuts `input` by its group keys, aggregates each partition and concatenates the outputs in
/// partition order.
pub(super) fn aggregate_frame_by_partition(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
    input: ResidentGpuFrame,
    partition_count: usize,
) -> Result<ResidentGpuFrame> {
    let key_columns = lower_aggregate_spec_keys(&aggregate.spec)?.key_columns;
    // libcudf does not fix the row order inside a hash partition.
    let row_order = aggregate.spec.aggr_exprs.iter().any(|expr| expr.function.is_order_sensitive()).then(|| {
        let names = input.frame.frame().column_names();
        unique_name_with_suffix_from("__algeon_native_aggregate_input_row", 0, |name| names.contains(&name))
    });
    let input = match &row_order {
        Some(column) => with_row_order(execution, node_id, input, column)?,
        None => input,
    };
    let partitions = hash_partition_rows(
        execution,
        node_id,
        "compiled_aggregate_hash_partition",
        input,
        &key_columns,
        partition_count,
    )?;
    let outputs = partitions
        .into_iter()
        .map(|partition| {
            let rows = match &row_order {
                Some(column) => restore_row_order(execution, node_id, partition.frame, column)?,
                None => partition.frame,
            };
            aggregate_frame_in_one_stage(execution, node_id, aggregate, input_schema, output_schema, rows.frame)
                .map(|output| output.frame)
                .map_err(|error| error.with_fact_if_absent("partition", partition.partition))
        })
        .collect::<Result<Vec<_>>>()?;
    concatenate_rows(execution, node_id, "compiled_aggregate_output_concat", &outputs)
}

/// Adds the position of each row to `input` as the column `column`.
fn with_row_order(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    input: ResidentGpuFrame,
    column: &str,
) -> Result<ResidentGpuFrame> {
    const OPERATION: &str = "query_engine.bounded.aggregate.row_order";
    run_budgeted(execution, node_id, "compiled_aggregate_row_order", input.frame, |_, input, token, metrics| {
        let frame = input.into_frame();
        let positions = token
            .run("dataframe::row_positions", |exec| frame.on(exec).row_positions())
            .map_err(|error| cudf_query_error(OPERATION, "failed to number aggregate input rows", error))?;
        frame
            .with_column(column, budgeted_value(positions, metrics, OPERATION))
            .map(GpuDataFrame::new)
            .map_err(|error| cudf_query_error(OPERATION, "failed to add aggregate row positions", error))
    })
}

/// Puts the rows of one partition back in the order [`with_row_order`] recorded in `column`, and
/// removes that column.
fn restore_row_order(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    rows: ResidentGpuFrame,
    column: &str,
) -> Result<ResidentGpuFrame> {
    const OPERATION: &str = "query_engine.bounded.aggregate.restore_row_order";
    run_budgeted(execution, node_id, "compiled_aggregate_restore_row_order", rows.frame, |_, rows, token, metrics| {
        let frame = rows.into_frame();
        let sorted = token
            .run("dataframe::sort_values", |exec| frame.on(exec).sort_values([column], CudfSortOptions::new()))
            .map_err(|error| cudf_query_error(OPERATION, "failed to restore aggregate row order", error))?;
        budgeted_value(sorted, metrics, OPERATION)
            .without_columns([column])
            .map(GpuDataFrame::new)
            .map_err(|error| cudf_query_error(OPERATION, "failed to remove aggregate row positions", error))
    })
}

/// Computes one moment state per frame and merges them in one step. Every state is resident until
/// the stream ends.
pub(super) fn aggregate_statistical_partials(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
    inputs: &mut ResidentFrameStreamPayload,
) -> Result<ResidentGpuFrame> {
    let mut states = Vec::with_capacity(inputs.len());
    while let Some(input) = inputs.next_frame(execution) {
        states.push(statistical_partial(execution, node_id, aggregate, input_schema, input?)?);
    }
    if states.is_empty() {
        return execute_compiled_bounded_aggregate_from_empty_input(
            execution,
            node_id,
            aggregate,
            input_schema,
            output_schema,
        );
    }
    let states = execute_bounded_union(execution, node_id, states)?;
    run_budgeted(
        execution,
        node_id,
        "compiled_statistical_aggregate_final_merge",
        states.frame,
        |context, states, token, metrics| {
            execute_gpu_native_statistical_final_merge_with_budget(
                context,
                Some(node_id),
                states.into_frame(),
                &aggregate.spec,
                input_schema,
                output_schema,
                token,
                metrics,
            )
        },
    )
}

fn statistical_partial(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    input: ResidentGpuFrame,
) -> Result<ResidentGpuFrame> {
    let input_rows = input.frame.num_rows() as u64;
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        "compiled_statistical_aggregate_partial_state_work",
        "query_engine.bounded.aggregate.statistical_partial.budget_token",
        "failed to create bounded native statistical partial aggregate budget token",
    )?;
    let state = execute_gpu_native_statistical_partial_aggregate_with_budget(
        execution.context(),
        Some(node_id),
        input.frame.into_frame(),
        &aggregate.spec,
        input_schema,
        &token,
        execution.metrics(),
    )?;
    let state_bytes = observe_device_memory_bytes(&state, execution.metrics())?;
    execution.metrics().record_partial_aggregate(input_rows, state.num_rows() as u64, state_bytes);
    Ok(ResidentGpuFrame::with_device_bytes(state, state_bytes))
}
