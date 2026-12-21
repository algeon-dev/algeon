use query_planning::dynamic_filter::DynamicFilterConsumer;

use super::{
    BoundedExecutionAttempt, BoundedJoinLeafLocalParquetSourceStream, BoundedJoinLeafSourceStreamStage,
    ResidentGpuFrame, Result,
};
use crate::exec::bounded::{execute_bounded_projection, run_budgeted, union_branch_with_output_names};

/// Runs the stream's post-decode filter and projection stages on `input` in order on the
/// calling thread, each under a budget token labeled `join_source_filter` or
/// `join_source_projection`.
///
/// Consumes `input`; an error drops it with any intermediate frame. After a dynamic-filter
/// stage the chunk's rows before and after are recorded.
pub(super) fn apply_join_leaf_source_stream_stages(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    mut input: ResidentGpuFrame,
) -> Result<ResidentGpuFrame> {
    for stage in &stream.stages {
        input = match stage {
            BoundedJoinLeafSourceStreamStage::Filter { node_id, node, dynamic_filter } => {
                let rows_before = input.frame.num_rows() as u64;
                let output = run_budgeted(
                    execution,
                    *node_id,
                    "join_source_filter",
                    input.frame,
                    |context, input, token, metrics| node.execute(context, input, token, metrics),
                )?;
                // Both route kinds were counted as applied when the stage was
                // installed; each chunk adds only its row evidence.
                if let Some(dynamic_filter) = dynamic_filter {
                    let rows_after = Some(output.frame.num_rows() as u64);
                    let metrics = execution.metrics();
                    match dynamic_filter.route.consumer {
                        DynamicFilterConsumer::LocalParquetSource { .. } => metrics
                            .record_dynamic_filter_source_post_decode_stage(
                                &dynamic_filter.route,
                                &dynamic_filter.filter,
                                Some(rows_before),
                                rows_after,
                            ),
                        DynamicFilterConsumer::Filter { .. } | DynamicFilterConsumer::HashJoinProbe { .. } => metrics
                            .record_dynamic_filter_post_decode_rows(
                                &dynamic_filter.route,
                                &dynamic_filter.filter,
                                Some(rows_before),
                                rows_after,
                            ),
                    }
                }
                Ok(output)
            },
            BoundedJoinLeafSourceStreamStage::Projection { node_id, node } => {
                execute_bounded_projection(execution, *node_id, "join_source_projection", node, input)
            },
            BoundedJoinLeafSourceStreamStage::Rename { node_id, output_schema } => {
                union_branch_with_output_names(*node_id, input, output_schema)
            },
        }?;
    }
    Ok(input)
}
