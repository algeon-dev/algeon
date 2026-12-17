//! Whether an input piece's group keys repeat often enough to aggregate it before partitioning.

use cudf::{DuplicateKeepOption, frame::dataframe::DropDuplicatesOptions};
use query_runtime::observability::{
    RuntimeOperatorStageGuard, RuntimeOperatorStageIdentity, RuntimeOperatorStageKind, stage_context_from_execution,
};

use super::AggregateTarget;
use crate::exec::bounded::{
    BoundedExecutionAttempt, ExecutionBudgetToken, ResidentGpuFrame, Result, attach_budget_token_failure_facts,
    cudf_query_error, execution_budget_token_for_boundary,
};

/// Blocks of one sample. Several blocks keep one run of equal keys, or one stretch of a file
/// without repeats, from deciding for the whole piece.
const SAMPLE_BLOCKS: usize = 8;
/// Rows of one block. A block is contiguous, so repeats that sit near each other, as in a file
/// ordered by a key, show up in the sample as they do in the piece.
const SAMPLE_BLOCK_ROWS: usize = 1 << 17;

/// Counts the distinct group keys of a sample of `rows` and returns whether they are at most half
/// of the sampled rows. Aggregating the piece first then at least halves what its hash partition
/// and slices copy. The cost is bounded by the sample, not by the piece.
pub(super) fn sample_shows_reduction(
    execution: &BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    rows: &ResidentGpuFrame,
) -> Result<bool> {
    let blocks = sample_blocks(rows.frame.num_rows());
    let sample_rows = blocks.iter().map(|(_, len)| *len as u64).sum::<u64>();
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        "aggregate_key_sample",
        "query_engine.bounded.aggregate.key_sample.budget_token",
        "failed to create aggregate key sample budget token",
    )?;
    let (observation, plan_execution_id, parent_span_id) = stage_context_from_execution(execution.context());
    let stage = RuntimeOperatorStageGuard::start(
        observation,
        plan_execution_id,
        parent_span_id,
        RuntimeOperatorStageKind::ExactCardinalityProbe,
        RuntimeOperatorStageIdentity::new()
            .with_node_id(target.node_id.to_string())
            .with_strategy_label("aggregate_key_sample")
            .with_input_rows(sample_rows),
    );
    match count_distinct_keys(&token, rows, &target.input_key_columns, &blocks) {
        Ok(distinct) => {
            stage.finish(Some(distinct), None);
            Ok(distinct.saturating_mul(2) <= sample_rows)
        },
        Err(error) => {
            let error = attach_budget_token_failure_facts(error, &token)
                .with_fact_if_absent("node_id", target.node_id)
                .with_fact_if_absent("sample_rows", sample_rows);
            stage.fail(&error);
            Err(error)
        },
    }
}

/// `(start, len)` of each sampled block: the whole piece when it is no larger than the sample,
/// otherwise equal blocks spread from its first row to its last.
fn sample_blocks(rows: usize) -> Vec<(usize, usize)> {
    if rows <= SAMPLE_BLOCKS * SAMPLE_BLOCK_ROWS {
        return vec![(0, rows)];
    }
    let last_start = rows - SAMPLE_BLOCK_ROWS;
    (0..SAMPLE_BLOCKS).map(|block| (last_start / (SAMPLE_BLOCKS - 1) * block, SAMPLE_BLOCK_ROWS)).collect()
}

fn count_distinct_keys(
    token: &ExecutionBudgetToken,
    rows: &ResidentGpuFrame,
    key_columns: &[String],
    blocks: &[(usize, usize)],
) -> Result<u64> {
    let key_columns = key_columns.iter().map(String::as_str).collect::<Vec<_>>();
    let failed = |operation: &'static str, error| {
        cudf_query_error(operation, "failed to count the distinct group keys of an aggregate input sample", error)
    };
    let keys = rows
        .frame
        .frame()
        .select(&key_columns)
        .map_err(|error| failed("query_engine.bounded.aggregate.key_sample.select", error))?;
    let sample = if let [(0, len)] = blocks
        && *len == keys.num_rows()
    {
        keys
    } else {
        let blocks = blocks
            .iter()
            .map(|&(start, len)| keys.on(token.exec()).slice(start, len))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|error| failed("query_engine.bounded.aggregate.key_sample.slice", error))?;
        blocks[0]
            .on(token.exec())
            .concat_many(&blocks[1..].iter().collect::<Vec<_>>())
            .map_err(|error| failed("query_engine.bounded.aggregate.key_sample.concat", error))?
    };
    let distinct = sample
        .on(token.exec())
        .drop_duplicates(
            DropDuplicatesOptions::builder().subset(&key_columns).keep(DuplicateKeepOption::KeepAny).build(),
        )
        .map_err(|error| failed("query_engine.bounded.aggregate.key_sample.distinct", error))?;
    Ok(distinct.num_rows() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_piece_is_sampled_in_blocks_from_its_first_row_to_its_last() {
        let sample = SAMPLE_BLOCKS * SAMPLE_BLOCK_ROWS;
        assert_eq!(sample_blocks(sample), [(0, sample)]);

        for rows in [sample + 1, 10 * sample + 12_345] {
            let blocks = sample_blocks(rows);
            assert_eq!(blocks.len(), SAMPLE_BLOCKS);
            assert_eq!(blocks[0].0, 0);
            assert!(blocks.windows(2).all(|pair| pair[0].0 + pair[0].1 <= pair[1].0), "blocks do not overlap");
            let (start, len) = blocks[SAMPLE_BLOCKS - 1];
            assert!(start + len <= rows && rows - (start + len) < SAMPLE_BLOCKS);
        }
    }
}
