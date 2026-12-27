//! Single read attempts of a join leaf batch or chunk on the calling thread.
//!
//! An attempt checks cancellation, records the source chunk attempt, decodes under a budget token
//! and observes the device bytes of the frame. The committing forms record the source commit once
//! the decode succeeds; a failed attempt records none. Sizing, read-ahead and the split retry
//! belong to the loops in `stream`.

use super::{
    BoundedExecutionAttempt, BoundedJoinLeafSourceStreamDynamicFilterStage, GpuDataFrame, LocalParquetSource, NodeId,
    Result, SourceChunk, SourceChunkBatch, attach_join_source_read_resource_facts, observe_device_memory_bytes,
    read_local_parquet_chunk_batch, read_local_parquet_chunk_with_reader_dynamic_filter_count,
    record_dynamic_filter_reader_predicate_batch_rows, record_dynamic_filter_reader_predicate_rows,
};
use crate::exec::source::observed_chunk_row_group_count;

/// One read of a batch that records the commit of all its chunks once the decode succeeds.
pub(super) fn read_join_leaf_source_batch_attempt(
    execution: &mut BoundedExecutionAttempt<'_>,
    source: &LocalParquetSource,
    batch: &SourceChunkBatch,
    reader_dynamic_filters: &[BoundedJoinLeafSourceStreamDynamicFilterStage],
) -> Result<(GpuDataFrame, u64)> {
    let output = read_join_leaf_source_batch_attempt_uncommitted(
        execution,
        source,
        batch,
        reader_dynamic_filters,
        "join_source_read",
    )?;
    execution.metrics().record_source_chunk_commit_count(batch.chunk_count() as u64, batch.row_group_count() as u64);
    Ok(output)
}

/// One read of a batch that leaves the commit to the caller: records an attempt per chunk, decodes
/// under a budget token labeled `budget_boundary`, and observes device bytes.
pub(super) fn read_join_leaf_source_batch_attempt_uncommitted(
    execution: &mut BoundedExecutionAttempt<'_>,
    source: &LocalParquetSource,
    batch: &SourceChunkBatch,
    reader_dynamic_filters: &[BoundedJoinLeafSourceStreamDynamicFilterStage],
    budget_boundary: &'static str,
) -> Result<(GpuDataFrame, u64)> {
    execution.context().check_cancellation("query_engine.exec.bounded.join_leaf_source_chunk_batch")?;
    for _chunk in &batch.chunks {
        execution.metrics().record_source_chunk_attempt();
    }
    let frame = read_local_parquet_chunk_batch(
        execution.context(),
        source,
        batch,
        execution.device_budget_bytes(),
        budget_boundary,
        reader_dynamic_filters.len(),
        execution.metrics(),
    )?;
    let observed_bytes = observe_device_memory_bytes(&frame, execution.metrics())?;
    record_dynamic_filter_reader_predicate_batch_rows(reader_dynamic_filters, batch, &frame, execution.metrics());
    Ok((frame, observed_bytes))
}

/// One read of a chunk that records the source chunk commit once the decode succeeds.
pub(super) fn read_join_leaf_source_chunk_attempt(
    execution: &mut BoundedExecutionAttempt<'_>,
    source: &LocalParquetSource,
    node_id: NodeId,
    chunk: &SourceChunk,
    reader_dynamic_filters: &[BoundedJoinLeafSourceStreamDynamicFilterStage],
    attempt: usize,
    max_attempts: usize,
) -> Result<(GpuDataFrame, u64)> {
    let output = read_join_leaf_source_chunk_attempt_uncommitted(
        execution,
        source,
        node_id,
        chunk,
        reader_dynamic_filters,
        attempt,
        max_attempts,
        "join_source_read",
    )?;
    execution.metrics().record_source_chunk_commit(committed_join_source_chunk_row_groups(chunk));
    Ok(output)
}

/// One read of a chunk that leaves the commit to the caller.
///
/// Checks cancellation, records an attempt, reads the chunk under a budget token labeled
/// `budget_boundary`, and observes device bytes. A read error gains the join-source-read
/// resource facts for `attempt` of `max_attempts`.
#[expect(clippy::too_many_arguments, reason = "source retry preserves caller-owned commitment and budget boundary")]
pub(super) fn read_join_leaf_source_chunk_attempt_uncommitted(
    execution: &mut BoundedExecutionAttempt<'_>,
    source: &LocalParquetSource,
    node_id: NodeId,
    chunk: &SourceChunk,
    reader_dynamic_filters: &[BoundedJoinLeafSourceStreamDynamicFilterStage],
    attempt: usize,
    max_attempts: usize,
    budget_boundary: &'static str,
) -> Result<(GpuDataFrame, u64)> {
    execution.context().check_cancellation("query_engine.exec.bounded.join_leaf_source_chunk")?;
    execution.metrics().record_source_chunk_attempt();
    let source_token_budget = execution.device_budget_bytes();
    let frame = read_local_parquet_chunk_with_reader_dynamic_filter_count(
        execution.context(),
        source,
        chunk,
        source_token_budget,
        budget_boundary,
        reader_dynamic_filters.len(),
        execution.metrics(),
    )
    .map_err(|error| attach_join_source_read_resource_facts(error, node_id, chunk, attempt, max_attempts))?;
    let observed_bytes = observe_device_memory_bytes(&frame, execution.metrics())?;
    record_dynamic_filter_reader_predicate_rows(reader_dynamic_filters, chunk, &frame, execution.metrics());
    Ok((frame, observed_bytes))
}

/// Row groups to report as committed for `chunk`: the observed count when known, else the
/// planned count. When the plan holds no count for a local chunk that reads all row groups,
/// the observed count opens the file footer on the calling thread.
pub(super) fn committed_join_source_chunk_row_groups(chunk: &SourceChunk) -> u64 {
    observed_chunk_row_group_count(chunk).unwrap_or_else(|| chunk.row_group_count()) as u64
}
