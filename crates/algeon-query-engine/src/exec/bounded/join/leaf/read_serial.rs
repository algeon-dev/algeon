//! Serial reads of join leaf chunks and batches that return frames to the caller.
//!
//! These functions run on the calling thread and carry the split retry for the
//! materializing path. That path has no consumer. A retryable (query-cap) error splits a batch
//! in two, or a single chunk by row groups, and reads the halves in order. A failed call
//! returns no frames, because a half that succeeded before a later half failed is dropped
//! with the partial result. Source commit metrics are recorded when a decode succeeds; a
//! failed attempt records none.

use super::{
    BoundedExecutionAttempt, BoundedJoinLeafSourceStreamDynamicFilterStage, GpuDataFrame,
    JOIN_LEAF_READ_AHEAD_BOUNDARY, LocalParquetSource, NodeId, Result, SourceChunk, SourceChunkBatch, SourceReadAhead,
    SourceReadUnit, attach_join_source_read_resource_facts, join_leaf_source_chunk_batches_for_execution,
    observe_device_memory_bytes, read_local_parquet_chunk_batch,
    read_local_parquet_chunk_with_reader_dynamic_filter_count, record_dynamic_filter_reader_predicate_batch_rows,
    record_dynamic_filter_reader_predicate_rows, source_chunk_batch_target_bytes,
};
use crate::exec::{
    retry::{RetryLimits, RetryWork},
    source::observed_chunk_row_group_count,
};

/// Cuts `source_chunks` into batches against the memory-control target and reads them
/// in order. See `read_join_leaf_source_batches_serial`.
pub(super) fn read_join_leaf_source_chunks_serial(
    execution: &mut BoundedExecutionAttempt<'_>,
    source: &LocalParquetSource,
    node_id: NodeId,
    source_chunks: &[SourceChunk],
    reader_dynamic_filters: &[BoundedJoinLeafSourceStreamDynamicFilterStage],
    max_attempts: usize,
    min_retry_chunk_row_groups: usize,
) -> Result<Vec<(GpuDataFrame, u64)>> {
    let batches = join_leaf_source_chunk_batches_for_execution(
        source,
        source_chunks,
        reader_dynamic_filters,
        source_chunk_batch_target_bytes(execution.context().memory_control_policy()),
    );
    read_join_leaf_source_batches_serial(
        execution,
        source,
        node_id,
        batches,
        reader_dynamic_filters,
        max_attempts,
        min_retry_chunk_row_groups,
    )
}

/// Reads each batch in order and returns every frame with its observed device bytes.
///
/// A multi-chunk batch splits in two on a query-cap rejection without counting against
/// `max_attempts`; a single chunk splits by row group at `attempt + 1` while its attempt is below
/// `max_attempts`. Pieces read in source order. The first error that survives retry is returned
/// and the frames read so far are dropped.
pub(super) fn read_join_leaf_source_batches_serial(
    execution: &mut BoundedExecutionAttempt<'_>,
    source: &LocalParquetSource,
    node_id: NodeId,
    batches: Vec<SourceChunkBatch>,
    reader_dynamic_filters: &[BoundedJoinLeafSourceStreamDynamicFilterStage],
    max_attempts: usize,
    min_retry_chunk_row_groups: usize,
) -> Result<Vec<(GpuDataFrame, u64)>> {
    let read_ahead = (batches.len() > 1)
        .then(|| {
            SourceReadAhead::try_new(
                execution,
                Some(execution.context().memory_control_policy().max_source_chunk_bytes),
                JOIN_LEAF_READ_AHEAD_BOUNDARY,
            )
        })
        .flatten();
    let limits = RetryLimits { max_attempts, min_split_row_groups: min_retry_chunk_row_groups };
    let mut work = RetryWork::new(
        "query_engine.exec.bounded.join_leaf_source_split_retry",
        batches.into_iter().map(SourceReadUnit::of),
    );
    let mut outputs = Vec::new();
    while let Some(result) = work.next_with_peek(
        execution,
        |execution, unit, next| {
            if let Some(read_ahead) = read_ahead.as_ref()
                && let Some(prefetched) = read_ahead.take_and_prefetch_next(
                    execution,
                    source,
                    unit.chunks(),
                    next.map(SourceReadUnit::to_batch),
                    reader_dynamic_filters.len(),
                )?
            {
                let observed_bytes = observe_device_memory_bytes(&prefetched.frame, execution.metrics())?;
                match unit {
                    SourceReadUnit::Batch(batch) => {
                        record_dynamic_filter_reader_predicate_batch_rows(
                            reader_dynamic_filters,
                            batch,
                            &prefetched.frame,
                            execution.metrics(),
                        );
                        execution.metrics().record_source_chunk_commit_count(
                            batch.chunk_count() as u64,
                            prefetched.observed_row_group_count.unwrap_or_else(|| batch.row_group_count() as u64),
                        );
                    },
                    SourceReadUnit::Chunk { chunk, .. } => {
                        record_dynamic_filter_reader_predicate_rows(
                            reader_dynamic_filters,
                            chunk,
                            &prefetched.frame,
                            execution.metrics(),
                        );
                        execution.metrics().record_source_chunk_commit(
                            prefetched
                                .observed_row_group_count
                                .unwrap_or_else(|| committed_join_source_chunk_row_groups(chunk)),
                        );
                    },
                }
                return Ok((prefetched.frame, observed_bytes));
            }
            match unit {
                SourceReadUnit::Batch(batch) => {
                    read_join_leaf_source_batch_attempt(execution, source, batch, reader_dynamic_filters)
                },
                SourceReadUnit::Chunk { chunk, attempt } => read_join_leaf_source_chunk_attempt(
                    execution,
                    source,
                    node_id,
                    chunk,
                    reader_dynamic_filters,
                    *attempt,
                    max_attempts,
                ),
            }
        },
        |execution, unit, error| unit.shrink(execution, error, limits),
    ) {
        outputs.push(result?);
    }
    Ok(outputs)
}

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
