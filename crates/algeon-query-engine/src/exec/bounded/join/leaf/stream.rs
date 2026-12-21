//! Consumers of a deferred Parquet join leaf: a pull stream and push loops.
//!
//! A `BoundedJoinLeafLocalParquetSourceStream` carries planned `SourceChunk`s. This module
//! turns it into frames for a join input. The pull stream yields one planned batch per
//! call. The push loops call a consumer closure with each frame, either serially in batch
//! order or through the read scheduler.
//!
//! Where work runs. Serial reads, post-decode stages and the consumer run on the calling
//! thread (the attempt's coordinator or, inside lane work, that lane's thread). The
//! scheduler loop starts reads on attempt work leases (an auxiliary permit plus a leased
//! stream, executed as a pool job); the calling thread then blocks in `finish` on the worker
//! join and on the chunk's readiness event. A thread already running under a work lease reads
//! inline and never takes a second permit.
//!
//! Retry. A chunk error is retryable only when it is a query-cap rejection
//! (`QueryMemoryLimitExceeded`, via `is_retryable_chunk_error`); physical device exhaustion and
//! every other code return unchanged. A retryable failure of a single chunk splits it by row
//! groups, up to `max_attempts` and down to `min_retry_chunk_row_groups`;
//! when no split is left the error carries `chunk_retry_facts`. A multi-chunk batch splits in
//! two without counting attempts. The retried unit includes the post-decode stages and, in
//! the push loops, the consumer. A consumer can be called again with the frames of a split
//! chunk and must publish nothing from a call that returns an error.

use std::collections::VecDeque;

use super::{
    BoundedExecutionAttempt, BoundedJoinLeafLocalParquetSourceStream, JOIN_LEAF_READ_AHEAD_BOUNDARY, ResidentGpuFrame,
    Result, SourceChunk, SourceChunkBatch, SourceReadAhead, SourceReadUnit, abandon_join_leaf_reads,
    apply_join_leaf_source_stream_stages, attach_join_source_read_resource_facts, attach_source_batch_resource_facts,
    fill_optional_join_leaf_reads, is_retryable_chunk_error, join_leaf_source_chunk_batches_for_execution,
    observe_device_memory_bytes, read_join_leaf_source_batch_attempt, read_join_leaf_source_chunk_attempt,
    read_serial::{
        committed_join_source_chunk_row_groups, read_join_leaf_source_batch_attempt_uncommitted,
        read_join_leaf_source_chunk_attempt_uncommitted,
    },
    record_dynamic_filter_reader_predicate_batch_rows, record_dynamic_filter_reader_predicate_rows,
    source_chunk_batch_target_bytes, source_chunk_batches, start_next_required_join_leaf_read,
};
use crate::exec::{
    bounded::compiled::{ResidentFrameStreamPayload, ResidentFrameStreamSource},
    retry::{RetryLimits, RetryWork},
};

/// Exposes a deferred Parquet leaf as a pull-based resident frame stream.
///
/// Each pull reads one planned source batch (with the same split retry as the
/// serial push path) and yields its frames, so a consumer that streams its own
/// output holds at most one leaf batch. Consumer failures cannot split the
/// batch they were handed; consumers with their own retry shape (partitioned
/// probes, gather-map slices) recover on their side.
pub(in crate::exec::bounded) fn bounded_join_leaf_local_parquet_source_frame_stream(
    execution: &BoundedExecutionAttempt<'_>,
    stream: BoundedJoinLeafLocalParquetSourceStream,
) -> ResidentFrameStreamPayload {
    // Batches follow the planned chunk cap, like the push path's batching
    // decision, so a pull never reads more than one planned batch at a time.
    let batches = source_chunk_batches(execution.context(), &stream);
    let max_frame_bytes_hint = batches.iter().filter_map(|batch| batch.estimated_source_read_bytes).max();
    let total_bytes_hint = stream.estimated_source_read_bytes();
    let aggregate_num_rows = stream.estimated_source_rows().unwrap_or(0);
    let num_columns = stream.output_column_count();
    let read_ahead = (batches.len() > 1)
        .then(|| {
            SourceReadAhead::try_new(
                execution,
                stream.planning_policy.max_source_chunk_bytes,
                JOIN_LEAF_READ_AHEAD_BOUNDARY,
            )
        })
        .flatten();
    ResidentFrameStreamPayload::from_producer(
        max_frame_bytes_hint,
        total_bytes_hint,
        aggregate_num_rows,
        num_columns,
        Box::new(JoinLeafSourceFrameStreamSource {
            limits: stream_retry_limits(&stream),
            stream,
            work: RetryWork::new(
                "query_engine.exec.bounded.join_leaf_stream_source_split_retry",
                batches.into_iter().map(SourceReadUnit::of),
            ),
            read_ahead,
        }),
    )
}

/// Pull source over the planned batches of one leaf stream.
///
/// A retry split replaces a batch with its halves. The next pull yields the first half, and
/// its sibling is not read until the consumer asks again. A yielded frame belongs to the
/// consumer; the source owns at most one pending background read-ahead, joined and discarded
/// by `release` or `Drop`.
struct JoinLeafSourceFrameStreamSource {
    stream: BoundedJoinLeafLocalParquetSourceStream,
    limits: RetryLimits,
    work: RetryWork<SourceReadUnit>,
    read_ahead: Option<SourceReadAhead>,
}

impl ResidentFrameStreamSource for JoinLeafSourceFrameStreamSource {
    /// Reads, decodes and applies the stages for the next pending batch on the calling
    /// thread, taking a background read-ahead when ready and starting the next batch ahead.
    /// `None` means every batch was yielded or an earlier pull failed.
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        let stream = &self.stream;
        let limits = self.limits;
        let read_ahead = self.read_ahead.as_ref();
        self.work.next_with_peek(
            execution,
            |execution, unit, next| {
                read_join_leaf_unit_with_stages_and_read_ahead(execution, stream, unit, next, read_ahead)
            },
            |execution, unit, error| unit.shrink(execution, error, limits),
        )
    }

    fn release(&mut self, _execution: &mut BoundedExecutionAttempt<'_>) {
        if let Some(read_ahead) = &self.read_ahead {
            read_ahead.release();
        }
        self.work.clear();
    }
}

/// Pushes every chunk of `stream` to `consume`, keeping one multi-chunk batch
/// read ahead of `consume` when auxiliary permits and grant headroom allow.
pub(super) fn stream_join_leaf_source_chunks_with_read_ahead<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    consume: &mut F,
) -> Result<()>
where
    F: FnMut(ResidentGpuFrame, &mut BoundedExecutionAttempt<'_>) -> Result<()>,
{
    let batches = join_leaf_source_chunk_batches_for_execution(
        &stream.source,
        &stream.chunks,
        &stream.reader_dynamic_filters,
        source_chunk_batch_target_bytes(execution.context().memory_control_policy()),
    );
    let read_ahead = (batches.len() > 1)
        .then(|| {
            SourceReadAhead::try_new(
                execution,
                stream.planning_policy.max_source_chunk_bytes,
                JOIN_LEAF_READ_AHEAD_BOUNDARY,
            )
        })
        .flatten();
    let limits = stream_retry_limits(stream);
    let mut work = RetryWork::new(
        "query_engine.exec.bounded.join_leaf_stream_split_retry",
        batches.into_iter().map(SourceReadUnit::of),
    );
    while let Some(result) = work.next_with_peek(
        execution,
        |execution, unit, next| {
            let output =
                read_join_leaf_unit_with_stages_and_read_ahead(execution, stream, unit, next, read_ahead.as_ref())?;
            consume(output, execution)
        },
        |execution, unit, error| unit.shrink(execution, error, limits),
    ) {
        result?;
    }
    Ok(())
}

fn read_join_leaf_unit_with_stages_and_read_ahead(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    unit: &SourceReadUnit,
    next: Option<&SourceReadUnit>,
    read_ahead: Option<&SourceReadAhead>,
) -> Result<ResidentGpuFrame> {
    if let Some(read_ahead) = read_ahead
        && let Some(prefetched) = read_ahead.take_and_prefetch_next(
            execution,
            &stream.source,
            unit.chunks(),
            next.map(SourceReadUnit::to_batch),
            stream.reader_dynamic_filters.len(),
        )?
    {
        let device_bytes = observe_device_memory_bytes(&prefetched.frame, execution.metrics())?;
        match unit {
            SourceReadUnit::Batch(batch) => {
                record_dynamic_filter_reader_predicate_batch_rows(
                    &stream.reader_dynamic_filters,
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
                    &stream.reader_dynamic_filters,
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
        let input = ResidentGpuFrame::with_device_bytes(prefetched.frame, device_bytes);
        return apply_join_leaf_source_stream_stages(execution, stream, input);
    }
    match unit {
        SourceReadUnit::Batch(batch) => read_join_leaf_source_batch_with_stages(execution, stream, batch),
        SourceReadUnit::Chunk { chunk, attempt } => {
            read_join_leaf_source_chunk_with_stages(execution, stream, chunk, *attempt)
        },
    }
}

/// Pushes every chunk of `stream` to `consume`, one batch at a time on the calling thread.
///
/// Batches are cut against the memory-control batching target. A singleton batch takes the
/// chunk retry; a multi-chunk batch takes the batch-split retry. `consume` follows the
/// retry contract in the module docs. Returns the first error that survives retry; frames
/// already consumed stay with the consumer.
pub(super) fn stream_join_leaf_source_chunks_serial<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    consume: &mut F,
) -> Result<()>
where
    F: FnMut(ResidentGpuFrame, &mut BoundedExecutionAttempt<'_>) -> Result<()>,
{
    stream_join_leaf_source_chunks_serial_from(execution, stream, &stream.chunks, consume)
}

pub(super) fn stream_join_leaf_source_chunks_serial_from<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    chunks: &[SourceChunk],
    consume: &mut F,
) -> Result<()>
where
    F: FnMut(ResidentGpuFrame, &mut BoundedExecutionAttempt<'_>) -> Result<()>,
{
    let batches = join_leaf_source_chunk_batches_for_execution(
        &stream.source,
        chunks,
        &stream.reader_dynamic_filters,
        source_chunk_batch_target_bytes(execution.context().memory_control_policy()),
    );
    let limits = stream_retry_limits(stream);
    RetryWork::new(
        "query_engine.exec.bounded.join_leaf_stream_split_retry",
        batches.into_iter().map(SourceReadUnit::of),
    )
    .run_to_end(
        execution,
        |execution, unit| match unit {
            SourceReadUnit::Batch(batch) => {
                let output = read_join_leaf_source_batch_with_stages(execution, stream, batch)?;
                consume(output, execution)
            },
            SourceReadUnit::Chunk { chunk, attempt } => {
                let output = read_join_leaf_source_chunk_with_stages(execution, stream, chunk, *attempt)?;
                consume(output, execution)
            },
        },
        |execution, unit, error| unit.shrink(execution, error, limits),
    )?;
    Ok(())
}

pub(super) fn stream_retry_limits(stream: &BoundedJoinLeafLocalParquetSourceStream) -> RetryLimits {
    RetryLimits { max_attempts: stream.max_attempts, min_split_row_groups: stream.min_retry_chunk_row_groups }
}

fn read_join_leaf_source_batch_with_stages(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    batch: &SourceChunkBatch,
) -> Result<ResidentGpuFrame> {
    let (frame, device_bytes) =
        read_join_leaf_source_batch_attempt(execution, &stream.source, batch, &stream.reader_dynamic_filters)?;
    let input = ResidentGpuFrame::with_device_bytes(frame, device_bytes);
    apply_join_leaf_source_stream_stages(execution, stream, input)
}

/// One uncommitted read of a source batch after the stream's stages.
pub(in crate::exec::bounded) struct UncommittedSourceRead {
    pub(in crate::exec::bounded) rows: ResidentGpuFrame,
    /// Rows and device bytes the reader produced, before the stages.
    pub(in crate::exec::bounded) decoded_rows: u64,
    pub(in crate::exec::bounded) decoded_bytes: u64,
    pub(in crate::exec::bounded) row_groups: u64,
}

/// Reads `batch` and applies the stages. The caller records the source commit once the output of
/// its own work is committed, because a batch that fails later is read again.
pub(super) fn read_uncommitted_source_batch(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    batch: &SourceChunkBatch,
    attempt: usize,
) -> Result<UncommittedSourceRead> {
    const READ_BOUNDARY: &str = "source_chunk_read";
    let read = match batch.chunks.as_slice() {
        [chunk] => read_join_leaf_source_chunk_attempt_uncommitted(
            execution,
            &stream.source,
            stream.node_id,
            chunk,
            &stream.reader_dynamic_filters,
            attempt,
            stream.max_attempts,
            READ_BOUNDARY,
        ),
        _ => read_join_leaf_source_batch_attempt_uncommitted(
            execution,
            &stream.source,
            batch,
            &stream.reader_dynamic_filters,
            READ_BOUNDARY,
        ),
    };
    read.and_then(|(frame, decoded_bytes)| {
        let decoded_rows = frame.num_rows() as u64;
        let row_groups = batch.chunks.iter().map(committed_join_source_chunk_row_groups).sum();
        let input = ResidentGpuFrame::with_device_bytes(frame, decoded_bytes);
        let rows = apply_join_leaf_source_stream_stages(execution, stream, input)?;
        Ok(UncommittedSourceRead { rows, decoded_rows, decoded_bytes, row_groups })
    })
    .map_err(|error| {
        attach_source_batch_resource_facts(
            error,
            batch,
            READ_BOUNDARY,
            attempt,
            stream.max_attempts,
            execution.metrics(),
        )
    })
}

/// One attempt at one chunk: cancellation check, read, then stages.
/// The read records the source chunk commit; retry belongs to the caller.
fn read_join_leaf_source_chunk_with_stages(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    chunk: &SourceChunk,
    attempt: usize,
) -> Result<ResidentGpuFrame> {
    execution.context().check_cancellation("query_engine.exec.bounded.join_leaf_source_stream")?;
    let (frame, device_bytes) = read_join_leaf_source_chunk_attempt(
        execution,
        &stream.source,
        stream.node_id,
        chunk,
        &stream.reader_dynamic_filters,
        attempt,
        stream.max_attempts,
    )?;
    apply_join_leaf_source_stream_stages(execution, stream, ResidentGpuFrame::with_device_bytes(frame, device_bytes))
}

/// Pushes the chunks to `consume` in order, reading each through a scheduled source read.
///
/// Reads run on attempt work leases; this thread starts them and blocks in `finish` for
/// each chunk, and every chunk's read is started before it is awaited. When
/// `max_source_reads_in_flight` exceeds 1 and the chunk passes
/// `join_leaf_prefetch_admitted`, one further read is started after `consume` returns; a
/// refused prefetch is counted as skipped. The next read therefore overlaps the consumer
/// only through GPU work the consumer enqueued and has not finished.
///
/// The source chunk commit for a chunk is recorded as soon as its read completes, before
/// the stages and `consume` run. The scheduler never splits a chunk. A retryable error from
/// the read, the stages or `consume` abandons the pending reads (each is joined and its
/// frame dropped) and re-runs the remaining chunks from the failing one through the serial
/// loop, where the split retry applies and that chunk's commit is recorded again. Any other
/// error abandons the pending reads and returns.
pub(super) fn stream_join_leaf_source_chunks_with_scheduler<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    consume: &mut F,
) -> Result<()>
where
    F: FnMut(ResidentGpuFrame, &mut BoundedExecutionAttempt<'_>) -> Result<()>,
{
    let mut pending = VecDeque::new();
    let mut next_chunk_index = 0usize;
    execution.context().check_cancellation("query_engine.exec.bounded.join_leaf_source_stream_scheduler")?;
    start_next_required_join_leaf_read(execution, &stream.source, &stream.chunks, &mut pending, &mut next_chunk_index)?;

    for (index, chunk) in stream.chunks.iter().enumerate() {
        if let Err(error) =
            execution.context().check_cancellation("query_engine.exec.bounded.join_leaf_source_stream_scheduler")
        {
            abandon_join_leaf_reads(execution, pending);
            return Err(error);
        }
        let scheduled =
            pending.pop_front().expect("join leaf source scheduler should have a read for the current chunk");
        let is_prefetch = scheduled.is_prefetch();
        let output = match scheduled.finish() {
            Ok(output) => output,
            Err(error) if is_retryable_chunk_error(&error) => {
                if is_prefetch {
                    execution.metrics().record_source_read_prefetch_abandoned();
                }
                abandon_join_leaf_reads(execution, pending);
                return stream_join_leaf_source_chunks_serial_from(execution, stream, &stream.chunks[index..], consume);
            },
            Err(error) => {
                abandon_join_leaf_reads(execution, pending);
                return Err(attach_join_source_read_resource_facts(
                    error,
                    stream.node_id,
                    chunk,
                    1,
                    stream.max_attempts,
                ));
            },
        };
        if is_prefetch {
            execution.metrics().record_source_read_prefetch_completed();
        }
        let observed_bytes = match observe_device_memory_bytes(&output.frame, execution.metrics()) {
            Ok(bytes) => bytes,
            Err(error) => {
                abandon_join_leaf_reads(execution, pending);
                return Err(error);
            },
        };
        record_dynamic_filter_reader_predicate_rows(
            &stream.reader_dynamic_filters,
            &output.chunk,
            &output.frame,
            execution.metrics(),
        );
        execution.metrics().record_source_chunk_commit(
            output
                .observed_row_group_count
                .or_else(|| chunk.known_read_row_group_count().map(|row_groups| row_groups as u64))
                .unwrap_or_else(|| chunk.row_group_count() as u64),
        );
        let input = ResidentGpuFrame::with_device_bytes(output.frame, observed_bytes);
        let output = match apply_join_leaf_source_stream_stages(execution, stream, input) {
            Ok(output) => output,
            Err(error) if is_retryable_chunk_error(&error) => {
                abandon_join_leaf_reads(execution, pending);
                return stream_join_leaf_source_chunks_serial_from(execution, stream, &stream.chunks[index..], consume);
            },
            Err(error) => {
                abandon_join_leaf_reads(execution, pending);
                return Err(error);
            },
        };
        if let Err(error) = consume(output, execution) {
            abandon_join_leaf_reads(execution, pending);
            if is_retryable_chunk_error(&error) {
                return stream_join_leaf_source_chunks_serial_from(execution, stream, &stream.chunks[index..], consume);
            }
            return Err(error);
        }
        if let Err(error) = fill_optional_join_leaf_reads(
            execution,
            &stream.source,
            &stream.chunks,
            &mut pending,
            &mut next_chunk_index,
        ) {
            abandon_join_leaf_reads(execution, pending);
            return Err(error);
        }
        if pending.is_empty()
            && index + 1 < stream.chunks.len()
            && let Err(error) = start_next_required_join_leaf_read(
                execution,
                &stream.source,
                &stream.chunks,
                &mut pending,
                &mut next_chunk_index,
            )
        {
            return Err(error);
        }
    }

    Ok(())
}
