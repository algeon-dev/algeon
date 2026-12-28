//! Consumers of a deferred Parquet join leaf: a pull stream and push loops.
//!
//! A `BoundedJoinLeafLocalParquetSourceStream` carries planned `SourceChunk`s. This module
//! turns it into frames for a join input. The pull stream yields one unit per call. The push
//! loops call a consumer closure with each frame in batch order.
//!
//! Where work runs. Required reads, post-decode stages and the consumer run on the calling
//! thread (the attempt's coordinator or, inside lane work, that lane's thread). A loop that
//! keeps a read-ahead starts the read of the next unit on an attempt work lease (an auxiliary
//! permit plus a leased stream, executed as a pool job) and joins it when that unit's turn
//! comes. A thread already running under a work lease keeps no read-ahead.
//!
//! Sizing. Before a unit is read, it and the unit behind it are cut to the device bytes the
//! attempt has free (`SourceReadSizing`), so a leaf read beside a resident build side reads
//! smaller units and none of them has to fail first.
//!
//! Retry. A chunk error is retryable only when it is a query-cap rejection
//! (`QueryMemoryLimitExceeded`, via `is_retryable_chunk_error`); every other code returns
//! unchanged, except that a read-ahead that exhausts the device is read again inline. A
//! retryable failure of a single chunk splits it by row groups, up to `max_attempts` and down to
//! `min_retry_chunk_row_groups`; when no split is left the error carries `chunk_retry_facts`. A
//! multi-chunk batch splits in two without counting attempts. The retried unit includes the
//! post-decode stages and, in the push loops, the consumer. A consumer can be called again with
//! the frames of a split chunk and must publish nothing from a call that returns an error.

use super::{
    BoundedExecutionAttempt, BoundedJoinLeafLocalParquetSourceStream, JOIN_LEAF_READ_AHEAD_BOUNDARY, ResidentGpuFrame,
    Result, SourceChunkBatch, SourceReadAhead, SourceReadSizing, SourceReadUnit, SourceRunStart,
    apply_join_leaf_source_stream_stages, attach_join_source_read_resource_facts, attach_source_batch_resource_facts,
    observe_device_memory_bytes, push_source_chunk_batches, read_join_leaf_source_batch_attempt,
    read_join_leaf_source_chunk_attempt,
    read_serial::{
        committed_join_source_chunk_row_groups, read_join_leaf_source_batch_attempt_uncommitted,
        read_join_leaf_source_chunk_attempt_uncommitted,
    },
    record_dynamic_filter_reader_predicate_batch_rows, record_dynamic_filter_reader_predicate_rows,
    source_chunk_batches,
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
    let batches = source_chunk_batches(&stream);
    let max_frame_bytes_hint = batches.iter().filter_map(|batch| batch.estimated_source_read_bytes).max();
    let total_bytes_hint = stream.estimated_source_read_bytes();
    let aggregate_num_rows = stream.estimated_source_rows().unwrap_or(0);
    let num_columns = stream.output_column_count();
    let read_ahead = join_leaf_read_ahead(execution, &batches);
    ResidentFrameStreamPayload::from_producer(
        max_frame_bytes_hint,
        total_bytes_hint,
        aggregate_num_rows,
        num_columns,
        Box::new(JoinLeafSourceFrameStreamSource {
            units: JoinLeafUnits::new(
                "query_engine.exec.bounded.join_leaf_stream_source_split_retry",
                &stream,
                batches,
                read_ahead,
            ),
            stream,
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
    units: JoinLeafUnits,
}

impl ResidentFrameStreamSource for JoinLeafSourceFrameStreamSource {
    /// Reads, decodes and applies the stages for the next pending unit on the calling
    /// thread, taking a background read-ahead when ready and starting the next unit ahead.
    /// `None` means every unit was yielded or an earlier pull failed.
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        self.units.next(execution, &self.stream, &mut |frame, _| Ok(frame))
    }

    fn release(&mut self, _execution: &mut BoundedExecutionAttempt<'_>) {
        if let Some(read_ahead) = &self.units.read_ahead {
            read_ahead.release();
        }
        self.units.work.clear();
    }
}

/// A read-ahead slot for a leaf read in more than one batch, when the context allows one.
fn join_leaf_read_ahead(
    execution: &BoundedExecutionAttempt<'_>,
    batches: &[SourceChunkBatch],
) -> Option<SourceReadAhead> {
    (batches.len() > 1).then(|| SourceReadAhead::try_new(execution, JOIN_LEAF_READ_AHEAD_BOUNDARY)).flatten()
}

/// The units of one leaf still to read, with what sizes and overlaps their reads.
///
/// Every consumer of a leaf reads through [`Self::next`], so the sizing, the read-ahead and the
/// split retry behave the same for the pull stream and the push loops.
struct JoinLeafUnits {
    work: RetryWork<SourceReadUnit>,
    limits: RetryLimits,
    sizing: SourceReadSizing,
    run_start: SourceRunStart,
    read_ahead: Option<SourceReadAhead>,
}

impl JoinLeafUnits {
    fn new(
        stage: &'static str,
        stream: &BoundedJoinLeafLocalParquetSourceStream,
        batches: Vec<SourceChunkBatch>,
        read_ahead: Option<SourceReadAhead>,
    ) -> Self {
        let limits = stream_retry_limits(stream);
        Self {
            work: RetryWork::new(stage, batches.into_iter().map(SourceReadUnit::of)),
            limits,
            sizing: SourceReadSizing::new(limits.min_split_row_groups),
            run_start: SourceRunStart::default(),
            read_ahead,
        }
    }

    /// Fits the front units to the attempt's free bytes, reads the next one with the stream's
    /// stages and passes its frame to `consume`. `None` means every unit was consumed or an
    /// earlier call failed.
    ///
    /// The retried unit includes `consume`. A unit the query cap rejects raises the sizing model
    /// before it is split, and a unit that completes lets a paused read-ahead start again.
    fn next<T>(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        stream: &BoundedJoinLeafLocalParquetSourceStream,
        consume: &mut impl FnMut(ResidentGpuFrame, &mut BoundedExecutionAttempt<'_>) -> Result<T>,
    ) -> Option<Result<T>> {
        let Self { work, limits, sizing, run_start, read_ahead } = self;
        let (limits, sizing, run_start, read_ahead) = (*limits, &*sizing, &*run_start, read_ahead.as_ref());
        sizing.fit_front(execution, work, read_ahead);
        let result = work.next_with_peek(
            execution,
            |execution, unit, next| {
                run_start.mark(execution);
                let output =
                    read_join_leaf_unit_with_stages_and_read_ahead(execution, stream, unit, next, read_ahead, sizing)?;
                consume(output, execution)
            },
            |execution, unit, error| {
                sizing.observe_rejection(unit.chunks());
                unit.shrink(execution, error, limits, run_start)
            },
        );
        if let (Some(Ok(_)), Some(read_ahead)) = (&result, read_ahead) {
            read_ahead.resume();
        }
        result
    }
}

/// Pushes every chunk of `stream` to `consume`, keeping one unit read ahead of `consume` when
/// auxiliary permits and grant headroom allow.
pub(super) fn stream_join_leaf_source_chunks_with_read_ahead<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    consume: &mut F,
) -> Result<()>
where
    F: FnMut(ResidentGpuFrame, &mut BoundedExecutionAttempt<'_>) -> Result<()>,
{
    let batches = push_source_chunk_batches(execution.context().memory_control_policy(), stream, &stream.chunks);
    stream_join_leaf_source_batches_with_read_ahead(execution, stream, batches, consume)
}

/// Pushes `batches` of `stream` to `consume` in order, keeping one unit read ahead of `consume`
/// when auxiliary permits and grant headroom allow.
pub(super) fn stream_join_leaf_source_batches_with_read_ahead<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    batches: Vec<SourceChunkBatch>,
    consume: &mut F,
) -> Result<()>
where
    F: FnMut(ResidentGpuFrame, &mut BoundedExecutionAttempt<'_>) -> Result<()>,
{
    let read_ahead = join_leaf_read_ahead(execution, &batches);
    let mut units =
        JoinLeafUnits::new("query_engine.exec.bounded.join_leaf_stream_split_retry", stream, batches, read_ahead);
    while let Some(result) = units.next(execution, stream, consume) {
        result?;
    }
    Ok(())
}

/// Reads `unit` and applies the stream's stages: joins the read-ahead of `unit` when one is
/// pending, else reads it on the calling thread, and starts `next` ahead when it is admitted.
fn read_join_leaf_unit_with_stages_and_read_ahead(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    unit: &SourceReadUnit,
    next: Option<&SourceReadUnit>,
    read_ahead: Option<&SourceReadAhead>,
    sizing: &SourceReadSizing,
) -> Result<ResidentGpuFrame> {
    let prefetched = match read_ahead {
        Some(read_ahead) => read_ahead
            .take_and_prefetch_next(
                execution,
                &stream.source,
                unit.chunks(),
                next.map(SourceReadUnit::to_batch),
                stream.reader_dynamic_filters.len(),
                sizing,
            )
            .map_err(|error| match unit {
                SourceReadUnit::Chunk { chunk, attempt } => {
                    attach_join_source_read_resource_facts(error, stream.node_id, chunk, *attempt, stream.max_attempts)
                },
                SourceReadUnit::Batch(_) => error,
            })?,
        None => None,
    };
    if let Some(prefetched) = prefetched {
        let device_bytes = observe_device_memory_bytes(&prefetched.frame, execution.metrics())?;
        sizing.observe_read(unit.chunks(), device_bytes);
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
    let (frame, device_bytes) = match unit {
        SourceReadUnit::Batch(batch) => {
            read_join_leaf_source_batch_attempt(execution, &stream.source, batch, &stream.reader_dynamic_filters)?
        },
        SourceReadUnit::Chunk { chunk, attempt } => {
            execution.context().check_cancellation("query_engine.exec.bounded.join_leaf_source_stream")?;
            read_join_leaf_source_chunk_attempt(
                execution,
                &stream.source,
                stream.node_id,
                chunk,
                &stream.reader_dynamic_filters,
                *attempt,
                stream.max_attempts,
            )?
        },
    };
    sizing.observe_read(unit.chunks(), device_bytes);
    apply_join_leaf_source_stream_stages(execution, stream, ResidentGpuFrame::with_device_bytes(frame, device_bytes))
}

/// Pushes every chunk of `stream` to `consume`, one unit at a time on the calling thread, with
/// no read-ahead.
///
/// Batches are cut by `push_source_chunk_batches`. A singleton batch takes the chunk retry; a
/// multi-chunk batch takes the batch-split retry. `consume` follows the retry contract in the
/// module docs. Returns the first error that survives retry; frames already consumed stay with
/// the consumer.
pub(super) fn stream_join_leaf_source_chunks_serial<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    consume: &mut F,
) -> Result<()>
where
    F: FnMut(ResidentGpuFrame, &mut BoundedExecutionAttempt<'_>) -> Result<()>,
{
    let batches = push_source_chunk_batches(execution.context().memory_control_policy(), stream, &stream.chunks);
    let mut units = JoinLeafUnits::new("query_engine.exec.bounded.join_leaf_stream_split_retry", stream, batches, None);
    while let Some(result) = units.next(execution, stream, consume) {
        result?;
    }
    Ok(())
}

pub(super) fn stream_retry_limits(stream: &BoundedJoinLeafLocalParquetSourceStream) -> RetryLimits {
    RetryLimits { max_attempts: stream.max_attempts, min_split_row_groups: stream.min_retry_chunk_row_groups }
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
