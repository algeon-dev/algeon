//! Accumulation over a deferred Parquet leaf.
//!
//! Two kinds of work share the run's execution lanes. A source batch is read, filtered, projected
//! and staged in one piece of work, and an input partition that earlier batches filled gets its
//! partial aggregate. The coordinator hands out a filled partition before the next batch, so
//! waiting rows leave before more arrive. It sizes each batch from what the committed batches
//! occupied and what the accumulation holds at that moment.
//!
//! A batch's read, stages and partial aggregate form one retry unit. When the query cap rejects
//! one of them, the batch is read again in smaller parts (`shrink_source_batch`). Outputs stay
//! private to the work until the coordinator commits them, so a batch that was committed is never
//! read again.

use std::{collections::VecDeque, sync::Arc};

use query_planning::execution_contracts::MemoryControlPolicy;
use query_runtime::runtime::Spare;

use super::{
    BoundedExecutionAttempt, BoundedJoinLeafLocalParquetSourceStream, BoundedSourceBatchingPolicy, Result,
    SourceAggregateTopK, SourceChunk, SourceChunkBatch,
    accumulation::{
        AggregateAccumulation, AggregateTarget, CountSource, InputPartition, InputPiece, InputShare, InputTreatment,
        PartitionCounts, ReducedPartition, SPARE_INPUT, SPARE_RUNNING_FOLDS, SourceFacts, StagedPiece, StoredBytes,
        reduce_partition, stage_piece,
    },
};
use crate::{
    chunk::next_source_chunk_batch,
    exec::{
        bounded::{
            chunks::{SourceRunStart, equal_part_row_groups, shrink_source_batch, split_chunk_at},
            compiled::{
                CompiledGpuResource,
                lanes::{
                    AggregateLaneDispatch, LaneDispatchHandoff, LaneHandoff, LaneInput, LaneOutput, SharedReadWork,
                    SharedReads,
                },
            },
        },
        retry::RetryWork,
    },
};

pub(super) fn accumulate_sources(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &Arc<AggregateTarget>,
    streams: Vec<BoundedJoinLeafLocalParquetSourceStream>,
    dispatch: &AggregateLaneDispatch,
    topk: Option<&SourceAggregateTopK<'_>>,
    preserve_output_stream: bool,
) -> Result<CompiledGpuResource> {
    let planned_chunks = streams.iter().map(|stream| stream.chunk_count() as u64).sum::<u64>();
    let accumulation = AggregateAccumulation::new(execution, target)?;
    let queue = SourceQueue::new(execution, &streams, dispatch.width())?;
    let mut run = SourceRun { queue, accumulation, committed_row_groups: 0 };
    // The lanes filter their batches by the keys a dynamic filter retains. The keys stay on this
    // stream and are published here.
    let reads = SharedReads::publish(execution, |publication| {
        streams.iter().fold(publication, |publication, stream| stream.cover_reads(publication))
    })?;
    let work = {
        let (target, streams) = (Arc::clone(target), Arc::new(streams));
        move |execution: &mut BoundedExecutionAttempt<'_>, work: SharedReadWork<SourceWork>| match work.work {
            SourceWork::Batch(batch) => {
                let share = batch.share;
                let stream = &streams[batch.stream_index];
                stage_batch(execution, &target, stream, batch).map(|pieces| SourceOutput::Batch { pieces, share })
            },
            SourceWork::Partition(partition) => {
                reduce_partition(execution, &target, partition).map(SourceOutput::States)
            },
        }
    };

    let dispatch = dispatch.acquire_lanes()?;
    dispatch.execute_work(
        execution,
        &mut run,
        |run, execution| {
            let work = match run.accumulation.take_ready_partition() {
                Some(partition) => Some(SourceWork::Partition(partition.take_out(execution)?)),
                None => run.next_batch(execution)?,
            };
            Ok(work.map(|work| reads.with(work)))
        },
        work.clone(),
        SourceRun::commit,
    )?;
    // Batches that were still running when the source ran out left rows that are committed only now.
    dispatch.execute_work(
        execution,
        &mut run,
        |run, execution| match run.accumulation.take_waiting_partition() {
            Some(partition) => Ok(Some(reads.with(SourceWork::Partition(partition.take_out(execution)?)))),
            None => Ok(None),
        },
        work,
        SourceRun::commit,
    )?;
    // Release lane auxiliary permits before finalization runs so downstream
    // work or top-k steps do not hold idle lane leases past accumulation.
    drop(dispatch);
    execution.metrics().record_source_chunk_commit_count(planned_chunks, run.committed_row_groups);
    run.accumulation.finish(execution, topk, preserve_output_stream)
}

/// The coordinator's side of one source accumulation.
struct SourceRun {
    queue: SourceQueue,
    accumulation: AggregateAccumulation,
    committed_row_groups: u64,
}

enum SourceWork {
    Batch(BatchWork),
    Partition(InputPartition),
}

impl LaneInput for SourceWork {
    fn move_to_lane(self, handoff: &LaneDispatchHandoff<'_>) -> Result<Self> {
        match self {
            // A batch names row groups, which its lane decodes on its own stream.
            Self::Batch(batch) => Ok(Self::Batch(batch)),
            Self::Partition(partition) => Ok(Self::Partition(partition.move_to_lane(handoff)?)),
        }
    }
}

struct BatchWork {
    stream_index: usize,
    batch: SourceChunkBatch,
    treatment: InputTreatment,
    /// `None` while no committed piece had rows.
    counts: Option<PartitionCounts>,
    /// Scales what the batch leaves to the whole source while `counts` is open.
    measure: InputMeasure,
    /// The part of the source the batch covers.
    share: InputShare,
}

enum SourceOutput {
    /// The pieces of one source batch, which covers `share` of the source.
    Batch {
        pieces: Vec<BatchPiece>,
        share: InputShare,
    },
    States(ReducedPartition),
}

/// One successful read of a batch or of a retried part of it.
struct BatchPiece {
    staged: Option<StagedPiece>,
    decoded_rows: u64,
    decoded_bytes: u64,
    staged_bytes: u64,
    row_groups: u64,
}

impl LaneOutput for BatchPiece {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        Ok(Self { staged: self.staged.move_to_coordinator(handoff)?, ..self })
    }
}

impl LaneOutput for SourceOutput {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        Ok(match self {
            Self::Batch { pieces, share } => Self::Batch { pieces: pieces.move_to_coordinator(handoff)?, share },
            Self::States(states) => Self::States(states.move_to_coordinator(handoff)?),
        })
    }
}

impl SourceRun {
    /// The next source batch, after moving stored batches to host memory until it fits the grant.
    fn next_batch(&mut self, execution: &BoundedExecutionAttempt<'_>) -> Result<Option<SourceWork>> {
        if self.queue.is_empty() {
            return Ok(None);
        }
        let counts = self.accumulation.counts();
        let treatment = self.accumulation.next_treatment();
        self.accumulation.refresh_next_uses();
        let Some((stream_index, batch, room)) = self.queue.next_batch(self.accumulation.stored_bytes(), treatment)
        else {
            return Ok(None);
        };
        execution.evict(room.bytes, room.spare)?;
        let share = self.queue.measure.share_of(&batch.chunks);
        Ok(Some(SourceWork::Batch(BatchWork {
            stream_index,
            batch,
            treatment,
            counts,
            measure: self.queue.measure,
            share,
        })))
    }

    fn commit(&mut self, execution: &mut BoundedExecutionAttempt<'_>, output: SourceOutput) -> Result<()> {
        match output {
            SourceOutput::Batch { pieces, share } => {
                self.accumulation.observe_share(share);
                for piece in pieces {
                    self.queue.observe(&piece);
                    self.committed_row_groups += piece.row_groups;
                    if let Some(staged) = piece.staged {
                        self.accumulation.commit_piece(execution, staged)?;
                    }
                }
                Ok(())
            },
            SourceOutput::States(states) => self.accumulation.commit_partition(execution, states),
        }
    }
}

/// Reads one batch, applies the stream's stages and stages the result.
fn stage_batch(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    work: BatchWork,
) -> Result<Vec<BatchPiece>> {
    let BatchWork { batch, treatment, counts, measure, .. } = work;
    let task_id = target.task_id("source_adjacent_raw_batch", batch.batch_index);
    let limits = stream.retry_limits();
    let window = execution.metrics().open_budget_window();
    let run_start = SourceRunStart::default();
    let pieces = RetryWork::new("query_engine.exec.bounded.aggregate_source_batch_split_retry", [(batch, 1)])
        .run_to_end(
            execution,
            |execution, (batch, attempt)| {
                run_start.mark(execution);
                let read = stream.read_uncommitted_batch(execution, batch, *attempt)?;
                let staged_bytes = read.rows.device_bytes();
                let source = source_facts(stream, batch, *attempt, read.row_groups);
                let counts =
                    counts.map_or_else(|| CountSource::Open(measure.share_of(&batch.chunks)), CountSource::Fixed);
                let piece = InputPiece { rows: read.rows, source: Some(source) };
                Ok(BatchPiece {
                    staged: stage_piece(execution, target, piece, treatment, counts)?,
                    decoded_rows: read.decoded_rows,
                    decoded_bytes: read.decoded_bytes,
                    staged_bytes,
                    row_groups: read.row_groups,
                })
            },
            |execution, (batch, attempt), error| {
                shrink_source_batch(execution, batch, attempt, error, limits, &run_start)
            },
        );
    execution.metrics().close_budget_window(task_id, window);
    pieces
}

fn source_facts(
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    batch: &SourceChunkBatch,
    attempt: usize,
    row_groups: u64,
) -> SourceFacts {
    let sum = |values: &mut dyn Iterator<Item = Option<u64>>| values.sum::<Option<u64>>();
    SourceFacts {
        chunk_index: batch.chunks[0].chunk_index,
        attempt,
        row_groups,
        reads_all_row_groups: batch.chunks.iter().all(|chunk| chunk.reads_all_row_groups),
        known_rows: sum(&mut batch.chunks.iter().map(|chunk| chunk.known_row_count)),
        estimated_read_bytes: sum(&mut batch.chunks.iter().map(|chunk| chunk.estimated_source_read_bytes)),
        size_estimate_based: batch.chunks.iter().any(|chunk| chunk.size_estimate_based),
        has_stages: stream.has_stages(),
    }
}

/// How much of the source a set of chunks covers: planned bytes when every chunk has them,
/// otherwise the number of chunks.
#[derive(Debug, Clone, Copy)]
enum InputMeasure {
    PlannedBytes { whole: u64 },
    Chunks { whole: u64 },
}

impl InputMeasure {
    fn of(streams: &[BoundedJoinLeafLocalParquetSourceStream]) -> Self {
        let mut total_bytes = Some(0u64);
        let mut total_chunks = 0u64;
        for stream in streams {
            total_chunks += stream.chunks().len() as u64;
            total_bytes = total_bytes.and_then(|acc| planned_bytes(stream.chunks()).map(|b| acc + b));
        }
        total_bytes.map_or(Self::Chunks { whole: total_chunks }, |whole| Self::PlannedBytes { whole })
    }

    fn share_of(self, chunks: &[SourceChunk]) -> InputShare {
        match self {
            // A part of a chunk scales its parent's bytes, which are known here.
            Self::PlannedBytes { whole } => InputShare { part: planned_bytes(chunks).unwrap_or(whole), whole },
            Self::Chunks { whole } => InputShare { part: chunks.len() as u64, whole },
        }
    }
}

fn planned_bytes(chunks: &[SourceChunk]) -> Option<u64> {
    chunks.iter().map(SourceChunk::planning_bytes).sum()
}

/// Device bytes to free before a source batch runs, and the stored batches that stay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Room {
    bytes: u64,
    spare: Spare,
}

/// The chunks not read yet, and what sizes the next batch.
///
/// The planner sized each chunk to be live on every lane at once, so a lane gets at least one. Two
/// bounds limit how many small chunks one batch combines. Its planned bytes stay within the raw
/// batch target of `BoundedSourceBatchingPolicy`, divided by the lanes. Its rows stay within the
/// working set that target stands for: the decoded input and the copies the batch's treatment makes
/// of the staged rows, from the widest rows observed so far, or from the planner's estimate before
/// any batch was read. What the attempt already holds lowers the row bound.
///
/// A chunk is cut only when that model says its working set cannot fit in one lane's share of the
/// free bytes. Every read has a fixed cost, so a chunk that merely passes the target is read whole.
///
/// States that only the last folds and the output read count as free, because they move to host
/// memory once and stay there until the input has ended. The states of partitions that fold again
/// before the input ends do not count, since each would be copied back for that fold, and a
/// further read of a smaller chunk costs less than the copy. When even one row group of the front
/// chunk on every lane does not fit, cutting cannot help, so every state counts as free for that
/// batch. Before a batch is dispatched, the coordinator moves the states counted as free until the
/// batches that stay on the device, what the attempt held at the start and the working sets of all
/// lanes, each at the size of this batch, fit the grant.
struct QueuedSourceStream {
    stream_index: usize,
    chunks: VecDeque<SourceChunk>,
    /// Why every batch holds one chunk, when the reader cannot combine chunks.
    singleton_reason: Option<&'static str>,
}

struct SourceQueue {
    streams: VecDeque<QueuedSourceStream>,
    measure: InputMeasure,
    policy: BoundedSourceBatchingPolicy,
    memory_policy: MemoryControlPolicy,
    lanes: usize,
    largest_chunk_bytes: u64,
    decoded_bytes_per_row: u64,
    staged_bytes_per_row: u64,
    /// Device bytes the attempt held when the accumulation started, apart from its stored
    /// batches. `next_batch` adds every stored batch of the attempt.
    held_bytes_at_start: u64,
    batches: usize,
}

impl SourceQueue {
    fn new(
        execution: &BoundedExecutionAttempt<'_>,
        streams: &[BoundedJoinLeafLocalParquetSourceStream],
        lanes: usize,
    ) -> Result<Self> {
        let held = execution.context().attempt_allocation_domain_usage()?;
        let stored_bytes = execution.context().attempt_batches().usage().stored_bytes;
        let largest_chunk_bytes = streams
            .iter()
            .flat_map(|stream| stream.chunks().iter())
            .filter_map(SourceChunk::planning_bytes)
            .max()
            .unwrap_or(0);
        let queued = streams
            .iter()
            .enumerate()
            .filter(|(_, stream)| !stream.chunks().is_empty())
            .map(|(stream_index, stream)| QueuedSourceStream {
                stream_index,
                chunks: stream.chunks().iter().cloned().collect(),
                singleton_reason: stream.batching_disabled_reason(),
            })
            .collect();
        Ok(Self {
            streams: queued,
            measure: InputMeasure::of(streams),
            policy: BoundedSourceBatchingPolicy::default(),
            memory_policy: execution.context().memory_control_policy(),
            lanes,
            largest_chunk_bytes,
            decoded_bytes_per_row: 0,
            staged_bytes_per_row: 0,
            held_bytes_at_start: held.map_or(0, |usage| usage.current_bytes.saturating_sub(stored_bytes)),
            batches: 0,
        })
    }

    fn prune_empty_front(&mut self) {
        while self.streams.front().is_some_and(|stream| stream.chunks.is_empty()) {
            self.streams.pop_front();
        }
    }

    fn is_empty(&self) -> bool {
        self.streams.iter().all(|stream| stream.chunks.is_empty())
    }

    /// The next source batch while the attempt stores `stored`, and the room to make on the device
    /// before it runs. Batches never span two distinct source streams.
    fn next_batch(
        &mut self,
        stored: StoredBytes,
        treatment: InputTreatment,
    ) -> Option<(usize, SourceChunkBatch, Room)> {
        self.prune_empty_front();
        let hash_partitioned = treatment != InputTreatment::Reduce;
        let max_bytes = self
            .policy
            .source_adjacent_raw_source_batch_target_bytes(self.memory_policy, hash_partitioned, self.lanes)
            .max(self.largest_chunk_bytes);
        let budget_bytes = self.memory_policy.device_budget_bytes;
        let held_bytes = self.held_bytes_at_start.saturating_add(stored.device);
        let free_beside = |movable: u64| budget_bytes.saturating_sub(held_bytes.saturating_sub(movable));
        let row_bytes = self.working_set_bytes_per_row(hash_partitioned);
        let row_group_bytes = row_bytes
            .zip(self.front_row_group_rows())
            .map(|(row_bytes, rows)| rows.saturating_mul(row_bytes).saturating_mul(self.lanes as u64));
        let (free_bytes, spare) = match free_beside(stored.after_input) {
            free if row_group_bytes.is_some_and(|bytes| bytes > free) => (free_beside(stored.states), SPARE_INPUT),
            free => (free, SPARE_RUNNING_FOLDS),
        };
        let rows_within = |bytes: u64| row_bytes.map(|row_bytes| (bytes / self.lanes as u64 / row_bytes).max(1));
        let max_rows = rows_within(self.policy.source_adjacent_raw_batch_working_set_target_bytes(free_bytes));
        if let Some(fitting_rows) = rows_within(free_bytes) {
            self.split_front_chunk(fitting_rows);
        }
        let front = self.streams.front_mut()?;
        let stream_index = front.stream_index;
        let batch = match front.singleton_reason {
            Some(reason) => {
                let chunk = front.chunks.front()?.clone();
                SourceChunkBatch {
                    batch_index: 0,
                    estimated_source_read_bytes: chunk.estimated_source_read_bytes,
                    chunks: vec![chunk],
                    source_batching_reason: reason.to_string(),
                }
            },
            None => next_source_chunk_batch(front.chunks.make_contiguous(), Some(max_bytes), max_rows)?,
        };
        front.chunks.drain(..batch.chunks.len());
        self.prune_empty_front();
        let batch_index = self.batches;
        self.batches += 1;
        let batch_rows = batch.chunks.iter().map(|chunk| chunk.known_row_count).sum::<Option<u64>>();
        let lanes_bytes = row_bytes
            .zip(batch_rows)
            .map(|(row_bytes, rows)| rows.saturating_mul(row_bytes).saturating_mul(self.lanes as u64));
        let bytes = lanes_bytes.map_or(0, |bytes| held_bytes.saturating_add(bytes).saturating_sub(budget_bytes));
        Some((stream_index, SourceChunkBatch { batch_index, ..batch }, Room { bytes, spare }))
    }

    /// Rows of one row group of the front chunk, at the chunk's mean.
    fn front_row_group_rows(&self) -> Option<u64> {
        let front = self.streams.front()?.chunks.front()?;
        let row_groups = front.known_read_row_group_count()?.max(1) as u64;
        front.known_row_count.map(|rows| rows.div_ceil(row_groups))
    }

    /// `None` when neither an observation nor a planned chunk says how wide a row is.
    fn working_set_bytes_per_row(&self, hash_partitioned: bool) -> Option<u64> {
        let (decoded, staged) = if self.decoded_bytes_per_row > 0 {
            (self.decoded_bytes_per_row, self.staged_bytes_per_row)
        } else {
            let (rows, bytes) = self
                .streams
                .iter()
                .flat_map(|stream| stream.chunks.iter())
                .filter_map(|chunk| Some((chunk.known_row_count?, chunk.estimated_decoded_bytes?)))
                .fold((0u64, 0u64), |(rows, bytes), chunk| (rows + chunk.0, bytes + chunk.1));
            let decoded = bytes.checked_div(rows)?.max(1);
            (decoded, decoded)
        };
        Some(self.policy.source_adjacent_raw_batch_working_set_bytes_per_row(decoded, staged, hash_partitioned))
    }

    /// Cuts the first chunk into the fewest equal parts by row group that hold at most `max_rows`,
    /// at the chunk's mean row-group size, or one row group each. The first part goes first. The
    /// others stay one chunk, because the parts of a chunk are never combined into one batch.
    fn split_front_chunk(&mut self, max_rows: u64) {
        let Some(front_stream) = self.streams.front_mut() else { return };
        let Some(front) = front_stream.chunks.front() else { return };
        let Some(rows) = front.known_row_count.filter(|&rows| rows > max_rows) else { return };
        let part_row_groups = equal_part_row_groups(front.row_group_indexes.len(), max_rows, rows);
        if let Some((head, rest)) = split_chunk_at(front, part_row_groups) {
            front_stream.chunks.pop_front();
            front_stream.chunks.push_front(rest);
            front_stream.chunks.push_front(head);
            if let InputMeasure::Chunks { whole } = &mut self.measure {
                *whole += 1;
            }
        }
    }

    /// Keeps the widest rows seen, because files and lane completion order vary in row width.
    fn observe(&mut self, piece: &BatchPiece) {
        if piece.decoded_rows > 0 {
            self.decoded_bytes_per_row =
                self.decoded_bytes_per_row.max(piece.decoded_bytes.div_ceil(piece.decoded_rows));
            self.staged_bytes_per_row = self.staged_bytes_per_row.max(piece.staged_bytes.div_ceil(piece.decoded_rows));
        }
    }
}

#[cfg(test)]
mod tests;
