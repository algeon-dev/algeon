//! One source batch read kept ahead of a join-leaf consumer (single- or
//! multi-chunk batches).
//!
//! When two attempt auxiliary permits are free, starting batch N+1 before
//! joining batch N overlaps consecutive S3/storage fetches and GPU decodes
//! while holding at most two batches live in VRAM (batch N + batch N+1).
//! When only one auxiliary permit is free, batch N+1 starts right after batch
//! N finishes and releases its permit, overlapping batch N+1's fetch with
//! batch N's stages and downstream consumer. When no permit is free, or inside
//! a work lease context, reads run inline serially without blocking.
//!
//! Read-ahead is strictly optional work: admission checks device grant
//! headroom beside the required read it overlaps, missing permits skip
//! cleanly, a prefetch rejected by the query memory cap is dropped and read
//! inline with full split-retry, one that exhausts the device is dropped, read
//! inline and ends the read-ahead, any other prefetch failure is returned as
//! the batch's error, and cancellation stops promptly.
//!
//! `ExecutionContext::release_read_ahead` (called on any query-cap retry)
//! joins and discards the pending read and pauses the slot. The consumer
//! resumes it once a unit of its required work has completed (`resume`), so the
//! retries of one unit never restart the read whose memory they asked for.
//! `release` and `Drop` discard the pending read and stop the slot for good.

use std::sync::{
    Arc, Mutex, MutexGuard, PoisonError, Weak,
    atomic::{AtomicUsize, Ordering},
};

use query_planning::error::QueryErrorCode;
use query_runtime::runtime::ReadAheadRelease;

use super::{
    BoundedExecutionAttempt, ExecutionContext, ExecutionMetrics, LocalParquetSource, Result, SourceChunk,
    SourceChunkBatch,
    read_sizing::SourceReadSizing,
    retry::{is_retryable_chunk_error, read_ahead_failure_leaves_required_read},
    source_budget::source_read_ahead_admitted,
};
use crate::exec::source::{ScheduledLocalParquetRead, ScheduledLocalParquetReadOutput, ScheduledSourceRead};

pub(in crate::exec::bounded) const JOIN_LEAF_READ_AHEAD_BOUNDARY: &str = "join_source_read_prefetch";

/// Identity of one chunk a pending read covers. A retry split keeps the chunk
/// index and changes the row groups, so both take part.
#[derive(PartialEq, Eq)]
struct ReadAheadChunkKey {
    chunk_index: usize,
    file_index: usize,
    row_group_indexes: Vec<usize>,
}

fn read_ahead_keys(chunks: &[SourceChunk]) -> Vec<ReadAheadChunkKey> {
    chunks
        .iter()
        .map(|chunk| ReadAheadChunkKey {
            chunk_index: chunk.chunk_index,
            file_index: chunk.file_index,
            row_group_indexes: chunk.row_group_indexes.clone(),
        })
        .collect()
}

/// Whether the slot starts reads. `Paused` and `Stopped` both start none; only `Paused` ends.
#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum ReadAheadMode {
    #[default]
    Running,
    /// The required work was rejected by the query cap and took the slot's memory back.
    Paused,
    /// The owner released the slot, or the device had no room for a read.
    Stopped,
}

#[derive(Default)]
struct ReadAheadState {
    pending: Option<(Vec<ReadAheadChunkKey>, ScheduledLocalParquetRead)>,
    mode: ReadAheadMode,
}

struct ReadAheadSlot {
    context: ExecutionContext,
    metrics: ExecutionMetrics,
    state: Mutex<ReadAheadState>,
    next_attempt: AtomicUsize,
}

impl ReadAheadSlot {
    fn lock(&self) -> MutexGuard<'_, ReadAheadState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Joins and discards the pending read and leaves the slot in `mode`, unless it has stopped.
    fn release_pending(&self, mode: ReadAheadMode) -> bool {
        let pending = {
            let mut state = self.lock();
            if state.mode != ReadAheadMode::Stopped {
                state.mode = mode;
            }
            state.pending.take()
        };
        let Some((_, read)) = pending else {
            return false;
        };
        read.abandon_in(&self.context, &self.metrics);
        true
    }
}

impl ReadAheadRelease for ReadAheadSlot {
    fn release(&self) -> bool {
        self.release_pending(ReadAheadMode::Paused)
    }
}

/// Optional single-slot background read-ahead for a join-leaf batch stream.
pub(in crate::exec::bounded) struct SourceReadAhead {
    slot: Arc<ReadAheadSlot>,
    budget_boundary: &'static str,
}

impl SourceReadAhead {
    /// Creates a registered read-ahead slot when prefetch is enabled and the
    /// context is not itself an attempt work lease.
    pub(in crate::exec::bounded) fn try_new(
        execution: &BoundedExecutionAttempt<'_>,
        budget_boundary: &'static str,
    ) -> Option<Self> {
        let context = execution.context();
        if !context.source_scheduler_policy().enables_prefetch() || context.is_attempt_work_lease_context() {
            return None;
        }
        let slot = Arc::new(ReadAheadSlot {
            context: context.clone(),
            metrics: execution.metrics().clone(),
            state: Mutex::new(ReadAheadState::default()),
            next_attempt: AtomicUsize::new(1),
        });
        let registered: Weak<dyn ReadAheadRelease> = Arc::downgrade(&slot) as Weak<dyn ReadAheadRelease>;
        context.register_read_ahead(registered);
        Some(Self { slot, budget_boundary })
    }

    /// Whether the slot starts reads: neither paused by a rejected required unit nor stopped.
    pub(in crate::exec::bounded) fn is_running(&self) -> bool {
        self.slot.lock().mode == ReadAheadMode::Running
    }

    /// Whether the pending read covers exactly `chunks`.
    pub(in crate::exec::bounded) fn is_reading(&self, chunks: &[SourceChunk]) -> bool {
        self.slot.lock().pending.as_ref().is_some_and(|(keys, _)| *keys == read_ahead_keys(chunks))
    }

    /// Lets a paused slot start reads again. The consumer calls it after a unit of its required
    /// work has completed.
    pub(in crate::exec::bounded) fn resume(&self) {
        let mut state = self.slot.lock();
        if state.mode == ReadAheadMode::Paused {
            state.mode = ReadAheadMode::Running;
        }
    }

    /// Resolves `current_chunks` from any matching pending read and starts
    /// `next_batch` ahead of the consumer.
    ///
    /// When `current_chunks` is already pending (holding one auxiliary permit)
    /// and `next_batch` is present, this first tries to start `next_batch` on
    /// a second free permit before awaiting `current_chunks`, keeping two S3
    /// reads overlapped while holding at most two batches in memory. If no
    /// second permit is free yet, it awaits `current_chunks` (freeing its
    /// permit) and then starts `next_batch` on the freed permit.
    ///
    /// `sizing` gives the working set a read needs. A read of `next_batch` that starts while
    /// `current_chunks` is still to be read, or still being read, is admitted beside the whole
    /// working set of `current_chunks`.
    pub(in crate::exec::bounded) fn take_and_prefetch_next(
        &self,
        execution: &BoundedExecutionAttempt<'_>,
        source: &LocalParquetSource,
        current_chunks: &[SourceChunk],
        next_batch: Option<SourceChunkBatch>,
        reader_dynamic_filter_count: usize,
        sizing: &SourceReadSizing,
    ) -> Result<Option<ScheduledLocalParquetReadOutput>> {
        let current_working_set = sizing.working_set_bytes(current_chunks).unwrap_or(0);
        let start = |next: SourceChunkBatch, outstanding_bytes: u64, record_skip: bool| {
            self.try_start(execution, source, next, reader_dynamic_filter_count, sizing, outstanding_bytes, record_skip)
        };
        let current_keys = read_ahead_keys(current_chunks);
        let pending = {
            let mut state = self.slot.lock();
            state.pending.take()
        };

        let matching = match pending {
            Some((keys, read)) if keys == current_keys => Some(read),
            Some((_, mismatched)) => {
                mismatched.abandon_in(&self.slot.context, &self.slot.metrics);
                None
            },
            None => None,
        };

        if let Some(current_read) = matching {
            // Try starting `next_batch` before awaiting `current_read` so two
            // auxiliary permits overlap consecutive remote fetches without
            // counting a skip if only one permit exists. `current_read` has
            // already left the slot, so the guard joins it on error or unwind:
            // neither `release` nor `Drop` can reach it any more.
            let mut current_guard = DetachedReadGuard { slot: &self.slot, read: Some(current_read) };
            let started_early = match &next_batch {
                Some(next) => start(next.clone(), current_working_set, false)?,
                None => false,
            };
            let current_read = current_guard.take();

            let output = match current_read.finish() {
                Ok(output) => output,
                // A query-cap rejection of the optional read leaves the batch
                // to the caller's inline read and its split retry. The read
                // started early is joined first, because the retry needs the
                // memory it holds.
                Err(error) if is_retryable_chunk_error(&error) => {
                    self.slot.metrics.record_source_read_prefetch_abandoned();
                    self.abandon_pending();
                    // The read was admitted and still did not fit, so the units behind it are
                    // sized as if this one needed twice its share.
                    sizing.observe_rejection(current_chunks);
                    return Ok(None);
                },
                // The device had no room for the optional read, which the headroom check
                // against the grant cannot see. Read this batch inline and stop reading ahead,
                // because each further failure would first synchronize the whole device.
                Err(error) if read_ahead_failure_leaves_required_read(&error) => {
                    self.slot.metrics.record_source_read_prefetch_abandoned();
                    self.release();
                    return Ok(None);
                },
                // Any other failure (worker panic, readiness synchronize,
                // device fault, source I/O, cancellation) is the batch's own
                // error and keeps its facts; abandon any early-started next
                // batch now so it does not hold a permit or VRAM until drop.
                Err(error) => {
                    self.abandon_pending();
                    return Err(error);
                },
            };
            self.slot.metrics.record_source_read_prefetch_completed();
            if !started_early && let Some(next) = next_batch {
                // `current_read` just released its auxiliary permit and its
                // output is allocated; start `next_batch` now so it overlaps
                // stages and consumer work.
                let _ = start(next, 0, true)?;
            }
            return Ok(Some(output));
        }

        // No pending read for `current_chunks`: start `next_batch` on a free
        // auxiliary permit right before the caller reads `current_chunks`
        // inline on the coordinator so both reads overlap.
        if let Some(next) = next_batch {
            let _ = start(next, current_working_set, true)?;
        }
        Ok(None)
    }

    #[expect(clippy::too_many_arguments, reason = "one optional read: its source, batch and admission inputs")]
    fn try_start(
        &self,
        execution: &BoundedExecutionAttempt<'_>,
        source: &LocalParquetSource,
        batch: SourceChunkBatch,
        reader_dynamic_filter_count: usize,
        sizing: &SourceReadSizing,
        outstanding_bytes: u64,
        record_skip: bool,
    ) -> Result<bool> {
        {
            let state = self.slot.lock();
            if state.mode != ReadAheadMode::Running || state.pending.is_some() {
                return Ok(false);
            }
        }
        let metrics = execution.metrics();
        if !source_read_ahead_admitted(execution.context(), &batch, sizing, outstanding_bytes) {
            if record_skip {
                metrics.record_source_read_prefetch_skipped();
            }
            return Ok(false);
        }
        let keys = read_ahead_keys(&batch.chunks);
        let chunk_count = batch.chunk_count();
        let read = ScheduledSourceRead {
            source: source.clone(),
            batch,
            budget_bytes: execution.device_budget_bytes(),
            budget_boundary: self.budget_boundary,
            reader_dynamic_filter_count,
        };
        let attempt = self.slot.next_attempt.fetch_add(1, Ordering::Relaxed);
        let spawned = match ScheduledLocalParquetRead::spawn_batch_prefetch(
            execution.context().clone(),
            metrics.clone(),
            read,
            attempt,
        ) {
            Ok(Some(read)) => read,
            Err(error) if error.code() == QueryErrorCode::Cancelled => return Err(error),
            Ok(None) | Err(_) => {
                if record_skip {
                    metrics.record_source_read_prefetch_skipped();
                }
                return Ok(false);
            },
        };
        for _ in 0..chunk_count {
            metrics.record_source_chunk_attempt();
        }
        metrics.record_source_read_prefetch_started();
        let released_while_starting = {
            let mut state = self.slot.lock();
            if state.mode != ReadAheadMode::Running {
                Some(spawned)
            } else {
                state.pending = Some((keys, spawned));
                None
            }
        };
        if let Some(read) = released_while_starting {
            read.abandon_in(execution.context(), metrics);
            return Ok(false);
        }
        Ok(true)
    }

    /// Joins and discards any pending read; later batches may still start one.
    fn abandon_pending(&self) {
        let pending = self.slot.lock().pending.take();
        if let Some((_, read)) = pending {
            read.abandon_in(&self.slot.context, &self.slot.metrics);
        }
    }

    /// Joins and discards any pending read and stops starting further reads for good.
    pub(in crate::exec::bounded) fn release(&self) -> bool {
        self.slot.release_pending(ReadAheadMode::Stopped)
    }
}

/// Joins a detached read if `try_start` returns an error or unwinds before
/// `current_read.finish()` takes ownership of it.
struct DetachedReadGuard<'a> {
    slot: &'a ReadAheadSlot,
    read: Option<ScheduledLocalParquetRead>,
}

impl DetachedReadGuard<'_> {
    fn take(&mut self) -> ScheduledLocalParquetRead {
        self.read.take().expect("detached read guard taken once")
    }
}

impl Drop for DetachedReadGuard<'_> {
    fn drop(&mut self) {
        if let Some(read) = self.read.take() {
            read.abandon_in(&self.slot.context, &self.slot.metrics);
        }
    }
}

impl Drop for SourceReadAhead {
    fn drop(&mut self) {
        self.slot.release_pending(ReadAheadMode::Stopped);
    }
}
