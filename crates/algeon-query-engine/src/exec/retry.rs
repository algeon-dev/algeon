//! Classification of resource failures and the retry loop of the bounded operators.
//!
//! Chunk reads, join output slices, top-k merges and final merges each shrink their own
//! working set when they see a retryable failure. This module owns what counts as retryable
//! and runs every boundary's units through [`RetryWork`]; a boundary supplies only how a unit
//! runs and how a failed unit shrinks. A step that cannot shrink but whose inputs outlive it, such
//! as a concatenation or one hash partition, runs through [`run_step`] instead, which runs it
//! again once memory may have returned to the cap. Both first move stored batches of the attempt
//! to host memory and run the rejected work again unchanged while that frees memory. The class
//! comes from the error code alone: only
//! `QueryMemoryLimitExceeded`, raised when the query-domain allocator rejects an allocation
//! against the attempt's cap, permits a smaller retry under the same grant. Physical device
//! exhaustion is terminal for the working set and is left to the caller's whole-attempt retry.

use std::collections::VecDeque;

use query_planning::execution_contracts::MemoryControlPolicy;
use query_runtime::runtime::{PinEpoch, Spare};

use super::{ExecutionContext, ExecutionMetrics, QueryError, QueryErrorCode, Result, bounded::BoundedExecutionAttempt};

/// What a bounded retry boundary may do after one typed resource failure.
///
/// The classification follows the failure's proven source. Its coarse
/// `ResourceExhausted` kind does not decide the class: only an allocation the
/// query-domain allocator rejected against this attempt's immutable cap is
/// evidence that a smaller working set can succeed inside the same grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::exec) enum ResourceFailureRecovery {
    /// The failed unit of work has been released by the boundary that owned it
    /// and the boundary may retry with a smaller batch or fan-in under the same
    /// grant, bounded by the policy's retry attempts and minimum granularity.
    ShrinkWorkingSet,
    /// Physical device exhaustion or an allocation failure without proven
    /// source. Neither proves that this attempt's working set is the cause, so
    /// the attempt fails with the original typed cause; whole-attempt retry
    /// stays with the caller after the sealed report and cleanup.
    Terminal,
    /// Not a resource failure.
    NotResource,
}

/// Classifies `error` by its code. Wrapped causes and facts are not inspected; an error
/// that wraps a query-cap rejection under another code is `NotResource`.
pub(in crate::exec) fn resource_failure_recovery(error: &QueryError) -> ResourceFailureRecovery {
    match error.code() {
        QueryErrorCode::QueryMemoryLimitExceeded => ResourceFailureRecovery::ShrinkWorkingSet,
        QueryErrorCode::DeviceOutOfMemory | QueryErrorCode::DeviceAllocationFailed => ResourceFailureRecovery::Terminal,
        _ => ResourceFailureRecovery::NotResource,
    }
}

/// True only for a query-cap rejection (`ShrinkWorkingSet`).
pub(in crate::exec) fn is_retryable_resource_error(error: &QueryError) -> bool {
    resource_failure_recovery(error) == ResourceFailureRecovery::ShrinkWorkingSet
}

/// Counts one query-cap rejection at a boundary that recovers without running a unit again,
/// such as a partitioned join that stops keeping hash tables. [`RetryWork`] counts the
/// rejections of the units it runs. Other error classes are not counted.
pub(in crate::exec) fn record_retryable_resource_error(error: &QueryError, metrics: &ExecutionMetrics) {
    if is_retryable_resource_error(error) {
        metrics.record_retry_resource_exhausted();
    }
}

/// The pending units of one bounded retry boundary, in output order.
///
/// A unit that fails with a query-cap rejection first runs again unchanged as long as moving
/// stored batches to host memory frees memory ([`RoomMaking`]). Then it goes to the boundary's
/// `shrink`, which returns the smaller units that replace it, in order, or the terminal error with
/// its retry facts. The replacements run before the units queued behind the failed one. Any other
/// error, a terminal shrink and a cancellation end the work: the pending units drop and later
/// pulls return `None`. Attempt counts and minimum sizes live in the units, because each boundary
/// bounds its retries differently.
///
/// Before a replacement runs, the boundary waits for another lane or source-read job of the
/// attempt to end, when one is running, because only work of the same attempt returns memory to
/// its cap. Each query-cap rejection counts in `retry_resource_exhausted_count`, and each unit that
/// `shrink` replaced counts in `retry_count`.
///
/// A clone is an independent cursor over the same pending units.
#[derive(Clone)]
pub(in crate::exec) struct RetryWork<U> {
    /// Operation named by a cancellation error from this boundary.
    stage: &'static str,
    pending: VecDeque<U>,
}

impl<U> RetryWork<U> {
    pub(in crate::exec) fn new(stage: &'static str, units: impl IntoIterator<Item = U>) -> Self {
        Self { stage, pending: units.into_iter().collect() }
    }

    pub(in crate::exec) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Drops every pending unit.
    pub(in crate::exec) fn clear(&mut self) {
        self.pending.clear();
    }

    /// Queues `units`, in order, before the pending ones, for a unit whose output is further
    /// work rather than a result. This is not a shrink: nothing is counted and nothing waits.
    pub(in crate::exec) fn push_front(&mut self, units: impl IntoIterator<Item = U, IntoIter: DoubleEndedIterator>) {
        for unit in units.into_iter().rev() {
            self.pending.push_front(unit);
        }
    }

    /// The pending unit at `index`, counted from the one that runs next.
    pub(in crate::exec) fn get(&self, index: usize) -> Option<&U> {
        self.pending.get(index)
    }

    /// Puts `units`, in order, in place of the pending unit at `index`. Like [`Self::push_front`]
    /// this is not a shrink: nothing is counted and nothing waits.
    pub(in crate::exec) fn replace(&mut self, index: usize, units: impl IntoIterator<Item = U>) {
        let behind = self.pending.split_off(index.min(self.pending.len()));
        self.pending.extend(units);
        self.pending.extend(behind.into_iter().skip(1));
    }

    /// Runs pending units until one produces an output, and returns it. A replacement stays
    /// pending, not yet run, until a later call asks for it. `None` means no unit is pending.
    pub(in crate::exec) fn next<T>(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        mut run: impl FnMut(&mut BoundedExecutionAttempt<'_>, &U) -> Result<T>,
        shrink: impl FnMut(&mut BoundedExecutionAttempt<'_>, U, QueryError) -> Result<Vec<U>>,
    ) -> Option<Result<T>> {
        self.next_with_peek(execution, |execution, unit, _next| run(execution, unit), shrink)
    }

    /// Like [`Self::next`], passing the next queued unit (if any) to `run` so
    /// a source driver can start reading it ahead of the current unit.
    pub(in crate::exec) fn next_with_peek<T>(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        mut run: impl FnMut(&mut BoundedExecutionAttempt<'_>, &U, Option<&U>) -> Result<T>,
        mut shrink: impl FnMut(&mut BoundedExecutionAttempt<'_>, U, QueryError) -> Result<Vec<U>>,
    ) -> Option<Result<T>> {
        let result = 'work: loop {
            let unit = self.pending.pop_front()?;
            let mut room = RoomMaking::new(execution);
            let error = loop {
                if let Err(error) = execution.context().check_cancellation(self.stage) {
                    break 'work Err(error);
                }
                let peek = self.pending.front();
                let error = match run(execution, &unit, peek) {
                    Ok(output) => return Some(Ok(output)),
                    Err(error) => error,
                };
                if !is_retryable_resource_error(&error) {
                    break 'work Err(error);
                }
                execution.metrics().record_retry_resource_exhausted();
                if execution.context().release_read_ahead() {
                    continue;
                }
                match room.after(execution, &error) {
                    Ok(true) => {},
                    Ok(false) => break room.annotate(error),
                    Err(error) => break 'work Err(error),
                }
            };
            let replacements = match shrink(execution, unit, error) {
                Ok(replacements) => replacements,
                Err(error) => break Err(error),
            };
            debug_assert!(!replacements.is_empty(), "a shrunk unit is replaced by at least one unit");
            execution.metrics().record_unit_shrink();
            self.push_front(replacements);
            if let Err(error) = execution.wait_for_attempt_job_end(None, self.stage) {
                break Err(error);
            }
        };
        self.pending.clear();
        Some(result)
    }

    /// Runs every pending unit and returns the outputs in order. The first error that ends the
    /// work drops the outputs produced so far.
    pub(in crate::exec) fn run_to_end<T>(
        mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        mut run: impl FnMut(&mut BoundedExecutionAttempt<'_>, &U) -> Result<T>,
        mut shrink: impl FnMut(&mut BoundedExecutionAttempt<'_>, U, QueryError) -> Result<Vec<U>>,
    ) -> Result<Vec<T>> {
        let mut outputs = Vec::with_capacity(self.pending.len());
        while let Some(output) = self.next(execution, &mut run, &mut shrink) {
            outputs.push(output?);
        }
        Ok(outputs)
    }
}

/// Runs one step of a bounded operator, and runs it again after a query-cap rejection when memory
/// was freed or may have returned to the cap: when moving stored batches to host memory freed some
/// ([`RoomMaking`]), when another lane or source-read job of the attempt ended since the run began,
/// at once, or else when a running one ends. With nothing freed, no other job running and none
/// ended, the rejection is returned. Any other error is returned at once.
///
/// A step reads its inputs and owns only what it produces, so a rejected run leaves its inputs as
/// they were. The caller releases the inputs after the step succeeds, before it starts the next
/// one, so a sequence of steps holds no more memory at once than the same work without retries.
/// Each query-cap rejection counts in `retry_resource_exhausted_count`. `stage` names the wait in a
/// cancellation error.
pub(in crate::exec) fn run_step<T>(
    execution: &mut BoundedExecutionAttempt<'_>,
    stage: &'static str,
    mut step: impl FnMut(&mut BoundedExecutionAttempt<'_>) -> Result<T>,
) -> Result<T> {
    let mut room = RoomMaking::new(execution);
    loop {
        let since = execution.attempt_jobs_ended();
        let error = match step(execution) {
            Ok(output) => return Ok(output),
            Err(error) => error,
        };
        if !is_retryable_resource_error(&error) {
            return Err(error);
        }
        execution.metrics().record_retry_resource_exhausted();
        if execution.context().release_read_ahead() {
            continue;
        }
        if !room.after(execution, &error)? && !execution.wait_for_attempt_job_end(Some(since), stage)? {
            return Err(room.annotate(error));
        }
    }
}

/// Moving stored batches of the attempt to host memory for one unit or step after its query-cap
/// rejections.
///
/// Each rejection asks for the bytes the rejected allocation asked for, doubled for each earlier
/// request, and at most the grant. Once a request for the whole grant was made, a further
/// rejection moves nothing, so two units that evict each other's inputs in turn cannot run again
/// without end. The batches pinned since the work began stay, because the work read them.
struct RoomMaking {
    since: PinEpoch,
    requests: u32,
    asked_for_grant: bool,
    pin_failure: Option<QueryError>,
}

impl RoomMaking {
    fn new(execution: &BoundedExecutionAttempt<'_>) -> Self {
        Self { since: execution.pin_epoch(), requests: 0, asked_for_grant: false, pin_failure: None }
    }

    /// Moves batches after the rejection `error` and returns whether that freed memory. A
    /// rejection that names no request size frees nothing.
    fn after(&mut self, execution: &BoundedExecutionAttempt<'_>, error: &QueryError) -> Result<bool> {
        if self.asked_for_grant {
            return Ok(false);
        }
        let requested = error.context().failed_allocation_bytes.unwrap_or(0);
        let grant = execution.device_budget_bytes();
        let bytes = requested.saturating_mul(1u64.checked_shl(self.requests).unwrap_or(u64::MAX)).min(grant);
        self.asked_for_grant = bytes == grant;
        self.requests += 1;
        let eviction = execution.evict(bytes, Spare::PinnedSince(self.since))?;
        if self.pin_failure.is_none() {
            self.pin_failure = eviction.pin_failure;
        }
        Ok(eviction.freed_bytes > 0)
    }

    /// `error`, which ends the room making, with the failure to pin host memory that kept stored
    /// batches on the device, so that a host that cannot pin its HOST limit is visible.
    fn annotate(&self, error: QueryError) -> QueryError {
        match &self.pin_failure {
            Some(failure) => error.with_fact_if_absent("host_spill_pin_failure", failure.message()),
            None => error,
        }
    }
}

/// How far a bounded retry boundary may go: at most `max_attempts` tries of
/// one unit, and no source split below `min_split_row_groups` row groups.
/// Context construction validates both policy fields as nonzero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::exec) struct RetryLimits {
    pub(in crate::exec) max_attempts: usize,
    pub(in crate::exec) min_split_row_groups: usize,
}

impl RetryLimits {
    pub(in crate::exec) fn of(context: &ExecutionContext) -> Self {
        let MemoryControlPolicy { max_retry_attempts, min_retry_chunk_row_groups, .. } =
            context.memory_control_policy();
        Self { max_attempts: max_retry_attempts, min_split_row_groups: min_retry_chunk_row_groups }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn error(code: QueryErrorCode) -> QueryError {
        QueryError::new(code, "query_engine.retry.test", "typed resource failure")
    }

    #[test]
    fn query_cap_rejections_shrink_and_device_failures_are_terminal() {
        assert_eq!(
            resource_failure_recovery(&error(QueryErrorCode::QueryMemoryLimitExceeded)),
            ResourceFailureRecovery::ShrinkWorkingSet
        );
        assert_eq!(
            resource_failure_recovery(&error(QueryErrorCode::DeviceOutOfMemory)),
            ResourceFailureRecovery::Terminal
        );
        assert_eq!(
            resource_failure_recovery(&error(QueryErrorCode::DeviceAllocationFailed)),
            ResourceFailureRecovery::Terminal
        );
        assert_eq!(
            resource_failure_recovery(&error(QueryErrorCode::RapidsDependencyFailure)),
            ResourceFailureRecovery::NotResource
        );
        assert!(is_retryable_resource_error(&error(QueryErrorCode::QueryMemoryLimitExceeded)));
        assert!(!is_retryable_resource_error(&error(QueryErrorCode::DeviceOutOfMemory)));
    }

    #[test]
    fn retry_evidence_counts_only_recoverable_failures() {
        let metrics = ExecutionMetrics::detached("retry-evidence");
        record_retryable_resource_error(&error(QueryErrorCode::QueryMemoryLimitExceeded), &metrics);
        record_retryable_resource_error(&error(QueryErrorCode::DeviceOutOfMemory), &metrics);
        record_retryable_resource_error(&error(QueryErrorCode::DeviceAllocationFailed), &metrics);
        assert_eq!(metrics.snapshot().retry_resource_exhausted_count, 1);
    }
}

#[cfg(test)]
mod work_tests {
    use cudf::{DataFrame, testing::run_named_cases};
    use query_runtime::runtime::{AttemptBatchStore, NextUse, StandaloneConfig, StoredBatch, resident::GpuDataFrame};

    use super::*;

    const STAGE: &str = "query_engine.retry.work_test";

    fn cap_rejection(size: u32) -> QueryError {
        QueryError::new(QueryErrorCode::QueryMemoryLimitExceeded, STAGE, "query cap rejected the unit")
            .with_fact("size", size)
    }

    /// Runs `units` where a unit larger than 1 is rejected at the query cap and shrinks by halving,
    /// an odd unit first losing one, and records every run in order.
    struct Halving {
        runs: Vec<u32>,
    }

    impl Halving {
        fn run(&mut self, size: u32) -> Result<u32> {
            self.runs.push(size);
            if size > 1 { Err(cap_rejection(size)) } else { Ok(size) }
        }

        fn shrink(size: u32) -> Vec<u32> {
            if size % 2 == 1 { vec![size - 1] } else { vec![size / 2, size / 2] }
        }
    }

    fn context() -> ExecutionContext {
        ExecutionContext::standalone(StandaloneConfig::default()).expect("standalone execution context")
    }

    /// A context whose stored batches may take 64 MiB of host memory.
    fn spilling_context() -> ExecutionContext {
        let config = StandaloneConfig { host_spill_limit_bytes: 64 << 20, ..StandaloneConfig::default() };
        ExecutionContext::standalone(config).expect("standalone execution context")
    }

    /// Stores 1,000 Int64 values read at `next_use`, and returns the handle with its bytes.
    fn store_batch(context: &ExecutionContext, next_use: NextUse) -> (StoredBatch, u64) {
        let runtime = context.runtime().expect("context runtime");
        let values = (0..1_000i64).collect::<Vec<_>>();
        let frame = DataFrame::from_series([("v", runtime.series(&values).expect("upload"))]).expect("frame");
        let bytes = frame.host_layout_bytes().expect("layout") as u64;
        (context.attempt_batches().insert(GpuDataFrame::new(frame), bytes, next_use), bytes)
    }

    fn on_device(store: &AttemptBatchStore) -> u64 {
        store.usage().stored_bytes
    }

    fn replacements_run_in_order_before_the_units_behind_them() {
        let context = context();
        let metrics = ExecutionMetrics::detached("retry-work-order");
        let mut execution = BoundedExecutionAttempt::new(&context, context.device_budget_bytes(), &metrics);
        let mut halving = Halving { runs: Vec::new() };
        let mut next_label = 0;
        let outputs = RetryWork::new(STAGE, [3, 1])
            .run_to_end(
                &mut execution,
                |_, &size| {
                    halving.run(size).map(|size| {
                        next_label += 1;
                        (next_label, size)
                    })
                },
                |_, size, _| Ok(Halving::shrink(size)),
            )
            .expect("every unit shrinks to a size that runs");

        assert_eq!(halving.runs, [3, 2, 1, 1, 1], "a one-unit and a two-unit shrink run before the queued unit");
        assert_eq!(outputs, [(1, 1), (2, 1), (3, 1)]);
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.retry_resource_exhausted_count, 2);
        assert_eq!(snapshot.retry_count, 2);
    }

    fn a_pull_runs_no_replacement_before_the_previous_output_is_taken() {
        let context = context();
        let metrics = ExecutionMetrics::detached("retry-work-pull");
        let mut execution = BoundedExecutionAttempt::new(&context, context.device_budget_bytes(), &metrics);
        let mut work = RetryWork::new(STAGE, [2]);
        let mut runs = Vec::new();
        let mut pull = |work: &mut RetryWork<u32>, execution: &mut BoundedExecutionAttempt<'_>| {
            work.next(
                execution,
                |_, &size| {
                    runs.push(size);
                    if size > 1 { Err(cap_rejection(size)) } else { Ok(runs.len()) }
                },
                |_, size, _| Ok(Halving::shrink(size)),
            )
        };

        assert_eq!(pull(&mut work, &mut execution).expect("a unit is pending").expect("the first half runs"), 2);
        assert!(!work.is_empty(), "the second half stays pending");
        assert_eq!(pull(&mut work, &mut execution).expect("a unit is pending").expect("the second half runs"), 3);
        assert!(pull(&mut work, &mut execution).is_none());
        assert_eq!(runs, [2, 1, 1]);
    }

    fn a_terminal_shrink_drops_the_pending_units() {
        let context = context();
        let metrics = ExecutionMetrics::detached("retry-work-terminal");
        let mut execution = BoundedExecutionAttempt::new(&context, context.device_budget_bytes(), &metrics);
        let mut work = RetryWork::new(STAGE, [2, 1]);
        let mut runs = Vec::new();
        let error = work
            .next(
                &mut execution,
                |_, &size| {
                    runs.push(size);
                    if size > 1 { Err(cap_rejection(size)) } else { Ok(size) }
                },
                |_, _, error| Err(error.with_fact("retry_action", "test_floor")),
            )
            .expect("a unit is pending")
            .expect_err("the shrink ends the work");

        assert_eq!(error.code(), QueryErrorCode::QueryMemoryLimitExceeded);
        assert_eq!(error.fact_value("retry_action"), Some("test_floor"));
        assert!(work.is_empty(), "the unit queued behind the failure is dropped");
        assert_eq!(runs, [2]);
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.retry_resource_exhausted_count, 1);
        assert_eq!(snapshot.retry_count, 0);
    }

    fn other_errors_and_device_exhaustion_end_the_work_without_a_shrink() {
        for code in
            [QueryErrorCode::DeviceOutOfMemory, QueryErrorCode::DeviceAllocationFailed, QueryErrorCode::InvalidPlan]
        {
            let context = context();
            let metrics = ExecutionMetrics::detached("retry-work-terminal-class");
            let mut execution = BoundedExecutionAttempt::new(&context, context.device_budget_bytes(), &metrics);
            let mut work = RetryWork::new(STAGE, [2, 1]);
            let error = work
                .next(
                    &mut execution,
                    |_, _| -> Result<u32> { Err(QueryError::new(code, STAGE, "not a query-cap rejection")) },
                    |_, _, _| panic!("{code:?} must not shrink the unit"),
                )
                .expect("a unit is pending")
                .expect_err("the error ends the work");

            assert_eq!(error.code(), code);
            assert!(work.is_empty(), "{code:?} drops the pending units");
            assert_eq!(metrics.snapshot().retry_resource_exhausted_count, 0, "{code:?} is no retry evidence");
        }
    }

    fn cancellation_ends_the_work_before_the_next_unit() {
        let context = context();
        let metrics = ExecutionMetrics::detached("retry-work-cancel");
        let mut execution = BoundedExecutionAttempt::new(&context, context.device_budget_bytes(), &metrics);
        let mut runs = Vec::new();
        let error = RetryWork::new(STAGE, [1, 1])
            .run_to_end(
                &mut execution,
                |execution, &size| {
                    runs.push(size);
                    execution.context().cancellation().cancel();
                    Ok(size)
                },
                |_, _, _| panic!("no unit fails"),
            )
            .expect_err("the cancellation ends the work");

        assert_eq!(error.code(), QueryErrorCode::Cancelled);
        assert_eq!(runs, [1], "the unit after the cancellation does not run");
    }

    fn a_rejected_step_runs_again_after_a_peer_job_ends() {
        let context = context();
        let metrics = ExecutionMetrics::detached("retry-step-peer");
        let mut execution = BoundedExecutionAttempt::new(&context, context.device_budget_bytes(), &metrics);
        let mut peer = Some(context.begin_attempt_job());
        let mut runs = 0;
        let output = run_step(&mut execution, STAGE, |_| {
            runs += 1;
            if runs > 1 {
                return Ok(runs);
            }
            // The peer ends while the step runs, before the wait starts, and must not be missed.
            drop(peer.take());
            Err(cap_rejection(1))
        })
        .expect("the second run fits");

        assert_eq!(output, 2);
        assert_eq!(metrics.snapshot().retry_resource_exhausted_count, 1);
    }

    /// A unit on a lane reads one stored batch, which is read last, and the query cap rejects
    /// it twice. Each rejection moves other batches to host memory, the second twice as many bytes
    /// as the first, and the unit runs again unchanged. What it read stays on the device.
    fn a_rejected_unit_on_a_lane_moves_other_batches_and_runs_again_unchanged() {
        let context = spilling_context();
        let metrics = ExecutionMetrics::detached("retry-work-evict");
        let store = context.attempt_batches();
        let (read, bytes) = store_batch(&context, NextUse::new(1, 0));
        let waiting = (0..4).map(|_| store_batch(&context, NextUse::new(0, 0)).0).collect::<Vec<_>>();
        let lease = context.try_acquire_attempt_work_lease(|| None).expect("work lease").expect("lease");
        // The test thread stands for the coordinator, which answers between its own steps.
        let coordinator = BoundedExecutionAttempt::new(&context, context.device_budget_bytes(), &metrics);
        let room_service = |bytes, spare| coordinator.evict(bytes, spare);
        let mut lane = BoundedExecutionAttempt::for_lane(
            lease.context(),
            context.device_budget_bytes(),
            &metrics,
            &room_service,
            lease.context().begin_attempt_job(),
        );
        let mut device_bytes = Vec::new();
        let outputs = RetryWork::new(STAGE, [2])
            .run_to_end(
                &mut lane,
                |lane, &size| {
                    let pin = read.pin(lane.metrics())?;
                    device_bytes.push(on_device(store));
                    if device_bytes.len() < 3 {
                        return Err(cap_rejection(size).with_failed_allocation_bytes(bytes));
                    }
                    Ok(pin.frame().num_rows())
                },
                |_, _, _| panic!("a unit that eviction let through is not shrunk"),
            )
            .expect("the third run fits");

        assert_eq!(outputs, [1_000]);
        assert_eq!(device_bytes, [5 * bytes, 4 * bytes, 2 * bytes]);
        let snapshot = metrics.snapshot();
        assert_eq!((snapshot.retry_resource_exhausted_count, snapshot.retry_count), (2, 0));
        assert_eq!(snapshot.host_spilled_batches, 3);
        drop(waiting);
        assert_eq!(store.usage().host_bytes, 0);
    }

    /// A step that the query cap rejects with no peer job running runs again once a stored batch
    /// moved to host memory, and fails at once when nothing can move.
    fn a_rejected_step_runs_again_once_a_stored_batch_moved() {
        let context = spilling_context();
        let metrics = ExecutionMetrics::detached("retry-step-evict");
        let mut execution = BoundedExecutionAttempt::new(&context, context.device_budget_bytes(), &metrics);
        let (_waiting, bytes) = store_batch(&context, NextUse::new(0, 0));
        let mut runs = 0;
        let error = run_step(&mut execution, STAGE, |_| -> Result<u32> {
            runs += 1;
            Err(cap_rejection(1).with_failed_allocation_bytes(bytes))
        })
        .expect_err("nothing more can move");

        assert_eq!(error.code(), QueryErrorCode::QueryMemoryLimitExceeded);
        assert_eq!(runs, 2, "the step runs again after the move and fails once nothing moves");
        assert_eq!(on_device(context.attempt_batches()), 0);
        assert_eq!(metrics.snapshot().retry_resource_exhausted_count, 2);
    }

    /// Each run of a step stores a new batch, as another lane would, and the query cap rejects the
    /// step every time, so each eviction frees memory. The requests double from one batch's bytes
    /// to the 8-batch grant, and the rejection after that request goes to the wait, which fails
    /// with no peer running.
    fn reruns_after_evictions_end_once_the_whole_grant_was_requested() {
        let context = spilling_context();
        let metrics = ExecutionMetrics::detached("retry-step-bound");
        let (first, bytes) = store_batch(&context, NextUse::new(0, 0));
        let mut execution = BoundedExecutionAttempt::new(&context, 8 * bytes, &metrics);
        let mut stored = vec![first];
        let mut runs = 0;
        let outcome = run_step(&mut execution, STAGE, |_| {
            runs += 1;
            if runs == 20 {
                return Ok(runs);
            }
            stored.push(store_batch(&context, NextUse::new(0, 0)).0);
            Err(cap_rejection(1).with_failed_allocation_bytes(bytes))
        });

        assert_eq!(outcome.err().map(|error| error.code()), Some(QueryErrorCode::QueryMemoryLimitExceeded));
        assert_eq!(runs, 5, "requests of 1, 2, 4 and 8 batches, then the wait");
    }

    fn a_rejected_step_without_a_peer_fails_at_once() {
        let context = context();
        let metrics = ExecutionMetrics::detached("retry-step-alone");
        let mut execution = BoundedExecutionAttempt::new(&context, context.device_budget_bytes(), &metrics);
        let mut runs = 0;
        let error = run_step(&mut execution, STAGE, |_| -> Result<u32> {
            runs += 1;
            Err(cap_rejection(1))
        })
        .expect_err("no memory can return");

        assert_eq!(error.code(), QueryErrorCode::QueryMemoryLimitExceeded);
        assert_eq!(runs, 1);
        assert_eq!(metrics.snapshot().retry_resource_exhausted_count, 1);
    }

    #[test]
    fn retry_work_cases() {
        run_named_cases(&[
            (
                "exec::retry::work_tests::a_rejected_step_runs_again_after_a_peer_job_ends",
                a_rejected_step_runs_again_after_a_peer_job_ends,
            ),
            (
                "exec::retry::work_tests::a_rejected_step_without_a_peer_fails_at_once",
                a_rejected_step_without_a_peer_fails_at_once,
            ),
            (
                "exec::retry::work_tests::a_rejected_step_runs_again_once_a_stored_batch_moved",
                a_rejected_step_runs_again_once_a_stored_batch_moved,
            ),
            (
                "exec::retry::work_tests::reruns_after_evictions_end_once_the_whole_grant_was_requested",
                reruns_after_evictions_end_once_the_whole_grant_was_requested,
            ),
            (
                "exec::retry::work_tests::a_rejected_unit_on_a_lane_moves_other_batches_and_runs_again_unchanged",
                a_rejected_unit_on_a_lane_moves_other_batches_and_runs_again_unchanged,
            ),
            (
                "exec::retry::work_tests::replacements_run_in_order_before_the_units_behind_them",
                replacements_run_in_order_before_the_units_behind_them,
            ),
            (
                "exec::retry::work_tests::a_pull_runs_no_replacement_before_the_previous_output_is_taken",
                a_pull_runs_no_replacement_before_the_previous_output_is_taken,
            ),
            (
                "exec::retry::work_tests::a_terminal_shrink_drops_the_pending_units",
                a_terminal_shrink_drops_the_pending_units,
            ),
            (
                "exec::retry::work_tests::other_errors_and_device_exhaustion_end_the_work_without_a_shrink",
                other_errors_and_device_exhaustion_end_the_work_without_a_shrink,
            ),
            (
                "exec::retry::work_tests::cancellation_ends_the_work_before_the_next_unit",
                cancellation_ends_the_work_before_the_next_unit,
            ),
        ]);
    }
}
