//! The chunk window: dispatching owned work to execution lanes and committing
//! outputs back on the coordinator in dispatch order.
//!
//! The coordinator keeps at most `width` chunks either dispatched or awaiting
//! commit. Each chunk job is `AttemptWork` blocking work on the pool,
//! runs on the lane's leased stream, and returns a private output plus a CUDA
//! event recorded after its last enqueue. The coordinator commits outputs in
//! ordinal order and synchronizes each event before the commit, so a device
//! fault from lane `k` surfaces as chunk `k`'s error and never reaches a
//! later, unrelated fence. Nothing enters coordinator state until that fence
//! returns, which keeps source retry correct: a chunk whose
//! partials were committed can never be replayed.
//!
//! One thread at a time submits to a stream. The coordinator moves the frames
//! a chunk owns onto an idle lane before it submits the chunk's job, and the
//! lane's worker alone submits to the lane's stream until the job returns.
//! The worker never submits to the coordinator's stream: a job that needs
//! stored batches moved to host memory asks the coordinator, which moves them
//! between two of its own steps.
//!
//! A lane stays with its chunk from dispatch until that chunk's commit
//! returns. While the output waits for a smaller ordinal, nothing else may
//! submit to the lane's stream: the coordinator still has to move the output
//! onto its own stream, and that handoff records an event and releases
//! buffers on the lane stream. A lane that took new work at completion would
//! have a worker submitting to the stream at the same time.
//!
//! On cancellation, a commit failure, a saturated pool or a lane panic the
//! window aborts: completed outputs still have their events synchronized (for
//! attribution) and are dropped, and `ChunkFlights::drop` joins every job
//! still running before the run can return its lane leases. The run returns
//! the first failure it observed. A job joined during that drain may fail on
//! its own; that is the job's outcome, not a cleanup step, and only failed
//! fences are recorded as cleanup failures.

use std::{
    cell::RefCell,
    collections::BTreeMap,
    sync::{Arc, mpsc},
};

use cudf::{
    Error as CudfError, ReadGrant,
    runtime::{CudaStream, event::CudaEvent},
};
use query_planning::error::{QueryError, QueryErrorCode, Result};
use query_runtime::{
    native_error::cudf_query_error,
    observability::{CleanupFailurePhase, RuntimeExecutionObservationScope},
    runtime::{ExecutionContext, GpuExecutionJobKind, PoolBlockingWork, RoomWindow},
};

use super::{LaneDispatchHandoff, LaneDispatchSupport, LaneHandoff, LaneInput, LaneOutput, LaneWorkLease, OPERATION};
use crate::exec::{
    ExecutionMetrics,
    bounded::{BoundedExecutionAttempt, compiled::scheduler::record_cleanup_failure},
};

/// Owns a share of the compiled run's lanes: expanded work never acquires
/// nested permits or starts a source-read worker from an operator worker.
///
/// The dispatch owns its lane leases (cloned `Arc`s into the same attempt
/// auxiliary permits and fork subsets the run holds), so it can be moved
/// into executors and shared by reference without borrowing the run's
/// lease table. Coordinator-owned join probe work and final-sort top-k
/// candidates reuse the run's dispatcher through the same
/// [`execute_work`](Self::execute_work) window, so a run never acquires a
/// second lane set. Every owned work item carries a stable ordinal, a
/// readiness event, and exactly-once ordered commit.
#[derive(Clone)]
pub(in crate::exec::bounded) struct AggregateLaneDispatch {
    /// The coordinator's root context: pool submissions and cancellation
    /// checks go through it. Lane work runs on each lease's own context.
    context: Arc<ExecutionContext>,
    metrics: Arc<ExecutionMetrics>,
    #[cfg(test)]
    completion_gate: Option<super::AggregateChunkCompletionGate>,
    /// Called on the coordinator with a chunk's ordinal once its job is
    /// joined and its output waits for commit.
    #[cfg(test)]
    joined_observer: Option<Arc<dyn Fn(usize) + Send + Sync>>,
    /// Upper bound on lanes acquired inside `execute_work`; fewer than two
    /// executes inline on the coordinator.
    requested_lanes: usize,
    /// Optional pre-acquired leases shared across back-to-back `execute_work`
    /// calls in one operator (for example, `accumulate_source`'s batch and
    /// tail-partition passes).
    active_lanes: Vec<LaneWorkLease>,
    observation_scope: Option<RuntimeExecutionObservationScope>,
}

/// What a lane job tells the coordinator that dispatched it.
enum LaneEvent {
    /// The job of this ordinal returned, or the pool discarded it.
    Completed(usize),
    /// A running job queued a room request in the window.
    RoomRequested,
}

/// Jobs dispatched and not yet joined, keyed by chunk ordinal. Dropping it
/// joins every remaining job, so no lane job can outlive the window that
/// submitted it.
struct ChunkFlights<O> {
    observation_scope: Option<RuntimeExecutionObservationScope>,
    jobs: BTreeMap<usize, ChunkFlight<O>>,
    events: mpsc::Receiver<LaneEvent>,
    /// Where the window's jobs ask for stored batches to move to host memory.
    room: RoomWindow,
}

/// One dispatched lane job: its lane and fork facts travel with the handle so the
/// coordinator attributes the head ordinal's readiness without borrowing lane leases.
struct ChunkFlight<O> {
    lane: usize,
    fork: Option<usize>,
    handle: PoolBlockingWork<Result<LaneWorkOutput<O>>>,
    /// The job's grants to read shared data. They stay with the coordinator
    /// and end once it has seen the job's work complete.
    reads: Vec<ReadGrant>,
}

/// Ends the read grants of one lane job. With `observed`, the coordinator has
/// synchronized the readiness event the job recorded after its last read.
/// Without it, each grant waits for the lane's stream as it drops; the job has
/// returned by then, so the coordinator is the only thread submitting there.
fn end_reads(reads: Vec<ReadGrant>, observed: bool) {
    if observed {
        reads.into_iter().for_each(ReadGrant::complete);
    }
}

/// One lane worker's private output with its device-side readiness.
///
/// On success the worker records `readiness` on its lane stream after the last work enqueue
/// and returns without host-synchronizing, so the pool slot recycles while the lane's work
/// drains. The coordinator synchronizes that event before committing the head ordinal.
/// `readiness` is `None` when the event could not be recorded; the worker then host-fenced
/// its stream before returning, so the output is already verified.
struct LaneWorkOutput<O> {
    output: O,
    readiness: Option<CudaEvent>,
}

/// A completed lane output waiting for its stable ordinal commit. It keeps
/// its lane: `lane` returns to the free list only after the commit, or is
/// never reused by this window when the run aborts.
struct ReadyLaneOutput<O> {
    lane: usize,
    fork: Option<usize>,
    output: LaneWorkOutput<O>,
    reads: Vec<ReadGrant>,
}

impl<O> Drop for ChunkFlights<O> {
    fn drop(&mut self) {
        // A panic or early error must drain before the enclosing run returns
        // its lane leases. Joined outputs are completion-observed before release.
        // A late lane failure is then attributed to its own chunk and does not
        // surface at an unrelated later fence. Uncommitted outputs are released
        // after each join, when the lane's worker has returned and no other job
        // holds that lane. `join` blocks the coordinator but holds no pool permit,
        // so the workers it waits for can always finish.
        //
        // A job that waits for the coordinator to make room would never return
        // to be joined. Closing the window first answers every waiting and
        // later request with "nothing moved", so the job fails or finishes on
        // its own.
        self.room.close();
        while let Some((ordinal, flight)) = self.jobs.pop_first() {
            // A failed job is secondary to the error the run already returns.
            // A job that returned an error fenced its stream and recorded any
            // fence failure in `finish_lane_work`; a panicked or discarded
            // job's stream is fenced by the lease's stream cleanup before
            // reuse. Only the readiness fence of a completed output is a
            // cleanup step here.
            //
            // The job's read grants end after the join, and only a synchronized
            // readiness event counts as having seen its reads complete.
            let ChunkFlight { lane, fork, handle, reads } = flight;
            let Ok(completed) = handle.join().and_then(|result| result) else {
                end_reads(reads, false);
                continue;
            };
            let observed = match completed.readiness.map(|readiness| readiness.synchronize()) {
                Some(Ok(())) => true,
                Some(Err(sync_error)) => {
                    record_cleanup_failure(
                        self.observation_scope.as_ref(),
                        CleanupFailurePhase::TaskExecution,
                        &chunk_readiness_error(ordinal, lane, fork, sync_error),
                    );
                    false
                },
                None => false,
            };
            end_reads(reads, observed);
        }
    }
}

impl<O> ChunkFlights<O> {
    /// Waits for the next job to complete and returns its ordinal. While it
    /// waits, the coordinator runs no step of its own, so it answers the room
    /// requests of running jobs on `execution`. `None` when the events ended.
    fn next_completion(&self, execution: &BoundedExecutionAttempt<'_>) -> Option<usize> {
        loop {
            match self.events.recv().ok()? {
                LaneEvent::Completed(ordinal) => return Some(ordinal),
                LaneEvent::RoomRequested => execution.context().answer_room_requests(execution.metrics()),
            }
        }
    }
}

/// Attributes one chunk's readiness observation with its stable dispatch facts.
fn chunk_readiness_error(ordinal: usize, lane: usize, fork: Option<usize>, sync_error: CudfError) -> QueryError {
    let mut error = cudf_query_error(
        "query_engine.compiled.chunk_readiness_sync",
        "aggregate chunk readiness failed before coordinator commit",
        sync_error,
    )
    .with_fact("chunk_ordinal", ordinal)
    .with_fact("execution_lane", lane);
    if let Some(fork) = fork {
        error = error.with_fact("attempt_fork_index", fork);
    }
    error
}

/// Observes every completed-but-uncommitted output during an abort without committing any.
///
/// Cancellation and commit failures drop the reorder buffer; each entry's readiness is still
/// synchronized first. Late lane failures are then attributed to their ordinal and do not
/// leak to an unrelated later fence. Outputs release with their entries, each on a lane
/// stream that no job has used since the output's own job returned.
fn drain_ready_on_abort<O>(
    ready: BTreeMap<usize, ReadyLaneOutput<O>>,
    observation_scope: Option<&RuntimeExecutionObservationScope>,
) {
    for (ordinal, entry) in ready {
        let observed = match entry.output.readiness.map(|readiness| readiness.synchronize()) {
            Some(Ok(())) => true,
            Some(Err(sync_error)) => {
                record_cleanup_failure(
                    observation_scope,
                    CleanupFailurePhase::TaskExecution,
                    &chunk_readiness_error(ordinal, entry.lane, entry.fork, sync_error),
                );
                false
            },
            None => false,
        };
        end_reads(entry.reads, observed);
    }
}

impl AggregateLaneDispatch {
    /// Number of chunks that may be outstanding at once; 1 for an inline run.
    pub(in crate::exec::bounded) fn width(&self) -> usize {
        if self.requested_lanes >= 2 { self.requested_lanes } else { 1 }
    }

    /// This dispatch restricted to `chunks` lanes, for a source stream whose
    /// chunk target was sized for that many concurrent chunks. Fewer than two
    /// lanes run inline on the coordinator, as a run without lanes does.
    pub(in crate::exec::bounded) fn limited_to(&self, chunks: usize) -> Self {
        let requested_lanes = if chunks >= 2 { self.requested_lanes.min(chunks) } else { 0 };
        let active_lanes =
            if chunks >= 2 { self.active_lanes.iter().take(chunks).cloned().collect() } else { Vec::new() };
        Self { requested_lanes, active_lanes, ..self.clone() }
    }

    /// Acquires the dispatch's lane leases once so back-to-back `execute_work`
    /// calls within one operator share the same leases and release them when
    /// the returned handle drops.
    pub(in crate::exec::bounded) fn acquire_lanes(&self) -> Result<Self> {
        if !self.active_lanes.is_empty() || self.requested_lanes < 2 || self.context.is_attempt_work_lease_context() {
            return Ok(self.clone());
        }
        let mut active_lanes = LaneWorkLease::acquire_for_run(&self.context, self.requested_lanes)?;
        if active_lanes.len() < 2 {
            active_lanes.clear();
        }
        Ok(Self { active_lanes, ..self.clone() })
    }

    pub(super) fn new(
        support: &LaneDispatchSupport,
        requested_lanes: usize,
        observation_scope: Option<&RuntimeExecutionObservationScope>,
    ) -> Self {
        Self {
            context: Arc::clone(&support.context),
            metrics: Arc::clone(&support.metrics),
            requested_lanes: if requested_lanes >= 2 { requested_lanes } else { 0 },
            active_lanes: Vec::new(),
            observation_scope: observation_scope.cloned(),
            #[cfg(test)]
            completion_gate: support.aggregate_chunk_completion_gate.clone(),
            #[cfg(test)]
            joined_observer: None,
        }
    }

    /// This dispatch reporting every joined chunk to `observer`, so a test can
    /// order a later completion after the coordinator holds an earlier one.
    #[cfg(test)]
    pub(super) fn with_joined_observer(mut self, observer: Arc<dyn Fn(usize) + Send + Sync>) -> Self {
        self.joined_observer = Some(observer);
        self
    }

    /// Runs legacy aggregate subplans through the same work protocol. A
    /// worker already holding a lane executes inline without nesting an
    /// attempt permit; a coordinator takes only currently available leases.
    pub(in crate::exec::bounded) fn with_available_lanes<R>(
        execution: &mut BoundedExecutionAttempt<'_>,
        run: impl FnOnce(&AggregateLaneDispatch, &mut BoundedExecutionAttempt<'_>) -> Result<R>,
    ) -> Result<R> {
        let context = Arc::new(execution.context().clone());
        // A context that is itself a lane already holds one auxiliary permit
        // and must not wait for a second; it runs inline. An admitted root
        // context is bounded by its fork pool. A standalone context has no
        // route, so the source scheduler's read bound stands in for width when
        // prefetch is enabled at all.
        let requested = if context.is_attempt_work_lease_context() {
            0
        } else if let Some(route) = context.attempt_stream_provider_route() {
            route.lane_capacity()
        } else if context.source_scheduler_policy().enables_prefetch() {
            context.source_scheduler_policy().max_source_reads_in_flight()
        } else {
            0
        };
        let observation_scope = context.runtime_execution_scope().cloned();
        let dispatcher = AggregateLaneDispatch {
            context,
            metrics: Arc::new(execution.metrics().clone()),
            requested_lanes: if requested >= 2 { requested } else { 0 },
            active_lanes: Vec::new(),
            observation_scope,
            #[cfg(test)]
            completion_gate: None,
            #[cfg(test)]
            joined_observer: None,
        };
        run(&dispatcher, execution)
    }

    /// Drives source-owned work through this compiled run's lane window.
    /// Selection and commit share coordinator state; workers receive only
    /// owned work and return private outputs. Ready outputs consume capacity
    /// until their stable ordinal commits, bounding the reorder buffer.
    ///
    /// `next` and `commit` run on the coordinator with `state`; `work` runs on
    /// a lane (or inline) with a `BoundedExecutionAttempt` built on the lane's
    /// context, and must not touch coordinator state. Before a job is
    /// submitted, the coordinator moves the frames its input owns onto the
    /// lane ([`LaneInput`]); an inline run leaves them in place. Commit order equals
    /// dispatch order. Blocks until every dispatched job has been joined, on
    /// every exit path; the returned error is the first failure observed.
    pub(in crate::exec::bounded) fn execute_work<S, W: LaneInput + Send + 'static, O: LaneOutput + Send + 'static>(
        &self,
        execution: &mut BoundedExecutionAttempt<'_>,
        state: &mut S,
        mut next: impl FnMut(&mut S, &mut BoundedExecutionAttempt<'_>) -> Result<Option<W>>,
        work: impl Fn(&mut BoundedExecutionAttempt<'_>, W) -> Result<O> + Send + Sync + 'static,
        mut commit: impl FnMut(&mut S, &mut BoundedExecutionAttempt<'_>, O) -> Result<()>,
    ) -> Result<()> {
        let acquired;
        let lanes: &[LaneWorkLease] = if !self.active_lanes.is_empty() {
            &self.active_lanes
        } else {
            let mut leased = if self.requested_lanes >= 2 && !self.context.is_attempt_work_lease_context() {
                LaneWorkLease::acquire_for_run(&self.context, self.requested_lanes)?
            } else {
                Vec::new()
            };
            if leased.len() < 2 {
                leased.clear();
            }
            acquired = leased;
            &acquired
        };
        // With no lanes the same next/work/commit protocol runs on the
        // coordinator's own stream, with a host fence standing in for the
        // readiness event.
        if lanes.is_empty() {
            let mut ordinal = 0;
            loop {
                execution.context().check_cancellation(OPERATION)?;
                let Some(input) = next(state, execution)? else {
                    return Ok(());
                };
                let result = work(execution, input);
                let output = self.finish_work(execution, result)?;
                #[cfg(test)]
                if let Some(gate) = &self.completion_gate {
                    gate(ordinal, 0, execution.context().attempt_claimed_fork_index());
                }
                execution.context().check_cancellation(OPERATION)?;
                commit(state, execution, output)?;
                ordinal += 1;
                let _ = ordinal;
            }
        }

        let pool = self.context.gpu_executor()?;
        let work = Arc::new(work);
        // `lane_events` outlives the loop, so `next_completion` below can only
        // return once a job's completion callback fires; the pool fires it for
        // every accepted handle, including work discarded by shutdown.
        let (lane_events, events) = mpsc::channel();
        let mut flights = ChunkFlights {
            observation_scope: self.observation_scope.clone(),
            jobs: BTreeMap::new(),
            events,
            room: self.context.open_room_window(),
        };
        let mut ready: BTreeMap<usize, ReadyLaneOutput<O>> = BTreeMap::new();
        let mut free_lanes = (0..lanes.len()).collect::<Vec<_>>();
        let mut dispatched = 0;
        let mut committed = 0;
        let mut exhausted = false;
        loop {
            if let Err(error) = execution.context().check_cancellation(OPERATION) {
                drain_ready_on_abort(ready, self.observation_scope.as_ref());
                return Err(error);
            }
            // Running jobs plus outputs awaiting commit never exceed the
            // lane count, and each of them holds exactly one lane, so inside
            // this loop at least one lane is always free.
            while !exhausted && flights.jobs.len() + ready.len() < lanes.len() {
                // Before a pull failure aborts the run, every completed,
                // uncommitted output has its readiness observed so that a
                // late lane failure is attributed to its own ordinal and not
                // to an unrelated later fence. In-flight jobs drain through
                // their join below.
                let input = match next(state, execution) {
                    Ok(input) => input,
                    Err(error) => {
                        drain_ready_on_abort(ready, self.observation_scope.as_ref());
                        return Err(error);
                    },
                };
                let Some(input) = input else {
                    exhausted = true;
                    break;
                };
                let lane = free_lanes.pop().expect("an available window slot owns a free lane");
                // The lane is idle, so the coordinator may submit to its
                // stream as well as to its own. A failed move releases the
                // input here, on the coordinator.
                let (input, reads) = match self.move_to_lane(execution, &lanes[lane], input) {
                    Ok(moved) => moved,
                    Err(error) => {
                        drain_ready_on_abort(ready, self.observation_scope.as_ref());
                        return Err(error);
                    },
                };
                let ordinal = dispatched;
                // The job owns an `Arc` to its lane lease, so the lease, its
                // stream and its permit outlive the job even if the window
                // is torn down while the job still runs.
                let lease = Arc::clone(&lanes[lane].lease);
                let fork = lease.context().attempt_claimed_fork_index();
                let work = Arc::clone(&work);
                let metrics = Arc::clone(&self.metrics);
                let observation_scope = self.observation_scope.clone();
                let notification = lane_events.clone();
                let room = flights.room.clone();
                let room_requested = lane_events.clone();
                // Counted from here and not from the worker's start: the job already
                // holds its input, and the coordinator's next step may need to wait
                // for the memory it frees.
                let job = lease.context().begin_attempt_job();
                #[cfg(test)]
                let gate = self.completion_gate.clone();
                // A saturated pool submission fails without dispatching: the
                // ready outputs still need their readiness observed before
                // the abort for the same attribution reason as above.
                let handle = match pool.submit_blocking_with_completion(
                    GpuExecutionJobKind::AttemptWork,
                    self.context.runtime_observation().clone(),
                    move || {
                        let context = lease.context();
                        let room_service = |bytes, spare| {
                            room.request(bytes, spare, || {
                                // Wakes the coordinator when it waits for a completion.
                                let _ = room_requested.send(LaneEvent::RoomRequested);
                            })
                        };
                        let mut execution = BoundedExecutionAttempt::for_lane(
                            context,
                            context.device_budget_bytes(),
                            &metrics,
                            &room_service,
                            job,
                        );
                        let result = work(&mut execution, input);
                        let output = finish_lane_work(&execution, result, observation_scope.as_ref())?;
                        #[cfg(test)]
                        if let Some(gate) = gate {
                            gate(ordinal, lane, context.attempt_claimed_fork_index());
                        }
                        Ok(output)
                    },
                    move || {
                        let _ = notification.send(LaneEvent::Completed(ordinal));
                    },
                ) {
                    Ok(handle) => handle,
                    Err(error) => {
                        drain_ready_on_abort(ready, self.observation_scope.as_ref());
                        return Err(error);
                    },
                };
                flights.jobs.insert(ordinal, ChunkFlight { lane, fork, handle, reads });
                dispatched += 1;
            }
            if flights.jobs.is_empty() {
                debug_assert!(ready.is_empty());
                debug_assert!(exhausted);
                return Ok(());
            }
            // Runtime guarantees one notification for every accepted handle,
            // including work discarded before starting during pool shutdown.
            let ordinal = match flights.next_completion(execution) {
                Some(ordinal) => ordinal,
                None => {
                    drain_ready_on_abort(ready, self.observation_scope.as_ref());
                    return Err(QueryError::new(
                        QueryErrorCode::Cancelled,
                        OPERATION,
                        "aggregate chunk completion channel closed",
                    ));
                },
            };
            let ChunkFlight { lane, fork, handle, reads } =
                flights.jobs.remove(&ordinal).expect("completion belongs to in-flight chunk");
            // The outer `Err` is the pool's: a worker panic or a worker lost
            // to shutdown, both already typed. Either one aborts the run like
            // a work failure; the remaining flights drain in `ChunkFlights`'
            // `Drop`.
            let completed = match handle.join() {
                Ok(Ok(completed)) => completed,
                Ok(Err(error)) | Err(error) => {
                    // Nothing shows this job's reads complete, so its grants
                    // wait for the lane's stream.
                    end_reads(reads, false);
                    drain_ready_on_abort(ready, self.observation_scope.as_ref());
                    return Err(error);
                },
            };
            ready.insert(ordinal, ReadyLaneOutput { lane, fork, output: completed, reads });
            #[cfg(test)]
            if let Some(observer) = &self.joined_observer {
                observer(ordinal);
            }
            if let Err(error) = execution.context().check_cancellation(OPERATION) {
                drain_ready_on_abort(ready, self.observation_scope.as_ref());
                return Err(error);
            }
            while let Some(ready_output) = ready.remove(&committed) {
                // Synchronizing the head ordinal's readiness is the coordinator's completion
                // observation for that lane's work: a late lane failure is reported here with
                // its ordinal facts, and the run aborts without committing this or any later
                // ordinal. Source retry cannot replay input after any of its partials entered
                // coordinator state.
                let ReadyLaneOutput { lane, fork, output, reads } = ready_output;
                let observed = match output.readiness.map(|readiness| readiness.synchronize()) {
                    Some(Ok(())) => true,
                    Some(Err(sync_error)) => {
                        end_reads(reads, false);
                        let error = chunk_readiness_error(committed, lane, fork, sync_error);
                        drain_ready_on_abort(ready, self.observation_scope.as_ref());
                        return Err(error);
                    },
                    None => false,
                };
                // The readiness event follows the job's last read of shared
                // data, so the coordinator may free that data from here on.
                end_reads(reads, observed);
                let output = self.move_to_coordinator(execution, &lanes[lane].stream, output.output);
                if let Err(error) = output.and_then(|output| commit(state, execution, output)) {
                    drain_ready_on_abort(ready, self.observation_scope.as_ref());
                    return Err(error);
                }
                // The coordinator made its last submission to the lane's
                // stream in the handoff above, so the lane can take new work.
                free_lanes.push(lane);
                committed += 1;
            }
        }
    }

    /// Moves the frames `input` owns from the coordinator's stream onto
    /// `lane`, which runs no job, and returns the grants the lane received to
    /// read shared data.
    fn move_to_lane<W: LaneInput>(
        &self,
        execution: &BoundedExecutionAttempt<'_>,
        lane: &LaneWorkLease,
        input: W,
    ) -> Result<(W, Vec<ReadGrant>)> {
        let coordinator = execution.context().runtime()?;
        let lane = lane.lease.context().runtime()?;
        let handoff =
            LaneDispatchHandoff { coordinator: coordinator.stream(), lane: &lane, reads: RefCell::new(Vec::new()) };
        // A failed move drops the grants taken so far, here on the coordinator.
        let input = input.move_to_lane(&handoff)?;
        Ok((input, handoff.reads.into_inner()))
    }

    /// Moves a completed lane output's lane frames onto the coordinator's
    /// stream. Runs after the output's readiness was observed and before it
    /// enters coordinator state, while the lane lease is held.
    fn move_to_coordinator<O: LaneOutput>(
        &self,
        execution: &BoundedExecutionAttempt<'_>,
        lane_stream: &CudaStream,
        output: O,
    ) -> Result<O> {
        let coordinator = execution.context().runtime()?;
        output.move_to_coordinator(&LaneHandoff { lane: lane_stream, coordinator: &coordinator })
    }

    fn finish_work<O>(&self, execution: &BoundedExecutionAttempt<'_>, result: Result<O>) -> Result<O> {
        finish_chunk_work(execution, result, self.observation_scope.as_ref())
    }
}

/// Completes one lane worker's chunk.
///
/// On success the worker records a readiness event on its lane stream after the last work
/// enqueue and returns without host-synchronizing; the coordinator synchronizes the head
/// ordinal before commit, and cross-stream consumers order device-side through the retained
/// provenance fences. When the event cannot be recorded, the worker host-fences its stream
/// and returns `readiness: None`, so success is never reported for unverified work. A work
/// failure also host-fences the stream: the original error is returned, and a fault observed
/// by that fence is recorded as a cleanup failure. Both fences go through
/// `synchronize_stream`, which the query epoch does not gate, so they still run after a
/// cancellation released the query handle.
fn finish_lane_work<O>(
    execution: &BoundedExecutionAttempt<'_>,
    result: Result<O>,
    observation_scope: Option<&RuntimeExecutionObservationScope>,
) -> Result<LaneWorkOutput<O>> {
    match result {
        Ok(output) => {
            let readiness = match execution.context().runtime().and_then(|runtime| {
                runtime.record_completion_event().map_err(|error| {
                    cudf_query_error(
                        "query_engine.compiled.chunk_readiness_record",
                        "failed to record aggregate chunk readiness on the lane stream",
                        error,
                    )
                })
            }) {
                Ok(event) => Some(event),
                Err(record_error) => {
                    // Event creation or recording can report a prior asynchronous error, so the
                    // record failure is reported before the host fence verifies the output. A
                    // failed fence fails the chunk with the fence error.
                    eprintln!(
                        "[query_engine::finish_lane_work] warning: failed to record chunk readiness on the lane stream, falling back to host synchronization: {record_error}"
                    );
                    execution.context().synchronize_stream().map_err(|error| {
                        cudf_query_error(
                            "query_engine.compiled.aggregate_chunk_sync",
                            "failed to synchronize aggregate chunk work",
                            error,
                        )
                    })?;
                    None
                },
            };
            Ok(LaneWorkOutput { output, readiness })
        },
        Err(error) => {
            if let Err(sync_error) = execution.context().synchronize_stream() {
                record_cleanup_failure(
                    observation_scope,
                    CleanupFailurePhase::TaskExecution,
                    &cudf_query_error(
                        "query_engine.compiled.aggregate_chunk_sync",
                        "failed to synchronize failed aggregate chunk work",
                        sync_error,
                    ),
                );
            }
            Err(error)
        },
    }
}

/// Completes one inline chunk. Inline work already runs on the coordinator's
/// stream, so its consumers are stream-ordered behind it; the host fence
/// exists to surface an asynchronous fault before the output enters
/// coordinator state, where source retry can no longer replay the chunk.
/// After a work failure the fence runs for the same reason and its own error
/// is recorded as a cleanup failure, with the work error returned. The fence
/// is not gated by the query epoch, so it also runs after cancellation
/// released the query handle.
fn finish_chunk_work<O>(
    execution: &BoundedExecutionAttempt<'_>,
    result: Result<O>,
    observation_scope: Option<&RuntimeExecutionObservationScope>,
) -> Result<O> {
    let synchronized = execution.context().synchronize_stream().map_err(|error| {
        cudf_query_error(
            "query_engine.compiled.aggregate_chunk_sync",
            "failed to synchronize aggregate chunk work",
            error,
        )
    });
    match result {
        Ok(output) => {
            synchronized?;
            Ok(output)
        },
        Err(error) => {
            if let Err(cleanup) = synchronized {
                record_cleanup_failure(observation_scope, CleanupFailurePhase::TaskExecution, &cleanup);
            }
            Err(error)
        },
    }
}
