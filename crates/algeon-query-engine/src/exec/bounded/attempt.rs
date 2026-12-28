#[cfg(test)]
use std::cell::Cell;

use query_planning::error::Result;
use query_runtime::{
    observability::SourceReadFact,
    runtime::{
        AttemptBatchStore, AttemptJob, AttemptJobsEnded, Eviction, HoldCharge, HoldShare, PinEpoch, Spare, StoredBatch,
    },
};

use super::{ExecutionContext, ExecutionMetrics, ResidentGpuFrame, bounded_invariant_violation};
use crate::exec::retry::run_step;

#[cfg(test)]
thread_local! {
    static CANCEL_AT_CHECKPOINT: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Cancels the query that next reaches the checkpoint `operation` on this thread, as the checkpoint
/// runs. It stands for a cancellation that arrives at any time since the previous checkpoint.
#[cfg(test)]
pub(in crate::exec::bounded) fn cancel_at_checkpoint(operation: &'static str) {
    CANCEL_AT_CHECKPOINT.set(Some(operation));
}

/// One admitted bounded execution attempt.
///
/// The immutable cap is a batching input. Allocation enforcement and resident
/// ownership belong to the query memory domain and grant.
///
/// This is a borrowed view, cheap to build: the coordinator holds one over the
/// root context, and every lane job builds its own over the lane's derived
/// context so operators run on the lane's stream while reporting into the
/// same metrics owner. Every view of one attempt reaches the attempt's batch
/// store through its context.
pub(in crate::exec) struct BoundedExecutionAttempt<'a> {
    context: &'a ExecutionContext,
    /// Cap applied to every budget token created under this attempt. Tokens
    /// label stages for diagnostics; the allocator member enforces the grant.
    device_budget_bytes: u64,
    metrics: &'a ExecutionMetrics,
    /// The lane job this attempt runs, counted as running until the attempt
    /// drops. `None` on a coordinator, which is not a job.
    job: Option<AttemptJob>,
}

impl<'a> BoundedExecutionAttempt<'a> {
    /// The attempt of a coordinator, which inserts the batches it keeps and charges the shares of
    /// the attempt's grant.
    pub(in crate::exec) fn new(
        context: &'a ExecutionContext,
        device_budget_bytes: u64,
        metrics: &'a ExecutionMetrics,
    ) -> Self {
        Self { context, device_budget_bytes, metrics, job: None }
    }

    /// The attempt of one lane job. It reports into the coordinator's metrics, pins the stored
    /// batches its work names and inserts none, and cannot retain partitioned join hash tables,
    /// deferred probe slices or aggregate holds. The job counts as running until the attempt drops.
    pub(in crate::exec) fn for_lane(
        context: &'a ExecutionContext,
        device_budget_bytes: u64,
        metrics: &'a ExecutionMetrics,
    ) -> Self {
        Self { context, device_budget_bytes, metrics, job: Some(context.begin_attempt_job()) }
    }

    pub(in crate::exec) const fn context(&self) -> &'a ExecutionContext {
        self.context
    }

    /// Where this attempt reports its metrics. The attempt holds no metrics of
    /// its own; the plan execution's observation owner is the only store.
    pub(in crate::exec) const fn metrics(&self) -> &'a ExecutionMetrics {
        self.metrics
    }

    /// Stops the attempt between two segments of one task. `operation` names the segment that does
    /// not start once the query is cancelled.
    pub(in crate::exec::bounded) fn check_cancellation(&self, operation: &'static str) -> Result<()> {
        #[cfg(test)]
        if CANCEL_AT_CHECKPOINT.get() == Some(operation) {
            CANCEL_AT_CHECKPOINT.set(None);
            self.context.cancellation().cancel();
        }
        self.context.check_cancellation(operation)
    }

    /// Folds one source-read fact into this attempt's plan execution.
    pub(in crate::exec) fn record_source_read(&self, fact: SourceReadFact) {
        self.metrics.record_source_read(fact);
    }

    pub(in crate::exec) const fn device_budget_bytes(&self) -> u64 {
        self.device_budget_bytes
    }

    /// How many jobs of the attempt have ended so far.
    pub(in crate::exec) fn attempt_jobs_ended(&self) -> AttemptJobsEnded {
        self.context.attempt_jobs_ended()
    }

    /// Returns whether another lane or source-read job of the attempt ended after `since`, or after
    /// the call began without `since`: at once when one already did or when none is running, and
    /// otherwise when a running one ends. A lane job does not wait for itself.
    pub(in crate::exec) fn wait_for_attempt_job_end(
        &self,
        since: Option<AttemptJobsEnded>,
        operation: &'static str,
    ) -> Result<bool> {
        self.context.wait_for_attempt_job_end(self.job.as_ref(), since, operation)
    }

    /// Returns whether another lane or source-read job of the attempt ended after `since` or is
    /// running now. Does not wait. A lane job does not count itself.
    pub(in crate::exec) fn attempt_job_ended_or_running(&self, since: AttemptJobsEnded) -> bool {
        self.context.attempt_job_ended_or_running(self.job.as_ref(), since)
    }

    /// Charges `bytes` of a partition hash table that a partitioned hash join
    /// keeps across probe pieces. Returns `None` when the charge would take the
    /// attempt's retained-state total above its cap, and always on a lane
    /// attempt. The cap only limits what is retained; the query domain's
    /// allocator still decides whether the table can be allocated.
    pub(in crate::exec::bounded) fn charge_retained_join_table(&self, bytes: u64) -> Option<HoldCharge> {
        let mut charge = self.batches().ok()?.charge(HoldShare::RetainedState);
        charge.try_resize(bytes).then_some(charge)
    }

    /// The attempt's batch store, to insert the batches this coordinator keeps and to charge the
    /// shares of the grant. A lane attempt fails: its work hands every output to the coordinator,
    /// which stores it.
    pub(in crate::exec::bounded) fn batches(&self) -> Result<&'a AttemptBatchStore> {
        if self.job.is_some() {
            return Err(bounded_invariant_violation(
                "lane work reached the batch store to insert a batch or charge a share",
                "lane_attempt_inserts_into_batch_store",
            ));
        }
        Ok(self.context.attempt_batches())
    }

    /// The current point in the order of the attempt's pins, which work records before it runs so
    /// that an eviction after its failure spares what it read.
    pub(in crate::exec) fn pin_epoch(&self) -> PinEpoch {
        self.context.attempt_batches().pin_epoch()
    }

    /// Moves stored batches of the attempt to host memory until `bytes` of device memory are free
    /// or nothing more can move, sparing the batches that `spare` names. Lanes may evict, and the
    /// moves count in this attempt's metrics.
    pub(in crate::exec) fn evict(&self, bytes: u64, spare: Spare) -> Result<Eviction> {
        self.context.attempt_batches().evict(bytes, spare, self.metrics)
    }

    /// An empty charge for the probe slices that one partitioned hash join
    /// defers, against the attempt's deferred total. `None` on a lane attempt.
    pub(in crate::exec::bounded) fn deferred_join_probe_charge(&self) -> Option<HoldCharge> {
        Some(self.batches().ok()?.charge(HoldShare::DeferredJoinProbes))
    }

    /// A frame that shares the buffers of `batch`, read under a pin in one step ([`run_step`]).
    /// The batch stays stored until its handle drops, so a caller that takes the frame out drops
    /// the handle after this returns.
    pub(in crate::exec::bounded) fn stored_frame(
        &mut self,
        batch: &StoredBatch,
        stage: &'static str,
    ) -> Result<ResidentGpuFrame> {
        let frame = run_step(self, stage, |execution| Ok(batch.pin(execution.metrics())?.frame().clone()))?;
        Ok(ResidentGpuFrame::with_device_bytes(frame, batch.device_bytes()))
    }
}
