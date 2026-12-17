use query_planning::error::Result;
use query_runtime::{
    observability::SourceReadFact,
    runtime::{AttemptBatchStore, AttemptJob, HoldCharge, HoldShare},
};

use super::{
    BoundedPartitionTargetPolicy, ExecutionContext, ExecutionMetrics, MemoryControlPolicy, bounded_invariant_violation,
};

/// One admitted bounded execution attempt.
///
/// The immutable cap is a batching input. Allocation enforcement and resident
/// ownership belong to the query memory domain and grant.
///
/// This is a borrowed view, cheap to build: the coordinator holds one over the
/// root context, and every lane job builds its own over the lane's derived
/// context so operators run on the lane's stream while reporting into the
/// same metrics owner.
pub(in crate::exec) struct BoundedExecutionAttempt<'a> {
    context: &'a ExecutionContext,
    /// Cap applied to every budget token created under this attempt. Tokens
    /// label stages for diagnostics; the allocator member enforces the grant.
    device_budget_bytes: u64,
    metrics: &'a ExecutionMetrics,
    /// Batches waiting for a later step, and the shares that bound the join
    /// tables, aggregate input and deferred probe rows the attempt holds.
    /// Present on the coordinator's attempt only. Lane jobs probe tables the
    /// coordinator keeps and hand their slices to the coordinator.
    batches: Option<AttemptBatchStore>,
    /// The lane job this attempt runs, counted as running until the attempt
    /// drops. `None` on the coordinator, which is not a job.
    job: Option<AttemptJob>,
}

impl<'a> BoundedExecutionAttempt<'a> {
    pub(in crate::exec) fn new(
        context: &'a ExecutionContext,
        device_budget_bytes: u64,
        metrics: &'a ExecutionMetrics,
    ) -> Self {
        let policy = BoundedPartitionTargetPolicy::default();
        Self {
            context,
            device_budget_bytes,
            metrics,
            batches: Some(AttemptBatchStore::new(
                MemoryControlPolicy::retained_state_share_bytes(device_budget_bytes),
                policy.partitioned_join_target_bytes(device_budget_bytes),
            )),
            job: None,
        }
    }

    /// The attempt of one lane job. It reports into the coordinator's metrics
    /// and cannot retain partitioned join hash tables, deferred probe slices or
    /// aggregate holds. The job counts as running until the attempt drops.
    pub(in crate::exec::bounded) fn for_lane(
        context: &'a ExecutionContext,
        device_budget_bytes: u64,
        metrics: &'a ExecutionMetrics,
    ) -> Self {
        Self { context, device_budget_bytes, metrics, batches: None, job: Some(context.begin_attempt_job()) }
    }

    pub(in crate::exec) const fn context(&self) -> &'a ExecutionContext {
        self.context
    }

    /// Where this attempt reports its metrics. The attempt holds no metrics of
    /// its own; the plan execution's observation owner is the only store.
    pub(in crate::exec) const fn metrics(&self) -> &'a ExecutionMetrics {
        self.metrics
    }

    /// Folds one source-read fact into this attempt's plan execution.
    pub(in crate::exec) fn record_source_read(&self, fact: SourceReadFact) {
        self.metrics.record_source_read(fact);
    }

    pub(in crate::exec) const fn device_budget_bytes(&self) -> u64 {
        self.device_budget_bytes
    }

    /// Waits until another lane or source-read job of the attempt ends, or
    /// returns at once when none is running. A lane job does not wait for
    /// itself.
    pub(in crate::exec) fn wait_for_attempt_job_end(&self, operation: &'static str) -> Result<()> {
        self.context.wait_for_attempt_job_end(self.job.as_ref(), operation)
    }

    /// Charges `bytes` of a partition hash table that a partitioned hash join
    /// keeps across probe pieces. Returns `None` when the charge would take the
    /// attempt's retained-state total above its cap, and always on a lane
    /// attempt. The cap only limits what is retained; the query domain's
    /// allocator still decides whether the table can be allocated.
    pub(in crate::exec::bounded) fn charge_retained_join_table(&self, bytes: u64) -> Option<HoldCharge> {
        let mut charge = self.batches.as_ref()?.charge(HoldShare::RetainedState);
        charge.try_resize(bytes).then_some(charge)
    }

    /// The batches that wait in this attempt. A lane attempt has none: its work hands every output
    /// to the coordinator, which stores it.
    pub(in crate::exec::bounded) fn batches(&self) -> Result<&AttemptBatchStore> {
        self.batches.as_ref().ok_or_else(|| {
            bounded_invariant_violation(
                "lane work reached the batch store of the coordinator's attempt",
                "lane_attempt_without_batch_store",
            )
        })
    }

    /// An empty charge for the probe slices that one partitioned hash join
    /// defers, against the attempt's deferred total. `None` on a lane attempt.
    pub(in crate::exec::bounded) fn deferred_join_probe_charge(&self) -> Option<HoldCharge> {
        Some(self.batches.as_ref()?.charge(HoldShare::DeferredJoinProbes))
    }
}
