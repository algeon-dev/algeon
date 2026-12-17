//! Partial and merged states of an accumulation, one set per state partition.
//!
//! Every slice of a partition comes from one partial aggregate and waits in the attempt's batch
//! store until `BoundedFinalMergePolicy` folds the partition: when its slices fill one aggregate
//! partition target or match the partition's merged state, whichever is larger, or reach the
//! count bound. Each fold hashes the merged state again, so a partition whose slices stay below
//! one target is merged once, when the input ends. Slices past a smaller threshold of that policy
//! are charged to the attempt's retained-state share, which kept join tables also draw on. When
//! the share refuses them the partition folds at that threshold.
//!
//! The first input piece fixes a starting partition count. States it left are scaled to the whole
//! input. Rows it left do not say how many groups they hold, so the count then equals that of the
//! input partitions. Either start can be too low, for example when a filter drops most of the first
//! files. The count therefore rises when a merged state outgrows its partition target, and when the
//! query cap rejects a merge of the fewest inputs. Every slice and state is then partitioned again.
//!
//! Partial and merged states differ in column shape for COUNT and AVG, so one merge never reads
//! both. The inputs of a merge leave the store only after its output exists.
//!
//! A higher count cuts the stored states one at a time (`RecutBatch`). Each one is replaced in the
//! store by its hash partition, whose partitions are then copied out one by one, and the partition
//! leaves the store after its last copy is stored. A cut that fails therefore leaves every state
//! stored, cut or not.

use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use query_runtime::runtime::{AttemptBatchStore, HoldCharge, HoldShare, StoredBatch};

use super::{
    AggregateTarget, BatchKind, next_use,
    staging::{PartitionSlices, cut_states},
};
use crate::exec::{
    bounded::{
        BoundedExecutionAttempt, BoundedPartitionTargetPolicy, QueryError, ResidentGpuFrame, Result,
        aggregate::{
            final_merge::{merge_partial_states, merged_state_of_key_distinct_partial, reduce_merge_fan_in},
            final_merge_policy::{BoundedFinalMergePolicy, PartitionFold},
            hash_partition::{
                HASH_PARTITION_STAGE, MAX_AGGREGATE_PARTITIONS, PartitionOffsets, PartitionRows, hash_partition,
            },
        },
        observe_device_memory_bytes,
    },
    retry::{RetryLimits, RetryWork, run_step},
};

/// A merged state this many times its partition target raises the partition count.
const PARTITION_GROWTH_FACTOR: u64 = 2;

pub(super) struct PartitionStates {
    target: Arc<AggregateTarget>,
    store: AttemptBatchStore,
    policy: BoundedFinalMergePolicy,
    partition_target_bytes: u64,
    limits: RetryLimits,
    partitions: Vec<PartitionState>,
    /// States cut for an earlier partition count, in their order, waiting to be cut for this one.
    recut: VecDeque<RecutBatch>,
    /// How often a merge that did not fit has doubled the partition count.
    rejected_merge_splits: usize,
    hold: HoldCharge,
    facts: MergeFacts,
}

/// One stored state on its way to the current partition count.
enum RecutBatch {
    State {
        inputs: MergeInputs,
        state: StoredBatch,
    },
    /// The hash partition of a state, which replaced it in the store, and the next partition to
    /// copy out of it.
    Partitioned {
        inputs: MergeInputs,
        rows: StoredBatch,
        offsets: PartitionOffsets,
        next: usize,
    },
}

#[derive(Default)]
struct PartitionState {
    partials: Vec<StoredBatch>,
    merged: Vec<StoredBatch>,
    /// Bytes of `partials` charged to the retained-state share.
    held_bytes: u64,
}

/// What the merges of one accumulation did, for the final-merge strategy record.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct MergeFacts {
    pub(super) input_rows: u64,
    pub(super) partials: usize,
    pub(super) folds: usize,
    pub(super) max_fan_in: usize,
    pub(super) max_pending_partials: usize,
    pub(super) merge_time: Duration,
}

/// The merged state of every partition that has groups.
pub(super) struct MergedStates {
    pub(super) partition_count: usize,
    pub(super) partitions: Vec<(usize, StoredBatch)>,
    pub(super) facts: MergeFacts,
}

#[derive(Debug, Clone, Copy)]
enum MergeInputs {
    Partials,
    MergedStates,
}

impl MergeInputs {
    fn kind(self) -> BatchKind {
        match self {
            Self::Partials => BatchKind::PartialState,
            Self::MergedStates => BatchKind::MergedState,
        }
    }
}

/// One unit of a partition's merge, with its attempt. Each smaller one follows a query-cap
/// rejection.
#[derive(Debug, Clone, Copy)]
enum MergeWork {
    Merge {
        fan_in: usize,
        attempt: usize,
    },
    /// Report that every partition must split into two. The split cuts stored states one at a
    /// time and cannot run again as a whole, so it runs after the merge's retry boundary.
    SplitPartitions,
}

impl PartitionState {
    fn inputs(&self, inputs: MergeInputs) -> &Vec<StoredBatch> {
        match inputs {
            MergeInputs::Partials => &self.partials,
            MergeInputs::MergedStates => &self.merged,
        }
    }

    fn inputs_mut(&mut self, inputs: MergeInputs) -> &mut Vec<StoredBatch> {
        match inputs {
            MergeInputs::Partials => &mut self.partials,
            MergeInputs::MergedStates => &mut self.merged,
        }
    }

    fn is_unfolded(&self) -> bool {
        !self.partials.is_empty() || self.merged.len() > 1
    }

    fn partial_bytes(&self) -> u64 {
        self.partials.iter().map(StoredBatch::device_bytes).sum()
    }

    fn merged_bytes(&self) -> u64 {
        self.merged.iter().map(StoredBatch::device_bytes).sum()
    }
}

impl PartitionStates {
    pub(super) fn new(
        execution: &BoundedExecutionAttempt<'_>,
        target: Arc<AggregateTarget>,
        store: AttemptBatchStore,
        partition_count: usize,
    ) -> Self {
        Self {
            target,
            policy: BoundedFinalMergePolicy::default(),
            partition_target_bytes: BoundedPartitionTargetPolicy::default()
                .aggregate_partition_target_bytes(execution.device_budget_bytes()),
            limits: RetryLimits::of(execution.context()),
            partitions: empty_partitions(partition_count),
            recut: VecDeque::new(),
            rejected_merge_splits: 0,
            hold: store.charge(HoldShare::RetainedState),
            store,
            facts: MergeFacts::default(),
        }
    }

    pub(super) fn partition_count(&self) -> usize {
        self.partitions.len()
    }

    /// Takes the slices of partial states, folding the partitions they fill. Slices cut for
    /// another partition count, which a lane took before the count grew, are cut again.
    pub(super) fn push(&mut self, execution: &mut BoundedExecutionAttempt<'_>, states: PartitionSlices) -> Result<()> {
        let PartitionSlices { partition_count, slices } = states;
        if partition_count == self.partition_count() {
            return self.push_slices(execution, slices);
        }
        for PartitionRows { frame, .. } in slices {
            let count = self.partition_count();
            let PartitionSlices { slices, .. } = cut_states(execution, &self.target, vec![frame], count)?;
            self.push_slices(execution, slices)?;
        }
        Ok(())
    }

    /// Folds before every slice that would carry its partition past the fold policy's bounds. A
    /// fold can raise the partition count, and the slices not yet stored are then cut again.
    fn push_slices(&mut self, execution: &mut BoundedExecutionAttempt<'_>, slices: Vec<PartitionRows>) -> Result<()> {
        let partition_count = self.partition_count();
        let mut slices = slices.into_iter();
        while let Some(PartitionRows { partition, frame }) = slices.next() {
            if self.must_fold_before(partition, frame.device_bytes()) && self.fold_and_grow(execution, partition)? {
                let rest = std::iter::once(PartitionRows { partition, frame }).chain(slices).collect();
                return self.push(execution, PartitionSlices { partition_count, slices: rest });
            }
            self.facts.input_rows += frame.frame.num_rows() as u64;
            self.facts.partials += 1;
            let state = &mut self.partitions[partition];
            let bytes = frame.device_bytes();
            state.partials.push(self.store.insert(frame.frame, bytes, next_use(BatchKind::PartialState, partition)));
            self.facts.max_pending_partials = self.facts.max_pending_partials.max(state.partials.len());
            if self.must_fold(partition) && self.fold_and_grow(execution, partition)? {
                return self.push(execution, PartitionSlices { partition_count, slices: slices.collect() });
            }
        }
        Ok(())
    }

    fn must_fold_before(&mut self, partition: usize, incoming_bytes: u64) -> bool {
        let state = &self.partitions[partition];
        let partial_bytes = state.partial_bytes();
        let fold = self.policy.partition_fold_before_push(
            state.partials.len(),
            partial_bytes,
            state.merged_bytes(),
            incoming_bytes,
            self.partition_target_bytes,
        );
        self.resolve_fold(fold, partition, partial_bytes + incoming_bytes, incoming_bytes)
    }

    fn must_fold(&mut self, partition: usize) -> bool {
        let state = &self.partitions[partition];
        let partial_bytes = state.partial_bytes();
        let fold = self.policy.partition_fold(
            state.partials.len(),
            partial_bytes,
            state.merged_bytes(),
            self.partition_target_bytes,
        );
        self.resolve_fold(fold, partition, partial_bytes, 0)
    }

    /// Whether `partition`, whose partials come to `bytes` with the `incoming_bytes` about to be
    /// stored, folds now. Partials past the uncharged amount fold unless the retained-state share
    /// holds them, or the attempt's HOST share could hold every batch that may move and the
    /// incoming one, in which case they carry no charge.
    fn resolve_fold(&mut self, fold: PartitionFold, partition: usize, bytes: u64, incoming_bytes: u64) -> bool {
        match fold {
            PartitionFold::Fold => true,
            PartitionFold::FoldUnlessHeld if self.store.host_covers(incoming_bytes) => {
                self.resize_hold(partition, 0);
                false
            },
            PartitionFold::FoldUnlessHeld => !self.resize_hold(partition, bytes),
            PartitionFold::Keep => false,
        }
    }

    /// Replaces one partition's part of the retained-state charge. False, with the charge
    /// unchanged, when the share refuses the growth.
    fn resize_hold(&mut self, partition: usize, bytes: u64) -> bool {
        let others =
            self.partitions.iter().map(|state| state.held_bytes).sum::<u64>() - self.partitions[partition].held_bytes;
        let resized = self.hold.try_resize(others + bytes);
        if resized {
            self.partitions[partition].held_bytes = bytes;
        }
        resized
    }

    /// Folds one partition, and raises the partition count when its merged state outgrew the target.
    /// Returns whether the count changed.
    fn fold_and_grow(&mut self, execution: &mut BoundedExecutionAttempt<'_>, partition: usize) -> Result<bool> {
        Ok(self.fold(execution, partition)? || self.grow(execution, partition)?)
    }

    /// Leaves one partition with at most one merged state and no partial: the partials merge among
    /// themselves, then the result with the earlier merged state. Returns whether a merge that did
    /// not fit raised the partition count, in which case the index names another partition now and
    /// the fold did not finish.
    fn fold(&mut self, execution: &mut BoundedExecutionAttempt<'_>, partition: usize) -> Result<bool> {
        loop {
            let state = &self.partitions[partition];
            let inputs = if !state.partials.is_empty() {
                MergeInputs::Partials
            } else if state.merged.len() > 1 {
                MergeInputs::MergedStates
            } else {
                return Ok(false);
            };
            if self.merge(execution, partition, inputs)? {
                return Ok(true);
            }
        }
    }

    /// Merges inputs of one kind into one merged state. A query-cap rejection runs the merge again
    /// over fewer inputs, down to the smallest fan-in and within the attempt limit. Then every
    /// partition is split, which halves what one merge reads. Returns whether that happened.
    fn merge(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        partition: usize,
        inputs: MergeInputs,
    ) -> Result<bool> {
        let available = self.partitions[partition].inputs(inputs).len();
        let max_attempts = self.limits.max_attempts;
        let splittable = !self.target.is_global()
            && self.partition_count() < MAX_AGGREGATE_PARTITIONS
            && self.rejected_merge_splits + 1 < max_attempts;
        let timer = Instant::now();
        let work = [MergeWork::Merge { fan_in: available, attempt: 1 }];
        let (target, batches) = (&self.target, self.partitions[partition].inputs(inputs));
        let merged = RetryWork::new("query_engine.exec.bounded.aggregate_merge_retry", work).next(
            execution,
            |execution, work| {
                let &MergeWork::Merge { fan_in, .. } = work else { return Ok(None) };
                let pins =
                    batches[..fan_in].iter().map(|batch| batch.pin(execution.metrics())).collect::<Result<Vec<_>>>()?;
                let frames = pins.iter().map(|pin| pin.frame().clone()).collect::<Vec<_>>();
                let state = match (inputs, frames.as_slice()) {
                    (MergeInputs::Partials, [partial]) => {
                        merged_state_of_key_distinct_partial(execution, target, partition, partial)
                    },
                    _ => merge_partial_states(execution, target, partition, &frames),
                }?;
                let bytes = observe_device_memory_bytes(&state, execution.metrics())?;
                Ok(Some((fan_in, ResidentGpuFrame::with_device_bytes(state, bytes))))
            },
            |_, work, error| {
                let MergeWork::Merge { fan_in, attempt } = work else { return Err(error) };
                match reduce_merge_fan_in(fan_in) {
                    Some(fan_in) if attempt < max_attempts => {
                        Ok(vec![MergeWork::Merge { fan_in, attempt: attempt + 1 }])
                    },
                    _ if splittable => Ok(vec![MergeWork::SplitPartitions]),
                    _ => Err(exhausted_merge(error, partition, fan_in, attempt)),
                }
            },
        );
        self.facts.merge_time += timer.elapsed();
        let Some((fan_in, merged)) = merged.expect("one merge is pending")? else {
            self.rejected_merge_splits += 1;
            self.partition_again(execution, 2 * self.partition_count())?;
            return Ok(true);
        };

        let state = &mut self.partitions[partition];
        state.inputs_mut(inputs).drain(..fan_in).for_each(drop);
        let bytes = merged.device_bytes();
        state.merged.push(self.store.insert(merged.frame, bytes, next_use(BatchKind::MergedState, partition)));
        let held_bytes = state.held_bytes.min(state.partial_bytes());
        self.resize_hold(partition, held_bytes);
        self.facts.folds += 1;
        self.facts.max_fan_in = self.facts.max_fan_in.max(fan_in);
        Ok(false)
    }

    /// Raises the partition count when the merged state of `partition` outgrew its target. Returns
    /// whether it did.
    fn grow(&mut self, execution: &mut BoundedExecutionAttempt<'_>, partition: usize) -> Result<bool> {
        let partition_count = self.partition_count();
        let merged_bytes = self.partitions[partition].merged_bytes();
        if self.target.is_global()
            || partition_count >= MAX_AGGREGATE_PARTITIONS
            || merged_bytes <= self.partition_target_bytes.saturating_mul(PARTITION_GROWTH_FACTOR)
        {
            return Ok(false);
        }
        let factor = merged_bytes.div_ceil(self.partition_target_bytes).next_power_of_two();
        let factor = usize::try_from(factor).unwrap_or(MAX_AGGREGATE_PARTITIONS);
        self.partition_again(execution, factor.saturating_mul(partition_count))?;
        Ok(true)
    }

    /// Cuts every stored state for `partition_count` partitions, within the limit on their number.
    /// The states are cut one at a time, and a state leaves the store only after its slices are
    /// stored, so an error leaves every state stored.
    pub(super) fn partition_again(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        partition_count: usize,
    ) -> Result<()> {
        let grown_count = partition_count.min(MAX_AGGREGATE_PARTITIONS);
        let grown = std::mem::replace(&mut self.partitions, empty_partitions(grown_count));
        // Each new partition decides again whether its partials need a charge.
        self.hold.try_resize(0);
        for PartitionState { partials, merged, .. } in grown {
            for (inputs, batches) in [(MergeInputs::Partials, partials), (MergeInputs::MergedStates, merged)] {
                self.recut.extend(batches.into_iter().map(|state| RecutBatch::State { inputs, state }));
            }
        }
        self.cut_again(execution)
    }

    /// Cuts the states that wait in `recut` for the current partition count, in order. Each step
    /// keeps its input stored until its output is: the hash partition of a state replaces the
    /// state, and each copy out of it is stored before the next one starts.
    fn cut_again(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Result<()> {
        let Self { target, store, partitions, recut, .. } = self;
        let partition_count = partitions.len();
        while let Some(batch) = recut.front_mut() {
            match batch {
                RecutBatch::State { state, .. } if state.num_rows() == 0 => {
                    recut.pop_front();
                },
                RecutBatch::State { inputs, state } => {
                    let (rows, offsets) = run_step(execution, HASH_PARTITION_STAGE, |execution| {
                        let pin = state.pin(execution.metrics())?;
                        let keys = &target.state_key_columns;
                        hash_partition(execution, target.node_id, RECUT_BOUNDARY, pin.frame(), keys, partition_count)
                    })?;
                    let rows = store.insert(rows.frame, rows.device_bytes, next_use(inputs.kind(), 0));
                    *batch = RecutBatch::Partitioned { inputs: *inputs, rows, offsets, next: 0 };
                },
                RecutBatch::Partitioned { inputs, rows, offsets, next } => {
                    let Some(partition) = offsets.non_empty_partitions().find(|&partition| partition >= *next) else {
                        recut.pop_front();
                        continue;
                    };
                    let PartitionRows { frame, .. } = run_step(execution, HASH_PARTITION_STAGE, |execution| {
                        let pin = rows.pin(execution.metrics())?;
                        offsets.copy(execution, target.node_id, RECUT_BOUNDARY, pin.frame(), partition)
                    })?;
                    let bytes = frame.device_bytes();
                    let stored = store.insert(frame.frame, bytes, next_use(inputs.kind(), partition));
                    partitions[partition].inputs_mut(*inputs).push(stored);
                    *next = partition + 1;
                },
            }
        }
        Ok(())
    }

    /// Folds every partition to its final merged state.
    pub(super) fn into_merged(mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Result<MergedStates> {
        while let Some(partition) = self.partitions.iter().position(PartitionState::is_unfolded) {
            self.fold(execution, partition)?;
        }
        let partition_count = self.partition_count();
        let partitions = self
            .partitions
            .into_iter()
            .enumerate()
            .filter_map(|(partition, mut state)| Some((partition, state.merged.pop()?)))
            .collect();
        Ok(MergedStates { partition_count, partitions, facts: self.facts })
    }
}

/// Budget label of the cuts of stored states for a higher partition count.
const RECUT_BOUNDARY: &str = "final_aggregate_hash_partition";

fn empty_partitions(count: usize) -> Vec<PartitionState> {
    (0..count).map(|_| PartitionState::default()).collect()
}

fn exhausted_merge(error: QueryError, partition: usize, fan_in: usize, attempt: usize) -> QueryError {
    error
        .with_fact_if_absent("retry_action", "fail_min_merge_fan_in")
        .with_fact_if_absent("resume_boundary", "final_merge")
        .with_fact_if_absent("partition", partition)
        .with_fact_if_absent("merge_fan_in", fan_in)
        .with_fact_if_absent("attempt", attempt)
}
