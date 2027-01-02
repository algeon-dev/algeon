//! Accumulation of mergeable aggregate state over an input that arrives in pieces.
//!
//! Every aggregate whose partial states merge runs here: global aggregates, grouped aggregates and
//! grouping sets, over source batches (`source.rs`) or resident frames (`stream.rs`). Aggregates
//! that need all rows of a group at once do not (`whole_input.rs`).
//!
//! Each piece takes one of two treatments (`InputTreatment`). A piece whose group keys repeat is
//! aggregated whole, and its small partial state is cut by the state keys. Otherwise the piece is
//! cut by its group keys, and the slices wait until their input partition is worth one partial
//! aggregate. A distinct-key sample of the piece decides (`key_sample.rs`), and the results of the
//! earlier pieces decide whether a sample is needed. Partial states then merge per state partition
//! (`states.rs`), and each merged partition is finalized alone (`finish.rs`), because a group
//! lives in one partition.
//!
//! Waiting slices, partial states and merged states are batches of the attempt's
//! `AttemptBatchStore`, and an input partition goes to its partial aggregate as the handles of its
//! slices. Input slices up to the partition batch limit are uncharged. Past it they
//! are charged to the attempt's retained-state share, which kept join tables and waiting partial
//! states also draw on. When the share refuses them, the partition that holds the most bytes is
//! aggregated first, until the rest fits.
//!
//! Work on a piece or on an input partition (`staging.rs`) holds no accumulation state, so it can
//! run on an execution lane. The coordinator commits each output in dispatch order. The first
//! committed piece with rows fixes both partition counts. Pieces that started before that commit
//! arrive uncut, and the coordinator cuts them. States that were cut for another count are cut
//! again when they are committed.
//!
//! Each stored batch carries the pass in which it is read next (`BatchKind`), and the store moves
//! the batch read last to host memory first. A state's pass follows from its partition's next
//! fold, which the accumulation predicts from what the committed pieces showed of the input
//! (`InputProgress`). Room made ahead of a source batch moves only the states that no fold reads
//! before the input ends (`SourceQueue`).

use std::{fmt::Display, sync::Arc};

use arrow::datatypes::SchemaRef as ArrowSchemaRef;
use query_runtime::runtime::{AttemptBatchStore, HoldCharge, HoldShare, NextUse, Spare, StoredBatch};

use super::{
    AggregateNode, BoundedExecutionAttempt, BoundedSourceBatchingPolicy, NodeId, ResidentGpuFrame, Result,
    SourceAggregateTopK, execute_compiled_bounded_aggregate_from_empty_input, hash_partition::PartitionRows,
    lower_aggregate_spec_keys, lower_final_aggregate_spec,
};
use crate::exec::bounded::compiled::CompiledGpuResource;

mod finish;
mod key_sample;
mod staging;
mod states;
#[cfg(test)]
mod tests;

pub(super) use staging::{
    CountSource, InputPartition, InputPiece, InputShare, PartitionSlices, ReducedPartition, StagedPiece,
    reduce_partition, stage_piece,
};
use staging::{StagedRows, WaitingInputPartition, cut_input_rows};
use states::PartitionStates;

/// One aggregate node as its accumulation and lane work read it.
pub(super) struct AggregateTarget {
    pub(super) node_id: NodeId,
    pub(super) aggregate: AggregateNode,
    pub(super) input_schema: ArrowSchemaRef,
    pub(super) output_schema: ArrowSchemaRef,
    /// Group-key columns of an input piece. Empty for a global aggregate.
    input_key_columns: Vec<String>,
    /// Key columns of a partial or merged state, including the grouping id of grouping sets. Empty
    /// for a global aggregate.
    state_key_columns: Vec<String>,
}

impl AggregateTarget {
    pub(super) fn new(
        node_id: NodeId,
        aggregate: &AggregateNode,
        input_schema: &ArrowSchemaRef,
        output_schema: &ArrowSchemaRef,
    ) -> Result<Arc<Self>> {
        let spec = &aggregate.spec;
        let (input_key_columns, state_key_columns) = if spec.group_exprs.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let mut input_key_columns = lower_aggregate_spec_keys(spec)?.key_columns;
            // The grouping id of grouping sets is no input column.
            input_key_columns.truncate(spec.group_exprs.len());
            (input_key_columns, lower_final_aggregate_spec(spec)?.key_columns)
        };
        Ok(Arc::new(Self {
            node_id,
            aggregate: aggregate.clone(),
            input_schema: Arc::clone(input_schema),
            output_schema: Arc::clone(output_schema),
            input_key_columns,
            state_key_columns,
        }))
    }

    pub(super) fn is_global(&self) -> bool {
        self.state_key_columns.is_empty()
    }

    /// Whether the groups of one input partition all belong to the state partition of the same
    /// index, given equal counts. A grouping set that rolls a key up gathers its groups from
    /// several input partitions.
    fn input_partitions_align_with_states(&self) -> bool {
        self.aggregate.spec.grouping_sets.is_none()
    }

    pub(super) fn task_id(&self, stage: &str, work: impl Display) -> String {
        format!("aggregate.node{}.{stage}.{work}", self.node_id)
    }
}

/// Partitions of waiting input rows and of states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PartitionCounts {
    inputs: usize,
    states: usize,
}

/// What happens to the next input piece.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InputTreatment {
    /// Aggregate the piece whole.
    Reduce,
    /// Cut the piece by its group keys.
    Partition,
    /// Let a sample of the piece's group keys choose.
    Sample,
}

/// Chooses treatments from the committed pieces.
///
/// A reduced piece shows its own reduction, so pieces keep being reduced while each at least
/// halves its rows. A partitioned piece shows nothing about its keys. After a sample chose
/// partitioning, the next sample therefore waits for twice as many pieces as the last one, which
/// bounds the samples of a long input by the logarithm of its pieces.
#[derive(Debug)]
struct TreatmentHistory {
    reduces: bool,
    pieces_until_sample: u32,
    sample_interval: u32,
}

impl TreatmentHistory {
    fn new() -> Self {
        Self { reduces: false, pieces_until_sample: 0, sample_interval: 1 }
    }

    /// The treatment of a piece dispatched now. Pieces already on lanes count when they commit.
    fn next(&mut self) -> InputTreatment {
        if self.reduces {
            return InputTreatment::Reduce;
        }
        if self.pieces_until_sample > 0 {
            self.pieces_until_sample -= 1;
            return InputTreatment::Partition;
        }
        InputTreatment::Sample
    }

    fn observe(&mut self, rows: &StagedRows) {
        match *rows {
            StagedRows::Reduced { input_rows, state_rows, .. } => {
                self.reduces = state_rows.saturating_mul(2) <= input_rows;
            },
            StagedRows::Partitioned { sampled: true, .. } => {
                self.reduces = false;
                self.pieces_until_sample = self.sample_interval;
                self.sample_interval = self.sample_interval.saturating_mul(2);
            },
            StagedRows::Partitioned { sampled: false, .. } => {},
        }
    }
}

/// Source facts of the rows in a piece or an input partition, for the partial aggregate's record.
#[derive(Debug, Clone, Copy)]
pub(super) struct SourceFacts {
    pub(super) chunk_index: usize,
    pub(super) attempt: usize,
    pub(super) row_groups: u64,
    pub(super) reads_all_row_groups: bool,
    pub(super) known_rows: Option<u64>,
    pub(super) estimated_read_bytes: Option<u64>,
    pub(super) size_estimate_based: bool,
    pub(super) has_stages: bool,
}

impl SourceFacts {
    fn joined(self, other: Self) -> Self {
        let sum = |left: Option<u64>, right: Option<u64>| Some(left?.saturating_add(right?));
        Self {
            chunk_index: self.chunk_index.min(other.chunk_index),
            attempt: self.attempt.max(other.attempt),
            row_groups: self.row_groups.saturating_add(other.row_groups),
            reads_all_row_groups: self.reads_all_row_groups && other.reads_all_row_groups,
            known_rows: sum(self.known_rows, other.known_rows),
            estimated_read_bytes: sum(self.estimated_read_bytes, other.estimated_read_bytes),
            size_estimate_based: self.size_estimate_based || other.size_estimate_based,
            has_stages: self.has_stages || other.has_stages,
        }
    }
}

/// The passes in which the stored batches of an accumulation are read, in their order. A fold reads
/// the partial and merged states of its partition together, so the partition's next fold decides
/// when its states are read, whatever their kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BatchKind {
    /// An input frame pulled ahead, read when it is cut.
    InputFrame,
    /// An input slice, read by its input partition's partial aggregate.
    InputSlice,
    /// A state of a partition that folds again before the input ends.
    RunningFoldState,
    /// A state of a partition that folds once more after the input ended.
    LastFoldState,
    /// A state that only the output still reads.
    OutputState,
}

/// When the batch of `kind` at `order` is read, for the eviction order of the batch store. The order
/// of a frame pulled ahead is its place in the input, and that of a slice or state its partition,
/// because the final merges and the streamed output go through the partitions in ascending order.
pub(super) const fn next_use(kind: BatchKind, order: usize) -> NextUse {
    NextUse::new(kind as u8, order as u64)
}

/// What room made ahead of a source batch leaves on the device: the input and the states of
/// partitions that fold again before the input ends. Moving such a state ahead of a batch copies it
/// back at the next fold, for every batch, while a state read only after the input ended is copied
/// once and every later batch gains the room.
pub(super) const SPARE_RUNNING_FOLDS: Spare = Spare::UsedBefore(next_use(BatchKind::LastFoldState, 0));

/// What room made for a batch that cutting cannot shrink further leaves on the device: input
/// frames and waiting slices, which the next partial aggregates read.
pub(super) const SPARE_INPUT: Spare = Spare::UsedBefore(next_use(BatchKind::RunningFoldState, 0));

/// What the committed pieces showed of the whole input, from which the accumulation predicts the
/// folds that are still to come.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct InputProgress {
    /// Rows the committed pieces left after the source stages.
    staged_rows: u64,
    /// The part of the input the committed pieces cover, out of `whole`.
    covered: u64,
    whole: u64,
    /// No measure of the whole input exists, because a producer makes the rest of it.
    end_unknown: bool,
    /// Input rows whose partial states were committed.
    aggregated_rows: u64,
}

impl InputProgress {
    /// Input rows still to come and input rows already aggregated, or `None` while nothing was
    /// aggregated or the end of the input is unknown. Waiting slices and pieces still running count
    /// as still to come.
    fn rows_to_come(self) -> Option<(u64, u64)> {
        if self.end_unknown || self.covered == 0 || self.aggregated_rows == 0 {
            return None;
        }
        let whole_rows =
            u128::from(self.staged_rows) * u128::from(self.whole.max(self.covered)) / u128::from(self.covered);
        let whole_rows = u64::try_from(whole_rows).unwrap_or(u64::MAX);
        Some((whole_rows.saturating_sub(self.aggregated_rows), self.aggregated_rows))
    }
}

/// Device bytes of the attempt's stored batches when a source batch is sized.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct StoredBytes {
    pub(super) device: u64,
    /// The part of `device` that moving the states read only after the input ended to the
    /// attempt's HOST share could free.
    pub(super) after_input: u64,
    /// The part of `device` that moving every state could free.
    pub(super) states: u64,
}

/// Input slices that wait for one partial aggregate.
#[derive(Default)]
struct WaitingPartition {
    slices: Vec<StoredBatch>,
    bytes: u64,
    source: Option<SourceFacts>,
}

pub(super) struct AggregateAccumulation {
    target: Arc<AggregateTarget>,
    store: AttemptBatchStore,
    policy: BoundedSourceBatchingPolicy,
    device_budget_bytes: u64,
    treatments: TreatmentHistory,
    inputs: Vec<WaitingPartition>,
    input_hold: HoldCharge,
    progress: InputProgress,
    /// `None` until a piece with rows fixed the partition counts.
    states: Option<PartitionStates>,
}

impl AggregateAccumulation {
    pub(super) fn new(execution: &BoundedExecutionAttempt<'_>, target: &Arc<AggregateTarget>) -> Result<Self> {
        let store = execution.batches()?.clone();
        Ok(Self {
            target: Arc::clone(target),
            policy: BoundedSourceBatchingPolicy::default(),
            device_budget_bytes: execution.device_budget_bytes(),
            treatments: TreatmentHistory::new(),
            inputs: Vec::new(),
            input_hold: store.charge(HoldShare::RetainedState),
            progress: InputProgress::default(),
            store,
            states: None,
        })
    }

    /// Records that the rest of the input is made by a producer, so no piece says how much of the
    /// input it covers.
    pub(super) fn input_end_is_unknown(&mut self) {
        self.progress.end_unknown = true;
    }

    /// Records that a committed piece covered `share` of the input, whether or not it left rows.
    pub(super) fn observe_share(&mut self, share: InputShare) {
        self.progress.covered = self.progress.covered.saturating_add(share.part);
        self.progress.whole = self.progress.whole.max(share.whole);
    }

    /// Sets the next use of every stored state from the folds predicted now, before a source batch
    /// is sized and before an eviction reads that order.
    pub(super) fn refresh_next_uses(&mut self) {
        if let Some(states) = self.states.as_mut() {
            states.refresh_next_uses(self.progress);
        }
    }

    /// The partition counts, once the first piece with rows fixed them.
    pub(super) fn counts(&self) -> Option<PartitionCounts> {
        let states = self.states.as_ref()?.partition_count();
        Some(PartitionCounts { inputs: self.inputs.len(), states })
    }

    /// Device bytes of the batches that wait in the attempt, in every fragment and on every lane,
    /// and the parts of them that room made ahead of a source batch could move to host memory now.
    pub(super) fn stored_bytes(&self) -> StoredBytes {
        StoredBytes {
            device: self.store.usage().stored_bytes,
            after_input: self.store.movable_bytes(SPARE_RUNNING_FOLDS),
            states: self.store.movable_bytes(SPARE_INPUT),
        }
    }

    /// Bytes of input that may wait in the attempt without a charge on the retained-state share.
    pub(super) fn uncharged_input_bytes(&self) -> u64 {
        self.policy.source_adjacent_partition_batch_byte_limit_for_budget(self.device_budget_bytes)
    }

    pub(super) fn next_treatment(&mut self) -> InputTreatment {
        if self.target.is_global() { InputTreatment::Reduce } else { self.treatments.next() }
    }

    pub(super) fn commit_piece(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        piece: StagedPiece,
    ) -> Result<()> {
        let StagedPiece { counts, rows } = piece;
        if self.states.is_none() {
            self.inputs = (0..counts.inputs).map(|_| WaitingPartition::default()).collect();
            let store = self.store.clone();
            self.states = Some(PartitionStates::new(execution, Arc::clone(&self.target), store, counts.states));
        }
        self.treatments.observe(&rows);
        match rows {
            StagedRows::Reduced { input_rows, states, .. } => {
                self.progress.staged_rows += input_rows;
                self.progress.aggregated_rows += input_rows;
                self.commit_states(execution, states)
            },
            StagedRows::Partitioned { rows, source, .. } => {
                self.progress.staged_rows +=
                    rows.slices.iter().map(|slice| slice.frame.frame.num_rows() as u64).sum::<u64>();
                let partition_count = self.inputs.len();
                if rows.partition_count == partition_count {
                    self.hold_rows(rows, source);
                    return Ok(());
                }
                for PartitionRows { frame, .. } in rows.slices {
                    let rows = cut_input_rows(execution, &self.target, frame, partition_count)?;
                    self.hold_rows(rows, source);
                }
                Ok(())
            },
        }
    }

    /// Lets the slices of one piece wait in their input partitions.
    fn hold_rows(&mut self, rows: PartitionSlices, source: Option<SourceFacts>) {
        for PartitionRows { partition, frame } in rows.slices {
            let bytes = frame.device_bytes();
            let waiting = &mut self.inputs[partition];
            waiting.slices.push(self.store.insert(frame.frame, bytes, next_use(BatchKind::InputSlice, partition)));
            waiting.bytes += bytes;
            waiting.source = match (waiting.source, source) {
                (Some(earlier), Some(source)) => Some(earlier.joined(source)),
                (earlier, source) => earlier.or(source),
            };
        }
    }

    /// Commits the partial states of one input partition.
    pub(super) fn commit_partition(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        partition: ReducedPartition,
    ) -> Result<()> {
        self.progress.aggregated_rows += partition.input_rows;
        self.commit_states(execution, partition.states)
    }

    fn commit_states(&mut self, execution: &mut BoundedExecutionAttempt<'_>, states: PartitionSlices) -> Result<()> {
        self.states.as_mut().expect("states follow the piece that fixed the partition counts").push(execution, states)
    }

    /// An input partition to aggregate now: one that filled its batch, or the largest one while the
    /// waiting slices exceed what the attempt may hold.
    pub(super) fn take_ready_partition(&mut self) -> Option<WaitingInputPartition> {
        let full = self.inputs.iter().position(|waiting| {
            // A lone slice gains nothing from a batch of its own, so only its count could fill it.
            let bytes = if waiting.slices.len() > 1 { waiting.bytes } else { 0 };
            self.policy.source_adjacent_partition_batch_ready(waiting.slices.len(), bytes, self.device_budget_bytes)
        });
        let partition = match full {
            Some(partition) => partition,
            None if self.hold_inputs() => return None,
            None => self.largest_waiting_partition()?,
        };
        Some(self.take_partition(partition))
    }

    /// An input partition to aggregate after the last piece committed, largest first so that lanes
    /// finish together.
    pub(super) fn take_waiting_partition(&mut self) -> Option<WaitingInputPartition> {
        self.largest_waiting_partition().map(|partition| self.take_partition(partition))
    }

    fn largest_waiting_partition(&self) -> Option<usize> {
        (0..self.inputs.len())
            .filter(|&partition| !self.inputs[partition].slices.is_empty())
            .max_by_key(|&partition| (self.inputs[partition].bytes, std::cmp::Reverse(partition)))
    }

    /// Sizes the charge of the waiting slices and returns whether they may keep waiting.
    fn hold_inputs(&mut self) -> bool {
        let bytes = self.inputs.iter().map(|waiting| waiting.bytes).sum::<u64>();
        self.input_hold.try_resize(if bytes > self.uncharged_input_bytes() { bytes } else { 0 })
    }

    fn take_partition(&mut self, partition: usize) -> WaitingInputPartition {
        let counts = self.counts().expect("a waiting slice follows the piece that fixed the partition counts");
        let non_empty_partitions = self.inputs.iter().filter(|waiting| !waiting.slices.is_empty()).count();
        let WaitingPartition { slices, source, .. } = std::mem::take(&mut self.inputs[partition]);
        WaitingInputPartition { partition, slices, source, counts, non_empty_partitions }
    }

    /// Stages a resident frame on the calling thread, commits it, and aggregates the input
    /// partitions it filled. `share` is the part of the whole input the frame covers.
    pub(super) fn push_frame(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        frame: ResidentGpuFrame,
        share: InputShare,
    ) -> Result<()> {
        self.observe_share(share);
        let counts = self.counts().map_or(CountSource::Open(share), CountSource::Fixed);
        let treatment = self.next_treatment();
        let target = Arc::clone(&self.target);
        let Some(piece) = stage_piece(execution, &target, InputPiece { rows: frame, source: None }, treatment, counts)?
        else {
            return Ok(());
        };
        self.commit_piece(execution, piece)?;
        while let Some(partition) = self.take_ready_partition() {
            let partition = partition.take_out(execution)?;
            let states = reduce_partition(execution, &target, partition)?;
            self.commit_partition(execution, states)?;
        }
        Ok(())
    }

    /// Aggregates what still waits, merges every partition and finalizes the output: one frame, or
    /// a stream of one frame per partition when `preserve_output_stream` is set. `topk` prunes each
    /// partition to the rows that can reach a later top-k.
    pub(super) fn finish(
        mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        topk: Option<&SourceAggregateTopK<'_>>,
        preserve_output_stream: bool,
    ) -> Result<CompiledGpuResource> {
        while let Some(partition) = self.take_waiting_partition() {
            let partition = partition.take_out(execution)?;
            let states = reduce_partition(execution, &self.target, partition)?;
            self.commit_partition(execution, states)?;
        }
        // The input no longer waits, and the merges below hold partial states on the same share.
        drop(self.input_hold);
        let merged = self.states.map(|states| states.into_merged(execution)).transpose()?;
        match merged {
            Some(merged) if !merged.partitions.is_empty() => {
                finish::finish_merged_states(execution, &self.target, merged, topk, preserve_output_stream)
            },
            _ => execute_compiled_bounded_aggregate_from_empty_input(
                execution,
                self.target.node_id,
                &self.target.aggregate,
                &self.target.input_schema,
                &self.target.output_schema,
            )
            .map(CompiledGpuResource::new),
        }
    }
}
