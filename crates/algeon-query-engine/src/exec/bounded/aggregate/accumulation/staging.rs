//! The work on one input piece or one input partition, private to the caller until it commits.
//!
//! These functions run on an execution lane or on the coordinator and touch no accumulation
//! state. A piece either turns into partial states at once, cut by the state keys, or is cut by
//! the group keys so that its rows join the rows other pieces hold for the same partition.
//!
//! The work is a sequence of steps ([`run_step`]): the concatenation of an input partition's
//! slices, each hash partition and each of its copies, and each partial aggregate. A step keeps
//! its input until its output exists, so a step the query cap rejects can run again, and the
//! input drops before the next step allocates.

use std::time::Instant;

#[cfg(test)]
use cudf::runtime::CudaStream;
use query_runtime::runtime::StoredBatch;

use super::{AggregateTarget, InputTreatment, PartitionCounts, SourceFacts, key_sample::sample_shows_reduction};
use crate::exec::{
    bounded::{
        BoundedExecutionAttempt, BoundedSourceBatchingPolicy, GpuDataFrame, ResidentGpuFrame, Result,
        aggregate::{
            hash_partition::{PartitionRows, aggregate_partition_count, concatenate_rows, hash_partition_rows},
            sizing::{aggregate_input_upper_bound_bytes, partial_aggregate_work_reservation_upper_bound_bytes},
            start_aggregate_chunk_stage,
        },
        compiled::lanes::{LaneDispatchHandoff, LaneHandoff, LaneInput, LaneOutput},
        cudf_query_error, execution_budget_token_for_boundary, observe_device_memory_bytes,
    },
    operators::{PartialAggregateInputEvidence, execute_partial_aggregate_with_budget},
    retry::{RetryLimits, run_step},
};

/// The part of the whole input one piece covers, in one measure: planned source bytes or rows.
/// It scales what the first piece left to what the input will leave.
#[derive(Debug, Clone, Copy)]
pub(in crate::exec::bounded::aggregate) struct InputShare {
    pub(in crate::exec::bounded::aggregate) part: u64,
    pub(in crate::exec::bounded::aggregate) whole: u64,
}

impl InputShare {
    fn scale(self, bytes: u64) -> u64 {
        let part = self.part.max(1);
        let whole = self.whole.max(part);
        (u128::from(bytes) * u128::from(whole) / u128::from(part)).min(u128::from(u64::MAX)) as u64
    }
}

/// Where a piece takes its partition counts from.
#[derive(Debug, Clone, Copy)]
pub(in crate::exec::bounded::aggregate) enum CountSource {
    Fixed(PartitionCounts),
    /// No piece with rows was committed before this one started. The piece proposes counts from
    /// what it leaves and stays in one partition.
    Open(InputShare),
}

/// One input piece after its source stages.
pub(in crate::exec::bounded::aggregate) struct InputPiece {
    pub(in crate::exec::bounded::aggregate) rows: ResidentGpuFrame,
    /// `None` for a resident frame.
    pub(in crate::exec::bounded::aggregate) source: Option<SourceFacts>,
}

/// Partial states, cut into `partition_count` partitions by the state keys, or input rows, cut by
/// the group keys. Each slice of states comes from one partial aggregate, so its keys are unique.
pub(in crate::exec::bounded::aggregate) struct PartitionSlices {
    pub(super) partition_count: usize,
    pub(super) slices: Vec<PartitionRows>,
}

/// What one piece left.
pub(in crate::exec::bounded::aggregate) struct StagedPiece {
    /// The fixed counts, or the ones this piece proposes.
    pub(super) counts: PartitionCounts,
    pub(super) rows: StagedRows,
}

pub(super) enum StagedRows {
    Reduced {
        input_rows: u64,
        state_rows: u64,
        states: PartitionSlices,
    },
    Partitioned {
        rows: PartitionSlices,
        source: Option<SourceFacts>,
        /// Whether the piece's own key sample chose partitioning.
        sampled: bool,
    },
}

/// One input partition handed out of the accumulation, with its slices still in the attempt's
/// batch store.
pub(in crate::exec::bounded::aggregate) struct WaitingInputPartition {
    pub(super) partition: usize,
    pub(super) slices: Vec<StoredBatch>,
    pub(super) source: Option<SourceFacts>,
    pub(super) counts: PartitionCounts,
    pub(super) non_empty_partitions: usize,
}

impl WaitingInputPartition {
    /// Takes the slices out of the store in one step, for the partial aggregate of the partition.
    ///
    /// This runs on the coordinator. A slice that moved to host memory is copied back on the
    /// stream it is bound to, which is the coordinator's, and the frames it returns are the only
    /// owners of their columns, so a lane can take them over without a copy.
    pub(in crate::exec::bounded::aggregate) fn take_out(
        self,
        execution: &mut BoundedExecutionAttempt<'_>,
    ) -> Result<InputPartition> {
        let Self { partition, slices, source, counts, non_empty_partitions } = self;
        let frames = run_step(execution, TAKE_OUT_STAGE, |execution| {
            let pins = slices.iter().map(|slice| slice.pin(execution.metrics())).collect::<Result<Vec<_>>>()?;
            let frames = pins
                .iter()
                .zip(&slices)
                .map(|(pin, slice)| ResidentGpuFrame::with_device_bytes(pin.frame().clone(), slice.device_bytes()));
            Ok(frames.collect::<Vec<_>>())
        })
        .map_err(|error| error.with_fact("partition", partition))?;
        Ok(InputPartition { partition, slices: frames, source, counts, non_empty_partitions })
    }
}

/// One input partition on its way to its partial aggregate. Its slices have left the attempt's
/// batch store and belong to the work that aggregates them.
pub(in crate::exec::bounded::aggregate) struct InputPartition {
    partition: usize,
    slices: Vec<ResidentGpuFrame>,
    source: Option<SourceFacts>,
    counts: PartitionCounts,
    non_empty_partitions: usize,
}

#[cfg(test)]
impl InputPartition {
    /// Whether every slice orders its work and its release on `stream`.
    pub(super) fn uses_stream(&self, stream: &CudaStream) -> bool {
        self.slices.iter().all(|slice| slice.frame.frame().uses_stream(stream))
    }
}

impl LaneInput for InputPartition {
    fn move_to_lane(self, handoff: &LaneDispatchHandoff<'_>) -> Result<Self> {
        Ok(Self { slices: self.slices.move_to_lane(handoff)?, ..self })
    }
}

impl LaneOutput for PartitionSlices {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        Ok(Self { partition_count: self.partition_count, slices: self.slices.move_to_coordinator(handoff)? })
    }
}

impl LaneOutput for StagedPiece {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        let rows = match self.rows {
            StagedRows::Reduced { input_rows, state_rows, states } => {
                StagedRows::Reduced { input_rows, state_rows, states: states.move_to_coordinator(handoff)? }
            },
            StagedRows::Partitioned { rows, source, sampled } => {
                StagedRows::Partitioned { rows: rows.move_to_coordinator(handoff)?, source, sampled }
            },
        };
        Ok(Self { counts: self.counts, rows })
    }
}

/// Turns one piece into partial states or into slices of the input partitions. A piece without
/// rows leaves nothing.
pub(in crate::exec::bounded::aggregate) fn stage_piece(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    piece: InputPiece,
    treatment: InputTreatment,
    counts: CountSource,
) -> Result<Option<StagedPiece>> {
    let InputPiece { rows, source } = piece;
    let input_rows = rows.frame.num_rows() as u64;
    if input_rows == 0 {
        return Ok(None);
    }
    let input_partitions = match counts {
        CountSource::Fixed(counts) => counts.inputs,
        CountSource::Open(_) if target.is_global() => 1,
        CountSource::Open(share) => {
            let bytes = input_partition_bytes(execution, target, &rows)?;
            aggregate_partition_count(execution.context(), share.scale(bytes)).min(
                BoundedSourceBatchingPolicy::default()
                    .source_adjacent_max_input_partitions(execution.device_budget_bytes()),
            )
        },
    };
    // A piece that is the whole input and fits one partition is aggregated once either way.
    let aggregated_once =
        input_partitions == 1 && matches!(counts, CountSource::Open(share) if share.part >= share.whole);
    let sampled = treatment == InputTreatment::Sample && !aggregated_once;
    let reduce = aggregated_once
        || match treatment {
            InputTreatment::Reduce => true,
            InputTreatment::Partition => false,
            InputTreatment::Sample => sample_shows_reduction(execution, target, &rows)?,
        };
    if !reduce {
        let (counts, partition_count) = match counts {
            CountSource::Fixed(counts) => (counts, counts.inputs),
            // Rows say how many groups there are at most. The states start with one partition per
            // input partition, which needs no second cut, and gain partitions when they outgrow
            // them.
            CountSource::Open(_) => (PartitionCounts { inputs: input_partitions, states: input_partitions }, 1),
        };
        let rows = cut_input_rows(execution, target, rows, partition_count)?;
        return Ok(Some(StagedPiece { counts, rows: StagedRows::Partitioned { rows, source, sampled } }));
    }

    let evidence = PartialAggregateInputEvidence {
        source_adjacent_partition_strategy: if target.is_global() { "none" } else { "local_reduction" },
        source_adjacent_max_partition_fan_in: Some(1),
        ..partition_evidence(target, source, None, 1)
    };
    let boundary = if source.is_some() { "chunk_operator" } else { "compiled_aggregate_partial_state_work" };
    let states = reduce_rows(execution, target, boundary, 0, rows, source, evidence)?;
    let state_rows = states.iter().map(|state| state.frame.num_rows() as u64).sum();
    let (counts, partition_count) = match counts {
        CountSource::Fixed(counts) => (counts, counts.states),
        CountSource::Open(_) if target.is_global() => (PartitionCounts { inputs: 1, states: 1 }, 1),
        CountSource::Open(share) => {
            let bytes = states.iter().map(ResidentGpuFrame::device_bytes).sum();
            let states = aggregate_partition_count(execution.context(), share.scale(bytes));
            (PartitionCounts { inputs: input_partitions, states }, 1)
        },
    };
    let states = cut_states(execution, target, states, partition_count)?;
    Ok(Some(StagedPiece { counts, rows: StagedRows::Reduced { input_rows, state_rows, states } }))
}

/// The partial states of one input partition, and the input rows they cover.
pub(in crate::exec::bounded::aggregate) struct ReducedPartition {
    pub(super) input_rows: u64,
    pub(super) states: PartitionSlices,
}

impl LaneOutput for ReducedPartition {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        Ok(Self { input_rows: self.input_rows, states: self.states.move_to_coordinator(handoff)? })
    }
}

/// Computes the partial states of one input partition. Its groups belong to the state partition
/// of the same index when the two cuts use the same keys and count.
pub(in crate::exec::bounded::aggregate) fn reduce_partition(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    input: InputPartition,
) -> Result<ReducedPartition> {
    let InputPartition { partition, slices, source, counts, non_empty_partitions } = input;
    let fan_in = slices.len();
    let input_rows = slices.iter().map(|slice| slice.frame.num_rows() as u64).sum();
    let rows = concatenate_slices(execution, target, partition, slices)?;
    let evidence = PartialAggregateInputEvidence {
        source_adjacent_partition_strategy: "group_key",
        source_adjacent_non_empty_partition_count: Some(non_empty_partitions as u64),
        ..partition_evidence(target, source, Some(counts.inputs), fan_in)
    };
    let states = reduce_rows(
        execution,
        target,
        "source_adjacent_partitioned_partial_aggregate",
        partition,
        rows,
        source,
        evidence,
    )?;
    let states = if target.input_partitions_align_with_states() && counts.inputs == counts.states {
        let slices = states.into_iter().map(|frame| PartitionRows { partition, frame }).collect();
        PartitionSlices { partition_count: counts.states, slices }
    } else {
        cut_states(execution, target, states, counts.states)?
    };
    Ok(ReducedPartition { input_rows, states })
}

/// Cuts input rows into `partition_count` partitions by the group keys.
pub(super) fn cut_input_rows(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    rows: ResidentGpuFrame,
    partition_count: usize,
) -> Result<PartitionSlices> {
    let slices = hash_partition_rows(
        execution,
        target.node_id,
        "source_adjacent_aggregate_hash_partition",
        rows,
        &target.input_key_columns,
        partition_count,
    )?;
    Ok(PartitionSlices { partition_count, slices })
}

/// Cuts partial or merged states into `partition_count` partitions by the state keys.
pub(super) fn cut_states(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    states: Vec<ResidentGpuFrame>,
    partition_count: usize,
) -> Result<PartitionSlices> {
    let mut slices = Vec::new();
    for state in states {
        slices.extend(hash_partition_rows(
            execution,
            target.node_id,
            "final_aggregate_hash_partition",
            state,
            &target.state_key_columns,
            partition_count,
        )?);
    }
    Ok(PartitionSlices { partition_count, slices })
}

/// Bytes the piece's rows occupy in their partitions: their own bytes, widened by the ratio of
/// the partial-state upper bound to the same byte model applied to the input when the state is
/// the larger. A partition holds its input slices and produces the state of the same rows, so the
/// larger of the two bounds its working set.
fn input_partition_bytes(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    rows: &ResidentGpuFrame,
) -> Result<u64> {
    let bytes = rows.device_bytes();
    let state = partial_aggregate_work_reservation_upper_bound_bytes(
        execution,
        &target.aggregate,
        &target.input_schema,
        &target.output_schema,
        &rows.frame,
    )?;
    let input = aggregate_input_upper_bound_bytes(execution, &target.input_schema, &rows.frame)?;
    Ok(match (state, input) {
        (Some(state), Some(input)) if state > input && input > 0 => {
            (u128::from(bytes) * u128::from(state) / u128::from(input)).min(u128::from(u64::MAX)) as u64
        },
        _ => bytes,
    })
}

fn partition_evidence(
    target: &AggregateTarget,
    source: Option<SourceFacts>,
    partition_count: Option<usize>,
    fan_in: usize,
) -> PartialAggregateInputEvidence {
    PartialAggregateInputEvidence {
        source_adjacent_partial: source.is_some_and(|source| source.has_stages),
        source_chunk_row_group_count: source.map_or(0, |source| source.row_groups),
        source_chunk_reads_all_row_groups: source.is_some_and(|source| source.reads_all_row_groups),
        source_chunk_known_row_count: source.and_then(|source| source.known_rows),
        source_chunk_estimated_source_read_bytes: source.and_then(|source| source.estimated_read_bytes),
        source_chunk_size_estimate_based: source.is_some_and(|source| source.size_estimate_based),
        source_adjacent_partition_strategy: "none",
        source_adjacent_partition_count: partition_count.map(|count| count as u64),
        source_adjacent_non_empty_partition_count: None,
        source_adjacent_partition_key_count: partition_count.map(|_| target.input_key_columns.len() as u64),
        source_adjacent_max_partition_fan_in: Some(fan_in as u64),
    }
}

/// Runs the partial aggregate over `rows`. Rows whose state can outgrow the attempt's grant are
/// halved first, as often as a failed read would be retried, and leave one state per piece.
fn reduce_rows(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    boundary: &'static str,
    partition: usize,
    rows: ResidentGpuFrame,
    source: Option<SourceFacts>,
    evidence: PartialAggregateInputEvidence,
) -> Result<Vec<ResidentGpuFrame>> {
    let mut pending = vec![(rows, RetryLimits::of(execution.context()).max_attempts - 1)];
    let mut states = Vec::with_capacity(1);
    while let Some((rows, splits)) = pending.pop() {
        execution.context().check_cancellation("query_engine.exec.bounded.aggregate_partial")?;
        let bound = partial_aggregate_work_reservation_upper_bound_bytes(
            execution,
            &target.aggregate,
            &target.input_schema,
            &target.output_schema,
            &rows.frame,
        )?;
        if splits > 0 && rows.frame.num_rows() > 1 && bound.is_some_and(|bytes| bytes > execution.device_budget_bytes())
        {
            let (left, right) = halve_rows(execution, target, rows)?;
            pending.push((right, splits - 1));
            pending.push((left, splits - 1));
            continue;
        }
        // The kernel holds its input until it returns, so the rows kept for another run release
        // only after the state's columns are cast and selected.
        let state = run_step(execution, PARTIAL_AGGREGATE_STAGE, |execution| {
            execute_partial_aggregate(execution, target, boundary, partition, &rows, source, evidence)
        })
        .map_err(|error| {
            error
                .with_fact_if_absent("node_id", target.node_id)
                .with_fact_if_absent("partition", partition)
                .with_fact_if_absent("stage", boundary)
        })?;
        states.push(state);
    }
    Ok(states)
}

/// Operations of the waits between runs of a step.
const PARTIAL_AGGREGATE_STAGE: &str = "query_engine.exec.bounded.aggregate_partial_step";
const CONCATENATE_STAGE: &str = "query_engine.exec.bounded.aggregate_partition_concat_step";
const TAKE_OUT_STAGE: &str = "query_engine.exec.bounded.aggregate_partition_take_out_step";

fn execute_partial_aggregate(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    boundary: &'static str,
    partition: usize,
    rows: &ResidentGpuFrame,
    source: Option<SourceFacts>,
    evidence: PartialAggregateInputEvidence,
) -> Result<ResidentGpuFrame> {
    let input_rows = rows.frame.num_rows() as u64;
    let stage = source.map(|source| {
        start_aggregate_chunk_stage(execution, target.node_id, source.chunk_index, source.attempt, input_rows)
    });
    let timer = Instant::now();
    let window = execution.metrics().open_budget_window();
    let state = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        boundary,
        "query_engine.bounded.aggregate.partial.budget_token",
        "failed to create partial aggregate budget token",
    )
    .and_then(|token| {
        execute_partial_aggregate_with_budget(
            execution.context(),
            Some(target.node_id),
            &target.aggregate,
            &target.input_schema,
            &target.output_schema,
            rows.frame.clone(),
            &token,
            Some(evidence),
            execution.metrics(),
        )
    })
    .and_then(|frame| {
        let bytes = observe_device_memory_bytes(&frame, execution.metrics())?;
        Ok(ResidentGpuFrame::with_device_bytes(frame, bytes))
    });
    execution.metrics().close_budget_window(target.task_id(boundary, format_args!("partition{partition}")), window);
    execution.metrics().add_chunk_operator_time(timer.elapsed());
    match state {
        Ok(state) => {
            let state_rows = state.frame.num_rows() as u64;
            execution.metrics().record_partial_aggregate(input_rows, state_rows, state.device_bytes());
            if let Some(stage) = stage {
                stage.finish(Some(state_rows), Some(state.device_bytes()));
            }
            Ok(state)
        },
        Err(error) => {
            if let Some(stage) = stage {
                stage.fail(&error);
            }
            Err(error)
        },
    }
}

fn halve_rows(
    execution: &BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    rows: ResidentGpuFrame,
) -> Result<(ResidentGpuFrame, ResidentGpuFrame)> {
    let runtime = execution.context().runtime()?;
    let frame = rows.frame.into_frame();
    let split_at = frame.num_rows() / 2;
    let slice = |start: usize, len: usize| {
        let half = frame.on(runtime.exec()).slice(start, len).map_err(|error| {
            cudf_query_error("query_engine.bounded.aggregate.halve_rows", "failed to split aggregate input rows", error)
                .with_fact("node_id", target.node_id)
                .with_fact("input_rows", frame.num_rows())
                .with_fact("split_at", split_at)
        })?;
        let half = GpuDataFrame::new(half);
        let bytes = observe_device_memory_bytes(&half, execution.metrics())?;
        Ok(ResidentGpuFrame::with_device_bytes(half, bytes))
    };
    Ok((slice(0, split_at)?, slice(split_at, frame.num_rows() - split_at)?))
}

/// Joins the slices of one input partition in one step. The slices are released when this
/// returns, before the partial aggregate allocates.
fn concatenate_slices(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    partition: usize,
    mut slices: Vec<ResidentGpuFrame>,
) -> Result<ResidentGpuFrame> {
    if slices.len() == 1 {
        return Ok(slices.remove(0));
    }
    let slices = slices.into_iter().map(|slice| slice.frame).collect::<Vec<_>>();
    run_step(execution, CONCATENATE_STAGE, |execution| {
        concatenate_rows(execution, target.node_id, "source_adjacent_aggregate_partition_concat", &slices)
    })
    .map_err(|error| error.with_fact("partition", partition))
}
