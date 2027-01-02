//! Hash-partitioned joins for inputs too large to join in one pass: `PartitionedHashEqui` and
//! `PartitionedMixedKeyedResidual`.
//!
//! Query planning selects them in `choose_join_strategy`; the engine does not re-decide. The driver
//! (`driver.rs`) hash-partitions both inputs on the join keys with cuDF's `hash_partition_by`.
//! Equal keys then meet in the same partition on both sides, and each partition pair is joined with
//! the kernel of the unpartitioned strategy, which is the one-shot hash sequence for equi joins
//! (`hash_equi.rs`) and the mixed join for residual joins (`mixed_keyed.rs`). Each pair runs inside
//! a `JoinMaterializationTxn`.
//!
//! `partitioned_join_partition_count` decides the first split from the sizing policies
//! (`BoundedPartitionTargetPolicy`, `BoundedPartitionRowPolicy`); those own the bounds. The count
//! only sets the first split. The kernels count a pair's matches before they allocate its gather
//! maps, and a pair whose maps or output would not fit is joined in ranges of its probe rows
//! (`partitioned_join_replacement_ranges`). When a pair still fails with a retryable resource
//! error, the driver retries it with a smaller probe range or with a two-way repartition of that
//! pair.
//!
//! A streamed probe holds the partitioned build side for its whole length, plus one probe piece in
//! partitioned form until its last partition is joined, plus the probe slices it defers for the
//! partitions without a kept table (`hash_tables.rs`). A resident join holds both partitioned
//! sides until the last pair is joined.

use query_planning::{
    capability::{hash_join_build_resident_bytes, keyed_hash_join_observed_build_is_large},
    error::ResourceBoundary,
};

use super::{
    BTreeMap, BoundedCompiledFilteredJoinBuildState, BoundedCompiledJoinMaterializeOutput,
    BoundedCompiledJoinProbeState, BoundedCompiledPartitionedJoinBuildState, BoundedCompiledPreparedJoinBuildState,
    BoundedExecutionAttempt, BoundedJoinLeafLocalParquetSourceStream, BoundedJoinSideFrame, BoundedPartitionRowPolicy,
    BoundedPartitionTargetPolicy, CompiledEqualityJoinPreflightIndices, CompiledMixedJoinCall, DataFrame, Exec,
    ExecutionContext, ExecutionMetrics, FilteredJoinBuildAccumulator, GpuDataFrame, Instant, JoinMaterializationTxn,
    JoinNode, JoinSide, JoinStrategy, JoinType, KeyedHashJoinStrategyOptions, MemoryControlPolicy, NodeId,
    PartitionedHashEquiJoinFrameStreamProbeState, PartitionedJoinPartitionOutput, PartitionedJoinSide, QueryError,
    QueryErrorCode, ResidentFrameStreamPayload, ResidentGpuFrame, Result, RetryFacts, StreamedPartitionedJoinSummary,
    VecDeque, bounded_invariant_violation, compiled_hash_join_probe_size, compiled_join_input_columns,
    compiled_keyed_equality_hash_join_options, concatenate_streamed_hash_join_output_copies,
    concatenate_streamed_hash_join_outputs, cudf_query_error, equal_row_ranges, gather_map_fitting_pairs,
    materialize_bounded_join_leaf_local_parquet_source_stream, narrow_join_input, observe_device_memory_bytes,
    prepare_bounded_join_side_input_from_resident_frame, probe_compiled_keyed_equality_join_indices, probe_side,
    record_streamed_partitioned_hash_join_metrics, release_bounded_join_side_frame, replacement_range_count,
    side_metric, stream_bounded_join_leaf_local_parquet_source, stream_bounded_join_leaf_local_parquet_source_serial,
    sum_bounds, validate_executable_join_subset,
};
use crate::exec::{
    bounded::compiled::ResidentFrameStreamSource,
    retry::{ResourceFailureRecovery, resource_failure_recovery},
};

mod build;
mod driver;
mod hash_equi;
mod hash_tables;
mod mixed_keyed;
mod piece_outputs;

pub(super) use build::concatenate_join_build_input_frames;
pub(in crate::exec::bounded) use build::{
    BoundedJoinBuildInputStream, BoundedJoinBuildStreamObservation, BoundedJoinBuildStreamOutcome, JoinBuildInputMode,
    PartitionedJoinBuildCommitment, consume_bounded_join_build_input_stream, partitioned_join_build_commitment,
};
use driver::{
    PARTITIONED_HASH_EQUI_STRATEGY, PARTITIONED_MIXED_KEYED_RESIDUAL_STRATEGY, PartitionedJoinDriverPlan,
    PartitionedJoinInputStats, PartitionedJoinOutputSummary, PartitionedJoinPairResult, PartitionedJoinPartitionCursor,
    PartitionedJoinProbeChunk, PartitionedJoinSides, materialize_partitioned_join_partition_with_retry,
    partition_join_sides, partitioned_join_replacement_ranges, record_partitioned_join_operator_metrics,
    record_partitioned_join_selection, record_partitioned_join_sides, run_partitioned_join_driver,
};
pub(super) use hash_equi::{
    execute_compiled_partitioned_hash_equi_join_materialize,
    execute_compiled_partitioned_hash_equi_join_materialize_preserving_stream,
    execute_compiled_partitioned_hash_equi_join_probe_from_frame_stream,
    execute_compiled_partitioned_hash_equi_join_probe_from_split_build_frame_stream,
    execute_compiled_partitioned_hash_equi_join_probe_from_stream, parallel_partitioned_lazy_drain,
    partitioned_hash_equi_join_frame_stream_probe_to_payload, partitioned_parallel_probe_supported,
    release_partitioned_hash_equi_join_frame_stream_probe_state,
};
pub(super) use hash_tables::PartitionedJoinHashTables;
use hash_tables::{
    DeferredProbeAdmission, DeferredProbeBatch, DeferredProbePartitions, DeferredProbeSlices, PairHashTable,
    RetainedPartitionHashTables,
};
pub(super) use mixed_keyed::{
    execute_compiled_partitioned_mixed_keyed_residual_join_materialize,
    execute_compiled_partitioned_mixed_keyed_residual_join_materialize_preserving_stream,
};
use piece_outputs::ProbePieceOutputs;

/// Rows `[offset, offset + len)` inside one partition, relative to the partition's first row. Retry
/// work narrows a partition to such a range.
#[derive(Clone, Copy)]
pub(super) struct PartitionedJoinRowRange {
    pub(super) offset: usize,
    pub(super) len: usize,
}

/// Accepts keyed inner, left (build side right) and full joins without a residual predicate. Any
/// other shape is an invariant violation, because planning classifies the join form first.
pub(super) fn validate_partitioned_hash_equi_join(node: &JoinNode) -> Result<()> {
    validate_executable_join_subset(node)?;
    if matches!(node.spec.join_type, JoinType::Inner | JoinType::Left | JoinType::Full)
        && !node.spec.keys.is_empty()
        && node.spec.residual_predicate.is_none()
        && (node.spec.join_type != JoinType::Left || node.spec.build_side == JoinSide::Right)
    {
        return Ok(());
    }
    Err(bounded_invariant_violation(
        "compiled partitioned hash equi join execution supports keyed inner, left, and full equi joins without residual predicates",
        "compiled_join_strategy_unsupported",
    )
    .with_fact("join_type", &node.spec.join_type)
    .with_fact("build_side", node.spec.build_side)
    .with_fact("key_count", node.spec.keys.len())
    .with_fact("residual_predicate", node.spec.residual_predicate.is_some())
    .with_fact("output_projection_len", node.spec.output_projection.len()))
}

/// Accepts keyed inner, left (build side right) and full joins with a residual predicate, and semi
/// or anti joins that build their right side and output left columns only. Any other shape is an
/// invariant violation.
pub(super) fn validate_partitioned_mixed_keyed_residual_join(node: &JoinNode) -> Result<()> {
    validate_executable_join_subset(node)?;
    if !node.spec.keys.is_empty()
        && node.spec.residual_predicate.is_some()
        && !node.spec.output_projection.is_empty()
        && matches!(
            node.spec.join_type,
            JoinType::Inner | JoinType::Left | JoinType::Full | JoinType::LeftSemi | JoinType::LeftAnti { .. }
        )
        && (node.spec.join_type != JoinType::Left || node.spec.build_side == JoinSide::Right)
        && (!matches!(node.spec.join_type, JoinType::LeftSemi | JoinType::LeftAnti { .. })
            || (node.spec.build_side == JoinSide::Right
                && node.spec.output_projection.iter().all(|column| column.side == JoinSide::Left)))
    {
        return Ok(());
    }
    Err(bounded_invariant_violation(
        "compiled partitioned mixed keyed residual join execution supports keyed residual inner/left/full and left-only semi/anti joins",
        "compiled_join_strategy_unsupported",
    )
    .with_fact("join_type", &node.spec.join_type)
    .with_fact("build_side", node.spec.build_side)
    .with_fact("key_count", node.spec.keys.len())
    .with_fact("residual_predicate", node.spec.residual_predicate.is_some())
    .with_fact("output_projection_len", node.spec.output_projection.len()))
}

/// Partition count for a join of two inputs of the given resident sizes. A hash join's build side
/// counts its hash table (`hash_join_build_bytes`).
///
/// The count rises with the larger input's size relative to the partitioned-join byte target and is
/// clamped to the range 2 to 1024. The upper bound is also the ceiling for retry repartitioning in
/// `driver.rs`.
pub(super) fn partitioned_join_partition_count(context: &ExecutionContext, left_bytes: u64, right_bytes: u64) -> usize {
    let MemoryControlPolicy { device_budget_bytes, .. } = context.memory_control_policy();
    let target_partition_bytes = partitioned_join_target_partition_bytes(device_budget_bytes);
    let basis = left_bytes.max(right_bytes).max(1);
    let partitions = basis.saturating_add(target_partition_bytes.saturating_sub(1)) / target_partition_bytes.max(1);
    partitions.clamp(2, 1024) as usize
}

/// Bytes a hash join keeps resident for a build side of `rows` rows and `bytes` device bytes: the
/// input and its hash table, by the definition build-side selection uses
/// (`hash_join_build_resident_bytes`). A build partition holds its share of both, so the partition
/// count is sized on the sum. Saturates on overflow.
pub(super) fn hash_join_build_bytes(rows: u64, bytes: u64) -> u64 {
    hash_join_build_resident_bytes(rows, bytes).unwrap_or(u64::MAX)
}

/// Partition count for a hash join whose probe side arrives in pieces.
///
/// Each piece is joined on its own against the partitioned build side, so the probe's total size
/// bounds no single join and does not enter the count. The build side counts its hash table.
/// `largest_probe_piece_bytes` is the largest piece the probe input announces. `None` means no
/// piece size is known, as when a build commits to partitions before its probe starts, and leaves
/// the build size to decide. The result is at least the minimum the row policy sets for hash frame
/// streams.
pub(super) fn streamed_probe_join_partition_count(
    context: &ExecutionContext,
    build_rows: u64,
    build_bytes: u64,
    largest_probe_piece_bytes: Option<u64>,
) -> usize {
    partitioned_join_partition_count(
        context,
        hash_join_build_bytes(build_rows, build_bytes),
        largest_probe_piece_bytes.unwrap_or(0),
    )
    .max(BoundedPartitionRowPolicy::default().hash_frame_stream_min_partitions())
}

/// Partition count for a mixed residual join: the larger of the byte-based count and the row-based
/// count that `BoundedPartitionRowPolicy` derives from the larger input's rows and the device
/// budget.
fn partitioned_mixed_join_partition_count(
    context: &ExecutionContext,
    left_rows: u64,
    left_bytes: u64,
    right_rows: u64,
    right_bytes: u64,
) -> usize {
    let byte_partitions = partitioned_join_partition_count(context, left_bytes, right_bytes);
    let target_rows = partitioned_mixed_join_target_rows(context);
    BoundedPartitionRowPolicy::default().mixed_join_partition_count(byte_partitions, target_rows, left_rows, right_rows)
}

fn partitioned_mixed_join_target_rows(context: &ExecutionContext) -> u64 {
    BoundedPartitionRowPolicy::default().mixed_join_target_rows(context.memory_control_policy())
}

pub(super) fn partitioned_join_target_bytes_for_context(context: &ExecutionContext) -> u64 {
    let MemoryControlPolicy { device_budget_bytes, .. } = context.memory_control_policy();
    partitioned_join_target_partition_bytes(device_budget_bytes)
}

/// Per-partition byte target from the internal partition policy, scaled by the device budget.
pub(super) fn partitioned_join_target_partition_bytes(device_budget_bytes: u64) -> u64 {
    BoundedPartitionTargetPolicy::default().partitioned_join_target_bytes(device_budget_bytes)
}

/// Label for the `reusable_rejected_reason` strategy fact, recomputed from the sizes seen at
/// execution with the planner's large-build and large-probe thresholds. The fallback label
/// `partitioned_strategy_selected` covers a choice the thresholds do not explain.
pub(super) fn partitioned_join_reusable_rejected_reason(
    build_rows: u64,
    build_bytes: u64,
    probe_bytes: u64,
    options: KeyedHashJoinStrategyOptions,
) -> &'static str {
    if keyed_hash_join_observed_build_is_large(build_rows, build_bytes, &options) {
        "build_side_too_large"
    } else if probe_bytes >= options.large_keyed_hash_probe_bytes_threshold()
        && build_rows > options.small_reusable_hash_build_row_threshold()
        && build_bytes > options.small_reusable_hash_build_bytes_threshold()
    {
        "probe_side_too_large"
    } else {
        "partitioned_strategy_selected"
    }
}

/// Seed of the row hash for the first split of a join's inputs. Every split of the build side and
/// of a probe piece uses it, so equal keys meet in the same partition.
pub(super) const JOIN_PARTITION_HASH_SEED: u32 = DataFrame::DEFAULT_HASH_PARTITION_SEED;

/// Hash-partitions one resident side on `keys` into one contiguous frame plus partition offsets.
///
/// `seed` seeds the row hash. Both sides of one split take the same seed, and the two-way split
/// of a retry takes another one than the split that made its input (`driver.rs`).
///
/// Consumes `input`. The input frame and the partitioned copy are both live during the call and the
/// input drops when it returns. A resource failure carries the side and the `join_hash_partition`
/// boundary (see `with_partition_side`).
pub(super) fn hash_partition_join_side(
    execution: &mut BoundedExecutionAttempt<'_>,
    side: JoinSide,
    input: BoundedJoinSideFrame,
    keys: &[String],
    partition_count: usize,
    seed: u32,
    overrides: Exec<'_>,
) -> Result<PartitionedJoinSide> {
    execution.check_cancellation("query_engine.bounded.join.hash_partition")?;
    let BoundedJoinSideFrame { frame, .. } = input;
    let partitioned = match frame
        .on(overrides)
        .hash_partition_by_seeded(keys.iter().map(String::as_str), partition_count, seed)
        .map_err(|error| {
            with_partition_side(
                cudf_query_error(
                    "query_engine.bounded.join.hash_partition",
                    "failed to hash-partition compiled bounded join input",
                    error,
                ),
                side,
                "join_hash_partition",
            )
            .with_fact("key_count", keys.len())
            .with_fact("partition_count", partition_count)
        }) {
        Ok(partitioned) => partitioned,
        Err(error) => {
            return Err(error);
        },
    };
    let (partitioned, offsets) = partitioned.into_parts();
    let partitioned_frame = GpuDataFrame::new(partitioned.clone());
    let partitioned_bytes = match observe_device_memory_bytes(&partitioned_frame, execution.metrics()) {
        Ok(bytes) => bytes,
        Err(error) => {
            return Err(error);
        },
    };
    Ok(PartitionedJoinSide::Contiguous { frame: partitioned, device_bytes: partitioned_bytes, offsets })
}

/// Records which join input's working set failed. A resource failure carries
/// it as its typed boundary, which the repartition decision reads.
pub(super) fn with_partition_side(error: QueryError, side: JoinSide, memory_boundary: &'static str) -> QueryError {
    if resource_failure_recovery(&error) == ResourceFailureRecovery::NotResource {
        return error.with_fact("side", side);
    }
    error.with_resource_boundary(ResourceBoundary {
        memory_boundary,
        stage: "partitioned_join",
        node_id: None,
        side: Some(side),
        resume: None,
    })
}

/// Copies each partition of a `Contiguous` side into its own frame and returns the `Split` form; a
/// `Split` side is returned as it is.
///
/// A whole-partition slice of a split side shares the stored partition's columns, so a probe piece
/// no longer copies each build partition, and a hash table kept over a partition refers to the
/// frame the gather reads. The contiguous frame and the copies are both resident until the last
/// partition is copied, the same two copies that partitioning the side held.
pub(super) fn split_partitioned_join_side(
    execution: &mut BoundedExecutionAttempt<'_>,
    side: JoinSide,
    partitioned: PartitionedJoinSide,
) -> Result<PartitionedJoinSide> {
    let PartitionedJoinSide::Contiguous { frame, offsets, .. } = &partitioned else {
        return Ok(partitioned);
    };
    let partition_count = offsets.len().saturating_sub(1);
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let mut partitions = Vec::with_capacity(partition_count);
    let mut device_bytes = 0u64;
    for partition in 0..partition_count {
        execution.check_cancellation("query_engine.bounded.join.hash_partition_split")?;
        let start = offsets[partition];
        let len = offsets[partition + 1].saturating_sub(start);
        let partition_frame = frame.on(overrides).slice(start, len).map_err(|error| {
            with_partition_side(
                cudf_query_error(
                    "query_engine.bounded.join.hash_partition_split",
                    "failed to copy a hash partition of a compiled bounded join input into its own frame",
                    error,
                ),
                side,
                "join_partition_split",
            )
            .with_fact("partition", partition)
            .with_fact("partition_rows", len)
        })?;
        device_bytes = device_bytes.saturating_add(observe_device_memory_bytes(
            &GpuDataFrame::new(partition_frame.clone()),
            execution.metrics(),
        )?);
        partitions.push(partition_frame);
    }
    release_partitioned_join_side(partitioned);
    Ok(PartitionedJoinSide::Split { partitions, device_bytes })
}

/// A side of `partition_count` partitions whose rows all belong to `partition`, such as a batch of
/// deferred probe slices of that partition. Its one partition is read without a copy.
pub(super) fn single_partition_join_side(
    input: BoundedJoinSideFrame,
    partition: usize,
    partition_count: usize,
) -> PartitionedJoinSide {
    let BoundedJoinSideFrame { frame, bytes, .. } = input;
    let rows = frame.num_rows();
    let offsets = (0..=partition_count).map(|offset| if offset <= partition { 0 } else { rows }).collect();
    PartitionedJoinSide::Contiguous { frame, device_bytes: bytes, offsets }
}

pub(super) fn release_partitioned_join_side(side: PartitionedJoinSide) {
    // Release all partitions before the caller starts another allocation on the query domain.
    drop(side);
}

/// Returns a row range of one partition as an owned side frame.
///
/// A range that covers a whole stored frame shares its columns: a split partition read in full, or
/// the one partition of a side built by `single_partition_join_side`. Every other range is sliced
/// into a copy. A range outside the partition is an invariant violation
/// (`partition_retry_range_invalid`). The stored partitions are only borrowed; releasing the
/// returned frame leaves them intact for a retry.
pub(super) fn slice_partition_join_side_range(
    execution: &mut BoundedExecutionAttempt<'_>,
    side: JoinSide,
    input: &PartitionedJoinSide,
    partition: usize,
    range: PartitionedJoinRowRange,
) -> Result<BoundedJoinSideFrame> {
    let (partition_frame, partition_start, partition_len) = partition_bounds(input, partition)?;
    if range.offset > partition_len || range.len > partition_len.saturating_sub(range.offset) {
        return Err(bounded_invariant_violation(
            "partitioned join retry range exceeds partition bounds",
            "partition_retry_range_invalid",
        )
        .with_fact("partition", partition)
        .with_fact("partition_rows", partition_len)
        .with_fact("range_offset", range.offset)
        .with_fact("range_rows", range.len));
    }
    if partition_start == 0 && range.offset == 0 && range.len == partition_frame.num_rows() {
        // The stored frame already is the whole join input for this partition;
        // sharing its columns avoids one partition-sized copy per probe chunk.
        let frame = partition_frame.clone();
        let bytes = observe_device_memory_bytes(&GpuDataFrame::new(frame.clone()), execution.metrics())?;
        return Ok(BoundedJoinSideFrame { frame, rows: partition_len as u64, bytes });
    }
    let start = partition_start.saturating_add(range.offset);
    let len = range.len;
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let frame = partition_frame.on(overrides).slice(start, len).map_err(|error| {
        with_partition_side(
            cudf_query_error(
                "query_engine.bounded.join.hash_partition_slice",
                "failed to slice compiled bounded hash-partitioned join input",
                error,
            ),
            side,
            "join_partition_slice",
        )
        .with_fact("partition", partition)
        .with_fact("partition_rows", len)
    })?;
    let gpu = GpuDataFrame::new(frame.clone());
    let bytes = observe_device_memory_bytes(&gpu, execution.metrics())?;
    Ok(BoundedJoinSideFrame { frame, rows: len as u64, bytes })
}

/// The full row range of one partition.
pub(super) fn partition_row_range(input: &PartitionedJoinSide, partition: usize) -> Result<PartitionedJoinRowRange> {
    let (_, _, len) = partition_bounds(input, partition)?;
    Ok(PartitionedJoinRowRange { offset: 0, len })
}

fn partition_bounds(input: &PartitionedJoinSide, partition: usize) -> Result<(&DataFrame, usize, usize)> {
    match input {
        PartitionedJoinSide::Contiguous { frame, offsets, .. } => {
            let start = *offsets.get(partition).ok_or_else(|| {
                bounded_invariant_violation(
                    "partitioned join side is missing a partition start offset",
                    "partition_offset_missing",
                )
            })?;
            let end = *offsets.get(partition + 1).ok_or_else(|| {
                bounded_invariant_violation(
                    "partitioned join side is missing a partition end offset",
                    "partition_offset_missing",
                )
            })?;
            Ok((frame, start, end.saturating_sub(start)))
        },
        PartitionedJoinSide::Split { partitions, .. } => {
            let frame = partitions.get(partition).ok_or_else(|| {
                bounded_invariant_violation(
                    "partitioned join side is missing a partition frame",
                    "partition_offset_missing",
                )
            })?;
            Ok((frame, 0, frame.num_rows()))
        },
    }
}

/// Whether probe chunks can be joined independently and their outputs concatenated: inner joins,
/// and left joins whose probe side is preserved.
pub(super) fn partitioned_streaming_probe_supported(node: &JoinNode) -> bool {
    super::stateless_streaming_probe_supported(node)
}

pub(super) fn join_keys_for_side(node: &JoinNode, side: JoinSide) -> Vec<String> {
    node.spec
        .keys
        .iter()
        .map(|key| match side {
            JoinSide::Left => key.left.name().to_string(),
            JoinSide::Right => key.right.name().to_string(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use query_runtime::runtime::StandaloneConfig;

    use super::*;

    /// A build side whose hash table is as large as its rows needs twice the partitions its rows
    /// alone would, and the probe adds partitions only through a piece larger than the build.
    #[test]
    fn a_streamed_probe_join_is_partitioned_by_its_build_side_and_hash_table() {
        let context = ExecutionContext::standalone(StandaloneConfig::default()).expect("standalone execution context");
        let target = partitioned_join_target_bytes_for_context(&context);
        let build_bytes = 4 * target;
        let table_bytes_per_row = hash_join_build_bytes(1, 0);
        let build_rows = build_bytes / table_bytes_per_row;

        assert_eq!(streamed_probe_join_partition_count(&context, build_rows, build_bytes, None), 8);
        assert_eq!(streamed_probe_join_partition_count(&context, build_rows, build_bytes, Some(target)), 8);
        assert_eq!(streamed_probe_join_partition_count(&context, build_rows, build_bytes, Some(12 * target)), 12);
    }
}
