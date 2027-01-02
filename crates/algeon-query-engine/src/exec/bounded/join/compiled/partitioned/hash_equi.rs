//! Hash-partitioned equi join (`PartitionedHashEqui`): keyed inner, left (build side right) and
//! full joins without a residual predicate whose build or probe side is too large for one pass.
//!
//! Three entry points cover the input shapes.
//!
//! - Two resident frames from a `Prepared` state (`..._materialize`): both sides are
//!   hash-partitioned and `run_partitioned_join_driver` joins the partition pairs. This path also
//!   serves full joins and left joins that build the left side, which cannot stream.
//! - A deferred Parquet leaf probe (`..._probe_from_stream`): the resident build frame is
//!   partitioned once, then each leaf chunk is partitioned to match and joined, and the outputs
//!   are collected into a `PartitionedStreamed` state.
//! - A frame-stream probe, or a build side that was partitioned while it streamed in
//!   (`..._probe_from_frame_stream`, `..._probe_from_split_build_frame_stream`): a lazy
//!   `PartitionedLazyStream` state. A pull joins partitions of one probe piece until their outputs
//!   reach an output target (`PartitionedHashEquiJoinProbeStreamSource`). Several eager chunks can
//!   instead be probed in parallel lanes against one shared build
//!   (`parallel_partitioned_lazy_drain`).
//!
//! Only inner joins and left joins that preserve the probe side stream, because their output for
//! one probe chunk does not depend on the other chunks (`partitioned_streaming_probe_supported`).
//!
//! Every partition pair runs the one-shot sequence of `one_shot.rs`: hash table over the build
//! partition, probe-size call, probe with that size, gather. A pair whose gather maps or output
//! would not fit stops after the probe-size call and is joined in ranges of its probe rows, against
//! the same table when the retained share takes it (`PairHashTable`). A resident join probes each
//! partition once, so its table is built for the pair and dropped before the gather. A streamed
//! probe keeps the table of each build partition from the first probe piece on and joins every
//! later piece against it (`hash_tables.rs`). A partition whose table is not kept defers its probe
//! rows and builds a table for each batch of them (`DeferredBatchCursor`); a probe of one piece
//! joins it with a table built for the pair. A retry below a whole build partition builds its own
//! table for each child.
//!
//! The partition count follows `partitioned_join_partition_count` for two resident sides and
//! `streamed_probe_join_partition_count` for a streamed probe (see `partitioned/mod.rs`). A
//! streamed probe counts its largest piece, never its total.
//!
//! A streamed probe holds its build side as one frame per partition, with the kept tables and the
//! deferred probe slices, until the probe finishes, and the current probe piece in partitioned form
//! until its last partition is joined or deferred. A probe from a deferred leaf concatenates the
//! partition outputs of one piece, together with the deferred batches it caused to be joined, into
//! one frame. The lazy source yields a larger output in several frames, each joined when it is pulled,
//! and holds at most an output target and one leaf.

use std::{sync::Arc, vec};

use cudf::ReadPublicationBuilder;
use query_runtime::runtime::{HoldCharge, resident::GpuHashJoinBuildHandle};

use super::{
    BTreeMap, BoundedCompiledJoinMaterializeOutput, BoundedCompiledJoinProbeState,
    BoundedCompiledPartitionedJoinBuildState, BoundedCompiledPreparedJoinBuildState, BoundedExecutionAttempt,
    BoundedJoinLeafLocalParquetSourceStream, BoundedJoinSideFrame, BoundedPartitionTargetPolicy,
    CompiledEqualityJoinPreflightIndices, DeferredProbeAdmission, DeferredProbeBatch, DeferredProbePartitions,
    DeferredProbeSlices, GpuDataFrame, Instant, JOIN_PARTITION_HASH_SEED, JoinMaterializationTxn, JoinNode, JoinSide,
    JoinStrategy, KeyedHashJoinStrategyOptions, NodeId, PARTITIONED_HASH_EQUI_STRATEGY, PairHashTable,
    PartitionedHashEquiJoinFrameStreamProbeState, PartitionedJoinDriverPlan, PartitionedJoinHashTables,
    PartitionedJoinPairResult, PartitionedJoinPartitionCursor, PartitionedJoinPartitionOutput,
    PartitionedJoinProbeChunk, PartitionedJoinSide, ProbePieceOutputs, ResidentFrameStreamPayload,
    ResidentFrameStreamSource, ResidentGpuFrame, Result, RetainedPartitionHashTables, StreamedPartitionedJoinSummary,
    VecDeque, bounded_invariant_violation, compiled_hash_join_probe_size, compiled_join_input_columns,
    compiled_keyed_equality_hash_join_options, concatenate_streamed_hash_join_outputs, cudf_query_error,
    hash_join_build_bytes, hash_partition_join_side, join_keys_for_side, observe_device_memory_bytes,
    partition_row_range, partitioned_join_partition_count, partitioned_join_replacement_ranges,
    partitioned_join_target_bytes_for_context, partitioned_streaming_probe_supported,
    prepare_bounded_join_side_input_from_resident_frame, probe_compiled_keyed_equality_join_indices, probe_side,
    record_partitioned_join_operator_metrics, record_streamed_partitioned_hash_join_metrics,
    release_partitioned_join_side, run_partitioned_join_driver, single_partition_join_side,
    slice_partition_join_side_range, split_partitioned_join_side, stream_bounded_join_leaf_local_parquet_source_serial,
    streamed_probe_join_partition_count, validate_partitioned_hash_equi_join, with_partition_side,
};
use crate::exec::bounded::{
    compiled::lanes::{AggregateLaneDispatch, LaneHandoff, LaneOutput, SharedReadWork, SharedReads},
    join::hash::{RootHashJoinOutputBound, build_bounded_hash_join},
};

/// Joins two resident sides partition by partition and concatenates the partition outputs into one
/// frame.
pub(in crate::exec::bounded::join::compiled) fn execute_compiled_partitioned_hash_equi_join_materialize(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    left: BoundedJoinSideFrame,
    right: BoundedJoinSideFrame,
    strategy_options: KeyedHashJoinStrategyOptions,
) -> Result<ResidentGpuFrame> {
    match execute_compiled_partitioned_hash_equi_join_materialize_output(
        execution,
        node_id,
        node,
        left,
        right,
        strategy_options,
        false,
    )? {
        BoundedCompiledJoinMaterializeOutput::Frame(frame) => Ok(*frame),
        BoundedCompiledJoinMaterializeOutput::Stream(_) | BoundedCompiledJoinMaterializeOutput::LazyStream(_) => {
            unreachable!("non-preserving partitioned join returns frame")
        },
    }
}

/// Runs the same join but returns the partition outputs as separate frames
/// (`BoundedCompiledJoinMaterializeOutput::Stream`) so the consumer sees partition-sized frames.
/// The outputs are computed eagerly; only the final concatenation is skipped.
pub(in crate::exec::bounded::join::compiled) fn execute_compiled_partitioned_hash_equi_join_materialize_preserving_stream(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    left: BoundedJoinSideFrame,
    right: BoundedJoinSideFrame,
    strategy_options: KeyedHashJoinStrategyOptions,
) -> Result<BoundedCompiledJoinMaterializeOutput> {
    execute_compiled_partitioned_hash_equi_join_materialize_output(
        execution,
        node_id,
        node,
        left,
        right,
        strategy_options,
        true,
    )
}

/// Partitions both sides, joins every pair through the driver, and reports the join metrics.
///
/// The partition count comes from the build side's bytes with its hash table and the probe side's
/// bytes. The driver consumes both frames and
/// releases the partitioned sides on success and on error. Each partition is probed once, so no
/// table is kept. Metrics are recorded after concatenation; the reported output bytes then
/// reflect the concatenated frame when `preserve_stream` is false.
fn execute_compiled_partitioned_hash_equi_join_materialize_output(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    left: BoundedJoinSideFrame,
    right: BoundedJoinSideFrame,
    strategy_options: KeyedHashJoinStrategyOptions,
    preserve_stream: bool,
) -> Result<BoundedCompiledJoinMaterializeOutput> {
    validate_partitioned_hash_equi_join(node)?;
    let (build, probe) = match node.spec.build_side {
        JoinSide::Left => (&left, &right),
        JoinSide::Right => (&right, &left),
    };
    let partition_count = partitioned_join_partition_count(
        execution.context(),
        hash_join_build_bytes(build.rows, build.bytes),
        probe.bytes,
    );
    let plan = PartitionedJoinDriverPlan {
        node_id,
        node,
        strategy: PARTITIONED_HASH_EQUI_STRATEGY,
        strategy_options,
        partition_count,
        partition_target_bytes: partitioned_join_target_bytes_for_context(execution.context()),
    };
    let mut hash_table_builds = 0;
    let mut pair_table = PairHashTable::default();
    let result = run_partitioned_join_driver(
        execution,
        plan,
        left,
        right,
        |execution, node_id, node, left, right, whole_build_partition| {
            materialize_partitioned_hash_equi_join_partition(
                execution,
                node_id,
                node,
                left,
                right,
                whole_build_partition,
                None,
                &mut pair_table,
                &mut hash_table_builds,
            )
        },
    );
    // The last pair's table goes before the outputs are concatenated.
    drop(pair_table);
    let mut result = result?;
    result.summary.hash_table_build_count = hash_table_builds;
    let mut stream_outputs = Some(result.outputs);
    let output = if preserve_stream {
        None
    } else {
        let outputs = stream_outputs.take().expect("partitioned join outputs should be available");
        let output = concatenate_streamed_hash_join_outputs(execution, node_id, outputs)?;
        result.summary.observe_concatenated_output(&output);
        Some(output)
    };
    record_partitioned_join_operator_metrics(plan, result.original, &result.summary, execution.metrics());
    if let Some(output) = output {
        Ok(BoundedCompiledJoinMaterializeOutput::Frame(Box::new(output)))
    } else {
        Ok(BoundedCompiledJoinMaterializeOutput::Stream(
            stream_outputs.expect("partitioned stream outputs should be available"),
        ))
    }
}

/// Joins one partition pair with the one-shot sequence and returns its output with sizing facts.
///
/// `left` and `right` are the driver's slices of the stored partitions. A split partition read in
/// full shares its columns with the stored partition and any other slice is a copy. The transaction
/// therefore releases only this call's references, and the stored partitions stay intact for a
/// retry after a retryable resource error. Every failure path rolls the transaction back before the
/// error returns. `output_reservation_bytes` is an upper bound recorded for observation; nothing is
/// reserved.
///
/// The pair's matches are counted before any gather map is allocated. When its maps or its output
/// would not fit, nothing is joined and the result is the number of probe row ranges that replace
/// the pair (`partitioned_join_replacement_ranges`).
///
/// `whole_build_partition` names the build partition when the build slice is all of it, and
/// `kept_table` is the table kept over that partition. Without one, the table `pair_table` holds
/// for the partition is used. Otherwise a table is built over the build slice, counted in
/// `hash_table_builds` and the query's hash-join build count, and dropped before the gather;
/// `pair_table` may hold it instead when ranges replace the pair.
#[expect(
    clippy::too_many_arguments,
    reason = "bounded execution passes operator-occurrence inputs explicitly beside the attempt state"
)]
fn materialize_partitioned_hash_equi_join_partition(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    left: BoundedJoinSideFrame,
    right: BoundedJoinSideFrame,
    whole_build_partition: Option<usize>,
    kept_table: Option<&GpuHashJoinBuildHandle>,
    pair_table: &mut PairHashTable,
    hash_table_builds: &mut u64,
) -> Result<PartitionedJoinPairResult> {
    let timer = Instant::now();
    let table = kept_table.cloned().or_else(|| pair_table.for_pair(whole_build_partition));
    let mut txn = JoinMaterializationTxn::with_sides(left, right);
    let (left, right) = txn.sides();
    let probed = probe_partition_pair(
        execution,
        node_id,
        node,
        left,
        right,
        whole_build_partition,
        table,
        pair_table,
        hash_table_builds,
    );
    let (preflight_indices, output_reservation_bytes) = match probed {
        Ok(ProbedPartitionPair::Indices { indices, output_reservation_bytes }) => (indices, output_reservation_bytes),
        Ok(ProbedPartitionPair::Ranges(count)) => {
            txn.rollback();
            execution.metrics().add_operator_time(timer.elapsed());
            return Ok(PartitionedJoinPairResult::Ranges(count));
        },
        Err(error) => {
            txn.rollback();
            return Err(error);
        },
    };
    let CompiledEqualityJoinPreflightIndices { indices, index_bytes, output_rows } = preflight_indices;
    txn.set_indices(indices);
    let (left, right) = txn.sides();
    let exec_runtime = execution.context().runtime()?;
    let output = match txn.indices().materialize_output(
        &left.frame,
        &right.frame,
        exec_runtime.exec(),
        &node.spec.output_projection,
        node.spec.join_type.clone(),
        node.spec.datafusion_order_preserved_side,
    ) {
        Ok(output) => output,
        Err(error) => {
            txn.rollback();
            return Err(error);
        },
    };
    execution.metrics().add_operator_time(timer.elapsed());
    let output_bytes = match observe_device_memory_bytes(&GpuDataFrame::new(output.clone()), execution.metrics()) {
        Ok(bytes) => bytes,
        Err(error) => {
            txn.rollback();
            return Err(error);
        },
    };
    Ok(PartitionedJoinPairResult::Output(Box::new(PartitionedJoinPartitionOutput {
        frame: txn.commit_frame(GpuDataFrame::new(output), output_bytes),
        index_bytes,
        mixed_size_data_bytes: 0,
        output_reservation_bytes,
        output_bytes,
        output_rows,
    })))
}

/// What probing a partition pair gave: its gather maps with the bound of its output bytes, or the
/// number of probe row ranges that replace it.
enum ProbedPartitionPair {
    Indices { indices: CompiledEqualityJoinPreflightIndices, output_reservation_bytes: Option<u64> },
    Ranges(usize),
}

/// Counts the matches of one partition pair and allocates its gather maps when the pair fits.
/// `table` is a table over the build slice, or `None` to build one here. A table built here drops
/// on return unless `pair_table` holds it for the ranges that replace the pair.
#[expect(
    clippy::too_many_arguments,
    reason = "bounded execution passes operator-occurrence inputs explicitly beside the attempt state"
)]
fn probe_partition_pair(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    left: &BoundedJoinSideFrame,
    right: &BoundedJoinSideFrame,
    whole_build_partition: Option<usize>,
    table: Option<GpuHashJoinBuildHandle>,
    pair_table: &mut PairHashTable,
    hash_table_builds: &mut u64,
) -> Result<ProbedPartitionPair> {
    let build_side = node.spec.build_side;
    let (build, probe) = match build_side {
        JoinSide::Left => (left, right),
        JoinSide::Right => (right, left),
    };
    let probe_keys = join_keys_for_side(node, probe_side(build_side));
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let (hash_join, built_here) = match table {
        Some(table) => (table, false),
        None => {
            let (table, _) = build_bounded_hash_join(
                execution,
                node,
                &build.frame,
                &join_keys_for_side(node, build_side),
                compiled_keyed_equality_hash_join_options(node),
                build_side,
                overrides,
                false,
            )?;
            *hash_table_builds += 1;
            execution.metrics().record_hash_join_build();
            (table, true)
        },
    };
    let pairs = compiled_hash_join_probe_size(node, hash_join.hash_join(), &probe.frame, &probe_keys, overrides)?;
    let output_bound = RootHashJoinOutputBound::new(execution, node_id, node, &left.frame, &right.frame)?;
    let probe_rows = probe.frame.num_rows();
    if let Some(count) = partitioned_join_replacement_ranges(execution, node, &output_bound, probe_rows, pairs)? {
        if built_here && let Some(partition) = whole_build_partition {
            pair_table.hold(execution, node, partition, &build.frame, hash_join)?;
        }
        return Ok(ProbedPartitionPair::Ranges(count));
    }
    let output_reservation_bytes = output_bound.bytes(pairs as u64)?;
    let indices = probe_compiled_keyed_equality_join_indices(
        node,
        hash_join.hash_join(),
        build_side,
        &probe.frame,
        &probe_keys,
        pairs,
        overrides,
    )?;
    Ok(ProbedPartitionPair::Indices { indices, output_reservation_bytes })
}

/// One joined leaf of a partition pair.
struct JoinedPartitionLeaf {
    output: PartitionedJoinPartitionOutput,
    /// Whether the pair is joined in probe row ranges because it did not fit one call.
    of_ranges: bool,
}

/// The join of one build partition with one probe side, one leaf per call, and the table held for
/// it. The caller passes the same sides to every call.
struct PartitionPairCursor {
    leaves: PartitionedJoinPartitionCursor,
    table: PairHashTable,
}

impl PartitionPairCursor {
    fn new(
        plan: PartitionedJoinDriverPlan<'_>,
        build_partitioned: &PartitionedJoinSide,
        probe_partitioned: &PartitionedJoinSide,
        partition: usize,
    ) -> Result<Self> {
        let (left, right) = join_sides(plan.node, build_partitioned, probe_partitioned);
        let leaves = PartitionedJoinPartitionCursor::new(plan, left, right, partition)?;
        Ok(Self { leaves, table: PairHashTable::default() })
    }

    /// Joins the next leaf, against `kept_table` where the leaf has the whole build partition.
    fn next(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        plan: PartitionedJoinDriverPlan<'_>,
        build_partitioned: &PartitionedJoinSide,
        probe_partitioned: &PartitionedJoinSide,
        kept_table: Option<&GpuHashJoinBuildHandle>,
        hash_table_builds: &mut u64,
    ) -> Option<Result<JoinedPartitionLeaf>> {
        let (left, right) = join_sides(plan.node, build_partitioned, probe_partitioned);
        let Self { leaves, table } = self;
        let output = leaves.next(
            execution,
            plan,
            left,
            right,
            &mut |execution: &mut BoundedExecutionAttempt<'_>,
                  node_id: NodeId,
                  node: &JoinNode,
                  left: BoundedJoinSideFrame,
                  right: BoundedJoinSideFrame,
                  whole_build_partition: Option<usize>| {
                materialize_partitioned_hash_equi_join_partition(
                    execution,
                    node_id,
                    node,
                    left,
                    right,
                    whole_build_partition,
                    whole_build_partition.and(kept_table),
                    table,
                    hash_table_builds,
                )
            },
        )?;
        Some(output.map(|output| JoinedPartitionLeaf { output, of_ranges: leaves.joins_ranges() }))
    }
}

/// The plan's left and right partitioned sides, from the build and the probe side.
fn join_sides<'a>(
    node: &JoinNode,
    build_partitioned: &'a PartitionedJoinSide,
    probe_partitioned: &'a PartitionedJoinSide,
) -> (&'a PartitionedJoinSide, &'a PartitionedJoinSide) {
    match node.spec.build_side {
        JoinSide::Left => (build_partitioned, probe_partitioned),
        JoinSide::Right => (probe_partitioned, build_partitioned),
    }
}

/// The join of one hash-partitioned probe piece against the build partitions, one leaf per call, in
/// partition order.
///
/// Each partition with a kept table, and every partition when rows are not deferred, runs under the
/// driver's retry. A partition without a kept table otherwise has its rows copied out into the
/// arriving slices, which the caller takes with `into_arriving` once the piece is joined. The
/// caller passes the same sides to every call.
struct ProbePieceCursor {
    tables: RetainedPartitionHashTables,
    next_partition: usize,
    /// The partition being joined.
    pair: Option<(usize, PartitionPairCursor)>,
    arriving: Option<DeferredProbeSlices>,
}

impl ProbePieceCursor {
    fn new(partition_count: usize, tables: RetainedPartitionHashTables, defers_rows: bool) -> Self {
        let arriving = defers_rows.then(|| DeferredProbeSlices::new(partition_count));
        Self { tables, next_partition: 0, pair: None, arriving }
    }

    /// Joins the next leaf. `None` once every partition is joined or deferred. Table builds are
    /// added to `hash_table_builds` whatever the outcome.
    fn next(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        plan: PartitionedJoinDriverPlan<'_>,
        build_partitioned: &PartitionedJoinSide,
        probe_partitioned: &PartitionedJoinSide,
        hash_table_builds: &mut u64,
    ) -> Option<Result<JoinedPartitionLeaf>> {
        loop {
            if let Some((partition, pair)) = &mut self.pair {
                let kept_table = self.tables.table(*partition);
                let leaf =
                    pair.next(execution, plan, build_partitioned, probe_partitioned, kept_table, hash_table_builds);
                if leaf.is_some() {
                    return leaf;
                }
                self.pair = None;
            }
            if self.next_partition == plan.partition_count {
                return None;
            }
            let partition = self.next_partition;
            self.next_partition += 1;
            if let Some(arriving) = &mut self.arriving
                && self.tables.table(partition).is_none()
            {
                match copy_probe_partition(execution, plan, probe_partitioned, partition) {
                    Ok(slice) => arriving.push(partition, slice),
                    Err(error) => return Some(Err(error)),
                }
                continue;
            }
            match PartitionPairCursor::new(plan, build_partitioned, probe_partitioned, partition) {
                Ok(pair) => self.pair = Some((partition, pair)),
                Err(error) => return Some(Err(error)),
            }
        }
    }

    fn into_arriving(self) -> Option<DeferredProbeSlices> {
        self.arriving
    }
}

/// Copies one partition's rows out of a probe piece, so that the piece can be released.
fn copy_probe_partition(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    probe_partitioned: &PartitionedJoinSide,
    partition: usize,
) -> Result<BoundedJoinSideFrame> {
    let range = partition_row_range(probe_partitioned, partition)?;
    execution.check_cancellation("query_engine.bounded.join.deferred_probe_slice")?;
    slice_partition_join_side_range(
        execution,
        probe_side(plan.node.spec.build_side),
        probe_partitioned,
        partition,
        range,
    )
}

/// The join of deferred batches, one leaf per call, in the order of the batches.
///
/// Each batch is concatenated into one probe frame, unless it has one slice, when its turn comes.
/// The slices and the concatenation are both resident until the concatenation returns, and the
/// probe frame until the batch is joined.
struct DeferredBatchCursor {
    batches: vec::IntoIter<DeferredProbeBatch>,
    /// The batch being joined, as a probe side of its one partition.
    current: Option<(PartitionedJoinSide, PartitionPairCursor)>,
    /// The charge of a set that ended with these batches, returned once they are joined. `None`
    /// for batches a live set gave out, whose admission settles the charge.
    _charge: Option<HoldCharge>,
}

impl DeferredBatchCursor {
    fn new(batches: Vec<DeferredProbeBatch>, charge: Option<HoldCharge>) -> Self {
        Self { batches: batches.into_iter(), current: None, _charge: charge }
    }

    /// Joins the next leaf. `None` once every batch is joined.
    fn next(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        plan: PartitionedJoinDriverPlan<'_>,
        build_partitioned: &PartitionedJoinSide,
        hash_table_builds: &mut u64,
    ) -> Option<Result<JoinedPartitionLeaf>> {
        loop {
            if let Some((probe_partitioned, pair)) = &mut self.current {
                let leaf = pair.next(execution, plan, build_partitioned, probe_partitioned, None, hash_table_builds);
                if leaf.is_some() {
                    return leaf;
                }
                self.current = None;
            }
            let DeferredProbeBatch { partition, slices } = self.batches.next()?;
            let started = concatenate_deferred_probe_slices(execution, plan, partition, slices).and_then(|probe| {
                let probe_partitioned = single_partition_join_side(probe, partition, plan.partition_count);
                let pair = PartitionPairCursor::new(plan, build_partitioned, &probe_partitioned, partition)?;
                Ok((probe_partitioned, pair))
            });
            match started {
                Ok(current) => self.current = Some(current),
                Err(error) => return Some(Err(error)),
            }
        }
    }

    /// Joins every batch and returns the outputs, for a caller that collects them.
    fn join_all(
        mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        plan: PartitionedJoinDriverPlan<'_>,
        build_partitioned: &PartitionedJoinSide,
        hash_table_builds: &mut u64,
    ) -> Result<Vec<PartitionedJoinPartitionOutput>> {
        let mut outputs = Vec::new();
        while let Some(leaf) = self.next(execution, plan, build_partitioned, hash_table_builds) {
            outputs.push(leaf?.output);
        }
        Ok(outputs)
    }
}

/// Joins one hash-partitioned probe piece to the end, with the deferred batches that its rows push
/// past the deferred share, and returns the outputs as one frame. `None` when all of the piece's
/// rows were deferred.
///
/// Without `deferred` every partition is joined with the piece. Table builds are added to `summary`
/// whatever the outcome; the output counters and the deferred slices only once the piece's frame
/// exists, because a leaf chunk whose consumer fails is read again in smaller pieces.
fn join_partitioned_probe_piece(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    build_partitioned: &PartitionedJoinSide,
    tables: &RetainedPartitionHashTables,
    probe_partitioned: &PartitionedJoinSide,
    deferred: Option<&mut DeferredProbePartitions>,
    summary: &mut StreamedPartitionedJoinSummary,
) -> Result<Option<ResidentGpuFrame>> {
    let mut hash_table_builds = 0;
    let joined = join_partitioned_probe_piece_outputs(
        execution,
        plan,
        build_partitioned,
        tables,
        probe_partitioned,
        deferred.as_deref(),
        &mut hash_table_builds,
    );
    summary.record_hash_table_builds(hash_table_builds);
    let (outputs, admission) = joined?;
    let mut committed = summary.clone();
    let outputs = record_partition_outputs(outputs, &mut committed);
    let delivered = concatenate_piece_outputs(execution, plan.node_id, outputs)?;
    *summary = committed;
    if let (Some(deferred), Some(admission)) = (deferred, admission) {
        deferred.commit(admission)?;
    }
    Ok(delivered)
}

/// The outputs of a probe piece and of the batches it pushed out, in that order, with the admission
/// of the slices that stay deferred.
fn join_partitioned_probe_piece_outputs(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    build_partitioned: &PartitionedJoinSide,
    tables: &RetainedPartitionHashTables,
    probe_partitioned: &PartitionedJoinSide,
    deferred: Option<&DeferredProbePartitions>,
    hash_table_builds: &mut u64,
) -> Result<(Vec<PartitionedJoinPartitionOutput>, Option<DeferredProbeAdmission>)> {
    let mut piece = ProbePieceCursor::new(plan.partition_count, tables.clone(), deferred.is_some());
    let mut outputs = Vec::new();
    while let Some(leaf) = piece.next(execution, plan, build_partitioned, probe_partitioned, hash_table_builds) {
        outputs.push(leaf?.output);
    }
    let Some((deferred, arriving)) = deferred.zip(piece.into_arriving()) else {
        return Ok((outputs, None));
    };
    let (batches, admission) = deferred.admit(arriving);
    let batches = DeferredBatchCursor::new(batches, None);
    outputs.extend(batches.join_all(execution, plan, build_partitioned, hash_table_builds)?);
    Ok((outputs, Some(admission)))
}

fn concatenate_deferred_probe_slices(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    partition: usize,
    mut slices: Vec<BoundedJoinSideFrame>,
) -> Result<BoundedJoinSideFrame> {
    if slices.len() == 1 {
        return Ok(slices.pop().expect("one deferred probe slice checked"));
    }
    execution.check_cancellation("query_engine.bounded.join.deferred_probe_concat")?;
    let slice_count = slices.len();
    let rows = slices.iter().map(|slice| slice.rows).sum();
    let frames = slices.into_iter().map(|slice| slice.frame).collect::<Vec<_>>();
    let Some((first, rest)) = frames.split_first() else {
        return Err(bounded_invariant_violation(
            "a deferred partitioned join probe batch has no slices",
            "partitioned_join_deferred_probe_empty",
        )
        .with_fact("partition", partition));
    };
    let rest = rest.iter().collect::<Vec<_>>();
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let frame = first.on(overrides).concat_many(&rest).map_err(|error| {
        with_partition_side(
            cudf_query_error(
                "query_engine.bounded.join.deferred_probe_concat",
                "failed to concatenate the deferred probe slices of a partitioned join partition",
                error,
            ),
            probe_side(plan.node.spec.build_side),
            "join_deferred_probe_concat",
        )
        .with_fact("node_id", plan.node_id)
        .with_fact("partition", partition)
        .with_fact("slice_count", slice_count)
    })?;
    let bytes = observe_device_memory_bytes(&GpuDataFrame::new(frame.clone()), execution.metrics())?;
    Ok(BoundedJoinSideFrame { frame, rows, bytes })
}

/// Joins every batch still deferred at the end of the probe input, adds their outputs to `summary`
/// and returns the output frames, in partition order.
fn join_deferred_probe_remainder(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    build_partitioned: &PartitionedJoinSide,
    deferred: DeferredProbePartitions,
    summary: &mut StreamedPartitionedJoinSummary,
) -> Result<Vec<ResidentGpuFrame>> {
    let (batches, charge) = deferred.into_batches();
    let mut hash_table_builds = 0;
    let outputs = DeferredBatchCursor::new(batches, Some(charge)).join_all(
        execution,
        plan,
        build_partitioned,
        &mut hash_table_builds,
    );
    summary.record_hash_table_builds(hash_table_builds);
    Ok(record_partition_outputs(outputs?, summary))
}

/// Adds the partition outputs to `summary` and returns their frames, in partition order.
fn record_partition_outputs(
    outputs: Vec<PartitionedJoinPartitionOutput>,
    summary: &mut StreamedPartitionedJoinSummary,
) -> Vec<ResidentGpuFrame> {
    outputs
        .into_iter()
        .map(|output| {
            summary.record_output(&output);
            output.frame
        })
        .collect()
}

/// Concatenates a piece's partition outputs into one frame, which holds the piece's output twice
/// at its peak. `None` when the piece produced no output.
fn concatenate_piece_outputs(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    outputs: Vec<ResidentGpuFrame>,
) -> Result<Option<ResidentGpuFrame>> {
    if outputs.is_empty() {
        return Ok(None);
    }
    concatenate_streamed_hash_join_outputs(execution, node_id, outputs).map(Some)
}

/// Partitions the resident build frame once and joins a deferred Parquet leaf chunk by chunk.
///
/// The partition count is sized from the build side with its hash table and the leaf's largest push batch
/// (`streamed_probe_join_partition_count`). The build partitions are copied into
/// one frame each. When the leaf has more than one chunk their tables are kept, and the rows of
/// partitions without one are deferred. Each chunk is projected, hash-partitioned to the same
/// count, and joined as one probe piece (`join_partitioned_probe_piece`). The chunk's partitioned
/// copy is released after the piece. The leaf stream may call the consumer again with a smaller
/// piece of the same chunk after a retryable resource error. A chunk's output, summary counters
/// and deferred slices are therefore published only after the piece succeeded. A piece whose rows
/// were all deferred adds no output; the batches still deferred after the last chunk add one.
///
/// The build partitions, the kept tables and the deferred slices are released before returning,
/// on success and on error. The result is a `PartitionedStreamed` state that holds outputs and a
/// summary, with no GPU state besides the outputs.
pub(in crate::exec::bounded::join::compiled) fn execute_compiled_partitioned_hash_equi_join_probe_from_stream(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: BoundedCompiledPreparedJoinBuildState,
    stream: BoundedJoinLeafLocalParquetSourceStream,
) -> Result<BoundedCompiledJoinProbeState> {
    validate_partitioned_hash_equi_join(node)?;
    if !partitioned_streaming_probe_supported(node) {
        return Err(bounded_invariant_violation(
            "streamed compiled partitioned hash join probe supports inner joins and left joins with a right build side",
            "compiled_join_strategy_unsupported",
        )
        .with_fact("join_type", &node.spec.join_type)
        .with_fact("build_side", node.spec.build_side));
    }
    let build_side = build.side;
    let probe_side = probe_side(build_side);
    let build_rows = build.input.rows;
    let build_bytes = build.input.bytes;
    // The probe below reads the leaf serially, one push batch per piece.
    let largest_probe_piece_bytes =
        stream.largest_push_batch_estimated_source_read_bytes(execution.context().memory_control_policy());
    let partition_count = streamed_probe_join_partition_count(
        execution.context(),
        build.input.rows,
        build.input.bytes,
        largest_probe_piece_bytes,
    );
    let partition_target_bytes = partitioned_join_target_bytes_for_context(execution.context());
    let build_keys = join_keys_for_side(node, build_side);
    let probe_keys = join_keys_for_side(node, probe_side);
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let build_partitioned = hash_partition_join_side(
        execution,
        build_side,
        build.input,
        &build_keys,
        partition_count,
        JOIN_PARTITION_HASH_SEED,
        overrides,
    )?;
    let build_partitioned = split_partitioned_join_side(execution, build_side, build_partitioned)?;
    let build_partitioned_bytes = build_partitioned.device_bytes();
    let mut outputs = Vec::new();
    let mut summary =
        StreamedPartitionedJoinSummary::new(partition_count, partition_target_bytes, build_partitioned_bytes);
    let plan = PartitionedJoinDriverPlan {
        node_id,
        node,
        strategy: PARTITIONED_HASH_EQUI_STRATEGY,
        strategy_options: build.strategy_options,
        partition_count,
        partition_target_bytes,
    };
    execution.metrics().record_join_strategy_decision(
        node_id,
        &BTreeMap::from([
            ("join_strategy", "partitioned_hash_equi".to_string()),
            ("partition_count", partition_count.to_string()),
            ("partition_target_bytes", partition_target_bytes.to_string()),
            ("build_partition_batch_count", partition_count.to_string()),
            ("build_partitioned_bytes", build_partitioned_bytes.to_string()),
        ]),
    );

    let probe_columns = match compiled_join_input_columns(node, JoinStrategy::PartitionedHashEqui, probe_side) {
        Ok(columns) => columns,
        Err(error) => {
            release_partitioned_join_side(build_partitioned);
            return Err(error);
        },
    };
    let mut hash_tables = PartitionedJoinHashTables::undecided();
    let tables = match hash_tables.decide(
        execution,
        node,
        build_side,
        &build_partitioned,
        stream.chunk_count() > 1,
        &mut summary,
    ) {
        Ok(tables) => tables,
        Err(error) => {
            release_partitioned_join_side(build_partitioned);
            return Err(error);
        },
    };
    let mut deferred =
        if stream.chunk_count() > 1 { DeferredProbePartitions::new(execution, partition_count) } else { None };
    let stream_result = stream_bounded_join_leaf_local_parquet_source_serial(execution, stream, |input, execution| {
        let probe = prepare_bounded_join_side_input_from_resident_frame(execution, input, &probe_columns, probe_side)?;
        let probe_rows = probe.rows;
        let probe_bytes = probe.bytes;
        let probe_partitioned = hash_partition_join_side(
            execution,
            probe_side,
            probe,
            &probe_keys,
            partition_count,
            JOIN_PARTITION_HASH_SEED,
            overrides,
        )?;
        let probe_partitioned_bytes = probe_partitioned.device_bytes();
        let output = join_partitioned_probe_piece(
            execution,
            plan,
            &build_partitioned,
            &tables,
            &probe_partitioned,
            deferred.as_mut(),
            &mut summary,
        );
        release_partitioned_join_side(probe_partitioned);
        outputs.extend(output?);
        summary.record_probe_partitioned_chunk(probe_rows, probe_bytes, probe_partitioned_bytes);
        Ok(())
    });
    let remainder = match (stream_result, deferred) {
        (Ok(()), Some(deferred)) => {
            join_deferred_probe_remainder(execution, plan, &build_partitioned, deferred, &mut summary)
                .and_then(|outputs| concatenate_piece_outputs(execution, node_id, outputs))
        },
        (Ok(()), None) => Ok(None),
        (Err(error), _) => Err(error),
    };
    release_partitioned_join_side(build_partitioned);
    outputs.extend(remainder?);
    execution.metrics().record_join_strategy_decision(
        node_id,
        &BTreeMap::from([
            ("join_strategy", "partitioned_hash_equi".to_string()),
            ("partition_count", partition_count.to_string()),
            ("partition_target_bytes", partition_target_bytes.to_string()),
            ("probe_partition_batch_count", summary.probe_partition_batch_count.to_string()),
            ("probe_partitioned_bytes", summary.probe_partitioned_bytes.to_string()),
        ]),
    );
    Ok(BoundedCompiledJoinProbeState::PartitionedStreamed { build_side, build_rows, build_bytes, outputs, summary })
}

/// Partitions the resident build frame once and returns a lazy `PartitionedLazyStream` state. No
/// probe chunk is joined yet.
///
/// The partition count is sized from the build side with its hash table and the inputs' largest frame
/// (`streamed_probe_join_partition_count`).
/// The partitions are copied into one frame each, which their kept tables refer to. If that copy
/// fails or the probe columns cannot be resolved, the inputs and the build partitions are released
/// here.
pub(in crate::exec::bounded::join::compiled) fn execute_compiled_partitioned_hash_equi_join_probe_from_frame_stream(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: BoundedCompiledPreparedJoinBuildState,
    inputs: ResidentFrameStreamPayload,
) -> Result<BoundedCompiledJoinProbeState> {
    validate_partitioned_hash_equi_join(node)?;
    if !partitioned_streaming_probe_supported(node) {
        return Err(bounded_invariant_violation(
            "streamed compiled partitioned hash join probe supports inner joins and left joins with a right build side",
            "compiled_join_strategy_unsupported",
        )
        .with_fact("join_type", &node.spec.join_type)
        .with_fact("build_side", node.spec.build_side));
    }
    let build_side = build.side;
    let probe_side = probe_side(build_side);
    let build_rows = build.input.rows;
    let build_bytes = build.input.bytes;
    let partition_count = streamed_probe_join_partition_count(
        execution.context(),
        build.input.rows,
        build.input.bytes,
        inputs.max_frame_bytes_hint(),
    );
    let partition_target_bytes = partitioned_join_target_bytes_for_context(execution.context());
    let build_keys = join_keys_for_side(node, build_side);
    let probe_keys = join_keys_for_side(node, probe_side);
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let build_partitioned = match hash_partition_join_side(
        execution,
        build_side,
        build.input,
        &build_keys,
        partition_count,
        JOIN_PARTITION_HASH_SEED,
        overrides,
    )
    .and_then(|partitioned| split_partitioned_join_side(execution, build_side, partitioned))
    {
        Ok(partitioned) => partitioned,
        Err(error) => {
            inputs.release_all(execution);
            return Err(error);
        },
    };
    let build_partitioned_bytes = build_partitioned.device_bytes();
    execution.metrics().record_join_strategy_decision(
        node_id,
        &BTreeMap::from([
            ("join_strategy", "partitioned_hash_equi".to_string()),
            ("partition_count", partition_count.to_string()),
            ("partition_target_bytes", partition_target_bytes.to_string()),
            ("build_partition_batch_count", partition_count.to_string()),
            ("build_partitioned_bytes", build_partitioned_bytes.to_string()),
        ]),
    );

    let probe_columns = match compiled_join_input_columns(node, JoinStrategy::PartitionedHashEqui, probe_side) {
        Ok(columns) => columns,
        Err(error) => {
            inputs.release_all(execution);
            release_partitioned_join_side(build_partitioned);
            return Err(error);
        },
    };
    let hash_tables = match PartitionedJoinHashTables::announced(execution, node, build_side, &build_partitioned) {
        Ok(hash_tables) => hash_tables,
        Err(error) => {
            inputs.release_all(execution);
            release_partitioned_join_side(build_partitioned);
            return Err(error);
        },
    };
    Ok(BoundedCompiledJoinProbeState::PartitionedLazyStream(PartitionedHashEquiJoinFrameStreamProbeState {
        build_side,
        build_rows,
        build_bytes,
        build_partitioned,
        hash_tables,
        build_partitioned_bytes,
        inputs,
        partition_count,
        partition_target_bytes,
        strategy_options: build.strategy_options,
        probe_columns,
        probe_keys,
    }))
}

/// Returns a lazy probe over a build side that was partitioned while its input streamed in.
///
/// The partition count is fixed by the build, and probe chunks are partitioned to match it. Takes
/// ownership of the build partitions and the inputs: every early return releases both, and on
/// success they move into the returned `PartitionedLazyStream` state.
pub(in crate::exec::bounded::join::compiled) fn execute_compiled_partitioned_hash_equi_join_probe_from_split_build_frame_stream(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: BoundedCompiledPartitionedJoinBuildState,
    inputs: ResidentFrameStreamPayload,
) -> Result<BoundedCompiledJoinProbeState> {
    if let Err(error) = validate_partitioned_hash_equi_join(node) {
        inputs.release_all(execution);
        release_partitioned_join_side(build.partitioned);
        return Err(error);
    }
    if !partitioned_streaming_probe_supported(node) {
        inputs.release_all(execution);
        release_partitioned_join_side(build.partitioned);
        return Err(bounded_invariant_violation(
            "streamed compiled partitioned hash join probe supports inner joins and left joins with a right build side",
            "compiled_join_strategy_unsupported",
        )
        .with_fact("join_type", &node.spec.join_type)
        .with_fact("build_side", node.spec.build_side));
    }
    let build_side = build.side;
    let probe_side = probe_side(build_side);
    let probe_columns = match compiled_join_input_columns(node, JoinStrategy::PartitionedHashEqui, probe_side) {
        Ok(columns) => columns,
        Err(error) => {
            inputs.release_all(execution);
            release_partitioned_join_side(build.partitioned);
            return Err(error);
        },
    };
    let build_partitioned_bytes = build.partitioned.device_bytes();
    execution.metrics().record_join_strategy_decision(
        node_id,
        &BTreeMap::from([
            ("join_strategy", "partitioned_hash_equi".to_string()),
            ("partition_count", build.partition_count.to_string()),
            ("partition_target_bytes", build.partition_target_bytes.to_string()),
            ("build_partition_batch_count", build.partition_count.to_string()),
            ("build_input_chunks", build.input_chunks.to_string()),
            ("observed_build_rows", build.rows.to_string()),
            ("build_side_bytes", build.bytes.to_string()),
            ("build_partitioned_bytes", build_partitioned_bytes.to_string()),
        ]),
    );
    let hash_tables = match PartitionedJoinHashTables::announced(execution, node, build_side, &build.partitioned) {
        Ok(hash_tables) => hash_tables,
        Err(error) => {
            inputs.release_all(execution);
            release_partitioned_join_side(build.partitioned);
            return Err(error);
        },
    };
    Ok(BoundedCompiledJoinProbeState::PartitionedLazyStream(PartitionedHashEquiJoinFrameStreamProbeState {
        build_side,
        build_rows: build.rows,
        build_bytes: build.bytes,
        build_partitioned: build.partitioned,
        hash_tables,
        build_partitioned_bytes,
        inputs,
        partition_count: build.partition_count,
        partition_target_bytes: build.partition_target_bytes,
        strategy_options: build.strategy_options,
        probe_columns,
        probe_keys: join_keys_for_side(node, probe_side),
    }))
}

/// Releases a lazy probe that will not be drained: the unread inputs, the build partitions and the
/// kept tables, whose charges return to the attempt.
pub(in crate::exec::bounded::join::compiled) fn release_partitioned_hash_equi_join_frame_stream_probe_state(
    execution: &mut BoundedExecutionAttempt<'_>,
    probe: PartitionedHashEquiJoinFrameStreamProbeState,
) {
    let PartitionedHashEquiJoinFrameStreamProbeState { build_partitioned, inputs, .. } = probe;
    inputs.release_all(execution);
    release_partitioned_join_side(build_partitioned);
}

/// Wraps a lazy probe state in a `ResidentFrameStreamPayload` whose producer joins a part of one
/// probe piece per pull. The payload's frame size hint is the inputs' hint, which a join whose
/// output is larger than its probe exceeds.
pub(in crate::exec::bounded::join::compiled) fn partitioned_hash_equi_join_frame_stream_probe_to_payload(
    node_id: NodeId,
    node: &JoinNode,
    probe: PartitionedHashEquiJoinFrameStreamProbeState,
) -> ResidentFrameStreamPayload {
    let max_frame_bytes_hint = probe.inputs.max_frame_bytes_hint();
    let total_bytes_hint = probe.inputs.total_bytes_hint();
    let aggregate_num_rows = probe.inputs.num_rows();
    let num_columns = node.spec.output_projection.len();
    let source = PartitionedHashEquiJoinProbeStreamSource::new(node_id, node, probe, true);
    ResidentFrameStreamPayload::from_producer(
        max_frame_bytes_hint,
        total_bytes_hint,
        aggregate_num_rows,
        num_columns,
        Box::new(source),
    )
}

/// Producer behind a lazy partitioned probe. A pull joins partitions of the current probe piece
/// until their outputs reach the output target of a partitioned join or the piece ends, and
/// yields them as one frame. A partition pair joined in probe row ranges yields one frame per
/// range. The batches a piece pushes past the deferred share follow it, and the batches still
/// deferred at the end of the input come last. Between pulls the source holds joined outputs only
/// when the query cap rejected copying them into one frame, or when a range's output follows them
/// (`ProbePieceOutputs`).
///
/// Per probe piece, `load_next_probe_piece` reads the next chunk, prepares it and hash-partitions
/// it, and a `ProbePieceCursor` joins it against the build partitions. The first piece
/// decides the kept tables and whether rows of partitions without one are deferred; with no other
/// piece to follow, it keeps no table and defers nothing. A piece whose rows were all deferred
/// yields nothing, and the pull goes on to the next piece. A chunk that fails to partition under a
/// resource limit is split into row ranges (`pending_probe_chunk`) and its pieces are partitioned
/// and joined in order.
///
/// The source retains the build partitions, the kept tables, the probe piece being joined with the
/// table held for its current pair, the deferred slices, the outputs it has not delivered and the
/// unread inputs until `release`. The owning payload calls it after the stream drains, on early
/// stop and on error, and the source also releases itself at exhaustion and on its own errors. A
/// source that `reports_metrics` records the join metric row once, at exhaustion; a lane's source
/// leaves its summary to the coordinator and returns its deferred slices to it.
struct PartitionedHashEquiJoinProbeStreamSource {
    node_id: NodeId,
    node: JoinNode,
    build_side: JoinSide,
    build_rows: u64,
    build_bytes: u64,
    build_partitioned: Option<PartitionedJoinSide>,
    hash_tables: PartitionedJoinHashTables,
    inputs: Option<ResidentFrameStreamPayload>,
    partition_count: usize,
    partition_target_bytes: u64,
    strategy_options: KeyedHashJoinStrategyOptions,
    probe_columns: Vec<String>,
    probe_keys: Vec<String>,
    pending_probe_chunk: Option<PartitionedJoinProbeChunk>,
    /// The probe piece being joined.
    piece: Option<SourceProbePiece>,
    /// Deferred batches to join after the piece, or at the end of the input.
    batches: Option<DeferredBatchCursor>,
    /// Outputs joined by the last pull and not delivered yet.
    pending_outputs: Option<ProbePieceOutputs>,
    deferral: ProbeSourceDeferral,
    summary: StreamedPartitionedJoinSummary,
    reports_metrics: bool,
    metrics_recorded: bool,
}

/// A partitioned probe piece and how far it is joined.
struct SourceProbePiece {
    probe_partitioned: PartitionedJoinSide,
    cursor: ProbePieceCursor,
}

/// What a lazy partitioned probe does with the rows of partitions without a kept table.
enum ProbeSourceDeferral {
    /// Decided with the kept tables at the first probe piece.
    Undecided,
    Off,
    Held(DeferredProbePartitions),
    /// A lane's slices for the coordinator. They are the lane's output, so `release` keeps them.
    Export(DeferredProbeSlices),
}

impl PartitionedHashEquiJoinProbeStreamSource {
    fn new(
        node_id: NodeId,
        node: &JoinNode,
        probe: PartitionedHashEquiJoinFrameStreamProbeState,
        reports_metrics: bool,
    ) -> Self {
        Self {
            node_id,
            node: node.clone(),
            build_side: probe.build_side,
            build_rows: probe.build_rows,
            build_bytes: probe.build_bytes,
            build_partitioned: Some(probe.build_partitioned),
            hash_tables: probe.hash_tables,
            inputs: Some(probe.inputs),
            partition_count: probe.partition_count,
            partition_target_bytes: probe.partition_target_bytes,
            strategy_options: probe.strategy_options,
            probe_columns: probe.probe_columns,
            probe_keys: probe.probe_keys,
            pending_probe_chunk: None,
            piece: None,
            batches: None,
            pending_outputs: None,
            deferral: ProbeSourceDeferral::Undecided,
            summary: StreamedPartitionedJoinSummary::new(
                probe.partition_count,
                probe.partition_target_bytes,
                probe.build_partitioned_bytes,
            ),
            reports_metrics,
            metrics_recorded: false,
        }
    }

    fn record_success_metrics(&mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        if !self.reports_metrics || self.metrics_recorded {
            return;
        }
        self.metrics_recorded = true;
        record_streamed_partitioned_hash_join_metrics(
            self.node_id,
            &self.node,
            self.build_side,
            probe_side(self.build_side),
            self.build_rows,
            self.build_bytes,
            &self.summary,
            execution.metrics(),
        );
    }

    /// Hash-partitions the next probe piece. `None` means the inputs are exhausted; they are
    /// released then, so a later call does not pull them again.
    fn load_next_probe_piece(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
    ) -> Option<Result<PartitionedJoinSide>> {
        if self.pending_probe_chunk.is_none() {
            let inputs = self.inputs.as_mut()?;
            let input = match inputs.next_frame(execution) {
                Some(Ok(input)) => input,
                Some(Err(error)) => return Some(Err(error)),
                None => {
                    if let Some(inputs) = self.inputs.take() {
                        inputs.release_all(execution);
                    }
                    return None;
                },
            };
            let probe = match prepare_bounded_join_side_input_from_resident_frame(
                execution,
                input,
                &self.probe_columns,
                probe_side(self.build_side),
            ) {
                Ok(probe) => probe,
                Err(error) => return Some(Err(error)),
            };
            self.pending_probe_chunk = Some(PartitionedJoinProbeChunk::new(probe));
        }
        let plan = PartitionedJoinDriverPlan {
            node_id: self.node_id,
            node: &self.node,
            strategy: PARTITIONED_HASH_EQUI_STRATEGY,
            strategy_options: self.strategy_options,
            partition_count: self.partition_count,
            partition_target_bytes: self.partition_target_bytes,
        };
        let pending = self.pending_probe_chunk.as_mut().expect("probe retry input should be present");
        let (probe_partitioned, probe_rows, probe_bytes) =
            match pending.next_partitioned(execution, plan, &self.probe_keys) {
                Ok(Some(output)) => output,
                Ok(None) => unreachable!("a drained probe chunk is released after its final partitioning result"),
                Err(error) => {
                    self.pending_probe_chunk = None;
                    return Some(Err(error));
                },
            };
        if pending.is_drained() {
            self.pending_probe_chunk = None;
        }
        let probe_partitioned_bytes = probe_partitioned.device_bytes();
        self.summary.record_probe_partitioned_chunk(probe_rows, probe_bytes, probe_partitioned_bytes);
        Some(Ok(probe_partitioned))
    }

    /// Makes `probe_partitioned` the piece being joined, deciding the kept tables and the deferral
    /// at the first piece. Another piece can follow while a retry range or an input frame remains.
    fn start_probe_piece(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        probe_partitioned: PartitionedJoinSide,
    ) -> Result<()> {
        let more_pieces =
            self.pending_probe_chunk.is_some() || self.inputs.as_ref().is_some_and(|inputs| !inputs.is_empty());
        let build_partitioned =
            self.build_partitioned.as_ref().expect("partitioned hash join build side released before stream end");
        let tables = self.hash_tables.decide(
            execution,
            &self.node,
            self.build_side,
            build_partitioned,
            more_pieces,
            &mut self.summary,
        )?;
        if matches!(self.deferral, ProbeSourceDeferral::Undecided) {
            self.deferral = match more_pieces.then(|| DeferredProbePartitions::new(execution, self.partition_count)) {
                Some(Some(deferred)) => ProbeSourceDeferral::Held(deferred),
                Some(None) | None => ProbeSourceDeferral::Off,
            };
        }
        let defers_rows = matches!(self.deferral, ProbeSourceDeferral::Held(_) | ProbeSourceDeferral::Export(_));
        let cursor = ProbePieceCursor::new(self.partition_count, tables, defers_rows);
        self.piece = Some(SourceProbePiece { probe_partitioned, cursor });
        Ok(())
    }

    /// Joins the next leaf of the current piece, or of the batches that follow it. `None` once both
    /// are joined. The leaf's counters are added to the summary here, because nothing joins it
    /// again.
    fn next_leaf(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<JoinedPartitionLeaf>> {
        let mut hash_table_builds = 0;
        let leaf = self.join_next_leaf(execution, &mut hash_table_builds).transpose();
        self.summary.record_hash_table_builds(hash_table_builds);
        if let Some(Ok(leaf)) = &leaf {
            self.summary.record_output(&leaf.output);
        }
        leaf
    }

    fn join_next_leaf(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        hash_table_builds: &mut u64,
    ) -> Result<Option<JoinedPartitionLeaf>> {
        let plan = PartitionedJoinDriverPlan {
            node_id: self.node_id,
            node: &self.node,
            strategy: PARTITIONED_HASH_EQUI_STRATEGY,
            strategy_options: self.strategy_options,
            partition_count: self.partition_count,
            partition_target_bytes: self.partition_target_bytes,
        };
        let build_partitioned =
            self.build_partitioned.as_ref().expect("partitioned hash join build side released before stream end");
        if let Some(SourceProbePiece { probe_partitioned, cursor }) = &mut self.piece
            && let Some(leaf) = cursor.next(execution, plan, build_partitioned, probe_partitioned, hash_table_builds)
        {
            return leaf.map(Some);
        }
        if let Some(SourceProbePiece { probe_partitioned, cursor }) = self.piece.take() {
            release_partitioned_join_side(probe_partitioned);
            if let Some(arriving) = cursor.into_arriving() {
                match &mut self.deferral {
                    // Committed before the batches are joined: the consumer runs between their
                    // leaves, and another join of the attempt may charge the deferred share then.
                    ProbeSourceDeferral::Held(deferred) => {
                        let (batches, admission) = deferred.admit(arriving);
                        deferred.commit(admission)?;
                        self.batches = Some(DeferredBatchCursor::new(batches, None));
                    },
                    ProbeSourceDeferral::Export(exported) => exported.append(arriving),
                    ProbeSourceDeferral::Undecided | ProbeSourceDeferral::Off => {},
                }
            }
        }
        if let Some(batches) = &mut self.batches {
            if let Some(leaf) = batches.next(execution, plan, build_partitioned, hash_table_builds) {
                return leaf.map(Some);
            }
            self.batches = None;
        }
        Ok(None)
    }

    /// Joins leaves until their outputs reach the output target, a leaf of a pair joined in ranges
    /// arrives, or the piece and its batches end, and queues the outputs for delivery.
    fn join_next_outputs(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Result<()> {
        let target_bytes = BoundedPartitionTargetPolicy::default()
            .partitioned_join_output_target_bytes(execution.device_budget_bytes());
        let mut outputs = Vec::new();
        let mut bytes = 0u64;
        let mut last_on_its_own = false;
        while bytes < target_bytes
            && !last_on_its_own
            && let Some(leaf) = self.next_leaf(execution)
        {
            let JoinedPartitionLeaf { output, of_ranges } = leaf?;
            bytes = bytes.saturating_add(output.output_bytes);
            last_on_its_own = of_ranges && output.output_rows > 0;
            outputs.push(output.frame);
        }
        self.pending_outputs = ProbePieceOutputs::new(outputs, last_on_its_own);
        Ok(())
    }

    /// Queues the batches still held once the input is exhausted and returns whether there were
    /// any. Deferral ends here, so a later call returns `false`. Slices a lane exports stay in
    /// place for the lane to return.
    fn start_deferred_remainder(&mut self) -> bool {
        match std::mem::replace(&mut self.deferral, ProbeSourceDeferral::Off) {
            ProbeSourceDeferral::Held(deferred) => {
                let (batches, charge) = deferred.into_batches();
                self.batches = Some(DeferredBatchCursor::new(batches, Some(charge)));
                true
            },
            other => {
                self.deferral = other;
                false
            },
        }
    }
}

impl ResidentFrameStreamSource for PartitionedHashEquiJoinProbeStreamSource {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        loop {
            if let Err(error) =
                execution.context().check_cancellation("query_engine.exec.bounded.partitioned_join_probe_stream")
            {
                self.release(execution);
                return Some(Err(error));
            }
            if let Some(outputs) = &mut self.pending_outputs {
                let output = outputs.next_frame(execution, self.node_id);
                if outputs.is_drained() {
                    self.pending_outputs = None;
                }
                match output {
                    Some(Ok(output)) => return Some(Ok(output)),
                    Some(Err(error)) => {
                        self.release(execution);
                        return Some(Err(error));
                    },
                    None => {},
                }
            }
            let started = if self.piece.is_some() || self.batches.is_some() {
                Ok(())
            } else {
                match self.load_next_probe_piece(execution) {
                    Some(probe_partitioned) => {
                        probe_partitioned.and_then(|partitioned| self.start_probe_piece(execution, partitioned))
                    },
                    None if self.start_deferred_remainder() => Ok(()),
                    None => {
                        self.record_success_metrics(execution);
                        self.release(execution);
                        return None;
                    },
                }
            };
            if let Err(error) = started.and_then(|()| self.join_next_outputs(execution)) {
                self.release(execution);
                return Some(Err(error));
            }
        }
    }

    fn release(&mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        self.pending_probe_chunk = None;
        self.piece = None;
        self.batches = None;
        self.pending_outputs = None;
        if !matches!(self.deferral, ProbeSourceDeferral::Export(_)) {
            self.deferral = ProbeSourceDeferral::Off;
        }
        if let Some(input) = self.inputs.take() {
            input.release_all(execution);
        }
        if let Some(build_partitioned) = self.build_partitioned.take() {
            release_partitioned_join_side(build_partitioned);
        }
        self.hash_tables = PartitionedJoinHashTables::undecided();
    }
}

/// Whether partitioned probe chunks may run in parallel sharing one split build.
///
/// Partitioned streaming supports inner and probe-preserved left joins; each
/// probe chunk is partitioned to match the build and probed partition by
/// partition. Chunks are independent (concatenation preserves inner and
/// probe-preserved semantics); partitions within a chunk stay serial in the
/// lane, preserving the existing split/retry and skew handling. A single huge
/// key still follows the existing split or typed failure path; adding lanes
/// never assumes the max partition shrinks.
pub(in crate::exec::bounded) fn partitioned_parallel_probe_supported(node: &JoinNode) -> bool {
    partitioned_streaming_probe_supported(node)
}

struct PartitionedProbeWorkState {
    pending: VecDeque<ResidentGpuFrame>,
    outputs: Vec<ResidentGpuFrame>,
    deferred: Option<DeferredProbePartitions>,
    summary: StreamedPartitionedJoinSummary,
}

/// One lane's chunk: its output frames, its counters, and the slices it deferred for the
/// coordinator.
type PartitionedProbeChunkOutput = (Vec<ResidentGpuFrame>, StreamedPartitionedJoinSummary, Option<DeferredProbeSlices>);

impl LaneOutput for PartitionedProbeChunkOutput {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        let (frames, summary, exported) = self;
        Ok((frames.move_to_coordinator(handoff)?, summary, exported.move_to_coordinator(handoff)?))
    }
}

/// Minimal Send+Sync view of a split partitioned build shared across lanes.
///
/// Partitions are immutable `DataFrame` clones behind `Arc` columns, and the kept tables are
/// `Arc`-shared cuDF hash joins that probes only read. Each lane supplies its own stream and
/// workspace. No new `unsafe` impl.
struct SharedPartitionedBuild {
    build_side: JoinSide,
    build_rows: u64,
    build_bytes: u64,
    partitioned: PartitionedJoinSide,
    tables: RetainedPartitionHashTables,
    build_partitioned_bytes: u64,
    partition_count: usize,
    partition_target_bytes: u64,
    strategy_options: KeyedHashJoinStrategyOptions,
    probe_columns: Vec<String>,
    probe_keys: Vec<String>,
    /// Whether lanes return the rows of partitions without a kept table to the coordinator
    /// instead of joining them.
    exports_deferred: bool,
}

impl SharedPartitionedBuild {
    fn from_state(
        state: &PartitionedHashEquiJoinFrameStreamProbeState,
        tables: RetainedPartitionHashTables,
        exports_deferred: bool,
    ) -> Self {
        Self {
            build_side: state.build_side,
            build_rows: state.build_rows,
            build_bytes: state.build_bytes,
            partitioned: clone_partitioned_side(&state.build_partitioned),
            tables,
            build_partitioned_bytes: state.build_partitioned_bytes,
            partition_count: state.partition_count,
            partition_target_bytes: state.partition_target_bytes,
            strategy_options: state.strategy_options,
            probe_columns: state.probe_columns.clone(),
            probe_keys: state.probe_keys.clone(),
            exports_deferred,
        }
    }

    /// Adds the build partitions and the kept tables to a read publication.
    fn cover_reads<'a>(&self, publication: ReadPublicationBuilder<'a>) -> ReadPublicationBuilder<'a> {
        let publication = match &self.partitioned {
            PartitionedJoinSide::Contiguous { frame, .. } => publication.frame(frame),
            PartitionedJoinSide::Split { partitions, .. } => {
                partitions.iter().fold(publication, |publication, partition| publication.frame(partition))
            },
        };
        self.tables.cover_reads(publication)
    }

    /// A one-chunk probe state for a lane. The partitions and the tables are clones that share the
    /// coordinator's device buffers.
    fn lane_probe(&self, chunk: ResidentGpuFrame) -> PartitionedHashEquiJoinFrameStreamProbeState {
        PartitionedHashEquiJoinFrameStreamProbeState {
            build_side: self.build_side,
            build_rows: self.build_rows,
            build_bytes: self.build_bytes,
            build_partitioned: clone_partitioned_side(&self.partitioned),
            hash_tables: PartitionedJoinHashTables::shared(self.tables.clone()),
            build_partitioned_bytes: self.build_partitioned_bytes,
            inputs: ResidentFrameStreamPayload::new(vec![chunk]),
            partition_count: self.partition_count,
            partition_target_bytes: self.partition_target_bytes,
            strategy_options: self.strategy_options,
            probe_columns: self.probe_columns.clone(),
            probe_keys: self.probe_keys.clone(),
        }
    }
}

/// Clones the frame handles. Cloned frames share their columns. The clone adds no device memory and
/// frees none when dropped while another handle lives.
fn clone_partitioned_side(side: &PartitionedJoinSide) -> PartitionedJoinSide {
    match side {
        PartitionedJoinSide::Contiguous { frame, device_bytes, offsets } => PartitionedJoinSide::Contiguous {
            frame: frame.clone(),
            device_bytes: *device_bytes,
            offsets: offsets.clone(),
        },
        PartitionedJoinSide::Split { partitions, device_bytes } => {
            PartitionedJoinSide::Split { partitions: partitions.to_vec(), device_bytes: *device_bytes }
        },
    }
}

/// Drain a partitioned lazy stream's eager chunks in parallel.
///
/// The coordinator decides the kept tables first, on its own stream, and the lanes then share them
/// with the split build; each lane drains exactly one probe chunk through the lazy source (partition,
/// join the piece, one frame per piece). A lane returns the rows of partitions without a kept table
/// as slices. The coordinator holds them as a serial probe would, and after each committed chunk
/// joins on its own stream the batches past the attempt's deferred share; the batches still held
/// after the last chunk are joined then. A coordinator that cannot defer, itself a lane attempt,
/// leaves each lane to join those partitions with a table built for its pair. Lane outputs keep
/// chunk order, and the batch outputs follow the chunk whose commit joined them. The lanes'
/// summaries are merged into one join metric row, recorded once the run succeeded. The `outer`
/// dispatcher contract matches the hash parallel probe.
///
/// The build partitions, the kept tables and the deferred slices are released once the dispatcher
/// has joined every lane job, on success and on error. The frames still queued at a failure drop
/// with this call's scope.
pub(in crate::exec::bounded) fn parallel_partitioned_lazy_drain(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    mut probe: PartitionedHashEquiJoinFrameStreamProbeState,
    outer: Option<&AggregateLaneDispatch>,
) -> Result<Vec<ResidentGpuFrame>> {
    let inputs = std::mem::replace(&mut probe.inputs, ResidentFrameStreamPayload::new(Vec::new()));
    let frames = inputs.into_remaining_frames_owned(execution)?;
    if frames.len() <= 1 {
        return serial_partitioned_single_stream(execution, node_id, node, probe, frames.into());
    }
    let mut summary = StreamedPartitionedJoinSummary::new(
        probe.partition_count,
        probe.partition_target_bytes,
        probe.build_partitioned_bytes,
    );
    let tables =
        match probe.hash_tables.decide(execution, node, probe.build_side, &probe.build_partitioned, true, &mut summary)
        {
            Ok(tables) => tables,
            Err(error) => {
                release_partitioned_hash_equi_join_frame_stream_probe_state(execution, probe);
                return Err(error);
            },
        };
    let build_side = probe.build_side;
    let build_rows = probe.build_rows;
    let build_bytes = probe.build_bytes;
    let deferred = DeferredProbePartitions::new(execution, probe.partition_count);
    let shared = Arc::new(SharedPartitionedBuild::from_state(&probe, tables, deferred.is_some()));
    // Every lane reads the build partitions and the kept tables in place. They stay on this
    // stream and are published here, after the last table was built.
    let reads = match SharedReads::publish(execution, |publication| shared.cover_reads(publication)) {
        Ok(reads) => reads,
        Err(error) => {
            release_partitioned_hash_equi_join_frame_stream_probe_state(execution, probe);
            return Err(error);
        },
    };
    let plan = PartitionedJoinDriverPlan {
        node_id,
        node,
        strategy: PARTITIONED_HASH_EQUI_STRATEGY,
        strategy_options: probe.strategy_options,
        partition_count: probe.partition_count,
        partition_target_bytes: probe.partition_target_bytes,
    };
    let node_owned = node.clone();
    let mut state = PartitionedProbeWorkState { pending: frames.into(), outputs: Vec::new(), deferred, summary };
    let chunk_count = state.pending.len();
    let mut run_on = |dispatch: &AggregateLaneDispatch, execution: &mut BoundedExecutionAttempt<'_>| {
        let width = dispatch.width();
        execution.metrics().record_join_strategy_decision(
            node_id,
            &BTreeMap::from([
                ("parallel_probe", "partitioned".to_string()),
                ("parallel_probe_chunks", chunk_count.to_string()),
                ("parallel_probe_width", width.to_string()),
            ]),
        );
        dispatch.execute_work(
            execution,
            &mut state,
            |state, _| Ok(state.pending.pop_front().map(|chunk| reads.with(chunk))),
            {
                let shared = Arc::clone(&shared);
                let node_owned = node_owned.clone();
                move |lane_execution, chunk: SharedReadWork<ResidentGpuFrame>| {
                    partitioned_probe_one_chunk(lane_execution, node_id, &node_owned, &shared, chunk.work)
                }
            },
            |state, execution, (mut chunk_outputs, lane_summary, exported)| {
                state.outputs.append(&mut chunk_outputs);
                state.summary.merge_probe_counters(&lane_summary);
                let (Some(deferred), Some(exported)) = (state.deferred.as_mut(), exported) else {
                    return Ok(());
                };
                let mut hash_table_builds = 0;
                let (batches, admission) = deferred.admit(exported);
                let batch_outputs = DeferredBatchCursor::new(batches, None).join_all(
                    execution,
                    plan,
                    &shared.partitioned,
                    &mut hash_table_builds,
                );
                state.summary.record_hash_table_builds(hash_table_builds);
                let batch_outputs = batch_outputs?;
                deferred.commit(admission)?;
                for output in batch_outputs {
                    state.summary.record_output(&output);
                    state.outputs.push(output.frame);
                }
                Ok(())
            },
        )
    };
    let mut result = match outer {
        Some(dispatch) => run_on(dispatch, execution),
        None => {
            AggregateLaneDispatch::with_available_lanes(execution, |dispatch, execution| run_on(dispatch, execution))
        },
    };
    if let Some(deferred) = state.deferred.take()
        && result.is_ok()
    {
        match join_deferred_probe_remainder(execution, plan, &shared.partitioned, deferred, &mut state.summary) {
            Ok(outputs) => state.outputs.extend(outputs),
            Err(error) => result = Err(error),
        }
    }
    release_partitioned_hash_equi_join_frame_stream_probe_state(execution, probe);
    result?;
    record_streamed_partitioned_hash_join_metrics(
        node_id,
        node,
        build_side,
        probe_side(build_side),
        build_rows,
        build_bytes,
        &state.summary,
        execution.metrics(),
    );
    Ok(state.outputs)
}

/// Drains a probe of at most one chunk through the lazy source on the calling thread, without
/// lanes.
fn serial_partitioned_single_stream(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    probe: PartitionedHashEquiJoinFrameStreamProbeState,
    mut frames: VecDeque<ResidentGpuFrame>,
) -> Result<Vec<ResidentGpuFrame>> {
    // Single-chunk fallback preserves the exact serial lazy path: rebuild a
    // one-stream probe state and drain it without lanes.
    let mut outputs = Vec::new();
    let mut probe = probe;
    probe.inputs = ResidentFrameStreamPayload::new(frames.drain(..).collect());
    let stream = partitioned_hash_equi_join_frame_stream_probe_to_payload(node_id, node, probe);
    outputs.extend(stream.into_remaining_frames_owned(execution)?);
    Ok(outputs)
}

/// Lane body: joins one probe chunk against the shared build and its kept tables, and returns the
/// chunk's frames with the lane's counters and, when the build `exports_deferred`, the chunk's rows
/// of partitions without a kept table.
///
/// The chunk goes through the same lazy source as a serial probe, drained to completion, with the
/// kept tables already decided. The cloned partitions and tables alias the coordinator's. Releasing
/// the lane's source therefore frees nothing the other lanes read; only the tables the lane built
/// for single pairs and the slices it returns are its own.
fn partitioned_probe_one_chunk(
    lane_execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    shared: &SharedPartitionedBuild,
    chunk: ResidentGpuFrame,
) -> Result<PartitionedProbeChunkOutput> {
    let mut source = PartitionedHashEquiJoinProbeStreamSource::new(node_id, node, shared.lane_probe(chunk), false);
    if shared.exports_deferred {
        source.deferral = ProbeSourceDeferral::Export(DeferredProbeSlices::new(shared.partition_count));
    }
    let mut frames = Vec::new();
    while let Some(frame) = source.next_frame(lane_execution) {
        frames.push(frame?);
    }
    let exported = match std::mem::replace(&mut source.deferral, ProbeSourceDeferral::Off) {
        ProbeSourceDeferral::Export(slices) => Some(slices),
        ProbeSourceDeferral::Undecided | ProbeSourceDeferral::Off | ProbeSourceDeferral::Held(_) => None,
    };
    Ok((frames, source.summary, exported))
}
