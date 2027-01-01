//! Partition loop and retry tree shared by the partitioned join strategies.
//!
//! A partitioned join hash-partitions both inputs by their keys and joins each
//! partition pair with one cuDF call supplied by the strategy as the
//! `materialize_partition` callback. This module owns the loop over partitions,
//! the retry tree under a retryable resource failure, and the metrics rows
//! those produce; `hash_equi` and `mixed_keyed` own the per-partition join.
//!
//! A callback that finds a pair too large for one call, from the count of its matches, joins
//! nothing and returns how many ranges of the pair's probe rows replace it. The ranges run in row
//! order, and one whose matches are still too many is cut again. A lazy source pulls the leaves of
//! one partition one at a time (`PartitionedJoinPartitionCursor`); the eager callers drain them.
//!
//! Retry refines the failed unit of work in place and never re-admits the
//! attempt. A failure attributed to the probe side bisects the probe rows of
//! that partition when the join shape permits; a failure attributed to the
//! build side repartitions the partition pair into two by key hash, under a
//! seed no earlier split of those rows used. Both are bounded by the policy's
//! attempt count, a minimum row count derived from `min_retry_chunk_row_groups`,
//! and a fixed logical partition ceiling. A repartition that leaves the failed
//! side's rows in one child ends the retry, since no further split can shrink
//! it (`repartition_did_not_reduce_partition`). Outputs
//! are appended in partition order and, within a split, left range before
//! right range, so the concatenated result order does not depend on which
//! partitions needed retries. Terminal retry errors carry `retry_action` and
//! `resume_boundary` facts naming why refinement stopped.

use std::sync::Arc;

use query_runtime::metrics::{JoinOperatorMetrics, OperatorMetrics};

use super::{
    BTreeMap, BoundedExecutionAttempt, BoundedJoinSideFrame, BoundedPartitionTargetPolicy, ExecutionContext,
    ExecutionMetrics, GpuDataFrame, JOIN_PARTITION_HASH_SEED, JoinNode, JoinSide, JoinType,
    KeyedHashJoinStrategyOptions, NodeId, PartitionedJoinPartitionOutput, PartitionedJoinRowRange, PartitionedJoinSide,
    QueryError, ResidentGpuFrame, Result, RetryFacts, cudf_query_error, equal_row_ranges, gather_map_fitting_pairs,
    hash_partition_join_side, join_keys_for_side, observe_device_memory_bytes, partition_row_range,
    partitioned_join_reusable_rejected_reason, probe_side, release_bounded_join_side_frame,
    release_partitioned_join_side, replacement_range_count, side_metric, slice_partition_join_side_range, sum_bounds,
    with_partition_side,
};
use crate::exec::{
    bounded::join::hash::RootHashJoinOutputBound,
    retry::{RetryLimits, RetryWork},
};

// Retry subdivision constants are deliberately fixed because they describe the
// deterministic shape of already-admitted partitioned-join work. They add no
// admission policy or report surface. Runtime settings still bound the retry depth;
// these values keep each refinement predictable and independent of memory
// estimates that may have proven too optimistic.
//
// Repartition retry always bisects a failed partition. A fixed fan-out of two
// matches the source-chunk retry shape, limits live retry state, and preserves a
// stable left-to-right output order.
const PARTITIONED_JOIN_RETRY_REPARTITION_COUNT: usize = 2;
// Retry repartitioning stops at the same logical partition ceiling as initial
// partition planning. Keeping this cap fixed prevents runaway repartition trees
// while preserving the established bounded partition-count contract.
const PARTITIONED_JOIN_MAX_LOGICAL_PARTITIONS: usize = 1024;
// `min_retry_chunk_row_groups` is a source-row-group setting. Joins split resident
// row ranges, so this fixed row unit maps that existing setting onto a minimum
// row count without adding another public policy field.
const PARTITIONED_JOIN_MIN_PROBE_ROWS_PER_RETRY_UNIT: usize = 1024;

pub(super) const PARTITIONED_HASH_EQUI_STRATEGY: PartitionedJoinStrategy = PartitionedJoinStrategy {
    strategy_label: "partitioned_hash_equi",
    execution_strategy: "bounded_partitioned_hash_equi_join",
    residual_predicate: false,
};

pub(super) const PARTITIONED_MIXED_KEYED_RESIDUAL_STRATEGY: PartitionedJoinStrategy = PartitionedJoinStrategy {
    strategy_label: "partitioned_mixed_keyed_residual",
    execution_strategy: "bounded_partitioned_mixed_keyed_residual_join",
    residual_predicate: true,
};

// Static labels that bind a partitioned join path to metrics and reports.
#[derive(Clone, Copy)]
pub(super) struct PartitionedJoinStrategy {
    strategy_label: &'static str,
    execution_strategy: &'static str,
    residual_predicate: bool,
}

// Immutable inputs and strategy settings for one partitioned join run.
#[derive(Clone, Copy)]
pub(super) struct PartitionedJoinDriverPlan<'a> {
    pub(super) node_id: NodeId,
    pub(super) node: &'a JoinNode,
    pub(super) strategy: PartitionedJoinStrategy,
    pub(super) strategy_options: KeyedHashJoinStrategyOptions,
    pub(super) partition_count: usize,
    pub(super) partition_target_bytes: u64,
}

// Buffered partition outputs before final concatenation and metric reporting.
pub(super) struct PartitionedJoinBufferedOutput {
    pub(super) outputs: Vec<ResidentGpuFrame>,
    pub(super) original: PartitionedJoinInputStats,
    pub(super) summary: PartitionedJoinOutputSummary,
}

// Original side cardinalities retained after partitioning for join metrics.
#[derive(Clone, Copy)]
pub(super) struct PartitionedJoinInputStats {
    pub(super) left_rows: u64,
    pub(super) left_bytes: u64,
    pub(super) right_rows: u64,
    pub(super) right_bytes: u64,
}

// Accumulates per-partition output costs for the final join metric row.
pub(super) struct PartitionedJoinOutputSummary {
    pub(super) index_bytes: u64,
    pub(super) mixed_size_data_bytes: u64,
    pub(super) output_reservation_bytes: Option<u64>,
    pub(super) output_rows: u64,
    pub(super) output_bytes: u64,
    pub(super) hash_table_build_count: u64,
}

impl Default for PartitionedJoinOutputSummary {
    fn default() -> Self {
        Self {
            index_bytes: 0,
            mixed_size_data_bytes: 0,
            output_reservation_bytes: Some(0),
            output_rows: 0,
            output_bytes: 0,
            hash_table_build_count: 0,
        }
    }
}

/// Retry bounds read once per run from the attempt's `RetryLimits`.
/// `min_probe_rows` is the smallest probe range a split may produce.
#[derive(Clone, Copy)]
struct PartitionedJoinRetryPolicy {
    max_attempts: usize,
    min_probe_rows: usize,
}

/// One probe chunk of a streamed partitioned join, partitioned lazily.
///
/// The chunk starts as a single row range. When hash-partitioning a range
/// fails with a retryable resource error, the range is bisected and both
/// halves are queued in order; the consumer sees the halves as separate
/// partitioned inputs. The queue holds row ranges with their attempt, and a
/// range is sliced only when it is partitioned, so the chunk never owns more
/// than one partitioned copy at a time.
pub(super) struct PartitionedJoinProbeChunk {
    input: BoundedJoinSideFrame,
    pending: RetryWork<(PartitionedJoinRowRange, usize)>,
}

impl PartitionedJoinProbeChunk {
    pub(super) fn new(input: BoundedJoinSideFrame) -> Self {
        let range = PartitionedJoinRowRange { offset: 0, len: input.frame.num_rows() };
        Self { input, pending: RetryWork::new("query_engine.exec.bounded.partitioned_join_probe_retry", [(range, 1)]) }
    }

    pub(super) fn is_drained(&self) -> bool {
        self.pending.is_empty()
    }

    /// Hash-partitions the next queued range and returns it with its row and
    /// byte counts, or `None` once the chunk is drained.
    ///
    /// A retryable failure splits the range; a range at the minimum row count
    /// or past the attempt bound turns the failure into a terminal error with
    /// `resume_boundary=partitioned_join_probe`. A non-retryable error is
    /// returned as is. Any error drains the chunk.
    pub(super) fn next_partitioned(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        plan: PartitionedJoinDriverPlan<'_>,
        keys: &[String],
    ) -> Result<Option<(PartitionedJoinSide, u64, u64)>> {
        let policy = partitioned_join_retry_policy(execution.context());
        let input = &self.input;
        self.pending
            .next(
                execution,
                |execution, &(range, _)| partition_probe_range(execution, plan, keys, input, range),
                |_, (range, attempt), error| {
                    let action = if attempt >= policy.max_attempts {
                        "retry_attempts_exhausted"
                    } else if let Some((first, second)) = split_partitioned_join_row_range(range, policy.min_probe_rows)
                    {
                        return Ok(vec![(first, attempt + 1), (second, attempt + 1)]);
                    } else {
                        "probe_partition_min_rows_reached"
                    };
                    Err(RetryFacts::new()
                        .with_retry_action(action)
                        .with_resume_boundary("partitioned_join_probe")
                        .attach_to_error(error)
                        .with_fact_if_absent("node_id", plan.node_id)
                        .with_fact_if_absent("build_side", plan.node.spec.build_side)
                        .with_fact_if_absent("retry_attempt", attempt)
                        .with_fact_if_absent("max_retry_attempts", policy.max_attempts)
                        .with_fact_if_absent("probe_chunk_rows", range.len)
                        .with_fact_if_absent("probe_chunk_offset", range.offset)
                        .with_fact_if_absent("min_retry_probe_rows", policy.min_probe_rows))
                },
            )
            .transpose()
    }
}

fn partition_probe_range(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    keys: &[String],
    input: &BoundedJoinSideFrame,
    range: PartitionedJoinRowRange,
) -> Result<(PartitionedJoinSide, u64, u64)> {
    let side = probe_side(plan.node.spec.build_side);
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let frame = if range.offset == 0 && range.len == input.frame.num_rows() {
        input.frame.clone()
    } else {
        input.frame.on(overrides).slice(range.offset, range.len).map_err(|error| {
            with_partition_side(
                cudf_query_error(
                    "query_engine.bounded.join.hash_partition_probe_slice",
                    "failed to slice the hash-partition probe retry input",
                    error,
                ),
                side,
                "join_probe_retry_slice",
            )
        })?
    };
    let bytes = observe_device_memory_bytes(&GpuDataFrame::new(frame.clone()), execution.metrics())?;
    let input = BoundedJoinSideFrame { frame, rows: range.len as u64, bytes };
    let partitioned = hash_partition_join_side(
        execution,
        side,
        input,
        keys,
        plan.partition_count,
        JOIN_PARTITION_HASH_SEED,
        overrides,
    )?;
    Ok((partitioned, range.len as u64, bytes))
}

/// One unit of partition work in the retry tree.
///
/// `partition` indexes the partitioned sides currently in scope, which after a
/// repartition are the two-way children of the failed slice;
/// `root_partition` stays the original index for error facts and metrics.
/// `logical_partition_count` is the width the tree would have if every
/// partition had been split as deep as this one, and it bounds further
/// repartitioning. `repartition_depth` counts the repartitions above this
/// slice and selects the hash seed of the next one. `whole_build_partition`
/// names the stored partition while the slice's build range is all of it: a
/// probe split keeps it, and a repartition clears it because the children hold
/// other rows in another order.
#[derive(Clone, Copy)]
struct PartitionedJoinWorkSlice {
    root_partition: usize,
    partition: usize,
    logical_partition_count: usize,
    repartition_depth: u32,
    left: PartitionedJoinRowRange,
    right: PartitionedJoinRowRange,
    whole_build_partition: Option<usize>,
}

impl PartitionedJoinOutputSummary {
    pub(super) fn record_partition_output(&mut self, output: &PartitionedJoinPartitionOutput) {
        self.index_bytes = self.index_bytes.saturating_add(output.index_bytes);
        self.mixed_size_data_bytes = self.mixed_size_data_bytes.saturating_add(output.mixed_size_data_bytes);
        self.output_reservation_bytes = sum_bounds(self.output_reservation_bytes, output.output_reservation_bytes);
        self.output_rows = self.output_rows.saturating_add(output.output_rows);
        self.output_bytes = self.output_bytes.saturating_add(output.output_bytes);
    }

    pub(super) fn observe_concatenated_output(&mut self, output: &ResidentGpuFrame) {
        self.output_bytes = self.output_bytes.max(output.device_bytes());
    }
}

/// Joins two whole resident inputs partition by partition.
///
/// Both inputs are consumed: they are hash-partitioned up front and the
/// unpartitioned frames are dropped by `hash_partition_join_side`, so from
/// then on the partitioned copies are the only resident inputs. They are
/// released on every exit path, after the last partition or at the first
/// terminal error. Outputs are returned in partition order for the caller to
/// concatenate.
pub(super) fn run_partitioned_join_driver<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    left: BoundedJoinSideFrame,
    right: BoundedJoinSideFrame,
    mut materialize_partition: F,
) -> Result<PartitionedJoinBufferedOutput>
where
    F: FnMut(
        &mut BoundedExecutionAttempt<'_>,
        NodeId,
        &JoinNode,
        BoundedJoinSideFrame,
        BoundedJoinSideFrame,
        Option<usize>,
    ) -> Result<PartitionedJoinPairResult>,
{
    let original = PartitionedJoinInputStats {
        left_rows: left.rows,
        left_bytes: left.bytes,
        right_rows: right.rows,
        right_bytes: right.bytes,
    };
    record_partitioned_join_selection(plan, original, execution.metrics());
    let partitioned = partition_join_sides(execution, plan, left, right)?;
    let left_partitioned_bytes = partitioned.left.device_bytes();
    let right_partitioned_bytes = partitioned.right.device_bytes();
    record_partitioned_join_sides(plan, left_partitioned_bytes, right_partitioned_bytes, execution.metrics());

    let mut outputs = Vec::with_capacity(plan.partition_count);
    let mut summary = PartitionedJoinOutputSummary::default();
    let PartitionedJoinSides { left: left_partitioned, right: right_partitioned } = partitioned;
    for partition in 0..plan.partition_count {
        match materialize_partitioned_join_partition_with_retry(
            execution,
            plan,
            &left_partitioned,
            &right_partitioned,
            partition,
            &mut materialize_partition,
        ) {
            Ok(partition_outputs) => {
                for output in partition_outputs {
                    summary.record_partition_output(&output);
                    outputs.push(output.frame);
                }
            },
            Err(error) => {
                release_partitioned_join_side(left_partitioned);
                release_partitioned_join_side(right_partitioned);
                return Err(error);
            },
        }
    }
    release_partitioned_join_side(left_partitioned);
    release_partitioned_join_side(right_partitioned);
    Ok(PartitionedJoinBufferedOutput { outputs, original, summary })
}

/// Joins partition `partition` of both sides to the end and returns one output per leaf of its
/// retry tree, in order. See [`PartitionedJoinPartitionCursor`].
pub(super) fn materialize_partitioned_join_partition_with_retry<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    left_partitioned: &PartitionedJoinSide,
    right_partitioned: &PartitionedJoinSide,
    partition: usize,
    materialize_partition: &mut F,
) -> Result<Vec<PartitionedJoinPartitionOutput>>
where
    F: FnMut(
        &mut BoundedExecutionAttempt<'_>,
        NodeId,
        &JoinNode,
        BoundedJoinSideFrame,
        BoundedJoinSideFrame,
        Option<usize>,
    ) -> Result<PartitionedJoinPairResult>,
{
    let mut cursor = PartitionedJoinPartitionCursor::new(plan, left_partitioned, right_partitioned, partition)?;
    let mut outputs = Vec::new();
    while let Some(output) = cursor.next(execution, plan, left_partitioned, right_partitioned, materialize_partition) {
        outputs.push(output?);
    }
    Ok(outputs)
}

/// What a strategy's kernel made of one partition pair.
pub(super) enum PartitionedJoinPairResult {
    /// The joined pair.
    Output(Box<PartitionedJoinPartitionOutput>),
    /// The pair is too large to join in one call (`partitioned_join_replacement_ranges`). Nothing
    /// was joined, and this many ranges of its probe rows replace it.
    Ranges(usize),
}

/// The join of one partition of both sides, one leaf of its retry tree per call.
///
/// The tree starts as the whole partition. Three things refine a slice of it:
///
/// - The kernel counts the slice's matches and returns a range count. Equal ranges of the slice's
///   probe rows replace it. This is not a retry: no gather map was allocated, and the ranges keep
///   the attempt.
/// - The query cap rejects the slice, and `refine_partitioned_join_work` decides.
/// - A repartition replaces the slice by its two children. A repartition that fails on a retryable
///   resource error is reported as `partition_repartition_retry_failed`, so the report
///   distinguishes it from a first failure.
///
/// The kernel's last argument is `Some(partition)` while the slice's build range is the whole
/// stored partition, so a strategy may join it with a hash table over that partition;
/// repartitioned children get `None`.
///
/// The cursor holds row ranges and repartitioned copies, never the partitioned sides or an output.
/// The caller passes the same sides, plan and kernel to every call. An error ends the cursor, and
/// later calls return `None`.
pub(super) struct PartitionedJoinPartitionCursor {
    work: RetryWork<PartitionedJoinUnit>,
    joins_ranges: bool,
}

impl PartitionedJoinPartitionCursor {
    pub(super) fn new(
        plan: PartitionedJoinDriverPlan<'_>,
        left_partitioned: &PartitionedJoinSide,
        right_partitioned: &PartitionedJoinSide,
        partition: usize,
    ) -> Result<Self> {
        let work = PartitionedJoinWorkSlice {
            root_partition: partition,
            partition,
            logical_partition_count: plan.partition_count,
            repartition_depth: 0,
            left: partition_row_range(left_partitioned, partition)?,
            right: partition_row_range(right_partitioned, partition)?,
            whole_build_partition: Some(partition),
        };
        let units = [PartitionedJoinUnit::Join { work, attempt: 1, sides: None }];
        Ok(Self {
            work: RetryWork::new("query_engine.exec.bounded.partitioned_join_retry", units),
            joins_ranges: false,
        })
    }

    /// Whether probe row ranges replaced a slice of the partition because its join did not fit.
    pub(super) fn joins_ranges(&self) -> bool {
        self.joins_ranges
    }

    /// Joins the next leaf. `None` once the partition is joined.
    pub(super) fn next<F>(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        plan: PartitionedJoinDriverPlan<'_>,
        left_partitioned: &PartitionedJoinSide,
        right_partitioned: &PartitionedJoinSide,
        materialize_partition: &mut F,
    ) -> Option<Result<PartitionedJoinPartitionOutput>>
    where
        F: FnMut(
            &mut BoundedExecutionAttempt<'_>,
            NodeId,
            &JoinNode,
            BoundedJoinSideFrame,
            BoundedJoinSideFrame,
            Option<usize>,
        ) -> Result<PartitionedJoinPairResult>,
    {
        let policy = partitioned_join_retry_policy(execution.context());
        let mut run = |execution: &mut BoundedExecutionAttempt<'_>, unit: &PartitionedJoinUnit| {
            run_partitioned_join_unit(
                execution,
                plan,
                left_partitioned,
                right_partitioned,
                unit,
                policy,
                materialize_partition,
            )
        };
        let mut shrink = |_: &mut BoundedExecutionAttempt<'_>, unit: PartitionedJoinUnit, error: QueryError| match unit
        {
            PartitionedJoinUnit::Join { work, attempt, sides } => {
                refine_partitioned_join_work(plan, work, attempt, sides, policy, error)
            },
            PartitionedJoinUnit::Repartition { work, attempt, .. } => Err(attach_partitioned_join_retry_error(
                error,
                plan,
                work,
                attempt,
                policy,
                "partition_repartition_retry_failed",
            )),
        };
        loop {
            match self.work.next(execution, &mut run, &mut shrink)? {
                Ok(PartitionedJoinStep::Output(output)) => return Some(Ok(*output)),
                Ok(PartitionedJoinStep::Ranges(ranges)) => {
                    self.joins_ranges = true;
                    self.work.push_front(ranges);
                },
                Ok(PartitionedJoinStep::Children(children)) => self.work.push_front(children),
                Ok(PartitionedJoinStep::Unreduced(error)) => {
                    self.work.clear();
                    return Some(Err(*error));
                },
                Err(error) => return Some(Err(error)),
            }
        }
    }
}

/// Runs one unit: joins its slice, or repartitions it.
fn run_partitioned_join_unit<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    left_partitioned: &PartitionedJoinSide,
    right_partitioned: &PartitionedJoinSide,
    unit: &PartitionedJoinUnit,
    policy: PartitionedJoinRetryPolicy,
    materialize_partition: &mut F,
) -> Result<PartitionedJoinStep>
where
    F: FnMut(
        &mut BoundedExecutionAttempt<'_>,
        NodeId,
        &JoinNode,
        BoundedJoinSideFrame,
        BoundedJoinSideFrame,
        Option<usize>,
    ) -> Result<PartitionedJoinPairResult>,
{
    let (left, right) = unit.sides(left_partitioned, right_partitioned);
    match *unit {
        PartitionedJoinUnit::Join { work, attempt, ref sides } => {
            match materialize_partitioned_join_work_once(execution, plan, left, right, work, materialize_partition)? {
                PartitionedJoinPairResult::Output(output) => Ok(PartitionedJoinStep::Output(output)),
                PartitionedJoinPairResult::Ranges(count) => {
                    let ranges = cut_partitioned_join_probe_work(plan.node, work, count)
                        .map(|work| PartitionedJoinUnit::Join { work, attempt, sides: sides.clone() })
                        .collect();
                    Ok(PartitionedJoinStep::Ranges(ranges))
                },
            }
        },
        PartitionedJoinUnit::Repartition { work, attempt, ref cause, .. } => {
            let repartitioned = Arc::new(repartition_partitioned_join_work(execution, plan, left, right, work)?);
            let children = (0..PARTITIONED_JOIN_RETRY_REPARTITION_COUNT)
                .map(|partition| {
                    repartitioned_join_child_work(work, &repartitioned.left, &repartitioned.right, partition)
                })
                .collect::<Result<Vec<_>>>()?;
            if let Some((side, rows)) = unreduced_repartition_side(work, &children, cause) {
                let error = attach_partitioned_join_retry_error(
                    (**cause).clone(),
                    plan,
                    work,
                    attempt,
                    policy,
                    "repartition_did_not_reduce_partition",
                )
                .with_fact_if_absent("unreduced_partition_side", side)
                .with_fact_if_absent("unreduced_partition_rows", rows)
                .with_fact_if_absent("device_budget_bytes", execution.context().device_budget_bytes());
                return Ok(PartitionedJoinStep::Unreduced(Box::new(error)));
            }
            let units = children
                .into_iter()
                .map(|work| PartitionedJoinUnit::Join { work, attempt, sides: Some(Arc::clone(&repartitioned)) })
                .collect();
            Ok(PartitionedJoinStep::Children(units))
        },
    }
}

/// One unit of the partition retry tree: a join of a work slice, or a two-way repartition of a
/// failed slice. `sides` holds the repartitioned copy the slice indexes; `None` means the
/// partitioned sides of the whole join. A repartitioned copy is released with the last unit
/// that holds it. `cause` is the failure the repartition answers; it is returned when the
/// repartition cannot shrink the side that failed.
enum PartitionedJoinUnit {
    Join {
        work: PartitionedJoinWorkSlice,
        attempt: usize,
        sides: Option<Arc<PartitionedJoinSides>>,
    },
    Repartition {
        work: PartitionedJoinWorkSlice,
        attempt: usize,
        sides: Option<Arc<PartitionedJoinSides>>,
        cause: Box<QueryError>,
    },
}

impl PartitionedJoinUnit {
    fn sides<'s>(
        &'s self,
        left: &'s PartitionedJoinSide,
        right: &'s PartitionedJoinSide,
    ) -> (&'s PartitionedJoinSide, &'s PartitionedJoinSide) {
        let (Self::Join { sides, .. } | Self::Repartition { sides, .. }) = self;
        sides.as_deref().map_or((left, right), |sides| (&sides.left, &sides.right))
    }
}

/// What a partition unit produced: a joined slice, the probe row ranges that replace a slice too
/// large for one join, the two children of a repartition, or the terminal error of a repartition
/// that left the failed side whole.
///
/// A repartition runs as a unit of its own, after the retry wait that followed the failure,
/// so its second resident copy is allocated once memory has been returned. Its children
/// replace it in the same retry work without counting another shrink, and a failed child ends
/// the work with its own facts, counted once.
enum PartitionedJoinStep {
    Output(Box<PartitionedJoinPartitionOutput>),
    Ranges(Vec<PartitionedJoinUnit>),
    Children(Vec<PartitionedJoinUnit>),
    Unreduced(Box<QueryError>),
}

/// Chooses the refinement after `work` failed with a retryable resource error.
///
/// In order: the attempt bound ends the retry; a probe-side failure on a
/// shape whose probe rows are independent bisects the probe range; any other
/// failure repartitions the pair two ways while the logical ceiling and the
/// minimum row count allow; otherwise the original error is returned with a
/// `retry_action` naming the exhausted option.
fn refine_partitioned_join_work(
    plan: PartitionedJoinDriverPlan<'_>,
    work: PartitionedJoinWorkSlice,
    attempt: usize,
    sides: Option<Arc<PartitionedJoinSides>>,
    policy: PartitionedJoinRetryPolicy,
    error: QueryError,
) -> Result<Vec<PartitionedJoinUnit>> {
    if attempt >= policy.max_attempts {
        return Err(attach_partitioned_join_retry_error(
            error,
            plan,
            work,
            attempt,
            policy,
            "retry_attempts_exhausted",
        ));
    }

    if !partitioned_join_retry_failure_requires_repartition(plan.node, &error)
        && partitioned_join_probe_split_supported(plan.node)
        && let Some((left_work, right_work)) = split_partitioned_join_probe_work(plan.node, work, policy.min_probe_rows)
    {
        let attempt = attempt + 1;
        return Ok(vec![
            PartitionedJoinUnit::Join { work: left_work, attempt, sides: sides.clone() },
            PartitionedJoinUnit::Join { work: right_work, attempt, sides },
        ]);
    }

    if can_repartition_partitioned_join_work(work) {
        return Ok(vec![PartitionedJoinUnit::Repartition {
            work,
            attempt: attempt + 1,
            sides,
            cause: Box::new(error),
        }]);
    }

    let retry_action = if partitioned_join_probe_split_supported(plan.node) {
        "fail_min_join_partition"
    } else {
        "join_probe_split_unsupported"
    };
    Err(attach_partitioned_join_retry_error(error, plan, work, attempt, policy, retry_action))
}

/// Hash seed of the repartition below `repartition_depth` earlier ones.
///
/// The rows of one partition agree on their hash modulo the count that split them. A two-way split
/// under the same seed takes those same hashes modulo two, so when the count was even every row
/// lands in one child. Each depth of the retry tree therefore hashes with a seed of its own, one
/// past the seed above it, starting after the seed of the join's first split.
const fn repartition_hash_seed(repartition_depth: u32) -> u32 {
    JOIN_PARTITION_HASH_SEED.wrapping_add(repartition_depth).wrapping_add(1)
}

/// The side a repartition was meant to shrink and did not, with its rows: the failed side when
/// the cause names one, otherwise the larger side when one child received every row of both. Such
/// a partition holds rows no seed separates, in practice one key value, so the retry ends.
fn unreduced_repartition_side(
    parent: PartitionedJoinWorkSlice,
    children: &[PartitionedJoinWorkSlice],
    cause: &QueryError,
) -> Option<(JoinSide, usize)> {
    let rows = |work: &PartitionedJoinWorkSlice, side: JoinSide| match side {
        JoinSide::Left => work.left.len,
        JoinSide::Right => work.right.len,
    };
    let holds_all = |child: &PartitionedJoinWorkSlice, side: JoinSide| rows(child, side) >= rows(&parent, side);
    let side = match cause.context().boundary.and_then(|boundary| boundary.side) {
        Some(side) => children.iter().any(|child| holds_all(child, side)).then_some(side),
        None => children
            .iter()
            .any(|child| holds_all(child, JoinSide::Left) && holds_all(child, JoinSide::Right))
            .then_some(if parent.left.len >= parent.right.len { JoinSide::Left } else { JoinSide::Right }),
    }?;
    Some((side, rows(&parent, side)))
}

/// Splits the pair of `work` two ways by key hash, both sides under the seed of the slice's depth.
fn repartition_partitioned_join_work(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    left_partitioned: &PartitionedJoinSide,
    right_partitioned: &PartitionedJoinSide,
    work: PartitionedJoinWorkSlice,
) -> Result<PartitionedJoinSides> {
    let seed = repartition_hash_seed(work.repartition_depth);
    let left = slice_partition_join_side_range(execution, JoinSide::Left, left_partitioned, work.partition, work.left)?;
    let right = match slice_partition_join_side_range(
        execution,
        JoinSide::Right,
        right_partitioned,
        work.partition,
        work.right,
    ) {
        Ok(right) => right,
        Err(error) => {
            release_bounded_join_side_frame(left);
            return Err(error);
        },
    };
    let left_keys = join_keys_for_side(plan.node, JoinSide::Left);
    let right_keys = join_keys_for_side(plan.node, JoinSide::Right);
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let left_partitioned = match hash_partition_join_side(
        execution,
        JoinSide::Left,
        left,
        &left_keys,
        PARTITIONED_JOIN_RETRY_REPARTITION_COUNT,
        seed,
        overrides,
    ) {
        Ok(partitioned) => partitioned,
        Err(error) => {
            release_bounded_join_side_frame(right);
            return Err(error);
        },
    };
    let right_partitioned = match hash_partition_join_side(
        execution,
        JoinSide::Right,
        right,
        &right_keys,
        PARTITIONED_JOIN_RETRY_REPARTITION_COUNT,
        seed,
        overrides,
    ) {
        Ok(partitioned) => partitioned,
        Err(error) => {
            release_partitioned_join_side(left_partitioned);
            return Err(error);
        },
    };
    Ok(PartitionedJoinSides { left: left_partitioned, right: right_partitioned })
}

fn materialize_partitioned_join_work_once<F>(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    left_partitioned: &PartitionedJoinSide,
    right_partitioned: &PartitionedJoinSide,
    work: PartitionedJoinWorkSlice,
    materialize_partition: &mut F,
) -> Result<PartitionedJoinPairResult>
where
    F: FnMut(
        &mut BoundedExecutionAttempt<'_>,
        NodeId,
        &JoinNode,
        BoundedJoinSideFrame,
        BoundedJoinSideFrame,
        Option<usize>,
    ) -> Result<PartitionedJoinPairResult>,
{
    let left_part =
        slice_partition_join_side_range(execution, JoinSide::Left, left_partitioned, work.partition, work.left)?;
    let right_part = match slice_partition_join_side_range(
        execution,
        JoinSide::Right,
        right_partitioned,
        work.partition,
        work.right,
    ) {
        Ok(partition) => partition,
        Err(error) => {
            release_bounded_join_side_frame(left_part);
            return Err(error);
        },
    };
    materialize_partition(execution, plan.node_id, plan.node, left_part, right_part, work.whole_build_partition)
        .map_err(|error| {
            error
                .with_fact_if_absent("partition", work.root_partition)
                .with_fact_if_absent("logical_partition_count", work.logical_partition_count)
        })
}

fn partitioned_join_retry_policy(context: &ExecutionContext) -> PartitionedJoinRetryPolicy {
    let RetryLimits { max_attempts, min_split_row_groups } = RetryLimits::of(context);
    PartitionedJoinRetryPolicy {
        max_attempts,
        min_probe_rows: min_split_row_groups.saturating_mul(PARTITIONED_JOIN_MIN_PROBE_ROWS_PER_RETRY_UNIT),
    }
}

/// Shapes whose probe rows can be joined in two halves with the same result:
/// each probe row's output depends only on the build partition. A left-built
/// outer join or a full join would emit its unmatched build rows once per
/// half.
fn partitioned_join_probe_split_supported(node: &JoinNode) -> bool {
    matches!(node.spec.join_type, JoinType::Inner)
        || (node.spec.build_side == JoinSide::Right
            && matches!(node.spec.join_type, JoinType::Left | JoinType::LeftSemi | JoinType::LeftAnti { .. }))
}

/// How many probe row ranges replace a pair of `probe_rows` probe rows with `pairs` matches, or
/// `None` when the pair is joined in one call.
///
/// A pair fits when its two gather maps fit the map target of the reusable hash join and what
/// libcudf allows one map, and its output, by `output_bound`, fits the output target of a
/// partitioned join.
/// Without an output bound only the maps count. A shape that emits unmatched build rows is never
/// cut, and neither is a single probe row.
pub(super) fn partitioned_join_replacement_ranges(
    execution: &BoundedExecutionAttempt<'_>,
    node: &JoinNode,
    output_bound: &RootHashJoinOutputBound,
    probe_rows: usize,
    pairs: usize,
) -> Result<Option<usize>> {
    if !partitioned_join_probe_split_supported(node) {
        return Ok(None);
    }
    let pairs = pairs as u64;
    let policy = BoundedPartitionTargetPolicy::default();
    let map_target_bytes = policy.reusable_hash_join_gather_map_target_bytes(execution.device_budget_bytes());
    let mut fitting_pairs = gather_map_fitting_pairs(map_target_bytes);
    // The bound of more rows than one column holds is unknown, so it is read for at most the pairs
    // whose maps fit.
    let bounded_pairs = pairs.min(fitting_pairs);
    let target_bytes = policy.partitioned_join_output_target_bytes(execution.device_budget_bytes());
    if let Some(bytes) = output_bound.bytes(bounded_pairs)?
        && bytes > target_bytes
    {
        // The quotient is below `bounded_pairs`, so it fits `u64`.
        fitting_pairs = (u128::from(target_bytes) * u128::from(bounded_pairs) / u128::from(bytes)) as u64;
    }
    Ok(replacement_range_count(pairs, fitting_pairs, probe_rows))
}

/// The `count` slices that replace `work`: equal ranges of its probe rows, in order, each against
/// the build range of `work`.
fn cut_partitioned_join_probe_work(
    node: &JoinNode,
    work: PartitionedJoinWorkSlice,
    count: usize,
) -> impl Iterator<Item = PartitionedJoinWorkSlice> {
    let probe = probe_side(node.spec.build_side);
    let range = match probe {
        JoinSide::Left => work.left,
        JoinSide::Right => work.right,
    };
    equal_row_ranges(range.offset..range.offset + range.len, count).map(move |rows| {
        let range = PartitionedJoinRowRange { offset: rows.start, len: rows.len() };
        match probe {
            JoinSide::Left => PartitionedJoinWorkSlice { left: range, ..work },
            JoinSide::Right => PartitionedJoinWorkSlice { right: range, ..work },
        }
    })
}

/// A failure in the build side's working set needs smaller partitions; a
/// probe-side failure can split the probe rows instead.
fn partitioned_join_retry_failure_requires_repartition(node: &JoinNode, error: &QueryError) -> bool {
    error.context().boundary.is_some_and(|boundary| boundary.side == Some(node.spec.build_side))
}

fn split_partitioned_join_probe_work(
    node: &JoinNode,
    work: PartitionedJoinWorkSlice,
    min_probe_rows: usize,
) -> Option<(PartitionedJoinWorkSlice, PartitionedJoinWorkSlice)> {
    let probe = probe_side(node.spec.build_side);
    let probe_range = match probe {
        JoinSide::Left => work.left,
        JoinSide::Right => work.right,
    };
    let (left_probe, right_probe) = split_partitioned_join_row_range(probe_range, min_probe_rows)?;
    let mut left_work = work;
    let mut right_work = work;
    match probe {
        JoinSide::Left => {
            left_work.left = left_probe;
            right_work.left = right_probe;
        },
        JoinSide::Right => {
            left_work.right = left_probe;
            right_work.right = right_probe;
        },
    }
    Some((left_work, right_work))
}

fn split_partitioned_join_row_range(
    range: PartitionedJoinRowRange,
    min_probe_rows: usize,
) -> Option<(PartitionedJoinRowRange, PartitionedJoinRowRange)> {
    if range.len <= min_probe_rows {
        return None;
    }
    let left_len = range.len / 2;
    let right_len = range.len.saturating_sub(left_len);
    if left_len == 0 || right_len == 0 {
        return None;
    }

    Some((
        PartitionedJoinRowRange { offset: range.offset, len: left_len },
        PartitionedJoinRowRange { offset: range.offset.saturating_add(left_len), len: right_len },
    ))
}

/// A slice with at most one row on each side cannot be split by hash, and the
/// logical ceiling stops the tree where initial planning would have stopped.
fn can_repartition_partitioned_join_work(work: PartitionedJoinWorkSlice) -> bool {
    work.logical_partition_count < PARTITIONED_JOIN_MAX_LOGICAL_PARTITIONS && (work.left.len > 1 || work.right.len > 1)
}

fn repartitioned_join_child_work(
    parent: PartitionedJoinWorkSlice,
    left: &PartitionedJoinSide,
    right: &PartitionedJoinSide,
    partition: usize,
) -> Result<PartitionedJoinWorkSlice> {
    Ok(PartitionedJoinWorkSlice {
        root_partition: parent.root_partition,
        partition,
        logical_partition_count: parent
            .logical_partition_count
            .saturating_mul(PARTITIONED_JOIN_RETRY_REPARTITION_COUNT)
            .min(PARTITIONED_JOIN_MAX_LOGICAL_PARTITIONS),
        repartition_depth: parent.repartition_depth.saturating_add(1),
        left: partition_row_range(left, partition)?,
        right: partition_row_range(right, partition)?,
        whole_build_partition: None,
    })
}

/// Only the action and the resume boundary are typed retry facts; the plan,
/// slice and policy values are attached as plain facts by
/// `attach_partitioned_join_retry_error`.
fn partitioned_join_retry_facts(
    _plan: PartitionedJoinDriverPlan<'_>,
    _work: PartitionedJoinWorkSlice,
    _attempt: usize,
    _policy: PartitionedJoinRetryPolicy,
    retry_action: &'static str,
) -> RetryFacts {
    RetryFacts::new().with_retry_action(retry_action).with_resume_boundary("partitioned_join")
}

fn attach_partitioned_join_retry_error(
    error: QueryError,
    plan: PartitionedJoinDriverPlan<'_>,
    work: PartitionedJoinWorkSlice,
    attempt: usize,
    policy: PartitionedJoinRetryPolicy,
    retry_action: &'static str,
) -> QueryError {
    partitioned_join_retry_facts(plan, work, attempt, policy, retry_action)
        .attach_to_error(error)
        .with_fact_if_absent("partition", work.root_partition)
        .with_fact_if_absent("join_type", &plan.node.spec.join_type)
        .with_fact_if_absent("build_side", plan.node.spec.build_side)
        .with_fact_if_absent("retry_attempt", attempt)
        .with_fact_if_absent("max_retry_attempts", policy.max_attempts)
        .with_fact_if_absent("logical_partition_count", work.logical_partition_count)
        .with_fact_if_absent("left_partition_rows", work.left.len)
        .with_fact_if_absent("right_partition_rows", work.right.len)
        .with_fact_if_absent("min_retry_probe_rows", policy.min_probe_rows)
}

/// Hash-partitions both inputs by their keys with the plan's partition count.
/// Either both partitioned sides are returned or neither is retained.
pub(super) fn partition_join_sides(
    execution: &mut BoundedExecutionAttempt<'_>,
    plan: PartitionedJoinDriverPlan<'_>,
    left: BoundedJoinSideFrame,
    right: BoundedJoinSideFrame,
) -> Result<PartitionedJoinSides> {
    let left_keys = join_keys_for_side(plan.node, JoinSide::Left);
    let right_keys = join_keys_for_side(plan.node, JoinSide::Right);
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let left_partitioned = hash_partition_join_side(
        execution,
        JoinSide::Left,
        left,
        &left_keys,
        plan.partition_count,
        JOIN_PARTITION_HASH_SEED,
        overrides,
    )?;
    let right_partitioned = match hash_partition_join_side(
        execution,
        JoinSide::Right,
        right,
        &right_keys,
        plan.partition_count,
        JOIN_PARTITION_HASH_SEED,
        overrides,
    ) {
        Ok(partitioned) => partitioned,
        Err(error) => {
            release_partitioned_join_side(left_partitioned);
            return Err(error);
        },
    };
    Ok(PartitionedJoinSides { left: left_partitioned, right: right_partitioned })
}

// Owns both partitioned sides so error paths can release them together.
pub(super) struct PartitionedJoinSides {
    pub(super) left: PartitionedJoinSide,
    pub(super) right: PartitionedJoinSide,
}

/// Records the strategy decision row before any partition work. The keys
/// mirror the reusable hash join's row so reports compare the two;
/// `probe_reuse_count` is always 1 because the build input serves this one
/// join node, and `reusable_hash_join_rejected_reason` says why the planner
/// did not pick the reusable strategy. Whether a partition's hash table served
/// several probe pieces shows in the operator row's build count instead.
pub(super) fn record_partitioned_join_selection(
    plan: PartitionedJoinDriverPlan<'_>,
    original: PartitionedJoinInputStats,
    metrics: &ExecutionMetrics,
) {
    metrics.record_join_strategy_decision(
        plan.node_id,
        &BTreeMap::from([
            ("join_strategy", plan.strategy.strategy_label.to_string()),
            ("join_type", plan.node.spec.join_type.to_string()),
            ("build_side", plan.node.spec.build_side.to_string()),
            ("key_count", plan.node.spec.keys.len().to_string()),
            (
                "observed_build_rows",
                side_metric(plan.node.spec.build_side, original.left_rows, original.right_rows).to_string(),
            ),
            (
                "build_side_bytes",
                side_metric(plan.node.spec.build_side, original.left_bytes, original.right_bytes).to_string(),
            ),
            (
                "probe_side_bytes",
                side_metric(probe_side(plan.node.spec.build_side), original.left_bytes, original.right_bytes)
                    .to_string(),
            ),
            ("probe_reuse_count", "1".to_string()),
            (
                "reusable_hash_join_rejected_reason",
                partitioned_join_reusable_rejected_reason(
                    side_metric(plan.node.spec.build_side, original.left_rows, original.right_rows),
                    side_metric(plan.node.spec.build_side, original.left_bytes, original.right_bytes),
                    side_metric(probe_side(plan.node.spec.build_side), original.left_bytes, original.right_bytes),
                    plan.strategy_options,
                )
                .to_string(),
            ),
            ("partition_count", plan.partition_count.to_string()),
            ("partition_target_bytes", plan.partition_target_bytes.to_string()),
        ]),
    );
}

pub(super) fn record_partitioned_join_sides(
    plan: PartitionedJoinDriverPlan<'_>,
    left_partitioned_bytes: u64,
    right_partitioned_bytes: u64,
    metrics: &ExecutionMetrics,
) {
    metrics.record_join_strategy_decision(
        plan.node_id,
        &BTreeMap::from([
            ("join_strategy", plan.strategy.strategy_label.to_string()),
            ("partition_count", plan.partition_count.to_string()),
            ("partition_target_bytes", plan.partition_target_bytes.to_string()),
            ("build_partition_batch_count", plan.partition_count.to_string()),
            ("probe_partition_batch_count", plan.partition_count.to_string()),
            (
                "build_partitioned_bytes",
                side_metric(plan.node.spec.build_side, left_partitioned_bytes, right_partitioned_bytes).to_string(),
            ),
            (
                "probe_partitioned_bytes",
                side_metric(probe_side(plan.node.spec.build_side), left_partitioned_bytes, right_partitioned_bytes)
                    .to_string(),
            ),
        ]),
    );
}

pub(super) fn record_partitioned_join_operator_metrics(
    plan: PartitionedJoinDriverPlan<'_>,
    original: PartitionedJoinInputStats,
    summary: &PartitionedJoinOutputSummary,
    metrics: &ExecutionMetrics,
) {
    metrics.record_operator_metrics(OperatorMetrics::join(
        plan.node_id,
        JoinOperatorMetrics {
            query_id: None,
            join_type: plan.node.spec.join_type.to_string(),
            execution_strategy: plan.strategy.execution_strategy.to_string(),
            key_count: plan.node.spec.keys.len(),
            residual_predicate: plan.strategy.residual_predicate,
            null_equality: plan.node.spec.null_equality.to_string(),
            build_side: plan.node.spec.build_side.to_string(),
            probe_side: probe_side(plan.node.spec.build_side).to_string(),
            build_rows: side_metric(plan.node.spec.build_side, original.left_rows, original.right_rows),
            build_bytes: side_metric(plan.node.spec.build_side, original.left_bytes, original.right_bytes),
            probe_rows: side_metric(probe_side(plan.node.spec.build_side), original.left_rows, original.right_rows),
            probe_bytes: side_metric(probe_side(plan.node.spec.build_side), original.left_bytes, original.right_bytes),
            hash_table_bytes: 0,
            partition_hash_table_build_count: summary.hash_table_build_count,
            filtered_probe_state_bytes: 0,
            mixed_size_data_bytes: summary.mixed_size_data_bytes,
            gather_map_bytes: summary.index_bytes,
            output_reservation_bytes: summary.output_reservation_bytes,
            output_rows: summary.output_rows,
            output_bytes: summary.output_bytes,
        },
    ));
}

#[cfg(test)]
mod tests {
    use cudf::{CudfErrorDetail, CudfErrorFailureSource, testing::error as cudf_error};
    use query_planning::plan::JoinSpec;

    use super::*;
    use crate::exec::retry::is_retryable_resource_error;

    fn retry_join_node(join_type: JoinType, build_side: JoinSide) -> JoinNode {
        JoinNode {
            inputs: [NodeId::from_index_for_test(1), NodeId::from_index_for_test(2)],
            spec: JoinSpec::new(join_type, Vec::new()).with_build_side(build_side),
        }
    }

    fn retry_work(left_rows: usize, right_rows: usize, logical_partition_count: usize) -> PartitionedJoinWorkSlice {
        PartitionedJoinWorkSlice {
            root_partition: 3,
            partition: 3,
            logical_partition_count,
            repartition_depth: 0,
            left: PartitionedJoinRowRange { offset: 0, len: left_rows },
            right: PartitionedJoinRowRange { offset: 0, len: right_rows },
            whole_build_partition: Some(3),
        }
    }

    /// A hash-partition allocation failure on `side`, converted and decorated
    /// the way the production partition step does it.
    fn partition_failure(failure_source: CudfErrorFailureSource, side: JoinSide) -> QueryError {
        let source = cudf_error::with_ffi_detail_for_test(
            cudf_error::new_with_for_test(cudf::ErrorCode::OutOfMemory, "cudf.test.hash_partition", "synthetic"),
            CudfErrorDetail {
                status: 0,
                failure_source,
                domain_id: 0,
                member_id: 0,
                generation: 0,
                requested_bytes: 4096,
                alignment: 256,
                cuda_error: -1,
                message: "synthetic allocation failure".to_string(),
            },
        );
        with_partition_side(
            cudf_query_error("query_engine.bounded.join.hash_partition", "partition failed", source),
            side,
            "join_hash_partition",
        )
    }

    #[test]
    fn probe_split_splits_left_probe_for_left_join_with_right_build() {
        let node = retry_join_node(JoinType::Left, JoinSide::Right);
        let work = retry_work(9, 4, 8);

        let (left, right) = split_partitioned_join_probe_work(&node, work, 1).expect("left probe should split");

        assert_eq!(left.left.offset, 0);
        assert_eq!(left.left.len, 4);
        assert_eq!(right.left.offset, 4);
        assert_eq!(right.left.len, 5);
        assert_eq!(left.right.offset, 0);
        assert_eq!(left.right.len, 4);
        assert_eq!(right.right.offset, 0);
        assert_eq!(right.right.len, 4);
    }

    #[test]
    fn probe_split_splits_right_probe_for_inner_join_with_left_build() {
        let node = retry_join_node(JoinType::Inner, JoinSide::Left);
        let work = retry_work(4, 10, 8);

        let (left, right) = split_partitioned_join_probe_work(&node, work, 1).expect("right probe should split");

        assert_eq!(left.right.offset, 0);
        assert_eq!(left.right.len, 5);
        assert_eq!(right.right.offset, 5);
        assert_eq!(right.right.len, 5);
        assert_eq!(left.left.len, 4);
        assert_eq!(right.left.len, 4);
    }

    #[test]
    fn probe_split_support_is_limited_to_stateless_probe_preserved_shapes() {
        assert!(partitioned_join_probe_split_supported(&retry_join_node(JoinType::Inner, JoinSide::Left)));
        assert!(partitioned_join_probe_split_supported(&retry_join_node(JoinType::Left, JoinSide::Right)));
        assert!(partitioned_join_probe_split_supported(&retry_join_node(JoinType::LeftSemi, JoinSide::Right)));
        assert!(partitioned_join_probe_split_supported(&retry_join_node(JoinType::LEFT_ANTI, JoinSide::Right)));
        assert!(!partitioned_join_probe_split_supported(&retry_join_node(JoinType::Full, JoinSide::Right)));
        assert!(!partitioned_join_probe_split_supported(&retry_join_node(JoinType::Left, JoinSide::Left)));
    }

    #[test]
    fn build_side_retry_failures_go_to_repartition_before_probe_split() {
        for build_side in [JoinSide::Left, JoinSide::Right] {
            let node = retry_join_node(JoinType::Inner, build_side);
            let build = partition_failure(CudfErrorFailureSource::ReservationLimit, build_side);
            let probe = partition_failure(CudfErrorFailureSource::ReservationLimit, probe_side(build_side));
            assert!(is_retryable_resource_error(&build) && is_retryable_resource_error(&probe));
            assert!(partitioned_join_retry_failure_requires_repartition(&node, &build));
            assert!(!partitioned_join_retry_failure_requires_repartition(&node, &probe));
            // A label naming the build side is diagnostic and decides nothing.
            let labelled = partition_failure(CudfErrorFailureSource::ReservationLimit, probe_side(build_side))
                .with_fact("budget_boundary", "join_partition_left_side");
            assert!(!partitioned_join_retry_failure_requires_repartition(&node, &labelled));
        }
    }

    #[test]
    fn repartition_that_leaves_the_failed_side_whole_is_reported_unreduced() {
        let parent = retry_work(1000, 40, 8);
        let child = |left_rows, right_rows| retry_work(left_rows, right_rows, 16);
        let build = partition_failure(CudfErrorFailureSource::ReservationLimit, JoinSide::Left);
        let probe = partition_failure(CudfErrorFailureSource::ReservationLimit, JoinSide::Right);

        // One key value: every build row lands in one child whatever the seed.
        let skewed = [child(1000, 25), child(0, 15)];
        assert_eq!(unreduced_repartition_side(parent, &skewed, &build), Some((JoinSide::Left, 1000)));
        // The side that failed did shrink, so the children are joined.
        assert_eq!(unreduced_repartition_side(parent, &skewed, &probe), None);
        assert_eq!(unreduced_repartition_side(parent, &[child(520, 40), child(480, 0)], &build), None);

        // A failure that names no side stops only when one child received the whole pair.
        let unsided = QueryError::new(build.code(), build.operation(), "synthetic");
        assert_eq!(unreduced_repartition_side(parent, &skewed, &unsided), None);
        assert_eq!(
            unreduced_repartition_side(parent, &[child(1000, 40), child(0, 0)], &unsided),
            Some((JoinSide::Left, 1000))
        );
    }

    #[test]
    fn terminal_partition_failures_keep_their_side_but_never_retry_locally() {
        for failure_source in [CudfErrorFailureSource::Physical, CudfErrorFailureSource::Unknown] {
            let error = partition_failure(failure_source, JoinSide::Right);
            assert_eq!(error.context().boundary.and_then(|boundary| boundary.side), Some(JoinSide::Right));
            assert!(!is_retryable_resource_error(&error));
        }
    }

    #[test]
    fn retry_repartition_is_bounded_by_logical_partition_cap_and_row_floor() {
        assert!(can_repartition_partitioned_join_work(retry_work(1, 2, 8)));
        assert!(!can_repartition_partitioned_join_work(retry_work(1, 1, 8)));
        assert!(!can_repartition_partitioned_join_work(retry_work(100, 100, PARTITIONED_JOIN_MAX_LOGICAL_PARTITIONS)));
    }
}
