//! One probe chunk of a reusable hash join, probed in row ranges and delivered in slices.
//!
//! The gather maps of a probe hold one entry per match. A probe row can match many build rows, so
//! the maps of a whole chunk are not bounded by the chunk's size. A probe row's output depends only
//! on that row and the build for the join shapes this path serves (inner joins, and left joins
//! built on their right input), so the outputs of the chunk's row ranges, in order, are the output
//! of the chunk.
//!
//! The two-pass probe counts the matches of a range before it allocates the maps. A range whose
//! maps would pass the gather map target, or hold more matches than libcudf allows one map, is
//! replaced by smaller ranges and allocates nothing. The maps of one range are resident at a
//! time: its output is gathered one slice per pull, and the maps and the copy of its rows are
//! freed when its last slice is gathered, before the consumer takes that frame. The probe frame
//! goes with them after the last range, so a chunk whose output is one slice holds only that slice
//! while its consumer works. A chunk that fits is one range over the shared input columns and pays
//! nothing for the boundary.
//!
//! Retry follows `RetryWork`. A range is a unit until a pull is given its first frame: a query-cap
//! rejection of its row copy, of its maps, or of the first row of its output first releases the
//! attempt's read-ahead and moves stored batches to host memory, and probes the same rows again
//! while that frees memory. Then the range is cut in two, at most `max_retry_attempts - 1` times,
//! and never below one row. After the first frame, the maps stay and only the slice being gathered
//! takes fewer rows (`RootHashJoinGatherMaps`), so no delivered row is joined again. Device
//! exhaustion and every other error return unchanged and end the chunk.

use std::{
    ops::Range,
    time::{Duration, Instant},
};

use query_runtime::metrics::{JoinOperatorMetrics, OperatorMetrics};

use super::{
    BoundedExecutionAttempt, BoundedJoinSideFrame, BoundedPartitionTargetPolicy, BoundedRootHashJoinBuildState,
    DataFrame, JoinNode, JoinSide, NodeId, ResidentGpuFrame, Result, RetryFacts, attach_budget_token_failure_facts,
    cudf_query_error, execution_budget_token_for_boundary,
    materialize::{RootHashJoinGatherMaps, RootHashJoinStreamChunkOutput},
    prepare_bounded_join_side_input_from_resident_frame,
    probe::{
        RootHashJoinOutputBound, reusable_hash_join_execution_strategy,
        reusable_hash_join_single_pass_inner_probe_supported, root_hash_join_multi_pass_probe_size,
        root_hash_join_probe_indices, root_hash_join_sides,
    },
    reusable_hash_join_stream_target_output_bytes,
    state::{root_hash_join_slice_admission_bytes, validate_root_hash_join},
    sum_bounds,
};
use crate::exec::retry::{RetryLimits, RetryWork, run_step};

const PROBE_ROWS_RETRY_STAGE: &str = "query_engine.exec.bounded.hash_join_probe_rows_retry";
const OUTPUT_BOUND_STAGE: &str = "query_engine.bounded.join.hash_probe_output_bound";

/// Most ranges that replace one range whose maps do not fit. A range that still does not fit is
/// replaced again when its turn comes, so the ranges listed at once stay few whatever the chunk's
/// matches.
const MAX_REPLACEMENT_RANGES: u64 = 1024;

/// One range of the chunk's probe rows that has no gather maps yet.
#[derive(Clone)]
struct ProbeRows {
    rows: Range<usize>,
    /// Which try of these rows this is, counting query-cap rejections only.
    attempt: usize,
    /// Matches of the rows, when a size pass counted them already.
    pairs: Option<usize>,
}

/// What probing a range gave: its gather maps with the first slice of its output, or the smaller
/// ranges that replace it because its maps would pass the target.
enum ProbedRows {
    Piece(Box<ProbedPiece>),
    Ranges(Vec<ProbeRows>),
}

/// A range that has its gather maps, with the first slice of its output unless it has none.
struct ProbedPiece {
    piece: ProbePiece,
    first_slice: Option<RootHashJoinStreamChunkOutput>,
}

/// A probed row range whose output is being gathered.
struct ProbePiece {
    /// Copy of the range's probe rows, which the maps index. `None` when the range is the whole
    /// chunk and the maps index the chunk's frame.
    rows: Option<DataFrame>,
    maps: RootHashJoinGatherMaps,
    /// Device bytes of the two maps.
    gather_map_bytes: u64,
}

/// Output size of a chunk whose matches are counted: what a frame stream reports before its
/// first frame.
pub(in crate::exec::bounded) struct RootHashJoinProbeChunkOutputHints {
    /// Device bytes the largest slice can need, or `None` without a byte bound.
    pub(in crate::exec::bounded) max_frame_bytes: Option<u64>,
    /// Bound of the whole output.
    pub(in crate::exec::bounded) total_bytes: Option<u64>,
    pub(in crate::exec::bounded) rows: u64,
}

/// One probe chunk and the part of its join output that no pull has taken yet.
///
/// Owns the prepared probe frame, and the gather maps and row copy of the range being delivered;
/// they drop with this value. The build is borrowed on every call, so one build serves many
/// chunks. An error ends the chunk: what it holds is dropped and later pulls return `None`. Join
/// operator metrics are recorded once, when the last output is gathered.
pub(in crate::exec::bounded) struct RootHashJoinProbeChunk {
    probe: Option<BoundedJoinSideFrame>,
    probe_rows: u64,
    probe_bytes: u64,
    output_bound: RootHashJoinOutputBound,
    /// Matches of the whole chunk, counted when the chunk started. `None` for the single-pass
    /// probe, which has no size pass.
    pairs: Option<usize>,
    pending: RetryWork<ProbeRows>,
    piece: Option<ProbePiece>,
    /// Whether a frame was gathered. A chunk without matches still gives one empty frame, so its
    /// output carries the schema.
    gathered_frame: bool,
    /// Time inside this chunk's calls. The consumer's work between two pulls is not in it.
    operator_time: Duration,
    gather_map_bytes: u64,
    output_reservation_bytes: Option<u64>,
    output_bytes: u64,
    output_rows: u64,
}

impl RootHashJoinProbeChunk {
    /// Prepares `input` as the probe side of `build`, reads the output bound and, for the two-pass
    /// probe, counts the chunk's matches. No gather map is allocated before the first pull.
    ///
    /// Consumes `input`; an error drops it. Cancellation is checked first, so a consumer of many
    /// chunks stops between them. The read of the output bound runs again after a query-cap
    /// rejection while the attempt frees memory (`run_step`): its request does not shrink with any
    /// row range.
    pub(in crate::exec::bounded) fn start(
        execution: &mut BoundedExecutionAttempt<'_>,
        node_id: NodeId,
        node: &JoinNode,
        build: &BoundedRootHashJoinBuildState,
        input: ResidentGpuFrame,
    ) -> Result<Self> {
        execution.check_cancellation("query_engine.bounded.join.hash_probe_chunk")?;
        validate_root_hash_join(node)?;
        let started = Instant::now();
        let probe_columns = match build.probe_side {
            JoinSide::Left => &build.left_columns,
            JoinSide::Right => &build.right_columns,
        };
        let probe =
            prepare_bounded_join_side_input_from_resident_frame(execution, input, probe_columns, build.probe_side)?;
        let (left, right) = root_hash_join_sides(build, &probe.frame);
        let output_bound = run_step(execution, OUTPUT_BOUND_STAGE, |execution| {
            RootHashJoinOutputBound::new(execution, node_id, node, left, right)
        })?;
        let pairs = if reusable_hash_join_single_pass_inner_probe_supported(node, build) {
            None
        } else {
            let exec_runtime = execution.context().runtime()?;
            let probe_keys = probe_keys(build);
            Some(root_hash_join_multi_pass_probe_size(node, build, &probe.frame, probe_keys, exec_runtime.exec())?)
        };
        let rows = probe.frame.num_rows();
        Ok(Self {
            probe_rows: probe.rows,
            probe_bytes: probe.bytes,
            probe: Some(probe),
            output_bound,
            pairs,
            pending: RetryWork::new(PROBE_ROWS_RETRY_STAGE, [ProbeRows { rows: 0..rows, attempt: 1, pairs }]),
            piece: None,
            gathered_frame: false,
            operator_time: started.elapsed(),
            gather_map_bytes: 0,
            output_reservation_bytes: Some(0),
            output_bytes: 0,
            output_rows: 0,
        })
    }

    /// The output size of the chunk, when its matches were counted at the start. `None` for the
    /// single-pass probe.
    pub(in crate::exec::bounded) fn output_hints(
        &self,
        execution: &BoundedExecutionAttempt<'_>,
    ) -> Result<Option<RootHashJoinProbeChunkOutputHints>> {
        let Some(pairs) = self.pairs else {
            return Ok(None);
        };
        let rows = pairs as u64;
        let total_bytes = self.output_bound.bytes(rows)?;
        let minimum_bytes = if rows == 0 { Some(0) } else { self.output_bound.bytes(1)? };
        let max_frame_bytes = root_hash_join_slice_admission_bytes(
            rows,
            total_bytes,
            minimum_bytes,
            reusable_hash_join_stream_target_output_bytes(execution),
        );
        Ok(Some(RootHashJoinProbeChunkOutputHints { max_frame_bytes, total_bytes, rows }))
    }

    /// The next output frame of the chunk, or `None` once every row range is delivered.
    ///
    /// `node_id`, `node` and `build` are the ones the chunk started with. A query-cap rejection
    /// that the retry of the module description cannot resolve is returned with
    /// `resume_boundary=hash_join_probe_rows` when it rejected a row range, and unchanged when it
    /// rejected a one-row slice.
    pub(in crate::exec::bounded) fn next_frame(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        node_id: NodeId,
        node: &JoinNode,
        build: &BoundedRootHashJoinBuildState,
    ) -> Option<Result<ResidentGpuFrame>> {
        let started = Instant::now();
        let output = self.next_output(execution, node_id, node, build);
        self.operator_time += started.elapsed();
        match &output {
            // The last frame: the consumer takes it with the probe frame already freed.
            Some(Ok(_)) if self.piece.is_none() && self.pending.is_empty() => {
                self.finish(execution, node_id, node, build);
            },
            Some(Ok(_)) => {},
            Some(Err(_)) => self.end(),
            None => self.finish(execution, node_id, node, build),
        }
        output
    }

    fn next_output(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        node_id: NodeId,
        node: &JoinNode,
        build: &BoundedRootHashJoinBuildState,
    ) -> Option<Result<ResidentGpuFrame>> {
        let slice = loop {
            let probe = self.probe.as_ref()?;
            let Some(piece) = &mut self.piece else {
                match probe_next_rows(execution, node_id, node, build, probe, &self.output_bound, &mut self.pending)? {
                    Ok(ProbedPiece { piece, first_slice }) => {
                        self.gather_map_bytes = self.gather_map_bytes.saturating_add(piece.gather_map_bytes);
                        self.piece = Some(piece);
                        if let Some(slice) = first_slice {
                            break slice;
                        }
                    },
                    Err(error) => return Some(Err(error)),
                }
                continue;
            };
            // A range without output gives a frame only when the chunk has no other: the empty
            // frame that carries the schema.
            if piece.maps.is_gathered() && (self.gathered_frame || !self.pending.is_empty()) {
                self.piece = None;
                continue;
            }
            let exec_runtime = match execution.context().runtime() {
                Ok(runtime) => runtime,
                Err(error) => return Some(Err(error)),
            };
            let (left, right) = root_hash_join_sides(build, piece.rows.as_ref().unwrap_or(&probe.frame));
            match piece.maps.next_slice(execution, node, left, right, &self.output_bound, exec_runtime.exec()) {
                Ok(slice) => break slice,
                Err(error) => return Some(Err(error)),
            }
        };
        if self.piece.as_ref().is_some_and(|piece| piece.maps.is_gathered()) {
            // The range's last slice is gathered: its maps and row copy go before the consumer
            // takes the frame.
            self.piece = None;
        }
        self.gathered_frame = true;
        self.output_reservation_bytes = sum_bounds(self.output_reservation_bytes, slice.output_reservation_bytes);
        self.output_bytes = self.output_bytes.saturating_add(slice.output_bytes);
        self.output_rows = self.output_rows.saturating_add(slice.output_rows);
        Some(Ok(slice.frame))
    }

    /// Drops everything the chunk holds, after an error.
    fn end(&mut self) {
        self.piece = None;
        self.pending.clear();
        self.probe = None;
    }

    /// Records the join operator metrics of the delivered chunk and frees its probe frame.
    fn finish(
        &mut self,
        execution: &BoundedExecutionAttempt<'_>,
        node_id: NodeId,
        node: &JoinNode,
        build: &BoundedRootHashJoinBuildState,
    ) {
        if self.probe.take().is_none() {
            return;
        }
        execution.metrics().add_operator_time(self.operator_time);
        execution.metrics().record_operator_metrics(OperatorMetrics::join(
            node_id,
            JoinOperatorMetrics {
                query_id: None,
                join_type: node.spec.join_type.to_string(),
                execution_strategy: reusable_hash_join_execution_strategy(node, build).to_string(),
                key_count: node.spec.keys.len(),
                residual_predicate: false,
                null_equality: node.spec.null_equality.to_string(),
                build_side: build.build_side.to_string(),
                probe_side: build.probe_side.to_string(),
                build_rows: build.build.rows,
                build_bytes: build.build.bytes,
                probe_rows: self.probe_rows,
                probe_bytes: self.probe_bytes,
                hash_table_bytes: build.hash_table_bytes,
                partition_hash_table_build_count: 0,
                filtered_probe_state_bytes: 0,
                mixed_size_data_bytes: 0,
                gather_map_bytes: self.gather_map_bytes,
                output_reservation_bytes: self.output_reservation_bytes,
                output_rows: self.output_rows,
                output_bytes: self.output_bytes,
            },
        ));
    }
}

fn probe_keys(build: &BoundedRootHashJoinBuildState) -> &[String] {
    match build.probe_side {
        JoinSide::Left => &build.left_keys,
        JoinSide::Right => &build.right_keys,
    }
}

/// Probes pending row ranges until one has its gather maps, and returns it with the first slice of
/// its output, if it has output. `None` once no range is pending.
fn probe_next_rows(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: &BoundedRootHashJoinBuildState,
    probe: &BoundedJoinSideFrame,
    output_bound: &RootHashJoinOutputBound,
    pending: &mut RetryWork<ProbeRows>,
) -> Option<Result<ProbedPiece>> {
    let RetryLimits { max_attempts, .. } = RetryLimits::of(execution.context());
    let map_target_bytes = BoundedPartitionTargetPolicy::default()
        .reusable_hash_join_gather_map_target_bytes(execution.device_budget_bytes());
    loop {
        let probed = pending.next(
            execution,
            |execution, unit| probe_rows(execution, node_id, node, build, probe, output_bound, unit, map_target_bytes),
            |_, ProbeRows { rows, attempt, .. }, error| {
                let action = if attempt >= max_attempts {
                    "retry_attempts_exhausted"
                } else if rows.len() > 1 {
                    let middle = rows.start + rows.len() / 2;
                    return Ok(vec![
                        ProbeRows { rows: rows.start..middle, attempt: attempt + 1, pairs: None },
                        ProbeRows { rows: middle..rows.end, attempt: attempt + 1, pairs: None },
                    ]);
                } else {
                    "hash_join_probe_min_rows_reached"
                };
                Err(RetryFacts::new()
                    .with_retry_action(action)
                    .with_resume_boundary("hash_join_probe_rows")
                    .attach_to_error(error)
                    .with_fact_if_absent("node_id", node_id)
                    .with_fact_if_absent("retry_attempt", attempt)
                    .with_fact_if_absent("max_retry_attempts", max_attempts)
                    .with_fact_if_absent("probe_rows", rows.len())
                    .with_fact_if_absent("probe_row_offset", rows.start))
            },
        )?;
        match probed {
            Ok(ProbedRows::Piece(probed)) => return Some(Ok(*probed)),
            // Not a retry: the size pass allocated no map, and the ranges keep the unit's attempt.
            Ok(ProbedRows::Ranges(ranges)) => pending.push_front(ranges),
            Err(error) => return Some(Err(error)),
        }
    }
}

/// One try of a row range: copies its rows unless it is the whole chunk, counts its matches, and,
/// when its gather maps fit the target, allocates them and gathers the first slice of the output.
/// An error drops what the try allocated.
#[expect(
    clippy::too_many_arguments,
    reason = "bounded execution passes operator-occurrence inputs explicitly beside the attempt state"
)]
fn probe_rows(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: &BoundedRootHashJoinBuildState,
    probe: &BoundedJoinSideFrame,
    output_bound: &RootHashJoinOutputBound,
    unit: &ProbeRows,
    map_target_bytes: u64,
) -> Result<ProbedRows> {
    let rows = if unit.rows.len() == probe.frame.num_rows() {
        None
    } else {
        Some(copy_probe_rows(execution, node_id, &probe.frame, unit.rows.clone())?)
    };
    let frame = rows.as_ref().unwrap_or(&probe.frame);
    let probe_keys = probe_keys(build);
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let pairs = if reusable_hash_join_single_pass_inner_probe_supported(node, build) {
        None
    } else {
        let pairs = match unit.pairs {
            Some(pairs) => pairs,
            None => root_hash_join_multi_pass_probe_size(node, build, frame, probe_keys, overrides)?,
        };
        if let Some(ranges) = ranges_within_map_target(unit, pairs, map_target_bytes) {
            return Ok(ProbedRows::Ranges(ranges));
        }
        Some(pairs)
    };
    let (indices, gather_map_bytes) = root_hash_join_probe_indices(node, build, frame, probe_keys, pairs, overrides)?;
    let output_reservation_bytes = output_bound.bytes(indices.build().len() as u64)?;
    let mut maps = RootHashJoinGatherMaps::new(build, indices, output_reservation_bytes);
    let first_slice = if maps.output_len() == 0 {
        None
    } else {
        let (left, right) = root_hash_join_sides(build, frame);
        Some(maps.next_slice(execution, node, left, right, output_bound, overrides)?)
    };
    Ok(ProbedRows::Piece(Box::new(ProbedPiece { piece: ProbePiece { rows, maps, gather_map_bytes }, first_slice })))
}

/// The ranges that replace `unit` when the two gather maps of its `pairs` matches do not fit:
/// they would take more than `target_bytes`, or hold more matches than libcudf allows one map.
/// The ranges have equal rows, and are as many as bring an average range to half the matches that
/// fit, so a range with twice the average matches per row still fits. `None` when the maps fit,
/// or the unit is one row and cannot be cut.
///
/// The count comes from the matches. Two or more ranges replace a unit, so its rows always get
/// fewer, down to one-row ranges, whatever the target.
fn ranges_within_map_target(unit: &ProbeRows, pairs: usize, target_bytes: u64) -> Option<Vec<ProbeRows>> {
    // The bytes of the largest pair of maps libcudf can hold, and of the pair for one match.
    let largest_bytes = cudf::DataFrameHashJoinPairIndices::reservation_upper_bound_bytes_for_row_bound(usize::MAX);
    let match_bytes = cudf::DataFrameHashJoinPairIndices::reservation_upper_bound_bytes_for_row_bound(1);
    let fitting_pairs = target_bytes.min(largest_bytes as u64) / match_bytes as u64;
    let (pairs, rows) = (pairs as u64, unit.rows.len() as u64);
    if pairs <= fitting_pairs || rows <= 1 {
        return None;
    }
    let count = pairs.div_ceil((fitting_pairs / 2).max(1)).max(2).min(rows).min(MAX_REPLACEMENT_RANGES);
    let (base, longer) = (rows / count, rows % count);
    let mut start = unit.rows.start;
    let ranges = (0..count).map(|index| {
        let end = start + (base + u64::from(index < longer)) as usize;
        let rows = start..end;
        start = end;
        ProbeRows { rows, attempt: unit.attempt, pairs: None }
    });
    Some(ranges.collect())
}

/// Copies rows `rows` of the chunk's probe frame, for the maps of that range to index.
fn copy_probe_rows(
    execution: &BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    probe: &DataFrame,
    rows: Range<usize>,
) -> Result<DataFrame> {
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        "join_probe_rows",
        "query_engine.bounded.join.probe_rows.budget_token",
        "failed to create the hash join probe row range budget token",
    )
    .map_err(|error| error.with_fact_if_absent("node_id", node_id))?;
    probe.on(token.exec()).slice(rows.start, rows.len()).map_err(|error| {
        attach_budget_token_failure_facts(
            cudf_query_error(
                "query_engine.bounded.join.probe_rows",
                "failed to copy a row range of a hash join probe chunk",
                error,
            )
            .with_fact("node_id", node_id)
            .with_fact("probe_rows", rows.len())
            .with_fact("probe_row_offset", rows.start),
            &token,
        )
    })
}

#[cfg(test)]
mod tests;
