//! Joins without equality keys or a residual predicate.
//!
//! `ProjectedCross` runs a `Cross` join and builds either side. `KeylessOuterCross` runs a left join
//! that builds its right side, or a full join, when the join has neither keys nor a residual.
//!
//! A cross join and a keyless left join keep the build side resident and join the probe side frame
//! by frame, as their consumer pulls. The output of a probe row depends only on that row and the
//! build, so the outputs of the probe frames, and of the row ranges of one frame, concatenate into
//! the join result. An output frame holds the product of a row range and the whole build. The range
//! is cut before it runs when the product would pass the rows of one cuDF column or the target of a
//! join output slice, and after a query-cap rejection (`row_ranges`). A build of at most one row
//! gives at most one output row per resident probe row, and the frame starts as one range.
//!
//! The rows of a stream follow the probe frames. With a left build of several rows that order
//! differs from the order of one product over both inputs. No plan reads the order of a join's
//! output.
//!
//! A full join must emit the rows of either side when the other one is empty, so it arrives as a
//! `Prepared` probe state with both side frames fully resident.
//!
//! A cross product maps to cuDF's projected cross join plan, which reports the output row count
//! before it materializes and gathers only the projected columns; this path builds no gather maps.
//! An outer join of this shape equals the cross product unless one side is empty and the other is
//! not (for a left join, only an empty right side). In that case each row of the non-empty side is
//! emitted once, paired with nulls, from two gather maps: an ascending sequence for the preserved
//! side and a constant -1 for the null-supplying side. The shared index materializer in the parent
//! module gathers the output from them.

use std::time::Instant;

use query_planning::backend::BackendCapabilities;
use query_runtime::metrics::{JoinOperatorMetrics, OperatorMetrics};

use super::{
    BoundedCompiledJoinProbeState, BoundedCompiledPreparedJoinBuildState, BoundedExecutionAttempt,
    BoundedJoinSideFrame, CompiledJoinIndices, CompiledJoinMaterializationRequest, ExecutionContext, GpuDataFrame,
    JoinNode, JoinSide, JoinSideOutputBound, JoinStrategy, JoinType, NodeId, QueryError, QueryErrorCode,
    ResidentFrameStreamPayload, ResidentGpuFrame, Result, alias_prepared_build, bounded_invariant_violation,
    compiled_join_input_columns, cudf_query_error, dataframe_cross_join_options, materialize_compiled_indices_output,
    observe_device_memory_bytes, orient_prepared_inputs, prepare_bounded_join_side_input_from_resident_frame,
    probe_side, projected_output_columns_for_retained_sizing, release_bounded_join_side_frame,
    reorder_projected_cross_join_output, reported_join_output_upper_bound_bytes, side_metric, sum_bounds,
};
use crate::{
    exec::{
        bounded::{
            compiled::ResidentFrameStreamSource,
            row_ranges::{RowRangeBoundary, RowRangeCursor, frame_rows},
        },
        retry::run_step,
    },
    rapids_backend::rapids_backend,
};

const CROSS_STRATEGY: &str = "bounded_projected_cross_join";
const OUTER_CROSS_STRATEGY: &str = "bounded_keyless_outer_cross_join";
const OUTPUT_BOUND_STAGE: &str = "query_engine.bounded.join.cross_output_bound";

static CROSS_PROBE_ROWS: RowRangeBoundary = RowRangeBoundary {
    retry_stage: "query_engine.exec.bounded.cross_join_probe_rows_retry",
    min_rows_action: "cross_join_probe_min_rows_reached",
    resume_boundary: "cross_join_probe_rows",
    rows_fact: "cross_join_probe_rows",
    row_offset_fact: "cross_join_probe_row_offset",
    copy_token_boundary: "cross_join_probe_rows",
    copy_token_operation: "query_engine.bounded.join.cross_probe_rows.budget_token",
    copy_token_message: "failed to create the cross join probe row range budget token",
    copy_operation: "query_engine.bounded.join.cross_probe_rows",
    copy_message: "failed to copy a row range of a cross join probe frame",
};

/// Whether the join keeps its build resident and joins the probe frame by frame: a cross join with
/// either build side, and a keyless left join, which builds its right side.
pub(super) fn cross_probe_streams(node: &JoinNode, strategy: JoinStrategy) -> bool {
    match strategy {
        JoinStrategy::ProjectedCross => true,
        JoinStrategy::KeylessOuterCross => node.spec.join_type == JoinType::Left,
        _ => false,
    }
}

/// Build frame and not yet joined probe frames of a cross join.
///
/// Whoever holds this state must either turn it into a payload with
/// `cross_join_frame_stream_probe_to_payload` or release it.
pub(in crate::exec::bounded) struct CrossJoinFrameStreamProbeState {
    build: BoundedCompiledPreparedJoinBuildState,
    build_bound: JoinSideOutputBound,
    inputs: ResidentFrameStreamPayload,
    probe_columns: Vec<String>,
    /// Most rows of one output frame.
    row_limit: u64,
}

impl CrossJoinFrameStreamProbeState {
    pub(super) fn release(self, execution: &mut BoundedExecutionAttempt<'_>) {
        self.inputs.release_all(execution);
        release_bounded_join_side_frame(self.build.input);
    }
}

/// Defers the join of a frame stream: reads the output bound of the build and joins no frame yet.
///
/// On `Err` the inputs and the build frame have been released.
pub(super) fn execute_compiled_cross_join_probe_from_frame_stream(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: BoundedCompiledPreparedJoinBuildState,
    inputs: ResidentFrameStreamPayload,
) -> Result<BoundedCompiledJoinProbeState> {
    let prepared = compiled_join_input_columns(node, build.strategy, probe_side(build.side)).and_then(|columns| {
        output_bound(execution, node_id, node, &build.input.frame, build.side).map(|bound| (columns, bound))
    });
    match prepared {
        Ok((probe_columns, build_bound)) => {
            Ok(BoundedCompiledJoinProbeState::CrossLazyStream(CrossJoinFrameStreamProbeState {
                build,
                build_bound,
                inputs,
                probe_columns,
                row_limit: rapids_backend().max_column_elements(),
            }))
        },
        Err(error) => {
            inputs.release_all(execution);
            release_bounded_join_side_frame(build.input);
            Err(error)
        },
    }
}

/// The lazy output stream of a cross join. `target_bytes` is the output bound a frame may reach
/// when the build has several rows; a consumer that takes one frame passes `None`, because it would
/// concatenate the slices again.
pub(super) fn cross_join_frame_stream_probe_to_payload(
    node_id: NodeId,
    node: &JoinNode,
    probe: CrossJoinFrameStreamProbeState,
    target_bytes: Option<u64>,
) -> ResidentFrameStreamPayload {
    let CrossJoinFrameStreamProbeState { build, build_bound, inputs, probe_columns, row_limit } = probe;
    let build_rows = build.input.rows;
    let output_rows_per_probe_row = if node.spec.join_type == JoinType::Left { build_rows.max(1) } else { build_rows };
    let probe_rows = inputs.num_rows();
    let total_bytes_hint = inputs.total_bytes_hint().map(|bytes| {
        bytes.saturating_mul(output_rows_per_probe_row).saturating_add(build.input.bytes.saturating_mul(probe_rows))
    });
    let max_frame_bytes_hint = if build_rows > 1 { target_bytes } else { inputs.max_frame_bytes_hint() };
    ResidentFrameStreamPayload::from_producer(
        max_frame_bytes_hint,
        total_bytes_hint,
        probe_rows.saturating_mul(output_rows_per_probe_row),
        node.spec.output_projection.len(),
        Box::new(CrossJoinProbeStreamSource {
            node_id,
            node: node.clone(),
            build: Some(build),
            build_bound,
            inputs: Some(inputs),
            probe_columns,
            row_limit,
            target_bytes,
            current: None,
        }),
    )
}

/// The probe frame being joined, with the rows it has not delivered.
struct CrossProbeFrame {
    probe: ResidentGpuFrame,
    output_bound: JoinSideOutputBound,
    rows: RowRangeCursor,
}

/// Producer behind the lazy cross join stream. Each pull joins one row range of the current probe
/// frame with the whole build and yields that product, which belongs to the caller.
///
/// The probe frame is dropped before the consumer takes its last output. The build, the current
/// frame and the unread inputs are released when the input is exhausted, after an error, and
/// again, idempotently, by the payload's `release`.
struct CrossJoinProbeStreamSource {
    node_id: NodeId,
    node: JoinNode,
    build: Option<BoundedCompiledPreparedJoinBuildState>,
    build_bound: JoinSideOutputBound,
    inputs: Option<ResidentFrameStreamPayload>,
    probe_columns: Vec<String>,
    row_limit: u64,
    target_bytes: Option<u64>,
    current: Option<CrossProbeFrame>,
}

impl CrossJoinProbeStreamSource {
    fn next_output(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        loop {
            let Self { node_id, node, build, build_bound, current, .. } = self;
            let build = build.as_ref()?;
            if let Some(CrossProbeFrame { probe, output_bound, rows }) = current {
                let output = rows.next_output(execution, *node_id, |execution, range| {
                    let probe = frame_rows(execution, &CROSS_PROBE_ROWS, *node_id, probe, range)?;
                    join_probe_rows(execution, *node_id, node, build, build_bound, probe, output_bound)
                });
                if rows.is_drained() {
                    *current = None;
                }
                if output.is_some() {
                    return output;
                }
            }
            let input = match self.inputs.as_mut()?.next_frame(execution)? {
                Ok(input) => input,
                Err(error) => return Some(Err(error)),
            };
            match self.start_frame(execution, input) {
                Ok(frame) => self.current = frame,
                Err(error) => return Some(Err(error)),
            }
        }
    }

    /// Prepares `input` as the probe side and cuts its rows into the ranges the output bound
    /// allows. `None` after release.
    fn start_frame(
        &self,
        execution: &mut BoundedExecutionAttempt<'_>,
        input: ResidentGpuFrame,
    ) -> Result<Option<CrossProbeFrame>> {
        execution.check_cancellation("query_engine.bounded.join.cross_probe_chunk")?;
        let Some(build) = &self.build else { return Ok(None) };
        let side = probe_side(build.side);
        let probe = prepare_bounded_join_side_input_from_resident_frame(execution, input, &self.probe_columns, side)?;
        let output_bound = output_bound(execution, self.node_id, &self.node, &probe.frame, side)?;
        let max_rows = cross_join_range_rows(build.input.rows, self.row_limit, self.target_bytes, |output_rows| {
            Ok(sum_bounds(self.build_bound.bytes(output_rows)?, output_bound.bytes(output_rows)?))
        })?;
        let rows = RowRangeCursor::new(&CROSS_PROBE_ROWS, probe.frame.num_rows(), max_rows);
        let probe = ResidentGpuFrame::with_device_bytes(GpuDataFrame::new(probe.frame), probe.bytes);
        Ok(Some(CrossProbeFrame { probe, output_bound, rows }))
    }
}

impl ResidentFrameStreamSource for CrossJoinProbeStreamSource {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        let output = self.next_output(execution);
        if !matches!(output, Some(Ok(_))) {
            self.release(execution);
        }
        output
    }

    fn release(&mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        self.current = None;
        if let Some(input) = self.inputs.take() {
            input.release_all(execution);
        }
        if let Some(build) = self.build.take() {
            release_bounded_join_side_frame(build.input);
        }
    }
}

/// Most probe rows of one output frame, or `None` to start with the whole probe frame.
///
/// A product has `build_rows` output rows per probe row. A range holds the probe rows whose
/// product stays within `row_limit` output rows and, when `output_bytes` bounds that product, whose
/// share of the bound fits `target_bytes`, and at least one row.
fn cross_join_range_rows(
    build_rows: u64,
    row_limit: u64,
    target_bytes: Option<u64>,
    output_bytes: impl FnOnce(u64) -> Result<Option<u64>>,
) -> Result<Option<usize>> {
    if build_rows <= 1 {
        return Ok(None);
    }
    let mut rows = (row_limit / build_rows).max(1);
    if let Some(target) = target_bytes
        && let Some(bytes) = output_bytes(rows.saturating_mul(build_rows))?
        && bytes > target
    {
        // The quotient is below `rows`, so it fits `u64`.
        rows = ((u128::from(target) * u128::from(rows) / u128::from(bytes)) as u64).max(1);
    }
    Ok(Some(usize::try_from(rows).unwrap_or(usize::MAX)))
}

/// What bounds the output bytes `frame` gives as side `side`. The read runs again after a query-cap
/// rejection while the attempt frees memory, because its request does not shrink with a row range.
fn output_bound(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    frame: &cudf::DataFrame,
    side: JoinSide,
) -> Result<JoinSideOutputBound> {
    let columns = projected_output_columns_for_retained_sizing(&node.spec.output_projection, side);
    run_step(execution, OUTPUT_BOUND_STAGE, |execution| {
        JoinSideOutputBound::new(execution, node_id, frame, &columns, side)
    })
}

/// Joins the rows of `probe` with the whole build.
///
/// A left join with an empty build emits each probe row once with nulls. An empty probe frame takes
/// that path too, so every frame of the stream has the same columns.
fn join_probe_rows(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: &BoundedCompiledPreparedJoinBuildState,
    build_bound: &JoinSideOutputBound,
    probe: ResidentGpuFrame,
    probe_bound: &JoinSideOutputBound,
) -> Result<ResidentGpuFrame> {
    let rows = probe.frame.num_rows() as u64;
    let bytes = probe.device_bytes();
    let probe = BoundedJoinSideFrame { frame: probe.frame.into_frame(), rows, bytes };
    let (left, right) =
        orient_prepared_inputs(build.side, alias_prepared_build(&build.input), probe_side(build.side), probe)?;
    let left_join = node.spec.join_type == JoinType::Left;
    if left_join && right.rows == 0 {
        let preserved = PreservedKeylessOuterSide::Left;
        return execute_compiled_keyless_outer_cross_join_from_indices(
            execution, node_id, node, left, right, preserved,
        );
    }
    let output_rows = left.rows.saturating_mul(right.rows);
    let output_bytes = sum_bounds(build_bound.bytes(output_rows)?, probe_bound.bytes(output_rows)?);
    let strategy = if left_join { OUTER_CROSS_STRATEGY } else { CROSS_STRATEGY };
    execute_compiled_projected_cross_join_materialize(execution, node_id, node, left, right, strategy, output_bytes)
}

/// Cross product of two resident sides into the projected output.
///
/// Consumes both frames; they drop when the call returns, on success and on error.
/// `execution_strategy` is the label the join metrics carry. `output_reservation_bytes` is the
/// output bound they report. It is recorded for observation only; the grant is enforced by the query
/// allocator when `materialize` allocates.
fn execute_compiled_projected_cross_join_materialize(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    left: BoundedJoinSideFrame,
    right: BoundedJoinSideFrame,
    execution_strategy: &'static str,
    output_reservation_bytes: Option<u64>,
) -> Result<ResidentGpuFrame> {
    let options = dataframe_cross_join_options(&node.spec.output_projection);
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let timer = Instant::now();
    let plan = left.frame.projected_cross_join_plan(&right.frame, options).map_err(|error| {
        cudf_query_error(
            "query_engine.bounded.join.projected_cross_plan",
            "failed to create compiled bounded projected cross join plan",
            error,
        )
        .with_fact("join_type", &node.spec.join_type)
    })?;
    let expected_output_rows = plan.output_rows() as u64;
    let output = plan.materialize(overrides).map_err(|error| {
        cudf_query_error(
            "query_engine.bounded.join.projected_cross_materialize",
            "failed to materialize compiled bounded projected cross join output",
            error,
        )
        .with_fact("join_type", &node.spec.join_type)
    })?;
    let output = reorder_projected_cross_join_output(output, &node.spec.output_projection)?;
    execution.metrics().add_operator_time(timer.elapsed());
    let output_rows = output.num_rows() as u64;
    debug_assert_eq!(output_rows, expected_output_rows);
    let output_bytes = observe_device_memory_bytes(&GpuDataFrame::new(output.clone()), execution.metrics())?;
    let build_side = node.spec.build_side;
    let probe_side = probe_side(build_side);
    execution.metrics().record_operator_metrics(OperatorMetrics::join(
        node_id,
        JoinOperatorMetrics {
            query_id: None,
            join_type: node.spec.join_type.to_string(),
            execution_strategy: execution_strategy.to_string(),
            key_count: 0,
            residual_predicate: false,
            null_equality: node.spec.null_equality.to_string(),
            build_side: build_side.to_string(),
            probe_side: probe_side.to_string(),
            build_rows: side_metric(build_side, left.rows, right.rows),
            build_bytes: side_metric(build_side, left.bytes, right.bytes),
            probe_rows: side_metric(probe_side, left.rows, right.rows),
            probe_bytes: side_metric(probe_side, left.bytes, right.bytes),
            hash_table_bytes: 0,
            partition_hash_table_build_count: 0,
            filtered_probe_state_bytes: 0,
            mixed_size_data_bytes: 0,
            gather_map_bytes: 0,
            output_reservation_bytes,
            output_rows,
            output_bytes,
        },
    ));
    Ok(ResidentGpuFrame::with_device_bytes(GpuDataFrame::new(output), output_bytes))
}

/// Runs a predicate-free full join, choosing between the cross plan and gather maps.
///
/// The cross plan is used when the product is the whole answer: both sides non-empty, or both
/// empty. Otherwise the non-empty side is emitted with nulls through
/// `execute_compiled_keyless_outer_cross_join_from_indices`. Any other join type is an invariant
/// violation; a left join streams its probe side.
pub(super) fn execute_compiled_keyless_full_cross_join_materialize(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    left: BoundedJoinSideFrame,
    right: BoundedJoinSideFrame,
) -> Result<ResidentGpuFrame> {
    if node.spec.join_type != JoinType::Full {
        return Err(bounded_invariant_violation(
            "compiled keyless outer cross join over whole inputs supports predicate-free full joins",
            "keyless_outer_cross_join_requires_full",
        )
        .with_fact("join_type", &node.spec.join_type)
        .with_fact("key_count", node.spec.keys.len())
        .with_fact("residual_predicate", node.spec.residual_predicate.is_some()));
    }
    let preserved = match (left.rows, right.rows) {
        (0, 1..) => PreservedKeylessOuterSide::Right,
        (1.., 0) => PreservedKeylessOuterSide::Left,
        _ => {
            let bound = reported_join_output_upper_bound_bytes(
                execution,
                node_id,
                &[(&left.frame, JoinSide::Left), (&right.frame, JoinSide::Right)],
                left.rows.saturating_mul(right.rows),
                &node.spec.output_projection,
            )?;
            return execute_compiled_projected_cross_join_materialize(
                execution,
                node_id,
                node,
                left,
                right,
                OUTER_CROSS_STRATEGY,
                bound,
            );
        },
    };
    execute_compiled_keyless_outer_cross_join_from_indices(execution, node_id, node, left, right, preserved)
}

/// Side whose rows survive a keyless outer join when the opposite side is empty.
#[derive(Debug, Clone, Copy)]
enum PreservedKeylessOuterSide {
    Left,
    Right,
}

/// Emits every row of the preserved side once, paired with nulls for the other side.
///
/// The gather maps have one entry per preserved row. cuDF gather maps use 32-bit indices; a row
/// count above `INT32_MAX` is rejected before anything is allocated.
fn execute_compiled_keyless_outer_cross_join_from_indices(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    left: BoundedJoinSideFrame,
    right: BoundedJoinSideFrame,
    preserved_side: PreservedKeylessOuterSide,
) -> Result<ResidentGpuFrame> {
    let output_size = match preserved_side {
        PreservedKeylessOuterSide::Left => usize::try_from(left.rows),
        PreservedKeylessOuterSide::Right => usize::try_from(right.rows),
    }
    .map_err(|_| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.bounded.join.keyless_outer_cross",
            "keyless outer cross join output row count exceeds usize",
        )
        .with_fact("join_type", &node.spec.join_type)
    })?;
    if output_size > i32::MAX as usize {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.bounded.join.keyless_outer_cross",
            "keyless outer cross join gather-map row count exceeds INT32_MAX",
        )
        .with_fact("join_type", &node.spec.join_type)
        .with_fact("output_rows", output_size));
    }

    let timer = Instant::now();
    let indices = keyless_outer_cross_join_indices(execution.context(), preserved_side, output_size, node)?;
    let gather_map_bytes = indices.device_allocated_size_bytes(node)?;
    materialize_compiled_indices_output(
        execution,
        node,
        CompiledJoinMaterializationRequest {
            node_id,
            execution_strategy: OUTER_CROSS_STRATEGY,
            key_count: 0,
            residual_predicate: false,
            build_side: node.spec.build_side,
            probe_side: probe_side(node.spec.build_side),
            left,
            right,
            indices,
            mixed_size_data_bytes: 0,
            filtered_probe_state_bytes: 0,
            expected_output_rows: output_size as u64,
            gather_map_bytes,
            timer,
            one_shot_index_bytes: None,
        },
    )
}

/// Builds the gather maps for the preserved side (an ascending sequence) and the null-supplying
/// side (a constant -1).
fn keyless_outer_cross_join_indices(
    context: &ExecutionContext,
    preserved_side: PreservedKeylessOuterSide,
    output_size: usize,
    node: &JoinNode,
) -> Result<CompiledJoinIndices> {
    let sequence = || {
        context.runtime()?.sequence(0i32, 1i32, output_size).map(cudf::DataFrameJoinIndices::from_series).map_err(
            |error| {
                cudf_query_error(
                    "query_engine.bounded.join.keyless_outer_cross_sequence",
                    "failed to create preserved-side keyless outer cross gather map",
                    error,
                )
                .with_fact("join_type", &node.spec.join_type)
            },
        )
    };
    let null_supplier = || {
        let sentinel = context.runtime()?.scalar(-1i32).map_err(|error| {
            cudf_query_error(
                "query_engine.bounded.join.keyless_outer_cross_null_supplier_scalar",
                "failed to create keyless outer cross null-supplier gather sentinel",
                error,
            )
            .with_fact("join_type", &node.spec.join_type)
        })?;
        context
            .runtime()?
            .series_from_scalar(&sentinel, output_size)
            .map(cudf::DataFrameJoinIndices::from_series)
            .map_err(|error| {
                cudf_query_error(
                    "query_engine.bounded.join.keyless_outer_cross_null_supplier",
                    "failed to create null-supplying keyless outer cross gather map",
                    error,
                )
                .with_fact("join_type", &node.spec.join_type)
            })
    };
    match preserved_side {
        PreservedKeylessOuterSide::Left => Ok(CompiledJoinIndices::Pair { left: sequence()?, right: null_supplier()? }),
        PreservedKeylessOuterSide::Right => {
            Ok(CompiledJoinIndices::Pair { left: null_supplier()?, right: sequence()? })
        },
    }
}

#[cfg(test)]
mod tests;
