use query_runtime::metrics::{JoinOperatorMetrics, OperatorMetrics};

use super::{
    BoundedExecutionAttempt, BoundedJoinSideFrame, BoundedRootHashJoinBuildState, BoundedRootHashJoinProbeState,
    CommittedPartial, DataFrame, Exec, GpuDataFrame, Instant, JoinNode, JoinSide, NodeId, ResidentFrameStreamPayload,
    ResidentGpuFrame, Result, cudf_query_error, materialize_join_output_projection, observe_device_memory_bytes,
    probe::{RootHashJoinOutputBound, reusable_hash_join_execution_strategy},
    release_bounded_root_hash_join_build_state, reusable_hash_join_stream_target_output_bytes, side_metric,
    state::validate_root_hash_join,
    stream::{RootHashJoinMaterializeStreamSource, next_join_stream_slice_rows},
};
use crate::exec::retry::RetryWork;

/// Gathers the whole probe result into one frame and releases the build state.
///
/// Consumes `state`. The gather runs once over the full gather maps. The output must fit in
/// one allocation, and this path has no slice retry. After a failure the
/// build state, probe frame and gather maps are dropped by the early return.
pub(in crate::exec::bounded) fn execute_bounded_root_hash_join_materialize(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    state: BoundedRootHashJoinProbeState,
) -> Result<CommittedPartial> {
    validate_root_hash_join(node)?;
    let timer = state.build.timer;
    let BoundedRootHashJoinProbeState { build, probe, indices, gather_map_bytes, output_reservation_bytes, .. } = state;
    let output = materialize_bounded_root_hash_join_probe_chunk(
        execution,
        node_id,
        node,
        &build,
        probe,
        indices,
        gather_map_bytes,
        output_reservation_bytes,
        timer,
    )?;
    release_bounded_root_hash_join_build_state(build);
    Ok(output)
}

/// Wraps `state` in a lazy frame stream that gathers the output one slice per pull.
///
/// Allocates nothing itself. `state` moves into the stream source. The source releases it at
/// the end of the stream, on the consumer's `release`, or when the source drops. The
/// payload hints are the largest slice (`materialize_admission_bytes`) and the bound for
/// the whole output.
pub(in crate::exec::bounded) fn execute_bounded_root_hash_join_materialize_preserving_stream(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    state: BoundedRootHashJoinProbeState,
) -> Result<ResidentFrameStreamPayload> {
    validate_root_hash_join(node)?;
    let stream_target_bytes = reusable_hash_join_stream_target_output_bytes(execution);
    let max_frame_bytes_hint = state.materialize_admission_bytes(stream_target_bytes);
    let total_bytes_hint = state.output_reservation_bytes;
    let aggregate_num_rows = state.indices.build().len() as u64;
    let num_columns = node.spec.output_projection.len();
    Ok(ResidentFrameStreamPayload::from_producer(
        max_frame_bytes_hint,
        total_bytes_hint,
        aggregate_num_rows,
        num_columns,
        Box::new(RootHashJoinMaterializeStreamSource::new(execution.context(), node_id, node, state)),
    ))
}

/// Gathers every output row in one call and records the join operator metrics.
///
/// `output_reservation_bytes` is the bound of the whole output from the probe, reported in the
/// metrics. The probe frame and gather maps are consumed and drop when the call returns. `build`
/// is borrowed and stays with the caller.
#[expect(
    clippy::too_many_arguments,
    reason = "bounded execution passes operator-occurrence inputs explicitly beside the attempt state"
)]
pub(in crate::exec::bounded::join::hash) fn materialize_bounded_root_hash_join_probe_chunk(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: &BoundedRootHashJoinBuildState,
    probe: BoundedJoinSideFrame,
    indices: cudf::DataFrameHashJoinPairIndices,
    gather_map_bytes: u64,
    output_reservation_bytes: Option<u64>,
    timer: Instant,
) -> Result<CommittedPartial> {
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let build_side = build.build_side;
    let probe_side = build.probe_side;
    let hash_table_bytes = build.hash_table_bytes;
    let (left, right) = match build_side {
        JoinSide::Left => (&build.build, &probe),
        JoinSide::Right => (&probe, &build.build),
    };
    let original_left_rows = left.rows;
    let original_right_rows = right.rows;
    let left_bytes = left.bytes;
    let right_bytes = right.bytes;
    let build_bytes = side_metric(build_side, left_bytes, right_bytes);
    let probe_bytes = side_metric(probe_side, left_bytes, right_bytes);
    let (left_indices, right_indices) = if build.left_indices_from_probe {
        (indices.probe().clone(), indices.build().clone())
    } else {
        (indices.build().clone(), indices.probe().clone())
    };
    let output = match materialize_join_output_projection(
        &left.frame,
        &right.frame,
        &left_indices,
        &right_indices,
        overrides,
        &node.spec.output_projection,
        node.spec.join_type.clone(),
        node.spec.datafusion_order_preserved_side,
    ) {
        Ok(output) => output,
        Err(error) => {
            return Err(error);
        },
    };
    execution.metrics().add_operator_time(timer.elapsed());

    let output_rows = output.num_rows() as u64;
    let output_bytes = match observe_device_memory_bytes(&GpuDataFrame::new(output.clone()), execution.metrics()) {
        Ok(bytes) => bytes,
        Err(error) => {
            return Err(error);
        },
    };
    execution.metrics().record_operator_metrics(OperatorMetrics::join(
        node_id,
        JoinOperatorMetrics {
            query_id: None,
            join_type: node.spec.join_type.to_string(),
            execution_strategy: reusable_hash_join_execution_strategy(node, build).to_string(),
            key_count: node.spec.keys.len(),
            residual_predicate: false,
            null_equality: node.spec.null_equality.to_string(),
            build_side: build_side.to_string(),
            probe_side: probe_side.to_string(),
            build_rows: side_metric(build_side, original_left_rows, original_right_rows),
            build_bytes,
            probe_rows: side_metric(probe_side, original_left_rows, original_right_rows),
            probe_bytes,
            hash_table_bytes,
            partition_hash_table_build_count: 0,
            filtered_probe_state_bytes: 0,
            mixed_size_data_bytes: 0,
            gather_map_bytes,
            output_reservation_bytes,
            output_rows,
            output_bytes,
        },
    ));

    Ok(ResidentGpuFrame::with_device_bytes(GpuDataFrame::new(output), output_bytes))
}

/// One gathered slice. `output_reservation_bytes` is the sizing bound used to choose the
/// slice and report metrics; it is not charged against the grant. `output_bytes` is the
/// device size observed after the gather.
pub(in crate::exec::bounded::join::hash) struct RootHashJoinStreamChunkOutput {
    pub(in crate::exec::bounded::join::hash) frame: ResidentGpuFrame,
    pub(in crate::exec::bounded::join::hash) output_reservation_bytes: Option<u64>,
    pub(in crate::exec::bounded::join::hash) output_bytes: u64,
    pub(in crate::exec::bounded::join::hash) output_rows: u64,
}

/// The paired gather maps of one probe call, and how much of their output is gathered.
///
/// The output is gathered in slices of rows, in map order, one slice per call. A slice starts at
/// the stream target (`next_join_stream_slice_rows`). When the query cap rejects it, half the rows
/// are tried, down to one row, and the rows left out wait for the next call. A rejected slice
/// leaves no frame behind, and what the consumer frees between two calls counts for the next
/// slice. Later slices take at most the rows of the last slice the cap cut, so a cap that admits
/// fewer rows than the target is not asked for the target again on every call.
///
/// Only `QueryMemoryLimitExceeded` cuts a slice (`resource_failure_recovery`); physical device
/// exhaustion and other errors return at once. There is no attempt limit: the depth is bounded by
/// the slice length, and the policy's `max_retry_attempts` does not apply here. Every allocation of
/// a try follows the slice length: the two map slices and the gathered columns. A retry re-slices
/// the maps, which are unchanged, and recomputes nothing upstream.
pub(in crate::exec::bounded::join::hash) struct RootHashJoinGatherMaps {
    /// Keeps the paired maps allocated; `left` and `right` order the same maps by plan side.
    _indices: cudf::DataFrameHashJoinPairIndices,
    left: cudf::DataFrameJoinIndices,
    right: cudf::DataFrameJoinIndices,
    /// Bound of the whole output, which sizes the slices; `None` without a byte bound.
    output_reservation_bytes: Option<u64>,
    output_len: usize,
    /// Output rows gathered so far.
    offset: usize,
    /// Rows of the last slice the cap cut.
    slice_rows_limit: Option<usize>,
}

impl RootHashJoinGatherMaps {
    pub(in crate::exec::bounded::join::hash) fn new(
        build: &BoundedRootHashJoinBuildState,
        indices: cudf::DataFrameHashJoinPairIndices,
        output_reservation_bytes: Option<u64>,
    ) -> Self {
        let (left, right) = if build.left_indices_from_probe {
            (indices.probe().clone(), indices.build().clone())
        } else {
            (indices.build().clone(), indices.probe().clone())
        };
        Self {
            output_len: indices.build().len(),
            _indices: indices,
            left,
            right,
            output_reservation_bytes,
            offset: 0,
            slice_rows_limit: None,
        }
    }

    pub(in crate::exec::bounded::join::hash) fn output_len(&self) -> usize {
        self.output_len
    }

    /// Whether every output row is gathered. Maps without entries are gathered from the start.
    pub(in crate::exec::bounded::join::hash) fn is_gathered(&self) -> bool {
        self.offset >= self.output_len
    }

    /// Gathers the next slice of the output. Gathered maps give a frame without rows, which
    /// carries the output schema.
    ///
    /// `left` and `right` are the frames the maps index, and `bound` is their output bound. An
    /// error leaves the gathered rows where they were, so a further call tries the same slice.
    pub(in crate::exec::bounded::join::hash) fn next_slice(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        node: &JoinNode,
        left: &DataFrame,
        right: &DataFrame,
        bound: &RootHashJoinOutputBound,
        overrides: Exec<'_>,
    ) -> Result<RootHashJoinStreamChunkOutput> {
        let take = if self.is_gathered() {
            0
        } else {
            let rows =
                next_join_stream_slice_rows(execution, self.output_reservation_bytes, self.output_len, self.offset);
            self.slice_rows_limit.map_or(rows, |limit| rows.min(limit))
        };
        let offset = self.offset;
        let (left_indices, right_indices) = (&self.left, &self.right);
        let output = RetryWork::new("query_engine.exec.bounded.hash_join_slice_retry", [take])
            .next(
                execution,
                |execution, &rows| {
                    materialize_bounded_root_hash_join_index_slice_once(
                        execution,
                        node,
                        left,
                        right,
                        left_indices,
                        right_indices,
                        bound,
                        offset,
                        rows,
                        overrides,
                    )
                },
                |_, rows, error| if rows <= 1 { Err(error) } else { Ok(vec![rows / 2]) },
            )
            .expect("the slice retry holds a unit until one is gathered or the work ends")?;
        let rows = output.output_rows as usize;
        if rows < take {
            self.slice_rows_limit = Some(rows);
        }
        self.offset += rows;
        Ok(output)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounded execution passes operator-occurrence inputs explicitly beside the attempt state"
)]
fn materialize_bounded_root_hash_join_index_slice_once(
    execution: &mut BoundedExecutionAttempt<'_>,
    node: &JoinNode,
    left: &DataFrame,
    right: &DataFrame,
    left_indices: &cudf::DataFrameJoinIndices,
    right_indices: &cudf::DataFrameJoinIndices,
    bound: &RootHashJoinOutputBound,
    offset: usize,
    len: usize,
    overrides: Exec<'_>,
) -> Result<RootHashJoinStreamChunkOutput> {
    let left_slice = match left_indices.indices().on(Exec::RETAINED).slice(offset, len) {
        Ok(slice) => cudf::DataFrameJoinIndices::from_series(slice),
        Err(error) => {
            return Err(cudf_query_error(
                "query_engine.bounded.join.reusable_hash_stream_left_indices",
                "failed to slice reusable hash join left gather map",
                error,
            )
            .with_fact("join_type", &node.spec.join_type));
        },
    };
    let right_slice = match right_indices.indices().on(Exec::RETAINED).slice(offset, len) {
        Ok(slice) => cudf::DataFrameJoinIndices::from_series(slice),
        Err(error) => {
            return Err(cudf_query_error(
                "query_engine.bounded.join.reusable_hash_stream_right_indices",
                "failed to slice reusable hash join right gather map",
                error,
            )
            .with_fact("join_type", &node.spec.join_type));
        },
    };
    let expected_output_rows = len as u64;
    let output_reservation_bytes = bound.bytes(expected_output_rows)?;
    let output = materialize_join_output_projection(
        left,
        right,
        &left_slice,
        &right_slice,
        overrides,
        &node.spec.output_projection,
        node.spec.join_type.clone(),
        node.spec.datafusion_order_preserved_side,
    )?;
    let output_rows = output.num_rows() as u64;
    debug_assert_eq!(output_rows, expected_output_rows);
    let output_bytes = observe_device_memory_bytes(&GpuDataFrame::new(output.clone()), execution.metrics())?;
    Ok(RootHashJoinStreamChunkOutput {
        frame: ResidentGpuFrame::with_device_bytes(GpuDataFrame::new(output), output_bytes),
        output_reservation_bytes,
        output_bytes,
        output_rows,
    })
}
