use query_runtime::metrics::{JoinOperatorMetrics, OperatorMetrics};

use super::{
    BoundedExecutionAttempt, BoundedJoinSideFrame, BoundedPartitionTargetPolicy, BoundedRootHashJoinBuildState,
    BoundedRootHashJoinProbeState, ExecutionContext, Instant, JoinNode, JoinSide, NodeId, ResidentFrameStreamSource,
    ResidentGpuFrame, Result,
    materialize::RootHashJoinGatherMaps,
    probe::{RootHashJoinOutputBound, reusable_hash_join_execution_strategy, root_hash_join_sides},
    release_bounded_join_side_frame, release_bounded_root_hash_join_build_state, side_metric, sum_bounds,
};

/// Pull source that gathers a probe result one slice at a time.
///
/// Owns the whole probe state (build, probe frame, gather maps) until `release_owned` runs:
/// at the end of the stream (`finish_success`), on `ResidentFrameStreamSource::release`, or
/// when the source drops. A consumer that stops after an error must call `release`, since
/// an error does not release anything, and a further pull re-attempts the same slice
/// (`RootHashJoinGatherMaps`). Frames already returned to the consumer belong to it.
pub(in crate::exec::bounded::join::hash) struct RootHashJoinMaterializeStreamSource {
    context: ExecutionContext,
    node_id: NodeId,
    node: JoinNode,
    build: Option<BoundedRootHashJoinBuildState>,
    probe: Option<BoundedJoinSideFrame>,
    /// `None` once the state is released.
    maps: Option<RootHashJoinGatherMaps>,
    gather_map_bytes: u64,
    /// `None` once the state is released.
    output_bound: Option<RootHashJoinOutputBound>,
    /// Taken by `finish_success`; metrics are reported at most once.
    timer: Option<Instant>,
    /// Whether a frame was gathered. A result without rows still gives one empty frame, so the
    /// output keeps its schema.
    gathered_frame: bool,
    cumulative_output_reservation_bytes: Option<u64>,
    cumulative_output_bytes: u64,
    emitted_rows: u64,
}

impl RootHashJoinMaterializeStreamSource {
    pub(in crate::exec::bounded::join::hash) fn new(
        context: &ExecutionContext,
        node_id: NodeId,
        node: &JoinNode,
        state: BoundedRootHashJoinProbeState,
    ) -> Self {
        let maps = RootHashJoinGatherMaps::new(&state.build, state.indices, state.output_reservation_bytes);
        Self {
            context: context.clone(),
            node_id,
            node: node.clone(),
            timer: Some(state.build.timer),
            build: Some(state.build),
            probe: Some(state.probe),
            maps: Some(maps),
            gather_map_bytes: state.gather_map_bytes,
            output_bound: Some(state.output_bound),
            gathered_frame: false,
            cumulative_output_reservation_bytes: Some(0),
            cumulative_output_bytes: 0,
            emitted_rows: 0,
        }
    }

    /// Gathers the next slice of the probe result.
    fn next_slice(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Result<ResidentGpuFrame> {
        let build = self.build.as_ref().expect("root hash join build state released before stream end");
        let probe = self.probe.as_ref().expect("root hash join probe frame released before stream end");
        let maps = self.maps.as_mut().expect("root hash join gather maps released before stream end");
        let bound = self.output_bound.as_ref().expect("root hash join output bound released before stream end");
        let (left, right) = root_hash_join_sides(build, &probe.frame);
        let exec_runtime = &self.context.runtime()?;
        let output = maps.next_slice(execution, &self.node, left, right, bound, exec_runtime.exec())?;
        self.gathered_frame = true;
        self.cumulative_output_reservation_bytes =
            sum_bounds(self.cumulative_output_reservation_bytes, output.output_reservation_bytes);
        self.cumulative_output_bytes = self.cumulative_output_bytes.saturating_add(output.output_bytes);
        self.emitted_rows = self.emitted_rows.saturating_add(output.output_rows);
        Ok(output.frame)
    }

    /// Reports the join operator metrics, then releases everything. Only the normal end of
    /// the stream reaches it; a stream stopped by an error or by `release` reports no join
    /// metrics.
    fn finish_success(&mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        if let (Some(timer), Some(build), Some(probe)) = (self.timer.take(), self.build.as_ref(), self.probe.as_ref()) {
            let build_side = build.build_side;
            let probe_side = build.probe_side;
            let (left, right) = match build_side {
                JoinSide::Left => (&build.build, probe),
                JoinSide::Right => (probe, &build.build),
            };
            let original_left_rows = left.rows;
            let original_right_rows = right.rows;
            let left_bytes = left.bytes;
            let right_bytes = right.bytes;
            execution.metrics().add_operator_time(timer.elapsed());
            execution.metrics().record_operator_metrics(OperatorMetrics::join(
                self.node_id,
                JoinOperatorMetrics {
                    query_id: None,
                    join_type: self.node.spec.join_type.to_string(),
                    execution_strategy: reusable_hash_join_execution_strategy(&self.node, build).to_string(),
                    key_count: self.node.spec.keys.len(),
                    residual_predicate: false,
                    null_equality: self.node.spec.null_equality.to_string(),
                    build_side: build_side.to_string(),
                    probe_side: probe_side.to_string(),
                    build_rows: side_metric(build_side, original_left_rows, original_right_rows),
                    build_bytes: side_metric(build_side, left_bytes, right_bytes),
                    probe_rows: side_metric(probe_side, original_left_rows, original_right_rows),
                    probe_bytes: side_metric(probe_side, left_bytes, right_bytes),
                    hash_table_bytes: build.hash_table_bytes,
                    partition_hash_table_build_count: 0,
                    filtered_probe_state_bytes: 0,
                    mixed_size_data_bytes: 0,
                    gather_map_bytes: self.gather_map_bytes,
                    output_reservation_bytes: self.cumulative_output_reservation_bytes,
                    output_rows: self.emitted_rows,
                    output_bytes: self.cumulative_output_bytes,
                },
            ));
        }
        self.release_owned();
    }

    /// Drops the gather maps, the probe frame and then the build state.
    /// Idempotent; every field is empty after the first call.
    fn release_owned(&mut self) {
        self.output_bound = None;
        self.maps = None;
        if let Some(probe) = self.probe.take() {
            release_bounded_join_side_frame(probe);
        }
        if let Some(build) = self.build.take() {
            release_bounded_root_hash_join_build_state(build);
        }
    }
}

impl ResidentFrameStreamSource for RootHashJoinMaterializeStreamSource {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        if self.maps.as_ref()?.is_gathered() && self.gathered_frame {
            self.finish_success(execution);
            return None;
        }
        Some(self.next_slice(execution))
    }

    fn release(&mut self, _execution: &mut BoundedExecutionAttempt<'_>) {
        self.release_owned();
    }
}

/// Rows of the next slice of an output of `output_len` rows, bounded by `output_reservation_bytes`,
/// of which `offset` rows are gathered: the rows whose share of the bound fits the stream target,
/// and at least one.
pub(in crate::exec::bounded::join::hash) fn next_join_stream_slice_rows(
    execution: &BoundedExecutionAttempt<'_>,
    output_reservation_bytes: Option<u64>,
    output_len: usize,
    offset: usize,
) -> usize {
    let remaining_rows = (output_len - offset) as u64;
    let remaining_output_reservation_bytes =
        proportional_join_stream_bytes(output_reservation_bytes, remaining_rows, output_len as u64);
    let chunk_rows = reusable_hash_join_stream_chunk_rows(
        remaining_rows,
        remaining_output_reservation_bytes,
        reusable_hash_join_stream_target_output_bytes(execution),
    );
    chunk_rows.min(output_len - offset)
}

/// Output rows per slice. A join whose output has no byte bound, or fits the
/// target, materializes in one slice; the slice retry splits it if its
/// allocation fails.
pub(in crate::exec::bounded::join::hash) fn reusable_hash_join_stream_chunk_rows(
    output_rows: u64,
    output_reservation_bytes: Option<u64>,
    target_bytes: u64,
) -> usize {
    match output_reservation_bytes {
        Some(bytes) if output_rows > 0 && bytes > target_bytes => {
            let rows = (target_bytes.saturating_mul(output_rows) / bytes).max(1);
            usize::try_from(rows).unwrap_or(usize::MAX)
        },
        _ => usize::try_from(output_rows.max(1)).unwrap_or(usize::MAX),
    }
}

/// The share of `total_bytes` that `rows` of `total_rows` carry, rounded up. An unknown
/// total stays unknown and a zero-row total is returned whole.
pub(in crate::exec::bounded::join::hash) fn proportional_join_stream_bytes(
    total_bytes: Option<u64>,
    rows: u64,
    total_rows: u64,
) -> Option<u64> {
    let total_bytes = total_bytes?;
    if total_rows == 0 {
        return Some(total_bytes);
    }
    Some(((u128::from(total_bytes) * u128::from(rows)).div_ceil(u128::from(total_rows))).min(u128::from(u64::MAX))
        as u64)
}

/// Target output bound for one slice, from the memory control policy and the attempt's
/// device budget. A slice always holds at least one row; a row whose bound exceeds the
/// target still gathers as a slice of its own.
pub(in crate::exec::bounded) fn reusable_hash_join_stream_target_output_bytes(
    execution: &BoundedExecutionAttempt<'_>,
) -> u64 {
    BoundedPartitionTargetPolicy::default().reusable_hash_join_stream_target_output_bytes(
        execution.context().memory_control_policy(),
        execution.device_budget_bytes(),
    )
}
