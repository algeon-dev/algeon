use super::{
    BoundedExecutionAttempt, BoundedRootHashJoinBuildState, BoundedRootHashJoinProbeState, DataFrame, Exec, JoinNode,
    JoinSide, JoinSideOutputBound, JoinType, NodeId, ResidentGpuFrame, Result, RootHashJoinProbeChunk,
    cudf_query_error, join_index_error, prepare_bounded_join_side_input_from_resident_frame,
    projected_output_columns_for_retained_sizing, state::validate_root_hash_join, sum_bounds,
};

/// Gather maps of the rows of `probe` against the build, with their device bytes.
///
/// `pairs` is the match count of [`root_hash_join_multi_pass_probe_size`] for the same rows, and
/// the maps are allocated at that size. `None` probes with `inner_probe`, a single call that sizes
/// the maps itself; it is valid only when [`reusable_hash_join_single_pass_inner_probe_supported`]
/// holds. `probe` and the build are borrowed, so a caller that still holds them after an error can
/// probe fewer rows.
pub(in crate::exec::bounded::join::hash) fn root_hash_join_probe_indices(
    node: &JoinNode,
    build: &BoundedRootHashJoinBuildState,
    probe: &DataFrame,
    probe_keys: &[String],
    pairs: Option<usize>,
    overrides: Exec<'_>,
) -> Result<(cudf::DataFrameHashJoinPairIndices, u64)> {
    let indices = match pairs {
        Some(pairs) => {
            root_hash_join_multi_pass_probe_with_output_size(node, build, probe, probe_keys, pairs, overrides)?
        },
        None => build
            .hash_join
            .hash_join()
            .inner_probe(probe, probe_keys, overrides)
            .map_err(|error| join_index_error(error, node))?,
    };
    let gather_map_bytes = indices.device_allocated_size_bytes().map_err(|error| {
        let error = cudf_query_error(
            "query_engine.bounded.join.gather_map_bytes",
            "failed to observe bounded native join gather-map memory",
            error,
        );
        if pairs.is_none() { error.with_fact("single_pass_probe", true) } else { error }
    })?;
    Ok((indices, gather_map_bytes as u64))
}

/// Rows the join of `probe` against the build yields: the first pass of the two-pass probe for
/// inner, left and full joins. It allocates no gather map.
pub(in crate::exec::bounded::join::hash) fn root_hash_join_multi_pass_probe_size(
    node: &JoinNode,
    build: &BoundedRootHashJoinBuildState,
    probe: &DataFrame,
    probe_keys: &[String],
    overrides: Exec<'_>,
) -> Result<usize> {
    match node.spec.join_type {
        JoinType::Inner => build.hash_join.hash_join().inner_probe_size(probe, probe_keys, overrides),
        JoinType::Left => build.hash_join.hash_join().left_probe_size(probe, probe_keys, overrides),
        JoinType::Full => build.hash_join.hash_join().full_probe_size(probe, probe_keys, overrides),
        // `validate_root_hash_join` accepts these types. They never arrive because only the
        // reusable-hash strategy (inner, left, full) builds a root hash join.
        JoinType::LeftSemi | JoinType::LeftAnti { .. } | JoinType::LeftMark { .. } | JoinType::Cross => {
            unreachable!("validated above")
        },
    }
    .map_err(|error| join_index_error(error, node))
}

fn root_hash_join_multi_pass_probe_with_output_size(
    node: &JoinNode,
    build: &BoundedRootHashJoinBuildState,
    probe: &DataFrame,
    probe_keys: &[String],
    output_size: usize,
    overrides: Exec<'_>,
) -> Result<cudf::DataFrameHashJoinPairIndices> {
    match node.spec.join_type {
        JoinType::Inner => {
            build.hash_join.hash_join().inner_probe_with_output_size(probe, probe_keys, output_size, overrides)
        },
        JoinType::Left => {
            build.hash_join.hash_join().left_probe_with_output_size(probe, probe_keys, output_size, overrides)
        },
        JoinType::Full => {
            build.hash_join.hash_join().full_probe_with_output_size(probe, probe_keys, output_size, overrides)
        },
        JoinType::LeftSemi | JoinType::LeftAnti { .. } | JoinType::LeftMark { .. } | JoinType::Cross => {
            unreachable!("validated above")
        },
    }
    .map_err(|error| join_index_error(error, node))
}

/// Whether one pass suffices: an inner join on one key, no residual predicate, and unique
/// build keys. Each probe row then matches at most one build row and no size pass is needed, so
/// the gather maps of a probe never hold more entries than it has rows.
pub(in crate::exec::bounded) fn reusable_hash_join_single_pass_inner_probe_supported(
    node: &JoinNode,
    build: &BoundedRootHashJoinBuildState,
) -> bool {
    node.spec.join_type == JoinType::Inner
        && node.spec.keys.len() == 1
        && node.spec.residual_predicate.is_none()
        && build.build_keys_unique
}

/// Strategy label reported in the join operator metrics.
pub(in crate::exec::bounded::join::hash) fn reusable_hash_join_execution_strategy(
    node: &JoinNode,
    build: &BoundedRootHashJoinBuildState,
) -> &'static str {
    if reusable_hash_join_single_pass_inner_probe_supported(node, build) {
        "bounded_reusable_hash_join_single_pass_probe"
    } else {
        "bounded_reusable_hash_join"
    }
}

/// What bounds the bytes of a join's gathered output, read once from the two input frames and
/// applied to any output row count. Slices and probe row ranges of the same inputs share it, so
/// none of them repeats the read.
pub(in crate::exec::bounded::join::hash) struct RootHashJoinOutputBound {
    left: JoinSideOutputBound,
    right: JoinSideOutputBound,
}

impl RootHashJoinOutputBound {
    /// Reads the bound inputs of the columns `node` projects from `left` and `right`, the plan's
    /// left and right inputs. A string column costs a device reduction over that column (see
    /// `JoinSideOutputBound::new`), whose allocation does not depend on any output row count.
    pub(in crate::exec::bounded::join::hash) fn new(
        execution: &mut BoundedExecutionAttempt<'_>,
        node_id: NodeId,
        node: &JoinNode,
        left: &DataFrame,
        right: &DataFrame,
    ) -> Result<Self> {
        let left_projection =
            projected_output_columns_for_retained_sizing(&node.spec.output_projection, JoinSide::Left);
        let right_projection =
            projected_output_columns_for_retained_sizing(&node.spec.output_projection, JoinSide::Right);
        Ok(Self {
            left: JoinSideOutputBound::new(execution, node_id, left, &left_projection, JoinSide::Left)?,
            right: JoinSideOutputBound::new(execution, node_id, right, &right_projection, JoinSide::Right)?,
        })
    }

    /// Upper bound on the bytes of `output_rows` gathered rows, or `None` when a projected column
    /// has no closed-form bound.
    pub(in crate::exec::bounded::join::hash) fn bytes(&self, output_rows: u64) -> Result<Option<u64>> {
        Ok(sum_bounds(self.left.bytes(output_rows)?, self.right.bytes(output_rows)?))
    }
}

/// The plan's left and right input frames, from the build and the probe frame.
pub(in crate::exec::bounded::join::hash) fn root_hash_join_sides<'a>(
    build: &'a BoundedRootHashJoinBuildState,
    probe: &'a DataFrame,
) -> (&'a DataFrame, &'a DataFrame) {
    match build.build_side {
        JoinSide::Left => (&build.build.frame, probe),
        JoinSide::Right => (probe, &build.build.frame),
    }
}

/// Probes the resident build with one input frame and sizes the output for the result.
///
/// The gather maps of the whole frame are allocated here, at the size of its matches. Consumes
/// `build` and `input`; the returned state owns both. After any failure the probe frame, gather
/// maps and build state are dropped and the caller has nothing to release.
pub(in crate::exec::bounded) fn execute_bounded_root_hash_join_probe_from_resident_frame(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: BoundedRootHashJoinBuildState,
    input: ResidentGpuFrame,
) -> Result<BoundedRootHashJoinProbeState> {
    validate_root_hash_join(node)?;
    let probe_columns = match build.probe_side {
        JoinSide::Left => &build.left_columns,
        JoinSide::Right => &build.right_columns,
    };
    let probe = prepare_bounded_join_side_input_from_resident_frame(execution, input, probe_columns, build.probe_side)?;
    let probe_keys = match build.probe_side {
        JoinSide::Left => &build.left_keys,
        JoinSide::Right => &build.right_keys,
    };
    // Read before the gather maps exist, so the reduction over a string column runs while the
    // probe holds the least memory.
    let (left, right) = root_hash_join_sides(&build, &probe.frame);
    let output_bound = RootHashJoinOutputBound::new(execution, node_id, node, left, right)?;
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let pairs = if reusable_hash_join_single_pass_inner_probe_supported(node, &build) {
        None
    } else {
        Some(root_hash_join_multi_pass_probe_size(node, &build, &probe.frame, probe_keys, overrides)?)
    };
    let (indices, gather_map_bytes) =
        root_hash_join_probe_indices(node, &build, &probe.frame, probe_keys, pairs, overrides)?;
    let output_rows = indices.build().len() as u64;
    let output_reservation_bytes = output_bound.bytes(output_rows)?;
    let minimum_output_reservation_bytes = if output_rows == 0 { Some(0) } else { output_bound.bytes(1)? };
    Ok(BoundedRootHashJoinProbeState {
        build,
        probe,
        indices,
        gather_map_bytes,
        output_bound,
        output_reservation_bytes,
        minimum_output_reservation_bytes,
    })
}

/// Probes and materializes one chunk against a borrowed build and returns every output
/// frame of the chunk, for a consumer that collects them.
///
/// The chunk is joined as [`RootHashJoinProbeChunk`] joins it: the gather maps of one probe row
/// range are resident at a time, and only the output frames accumulate. The caller keeps `build`
/// across chunks and releases it after the last one; this call never releases it, including on
/// error. `input` is consumed, and an error drops the frames gathered so far. Join operator
/// metrics are recorded for each call. Cancellation is checked before the chunk starts, so every
/// caller stops between chunks. Lane jobs call this with a lane-local clone of the build and only
/// read the table.
pub(in crate::exec::bounded) fn execute_bounded_root_hash_join_probe_chunk_stream_from_resident_frame(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: &BoundedRootHashJoinBuildState,
    input: ResidentGpuFrame,
) -> Result<Vec<ResidentGpuFrame>> {
    let mut chunk = RootHashJoinProbeChunk::start(execution, node_id, node, build, input)?;
    let mut outputs = Vec::new();
    while let Some(output) = chunk.next_frame(execution, node_id, node, build) {
        outputs.push(output?);
    }
    Ok(outputs)
}
