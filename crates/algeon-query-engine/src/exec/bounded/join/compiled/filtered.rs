//! Semi, anti and mark joins that build their right side (`FilteredSemiAnti`).
//!
//! The strategy runs a keyed join without a residual predicate whose output is left columns only
//! (plus a Boolean mark column for a mark join), with the right side as the build side. Each left
//! row is tested for membership of its key in the right key set. The right side is therefore
//! reduced to its distinct keys first.
//!
//! The cuDF primitive is the filtered join. `build_filtered_join` creates a reusable object over
//! the deduplicated right keys; its device size is `hash_table_bytes`. Each probe chunk calls
//! `begin_left_semi_probe` or `begin_left_anti_probe` on it, which returns a probe state
//! (`filtered_probe_state_bytes`), and `materialize_indices` yields the matching left row indices
//! for a semi join or the non-matching ones for an anti join. A mark join uses the semi probe and
//! turns the matching indices into a Boolean column over all probe rows
//! (`materialize_mark_join_output_projection`).
//!
//! A null-aware anti join (SQL `NOT IN`) takes a decision from the build side once, in
//! `null_aware_anti_probe`. Every probe chunk is restricted by it before probing
//! (`null_aware_anti_probe_side`): a null key on the build side leaves no qualifying left row, and
//! a non-empty build side without null keys drops left rows whose key is null.
//!
//! The deduplicated build frame and the filtered join object stay resident across probes, held
//! together in `BoundedCompiledFilteredJoinBuildState`. Membership is decided per probe row. Chunks
//! are therefore independent, and the build state is read-only while they run, which lets
//! `parallel_filtered_probe_frames` probe chunks on separate lanes and
//! `FilteredJoinProbeStreamSource` probe each chunk when its consumer pulls it. A chunk's probe
//! frame, probe state and gather map live only until its output frame is returned.

use std::time::Instant;

use query_runtime::metrics::{JoinOperatorMetrics, OperatorMetrics};

use super::{
    BoundedCompiledFilteredJoinBuildState, BoundedCompiledFilteredJoinProbeState, BoundedExecutionAttempt,
    BoundedJoinSideFrame, DropDuplicatesOptions, DuplicateKeepOption, Exec, ExecutionMetrics, GpuDataFrame,
    GpuFilteredJoinBuildHandle, JoinNode, JoinSide, JoinType, NodeId, ResidentGpuFrame, Result,
    attach_budget_token_failure_facts, cudf_query_error, execution_budget_token_for_boundary, join_index_error,
    join_side_output_upper_bound_bytes, lower_null_equality, materialize_left_only_join_output_projection,
    materialize_mark_join_output_projection, null_aware_anti_probe, null_aware_anti_probe_input,
    observe_device_memory_bytes, prepare_bounded_join_side_input_from_resident_frame, projected_input_columns,
    projected_output_columns_for_retained_sizing, release_bounded_join_side_frame, validate_executable_join_subset,
};
use crate::exec::{
    bounded::compiled::{ResidentFrameStreamPayload, ResidentFrameStreamSource, lanes::AggregateLaneDispatch},
    join::NullAwareAntiProbe,
};

/// Build task: projects the right input to its key columns, deduplicates the keys and builds the
/// filtered join. Consumes `input`.
pub(super) fn execute_compiled_filtered_join_build_from_resident_frame(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    input: ResidentGpuFrame,
) -> Result<BoundedCompiledFilteredJoinBuildState> {
    validate_executable_join_subset(node)?;
    let setup = filtered_join_build_setup(node);
    let build =
        prepare_bounded_join_side_input_from_resident_frame(execution, input, &setup.right_columns, JoinSide::Right)?;
    build_filtered_join_artifact(execution, node_id, node, setup, build)
}

struct FilteredJoinBuildSetup {
    left_keys: Vec<String>,
    right_keys: Vec<String>,
    left_columns: Vec<String>,
    right_columns: Vec<String>,
}

fn filtered_join_build_setup(node: &JoinNode) -> FilteredJoinBuildSetup {
    let left_keys = node.spec.keys.iter().map(|key| key.left.name().to_string()).collect::<Vec<_>>();
    let right_keys = node.spec.keys.iter().map(|key| key.right.name().to_string()).collect::<Vec<_>>();
    let left_columns = projected_input_columns(&left_keys, &node.spec.output_projection, [], JoinSide::Left);
    let right_columns = projected_input_columns(&right_keys, &node.spec.output_projection, [], JoinSide::Right);
    FilteredJoinBuildSetup { left_keys, right_keys, left_columns, right_columns }
}

/// Reduces the build frame to distinct keys and builds the filtered join over them.
///
/// The null-aware decision is taken from the build frame before deduplication. The row counts and
/// bytes in the state are those of the input before deduplication. `timer` starts once the filtered
/// join exists, and the single-probe materialize stage charges the time elapsed since then as
/// operator time, which includes the time the state waited between tasks. A failure drops the build
/// frame with this call's scope.
fn build_filtered_join_artifact(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    setup: FilteredJoinBuildSetup,
    build: BoundedJoinSideFrame,
) -> Result<BoundedCompiledFilteredJoinBuildState> {
    let FilteredJoinBuildSetup { left_keys, right_keys, left_columns, .. } = setup;
    let input_build_rows = build.rows;
    let input_build_bytes = build.bytes;
    let null_aware_probe = null_aware_anti_probe(node, &build.frame, &right_keys)?;
    let build = deduplicate_filtered_join_build_keys(execution, node_id, build, &right_keys)?;
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let filtered_options =
        cudf::DataFrameFilteredJoinOptions::new().null_equality(lower_null_equality(node.spec.null_equality));
    let timer = Instant::now();
    let filtered_join =
        build.frame.on(overrides).build_filtered_join(&right_keys, filtered_options).map_err(|error| {
            cudf_query_error(
                "query_engine.bounded.join.build_filtered_join",
                "failed to build compiled bounded filtered join",
                error,
            )
            .with_fact("join_type", &node.spec.join_type)
            .with_fact("key_count", node.spec.keys.len())
            .with_fact("build_side", JoinSide::Right)
        })?;
    let filtered_join = GpuFilteredJoinBuildHandle::new(execution.context(), filtered_join, node.spec.null_equality)
        .map_err(|error| {
            error
                .with_fact("join_type", &node.spec.join_type)
                .with_fact("key_count", node.spec.keys.len())
                .with_fact("build_side", JoinSide::Right)
        })?;
    let hash_table_bytes = filtered_join.device_allocated_size_bytes();
    execution.metrics().record_filtered_join_build();
    execution.metrics().record_filtered_join_hash_table_bytes(hash_table_bytes);
    Ok(BoundedCompiledFilteredJoinBuildState {
        left_keys,
        left_columns,
        build,
        input_build_rows,
        input_build_bytes,
        filtered_join,
        hash_table_bytes,
        null_aware_probe,
        timer,
    })
}

/// Applies the build-time null-aware decision to one probe chunk. A chunk the decision leaves
/// unchanged is returned as it is. Otherwise the original is released and the restricted frame is
/// returned with its device bytes observed again.
fn null_aware_anti_probe_side(
    execution: &mut BoundedExecutionAttempt<'_>,
    build: &BoundedCompiledFilteredJoinBuildState,
    probe: BoundedJoinSideFrame,
    overrides: Exec<'_>,
) -> Result<BoundedJoinSideFrame> {
    let Some(frame) = null_aware_anti_probe_input(&probe.frame, &build.left_keys, build.null_aware_probe, overrides)?
    else {
        return Ok(probe);
    };
    let bytes = observe_device_memory_bytes(&GpuDataFrame::new(frame.clone()), execution.metrics())?;
    let rows = frame.num_rows() as u64;
    release_bounded_join_side_frame(probe);
    Ok(BoundedJoinSideFrame { frame, rows, bytes })
}

/// Keeps one row per distinct key (`KeepAny`). A semi, anti or mark join only asks whether a key
/// exists. Which row is kept is immaterial, and the filtered join is sized by distinct keys. The
/// input frame is released on every path once the deduplicated frame is observed. The work runs
/// under a budget token for `join_filtered_build_key_deduplicate`, which shares the stream's
/// allocator member and does not change the grant.
fn deduplicate_filtered_join_build_keys(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    build: BoundedJoinSideFrame,
    right_keys: &[String],
) -> Result<BoundedJoinSideFrame> {
    let key_columns = right_keys.iter().map(String::as_str).collect::<Vec<_>>();
    let token = match execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        "join_filtered_build_key_deduplicate",
        "query_engine.bounded.join.filtered_build_key_deduplicate.budget_token",
        "failed to create filtered join build-key deduplication budget token",
    ) {
        Ok(token) => token,
        Err(error) => {
            release_bounded_join_side_frame(build);
            return Err(error.with_fact_if_absent("node_id", node_id));
        },
    };
    let budget_overrides = token.exec();
    let output = match build.frame.on(budget_overrides).drop_duplicates(
        DropDuplicatesOptions::builder().subset(key_columns.as_slice()).keep(DuplicateKeepOption::KeepAny).build(),
    ) {
        Ok(output) => output,
        Err(error) => {
            release_bounded_join_side_frame(build);
            return Err(attach_budget_token_failure_facts(
                cudf_query_error(
                    "query_engine.bounded.join.filtered_build_key_deduplicate",
                    "failed to deduplicate compiled filtered join build keys",
                    error,
                ),
                &token,
            )
            .with_fact("key_count", right_keys.len()));
        },
    };
    let output_bytes = match observe_device_memory_bytes(&GpuDataFrame::new(output.clone()), execution.metrics()) {
        Ok(bytes) => bytes,
        Err(error) => {
            release_bounded_join_side_frame(build);
            return Err(error);
        },
    };
    let output_rows = output.num_rows() as u64;
    release_bounded_join_side_frame(build);
    Ok(BoundedJoinSideFrame { frame: output, rows: output_rows, bytes: output_bytes })
}

/// Probe task for one resident probe frame: prepares the probe, applies the null-aware restriction
/// and begins the probe state. No match is materialized yet.
///
/// The returned state takes ownership of the build and holds the probe frame and probe state until
/// the materialize task runs.
pub(super) fn execute_compiled_filtered_join_probe_from_resident_frame(
    execution: &mut BoundedExecutionAttempt<'_>,
    node: &JoinNode,
    build: BoundedCompiledFilteredJoinBuildState,
    input: ResidentGpuFrame,
) -> Result<BoundedCompiledFilteredJoinProbeState> {
    let probe =
        prepare_bounded_join_side_input_from_resident_frame(execution, input, &build.left_columns, JoinSide::Left)?;
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let probe = null_aware_anti_probe_side(execution, &build, probe, overrides)?;
    let (probe_state, probe_state_bytes) = begin_filtered_join_probe_state(
        execution,
        node,
        &build,
        &probe,
        overrides,
        "failed to observe compiled bounded filtered join probe-state memory",
    )?;
    Ok(BoundedCompiledFilteredJoinProbeState { build, probe, probe_state, probe_state_bytes })
}

/// Starts a left semi probe (semi and mark joins) or a left anti probe against the build's filtered
/// join and records the probe state's device size. `probe_state_bytes_message` tells the
/// whole-input caller and the chunk caller apart in the error. Join types the filtered strategy
/// does not run were rejected when the build was validated.
fn begin_filtered_join_probe_state(
    execution: &mut BoundedExecutionAttempt<'_>,
    node: &JoinNode,
    build: &BoundedCompiledFilteredJoinBuildState,
    probe: &BoundedJoinSideFrame,
    overrides: Exec<'_>,
    probe_state_bytes_message: &'static str,
) -> Result<(cudf::DataFrameFilteredJoinProbeState, u64)> {
    let probe_state = match node.spec.join_type {
        JoinType::LeftSemi | JoinType::LeftMark { .. } => {
            build.filtered_join.filtered_join().begin_left_semi_probe(&probe.frame, &build.left_keys, overrides)
        },
        JoinType::LeftAnti { .. } => {
            build.filtered_join.filtered_join().begin_left_anti_probe(&probe.frame, &build.left_keys, overrides)
        },
        JoinType::Inner | JoinType::Left | JoinType::Full | JoinType::Cross => unreachable!("validated above"),
    }
    .map_err(|error| join_index_error(error, node))?;
    let probe_state_bytes = probe_state.device_allocated_size_bytes().map(|bytes| bytes as u64).map_err(|error| {
        cudf_query_error("query_engine.bounded.join.filtered_probe_state_bytes", probe_state_bytes_message, error)
            .with_fact("join_type", &node.spec.join_type)
            .with_fact("build_side", JoinSide::Right)
    })?;
    execution.metrics().record_filtered_join_probe_state_bytes(probe_state_bytes);
    Ok((probe_state, probe_state_bytes))
}

/// Probes and materializes one chunk against a borrowed build and returns that chunk's output.
///
/// Membership is per probe row. The output is a complete result for the chunk, and chunk outputs
/// concatenate. All chunk-local GPU state is released on return, on success and on error, and the
/// build is untouched. Each call writes its own `bounded_reusable_filtered_join` metric row for the
/// chunk and adds the chunk's probe time, not the time since the build, to operator time: a lazy
/// probe runs between its consumer's pulls, and that span includes the consumer's own work.
pub(in crate::exec::bounded) fn execute_compiled_filtered_join_probe_chunk_from_resident_frame(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: &BoundedCompiledFilteredJoinBuildState,
    input: ResidentGpuFrame,
) -> Result<ResidentGpuFrame> {
    execution.check_cancellation("query_engine.bounded.join.filtered_probe_chunk")?;
    let probe =
        prepare_bounded_join_side_input_from_resident_frame(execution, input, &build.left_columns, JoinSide::Left)?;
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let timer = Instant::now();
    let probe = null_aware_anti_probe_side(execution, build, probe, overrides)?;
    let (probe_state, probe_state_bytes) = begin_filtered_join_probe_state(
        execution,
        node,
        build,
        &probe,
        overrides,
        "failed to observe compiled streamed filtered join probe-state memory",
    )?;

    let indices = match probe_state.materialize_indices(overrides) {
        Ok(indices) => indices,
        Err(error) => {
            return Err(join_index_error(error, node));
        },
    };
    let gather_map_bytes = indices.device_allocated_size_bytes().map(|bytes| bytes as u64).map_err(|error| {
        cudf_query_error(
            "query_engine.bounded.join.filtered_gather_map_bytes",
            "failed to observe compiled streamed filtered join gather-map memory",
            error,
        )
    })?;
    let output = if let Some(mark_column_name) = node.spec.join_type.mark_column() {
        // Mark join: estimate reservation as probe size (all rows kept) + mark column overhead.
        let output_reservation_bytes = Some(probe.bytes.saturating_add(probe.rows.saturating_mul(1)));
        let output = materialize_mark_join_output_projection(
            execution.context(),
            &probe.frame,
            &indices,
            &node.spec.output_projection,
            mark_column_name,
        )?;
        let output_rows = output.num_rows() as u64;
        let output_bytes = observe_device_memory_bytes(&GpuDataFrame::new(output.clone()), execution.metrics())?;
        record_filtered_join_output_metrics(
            execution.metrics(),
            node_id,
            node,
            build,
            &probe,
            probe_state_bytes,
            gather_map_bytes,
            output_reservation_bytes,
            output_rows,
            output_bytes,
        );
        ResidentGpuFrame::with_device_bytes(GpuDataFrame::new(output), output_bytes)
    } else {
        let left_projection =
            projected_output_columns_for_retained_sizing(&node.spec.output_projection, JoinSide::Left);
        let output_reservation_bytes = join_side_output_upper_bound_bytes(
            execution,
            node_id,
            &probe.frame,
            indices.len() as u64,
            &left_projection,
            JoinSide::Left,
        )?;
        let output = materialize_left_only_join_output_projection(
            &probe.frame,
            &indices,
            overrides,
            &node.spec.output_projection,
            node.spec.join_type.clone(),
        )?;
        let output_rows = output.num_rows() as u64;
        let output_bytes = observe_device_memory_bytes(&GpuDataFrame::new(output.clone()), execution.metrics())?;
        record_filtered_join_output_metrics(
            execution.metrics(),
            node_id,
            node,
            build,
            &probe,
            probe_state_bytes,
            gather_map_bytes,
            output_reservation_bytes,
            output_rows,
            output_bytes,
        );
        ResidentGpuFrame::with_device_bytes(GpuDataFrame::new(output), output_bytes)
    };
    execution.metrics().add_operator_time(timer.elapsed());
    Ok(output)
}

/// Materialize task for a single-probe state: gathers the matching rows, or builds the mark column,
/// and writes the metric row. Consumes the state; its build and probe frames drop when the call
/// returns, on success and on error.
pub(super) fn execute_compiled_filtered_join_materialize(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    state: BoundedCompiledFilteredJoinProbeState,
) -> Result<ResidentGpuFrame> {
    let BoundedCompiledFilteredJoinProbeState { build, probe, probe_state, probe_state_bytes } = state;
    let exec_runtime = execution.context().runtime()?;
    let overrides = exec_runtime.exec();
    let indices = probe_state.materialize_indices(overrides).map_err(|error| join_index_error(error, node))?;
    let gather_map_bytes = indices.device_allocated_size_bytes().map(|bytes| bytes as u64).map_err(|error| {
        cudf_query_error(
            "query_engine.bounded.join.filtered_gather_map_bytes",
            "failed to observe compiled bounded filtered join gather-map memory",
            error,
        )
    })?;
    let output = if let Some(mark_column_name) = node.spec.join_type.mark_column() {
        let output_reservation_bytes = Some(probe.bytes.saturating_add(probe.rows.saturating_mul(1)));
        let output = materialize_mark_join_output_projection(
            execution.context(),
            &probe.frame,
            &indices,
            &node.spec.output_projection,
            mark_column_name,
        )?;
        execution.metrics().add_operator_time(build.timer.elapsed());
        let output_rows = output.num_rows() as u64;
        let output_bytes = observe_device_memory_bytes(&GpuDataFrame::new(output.clone()), execution.metrics())?;
        record_filtered_join_output_metrics(
            execution.metrics(),
            node_id,
            node,
            &build,
            &probe,
            probe_state_bytes,
            gather_map_bytes,
            output_reservation_bytes,
            output_rows,
            output_bytes,
        );
        ResidentGpuFrame::with_device_bytes(GpuDataFrame::new(output), output_bytes)
    } else {
        let left_projection =
            projected_output_columns_for_retained_sizing(&node.spec.output_projection, JoinSide::Left);
        let output_reservation_bytes = join_side_output_upper_bound_bytes(
            execution,
            node_id,
            &probe.frame,
            indices.len() as u64,
            &left_projection,
            JoinSide::Left,
        )?;
        let output = materialize_left_only_join_output_projection(
            &probe.frame,
            &indices,
            overrides,
            &node.spec.output_projection,
            node.spec.join_type.clone(),
        )?;
        execution.metrics().add_operator_time(build.timer.elapsed());
        let output_rows = output.num_rows() as u64;
        let output_bytes = observe_device_memory_bytes(&GpuDataFrame::new(output.clone()), execution.metrics())?;
        record_filtered_join_output_metrics(
            execution.metrics(),
            node_id,
            node,
            &build,
            &probe,
            probe_state_bytes,
            gather_map_bytes,
            output_reservation_bytes,
            output_rows,
            output_bytes,
        );
        ResidentGpuFrame::with_device_bytes(GpuDataFrame::new(output), output_bytes)
    };
    Ok(output)
}

/// Writes the join metric row. `hash_table_bytes` is the shared filtered-join size, while the probe
/// state and gather map sizes belong to the chunk being reported.
#[expect(
    clippy::too_many_arguments,
    reason = "strategy-decision facts are reported individually; grouping them would be a metrics DTO"
)]
fn record_filtered_join_output_metrics(
    metrics: &ExecutionMetrics,
    node_id: NodeId,
    node: &JoinNode,
    build: &BoundedCompiledFilteredJoinBuildState,
    probe: &BoundedJoinSideFrame,
    probe_state_bytes: u64,
    gather_map_bytes: u64,
    output_reservation_bytes: Option<u64>,
    output_rows: u64,
    output_bytes: u64,
) {
    metrics.record_operator_metrics(OperatorMetrics::join(
        node_id,
        JoinOperatorMetrics {
            query_id: None,
            join_type: node.spec.join_type.to_string(),
            execution_strategy: "bounded_reusable_filtered_join".to_string(),
            key_count: node.spec.keys.len(),
            residual_predicate: false,
            null_equality: node.spec.null_equality.to_string(),
            build_side: JoinSide::Right.to_string(),
            probe_side: JoinSide::Left.to_string(),
            build_rows: build.input_build_rows,
            build_bytes: build.input_build_bytes,
            probe_rows: probe.rows,
            probe_bytes: probe.bytes,
            hash_table_bytes: build.hash_table_bytes,
            partition_hash_table_build_count: 0,
            filtered_probe_state_bytes: probe_state_bytes,
            mixed_size_data_bytes: 0,
            gather_map_bytes,
            output_reservation_bytes,
            output_rows,
            output_bytes,
        },
    ));
}

/// Releases the deduplicated key frame and the filtered join object.
pub(super) fn release_compiled_filtered_join_build_state(build: BoundedCompiledFilteredJoinBuildState) {
    let BoundedCompiledFilteredJoinBuildState { build, .. } = build;
    release_bounded_join_side_frame(build);
}

/// Releases the build state, then the probe frame.
pub(super) fn release_compiled_filtered_join_probe_state(probe: BoundedCompiledFilteredJoinProbeState) {
    let BoundedCompiledFilteredJoinProbeState { build, probe, .. } = probe;
    release_compiled_filtered_join_build_state(build);
    release_bounded_join_side_frame(probe);
}

/// Whether each probe chunk's output depends only on that chunk and the immutable build, so chunks
/// may be probed in parallel or one per consumer pull and their outputs concatenated.
///
/// Membership and the mark column are per probe row into private probe state, and the null-aware
/// anti restriction was decided from the complete right input at build. A semi or anti join that
/// builds its left side keeps match flags across chunks and never reaches this strategy; it runs
/// as `left_match` on a prepared build.
pub(in crate::exec::bounded) fn filtered_probe_chunks_independent(node: &JoinNode) -> bool {
    matches!(node.spec.join_type, JoinType::LeftSemi | JoinType::LeftAnti { .. } | JoinType::LeftMark { .. })
        && node.spec.build_side == JoinSide::Right
}

/// Probe state that holds the filtered build and the undrained probe stream; chunks are probed
/// when the consumer pulls them.
pub(in crate::exec::bounded) struct FilteredJoinFrameStreamProbeState {
    pub(in crate::exec::bounded) build: BoundedCompiledFilteredJoinBuildState,
    pub(in crate::exec::bounded) inputs: ResidentFrameStreamPayload,
}

/// Wraps a lazy filtered probe as the join's output stream. The byte and row hints are the probe
/// input's: a semi or anti join only removes probe rows, and a mark join adds one Boolean column.
pub(super) fn filtered_join_frame_stream_probe_to_payload(
    node_id: NodeId,
    node: &JoinNode,
    probe: FilteredJoinFrameStreamProbeState,
) -> ResidentFrameStreamPayload {
    let max_frame_bytes_hint = probe.inputs.max_frame_bytes_hint();
    let total_bytes_hint = probe.inputs.total_bytes_hint();
    let aggregate_num_rows = probe.inputs.num_rows();
    let num_columns = node.spec.output_projection.len() + usize::from(node.spec.join_type.mark_column().is_some());
    ResidentFrameStreamPayload::from_producer(
        max_frame_bytes_hint,
        total_bytes_hint,
        aggregate_num_rows,
        num_columns,
        Box::new(FilteredJoinProbeStreamSource {
            node_id,
            node: node.clone(),
            build: Some(probe.build),
            inputs: Some(probe.inputs),
        }),
    )
}

/// Lazy producer that probes one pulled input frame against the filtered build and yields that
/// chunk's output, so a consumer holds at most one output piece besides the build. A failed chunk
/// returns its error without splitting the chunk. The build and the input stream are released
/// when the input is exhausted and again, idempotently, by the payload's `release`.
struct FilteredJoinProbeStreamSource {
    node_id: NodeId,
    node: JoinNode,
    build: Option<BoundedCompiledFilteredJoinBuildState>,
    inputs: Option<ResidentFrameStreamPayload>,
}

impl ResidentFrameStreamSource for FilteredJoinProbeStreamSource {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        let inputs = self.inputs.as_mut()?;
        let input = match inputs.next_frame(execution) {
            Some(Ok(input)) => input,
            Some(Err(error)) => return Some(Err(error)),
            None => {
                self.release(execution);
                return None;
            },
        };
        let build = self.build.as_ref().expect("filtered join build state released before stream end");
        Some(execute_compiled_filtered_join_probe_chunk_from_resident_frame(
            execution,
            self.node_id,
            &self.node,
            build,
            input,
        ))
    }

    fn release(&mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        if let Some(input) = self.inputs.take() {
            input.release_all(execution);
        }
        if let Some(build) = self.build.take() {
            release_compiled_filtered_join_build_state(build);
        }
    }
}

struct FilteredProbeWorkState {
    pending: std::collections::VecDeque<ResidentGpuFrame>,
    outputs: Vec<ResidentGpuFrame>,
}

/// Minimal Send+Sync view of a filtered build shared across probe lanes.
///
/// The native filtered handle is read-only across probes with private probe
/// state per lane; the timer measures the coordinator build and stays out of
/// the shared view.
struct SharedFilteredBuild {
    left_keys: Vec<String>,
    left_columns: Vec<String>,
    build_frame: cudf::DataFrame,
    build_rows: u64,
    build_bytes: u64,
    filtered_join: GpuFilteredJoinBuildHandle,
    hash_table_bytes: u64,
    null_aware_probe: NullAwareAntiProbe,
}

impl SharedFilteredBuild {
    fn from_build(build: &BoundedCompiledFilteredJoinBuildState) -> Self {
        Self {
            left_keys: build.left_keys.clone(),
            left_columns: build.left_columns.clone(),
            build_frame: build.build.frame.clone(),
            build_rows: build.build.rows,
            build_bytes: build.build.bytes,
            filtered_join: build.filtered_join.clone(),
            hash_table_bytes: build.hash_table_bytes,
            null_aware_probe: build.null_aware_probe,
        }
    }

    /// Builds a per-chunk build state that aliases the shared frames and handle. A lane can then
    /// reuse the single-chunk probe. Dropping it frees nothing the other lanes read; the
    /// coordinator's build state owns the data.
    fn as_build_ref(&self) -> BoundedCompiledFilteredJoinBuildState {
        BoundedCompiledFilteredJoinBuildState {
            left_keys: self.left_keys.clone(),
            left_columns: self.left_columns.clone(),
            build: BoundedJoinSideFrame {
                frame: self.build_frame.clone(),
                rows: self.build_rows,
                bytes: self.build_bytes,
            },
            input_build_rows: self.build_rows,
            input_build_bytes: self.build_bytes,
            filtered_join: self.filtered_join.clone(),
            hash_table_bytes: self.hash_table_bytes,
            null_aware_probe: self.null_aware_probe,
            timer: Instant::now(),
        }
    }
}

/// Probe eager filtered chunks in parallel sharing one build.
///
/// Outputs keep input chunk order; the table is built once regardless of
/// probe batch count. The `outer` dispatcher contract matches the hash
/// parallel probe: reuse the run's lanes when present, borrow available
/// lanes otherwise.
///
/// At most one frame runs serially on the calling thread. On error, outputs already produced drop
/// with this call and the caller releases the build.
pub(in crate::exec::bounded) fn parallel_filtered_probe_frames(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: &BoundedCompiledFilteredJoinBuildState,
    frames: Vec<ResidentGpuFrame>,
    outer: Option<&AggregateLaneDispatch>,
) -> Result<Vec<ResidentGpuFrame>> {
    if frames.len() <= 1 {
        return serial_filtered_probe_frames(execution, node_id, node, build, frames.into());
    }
    let mut state = FilteredProbeWorkState { pending: frames.into(), outputs: Vec::new() };
    let chunk_count = state.pending.len();
    let shared = std::sync::Arc::new(SharedFilteredBuild::from_build(build));
    let node_owned = node.clone();
    let mut run_on = |dispatch: &AggregateLaneDispatch, execution: &mut BoundedExecutionAttempt<'_>| {
        let width = dispatch.width();
        execution.metrics().record_join_strategy_decision(
            node_id,
            &std::collections::BTreeMap::from([
                ("parallel_probe", "filtered".to_string()),
                ("parallel_probe_chunks", chunk_count.to_string()),
                ("parallel_probe_width", width.to_string()),
            ]),
        );
        dispatch.execute_work(
            execution,
            &mut state,
            |state, _| Ok(state.pending.pop_front()),
            {
                let shared = std::sync::Arc::clone(&shared);
                let node_owned = node_owned.clone();
                move |lane_execution, chunk| {
                    let build_ref = shared.as_build_ref();
                    execute_compiled_filtered_join_probe_chunk_from_resident_frame(
                        lane_execution,
                        node_id,
                        &node_owned,
                        &build_ref,
                        chunk,
                    )
                }
            },
            |state, _, output| {
                state.outputs.push(output);
                Ok(())
            },
        )
    };
    match outer {
        Some(dispatch) => run_on(dispatch, execution)?,
        None => {
            AggregateLaneDispatch::with_available_lanes(execution, |dispatch, execution| run_on(dispatch, execution))?
        },
    }
    Ok(state.outputs)
}

fn serial_filtered_probe_frames(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    node: &JoinNode,
    build: &BoundedCompiledFilteredJoinBuildState,
    mut frames: std::collections::VecDeque<ResidentGpuFrame>,
) -> Result<Vec<ResidentGpuFrame>> {
    let mut outputs = Vec::new();
    while let Some(chunk) = frames.pop_front() {
        outputs.push(execute_compiled_filtered_join_probe_chunk_from_resident_frame(
            execution, node_id, node, build, chunk,
        )?);
    }
    Ok(outputs)
}
