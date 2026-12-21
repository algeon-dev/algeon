//! Aggregates over an input that arrives in pieces: resident frames or a deferred Parquet leaf.
//!
//! An aggregate whose partial states merge accumulates them while the input arrives
//! (`accumulation.rs`, `source.rs`). One that needs every row of a group at once waits for the
//! whole input (`whole_input.rs`).

use std::collections::VecDeque;

use arrow::datatypes::SchemaRef as ArrowSchemaRef;
use query_runtime::runtime::StoredBatch;

use super::{
    AggregateNode, BoundedExecutionAttempt, BoundedJoinLeafLocalParquetSourceStream, NodeId,
    ResidentFrameStreamPayload, ResidentGpuFrame, Result, SourceAggregateTopK,
    accumulation::{AggregateAccumulation, AggregateTarget, BatchKind, InputShare, next_use},
    aggregate_spec_requires_whole_input,
    source::accumulate_sources,
    whole_input::{aggregate_statistical_partials, aggregate_whole_input},
};
use crate::exec::{
    bounded::{
        compiled::{CompiledGpuResource, lanes::AggregateLaneDispatch},
        join::bounded_join_leaf_local_parquet_source_frame_stream,
    },
    operators::should_execute_gpu_native_statistical_partial_aggregate,
};

/// Aggregates a stream of resident frames into the final output.
///
/// Consumes the stream. Frames that were not pulled and whatever its producer retains are released
/// on every path.
pub(in crate::exec::bounded) fn execute_compiled_bounded_aggregate_from_stream(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
    mut inputs: ResidentFrameStreamPayload,
    preserve_output_stream: bool,
) -> Result<CompiledGpuResource> {
    let output = aggregate_frames(
        execution,
        node_id,
        aggregate,
        input_schema,
        output_schema,
        &mut inputs,
        preserve_output_stream,
    );
    inputs.release_all(execution);
    output
}

fn aggregate_frames(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
    inputs: &mut ResidentFrameStreamPayload,
    preserve_output_stream: bool,
) -> Result<CompiledGpuResource> {
    if should_execute_gpu_native_statistical_partial_aggregate(execution.context(), &aggregate.spec) {
        return aggregate_statistical_partials(execution, node_id, aggregate, input_schema, output_schema, inputs)
            .map(CompiledGpuResource::new);
    }
    if aggregate_spec_requires_whole_input(&aggregate.spec) {
        let frames = inputs.collect_remaining_frames_owned(execution)?;
        return aggregate_whole_input(
            execution,
            node_id,
            aggregate,
            input_schema,
            output_schema,
            frames,
            preserve_output_stream,
        );
    }
    let target = AggregateTarget::new(node_id, aggregate, input_schema, output_schema)?;
    let mut accumulation = AggregateAccumulation::new(execution, &target)?;
    // A global aggregate has one partition, whatever its input holds.
    let uncut_bytes = if target.is_global() { None } else { Some(accumulation.uncharged_input_bytes()) };
    let mut frames = InputFrames::pull_first(execution, inputs, uncut_bytes)?;
    if !frames.whole_known {
        accumulation.input_end_is_unknown();
    }
    while let Some(frame) = frames.next(execution)? {
        let share = InputShare { part: frame.frame.num_rows() as u64, whole: frames.whole_rows };
        accumulation.push_frame(execution, frame, share)?;
    }
    accumulation.finish(execution, None, preserve_output_stream)
}

/// The frames of a stream, with the first ones pulled before any of them is cut.
///
/// The partition counts come from the rows of the whole input. A payload that holds its frames
/// knows them. A producer declares the rows of its own input, and a join returns fewer or more than
/// that by any factor. The counts then come from as many frames as may wait without a charge, and a
/// longer input raises the count of its state partitions when they outgrow their target.
struct InputFrames<'a> {
    first: VecDeque<StoredBatch>,
    rest: &'a mut ResidentFrameStreamPayload,
    /// Rows of the whole input, or of the frames pulled first when a producer makes the rest.
    whole_rows: u64,
    /// Whether `whole_rows` counts the whole input.
    whole_known: bool,
}

impl<'a> InputFrames<'a> {
    /// Pulls frames until they pass `max_bytes` or the input ends. Pulls none without a limit.
    fn pull_first(
        execution: &mut BoundedExecutionAttempt<'_>,
        rest: &'a mut ResidentFrameStreamPayload,
        max_bytes: Option<u64>,
    ) -> Result<Self> {
        let whole_known = !rest.is_lazy();
        let held_rows = if whole_known { rest.num_rows() } else { 0 };
        let mut frames = Self { first: VecDeque::new(), rest, whole_rows: 0, whole_known };
        let mut bytes = 0;
        while max_bytes.is_some_and(|max| bytes <= max) {
            let Some(frame) = frames.pull(execution)? else {
                frames.whole_known = true;
                return Ok(frames);
            };
            let frame_bytes = frame.device_bytes();
            bytes += frame_bytes;
            frames.whole_rows += frame.frame.num_rows() as u64;
            let next_use = next_use(BatchKind::InputFrame, frames.first.len());
            frames.first.push_back(execution.batches()?.insert(frame.frame, frame_bytes, next_use));
        }
        frames.whole_rows = frames.whole_rows.max(held_rows);
        Ok(frames)
    }

    fn next(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Result<Option<ResidentGpuFrame>> {
        let Some(first) = self.first.front() else { return self.pull(execution) };
        let frame = execution.stored_frame(first, "query_engine.exec.bounded.aggregate_frame_stream")?;
        self.first.pop_front();
        Ok(Some(frame))
    }

    fn pull(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Result<Option<ResidentGpuFrame>> {
        let Some(frame) = self.rest.next_frame(execution) else { return Ok(None) };
        execution.context().check_cancellation("query_engine.exec.bounded.aggregate_frame_stream")?;
        frame.map(Some)
    }
}

/// Aggregates a deferred Parquet leaf into the final output.
///
/// `dispatch` holds the lanes of the compiled run. Without one, the aggregate takes the lanes that
/// are free. `preserve_output_stream` asks for one lazily finalized frame per partition instead of
/// one frame. `topk` is the sort and limit that directly follow the aggregate.
#[expect(clippy::too_many_arguments, reason = "compiled aggregate carries its source and borrowed run lanes")]
pub(in crate::exec::bounded) fn execute_compiled_bounded_aggregate_from_source_stream(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
    stream: BoundedJoinLeafLocalParquetSourceStream,
    preserve_output_stream: bool,
    dispatch: Option<&AggregateLaneDispatch>,
    topk: Option<&SourceAggregateTopK<'_>>,
) -> Result<CompiledGpuResource> {
    execute_compiled_bounded_aggregate_from_source_streams(
        execution,
        node_id,
        aggregate,
        input_schema,
        output_schema,
        vec![stream],
        preserve_output_stream,
        dispatch,
        topk,
    )
}

/// Aggregates one or more deferred Parquet leaves (for example branches of a
/// schema-evolution union) into the final output using one shared accumulation.
#[expect(clippy::too_many_arguments, reason = "compiled aggregate carries its sources and borrowed run lanes")]
pub(in crate::exec::bounded) fn execute_compiled_bounded_aggregate_from_source_streams(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    aggregate: &AggregateNode,
    input_schema: &ArrowSchemaRef,
    output_schema: &ArrowSchemaRef,
    streams: Vec<BoundedJoinLeafLocalParquetSourceStream>,
    preserve_output_stream: bool,
    dispatch: Option<&AggregateLaneDispatch>,
    topk: Option<&SourceAggregateTopK<'_>>,
) -> Result<CompiledGpuResource> {
    if aggregate_spec_requires_whole_input(&aggregate.spec) {
        let mut frames = Vec::new();
        for stream in streams {
            frames.extend(
                bounded_join_leaf_local_parquet_source_frame_stream(execution, stream)
                    .into_remaining_frames_owned(execution)?,
            );
        }
        return aggregate_whole_input(
            execution,
            node_id,
            aggregate,
            input_schema,
            output_schema,
            frames,
            preserve_output_stream,
        );
    }
    let target = AggregateTarget::new(node_id, aggregate, input_schema, output_schema)?;
    let max_concurrent_chunks =
        streams.iter().map(BoundedJoinLeafLocalParquetSourceStream::planned_concurrent_chunks).min().unwrap_or(1);
    let accumulate = |dispatch: &AggregateLaneDispatch, execution: &mut BoundedExecutionAttempt<'_>| {
        let dispatch = dispatch.limited_to(max_concurrent_chunks);
        accumulate_sources(execution, &target, streams, &dispatch, topk, preserve_output_stream)
    };
    match dispatch {
        Some(dispatch) => accumulate(dispatch, execution),
        None => AggregateLaneDispatch::with_available_lanes(execution, accumulate),
    }
}
