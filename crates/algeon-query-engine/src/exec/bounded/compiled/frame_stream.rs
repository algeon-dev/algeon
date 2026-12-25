//! Resident frame streams: the `FrameStream` payload form of a compiled
//! resource.
//!
//! A stream lets a consumer pull frames one at a time, so the producer's
//! whole output need not be resident at once. Frames already yielded belong to the
//! consumer; storage the producer still retains (unread inputs, merge state,
//! finalized frames not yet pulled) belongs to the producer until its
//! `release` runs. Release needs the execution attempt, so a stream payload
//! is never released by plain `Drop`: `CompiledGpuTaskExecutor::release_resource`
//! calls `release_all` for every stream the scheduler returns.

use std::collections::VecDeque;

use arrow::datatypes::SchemaRef as ArrowSchemaRef;
use cudf::DataFrame;
use query_planning::{
    dynamic_filter::{DynamicFilter, DynamicFilterRoute},
    error::Result,
    plan::{FilterNode, NodeId, ProjectionNode},
};
use query_runtime::runtime::{BatchPin, StoredBatch, resident::GpuDataFrame};

use crate::exec::{
    bounded::{
        BoundedExecutionAttempt, BoundedJoinLeafLocalParquetSourcePrefetch, BoundedJoinLeafLocalParquetSourceStream,
        ResidentGpuFrame, join::bounded_join_leaf_local_parquet_source_frame_stream,
        materialize_bounded_join_leaf_local_parquet_source_stream, run_budgeted, union_branch_with_output_names,
    },
    operators::{PreparedDynamicFilter, execute_filter_with_budget},
    retry::run_step,
};

mod projection_rows;
#[cfg(test)]
mod tests;

use projection_rows::{ProjectionInputFrame, ProjectionRowFeedback};

/// Frames a compiled consumer pulls in order.
///
/// Eager payloads hold every frame in `frames`. Lazy payloads hold a
/// `producer` and may also hold a prefix of frames; `next_frame` drains the
/// prefix before asking the producer. Row and byte figures are hints taken at
/// construction and are not updated as frames are pulled.
pub(in crate::exec::bounded) struct ResidentFrameStreamPayload {
    /// Advisory device bytes for one yielded frame. Eager payloads carry
    /// their largest observed frame; producers derive the hint from their
    /// inputs, and `None` when their byte model cannot bound the output.
    /// Join probe sizing and `from_producer` chains read it.
    max_frame_bytes_hint: Option<u64>,
    /// Aggregate byte hint for the whole stream, `None` when unknown. Lazy
    /// transformations retain their input's hint until output frames are
    /// observed; this is not an exact final-output allocation measurement.
    total_bytes_hint: Option<u64>,
    aggregate_num_rows: u64,
    num_columns: usize,
    frames: VecDeque<ResidentGpuFrame>,
    producer: Option<ResidentFrameStreamProducer>,
}

/// Lazy producer behind a resident frame stream payload.
///
/// A yielded frame belongs to the caller. Storage the source still retains,
/// such as unread inputs, build state, or pending outputs, belongs to the
/// source until [`release`](Self::release) runs.
pub(in crate::exec::bounded) trait ResidentFrameStreamSource: Send {
    /// Produces the next frame.
    ///
    /// `Some(Ok(frame))` transfers the frame and its device bytes to the
    /// caller. `Some(Err(_))` reports a failure while the source may still
    /// retain storage. `None` reports exhaustion; some sources release their
    /// retained state before returning `None`, but `None` alone does not mean
    /// the source has released it.
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>>;

    /// Releases storage the source still retains, within the execution attempt
    /// that owns it.
    ///
    /// The owning payload calls this after draining the stream, when a
    /// consumer stops early, and on error paths, so it must be idempotent,
    /// including after the source released itself at exhaustion. Dropping a
    /// source without this call runs only ordinary `Drop` for its fields;
    /// release work that needs the execution attempt does not happen. The
    /// default retains nothing.
    fn release(&mut self, _execution: &mut BoundedExecutionAttempt<'_>) {}

    /// Creates an independent cursor sharing retained input storage. Output
    /// transformations may be replayed; finalized frames need not be retained.
    fn alias(&self) -> Option<Box<dyn ResidentFrameStreamSource>> {
        None
    }

    /// Retained state carrying the stream's complete group-key set before any
    /// per-frame finalization runs, lent without reading it. Producers answer
    /// only when the retained state already names the operator's output
    /// group-key columns; the aggregate columns of those frames are still
    /// merge state.
    fn complete_group_key_state(&self) -> Option<GroupKeyState<'_>> {
        None
    }
}

/// The frames that carry an aggregate output's complete group-key set. A
/// consumer reads them only after it knows it needs the keys, because a read of
/// a stored batch takes a pin.
pub(in crate::exec::bounded) enum GroupKeyState<'a> {
    /// Frames the output holds.
    Frames(Vec<&'a GpuDataFrame>),
    /// Batches of the attempt that a lazy producer retains.
    Stored(Vec<&'a StoredBatch>),
}

/// The frames of a [`GroupKeyState`] while they are read.
pub(in crate::exec::bounded) enum GroupKeyFrames<'a> {
    Held(Vec<&'a GpuDataFrame>),
    Pinned(Vec<BatchPin<'a>>),
}

impl<'a> GroupKeyState<'a> {
    pub(in crate::exec::bounded) fn num_rows(&self) -> usize {
        match self {
            Self::Frames(frames) => frames.iter().map(|frame| frame.num_rows()).sum(),
            Self::Stored(batches) => batches.iter().map(|batch| batch.num_rows()).sum(),
        }
    }

    /// Reads the frames, pinning stored batches in one step ([`run_step`]).
    pub(in crate::exec::bounded) fn read(
        &self,
        execution: &mut BoundedExecutionAttempt<'_>,
    ) -> Result<GroupKeyFrames<'a>> {
        match self {
            Self::Frames(frames) => Ok(GroupKeyFrames::Held(frames.clone())),
            Self::Stored(batches) => {
                run_step(execution, "query_engine.exec.bounded.group_key_state_pin", |execution| {
                    batches.iter().map(|batch| batch.pin(execution.metrics())).collect::<Result<Vec<_>>>()
                })
                .map(GroupKeyFrames::Pinned)
            },
        }
    }
}

impl GroupKeyFrames<'_> {
    pub(in crate::exec::bounded) fn frames(&self) -> Vec<&DataFrame> {
        match self {
            Self::Held(frames) => frames.iter().map(|frame| frame.frame()).collect(),
            Self::Pinned(pins) => pins.iter().map(|pin| pin.frame().frame()).collect(),
        }
    }
}

/// Wrapper that lets the payload release its source once by value
/// while `next_frame` keeps borrowing it.
struct ResidentFrameStreamProducer {
    inner: Option<Box<dyn ResidentFrameStreamSource>>,
}

impl ResidentFrameStreamProducer {
    fn new(inner: Box<dyn ResidentFrameStreamSource>) -> Self {
        Self { inner: Some(inner) }
    }

    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        self.inner.as_mut()?.next_frame(execution)
    }

    fn release(mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        if let Some(mut inner) = self.inner.take() {
            inner.release(execution);
        }
    }
}

impl ResidentFrameStreamPayload {
    pub(in crate::exec::bounded) fn new(frames: Vec<ResidentGpuFrame>) -> Self {
        let total_bytes_hint = frames.iter().fold(0u64, |total, frame| total.saturating_add(frame.device_bytes()));
        let max_frame_bytes_hint = frames.iter().fold(0u64, |max_bytes, frame| max_bytes.max(frame.device_bytes()));
        let aggregate_num_rows =
            frames.iter().fold(0u64, |total, frame| total.saturating_add(frame.frame.num_rows() as u64));
        let num_columns = frames.first().map_or(0, |frame| frame.frame.num_columns());
        Self {
            max_frame_bytes_hint: Some(max_frame_bytes_hint),
            total_bytes_hint: Some(total_bytes_hint),
            aggregate_num_rows,
            num_columns,
            frames: frames.into(),
            producer: None,
        }
    }

    pub(in crate::exec::bounded) fn from_producer(
        max_frame_bytes_hint: Option<u64>,
        total_bytes_hint: Option<u64>,
        aggregate_num_rows: u64,
        num_columns: usize,
        source: Box<dyn ResidentFrameStreamSource>,
    ) -> Self {
        Self {
            max_frame_bytes_hint,
            total_bytes_hint,
            aggregate_num_rows,
            num_columns,
            frames: VecDeque::new(),
            producer: Some(ResidentFrameStreamProducer::new(source)),
        }
    }

    pub(in crate::exec::bounded) fn max_frame_bytes_hint(&self) -> Option<u64> {
        self.max_frame_bytes_hint
    }

    pub(in crate::exec::bounded) fn total_bytes_hint(&self) -> Option<u64> {
        self.total_bytes_hint
    }

    pub(in crate::exec::bounded) fn num_rows(&self) -> u64 {
        self.aggregate_num_rows
    }

    pub(in crate::exec::bounded) fn num_columns(&self) -> usize {
        self.num_columns
    }

    /// The stream's complete group-key set, readable before any frame is
    /// pulled. Eager payloads answer with their already finalized frames; lazy
    /// payloads answer from producer-retained state, so a slow consumer never
    /// forces the whole output resident just to publish a key snapshot.
    pub(in crate::exec::bounded) fn complete_group_key_state(&self) -> Option<GroupKeyState<'_>> {
        match &self.producer {
            Some(producer) => producer.inner.as_ref()?.complete_group_key_state(),
            None => Some(GroupKeyState::Frames(self.frames.iter().map(|frame| &frame.frame).collect())),
        }
    }

    /// An independent cursor over the same content for another consumer.
    ///
    /// An eager alias clones each frame handle, which shares the device
    /// buffers; the copied `device_bytes` therefore counts the same storage
    /// twice as a hint. A lazy alias asks the source for its own cursor and is
    /// `None` when the source cannot replay.
    pub(super) fn try_alias(&self) -> Option<Self> {
        if let Some(producer) = &self.producer {
            return Some(Self::from_producer(
                self.max_frame_bytes_hint,
                self.total_bytes_hint,
                self.aggregate_num_rows,
                self.num_columns,
                producer.inner.as_ref()?.alias()?,
            ));
        }
        let frames = self
            .frames
            .iter()
            .map(|frame| ResidentGpuFrame { frame: frame.frame.clone(), device_bytes: frame.device_bytes() })
            .collect::<Vec<_>>();
        Some(Self::new(frames))
    }

    /// Whether frames are produced on demand; a lazy payload need not hold them all resident.
    pub(in crate::exec::bounded) fn is_lazy(&self) -> bool {
        self.producer.is_some()
    }

    /// `true` only when nothing can be pulled; a lazy stream with no frames
    /// yet is not empty.
    pub(in crate::exec::bounded) fn is_empty(&self) -> bool {
        self.frames.is_empty() && self.producer.is_none()
    }

    /// Frames already resident in the payload. Frames a producer has not
    /// yielded yet are not counted.
    pub(in crate::exec::bounded) fn len(&self) -> usize {
        self.frames.len()
    }

    pub(in crate::exec::bounded) fn next_frame(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
    ) -> Option<Result<ResidentGpuFrame>> {
        if let Some(frame) = self.frames.pop_front() {
            return Some(Ok(frame));
        }
        self.producer.as_mut()?.next_frame(execution)
    }

    pub(in crate::exec::bounded) fn collect_remaining_frames_owned(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
    ) -> Result<Vec<ResidentGpuFrame>> {
        let mut accumulated = Vec::new();
        loop {
            match self.next_frame(execution) {
                Some(Ok(frame)) => accumulated.push(frame),
                Some(Err(error)) => return Err(error),
                None => return Ok(accumulated),
            }
        }
    }

    /// Drains the stream into owned frames and releases the producer on both
    /// the success and the error path, so a failed drain leaves no retained
    /// producer storage behind.
    pub(in crate::exec::bounded) fn into_remaining_frames_owned(
        mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
    ) -> Result<Vec<ResidentGpuFrame>> {
        let result = self.collect_remaining_frames_owned(execution);
        self.release_producer(execution);
        result
    }

    /// Drops the resident frames. Their device memory is released by the
    /// frame handles' own `Drop`, so no execution attempt is needed.
    pub(in crate::exec::bounded) fn release_remaining_frames(&mut self) {
        self.frames.clear();
    }

    /// Releases producer-retained storage. Idempotent; later calls find no
    /// producer.
    pub(in crate::exec::bounded) fn release_producer(&mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        let Some(producer) = self.producer.take() else { return };
        producer.release(execution);
    }

    /// Releases everything the payload still holds. This is the release hook
    /// the executor runs for a stream the scheduler returns.
    pub(in crate::exec::bounded) fn release_all(mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        self.release_remaining_frames();
        self.release_producer(execution);
    }
}

#[derive(Clone)]
enum UnaryMappedResidentFrameStreamOperator {
    Filter(FilterNode),
    /// A filter whose predicate came from a dynamic filter route; executes
    /// like `Filter` and additionally reports post-decode row counts for the
    /// route.
    DynamicFilter {
        filter: PreparedDynamicFilter,
        route: DynamicFilterRoute,
        dynamic_filter: DynamicFilter,
    },
    Projection(ProjectionNode),
}

/// Lazy source that applies one filter or projection to each frame of an
/// input stream as it is pulled, so the operator output is never fully
/// resident unless a consumer collects it.
///
/// A filter yields one frame per input frame. A projection yields one frame
/// per input frame unless the query cap rejects it; the input frame then stays
/// in `projecting` and each pull yields the projection of one row range
/// (`projection_rows`).
struct UnaryMappedResidentFrameStreamSource {
    node_id: NodeId,
    /// `None` after release. Taken by value so the input's own producer is
    /// released through the attempt; a plain drop would skip that release.
    input: Option<ResidentFrameStreamPayload>,
    operator: UnaryMappedResidentFrameStreamOperator,
    /// The input frame of a projection while some of its rows are undelivered.
    projecting: Option<ProjectionInputFrame>,
    row_feedback: ProjectionRowFeedback,
}

impl UnaryMappedResidentFrameStreamSource {
    fn from_filter(node_id: NodeId, input: ResidentFrameStreamPayload, filter: FilterNode) -> Self {
        Self::new(node_id, input, UnaryMappedResidentFrameStreamOperator::Filter(filter))
    }

    fn new(
        node_id: NodeId,
        input: ResidentFrameStreamPayload,
        operator: UnaryMappedResidentFrameStreamOperator,
    ) -> Self {
        Self { node_id, input: Some(input), operator, projecting: None, row_feedback: ProjectionRowFeedback::default() }
    }

    fn from_dynamic_filter(
        node_id: NodeId,
        input: ResidentFrameStreamPayload,
        filter: PreparedDynamicFilter,
        route: DynamicFilterRoute,
        dynamic_filter: DynamicFilter,
    ) -> Self {
        Self::new(
            node_id,
            input,
            UnaryMappedResidentFrameStreamOperator::DynamicFilter { filter, route, dynamic_filter },
        )
    }

    fn from_projection(node_id: NodeId, input: ResidentFrameStreamPayload, projection: ProjectionNode) -> Self {
        Self::new(node_id, input, UnaryMappedResidentFrameStreamOperator::Projection(projection))
    }
}

impl ResidentFrameStreamSource for UnaryMappedResidentFrameStreamSource {
    /// The alias starts at the rows this cursor has not delivered, including the rest of a
    /// frame whose projection is being delivered in row ranges.
    fn alias(&self) -> Option<Box<dyn ResidentFrameStreamSource>> {
        Some(Box::new(Self {
            node_id: self.node_id,
            input: Some(self.input.as_ref()?.try_alias()?),
            operator: self.operator.clone(),
            projecting: self.projecting.as_ref().map(ProjectionInputFrame::alias),
            row_feedback: self.row_feedback,
        }))
    }

    /// A projection yields the next undelivered row range: the rest of the frame in `projecting`,
    /// or the next input frame. The input frame is pulled outside the row-range retry, so a
    /// failure of the input is returned as it is and never retried as a projection failure.
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        let Self { node_id, input, operator, projecting, row_feedback } = self;
        let input = input.as_mut()?;
        let output = loop {
            if let Some(frame) = projecting
                && let UnaryMappedResidentFrameStreamOperator::Projection(projection) = operator
            {
                let output = frame.next_output(execution, *node_id, projection);
                if frame.is_drained() {
                    // The frame is dropped before the consumer takes its last output, so an output
                    // column that aliases an input column has one owner again.
                    let delivered = projecting.take().filter(|_| matches!(output, Some(Ok(_))));
                    if let Some(delivered) = delivered {
                        row_feedback.observe(delivered.smallest_split_rows());
                    }
                }
                if output.is_some() {
                    break output;
                }
            }
            let frame = match input.next_frame(execution) {
                Some(Ok(frame)) => frame,
                Some(Err(error)) => break Some(Err(error)),
                None => break None,
            };
            let input_rows = frame.frame.num_rows() as u64;
            match operator {
                UnaryMappedResidentFrameStreamOperator::Projection(_) => {
                    *projecting = Some(ProjectionInputFrame::new(frame, row_feedback.max_rows()));
                },
                UnaryMappedResidentFrameStreamOperator::Filter(filter) => {
                    break Some(run_budgeted(
                        execution,
                        *node_id,
                        "compiled_filter",
                        frame.frame,
                        |context, input, token, metrics| {
                            execute_filter_with_budget(context, filter, input, token, metrics)
                        },
                    ));
                },
                UnaryMappedResidentFrameStreamOperator::DynamicFilter { filter, route, dynamic_filter } => {
                    let output = run_budgeted(
                        execution,
                        *node_id,
                        "compiled_filter",
                        frame.frame,
                        |context, input, token, metrics| filter.execute(context, input, token, metrics),
                    );
                    if let Ok(output) = &output {
                        execution.metrics().record_dynamic_filter_post_decode_rows(
                            route,
                            dynamic_filter,
                            Some(input_rows),
                            Some(output.frame.num_rows() as u64),
                        );
                    }
                    break Some(output);
                },
            }
        };
        if output.is_none() {
            // Exhaustion releases the input at once so its retained
            // storage does not wait for the owning payload's release.
            self.release(execution);
        }
        output
    }

    fn release(&mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        self.projecting = None;
        if let Some(input) = self.input.take() {
            input.release_all(execution);
        }
    }
}

/// Wraps `stream` in a lazy filter. The input's row and byte hints are kept:
/// a filter can only shrink its input, so they remain upper bounds for the
/// consumers that size work from them.
pub(super) fn map_filter_resident_frame_stream(
    node_id: NodeId,
    stream: ResidentFrameStreamPayload,
    filter: FilterNode,
) -> ResidentFrameStreamPayload {
    let max_frame_bytes_hint = stream.max_frame_bytes_hint();
    let total_bytes_hint = stream.total_bytes_hint();
    let aggregate_num_rows = stream.num_rows();
    let num_columns = stream.num_columns();
    ResidentFrameStreamPayload::from_producer(
        max_frame_bytes_hint,
        total_bytes_hint,
        aggregate_num_rows,
        num_columns,
        Box::new(UnaryMappedResidentFrameStreamSource::from_filter(node_id, stream, filter)),
    )
}

pub(super) fn map_dynamic_filter_resident_frame_stream(
    node_id: NodeId,
    stream: ResidentFrameStreamPayload,
    filter: PreparedDynamicFilter,
    route: DynamicFilterRoute,
    dynamic_filter: DynamicFilter,
) -> ResidentFrameStreamPayload {
    let max_frame_bytes_hint = stream.max_frame_bytes_hint();
    let total_bytes_hint = stream.total_bytes_hint();
    let aggregate_num_rows = stream.num_rows();
    let num_columns = stream.num_columns();
    ResidentFrameStreamPayload::from_producer(
        max_frame_bytes_hint,
        total_bytes_hint,
        aggregate_num_rows,
        num_columns,
        Box::new(UnaryMappedResidentFrameStreamSource::from_dynamic_filter(
            node_id,
            stream,
            filter,
            route,
            dynamic_filter,
        )),
    )
}

/// Wraps `stream` in a lazy projection. Row hints carry over unchanged; the
/// column count comes from the projection schema, while the byte hints stay
/// the input's because the projected width is not modelled here.
pub(super) fn map_projection_resident_frame_stream(
    node_id: NodeId,
    stream: ResidentFrameStreamPayload,
    projection: ProjectionNode,
) -> ResidentFrameStreamPayload {
    let max_frame_bytes_hint = stream.max_frame_bytes_hint();
    let total_bytes_hint = stream.total_bytes_hint();
    let aggregate_num_rows = stream.num_rows();
    let num_columns = projection.output_schema().fields().len();
    ResidentFrameStreamPayload::from_producer(
        max_frame_bytes_hint,
        total_bytes_hint,
        aggregate_num_rows,
        num_columns,
        Box::new(UnaryMappedResidentFrameStreamSource::from_projection(node_id, stream, projection)),
    )
}

/// One branch queued inside a lazy union frame stream.
///
/// Deferred source streams are converted to pull streams only when their branch
/// becomes active, so read-ahead state and decoded frames stay bounded to one
/// branch at a time and each finished branch releases before the next starts.
pub(super) enum UnionBranchStreamInput {
    Frame(ResidentGpuFrame),
    FrameStream(ResidentFrameStreamPayload),
    SourceStream(BoundedJoinLeafLocalParquetSourceStream),
    PendingSourcePrefetch(BoundedJoinLeafLocalParquetSourcePrefetch),
}

/// Pulls union branches in order.
///
/// A source branch whose row groups were all pruned yields no frame. When no
/// branch yields one, the stream ends with the first such branch's empty
/// frame instead, as a single pruned leaf does, so consumers that need the
/// input schema (a join build, a preserved outer side) still receive it.
struct ChainedUnionFrameStreamSource {
    rename: Option<(NodeId, ArrowSchemaRef)>,
    active: Option<ResidentFrameStreamPayload>,
    pending: VecDeque<UnionBranchStreamInput>,
    yielded: bool,
    pruned: Option<BoundedJoinLeafLocalParquetSourceStream>,
}

impl ChainedUnionFrameStreamSource {
    fn rename_frame(&mut self, frame: ResidentGpuFrame) -> Result<ResidentGpuFrame> {
        self.yielded = true;
        match &self.rename {
            Some((node_id, output_schema)) => union_branch_with_output_names(*node_id, frame, output_schema),
            None => Ok(frame),
        }
    }
}

impl ResidentFrameStreamSource for ChainedUnionFrameStreamSource {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        loop {
            if let Some(active) = self.active.as_mut() {
                match active.next_frame(execution) {
                    Some(Ok(frame)) => return Some(self.rename_frame(frame)),
                    Some(Err(error)) => return Some(Err(error)),
                    None => {
                        if let Some(active) = self.active.take() {
                            active.release_all(execution);
                        }
                    },
                }
            }
            let Some(next) = self.pending.pop_front() else {
                let pruned = self.pruned.take().filter(|_| !self.yielded)?;
                return Some(
                    materialize_bounded_join_leaf_local_parquet_source_stream(execution, pruned)
                        .and_then(|frame| self.rename_frame(frame)),
                );
            };
            match next {
                UnionBranchStreamInput::Frame(frame) => return Some(self.rename_frame(frame)),
                UnionBranchStreamInput::FrameStream(stream) => self.active = Some(stream),
                UnionBranchStreamInput::SourceStream(stream) if stream.chunk_count() == 0 => {
                    self.pruned.get_or_insert(stream);
                },
                UnionBranchStreamInput::SourceStream(stream) => {
                    self.active = Some(bounded_join_leaf_local_parquet_source_frame_stream(execution, stream));
                },
                UnionBranchStreamInput::PendingSourcePrefetch(prefetch) => {
                    return Some(prefetch.finish(execution).and_then(|frame| self.rename_frame(frame)));
                },
            }
        }
    }

    fn release(&mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        if let Some(active) = self.active.take() {
            active.release_all(execution);
        }
        while let Some(branch) = self.pending.pop_front() {
            match branch {
                UnionBranchStreamInput::Frame(_) | UnionBranchStreamInput::SourceStream(_) => {},
                UnionBranchStreamInput::FrameStream(stream) => stream.release_all(execution),
                UnionBranchStreamInput::PendingSourcePrefetch(prefetch) => prefetch.abandon(execution),
            }
        }
    }
}

/// Chains union branches lazily in branch order without materializing branches
/// simultaneously. When `rename` is `Some`, each yielded frame's columns are
/// aligned to the union's output schema names.
pub(super) fn chained_union_frame_stream(
    rename: Option<(NodeId, ArrowSchemaRef)>,
    num_columns: usize,
    branches: Vec<UnionBranchStreamInput>,
) -> ResidentFrameStreamPayload {
    let mut max_frame_bytes_hint: Option<u64> = None;
    let mut total_bytes_hint: Option<u64> = Some(0);
    let mut aggregate_num_rows = 0_u64;
    for branch in &branches {
        match branch {
            UnionBranchStreamInput::Frame(frame) => {
                let bytes = frame.device_bytes();
                max_frame_bytes_hint = Some(max_frame_bytes_hint.map_or(bytes, |max| max.max(bytes)));
                total_bytes_hint = total_bytes_hint.map(|total| total.saturating_add(bytes));
                aggregate_num_rows = aggregate_num_rows.saturating_add(frame.frame.num_rows() as u64);
            },
            UnionBranchStreamInput::FrameStream(stream) => {
                if let Some(bytes) = stream.max_frame_bytes_hint() {
                    max_frame_bytes_hint = Some(max_frame_bytes_hint.map_or(bytes, |max| max.max(bytes)));
                }
                total_bytes_hint =
                    total_bytes_hint.zip(stream.total_bytes_hint()).map(|(total, bytes)| total.saturating_add(bytes));
                aggregate_num_rows = aggregate_num_rows.saturating_add(stream.num_rows());
            },
            UnionBranchStreamInput::SourceStream(stream) => {
                let branch_max = stream.chunks().iter().filter_map(|chunk| chunk.estimated_source_read_bytes).max();
                if let Some(bytes) = branch_max {
                    max_frame_bytes_hint = Some(max_frame_bytes_hint.map_or(bytes, |max| max.max(bytes)));
                }
                total_bytes_hint = total_bytes_hint
                    .zip(stream.estimated_source_read_bytes())
                    .map(|(total, bytes)| total.saturating_add(bytes));
                aggregate_num_rows = aggregate_num_rows.saturating_add(stream.estimated_source_rows().unwrap_or(0));
            },
            UnionBranchStreamInput::PendingSourcePrefetch(_) => {
                total_bytes_hint = None;
            },
        }
    }
    ResidentFrameStreamPayload::from_producer(
        max_frame_bytes_hint,
        total_bytes_hint,
        aggregate_num_rows,
        num_columns,
        Box::new(ChainedUnionFrameStreamSource {
            rename,
            active: None,
            pending: branches.into(),
            yielded: false,
            pruned: None,
        }),
    )
}

/// Chains deferred Parquet leaf streams that already carry any required union
/// rename and post-union unary stages into one lazy frame stream.
pub(super) fn chained_source_streams_frame_stream(
    streams: Vec<BoundedJoinLeafLocalParquetSourceStream>,
    num_columns: usize,
) -> ResidentFrameStreamPayload {
    chained_union_frame_stream(
        None,
        num_columns,
        streams.into_iter().map(UnionBranchStreamInput::SourceStream).collect(),
    )
}
