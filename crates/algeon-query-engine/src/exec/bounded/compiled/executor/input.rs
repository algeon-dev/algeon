use query_planning::{
    error::{QueryError, Result},
    pipeline::{PipelineTask, PipelineTaskKind, ResidentDataForm, ResidentResourceId, ResourceSharing},
    plan::NodeId,
};

use super::{CompiledGpuResource, CompiledGpuTaskExecutor, CompiledPipelineState, CompiledTaskExecutor};
use crate::exec::{
    bounded::{
        BoundedExecutionAttempt, GpuDataFrame, ResidentGpuFrame, attach_budget_token_failure_facts,
        compiled::{
            ResidentFrameStreamPayload,
            frame_stream::chained_source_streams_frame_stream,
            helpers::{invalid, plan_node},
            resource::CompiledGpuResourcePayload,
        },
        cudf_query_error, execution_budget_token_for_boundary,
        materialize_bounded_join_leaf_local_parquet_source_stream, observe_device_memory_bytes,
    },
    retry::run_step,
};

/// Operation of a wait between runs of a unary output concatenation.
const UNARY_OUTPUT_STAGE: &str = "query_engine.exec.bounded.unary_output_concat_step";

impl CompiledGpuTaskExecutor<'_> {
    /// Hands `task` one input under the resource's compiled sharing contract.
    ///
    /// The sole consumer of a resource takes the stored payload. A consumer of
    /// a shared resource gets its own view and leaves the payload stored for
    /// the others: a frame snapshot over the same device storage, or a stream
    /// alias over the producer's retained storage. A deferred source read is
    /// copied for a consumer only when the contract declares independent
    /// cursors, because each copy reads the source again.
    pub(super) fn take_task_input(
        &mut self,
        task: &PipelineTask,
        state: &mut CompiledPipelineState<CompiledGpuResource>,
        resource: ResidentResourceId,
    ) -> Result<CompiledGpuResourcePayload> {
        if state.can_consume_task_input_resource(task, resource) {
            return Ok(state.consume_task_input_resource(task, resource)?.payload);
        }
        self.apply_ready_dynamic_filters_to_shared_source_resource(state, resource)?;
        let stored = state.resource_payload(resource)?;
        let sharing = self.resource_sharing(resource);
        match &stored.payload {
            CompiledGpuResourcePayload::ResidentFrame { frame, applied_limit } => {
                Ok(CompiledGpuResourcePayload::ResidentFrame {
                    frame: Box::new(ResidentGpuFrame::with_device_bytes(frame.frame.clone(), frame.device_bytes())),
                    applied_limit: *applied_limit,
                })
            },
            CompiledGpuResourcePayload::ResidentFrameStream(stream) => {
                stream.try_alias().map(CompiledGpuResourcePayload::ResidentFrameStream).ok_or_else(|| {
                    shared_input_error(
                        "compiled shared frame stream cannot open a consumer cursor",
                        task,
                        resource,
                        stored,
                    )
                })
            },
            CompiledGpuResourcePayload::JoinLeafLocalParquetSource(stream)
                if sharing == ResourceSharing::IndependentCursorStream =>
            {
                Ok(CompiledGpuResourcePayload::JoinLeafLocalParquetSource(stream.clone()))
            },
            CompiledGpuResourcePayload::SourceStreamUnion(streams)
                if sharing == ResourceSharing::IndependentCursorStream =>
            {
                Ok(CompiledGpuResourcePayload::SourceStreamUnion(streams.clone()))
            },
            CompiledGpuResourcePayload::JoinLeafLocalParquetSource(_)
            | CompiledGpuResourcePayload::SourceStreamUnion(_)
            | CompiledGpuResourcePayload::PendingJoinLeafLocalParquetSource(_) => Err(shared_input_error(
                "compiled shared resource holds a deferred source read its consumers may not replay",
                task,
                resource,
                stored,
            )),
        }
    }

    /// Takes an input of a task that reads one complete resident frame.
    pub(super) fn take_frame_input(
        &mut self,
        task: &PipelineTask,
        state: &mut CompiledPipelineState<CompiledGpuResource>,
        resource: ResidentResourceId,
    ) -> Result<ResidentGpuFrame> {
        match self.take_task_input(task, state, resource)? {
            CompiledGpuResourcePayload::ResidentFrame { frame, .. } => Ok(*frame),
            payload => Err(self.reject_task_input(task, resource, payload)?),
        }
    }

    /// Releases an input whose form the task cannot read and returns the
    /// contract error. The compiled contract gives every consumer a form it
    /// accepts, so reaching this means a producer broke its declared form.
    pub(super) fn reject_task_input(
        &mut self,
        task: &PipelineTask,
        resource: ResidentResourceId,
        payload: CompiledGpuResourcePayload,
    ) -> Result<QueryError> {
        let payload = CompiledGpuResource { payload };
        let error = invalid("compiled task received an input form it does not accept")
            .with_fact("compiled_task_id", task.id())
            .with_fact("pipeline_task_kind", task.kind().as_str())
            .with_fact("resident_resource_id", resource)
            .with_fact("payload_form", payload.form_name());
        <Self as CompiledTaskExecutor>::release_resource(self, resource, payload)?;
        Ok(error)
    }

    /// Settles a task output into the form its compiled resource contract
    /// declares before the output is stored.
    ///
    /// A deferred source read the contract does not let consumers take as is
    /// is read once here into one resident frame, and a lazy stream that
    /// several consumers share immutably is collected once into its chunks.
    /// Neither leaves a consumer to replay the producer. The frame stream
    /// of a unary or unnest task for a frame resource is pulled and concatenated in stream order;
    /// a frame stream from any other task for a frame resource breaks the
    /// contract.
    pub(super) fn settle_task_output(
        &mut self,
        task: &PipelineTask,
        resource: ResidentResourceId,
        output: CompiledGpuResource,
    ) -> Result<CompiledGpuResource> {
        let form = self.resource_data_form(resource);
        let sharing = self.resource_sharing(resource);
        match output.payload {
            CompiledGpuResourcePayload::JoinLeafLocalParquetSource(stream)
                if form != ResidentDataForm::SourceStream =>
            {
                let stream = self.apply_dynamic_filters_to_source_stream(*stream)?;
                materialize_bounded_join_leaf_local_parquet_source_stream(&mut self.execution, stream)
                    .map(CompiledGpuResource::new)
            },
            CompiledGpuResourcePayload::SourceStreamUnion(streams) if form != ResidentDataForm::SourceStream => {
                let node_id = plan_node(task)?;
                let num_columns = self.plan.node(node_id).map_or(0, |node| node.output_schema().fields().len());
                let streams = streams
                    .into_iter()
                    .map(|stream| self.apply_dynamic_filters_to_source_stream(stream))
                    .collect::<Result<Vec<_>>>()?;
                let stream = chained_source_streams_frame_stream(streams, num_columns);
                if form == ResidentDataForm::Frame {
                    self.settle_unary_frame_stream(node_id, stream).map(CompiledGpuResource::new)
                } else if sharing == ResourceSharing::SharedImmutableFrame {
                    stream.into_remaining_frames_owned(&mut self.execution).map(CompiledGpuResource::frame_stream)
                } else {
                    Ok(CompiledGpuResource::frame_stream_payload(stream))
                }
            },
            CompiledGpuResourcePayload::PendingJoinLeafLocalParquetSource(prefetch)
                if form != ResidentDataForm::SourceStream || sharing != ResourceSharing::SingleConsume =>
            {
                prefetch.finish(&mut self.execution).map(CompiledGpuResource::new)
            },
            CompiledGpuResourcePayload::ResidentFrameStream(stream)
                if form == ResidentDataForm::Frame
                    && matches!(task.kind(), PipelineTaskKind::Unary | PipelineTaskKind::Unnest) =>
            {
                let node_id = plan_node(task)?;
                self.settle_unary_frame_stream(node_id, stream).map(CompiledGpuResource::new)
            },
            CompiledGpuResourcePayload::ResidentFrameStream(stream) if form == ResidentDataForm::Frame => {
                let output = CompiledGpuResource::frame_stream_payload(stream);
                let error = invalid("compiled task produced a frame stream for a frame resource")
                    .with_fact("compiled_task_id", task.id())
                    .with_fact("pipeline_task_kind", task.kind().as_str())
                    .with_fact("resident_resource_id", resource);
                <Self as CompiledTaskExecutor>::release_resource(self, resource, output)?;
                Err(error)
            },
            CompiledGpuResourcePayload::ResidentFrameStream(stream)
                if sharing == ResourceSharing::SharedImmutableFrame && stream.is_lazy() =>
            {
                stream.into_remaining_frames_owned(&mut self.execution).map(CompiledGpuResource::frame_stream)
            },
            payload => Ok(CompiledGpuResource { payload }),
        }
    }

    /// Pulls every frame of a unary or unnest task's output stream and concatenates them in stream order.
    /// The pulled frames stay until the concatenation succeeds, so a rejected concatenation runs
    /// again as one step.
    fn settle_unary_frame_stream(
        &mut self,
        node_id: NodeId,
        stream: ResidentFrameStreamPayload,
    ) -> Result<ResidentGpuFrame> {
        let mut frames = stream.into_remaining_frames_owned(&mut self.execution)?;
        match frames.len() {
            0 => {
                let schema = self
                    .plan
                    .node(node_id)
                    .ok_or_else(|| {
                        invalid("compiled unary task references a missing plan node").with_fact("plan_node_id", node_id)
                    })?
                    .output_schema();
                let frame =
                    self.execution.context().runtime()?.empty_dataframe_from_arrow_schema(schema).map_err(|error| {
                        cudf_query_error(
                            "query_engine.bounded.unary_output.empty",
                            "failed to build the zero-row output of a unary stream",
                            error,
                        )
                        .with_fact("node_id", node_id)
                    })?;
                let frame = GpuDataFrame::new(frame);
                let bytes = observe_device_memory_bytes(&frame, self.execution.metrics())?;
                Ok(ResidentGpuFrame::with_device_bytes(frame, bytes))
            },
            1 => Ok(frames.pop().expect("one frame checked")),
            _ => {
                let frames = frames.into_iter().map(|frame| frame.frame).collect::<Vec<_>>();
                run_step(&mut self.execution, UNARY_OUTPUT_STAGE, |execution| {
                    concatenate_unary_output(execution, node_id, &frames)
                })
            },
        }
    }
}

fn concatenate_unary_output(
    execution: &BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    frames: &[GpuDataFrame],
) -> Result<ResidentGpuFrame> {
    let (first, rest) = frames.split_first().expect("a concatenation has an input");
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        "unary_output_concat",
        "query_engine.bounded.unary_output.concatenate.budget_token",
        "failed to create unary output concatenation budget token",
    )?;
    let rest = rest.iter().map(GpuDataFrame::frame).collect::<Vec<_>>();
    let output = first.frame().on(token.exec()).concat_many(&rest).map_err(|error| {
        attach_budget_token_failure_facts(
            cudf_query_error(
                "query_engine.bounded.unary_output.concatenate",
                "failed to concatenate the frames of a unary stream",
                error,
            )
            .with_fact("node_id", node_id)
            .with_fact("input_count", frames.len()),
            &token,
        )
    })?;
    let output = GpuDataFrame::new(output);
    let bytes = observe_device_memory_bytes(&output, execution.metrics())?;
    Ok(ResidentGpuFrame::with_device_bytes(output, bytes))
}

fn shared_input_error(
    message: &'static str,
    task: &PipelineTask,
    resource: ResidentResourceId,
    stored: &CompiledGpuResource,
) -> QueryError {
    invalid(message)
        .with_fact("compiled_task_id", task.id())
        .with_fact("pipeline_task_kind", task.kind().as_str())
        .with_fact("resident_resource_id", resource)
        .with_fact("payload_form", stored.form_name())
}
