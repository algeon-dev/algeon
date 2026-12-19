use std::sync::Arc;

use query_planning::{
    error::Result,
    pipeline::{PipelineTask, ResidentDataForm, ResidentResourceId, ResourceSharing, SinkBoundaryKind},
    plan::{PlanNode, ResultSink},
};

use super::{CompiledGpuResource, CompiledGpuTaskExecutor, CompiledPipelineState, CompiledTaskExecutor};
use crate::exec::{
    bounded::{
        GpuDataFrame, ResidentGpuFrame,
        compiled::{
            frame_stream::{UnionBranchStreamInput, chained_union_frame_stream},
            helpers::{
                attach_task_facts, invalid, limit_node, plan_node, single_input_resource, single_output_resource,
            },
            resource::CompiledGpuResourcePayload,
        },
        cudf_query_error, execute_bounded_unary, execute_bounded_union, materialize_bounded_frame_to_host,
        observe_device_memory_bytes, union_branch_with_output_names,
    },
    operators::execute_limit,
};

impl CompiledGpuTaskExecutor<'_> {
    pub(super) fn execute_limit_task(
        &mut self,
        task: &PipelineTask,
        state: &mut CompiledPipelineState<CompiledGpuResource>,
    ) -> Result<Vec<(ResidentResourceId, CompiledGpuResource)>> {
        let node_id = plan_node(task)?;
        let input = single_input_resource(task)?;
        let output = single_output_resource(task)?;
        let limit = limit_node(self.plan, task, node_id)?;
        let input_frame = match self.take_task_input(task, state, input)? {
            // The fused top-k already applied this limit, offset included;
            // applying it again would skip the offset rows twice.
            CompiledGpuResourcePayload::ResidentFrame { frame, applied_limit } if applied_limit == Some(node_id) => {
                return Ok(vec![(output, CompiledGpuResource::new(*frame))]);
            },
            CompiledGpuResourcePayload::ResidentFrame { frame, .. } => *frame,
            payload => return Err(self.reject_task_input(task, input, payload)?),
        };
        let frame =
            execute_bounded_unary(&mut self.execution, node_id, input_frame.frame, |context, input, metrics| {
                execute_limit(context, limit, input, metrics)
            })
            .map_err(|error| attach_task_facts(error, task, node_id))?;
        Ok(vec![(output, CompiledGpuResource::new(frame))])
    }

    pub(super) fn execute_union_task(
        &mut self,
        task: &PipelineTask,
        state: &mut CompiledPipelineState<CompiledGpuResource>,
    ) -> Result<Vec<(ResidentResourceId, CompiledGpuResource)>> {
        let node_id = plan_node(task)?;
        let output = single_output_resource(task)?;
        let Some(node) = self.plan.node(node_id) else {
            return Err(invalid("compiled union task references a missing plan node")
                .with_fact("compiled_task_id", task.id())
                .with_fact("plan_node_id", node_id));
        };
        if !matches!(node.kind, PlanNode::Union(_)) {
            return Err(invalid("compiled union task does not reference a union plan node")
                .with_fact("compiled_task_id", task.id())
                .with_fact("plan_node_id", node_id)
                .with_fact("pipeline_task_kind", task.kind().as_str()));
        }
        let output_schema = Arc::clone(node.output_schema());
        let output_form = self.resource_data_form(output);
        let single_consume = self.resource_sharing(output) == ResourceSharing::SingleConsume;

        let mut taken = Vec::with_capacity(task.input_resources().len());
        for resource in task.input_resources() {
            match self.take_task_input(task, state, *resource) {
                Ok(payload) => taken.push((*resource, payload)),
                Err(error) => {
                    self.release_taken_payloads(taken)?;
                    return Err(error);
                },
            }
        }

        // When every branch is still a deferred Parquet source stream and the
        // union's single consumer accepts source streams, combine the branches
        // without decoding any branch or allocating device memory here.
        let all_deferred_sources = !taken.is_empty()
            && taken.iter().all(|(_, payload)| {
                matches!(
                    payload,
                    CompiledGpuResourcePayload::JoinLeafLocalParquetSource(_)
                        | CompiledGpuResourcePayload::SourceStreamUnion(_)
                )
            });
        if all_deferred_sources && single_consume && output_form == ResidentDataForm::SourceStream {
            let mut streams = Vec::with_capacity(taken.len());
            for (_, payload) in taken {
                match payload {
                    CompiledGpuResourcePayload::JoinLeafLocalParquetSource(stream) => {
                        streams.push(stream.with_rename_stage(node_id, Arc::clone(&output_schema)));
                    },
                    CompiledGpuResourcePayload::SourceStreamUnion(branch_streams) => {
                        streams.extend(
                            branch_streams
                                .into_iter()
                                .map(|stream| stream.with_rename_stage(node_id, Arc::clone(&output_schema))),
                        );
                    },
                    _ => unreachable!("all_deferred_sources checked above"),
                }
            }
            return Ok(vec![(output, CompiledGpuResource::source_stream_union(streams))]);
        }

        // Preserve eager frame-stream metadata when every branch is already a
        // materialized frame; otherwise chain branches lazily so only one
        // branch is active in device memory at a time.
        let all_resident_frames = !taken.is_empty()
            && taken.iter().all(|(_, payload)| matches!(payload, CompiledGpuResourcePayload::ResidentFrame { .. }));
        if all_resident_frames && single_consume && output_form == ResidentDataForm::FrameStream {
            let mut frames = Vec::with_capacity(taken.len());
            for (_, payload) in taken {
                let CompiledGpuResourcePayload::ResidentFrame { frame, .. } = payload else {
                    unreachable!("all_resident_frames checked above");
                };
                frames.push(union_branch_with_output_names(node_id, *frame, &output_schema)?);
            }
            return Ok(vec![(output, CompiledGpuResource::frame_stream(frames))]);
        }

        let mut branches = Vec::with_capacity(taken.len());
        let mut iter = taken.into_iter();
        while let Some((resource, payload)) = iter.next() {
            let pushed: Result<()> = match payload {
                CompiledGpuResourcePayload::ResidentFrame { frame, .. } => {
                    branches.push(UnionBranchStreamInput::Frame(*frame));
                    Ok(())
                },
                CompiledGpuResourcePayload::ResidentFrameStream(stream) => {
                    branches.push(UnionBranchStreamInput::FrameStream(stream));
                    Ok(())
                },
                CompiledGpuResourcePayload::JoinLeafLocalParquetSource(stream) => {
                    match self.apply_dynamic_filters_to_source_stream(*stream) {
                        Ok(stream) => {
                            branches.push(UnionBranchStreamInput::SourceStream(stream));
                            Ok(())
                        },
                        Err(error) => Err(error),
                    }
                },
                CompiledGpuResourcePayload::SourceStreamUnion(streams) => {
                    let mut result = Ok(());
                    for stream in streams {
                        match self.apply_dynamic_filters_to_source_stream(stream) {
                            Ok(stream) => branches.push(UnionBranchStreamInput::SourceStream(stream)),
                            Err(error) => {
                                result = Err(error);
                                break;
                            },
                        }
                    }
                    result
                },
                CompiledGpuResourcePayload::PendingJoinLeafLocalParquetSource(prefetch) => {
                    branches.push(UnionBranchStreamInput::PendingSourcePrefetch(*prefetch));
                    Ok(())
                },
            };
            if let Err(error) = pushed {
                let _ = resource;
                self.release_union_branches(branches);
                self.release_taken_payloads(iter.collect())?;
                return Err(attach_task_facts(error, task, node_id));
            }
        }

        let num_columns = output_schema.fields().len();
        let stream = chained_union_frame_stream(Some((node_id, Arc::clone(&output_schema))), num_columns, branches);
        if single_consume && matches!(output_form, ResidentDataForm::FrameStream | ResidentDataForm::SourceStream) {
            return Ok(vec![(output, CompiledGpuResource::frame_stream_payload(stream))]);
        }

        let inputs = stream
            .into_remaining_frames_owned(&mut self.execution)
            .map_err(|error| attach_task_facts(error, task, node_id))?;
        let frame = if inputs.is_empty() {
            let empty = self.execution.context().runtime()?.empty_dataframe_from_arrow_schema(&output_schema).map_err(
                |error| {
                    attach_task_facts(
                        cudf_query_error(
                            "query_engine.bounded.union.empty",
                            "failed to build the zero-row output of a union",
                            error,
                        ),
                        task,
                        node_id,
                    )
                },
            )?;
            let empty = GpuDataFrame::new(empty);
            let bytes = observe_device_memory_bytes(&empty, self.execution.metrics())?;
            ResidentGpuFrame::with_device_bytes(empty, bytes)
        } else {
            execute_bounded_union(&mut self.execution, node_id, inputs)
                .map_err(|error| attach_task_facts(error, task, node_id))?
        };
        Ok(vec![(output, CompiledGpuResource::new(frame))])
    }

    fn release_taken_payloads(
        &mut self,
        payloads: Vec<(ResidentResourceId, CompiledGpuResourcePayload)>,
    ) -> Result<()> {
        for (resource, payload) in payloads {
            <Self as CompiledTaskExecutor>::release_resource(self, resource, CompiledGpuResource { payload })?;
        }
        Ok(())
    }

    fn release_union_branches(&mut self, branches: Vec<UnionBranchStreamInput>) {
        for branch in branches {
            match branch {
                UnionBranchStreamInput::Frame(_) | UnionBranchStreamInput::SourceStream(_) => {},
                UnionBranchStreamInput::FrameStream(stream) => stream.release_all(&mut self.execution),
                UnionBranchStreamInput::PendingSourcePrefetch(prefetch) => prefetch.abandon(&mut self.execution),
            }
        }
    }

    pub(super) fn execute_sink_materialize_task(
        &mut self,
        task: &PipelineTask,
        state: &mut CompiledPipelineState<CompiledGpuResource>,
    ) -> Result<Vec<(ResidentResourceId, CompiledGpuResource)>> {
        if self.pipeline.sink().kind() != SinkBoundaryKind::HostArrowMaterialization
            || self.pipeline.sink().input() != task.id()
        {
            return Err(invalid("compiled sink materialize task does not match the pipeline sink boundary")
                .with_fact("compiled_task_id", task.id())
                .with_fact("pipeline_task_kind", task.kind().as_str())
                .with_fact("sink_boundary_task_id", self.pipeline.sink().input())
                .with_fact("sink_boundary_kind", self.pipeline.sink().kind().as_str()));
        }
        if self.host_output.is_some() {
            return Err(invalid("compiled host sink materialized more than once")
                .with_fact("compiled_task_id", task.id())
                .with_fact("pipeline_task_kind", task.kind().as_str()));
        }
        let input = single_input_resource(task)?;
        let ResultSink::HostArrow { input: final_node_id, schema } = self.plan.sink() else {
            return Err(invalid("compiled sink materialize task requires a host Arrow sink")
                .with_fact("compiled_task_id", task.id())
                .with_fact("pipeline_task_kind", task.kind().as_str()));
        };
        let executable_schema = self
            .plan
            .node(*final_node_id)
            .ok_or_else(|| {
                invalid("compiled sink task references a missing final plan node")
                    .with_fact("compiled_task_id", task.id())
                    .with_fact("plan_node_id", final_node_id)
            })?
            .output_schema();
        let input_frame = self.take_frame_input(task, state, input)?;
        let output = materialize_bounded_frame_to_host(
            &mut self.execution,
            input_frame.frame,
            input_frame.device_bytes,
            *final_node_id,
            executable_schema,
            schema,
        )
        .map_err(|error| {
            error
                .with_fact_if_absent("compiled_task_id", task.id())
                .with_fact_if_absent("pipeline_task_kind", task.kind().as_str())
                .with_fact_if_absent("resident_resource_id", input)
                .with_fact_if_absent("plan_node_id", final_node_id)
                .with_fact_if_absent("sink_boundary_kind", self.pipeline.sink().kind().as_str())
        })?;
        // The host batch is not a resident resource; it leaves through
        // `take_host_output` once the scheduler returns.
        self.host_output = Some(output);
        Ok(Vec::new())
    }
}
