use std::{ops::Range, time::Instant};

use cudf::{
    DataFrame, DuplicateKeepOption, TypeId,
    frame::dataframe::DropDuplicatesOptions,
    ops::expr::{col, lit},
};
use query_planning::{
    error::Result,
    naming::DATAFUSION_ORDER_COLUMN_PREFIX,
    pipeline::{PipelineTask, ResidentResourceId},
    plan::{NodeId, PlanNode, UnnestNode},
};
use query_runtime::{native_error::cudf_query_error, runtime::resident::GpuDataFrame};

use super::{CompiledGpuResource, CompiledGpuTaskExecutor, CompiledPipelineState};
use crate::exec::{
    bounded::{
        BoundedExecutionAttempt, BoundedPartitionTargetPolicy, ResidentGpuFrame, attach_budget_token_failure_facts,
        compiled::{
            ResidentFrameStreamPayload,
            frame_stream::{ResidentFrameStreamSource, chained_source_streams_frame_stream},
            helpers::{attach_task_facts, invalid, plan_node, single_input_resource, single_output_resource},
            resource::CompiledGpuResourcePayload,
        },
        execution_budget_token_for_boundary, observe_device_memory_bytes,
    },
    order::datafusion_order_columns,
    retry::{RetryWork, run_step},
};

const SIZING_STAGE: &str = "query_engine.exec.bounded.unnest_sizing_step";
const EXPLODE_STAGE: &str = "query_engine.exec.bounded.unnest_slice";

/// Bytes a string or list row adds beside its payload: its offset, which is
/// four or eight bytes, and its validity bit.
const VARIABLE_WIDTH_ROW_BYTES: i64 = 9;

impl CompiledGpuTaskExecutor<'_> {
    pub(super) fn execute_unnest_task(
        &mut self,
        task: &PipelineTask,
        state: &mut CompiledPipelineState<CompiledGpuResource>,
    ) -> Result<Vec<(ResidentResourceId, CompiledGpuResource)>> {
        let node_id = plan_node(task)?;
        let input = single_input_resource(task)?;
        let output = single_output_resource(task)?;
        let Some((PlanNode::Unnest(unnest), num_columns)) =
            self.plan.node(node_id).map(|node| (&node.kind, node.output_schema().fields().len()))
        else {
            return Err(invalid("compiled unnest task does not reference an unnest node")
                .with_fact("compiled_task_id", task.id())
                .with_fact("plan_node_id", node_id));
        };
        let stream = match self.take_task_input(task, state, input)? {
            CompiledGpuResourcePayload::ResidentFrame { frame, .. } => ResidentFrameStreamPayload::new(vec![*frame]),
            CompiledGpuResourcePayload::ResidentFrameStream(stream) => stream,
            CompiledGpuResourcePayload::JoinLeafLocalParquetSource(stream) => {
                let stream = self
                    .apply_dynamic_filters_to_source_stream(*stream)
                    .map_err(|error| attach_task_facts(error, task, node_id))?;
                chained_source_streams_frame_stream(vec![stream], num_columns)
            },
            CompiledGpuResourcePayload::SourceStreamUnion(streams) => {
                let streams = streams
                    .into_iter()
                    .map(|stream| self.apply_dynamic_filters_to_source_stream(stream))
                    .collect::<Result<Vec<_>>>()
                    .map_err(|error| attach_task_facts(error, task, node_id))?;
                chained_source_streams_frame_stream(streams, num_columns)
            },
            // Only a source that feeds a join directly starts a prefetch.
            payload @ CompiledGpuResourcePayload::PendingJoinLeafLocalParquetSource(_) => {
                return Err(self.reject_task_input(task, input, payload)?);
            },
        };
        let source = UnnestFrameStreamSource { node_id, unnest: unnest.clone(), input: Some(stream), active: None };
        // The list lengths are read frame by frame, so nothing bounds the
        // rows or bytes of the whole output here.
        let stream = ResidentFrameStreamPayload::from_producer(None, None, 0, num_columns, Box::new(source));
        Ok(vec![(output, CompiledGpuResource::frame_stream_payload(stream))])
    }
}

/// Lazy source that expands the lists of each input frame, one row slice at a
/// time.
///
/// The output of a frame can be many times larger than the frame, so its size
/// is computed first and the input rows are cut into slices whose outputs fit
/// the stream target of the attempt's grant. The expansion of a single input
/// row is not cut: it must fit the grant.
struct UnnestFrameStreamSource {
    node_id: NodeId,
    unnest: UnnestNode,
    /// `None` after release, which needs the attempt.
    input: Option<ResidentFrameStreamPayload>,
    active: Option<ActiveFrame>,
}

struct ActiveFrame {
    frame: ResidentGpuFrame,
    slices: RetryWork<Range<usize>>,
}

impl ResidentFrameStreamSource for UnnestFrameStreamSource {
    fn next_frame(&mut self, execution: &mut BoundedExecutionAttempt<'_>) -> Option<Result<ResidentGpuFrame>> {
        loop {
            if let Some(ActiveFrame { frame, slices }) = &mut self.active {
                let (node_id, unnest) = (self.node_id, &self.unnest);
                let output = slices.next(
                    execution,
                    |execution, rows| explode_rows(execution, node_id, unnest, &frame.frame, rows.clone()),
                    |_execution, rows, error| {
                        if rows.len() <= 1 {
                            return Err(error.with_fact("unnest_input_rows", rows.len()));
                        }
                        let middle = rows.start + rows.len() / 2;
                        Ok(vec![rows.start..middle, middle..rows.end])
                    },
                );
                if output.is_some() {
                    return output;
                }
                self.active = None;
            }
            let frame = match self.input.as_mut()?.next_frame(execution) {
                Some(Ok(frame)) => frame,
                Some(Err(error)) => return Some(Err(error)),
                None => {
                    self.release(execution);
                    return None;
                },
            };
            let slices = run_step(execution, SIZING_STAGE, |execution| {
                output_slices(execution, self.node_id, &self.unnest, &frame.frame)
            });
            match slices {
                Ok(slices) => {
                    self.active = Some(ActiveFrame { frame, slices: RetryWork::new(EXPLODE_STAGE, slices) });
                },
                Err(error) => return Some(Err(error)),
            }
        }
    }

    fn release(&mut self, execution: &mut BoundedExecutionAttempt<'_>) {
        self.active = None;
        if let Some(input) = self.input.take() {
            input.release_all(execution);
        }
    }
}

/// Input row ranges, in order, whose outputs each hold about the stream target
/// plus at most the output of one row. The size of a string element is the
/// frame's average, so a slice of longer elements can exceed the target. A frame always gives a range, so its
/// empty output still carries the schema.
fn output_slices(
    execution: &BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    unnest: &UnnestNode,
    input: &GpuDataFrame,
) -> Result<Vec<Range<usize>>> {
    let rows = input.num_rows();
    let whole = 0..rows;
    if rows <= 1 {
        return Ok(vec![whole]);
    }
    let target = BoundedPartitionTargetPolicy::default().reusable_hash_join_stream_target_output_bytes(
        execution.context().memory_control_policy(),
        execution.device_budget_bytes(),
    );
    let target = i64::try_from(target).unwrap_or(i64::MAX).max(1);
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        "unnest_sizing",
        "query_engine.bounded.unnest.sizing.budget_token",
        "failed to create the unnest sizing budget token",
    )?;
    let starts = slice_starts(input.frame(), unnest, target, token.exec()).map_err(|error| {
        attach_budget_token_failure_facts(
            cudf_query_error("query_engine.bounded.unnest.sizing", "failed to size the output of an unnest", error)
                .with_fact("node_id", node_id)
                .with_fact("column", &unnest.column),
            &token,
        )
    })?;
    let ends = starts.iter().skip(1).copied().chain([rows]);
    Ok(starts.iter().copied().zip(ends).map(|(start, end)| start..end).collect())
}

/// The first input row of each output slice of about `target` bytes.
fn slice_starts(frame: &DataFrame, unnest: &UnnestNode, target: i64, exec: cudf::Exec<'_>) -> cudf::Result<Vec<usize>> {
    const BYTES: &str = "bytes";
    const SLICE: &str = "slice";
    let length = |name: &str| col(name).list().len().cast(TypeId::Int64).fillna(0_i64);
    let element_bytes = |name: &str| -> cudf::Result<i64> {
        let elements = length(name).eval_in(frame, exec)?.on(exec).sum_value::<i64>()?;
        let allocated = i64::try_from(frame.series(name)?.device_allocated_size_bytes()?).unwrap_or(i64::MAX);
        Ok(if elements == 0 { 0 } else { allocated / elements + 1 })
    };

    let rows = i64::try_from(frame.num_rows()).unwrap_or(i64::MAX);
    let mut fixed_bytes = element_bytes(&unnest.column)?;
    let mut variable_bytes = Vec::new();
    for name in frame.column_names().into_iter().filter(|name| *name != unnest.column) {
        let series = frame.series(name)?;
        match series.dtype()?.id() {
            TypeId::String => {
                fixed_bytes += VARIABLE_WIDTH_ROW_BYTES;
                variable_bytes.push(col(name).str().byte_count().cast(TypeId::Int64).fillna(0_i64));
            },
            TypeId::List => {
                fixed_bytes += VARIABLE_WIDTH_ROW_BYTES;
                variable_bytes.push(length(name) * element_bytes(name)?);
            },
            _ => {
                fixed_bytes += i64::try_from(series.device_allocated_size_bytes()?).unwrap_or(i64::MAX) / rows + 1;
            },
        }
    }
    let row_bytes = variable_bytes.into_iter().fold(lit(fixed_bytes), |total, bytes| bytes + total);
    let mut output_rows = length(&unnest.column);
    if unnest.keep_empty_lists {
        output_rows = output_rows.clone() + output_rows.eq(0_i64).cast(TypeId::Int64);
    }
    let bytes = (output_rows * row_bytes).eval_in(frame, exec)?;
    if bytes.on(exec).sum_value::<i64>()? <= target {
        return Ok(vec![0]);
    }
    let sized = DataFrame::from_series([(BYTES, bytes)])?;
    // Bytes that precede a row decide its slice, so one large row ends a slice
    // and never moves the rows before it.
    let slice = (col(BYTES).cumsum() - col(BYTES)).floor_div(target).eval_in(&sized, exec)?;
    DataFrame::from_series([(SLICE, slice)])?
        .on(exec)
        .with_position_column(BYTES)?
        .on(exec)
        .drop_consecutive_duplicates(
            DropDuplicatesOptions::builder().subset(&[SLICE]).keep(DuplicateKeepOption::KeepFirst).build(),
        )?
        .series(BYTES)?
        .to_vec_strict::<i32>()
        .map(|starts| starts.into_iter().map(|start| usize::try_from(start).unwrap_or_default()).collect())
}

fn explode_rows(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    unnest: &UnnestNode,
    input: &GpuDataFrame,
    rows: Range<usize>,
) -> Result<ResidentGpuFrame> {
    let timer = Instant::now();
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        "unnest",
        "query_engine.bounded.unnest.budget_token",
        "failed to create the unnest budget token",
    )?;
    let input_rows = rows.len();
    let output = explode_to_output(input.frame(), unnest, rows, token.exec()).map_err(|error| {
        attach_budget_token_failure_facts(
            cudf_query_error("query_engine.bounded.unnest", "failed to expand the lists of an unnest", error)
                .with_fact("node_id", node_id)
                .with_fact("column", &unnest.column)
                .with_fact("input_rows", input_rows),
            &token,
        )
    })?;
    let output = GpuDataFrame::new(output);
    let bytes = observe_device_memory_bytes(&output, execution.metrics())?;
    execution.metrics().add_operator_time(timer.elapsed());
    Ok(ResidentGpuFrame::with_device_bytes(output, bytes))
}

fn explode_to_output(
    frame: &DataFrame,
    unnest: &UnnestNode,
    rows: Range<usize>,
    exec: cudf::Exec<'_>,
) -> cudf::Result<DataFrame> {
    let input = frame.on(exec);
    let exploded = if unnest.keep_empty_lists {
        input.explode_outer(&unnest.column, rows)?
    } else {
        input.explode(&unnest.column, rows)?
    };
    let output = exploded.rename_column(&unnest.column, unnest.output.name())?;
    // The elements of one list repeat the hidden order columns of its row, so
    // a further column carries their order.
    let order_columns = datafusion_order_columns(&output).len();
    if order_columns == 0 {
        return Ok(output);
    }
    output.on(exec).with_sequence_column(&format!("{DATAFUSION_ORDER_COLUMN_PREFIX}{order_columns}"), 0_i64, 1_i64)
}
