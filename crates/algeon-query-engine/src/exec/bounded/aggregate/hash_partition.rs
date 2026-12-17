//! Hash partitioning and concatenation of aggregate input rows and states.

use query_runtime::observability::{
    RuntimeOperatorStageGuard, RuntimeOperatorStageIdentity, RuntimeOperatorStageKind, stage_context_from_execution,
};

use super::{
    BoundedExecutionAttempt, BoundedPartitionTargetPolicy, ExecutionContext, GpuDataFrame, MemoryControlPolicy, NodeId,
    ResidentGpuFrame, Result, attach_budget_token_failure_facts, budgeted_value, cudf_query_error,
    execution_budget_token_for_boundary, observe_device_memory_bytes,
};
use crate::exec::{
    bounded::compiled::lanes::{LaneHandoff, LaneOutput},
    retry::run_step,
};

/// Most partitions an aggregate uses.
pub(super) const MAX_AGGREGATE_PARTITIONS: usize = 1024;

/// The rows of one hash partition.
pub(super) struct PartitionRows {
    pub(super) partition: usize,
    pub(super) frame: ResidentGpuFrame,
}

impl LaneOutput for PartitionRows {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        Ok(Self { partition: self.partition, frame: self.frame.move_to_coordinator(handoff)? })
    }
}

/// Partitions that keep `bytes` of rows near the aggregate partition target, which follows the
/// attempt's grant.
pub(super) fn aggregate_partition_count(context: &ExecutionContext, bytes: u64) -> usize {
    let MemoryControlPolicy { device_budget_bytes, .. } = context.memory_control_policy();
    let target = BoundedPartitionTargetPolicy::default().aggregate_partition_target_bytes(device_budget_bytes);
    bytes.div_ceil(target.max(1)).clamp(1, MAX_AGGREGATE_PARTITIONS as u64) as usize
}

/// Splits `rows` by the hash of `key_columns` and returns the partitions that received rows, in
/// partition order. Equal keys land in one partition, and the assignment depends only on the key
/// values and `partition_count`, so rows partitioned in separate calls meet in the same partition.
///
/// Consumes `rows`. The hash partition is a copy of it, and each returned partition is a copy of
/// its range. The hash partition and each copy are steps of their own ([`run_step`]), and `rows`
/// drop after the first, before the copies allocate. One partition takes the rows as they are.
/// `boundary` labels the budget tokens.
pub(super) fn hash_partition_rows(
    execution: &mut BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    boundary: &'static str,
    rows: ResidentGpuFrame,
    key_columns: &[String],
    partition_count: usize,
) -> Result<Vec<PartitionRows>> {
    if rows.frame.num_rows() == 0 {
        return Ok(Vec::new());
    }
    if partition_count == 1 {
        return Ok(vec![PartitionRows { partition: 0, frame: rows }]);
    }
    let (partitioned, offsets) = run_step(execution, HASH_PARTITION_STAGE, |execution| {
        hash_partition(execution, node_id, boundary, &rows.frame, key_columns, partition_count)
    })?;
    // The partitioned table is its own copy, and the copies below allocate beside it.
    drop(rows);
    let mut partitions = Vec::with_capacity(partition_count);
    for partition in offsets.non_empty_partitions() {
        partitions.push(run_step(execution, HASH_PARTITION_STAGE, |execution| {
            offsets.copy(execution, node_id, boundary, &partitioned.frame, partition)
        })?);
    }
    Ok(partitions)
}

/// Operation of a wait between runs of a hash-partition step.
pub(super) const HASH_PARTITION_STAGE: &str = "query_engine.exec.bounded.aggregate_hash_partition_step";

/// Returns a copy of `rows` reordered by the hash of `key_columns`, and where each of the
/// `partition_count` partitions starts in it. `rows` stay with the caller and must not be empty.
pub(super) fn hash_partition(
    execution: &BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    boundary: &'static str,
    rows: &GpuDataFrame,
    key_columns: &[String],
    partition_count: usize,
) -> Result<(ResidentGpuFrame, PartitionOffsets)> {
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        boundary,
        "query_engine.bounded.aggregate.hash_partition.budget_token",
        "failed to create aggregate hash partition budget token",
    )?;
    let input_rows = rows.num_rows() as u64;
    let (observation, plan_execution_id, parent_span_id) = stage_context_from_execution(execution.context());
    let stage = RuntimeOperatorStageGuard::start(
        observation,
        plan_execution_id,
        parent_span_id,
        RuntimeOperatorStageKind::HashPartition,
        RuntimeOperatorStageIdentity::new().with_node_id(node_id.to_string()).with_input_rows(input_rows),
    );
    let partitioned = rows
        .frame()
        .on(token.exec())
        .hash_partition_by(key_columns.iter().map(String::as_str), partition_count)
        .map_err(|error| {
            attach_budget_token_failure_facts(
                cudf_query_error(
                    "query_engine.bounded.aggregate.hash_partition",
                    "failed to hash-partition aggregate rows",
                    error,
                )
                .with_fact("node_id", node_id)
                .with_fact("partition_keys", key_columns.join(","))
                .with_fact("partition_count", partition_count),
                &token,
            )
        });
    let partitioned = match partitioned {
        Ok(partitioned) => {
            stage.finish(Some(input_rows), None);
            partitioned
        },
        Err(error) => {
            stage.fail(&error);
            return Err(error);
        },
    };
    let (partitioned, offsets) = partitioned.into_parts();
    let partitioned = GpuDataFrame::new(partitioned);
    let bytes = observe_device_memory_bytes(&partitioned, execution.metrics())?;
    Ok((ResidentGpuFrame::with_device_bytes(partitioned, bytes), PartitionOffsets(offsets)))
}

/// Where each partition starts in rows that [`hash_partition`] reordered.
pub(super) struct PartitionOffsets(Vec<usize>);

impl PartitionOffsets {
    /// The partitions that received rows, in order.
    pub(super) fn non_empty_partitions(&self) -> impl Iterator<Item = usize> + use<'_> {
        self.0.windows(2).enumerate().filter(|(_, range)| range[1] > range[0]).map(|(partition, _)| partition)
    }

    /// Copies the rows of one partition that received rows out of `rows`, the reordered rows these
    /// offsets describe.
    pub(super) fn copy(
        &self,
        execution: &BoundedExecutionAttempt<'_>,
        node_id: NodeId,
        boundary: &'static str,
        rows: &GpuDataFrame,
        partition: usize,
    ) -> Result<PartitionRows> {
        let (start, len) = (self.0[partition], self.0[partition + 1] - self.0[partition]);
        let token = execution_budget_token_for_boundary(
            execution.context(),
            execution.device_budget_bytes(),
            boundary,
            "query_engine.bounded.aggregate.hash_partition.budget_token",
            "failed to create aggregate hash partition budget token",
        )?;
        let slice = token.run("dataframe::slice", |exec| rows.frame().on(exec).slice(start, len)).map_err(|error| {
            cudf_query_error(
                "query_engine.bounded.aggregate.hash_partition_slice",
                "failed to copy one aggregate hash partition",
                error,
            )
            .with_fact("node_id", node_id)
            .with_fact("partition", partition)
            .with_fact("partition_rows", len)
        })?;
        let slice = GpuDataFrame::new(budgeted_value(
            slice,
            execution.metrics(),
            "query_engine.bounded.aggregate.hash_partition_slice",
        ));
        let bytes = observe_device_memory_bytes(&slice, execution.metrics())?;
        Ok(PartitionRows { partition, frame: ResidentGpuFrame::with_device_bytes(slice, bytes) })
    }
}

/// Concatenates `frames` in order. A single frame shares its buffers with the result. The caller
/// keeps `frames`, so the concatenation can run as one step ([`run_step`]). `boundary` labels the
/// budget token.
pub(super) fn concatenate_rows(
    execution: &BoundedExecutionAttempt<'_>,
    node_id: NodeId,
    boundary: &'static str,
    frames: &[GpuDataFrame],
) -> Result<ResidentGpuFrame> {
    let (first, rest) = frames.split_first().expect("a concatenation has an input");
    if rest.is_empty() {
        let bytes = observe_device_memory_bytes(first, execution.metrics())?;
        return Ok(ResidentGpuFrame::with_device_bytes(first.clone(), bytes));
    }
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        boundary,
        "query_engine.bounded.aggregate.concatenate.budget_token",
        "failed to create aggregate concatenation budget token",
    )?;
    let rest = rest.iter().map(GpuDataFrame::frame).collect::<Vec<_>>();
    let rows = first.frame().on(token.exec()).concat_many(&rest).map_err(|error| {
        attach_budget_token_failure_facts(
            cudf_query_error(
                "query_engine.bounded.aggregate.concatenate",
                "failed to concatenate aggregate rows",
                error,
            )
            .with_fact("node_id", node_id)
            .with_fact("input_count", frames.len()),
            &token,
        )
    })?;
    let rows = GpuDataFrame::new(rows);
    let bytes = observe_device_memory_bytes(&rows, execution.metrics())?;
    Ok(ResidentGpuFrame::with_device_bytes(rows, bytes))
}
