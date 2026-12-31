//! Join stages of a bounded attempt.
//!
//! A join runs as build, probe and materialize steps. Each step takes the previous step's
//! state by value. The holder of a state owns its device allocations, and an early return
//! drops them. `hash` is the reusable root hash join, `leaf` streams a local Parquet source
//! into a join input, `probe_parallel` decides when hash probe chunks run on execution lanes,
//! and `compiled` selects the strategy for each join node and calls into `hash` for the
//! reusable-hash strategy. Lowering to cuDF join calls (residual predicates, output
//! projection) lives in `exec::join`. See the design documents on native lowering and GPU
//! execution for the operator contracts.

use std::time::Instant;

use super::{
    BoundedExecutionAttempt, BoundedPartitionRowPolicy, BoundedPartitionTargetPolicy, BoundedSourceBatchingPolicy,
    CommittedPartial, DataFrame, DropDuplicatesOptions, DuplicateKeepOption, Exec, ExecutionContext, ExecutionMetrics,
    Expr, FilterNode, GpuDataFrame, GpuFilteredJoinBuildHandle, GpuHashJoinBuildHandle, JOIN_LEAF_READ_AHEAD_BOUNDARY,
    JoinNode, JoinOutputColumn, JoinSide, JoinType, LocalParquetSource, MemoryControlPolicy, NodeId,
    NullAwareAntiProbe, ProjectionNode, QueryError, QueryErrorCode, ResidentGpuFrame, ResidualInput, Result,
    RetryFacts, SourceChunk, SourceChunkBatch, SourceChunkPlanningPolicy, SourceReadAhead, SourceReadSizing,
    SourceReadUnit, SourceRunStart, SourceTaskMemoryModel, annotate_source_chunk_batching_reasons,
    apply_source_adjacent_aggregate_chunk_caps, attach_budget_token_failure_facts, bounded_invariant_violation,
    cudf_query_error, dataframe_cross_join_options, dataframe_mixed_join_options, dataframe_predicate_join_options,
    datafusion_order_columns, execution_budget_token_for_boundary, join_index_error, join_input_columns_with_order,
    join_side_projection_with_order, lower_expr, lower_join_residual_predicate, lower_null_equality,
    materialize_join_output_projection, materialize_left_only_join_output_projection,
    materialize_mark_join_output_projection, null_aware_anti_probe, null_aware_anti_probe_input,
    observe_device_memory_bytes, plan_source_chunk_batches, probe_side, projected_input_columns,
    projected_output_columns, record_bounded_parquet_source_metrics, reorder_projected_cross_join_output,
    residual_input_columns, right_divisor_columns, select_join_input, side_metric, validate_executable_join_subset,
    validate_local_parquet_source,
};

#[cfg(test)]
mod cap_fixture;
mod common;
pub(in crate::exec) mod compiled;
mod hash;
mod leaf;
mod probe_parallel;

pub(in crate::exec::bounded) use compiled::{
    BoundedCompiledJoinBuildState, BoundedCompiledJoinMaterializeOutput, BoundedCompiledJoinProbeState,
    BoundedJoinBuildInputStream, BoundedJoinBuildStreamObservation, BoundedJoinBuildStreamOutcome, JoinBuildInputMode,
    JoinOutputConsumer, PartitionedJoinBuildCommitment, consume_bounded_join_build_input_stream,
    execute_bounded_compiled_join_build_from_resident_frame, execute_bounded_compiled_join_materialize,
    execute_bounded_compiled_join_materialize_preserving_stream, execute_bounded_compiled_join_probe_from_frame_stream,
    execute_bounded_compiled_join_probe_from_resident_frame, execute_bounded_compiled_join_probe_from_stream,
    partitioned_join_build_commitment, release_bounded_compiled_join_probe_state, stateless_streaming_probe_supported,
};
use hash::{
    BoundedRootHashJoinBuildState, BoundedRootHashJoinProbeState, RootHashJoinProbeChunk,
    RootHashJoinProbeChunkOutputHints, execute_bounded_root_hash_join_build_from_resident_frame,
    execute_bounded_root_hash_join_materialize, execute_bounded_root_hash_join_materialize_preserving_stream,
    execute_bounded_root_hash_join_probe_chunk_stream_from_resident_frame,
    execute_bounded_root_hash_join_probe_from_resident_frame, release_bounded_root_hash_join_build_state,
    release_bounded_root_hash_join_probe_state, reusable_hash_join_single_pass_inner_probe_supported,
    reusable_hash_join_stream_target_output_bytes,
};
pub(super) use leaf::{
    BoundedJoinLeafLocalParquetSourcePrefetch, BoundedJoinLeafLocalParquetSourceStream,
    bounded_join_leaf_local_parquet_source_frame_stream, materialize_bounded_join_leaf_local_parquet_source_stream,
    plan_bounded_aggregate_input_local_parquet_source_stream, plan_bounded_join_leaf_frame_local_parquet_source_stream,
    plan_bounded_join_leaf_local_parquet_source_stream, plan_bounded_shared_join_aggregate_local_parquet_source_stream,
    plan_bounded_unary_chain_local_parquet_source_stream, stream_bounded_join_leaf_local_parquet_source,
    stream_bounded_join_leaf_local_parquet_source_serial, try_start_bounded_join_leaf_local_parquet_source_prefetch,
};
pub(in crate::exec::bounded) use probe_parallel::{
    hash_parallel_probe_supported, parallel_hash_probe_frame_stream, serial_probe_reason,
};

use crate::materialization_sizing::{JoinOutputColumnUpperBoundInput, join_output_upper_bound_bytes};
