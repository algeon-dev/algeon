//! Reusable root hash join: one cuDF hash table, many probe chunks.
//!
//! `build` turns the build input into a hash table that stays resident while probe chunks
//! run against it. `probe` produces gather maps (pairs of row indices into the probe and
//! build frames). `materialize` and `stream` gather the projected output columns
//! from those maps in slices whose size bound fits the attempt's slice target.
//!
//! Ownership follows the state types in `state`. The build state is created by the build
//! step and consumed by the probe step, or borrowed by the chunk-stream probe step so one
//! build serves many chunks. A probe state carries its build state and is consumed by
//! materialize. Materialize frees the build when it finishes. Lane jobs hold clones of the
//! table handle and the build frame, and the device buffers free when the last clone drops.
//!
//! A slice whose gather fails with a query-cap rejection takes half the rows and the rest waits
//! for the next pull; see `materialize::RootHashJoinGatherMaps`. A slice retry never recomputes
//! the gather maps or the probe frame.
//!
//! A probe has two forms. `probe_chunk` joins a chunk whose rows are independent of one another:
//! it counts the matches first, allocates gather maps for one probe row range at a time, and can
//! probe fewer rows after a query-cap rejection. The single-call probe in `probe` allocates the
//! maps of the whole input at once and has no retry; it serves the joins that need one pair of
//! maps over the whole probe input, and the single-pass probe, whose maps hold at most one entry
//! per probe row.

use super::{
    BoundedExecutionAttempt, BoundedPartitionTargetPolicy, CommittedPartial, DataFrame, Exec, ExecutionContext,
    GpuDataFrame, GpuHashJoinBuildHandle, Instant, JoinNode, JoinSide, JoinType, NodeId, ResidentGpuFrame, Result,
    RetryFacts, attach_budget_token_failure_facts,
    common::{
        BoundedJoinSideFrame, JoinSideOutputBound, equal_row_ranges, gather_map_fitting_pairs, narrow_join_input,
        prepare_bounded_join_side_input_from_resident_frame, projected_output_columns_for_retained_sizing,
        release_bounded_join_side_frame, replacement_range_count, sum_bounds,
    },
    cudf_query_error, execution_budget_token_for_boundary, join_index_error, lower_null_equality,
    materialize_join_output_projection, observe_device_memory_bytes, probe_side, projected_input_columns, side_metric,
    validate_executable_join_subset,
};
use crate::exec::bounded::compiled::{ResidentFrameStreamPayload, ResidentFrameStreamSource};

mod build;
mod materialize;
mod probe;
mod probe_chunk;
mod state;
mod stream;

pub(in crate::exec::bounded::join) use build::build_bounded_hash_join;
pub(in crate::exec::bounded) use build::execute_bounded_root_hash_join_build_from_resident_frame;
pub(in crate::exec::bounded) use materialize::{
    execute_bounded_root_hash_join_materialize, execute_bounded_root_hash_join_materialize_preserving_stream,
};
pub(in crate::exec::bounded::join) use probe::RootHashJoinOutputBound;
pub(in crate::exec::bounded) use probe::{
    execute_bounded_root_hash_join_probe_chunk_stream_from_resident_frame,
    execute_bounded_root_hash_join_probe_from_resident_frame, reusable_hash_join_single_pass_inner_probe_supported,
};
pub(in crate::exec::bounded) use probe_chunk::{RootHashJoinProbeChunk, RootHashJoinProbeChunkOutputHints};
pub(in crate::exec::bounded) use state::{
    BoundedRootHashJoinBuildState, BoundedRootHashJoinProbeState, release_bounded_root_hash_join_build_state,
    release_bounded_root_hash_join_probe_state,
};
pub(in crate::exec::bounded) use stream::reusable_hash_join_stream_target_output_bytes;
