//! Source chunk work shared by compiled source tasks, join leaves and aggregates: the serial read
//! of a generic source, and the retry protocol that halves a batch by chunk and a chunk by row
//! group after a resource failure.

use super::{
    BoundedExecutionAttempt, BoundedSourceBatchingPolicy, ExecutionContext, ExecutionMetrics, GpuDataFrame,
    LocalParquetSource, MemoryControlPolicy, NodeId, QueryError, ResidentGpuFrame, Result, RetryFacts, SourceChunk,
    SourceChunkBatch, cudf_query_error, observe_device_memory_bytes, plan_source_chunk_batches,
};
use crate::exec::source::{ScheduledLocalParquetReadOutput, read_local_parquet_chunk, read_local_parquet_chunk_batch};

mod read_ahead;
mod retry;
mod source_budget;
mod source_read;

pub(super) use read_ahead::{JOIN_LEAF_READ_AHEAD_BOUNDARY, SourceReadAhead};
pub(super) use retry::{
    SourceReadUnit, is_retryable_chunk_error, read_ahead_failure_leaves_required_read, shrink_source_batch,
    split_chunk_at,
};
pub(super) use source_budget::join_leaf_prefetch_admitted;
pub(super) use source_read::{concatenate_source_read_outputs, read_local_parquet_chunks_required_only};
