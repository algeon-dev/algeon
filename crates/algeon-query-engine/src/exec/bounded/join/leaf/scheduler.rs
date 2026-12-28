//! The read a single-chunk leaf starts ahead of its consumer task.
//!
//! The read is a `ScheduledLocalParquetRead`: a worker job on an attempt work lease (one auxiliary
//! permit and one leased stream) that decodes one chunk. Its owner must settle it, by `finish` or
//! `abandon`, because a started worker read holds a permit and a stream until it is joined.

use super::{BoundedExecutionAttempt, LocalParquetSource, Result, ScheduledLocalParquetRead, SourceChunk};

/// Starts a prefetch read of `chunk` on a free attempt auxiliary permit, recording the chunk
/// attempt and the prefetch start, or counts the prefetch as skipped and returns `None` when no
/// permit is free.
pub(super) fn start_join_leaf_prefetch_source_read(
    execution: &mut BoundedExecutionAttempt<'_>,
    source: &LocalParquetSource,
    chunk: &SourceChunk,
) -> Result<Option<ScheduledLocalParquetRead>> {
    execution.context().check_cancellation("query_engine.exec.bounded.join_leaf_source_scheduler_start")?;
    let Some(read) = ScheduledLocalParquetRead::spawn_prefetch(
        execution.context().clone(),
        execution.metrics().clone(),
        source.clone(),
        chunk.clone(),
        execution.device_budget_bytes(),
        "join_source_read_prefetch",
        1,
    )?
    else {
        execution.metrics().record_source_read_prefetch_skipped();
        return Ok(None);
    };
    execution.metrics().record_source_chunk_attempt();
    execution.metrics().record_source_read_prefetch_started();
    Ok(Some(read))
}
