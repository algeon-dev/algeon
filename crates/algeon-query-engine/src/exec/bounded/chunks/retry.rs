use std::{cell::Cell, sync::Arc};

use query_planning::{chunk::assembly::proportional_bytes, error::QueryErrorCode};
use query_runtime::{observability::SourceReadFact, runtime::AttemptJobsEnded};

use super::{BoundedExecutionAttempt, QueryError, Result, RetryFacts, SourceChunk, SourceChunkBatch};
use crate::exec::retry::{RetryLimits, is_retryable_resource_error};

pub(in crate::exec::bounded) fn is_retryable_chunk_error(error: &QueryError) -> bool {
    is_retryable_resource_error(error)
}

/// The attempt's count of ended jobs when the latest run of a source unit began. The shrink of a
/// rejected unit reads it to tell whether another job returned memory during that run.
#[derive(Default)]
pub(in crate::exec::bounded) struct SourceRunStart(Cell<Option<AttemptJobsEnded>>);

impl SourceRunStart {
    /// Marks the start of a run. The run of a retried unit calls it before it allocates.
    pub(in crate::exec::bounded) fn mark(&self, execution: &BoundedExecutionAttempt<'_>) {
        self.0.set(Some(execution.attempt_jobs_ended()));
    }
}

/// Whether the chunks of a read started ahead of its consumer are read again when they are needed.
///
/// Such a read runs beside the work of the chunks before it. When it finds no memory, the attempt
/// can still complete without it, because by the time its chunks are needed that work has ended
/// and released its memory. This holds for a query-cap rejection and for an exhausted device. The
/// required read that follows gets no such second chance: physical exhaustion ends the attempt
/// there (`ResourceFailureRecovery::Terminal`).
pub(in crate::exec::bounded) fn read_ahead_failure_leaves_required_read(error: &QueryError) -> bool {
    is_retryable_chunk_error(error) || error.code() == QueryErrorCode::DeviceOutOfMemory
}

/// One unit of a serial source read: a multi-chunk batch, or one chunk at its retry attempt.
///
/// A batch splits into smaller batches first and only a single chunk splits by row group, so a
/// chunk starts at attempt 1 when a batch degrades to single chunks: batch splitting shrinks the
/// read without consuming the chunk's own retry budget.
pub(in crate::exec::bounded) enum SourceReadUnit {
    Batch(SourceChunkBatch),
    Chunk { chunk: Box<SourceChunk>, attempt: usize },
}

impl SourceReadUnit {
    pub(in crate::exec::bounded) fn of(batch: SourceChunkBatch) -> Self {
        if batch.is_singleton() {
            let chunk = batch.chunks.into_iter().next().expect("singleton source batch has one chunk");
            return Self::Chunk { chunk: Box::new(chunk), attempt: 1 };
        }
        Self::Batch(batch)
    }

    pub(in crate::exec::bounded) fn to_batch(&self) -> SourceChunkBatch {
        match self {
            Self::Batch(batch) => batch.clone(),
            Self::Chunk { chunk, .. } => SourceChunkBatch {
                batch_index: chunk.chunk_index,
                estimated_source_read_bytes: chunk.estimated_source_read_bytes,
                source_batching_reason: "read_ahead_singleton".to_string(),
                chunks: vec![(**chunk).clone()],
            },
        }
    }

    pub(in crate::exec::bounded) fn chunks(&self) -> &[SourceChunk] {
        match self {
            Self::Batch(batch) => &batch.chunks,
            Self::Chunk { chunk, .. } => std::slice::from_ref(chunk),
        }
    }

    /// The units that replace this one after a query-cap rejection. A batch halves by chunk
    /// and records `SourceReadFact::ChunkRetried`; a chunk shrinks as [`shrink_source_chunk`]
    /// describes.
    pub(in crate::exec::bounded) fn shrink(
        self,
        execution: &BoundedExecutionAttempt<'_>,
        error: QueryError,
        limits: RetryLimits,
        run_start: &SourceRunStart,
    ) -> Result<Vec<Self>> {
        match self {
            Self::Batch(batch) => {
                let (left, right) = batch.split_for_retry().expect("a multi-chunk source batch splits in two");
                execution.record_source_read(SourceReadFact::ChunkRetried);
                Ok(vec![Self::of(left), Self::of(right)])
            },
            Self::Chunk { chunk, attempt } => {
                Ok(shrink_source_chunk(execution, &chunk, attempt, error, limits, run_start)?
                    .into_iter()
                    .map(|(chunk, attempt)| Self::Chunk { chunk: Box::new(chunk), attempt })
                    .collect())
            },
        }
    }
}

/// The pieces that replace a source batch read in one retry scope with the operator stages
/// after it. A multi-chunk batch halves by chunk with the attempt reset to 1, recording
/// `SourceReadFact::ChunkRetried`; a singleton batch shrinks its chunk as
/// [`shrink_source_chunk`] describes, each half wrapped in a one-chunk batch labeled
/// `retry_split`.
pub(in crate::exec::bounded) fn shrink_source_batch(
    execution: &BoundedExecutionAttempt<'_>,
    batch: SourceChunkBatch,
    attempt: usize,
    error: QueryError,
    limits: RetryLimits,
    run_start: &SourceRunStart,
) -> Result<Vec<(SourceChunkBatch, usize)>> {
    if !batch.is_singleton() {
        let (left, right) = batch.split_for_retry().expect("a multi-chunk source batch splits in two");
        execution.record_source_read(SourceReadFact::ChunkRetried);
        return Ok(vec![(left, 1), (right, 1)]);
    }
    let halves = shrink_source_chunk(execution, &batch.chunks[0], attempt, error, limits, run_start)?;
    Ok(halves
        .into_iter()
        .map(|(chunk, attempt)| {
            let child = SourceChunkBatch {
                batch_index: batch.batch_index,
                chunks: vec![chunk],
                estimated_source_read_bytes: None,
                source_batching_reason: "retry_split".to_string(),
            };
            (child, attempt)
        })
        .collect())
}

/// The chunks that replace `chunk` at `attempt + 1` after a query-cap rejection, with
/// `SourceReadFact::ChunkRetried` recorded: its two row-group halves, or the chunk itself when it
/// is at the minimum row groups and another lane or source-read job of the attempt ended since
/// `run_start` or is still running. Reads sized to the attempt's free bytes reach the minimum
/// without a rejection, so a rejection there can come from memory such a job holds, and
/// `RetryWork` waits for a running one to end before it runs the replacement. A chunk at
/// `max_attempts`, or at the minimum with no such job, fails with `error` and `chunk_retry_facts`
/// instead.
fn shrink_source_chunk(
    execution: &BoundedExecutionAttempt<'_>,
    chunk: &SourceChunk,
    attempt: usize,
    error: QueryError,
    limits: RetryLimits,
    run_start: &SourceRunStart,
) -> Result<Vec<(SourceChunk, usize)>> {
    if attempt < limits.max_attempts {
        if let Some((left, right)) = split_retryable_chunk(chunk, limits.min_split_row_groups) {
            execution.record_source_read(SourceReadFact::ChunkRetried);
            return Ok(vec![(left, attempt + 1), (right, attempt + 1)]);
        }
        if run_start.0.get().is_some_and(|since| execution.attempt_job_ended_or_running(since)) {
            execution.record_source_read(SourceReadFact::ChunkRetried);
            return Ok(vec![(chunk.clone(), attempt + 1)]);
        }
    }
    Err(chunk_retry_facts(chunk, execution).attach_to_error(error))
}

/// Halves a chunk by row group for a retry after a resource failure.
///
/// `None` means the chunk cannot shrink: it reads a whole file (no row-group
/// list to split) or already holds at most `min_retry_chunk_row_groups`
/// row groups. The caller then fails with the original error and the retry
/// facts. Both halves keep the parent's file order so the outputs can be
/// concatenated in place of the parent.
fn split_retryable_chunk(chunk: &SourceChunk, min_retry_chunk_row_groups: usize) -> Option<(SourceChunk, SourceChunk)> {
    if chunk.row_group_indexes.len() <= min_retry_chunk_row_groups {
        return None;
    }
    split_chunk_at(chunk, chunk.row_group_indexes.len() / 2)
}

/// Row groups per part when a chunk of `row_groups` is cut into the fewest equal parts by row
/// group, so that each part is at most `fit` of the chunk's `whole` at its mean row-group size.
/// A part has at least one row group.
pub(in crate::exec::bounded) fn equal_part_row_groups(row_groups: usize, fit: u64, whole: u64) -> usize {
    let fitting = (row_groups as u128 * u128::from(fit) / u128::from(whole.max(1))).max(1) as usize;
    row_groups.div_ceil(row_groups.div_ceil(fitting).max(1)).max(1)
}

/// Splits a chunk before its row group at position `split_at`, in file order. `None` when a part
/// would be empty or when the chunk reads all row groups and has no list to split.
pub(in crate::exec::bounded) fn split_chunk_at(
    chunk: &SourceChunk,
    split_at: usize,
) -> Option<(SourceChunk, SourceChunk)> {
    if chunk.reads_all_row_groups || split_at == 0 || split_at >= chunk.row_group_indexes.len() {
        return None;
    }
    let (left, right) = chunk.row_group_indexes.split_at(split_at);
    let mut left = retry_child_chunk(chunk, left.to_vec());
    let mut right = retry_child_chunk(chunk, right.to_vec());
    apply_parent_scan_limit_to_retry_children(chunk, &mut left, &mut right);
    Some((left, right))
}

/// Redistributes a parent's scan limit in file order: the left half may take
/// up to the whole limit, the right half gets what the left half's known row
/// count leaves. A child without a known row count takes the full remainder
/// as its own limit, because the reader enforces the limit per chunk.
fn apply_parent_scan_limit_to_retry_children(parent: &SourceChunk, left: &mut SourceChunk, right: &mut SourceChunk) {
    let Some(parent_limit) = parent.scan_limit_rows else {
        return;
    };
    let mut remaining = parent_limit as u64;
    apply_retry_child_scan_limit(left, &mut remaining);
    apply_retry_child_scan_limit(right, &mut remaining);
}

fn apply_retry_child_scan_limit(child: &mut SourceChunk, remaining: &mut u64) {
    let Some(row_count) = child.known_row_count else {
        child.scan_limit_rows = Some(*remaining as usize);
        return;
    };
    if *remaining == 0 {
        child.scan_limit_rows = Some(0);
        child.known_row_count = Some(0);
        return;
    }
    if row_count <= *remaining {
        *remaining = remaining.saturating_sub(row_count);
        return;
    }
    child.scan_limit_rows = Some(*remaining as usize);
    child.known_row_count = Some(*remaining);
    *remaining = 0;
}

/// Builds a child chunk over `row_group_indexes` of `parent`.
///
/// Size and row figures come from the footer's row-group vectors when the
/// parent carries them and are otherwise scaled from the parent's totals by
/// row-group share, which is why the child is marked `size_estimate_based`.
/// The exact preflight byte count is dropped: it measured the parent's read
/// and does not apply to a subset.
pub(in crate::exec::bounded) fn retry_child_chunk(parent: &SourceChunk, row_group_indexes: Vec<usize>) -> SourceChunk {
    let parent_row_group_count = parent.row_group_indexes.len();
    let known_row_group_bytes =
        checked_row_group_sum(parent.source_file.row_group_bytes.as_deref(), &row_group_indexes).or_else(|| {
            proportional_bytes(parent.known_row_group_bytes, row_group_indexes.len(), parent_row_group_count)
        });
    let known_projected_compressed_bytes = checked_row_group_sum(
        parent.source_file.projected_compressed_bytes.as_deref(),
        &row_group_indexes,
    )
    .or_else(|| {
        proportional_bytes(parent.known_projected_compressed_bytes, row_group_indexes.len(), parent_row_group_count)
    });
    let known_projected_uncompressed_bytes = checked_row_group_sum(
        parent.source_file.projected_uncompressed_bytes.as_deref(),
        &row_group_indexes,
    )
    .or_else(|| {
        proportional_bytes(parent.known_projected_uncompressed_bytes, row_group_indexes.len(), parent_row_group_count)
    });
    let known_pure_filter_compressed_bytes = checked_row_group_sum(
        parent.source_file.pure_filter_compressed_bytes.as_deref(),
        &row_group_indexes,
    )
    .or_else(|| {
        proportional_bytes(parent.known_pure_filter_compressed_bytes, row_group_indexes.len(), parent_row_group_count)
    });
    let known_pure_filter_uncompressed_bytes =
        checked_row_group_sum(parent.source_file.pure_filter_uncompressed_bytes.as_deref(), &row_group_indexes)
            .or_else(|| {
                proportional_bytes(
                    parent.known_pure_filter_uncompressed_bytes,
                    row_group_indexes.len(),
                    parent_row_group_count,
                )
            });
    let known_file_bytes = parent.known_file_bytes;
    let estimated_chunk_bytes = proportional_bytes(
        parent.estimated_chunk_bytes.or(parent.known_row_group_bytes).or(parent.known_file_bytes),
        row_group_indexes.len(),
        parent_row_group_count,
    );
    let estimated_source_read_bytes = proportional_bytes(
        parent
            .estimated_source_read_bytes
            .or(parent.known_row_group_bytes)
            .or(parent.estimated_chunk_bytes)
            .or(parent.known_file_bytes),
        row_group_indexes.len(),
        parent_row_group_count,
    );
    let known_row_count = checked_row_group_sum(parent.source_file.row_group_rows.as_deref(), &row_group_indexes)
        .or_else(|| proportional_bytes(parent.known_row_count, row_group_indexes.len(), parent_row_group_count));
    let estimated_decoded_bytes =
        checked_row_group_sum(parent.source_file.row_group_decoded_bytes.as_deref(), &row_group_indexes).or_else(
            || proportional_bytes(parent.estimated_decoded_bytes, row_group_indexes.len(), parent_row_group_count),
        );
    // A subset never holds more elements than its parent, so the parent's
    // bound stands in when the per-row-group vector is missing.
    let estimated_column_elements =
        checked_row_group_sum(parent.source_file.row_group_column_elements.as_deref(), &row_group_indexes)
            .or(parent.estimated_column_elements);

    SourceChunk {
        source_node_id: parent.source_node_id,
        chunk_index: parent.chunk_index,
        file_index: parent.file_index,
        location: parent.location.clone(),
        path: parent.path.clone(),
        resolved_source: parent.resolved_source.clone(),
        stable_id: parent.stable_id.clone(),
        row_group_indexes,
        reads_all_row_groups: false,
        known_file_bytes,
        known_row_group_bytes,
        known_projected_compressed_bytes,
        known_projected_uncompressed_bytes,
        known_pure_filter_compressed_bytes,
        known_pure_filter_uncompressed_bytes,
        estimated_chunk_bytes,
        estimated_source_read_bytes,
        estimated_decoded_bytes,
        estimated_column_elements,
        max_column_elements: parent.max_column_elements,
        exact_source_read_preflight_bytes: None,
        source_file: Arc::clone(&parent.source_file),
        reader_decimal_types: parent.reader_decimal_types.clone(),
        reader_decimal_types_footer_verified: parent.reader_decimal_types_footer_verified,
        read_columns: parent.read_columns.clone(),
        partition_values: parent.partition_values.clone(),
        zero_column_count: parent.zero_column_count,
        known_row_count,
        scan_limit_rows: None,
        size_estimate_based: true,
        source_batching_reason: parent.source_batching_reason.clone(),
        source_chunk_planning_mode: parent.source_chunk_planning_mode,
        source_chunk_planning_reason: parent.source_chunk_planning_reason.clone(),
    }
}

fn checked_row_group_sum(values: Option<&[u64]>, row_group_indexes: &[usize]) -> Option<u64> {
    row_group_indexes.iter().try_fold(0u64, |total, row_group| total.checked_add(*values?.get(*row_group)?))
}

/// Facts for a chunk that failed with a retryable error and will not be
/// retried: either it was already at minimum size or the attempt budget ran
/// out. The committed counts tell a reader how much of the source survived.
fn chunk_retry_facts(chunk: &SourceChunk, execution: &BoundedExecutionAttempt<'_>) -> RetryFacts {
    let retry_action = if chunk.reads_all_row_groups || chunk.row_group_indexes.len() <= 1 {
        "fail_min_chunk"
    } else {
        "retry_attempts_exhausted"
    };

    let progress = execution.metrics().progress();
    RetryFacts::new()
        .with_retry_action(retry_action)
        .with_resume_boundary("source_chunk")
        .with_committed_chunks(progress.source_chunks_committed as usize)
        .with_committed_partials(progress.partial_aggregate_count as usize)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use query_planning::{
        chunk::SourceFileRowGroupFacts,
        execution_contracts::SourceChunkPlanningMode,
        plan::NodeId,
        source::{ParquetReaderDecimalType, ParquetReaderDecimalTypeId, ParquetSourceLocation, ResolvedParquetSource},
    };

    use super::*;

    fn retry_parent_chunk() -> SourceChunk {
        SourceChunk {
            source_node_id: NodeId::from_index_for_test(1),
            chunk_index: 0,
            file_index: 0,
            location: ParquetSourceLocation::LocalPath(PathBuf::from("part-0.parquet")),
            path: PathBuf::from("part-0.parquet"),
            resolved_source: ResolvedParquetSource::local_kvikio("part-0.parquet"),
            stable_id: "file-0".to_string(),
            row_group_indexes: vec![0, 1, 2, 3],
            reads_all_row_groups: false,
            known_file_bytes: Some(400),
            known_row_group_bytes: Some(400),
            known_projected_compressed_bytes: Some(200),
            known_projected_uncompressed_bytes: Some(400),
            known_pure_filter_compressed_bytes: Some(0),
            known_pure_filter_uncompressed_bytes: Some(0),
            estimated_chunk_bytes: Some(400),
            estimated_source_read_bytes: Some(400),
            estimated_decoded_bytes: Some(800),
            estimated_column_elements: Some(40),
            max_column_elements: u64::MAX,
            exact_source_read_preflight_bytes: Some(400),
            source_file: Arc::new(SourceFileRowGroupFacts {
                row_groups: Some(vec![0, 1, 2, 3]),
                row_group_bytes: Some(vec![100, 100, 100, 100]),
                projected_compressed_bytes: Some(vec![50, 50, 50, 50]),
                projected_uncompressed_bytes: Some(vec![100, 100, 100, 100]),
                pure_filter_compressed_bytes: Some(vec![0, 0, 0, 0]),
                pure_filter_uncompressed_bytes: Some(vec![0, 0, 0, 0]),
                row_group_decoded_bytes: Some(vec![200, 200, 200, 200]),
                row_group_column_elements: None,
                row_group_rows: Some(vec![10, 10, 10, 10]),
                parquet_schema_digest: None,
            }),
            reader_decimal_types: vec![ParquetReaderDecimalType::new(
                "price",
                ParquetReaderDecimalTypeId::Decimal64,
                -2,
            )],
            reader_decimal_types_footer_verified: true,
            read_columns: vec!["price".to_string()],
            partition_values: vec![],
            zero_column_count: false,
            known_row_count: Some(40),
            scan_limit_rows: None,
            size_estimate_based: false,
            source_batching_reason: Some("batched".to_string()),
            source_chunk_planning_mode: SourceChunkPlanningMode::Conservative,
            source_chunk_planning_reason: "test_policy".to_string(),
        }
    }

    #[test]
    fn split_retryable_chunk_preserves_verified_decimal_reader_types() {
        let parent = retry_parent_chunk();

        let (left, right) = split_retryable_chunk(&parent, 1).expect("chunk should split");

        assert_eq!(left.row_group_indexes, vec![0, 1]);
        assert_eq!(right.row_group_indexes, vec![2, 3]);
        assert_eq!(left.reader_decimal_types, parent.reader_decimal_types);
        assert_eq!(right.reader_decimal_types, parent.reader_decimal_types);
        assert!(left.reader_decimal_types_footer_verified);
        assert!(right.reader_decimal_types_footer_verified);
    }

    #[test]
    fn split_retryable_chunk_shares_the_parent_file_row_group_facts() {
        let parent = retry_parent_chunk();

        let (left, right) = split_retryable_chunk(&parent, 1).expect("chunk should split");

        assert!(Arc::ptr_eq(&left.source_file, &parent.source_file));
        assert!(Arc::ptr_eq(&right.source_file, &parent.source_file));
        assert_eq!(left.known_row_count, Some(20));
        assert_eq!(right.estimated_decoded_bytes, Some(400));
    }

    #[test]
    fn split_retryable_chunk_preserves_full_file_size_hint_without_row_group_bytes() {
        let mut parent = retry_parent_chunk();
        parent.known_row_group_bytes = None;
        Arc::make_mut(&mut parent.source_file).row_group_bytes = None;

        let (left, right) = split_retryable_chunk(&parent, 1).expect("chunk should split");

        assert_eq!(left.known_file_bytes, Some(400));
        assert_eq!(right.known_file_bytes, Some(400));
        assert_eq!(left.estimated_chunk_bytes, Some(200));
        assert_eq!(right.estimated_chunk_bytes, Some(200));
        assert_eq!(left.estimated_source_read_bytes, Some(200));
        assert_eq!(right.estimated_source_read_bytes, Some(200));
    }
}
