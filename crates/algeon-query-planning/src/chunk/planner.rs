use super::{SourceChunk, SourceChunkBatch};
use crate::source::ParquetReadStrategy;

impl SourceChunkBatch {
    /// Splits a retryable multi-source batch into two ordered child batches.
    ///
    /// Returns `None` for singleton batches. Child estimates are recomputed from
    /// the same best-available source-read bytes used by initial batch planning.
    pub fn split_for_retry(self) -> Option<(Self, Self)> {
        if self.chunks.len() <= 1 {
            return None;
        }
        let split_index = self.chunks.len() / 2;
        let mut left_chunks = self.chunks;
        let right_chunks = left_chunks.split_off(split_index);
        Some((source_chunk_batch_from_retry_chunks(left_chunks), source_chunk_batch_from_retry_chunks(right_chunks)))
    }
}

fn source_chunk_batch_from_retry_chunks(chunks: Vec<SourceChunk>) -> SourceChunkBatch {
    let batch_index = chunks[0].chunk_index;
    SourceChunkBatch {
        batch_index,
        estimated_source_read_bytes: source_read_bytes_for_batch_chunks(&chunks),
        source_batching_reason: "retry_split".to_string(),
        chunks,
    }
}

fn source_read_bytes_for_batch_chunks(chunks: &[SourceChunk]) -> Option<u64> {
    chunks.iter().try_fold(0u64, |total, chunk| {
        batchable_chunk_source_read_bytes(chunk).map(|bytes| total.saturating_add(bytes))
    })
}

/// Groups compatible adjacent chunks for multi-source Parquet reads.
///
/// Chunks of files whose footer schemas differ never share a batch, since the
/// multi-source reader requires one schema; see
/// [`parquet_schema_digest`](super::row_group::parquet_schema_digest).
///
/// Incompatible chunks remain singleton batches. `max_batch_source_read_bytes`
/// is a planning target compared with each chunk's decoded estimate, or its
/// source-read bytes when it has none; chunks without either estimate are kept
/// as singleton batches so batching cannot defeat the bounded memory policy.
/// A batch's `estimated_source_read_bytes` stays the sum of encoded bytes.
///
/// A batch's summed `estimated_column_elements` stays within the chunks'
/// `max_column_elements`, so one batch read decodes into one backend table.
/// Chunks without an element count stay singleton batches.
pub fn plan_source_chunk_batches(
    chunks: &[SourceChunk],
    max_batch_source_read_bytes: Option<u64>,
) -> Vec<SourceChunkBatch> {
    let mut batches = Vec::new();
    let mut remaining = chunks;
    while let Some(batch) = next_source_chunk_batch(remaining, max_batch_source_read_bytes, None) {
        remaining = &remaining[batch.chunks.len()..];
        batches.push(SourceChunkBatch { batch_index: batches.len(), ..batch });
    }
    batches
}

/// Takes the first batch of `chunks` under the rules of [`plan_source_chunk_batches`], with at most
/// `max_batch_rows` known rows. `None` when `chunks` is empty.
///
/// A consumer that sizes each batch from what it observed on earlier ones plans one batch at a
/// time. The row cap bounds a working set that can exceed the decoded estimate after stages run.
/// Chunks without a known row count stay singleton batches while a row cap is in effect. The
/// first chunk is taken even when it exceeds a cap alone. The batch has index zero.
pub fn next_source_chunk_batch(
    chunks: &[SourceChunk],
    max_batch_source_read_bytes: Option<u64>,
    max_batch_rows: Option<u64>,
) -> Option<SourceChunkBatch> {
    let mut batched: Vec<SourceChunk> = Vec::new();
    let mut source_read_bytes = Some(0u64);
    let mut planning_bytes = Some(0u64);
    let mut rows = Some(0u64);
    let mut column_elements = Some(0u64);
    let mut singleton_reason = None;
    for chunk in chunks {
        let chunk_planning_bytes = chunk.planning_bytes();
        if let Some(previous) = batched.last()
            && let Some(rejection) = source_chunk_batch_extension_rejection(
                previous,
                planning_bytes,
                chunk,
                chunk_planning_bytes,
                max_batch_source_read_bytes,
            )
            .or_else(|| source_chunk_batch_row_extension_rejection(rows, chunk, max_batch_rows))
            .or_else(|| source_chunk_batch_column_element_extension_rejection(column_elements, previous, chunk))
        {
            singleton_reason.get_or_insert(rejection);
            break;
        }
        if let Some(rejection) = chunk_multi_source_batch_rejection(chunk) {
            source_read_bytes = None;
            planning_bytes = None;
            singleton_reason.get_or_insert(rejection);
        } else {
            let sum = |total: Option<u64>, bytes: Option<u64>| total?.checked_add(bytes?);
            source_read_bytes = sum(source_read_bytes, batchable_chunk_source_read_bytes(chunk));
            planning_bytes = sum(planning_bytes, chunk_planning_bytes);
        }
        rows = rows.and_then(|total| total.checked_add(chunk.known_row_count?));
        column_elements = column_elements.and_then(|total| total.checked_add(chunk.estimated_column_elements?));
        batched.push(chunk.clone());
    }
    if batched.is_empty() {
        return None;
    }
    let reason = if batched.len() > 1 { "batched" } else { singleton_reason.unwrap_or("trailing_singleton") };
    Some(SourceChunkBatch {
        batch_index: 0,
        chunks: batched,
        estimated_source_read_bytes: source_read_bytes,
        source_batching_reason: reason.to_string(),
    })
}

fn chunk_multi_source_batch_rejection(chunk: &SourceChunk) -> Option<&'static str> {
    if chunk.zero_column_count {
        return Some("ineligible_zero_column_count");
    }
    if !matches!(
        chunk.resolved_source.read_strategy(),
        ParquetReadStrategy::LocalKvikio | ParquetReadStrategy::LocalCacheKvikio | ParquetReadStrategy::RemoteDirect
    ) {
        return Some("ineligible_read_strategy");
    }
    if chunk.read_columns.is_empty() {
        return Some("ineligible_empty_read_columns");
    }
    if !chunk.partition_values.is_empty() && chunk.known_row_count.is_none() {
        return Some("ineligible_partition_values_unknown_rows");
    }
    if chunk.scan_limit_rows.is_some() {
        return Some("ineligible_scan_limit");
    }
    if chunk.reads_all_row_groups {
        return Some("ineligible_reads_all_row_groups");
    }
    if chunk.row_group_indexes.is_empty() {
        return Some("ineligible_empty_row_groups");
    }
    if batchable_chunk_source_read_bytes(chunk).is_none() {
        return Some("ineligible_missing_source_read_bytes");
    }
    if chunk.estimated_column_elements.is_none() {
        return Some("ineligible_missing_column_elements");
    }
    None
}

fn source_chunk_batch_extension_rejection(
    left: &SourceChunk,
    current_bytes: Option<u64>,
    right: &SourceChunk,
    right_bytes: Option<u64>,
    max_batch_source_read_bytes: Option<u64>,
) -> Option<&'static str> {
    if let Some(reason) = chunk_multi_source_batch_rejection(left) {
        return Some(reason);
    }
    if let Some(reason) = chunk_multi_source_batch_rejection(right) {
        return Some(reason);
    }
    if left.source_node_id != right.source_node_id {
        return Some("incompatible_source_node");
    }
    if left.chunk_index + 1 != right.chunk_index {
        return Some("incompatible_chunk_index_gap");
    }
    if left.file_index == right.file_index {
        if !source_chunks_have_adjacent_row_groups(left, right) {
            return Some("incompatible_row_group_gap");
        }
    } else if left.file_index + 1 != right.file_index {
        return Some("incompatible_file_index_gap");
    }
    if left.read_columns != right.read_columns {
        return Some("incompatible_read_columns");
    }
    if left.resolved_source.read_strategy() != right.resolved_source.read_strategy() {
        return Some("incompatible_read_strategy");
    }
    if left.source_file.parquet_schema_digest != right.source_file.parquet_schema_digest {
        return Some("incompatible_parquet_schema");
    }
    let Some(current_bytes) = current_bytes else {
        return Some("incompatible_missing_current_bytes");
    };
    let Some(right_bytes) = right_bytes else {
        return Some("incompatible_missing_next_bytes");
    };
    if let Some(max_bytes) = max_batch_source_read_bytes
        && current_bytes.saturating_add(right_bytes) > max_bytes
    {
        return Some("byte_target_exceeded");
    }
    None
}

fn source_chunk_batch_row_extension_rejection(
    current_rows: Option<u64>,
    right: &SourceChunk,
    max_batch_rows: Option<u64>,
) -> Option<&'static str> {
    let max_rows = max_batch_rows?;
    let Some(current_rows) = current_rows else {
        return Some("incompatible_missing_current_rows");
    };
    let Some(right_rows) = right.known_row_count else {
        return Some("incompatible_missing_next_rows");
    };
    (current_rows.saturating_add(right_rows) > max_rows).then_some("row_target_exceeded")
}

fn source_chunk_batch_column_element_extension_rejection(
    current_column_elements: Option<u64>,
    left: &SourceChunk,
    right: &SourceChunk,
) -> Option<&'static str> {
    let (Some(current), Some(right_elements)) = (current_column_elements, right.estimated_column_elements) else {
        return Some("ineligible_missing_column_elements");
    };
    let max_column_elements = left.max_column_elements.min(right.max_column_elements);
    (current.saturating_add(right_elements) > max_column_elements).then_some("column_element_limit_exceeded")
}

fn source_chunks_have_adjacent_row_groups(left: &SourceChunk, right: &SourceChunk) -> bool {
    let (Some(left_last), Some(right_first)) = (left.row_group_indexes.last(), right.row_group_indexes.first()) else {
        return false;
    };
    left_last.checked_add(1).is_some_and(|next| next == *right_first)
}

/// Annotates chunks with the batching decision that would apply under the
/// provided source-level gate and byte target.
pub fn annotate_source_chunk_batching_reasons(
    chunks: &mut [SourceChunk],
    source_level_reason: Option<&'static str>,
    max_batch_source_read_bytes: Option<u64>,
) {
    if let Some(reason) = source_level_reason {
        for chunk in chunks {
            chunk.source_batching_reason = Some(reason.to_string());
        }
        return;
    }
    let batches = plan_source_chunk_batches(chunks, max_batch_source_read_bytes);
    for batch in batches {
        for chunk in batch.chunks {
            if let Some(target) = chunks.get_mut(chunk.chunk_index) {
                target.source_batching_reason = Some(batch.source_batching_reason.clone());
            }
        }
    }
}

pub(super) fn batchable_chunk_source_read_bytes(chunk: &SourceChunk) -> Option<u64> {
    chunk
        .estimated_source_read_bytes
        .or(chunk.known_row_group_bytes)
        .or(chunk.estimated_chunk_bytes)
        .or(chunk.known_file_bytes)
}
