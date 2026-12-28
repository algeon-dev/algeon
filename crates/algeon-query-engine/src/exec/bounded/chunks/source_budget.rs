use super::{
    ExecutionContext, SourceChunkBatch,
    read_sizing::{SourceReadSizing, attempt_free_device_bytes},
};

/// Whether an optional background read of `batch` may start ahead of its consumer now.
///
/// The decoder needs a minimum read budget, so the read is refused when that minimum exceeds the
/// source chunk cap or the device budget. Otherwise the read's working set, by `sizing`, has to
/// fit the attempt's free device bytes beside `outstanding_bytes`: the working set of work that
/// was admitted before this read and has not allocated yet, such as the required read of the batch
/// before it. The free bytes already exclude what other operators announced. Nothing is reserved; the check only keeps the optional read from taking the bytes
/// the required work is about to need.
pub(in crate::exec::bounded) fn source_read_ahead_admitted(
    context: &ExecutionContext,
    batch: &SourceChunkBatch,
    sizing: &SourceReadSizing,
    outstanding_bytes: u64,
) -> bool {
    if batch.chunks.iter().all(|chunk| chunk.zero_column_count) {
        return true;
    }
    let policy = context.memory_control_policy();
    let minimum_read_budget = cudf::DataFrame::minimum_parquet_source_read_budget_bytes() as u64;
    if minimum_read_budget > policy.max_source_chunk_bytes || minimum_read_budget > policy.device_budget_bytes {
        return false;
    }
    let Some(working_set_bytes) = sizing.working_set_bytes(&batch.chunks) else {
        return true;
    };
    match attempt_free_device_bytes(context) {
        Ok(Some(free_bytes)) => working_set_bytes.saturating_add(outstanding_bytes) <= free_bytes,
        Ok(None) => true,
        Err(_) => false,
    }
}
