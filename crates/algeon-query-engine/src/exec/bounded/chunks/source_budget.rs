use super::{ExecutionContext, MemoryControlPolicy, SourceChunk, SourceChunkBatch};

/// Whether a join leaf may start an optional prefetch read for `chunk`.
///
/// The decoder needs a minimum read budget; a prefetch is skipped when that
/// minimum exceeds the source chunk cap or the device budget.
pub(in crate::exec::bounded) fn join_leaf_prefetch_admitted(policy: MemoryControlPolicy, chunk: &SourceChunk) -> bool {
    let MemoryControlPolicy { device_budget_bytes, max_source_chunk_bytes, .. } = policy;
    if chunk.zero_column_count {
        return true;
    }
    let minimum_read_budget = cudf::DataFrame::minimum_parquet_source_read_budget_bytes() as u64;
    minimum_read_budget <= max_source_chunk_bytes && minimum_read_budget <= device_budget_bytes
}

/// Whether an optional background read of `batch` may start ahead of its
/// consumer now.
///
/// Checks both the minimum Parquet decoder budget and the attempt's live
/// device allocation headroom against the batch's planned bytes plus its
/// decode scratch estimate.
pub(in crate::exec::bounded) fn source_read_ahead_admitted(
    context: &ExecutionContext,
    batch: &SourceChunkBatch,
    scratch_limit_bytes: Option<u64>,
) -> bool {
    if batch.chunks.iter().all(|chunk| chunk.zero_column_count) {
        return true;
    }
    let policy = context.memory_control_policy();
    let minimum_read_budget = cudf::DataFrame::minimum_parquet_source_read_budget_bytes() as u64;
    if minimum_read_budget > policy.max_source_chunk_bytes || minimum_read_budget > policy.device_budget_bytes {
        return false;
    }
    let Some(planned_bytes) = batch
        .chunks
        .iter()
        .try_fold(0u64, |total, chunk| chunk.planning_bytes().map(|bytes| total.saturating_add(bytes)))
    else {
        return true;
    };
    let scratch_bytes = scratch_limit_bytes.map_or(planned_bytes, |limit| limit.min(planned_bytes));
    match context.attempt_allocation_domain_usage() {
        Ok(Some(usage)) => {
            let free_bytes = usage.allocation_limit_bytes.saturating_sub(usage.current_aligned_bytes);
            planned_bytes.saturating_add(scratch_bytes) <= free_bytes
        },
        Ok(None) => true,
        Err(_) => false,
    }
}
