//! Byte and row caps for bounded source reads and source-adjacent aggregate batches.
//!
//! The query domain's allocator is the only enforcer of the attempt's cap (see
//! `website/docs/design/memory-and-query-lifetime.mdx#allocation-enforcement`, "The allocation
//! path"). The policy here decides how much input one read or one raw batch
//! requests at a time, measured by the planner's decoded estimate
//! (`query_planning::chunk::decoded`), so that the decoded columns, staged
//! copies and partition slices that are live together usually fit under that
//! cap. A miss
//! surfaces as a typed allocation failure that the chunk-split retry handles;
//! nothing in this module reserves memory or vetoes an allocation.

use query_planning::{chunk::SourceChunkPlanningPolicy, execution_contracts::MemoryControlPolicy};

/// Internal batching caps for bounded local-Parquet source work.
///
/// These values describe runtime batching shapes and are not user-facing resource
/// controls. Keep the public/admin surface on bounded memory policy and source
/// planning mode until production evidence shows a stable tuning contract.
///
/// Every method is a pure function of its arguments and the policy constants.
/// Byte targets bound the planner's decoded estimates, which fall back to
/// encoded footer bytes for chunks without one. Inputs named `observed` come
/// from frames the attempt has already produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::exec::bounded) struct BoundedSourceBatchingPolicy {
    source_batch_read_max_planned_bytes: u64,
    source_adjacent_grouped_aggregate_max_operator_row_groups: usize,
    source_adjacent_partitioned_aggregate_max_batch_fan_in: usize,
    source_adjacent_partitioned_aggregate_max_batch_bytes: u64,
    source_adjacent_partitioned_aggregate_min_batch_bytes: u64,
    source_adjacent_partitioned_aggregate_batch_budget_divisor: u64,
    source_adjacent_raw_batch_working_set_budget_divisor: u64,
    source_adjacent_raw_batch_stage_copy_factor: u64,
    remote_direct_materialized_join_source_batch_max_bytes: u64,
}

impl BoundedSourceBatchingPolicy {
    pub(in crate::exec::bounded) const DEFAULT_SOURCE_BATCH_READ_MAX_PLANNED_BYTES: u64 = 4 * 1024 * 1024 * 1024;
    pub(in crate::exec::bounded) const DEFAULT_SOURCE_ADJACENT_GROUPED_AGGREGATE_MAX_OPERATOR_ROW_GROUPS: usize = 1024;
    pub(in crate::exec::bounded) const DEFAULT_SOURCE_ADJACENT_PARTITIONED_AGGREGATE_MAX_BATCH_FAN_IN: usize = 64;
    pub(in crate::exec::bounded) const DEFAULT_SOURCE_ADJACENT_PARTITIONED_AGGREGATE_MAX_BATCH_BYTES: u64 =
        1024 * 1024 * 1024;
    pub(in crate::exec::bounded) const DEFAULT_SOURCE_ADJACENT_PARTITIONED_AGGREGATE_MIN_BATCH_BYTES: u64 =
        64 * 1024 * 1024;
    pub(in crate::exec::bounded) const DEFAULT_SOURCE_ADJACENT_PARTITIONED_AGGREGATE_BATCH_BUDGET_DIVISOR: u64 = 8;
    pub(in crate::exec::bounded) const DEFAULT_REMOTE_DIRECT_MATERIALIZED_JOIN_SOURCE_BATCH_MAX_BYTES: u64 =
        9 * 1024 * 1024 * 1024;
    /// One raw source batch's modeled working set (decoded input plus the
    /// stage, partition, and slice copies) may use this fraction of the cap.
    pub(in crate::exec::bounded) const DEFAULT_SOURCE_ADJACENT_RAW_BATCH_WORKING_SET_BUDGET_DIVISOR: u64 = 2;
    /// Copies of the staged (filtered and projected) rows of a hash-partitioned
    /// batch that can be live at once: the hash partition beside the stage output
    /// it reads, and then beside the slices copied from it.
    pub(in crate::exec::bounded) const DEFAULT_SOURCE_ADJACENT_RAW_BATCH_STAGE_COPY_FACTOR: u64 = 2;

    /// Byte target for one generic (not source-adjacent) source batch.
    ///
    /// The base target is the grant-derived `max_source_chunk_bytes` of the
    /// planning policy. `decode_scratch_risk` is set by the caller when the
    /// source carries a reader predicate and some chunk has filter-only column
    /// bytes; the predicate pass then decodes columns that leave no trace in the
    /// output frame, and the fixed planned-read ceiling bounds that pass however
    /// large the grant is. `None` only when the planning policy has no byte
    /// target.
    pub(in crate::exec::bounded) fn generic_source_batch_target_bytes(
        self,
        memory_policy: MemoryControlPolicy,
        decode_scratch_risk: bool,
    ) -> Option<u64> {
        let target = SourceChunkPlanningPolicy::from(memory_policy).max_source_chunk_bytes;
        if decode_scratch_risk {
            target.map(|bytes| bytes.min(self.source_batch_read_max_planned_bytes))
        } else {
            target
        }
    }

    /// Target for a join leaf whose caller supplies its own byte limit. The
    /// result is always finite: an absent limit yields the planned-read ceiling
    /// so a leaf planned without a byte target still batches.
    pub(in crate::exec::bounded) fn capped_source_batch_target_bytes(
        self,
        max_batch_source_read_bytes: Option<u64>,
    ) -> Option<u64> {
        max_batch_source_read_bytes
            .map(|max_source_chunk_bytes| max_source_chunk_bytes.min(self.source_batch_read_max_planned_bytes))
            .or(Some(self.source_batch_read_max_planned_bytes))
    }

    /// Row-group cap for each chunk of a grouped aggregate with a string group
    /// key (applied by `apply_source_adjacent_aggregate_chunk_caps`). libcudf
    /// groupby state over string keys grows with distinct keys, which no byte
    /// estimate of the input bounds, so the chunk is bounded by row-group count
    /// as well as by bytes.
    pub(in crate::exec::bounded) fn source_adjacent_grouped_aggregate_max_operator_row_groups(self) -> usize {
        self.source_adjacent_grouped_aggregate_max_operator_row_groups
    }

    /// Byte target for one raw source batch, the multi-chunk read that
    /// stays unaggregated until the source-adjacent filter and projections have
    /// run. The policy's `max_source_chunk_bytes` remains an upper bound; the
    /// working-set share below can only lower it.
    ///
    /// `concurrent_batches` raw batches that run at once each keep their own
    /// working set live, so they divide the share one batch may use.
    /// `hash_partitioned` says whether the batch's rows may be cut by their
    /// group keys instead of being aggregated whole.
    pub(in crate::exec::bounded) fn source_adjacent_raw_source_batch_target_bytes(
        self,
        memory_policy: MemoryControlPolicy,
        hash_partitioned: bool,
        concurrent_batches: usize,
    ) -> u64 {
        let target = self
            .source_adjacent_raw_source_batch_max_bytes(memory_policy.device_budget_bytes, hash_partitioned)
            / concurrent_batches.max(1) as u64;
        memory_policy.max_source_chunk_bytes.min(target.max(1))
    }

    /// The raw batch's working-set share divided by the copies that can be
    /// live at once: the decoded input and the copies of its staged rows.
    pub(in crate::exec::bounded) fn source_adjacent_raw_source_batch_max_bytes(
        self,
        device_budget_bytes: u64,
        hash_partitioned: bool,
    ) -> u64 {
        let copies = 1 + self.source_adjacent_raw_batch_staged_copies(hash_partitioned);
        (self.source_adjacent_raw_batch_working_set_target_bytes(device_budget_bytes) / copies).max(1)
    }

    /// Copies of a batch's staged rows that can be live at once. A batch that is
    /// aggregated whole keeps the stage output only.
    fn source_adjacent_raw_batch_staged_copies(self, hash_partitioned: bool) -> u64 {
        if hash_partitioned { self.source_adjacent_raw_batch_stage_copy_factor } else { 1 }
    }

    /// Whether one group-key partition's pending inputs should be concatenated
    /// and partially aggregated now.
    ///
    /// The first bound reached releases the batch. The input count bounds the
    /// `concat_many` fan-in and the observed device bytes bound the
    /// concatenated frame. Callers report zero observed bytes for a single
    /// pending input, so a lone input waits for company. A partition that
    /// reaches neither bound is aggregated once, when the source ends.
    pub(in crate::exec::bounded) fn source_adjacent_partition_batch_ready(
        self,
        input_count: usize,
        observed_device_bytes: u64,
        device_budget_bytes: u64,
    ) -> bool {
        input_count >= self.source_adjacent_partitioned_aggregate_max_batch_fan_in
            || observed_device_bytes >= self.source_adjacent_partition_batch_byte_limit_for_budget(device_budget_bytes)
    }

    /// Device-byte bound for one partition batch, a fixed share of the cap
    /// clamped to the min and max batch bytes. Up to the same bound, the
    /// rows waiting in all partitions together carry no charge. Past it they
    /// wait only while the attempt's retained-state share accepts them
    /// (`HoldShare::RetainedState`).
    pub(in crate::exec::bounded) fn source_adjacent_partition_batch_byte_limit_for_budget(
        self,
        device_budget_bytes: u64,
    ) -> u64 {
        let budget_limit = device_budget_bytes / self.source_adjacent_partitioned_aggregate_batch_budget_divisor;
        budget_limit.clamp(
            self.source_adjacent_partitioned_aggregate_min_batch_bytes,
            self.source_adjacent_partitioned_aggregate_max_batch_bytes,
        )
    }

    /// Most partitions that waiting aggregate input is cut into.
    ///
    /// The rows of all partitions together wait within the uncharged bytes and
    /// the attempt's retained-state share. With more partitions than the full
    /// partition batches those bytes hold, every batch would be smaller, and
    /// each batch is one partial aggregate.
    pub(in crate::exec::bounded) fn source_adjacent_max_input_partitions(self, device_budget_bytes: u64) -> usize {
        let batch_bytes = self.source_adjacent_partition_batch_byte_limit_for_budget(device_budget_bytes);
        let waiting_bytes = batch_bytes + MemoryControlPolicy::retained_state_share_bytes(device_budget_bytes);
        (waiting_bytes / batch_bytes) as usize
    }

    /// Byte target for a join leaf read entirely with remote-direct reads and
    /// materialized into one frame (no stages, scan limit or partition
    /// columns). The larger ceiling trades fewer object-store requests against a
    /// larger decoded frame; the caller only selects it when the whole leaf is
    /// concatenated into one frame anyway.
    pub(in crate::exec::bounded) fn remote_direct_materialized_join_source_batch_max_bytes(self) -> u64 {
        self.remote_direct_materialized_join_source_batch_max_bytes
    }

    /// Working-set bytes one raw source batch may occupy under `device_budget_bytes`.
    pub(in crate::exec::bounded) fn source_adjacent_raw_batch_working_set_target_bytes(
        self,
        device_budget_bytes: u64,
    ) -> u64 {
        (device_budget_bytes / self.source_adjacent_raw_batch_working_set_budget_divisor).max(1)
    }

    /// Modeled working-set bytes of one row in a raw source batch: its decoded bytes and one copy of
    /// its staged bytes for each copy that can be live at once.
    pub(in crate::exec::bounded) fn source_adjacent_raw_batch_working_set_bytes_per_row(
        self,
        decoded_bytes_per_row: u64,
        staged_bytes_per_row: u64,
        hash_partitioned: bool,
    ) -> u64 {
        let staged_copies = self.source_adjacent_raw_batch_staged_copies(hash_partitioned);
        decoded_bytes_per_row.saturating_add(staged_bytes_per_row.saturating_mul(staged_copies)).max(1)
    }
}

impl Default for BoundedSourceBatchingPolicy {
    fn default() -> Self {
        Self {
            source_batch_read_max_planned_bytes: Self::DEFAULT_SOURCE_BATCH_READ_MAX_PLANNED_BYTES,
            source_adjacent_grouped_aggregate_max_operator_row_groups:
                Self::DEFAULT_SOURCE_ADJACENT_GROUPED_AGGREGATE_MAX_OPERATOR_ROW_GROUPS,
            source_adjacent_partitioned_aggregate_max_batch_fan_in:
                Self::DEFAULT_SOURCE_ADJACENT_PARTITIONED_AGGREGATE_MAX_BATCH_FAN_IN,
            source_adjacent_partitioned_aggregate_max_batch_bytes:
                Self::DEFAULT_SOURCE_ADJACENT_PARTITIONED_AGGREGATE_MAX_BATCH_BYTES,
            source_adjacent_partitioned_aggregate_min_batch_bytes:
                Self::DEFAULT_SOURCE_ADJACENT_PARTITIONED_AGGREGATE_MIN_BATCH_BYTES,
            source_adjacent_partitioned_aggregate_batch_budget_divisor:
                Self::DEFAULT_SOURCE_ADJACENT_PARTITIONED_AGGREGATE_BATCH_BUDGET_DIVISOR,
            source_adjacent_raw_batch_working_set_budget_divisor:
                Self::DEFAULT_SOURCE_ADJACENT_RAW_BATCH_WORKING_SET_BUDGET_DIVISOR,
            source_adjacent_raw_batch_stage_copy_factor: Self::DEFAULT_SOURCE_ADJACENT_RAW_BATCH_STAGE_COPY_FACTOR,
            remote_direct_materialized_join_source_batch_max_bytes:
                Self::DEFAULT_REMOTE_DIRECT_MATERIALIZED_JOIN_SOURCE_BATCH_MAX_BYTES,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_source_batch_target_preserves_decode_scratch_cap() {
        let policy = BoundedSourceBatchingPolicy::default();

        assert_eq!(
            policy.generic_source_batch_target_bytes(
                MemoryControlPolicy {
                    device_budget_bytes: 128 * 1024 * 1024 * 1024,
                    max_source_chunk_bytes: 32 * 1024 * 1024 * 1024,
                    max_row_groups_per_chunk: 1,
                    max_retry_attempts: 1,
                    min_retry_chunk_row_groups: 1,
                },
                true,
            ),
            Some(BoundedSourceBatchingPolicy::DEFAULT_SOURCE_BATCH_READ_MAX_PLANNED_BYTES)
        );
    }

    #[test]
    fn generic_source_batches_use_grant_capacity_without_a_default_byte_ceiling() {
        let batching = BoundedSourceBatchingPolicy::default();
        for grant in [256 * 1024 * 1024, 8 * 1024 * 1024 * 1024, 64 * 1024 * 1024 * 1024] {
            let memory = MemoryControlPolicy {
                device_budget_bytes: grant,
                max_source_chunk_bytes: MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES,
                max_row_groups_per_chunk: 1,
                max_retry_attempts: 3,
                min_retry_chunk_row_groups: 1,
            };
            assert_eq!(batching.generic_source_batch_target_bytes(memory, false), Some(grant / 4));
            assert_eq!(
                batching.generic_source_batch_target_bytes(memory, true),
                Some((grant / 4).min(4 * 1024 * 1024 * 1024))
            );
        }
    }

    #[test]
    fn source_adjacent_targets_scale_with_grant_and_preserve_explicit_limit() {
        let policy = BoundedSourceBatchingPolicy::default();
        for grant in [256 * 1024 * 1024, 8 * 1024 * 1024 * 1024, 64 * 1024 * 1024 * 1024] {
            assert_eq!(policy.source_adjacent_raw_source_batch_max_bytes(grant, true), grant / 2 / 3);
            assert_eq!(policy.source_adjacent_raw_source_batch_max_bytes(grant, false), grant / 4);
            let partitions = policy.source_adjacent_max_input_partitions(grant) as u64;
            let batch_bytes = policy.source_adjacent_partition_batch_byte_limit_for_budget(grant);
            assert!(partitions >= 1);
            assert!(
                partitions * batch_bytes <= batch_bytes + MemoryControlPolicy::retained_state_share_bytes(grant),
                "a full batch of every partition may wait under a grant of {grant} bytes"
            );
            let explicit = MemoryControlPolicy {
                device_budget_bytes: grant,
                max_source_chunk_bytes: 16 * 1024 * 1024,
                max_row_groups_per_chunk: 1,
                max_retry_attempts: 3,
                min_retry_chunk_row_groups: 1,
            };
            assert_eq!(policy.source_adjacent_raw_source_batch_target_bytes(explicit, true, 1), 16 * 1024 * 1024);
            let default_target = MemoryControlPolicy {
                max_source_chunk_bytes: MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES,
                ..explicit
            };
            assert_eq!(policy.source_adjacent_raw_source_batch_target_bytes(default_target, false, 1), grant / 4);
            assert_eq!(
                policy.source_adjacent_raw_source_batch_target_bytes(default_target, false, 4),
                grant / 16,
                "four concurrent batches share one batch's working set"
            );
        }
    }

    #[test]
    fn source_adjacent_partition_batch_byte_limit_tracks_device_budget_with_bounds() {
        let policy = BoundedSourceBatchingPolicy::default();

        assert_eq!(
            policy.source_adjacent_partition_batch_byte_limit_for_budget(16 * 1024 * 1024 * 1024),
            BoundedSourceBatchingPolicy::DEFAULT_SOURCE_ADJACENT_PARTITIONED_AGGREGATE_MAX_BATCH_BYTES
        );
        assert_eq!(
            policy.source_adjacent_partition_batch_byte_limit_for_budget(4 * 1024 * 1024 * 1024),
            512 * 1024 * 1024
        );
        assert_eq!(
            policy.source_adjacent_partition_batch_byte_limit_for_budget(256 * 1024 * 1024),
            BoundedSourceBatchingPolicy::DEFAULT_SOURCE_ADJACENT_PARTITIONED_AGGREGATE_MIN_BATCH_BYTES
        );
    }
}
