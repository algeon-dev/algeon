//! Byte targets that size one hash partition or one streamed output slice.
//!
//! Each target is a fixed share of the attempt's cap, clamped to a floor and a
//! ceiling. The share leaves room for the operator temporaries that one
//! partition or slice creates beside its input (a libcudf groupby's hash table
//! and output, a hash join's gather maps and gathered output). Partition counts
//! derived from these targets are also the starting width of the retry trees in
//! the partitioned join driver and the final merge; the allocator still decides
//! whether a given partition fits.

use query_planning::execution_contracts::MemoryControlPolicy;

/// Internal byte-target policy for bounded partitioning and streaming.
///
/// These targets control how bounded execution splits large aggregate and join
/// work into GPU-sized pieces. They are intentionally not exposed as
/// user-facing settings; public resource control remains the bounded memory policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::exec::bounded) struct BoundedPartitionTargetPolicy {
    aggregate_partition_min_target_bytes: u64,
    aggregate_partition_max_target_bytes: u64,
    aggregate_partition_budget_divisor: u64,
    reusable_hash_join_stream_min_target_bytes: u64,
    reusable_hash_join_stream_max_target_bytes: u64,
    reusable_hash_join_stream_budget_divisor: u64,
    reusable_hash_join_stream_live_divisor: u64,
    reusable_hash_join_gather_map_budget_divisor: u64,
}

impl BoundedPartitionTargetPolicy {
    pub(in crate::exec::bounded) const DEFAULT_AGGREGATE_PARTITION_MIN_TARGET_BYTES: u64 = 128 * 1024 * 1024;
    pub(in crate::exec::bounded) const DEFAULT_AGGREGATE_PARTITION_MAX_TARGET_BYTES: u64 = 1024 * 1024 * 1024;
    pub(in crate::exec::bounded) const DEFAULT_AGGREGATE_PARTITION_BUDGET_DIVISOR: u64 = 32;
    pub(in crate::exec::bounded) const DEFAULT_REUSABLE_HASH_JOIN_STREAM_MIN_TARGET_BYTES: u64 = 128 * 1024 * 1024;
    pub(in crate::exec::bounded) const DEFAULT_REUSABLE_HASH_JOIN_STREAM_MAX_TARGET_BYTES: u64 = 512 * 1024 * 1024;
    pub(in crate::exec::bounded) const DEFAULT_REUSABLE_HASH_JOIN_STREAM_BUDGET_DIVISOR: u64 = 8;
    pub(in crate::exec::bounded) const DEFAULT_REUSABLE_HASH_JOIN_STREAM_LIVE_DIVISOR: u64 = 16;
    pub(in crate::exec::bounded) const DEFAULT_REUSABLE_HASH_JOIN_GATHER_MAP_BUDGET_DIVISOR: u64 = 4;

    /// Input bytes one hash partition of a grouped aggregate should hold. Each
    /// partition is aggregated whole by libcudf groupby, whose hash table and
    /// output scale with the partition, and the merge of its partial states
    /// derives its fold thresholds from the same target.
    pub(in crate::exec::bounded) fn aggregate_partition_target_bytes(self, device_budget_bytes: u64) -> u64 {
        (device_budget_bytes / self.aggregate_partition_budget_divisor)
            .clamp(self.aggregate_partition_min_target_bytes, self.aggregate_partition_max_target_bytes)
    }

    /// Bytes of the larger join input per hash partition. One partition pair
    /// is joined with one cuDF hash join whose gather maps scale with matches,
    /// and the partition count this target yields is the logical width from
    /// which retry repartitioning bisects. The same bytes cap the probe slices
    /// that the attempt's partitioned hash joins defer, in total, for the
    /// partitions without a kept table: the attempt's batch store sets that
    /// cap from [`MemoryControlPolicy::partitioned_join_target_bytes`].
    pub(in crate::exec::bounded) fn partitioned_join_target_bytes(self, device_budget_bytes: u64) -> u64 {
        MemoryControlPolicy::partitioned_join_target_bytes(device_budget_bytes)
    }

    /// Output bytes one call of a partitioned join may produce, and that its lazy
    /// source joins before it yields them as one frame. It is the target of one
    /// partition's input, limited to the share of the cap that also limits a slice
    /// of the reusable hash join. The reusable join gathers its slices from one
    /// pair of maps. A partitioned join probes again for each range, and a grouped
    /// aggregate above it makes one partial state per frame, so its frames stay
    /// larger.
    pub(in crate::exec::bounded) fn partitioned_join_output_target_bytes(self, device_budget_bytes: u64) -> u64 {
        self.partitioned_join_target_bytes(device_budget_bytes)
            .min(device_budget_bytes / self.reusable_hash_join_stream_live_divisor)
            .max(1)
    }

    /// Bytes of partition hash tables that the attempt's partitioned hash joins
    /// may keep across probe pieces, in total, together with what grouped
    /// aggregates charge to the same share (`HoldShare::RetainedState`). The rest of the cap
    /// stays for the build partitions, the deferred probe slices, the probe piece and its
    /// gather maps and output; a partition whose table does not fit is joined
    /// with a table built for one batch of deferred probe slices and dropped
    /// after it. The share is the retained-state share of
    /// [`MemoryControlPolicy`], which also bounds the shared probe frames the
    /// planner keeps instead of replaying.
    pub(in crate::exec::bounded) fn partitioned_join_retained_hash_table_bytes(self, device_budget_bytes: u64) -> u64 {
        MemoryControlPolicy::retained_state_share_bytes(device_budget_bytes)
    }

    /// Bytes of whole build chunks a streaming join build may hold while its
    /// estimate still allows a large build and its observed size does not
    /// prove one. Reaching it commits the build to partitions. It equals the
    /// share kept partition tables use: an undecided build holds no more than
    /// partitioned joins may retain across probe pieces. Holds of different
    /// joins do not add up because the coordinator consumes one build stream
    /// at a time.
    pub(in crate::exec::bounded) fn undecided_join_build_hold_bytes(self, device_budget_bytes: u64) -> u64 {
        self.partitioned_join_retained_hash_table_bytes(device_budget_bytes)
    }

    /// Output bytes one materialized slice of a reusable hash join may produce.
    ///
    /// The clamped policy share is further limited to a fraction of
    /// `remaining_bytes` when that is nonzero. The caller passes the attempt's
    /// immutable device budget as `remaining_bytes`. That value is not a live
    /// remainder, so in practice this second term lowers the slice below the
    /// policy floor only for small caps. The slice is sized on output bytes
    /// because the build table stays resident across every slice and the
    /// gathered output is the part that varies.
    pub(in crate::exec::bounded) fn reusable_hash_join_stream_target_output_bytes(
        self,
        memory_policy: MemoryControlPolicy,
        remaining_bytes: u64,
    ) -> u64 {
        let policy_target = (memory_policy.device_budget_bytes / self.reusable_hash_join_stream_budget_divisor)
            .clamp(self.reusable_hash_join_stream_min_target_bytes, self.reusable_hash_join_stream_max_target_bytes);
        let live_target = remaining_bytes.saturating_div(self.reusable_hash_join_stream_live_divisor);
        if live_target == 0 { policy_target } else { policy_target.min(live_target) }
    }

    /// Bytes the two gather maps of one probe row range of a reusable hash join may take.
    ///
    /// The maps hold one entry per match and stay resident while the range's output is gathered
    /// slice by slice, beside the build, the probe chunk and what the consumer holds. A probe
    /// whose matches need more is cut into row ranges before any map is allocated. The share
    /// follows the attempt's cap and has no ceiling: a larger cap takes a larger probe in one
    /// call, which is what a probe with few matches per row already does.
    pub(in crate::exec::bounded) fn reusable_hash_join_gather_map_target_bytes(self, device_budget_bytes: u64) -> u64 {
        (device_budget_bytes / self.reusable_hash_join_gather_map_budget_divisor).max(1)
    }
}

impl Default for BoundedPartitionTargetPolicy {
    fn default() -> Self {
        Self {
            aggregate_partition_min_target_bytes: Self::DEFAULT_AGGREGATE_PARTITION_MIN_TARGET_BYTES,
            aggregate_partition_max_target_bytes: Self::DEFAULT_AGGREGATE_PARTITION_MAX_TARGET_BYTES,
            aggregate_partition_budget_divisor: Self::DEFAULT_AGGREGATE_PARTITION_BUDGET_DIVISOR,
            reusable_hash_join_stream_min_target_bytes: Self::DEFAULT_REUSABLE_HASH_JOIN_STREAM_MIN_TARGET_BYTES,
            reusable_hash_join_stream_max_target_bytes: Self::DEFAULT_REUSABLE_HASH_JOIN_STREAM_MAX_TARGET_BYTES,
            reusable_hash_join_stream_budget_divisor: Self::DEFAULT_REUSABLE_HASH_JOIN_STREAM_BUDGET_DIVISOR,
            reusable_hash_join_stream_live_divisor: Self::DEFAULT_REUSABLE_HASH_JOIN_STREAM_LIVE_DIVISOR,
            reusable_hash_join_gather_map_budget_divisor: Self::DEFAULT_REUSABLE_HASH_JOIN_GATHER_MAP_BUDGET_DIVISOR,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_partition_target_bytes_tracks_budget_with_bounds() {
        let policy = BoundedPartitionTargetPolicy::default();

        assert_eq!(
            policy.aggregate_partition_target_bytes(2 * 1024 * 1024 * 1024),
            BoundedPartitionTargetPolicy::DEFAULT_AGGREGATE_PARTITION_MIN_TARGET_BYTES
        );
        assert_eq!(policy.aggregate_partition_target_bytes(16 * 1024 * 1024 * 1024), 512 * 1024 * 1024);
        assert_eq!(
            policy.aggregate_partition_target_bytes(128 * 1024 * 1024 * 1024),
            BoundedPartitionTargetPolicy::DEFAULT_AGGREGATE_PARTITION_MAX_TARGET_BYTES
        );
    }

    #[test]
    fn partitioned_join_target_bytes_tracks_budget_with_bounds() {
        let policy = BoundedPartitionTargetPolicy::default();

        assert_eq!(
            policy.partitioned_join_target_bytes(1024 * 1024 * 1024),
            MemoryControlPolicy::PARTITIONED_JOIN_MIN_TARGET_BYTES
        );
        assert_eq!(policy.partitioned_join_target_bytes(8 * 1024 * 1024 * 1024), 512 * 1024 * 1024);
        assert_eq!(policy.partitioned_join_target_bytes(32 * 1024 * 1024 * 1024), 2 * 1024 * 1024 * 1024);
        assert_eq!(
            policy.partitioned_join_target_bytes(95 * 1024 * 1024 * 1024),
            95 * 1024 * 1024 * 1024 / MemoryControlPolicy::PARTITIONED_JOIN_BUDGET_DIVISOR
        );
        assert_eq!(
            policy.partitioned_join_target_bytes(128 * 1024 * 1024 * 1024),
            MemoryControlPolicy::PARTITIONED_JOIN_MAX_TARGET_BYTES
        );
    }

    #[test]
    fn reusable_hash_join_stream_target_respects_policy_and_live_bytes() {
        let policy = BoundedPartitionTargetPolicy::default();
        let memory_policy = MemoryControlPolicy {
            device_budget_bytes: 8 * 1024 * 1024 * 1024,
            max_source_chunk_bytes: 1024,
            max_row_groups_per_chunk: 1,
            max_retry_attempts: 1,
            min_retry_chunk_row_groups: 1,
        };

        assert_eq!(
            policy.reusable_hash_join_stream_target_output_bytes(memory_policy, 0),
            BoundedPartitionTargetPolicy::DEFAULT_REUSABLE_HASH_JOIN_STREAM_MAX_TARGET_BYTES
        );
        let small_budget_policy = MemoryControlPolicy {
            device_budget_bytes: 512 * 1024 * 1024,
            max_source_chunk_bytes: 1024,
            max_row_groups_per_chunk: 1,
            max_retry_attempts: 1,
            min_retry_chunk_row_groups: 1,
        };
        assert_eq!(
            policy.reusable_hash_join_stream_target_output_bytes(small_budget_policy, 0),
            BoundedPartitionTargetPolicy::DEFAULT_REUSABLE_HASH_JOIN_STREAM_MIN_TARGET_BYTES
        );
        assert_eq!(
            policy.reusable_hash_join_stream_target_output_bytes(small_budget_policy, 15),
            BoundedPartitionTargetPolicy::DEFAULT_REUSABLE_HASH_JOIN_STREAM_MIN_TARGET_BYTES
        );
        assert_eq!(
            policy.reusable_hash_join_stream_target_output_bytes(memory_policy, 1024 * 1024 * 1024),
            64 * 1024 * 1024
        );
    }
}
