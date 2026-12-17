//! When the partial states of one aggregate partition merge, and how many one merge reads.
//!
//! Every partial aggregate leaves one state per partition it touched. This policy decides when a
//! partition's waiting states fold into its merged state, and how the fan-in shrinks after the
//! query cap rejected a merge. Two is the smallest fan-in that makes progress, because merging a
//! single state returns that state.

/// Fold thresholds and fan-in bounds. They derive from the aggregate partition target and are no
/// user setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::exec::bounded) struct BoundedFinalMergePolicy {
    final_merge_min_fan_in: usize,
    final_merge_retry_fan_in_divisor: usize,
    charged_push_divisor: u64,
    min_fold_divisor: u64,
    max_waiting_states: usize,
}

/// What happens to one partition's waiting states (`BoundedFinalMergePolicy::partition_fold`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::exec::bounded) enum PartitionFold {
    /// Fold the waiting states into the partition's merged state now.
    Fold,
    /// Fold now unless the attempt's retained-state share accepts the waiting
    /// bytes, in which case the states wait for a later fold.
    FoldUnlessHeld,
    /// Keep collecting states.
    Keep,
}

impl BoundedFinalMergePolicy {
    pub(in crate::exec::bounded) const DEFAULT_FINAL_MERGE_MIN_FAN_IN: usize = 2;
    pub(in crate::exec::bounded) const DEFAULT_FINAL_MERGE_RETRY_FAN_IN_DIVISOR: usize = 2;
    pub(in crate::exec::bounded) const DEFAULT_CHARGED_PUSH_DIVISOR: u64 = 4;
    pub(in crate::exec::bounded) const DEFAULT_MIN_FOLD_DIVISOR: u64 = 8;
    pub(in crate::exec::bounded) const DEFAULT_MAX_WAITING_STATES: usize = 16;

    /// Fan-in for the next attempt after a merge level failed with a
    /// retryable resource error: halved, rounding up, never below the minimum.
    /// `None` means the fan-in was already minimal and this retry path is
    /// exhausted; the caller reports the original failure.
    pub(in crate::exec::bounded) fn reduce_merge_fan_in(self, merge_fan_in: usize) -> Option<usize> {
        if merge_fan_in <= self.final_merge_min_fan_in {
            return None;
        }

        Some(merge_fan_in.div_ceil(self.final_merge_retry_fan_in_divisor).max(self.final_merge_min_fan_in))
    }

    /// Bytes past which a state that arrives lets the earlier ones wait only under a charge.
    fn charged_push_bytes(self, partition_target_bytes: u64) -> u64 {
        (partition_target_bytes / self.charged_push_divisor).max(1)
    }

    /// Smallest waiting byte count that folds when the states cannot be charged. Above it such a
    /// partition folds once its waiting states match the merged state.
    fn min_fold_bytes(self, partition_target_bytes: u64) -> u64 {
        (partition_target_bytes / self.min_fold_divisor).max(1)
    }

    /// Whether one partition's waiting states fold, judged after a state was added.
    ///
    /// A fold reads the partition's merged state and its waiting states, and
    /// each fold hashes the merged state again. The states therefore wait until
    /// they fill one aggregate partition target or match the merged state,
    /// whichever is larger, or reach the count bound. A partition whose
    /// input stays below one target is then hashed once, at the end of the
    /// input, and one that outgrows it folds each time its waiting bytes
    /// match the merged state, so its merged rows are hashed O(log) times.
    /// States kept past the larger of the merged state and the minimum fold
    /// bytes are charged to the attempt's retained-state share. When the share
    /// refuses them the partition folds there.
    pub(in crate::exec::bounded) fn partition_fold(
        self,
        waiting: usize,
        waiting_bytes: u64,
        merged_bytes: u64,
        partition_target_bytes: u64,
    ) -> PartitionFold {
        if waiting == 0 {
            return PartitionFold::Keep;
        }
        if waiting >= self.max_waiting_states || waiting_bytes >= merged_bytes.max(partition_target_bytes) {
            return PartitionFold::Fold;
        }
        if waiting_bytes >= merged_bytes.max(self.min_fold_bytes(partition_target_bytes)) {
            return PartitionFold::FoldUnlessHeld;
        }
        PartitionFold::Keep
    }

    /// Whether a partition folds again before its input ends, when `incoming` more states of
    /// `incoming_bytes` in all still join its `waiting` ones before that end. Only the fold that
    /// `partition_fold` forces counts, as if the attempt could hold every waiting state, because a
    /// partition whose states may be held waits for its last fold.
    pub(in crate::exec::bounded) fn folds_before_input_ends(
        self,
        waiting: usize,
        waiting_bytes: u64,
        merged_bytes: u64,
        incoming: usize,
        incoming_bytes: u64,
        partition_target_bytes: u64,
    ) -> bool {
        self.partition_fold(
            waiting.saturating_add(incoming),
            waiting_bytes.saturating_add(incoming_bytes),
            merged_bytes,
            partition_target_bytes,
        ) == PartitionFold::Fold
    }

    /// The same rule judged before a state of `incoming_bytes` joins the partition. The waiting
    /// states fold first when their count is full or when they and the incoming bytes would pass
    /// the larger of the target and the merged state, so one fold never reads more than that plus
    /// the merged state.
    pub(in crate::exec::bounded) fn partition_fold_before_push(
        self,
        waiting: usize,
        waiting_bytes: u64,
        merged_bytes: u64,
        incoming_bytes: u64,
        partition_target_bytes: u64,
    ) -> PartitionFold {
        if waiting == 0 {
            return PartitionFold::Keep;
        }
        let bytes = waiting_bytes.saturating_add(incoming_bytes);
        if waiting >= self.max_waiting_states || bytes > merged_bytes.max(partition_target_bytes) {
            return PartitionFold::Fold;
        }
        if bytes > self.charged_push_bytes(partition_target_bytes) {
            return PartitionFold::FoldUnlessHeld;
        }
        PartitionFold::Keep
    }
}

impl Default for BoundedFinalMergePolicy {
    fn default() -> Self {
        Self {
            final_merge_min_fan_in: Self::DEFAULT_FINAL_MERGE_MIN_FAN_IN,
            final_merge_retry_fan_in_divisor: Self::DEFAULT_FINAL_MERGE_RETRY_FAN_IN_DIVISOR,
            charged_push_divisor: Self::DEFAULT_CHARGED_PUSH_DIVISOR,
            min_fold_divisor: Self::DEFAULT_MIN_FOLD_DIVISOR,
            max_waiting_states: Self::DEFAULT_MAX_WAITING_STATES,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduce_merge_fan_in_preserves_retry_floor_and_halving_shape() {
        let policy = BoundedFinalMergePolicy::default();

        assert_eq!(policy.reduce_merge_fan_in(1), None);
        assert_eq!(policy.reduce_merge_fan_in(2), None);
        assert_eq!(policy.reduce_merge_fan_in(3), Some(2));
        assert_eq!(policy.reduce_merge_fan_in(4), Some(2));
        assert_eq!(policy.reduce_merge_fan_in(5), Some(3));
    }

    /// With a 100-byte target, one waiting state of 40 bytes and a merged state of 30 bytes, the
    /// partition folds again once what still comes brings its waiting bytes to the target or its
    /// waiting count to 16. A partition that receives nothing more does not fold again.
    #[test]
    fn a_partition_folds_before_its_input_ends_at_the_bounds_of_a_fold() {
        let policy = BoundedFinalMergePolicy::default();
        let folds = |incoming, incoming_bytes| policy.folds_before_input_ends(1, 40, 30, incoming, incoming_bytes, 100);

        assert!(folds(1, 60));
        assert!(!folds(1, 59));
        assert!(folds(15, 15));
        assert!(!folds(14, 14));
        assert!(!folds(0, 0));
        assert!(
            policy.folds_before_input_ends(1, 40, 130, 1, 90, 100),
            "a merged state larger than the target sets the bound"
        );
        assert!(!policy.folds_before_input_ends(1, 40, 130, 1, 89, 100));
    }
}
