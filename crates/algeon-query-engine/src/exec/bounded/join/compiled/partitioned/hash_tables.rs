//! Hash tables a streamed partitioned hash join keeps over its build partitions, and the probe
//! slices it defers for the partitions that keep none.
//!
//! A streamed probe pairs every probe piece with every build partition. Built per pair, the table of
//! a build partition would be built once per probe piece, and a downstream partitioned join would
//! multiply that again by its own piece count. The probe owner therefore builds each partition's
//! table once, when the first probe piece arrives, and joins every later piece against it.
//!
//! Kept tables count against two limits. The attempt's retained-state total, which kept tables
//! share with the slices grouped aggregates hold, stays within the share that
//! `BoundedPartitionTargetPolicy::partitioned_join_retained_hash_table_bytes` sets
//! (`BoundedExecutionAttempt::charge_retained_join_table`), with each table charged at its
//! pre-build reservation size plus the key columns the table copies. The query domain's allocator
//! still enforces the grant: a kept table is an ordinary allocation of the attempt. A partition
//! that does not fit under the share, or whose table the allocator rejects, keeps no table. The
//! allocator's rejection also ends retention for the partitions after it, since memory is already
//! short.
//!
//! A partition without a kept table builds one table per batch of probe input instead of one per
//! piece. The probe owner copies that partition's rows out of each piece and holds them
//! (`DeferredProbePartitions`). The slices all joins of the attempt hold stay within one
//! partitioned-join target (`BoundedExecutionAttempt::deferred_join_probe_charge`). When a piece's
//! slices would pass it, the partitions with the most held bytes are joined first, each as one
//! concatenated batch against a table built for it and dropped after it, until the rest fits. The
//! slices still held when the probe input ends are joined then. Inner joins and left joins that
//! preserve the probe side are the only streamed shapes, and each probe row's output depends only
//! on its build partition, so the order in which slices are joined does not change the result.
//! Execution lanes hold nothing: they return their slices to the coordinator, which holds and joins
//! them (`DeferredProbeSlices`).
//!
//! A pair whose join does not fit one call is joined in ranges of its probe rows (`driver.rs`).
//! Without a kept table, the table built for the pair then stays for its ranges if the retained
//! share takes its charge, and is dropped with the pair (`PairHashTable`).
//!
//! A lazy probe owns its build partitions before its first probe piece exists, and that piece may
//! come from a source that sizes its reads to the attempt's free device bytes. The probe therefore
//! charges the tables it may keep when it takes the build partitions and announces their bytes
//! (`PartitionedJoinHashTables::announced`, `ExecutionContext::announce_pending_device_bytes`).
//! It withdraws the announcement once the set is decided.
//!
//! The tables are built on the coordinator's stream and are only read afterwards, so execution
//! lanes probe them concurrently on their own streams (`RetainedPartitionHashTables`). They are
//! released, and their charges returned, with the probe state that owns the build partitions.

use std::sync::Arc;

use cudf::ReadPublicationBuilder;
use query_runtime::runtime::{HoldCharge, PendingDeviceAllocation, resident::GpuHashJoinBuildHandle};

use super::{
    BoundedExecutionAttempt, BoundedJoinSideFrame, DataFrame, GpuDataFrame, JoinNode, JoinSide, PartitionedJoinSide,
    Result, StreamedPartitionedJoinSummary, bounded_invariant_violation, compiled_keyed_equality_hash_join_options,
    cudf_query_error, join_keys_for_side, observe_device_memory_bytes,
};
use crate::exec::{
    bounded::{
        compiled::lanes::{LaneHandoff, LaneOutput},
        join::hash::build_bounded_hash_join,
    },
    join::select_join_key_columns,
    retry::{is_retryable_resource_error, record_retryable_resource_error},
};

/// The kept partition tables of one partitioned hash join and their charges against the attempt's
/// retained share. Undecided until the first probe piece; after that the set does not change.
pub(in crate::exec::bounded::join::compiled) struct PartitionedJoinHashTables {
    tables: Option<RetainedPartitionHashTables>,
    /// The charge of each build partition whose table is kept or, while undecided, may be kept.
    /// Empty until the partitions are charged.
    charges: Vec<Option<HoldCharge>>,
    /// The bytes charged for an undecided set, announced to the attempt until the set is decided.
    announced: Option<PendingDeviceAllocation>,
}

/// Read-only view of the kept tables, indexed by build partition. `None` marks a partition joined
/// with a table built for one batch of probe input. Clones share the tables.
#[derive(Clone)]
pub(super) struct RetainedPartitionHashTables(Arc<[Option<GpuHashJoinBuildHandle>]>);

impl RetainedPartitionHashTables {
    pub(super) fn table(&self, partition: usize) -> Option<&GpuHashJoinBuildHandle> {
        self.0.get(partition).and_then(Option::as_ref)
    }

    /// Adds every kept table to a read publication.
    pub(super) fn cover_reads<'a>(&self, publication: ReadPublicationBuilder<'a>) -> ReadPublicationBuilder<'a> {
        self.0.iter().flatten().fold(publication, |publication, table| table.cover_reads(publication))
    }
}

impl PartitionedJoinHashTables {
    pub(super) fn undecided() -> Self {
        Self { tables: None, charges: Vec::new(), announced: None }
    }

    /// An undecided set over `build_partitioned` that charges the tables it may keep now and
    /// announces their bytes, so that the reads of the first probe pieces leave room for them.
    pub(super) fn announced(
        execution: &BoundedExecutionAttempt<'_>,
        node: &JoinNode,
        build_side: JoinSide,
        build_partitioned: &PartitionedJoinSide,
    ) -> Result<Self> {
        let PartitionedJoinSide::Split { partitions, .. } = build_partitioned else {
            return Ok(Self::undecided());
        };
        let (charges, charged_bytes) = charge_kept_tables(execution, node, build_side, partitions)?;
        let announced = Some(execution.context().announce_pending_device_bytes(charged_bytes));
        Ok(Self { tables: None, charges, announced })
    }

    /// A decided set over tables another owner keeps, for a lane that probes them. It holds no
    /// charge.
    pub(super) fn shared(tables: RetainedPartitionHashTables) -> Self {
        Self { tables: Some(tables), charges: Vec::new(), announced: None }
    }

    /// Returns the kept tables, deciding them on the first call.
    ///
    /// With `retain` false, which a probe of one piece passes, no table is kept. Otherwise each
    /// partition in order is sized and charged, unless `announced` already did that, and the table
    /// of each charged partition is built. The builds and the kept bytes are recorded in `summary`.
    /// A retryable allocation failure keeps the tables built so far and keeps none after it; any
    /// other failure is returned and leaves the set undecided.
    pub(super) fn decide(
        &mut self,
        execution: &mut BoundedExecutionAttempt<'_>,
        node: &JoinNode,
        build_side: JoinSide,
        build_partitioned: &PartitionedJoinSide,
        retain: bool,
        summary: &mut StreamedPartitionedJoinSummary,
    ) -> Result<RetainedPartitionHashTables> {
        if let Some(tables) = &self.tables {
            return Ok(tables.clone());
        }
        let PartitionedJoinSide::Split { partitions, .. } = build_partitioned else {
            return Err(bounded_invariant_violation(
                "partitioned hash join keeps hash tables only over split build partitions",
                "partitioned_join_build_not_split",
            ));
        };
        if !retain {
            self.charges.clear();
        } else if self.charges.is_empty() {
            self.charges = charge_kept_tables(execution, node, build_side, partitions)?.0;
        }
        let mut tables = vec![None; partitions.len()];
        if retain {
            let build_keys = join_keys_for_side(node, build_side);
            let hash_options = compiled_keyed_equality_hash_join_options(node);
            let exec_runtime = execution.context().runtime()?;
            let overrides = exec_runtime.exec();
            for (partition, frame) in partitions.iter().enumerate() {
                if self.charges[partition].is_none() {
                    continue;
                }
                execution.check_cancellation("query_engine.bounded.join.partition_hash_table_build")?;
                match build_bounded_hash_join(
                    execution,
                    node,
                    frame,
                    &build_keys,
                    hash_options,
                    build_side,
                    overrides,
                    true,
                ) {
                    Ok((hash_join, hash_table_bytes)) => {
                        summary.record_retained_hash_table(hash_table_bytes);
                        tables[partition] = Some(hash_join);
                    },
                    Err(error) if is_retryable_resource_error(&error) => {
                        record_retryable_resource_error(&error, execution.metrics());
                        self.charges[partition..].fill_with(|| None);
                        break;
                    },
                    Err(error) => return Err(error.with_fact_if_absent("partition", partition)),
                }
            }
        }
        let tables = RetainedPartitionHashTables(tables.into());
        self.tables = Some(tables.clone());
        // The kept tables are allocated now and the others will not be kept.
        self.announced = None;
        Ok(tables)
    }
}

/// Charges the attempt's retained share for a kept table over each build partition, in partition
/// order, and returns the charges with their total bytes. `None` marks a partition whose table
/// does not fit under the share. A table is charged at its pre-build reservation size plus the key
/// columns it copies.
fn charge_kept_tables(
    execution: &BoundedExecutionAttempt<'_>,
    node: &JoinNode,
    build_side: JoinSide,
    partitions: &[DataFrame],
) -> Result<(Vec<Option<HoldCharge>>, u64)> {
    let mut charged_bytes = 0u64;
    let mut charges = Vec::with_capacity(partitions.len());
    for (partition, frame) in partitions.iter().enumerate() {
        let (charge, bytes) = charge_partition_table(execution, node, build_side, partition, frame)?;
        if charge.is_some() {
            charged_bytes = charged_bytes.saturating_add(bytes);
        }
        charges.push(charge);
    }
    Ok((charges, charged_bytes))
}

/// Charges the attempt's retained share for a table over `frame`, the whole build partition
/// `partition`, and returns the charge, or `None` when it does not fit, with its bytes.
fn charge_partition_table(
    execution: &BoundedExecutionAttempt<'_>,
    node: &JoinNode,
    build_side: JoinSide,
    partition: usize,
    frame: &DataFrame,
) -> Result<(Option<HoldCharge>, u64)> {
    let build_keys = join_keys_for_side(node, build_side);
    let hash_options = compiled_keyed_equality_hash_join_options(node);
    let exec_runtime = execution.context().runtime()?;
    let table_bytes = frame
        .on(exec_runtime.exec())
        .hash_join_pre_build_reservation_size_bytes(&build_keys, hash_options)
        .map_err(|error| {
            cudf_query_error(
                "query_engine.bounded.join.partition_hash_table_size",
                "failed to size a partitioned join build partition hash table",
                error,
            )
            .with_fact("partition", partition)
            .with_fact("build_side", build_side)
        })?;
    let key_frame = select_join_key_columns(frame, &build_keys).map_err(|error| {
        cudf_query_error(
            "query_engine.bounded.join.partition_hash_table_keys",
            "failed to select the key columns of a partitioned join build partition",
            error,
        )
        .with_fact("partition", partition)
    })?;
    let key_bytes = observe_device_memory_bytes(&GpuDataFrame::new(key_frame), execution.metrics())?;
    let bytes = (table_bytes as u64).saturating_add(key_bytes);
    Ok((execution.charge_retained_join_table(bytes), bytes))
}

/// The hash table built for one partition pair, held while probe row ranges replace the pair.
///
/// Its owner drops it when the pair is joined, on error and on release.
#[derive(Default)]
pub(super) struct PairHashTable(Option<HeldPairTable>);

struct HeldPairTable {
    partition: usize,
    table: GpuHashJoinBuildHandle,
    /// Returns the table's bytes to the retained share when the table drops.
    _charge: HoldCharge,
}

impl PairHashTable {
    /// The held table, when the pair about to be joined has the whole build partition the table was
    /// built over (`whole_build_partition`). Any other pair, such as a repartitioned child, drops
    /// the held table before it allocates.
    pub(super) fn for_pair(&mut self, whole_build_partition: Option<usize>) -> Option<GpuHashJoinBuildHandle> {
        if self.0.as_ref().map(|held| held.partition) != whole_build_partition {
            self.0 = None;
        }
        self.0.as_ref().map(|held| held.table.clone())
    }

    /// Holds `table`, built over the whole build partition `partition` in `frame`, if the retained
    /// share takes its charge. Otherwise the table drops here and each range builds its own.
    pub(super) fn hold(
        &mut self,
        execution: &BoundedExecutionAttempt<'_>,
        node: &JoinNode,
        partition: usize,
        frame: &DataFrame,
        table: GpuHashJoinBuildHandle,
    ) -> Result<()> {
        let (charge, _) = charge_partition_table(execution, node, node.spec.build_side, partition, frame)?;
        self.0 = charge.map(|charge| HeldPairTable { partition, table, _charge: charge });
        Ok(())
    }
}

/// Probe slices of the partitions without a kept table, indexed by build partition. Each slice is a
/// copy of one probe piece's rows of that partition, so the piece itself can be released.
pub(super) struct DeferredProbeSlices {
    partitions: Vec<Vec<BoundedJoinSideFrame>>,
}

impl LaneOutput for DeferredProbeSlices {
    fn move_to_coordinator(self, handoff: &LaneHandoff<'_>) -> Result<Self> {
        let partitions = self
            .partitions
            .into_iter()
            .map(|slices| {
                slices
                    .into_iter()
                    .map(|slice| Ok(BoundedJoinSideFrame { frame: handoff.data_frame(slice.frame)?, ..slice }))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { partitions })
    }
}

impl DeferredProbeSlices {
    pub(super) fn new(partition_count: usize) -> Self {
        Self { partitions: (0..partition_count).map(|_| Vec::new()).collect() }
    }

    /// Adds one slice of `partition`. A slice without rows adds nothing to the join's output and
    /// is dropped.
    pub(super) fn push(&mut self, partition: usize, slice: BoundedJoinSideFrame) {
        if slice.rows > 0 {
            self.partitions[partition].push(slice);
        }
    }

    pub(super) fn append(&mut self, other: Self) {
        for (held, arriving) in self.partitions.iter_mut().zip(other.partitions) {
            held.extend(arriving);
        }
    }

    fn partition_bytes(&self, partition: usize) -> u64 {
        self.partitions[partition].iter().map(|slice| slice.bytes).fold(0, u64::saturating_add)
    }
}

/// The deferred probe slices a partitioned hash join holds, with their charge against the
/// attempt's deferred total.
pub(super) struct DeferredProbePartitions {
    held: DeferredProbeSlices,
    charge: HoldCharge,
}

/// The slices of one build partition to join as one batch.
pub(super) struct DeferredProbeBatch {
    pub(super) partition: usize,
    pub(super) slices: Vec<BoundedJoinSideFrame>,
}

/// Arriving slices whose batches `DeferredProbePartitions::admit` returned, to be committed when
/// this probe piece is not read again.
pub(super) struct DeferredProbeAdmission {
    arriving: DeferredProbeSlices,
    joined: Vec<usize>,
    held_bytes: u64,
}

impl DeferredProbePartitions {
    /// An empty set for `partition_count` partitions, or `None` on a lane attempt, which defers
    /// nothing of its own.
    pub(super) fn new(execution: &BoundedExecutionAttempt<'_>, partition_count: usize) -> Option<Self> {
        let charge = execution.deferred_join_probe_charge()?;
        Some(Self { held: DeferredProbeSlices::new(partition_count), charge })
    }

    /// The batches that `arriving` makes too large to hold, to be joined now, with the admission
    /// that `commit` applies.
    ///
    /// The partitions are chosen by `deferred_partitions_to_join` against what this join's charge
    /// can grow to. A batch is one partition's held and arriving slices. The held slices are
    /// shared, not moved, so an admission that is not committed leaves the set as it was and drops
    /// only the arriving slices.
    pub(super) fn admit(&self, arriving: DeferredProbeSlices) -> (Vec<DeferredProbeBatch>, DeferredProbeAdmission) {
        let combined_bytes = (0..self.held.partitions.len())
            .map(|partition| self.held.partition_bytes(partition).saturating_add(arriving.partition_bytes(partition)))
            .collect::<Vec<_>>();
        let (joined, held_bytes) = deferred_partitions_to_join(&combined_bytes, self.charge.limit_bytes());
        let batches = joined
            .iter()
            .map(|&partition| {
                let slices = self.held.partitions[partition]
                    .iter()
                    .chain(&arriving.partitions[partition])
                    .map(share_side_frame)
                    .collect();
                DeferredProbeBatch { partition, slices }
            })
            .collect();
        (batches, DeferredProbeAdmission { arriving, joined, held_bytes })
    }

    /// Drops the joined partitions' slices and holds the other arriving slices.
    pub(super) fn commit(&mut self, admission: DeferredProbeAdmission) -> Result<()> {
        let DeferredProbeAdmission { mut arriving, joined, held_bytes } = admission;
        // `admit` sized the held total against this charge's limit. The caller commits before its
        // consumer runs again, so no other join of the attempt charged the share in between.
        if !self.charge.try_resize(held_bytes) {
            return Err(bounded_invariant_violation(
                "deferred partitioned join probe slices no longer fit the attempt's deferred share",
                "partitioned_join_deferred_probe_over_share",
            )
            .with_fact("deferred_probe_bytes", held_bytes)
            .with_fact("deferred_probe_limit_bytes", self.charge.limit_bytes()));
        }
        for partition in joined {
            self.held.partitions[partition].clear();
            arriving.partitions[partition].clear();
        }
        self.held.append(arriving);
        Ok(())
    }

    /// A batch for every partition that still holds slices, at the end of the probe input, with the
    /// charge of the set. The caller drops the charge after the batches are joined.
    pub(super) fn into_batches(self) -> (Vec<DeferredProbeBatch>, HoldCharge) {
        let batches = self
            .held
            .partitions
            .into_iter()
            .enumerate()
            .filter(|(_, slices)| !slices.is_empty())
            .map(|(partition, slices)| DeferredProbeBatch { partition, slices })
            .collect();
        (batches, self.charge)
    }
}

/// Partitions to join now, largest first, so that the slices left held total at most
/// `limit_bytes`; returned with that total. `combined_bytes[p]` is what partition `p` would hold
/// with the arriving slices. A partition joined now takes its arriving slices with it, so a single
/// slice above the limit is joined at once.
fn deferred_partitions_to_join(combined_bytes: &[u64], limit_bytes: u64) -> (Vec<usize>, u64) {
    let mut held_bytes = combined_bytes.iter().copied().fold(0, u64::saturating_add);
    let mut candidates = combined_bytes.iter().copied().enumerate().filter(|(_, bytes)| *bytes > 0).collect::<Vec<_>>();
    candidates.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
    let mut joined = Vec::new();
    for (partition, bytes) in candidates {
        if held_bytes <= limit_bytes {
            break;
        }
        joined.push(partition);
        held_bytes = held_bytes.saturating_sub(bytes);
    }
    (joined, held_bytes)
}

/// A handle on the same device columns. It adds no device memory.
fn share_side_frame(side: &BoundedJoinSideFrame) -> BoundedJoinSideFrame {
    BoundedJoinSideFrame { frame: side.frame.clone(), rows: side.rows, bytes: side.bytes }
}

#[cfg(test)]
mod tests {
    use super::deferred_partitions_to_join;

    #[test]
    fn deferred_probe_joins_the_largest_partitions_until_the_rest_fits() {
        assert_eq!(deferred_partitions_to_join(&[30, 0, 50, 20], 100), (Vec::new(), 100));
        assert_eq!(deferred_partitions_to_join(&[30, 0, 60, 20], 100), (vec![2], 50));
        assert_eq!(deferred_partitions_to_join(&[40, 0, 40, 40], 30), (vec![0, 2, 3], 0));
        assert_eq!(deferred_partitions_to_join(&[0, 5, 0], 0), (vec![1], 0));
    }
}
