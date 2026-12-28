//! Sizes the source reads of a join leaf to the device bytes the attempt has free.
//!
//! The planner cuts chunks from the attempt's whole grant, before it knows what the attempt holds
//! when the leaf is read. A probe leaf is read beside a resident build side and its hash tables,
//! so a planned chunk can exceed what is left. [`SourceReadSizing`] cuts the units at the front of
//! a leaf's retry work into parts whose working set fits the free bytes, before they are read. A
//! unit that fits is read whole, because every read has a fixed cost. The free bytes exclude what
//! other operators announced they are about to allocate, such as the hash tables a join keeps from
//! its first probe piece on.
//!
//! The working set of a read is its decoded output and the decompressed pages the reader holds
//! while it decodes them. The compressed input is not counted on top: the reader does not hold all
//! three at their full size at once. The decoded bytes start from the planner's estimate and follow
//! the widest output read so far. A unit that the query cap still rejects raises the model for the
//! units behind it, so they are cut before they are read instead of failing once each.

use std::cell::Cell;

use super::{
    BoundedExecutionAttempt, ExecutionContext, Result, SourceChunk, SourceChunkBatch,
    read_ahead::SourceReadAhead,
    retry::{SourceReadUnit, equal_part_row_groups, split_chunk_at},
};
use crate::exec::retry::RetryWork;

/// One in the fixed-point ratios of [`SourceReadSizing`].
const RATIO_ONE: u64 = 1 << 10;

/// Device bytes a read of the attempt can still take: the allocation limit of its domain less
/// what is allocated and less what other work announced it is about to allocate
/// (`ExecutionContext::pending_device_bytes`). `Ok(None)` when the attempt has no domain.
pub(super) fn attempt_free_device_bytes(context: &ExecutionContext) -> Result<Option<u64>> {
    Ok(context.attempt_allocation_domain_usage()?.map(|usage| {
        usage
            .allocation_limit_bytes
            .saturating_sub(usage.current_aligned_bytes)
            .saturating_sub(context.pending_device_bytes())
    }))
}

/// The working-set model of one leaf's reads. See the module docs.
pub(in crate::exec::bounded) struct SourceReadSizing {
    /// The parts of a cut chunk hold at least this many row groups, the floor of the split retry.
    /// The last part holds what is left.
    min_row_groups: usize,
    /// Widest decoded output per planned byte read so far, in units of `RATIO_ONE`. `None` until
    /// a read completed; the planner's decoded estimate stands until then.
    decoded_ratio: Cell<Option<u64>>,
    /// Factor on the modeled working set, in units of `RATIO_ONE`. Rejections raise it.
    pressure: Cell<u64>,
    /// Bytes each unit was last fitted to.
    fitted_share: Cell<Option<u64>>,
}

impl SourceReadSizing {
    pub(in crate::exec::bounded) fn new(min_row_groups: usize) -> Self {
        Self {
            min_row_groups: min_row_groups.max(1),
            decoded_ratio: Cell::new(None),
            pressure: Cell::new(RATIO_ONE),
            fitted_share: Cell::new(None),
        }
    }

    /// Device bytes a read of `chunks` needs while it runs. `None` when a chunk has no planned
    /// size.
    pub(in crate::exec::bounded) fn working_set_bytes(&self, chunks: &[SourceChunk]) -> Option<u64> {
        let planned = planned_bytes(chunks)?;
        let decoded = self.decoded_ratio.get().map_or(planned, |ratio| scale(planned, ratio, RATIO_ONE));
        // Without a footer figure the pages count as large as the planned output.
        let pages =
            chunks.iter().map(|chunk| chunk.known_projected_uncompressed_bytes).sum::<Option<u64>>().unwrap_or(planned);
        Some(scale(decoded.saturating_add(pages), self.pressure.get(), RATIO_ONE))
    }

    /// Cuts the two units at the front of `work` to the attempt's free bytes: the unit read next
    /// and the one that may be read ahead of its consumer.
    ///
    /// With a running read-ahead and a second unit both are live at once, so each gets half of
    /// the free bytes; otherwise the front unit gets all of them. A unit whose read already runs ahead keeps its
    /// size, because cutting it would discard that read.
    pub(in crate::exec::bounded) fn fit_front(
        &self,
        execution: &BoundedExecutionAttempt<'_>,
        work: &mut RetryWork<SourceReadUnit>,
        read_ahead: Option<&SourceReadAhead>,
    ) {
        let Ok(Some(free_bytes)) = attempt_free_device_bytes(execution.context()) else {
            return;
        };
        let reads_ahead = read_ahead.is_some_and(SourceReadAhead::is_running) && work.get(1).is_some();
        let lanes = if reads_ahead { 2 } else { 1 };
        let share = free_bytes / lanes;
        for index in 0..lanes as usize {
            // A part cut from a batch can itself exceed the share, so the unit at `index` is
            // fitted until it fits or cannot be cut. Every cut leaves a smaller unit there.
            while let Some(unit) = work.get(index) {
                if read_ahead.is_some_and(|read_ahead| read_ahead.is_reading(unit.chunks())) {
                    break;
                }
                let Some(parts) = self.fit(unit, share) else {
                    break;
                };
                work.replace(index, parts);
            }
        }
    }

    /// The units to read in place of `unit` so that the working set of each is within `share`
    /// bytes. `None` when the unit fits, has no planned size or cannot be cut.
    ///
    /// A batch is cut between chunks. A chunk is cut into the fewest parts of equal row-group
    /// count that fit, at its mean row-group size, and its parts keep its retry attempt: fitting
    /// is not a retry.
    fn fit(&self, unit: &SourceReadUnit, share: u64) -> Option<Vec<SourceReadUnit>> {
        self.fitted_share.set(Some(share));
        if self.working_set_bytes(unit.chunks())? <= share {
            return None;
        }
        let parts = match unit {
            SourceReadUnit::Batch(batch) => self.fitting_batches(batch, share),
            SourceReadUnit::Chunk { chunk, attempt } => self.fitting_chunk_parts(chunk, *attempt, share),
        };
        (parts.len() > 1).then_some(parts)
    }

    /// Groups the chunks of `batch`, in order, into the fewest runs within `share`. A chunk that
    /// exceeds `share` alone becomes its own unit and is cut when it reaches the front.
    fn fitting_batches(&self, batch: &SourceChunkBatch, share: u64) -> Vec<SourceReadUnit> {
        let mut runs: Vec<Vec<SourceChunk>> = Vec::new();
        for chunk in &batch.chunks {
            let joined = runs.last_mut().filter(|run| {
                let mut extended = (*run).clone();
                extended.push(chunk.clone());
                self.working_set_bytes(&extended).is_some_and(|bytes| bytes <= share)
            });
            match joined {
                Some(run) => run.push(chunk.clone()),
                None => runs.push(vec![chunk.clone()]),
            }
        }
        runs.into_iter()
            .map(|chunks| {
                SourceReadUnit::of(SourceChunkBatch {
                    batch_index: chunks[0].chunk_index,
                    estimated_source_read_bytes: chunks.iter().map(|chunk| chunk.estimated_source_read_bytes).sum(),
                    source_batching_reason: batch.source_batching_reason.clone(),
                    chunks,
                })
            })
            .collect()
    }

    fn fitting_chunk_parts(&self, chunk: &SourceChunk, attempt: usize, share: u64) -> Vec<SourceReadUnit> {
        let working_set = self.working_set_bytes(std::slice::from_ref(chunk)).unwrap_or(share);
        let part_row_groups =
            equal_part_row_groups(chunk.row_group_indexes.len(), share, working_set).max(self.min_row_groups);
        let mut parts = Vec::new();
        let mut rest = chunk.clone();
        while let Some((head, tail)) = split_chunk_at(&rest, part_row_groups) {
            parts.push(SourceReadUnit::Chunk { chunk: Box::new(head), attempt });
            rest = tail;
        }
        parts.push(SourceReadUnit::Chunk { chunk: Box::new(rest), attempt });
        parts
    }

    /// Records the device bytes a completed read of `chunks` produced.
    pub(in crate::exec::bounded) fn observe_read(&self, chunks: &[SourceChunk], decoded_bytes: u64) {
        let Some(planned) = planned_bytes(chunks).filter(|&planned| planned > 0) else {
            return;
        };
        let ratio = scale(decoded_bytes, RATIO_ONE, planned).max(1);
        self.decoded_ratio.set(Some(self.decoded_ratio.get().map_or(ratio, |widest| widest.max(ratio))));
    }

    /// Records that the query cap rejected the work of `chunks` although the unit had been fitted.
    ///
    /// The model then counts a unit of that size as twice the share units were last fitted to, so
    /// the units behind it are cut in two, as the split retry cuts the rejected one.
    pub(in crate::exec::bounded) fn observe_rejection(&self, chunks: &[SourceChunk]) {
        let pressure = self.pressure.get();
        let raised = match (self.fitted_share.get(), self.working_set_bytes(chunks)) {
            (Some(share), Some(working_set)) if working_set > 0 => {
                scale(pressure, share.saturating_mul(2), working_set)
            },
            _ => pressure.saturating_mul(2),
        };
        // A unit already counted above twice its share could not be cut further.
        self.pressure.set(raised.max(pressure));
    }
}

fn planned_bytes(chunks: &[SourceChunk]) -> Option<u64> {
    chunks.iter().map(SourceChunk::planning_bytes).sum()
}

/// `value * numerator / denominator`, saturating.
fn scale(value: u64, numerator: u64, denominator: u64) -> u64 {
    u64::try_from(u128::from(value) * u128::from(numerator) / u128::from(denominator.max(1))).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, sync::Arc};

    use query_planning::{
        chunk::SourceFileRowGroupFacts,
        execution_contracts::SourceChunkPlanningMode,
        plan::NodeId,
        source::{ParquetSourceLocation, ResolvedParquetSource},
    };

    use super::*;

    /// A chunk of `row_groups` equal row groups, each `decoded` bytes once read from `pages`
    /// bytes of decompressed pages.
    fn chunk(index: usize, row_groups: usize, decoded: u64, pages: u64) -> SourceChunk {
        let encoded = pages / 2;
        let count = row_groups as u64;
        SourceChunk {
            source_node_id: NodeId::from_index_for_test(1),
            chunk_index: index,
            file_index: index,
            location: ParquetSourceLocation::LocalPath(PathBuf::from(format!("part-{index}.parquet"))),
            path: PathBuf::from(format!("part-{index}.parquet")),
            resolved_source: ResolvedParquetSource::local_kvikio(format!("part-{index}.parquet")),
            stable_id: format!("file-{index}"),
            row_group_indexes: (0..row_groups).collect(),
            reads_all_row_groups: false,
            known_file_bytes: Some(encoded * count),
            known_row_group_bytes: Some(encoded * count),
            known_projected_compressed_bytes: Some(encoded * count),
            known_projected_uncompressed_bytes: Some(pages * count),
            known_pure_filter_compressed_bytes: Some(0),
            known_pure_filter_uncompressed_bytes: Some(0),
            estimated_chunk_bytes: Some(encoded * count),
            estimated_source_read_bytes: Some(encoded * count),
            estimated_decoded_bytes: Some(decoded * count),
            estimated_column_elements: Some(count),
            max_column_elements: u64::MAX,
            exact_source_read_preflight_bytes: None,
            source_file: Arc::new(SourceFileRowGroupFacts {
                row_group_bytes: Some(vec![encoded; row_groups]),
                projected_compressed_bytes: Some(vec![encoded; row_groups]),
                projected_uncompressed_bytes: Some(vec![pages; row_groups]),
                row_group_decoded_bytes: Some(vec![decoded; row_groups]),
                row_group_rows: Some(vec![1; row_groups]),
                ..Default::default()
            }),
            reader_decimal_types: Vec::new(),
            reader_decimal_types_footer_verified: false,
            read_columns: vec!["c0".to_string()],
            partition_values: Vec::new(),
            zero_column_count: false,
            known_row_count: Some(count),
            scan_limit_rows: None,
            size_estimate_based: false,
            source_batching_reason: None,
            source_chunk_planning_mode: SourceChunkPlanningMode::Conservative,
            source_chunk_planning_reason: "test_policy".to_string(),
        }
    }

    fn row_group_counts(units: &[SourceReadUnit]) -> Vec<usize> {
        units.iter().map(|unit| unit.chunks().iter().map(|chunk| chunk.row_group_indexes.len()).sum()).collect()
    }

    #[test]
    fn a_chunk_larger_than_its_share_is_cut_into_equal_row_group_parts_at_the_same_attempt() {
        let sizing = SourceReadSizing::new(1);
        // 8 row groups of 100 decoded bytes from 50 bytes of pages: a working set of 1200.
        let unit = SourceReadUnit::Chunk { chunk: Box::new(chunk(0, 8, 100, 50)), attempt: 3 };
        assert_eq!(sizing.working_set_bytes(unit.chunks()), Some(1200));

        assert!(sizing.fit(&unit, 1200).is_none(), "a unit that fits is read whole");
        let parts = sizing.fit(&unit, 500).expect("a share of 500 holds three of the eight row groups");
        assert_eq!(row_group_counts(&parts), vec![3, 3, 2]);
        assert!(parts.iter().all(|part| matches!(part, SourceReadUnit::Chunk { attempt: 3, .. })));
        assert!(parts.iter().all(|part| sizing.working_set_bytes(part.chunks()) <= Some(500)));

        let floor = SourceReadSizing::new(4);
        assert_eq!(row_group_counts(&floor.fit(&unit, 100).expect("the chunk is cut")), vec![4, 4]);
    }

    #[test]
    fn a_batch_larger_than_its_share_is_cut_between_chunks() {
        let sizing = SourceReadSizing::new(1);
        let chunks = (0..5).map(|index| chunk(index, 2, 100, 50)).collect::<Vec<_>>();
        let batch = SourceChunkBatch {
            batch_index: 0,
            estimated_source_read_bytes: Some(250),
            source_batching_reason: "batched".to_string(),
            chunks,
        };
        let unit = SourceReadUnit::Batch(batch);

        // Each chunk has a working set of 300, so a share of 700 holds two.
        let parts = sizing.fit(&unit, 700).expect("the batch is cut");
        let chunk_indexes = parts
            .iter()
            .map(|part| part.chunks().iter().map(|chunk| chunk.chunk_index).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(chunk_indexes, vec![vec![0, 1], vec![2, 3], vec![4]]);
        assert!(matches!(&parts[0], SourceReadUnit::Batch(batch)
            if batch.source_batching_reason == "batched"
                && batch.estimated_source_read_bytes == Some(100)));
        // A lone chunk becomes a chunk unit, which is cut by row group when it reaches the front.
        assert!(matches!(&parts[2], SourceReadUnit::Chunk { attempt: 1, .. }));
        assert_eq!(sizing.fit(&unit, 100).expect("the batch is cut").len(), 5);
    }

    #[test]
    fn the_model_follows_the_widest_read_and_a_rejection_halves_the_units_behind_it() {
        let sizing = SourceReadSizing::new(1);
        let read = chunk(0, 8, 100, 50);
        let behind = SourceReadUnit::Chunk { chunk: Box::new(chunk(1, 8, 100, 50)), attempt: 1 };

        // The read decoded to twice the planned bytes; a narrower read later does not lower it.
        sizing.observe_read(std::slice::from_ref(&read), 1600);
        sizing.observe_read(std::slice::from_ref(&read), 400);
        assert_eq!(sizing.working_set_bytes(behind.chunks()), Some(2000));

        assert!(sizing.fit(&behind, 2000).is_none());
        sizing.observe_rejection(std::slice::from_ref(&read));
        assert_eq!(row_group_counts(&sizing.fit(&behind, 2000).expect("the unit behind is cut")), vec![4, 4]);
        // The same unit rejected again, as when its read-ahead and then its required read fail,
        // does not raise the model twice.
        sizing.observe_rejection(std::slice::from_ref(&read));
        assert_eq!(sizing.working_set_bytes(behind.chunks()), Some(4000));
    }
}
