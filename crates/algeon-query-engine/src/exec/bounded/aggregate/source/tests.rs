//! Cases for the batches a source accumulation cuts. No device work runs here.

use std::path::PathBuf;

use query_planning::{
    execution_contracts::SourceChunkPlanningMode,
    plan::NodeId,
    source::{ParquetSourceLocation, ResolvedParquetSource},
};

use super::*;

const MIB: u64 = 1 << 20;

/// A chunk of `row_groups` row groups with `bytes` planned bytes and `rows` rows in all.
fn chunk(index: usize, row_groups: usize, bytes: u64, rows: Option<u64>) -> SourceChunk {
    SourceChunk {
        source_node_id: NodeId::from_index_for_test(1),
        chunk_index: index,
        file_index: 0,
        location: ParquetSourceLocation::LocalPath(PathBuf::from("part-0.parquet")),
        path: PathBuf::from("part-0.parquet"),
        resolved_source: ResolvedParquetSource::local_kvikio("part-0.parquet"),
        stable_id: "file-0".to_string(),
        row_group_indexes: (index * row_groups..(index + 1) * row_groups).collect(),
        reads_all_row_groups: false,
        known_file_bytes: Some(bytes),
        known_row_group_bytes: Some(bytes),
        known_projected_compressed_bytes: Some(bytes),
        known_projected_uncompressed_bytes: Some(bytes),
        known_pure_filter_compressed_bytes: Some(0),
        known_pure_filter_uncompressed_bytes: Some(0),
        estimated_chunk_bytes: Some(bytes),
        estimated_source_read_bytes: Some(bytes),
        estimated_decoded_bytes: None,
        estimated_column_elements: Some(1),
        max_column_elements: u64::MAX,
        exact_source_read_preflight_bytes: Some(bytes),
        source_file: Arc::default(),
        reader_decimal_types: Vec::new(),
        reader_decimal_types_footer_verified: false,
        read_columns: vec!["k".to_string()],
        partition_values: Vec::new(),
        zero_column_count: false,
        known_row_count: rows,
        scan_limit_rows: None,
        size_estimate_based: false,
        source_batching_reason: None,
        source_chunk_planning_mode: SourceChunkPlanningMode::Conservative,
        source_chunk_planning_reason: "test_policy".to_string(),
    }
}

/// A queue over `chunks` under a budget of `budget_mib`.
fn queue(chunks: &[SourceChunk], lanes: usize, budget_mib: u64) -> SourceQueue {
    let measure = planned_bytes(chunks).map_or_else(
        || InputMeasure::Chunks { whole: chunks.len() as u64 },
        |whole| InputMeasure::PlannedBytes { whole },
    );
    SourceQueue {
        streams: VecDeque::from([QueuedSourceStream {
            stream_index: 0,
            chunks: chunks.iter().cloned().collect(),
            singleton_reason: None,
        }]),
        measure,
        policy: BoundedSourceBatchingPolicy::default(),
        memory_policy: MemoryControlPolicy {
            device_budget_bytes: budget_mib * MIB,
            max_source_chunk_bytes: MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES,
            max_row_groups_per_chunk: 1,
            max_retry_attempts: 3,
            min_retry_chunk_row_groups: 1,
        },
        lanes,
        largest_chunk_bytes: chunks.iter().filter_map(SourceChunk::planning_bytes).max().unwrap_or(0),
        decoded_bytes_per_row: 0,
        staged_bytes_per_row: 0,
        held_bytes_at_start: 0,
        batches: 0,
    }
}

/// The batches of hash-partitioned rows the queue hands out while nothing is stored.
fn partitioned_batches(queue: &mut SourceQueue) -> Vec<SourceChunkBatch> {
    std::iter::from_fn(|| queue.next_batch(StoredBytes::default(), InputTreatment::Partition))
        .map(|(_, batch, _)| batch)
        .collect()
}

fn chunk_counts(batches: &[SourceChunkBatch]) -> Vec<usize> {
    batches.iter().map(SourceChunkBatch::chunk_count).collect()
}

fn row_groups(batch: &SourceChunkBatch) -> Vec<usize> {
    batch.chunks.iter().flat_map(|chunk| chunk.row_group_indexes.clone()).collect()
}

fn read_of(rows: u64, decoded_bytes: u64, staged_bytes: u64) -> BatchPiece {
    BatchPiece { staged: None, decoded_rows: rows, decoded_bytes, staged_bytes, row_groups: 1 }
}

/// Half the budget divided by two lanes and by the live copies of a batch bounds its planned bytes:
/// 1200 MiB leave 100 MiB for a batch that is hash-partitioned and 150 MiB for one that is not.
#[test]
fn batches_fill_a_lane_by_planned_bytes_and_keep_every_chunk_once() {
    let chunks = (0..7).map(|index| chunk(index, 1, 30 * MIB, Some(1))).collect::<Vec<_>>();
    let partitioned = partitioned_batches(&mut queue(&chunks, 2, 1200));
    assert_eq!(chunk_counts(&partitioned), [3, 3, 1]);
    assert_eq!(partitioned.iter().map(|batch| batch.batch_index).collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!(
        partitioned.iter().flat_map(|batch| batch.chunks.iter().map(|chunk| chunk.chunk_index)).collect::<Vec<_>>(),
        (0..7).collect::<Vec<_>>()
    );

    let mut reduced = queue(&chunks, 2, 1200);
    assert_eq!(
        reduced.next_batch(StoredBytes::default(), InputTreatment::Reduce).expect("first batch").1.chunk_count(),
        5
    );

    let mut singletons = queue(&chunks, 2, 1200);
    singletons.streams[0].singleton_reason = Some("partition_columns");
    assert_eq!(chunk_counts(&partitioned_batches(&mut singletons)), [1; 7]);
}

/// Observed rows of 1 KiB have a working set of 3 KiB for each hash-partitioned row and 2 KiB for
/// each row that is aggregated whole.
#[test]
fn the_widest_observed_rows_and_the_held_bytes_bound_a_batch() {
    const KIB: u64 = 1 << 10;
    let batches = |treatment, held_mib: u64, chunk_rows, row_group_count| {
        let chunks = (0..8).map(|index| chunk(index, row_group_count, MIB, Some(chunk_rows))).collect::<Vec<_>>();
        let mut queue = queue(&chunks, 1, 768);
        queue.held_bytes_at_start = held_mib / 2 * MIB;
        queue.observe(&read_of(10, 10 * KIB, 10 * KIB));
        queue.observe(&read_of(1_000, 1_000, 1_000));
        let stored = StoredBytes { device: held_mib / 2 * MIB, ..StoredBytes::default() };
        std::iter::from_fn(|| queue.next_batch(stored, treatment)).map(|(_, batch, _)| batch).collect::<Vec<_>>()
    };

    // Half of 768 MiB holds 128 Ki partitioned rows or 192 Ki reduced ones.
    let rows = 32 * KIB;
    assert_eq!(chunk_counts(&batches(InputTreatment::Partition, 0, rows, 1)), [4, 4]);
    assert_eq!(chunk_counts(&batches(InputTreatment::Reduce, 0, rows, 1)), [6, 2]);
    assert_eq!(chunk_counts(&batches(InputTreatment::Partition, 384, rows, 1)), [2, 2, 2, 2]);

    // A chunk past the target but within the free bytes is read whole. The 384 MiB that another
    // holder leaves fit 128 Ki of the 200 Ki rows, which takes two parts.
    let large = batches(InputTreatment::Partition, 0, 200 * KIB, 5);
    assert_eq!(large.iter().map(|batch| row_groups(batch).len()).collect::<Vec<_>>(), [5; 8]);
    let cut = batches(InputTreatment::Partition, 384, 200 * KIB, 5);
    assert_eq!(cut[..3].iter().map(|batch| row_groups(batch).len()).collect::<Vec<_>>(), [3, 2, 3]);
}

/// The batches over `chunks` under a 768 MiB grant that stores 512 MiB of states, `after_input_mib`
/// of them read only after the input ended, with rows whose working set is 3 KiB each: the row
/// groups of each batch, and the room it asks for in MiB.
fn batches_beside_states(chunks: &[SourceChunk], after_input_mib: u64) -> Vec<(usize, u64, Spare)> {
    const KIB: u64 = 1 << 10;
    let mut queue = queue(chunks, 1, 768);
    queue.observe(&read_of(10, 10 * KIB, 10 * KIB));
    queue.observe(&read_of(1_000, 1_000, 1_000));
    let stored = StoredBytes { device: 512 * MIB, after_input: after_input_mib * MIB, states: 512 * MIB };
    std::iter::from_fn(|| queue.next_batch(stored, InputTreatment::Partition))
        .map(|(_, batch, room)| (row_groups(&batch).len(), room.bytes / MIB, room.spare))
        .collect()
}

/// States read only after the input ended count as free. With 512 MiB of a 768 MiB grant stored
/// and all of it read after the input, a chunk of four row groups and 200 Ki rows is read whole,
/// and before it the queue asks to move what its 600 MiB working set needs beyond the rest of the
/// grant.
#[test]
fn states_read_after_the_input_count_as_free_and_move_before_a_batch() {
    let chunks = [chunk(0, 4, MIB, Some(200 << 10))];
    assert_eq!(batches_beside_states(&chunks, 512), [(4, 344, SPARE_RUNNING_FOLDS)]);
}

/// The states of partitions that fold again before the input ends stay: the 256 MiB they leave
/// fit one row group of the chunk at a time, so the chunk is cut and nothing has to move.
#[test]
fn the_states_of_running_folds_stay_and_the_chunk_is_cut() {
    let chunks = [chunk(0, 4, MIB, Some(200 << 10))];
    assert_eq!(batches_beside_states(&chunks, 0), [(1, 0, SPARE_RUNNING_FOLDS); 4]);
}

/// A single row group of 100 Ki rows needs 300 MiB, more than the 256 MiB beside the states of the
/// running folds. Cutting cannot shrink it, so every state counts as free and the queue asks to
/// move what the whole chunk needs.
#[test]
fn every_state_counts_as_free_when_one_row_group_does_not_fit() {
    let chunks = [chunk(0, 1, MIB, Some(100 << 10)), chunk(1, 1, MIB, Some(100 << 10))];
    assert_eq!(batches_beside_states(&chunks, 0), [(1, 44, SPARE_INPUT); 2]);
}

#[test]
fn a_chunk_without_a_row_count_is_read_alone_under_a_row_bound() {
    let mut chunks = (0..8).map(|index| chunk(index, 1, MIB, Some(100_000))).collect::<Vec<_>>();
    chunks[1].known_row_count = None;
    let mut unobserved = queue(&chunks, 1, 1024);
    assert_eq!(chunk_counts(&partitioned_batches(&mut unobserved)), [8], "nothing says how wide a row is");

    let mut observed = queue(&chunks, 1, 1024);
    observed.observe(&read_of(1, 1, 1));
    assert_eq!(chunk_counts(&partitioned_batches(&mut observed)), [1, 1, 6]);
}

/// The share scales one piece to the whole source, so the shares of all batches must add up to the
/// whole, for parts of a chunk and for chunks without planned bytes.
#[test]
fn shares_of_the_source_add_up_to_the_whole() {
    // Rows of 1 KiB have a working set of 3 KiB, so 768 MiB fit one quarter of the first chunk.
    let batch_shares = |chunks: &[SourceChunk]| {
        let mut batches = queue(chunks, 1, 768);
        batches.observe(&read_of(1, 1 << 10, 1 << 10));
        let pieces = partitioned_batches(&mut batches);
        assert_eq!(chunk_counts(&pieces), [1; 5]);
        assert_eq!(pieces.iter().flat_map(row_groups).collect::<Vec<_>>(), [0, 1, 2, 3, 1]);
        let shares = pieces.iter().map(|batch| batches.measure.share_of(&batch.chunks)).collect::<Vec<_>>();
        (shares.iter().map(|share| share.part).sum::<u64>(), shares[0].whole)
    };
    let mut chunks = vec![chunk(0, 4, 100 * MIB, Some(1 << 20)), chunk(1, 1, 20 * MIB, Some(1 << 18))];
    assert_eq!(batch_shares(&chunks), (120 * MIB, 120 * MIB));

    let unsized_chunk = &mut chunks[0];
    unsized_chunk.known_projected_uncompressed_bytes = None;
    unsized_chunk.estimated_source_read_bytes = None;
    unsized_chunk.estimated_chunk_bytes = None;
    unsized_chunk.known_row_group_bytes = None;
    unsized_chunk.known_file_bytes = None;
    assert!(matches!(queue(&chunks, 1, 1024).measure, InputMeasure::Chunks { whole: 2 }));
    assert_eq!(batch_shares(&chunks), (5, 5));
}
