//! Batch planning for join leaf reads.
//!
//! Adjacent chunks of one source are grouped into a batch that is read with one call when
//! their planned read bytes fit a target. Batching is off, giving one chunk per batch, when
//! the source has partition columns or a reader predicate the reader cannot evaluate; the
//! reason is recorded on the batch. A multi-chunk batch is never read through the read
//! scheduler.
//!
//! The target depends on the caller. Push loops and serial reads use the memory-control
//! batching target, lowered to the stream's planned chunk cap when the chunks were planned
//! under a consumer's preferred chunk size, so batching cannot rebuild the read that
//! planning cut. The pull stream and the serial-or-scheduler decision use the stream's
//! planned chunk cap. The materializing path raises the target for remote-direct sources
//! with no stages, scan limit or partition columns, to give the concatenation fewer inputs.

use query_planning::{policy::PlanningPolicy, source::ParquetReadStrategy};

use super::{
    BoundedJoinLeafLocalParquetSourceStream, BoundedJoinLeafSourceStreamDynamicFilterStage,
    BoundedSourceBatchingPolicy, LocalParquetSource, MemoryControlPolicy, SourceChunk, SourceChunkBatch,
    annotate_source_chunk_batching_reasons, plan_source_chunk_batches,
};
use crate::{exec::source::partition_columns_allow_chunk_batching, rapids_backend::rapids_analysis_context};

/// Whether the planned-cap batching groups any chunks. A stream that does is read serially,
/// because the scheduler reads one chunk per job.
pub(super) fn stream_has_multi_source_batches(stream: &BoundedJoinLeafLocalParquetSourceStream) -> bool {
    stream.source.partition_columns.is_empty()
        && source_chunk_batching_reader_predicate_supported(&stream.source)
        && source_chunk_batches(stream).iter().any(|batch| batch.chunk_count() > 1)
}

/// Batches the pull stream reads, cut against the stream's planned chunk cap.
pub(super) fn source_chunk_batches(stream: &BoundedJoinLeafLocalParquetSourceStream) -> Vec<SourceChunkBatch> {
    join_leaf_source_chunk_batches_for_execution(
        &stream.source,
        &stream.chunks,
        &stream.reader_dynamic_filters,
        stream.planning_policy.max_source_chunk_bytes,
    )
}

/// Batches for the materializing read, whose output is concatenated into one frame.
pub(super) fn materialized_source_chunk_batches(
    stream: &BoundedJoinLeafLocalParquetSourceStream,
) -> Vec<SourceChunkBatch> {
    if let Some(reason) = join_leaf_source_batching_disabled_reason(&stream.source) {
        return singleton_source_chunk_batches(&stream.chunks, reason);
    }
    plan_source_chunk_batches(&stream.chunks, materialized_source_batch_target_bytes(stream))
}

pub(super) fn materialized_source_chunk_batches_for_execution(
    stream: &BoundedJoinLeafLocalParquetSourceStream,
) -> Vec<SourceChunkBatch> {
    materialized_source_chunk_batches(stream)
}

pub(super) fn join_leaf_source_chunk_batches(
    source: &LocalParquetSource,
    chunks: &[SourceChunk],
    _reader_dynamic_filters: &[BoundedJoinLeafSourceStreamDynamicFilterStage],
    max_batch_source_read_bytes: Option<u64>,
) -> Vec<SourceChunkBatch> {
    if let Some(reason) = join_leaf_source_batching_disabled_reason(source) {
        return singleton_source_chunk_batches(chunks, reason);
    }
    let target_bytes = capped_source_chunk_batch_target_bytes(max_batch_source_read_bytes);
    plan_source_chunk_batches(chunks, target_bytes)
}

pub(super) fn join_leaf_source_chunk_batches_for_execution(
    source: &LocalParquetSource,
    chunks: &[SourceChunk],
    reader_dynamic_filters: &[BoundedJoinLeafSourceStreamDynamicFilterStage],
    max_batch_source_read_bytes: Option<u64>,
) -> Vec<SourceChunkBatch> {
    join_leaf_source_chunk_batches(source, chunks, reader_dynamic_filters, max_batch_source_read_bytes)
}

fn materialized_source_batch_target_bytes(stream: &BoundedJoinLeafLocalParquetSourceStream) -> Option<u64> {
    if stream.stages.is_empty()
        && stream.source.scan_limit.is_none()
        && stream.source.partition_columns.is_empty()
        && stream.chunks.iter().all(source_chunk_requires_remote_direct_read)
    {
        return Some(BoundedSourceBatchingPolicy::default().remote_direct_materialized_join_source_batch_max_bytes());
    }
    stream.planning_policy.max_source_chunk_bytes
}

fn source_chunk_requires_remote_direct_read(chunk: &SourceChunk) -> bool {
    matches!(chunk.resolved_source.read_strategy(), ParquetReadStrategy::RemoteDirect)
}

pub(super) fn source_chunk_batching_reader_predicate_supported(source: &LocalParquetSource) -> bool {
    source.reader_predicate.as_ref().is_none_or(|predicate| {
        source.reader_predicate_is_supported(predicate, rapids_analysis_context(PlanningPolicy::default()))
    })
}

/// The reason batching is off for `source`, or `None` when batching may apply.
pub(super) fn join_leaf_source_batching_disabled_reason(source: &LocalParquetSource) -> Option<&'static str> {
    if !source_chunk_batching_reader_predicate_supported(source) {
        return Some("source_gate:unsupported_reader_predicate");
    }
    if !partition_columns_allow_chunk_batching(source) {
        return Some("source_gate:partition_columns_with_reader_predicate");
    }
    None
}

pub(super) fn annotate_join_leaf_source_chunk_batching_reasons(
    source: &LocalParquetSource,
    chunks: &mut [SourceChunk],
    max_batch_source_read_bytes: Option<u64>,
) {
    let target_bytes = capped_source_chunk_batch_target_bytes(max_batch_source_read_bytes);
    annotate_source_chunk_batching_reasons(chunks, join_leaf_source_batching_disabled_reason(source), target_bytes);
}

/// One batch per chunk, each labeled with the reason batching was off.
pub(super) fn singleton_source_chunk_batches(chunks: &[SourceChunk], reason: &'static str) -> Vec<SourceChunkBatch> {
    chunks
        .iter()
        .enumerate()
        .map(|(batch_index, chunk)| SourceChunkBatch {
            batch_index,
            chunks: vec![chunk.clone()],
            estimated_source_read_bytes: chunk
                .estimated_source_read_bytes
                .or(chunk.known_row_group_bytes)
                .or(chunk.estimated_chunk_bytes)
                .or(chunk.known_file_bytes),
            source_batching_reason: reason.to_string(),
        })
        .collect()
}

/// Batches a push loop or a serial read cuts from `chunks` of `stream` under the attempt's
/// memory-control `policy`.
pub(super) fn push_source_chunk_batches(
    policy: MemoryControlPolicy,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
    chunks: &[SourceChunk],
) -> Vec<SourceChunkBatch> {
    join_leaf_source_chunk_batches_for_execution(
        &stream.source,
        chunks,
        &stream.reader_dynamic_filters,
        push_source_chunk_batch_target_bytes(policy, stream),
    )
}

fn push_source_chunk_batch_target_bytes(
    policy: MemoryControlPolicy,
    stream: &BoundedJoinLeafLocalParquetSourceStream,
) -> Option<u64> {
    let target = source_chunk_batch_target_bytes(policy);
    if stream.planning_policy.preferred_chunk_bytes().is_none() {
        return target;
    }
    match (target, stream.planning_policy.max_source_chunk_bytes) {
        (Some(target), Some(planned)) => Some(target.min(planned)),
        (target, planned) => target.or(planned),
    }
}

fn source_chunk_batch_target_bytes(policy: MemoryControlPolicy) -> Option<u64> {
    BoundedSourceBatchingPolicy::default().generic_source_batch_target_bytes(policy, false)
}

pub(super) fn capped_source_chunk_batch_target_bytes(max_batch_source_read_bytes: Option<u64>) -> Option<u64> {
    BoundedSourceBatchingPolicy::default().capped_source_batch_target_bytes(max_batch_source_read_bytes)
}

#[cfg(test)]
mod tests {
    use std::{path::PathBuf, sync::Arc};

    use arrow::datatypes::{DataType, Field, Schema};
    use query_planning::{
        chunk::{
            SourceChunkPlanningOptions, SourceChunkPlanningPolicy, SourceFileRowGroupFacts, SourceTaskMemoryModel,
            row_group::source_row_group_metadata,
        },
        execution_contracts::SourceChunkPlanningMode,
        plan::NodeId,
        source::{CredentialMode, LocalParquetFile, LocalParquetSource, ParquetSourceLocation, ResolvedParquetSource},
    };

    use super::*;
    use crate::chunk::plan_local_parquet_source_chunks;

    const GIB: u64 = 1024 * 1024 * 1024;
    /// Rows of one fixture row group: 256 MiB of decoded Int64 values.
    const ROW_GROUP_ROWS: u64 = 32 * 1024 * 1024;
    const ROW_GROUP_DECODED_BYTES: u64 = 8 * ROW_GROUP_ROWS;
    /// Encoded bytes the footer reports for one fixture row group.
    const ROW_GROUP_ENCODED_BYTES: u64 = 4 * 1024 * 1024;

    /// Files of one non-null Int64 column. `rows[file]` lists the rows of that file's row groups.
    /// The footers are small next to the decoded size that planning bounds.
    fn decoded_heavy_source(rows: &[Vec<u64>]) -> LocalParquetSource {
        let schema = Arc::new(Schema::new(vec![Field::new("c0", DataType::Int64, false)]));
        let files = rows
            .iter()
            .enumerate()
            .map(|(index, rows)| {
                let encoded = vec![ROW_GROUP_ENCODED_BYTES; rows.len()];
                LocalParquetFile::new(format!("/tmp/join-leaf-batching-{index}.parquet"))
                    .with_row_groups((0..rows.len()).collect())
                    .with_row_group_bytes(encoded.clone())
                    .with_projected_row_group_bytes(encoded.clone(), encoded)
                    .with_pure_filter_row_group_bytes(vec![0; rows.len()], vec![0; rows.len()])
                    .with_row_group_rows(rows.clone())
            })
            .collect();
        LocalParquetSource::from_files(files, schema, vec!["c0".to_string()])
    }

    /// Two 10 GiB files, three of 1.25 GiB and two of 768 MiB, in 256 MiB row groups.
    fn mixed_file_source() -> LocalParquetSource {
        let file = |row_groups: usize| vec![ROW_GROUP_ROWS; row_groups];
        decoded_heavy_source(&[file(40), file(40), file(5), file(5), file(5), file(3), file(3)])
    }

    fn grant_policy(device_budget_bytes: u64, max_source_chunk_bytes: u64) -> MemoryControlPolicy {
        MemoryControlPolicy {
            device_budget_bytes,
            max_source_chunk_bytes,
            max_row_groups_per_chunk: MemoryControlPolicy::DEFAULT_MAX_ROW_GROUPS_PER_CHUNK,
            max_retry_attempts: MemoryControlPolicy::DEFAULT_MAX_RETRY_ATTEMPTS,
            min_retry_chunk_row_groups: MemoryControlPolicy::DEFAULT_MIN_RETRY_CHUNK_ROW_GROUPS,
        }
    }

    /// A streamed join leaf that prefers 2 GiB chunks. The preference lies below the fixed 4 GiB
    /// batching ceiling, so a reader call that groups chunks past the preference shows.
    fn streamed_join_model() -> SourceTaskMemoryModel {
        SourceTaskMemoryModel::join_leaf_stream(false).with_preferred_chunk_bytes(2 * GIB)
    }

    /// Plans `source` the way leaf planning does: the policy from the memory policy, the
    /// consumer's model and the mode, then the chunks from that policy.
    fn planned_stream(
        source: LocalParquetSource,
        memory_policy: MemoryControlPolicy,
        model: SourceTaskMemoryModel,
        mode: SourceChunkPlanningMode,
    ) -> BoundedJoinLeafLocalParquetSourceStream {
        let file_metadata = source.files.iter().map(|file| source_row_group_metadata(file, None)).collect::<Vec<_>>();
        let planning_policy = SourceChunkPlanningPolicy::for_source_task_with_mode_and_options(
            &source,
            &file_metadata,
            memory_policy,
            model,
            mode,
            SourceChunkPlanningOptions::default(),
        );
        let node_id = NodeId::from_index_for_test(1);
        let chunks = plan_local_parquet_source_chunks(node_id, &source, planning_policy).expect("chunks plan").chunks;
        BoundedJoinLeafLocalParquetSourceStream {
            source,
            node_id,
            chunks,
            stages: Vec::new(),
            reader_dynamic_filters: Vec::new(),
            planning_policy,
            max_attempts: memory_policy.max_retry_attempts,
            min_retry_chunk_row_groups: memory_policy.min_retry_chunk_row_groups,
        }
    }

    /// Decoded bytes one reader call for `batch` is planned to produce.
    fn decoded_bytes(batch: &SourceChunkBatch) -> u64 {
        batch.chunks.iter().map(|chunk| chunk.planning_bytes().expect("fixture chunks have a decoded estimate")).sum()
    }

    fn largest_read(batches: &[SourceChunkBatch]) -> u64 {
        batches.iter().map(decoded_bytes).max().expect("the fixture plans a batch")
    }

    /// The (file, row group) pairs the reader calls for `batches` cover, in call order.
    fn read_order(batches: &[SourceChunkBatch]) -> Vec<(usize, usize)> {
        batches
            .iter()
            .flat_map(|batch| &batch.chunks)
            .flat_map(|chunk| chunk.row_group_indexes.iter().map(|row_group| (chunk.file_index, *row_group)))
            .collect()
    }

    fn source_order(source: &LocalParquetSource) -> Vec<(usize, usize)> {
        source
            .files
            .iter()
            .enumerate()
            .flat_map(|(file, facts)| {
                facts.row_groups.clone().unwrap_or_default().into_iter().map(move |group| (file, group))
            })
            .collect()
    }

    /// Both read drivers of one stream: the pull stream's batches, then the push loop's.
    fn reads(
        stream: &BoundedJoinLeafLocalParquetSourceStream,
        memory_policy: MemoryControlPolicy,
    ) -> [Vec<SourceChunkBatch>; 2] {
        [source_chunk_batches(stream), push_source_chunk_batches(memory_policy, stream, &stream.chunks)]
    }

    #[test]
    fn a_streamed_join_leaf_reads_at_most_its_preferred_chunk_per_call_when_no_target_is_configured() {
        let throughput = SourceChunkPlanningMode::ParquetThroughput;
        for grant in [24 * GIB, 90 * GIB] {
            let memory_policy = grant_policy(grant, MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES);
            let stream = planned_stream(mixed_file_source(), memory_policy, streamed_join_model(), throughput);

            // Eight 256 MiB row groups fill a chunk, and a chunk never crosses a file.
            let chunk_row_groups = stream.chunks.iter().map(SourceChunk::row_group_count).collect::<Vec<_>>();
            assert_eq!(chunk_row_groups, [vec![8; 10], vec![5; 3], vec![3; 2]].concat(), "grant {grant}");
            for batches in reads(&stream, memory_policy) {
                assert_eq!(largest_read(&batches), 2 * GIB, "grant {grant}");
                assert_eq!(read_order(&batches), source_order(&stream.source), "grant {grant}");
                // Chunks of two files share a reader call only while their sum fits the preference:
                // 1.25 GiB with 768 MiB does, two files of 1.25 GiB do not.
                let chunks_per_read = batches.iter().map(SourceChunkBatch::chunk_count).collect::<Vec<_>>();
                assert_eq!(chunks_per_read, [vec![1; 12], vec![2], vec![1]].concat(), "grant {grant}");
            }
        }
    }

    #[test]
    fn a_configured_target_and_other_consumers_keep_their_join_leaf_reads() {
        let throughput = SourceChunkPlanningMode::ParquetThroughput;
        let unset = grant_policy(90 * GIB, MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES);
        let largest_chunk = |stream: &BoundedJoinLeafLocalParquetSourceStream| {
            stream.chunks.iter().map(|chunk| chunk.planning_bytes().expect("decoded estimate")).max().unwrap()
        };

        // A configured target below the preference bounds chunks and reader calls as before.
        let below = grant_policy(90 * GIB, GIB);
        let stream = planned_stream(mixed_file_source(), below, streamed_join_model(), throughput);
        assert_eq!(largest_chunk(&stream), GIB);
        for batches in reads(&stream, below) {
            assert_eq!(largest_read(&batches), GIB);
            assert_eq!(read_order(&batches), source_order(&stream.source));
        }

        // A configured target above the preference is honored: each 10 GiB file is an 8 GiB and a
        // 2 GiB chunk, and the fixed 4 GiB batching ceiling still groups the chunks below it.
        let above = grant_policy(90 * GIB, 8 * GIB);
        let stream = planned_stream(mixed_file_source(), above, streamed_join_model(), throughput);
        assert_eq!(largest_chunk(&stream), 8 * GIB);
        for batches in reads(&stream, above) {
            let reads = batches.iter().map(|batch| (batch.chunk_count(), decoded_bytes(batch))).collect::<Vec<_>>();
            assert_eq!(reads, [(1, 8 * GIB), (1, 2 * GIB), (1, 8 * GIB), (2, 13 * GIB / 4), (4, 4 * GIB)]);
            assert_eq!(read_order(&batches), source_order(&stream.source));
        }

        // A leaf that is materialized into one frame names no preference: one chunk per 10 GiB file.
        let frame =
            planned_stream(mixed_file_source(), unset, SourceTaskMemoryModel::join_leaf_stream(false), throughput);
        assert_eq!(largest_chunk(&frame), 10 * GIB);
        assert_eq!(frame.chunk_count(), 7);

        // Conservative planning keeps one row group per chunk and batches them up to 4 GiB.
        let conservative =
            planned_stream(mixed_file_source(), unset, streamed_join_model(), SourceChunkPlanningMode::Conservative);
        assert_eq!(largest_chunk(&conservative), ROW_GROUP_DECODED_BYTES);
        for batches in reads(&conservative, unset) {
            assert_eq!(largest_read(&batches), 4 * GIB);
            assert_eq!(read_order(&batches), source_order(&conservative.source));
        }
    }

    #[test]
    fn a_row_group_larger_than_the_preferred_chunk_is_read_alone() {
        let memory_policy = grant_policy(90 * GIB, MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES);
        let oversized_rows = 6 * GIB / 8;
        let source =
            decoded_heavy_source(&[vec![ROW_GROUP_ROWS, oversized_rows, ROW_GROUP_ROWS], vec![ROW_GROUP_ROWS]]);
        let stream =
            planned_stream(source, memory_policy, streamed_join_model(), SourceChunkPlanningMode::ParquetThroughput);

        for batches in reads(&stream, memory_policy) {
            let reads = batches.iter().map(|batch| (batch.chunk_count(), decoded_bytes(batch))).collect::<Vec<_>>();
            assert_eq!(
                reads,
                [(1, ROW_GROUP_DECODED_BYTES), (1, 6 * GIB), (2, 2 * ROW_GROUP_DECODED_BYTES)],
                "the 6 GiB row group is one reader call, and its retry keeps the chunk's failure",
            );
            assert_eq!(read_order(&batches), source_order(&stream.source));
        }
    }

    #[test]
    fn join_leaf_batches_cap_large_non_predicate_source_reads() {
        let source = test_source();
        let chunk_bytes = BoundedSourceBatchingPolicy::DEFAULT_SOURCE_BATCH_READ_MAX_PLANNED_BYTES / 2 + 1;
        let chunks = vec![test_chunk(0, chunk_bytes), test_chunk(1, chunk_bytes)];

        let batches = join_leaf_source_chunk_batches(&source, &chunks, &[], Some(32 * 1024 * 1024 * 1024));

        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].chunk_count(), 1);
        assert_eq!(batches[1].chunk_count(), 1);
        assert!(batches.iter().all(|batch| batch.estimated_source_read_bytes <= Some(chunk_bytes)));
    }

    #[test]
    fn materialized_remote_direct_join_source_batches_above_stream_cap_to_reduce_concat_fan_in() {
        let source = test_source();
        let chunk_bytes = 4 * 1024 * 1024 * 1024;
        let chunks = vec![
            test_remote_direct_chunk(0, chunk_bytes),
            test_remote_direct_chunk(1, chunk_bytes),
            test_remote_direct_chunk(2, chunk_bytes),
        ];
        let regular_batches = join_leaf_source_chunk_batches(&source, &chunks, &[], Some(4 * 1024 * 1024 * 1024));
        assert_eq!(regular_batches.len(), 3);

        let stream = BoundedJoinLeafLocalParquetSourceStream {
            source,
            node_id: NodeId::from_index_for_test(1),
            chunks,
            stages: Vec::new(),
            reader_dynamic_filters: Vec::new(),
            planning_policy: SourceChunkPlanningPolicy::new(Some(4 * 1024 * 1024 * 1024), 512),
            max_attempts: 1,
            min_retry_chunk_row_groups: 1,
        };

        let materialized_batches = materialized_source_chunk_batches(&stream);
        assert_eq!(materialized_batches.len(), 2);
        assert_eq!(materialized_batches[0].chunk_count(), 2);
        assert_eq!(materialized_batches[0].estimated_source_read_bytes, Some(2 * chunk_bytes));
        assert_eq!(materialized_batches[1].chunk_count(), 1);
        assert_eq!(materialized_batches[1].estimated_source_read_bytes, Some(chunk_bytes));
    }

    fn test_source() -> LocalParquetSource {
        let schema = Arc::new(Schema::new(vec![Field::new("c0", DataType::Int64, true)]));
        LocalParquetSource::from_files(Vec::new(), schema, vec!["c0".to_string()])
    }

    fn test_chunk(index: usize, bytes: u64) -> SourceChunk {
        SourceChunk {
            source_node_id: NodeId::from_index_for_test(1),
            chunk_index: index,
            file_index: index,
            location: ParquetSourceLocation::LocalPath(PathBuf::from(format!("part-{index}.parquet"))),
            path: PathBuf::from(format!("part-{index}.parquet")),
            resolved_source: ResolvedParquetSource::local_kvikio(format!("part-{index}.parquet")),
            stable_id: format!("file-{index}"),
            row_group_indexes: vec![0],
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
            source_file: Arc::new(SourceFileRowGroupFacts {
                row_group_bytes: Some(vec![bytes]),
                projected_compressed_bytes: Some(vec![bytes]),
                projected_uncompressed_bytes: Some(vec![bytes]),
                pure_filter_compressed_bytes: Some(vec![0]),
                pure_filter_uncompressed_bytes: Some(vec![0]),
                row_group_rows: Some(vec![1]),
                ..Default::default()
            }),
            reader_decimal_types: Vec::new(),
            reader_decimal_types_footer_verified: false,
            read_columns: vec!["c0".to_string()],
            partition_values: Vec::new(),
            zero_column_count: false,
            known_row_count: Some(1),
            scan_limit_rows: None,
            size_estimate_based: false,
            source_batching_reason: None,
            source_chunk_planning_mode: SourceChunkPlanningMode::Conservative,
            source_chunk_planning_reason: "test_policy".to_string(),
        }
    }

    fn test_remote_direct_chunk(index: usize, bytes: u64) -> SourceChunk {
        SourceChunk {
            resolved_source: ResolvedParquetSource::remote_kvikio(
                format!("s3://bucket/table/part-{index}.parquet"),
                CredentialMode::SharedProcessEnv,
            ),
            location: ParquetSourceLocation::ObjectStoreUri {
                scheme: "s3".to_string(),
                uri: format!("s3://bucket/table/part-{index}.parquet"),
            },
            path: PathBuf::from(format!("s3://bucket/table/part-{index}.parquet")),
            ..test_chunk(index, bytes)
        }
    }
}
