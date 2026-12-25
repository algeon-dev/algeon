use super::{memory::SourceTaskMemoryModel, row_group::RowGroupMetadata};
use crate::{
    error::{QueryError, QueryErrorCode, Result as QueryResult},
    execution_contracts::{MemoryControlPolicy, SourceChunkPlanningMode},
    source::{LocalParquetFile, LocalParquetSource, ParquetReadStrategy},
};

/// Row-group cap used by throughput source planning when the configured
/// policy is the conservative one-row-group shape. It bounds how much source
/// one chunk retry reads again; the source-byte target sizes the chunk.
pub const PARQUET_THROUGHPUT_MAX_ROW_GROUPS_PER_CHUNK: usize =
    SourceChunkPlanningOptions::DEFAULT_PARQUET_THROUGHPUT_MAX_ROW_GROUPS_PER_CHUNK;

/// Expert policy for Parquet source chunk planning heuristics.
///
/// This controls when [`SourceChunkPlanningMode::ParquetThroughput`] may
/// widen conservative one-row-group chunks. It is intentionally a Rust-only
/// policy until production evidence shows a stable tuning model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct SourceChunkPlanningOptions {
    parquet_throughput_max_row_groups_per_chunk: usize,
}

impl SourceChunkPlanningOptions {
    pub(crate) const DEFAULT_PARQUET_THROUGHPUT_MAX_ROW_GROUPS_PER_CHUNK: usize = 1024;

    pub(crate) fn parquet_throughput_max_row_groups_per_chunk(&self) -> usize {
        self.parquet_throughput_max_row_groups_per_chunk
    }

    /// Sets the row-group cap available when throughput planning widens a
    /// conservative chunk. The value must be nonzero; call [`Self::validate`]
    /// after changing options.
    pub fn with_parquet_throughput_max_row_groups_per_chunk(mut self, row_groups: usize) -> Self {
        self.parquet_throughput_max_row_groups_per_chunk = row_groups;
        self
    }

    /// Rejects a zero row-group limit with [`QueryErrorCode::InvalidConfiguration`].
    pub fn validate(&self) -> QueryResult<()> {
        validate_source_chunk_planning_nonzero_usize(
            "parquet_throughput_max_row_groups_per_chunk",
            self.parquet_throughput_max_row_groups_per_chunk,
        )
    }
}

impl Default for SourceChunkPlanningOptions {
    fn default() -> Self {
        Self { parquet_throughput_max_row_groups_per_chunk: Self::DEFAULT_PARQUET_THROUGHPUT_MAX_ROW_GROUPS_PER_CHUNK }
    }
}

fn validate_source_chunk_planning_nonzero_usize(field: &'static str, value: usize) -> QueryResult<()> {
    if value == 0 {
        return Err(source_chunk_planning_zero_error(field, value));
    }
    Ok(())
}

fn source_chunk_planning_zero_error(field: &'static str, value: impl std::fmt::Display) -> QueryError {
    QueryError::new(
        QueryErrorCode::InvalidConfiguration,
        "query_engine.source_chunk_planning_options.validate",
        "source chunk planning option must be greater than zero",
    )
    .with_fact("field", field)
    .with_fact("value", value)
    .with_fact("reason", "zero")
}

/// Smallest default chunk target, in decoded bytes, that dividing the grant
/// among concurrent chunks may produce. Below it the planner runs fewer chunks
/// at once instead of smaller ones.
///
/// Every reader call pays a fixed cost before its decode throughput matters;
/// on the TPC-H tpchgen SF500 files it is about 10 ms per call, mostly the
/// decompression of the largest page. A `SUM` over four `lineitem` columns
/// with the whole-device grant took 1.09 s as 8 concurrent calls of about
/// 3.2 GB each, 1.27 s as 16 calls of 1.6 GB and 1.79 s as 32 calls of 0.8 GB.
/// The floor lies between the fastest call size and the first slower one.
const MIN_CONCURRENT_SOURCE_CHUNK_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Chunk size that a join input pulled chunk by chunk prefers over a larger
/// grant-derived target. Like every chunk target it bounds the decoded bytes
/// planned from file metadata: MerRec events chunks planned at 3.99 GiB
/// decoded to at most 3.51 GiB.
///
/// Such a join holds each chunk next to its partitioned copy, its join outputs
/// and the projections above them, so the attempt's peak grows with the chunk.
/// Its latency stops improving at about 4 GiB. Measured at TPC-H SF100 with a
/// 90 GiB grant, against the 15 and 18 GiB chunks the grant derives:
///
/// - This preference, all 22 queries: 0.7% longer in total. The largest peak
///   fell from 54 to 30 GiB and belongs to an aggregate source, which the
///   preference does not bound.
/// - A preference of 2 GiB, 21 queries (q11 did not run) and one narrow join:
///   9% longer. The added time follows the number of reader calls. A cost of
///   about 11 ms per call is inferred from the read times of q19 and has not
///   been profiled.
/// - 4 GiB configured for every source, the same 21 queries and join: 1.5%
///   longer, largest peak 25 GiB.
///
/// On the MerRec scale fixture (an 84.7 GB events file joined with items) 2 and
/// 4 GiB chunks ran within 4% of each other and peaked at 13 to 31 GiB, while
/// the grant-derived chunks peaked at 75 GiB or exceeded the grant.
pub const STREAMED_JOIN_PREFERRED_SOURCE_CHUNK_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Planning reason of a policy whose one-row-group cap throughput planning raised.
const PARQUET_THROUGHPUT_ADMITTED: &str = "parquet_throughput_admitted";

/// Policy that controls how a local Parquet source is split into chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourceChunkPlanningPolicy {
    /// Target upper bound, in decoded bytes ([`crate::chunk::decoded`]), for
    /// one chunk's read columns. A row group without a decoded estimate counts
    /// its encoded source-read bytes.
    ///
    /// `None` means row-group grouping is constrained only by
    /// [`max_row_groups_per_chunk`](Self::max_row_groups_per_chunk).
    pub max_source_chunk_bytes: Option<u64>,
    /// Maximum number of row groups assigned to one chunk.
    ///
    /// Callers must pass a value greater than zero; unbounded policies use
    /// `usize::MAX`.
    pub max_row_groups_per_chunk: usize,
    source_chunk_planning_mode: SourceChunkPlanningMode,
    source_chunk_planning_reason: &'static str,
    concurrent_chunks: usize,
    preferred_chunk_bytes: Option<u64>,
}

impl SourceChunkPlanningPolicy {
    pub const fn new(max_source_chunk_bytes: Option<u64>, max_row_groups_per_chunk: usize) -> Self {
        Self {
            max_source_chunk_bytes,
            max_row_groups_per_chunk,
            source_chunk_planning_mode: SourceChunkPlanningMode::Conservative,
            source_chunk_planning_reason: "explicit_policy",
            concurrent_chunks: 1,
            preferred_chunk_bytes: None,
        }
    }

    /// The consumer's preferred chunk size when it bounds this policy, in
    /// which case `max_source_chunk_bytes` is at most this value. `None` when
    /// the consumer named no preference or the preference did not apply; see
    /// [`for_source_task_with_mode_and_options`](Self::for_source_task_with_mode_and_options).
    pub fn preferred_chunk_bytes(self) -> Option<u64> {
        self.preferred_chunk_bytes
    }

    /// Number of chunks the target was sized to run at once. The consumer
    /// runs at most this many; it is never more than the model asked for.
    pub fn concurrent_chunks(self) -> usize {
        self.concurrent_chunks
    }

    pub(crate) fn source_chunk_planning_mode(self) -> SourceChunkPlanningMode {
        self.source_chunk_planning_mode
    }

    pub fn source_chunk_planning_reason(self) -> &'static str {
        self.source_chunk_planning_reason
    }

    pub fn mark_downstream_cap(&mut self, reason: &'static str) {
        self.source_chunk_planning_reason = reason;
    }

    /// Derives a source-task policy from the bounded memory policy and slot model.
    ///
    /// The default source-byte setting uses
    /// `device_budget_bytes / model.live_slot_count()`. Explicit targets at or
    /// below the grant are bounded by the same live-slot target. An explicit
    /// target above the grant remains available for allocation retry. Both
    /// targets bound the same decoded estimate.
    ///
    /// When the model runs several chunks at once, the planned concurrency is
    /// lowered until each chunk's default target is at least 2 GiB, and never
    /// below one chunk.
    pub fn for_source_task(memory_policy: MemoryControlPolicy, model: SourceTaskMemoryModel) -> Self {
        let base = Self::from(memory_policy);
        let MemoryControlPolicy { device_budget_bytes, max_source_chunk_bytes, max_row_groups_per_chunk, .. } =
            memory_policy;
        let requested_chunks = model.concurrent_chunks();
        if max_source_chunk_bytes > device_budget_bytes
            && max_source_chunk_bytes != MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES
        {
            return Self { concurrent_chunks: usize::try_from(requested_chunks).unwrap_or(usize::MAX), ..base };
        }
        let slots_per_chunk = model.slots_per_chunk().max(1);
        let chunks_above_floor =
            (device_budget_bytes / slots_per_chunk.saturating_mul(MIN_CONCURRENT_SOURCE_CHUNK_BYTES)).max(1);
        let concurrent_chunks = requested_chunks.clamp(1, chunks_above_floor);
        let budget_target = device_budget_bytes / slots_per_chunk.saturating_mul(concurrent_chunks);
        let task_target = max_source_chunk_bytes.min(budget_target.max(1));
        let mut policy = Self::new(Some(task_target), max_row_groups_per_chunk);
        policy.concurrent_chunks = usize::try_from(concurrent_chunks).unwrap_or(usize::MAX);
        policy.source_chunk_planning_reason =
            if task_target < max_source_chunk_bytes { "memory_cap" } else { "configured_policy" };
        policy
    }

    /// Derives a source-task policy with explicit throughput planning options.
    ///
    /// `file_metadata` holds one slot per `source.files` entry: the row-group
    /// metadata chunk planning sizes that file with, merged from source facts
    /// and the footer the engine loaded. A `None` slot means no row-group
    /// metadata is available for that file, which keeps the conservative cap.
    ///
    /// A preferred chunk size of the model
    /// ([`SourceTaskMemoryModel::with_preferred_chunk_bytes`]) lowers the
    /// byte target when three conditions hold: `max_source_chunk_bytes` is
    /// unset, throughput planning raised the one-row-group cap, and every file
    /// is read from local storage. A configured target keeps its planning and
    /// retry meaning at any size. Chunks of one row group are sized by the
    /// file's writer. A remote read pays for each request, which the
    /// measurements behind a preference do not cover.
    pub fn for_source_task_with_mode_and_options(
        source: &LocalParquetSource,
        file_metadata: &[Option<RowGroupMetadata>],
        memory_policy: MemoryControlPolicy,
        model: SourceTaskMemoryModel,
        mode: SourceChunkPlanningMode,
        options: SourceChunkPlanningOptions,
    ) -> Self {
        Self::for_source_task(memory_policy, model)
            .with_source_planning_mode(source, file_metadata, mode, options)
            .with_consumer_chunk_preference(source, memory_policy, model)
    }

    /// Derives a source policy from memory policy and source planning mode.
    ///
    /// `file_metadata` follows
    /// [`for_source_task_with_mode_and_options`](Self::for_source_task_with_mode_and_options).
    pub fn from_memory_policy_with_mode(
        source: &LocalParquetSource,
        file_metadata: &[Option<RowGroupMetadata>],
        memory_policy: MemoryControlPolicy,
        mode: SourceChunkPlanningMode,
    ) -> Self {
        Self::from_memory_policy_with_mode_and_options(
            source,
            file_metadata,
            memory_policy,
            mode,
            SourceChunkPlanningOptions::default(),
        )
    }

    /// Derives a source policy with explicit throughput planning options.
    ///
    /// `file_metadata` follows
    /// [`for_source_task_with_mode_and_options`](Self::for_source_task_with_mode_and_options).
    pub fn from_memory_policy_with_mode_and_options(
        source: &LocalParquetSource,
        file_metadata: &[Option<RowGroupMetadata>],
        memory_policy: MemoryControlPolicy,
        mode: SourceChunkPlanningMode,
        options: SourceChunkPlanningOptions,
    ) -> Self {
        Self::from(memory_policy).with_source_planning_mode(source, file_metadata, mode, options)
    }

    pub(super) fn effective_max_row_groups_per_chunk(self) -> usize {
        self.max_row_groups_per_chunk.max(1)
    }

    fn with_source_planning_mode(
        mut self,
        source: &LocalParquetSource,
        file_metadata: &[Option<RowGroupMetadata>],
        mode: SourceChunkPlanningMode,
        options: SourceChunkPlanningOptions,
    ) -> Self {
        if mode != SourceChunkPlanningMode::ParquetThroughput {
            return self;
        }
        self.source_chunk_planning_mode = mode;
        if !parquet_throughput_planning_admitted(source, file_metadata, self) {
            self.source_chunk_planning_reason = "parquet_throughput_rejected";
            return self;
        }
        self.max_row_groups_per_chunk =
            self.max_row_groups_per_chunk.max(options.parquet_throughput_max_row_groups_per_chunk());
        self.source_chunk_planning_reason = PARQUET_THROUGHPUT_ADMITTED;
        self
    }

    fn with_consumer_chunk_preference(
        mut self,
        source: &LocalParquetSource,
        memory_policy: MemoryControlPolicy,
        model: SourceTaskMemoryModel,
    ) -> Self {
        let Some(preferred) = model.preferred_chunk_bytes() else {
            return self;
        };
        let target_unset = memory_policy.max_source_chunk_bytes == MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES;
        let widened = self.source_chunk_planning_reason == PARQUET_THROUGHPUT_ADMITTED;
        let local =
            source.files.iter().all(|file| file.resolved_source.read_strategy() != ParquetReadStrategy::RemoteDirect);
        if target_unset && widened && local {
            self.max_source_chunk_bytes = self.max_source_chunk_bytes.map(|target| target.min(preferred.max(1)));
            self.preferred_chunk_bytes = Some(preferred);
        }
        self
    }
}

impl Default for SourceChunkPlanningPolicy {
    fn default() -> Self {
        Self {
            max_source_chunk_bytes: None,
            max_row_groups_per_chunk: usize::MAX,
            source_chunk_planning_mode: SourceChunkPlanningMode::Conservative,
            source_chunk_planning_reason: "unbounded_policy",
            concurrent_chunks: 1,
            preferred_chunk_bytes: None,
        }
    }
}

impl From<MemoryControlPolicy> for SourceChunkPlanningPolicy {
    fn from(memory_policy: MemoryControlPolicy) -> Self {
        let target = if memory_policy.max_source_chunk_bytes == MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES {
            (memory_policy.device_budget_bytes / SourceTaskMemoryModel::aggregate_pipeline(false).live_slot_count())
                .max(1)
        } else {
            memory_policy.max_source_chunk_bytes
        };
        let mut policy = Self::new(Some(target), memory_policy.max_row_groups_per_chunk);
        policy.source_chunk_planning_reason =
            if memory_policy.max_source_chunk_bytes == MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES {
                "memory_cap"
            } else {
                "configured_policy"
            };
        policy
    }
}

/// Whether throughput planning may raise a one-row-group cap for `source`.
/// The grant does not enter here: the source-byte target already scales the
/// widened chunks with it.
fn parquet_throughput_planning_admitted(
    source: &LocalParquetSource,
    file_metadata: &[Option<RowGroupMetadata>],
    policy: SourceChunkPlanningPolicy,
) -> bool {
    if policy.max_row_groups_per_chunk != 1 || policy.max_source_chunk_bytes.is_none() {
        return false;
    }
    if source.files.is_empty()
        || file_metadata.len() != source.files.len()
        || source.is_zero_column_count_source()
        || source.scan_limit.is_some()
        || source.read_columns.is_empty()
        || !source.partition_columns.is_empty()
    {
        return false;
    }
    source.files.iter().zip(file_metadata).all(|(file, metadata)| {
        parquet_throughput_file_uses_supported_reader_path(file)
            && file.partition_values.is_empty()
            && metadata
                .as_ref()
                .is_some_and(|metadata| parquet_throughput_file_has_source_read_bytes(source, file, metadata))
    })
}

/// A remote file qualifies like a local one: one chunk is one reader call
/// over its row groups, and the reader fetches their byte ranges in parallel.
/// Both need the row-group byte metadata that chunk planning sizes them with.
fn parquet_throughput_file_uses_supported_reader_path(file: &LocalParquetFile) -> bool {
    match file.resolved_source.read_strategy() {
        ParquetReadStrategy::LocalKvikio => file.location.is_local_path(),
        ParquetReadStrategy::LocalCacheKvikio => file.path.is_file(),
        ParquetReadStrategy::RemoteDirect => !file.location.is_local_path(),
    }
}

fn parquet_throughput_file_has_source_read_bytes(
    source: &LocalParquetSource,
    file: &LocalParquetFile,
    metadata: &RowGroupMetadata,
) -> bool {
    let projected_len = metadata.projected_uncompressed_bytes_len();
    let max_row_group = match &file.row_groups {
        Some(row_groups) => row_groups.iter().copied().max(),
        None => projected_len.and_then(|count| count.checked_sub(1)),
    };
    let Some(max_row_group) = max_row_group else {
        return false;
    };
    let projected_covers_selection = projected_len.is_some_and(|len| max_row_group < len);
    let pure_filter_covers_selection = source.pure_filter_columns.is_empty()
        || metadata.pure_filter_uncompressed_bytes_len().is_some_and(|len| max_row_group < len);
    projected_covers_selection && pure_filter_covers_selection
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;
    use crate::{
        chunk::row_group::source_row_group_metadata,
        source::{CredentialMode, ResolvedParquetSource},
    };

    fn one_row_group_policy() -> MemoryControlPolicy {
        MemoryControlPolicy {
            device_budget_bytes: 64 * 1024 * 1024 * 1024,
            max_source_chunk_bytes: 64 * 1024 * 1024,
            max_row_groups_per_chunk: 1,
            max_retry_attempts: 3,
            min_retry_chunk_row_groups: 1,
        }
    }

    fn remote_source(file: LocalParquetFile) -> LocalParquetSource {
        let schema = Arc::new(Schema::new(vec![Field::new("c0", DataType::Int64, true)]));
        LocalParquetSource::from_files(vec![file], schema, vec!["c0".to_string()])
    }

    fn remote_file() -> LocalParquetFile {
        let resolved =
            ResolvedParquetSource::remote_kvikio("s3://bucket/table/part-0.parquet", CredentialMode::SharedProcessEnv);
        LocalParquetFile::from_resolved_parquet_source(resolved).unwrap().with_stable_id("part-0")
    }

    fn default_target_policy(device_budget_bytes: u64) -> MemoryControlPolicy {
        MemoryControlPolicy {
            device_budget_bytes,
            max_source_chunk_bytes: MemoryControlPolicy::DEFAULT_MAX_SOURCE_CHUNK_BYTES,
            max_row_groups_per_chunk: 1,
            max_retry_attempts: 3,
            min_retry_chunk_row_groups: 1,
        }
    }

    #[test]
    fn concurrent_chunks_shrink_only_until_each_target_reaches_the_floor() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // An aggregate pipeline without source-adjacent stages keeps four slots per chunk.
        let model = |chunks| SourceTaskMemoryModel::aggregate_pipeline(false).with_concurrent_chunks(chunks);
        let cases = [
            // grant, requested chunks, planned chunks, target per chunk
            (64 * GIB, 4, 4, 4 * GIB),
            (64 * GIB, 8, 8, 2 * GIB),
            (64 * GIB, 16, 8, 2 * GIB),
            (12 * GIB, 8, 1, 3 * GIB),
            (4 * GIB, 8, 1, GIB),
        ];
        for (grant, requested, planned, target) in cases {
            let policy = SourceChunkPlanningPolicy::for_source_task(default_target_policy(grant), model(requested));
            assert_eq!(policy.concurrent_chunks(), planned, "grant {grant}, {requested} chunks requested");
            assert_eq!(policy.max_source_chunk_bytes, Some(target), "grant {grant}, {requested} chunks requested");
        }
    }

    /// A local file of seven row groups with the byte metadata throughput planning needs.
    fn local_source() -> LocalParquetSource {
        let file = LocalParquetFile::new("/tmp/policy-preference.parquet")
            .with_row_group_bytes(vec![1024; 7])
            .with_projected_row_group_bytes(vec![512; 7], vec![1024; 7])
            .with_row_group_rows(vec![1; 7]);
        remote_source(file)
    }

    fn preferring_join_policy(
        source: &LocalParquetSource,
        memory_policy: MemoryControlPolicy,
        mode: SourceChunkPlanningMode,
    ) -> SourceChunkPlanningPolicy {
        let file_metadata = source.files.iter().map(|file| source_row_group_metadata(file, None)).collect::<Vec<_>>();
        SourceChunkPlanningPolicy::for_source_task_with_mode_and_options(
            source,
            &file_metadata,
            memory_policy,
            SourceTaskMemoryModel::join_leaf_stream(false)
                .with_preferred_chunk_bytes(STREAMED_JOIN_PREFERRED_SOURCE_CHUNK_BYTES),
            mode,
            SourceChunkPlanningOptions::default(),
        )
    }

    #[test]
    fn a_preferred_chunk_size_bounds_only_an_unset_target_of_widened_local_chunks() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let throughput = SourceChunkPlanningMode::ParquetThroughput;
        let local = local_source();
        let preferred = STREAMED_JOIN_PREFERRED_SOURCE_CHUNK_BYTES;

        // The grant derives 18, 4.8 and 2 GiB for five slots; the preference bounds the first two.
        for (grant, target) in [(90 * GIB, preferred), (24 * GIB, preferred), (10 * GIB, 2 * GIB)] {
            let policy = preferring_join_policy(&local, default_target_policy(grant), throughput);
            assert_eq!(policy.max_source_chunk_bytes, Some(target), "grant {grant}");
            assert_eq!(policy.preferred_chunk_bytes(), Some(preferred), "grant {grant}");
            assert_eq!(policy.max_row_groups_per_chunk, PARQUET_THROUGHPUT_MAX_ROW_GROUPS_PER_CHUNK);
        }
        let small_grant = preferring_join_policy(&local, default_target_policy(5 * GIB), throughput);
        assert_eq!(small_grant.max_source_chunk_bytes, Some(GIB), "a grant-derived target below the preference stays");

        // A configured target keeps its meaning whether it is below, above the preference or above the grant.
        for (configured, target) in [(GIB, GIB), (8 * GIB, 8 * GIB), (32 * GIB, 18 * GIB), (128 * GIB, 128 * GIB)] {
            let memory_policy =
                MemoryControlPolicy { max_source_chunk_bytes: configured, ..default_target_policy(90 * GIB) };
            let policy = preferring_join_policy(&local, memory_policy, throughput);
            assert_eq!(policy.max_source_chunk_bytes, Some(target), "configured {configured}");
            assert_eq!(policy.preferred_chunk_bytes(), None, "configured {configured}");
        }

        let unwidened = [
            (
                "conservative mode",
                preferring_join_policy(&local, default_target_policy(90 * GIB), SourceChunkPlanningMode::Conservative),
            ),
            (
                "a configured row-group cap",
                preferring_join_policy(
                    &local,
                    MemoryControlPolicy { max_row_groups_per_chunk: 64, ..default_target_policy(90 * GIB) },
                    throughput,
                ),
            ),
            (
                "a remote file",
                preferring_join_policy(
                    &remote_source(
                        remote_file()
                            .with_row_group_bytes(vec![1024; 7])
                            .with_projected_row_group_bytes(vec![512; 7], vec![1024; 7])
                            .with_row_group_rows(vec![1; 7]),
                    ),
                    default_target_policy(90 * GIB),
                    throughput,
                ),
            ),
        ];
        for (case, policy) in unwidened {
            assert_eq!(policy.max_source_chunk_bytes, Some(18 * GIB), "{case}");
            assert_eq!(policy.preferred_chunk_bytes(), None, "{case}");
        }

        // A consumer that names no preference keeps the grant-derived target.
        let file_metadata = local.files.iter().map(|file| source_row_group_metadata(file, None)).collect::<Vec<_>>();
        let frame = SourceChunkPlanningPolicy::for_source_task_with_mode_and_options(
            &local,
            &file_metadata,
            default_target_policy(90 * GIB),
            SourceTaskMemoryModel::join_leaf_stream(false),
            throughput,
            SourceChunkPlanningOptions::default(),
        );
        assert_eq!(frame.max_source_chunk_bytes, Some(18 * GIB));
        assert_eq!(frame.preferred_chunk_bytes(), None);
    }

    #[test]
    fn throughput_planning_widens_remote_chunks_when_the_footer_supplied_row_group_bytes() {
        let file = remote_file()
            .with_row_group_bytes(vec![1024; 7])
            .with_projected_row_group_bytes(vec![512; 7], vec![1024; 7])
            .with_row_group_rows(vec![1; 7]);

        let file_metadata = vec![source_row_group_metadata(&file, None)];

        let policy = SourceChunkPlanningPolicy::from_memory_policy_with_mode(
            &remote_source(file),
            &file_metadata,
            one_row_group_policy(),
            SourceChunkPlanningMode::ParquetThroughput,
        );

        assert_eq!(policy.source_chunk_planning_reason(), "parquet_throughput_admitted");
        assert_eq!(policy.max_row_groups_per_chunk, PARQUET_THROUGHPUT_MAX_ROW_GROUPS_PER_CHUNK);
    }
}
