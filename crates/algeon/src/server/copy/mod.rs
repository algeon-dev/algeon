//! `COPY (SELECT ...) TO '<target>' STORED AS PARQUET` for Flight SQL clients.
//!
//! The `SELECT` runs as the statement would run without `COPY`. This module
//! decides whether the target is allowed and turns the result stream into one
//! Parquet file on the CPU. [`target`] owns the security boundary and
//! [`staging`] owns when the file becomes visible.

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use arrow::{array::UInt64Array, datatypes::SchemaRef, record_batch::RecordBatch};
use datafusion::{
    common::{Result as DataFusionResult, parquet_config::DFParquetCompression},
    config::TableParquetOptions,
    datasource::{
        file_format::{
            file_type_to_format,
            parquet::{ParquetFormat, ParquetSink},
        },
        listing::ListingTableUrl,
        physical_plan::{FileGroup, FileOutputMode, FileSinkConfig},
        sink::DataSink,
    },
    error::DataFusionError,
    execution::{
        SessionState, TaskContext, memory_pool::GreedyMemoryPool, object_store::DefaultObjectStoreRegistry,
        runtime_env::RuntimeEnvBuilder,
    },
    logical_expr::dml::{CopyTo, InsertOp},
    object_store::Error as ObjectStoreError,
    physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter},
};
use futures::{StreamExt, stream::once};
use query_runtime::runtime::{S3CreateOnlyStore, SourceStorageProfile};
use tokio::task::spawn_blocking;

use super::{
    config::ServerConfig,
    coordinator::QueryBackgroundLease,
    error::{Result as ServerResult, ServerError},
};
use crate::{
    error::{Error, ErrorCode, FailedStatement, Result},
    native::S3_STORAGE_PROFILE_ID,
    s3_storage::fallback_region,
};

mod staging;
mod target;

use staging::{OutputStore, StagingStore};
use target::CopyDestination;
pub use target::CopyTarget;

const PARQUET_EXTENSION: &str = "parquet";
/// A URL for [`StagingStore`], which writes to its own output whatever the
/// location says.
const STAGING_URL: &str = "copy-staging://output/result.parquet";

/// The most rows `max_row_group_size` accepts, which is DataFusion's default.
const MAX_ROW_GROUP_ROWS: usize = 1024 * 1024;
/// Host memory for the row groups that one statement encodes. A million rows
/// of 768 `FLOAT` values take about 3.5 GB.
const WRITER_MEMORY_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// The most row groups in one file. The footer holds metadata for each of them
/// in memory that the pool does not count, and Parquet stores a row group's
/// ordinal in 16 bits.
const MAX_ROW_GROUPS: usize = 32_767;

/// The locations clients may write to, with a client for each S3 bucket.
#[derive(Debug, Default)]
pub(in crate::server) struct CopyOutputs {
    allowed: Vec<CopyTarget>,
    buckets: HashMap<String, S3CreateOnlyStore>,
}

impl CopyOutputs {
    pub(in crate::server) fn new(config: &ServerConfig) -> ServerResult<Self> {
        let mut buckets = HashMap::new();
        for bucket in config.copy_targets.iter().filter_map(CopyTarget::bucket) {
            let storage = config.s3_storage().ok_or_else(copy_targets_require_s3)?;
            let store = SourceStorageProfile::s3(S3_STORAGE_PROFILE_ID, storage.clone())
                .build_s3_create_only_store(bucket, fallback_region(storage))
                .map_err(|error| ServerError::session("failed to build the S3 client of a COPY target", error))?;
            buckets.insert(bucket.to_string(), store);
        }
        Ok(Self { allowed: config.copy_targets.clone(), buckets })
    }

    pub(in crate::server) fn enabled(&self) -> bool {
        !self.allowed.is_empty()
    }

    /// Checks everything about `copy` that is known before it runs: its form,
    /// that the target is allowed, and that the target does not exist.
    ///
    /// The existence check is early feedback. The write itself decides.
    pub(in crate::server) async fn plan(
        &self,
        copy: &CopyTo,
        state: &SessionState,
        operation: &'static str,
    ) -> Result<CopyJob> {
        let options = parquet_options(copy, state, operation)?;
        let mut names = HashSet::new();
        if let Some(field) = copy.input.schema().fields().iter().find(|field| !names.insert(field.name())) {
            return Err(Error::new(
                ErrorCode::InvalidRequest,
                operation,
                "COPY needs unique column names; give the repeated output columns aliases",
            )
            .with_fact("column", field.name()));
        }
        let output = self.open_target(&copy.output_url, operation).await?;
        Ok(CopyJob { output, options, count_schema: Arc::clone(copy.output_schema.inner()), operation })
    }

    async fn open_target(&self, target: &str, operation: &'static str) -> Result<OutputStore> {
        let malformed = |reason: &str| {
            Error::new(ErrorCode::InvalidRequest, operation, format!("the COPY target {reason}"))
                .with_fact("copy_target", target)
        };
        let destination = CopyDestination::parse(target).map_err(malformed)?;
        // A trailing slash asks DataFusion for a directory of files.
        let names_parquet_file = !target.ends_with('/')
            && destination
                .file_name()
                .and_then(|name| name.rsplit_once('.'))
                .is_some_and(|(stem, extension)| !stem.is_empty() && extension == PARQUET_EXTENSION);
        if !names_parquet_file {
            return Err(malformed("must name one file that ends in `.parquet`"));
        }
        let allowed = self.allowed.clone();
        let destination = spawn_blocking(move || {
            let destination = destination.resolve_within(&allowed)?;
            // The link itself counts, because the write does not follow it.
            let exists = match &destination {
                CopyDestination::File(path) => path.symlink_metadata().is_ok(),
                CopyDestination::S3 { .. } => false,
            };
            Some((destination, exists))
        })
        .await
        .map_err(|error| {
            Error::new(ErrorCode::Internal, operation, "the COPY target check failed").with_source(error)
        })?;
        let Some((destination, exists)) = destination else {
            return Err(Error::new(
                ErrorCode::StatementNotPermitted,
                operation,
                "the COPY target does not resolve to a path inside a location that this server allows (copy.allowed_targets)",
            )
            .with_fact("copy_target", target));
        };
        if exists {
            return Err(target_exists(operation));
        }
        match destination {
            CopyDestination::File(path) => OutputStore::local(&path).map_err(|error| storage_error(operation, error)),
            CopyDestination::S3 { bucket, key } => {
                let objects = self.buckets.get(&bucket).cloned().ok_or_else(|| {
                    Error::new(ErrorCode::Internal, operation, "an allowed COPY bucket has no S3 client")
                })?;
                match objects.exists(&key).await {
                    Ok(true) => return Err(target_exists(operation)),
                    // Without permission to list the bucket, S3 answers 403
                    // for a missing key, and a write-only role is valid.
                    Ok(false) | Err(ObjectStoreError::PermissionDenied { .. }) => {},
                    Err(error) => return Err(storage_error(operation, error)),
                }
                Ok(OutputStore::S3 { objects, key })
            },
        }
    }
}

/// `invalid_configuration` for an S3 entry without the storage it needs.
pub(in crate::server) fn copy_targets_require_s3() -> ServerError {
    ServerError::invalid_config("copy.allowed_targets", "has an s3:// entry, which requires the [s3] table")
        .with_fact("reason", "copy_targets_require_s3")
}

fn parquet_options(copy: &CopyTo, state: &SessionState, operation: &'static str) -> Result<TableParquetOptions> {
    let unsupported = |message: &'static str| Error::new(ErrorCode::UnsupportedOperator, operation, message);
    if copy.file_type.get_ext() != PARQUET_EXTENSION {
        return Err(unsupported("COPY writes Parquet only; use STORED AS PARQUET"));
    }
    if !copy.partition_by.is_empty() {
        return Err(unsupported("COPY writes one file and does not support PARTITIONED BY"));
    }
    // DataFusion's other writer settings can panic the writer, buffer without
    // a limit or name encryption keys.
    for (key, value) in &copy.options {
        let rejection = match key.strip_prefix("format.") {
            Some("compression") => value.parse::<DFParquetCompression>().is_err().then_some(
                "the COPY option compression must be uncompressed, snappy, lz4, lz4_raw, gzip(0..9), brotli(0..11) or zstd(0..22)",
            ),
            Some("max_row_group_size") => {
                let valid = value.parse().is_ok_and(|rows: usize| (1..=MAX_ROW_GROUP_ROWS).contains(&rows));
                (!valid).then_some("the COPY option max_row_group_size must be from 1 to 1048576 rows")
            },
            _ => Some("COPY accepts only the options compression and max_row_group_size"),
        };
        if let Some(message) = rejection {
            return Err(Error::new(ErrorCode::InvalidRequest, operation, message).with_fact("copy_option", key));
        }
    }
    let format = file_type_to_format(&copy.file_type)
        .and_then(|factory| factory.create(state, &copy.options))
        .map_err(|error| Error::from_datafusion_error(error, operation, FailedStatement::Other))?;
    match format.downcast_ref::<ParquetFormat>() {
        Some(parquet) => Ok(parquet.options().clone()),
        None => Err(unsupported("COPY writes Parquet only; use STORED AS PARQUET")),
    }
}

/// An allowed `COPY` that is ready to consume its result stream.
#[derive(Debug)]
pub(in crate::server) struct CopyJob {
    output: OutputStore,
    options: TableParquetOptions,
    count_schema: SchemaRef,
    operation: &'static str,
}

impl CopyJob {
    /// One `UInt64` column named `count`.
    pub(in crate::server) fn result_schema(&self) -> &SchemaRef {
        &self.count_schema
    }

    /// Returns a stream that writes `input` to the target when it is polled
    /// and then yields one row with the number of rows written. Dropping the
    /// stream before that discards the output. `work` is released when the
    /// output is published or discarded, which can be after the stream is gone.
    pub(in crate::server) fn write(
        self,
        input: SendableRecordBatchStream,
        state: &SessionState,
        work: QueryBackgroundLease,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        self.write_within(WRITER_MEMORY_BYTES, input, state, work)
    }

    fn write_within(
        self,
        writer_memory_bytes: usize,
        input: SendableRecordBatchStream,
        state: &SessionState,
        work: QueryBackgroundLease,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let Self { output, options, count_schema, operation } = self;
        let mut rows_left = options.global.max_row_group_size.saturating_mul(MAX_ROW_GROUPS);
        let staging = Arc::new(StagingStore::new(output, work));
        let table_path = ListingTableUrl::parse(STAGING_URL)?;
        // Only this statement's writer sees the staging store and the pool.
        let runtime = RuntimeEnvBuilder::from_runtime_env(state.runtime_env())
            .with_object_store_registry(Arc::new(DefaultObjectStoreRegistry::new()))
            .with_memory_pool(Arc::new(GreedyMemoryPool::new(writer_memory_bytes)))
            .build_arc()?;
        runtime.register_object_store(table_path.object_store().as_ref(), Arc::clone(&staging) as _);
        let context = Arc::new(TaskContext::from(state).with_runtime(runtime));
        let sink = ParquetSink::new(
            FileSinkConfig {
                original_url: STAGING_URL.to_string(),
                object_store_url: table_path.object_store(),
                file_group: FileGroup::default(),
                table_paths: vec![table_path],
                output_schema: input.schema(),
                table_partition_cols: Vec::new(),
                insert_op: InsertOp::Append,
                keep_partition_by_columns: false,
                file_extension: PARQUET_EXTENSION.to_string(),
                file_output_mode: FileOutputMode::SingleFile,
            },
            options,
        );
        let query_failed = Arc::new(AtomicBool::new(false));
        let failed = Arc::clone(&query_failed);
        let input = Box::pin(RecordBatchStreamAdapter::new(
            input.schema(),
            input.map(move |batch| {
                let batch = batch.inspect_err(|_| failed.store(true, Ordering::Release))?;
                rows_left = rows_left.checked_sub(batch.num_rows()).ok_or_else(|| too_many_row_groups(operation))?;
                Ok(batch)
            }),
        ));
        let schema = Arc::clone(&count_schema);
        let write = async move {
            // The sink closes the file even when `input` fails, so only its
            // return value says whether the output is complete.
            let rows = sink.write_all(input, &context).await.map_err(|error| match staging.take_failure() {
                Some(failure) => storage_error(operation, failure).into(),
                // An embedded server's session can have a pool that limits the
                // query itself.
                None if !query_failed.load(Ordering::Acquire)
                    && matches!(error.find_root(), DataFusionError::ResourcesExhausted(_)) =>
                {
                    writer_memory_exhausted(operation, error).into()
                },
                None => error,
            })?;
            // A task of its own finishes the last step when the client leaves
            // during it.
            tokio::spawn(async move { staging.publish().await })
                .await
                .map_err(|error| DataFusionError::ExecutionJoin(Box::new(error)))?
                .map_err(|error| storage_error(operation, error))?;
            Ok(RecordBatch::try_new(count_schema, vec![Arc::new(UInt64Array::from(vec![rows]))])?)
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, once(write))))
    }
}

fn writer_memory_exhausted(operation: &'static str, error: DataFusionError) -> Error {
    Error::new(
        ErrorCode::HostMemoryExhausted,
        operation,
        "a row group of the COPY output needs more than 4 GiB; set a lower max_row_group_size in OPTIONS",
    )
    .with_source(error)
}

fn too_many_row_groups(operation: &'static str) -> Error {
    Error::new(
        ErrorCode::InvalidRequest,
        operation,
        "the COPY output needs more than 32767 row groups; set a higher max_row_group_size in OPTIONS",
    )
}

fn target_exists(operation: &'static str) -> Error {
    Error::new(
        ErrorCode::InvalidRequest,
        operation,
        "the COPY target already exists, and COPY never replaces a file or object",
    )
    .with_log_safe_fact("reason", "copy_target_exists")
}

fn storage_error(operation: &'static str, error: ObjectStoreError) -> Error {
    match error {
        error @ ObjectStoreError::AlreadyExists { .. } => target_exists(operation).with_source(error),
        error => Error::from_object_store_error(operation, "the COPY target cannot be written", error),
    }
}

#[cfg(test)]
mod tests {
    use arrow::{
        array::Int64Array,
        datatypes::{DataType, Field, Schema},
    };
    use datafusion::execution::SessionStateBuilder;
    use futures::{TryStreamExt, stream};

    use super::*;
    use crate::{error::DataFusionErrorExt, server::coordinator::test_support::executing_query};

    #[tokio::test]
    async fn the_writer_stops_at_its_memory_limit() {
        const ROWS: i64 = 1024 * 1024;
        let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
        let (coordinator, query) = executing_query();
        let state = SessionStateBuilder::new_with_default_features().build();
        // One row group of 8 MiB, or 32 of 256 KiB.
        for (row_group_rows, query_fails, fits) in
            [(MAX_ROW_GROUP_ROWS, false, false), (32 * 1024, true, false), (32 * 1024, false, true)]
        {
            let directory = tempfile::tempdir().unwrap();
            let mut options = TableParquetOptions::default();
            options.global.max_row_group_size = row_group_rows;
            let job = CopyJob {
                output: OutputStore::local(&directory.path().join("x.parquet")).unwrap(),
                options,
                count_schema: Arc::new(Schema::new(vec![Field::new("count", DataType::UInt64, false)])),
                operation: "test.copy",
            };
            // Distinct values, which dictionary encoding does not shrink.
            let values = Int64Array::from_iter_values(
                (0..ROWS).map(|row| row.wrapping_mul(0x9E37_79B9_7F4A_7C15_u64.cast_signed())),
            );
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values)]).unwrap();
            let mut batches: Vec<_> = (0..128).map(|index| Ok(batch.slice(index * 8192, 8192))).collect();
            if query_fails {
                batches.push(Err(DataFusionError::ResourcesExhausted("the query's own pool".to_string())));
            }
            let input = Box::pin(RecordBatchStreamAdapter::new(Arc::clone(&schema), stream::iter(batches)));
            let work = coordinator.lease_background_work(&query.key).unwrap();
            let written = job.write_within(4 * 1024 * 1024, input, &state, work).unwrap().try_collect::<Vec<_>>().await;
            if fits {
                assert_eq!(written.unwrap()[0].num_rows(), 1);
            } else if query_fails {
                let error = written.unwrap_err();
                assert!(error.find_algeon_error().is_none(), "the writer's limit is not the cause: {error:?}");
            } else {
                let error = written.unwrap_err();
                let error = error.find_algeon_error().unwrap_or_else(|| panic!("{error:?}"));
                assert_eq!(error.code(), ErrorCode::HostMemoryExhausted);
                assert!(error.message().contains("max_row_group_size"), "{error}");
            }
        }
    }
}
