//! [`IcebergTableProvider`]: an Iceberg table planned as a Parquet scan.

mod deletes;
mod equality;

use std::{
    collections::HashMap,
    fmt,
    pin::pin,
    sync::{Arc, Mutex, PoisonError, Weak},
};

use algeon::{
    error::{Error, ErrorCode, Result},
    native_exec::{
        ExcludedRows, ImmutableFile, S3SourceStorageProfile, cache_remote_parquet_footer, cached_remote_parquet_footer,
    },
};
use async_trait::async_trait;
use datafusion::{
    arrow::datatypes::{Fields, SchemaRef as ArrowSchemaRef},
    catalog::{Session, TableProvider},
    common::{DataFusionError, Result as DataFusionResult, Statistics, stats::Precision},
    datasource::{
        TableType,
        file_format::{FileFormat, parquet::ParquetFormat},
        listing::PartitionedFile,
        physical_plan::{FileGroup, FileScanConfigBuilder, parquet::metadata::DFParquetMetadata},
    },
    execution::{cache::cache_manager::FileMetadataCache, object_store::ObjectStoreUrl},
    logical_expr::{Expr, TableProviderFilterPushDown},
    object_store::{GetOptions, GetRange, ObjectMeta, ObjectStore, ObjectStoreExt, path::Path as ObjectPath},
    physical_expr::{
        PhysicalExpr,
        expressions::{CastExpr, Column},
    },
    physical_plan::{ExecutionPlan, empty::EmptyExec, projection::ProjectionExec, union::UnionExec},
};
use futures::{Stream, StreamExt, TryStreamExt, stream};
use iceberg::{
    Catalog, TableIdent,
    scan::FileScanTask,
    spec::{DataContentType, DataFileFormat},
    table::Table,
};
use parquet::{
    DecodeResult,
    arrow::parquet_to_arrow_schema,
    file::{
        FOOTER_SIZE,
        metadata::{PageIndexPolicy, ParquetMetaData, ParquetMetaDataPushDecoder},
    },
};
use roaring::RoaringTreemap;
use tokio::sync::OnceCell;

use self::equality::EqualityDeletes;
use crate::{
    binding::{BoundProjection, FileBinding},
    error::{SCAN_OPERATION, UnsupportedReason, iceberg_error, unsupported},
    predicate::filters_to_predicate,
    schema::table_arrow_schema,
    storage::mismatched_property,
};

/// Data files whose object metadata and footer one scan reads at a time.
const FOOTER_FETCH_CONCURRENCY: usize = 32;
/// Default trailing bytes read on a cold footer fetch when the session sets no
/// hint, matching DataFusion's Parquet metadata prefetch size.
const DEFAULT_FOOTER_PREFETCH_BYTES: u64 = 512 * 1024;

const LOAD_OPERATION: &str = "algeon_iceberg.load_table";

/// Deduplicates concurrent cold footer fetches of the same file within a
/// provider (for example, a self-join scanning the same table twice on an
/// empty metadata cache). Entries stay live only while a fetch is in flight.
type FooterFetchCell = OnceCell<(ObjectMeta, Arc<ParquetMetaData>)>;

/// A cold footer fetch is shared only by scans that read the same path and
/// manifest size through the same object store instance. Two sessions can
/// register different stores under one bucket URL, and a footer read through
/// one of them must not answer the other.
#[derive(PartialEq, Eq, Hash)]
struct FooterFetchKey {
    store: usize,
    path: ObjectPath,
    manifest_size: u64,
}

#[derive(Default)]
struct InFlightFooters {
    cells: Mutex<HashMap<FooterFetchKey, Weak<FooterFetchCell>>>,
}

impl InFlightFooters {
    /// The fetch cell for `path` read through `store`. Every caller holds an
    /// `Arc` of `store` while it holds the cell, so the store's address in
    /// the key cannot be reused by another store while the cell is live.
    fn cell(&self, store: &Arc<dyn ObjectStore>, path: &ObjectPath, manifest_size: u64) -> Arc<FooterFetchCell> {
        let mut cells = self.cells.lock().unwrap_or_else(PoisonError::into_inner);
        let key = FooterFetchKey { store: Arc::as_ptr(store).addr(), path: path.clone(), manifest_size };
        if let Some(cell) = cells.get(&key).and_then(Weak::upgrade) {
            return cell;
        }
        cells.retain(|_, weak| weak.strong_count() > 0);
        let cell = Arc::new(OnceCell::new());
        cells.insert(key, Arc::downgrade(&cell));
        cell
    }
}

/// An Iceberg table that DataFusion scans as Parquet.
///
/// All scans use the schema and snapshot loaded by [`Self::try_new`] and
/// share the table's manifest cache. [`crate::IcebergSchemaProvider`] creates
/// a fresh provider when a query resolves a changed snapshot and reuses the
/// loaded table's manifest cache while metadata is unchanged. If you register
/// this provider directly with `SessionContext::register_table`, create and
/// register a new provider to see later commits.
///
/// Each physical layout and field binding scans through a stock
/// `ParquetSource`. Projections restore current column names before a
/// `UnionExec` combines layouts. A snapshot whose files that reader
/// would read incorrectly fails the scan with
/// [`ErrorCode::UnsupportedTableFeature`] in every execution mode. The
/// `reason` fact names the feature.
pub struct IcebergTableProvider {
    table: Table,
    schema: ArrowSchemaRef,
    in_flight_footers: Arc<InFlightFooters>,
}

impl fmt::Debug for IcebergTableProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IcebergTableProvider")
            .field("ident", self.ident())
            .field("schema", &self.schema)
            .finish_non_exhaustive()
    }
}

impl IcebergTableProvider {
    /// Loads `ident` from `catalog` and pins its current schema and snapshot.
    ///
    /// `storage` is the S3 storage the session reads data files with. When
    /// set, a table whose FileIO properties name another endpoint, region or
    /// addressing style is rejected with reason
    /// `iceberg_storage_properties_mismatch`. A missing table fails with
    /// [`ErrorCode::ObjectNotFound`].
    pub async fn try_new(
        catalog: Arc<dyn Catalog>,
        ident: TableIdent,
        storage: Option<S3SourceStorageProfile>,
    ) -> Result<Self> {
        let table = catalog.load_table(&ident).await.map_err(|source| {
            iceberg_error(LOAD_OPERATION, "failed to load the Iceberg table", source).with_fact("table", &ident)
        })?;
        Self::from_loaded(table, storage)
    }

    /// Validates an already loaded Iceberg `table` against `storage` and wraps
    /// it as a provider.
    pub(crate) fn from_loaded(table: Table, storage: Option<S3SourceStorageProfile>) -> Result<Self> {
        if let Some(storage) = &storage
            && let Some(property) = mismatched_property(table.file_io().config().props(), storage)
        {
            return Err(unsupported(
                UnsupportedReason::StoragePropertiesMismatch,
                table.identifier(),
                table.metadata().current_snapshot_id(),
                format!("the Iceberg table's FileIO property `{property}` differs from the server's [s3] storage"),
            )
            .with_fact("file_io_property", property));
        }
        let schema = table_arrow_schema(table.metadata().current_schema())?;
        Ok(Self { table, schema, in_flight_footers: Arc::new(InFlightFooters::default()) })
    }

    /// Whether `loaded` carries the same metadata location, table metadata and
    /// FileIO properties as this provider, so its manifest cache stays valid.
    pub(crate) fn matches_loaded(&self, loaded: &Table) -> bool {
        self.table.metadata_location() == loaded.metadata_location()
            && self.table.metadata() == loaded.metadata()
            && self.table.file_io().config().props() == loaded.file_io().config().props()
    }

    /// The table identifier in its catalog.
    pub fn ident(&self) -> &TableIdent {
        self.table.identifier()
    }

    async fn scan_plan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let metadata = self.table.metadata();
        let projected_schema = match projection {
            Some(indices) => Arc::new(self.schema.project(indices)?),
            None => Arc::clone(&self.schema),
        };
        let Some(snapshot_id) = metadata.current_snapshot_id() else {
            return Ok(Arc::new(EmptyExec::new(projected_schema)));
        };

        let scan = self.table.scan();
        let mut scan = match projection {
            Some(indices) => scan.select(indices.iter().map(|index| self.schema.field(*index).name().clone())),
            None => scan.select_all(),
        };
        if let Some(predicate) = filters_to_predicate(filters, metadata.current_schema()) {
            scan = scan.with_filter(predicate);
        }
        let plan_error = |source| iceberg_error(SCAN_OPERATION, "failed to plan the Iceberg scan", source);
        let mut tasks = scan
            .build()
            .map_err(plan_error)?
            .plan_files()
            .await
            .map_err(plan_error)?
            .try_collect::<Vec<_>>()
            .await
            .map_err(plan_error)?;
        // `plan_files` yields tasks in the order its concurrent manifest reads
        // finish. Path order gives every planning pass of a snapshot the same
        // file order and the same order of layouts under the union.
        tasks.sort_unstable_by(|left, right| left.data_file_path().cmp(right.data_file_path()));

        let context = ScanContext {
            ident: self.ident(),
            snapshot_id,
            last_column_id: metadata.last_column_id(),
            in_flight_footers: &self.in_flight_footers,
        };
        let mut store_url = None;
        let mut located = Vec::with_capacity(tasks.len());
        for task in tasks {
            let (url, path) = context.check_task(&task)?;
            match &store_url {
                None => store_url = Some(url),
                Some(first) if *first != url => {
                    return Err(context
                        .rejection(
                            UnsupportedReason::MultipleBuckets,
                            "the snapshot's data files are in more than one bucket",
                        )
                        .into());
                },
                Some(_) => {},
            }
            located.push((task, path));
        }
        let Some(store_url) = store_url else {
            return Ok(Arc::new(EmptyExec::new(projected_schema)));
        };

        let runtime_env = state.runtime_env();
        let store = runtime_env.object_store(&store_url)?;
        let metadata_cache = runtime_env.cache_manager.get_file_metadata_cache();
        let metadata_size_hint = state.table_options().parquet.global.metadata_size_hint;
        let collect_statistics = state.config().collect_statistics();
        let equality = EqualityDeletes::plan(&context, metadata, &located, &self.schema, &projected_schema)?;
        let located = {
            let deletes = deletes::load(&store, &located)
                .await?
                .into_iter()
                .map(|(path, bitmap)| (path, Arc::new(bitmap)))
                .collect::<HashMap<_, _>>();
            located
                .into_iter()
                .map(|(task, path)| {
                    let positions = deletes.get(task.data_file_path()).cloned();
                    (task, path, positions)
                })
                .collect::<Vec<_>>()
        };
        // Equality keys the query does not project are read and dropped after
        // the anti-joins, which also need each file's sequence and scope.
        let scan_schema = equality.as_ref().map_or_else(|| Arc::clone(&projected_schema), EqualityDeletes::data_schema);
        let read_fields =
            equality.as_ref().map_or_else(|| projected_schema.fields().clone(), EqualityDeletes::read_fields);
        let file_count = located.len();
        let files = stream::iter(located.into_iter().enumerate())
            .map(|(ordinal, (task, path, positions))| {
                let store = Arc::clone(&store);
                let store_url = &store_url;
                let metadata_cache = Arc::clone(&metadata_cache);
                let context = &context;
                let read_fields = &read_fields;
                let equality = equality.as_ref();
                async move {
                    let mut scan = context
                        .partitioned_file(
                            &store,
                            store_url,
                            metadata_cache,
                            metadata_size_hint,
                            collect_statistics,
                            &task,
                            path,
                            read_fields,
                            positions,
                        )
                        .await?;
                    if let Some(equality) = equality {
                        equality.add_data_constants(task.data_file_path(), &mut scan.binding, &mut scan.file);
                    }
                    if scan.excluded.is_some() {
                        let bound = u32::try_from(ordinal)
                            .is_ok_and(|ordinal| deletes::add_row_identity(&mut scan.binding, &mut scan.file, ordinal));
                        if !bound {
                            return Err(context
                                .rejection(
                                    UnsupportedReason::DeleteFiles,
                                    "the scan cannot bind the hidden row identity of a file with position deletes",
                                )
                                .with_fact("path", task.data_file_path())
                                .into());
                        }
                    }
                    Ok((ordinal, scan))
                }
            })
            .buffered(FOOTER_FETCH_CONCURRENCY);
        // A scan limit below the anti-joins could stop at deleted rows.
        let scan_limit = if equality.is_some() { None } else { limit };
        let data = union_scan(state, &store_url, files, file_count, &scan_schema, scan_limit).await?;
        match equality {
            None => Ok(data),
            Some(equality) => {
                let inputs = equality::DeleteInputs {
                    state,
                    context: &context,
                    store: &store,
                    store_url: &store_url,
                    metadata_cache: &metadata_cache,
                    metadata_size_hint,
                };
                equality.apply(&inputs, data, &projected_schema).await
            },
        }
    }
}

/// One data file of the scan: its physical Parquet fields, column binding,
/// DataFusion file and the rows its position deletes remove.
struct ScanFile {
    physical: Fields,
    binding: BoundProjection,
    file: PartitionedFile,
    excluded: Option<ExcludedRows>,
}

/// Scans `files` as one `ParquetSource` per physical layout and column
/// binding, under a union when there is more than one layout. Files with
/// position deletes bind two more hidden columns, so they form layouts of
/// their own and files without deletes keep the plain scan.
async fn union_scan(
    state: &dyn Session,
    store_url: &ObjectStoreUrl,
    files: impl Stream<Item = DataFusionResult<(usize, ScanFile)>>,
    file_count: usize,
    schema: &ArrowSchemaRef,
    limit: Option<usize>,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    let mut files = pin!(files);
    let mut layouts = HashMap::new();
    let mut groups = Vec::new();
    let mut excluded = vec![None; file_count];
    while let Some((ordinal, scan)) = files.try_next().await? {
        let key = (scan.physical, scan.binding.indices.clone(), scan.binding.schema.table_partition_cols().clone());
        let index = *layouts.entry(key).or_insert_with(|| {
            groups.push((scan.binding, Vec::new()));
            groups.len() - 1
        });
        groups[index].1.push(scan.file);
        excluded[ordinal] = scan.excluded;
    }
    let excluded: Arc<[Option<ExcludedRows>]> = excluded.into();
    let mut inputs = Vec::with_capacity(groups.len());
    for (binding, files) in groups {
        inputs.push(parquet_scan(state, store_url.clone(), binding, files, schema, limit, &excluded).await?);
    }
    UnionExec::try_new(inputs)
}

async fn parquet_scan(
    state: &dyn Session,
    store_url: ObjectStoreUrl,
    binding: BoundProjection,
    files: Vec<PartitionedFile>,
    projected_schema: &ArrowSchemaRef,
    limit: Option<usize>,
    excluded: &Arc<[Option<ExcludedRows>]>,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    // Only files with position deletes bind a virtual column: the row number
    // the filter above the scan reads. A limit must wait for that filter.
    let has_row_identity = !binding.schema.virtual_columns().is_empty();
    let limit = if has_row_identity { None } else { limit };
    let format = ParquetFormat::default().with_options(state.table_options().parquet.clone());
    // Statistics are merged per file group and for the whole scan, as
    // `ListingTable` reports them, so join planning sees the same figures for
    // an Iceberg table as for a listing of its files.
    let file_groups = FileGroup::new(files)
        .split_files(state.config().target_partitions().max(1))
        .into_iter()
        .map(|group| {
            let statistics = Statistics::try_merge_iter(
                group.iter().filter_map(|file| file.statistics.as_deref()),
                binding.schema.table_schema(),
            )?;
            Ok(group.with_statistics(Arc::new(statistics)))
        })
        .collect::<DataFusionResult<Vec<_>>>()?;
    let statistics = Statistics::try_merge_iter(
        file_groups.iter().filter_map(|group| group.file_statistics(None)),
        binding.schema.table_schema(),
    )?;
    let source = format.file_source(binding.schema);
    let config = FileScanConfigBuilder::new(store_url, source)
        .with_file_groups(file_groups)
        .with_statistics(statistics)
        .with_projection_indices(Some(binding.indices))?
        .with_limit(limit)
        .build();
    let mut input = format.create_physical_plan(state, config).await?;
    if has_row_identity {
        input = deletes::filter_excluded_rows(input, Arc::clone(excluded))?;
    }
    let schema = input.schema();
    if &schema != projected_schema {
        let aliases = projected_schema.fields().iter().enumerate().map(|(index, field)| {
            let column: Arc<dyn PhysicalExpr> = Arc::new(Column::new(schema.field(index).name(), index));
            let expr = if schema.field(index).data_type() == field.data_type() {
                column
            } else {
                Arc::new(CastExpr::new(column, field.data_type().clone(), None))
            };
            (expr, field.name().clone())
        });
        input = Arc::new(ProjectionExec::try_new(aliases, input)?);
    }
    Ok(input)
}

struct ScanContext<'a> {
    last_column_id: i32,
    ident: &'a TableIdent,
    snapshot_id: i64,
    in_flight_footers: &'a InFlightFooters,
}

impl ScanContext<'_> {
    fn rejection(&self, reason: UnsupportedReason, message: impl Into<String>) -> Error {
        unsupported(reason, self.ident, Some(self.snapshot_id), message)
    }

    /// Rejects a task the Parquet scan cannot read and returns the store
    /// URL and in-store path of its data file.
    fn check_task(&self, task: &FileScanTask) -> Result<(ObjectStoreUrl, ObjectPath)> {
        let location = task.data_file_path();
        let file_rejection = |reason, message: &str| self.rejection(reason, message).with_fact("path", location);
        let data = split_location(location).ok_or_else(|| {
            file_rejection(
                UnsupportedReason::UnsupportedLocationScheme,
                "a data file of the snapshot is outside s3:// storage",
            )
        })?;
        for delete in task.deletes() {
            let supported = match (delete.file_type(), delete.file_format()) {
                (DataContentType::PositionDeletes, DataFileFormat::Parquet) => true,
                // iceberg-rust pairs a deletion vector by its referenced data
                // file and has checked that its blob coordinates and record
                // count are present.
                (DataContentType::PositionDeletes, DataFileFormat::Puffin) => {
                    delete.referenced_data_file() == Some(location)
                },
                (DataContentType::EqualityDeletes, DataFileFormat::Parquet) => {
                    delete.equality_ids().is_some_and(|ids| !ids.is_empty())
                },
                _ => false,
            };
            if !supported {
                return Err(file_rejection(
                    UnsupportedReason::DeleteFiles,
                    "the snapshot requires an unsupported delete file",
                )
                .with_fact("delete_files", task.deletes().len()));
            }
            if delete.key_metadata().is_some() {
                return Err(file_rejection(UnsupportedReason::EncryptedFile, "a delete file is encrypted"));
            }
            let (url, _) = split_location(delete.file_path()).ok_or_else(|| {
                file_rejection(
                    UnsupportedReason::UnsupportedLocationScheme,
                    "a delete file uses an unsupported location",
                )
            })?;
            if data.0 != url {
                return Err(file_rejection(
                    UnsupportedReason::MultipleBuckets,
                    "a delete file is outside the data bucket",
                ));
            }
        }
        if task.data_file_format() != DataFileFormat::Parquet {
            return Err(file_rejection(
                UnsupportedReason::NonParquetFile,
                "a data file of the snapshot is not Parquet",
            )
            .with_fact("file_format", task.data_file_format()));
        }
        if task.key_metadata().is_some() {
            return Err(file_rejection(UnsupportedReason::EncryptedFile, "a data file of the snapshot is encrypted"));
        }
        Ok(data)
    }

    /// Reads the object metadata and footer of a task's data file, checks
    /// its column binding, and returns it as a scan file. The footer goes
    /// into the session's file metadata cache, where native lowering reads
    /// it. With `collect_statistics` the file carries the footer's column
    /// statistics; without it, only the manifest's row count.
    #[expect(clippy::too_many_arguments, reason = "one data file's scan inputs, read by a single caller")]
    async fn partitioned_file(
        &self,
        store: &Arc<dyn ObjectStore>,
        store_url: &ObjectStoreUrl,
        metadata_cache: Arc<FileMetadataCache>,
        metadata_size_hint: Option<usize>,
        collect_statistics: bool,
        task: &FileScanTask,
        path: ObjectPath,
        projected: &Fields,
        positions: Option<Arc<RoaringTreemap>>,
    ) -> DataFusionResult<ScanFile> {
        let (object, footer) = self
            .fetch_object_and_footer(
                store,
                store_url,
                metadata_cache,
                metadata_size_hint,
                task.data_file_path(),
                task.file_size_in_bytes(),
                path,
            )
            .await?;
        let file_metadata = footer.file_metadata();
        let file_schema = parquet_to_arrow_schema(file_metadata.schema_descr(), file_metadata.key_value_metadata())?;
        // An embedded Arrow schema can replace Parquet field metadata. Resolve
        // ids from the descriptor, but check types as the readers decode them.
        let physical = parquet_to_arrow_schema(file_metadata.schema_descr(), None)?;
        let binding = FileBinding {
            last_column_id: self.last_column_id,
            spec: task.partition_spec().map(AsRef::as_ref),
            partition: task.partition(),
            name_mapping: task.name_mapping().map(|mapping| mapping.fields()),
        };
        let mut bound =
            binding.bind(task.schema(), projected, physical.fields(), file_schema.fields()).map_err(|rejection| {
                let message = match rejection.reason {
                    UnsupportedReason::FieldIdMismatch => "a data file has inconsistent field ids",
                    UnsupportedReason::MissingFieldIds => {
                        "a data file without field ids lacks an unambiguous name mapping"
                    },
                    UnsupportedReason::ColumnTypeMismatch => {
                        "a data file stores a column with another type than the table schema declares"
                    },
                    UnsupportedReason::PartitionColumnAbsent => {
                        "an absent identity column has no usable partition value"
                    },
                    _ => "a data file lacks a column that requires a value",
                };
                self.rejection(rejection.reason, message)
                    .with_fact("path", task.data_file_path())
                    .with_fact("column", rejection.field)
            })?;
        let mut file =
            PartitionedFile::new_from_meta(object).with_partition_values(std::mem::take(&mut bound.constants));
        file = file.with_extension(ImmutableFile);
        let mut excluded = None;
        let statistics = if let Some(positions) = positions {
            let (plan, visible) = deletes::access_plan(&positions, &footer)?;
            if let Some(plan) = plan {
                file = file.with_extension(plan);
            }
            excluded = ExcludedRows::from_bitmap(Arc::unwrap_or_clone(positions));
            // Deleted rows may contain extrema or nulls. Only cardinality
            // is exact for a set of positions.
            row_count_statistics(Some(visible), bound.schema.file_schema())
        } else if collect_statistics {
            DFParquetMetadata::statistics_from_parquet_metadata(&footer, bound.schema.file_schema())?
        } else {
            row_count_statistics(task.record_count(), bound.schema.file_schema())
        };
        Ok(ScanFile {
            physical: file_schema.fields,
            binding: bound,
            file: file.with_statistics(Arc::new(statistics)),
            excluded,
        })
    }

    /// Resolves `(ObjectMeta, ParquetMetaData)` for an immutable Iceberg data
    /// or delete file at `location` without issuing per-file `HEAD` requests.
    ///
    /// A warm `FileMetadataCache` entry is used only when this store URL and
    /// path put it there and its size equals the manifest size, and then
    /// costs no object-store I/O. On a cold miss, concurrent scans of the same
    /// path through the same store share one suffix `GET`, whose response
    /// metadata supplies the object's true size for manifest-size validation.
    /// Every scan puts the footer into its own session metadata cache.
    #[expect(clippy::too_many_arguments, reason = "one file's fetch inputs, shared by data and delete files")]
    async fn fetch_object_and_footer(
        &self,
        store: &Arc<dyn ObjectStore>,
        store_url: &ObjectStoreUrl,
        metadata_cache: Arc<FileMetadataCache>,
        metadata_size_hint: Option<usize>,
        location: &str,
        manifest_size: u64,
        path: ObjectPath,
    ) -> DataFusionResult<(ObjectMeta, Arc<ParquetMetaData>)> {
        if let Some(hit) = cached_remote_parquet_footer(metadata_cache.as_ref(), store_url, &path, Some(manifest_size))
        {
            return Ok(hit);
        }

        let cell = self.in_flight_footers.cell(store, &path, manifest_size);
        let result = cell
            .get_or_try_init(|| async {
                let tail_bytes = metadata_size_hint
                    .map_or(DEFAULT_FOOTER_PREFETCH_BYTES, |hint| hint as u64)
                    .max(FOOTER_SIZE as u64);
                let get_result = match store
                    .get_opts(&path, GetOptions { range: Some(GetRange::Suffix(tail_bytes)), ..Default::default() })
                    .await
                {
                    Ok(result) => result,
                    Err(error) => {
                        // A 0-byte object rejects suffix range requests with a range error;
                        // check its real size on this error path so manifest mismatches still
                        // report `SourceDependencyFailure` with both sizes.
                        if let Ok(head) = store.head(&path).await
                            && head.size != manifest_size
                        {
                            return Err(self.file_size_mismatch_error(location, manifest_size, head.size));
                        }
                        return Err(DataFusionError::ObjectStore(Box::new(error)));
                    },
                };
                let object = get_result.meta.clone();
                if object.size != manifest_size {
                    return Err(self.file_size_mismatch_error(location, manifest_size, object.size));
                }
                let range = get_result.range.clone();
                let bytes = get_result.bytes().await.map_err(|error| DataFusionError::ObjectStore(Box::new(error)))?;

                let mut decoder = ParquetMetaDataPushDecoder::try_new(object.size)
                    .map_err(DataFusionError::from)?
                    .with_page_index_policy(PageIndexPolicy::Optional);
                decoder.push_ranges(vec![range], vec![bytes]).map_err(DataFusionError::from)?;
                let footer = loop {
                    match decoder.try_decode().map_err(DataFusionError::from)? {
                        DecodeResult::Data(footer) => break Arc::new(footer),
                        DecodeResult::NeedsData(ranges) => {
                            let buffers = store
                                .get_ranges(&path, &ranges)
                                .await
                                .map_err(|error| DataFusionError::ObjectStore(Box::new(error)))?;
                            decoder.push_ranges(ranges, buffers).map_err(DataFusionError::from)?;
                        },
                        DecodeResult::Finished => {
                            return Err(DataFusionError::Internal(
                                "Parquet metadata decoder finished without producing metadata".to_string(),
                            ));
                        },
                    }
                };
                Ok((object, footer))
            })
            .await?;
        let (object, footer) = (result.0.clone(), Arc::clone(&result.1));
        // A scan that joined another scan's fetch may plan against another
        // session cache, which native lowering reads, so each scan puts the
        // footer into its own.
        if cached_remote_parquet_footer(metadata_cache.as_ref(), store_url, &path, Some(manifest_size)).is_none() {
            cache_remote_parquet_footer(metadata_cache.as_ref(), store_url, object.clone(), Arc::clone(&footer));
        }
        Ok((object, footer))
    }

    fn file_size_mismatch_error(&self, location: &str, manifest_size: u64, object_size: u64) -> DataFusionError {
        Error::new(
            ErrorCode::SourceDependencyFailure,
            SCAN_OPERATION,
            "a file's size differs from the size its Iceberg manifest records",
        )
        .with_fact("table", self.ident)
        .with_fact("snapshot_id", self.snapshot_id)
        .with_fact("path", location)
        .with_fact("object_size", object_size)
        .with_fact("manifest_size", manifest_size)
        .into()
    }
}

/// Statistics when only the visible row count is known.
fn row_count_statistics(record_count: Option<u64>, table_schema: &ArrowSchemaRef) -> Statistics {
    let num_rows = record_count.and_then(|rows| usize::try_from(rows).ok()).map_or(Precision::Absent, Precision::Exact);
    Statistics { num_rows, ..Statistics::new_unknown(table_schema) }
}

/// The object store URL and in-store path of a data file location.
///
/// Iceberg's FileIO treats `s3a://` and `s3n://` as `s3://`; the native
/// reader accepts only `s3://`, so the URL is rewritten. `file://` serves
/// local warehouses, as does `file:/path`, the form Hadoop and Spark write.
fn split_location(location: &str) -> Option<(ObjectStoreUrl, ObjectPath)> {
    let (scheme, rest) = location
        .split_once("://")
        .or_else(|| Some(("file", location.strip_prefix("file:").filter(|path| path.starts_with('/'))?)))?;
    let (url, key) = match scheme {
        "s3" | "s3a" | "s3n" => {
            let (bucket, key) = rest.split_once('/')?;
            if bucket.is_empty() {
                return None;
            }
            (ObjectStoreUrl::parse(format!("s3://{bucket}")).ok()?, key)
        },
        "file" => (ObjectStoreUrl::local_filesystem(), rest),
        _ => return None,
    };
    let path = ObjectPath::parse(key.trim_start_matches('/')).ok()?;
    Some((url, path))
}

#[async_trait]
impl TableProvider for IcebergTableProvider {
    fn schema(&self) -> ArrowSchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(&self, filters: &[&Expr]) -> DataFusionResult<Vec<TableProviderFilterPushDown>> {
        Ok(vec![TableProviderFilterPushDown::Inexact; filters.len()])
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&[usize]>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        self.scan_plan(state, projection, filters, limit).await
    }
}

#[cfg(test)]
mod tests {
    use datafusion::execution::object_store::ObjectStoreUrl;

    use super::split_location;

    #[test]
    fn s3_family_locations_share_the_s3_bucket_url_and_other_schemes_are_refused() {
        for scheme in ["s3", "s3a", "s3n"] {
            let (url, path) = split_location(&format!("{scheme}://bucket/warehouse/a.parquet")).unwrap();
            assert_eq!(url, ObjectStoreUrl::parse("s3://bucket").unwrap());
            assert_eq!(path.as_ref(), "warehouse/a.parquet");
        }
        for location in ["file:///tmp/warehouse/a.parquet", "file:/tmp/warehouse/a.parquet"] {
            let (url, path) = split_location(location).unwrap();
            assert_eq!(url, ObjectStoreUrl::local_filesystem());
            assert_eq!(path.as_ref(), "tmp/warehouse/a.parquet");
        }
        for location in [
            "gs://bucket/a.parquet",
            "s3:///a.parquet",
            "/tmp/a.parquet",
            "abfss://c@a/x.parquet",
            "file:tmp/a.parquet",
        ] {
            assert!(split_location(location).is_none(), "{location}");
        }
    }
}
