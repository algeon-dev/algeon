//! Resolve only the position deletes paired with a data file by Iceberg.
//! Equality deletes are joined during execution; see `equality`.
//! A shared delete file is streamed once per scan, before any data is exposed.
//! A deletion vector is one blob of a Puffin file, read by its manifest
//! coordinates, and yields the same file positions as a Parquet delete file.
//! Positions are collected into one 64-bit Roaring bitmap per data file and
//! stay compressed through planning and execution.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use algeon::{
    error::{Error, ErrorCode, QueryFailure, Result},
    native_exec::{ExcludedRows, ExcludedRowsExpr},
};
use arrow::{
    array::{Array, DictionaryArray, Int64Array, StringArray},
    datatypes::{DataType, Field, Int32Type, Schema},
};
use datafusion::{
    common::{DataFusionError, Result as DataFusionResult, ScalarValue},
    datasource::{
        listing::PartitionedFile,
        physical_plan::parquet::{
            DefaultParquetFileReaderFactory, ParquetAccessPlan, ParquetFileReaderFactory, RowGroupAccess,
        },
        table_schema::TableSchema,
    },
    object_store::{ObjectMeta, ObjectStore, ObjectStoreExt, path::Path as ObjectPath},
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{ExecutionPlan, filter::FilterExecBuilder, metrics::ExecutionPlanMetricsSet},
};
use futures::{TryStreamExt, future::Either};
use iceberg::{
    delete_vector::DeleteVector,
    scan::{FileScanTask, FileScanTaskDeleteFile},
    spec::{DataContentType, DataFileFormat},
};
use parquet::{
    arrow::{
        ParquetRecordBatchStreamBuilder, ProjectionMask, RowNumber,
        arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions},
        async_reader::AsyncFileReader,
    },
    file::metadata::{ColumnChunkMetaData, ParquetMetaData},
};
use roaring::RoaringTreemap;
use tokio::task::{JoinSet, consume_budget};

use super::{FOOTER_FETCH_CONCURRENCY, split_location};
use crate::{binding::BoundProjection, error::SCAN_OPERATION};

fn read_error() -> Error {
    // Foreign errors can carry object locations and signed request details.
    Error::new(ErrorCode::SourceDependencyFailure, SCAN_OPERATION, "failed to read Iceberg position deletes")
}

fn storage_error(error: impl Into<DataFusionError>) -> Error {
    let code = QueryFailure::from(error.into()).code();
    if code == ErrorCode::Internal {
        return read_error();
    }
    Error::new(code, SCAN_OPERATION, "failed to read Iceberg position deletes")
}

pub(super) async fn load(
    store: &Arc<dyn ObjectStore>,
    tasks: &[(FileScanTask, ObjectPath)],
) -> Result<HashMap<String, RoaringTreemap>> {
    let mut inputs = HashMap::new();
    // One deletion vector per data file and blob, even if Iceberg plans the
    // data file in more than one task.
    let mut vectors = HashMap::new();
    for (task, _) in tasks {
        for delete in task.deletes() {
            if delete.file_type() == DataContentType::EqualityDeletes {
                continue;
            }
            if delete.file_format() == DataFileFormat::Puffin {
                vectors.insert((task.data_file_path(), delete.file_path(), delete.content_offset()), delete);
                continue;
            }
            let (_, targets) = inputs.entry(delete.file_path()).or_insert_with(|| (delete, HashSet::new()));
            targets.insert(task.data_file_path());
        }
    }
    // Blobs of one Puffin file share a single object-size check.
    let mut puffins = HashMap::<&str, Vec<_>>::new();
    for ((target, puffin, _), delete) in vectors {
        puffins.entry(puffin).or_default().push((target, delete));
    }
    // Delete objects are independent requests, and decoding a large one is
    // CPU work of its own. Each read runs as a task on the planning runtime,
    // as iceberg-rust's `plan_files` runs its manifest work, so the reads
    // decode in parallel. Dropping the set aborts the reads of a cancelled
    // scan. Each read collects its own bitmaps, merged by union in any order.
    let parquet = inputs.into_values().map(|(delete, targets)| {
        let (store, delete) = (Arc::clone(store), delete.clone());
        let targets = targets.into_iter().map(str::to_owned).collect::<HashSet<_>>();
        Either::Left(async move {
            let mut positions = HashMap::new();
            let targets = targets.iter().map(String::as_str).collect();
            read_file(&store, &delete, &targets, &mut positions).await?;
            Ok::<_, Error>(positions)
        })
    });
    let puffin = puffins.into_values().map(|blobs| {
        let store = Arc::clone(store);
        let blobs = blobs.into_iter().map(|(target, delete)| (target.to_owned(), delete.clone())).collect::<Vec<_>>();
        Either::Right(async move {
            let mut positions = HashMap::new();
            let size = object_meta(&store, &blobs[0].1).await?.size;
            for (target, delete) in &blobs {
                if delete.file_size_in_bytes().is_some_and(|expected| expected != size) {
                    return Err(read_error());
                }
                read_vector(&store, delete, size, target, &mut positions).await?;
            }
            Ok(positions)
        })
    });
    let mut reads = parquet.chain(puffin);
    let mut running = JoinSet::new();
    let mut merged = HashMap::<String, RoaringTreemap>::new();
    loop {
        while running.len() < FOOTER_FETCH_CONCURRENCY
            && let Some(read) = reads.next()
        {
            running.spawn(read);
        }
        let Some(read) = running.join_next().await else {
            return Ok(merged);
        };
        // A panic in a read stays a panic; a read cancelled by runtime
        // shutdown fails the scan.
        let read = read.map_err(|error| match error.try_into_panic() {
            Ok(panic) => std::panic::resume_unwind(panic),
            Err(_) => read_error(),
        })?;
        for (target, bitmap) in read? {
            *merged.entry(target).or_default() |= bitmap;
        }
    }
}

/// The object metadata of `delete`, whose size must equal the manifest size.
async fn object_meta(store: &Arc<dyn ObjectStore>, delete: &FileScanTaskDeleteFile) -> Result<ObjectMeta> {
    let (_, path) = split_location(delete.file_path()).ok_or_else(read_error)?;
    let object = store.head(&path).await.map_err(storage_error)?;
    if delete.file_size_in_bytes().is_some_and(|size| size != object.size) {
        return Err(read_error());
    }
    Ok(object)
}

/// Reads one deletion vector blob of a Puffin file of `size` bytes.
/// `DeleteVector::deserialize` checks the length prefix, magic, CRC and
/// Roaring layout, including key order; the bitmap cardinality must equal
/// the manifest record count. Positions past the data file's end fail later,
/// against its footer.
async fn read_vector(
    store: &Arc<dyn ObjectStore>,
    delete: &FileScanTaskDeleteFile,
    size: u64,
    target: &str,
    positions: &mut HashMap<String, RoaringTreemap>,
) -> Result<()> {
    let (_, path) = split_location(delete.file_path()).ok_or_else(read_error)?;
    let (Some(offset), Some(length)) = (delete.content_offset(), delete.content_size_in_bytes()) else {
        return Err(read_error());
    };
    let end = offset.checked_add(length).filter(|&end| end <= size).ok_or_else(read_error)?;
    let blob = store.get_range(&path, offset..end).await.map_err(storage_error)?;
    let vector = DeleteVector::deserialize(&blob).map_err(|_| read_error())?;
    if delete.record_count() != Some(vector.len()) {
        return Err(read_error());
    }
    // `DeleteVector` keeps its bitmap private and yields only positions. The
    // validated vector between the 4-byte length and magic and the 4-byte
    // CRC is the portable Roaring64 layout, so decoding it again yields the
    // bitmap without visiting every position.
    let vector = blob.get(8..blob.len().saturating_sub(4)).ok_or_else(read_error)?;
    let bitmap = RoaringTreemap::deserialize_from(vector).map_err(|_| read_error())?;
    *positions.entry(target.to_owned()).or_default() |= bitmap;
    Ok(())
}

async fn read_file(
    store: &Arc<dyn ObjectStore>,
    delete: &FileScanTaskDeleteFile,
    targets: &HashSet<&str>,
    positions: &mut HashMap<String, RoaringTreemap>,
) -> Result<()> {
    let object = object_meta(store, delete).await?;
    let factory = DefaultParquetFileReaderFactory::new(Arc::clone(store));
    let open = || -> Result<Box<dyn AsyncFileReader>> {
        let reader = factory
            .create_reader(0, PartitionedFile::new_from_meta(object.clone()), None, &ExecutionPlanMetricsSet::new())
            .map_err(storage_error)?;
        Ok(reader)
    };
    let metadata =
        ArrowReaderMetadata::load_async(&mut open()?, ArrowReaderOptions::new()).await.map_err(storage_error)?;
    let descriptor = metadata.parquet_schema();
    let fields = descriptor.root_schema().get_fields();
    // Iceberg reserves these two field IDs. Optional deleted row payloads
    // can be nested and need not be decoded.
    for (index, id) in [2_147_483_546, 2_147_483_545].into_iter().enumerate() {
        let info = fields.get(index).ok_or_else(read_error)?.get_basic_info();
        if !info.has_id() || info.id() != id {
            return Err(read_error());
        }
    }
    let rows = u64::try_from(metadata.metadata().file_metadata().num_rows()).map_err(|_| read_error())?;
    if delete.record_count().is_some_and(|count| count != rows) {
        return Err(read_error());
    }
    // Writers sort deletes by path, so most row groups name one data file,
    // which their exact footer bounds show. Such a group is skipped when no
    // scanned file is its target and otherwise decodes `pos` only.
    let mut single = HashMap::<&str, Vec<usize>>::new();
    let mut mixed = Vec::new();
    for (index, group) in metadata.metadata().row_groups().iter().enumerate() {
        match single_path(group.column(0)) {
            Some(path) => {
                if let Some(&target) = targets.get(path) {
                    single.entry(target).or_default().push(index);
                }
            },
            None => mixed.push(index),
        }
    }
    for (target, groups) in single {
        let bitmap = positions.entry(target.to_owned()).or_default();
        let builder = ParquetRecordBatchStreamBuilder::new_with_metadata(open()?, metadata.clone());
        let projection = ProjectionMask::roots(builder.parquet_schema(), [1]);
        let mut stream =
            builder.with_projection(projection).with_row_groups(groups).build().map_err(|_| read_error())?;
        while let Some(batch) = stream.try_next().await.map_err(storage_error)? {
            yield_after_batch().await;
            let offsets = batch.column(0).as_any().downcast_ref::<Int64Array>().ok_or_else(read_error)?;
            if offsets.null_count() > 0 {
                return Err(read_error());
            }
            add_positions(bitmap, offsets.values())?;
        }
    }
    if mixed.is_empty() {
        return Ok(());
    }
    // Paths repeat for every deleted row. Decoded as a dictionary, each
    // distinct path is looked up once per batch and rows map through keys.
    let mut fields = metadata.schema().fields().to_vec();
    let path = Arc::clone(&fields[0]);
    let dictionary = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    fields[0] = Arc::new(path.as_ref().clone().with_data_type(dictionary));
    let schema = Schema::new_with_metadata(fields, metadata.schema().metadata().clone());
    let options = ArrowReaderOptions::new().with_schema(Arc::new(schema));
    let metadata = ArrowReaderMetadata::try_new(Arc::clone(metadata.metadata()), options).map_err(|_| read_error())?;
    let builder = ParquetRecordBatchStreamBuilder::new_with_metadata(open()?, metadata);
    let projection = ProjectionMask::roots(builder.parquet_schema(), [0, 1]);
    let mut stream = builder.with_projection(projection).with_row_groups(mixed).build().map_err(|_| read_error())?;
    // Rows go to one list per target, found through each batch's dictionary.
    // A batch flushes only the lists it filled into each target's bitmap.
    let mut lists = Vec::<(&str, Vec<i64>, RoaringTreemap)>::new();
    let mut list_of = HashMap::<&str, usize>::new();
    let mut slots = Vec::new();
    let mut filled = Vec::new();
    while let Some(batch) = stream.try_next().await.map_err(storage_error)? {
        yield_after_batch().await;
        let paths = batch.column(0).as_any().downcast_ref::<DictionaryArray<Int32Type>>().ok_or_else(read_error)?;
        let values = paths.values().as_any().downcast_ref::<StringArray>().ok_or_else(read_error)?;
        let offsets = batch.column(1).as_any().downcast_ref::<Int64Array>().ok_or_else(read_error)?;
        if paths.null_count() > 0 || offsets.null_count() > 0 {
            return Err(read_error());
        }
        slots.clear();
        for value in values {
            slots.push(value.and_then(|value| targets.get(value)).map(|&target| {
                *list_of.entry(target).or_insert_with(|| {
                    lists.push((target, Vec::new(), RoaringTreemap::new()));
                    lists.len() - 1
                })
            }));
        }
        for (&key, &offset) in paths.keys().values().iter().zip(offsets.values()) {
            let slot = usize::try_from(key).ok().and_then(|key| slots.get(key)).ok_or_else(read_error)?;
            if let Some(list) = *slot {
                let pending = &mut lists[list].1;
                if pending.is_empty() {
                    filled.push(list);
                }
                pending.push(offset);
            }
        }
        for list in filled.drain(..) {
            let (_, pending, bitmap) = &mut lists[list];
            add_positions(bitmap, pending)?;
            pending.clear();
        }
    }
    for (target, _, bitmap) in lists {
        match positions.get_mut(target) {
            Some(existing) => *existing |= bitmap,
            None => {
                positions.insert(target.to_owned(), bitmap);
            },
        }
    }
    Ok(())
}

/// Lets the planning runtime run other tasks between decoded batches. A read
/// of cached or local bytes completes without waiting, so a delete file
/// would otherwise decode on one worker without returning, which delays
/// timers and other queries' tasks on that worker and lets a dropped scan's
/// read run to the end of the file.
async fn yield_after_batch() {
    consume_budget().await;
}

/// The one data file a delete row group names, when its footer bounds
/// for `file_path` are exact, equal and cover no null.
fn single_path(column: &ColumnChunkMetaData) -> Option<&str> {
    let statistics = column.statistics()?;
    if statistics.null_count_opt() != Some(0) || !statistics.min_is_exact() || !statistics.max_is_exact() {
        return None;
    }
    let min = statistics.min_bytes_opt()?;
    (Some(min) == statistics.max_bytes_opt()).then(|| std::str::from_utf8(min).ok()).flatten()
}

/// Adds `positions` of one batch to `bitmap`. Writers sort a delete file by
/// path and position, so a batch usually extends the bitmap in order and
/// appends without a search per position.
fn add_positions(bitmap: &mut RoaringTreemap, positions: &[i64]) -> Result<()> {
    if positions.iter().any(|&position| position < 0) {
        return Err(read_error());
    }
    let ascending = positions.windows(2).all(|pair| pair[0] < pair[1])
        && positions.first().is_none_or(|&first| bitmap.max().is_none_or(|max| first as u64 > max));
    if ascending {
        bitmap.append(positions.iter().map(|&position| position as u64)).map_err(|_| read_error())?;
    } else {
        bitmap.extend(positions.iter().map(|&position| position as u64));
    }
    Ok(())
}

/// Checks a data file's deleted positions against its footer and returns an
/// access plan that skips the row groups they delete entirely, when there is
/// one, with the file's visible row count.
pub(super) fn access_plan(
    positions: &RoaringTreemap,
    footer: &ParquetMetaData,
) -> Result<(Option<ParquetAccessPlan>, u64)> {
    let rows = u64::try_from(footer.file_metadata().num_rows()).map_err(|_| read_error())?;
    if positions.max().is_some_and(|max| max >= rows) {
        return Err(read_error());
    }
    let mut start = 0_u64;
    let mut access = Vec::with_capacity(footer.num_row_groups());
    for group in footer.row_groups() {
        let count = u64::try_from(group.num_rows()).map_err(|_| read_error())?;
        let end = start.checked_add(count).ok_or_else(read_error)?;
        let deleted = if count == 0 { 0 } else { positions.range_cardinality(start..end) };
        access.push(if count > 0 && deleted == count { RowGroupAccess::Skip } else { RowGroupAccess::Scan });
        start = end;
    }
    if start != rows {
        return Err(read_error());
    }
    let plan =
        access.iter().any(|access| matches!(access, RowGroupAccess::Skip)).then(|| ParquetAccessPlan::new(access));
    Ok((plan, rows - positions.len()))
}

/// Name of the hidden partition column that holds a data file's ordinal.
const FILE_ORDINAL_COLUMN: &str = "__algeon_iceberg_file";
/// Name of the hidden virtual column that holds a row's Parquet row number.
const ROW_NUMBER_COLUMN: &str = "__algeon_iceberg_row";

/// Binds the two hidden columns [`ExcludedRowsExpr`] reads after the scan's
/// other outputs: the file's `ordinal` as a constant partition value and the
/// Parquet row number as a virtual column. Returns `false`, binding nothing,
/// when a column of the binding already takes one of their names.
pub(super) fn add_row_identity(binding: &mut BoundProjection, file: &mut PartitionedFile, ordinal: u32) -> bool {
    let file_schema = Arc::clone(binding.schema.file_schema());
    let mut partitions = binding.schema.table_partition_cols().to_vec();
    if file_schema
        .fields()
        .iter()
        .chain(&partitions)
        .any(|field| field.name() == FILE_ORDINAL_COLUMN || field.name() == ROW_NUMBER_COLUMN)
    {
        return false;
    }
    binding.indices.push(file_schema.fields().len() + partitions.len());
    partitions.push(Arc::new(Field::new(FILE_ORDINAL_COLUMN, DataType::UInt32, false)));
    file.partition_values.push(ScalarValue::UInt32(Some(ordinal)));
    binding.indices.push(file_schema.fields().len() + partitions.len());
    let row = Field::new(ROW_NUMBER_COLUMN, DataType::Int64, false).with_extension_type(RowNumber);
    binding.schema = TableSchema::builder(file_schema)
        .with_table_partition_cols(partitions)
        .with_virtual_columns(vec![Arc::new(row)])
        .build();
    true
}

/// Keeps the scan rows no file bitmap names. The scan's last two outputs are
/// the columns [`add_row_identity`] binds. The filter keeps the scan's row
/// estimate, which already counts only visible rows.
pub(super) fn filter_excluded_rows(
    scan: Arc<dyn ExecutionPlan>,
    files: Arc<[Option<ExcludedRows>]>,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    let schema = scan.schema();
    let count = schema.fields().len();
    let column = |index: usize| -> Arc<dyn PhysicalExpr> { Arc::new(Column::new(schema.field(index).name(), index)) };
    let predicate = ExcludedRowsExpr::new(column(count - 2), column(count - 1), files);
    let filter = FilterExecBuilder::new(Arc::new(predicate), scan).with_default_selectivity(100).build()?;
    Ok(Arc::new(filter))
}
