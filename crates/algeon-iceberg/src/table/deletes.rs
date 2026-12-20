//! Resolve only the position deletes paired with a data file by Iceberg.
//! Equality deletes are joined during execution; see `equality`.
//! A shared delete file is streamed once per scan, before any data is exposed.
//! A deletion vector is one blob of a Puffin file, read by its manifest
//! coordinates, and yields the same file positions as a Parquet delete file.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use algeon::error::{Error, ErrorCode, QueryFailure, Result};
use arrow::{
    array::{Array, DictionaryArray, Int64Array, StringArray},
    datatypes::{DataType, Int32Type, Schema},
};
use datafusion::{
    common::DataFusionError,
    datasource::{
        listing::PartitionedFile,
        physical_plan::parquet::{DefaultParquetFileReaderFactory, ParquetAccessPlan, ParquetFileReaderFactory},
    },
    object_store::{ObjectMeta, ObjectStore, ObjectStoreExt, path::Path as ObjectPath},
    physical_plan::metrics::ExecutionPlanMetricsSet,
};
use futures::{StreamExt, TryStreamExt, future::Either, stream};
use iceberg::{
    delete_vector::DeleteVector,
    scan::{FileScanTask, FileScanTaskDeleteFile},
    spec::{DataContentType, DataFileFormat},
};
use parquet::{
    arrow::{
        ParquetRecordBatchStreamBuilder, ProjectionMask,
        arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions, RowSelection},
        async_reader::AsyncFileReader,
    },
    file::metadata::{ColumnChunkMetaData, ParquetMetaData},
};

use super::{FOOTER_FETCH_CONCURRENCY, split_location};
use crate::error::SCAN_OPERATION;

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
) -> Result<HashMap<String, Vec<usize>>> {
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
    // Delete objects are independent requests; reading them one at a time
    // costs one object-store round trip chain per file before planning ends.
    // Each read collects its own positions, merged in any order because
    // `access_plan` sorts and deduplicates them.
    let parquet = inputs.into_values().map(|(delete, targets)| {
        Either::Left(async move {
            let mut positions = HashMap::new();
            read_file(store, delete, &targets, &mut positions).await?;
            Ok::<_, Error>(positions)
        })
    });
    let puffin = puffins.into_values().map(|blobs| {
        Either::Right(async move {
            let mut positions = HashMap::new();
            let size = object_meta(store, blobs[0].1).await?.size;
            for (target, delete) in blobs {
                read_vector(store, delete, size, target, &mut positions).await?;
            }
            Ok(positions)
        })
    });
    // Collected first: a lazy iterator of closures fails the higher-ranked
    // `Send` check of the `async_trait` scan future.
    let reads = parquet.chain(puffin).collect::<Vec<_>>();
    stream::iter(reads)
        .buffer_unordered(FOOTER_FETCH_CONCURRENCY)
        .try_fold(HashMap::<String, Vec<usize>>::new(), |mut positions, read| async move {
            for (target, mut list) in read {
                positions.entry(target).or_default().append(&mut list);
            }
            Ok(positions)
        })
        .await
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
/// Roaring layout; the bitmap cardinality must equal the manifest
/// record count. Positions past the data file's end fail later, against
/// its footer.
async fn read_vector(
    store: &Arc<dyn ObjectStore>,
    delete: &FileScanTaskDeleteFile,
    size: u64,
    target: &str,
    positions: &mut HashMap<String, Vec<usize>>,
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
    let list = positions.entry(target.to_owned()).or_default();
    list.reserve(usize::try_from(vector.len()).map_err(|_| read_error())?);
    for position in vector.iter() {
        list.push(usize::try_from(position).map_err(|_| read_error())?);
    }
    Ok(())
}

async fn read_file(
    store: &Arc<dyn ObjectStore>,
    delete: &FileScanTaskDeleteFile,
    targets: &HashSet<&str>,
    positions: &mut HashMap<String, Vec<usize>>,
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
        let list = positions.entry(target.to_owned()).or_default();
        let builder = ParquetRecordBatchStreamBuilder::new_with_metadata(open()?, metadata.clone());
        let projection = ProjectionMask::roots(builder.parquet_schema(), [1]);
        let mut stream =
            builder.with_projection(projection).with_row_groups(groups).build().map_err(|_| read_error())?;
        while let Some(batch) = stream.try_next().await.map_err(storage_error)? {
            let offsets = batch.column(0).as_any().downcast_ref::<Int64Array>().ok_or_else(read_error)?;
            if offsets.null_count() > 0 {
                return Err(read_error());
            }
            list.reserve(offsets.len());
            for &offset in offsets.values() {
                list.push(usize::try_from(offset).map_err(|_| read_error())?);
            }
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
    let mut lists: Vec<Vec<usize>> = Vec::new();
    let mut list_of = HashMap::<&str, usize>::new();
    let mut slots = Vec::new();
    while let Some(batch) = stream.try_next().await.map_err(storage_error)? {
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
                    lists.push(Vec::new());
                    lists.len() - 1
                })
            }));
        }
        for (&key, &offset) in paths.keys().values().iter().zip(offsets.values()) {
            let slot = usize::try_from(key).ok().and_then(|key| slots.get(key)).ok_or_else(read_error)?;
            if let Some(list) = *slot {
                lists[list].push(usize::try_from(offset).map_err(|_| read_error())?);
            }
        }
    }
    for (target, list) in list_of {
        positions.entry(target.to_owned()).or_default().append(&mut lists[list]);
    }
    Ok(())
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

pub(super) fn access_plan(mut positions: Vec<usize>, footer: &ParquetMetaData) -> Result<(ParquetAccessPlan, u64)> {
    let rows = usize::try_from(footer.file_metadata().num_rows()).map_err(|_| read_error())?;
    positions.sort_unstable();
    positions.dedup();
    if positions.last().is_some_and(|&p| p >= rows) {
        return Err(read_error());
    }
    let visible = (rows - positions.len()) as u64;
    // Compute gaps in file coordinates before any byte-range or predicate
    // pruning. DataFusion splits the result on the original footer boundaries.
    let starts = std::iter::once(0).chain(positions.iter().map(|p| p + 1));
    let ends = positions.iter().copied().chain(std::iter::once(rows));
    let selection = RowSelection::from_consecutive_ranges(starts.zip(ends).map(|(start, end)| start..end), rows);
    let plan = ParquetAccessPlan::try_new_from_overall_row_selection(selection, footer.row_groups())
        .map_err(|_| read_error())?;
    Ok((plan, visible))
}
