//! Resolve only the position deletes paired with a data file by Iceberg.
//! A shared delete file is streamed once per scan, before any data is exposed.

use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use algeon::error::{Error, ErrorCode, QueryFailure, Result};
use arrow::array::{Array, Int64Array, StringArray};
use datafusion::{
    common::DataFusionError,
    datasource::{
        listing::PartitionedFile,
        physical_plan::parquet::{DefaultParquetFileReaderFactory, ParquetAccessPlan, ParquetFileReaderFactory},
    },
    object_store::{ObjectStore, ObjectStoreExt, path::Path as ObjectPath},
    physical_plan::metrics::ExecutionPlanMetricsSet,
};
use futures::TryStreamExt;
use iceberg::scan::{FileScanTask, FileScanTaskDeleteFile};
use parquet::{
    arrow::{
        ParquetRecordBatchStreamBuilder, ProjectionMask, arrow_reader::RowSelection, async_reader::AsyncFileReader,
    },
    file::metadata::ParquetMetaData,
};

use super::split_location;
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
    for (task, _) in tasks {
        for delete in task.deletes() {
            let (_, targets) = inputs.entry(delete.file_path()).or_insert_with(|| (delete, HashSet::new()));
            targets.insert(task.data_file_path());
        }
    }
    let mut positions = HashMap::new();
    for (delete, targets) in inputs.into_values() {
        read_file(store, delete, &targets, &mut positions).await?;
    }
    Ok(positions)
}

async fn read_file(
    store: &Arc<dyn ObjectStore>,
    delete: &FileScanTaskDeleteFile,
    targets: &HashSet<&str>,
    positions: &mut HashMap<String, Vec<usize>>,
) -> Result<()> {
    let (_, path) = split_location(delete.file_path()).ok_or_else(read_error)?;
    let object = store.head(&path).await.map_err(storage_error)?;
    if delete.file_size_in_bytes().is_some_and(|size| size != object.size) {
        return Err(read_error());
    }
    let reader: Box<dyn AsyncFileReader> = DefaultParquetFileReaderFactory::new(Arc::clone(store))
        .create_reader(0, PartitionedFile::new_from_meta(object), None, &ExecutionPlanMetricsSet::new())
        .map_err(storage_error)?;
    let builder = ParquetRecordBatchStreamBuilder::new(reader).await.map_err(storage_error)?;
    let descriptor = builder.parquet_schema();
    let fields = descriptor.root_schema().get_fields();
    // Iceberg reserves these two field IDs. Optional deleted row payloads
    // can be nested and need not be decoded.
    for (index, id) in [2_147_483_546, 2_147_483_545].into_iter().enumerate() {
        let info = fields.get(index).ok_or_else(read_error)?.get_basic_info();
        if !info.has_id() || info.id() != id {
            return Err(read_error());
        }
    }
    let projection = ProjectionMask::roots(descriptor, [0, 1]);
    let mut stream = builder.with_projection(projection).build().map_err(|_| read_error())?;
    let mut rows = 0;
    while let Some(batch) = stream.try_next().await.map_err(storage_error)? {
        rows += batch.num_rows() as u64;
        let paths = batch.column(0).as_any().downcast_ref::<StringArray>().ok_or_else(read_error)?;
        let offsets = batch.column(1).as_any().downcast_ref::<Int64Array>().ok_or_else(read_error)?;
        for (path, offset) in paths.iter().zip(offsets.iter()) {
            let path = path.ok_or_else(read_error)?;
            let offset = usize::try_from(offset.ok_or_else(read_error)?).map_err(|_| read_error())?;
            if targets.contains(path) {
                if let Some(list) = positions.get_mut(path) {
                    list.push(offset);
                } else {
                    positions.insert(path.to_owned(), vec![offset]);
                }
            }
        }
    }
    if delete.record_count().is_some_and(|count| count != rows) {
        return Err(read_error());
    }
    Ok(())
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
