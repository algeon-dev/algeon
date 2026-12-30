//! Reads a Parquet scan that DataFusion turned back to front.
//!
//! With `datafusion.execution.parquet.enable_exact_reverse_scan`, DataFusion
//! drops the sort of a descending `ORDER BY` over a table with an ascending
//! declared order and makes the scan read its rows in reverse. The native
//! reader only reads forward. Before normalization such a scan becomes a
//! forward scan of all its rows, a sort by the reversed order that also applies
//! the limit of the scan, and a projection that drops the sort keys the scan
//! did not output. The rewritten tree exists only for lowering.

use std::sync::Arc;

use datafusion::{
    common::tree_node::{Transformed, TransformedResult, TreeNode},
    datasource::{
        physical_plan::{FileScanConfigBuilder, FileSource, ParquetSource},
        source::DataSourceExec,
    },
    error::Result as DataFusionResult,
    execution::memory_pool::{MemoryPool, UnboundedMemoryPool},
    physical_plan::{ExecutionPlan, ExecutionPlanProperties, projection::ProjectionExec, sorts::sort::SortExec},
};

use super::order_keys::{leading_columns, scan_with_order_keys};

/// Whether `source` returns the rows of each file in reverse.
///
/// `ParquetSource::reverse_rows` is private to DataFusion 56.1. A source takes a
/// memory pool only for the row group that a reversed scan buffers, so taking
/// one shows the flag. The display of the source also has it, beside the text
/// of the query's literals.
pub(crate) fn reads_rows_in_reverse(source: &ParquetSource) -> bool {
    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    source.with_memory_pool(&pool).is_some()
}

/// `plan` with a sort above a forward scan in place of every reversed scan. A
/// reversed scan that reports no order stays, and source validation rejects it.
pub(super) fn read_reversed_scans_forward(plan: Arc<dyn ExecutionPlan>) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    plan.transform_up(|node| {
        let forward = node.downcast_ref::<DataSourceExec>().map(forward_scan).transpose()?.flatten();
        Ok(forward.map_or_else(|| Transformed::no(node), Transformed::yes))
    })
    .data()
}

fn forward_scan(scan: &DataSourceExec) -> DataFusionResult<Option<Arc<dyn ExecutionPlan>>> {
    let Some((config, source)) = scan.downcast_to_file_source::<ParquetSource>() else {
        return Ok(None);
    };
    if !reads_rows_in_reverse(source) {
        return Ok(None);
    }
    // The new source has no reverse flag, but still reports the reversed order.
    let Some(widened) = scan_with_order_keys(scan)? else {
        return Ok(None);
    };
    let (Some(ordering), Some(widened)) =
        (widened.output_ordering().cloned(), widened.downcast_ref::<DataSourceExec>())
    else {
        return Ok(None);
    };
    let Some((widened, _)) = widened.downcast_to_file_source::<ParquetSource>() else {
        return Ok(None);
    };
    let forward = FileScanConfigBuilder::from(widened.clone())
        .with_output_ordering(Vec::new())
        .with_preserve_order(false)
        .with_limit(None)
        .build();
    let partitions = config.file_groups.len();
    let sort = SortExec::new(ordering, DataSourceExec::from_data_source(forward))
        .with_fetch(config.limit)
        .with_preserve_partitioning(partitions > 1);
    Ok(Some(Arc::new(ProjectionExec::try_new(leading_columns(scan.schema().as_ref()), Arc::new(sort))?)))
}
