//! A named-column wrapper around GPU columns for DataFrame operations.
//!
//! [`DataFrame`] stores columns individually as `Arc<Column>`, enabling
//! schema-only operations like rename, select, without_columns, and clone to
//! share GPU memory via reference counting. Column data is not deep-copied.

mod column_ops;
mod concat_ops;
mod context;
mod display;
mod fillna_ops;
mod gpu_record_batch;
pub(crate) mod group_keys;
mod host_frame;
mod info;
mod io;
mod join;
mod names;
mod owned;
mod partition_ops;
mod row_ops;
mod row_predicate;
mod select;
mod sort_ops;

pub use column_ops::WithColumnExpr;
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) use concat_ops::trigger_concat_by_name_missing_planned_dtype_for_test;
pub use concat_ops::{ConcatByNameOptions, SchemaAlignment};
pub use context::FrameOps;
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) use fillna_ops::trigger_dataframe_dropna_subset_count_limit_error_for_test;
pub use fillna_ops::{DropDuplicatesOptions, DropNaHow, DropNaOptions};
pub use gpu_record_batch::{
    GpuRecordBatch, HostBatchCursor, HostBatchCursorConfig, PreparedHostBatch, ValidatedFixedSizeListExport,
    ValidatedUniformListExport,
};
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) use gpu_record_batch::{
    fixed_size_list_structural_proof_build_count_for_test, reset_fixed_size_list_structural_proof_build_count_for_test,
};
pub use host_frame::{HostDataFrame, HostMoveError, HostMoveRefusal};
pub use info::{
    ColumnMemoryAccounting, ColumnMemoryIdentity, DataFrameColumnInfo, DataFrameColumnMemoryIdentity, DataFrameInfo,
    DataFrameMemoryAccounting, DataFrameMemoryIdentity, DataTypeCount, FrameColumnMemoryAlias, FrameMemoryEffect,
    InfoDetail,
};
pub use io::{
    MultiParquetReadOptions, ParquetReadOptions, ParquetSourceChunkReadOutput, ParquetSourceReadPreflight,
    ParquetWriteOptions, SourceRead, SourceReadInput,
};
pub use join::{
    DataFrameConditionalFullJoinSizeData, DataFrameCrossJoinOptions, DataFrameFilteredJoin,
    DataFrameFilteredJoinOptions, DataFrameFilteredJoinProbeState, DataFrameHashJoin, DataFrameHashJoinMaterialized,
    DataFrameHashJoinOptions, DataFrameHashJoinPairIndices, DataFrameJoinIndices, DataFrameJoinOptions,
    DataFrameJoinPairIndices, DataFrameMixedJoinOptions, DataFrameMixedJoinSizeData,
    DataFrameMixedSingleSideJoinSizeData, DataFramePredicateJoinOptions, DataFrameProjectedCrossJoinPlan,
};
pub use owned::{DataFrame, DataFrameJoinSides};
pub(crate) use owned::{derive_frame_domain_from_columns, resolve_frame_domain_from_authoritative_source};
pub use partition_ops::HashPartitionedDataFrame;
#[cfg(any(test, feature = "test-hooks"))]
pub(crate) use row_ops::{
    trigger_dataframe_row_range_end_limit_error_for_test, trigger_dataframe_row_range_overflow_error_for_test,
    trigger_dataframe_row_range_start_limit_error_for_test,
};
pub use sort_ops::DataFramePreparedSort;

pub use crate::io::parquet::ParquetDictionaryPolicy;
