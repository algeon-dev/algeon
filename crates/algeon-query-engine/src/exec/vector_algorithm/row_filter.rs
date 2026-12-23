//! Restriction of an index search to the dataset rows that pass a predicate.
//!
//! The filter relation holds the predicate value of every indexed row, in
//! index order. A column that is null exactly where the predicate is not true
//! serves both uses: its validity mask is the cuVS bitset, and its running
//! count numbers the kept rows.

use cudf::{
    Exec, Series, TypeId,
    ops::{col, lit, lit_null, when},
};
use cuvs::{CuvsResources, RowFilter};
use query_planning::plan::VectorRowFilter;
use query_runtime::metrics::VectorRowFilterCounts;

use super::enabled::{EXECUTE_OPERATION, NATIVE_OPERATION};
use crate::exec::{
    ExecutionContext, GpuDataFrame, NodeId, QueryError, QueryErrorCode, Result, cudf_interop_query_error,
    cudf_query_error, cuvs_query_error,
    dense_relation::{DenseRelationInputs, VECTOR_OPERATIONS, relation_input_for},
};

const ROW_FILTER_OPERATION: &str = "query_engine.vector_algorithm.row_filter";

/// The dataset rows that a search may return.
pub(super) struct KeptRows {
    /// One for a kept row, null for any other row.
    kept: Series,
}

impl KeptRows {
    pub(super) fn from_input(
        context: &ExecutionContext,
        inputs: DenseRelationInputs<'_>,
        node_id: NodeId,
        row_filter: &VectorRowFilter,
    ) -> Result<Self> {
        let relation = relation_input_for(&VECTOR_OPERATIONS, inputs, row_filter.input, node_id, "row_filter")?;
        Self::evaluate(context, relation.frame(), &row_filter.column)
            .map_err(|error| error.with_fact("node_id", node_id))
    }

    pub(super) fn evaluate(context: &ExecutionContext, frame: &cudf::DataFrame, column: &str) -> Result<Self> {
        let runtime = context.runtime()?;
        let kept = when(col(column))
            .then(lit(1_i32))
            .otherwise(lit_null(TypeId::Int32))
            .eval_in(frame, runtime.exec())
            .map_err(|error| {
                cudf_query_error(ROW_FILTER_OPERATION, "failed to evaluate the kept dataset rows", error)
            })?;
        Ok(Self { kept })
    }

    pub(super) fn rows(&self) -> usize {
        self.kept.len()
    }

    pub(super) fn count(&self) -> usize {
        self.kept.len() - self.kept.null_count()
    }

    pub(super) fn counts(&self) -> VectorRowFilterCounts {
        VectorRowFilterCounts { matching_rows: self.count() as u64, dataset_rows: self.rows() as u64 }
    }

    /// The filter must decide every row of the dataset that `rows` counts.
    pub(super) fn require_rows(&self, rows: usize) -> Result<()> {
        if self.rows() != rows {
            return Err(QueryError::new(
                QueryErrorCode::InternalInvariantViolation,
                EXECUTE_OPERATION,
                "a row filter does not have one row per dataset row",
            )
            .with_fact("filter_rows", self.rows())
            .with_fact("dataset_rows", rows)
            .with_fact("reason", "row_filter_row_count_mismatch"));
        }
        Ok(())
    }

    /// Runs `search` with the filter, or without one when every row is kept.
    pub(super) fn with_filter<T>(
        &self,
        resources: &CuvsResources,
        search: impl FnOnce(Option<&RowFilter<'_>>) -> Result<T>,
    ) -> Result<T> {
        if self.count() == self.rows() {
            return search(None);
        }
        let export = self.kept.try_prepare_device_column_export().map_err(|error| {
            cudf_interop_query_error(
                ROW_FILTER_OPERATION,
                "failed to prepare the row filter for cuVS",
                format!("{:?}", error.kind()),
                error,
            )
        })?;
        let lease = resources
            .activate_row_filter(&export)
            .map_err(|error| cuvs_query_error(NATIVE_OPERATION, "failed to activate the row filter", error))?;
        let result = search(Some(lease.filter()));
        let message = "failed to complete the row filter read lifetime";
        let completion = lease
            .complete()
            .map_err(|error| cuvs_query_error(ROW_FILTER_OPERATION, message, error))
            .and_then(|mut completion| {
                completion.synchronize().map_err(|error| {
                    cudf_interop_query_error(ROW_FILTER_OPERATION, message, format!("{:?}", error.kind()), error)
                })
            });
        result.and_then(|value| completion.map(|()| value))
    }

    /// Position of each kept row among the kept rows; null for the other rows.
    pub(super) fn kept_ordinals(&self, execution: Exec<'_>) -> Result<Series> {
        self.kept
            .on(execution)
            .cumsum()
            .and_then(|count| count.on(execution).sub_scalar(1_i32))
            .map_err(|error| cudf_query_error(ROW_FILTER_OPERATION, "failed to number the kept dataset rows", error))
    }

    /// The rows of `dataset` that this filter keeps, in dataset order.
    pub(super) fn select(&self, context: &ExecutionContext, dataset: &GpuDataFrame) -> Result<GpuDataFrame> {
        self.require_rows(dataset.num_rows())?;
        let runtime = context.runtime()?;
        self.kept
            .on(runtime.exec())
            .eq_scalar(1_i32)
            .and_then(|kept| dataset.frame().on(runtime.exec()).filter(&kept))
            .map(GpuDataFrame::new)
            .map_err(|error| cudf_query_error(ROW_FILTER_OPERATION, "failed to select the kept dataset rows", error))
    }
}
