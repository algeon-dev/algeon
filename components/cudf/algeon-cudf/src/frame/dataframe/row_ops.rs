use std::{ops::Range, sync::Arc};

use super::owned::DataFrame;
#[cfg(any(test, feature = "test-hooks"))]
use crate::runtime::Runtime;
use crate::{
    core::{
        column::{ColumnView, copy_view_in},
        error::Result,
        row_range,
    },
    frame::series::Series,
    internal::resolve::{missing_column_error, resolve_column_names},
    ops::{
        self, copying,
        filter::{self, MaskFilterOutput},
        lists::{self, EmptyListRows},
    },
    runtime::{execution_context::Exec, execution_domain::ExecutionDomain, execution_resolver::ResolvedExecution},
};

#[cfg(any(test, feature = "test-hooks"))]
fn range_testing_dataframe() -> Result<DataFrame> {
    let runtime = Runtime::new()?;
    let series = runtime.series(&[1i32, 2, 3])?;
    DataFrame::from_series([("x", series)])
}

#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn trigger_dataframe_row_range_start_limit_error_for_test() -> Result<DataFrame> {
    range_testing_dataframe()?.__debug_gather_range_for_test(usize::MAX, 1, "dataframe::gather_range")
}

#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn trigger_dataframe_row_range_end_limit_error_for_test() -> Result<DataFrame> {
    range_testing_dataframe()?.__debug_gather_range_for_test(i32::MAX as usize, 1, "dataframe::gather_range")
}

#[cfg(any(test, feature = "test-hooks"))]
pub(crate) fn trigger_dataframe_row_range_overflow_error_for_test() -> Result<DataFrame> {
    range_testing_dataframe()?.__debug_gather_range_for_test(i32::MAX as usize, usize::MAX, "dataframe::gather_range")
}

impl DataFrame {
    /// Gather rows using a borrowed per-operation execution override.
    pub(crate) fn gather_in_context(&self, indices: &Series, ctx: Exec<'_>) -> Result<Self> {
        let output_domain = ctx.resolve_output_domain(&self.domain)?;
        let cv = indices.view()?;
        self.gather_by_column_view_impl(&cv, output_domain, "dataframe::gather")
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn __debug_gather_in_context(&self, indices: &Series, ctx: Exec<'_>) -> Result<Self> {
        self.gather_in_context(indices, ctx)
    }

    /// Filter rows using a borrowed per-operation execution override.
    pub(crate) fn filter_in_context(&self, mask: &Series, ctx: Exec<'_>) -> Result<Self> {
        let output_domain = ctx.resolve_output_domain(&self.domain)?;
        let mask_view = self.validate_series_mask(mask)?;
        self.filter_by_mask_impl(&mask_view, output_domain, "dataframe::filter")
    }
    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn __debug_filter_in_context(&self, mask: &Series, ctx: Exec<'_>) -> Result<Self> {
        self.filter_in_context(mask, ctx)
    }

    pub(crate) fn head_in_context(&self, n: usize, ctx: Exec<'_>) -> Result<Self> {
        let total = self.num_rows();
        let take = n.min(total);
        self.gather_range_in_context(0, take, ctx, "dataframe::head")
    }

    pub(crate) fn tail_in_context(&self, n: usize, ctx: Exec<'_>) -> Result<Self> {
        let total = self.num_rows();
        let take = n.min(total);
        let start = total - take;
        self.gather_range_in_context(start, take, ctx, "dataframe::tail")
    }

    pub(crate) fn slice_in_context(&self, offset: usize, length: usize, ctx: Exec<'_>) -> Result<Self> {
        let total = self.num_rows();
        let start = offset.min(total);
        let take = length.min(total - start);
        self.gather_range_in_context(start, take, ctx, "dataframe::slice")
    }

    pub(crate) fn explode_in_context(&self, column: &str, rows: Range<usize>, ctx: Exec<'_>) -> Result<Self> {
        self.explode_rows(column, rows, EmptyListRows::None, ctx, "dataframe::explode")
    }

    pub(crate) fn explode_outer_in_context(&self, column: &str, rows: Range<usize>, ctx: Exec<'_>) -> Result<Self> {
        self.explode_rows(column, rows, EmptyListRows::Null, ctx, "dataframe::explode_outer")
    }

    fn explode_rows(
        &self,
        column: &str,
        rows: Range<usize>,
        empty_lists: EmptyListRows,
        ctx: Exec<'_>,
        operation: &'static str,
    ) -> Result<Self> {
        let output_domain = ctx.resolve_output_domain(&self.domain)?;
        let execution = ResolvedExecution::with_output_domain(output_domain, [&self.read_domain()], operation)?;
        let index = resolve_column_names(&self.columns, &[column], operation)?[0];
        let input = self.build_table_view()?;
        let table = lists::explode_impl(
            &input,
            index,
            rows,
            empty_lists,
            execution.output_domain(),
            execution.exec_options(),
            operation,
        )?;
        Self::from_table_with_names(table, self.column_names_owned())
    }

    pub(crate) fn filter_isin_in_context(&self, column: &str, values: &Series, ctx: Exec<'_>) -> Result<Self> {
        let operation = "dataframe::filter_isin";
        let output_domain = ctx.resolve_output_domain(&self.domain)?;
        self.filter_isin_with_domain(column, values, output_domain, operation)
    }

    fn filter_isin_with_domain(
        &self,
        column: &str,
        values: &Series,
        output_domain: Arc<ExecutionDomain>,
        operation: &'static str,
    ) -> Result<Self> {
        let cv = values.view()?;
        let col = self.columns.get(column).ok_or_else(|| missing_column_error(operation, column))?;
        let col_view = col.view()?;
        let execution = ResolvedExecution::with_output_domain(
            Arc::clone(&output_domain),
            [cv.execution_domain(), col_view.execution_domain()],
            operation,
        )?;
        let mask =
            ops::search::contains_impl(&cv, &col_view, execution.output_domain(), execution.exec_options(), operation)?;
        let mask_view = mask.view()?;
        self.filter_by_mask_impl(&mask_view, output_domain, operation)
    }

    fn validate_series_mask<'a>(&self, mask: &'a Series) -> Result<ColumnView<'a>> {
        let mask_view = mask.view()?;
        self.validate_mask_view(&mask_view, "dataframe::filter")?;
        Ok(mask_view)
    }

    fn validate_mask_view(&self, mask: &ColumnView<'_>, operation: &'static str) -> Result<()> {
        filter::validate_boolean_mask(mask, self.row_count, "DataFrame row count", operation)
    }
}

impl DataFrame {
    fn gather_by_column_view_impl(
        &self,
        indices: &ColumnView<'_>,
        output_domain: Arc<ExecutionDomain>,
        operation: &'static str,
    ) -> Result<Self> {
        let execution = ResolvedExecution::with_output_domain(
            Arc::clone(&output_domain),
            [&self.read_domain(), indices.execution_domain()],
            operation,
        )?;
        let output_domain = Arc::clone(execution.output_domain());

        let tv = self.build_table_view()?;
        let result_table = copying::gather_impl(
            &tv,
            indices,
            cudf_sys::CUDF_OUT_OF_BOUNDS_POLICY_NULLIFY,
            "nullify",
            &output_domain,
            execution.exec_options(),
            operation,
        )?;
        Self::from_table_with_names(result_table, self.column_names_owned())
    }

    fn filter_by_mask_impl(
        &self,
        mask: &ColumnView<'_>,
        output_domain: Arc<ExecutionDomain>,
        operation: &'static str,
    ) -> Result<Self> {
        let execution = ResolvedExecution::with_output_domain(
            Arc::clone(&output_domain),
            [&self.read_domain(), mask.execution_domain()],
            operation,
        )?;
        let output_domain = Arc::clone(execution.output_domain());

        self.validate_mask_view(mask, operation)?;
        let tv = self.build_table_view()?;
        let output = filter::apply_boolean_mask_impl(&tv, mask, &output_domain, execution.exec_options(), operation)?;
        self.with_mask_filter_output(output, &output_domain, operation)
    }

    /// The filter result as a frame in `output_domain`. When every row passed,
    /// the input columns are shared, or copied when `output_domain` has a
    /// different stream or memory resource, as `Exec` requires.
    pub(super) fn with_mask_filter_output(
        &self,
        output: MaskFilterOutput,
        output_domain: &Arc<ExecutionDomain>,
        operation: &'static str,
    ) -> Result<Self> {
        match output {
            MaskFilterOutput::AllRowsPass => self.in_domain(output_domain, operation),
            MaskFilterOutput::Filtered(table) => Self::from_table_with_names(table, self.column_names_owned()),
        }
    }

    #[cfg(any(test, feature = "test-hooks"))]
    pub(crate) fn __debug_gather_range_for_test(
        &self,
        start: usize,
        len: usize,
        operation: &'static str,
    ) -> Result<Self> {
        let output_domain = Arc::clone(&self.domain);
        self.gather_range_impl(start, len, output_domain, operation)
    }

    fn gather_range_in_context(
        &self,
        start: usize,
        len: usize,
        ctx: Exec<'_>,
        operation: &'static str,
    ) -> Result<Self> {
        let output_domain = ctx.resolve_output_domain(&self.domain)?;
        self.gather_range_impl(start, len, output_domain, operation)
    }

    fn gather_range_impl(
        &self,
        start: usize,
        len: usize,
        output_domain: Arc<ExecutionDomain>,
        operation: &'static str,
    ) -> Result<Self> {
        let (start, end) = row_range::checked_bounds_i32(start, len, operation)?;
        let execution = ResolvedExecution::with_output_domain(output_domain, [&self.read_domain()], operation)?;
        let output_domain = Arc::clone(execution.output_domain());
        let columns = self
            .columns
            .iter()
            .map(|(name, column)| {
                let view =
                    column.view()?.slice_with_exec_options(start, end - start, execution.exec_options(), operation)?;
                let copy = copy_view_in(&view, &output_domain, execution.exec_options())
                    .map_err(|error| error.reanchor(operation).with_column(name.clone()))?;
                Ok((name.clone(), Arc::new(copy)))
            })
            .collect::<Result<_>>()?;
        Ok(Self { columns, row_count: len, domain: output_domain })
    }

    pub(crate) fn empty_with_same_schema_in_domain(&self, domain: Arc<ExecutionDomain>) -> Result<Self> {
        self.gather_range_impl(0, 0, domain, "dataframe::empty_with_same_schema_in_domain")
    }
}
