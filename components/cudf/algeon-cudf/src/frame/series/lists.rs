//! `Series` list namespace for GPU operations on `LIST` columns.

use super::{context::SeriesOps, owned::Series};
use crate::{
    core::{
        column::Column,
        error::{self, Error, ErrorCode, FACT_TYPE_ID, Result},
        scalar::Scalar,
        table::TableView,
        types::{DataType, TypeId},
    },
    ops::{
        binary::{BinaryOperator, binary_operation_vv_impl},
        copying::gather_impl,
        lists,
    },
    runtime::{Exec, execution_domain::ExecutionDomain},
};

impl<'a> SeriesOps<'a> {
    /// Enter the list namespace for methods of `LIST` series.
    pub fn list(&self) -> SeriesListOps<'a> {
        SeriesListOps { series: self.series, ctx: self.ctx }
    }
}

impl Series {
    /// Element type of a `LIST` series. Host metadata; no GPU work.
    ///
    /// # Errors
    ///
    /// Fails with [`ErrorCode::IndexOutOfBounds`](crate::ErrorCode::IndexOutOfBounds)
    /// when the series is not a list.
    pub fn list_element_dtype(&self) -> Result<DataType> {
        let operation = "series::list_element_dtype";
        // The children of a list column are its offsets and its elements.
        self.column
            .view()?
            .child(1)
            .and_then(|elements| elements.data_type())
            .map_err(|error| error.reanchor(operation))
    }
}

/// List operations of one [`Series`], run where an [`Exec`] selects.
#[must_use]
pub struct SeriesListOps<'a> {
    series: &'a Series,
    ctx: Exec<'a>,
}

impl SeriesListOps<'_> {
    /// Byte count of the strings of each list of strings.
    ///
    /// Returns a non-null `INT64` Series. A null list counts the strings its
    /// offsets still span, which a gather does not copy, and an empty list
    /// counts 0.
    ///
    /// Fails with [`ErrorCode::TypeMismatch`](crate::ErrorCode::TypeMismatch)
    /// when the elements are not strings.
    ///
    /// # Cost
    /// Reads one string offset per list boundary, never the elements, so the
    /// time and the temporary allocation follow the number of lists. Allocates
    /// a new INT64 column.
    pub fn string_bytes(&self) -> Result<Series> {
        let operation = "series::list::string_bytes";
        let (output_domain, _consumer_fence) = self.series.resolve_context_output_domain(self.ctx, operation)?;
        let lists = self.series.column.view()?;
        // The children of a list column are its offsets and its elements. A view of a row range
        // keeps the children whole and carries the range in its own offset.
        let strings = lists.child(1).map_err(|error| error.reanchor(operation))?;
        let element_type = strings.data_type()?.id();
        if element_type != TypeId::String {
            return Err(Error::new_with(ErrorCode::TypeMismatch, operation, "the list elements are not strings")
                .with_fact(FACT_TYPE_ID, element_type));
        }
        let rows = error::usize_to_i32(self.series.len(), operation, "row_count")?;
        let string_count = error::usize_to_i32(strings.len()?, operation, "string_count")?;
        let int64 = DataType::new(TypeId::Int64);
        // libcudf keeps no offsets for a column without rows.
        if rows == 0 || string_count == 0 {
            let zero = Scalar::from_value_in_domain(0i64, &output_domain)?;
            return Series::from_column(Column::from_scalar(&zero, self.series.len())?);
        }
        let exec_options = output_domain.enter_execution()?;
        let options = exec_options.options();
        let list_offsets = lists.child(0)?.slice_with_exec_options(lists.offset()?, rows + 1, options, operation)?;
        let string_offsets =
            strings.child(0)?.slice_with_exec_options(strings.offset()?, string_count + 1, options, operation)?;
        let string_offsets = TableView::from_borrowed_column_views_in_domain(vec![string_offsets], None, operation)?;
        let bounds = gather_impl(
            &string_offsets,
            &list_offsets,
            cudf_sys::CUDF_OUT_OF_BOUNDS_POLICY_DONT_CHECK,
            "dont_check",
            &output_domain,
            options,
            operation,
        )?;
        let bounds = bounds.view()?;
        let bounds = bounds.column(0)?;
        let starts = bounds.slice_with_exec_options(0, rows, options, operation)?;
        let ends = bounds.slice_with_exec_options(1, rows, options, operation)?;
        let bytes =
            binary_operation_vv_impl(&ends, &starts, BinaryOperator::Sub, &int64, &output_domain, options, operation)?;
        Series::from_column(bytes)
    }

    /// Join the strings of each list with `separator` between neighbors.
    ///
    /// Null strings add neither text nor a separator. A null list, an empty
    /// list and a list of nulls give null. Fails with
    /// [`ErrorCode::SizeOverflow`](crate::ErrorCode::SizeOverflow) when one
    /// joined string is longer than `i32::MAX` bytes.
    ///
    /// # Cost
    /// Allocates a new STRING column. Each output string is written by one GPU
    /// thread, so the time follows the longest list.
    pub fn join_strings(&self, separator: &str) -> Result<Series> {
        let operation = "series::list::join_strings";
        let (output_domain, _consumer_fence) = self.series.resolve_context_output_domain(self.ctx, operation)?;
        let lists = self.series.column.view()?;
        let separator = Scalar::from_str_in_domain(separator, &output_domain)?;
        let exec_options = output_domain.enter_execution()?;
        let joined = lists::join_strings_impl(&lists, &separator, &output_domain, exec_options.options(), operation)?;
        Series::from_column(joined)
    }

    /// Keep the elements of each list whose element in `mask` is true.
    ///
    /// `mask` is a list of booleans with the list sizes of this series, and a
    /// null mask element drops its element. A list that keeps no element
    /// becomes null.
    ///
    /// # Cost
    /// Allocates a new LIST column.
    pub fn retain(&self, mask: &Series) -> Result<Series> {
        let operation = "series::list::retain";
        let (output_domain, mut consumer_fence) = self.series.resolve_context_output_domain(self.ctx, operation)?;
        ExecutionDomain::require_same_device_for_mixed_inputs(
            self.series.column.execution_domain(),
            mask.column.execution_domain(),
            operation,
        )?;
        consumer_fence.order_input(mask.column.execution_domain())?;
        let lists = self.series.column.view()?;
        let masks = mask.column.view()?;
        let exec_options = output_domain.enter_execution()?;
        let retained = lists::retain_impl(&lists, &masks, &output_domain, exec_options.options(), operation)?;
        Series::from_column(retained)
    }
}
