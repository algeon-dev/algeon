//! `Series` list namespace for GPU operations on `LIST` columns.

use super::{context::SeriesOps, owned::Series};
use crate::{
    core::{error::Result, scalar::Scalar, types::DataType},
    ops::lists,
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
