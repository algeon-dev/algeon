//! Row windows and aggregations for
//! [`FrameOps::group_rolling_sorted`](crate::FrameOps::group_rolling_sorted).

use std::{ptr, sync::Arc};

use crate::{
    core::{
        column::{Column, ColumnView},
        error::{self, Result},
        table::TableView,
    },
    runtime::{execution_context::Exec, execution_resolver::ResolvedExecution},
};

/// Rows of a rolling window, as inclusive offsets from the current row.
///
/// A negative offset is a row before the current one. `None` extends the
/// window to the first or last row of the group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RollingWindow {
    /// First row of the window.
    pub start: Option<i32>,
    /// Last row of the window. Must not precede `start`.
    pub end: Option<i32>,
}

/// Aggregation over the rows of a [`RollingWindow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RollingAgg {
    /// Sum of the non-null values.
    Sum,
    /// Smallest non-null value.
    Min,
    /// Largest non-null value.
    Max,
    /// Number of non-null values, as Int32.
    Count,
}

impl RollingAgg {
    fn to_raw(self) -> cudf_sys::cudf_aggregation_kind_t {
        match self {
            Self::Sum => cudf_sys::CUDF_AGG_SUM,
            Self::Min => cudf_sys::CUDF_AGG_MIN,
            Self::Max => cudf_sys::CUDF_AGG_MAX,
            Self::Count => cudf_sys::CUDF_AGG_COUNT_VALID,
        }
    }
}

pub(crate) fn grouped_rolling_window(
    group_keys: &TableView<'_>,
    values: &ColumnView<'_>,
    window: RollingWindow,
    agg: RollingAgg,
    exec: Exec<'_>,
) -> Result<Column> {
    let operation = "rolling::grouped_rolling_window";
    let execution =
        ResolvedExecution::binary(group_keys.execution_domain(), values.execution_domain(), exec, operation)?;
    let mut out = ptr::null_mut();
    // SAFETY: both views borrow live columns and `execution` ordered their
    // streams, the bounds point into `window` for the duration of the call,
    // and the out handle is adopted only after the status check.
    let status = unsafe {
        cudf_sys::cudf_grouped_rolling_window_ex(
            group_keys.raw_handle(),
            values.raw_handle(),
            window.start.as_ref().map_or(ptr::null(), ptr::from_ref),
            window.end.as_ref().map_or(ptr::null(), ptr::from_ref),
            agg.to_raw(),
            &mut out,
            execution.exec_options(),
        )
    };
    error::check_status_in_with_details(
        status,
        operation,
        [
            ("rolling_aggregation", format!("{agg:?}").to_lowercase()),
            ("window", format!("{window:?}")),
            ("execution_authority", "retained_domain".to_string()),
        ],
    )?;
    // SAFETY: a successful call transfers the column, allocated in the output
    // domain, to the caller.
    unsafe { Column::from_raw_with_domain(out, Arc::clone(execution.output_domain())) }
}
