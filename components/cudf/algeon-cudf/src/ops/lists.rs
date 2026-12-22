//! Operations on the elements of `LIST` columns.

use std::{ptr, sync::Arc};

use crate::{
    core::{
        column::{Column, ColumnView},
        error::{self, Result},
        scalar::Scalar,
    },
    runtime::execution_domain::ExecutionDomain,
};

pub(crate) fn join_strings_impl(
    input: &ColumnView<'_>,
    separator: &Scalar,
    output_domain: &Arc<ExecutionDomain>,
    exec_options: &cudf_sys::cudf_exec_options_t,
    operation: &'static str,
) -> Result<Column> {
    let mut out = ptr::null_mut();
    // SAFETY: both handles are borrowed from live owners for the call, and the
    // out-pointer is read only after the status check.
    let status = unsafe {
        cudf_sys::cudf_lists_join_strings_ex(input.raw_handle(), separator.raw_handle(), &mut out, exec_options)
    };
    error::check_status_in(status, operation)?;
    // SAFETY: a successful call transfers one owned column of `output_domain`.
    unsafe { Column::from_raw_with_domain(out, Arc::clone(output_domain)) }
}

pub(crate) fn retain_impl(
    input: &ColumnView<'_>,
    mask: &ColumnView<'_>,
    output_domain: &Arc<ExecutionDomain>,
    exec_options: &cudf_sys::cudf_exec_options_t,
    operation: &'static str,
) -> Result<Column> {
    let mut out = ptr::null_mut();
    // SAFETY: both views are borrowed from live owners for the call, and the
    // out-pointer is read only after the status check.
    let status =
        unsafe { cudf_sys::cudf_lists_retain_ex(input.raw_handle(), mask.raw_handle(), &mut out, exec_options) };
    error::check_status_in(status, operation)?;
    // SAFETY: a successful call transfers one owned column of `output_domain`.
    unsafe { Column::from_raw_with_domain(out, Arc::clone(output_domain)) }
}

pub(crate) fn extract_element_impl(
    input: &ColumnView<'_>,
    index: i32,
    output_domain: &Arc<ExecutionDomain>,
    exec_options: &cudf_sys::cudf_exec_options_t,
    operation: &'static str,
) -> Result<Column> {
    let mut out = ptr::null_mut();
    // SAFETY: the view is borrowed from a live owner for the call, and the
    // out-pointer is read only after the status check.
    let status = unsafe { cudf_sys::cudf_lists_extract_element_ex(input.raw_handle(), index, &mut out, exec_options) };
    error::check_status_in(status, operation)?;
    // SAFETY: a successful call transfers one owned column of `output_domain`.
    unsafe { Column::from_raw_with_domain(out, Arc::clone(output_domain)) }
}

pub(crate) fn count_elements_impl(
    input: &ColumnView<'_>,
    output_domain: &Arc<ExecutionDomain>,
    exec_options: &cudf_sys::cudf_exec_options_t,
    operation: &'static str,
) -> Result<Column> {
    let mut out = ptr::null_mut();
    // SAFETY: the view is borrowed from a live owner for the call, and the
    // out-pointer is read only after the status check.
    let status = unsafe { cudf_sys::cudf_lists_count_elements_ex(input.raw_handle(), &mut out, exec_options) };
    error::check_status_in(status, operation)?;
    // SAFETY: a successful call transfers one owned column of `output_domain`.
    unsafe { Column::from_raw_with_domain(out, Arc::clone(output_domain)) }
}
