//! SQL `POWER` over `Float64` columns.

use std::{ptr, sync::Arc};

use super::binary::BinaryOperator;
use crate::{
    core::{
        column::{Column, ColumnView},
        error::{self, Error, ErrorCode, FACT_LEFT_TYPE_ID, FACT_RIGHT_TYPE_ID, Result},
        scalar::Scalar,
        types::{DataType, TypeId},
    },
    runtime::execution_domain::ExecutionDomain,
};

/// Raises a `Float64` column to a `Float64` column with the row semantics of SQL
/// `POWER`, which [`crate::ops::expr::Expr::pow_checked`] states.
pub(crate) fn pow_checked_vv_impl(
    base: &ColumnView<'_>,
    exponent: &ColumnView<'_>,
    domain: &Arc<ExecutionDomain>,
    exec_options: &cudf_sys::cudf_exec_options_t,
    operation: &'static str,
) -> Result<Column> {
    require_float64_operands(base.data_type()?, exponent.data_type()?, operation)?;
    let mut zero_to_negative = 0;
    let mut out = ptr::null_mut();
    // SAFETY: both view handles are valid (NonNull) and borrowed for the call.
    let status = unsafe {
        cudf_sys::cudf_float64_power_vv_ex(
            base.raw_handle(),
            exponent.raw_handle(),
            &mut zero_to_negative,
            &mut out,
            exec_options,
        )
    };
    checked_power_output(status, zero_to_negative, out, domain, operation)
}

/// [`pow_checked_vv_impl`] with one exponent for every row.
pub(crate) fn pow_checked_vs_impl(
    base: &ColumnView<'_>,
    exponent: &Scalar,
    domain: &Arc<ExecutionDomain>,
    exec_options: &cudf_sys::cudf_exec_options_t,
    operation: &'static str,
) -> Result<Column> {
    require_float64_operands(base.data_type()?, exponent.data_type()?, operation)?;
    let mut zero_to_negative = 0;
    let mut out = ptr::null_mut();
    // SAFETY: the view and scalar handles are valid (NonNull) and borrowed for
    // the call.
    let status = unsafe {
        cudf_sys::cudf_float64_power_vs_ex(
            base.raw_handle(),
            exponent.raw_handle(),
            &mut zero_to_negative,
            &mut out,
            exec_options,
        )
    };
    checked_power_output(status, zero_to_negative, out, domain, operation)
}

fn checked_power_output(
    status: cudf_sys::cudf_status_t,
    zero_to_negative: i32,
    out: cudf_sys::cudf_column_handle,
    domain: &Arc<ExecutionDomain>,
    operation: &'static str,
) -> Result<Column> {
    error::check_status_in_with_details(
        status,
        operation,
        [("operator", BinaryOperator::Pow.name().to_string()), ("execution_authority", "retained_domain".to_string())],
    )?;
    if zero_to_negative != 0 {
        return Err(Error::new_with(
            ErrorCode::DivisionByZero,
            operation,
            "zero raised to a negative power in a row where both operands are valid",
        )
        .with_detail("reason", "zero_to_negative_power")
        .with_detail("operator", BinaryOperator::Pow.name()));
    }
    // SAFETY: the FFI call succeeded and returned a column, whose ownership
    // passes to the caller.
    unsafe { Column::from_raw_with_domain(out, Arc::clone(domain)) }
}

fn require_float64_operands(base: DataType, exponent: DataType, operation: &'static str) -> Result<()> {
    if base.id() == TypeId::Float64 && exponent.id() == TypeId::Float64 {
        return Ok(());
    }
    Err(Error::new_with(ErrorCode::TypeMismatch, operation, "checked power requires Float64 operands")
        .with_fact(FACT_LEFT_TYPE_ID, base.id())
        .with_fact(FACT_RIGHT_TYPE_ID, exponent.id())
        .with_detail("operator", BinaryOperator::Pow.name()))
}
