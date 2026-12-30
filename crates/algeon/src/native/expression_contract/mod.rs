//! Shared capability and validation contract for DataFusion physical expressions.
//!
//! This module is the single source of truth for native expression admission.
//! It intentionally contains no report formatting. Callers validate first and
//! pass the resulting proof object into lowering.

mod capability;
mod join_residual;
mod rejection;
mod rendered_sql;
mod validation;

pub(in crate::native) use capability::{
    RegexMatchOperator, ScalarFunctionKind, SupportedBinaryOperator, cast_capability, compatible_types,
    is_list_carry_type, is_narrow_decimal_carry, is_numeric_or_decimal_type, is_supported_native_cast,
    is_supported_to_timestamp_seconds_cast, is_supported_try_cast_pair, native_aggregate_function_kind,
};
pub(crate) use join_residual::MAX_CASE_REWRITE_NODES;
pub(in crate::native) use join_residual::{ValidatedJoinResidual, oversized_case_rejection, validate_join_residual};
pub(crate) use rejection::{
    ExpressionCapability, ExpressionRejection, ExpressionRejectionKind, ExpressionRejectionSubject, truncate_sql,
};
pub(crate) use rendered_sql::{LiteralText, RenderedSql};
pub(crate) use validation::contains_fallible_operation;
pub(in crate::native) use validation::{
    MAX_ACTIVATION_NODES, ResolvedColumn, ValidatedPhysicalExpr, binary_operator_subject, case_expr_data_type,
    cast_of_untyped_null, declared_decimal_divide_output_type, fallible_operand, ilike_regex_pattern, is_null_literal,
    oversized_activation_rejection, physical_expr_data_type, power_operands, product_power_exponent,
    regex_match_pattern, resolve_column, validate_physical_expr_contract,
};

#[cfg(test)]
mod tests;
