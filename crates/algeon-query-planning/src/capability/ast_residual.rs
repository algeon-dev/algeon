//! The join residuals the cuDF join AST evaluates.
//!
//! The mixed and conditional joins evaluate a residual as an AST expression
//! over both input tables while they match rows. [`ast_residual_type`] is the
//! one statement of what that AST evaluates with DataFusion's result. The join
//! form follows from it: a residual it refuses runs as a filter over matched
//! pairs or rejects the join
//! ([`classify_join`](super::join::classify_join)). AST lowering in the engine
//! therefore receives only residuals it accepts.

use arrow::datatypes::{DataType, Schema};

use super::expr::{expr_family, expr_is_interval_arithmetic};
use crate::{
    datatypes::{is_ast_arithmetic_type, is_ast_cast, is_ast_null_aware_comparison_type},
    expr::{
        BinaryOp, ColumnQualifier, Expr, LiteralValue, fixed_day_date_offset, input_column_type,
        power_operands_can_fail,
    },
    validation::{is_integral_type, is_string_type},
};

/// Why the AST does not evaluate a residual.
#[derive(Debug)]
pub(crate) struct AstResidualRefusal<'e> {
    /// The rule the residual breaks, a report contract.
    pub(crate) rule: &'static str,
    /// The subexpression that breaks it.
    pub(crate) expression: &'e Expr,
}

impl AstResidualRefusal<'_> {
    /// The refusal as report facts.
    pub(crate) fn facts(&self) -> [(&'static str, String); 3] {
        [
            ("rule", self.rule.to_string()),
            ("expression_family", expr_family(self.expression).to_string()),
            ("expression", self.expression.to_string()),
        ]
    }
}

/// The type `expr` has in the AST, with each column typed by `inputs`, the
/// schemas of the join's inputs in order.
///
/// The AST has no `CASE`, no `NULL` literal and no string, list or
/// date-part function. It applies none of the checks an operation that can
/// fail needs ([`Expr::can_fail`]). It compares two operands only when libcudf
/// gives both one type, and it computes arithmetic on narrow integers in
/// `Int32` and none on decimals ([`is_ast_arithmetic_type`]).
pub(crate) fn ast_residual_type<'e>(
    expr: &'e Expr,
    inputs: &[&Schema],
) -> std::result::Result<DataType, AstResidualRefusal<'e>> {
    let refuse = |rule| AstResidualRefusal { rule, expression: expr };
    let boolean = |operand: &'e Expr| match ast_residual_type(operand, inputs)? {
        DataType::Boolean => Ok(()),
        _ => Err(refuse("join_residual_logical_operand_must_be_boolean")),
    };
    match expr {
        Expr::Column(column) => {
            if !matches!(column.qualifier(), Some(ColumnQualifier::Input { index: 0 | 1 })) {
                return Err(refuse("join_residual_column_must_be_input_qualified"));
            }
            input_column_type(inputs, column).ok_or_else(|| refuse("join_residual_column_must_exist_in_its_input"))
        },
        Expr::Literal(LiteralValue::Null(_)) => Err(refuse("join_residual_null_literal_not_supported")),
        Expr::Literal(LiteralValue::IntervalMonthDayNano { .. }) => {
            Err(refuse("join_residual_interval_requires_a_date_comparison"))
        },
        Expr::Literal(value) => Ok(value.data_type()),
        Expr::Alias { expr, .. } => ast_residual_type(expr, inputs),
        Expr::Not(operand) => boolean(operand).map(|()| DataType::Boolean),
        Expr::IsNull(operand) | Expr::IsNotNull(operand) => {
            ast_residual_type(operand, inputs).map(|_| DataType::Boolean)
        },
        Expr::Cast { expr: operand, target_type } => {
            let source_type = ast_residual_type(operand, inputs)?;
            // The AST casts without range, NaN or precision checks.
            if is_ast_cast(&source_type, target_type) {
                Ok(target_type.clone())
            } else {
                Err(refuse("join_residual_cast_not_supported"))
            }
        },
        Expr::Binary { left, op, right, .. } => match op {
            BinaryOp::And | BinaryOp::Or => {
                boolean(left)?;
                boolean(right)?;
                Ok(DataType::Boolean)
            },
            BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => {
                match (fixed_day_date_offset(left), fixed_day_date_offset(right)) {
                    (Some((date, _)), None) => date_operands(expr, date, right, inputs)?,
                    (None, Some((date, _))) => date_operands(expr, left, date, inputs)?,
                    _ => {
                        same_type_operands(expr, left, right, inputs)?;
                    },
                }
                Ok(DataType::Boolean)
            },
            BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply | BinaryOp::Divide
                if expr_is_interval_arithmetic(expr) =>
            {
                Err(refuse("join_residual_interval_requires_a_date_comparison"))
            },
            BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply | BinaryOp::Divide => {
                let operand_type = same_type_operands(expr, left, right, inputs)?;
                if !is_ast_arithmetic_type(&operand_type) {
                    return Err(refuse("join_residual_arithmetic_type_not_supported"));
                }
                if *op == BinaryOp::Divide && is_integral_type(&operand_type) {
                    return Err(refuse("join_residual_integer_division_not_supported"));
                }
                Ok(operand_type)
            },
            BinaryOp::Power => {
                if same_type_operands(expr, left, right, inputs)? != DataType::Float64 {
                    return Err(refuse("join_residual_arithmetic_type_not_supported"));
                }
                if power_operands_can_fail(left, right) {
                    return Err(refuse("join_residual_power_that_can_fail_not_supported"));
                }
                Ok(DataType::Float64)
            },
            BinaryOp::BitwiseAnd | BinaryOp::BitwiseOr | BinaryOp::BitwiseXor => {
                let operand_type = same_type_operands(expr, left, right, inputs)?;
                if is_integral_type(&operand_type) && is_ast_arithmetic_type(&operand_type) {
                    Ok(operand_type)
                } else {
                    Err(refuse("join_residual_arithmetic_type_not_supported"))
                }
            },
            // The AST remainder has no zero-divisor check on integers and is
            // not verified against DataFusion on floating-point operands.
            BinaryOp::Modulo | BinaryOp::ShiftLeft | BinaryOp::ShiftRight => {
                Err(refuse("join_residual_operator_not_supported"))
            },
        },
        Expr::IsDistinctFrom { left, right } | Expr::IsNotDistinctFrom { left, right } => {
            // A difference of both operands, the AST form of interval
            // arithmetic, loses which of them is NULL.
            if [left, right].into_iter().any(|operand| expr_is_interval_arithmetic(operand)) {
                return Err(refuse("join_residual_null_aware_comparison_takes_no_interval_arithmetic"));
            }
            if !is_ast_null_aware_comparison_type(&same_type_operands(expr, left, right, inputs)?) {
                return Err(refuse("join_residual_null_aware_float_comparison_unsupported"));
            }
            Ok(DataType::Boolean)
        },
        Expr::InList { expr: operand, list, .. } => {
            let operand_type = ast_residual_type(operand, inputs)?;
            let compares = |item: &Expr| match item {
                Expr::Literal(LiteralValue::Null(_)) => false,
                Expr::Literal(value) => is_one_ast_type(&operand_type, &value.data_type()),
                _ => false,
            };
            if list.is_empty() || !list.iter().all(compares) {
                return Err(refuse("join_residual_in_list_requires_non_null_literals_of_the_operand_type"));
            }
            Ok(DataType::Boolean)
        },
        Expr::TryCast { .. }
        | Expr::Like { .. }
        | Expr::Substring { .. }
        | Expr::Lower(_)
        | Expr::Upper(_)
        | Expr::Trim { .. }
        | Expr::LTrim { .. }
        | Expr::RTrim { .. }
        | Expr::StringContains { .. }
        | Expr::StartsWith { .. }
        | Expr::EndsWith { .. }
        | Expr::StringLength { .. }
        | Expr::StringFunction { .. }
        | Expr::ListFunction { .. }
        | Expr::RegexpReplace { .. }
        | Expr::Concat(_)
        | Expr::Extremum { .. }
        | Expr::Abs(_)
        | Expr::UnaryMath { .. }
        | Expr::Round { .. }
        | Expr::Case { .. }
        | Expr::Extract { .. }
        | Expr::DateTrunc { .. } => Err(refuse("join_residual_expression_family_not_supported")),
    }
}

/// The type of both operands of `expr`, when libcudf gives them one.
fn same_type_operands<'e>(
    expr: &'e Expr,
    left: &'e Expr,
    right: &'e Expr,
    inputs: &[&Schema],
) -> std::result::Result<DataType, AstResidualRefusal<'e>> {
    let left_type = ast_residual_type(left, inputs)?;
    let right_type = ast_residual_type(right, inputs)?;
    if is_one_ast_type(&left_type, &right_type) {
        Ok(left_type)
    } else {
        Err(AstResidualRefusal { rule: "join_residual_operand_types_must_match", expression: expr })
    }
}

/// Accepts the two dates of a comparison that offsets one of them by days. The
/// AST has no timestamp arithmetic, and it compares the day count between the
/// dates.
fn date_operands<'e>(
    expr: &'e Expr,
    left: &'e Expr,
    right: &'e Expr,
    inputs: &[&Schema],
) -> std::result::Result<(), AstResidualRefusal<'e>> {
    if same_type_operands(expr, left, right, inputs)? == DataType::Date32 {
        Ok(())
    } else {
        Err(AstResidualRefusal { rule: "join_residual_interval_requires_a_date_comparison", expression: expr })
    }
}

/// Whether libcudf represents both Arrow types with one type. Its strings have
/// one layout, a timestamp type carries no timezone, and the AST compares
/// decimals of different scales.
fn is_one_ast_type(left: &DataType, right: &DataType) -> bool {
    match (left, right) {
        (DataType::Decimal128(_, _), DataType::Decimal128(_, _)) => true,
        (DataType::Timestamp(left_unit, _), DataType::Timestamp(right_unit, _)) => left_unit == right_unit,
        _ => left == right || (is_string_type(left) && is_string_type(right)),
    }
}
