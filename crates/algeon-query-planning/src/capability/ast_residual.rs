//! The join residuals the cuDF join AST evaluates.
//!
//! The mixed and conditional joins evaluate a residual as an AST expression
//! over both input tables while they match rows. [`ast_residual_type`] is the
//! one statement of what that AST evaluates with DataFusion's result. The join
//! form follows from it: a residual it refuses runs as a filter over matched
//! pairs or rejects the join
//! ([`classify_join`](super::join::classify_join)). AST lowering in the engine
//! therefore receives only residuals it accepts.

use std::cell::Cell;

use arrow::datatypes::{DataType, Schema};

use super::expr::{expr_family, expr_is_interval_arithmetic};
use crate::{
    datatypes::{is_ast_arithmetic_type, is_ast_cast},
    expr::{BinaryOp, ColumnQualifier, ColumnRef, Expr, LiteralValue, fixed_day_date_offset, input_column_type},
    plan::{JoinNode, JoinType},
    validation::{is_integral_type, is_string_type},
};

/// Most intermediate results a residual may hold at once ([`join_ast_form`]) in
/// a keyed join. cuDF keeps them in the shared memory of a GPU block, 48 KiB,
/// which its 128 threads divide. A result takes 16 bytes where a column can be
/// NULL.
const MAX_KEYED_INTERMEDIATES: usize = 48 * 1024 / (128 * 16);

/// [`MAX_KEYED_INTERMEDIATES`] for a join without a key, whose kernel also
/// keeps 4128 bytes of matched row indices in shared memory.
const MAX_KEYLESS_INTERMEDIATES: usize = (48 * 1024 - 4128) / (128 * 16);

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

/// Why `join` cannot evaluate its residual while it matches rows, or `None`
/// when it can or has no residual. `inputs` are the schemas of its inputs in
/// order.
pub(crate) fn join_residual_refusal<'j>(join: &'j JoinNode, inputs: &[&Schema]) -> Option<AstResidualRefusal<'j>> {
    let residual = join.spec.residual_predicate.as_ref()?;
    if let Err(refusal) = ast_residual_type(residual, inputs) {
        return Some(refusal);
    }
    let limit = match join.spec.join_type {
        _ if join.spec.keys.is_empty() => MAX_KEYLESS_INTERMEDIATES,
        // cuDF has no size pass for this one, and its index pass runs fewer
        // threads per block for a residual that needs more memory.
        JoinType::Full => return None,
        _ => MAX_KEYED_INTERMEDIATES,
    };
    let refuse = |rule| AstResidualRefusal { rule, expression: residual };
    let column_type = |column: &ColumnRef| {
        input_column_type(inputs, column).ok_or_else(|| refuse("join_residual_column_must_exist_in_its_input"))
    };
    match join_ast_form(residual.clone(), &column_type) {
        Ok((_, intermediates)) => {
            (intermediates > limit).then(|| refuse("join_residual_nesting_exceeds_kernel_memory"))
        },
        Err(refusal) => Some(refusal),
    }
}

/// The residual `expr` as the join AST evaluates it, and the number of
/// intermediates it needs. `column_type` types the columns of both inputs, and
/// its error for a column that decides the form is returned.
///
/// In the returned expression a null-aware comparison is one libcudf
/// `NULL_EQUAL` or its negation. libcudf takes two `NaN` as unequal there, so a
/// comparison of floating-point operands is expanded into operators that give
/// the result of [`Expr::IsNotDistinctFrom`].
///
/// The operands of each commutative operator are ordered so that the one that
/// needs more intermediates comes first. cuDF evaluates operands left to right
/// and holds the result of every operator that waits for its other operand.
/// `a OR (b AND (c OR ...))` needs one more per level as written, and in this
/// order one more than its operand that needs the most.
///
/// The engine lowers this form, so `join_residual_refusal` counts what the
/// kernel allocates.
pub fn join_ast_form<E>(
    mut expr: Expr,
    column_type: &dyn Fn(&ColumnRef) -> std::result::Result<DataType, E>,
) -> std::result::Result<(Expr, usize), E> {
    expand_float_null_aware_comparisons(&mut expr, column_type)?;
    Ok(order_join_ast_operands(expr))
}

/// Replaces `a IS NOT DISTINCT FROM b` over floating-point operands by
/// `a IS NOT DISTINCT FROM b OR (isnan(a) AND isnan(b))`, and
/// `a IS DISTINCT FROM b` by its negation. A comparison with a literal other
/// than `NaN` stays as it is, and one with a `NaN` literal becomes `isnan` of
/// the other operand.
///
/// The AST has no `NaN` test, but only a `NaN` is unequal to itself under
/// `NULL_EQUAL`, whose result is never NULL. No operand the AST accepts can
/// fail or change between two reads ([`ast_residual_type`]), so each is read
/// three times.
fn expand_float_null_aware_comparisons<E>(
    expr: &mut Expr,
    column_type: &dyn Fn(&ColumnRef) -> std::result::Result<DataType, E>,
) -> std::result::Result<(), E> {
    for child in expr.children_mut() {
        expand_float_null_aware_comparisons(child, column_type)?;
    }
    let (Expr::IsDistinctFrom { left, right } | Expr::IsNotDistinctFrom { left, right }) = &*expr else {
        return Ok(());
    };
    let is_nan = |operand: &Expr| Expr::is_distinct_from(operand.clone(), operand.clone());
    let compared_with_nan = match (literal_is_nan(left), literal_is_nan(right)) {
        (Some(false), _) | (_, Some(false)) => return Ok(()),
        (Some(true), _) => Some(right),
        (_, Some(true)) => Some(left),
        (None, None) => None,
    };
    if let Some(operand) = compared_with_nan {
        *expr = if matches!(expr, Expr::IsDistinctFrom { .. }) {
            Expr::is_not_distinct_from(operand.as_ref().clone(), operand.as_ref().clone())
        } else {
            is_nan(operand)
        };
        return Ok(());
    }
    let unresolved = Cell::new(None);
    let operand_type = left.data_type(&|column| column_type(column).map_err(|error| unresolved.set(Some(error))).ok());
    if let Some(error) = unresolved.into_inner() {
        return Err(error);
    }
    // Without an unresolved column, only an expression the AST does not
    // evaluate has no type here, and lowering refuses it.
    if !operand_type.is_some_and(|data_type| data_type.is_floating()) {
        return Ok(());
    }
    let both_nan = Expr::binary(is_nan(left), BinaryOp::And, is_nan(right));
    let equal = Expr::is_not_distinct_from(left.as_ref().clone(), right.as_ref().clone());
    let not_distinct = Expr::binary(both_nan, BinaryOp::Or, equal);
    *expr = if matches!(expr, Expr::IsDistinctFrom { .. }) { Expr::Not(Box::new(not_distinct)) } else { not_distinct };
    Ok(())
}

/// Whether a literal is `NaN`, or `None` for any other expression.
fn literal_is_nan(expr: &Expr) -> Option<bool> {
    match expr {
        Expr::Alias { expr, .. } => literal_is_nan(expr),
        Expr::Literal(LiteralValue::Float32(value)) => Some(value.is_nan()),
        Expr::Literal(LiteralValue::Float64(value)) => Some(value.is_nan()),
        Expr::Literal(_) => Some(false),
        _ => None,
    }
}

fn order_join_ast_operands(expr: Expr) -> (Expr, usize) {
    let unary = |inner: Box<Expr>| {
        let (inner, intermediates) = order_join_ast_operands(*inner);
        (Box::new(inner), intermediates.max(1))
    };
    // The left result waits while the right operand runs, unless it is a
    // column or literal, which needs no intermediate.
    let binary = |left: usize, right: usize| left.max(usize::from(left > 0) + right).max(1);
    let commuted = |left: Box<Expr>, right: Box<Expr>| {
        let left = order_join_ast_operands(*left);
        let right = order_join_ast_operands(*right);
        let ((left, left_needs), (right, right_needs)) = if right.1 > left.1 { (right, left) } else { (left, right) };
        (Box::new(left), Box::new(right), binary(left_needs, right_needs))
    };
    match expr {
        Expr::Not(inner) => {
            let (inner, intermediates) = unary(inner);
            (Expr::Not(inner), intermediates)
        },
        Expr::IsNull(inner) => {
            let (inner, intermediates) = unary(inner);
            (Expr::IsNull(inner), intermediates)
        },
        Expr::IsNotNull(inner) => {
            let (inner, intermediates) = unary(inner);
            (Expr::IsNotNull(inner), intermediates)
        },
        Expr::Cast { expr, target_type } => {
            let (expr, intermediates) = unary(expr);
            (Expr::Cast { expr, target_type }, intermediates)
        },
        Expr::InList { expr, list, negated } => {
            // `list` holds literals, and each comparison but the first runs
            // while the result of the earlier ones waits.
            let (expr, intermediates) = unary(expr);
            let waiting = usize::from(list.len() > 1);
            (Expr::InList { expr, list, negated }, waiting + intermediates)
        },
        Expr::Binary {
            left,
            op:
                op @ (BinaryOp::And
                | BinaryOp::Or
                | BinaryOp::Add
                | BinaryOp::Multiply
                | BinaryOp::BitwiseAnd
                | BinaryOp::BitwiseOr
                | BinaryOp::BitwiseXor
                | BinaryOp::Eq
                | BinaryOp::NotEq),
            right,
            output_type,
        } => {
            let (left, right, intermediates) = commuted(left, right);
            (Expr::Binary { left, op, right, output_type }, intermediates)
        },
        Expr::Binary { left, op, right, output_type } => {
            let (left, left_needs) = order_join_ast_operands(*left);
            let (right, right_needs) = order_join_ast_operands(*right);
            let expr = Expr::Binary { left: Box::new(left), op, right: Box::new(right), output_type };
            (expr, binary(left_needs, right_needs))
        },
        Expr::IsDistinctFrom { left, right } => {
            let (left, right, intermediates) = commuted(left, right);
            (Expr::IsDistinctFrom { left, right }, intermediates)
        },
        Expr::IsNotDistinctFrom { left, right } => {
            let (left, right, intermediates) = commuted(left, right);
            (Expr::IsNotDistinctFrom { left, right }, intermediates)
        },
        // The AST has no alias.
        Expr::Alias { expr, .. } => order_join_ast_operands(*expr),
        // A column or literal, or an expression the AST does not evaluate.
        expr => (expr, 0),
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
            // The AST `pow` is not exact where SQL `POWER` is.
            BinaryOp::Power => Err(refuse("join_residual_power_not_supported")),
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
            same_type_operands(expr, left, right, inputs)?;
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

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use super::*;

    /// `a OR (b AND (c OR (d AND e)))` keeps one more waiting result per level.
    #[test]
    fn nested_conditions_evaluate_the_deeper_operand_first() {
        let condition = |name: &str| {
            Expr::binary(Expr::input_column(0, name, name), BinaryOp::Lt, Expr::input_column(1, name, name))
        };
        let nest = |inner_first: bool| {
            ["d", "c", "b", "a"].iter().enumerate().fold(condition("e"), |inner, (level, name)| {
                let op = if level % 2 == 0 { BinaryOp::And } else { BinaryOp::Or };
                if inner_first {
                    Expr::binary(inner, op, condition(name))
                } else {
                    Expr::binary(condition(name), op, inner)
                }
            })
        };
        let integers = |_: &ColumnRef| Ok::<_, Infallible>(DataType::Int64);
        let (ordered, intermediates) = join_ast_form(nest(false), &integers).unwrap();
        assert_eq!(intermediates, 2);
        assert_eq!(ordered.columns().last().unwrap().name(), "a");
        assert_eq!(join_ast_form(nest(true), &integers).unwrap().0, nest(true));
    }

    /// A floating-point comparison needs one intermediate more than the single
    /// null-aware comparison that every other type and a literal other than
    /// `NaN` keep.
    #[test]
    fn null_aware_comparisons_test_for_nan_only_on_floating_point_operands() {
        let column = |input| Expr::input_column(input, "x", "x");
        // Holds the sum of each level while the level below runs.
        let nested = |depth: usize| {
            let sum = Expr::binary(column(0), BinaryOp::Add, column(1));
            (0..depth).fold(column(0), |inner, _| Expr::binary(sum.clone(), BinaryOp::Subtract, inner))
        };
        for (value_type, extra) in [
            (DataType::Float32, 1),
            (DataType::Float64, 1),
            (DataType::Int64, 0),
            (DataType::Decimal128(12, 2), 0),
            (DataType::Utf8, 0),
        ] {
            let types = |_: &ColumnRef| Ok::<_, Infallible>(value_type.clone());
            for (depth, one_comparison) in [(0, 1), (1, 1), (3, 3)] {
                let distinct = Expr::is_distinct_from(nested(depth), column(1));
                let equal = Expr::is_not_distinct_from(nested(depth), column(1));
                for comparison in [distinct, equal] {
                    let (form, intermediates) = join_ast_form(comparison.clone(), &types).unwrap();
                    assert_eq!(intermediates, one_comparison + extra, "{comparison} over {value_type}");
                    if extra == 0 {
                        assert_eq!(form, comparison, "{value_type}");
                    }
                }
            }
        }

        let doubles = |_: &ColumnRef| Ok::<_, Infallible>(DataType::Float64);
        let literal = |value: LiteralValue| Expr::alias(Expr::Literal(value), "value");
        for negated in [false, true] {
            let compare = if negated { Expr::is_distinct_from } else { Expr::is_not_distinct_from };
            let is_nan = if negated { Expr::is_not_distinct_from } else { Expr::is_distinct_from };
            for value in [LiteralValue::Float64(1.0), LiteralValue::Null(DataType::Float64)] {
                for comparison in [compare(nested(3), literal(value.clone())), compare(literal(value), nested(3))] {
                    assert_eq!(join_ast_form(comparison.clone(), &doubles).unwrap().1, 3, "{comparison}");
                }
            }
            for value in [LiteralValue::Float64(f64::NAN), LiteralValue::Float32(f32::NAN)] {
                for comparison in [compare(nested(3), literal(value.clone())), compare(literal(value), nested(3))] {
                    let form = join_ast_form(comparison.clone(), &doubles).unwrap();
                    assert_eq!(form, (is_nan(nested(3), nested(3)), 4), "{comparison}");
                }
            }
        }
    }

    #[test]
    fn a_null_aware_comparison_of_an_untyped_column_has_no_ast_form() {
        let column = |input| Expr::input_column(input, "x", "x");
        let untyped = |column: &ColumnRef| Err::<DataType, _>(column.name().to_string());
        let comparison = Expr::is_not_distinct_from(column(0), column(1));
        let nested = Expr::binary(Expr::is_null(column(0)), BinaryOp::Or, comparison);
        assert_eq!(join_ast_form(nested, &untyped).unwrap_err(), "x");
    }
}
