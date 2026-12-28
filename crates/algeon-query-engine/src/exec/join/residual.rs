//! Residual join predicates lowered to cuDF AST expressions.
//!
//! A residual predicate is the part of a join condition beyond key equality. cuDF evaluates
//! it inside mixed and conditional joins against two small tables, one per join input, that
//! hold only the columns the predicate reads. Lowering therefore has three parts:
//! `residual_input_columns` collects the columns per input into a `JoinResidualColumns`
//! layout, the layout's `names` feed the cuDF join options, and
//! `lower_join_residual_predicate` rewrites each column reference as a position in those
//! tables. The options and the AST must come from the same layout value, or the positions
//! point at the wrong columns.
//!
//! Planning gives a join this form only when the AST evaluates its whole residual with
//! DataFusion's result (`ast_residual_type` in `algeon-query-planning`), so the refusals here
//! mark a plan that skipped it. AND and OR use cuDF's null-aware logical operators. IS NOT
//! DISTINCT FROM is `NULL_EQUAL` and IS DISTINCT FROM is its negation. A comparison with a date
//! offset by whole days compares the difference of both dates.

use std::collections::{BTreeMap, BTreeSet};

use cudf::{
    ScalarValue, TimestampResolution,
    ops::ast::{AstExpression, AstOperator},
};
use query_planning::expr::{ColumnQualifier, fixed_day_date_offset};

use super::{
    ArrowDataType, BinaryOp, ExecutionContext, Expr, JoinNode, JoinSide, LiteralValue, QueryError, QueryErrorCode,
    Result, cudf_query_error,
};
use crate::datatypes::{UnrepresentableLiteral, cudf_scalar_value};

/// Ordered predicate columns of one join input. A column's position in `names` is its AST
/// column index.
#[derive(Debug, Clone)]
struct ResidualColumnLayout {
    names: Vec<String>,
    positions: BTreeMap<String, usize>,
}

impl ResidualColumnLayout {
    fn new(names: Vec<String>) -> Self {
        let positions = names.iter().enumerate().map(|(index, name)| (name.clone(), index)).collect();
        Self { names, positions }
    }

    fn empty() -> Self {
        Self::new(Vec::new())
    }

    fn names(&self) -> &[String] {
        &self.names
    }

    fn index_of(&self, name: &str) -> Option<usize> {
        self.positions.get(name).copied()
    }
}

/// Predicate column layouts for both plan inputs, plus which plan input the cuDF call
/// receives as its left table. The default layout is empty and means no residual.
#[derive(Debug, Clone)]
pub(in crate::exec) struct JoinResidualColumns {
    left: ResidualColumnLayout,
    right: ResidualColumnLayout,
    // Plan input that the cuDF call receives as its left table.
    cudf_left: JoinSide,
}

impl Default for JoinResidualColumns {
    fn default() -> Self {
        Self { left: ResidualColumnLayout::empty(), right: ResidualColumnLayout::empty(), cudf_left: JoinSide::Left }
    }
}

impl JoinResidualColumns {
    fn new(left: Vec<String>, right: Vec<String>) -> Self {
        Self {
            left: ResidualColumnLayout::new(left),
            right: ResidualColumnLayout::new(right),
            cudf_left: JoinSide::Left,
        }
    }

    /// Lays out the predicate for a cuDF call that receives the plan's right
    /// input as its left table and the plan's left input as its right table.
    pub(in crate::exec) fn with_exchanged_cudf_inputs(self) -> Self {
        Self { cudf_left: JoinSide::Right, ..self }
    }

    /// Plan input that the cuDF call receives as its left table.
    pub(in crate::exec) fn cudf_left_side(&self) -> JoinSide {
        self.cudf_left
    }

    /// Column names of `side` in AST index order, as passed to the cuDF join options.
    pub(in crate::exec) fn names(&self, side: JoinSide) -> &[String] {
        match side {
            JoinSide::Left => self.left.names(),
            JoinSide::Right => self.right.names(),
        }
    }

    fn index_of(&self, side: JoinSide, name: &str) -> Option<usize> {
        match side {
            JoinSide::Left => self.left.index_of(name),
            JoinSide::Right => self.right.index_of(name),
        }
    }
}

/// Collects the columns each join input must supply to the residual predicate: every column
/// the predicate references, plus the equality key columns of that input, sorted by name.
///
/// A node without a residual returns the empty layout. The walk accepts more expression
/// families than `lower_join_residual_predicate` can lower; an unsupported expression may
/// pass here and fail at lowering. Errors are `UnsupportedExpression`: a column without an
/// input qualifier of 0 or 1, an expression family the walker rejects, or a layout in which
/// one input has no columns (a keyless residual that reads only one input).
pub(in crate::exec) fn residual_input_columns(node: &JoinNode) -> Result<JoinResidualColumns> {
    let Some(predicate) = &node.spec.residual_predicate else {
        return Ok(JoinResidualColumns::default());
    };
    let mut left = BTreeSet::new();
    let mut right = BTreeSet::new();
    collect_join_expr_columns(predicate, &mut left, &mut right)?;
    for key in &node.spec.keys {
        left.insert(key.left.name().to_string());
        right.insert(key.right.name().to_string());
    }
    if left.is_empty() || right.is_empty() {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.residual_columns",
            "native join residual predicates must reference at least one column from each input",
        )
        .with_fact("predicate", predicate));
    }
    Ok(JoinResidualColumns::new(left.into_iter().collect(), right.into_iter().collect()))
}

fn collect_join_expr_columns(expr: &Expr, left: &mut BTreeSet<String>, right: &mut BTreeSet<String>) -> Result<()> {
    let mut collect = |input, name: &str| match input {
        0 => {
/// The right-input columns that `predicate` reads in a divisor, sorted by name.
///
/// Division is the one operation the join AST evaluates whose result depends
/// on the sign of a zero: `1 / 0.0` is infinity and `1 / -0.0` is negative
/// infinity. Row equality ignores that sign.
pub(in crate::exec) fn right_divisor_columns(predicate: &Expr) -> BTreeSet<String> {
    let mut columns = BTreeSet::new();
    predicate.any(|expr| {
        if let Expr::Binary { op: BinaryOp::Divide, right: divisor, .. } = expr {
            divisor.any(|expr| {
                if let Expr::Column(column) = expr
                    && matches!(column.qualifier(), Some(ColumnQualifier::Input { index: 1 }))
                {
                    columns.insert(column.name().to_string());
                }
                false
            });
        }
        false
    });
    columns
}

            left.insert(name.to_string());
        },
        1 => {
            right.insert(name.to_string());
        },
        _ => unreachable!("join residual walker only yields binary input columns"),
    };
    walk_join_residual_columns(
        expr,
        "query_engine.join.residual_columns",
        "native join residual predicates require input-qualified column references",
        &mut collect,
    )
}

/// Calls `on_input(index, name)` for every column reference in `expr`, in expression order
/// and with repeats. Input indexes are 0 and 1 only. `operation` and `bad_qualifier_message`
/// label the error for an unqualified or out-of-range column; other callers report under
/// their own operation.
pub(in crate::exec) fn walk_join_residual_columns(
    expr: &Expr,
    operation: &'static str,
    bad_qualifier_message: &'static str,
    on_input: &mut impl FnMut(usize, &str),
) -> Result<()> {
    match expr {
        Expr::Column(column) => match column.qualifier() {
            Some(ColumnQualifier::Input { index }) if matches!(*index, 0 | 1) => {
                on_input(*index, column.name());
                Ok(())
            },
            qualifier => Err(QueryError::new(QueryErrorCode::UnsupportedExpression, operation, bad_qualifier_message)
                .with_fact("column", column.name())
                .with_fact("qualifier", qualifier.map(ToString::to_string).unwrap_or_else(|| "none".to_string()))),
        },
        Expr::Literal(_) => Ok(()),
        Expr::Not(inner)
        | Expr::IsNull(inner)
        | Expr::IsNotNull(inner)
        | Expr::Cast { expr: inner, .. }
        | Expr::TryCast { expr: inner, .. }
        | Expr::StringContains { expr: inner, .. }
        | Expr::StartsWith { expr: inner, .. }
        | Expr::EndsWith { expr: inner, .. }
        | Expr::DateTrunc { expr: inner, .. }
        | Expr::Abs(inner)
        | Expr::UnaryMath { expr: inner, .. }
        | Expr::Round { expr: inner, .. }
        | Expr::Alias { expr: inner, .. } => {
            walk_join_residual_columns(inner, operation, bad_qualifier_message, on_input)
        },
        Expr::Binary { left: lhs, right: rhs, .. } => {
            walk_join_residual_columns(lhs, operation, bad_qualifier_message, on_input)?;
            walk_join_residual_columns(rhs, operation, bad_qualifier_message, on_input)
        },
        Expr::IsDistinctFrom { left: lhs, right: rhs } | Expr::IsNotDistinctFrom { left: lhs, right: rhs } => {
            walk_join_residual_columns(lhs, operation, bad_qualifier_message, on_input)?;
            walk_join_residual_columns(rhs, operation, bad_qualifier_message, on_input)
        },
        Expr::InList { expr, list, .. } => {
            walk_join_residual_columns(expr, operation, bad_qualifier_message, on_input)?;
            for item in list {
                walk_join_residual_columns(item, operation, bad_qualifier_message, on_input)?;
            }
            Ok(())
        },
        Expr::Concat(exprs) => {
            for expr in exprs {
                walk_join_residual_columns(expr, operation, bad_qualifier_message, on_input)?;
            }
            Ok(())
        },
        Expr::Case { branches, else_expr } => {
            for branch in branches {
                walk_join_residual_columns(&branch.when, operation, bad_qualifier_message, on_input)?;
                walk_join_residual_columns(&branch.then, operation, bad_qualifier_message, on_input)?;
            }
            walk_join_residual_columns(else_expr, operation, bad_qualifier_message, on_input)
        },
        Expr::Like { .. }
        | Expr::Substring { .. }
        | Expr::Lower(_)
        | Expr::Upper(_)
        | Expr::Trim { .. }
        | Expr::LTrim { .. }
        | Expr::RTrim { .. }
        | Expr::StringLength { .. }
        | Expr::StringFunction { .. }
        | Expr::ListFunction { .. }
        | Expr::Extremum { .. }
        | Expr::RegexpReplace { .. }
        | Expr::Extract { .. } => Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            operation,
            "native join residual predicates do not yet support this expression family",
        )
        .with_fact("expression", expr)),
    }
}

/// Lowers the node's residual predicate to a cuDF AST expression against `residual_columns`.
///
/// Fails with `InvalidPlan` when the node has no residual or a referenced column is missing from
/// the layout (the layout came from another node), and `UnsupportedExpression` for an
/// expression with no AST form. Scalars for literals are created on `context`'s runtime.
pub(in crate::exec) fn lower_join_residual_predicate(
    context: &ExecutionContext,
    node: &JoinNode,
    residual_columns: &JoinResidualColumns,
) -> Result<AstExpression> {
    let Some(predicate) = &node.spec.residual_predicate else {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.lower_residual",
            "join residual lowering requires a residual predicate",
        ));
    };
    let (predicate, _) = deeper_operand_first(predicate.clone());
    lower_join_ast_expr(context, &predicate, residual_columns)
}

/// `expr` with the operands of each `AND` and `OR` ordered so that the one
/// that needs more intermediates comes first, and the number `expr` needs.
///
/// cuDF evaluates operands left to right and keeps the result of every
/// operator still waiting for its other operand in shared memory, 16 bytes
/// for each of a block's 128 threads. A GPU block has 48 KiB by default, so a
/// predicate that needs more than about 24 at once cannot start its kernel.
/// `a OR (b AND (c OR ...))` needs one more per level as written and at most
/// two in this order. Both operators are commutative in three-valued logic.
fn deeper_operand_first(expr: Expr) -> (Expr, usize) {
    let unary = |inner: Box<Expr>| {
        let (inner, intermediates) = deeper_operand_first(*inner);
        (Box::new(inner), intermediates.max(1))
    };
    let ordered = |left: usize, right: usize| left.max(usize::from(left > 0) + right).max(1);
    match expr {
        Expr::Column(_) | Expr::Literal(_) => (expr, 0),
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
        Expr::Binary { left, op, right, output_type } => {
            let (mut left, mut left_needs) = deeper_operand_first(*left);
            let (mut right, mut right_needs) = deeper_operand_first(*right);
            if matches!(op, BinaryOp::And | BinaryOp::Or) && right_needs > left_needs {
                std::mem::swap(&mut left, &mut right);
                std::mem::swap(&mut left_needs, &mut right_needs);
            }
            let binary = Expr::Binary { left: Box::new(left), op, right: Box::new(right), output_type };
            (binary, ordered(left_needs, right_needs))
        },
        Expr::IsDistinctFrom { left, right } => {
            let (left, left_needs) = deeper_operand_first(*left);
            let (right, right_needs) = deeper_operand_first(*right);
            (Expr::is_distinct_from(left, right), ordered(left_needs, right_needs))
        },
        Expr::IsNotDistinctFrom { left, right } => {
            let (left, left_needs) = deeper_operand_first(*left);
            let (right, right_needs) = deeper_operand_first(*right);
            (Expr::is_not_distinct_from(left, right), ordered(left_needs, right_needs))
        },
        // Lowering drops an alias and rejects every other form.
        Expr::Alias { expr, .. } => deeper_operand_first(*expr),
        expr => (expr, 0),
    }
}

fn lower_join_ast_expr(
    context: &ExecutionContext,
    expr: &Expr,
    residual_columns: &JoinResidualColumns,
) -> Result<AstExpression> {
    match expr {
        Expr::Column(column) => {
            let (side, index) = match column.qualifier() {
                Some(ColumnQualifier::Input { index: 0 }) => {
                    (JoinSide::Left, residual_columns.index_of(JoinSide::Left, column.name()))
                },
                Some(ColumnQualifier::Input { index: 1 }) => {
                    (JoinSide::Right, residual_columns.index_of(JoinSide::Right, column.name()))
                },
                qualifier => {
                    return Err(QueryError::new(
                        QueryErrorCode::UnsupportedExpression,
                        "query_engine.join.lower_residual",
                        "join residual column must be input-qualified",
                    )
                    .with_fact("column", column.name())
                    .with_fact("qualifier", qualifier.map(ToString::to_string).unwrap_or_else(|| "none".to_string())));
                },
            };
            let Some(index) = index else {
                return Err(QueryError::new(
                    QueryErrorCode::InvalidPlan,
                    "query_engine.join.lower_residual",
                    "join residual column was not included in predicate columns",
                )
                .with_fact("side", side)
                .with_fact("column", column.name()));
            };
            let index = i32::try_from(index).map_err(|_| {
                QueryError::new(
                    QueryErrorCode::UnsupportedExpression,
                    "query_engine.join.lower_residual",
                    "join residual predicate column index exceeds i32 range",
                )
                .with_fact("side", side)
                .with_fact("column", column.name())
                .with_fact("index", index)
            })?;
            let expression = if side == residual_columns.cudf_left_side() {
                AstExpression::left_column(index)
            } else {
                AstExpression::right_column(index)
            };
            expression.map_err(|error| {
                cudf_query_error("query_engine.join.lower_residual", "failed to build cudf AST column reference", error)
            })
        },
        Expr::Literal(value) => lower_join_ast_literal(context, value),
        Expr::Not(input) => {
            let input = lower_join_ast_expr(context, input, residual_columns)?;
            AstExpression::unary(AstOperator::Not, input).map_err(|error| {
                cudf_query_error("query_engine.join.lower_residual", "failed to build cudf AST NOT", error)
            })
        },
        Expr::IsNull(input) => {
            let input = lower_join_ast_expr(context, input, residual_columns)?;
            AstExpression::unary(AstOperator::IsNull, input).map_err(|error| {
                cudf_query_error("query_engine.join.lower_residual", "failed to build cudf AST IS NULL", error)
            })
        },
        Expr::IsNotNull(input) => {
            let input = lower_join_ast_expr(context, input, residual_columns)?;
            let is_null = AstExpression::unary(AstOperator::IsNull, input).map_err(|error| {
                cudf_query_error("query_engine.join.lower_residual", "failed to build cudf AST IS NULL", error)
            })?;
            AstExpression::unary(AstOperator::Not, is_null).map_err(|error| {
                cudf_query_error("query_engine.join.lower_residual", "failed to build cudf AST IS NOT NULL", error)
            })
        },
        Expr::Cast { expr, target_type } => {
            let input = lower_join_ast_expr(context, expr, residual_columns)?;
            let expression = match target_type {
                ArrowDataType::Int64 => AstExpression::cast_to_int64(input),
                ArrowDataType::UInt64 => AstExpression::cast_to_uint64(input),
                ArrowDataType::Float64 => AstExpression::cast_to_float64(input),
                _ => {
                    return Err(QueryError::new(
                        QueryErrorCode::UnsupportedExpression,
                        "query_engine.join.lower_residual",
                        "native join residual cast is not supported by the cudf AST contract",
                    )
                    .with_fact("target_type", format!("{target_type:?}")));
                },
            };
            expression.map_err(|error| {
                cudf_query_error("query_engine.join.lower_residual", "failed to build cudf AST cast expression", error)
                    .with_fact("target_type", format!("{target_type:?}"))
            })
        },
        Expr::Binary { left, op, right, .. }
            if join_ast_operator_is_comparison(*op)
                && let Some((base, days)) = fixed_day_date_offset(right) =>
        {
            lower_join_ast_date_offset_comparison(context, [left, base], *op, days, residual_columns)
        },
        Expr::Binary { left, op, right, .. }
            if join_ast_operator_is_comparison(*op)
                && let Some((base, days)) = fixed_day_date_offset(left) =>
        {
            lower_join_ast_date_offset_comparison(context, [base, right], *op, -days, residual_columns)
        },
        Expr::Binary { left, op, right, .. } => {
            let left = lower_join_ast_expr(context, left, residual_columns)?;
            let right = lower_join_ast_expr(context, right, residual_columns)?;
            let op = lower_join_ast_operator(*op)?;
            AstExpression::binary(op, left, right).map_err(|error| {
                cudf_query_error(
                    "query_engine.join.lower_residual",
                    "failed to build cudf AST binary expression",
                    error,
                )
            })
        },
        Expr::IsNotDistinctFrom { left, right } => lower_join_ast_null_equal(context, left, right, residual_columns),
        Expr::IsDistinctFrom { left, right } => {
            // `NULL_EQUAL` is never NULL, so NOT gives the exact complement.
            let equal = lower_join_ast_null_equal(context, left, right, residual_columns)?;
            AstExpression::unary(AstOperator::Not, equal).map_err(|error| {
                cudf_query_error("query_engine.join.lower_residual", "failed to build cudf AST IS DISTINCT FROM", error)
            })
        },
        Expr::InList { expr, list, negated } => {
            if list.is_empty() {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedExpression,
                    "query_engine.join.lower_residual",
                    "native join residual IN list must not be empty",
                ));
            }
            let input = lower_join_ast_expr(context, expr, residual_columns)?;
            let values = list
                .iter()
                .map(|value| {
                    if !matches!(value, Expr::Literal(_)) {
                        return Err(QueryError::new(
                            QueryErrorCode::UnsupportedExpression,
                            "query_engine.join.lower_residual",
                            "native join residual IN list values must be literals",
                        )
                        .with_fact("value", value));
                    }
                    lower_join_ast_expr(context, value, residual_columns)
                })
                .collect::<Result<Vec<_>>>()?;
            if *negated {
                AstExpression::is_not_in_list(input, values)
            } else {
                AstExpression::is_in_list(input, values)
            }
            .map_err(|error| {
                cudf_query_error(
                    "query_engine.join.lower_residual",
                    "failed to build cudf AST IN list expression",
                    error,
                )
                .with_fact("negated", negated.to_string())
                .with_fact("value_count", list.len())
            })
        },
        Expr::Alias { expr, .. } => lower_join_ast_expr(context, expr, residual_columns),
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
        | Expr::DateTrunc { .. } => Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.lower_residual",
            "native join residual predicates do not yet support this expression family",
        )
        .with_fact("expression", expr)),
    }
}

/// Lowers `left IS NOT DISTINCT FROM right`: true for two NULLs, false for one.
fn lower_join_ast_null_equal(
    context: &ExecutionContext,
    left: &Expr,
    right: &Expr,
    residual_columns: &JoinResidualColumns,
) -> Result<AstExpression> {
    let left = lower_join_ast_expr(context, left, residual_columns)?;
    let right = lower_join_ast_expr(context, right, residual_columns)?;
    AstExpression::binary(AstOperator::NullEqual, left, right).map_err(|error| {
        cudf_query_error("query_engine.join.lower_residual", "failed to build cudf AST null-aware comparison", error)
    })
}

/// Lowers the comparison of two dates, the right one offset by `days`, as
/// `(left - right) <op> days`. The AST then needs only a date difference and
/// one day-resolution duration literal.
fn lower_join_ast_date_offset_comparison(
    context: &ExecutionContext,
    [left, right]: [&Expr; 2],
    op: BinaryOp,
    days: i32,
    residual_columns: &JoinResidualColumns,
) -> Result<AstExpression> {
    let left = lower_join_ast_expr(context, left, residual_columns)?;
    let right = lower_join_ast_expr(context, right, residual_columns)?;
    let difference = AstExpression::binary(AstOperator::Sub, left, right).map_err(|error| {
        cudf_query_error(
            "query_engine.join.lower_residual",
            "failed to build cudf AST date difference for interval comparison",
            error,
        )
    })?;
    let duration = lower_duration_days_ast_literal(context, days)?;
    AstExpression::binary(lower_join_ast_operator(op)?, difference, duration).map_err(|error| {
        cudf_query_error(
            "query_engine.join.lower_residual",
            "failed to build cudf AST date interval comparison expression",
            error,
        )
    })
}

fn lower_duration_days_ast_literal(context: &ExecutionContext, value: i32) -> Result<AstExpression> {
    let scalar = context
        .runtime()?
        .scalar(ScalarValue::Duration { raw: i64::from(value), resolution: TimestampResolution::Days })
        .map_err(|error| {
            cudf_query_error(
                "query_engine.join.lower_residual",
                "failed to build duration-days scalar for join residual interval literal",
                error,
            )
            .with_fact("value", value)
        })?;
    AstExpression::literal(scalar).map_err(|error| {
        cudf_query_error("query_engine.join.lower_residual", "failed to build cudf AST duration-days literal", error)
            .with_fact("value", value)
    })
}

fn join_ast_operator_is_comparison(op: BinaryOp) -> bool {
    matches!(op, BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq)
}

/// Maps a binary operator to its AST operator. AND and OR use the null-aware logical forms;
/// shifts have no AST operator, and the AST power is not exact where [`BinaryOp::Power`] is.
fn lower_join_ast_operator(op: BinaryOp) -> Result<AstOperator> {
    match op {
        BinaryOp::Add => Ok(AstOperator::Add),
        BinaryOp::Subtract => Ok(AstOperator::Sub),
        BinaryOp::Multiply => Ok(AstOperator::Mul),
        BinaryOp::Divide => Ok(AstOperator::Div),
        BinaryOp::Modulo => Ok(AstOperator::Mod),
        BinaryOp::BitwiseAnd => Ok(AstOperator::BitwiseAnd),
        BinaryOp::BitwiseOr => Ok(AstOperator::BitwiseOr),
        BinaryOp::BitwiseXor => Ok(AstOperator::BitwiseXor),
        BinaryOp::Eq => Ok(AstOperator::Equal),
        BinaryOp::NotEq => Ok(AstOperator::NotEqual),
        BinaryOp::Lt => Ok(AstOperator::Less),
        BinaryOp::LtEq => Ok(AstOperator::LessEqual),
        BinaryOp::Gt => Ok(AstOperator::Greater),
        BinaryOp::GtEq => Ok(AstOperator::GreaterEqual),
        BinaryOp::And => Ok(AstOperator::NullLogicalAnd),
        BinaryOp::Or => Ok(AstOperator::NullLogicalOr),
        BinaryOp::Power | BinaryOp::ShiftLeft | BinaryOp::ShiftRight => Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.residual",
            "native join residual AST does not support POWER or bit-shift operators",
        )
        .with_fact("operator", op.to_string())),
    }
}

/// Lowers a non-interval, non-null literal to an AST literal backed by a cuDF scalar on
/// `context`'s runtime. Typed nulls and intervals are `UnsupportedExpression`.
fn lower_join_ast_literal(context: &ExecutionContext, value: &LiteralValue) -> Result<AstExpression> {
    let scalar_value = match cudf_scalar_value(value) {
        Ok(scalar_value) => scalar_value,
        Err(UnrepresentableLiteral::Interval) => {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedExpression,
                "query_engine.join.lower_residual",
                "join residual AST literals do not support interval values",
            )
            .with_fact("literal", value));
        },
        Err(UnrepresentableLiteral::Null(data_type)) => {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedExpression,
                "query_engine.join.lower_residual",
                "join residual AST literals do not yet support typed null values",
            )
            .with_fact("data_type", format!("{data_type:?}")));
        },
    };
    let scalar = context.runtime()?.scalar(scalar_value).map_err(|error| {
        cudf_query_error(
            "query_engine.join.lower_residual",
            "failed to build cudf scalar for join residual AST literal",
            error,
        )
        .with_fact("literal", value)
    })?;
    AstExpression::literal(scalar).map_err(|error| {
        cudf_query_error("query_engine.join.lower_residual", "failed to build cudf AST literal", error)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn join_residual_column_walker_collects_binary_input_columns() {
        let expr = Expr::binary(
            Expr::is_not_null(Expr::input_column(0, "l_orderkey", "l_orderkey")),
            BinaryOp::And,
            Expr::binary(
                Expr::input_column(0, "l_quantity", "l_quantity"),
                BinaryOp::Gt,
                Expr::input_column(1, "p_size", "p_size"),
            ),
        );
        let mut columns = Vec::new();

        walk_join_residual_columns(&expr, "test.join_residual_columns", "bad qualifier", &mut |input, name| {
            columns.push((input, name.to_string()));
        })
        .expect("walker should accept binary input-qualified columns");

        assert_eq!(
            columns,
            vec![(0, "l_orderkey".to_string()), (0, "l_quantity".to_string()), (1, "p_size".to_string()),]
        );
    }

    #[test]
    fn join_residual_column_walker_rejects_non_binary_input_qualifier() {
        let expr = Expr::input_column(2, "bad_key", "bad_key");
        let error =
            walk_join_residual_columns(&expr, "test.join_residual_columns", "bad qualifier", &mut |_input, _name| {})
                .expect_err("walker should reject input qualifiers outside the binary join inputs");

        assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression);
        assert_eq!(error.operation(), "test.join_residual_columns");
        assert_eq!(error.message(), "bad qualifier");
        assert_eq!(error.fact_value("column"), Some("bad_key"));
        assert_eq!(error.fact_value("qualifier"), Some("input2"));
    }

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
        let (ordered, intermediates) = deeper_operand_first(nest(false));
        assert_eq!(intermediates, 2);
        assert_eq!(ordered.columns().last().unwrap().name(), "a");
        assert_eq!(deeper_operand_first(nest(true)).0, nest(true));
    }
}
