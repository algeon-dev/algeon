use arrow::datatypes::DataType as ArrowDataType;
use cudf::{
    AggSpec as CudfAggSpec, Expr as CudfExpr, GroupByAgg,
    interop::arrow_host::cudf_dtype_from_arrow_type,
    ops::{
        binary::BinaryOperator, col, datetime::DatetimeRoundingFrequency, expr::concat, lit, lit_null,
        strings::StringSliceOptions, when,
    },
};
use query_planning::{
    error::{QueryError, QueryErrorCode, Result},
    expr::{
        AggregateExpr, AggregateFunction, AggregateSpec, BinaryOp, CaseWhen, DatePart, Expr, ExtremumKind,
        ListFunction, LiteralValue, StringFunction, StringLengthUnit, UnaryMathOp, interval_month_day_nano,
    },
    expression_lowering_policy::ExpressionLoweringPolicy,
    plan::ProjectionOutput,
    regex_pattern::{LibcudfRegexReplacement, libcudf_regex_pattern, libcudf_regex_replacement},
    validation::is_string_type,
};

use crate::{
    datatypes::{UnrepresentableLiteral, cudf_scalar_value},
    native_error::cudf_unsupported_type_error,
};

mod aggregate;

pub(crate) use aggregate::{
    LoweredAggregate, grouped_aggregate_output_names, lower_aggregate_function, lower_aggregate_spec_keys,
    lower_avg_state_aggregations, lower_final_aggregate_spec, lower_partial_aggregate_spec,
    lower_single_stage_grouped_aggregate_spec, shared_row_state_index,
};
pub(crate) use query_planning::prepared::{
    AvgStateAliases, DataFusionExactHostAccumulator, aggregate_expr_is_exact_nunique, aggregate_spec_has_avg,
    aggregate_spec_has_distinct, aggregate_spec_has_filters, aggregate_spec_has_floating_statistical_aggregate,
    aggregate_spec_requires_whole_input, datafusion_exact_host_accumulator, datafusion_exact_host_group_key_supported,
    lower_column_expr, lower_named_column_expr, lower_sort_spec,
};

pub(crate) fn lower_expr(expr: &Expr) -> Result<CudfExpr> {
    match expr {
        Expr::Column(column) => Ok(col(column.name())),
        Expr::Literal(value) => lower_literal(value),
        Expr::Not(expr) => Ok(!lower_expr(expr)?),
        Expr::IsNull(expr) => Ok(lower_expr(expr)?.is_null()),
        Expr::IsNotNull(expr) => Ok(lower_expr(expr)?.is_not_null()),
        Expr::Cast { expr, target_type } => {
            if expr_has_declared_type(expr, target_type) {
                return lower_expr_with_expected_type(expr, Some(target_type));
            }
            let target_dtype = cudf_dtype_from_arrow_type(target_type).map_err(|error| {
                cudf_unsupported_type_error(
                    "query_engine.expr.lower_cast",
                    "native execution does not support casts to this target type",
                    error,
                )
                .with_fact("target_type", format!("{target_type:?}"))
            })?;
            Ok(cast_to_arrow_type(lower_expr(expr)?, target_type, target_dtype))
        },
        Expr::TryCast { expr, target_type } => lower_try_cast_expr(expr, target_type),
        Expr::Binary { left, op, right, output_type } => lower_binary_expr(left, *op, right, output_type.as_ref()),
        Expr::Like { expr, pattern, escape, negated } => {
            let expr = match escape {
                Some(escape) => {
                    validate_like_escape(escape)?;
                    lower_expr(expr)?.str().like_escape(pattern.clone(), escape.clone())
                },
                None => lower_expr(expr)?.str().like(pattern.clone()),
            };
            Ok(if *negated { !expr } else { expr })
        },
        Expr::Substring { expr, start, length } => lower_substring(expr, *start, *length),
        Expr::Lower(expr) => Ok(lower_expr(expr)?.str().lower()),
        Expr::Upper(expr) => Ok(lower_expr(expr)?.str().upper()),
        Expr::Trim { expr, trim_chars } if trim_chars.is_empty() => lower_expr(expr),
        Expr::Trim { expr, trim_chars } => Ok(lower_expr(expr)?.str().strip_chars(trim_chars.clone())),
        Expr::LTrim { expr, trim_chars } if trim_chars.is_empty() => lower_expr(expr),
        Expr::LTrim { expr, trim_chars } => Ok(lower_expr(expr)?.str().lstrip_chars(trim_chars.clone())),
        Expr::RTrim { expr, trim_chars } if trim_chars.is_empty() => lower_expr(expr),
        Expr::RTrim { expr, trim_chars } => Ok(lower_expr(expr)?.str().rstrip_chars(trim_chars.clone())),
        Expr::StringContains { expr, pattern } => Ok(lower_expr(expr)?.str().contains(pattern.clone())),
        Expr::StartsWith { expr, prefix } => Ok(lower_expr(expr)?.str().starts_with(prefix.clone())),
        Expr::EndsWith { expr, suffix } => Ok(lower_expr(expr)?.str().ends_with(suffix.clone())),
        Expr::StringLength { expr, unit, output_type } => lower_string_length(expr, *unit, output_type),
        Expr::StringFunction { function, expr, output_type } => lower_string_function(function, expr, output_type),
        Expr::ListFunction { function, expr, output_type } => lower_list_function(*function, expr, output_type),
        Expr::RegexpReplace { expr, pattern, replacement, replace_all, output_type } => {
            lower_regexp_replace(expr, pattern, replacement, *replace_all, output_type)
        },
        Expr::Concat(exprs) => lower_concat(exprs),
        Expr::Extremum { kind, exprs, output_type } => lower_extremum(*kind, exprs, output_type),
        Expr::Abs(expr) => Ok(lower_expr(expr)?.abs()),
        Expr::UnaryMath { op, expr, output_type } => lower_unary_math(*op, expr, output_type),
        Expr::Round { expr, decimal_places, output_type } => lower_round(expr, *decimal_places, output_type),
        Expr::InList { expr, list, negated } => lower_in_list(expr, list, *negated),
        Expr::IsDistinctFrom { left, right } => {
            Ok(cudf_binary_expr(lower_expr(left)?, BinaryOperator::NullNotEquals, lower_expr(right)?))
        },
        Expr::IsNotDistinctFrom { left, right } => {
            Ok(cudf_binary_expr(lower_expr(left)?, BinaryOperator::NullEquals, lower_expr(right)?))
        },
        Expr::Case { branches, else_expr } => lower_case(branches, else_expr),
        Expr::Extract { field, expr } => lower_extract(*field, expr),
        Expr::DateTrunc { field, expr, output_type } => lower_date_trunc(*field, expr, output_type),
        Expr::Alias { expr, alias } => Ok(lower_expr(expr)?.alias(alias)),
    }
}

/// Casts into the cuDF type of `target_type`. cuDF decimal types carry no
/// precision, so a decimal target passes its declared precision for the range
/// check and rounding of a SQL `CAST`.
fn cast_to_arrow_type(expr: CudfExpr, target_type: &ArrowDataType, target_dtype: cudf::DataType) -> CudfExpr {
    match target_type {
        ArrowDataType::Decimal32(precision, _)
        | ArrowDataType::Decimal64(precision, _)
        | ArrowDataType::Decimal128(precision, _) => expr.cast_decimal(target_dtype, *precision),
        _ => expr.cast(target_dtype),
    }
}

pub(crate) fn lower_filter_predicate_expr(expr: &Expr) -> Result<CudfExpr> {
    match expr {
        Expr::Not(expr) => Ok(!lower_filter_predicate_expr(expr)?),
        Expr::IsNull(expr) => Ok(lower_filter_predicate_expr(expr)?.is_null()),
        Expr::IsNotNull(expr) => Ok(lower_filter_predicate_expr(expr)?.is_not_null()),
        Expr::Binary { left, op, right, output_type } => {
            lower_filter_binary_expr(left, *op, right, output_type.as_ref())
        },
        Expr::InList { expr, list, negated } => lower_filter_in_list(expr, list, *negated),
        Expr::Alias { expr, alias } => Ok(lower_filter_predicate_expr(expr)?.alias(alias)),
        _ => lower_expr(expr),
    }
}

pub(crate) fn lower_projection_output_expr(output: &ProjectionOutput) -> Result<CudfExpr> {
    lower_expr_with_expected_type(&output.expr, Some(output.field.data_type()))
}

fn lower_expr_with_expected_type(expr: &Expr, expected_type: Option<&ArrowDataType>) -> Result<CudfExpr> {
    match expr {
        Expr::Cast { expr, target_type } => {
            if expr_has_declared_type(expr, target_type) {
                return lower_expr_with_expected_type(expr, Some(target_type));
            }
            let target_dtype = cudf_dtype_from_arrow_type(target_type).map_err(|error| {
                cudf_unsupported_type_error(
                    "query_engine.expr.lower_cast",
                    "native execution does not support casts to this target type",
                    error,
                )
                .with_fact("target_type", format!("{target_type:?}"))
            })?;
            Ok(cast_to_arrow_type(lower_expr(expr)?, target_type, target_dtype))
        },
        Expr::TryCast { expr, target_type } => lower_try_cast_expr(expr, target_type),
        Expr::Binary { left, op, right, output_type } => {
            lower_binary_expr_with_expected_type(left, *op, right, output_type.as_ref(), expected_type)
        },
        Expr::Alias { expr, alias } => Ok(lower_expr_with_expected_type(expr, expected_type)?.alias(alias)),
        _ => lower_expr(expr),
    }
}

/// Lower a `TRY_CAST(input AS target_type)` expression to a cudf expression.
///
/// Native execution currently admits only string -> integer try-casts. The IR
/// only carries the target type, so this rejects unsupported targets here;
/// the source type is enforced at runtime by `cudf::Expr::TryCast` eval (and
/// by the adapter-side validator before the IR is built).
fn lower_try_cast_expr(input: &Expr, target_type: &ArrowDataType) -> Result<CudfExpr> {
    if !is_integer_type(target_type) {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedType,
            "query_engine.expr.lower_try_cast",
            "native execution supports TRY_CAST only when the target type is an integer",
        )
        .with_fact("target_type", format!("{target_type:?}")));
    }
    let target_dtype = cudf_dtype_from_arrow_type(target_type).map_err(|error| {
        cudf_unsupported_type_error(
            "query_engine.expr.lower_try_cast",
            "native execution does not support try-casts to this target type",
            error,
        )
        .with_fact("target_type", format!("{target_type:?}"))
    })?;
    Ok(lower_expr(input)?.try_cast(target_dtype))
}

fn is_integer_type(data_type: &ArrowDataType) -> bool {
    matches!(
        data_type,
        ArrowDataType::Int8
            | ArrowDataType::Int16
            | ArrowDataType::Int32
            | ArrowDataType::Int64
            | ArrowDataType::UInt8
            | ArrowDataType::UInt16
            | ArrowDataType::UInt32
            | ArrowDataType::UInt64
    )
}

pub(crate) fn lower_literal(value: &LiteralValue) -> Result<CudfExpr> {
    match cudf_scalar_value(value) {
        Ok(scalar_value) => Ok(lit(scalar_value)),
        Err(UnrepresentableLiteral::Interval) => Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_literal",
            "interval literals must be lowered as part of timestamp/date interval arithmetic",
        )
        .with_fact("literal", value)),
        Err(UnrepresentableLiteral::Null(data_type)) => {
            let dtype = cudf_dtype_from_arrow_type(data_type).map_err(|error| {
                cudf_unsupported_type_error(
                    "query_engine.expr.lower_literal",
                    "native execution does not support typed null literals for this type",
                    error,
                )
                .with_fact("literal", value)
                .with_fact("data_type", format!("{data_type:?}"))
            })?;
            Ok(lit_null(dtype))
        },
    }
}

fn lower_binary_expr(left: &Expr, op: BinaryOp, right: &Expr, output_type: Option<&ArrowDataType>) -> Result<CudfExpr> {
    lower_binary_expr_with_expected_type(left, op, right, output_type, None)
}

fn lower_filter_binary_expr(
    left: &Expr,
    op: BinaryOp,
    right: &Expr,
    output_type: Option<&ArrowDataType>,
) -> Result<CudfExpr> {
    // Filter predicates lower AND/OR through the null-aware AST operators so the
    // post-read FilterNode path matches SQL/Spark 3-valued logic (e.g.
    // `true OR null` is `true`, `false AND null` is `false`). This is the same
    // semantics libcudf's reader_predicate uses (NULL_LOGICAL_*), so a predicate
    // replayed as a FilterNode by `local_parquet_source_reuse` keeps the same row
    // set it would have had as a reader-side filter.
    match op {
        BinaryOp::And | BinaryOp::Or => lower_filter_logical_expr(left, op, right),
        _ => lower_binary_expr(left, op, right, output_type),
    }
}

fn lower_filter_logical_expr(left: &Expr, op: BinaryOp, right: &Expr) -> Result<CudfExpr> {
    let combine_op = match op {
        BinaryOp::And => BinaryOperator::NullLogicalAnd,
        BinaryOp::Or => BinaryOperator::NullLogicalOr,
        _ => unreachable!("filter logical lowering is only used for AND/OR"),
    };
    let mut operands = Vec::new();
    let mut stack = vec![right, left];
    while let Some(expr) = stack.pop() {
        match expr {
            Expr::Binary { left, op: nested_op, right, output_type: None } if *nested_op == op => {
                stack.push(right);
                stack.push(left);
            },
            _ => operands.push(expr),
        }
    }

    let mut lowered = operands.into_iter().map(lower_filter_predicate_expr);
    let first = lowered.next().expect("filter logical expression always has at least two operands")?;
    lowered.try_fold(first, |left, right| Ok(cudf_binary_expr(left, combine_op, right?)))
}

fn lower_binary_expr_with_expected_type(
    left: &Expr,
    op: BinaryOp,
    right: &Expr,
    output_type: Option<&ArrowDataType>,
    expected_type: Option<&ArrowDataType>,
) -> Result<CudfExpr> {
    if let Some((left, right)) = date32_integral_cast_comparison_operands(left, right, op) {
        return lower_binary_with_expected_type(
            lower_expr(left)?,
            op,
            lower_expr(&right)?,
            output_type.or(expected_type),
        );
    }
    let declared_type = output_type.or(expected_type);
    if let Some((months, days, nanoseconds)) = interval_month_day_nano(right) {
        return match op {
            BinaryOp::Add => lower_datetime_interval_offset(left, months, days, nanoseconds),
            BinaryOp::Subtract => {
                let (months, days, nanoseconds) = negate_interval(months, days, nanoseconds)?;
                lower_datetime_interval_offset(left, months, days, nanoseconds)
            },
            _ => lower_binary_with_expected_type(lower_expr(left)?, op, lower_expr(right)?, declared_type),
        };
    }
    if let Some((months, days, nanoseconds)) = interval_month_day_nano(left)
        && matches!(op, BinaryOp::Add)
    {
        return lower_datetime_interval_offset(right, months, days, nanoseconds);
    }
    lower_binary_with_expected_type(lower_expr(left)?, op, lower_expr(right)?, declared_type)
}

fn expr_has_declared_type(expr: &Expr, target_type: &ArrowDataType) -> bool {
    expr_declared_type(expr).is_some_and(|data_type| {
        data_type == *target_type || (is_string_type(&data_type) && is_string_type(target_type))
    })
}

fn expr_declared_type(expr: &Expr) -> Option<ArrowDataType> {
    match expr {
        Expr::Literal(value) => Some(value.data_type()),
        Expr::Cast { target_type, .. } => Some(target_type.clone()),
        Expr::Binary { output_type, .. } => output_type.clone(),
        Expr::Substring { .. } => Some(ArrowDataType::Utf8),
        Expr::StringLength { output_type, .. }
        | Expr::StringFunction { output_type, .. }
        | Expr::ListFunction { output_type, .. }
        | Expr::Extremum { output_type, .. }
        | Expr::RegexpReplace { output_type, .. }
        | Expr::UnaryMath { output_type, .. }
        | Expr::Round { output_type, .. }
        | Expr::DateTrunc { output_type, .. } => Some(output_type.clone()),
        Expr::Extract { .. } => Some(ArrowDataType::Int32),
        Expr::IsDistinctFrom { .. } | Expr::IsNotDistinctFrom { .. } => Some(ArrowDataType::Boolean),
        Expr::Alias { expr, .. } => expr_declared_type(expr),
        _ => None,
    }
}

fn date32_integral_cast_comparison_operands<'a>(
    left: &'a Expr,
    right: &'a Expr,
    op: BinaryOp,
) -> Option<(&'a Expr, Expr)> {
    if !matches!(op, BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq) {
        return None;
    }
    let Expr::Cast { expr, target_type } = left else {
        return None;
    };
    if !matches!(target_type, ArrowDataType::Date32) {
        return None;
    }
    let Expr::Literal(LiteralValue::Date32(value)) = right else {
        return None;
    };
    Some((expr, Expr::Literal(LiteralValue::Int32(*value))))
}

fn lower_datetime_interval_offset(expr: &Expr, months: i32, days: i32, nanoseconds: i64) -> Result<CudfExpr> {
    Ok(lower_expr(expr)?.dt().offset(months, days, nanoseconds))
}

fn negate_interval(months: i32, days: i32, nanoseconds: i64) -> Result<(i32, i32, i64)> {
    let months = months.checked_neg().ok_or_else(|| {
        QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_interval",
            "interval month component cannot be negated without overflow",
        )
        .with_fact("months", months)
    })?;
    let days = days.checked_neg().ok_or_else(|| {
        QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_interval",
            "interval day component cannot be negated without overflow",
        )
        .with_fact("days", days)
    })?;
    let nanoseconds = nanoseconds.checked_neg().ok_or_else(|| {
        QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_interval",
            "interval nanosecond component cannot be negated without overflow",
        )
        .with_fact("nanoseconds", nanoseconds)
    })?;
    Ok((months, days, nanoseconds))
}

fn lower_binary_with_expected_type(
    left: CudfExpr,
    op: BinaryOp,
    right: CudfExpr,
    expected_type: Option<&ArrowDataType>,
) -> Result<CudfExpr> {
    if op == BinaryOp::Divide
        && let Some(expected_type) = expected_type
        && let Some(output_type) = expected_decimal_dtype(expected_type)?
    {
        return Ok(left.binary_op_with_type(right, BinaryOperator::Div, output_type));
    }

    match op {
        BinaryOp::Add => Ok(left + right),
        BinaryOp::Subtract => Ok(left - right),
        BinaryOp::Multiply => Ok(left * right),
        BinaryOp::Divide => Ok(left / right),
        BinaryOp::Modulo => Ok(left % right),
        BinaryOp::Power => Ok(left.pow_checked(right)),
        BinaryOp::BitwiseAnd => Ok(cudf_binary_expr(left, BinaryOperator::BitwiseAnd, right)),
        BinaryOp::BitwiseOr => Ok(cudf_binary_expr(left, BinaryOperator::BitwiseOr, right)),
        BinaryOp::BitwiseXor => Ok(cudf_binary_expr(left, BinaryOperator::BitwiseXor, right)),
        BinaryOp::ShiftLeft => Ok(cudf_binary_expr(left, BinaryOperator::ShiftLeft, right)),
        BinaryOp::ShiftRight => Ok(cudf_binary_expr(left, BinaryOperator::ShiftRight, right)),
        BinaryOp::Eq => Ok(left.eq(right)),
        BinaryOp::NotEq => Ok(left.ne(right)),
        BinaryOp::Lt => Ok(left.lt(right)),
        BinaryOp::LtEq => Ok(left.le(right)),
        BinaryOp::Gt => Ok(left.gt(right)),
        BinaryOp::GtEq => Ok(left.ge(right)),
        BinaryOp::And => Ok(sql_boolean_and(left, right)),
        BinaryOp::Or => Ok(sql_boolean_or(left, right)),
    }
}

fn cudf_binary_expr(left: CudfExpr, op: BinaryOperator, right: CudfExpr) -> CudfExpr {
    CudfExpr::BinaryOp { lhs: Box::new(left), op, rhs: Box::new(right) }
}

fn sql_boolean_and(left: CudfExpr, right: CudfExpr) -> CudfExpr {
    let any_null = left.clone().is_null() | right.clone().is_null();
    when(left.eq(lit(false))).then(lit(false)).otherwise(
        when(right.eq(lit(false)))
            .then(lit(false))
            .otherwise(when(any_null).then(lower_boolean_null_literal()).otherwise(lit(true))),
    )
}

fn sql_boolean_or(left: CudfExpr, right: CudfExpr) -> CudfExpr {
    let any_null = left.clone().is_null() | right.clone().is_null();
    when(left.eq(lit(true))).then(lit(true)).otherwise(
        when(right.eq(lit(true)))
            .then(lit(true))
            .otherwise(when(any_null).then(lower_boolean_null_literal()).otherwise(lit(false))),
    )
}

fn lower_boolean_null_literal() -> CudfExpr {
    lit_null(cudf::DataType::new(cudf::TypeId::Bool8))
}

fn expected_decimal_dtype(expected_type: &ArrowDataType) -> Result<Option<cudf::DataType>> {
    if !matches!(expected_type, ArrowDataType::Decimal128(_, _)) {
        return Ok(None);
    }
    let dtype = cudf_dtype_from_arrow_type(expected_type).map_err(|error| {
        cudf_unsupported_type_error(
            "query_engine.expr.lower_binary",
            "native decimal division output type is not supported",
            error,
        )
        .with_fact("expected_type", format!("{expected_type:?}"))
    })?;
    Ok(Some(dtype))
}

fn lower_string_function(function: &StringFunction, expr: &Expr, output_type: &ArrowDataType) -> Result<CudfExpr> {
    let input = lower_expr(expr)?.str();
    Ok(match function {
        StringFunction::RegexpMatch { pattern } => {
            let pattern = libcudf_regex_pattern(pattern).map_err(|reason| {
                untranslatable_regex_error("query_engine.expr.lower_string_function", "string_function", reason)
            })?;
            input.contains_re(pattern)
        },
        StringFunction::Replace { target, replacement } => input.replace(target.clone(), replacement.clone()),
        StringFunction::SplitPart { delimiter, position } => input.split_part(delimiter.clone(), position - 1),
        StringFunction::Position { substring } => {
            let dtype = declared_output_dtype(output_type, "query_engine.expr.lower_string_function")?;
            (input.find(substring.clone()) + lit(1_i32)).cast(dtype)
        },
        StringFunction::Left { count } => input.slice(StringSliceOptions::new(Some(0), Some(*count))),
        // Position `-0` is the start of the string, not its end.
        StringFunction::Right { count: 0 } => input.slice(StringSliceOptions::new(Some(0), Some(0))),
        StringFunction::Right { count } => input.slice(StringSliceOptions::new(Some(-count), None)),
    })
}

fn lower_list_function(function: ListFunction, expr: &Expr, output_type: &ArrowDataType) -> Result<CudfExpr> {
    let input = lower_expr(expr)?.list();
    Ok(match function {
        // libcudf counts from 0. No list has an element at `i32::MAX`, so that
        // index reads null from every list, as SQL position 0 does.
        ListFunction::Element { index: 0 } => input.element(i32::MAX),
        ListFunction::Element { index } if index > 0 => input.element(index - 1),
        ListFunction::Element { index } => input.element(index),
        ListFunction::Length => {
            input.len().cast(declared_output_dtype(output_type, "query_engine.expr.lower_list_function")?)
        },
    })
}

fn lower_substring(expr: &Expr, start: i32, length: Option<i32>) -> Result<CudfExpr> {
    if start < 1 {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_substring",
            "native substring requires a one-based positive start position",
        )
        .with_fact("start", start));
    }
    if let Some(length) = length
        && length < 0
    {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_substring",
            "native substring requires a non-negative length",
        )
        .with_fact("length", length));
    }

    let zero_based_start = start - 1;
    let stop = length
        .map(|length| {
            zero_based_start.checked_add(length).ok_or_else(|| {
                QueryError::new(
                    QueryErrorCode::UnsupportedExpression,
                    "query_engine.expr.lower_substring",
                    "native substring stop position exceeds i32 range",
                )
                .with_fact("start", start)
                .with_fact("length", length)
            })
        })
        .transpose()?;
    let options = StringSliceOptions::new(Some(zero_based_start), stop);
    Ok(lower_expr(expr)?.str().slice(options))
}

fn lower_string_length(expr: &Expr, unit: StringLengthUnit, output_type: &ArrowDataType) -> Result<CudfExpr> {
    let input = lower_expr(expr)?;
    let length = match unit {
        StringLengthUnit::Characters => input.str().len(),
        StringLengthUnit::Bytes => input.str().byte_count(),
    };
    let target = cudf_dtype_from_arrow_type(output_type).map_err(|error| {
        cudf_unsupported_type_error(
            "query_engine.expr.lower_string_length",
            "native string length output type is not supported",
            error,
        )
        .with_fact("output_type", format!("{output_type:?}"))
    })?;
    Ok(length.cast(target))
}

fn lower_regexp_replace(
    expr: &Expr,
    pattern: &str,
    replacement: &str,
    replace_all: bool,
    output_type: &ArrowDataType,
) -> Result<CudfExpr> {
    let LibcudfRegexReplacement { pattern, template } =
        lower_regex_replacement(pattern, replacement, replace_all, "query_engine.expr.lower_regexp_replace")?;
    let replaced = lower_expr(expr)?.str().replace_with_backrefs(pattern, template);
    if is_string_type(output_type) {
        return Ok(replaced);
    }
    let target = cudf_dtype_from_arrow_type(output_type).map_err(|error| {
        cudf_unsupported_type_error(
            "query_engine.expr.lower_regexp_replace",
            "native REGEXP_REPLACE output type is not supported",
            error,
        )
        .with_fact("output_type", format!("{output_type:?}"))
    })?;
    Ok(replaced.cast(target))
}

/// The libcudf arguments of a `REGEXP_REPLACE`, for both the expression and the
/// prepared projection form.
pub(crate) fn lower_regex_replacement(
    pattern: &str,
    replacement: &str,
    replace_all: bool,
    operation: &'static str,
) -> Result<LibcudfRegexReplacement> {
    libcudf_regex_replacement(pattern, replacement, replace_all)
        .map_err(|reason| untranslatable_regex_error(operation, "regexp_replace", reason))
}

/// Plan validation lowers a filter before the capability check sees it, so the
/// error names the rule and the family as that check does.
fn untranslatable_regex_error(operation: &'static str, family: &'static str, reason: &'static str) -> QueryError {
    QueryError::new(
        QueryErrorCode::UnsupportedExpression,
        operation,
        "regular expression has no libcudf form with the same result",
    )
    .with_fact("reason", reason)
    .with_fact("expression_family", family)
}

fn lower_concat(exprs: &[Expr]) -> Result<CudfExpr> {
    if exprs.is_empty() {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_concat",
            "native CONCAT requires at least one argument",
        ));
    }
    exprs.iter().map(lower_expr).collect::<Result<Vec<_>>>().map(concat)
}

fn lower_round(expr: &Expr, decimal_places: i32, output_type: &ArrowDataType) -> Result<CudfExpr> {
    let dtype = cudf_dtype_from_arrow_type(output_type).map_err(|error| {
        cudf_unsupported_type_error("query_engine.expr.lower_round", "native ROUND output type is not supported", error)
            .with_fact("output_type", format!("{output_type:?}"))
    })?;
    if matches!(output_type, ArrowDataType::Float32 | ArrowDataType::Float64) {
        return lower_float_round(expr, decimal_places).map(|expr| expr.cast(dtype));
    }
    Ok(lower_expr(expr)?.round(decimal_places).cast(dtype))
}

fn declared_output_dtype(output_type: &ArrowDataType, operation: &'static str) -> Result<cudf::DataType> {
    cudf_dtype_from_arrow_type(output_type).map_err(|error| {
        cudf_unsupported_type_error(operation, "native function output type is not supported", error)
            .with_fact("output_type", format!("{output_type:?}"))
    })
}

fn lower_unary_math(op: UnaryMathOp, expr: &Expr, output_type: &ArrowDataType) -> Result<CudfExpr> {
    let dtype = declared_output_dtype(output_type, "query_engine.expr.lower_unary_math")
        .map_err(|error| error.with_fact("function", op.to_string()))?;
    let input = lower_expr(expr)?.cast(dtype);
    let evaluated = match op {
        UnaryMathOp::Negate => -input,
        UnaryMathOp::Sqrt => input.sqrt(),
        UnaryMathOp::Ln => input.log(),
        UnaryMathOp::Exp => input.exp(),
        UnaryMathOp::Floor => input.floor(),
        UnaryMathOp::Ceil => input.ceil(),
    };
    Ok(evaluated.cast(dtype))
}

fn lower_float_round(expr: &Expr, decimal_places: i32) -> Result<CudfExpr> {
    let factor = 10_f64.powi(decimal_places);
    if !factor.is_finite() || factor == 0.0 {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_round",
            "native float ROUND decimal places produce a non-finite scale factor",
        )
        .with_fact("decimal_places", decimal_places));
    }
    let scaled = lower_expr(expr)? * lit(factor);
    let rounded = when(scaled.clone().ge(lit(0.0)))
        .then((scaled.clone() + lit(0.5)).floor())
        .otherwise((scaled - lit(0.5)).ceil());
    Ok(rounded / lit(factor))
}

/// libcudf skips a null operand of `NULL_MAX` and `NULL_MIN`, as SQL does, but
/// its comparison never orders NaN. SQL places NaN above every other value, so
/// `GREATEST` returns a NaN argument first, and `LEAST` returns one only when
/// every other argument is null or NaN.
fn lower_extremum(kind: ExtremumKind, exprs: &[Expr], output_type: &ArrowDataType) -> Result<CudfExpr> {
    let operator = match kind {
        ExtremumKind::Greatest => BinaryOperator::NullMax,
        ExtremumKind::Least => BinaryOperator::NullMin,
    };
    let arguments = exprs.iter().map(lower_expr).collect::<Result<Vec<_>>>()?;
    let is_nan = |value: &CudfExpr| value.clone().ne(value.clone());
    let is_least_of_floats = kind == ExtremumKind::Least && output_type.is_floating();
    let null = lit_null(declared_output_dtype(output_type, "query_engine.expr.lower_extremum")?);
    let ordered = arguments.iter().cloned().map(|argument| {
        if is_least_of_floats { when(is_nan(&argument)).then(null.clone()).otherwise(argument) } else { argument }
    });
    let Some(mut extremum) = ordered.reduce(|left, right| cudf_binary_expr(left, operator, right)) else {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_extremum",
            "native GREATEST and LEAST require at least one argument",
        ));
    };
    if !output_type.is_floating() {
        return Ok(extremum);
    }
    for argument in arguments.into_iter().rev() {
        let returns_nan = match kind {
            ExtremumKind::Greatest => is_nan(&argument),
            ExtremumKind::Least => extremum.clone().is_null() & is_nan(&argument),
        };
        extremum = when(returns_nan).then(argument).otherwise(extremum);
    }
    Ok(extremum)
}

fn lower_in_list(expr: &Expr, list: &[Expr], negated: bool) -> Result<CudfExpr> {
    validate_in_list_literal_values(list)?;
    let values = list.iter().map(lower_expr).collect::<Result<Vec<_>>>()?;
    Ok(if negated { lower_expr(expr)?.is_not_in_list(values) } else { lower_expr(expr)?.is_in_list(values) })
}

fn lower_filter_in_list(expr: &Expr, list: &[Expr], negated: bool) -> Result<CudfExpr> {
    validate_in_list_literal_values(list)?;
    if !ExpressionLoweringPolicy::default().filter_in_list_should_use_row_predicate_tree(list.len()) {
        // Large dynamic-filter keysets are post-decode filters. Keeping them as
        // cudf InList lets cudf use its boolean-mask path and keeps the predicate
        // a single node. A row-predicate OR/AND tree for the same keyset nests
        // once per value.
        return lower_in_list(expr, list, negated);
    }
    let Some((first, rest)) = list.split_first() else {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_filter_in_list",
            "native filter IN list requires at least one value",
        ));
    };

    let op = if negated { BinaryOp::NotEq } else { BinaryOp::Eq };
    let combine_op = if negated { BinaryOperator::NullLogicalAnd } else { BinaryOperator::NullLogicalOr };
    let mut lowered = lower_filter_binary_expr(expr, op, first, Some(&ArrowDataType::Boolean))?;
    for item in rest {
        lowered = cudf_binary_expr(
            lowered,
            combine_op,
            lower_filter_binary_expr(expr, op, item, Some(&ArrowDataType::Boolean))?,
        );
    }
    Ok(lowered)
}

fn validate_in_list_literal_values(list: &[Expr]) -> Result<()> {
    for item in list {
        let Expr::Literal(value) = item else {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedExpression,
                "query_engine.expr.lower_in_list",
                "native IN list values must be literals",
            ));
        };
        if matches!(value, LiteralValue::Null(_)) {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedExpression,
                "query_engine.expr.lower_in_list",
                "native IN list does not yet model SQL null-containing list semantics",
            ));
        }
    }
    Ok(())
}

fn validate_like_escape(escape: &str) -> Result<()> {
    if escape.len() <= 1 && escape.is_ascii() {
        Ok(())
    } else {
        Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_like",
            "native LIKE escape must be empty or one ASCII byte",
        )
        .with_fact("escape", escape))
    }
}

fn lower_case(branches: &[CaseWhen], else_expr: &Expr) -> Result<CudfExpr> {
    let mut branches = branches.iter().rev();
    let Some(last) = branches.next() else {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.expr.lower_case",
            "native CASE requires at least one WHEN branch",
        ));
    };

    let mut lowered = when(lower_expr(&last.when)?).then(lower_expr(&last.then)?).otherwise(lower_expr(else_expr)?);
    for branch in branches {
        lowered = when(lower_expr(&branch.when)?).then(lower_expr(&branch.then)?).otherwise(lowered);
    }
    Ok(lowered)
}

fn lower_extract(field: DatePart, expr: &Expr) -> Result<CudfExpr> {
    let lowered = lower_expr(expr)?;
    let int32 = cudf::DataType::new(cudf::TypeId::Int32);
    let component = |value: CudfExpr| value.cast(int32);
    Ok(match field {
        DatePart::Year => component(lowered.dt().year()),
        DatePart::Month => component(lowered.dt().month()),
        DatePart::Day => component(lowered.dt().day()),
        DatePart::Hour => component(lowered.dt().hour()),
        DatePart::Minute => component(lowered.dt().minute()),
        DatePart::Second => component(lowered.dt().second()),
        // cuDF yields the sub-second segments while the SQL value includes the
        // seconds of the minute, so the arithmetic recombines them.
        DatePart::Millisecond => {
            let seconds = component(lowered.clone().dt().second());
            seconds * lit(1_000_i32) + component(lowered.dt().millisecond())
        },
        DatePart::Microsecond => {
            let seconds = component(lowered.clone().dt().second());
            let milliseconds = component(lowered.clone().dt().millisecond());
            seconds * lit(1_000_000_i32) + milliseconds * lit(1_000_i32) + component(lowered.dt().microsecond())
        },
        DatePart::Quarter => (component(lowered.dt().month()) + lit(2_i32)) / lit(3_i32),
        DatePart::Week | DatePart::Nanosecond => {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedExpression,
                "query_engine.expr.lower_extract",
                "native EXTRACT does not support this field",
            )
            .with_fact("field", field.to_string()));
        },
    })
}

fn lower_date_trunc(field: DatePart, expr: &Expr, output_type: &ArrowDataType) -> Result<CudfExpr> {
    let frequency = match field {
        DatePart::Day => DatetimeRoundingFrequency::Day,
        DatePart::Hour => DatetimeRoundingFrequency::Hour,
        DatePart::Minute => DatetimeRoundingFrequency::Minute,
        DatePart::Second => DatetimeRoundingFrequency::Second,
        DatePart::Millisecond => DatetimeRoundingFrequency::Millisecond,
        DatePart::Microsecond => DatetimeRoundingFrequency::Microsecond,
        DatePart::Nanosecond => DatetimeRoundingFrequency::Nanosecond,
        DatePart::Week => DatetimeRoundingFrequency::Week,
        DatePart::Month => DatetimeRoundingFrequency::Month,
        DatePart::Quarter => DatetimeRoundingFrequency::Quarter,
        DatePart::Year => DatetimeRoundingFrequency::Year,
    };
    if !matches!(output_type, ArrowDataType::Timestamp(_, None)) {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedType,
            "query_engine.expr.lower_date_trunc",
            "native DATE_TRUNC output type is not supported",
        )
        .with_fact("field", field.to_string())
        .with_fact("output_type", format!("{output_type:?}")));
    }
    let target = cudf_dtype_from_arrow_type(output_type).map_err(|error| {
        cudf_unsupported_type_error(
            "query_engine.expr.lower_date_trunc",
            "native DATE_TRUNC output type is not supported",
            error,
        )
        .with_fact("output_type", format!("{output_type:?}"))
    })?;
    Ok(lower_expr(expr)?.dt().floor(frequency).cast(target))
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::Field;

    use super::*;

    fn int64_literals(count: usize) -> Vec<Expr> {
        (0..count).map(|value| Expr::literal(LiteralValue::Int64(value as i64))).collect()
    }

    #[test]
    fn large_filter_in_list_stays_as_cudf_in_list() {
        let predicate = Expr::in_list(
            Expr::column("k"),
            int64_literals(ExpressionLoweringPolicy::DEFAULT_ROW_PREDICATE_IN_LIST_EXPANSION_LIMIT + 1),
        );

        let lowered = lower_filter_predicate_expr(&predicate).unwrap();

        match lowered {
            CudfExpr::InList { values, negated, .. } => {
                assert_eq!(values.len(), ExpressionLoweringPolicy::DEFAULT_ROW_PREDICATE_IN_LIST_EXPANSION_LIMIT + 1);
                assert!(!negated);
            },
            other => panic!("large filter IN list should not expand to row-predicate tree: {}", expr_kind(&other)),
        }
    }

    #[test]
    fn small_filter_in_list_can_use_row_predicate_tree() {
        let predicate = Expr::in_list(Expr::column("k"), int64_literals(2));

        let lowered = lower_filter_predicate_expr(&predicate).unwrap();

        assert!(
            matches!(lowered, CudfExpr::BinaryOp { .. }),
            "small filter IN list should still lower to a row-predicate-friendly tree"
        );
    }

    #[test]
    fn cast_to_decimal_keeps_an_undeclared_division_in_its_operand_type() {
        let decimal = ArrowDataType::Decimal128(5, 1);
        let quotient = Expr::binary(Expr::column("x"), BinaryOp::Divide, Expr::column("y"));
        let cast = Expr::cast(quotient, decimal.clone());
        let output = ProjectionOutput::new(cast.clone(), Field::new("r", decimal, true));

        for lowered in [lower_projection_output_expr(&output).unwrap(), lower_expr(&cast).unwrap()] {
            let CudfExpr::Cast { input, .. } = lowered else {
                panic!("decimal cast should stay a cast: {}", expr_kind(&lowered));
            };
            assert!(
                matches!(*input, CudfExpr::BinaryOp { op: BinaryOperator::Div, .. }),
                "the cast target must not type the division it casts: {}",
                expr_kind(&input)
            );
        }
    }

    fn expr_kind(expr: &CudfExpr) -> &'static str {
        match expr {
            CudfExpr::Column(_) => "column",
            CudfExpr::Literal(_) => "literal",
            CudfExpr::BinaryOp { .. } => "binary_op",
            CudfExpr::BinaryOpWithType { .. } => "binary_op_with_type",
            CudfExpr::PowChecked { .. } => "pow_checked",
            CudfExpr::IsDistinctFrom { .. } => "is_distinct_from",
            CudfExpr::UnaryOp { .. } => "unary_op",
            CudfExpr::Round { .. } => "round",
            CudfExpr::Cast { .. } => "cast",
            CudfExpr::TryCast { .. } => "try_cast",
            CudfExpr::IsNull(_) => "is_null",
            CudfExpr::IsNotNull(_) => "is_not_null",
            CudfExpr::Alias { .. } => "alias",
            CudfExpr::FillNaScalar { .. } => "fill_na_scalar",
            CudfExpr::FillNaExpr { .. } => "fill_na_expr",
            CudfExpr::FillNullPolicy { .. } => "fill_null_policy",
            CudfExpr::Scan { .. } => "scan",
            CudfExpr::Reduce { .. } => "reduce",
            CudfExpr::StringOp { .. } => "string_op",
            CudfExpr::ListOp { .. } => "list_op",
            CudfExpr::StringConcat(_) => "string_concat",
            CudfExpr::DateTimeComponent { .. } => "datetime_component",
            CudfExpr::DateTimeFloor { .. } => "datetime_floor",
            CudfExpr::DateTimeOffset { .. } => "datetime_offset",
            CudfExpr::IfElse { .. } => "if_else",
            CudfExpr::InList { .. } => "in_list",
        }
    }
}
