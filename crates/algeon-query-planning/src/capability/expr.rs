//! Expression-level capability analysis.
//!
//! Classifies whether each native [`Expr`] form is supported and, when not,
//! produces a stable `(reason, expression_family)` rejection for reports.

use super::{
    AggregateExpr, AggregateFunction, BinaryOp, Expr, LiteralValue, NodeId, QueryError, model::CapabilityDecision,
    rejection::Reason,
};
use crate::{
    error::{QueryErrorCode, Result},
    expr::{ColumnQualifier, DatePart, StringFunction, UnaryMathOp},
    regex_pattern::libcudf_regex_pattern,
};

/// Stable report facts for an expression capability miss. Both strings are
/// report contracts: `reason` names the rule, reported as the `rule` fact of
/// a rejection, and `expression_family` the `expr_family` label of the
/// offending form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ExpressionCapabilityRejection {
    reason: &'static str,
    expression_family: &'static str,
}

pub(super) fn expression_rejection_decision(
    node_id: NodeId,
    reason: Reason,
    expression: &Expr,
    rejection: ExpressionCapabilityRejection,
) -> CapabilityDecision {
    CapabilityDecision::rejected(
        reason,
        [
            ("node_id", node_id.to_string()),
            ("rule", rejection.reason.to_string()),
            ("expression_family", rejection.expression_family.to_string()),
            ("expression", expression.to_string()),
        ],
    )
}

/// The error a node rule reports when the backend cannot evaluate `expr`'s
/// form.
pub(crate) fn require_expression_capability(
    result: std::result::Result<(), ExpressionCapabilityRejection>,
    expr: &Expr,
) -> Result<()> {
    result.map_err(|rejection| {
        QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.plan.check_node",
            "native backend does not evaluate this expression form",
        )
        .with_fact("reason", rejection.reason)
        .with_fact("expression_family", rejection.expression_family)
        .with_fact("expression", expr.to_string())
    })
}

/// Whether the native aggregate executors evaluate `aggregate_expr`.
///
/// `DISTINCT` is admitted only on `COUNT`. A literal count-star argument is
/// admitted for a scalar aggregate or a filtered count, where the executor
/// counts rows or filter hits; a grouped unfiltered count must name a column,
/// because the grouped partial aggregate reads its argument column. `NUnique`
/// always needs a value expression.
pub(crate) fn validate_aggregate_expr_capability(
    aggregate_expr: &AggregateExpr,
    is_scalar_aggregate: bool,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    if aggregate_expr.distinct && aggregate_expr.function != AggregateFunction::Count {
        return Err(ExpressionCapabilityRejection {
            reason: "distinct_aggregate_requires_count",
            expression_family: "aggregate",
        });
    }
    if !parameter_is_valid(aggregate_expr) {
        return Err(ExpressionCapabilityRejection {
            reason: "aggregate_parameter_does_not_match_function",
            expression_family: "aggregate",
        });
    }
    if let Some(filter) = &aggregate_expr.filter {
        validate_general_expr_capability(filter).map_err(|rejection| ExpressionCapabilityRejection {
            reason: rejection.reason,
            expression_family: "aggregate_filter",
        })?;
    }
    if (is_scalar_aggregate || aggregate_expr.filter.is_some())
        && aggregate_expr.function == AggregateFunction::Count
        && !aggregate_expr.distinct
        && is_count_star_expr(&aggregate_expr.expr)
    {
        return Ok(());
    }
    if aggregate_expr.function == AggregateFunction::NUnique && is_count_star_expr(&aggregate_expr.expr) {
        return Err(ExpressionCapabilityRejection {
            reason: "nunique_requires_value_expression",
            expression_family: "aggregate",
        });
    }
    validate_column_expr_capability(&aggregate_expr.expr)
}

fn parameter_is_valid(aggregate_expr: &AggregateExpr) -> bool {
    match (aggregate_expr.function, &aggregate_expr.parameter) {
        (AggregateFunction::Percentile, Some(LiteralValue::Float64(fraction))) => (0.0..=1.0).contains(fraction),
        (AggregateFunction::StringAgg, Some(LiteralValue::Utf8(_))) => true,
        (AggregateFunction::Percentile | AggregateFunction::StringAgg, _) => false,
        (_, parameter) => parameter.is_none(),
    }
}

/// A non-null literal, possibly aliased: the planner's count-star argument.
fn is_count_star_expr(expr: &Expr) -> bool {
    matches!(expr, Expr::Literal(value) if !matches!(value, LiteralValue::Null(_)))
        || matches!(expr, Expr::Alias { expr, .. } if is_count_star_expr(expr))
}

pub(super) fn validate_named_column_expr_capability(
    expr: &Expr,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    match expr {
        Expr::Column(_) => Ok(()),
        Expr::Alias { expr, .. } => validate_column_expr_capability(expr),
        _ => Err(ExpressionCapabilityRejection {
            reason: "requires_named_column_expression",
            expression_family: expr_family(expr),
        }),
    }
}

pub(crate) fn validate_column_expr_capability(expr: &Expr) -> std::result::Result<(), ExpressionCapabilityRejection> {
    match expr {
        Expr::Column(_) => Ok(()),
        Expr::Alias { expr, .. } => validate_column_expr_capability(expr),
        _ => Err(ExpressionCapabilityRejection {
            reason: "requires_column_expression",
            expression_family: expr_family(expr),
        }),
    }
}

/// Whether a native projection evaluates `expr` as one output. The general
/// rule applies, and every `REGEXP_REPLACE` must sit where the projection
/// sizes it from an input column; `QueryPlanBuilder::add_projection` moves
/// other placements into earlier projections.
pub(crate) fn validate_projection_output_expr_capability(
    expr: &Expr,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    validate_general_expr_capability(expr)?;
    if expr.projection_evaluates_regexp_replace() {
        Ok(())
    } else {
        Err(ExpressionCapabilityRejection {
            reason: "projection_regexp_replace_requires_column_output",
            expression_family: "regexp_replace",
        })
    }
}

/// Whether the general expression evaluator (filters, projections, aggregate
/// filters) runs `expr`. An interval literal is admitted only as one operand of
/// a datetime `+`/`-`; `IN` lists must be non-empty, literal, and null-free
/// because the evaluator does not model SQL `IN` null semantics.
pub(crate) fn validate_general_expr_capability(expr: &Expr) -> std::result::Result<(), ExpressionCapabilityRejection> {
    match expr {
        Expr::Column(_) => Ok(()),
        Expr::Literal(value) => validate_literal_capability(value, "literal"),
        Expr::Not(expr) | Expr::IsNull(expr) | Expr::IsNotNull(expr) | Expr::Alias { expr, .. } => {
            validate_general_expr_capability(expr)
        },
        Expr::Cast { expr, .. }
        | Expr::TryCast { expr, .. }
        | Expr::Lower(expr)
        | Expr::Upper(expr)
        | Expr::Trim { expr, .. }
        | Expr::LTrim { expr, .. }
        | Expr::RTrim { expr, .. }
        | Expr::StringContains { expr, .. }
        | Expr::StartsWith { expr, .. }
        | Expr::EndsWith { expr, .. }
        | Expr::StringLength { expr, .. } => validate_general_expr_capability(expr),
        Expr::StringFunction { function, expr, .. } => {
            validate_general_expr_capability(expr)?;
            validate_string_function_capability(function)
        },
        Expr::ListFunction { expr, .. } => validate_general_expr_capability(expr),
        Expr::Extremum { exprs, .. } => {
            if exprs.is_empty() {
                return Err(ExpressionCapabilityRejection {
                    reason: "extremum_requires_argument",
                    expression_family: "extremum",
                });
            }
            exprs.iter().try_for_each(validate_general_expr_capability)
        },
        Expr::RegexpReplace { expr, pattern, replacement, .. } => {
            validate_general_expr_capability(expr)?;
            validate_regexp_replace_capability(pattern, replacement)
        },
        Expr::Extract { field, expr } => {
            validate_general_expr_capability(expr)?;
            validate_extract_field_capability(*field)
        },
        Expr::DateTrunc { field, expr, .. } => {
            validate_general_expr_capability(expr)?;
            validate_date_trunc_field_capability(*field)
        },
        Expr::Abs(expr) => validate_general_expr_capability(expr),
        Expr::UnaryMath { expr, .. } => validate_general_expr_capability(expr),
        Expr::Concat(exprs) => {
            if exprs.is_empty() {
                return Err(ExpressionCapabilityRejection {
                    reason: "concat_requires_argument",
                    expression_family: "concat",
                });
            }
            for expr in exprs {
                validate_general_expr_capability(expr)?;
            }
            Ok(())
        },
        Expr::Round { expr, .. } => validate_general_expr_capability(expr),
        Expr::Binary { left, op, right, .. } if expr_is_interval_literal(left) || expr_is_interval_literal(right) => {
            validate_interval_binary_expr_capability(left, *op, right)
        },
        Expr::Binary { left, right, .. } => {
            validate_general_expr_capability(left)?;
            validate_general_expr_capability(right)
        },
        Expr::Like { expr, escape, .. } => {
            validate_general_expr_capability(expr)?;
            if matches!(escape, Some(escape) if escape.len() > 1 || !escape.is_ascii()) {
                return Err(ExpressionCapabilityRejection {
                    reason: "like_escape_must_be_empty_or_one_ascii_byte",
                    expression_family: "like",
                });
            }
            Ok(())
        },
        Expr::Substring { expr, start, length } => {
            validate_general_expr_capability(expr)?;
            if *start < 1 {
                return Err(ExpressionCapabilityRejection {
                    reason: "substring_start_must_be_positive",
                    expression_family: "substring",
                });
            }
            if let Some(length) = length
                && (*length < 0 || start.checked_sub(1).and_then(|start| start.checked_add(*length)).is_none())
            {
                return Err(ExpressionCapabilityRejection {
                    reason: "substring_length_must_be_non_negative_and_in_range",
                    expression_family: "substring",
                });
            }
            Ok(())
        },
        Expr::InList { expr, list, .. } => {
            validate_general_expr_capability(expr)?;
            validate_in_list_capability(list, "in_list")
        },
        Expr::IsDistinctFrom { left, right } | Expr::IsNotDistinctFrom { left, right } => {
            validate_general_expr_capability(left)?;
            validate_general_expr_capability(right)
        },
        Expr::Case { branches, else_expr } => {
            if branches.is_empty() {
                return Err(ExpressionCapabilityRejection {
                    reason: "case_requires_when_branch",
                    expression_family: "case",
                });
            }
            for branch in branches {
                validate_general_expr_capability(&branch.when)?;
                validate_general_expr_capability(&branch.then)?;
            }
            validate_general_expr_capability(else_expr)
        },
    }
}

/// Whether the cuDF mixed join evaluates `expr` while matching.
///
/// The residual is an AST over the two input tables, so every column must be
/// input-qualified to address its table, and only comparisons, boolean logic,
/// arithmetic, strict casts, `IN` lists and fixed-day interval arithmetic are
/// admitted. String functions, `CASE`, null-aware comparison, and calendar
/// intervals have no AST form; see `validate_post_join_residual_expr_capability`
/// for the filter-after-match path that takes some of them.
pub(super) fn validate_join_residual_expr_capability(
    expr: &Expr,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    match expr {
        Expr::Column(column) if matches!(column.qualifier(), Some(ColumnQualifier::Input { index: 0 | 1 })) => Ok(()),
        Expr::Column(_) => Err(ExpressionCapabilityRejection {
            reason: "join_residual_column_must_be_input_qualified",
            expression_family: "column",
        }),
        Expr::Literal(value) => validate_literal_capability(value, "literal"),
        Expr::Not(expr) | Expr::IsNull(expr) | Expr::IsNotNull(expr) | Expr::Alias { expr, .. } => {
            validate_join_residual_expr_capability(expr)
        },
        Expr::Cast { expr, .. } => validate_join_residual_expr_capability(expr),
        // TRY_CAST is rejected from join residuals. Null-on-failure changes the
        // filter semantics compared with strict CAST.
        Expr::TryCast { .. } => Err(ExpressionCapabilityRejection {
            reason: "join_residual_expression_family_not_supported",
            expression_family: expr_family(expr),
        }),
        Expr::Abs(_) | Expr::UnaryMath { .. } | Expr::Round { .. } => Err(ExpressionCapabilityRejection {
            reason: "join_residual_expression_family_not_supported",
            expression_family: expr_family(expr),
        }),
        Expr::Binary { left, op, right, .. } if expr_is_interval_literal(left) || expr_is_interval_literal(right) => {
            validate_join_interval_binary_expr_capability(left, *op, right)
        },
        Expr::Binary { left, right, .. } => {
            validate_join_residual_expr_capability(left)?;
            validate_join_residual_expr_capability(right)
        },
        Expr::InList { expr, list, .. } => {
            validate_join_residual_expr_capability(expr)?;
            validate_in_list_capability(list, "in_list")
        },
        Expr::IsDistinctFrom { .. } | Expr::IsNotDistinctFrom { .. } => Err(ExpressionCapabilityRejection {
            reason: "join_residual_expression_family_not_supported",
            expression_family: expr_family(expr),
        }),
        Expr::Like { .. }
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
        | Expr::Case { .. }
        | Expr::Extract { .. }
        | Expr::DateTrunc { .. } => Err(ExpressionCapabilityRejection {
            reason: "join_residual_expression_family_not_supported",
            expression_family: expr_family(expr),
        }),
    }
}

/// Whether the filter applied over an inner join's matched rows evaluates
/// `expr`. Columns stay input-qualified so the filter can address both sides of
/// the materialized match; the admitted forms are wider than the AST's because
/// the filter runs as ordinary column expressions.
pub(super) fn validate_post_join_residual_expr_capability(
    expr: &Expr,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    match expr {
        Expr::Column(column) if matches!(column.qualifier(), Some(ColumnQualifier::Input { index: 0 | 1 })) => Ok(()),
        Expr::Column(_) => Err(ExpressionCapabilityRejection {
            reason: "join_residual_column_must_be_input_qualified",
            expression_family: "column",
        }),
        Expr::Literal(value) => validate_literal_capability(value, "literal"),
        Expr::Not(expr) | Expr::IsNull(expr) | Expr::IsNotNull(expr) | Expr::Alias { expr, .. } => {
            validate_post_join_residual_expr_capability(expr)
        },
        Expr::Cast { expr, .. }
        | Expr::TryCast { expr, .. }
        | Expr::Lower(expr)
        | Expr::Upper(expr)
        | Expr::StringContains { expr, .. }
        | Expr::StartsWith { expr, .. }
        | Expr::EndsWith { expr, .. }
        | Expr::StringLength { expr, .. }
        | Expr::Abs(expr)
        | Expr::UnaryMath { expr, .. } => validate_post_join_residual_expr_capability(expr),
        Expr::StringFunction { function, expr, .. } => {
            validate_post_join_residual_expr_capability(expr)?;
            validate_string_function_capability(function)
        },
        Expr::ListFunction { expr, .. } => validate_post_join_residual_expr_capability(expr),
        Expr::Extremum { exprs, .. } => {
            if exprs.is_empty() {
                return Err(ExpressionCapabilityRejection {
                    reason: "extremum_requires_argument",
                    expression_family: "extremum",
                });
            }
            exprs.iter().try_for_each(validate_post_join_residual_expr_capability)
        },
        Expr::RegexpReplace { expr, pattern, replacement, .. } => {
            validate_post_join_residual_expr_capability(expr)?;
            validate_regexp_replace_capability(pattern, replacement)
        },
        Expr::Extract { field, expr } => {
            validate_post_join_residual_expr_capability(expr)?;
            validate_post_join_extract_field_capability(*field)
        },
        Expr::Round { expr, .. } => validate_post_join_residual_expr_capability(expr),
        Expr::Concat(exprs) => {
            if exprs.is_empty() {
                return Err(ExpressionCapabilityRejection {
                    reason: "concat_requires_argument",
                    expression_family: "concat",
                });
            }
            for expr in exprs {
                validate_post_join_residual_expr_capability(expr)?;
            }
            Ok(())
        },
        Expr::Binary { left, op, right, .. } if expr_is_interval_literal(left) || expr_is_interval_literal(right) => {
            validate_post_join_interval_binary_expr_capability(left, *op, right)
        },
        Expr::Binary { left, right, .. } => {
            validate_post_join_residual_expr_capability(left)?;
            validate_post_join_residual_expr_capability(right)
        },
        Expr::InList { expr, list, .. } => {
            validate_post_join_residual_expr_capability(expr)?;
            validate_in_list_capability(list, "in_list")
        },
        Expr::IsDistinctFrom { left, right } | Expr::IsNotDistinctFrom { left, right } => {
            validate_post_join_residual_expr_capability(left)?;
            validate_post_join_residual_expr_capability(right)
        },
        Expr::Case { branches, else_expr } => {
            if branches.is_empty() {
                return Err(ExpressionCapabilityRejection {
                    reason: "case_requires_when_branch",
                    expression_family: "case",
                });
            }
            for branch in branches {
                validate_post_join_residual_expr_capability(&branch.when)?;
                validate_post_join_residual_expr_capability(&branch.then)?;
            }
            validate_post_join_residual_expr_capability(else_expr)
        },
        Expr::Like { .. }
        | Expr::Substring { .. }
        | Expr::Trim { .. }
        | Expr::LTrim { .. }
        | Expr::RTrim { .. }
        | Expr::DateTrunc { .. } => Err(ExpressionCapabilityRejection {
            reason: "post_join_residual_expression_family_not_supported",
            expression_family: expr_family(expr),
        }),
    }
}

/// Whether the literal arguments of a string function have a libcudf form with
/// the SQL result. libcudf splits on whitespace for an empty delimiter and
/// rejects an empty replacement target, SQL counts fields from one, and only
/// some regular expressions translate.
fn validate_string_function_capability(
    function: &StringFunction,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    let reason = match function {
        StringFunction::RegexpMatch { pattern } => match libcudf_regex_pattern(pattern) {
            Ok(_) => return Ok(()),
            Err(reason) => reason,
        },
        StringFunction::Replace { target, .. } if target.is_empty() => "replace_target_must_not_be_empty",
        StringFunction::SplitPart { delimiter, .. } if delimiter.is_empty() => "split_part_delimiter_must_not_be_empty",
        StringFunction::SplitPart { position, .. } if *position < 1 => "split_part_position_must_be_positive",
        StringFunction::Left { count } | StringFunction::Right { count } if *count == i32::MIN => {
            "left_right_count_must_be_in_range"
        },
        StringFunction::Replace { .. }
        | StringFunction::SplitPart { .. }
        | StringFunction::Position { .. }
        | StringFunction::Left { .. }
        | StringFunction::Right { .. } => return Ok(()),
    };
    Err(ExpressionCapabilityRejection { reason, expression_family: "string_function" })
}

/// Whether libcudf's back-reference replacement gives the SQL result.
///
/// libcudf replaces every match and SQL replaces the first one, so the pattern
/// must be unable to match twice: it starts with an anchor that every match
/// needs. SQL also reads `$1` and `$$` in a replacement, which libcudf reads
/// differently, and libcudf rejects an empty replacement.
fn validate_regexp_replace_capability(
    pattern: &str,
    replacement: &str,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    let reason = if replacement.is_empty() {
        "regexp_replace_replacement_must_not_be_empty"
    } else if replacement.contains('$') {
        "regexp_replace_replacement_must_not_contain_dollar"
    } else if !pattern.strip_prefix('^').is_some_and(|rest| !rest.starts_with(['*', '+', '?', '{'])) {
        "regexp_replace_pattern_must_start_with_anchor"
    } else if may_have_top_level_alternation(pattern) {
        "regexp_replace_pattern_must_not_alternate_at_top_level"
    } else {
        return Ok(());
    };
    Err(ExpressionCapabilityRejection { reason, expression_family: "regexp_replace" })
}

/// Whether `pattern` has a `|` outside every group and character class. A class
/// that starts with `]` or holds an unescaped `[` ends at different places in
/// different regex dialects, so it counts as an alternation.
fn may_have_top_level_alternation(pattern: &str) -> bool {
    let mut group_depth = 0_usize;
    let mut chars = pattern.chars().peekable();
    while let Some(character) = chars.next() {
        match character {
            '\\' => {
                chars.next();
            },
            '(' => group_depth += 1,
            ')' => group_depth = group_depth.saturating_sub(1),
            '|' if group_depth == 0 => return true,
            '[' => {
                chars.next_if_eq(&'^');
                if chars.peek() == Some(&']') {
                    return true;
                }
                while let Some(member) = chars.next() {
                    match member {
                        '\\' => {
                            chars.next();
                        },
                        '[' => return true,
                        ']' => break,
                        _ => {},
                    }
                }
            },
            _ => {},
        }
    }
    false
}

fn validate_extract_field_capability(field: DatePart) -> std::result::Result<(), ExpressionCapabilityRejection> {
    if DatePart::EXTRACT_FIELDS.contains(&field) {
        Ok(())
    } else {
        Err(ExpressionCapabilityRejection { reason: "extract_field_not_supported", expression_family: "extract" })
    }
}

fn validate_post_join_extract_field_capability(
    field: DatePart,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    if DatePart::POST_JOIN_EXTRACT_FIELDS.contains(&field) {
        Ok(())
    } else {
        Err(ExpressionCapabilityRejection {
            reason: "post_join_extract_field_not_supported",
            expression_family: "extract",
        })
    }
}

fn validate_date_trunc_field_capability(field: DatePart) -> std::result::Result<(), ExpressionCapabilityRejection> {
    if DatePart::DATE_TRUNC_FIELDS.contains(&field) {
        Ok(())
    } else {
        Err(ExpressionCapabilityRejection { reason: "date_trunc_field_not_supported", expression_family: "date_trunc" })
    }
}

fn validate_in_list_capability(
    list: &[Expr],
    expression_family: &'static str,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    if list.is_empty() {
        return Err(ExpressionCapabilityRejection { reason: "in_list_must_not_be_empty", expression_family });
    }
    for item in list {
        let Expr::Literal(value) = item else {
            return Err(ExpressionCapabilityRejection { reason: "in_list_values_must_be_literals", expression_family });
        };
        validate_literal_capability(value, expression_family)?;
        if matches!(value, LiteralValue::Null(_)) {
            return Err(ExpressionCapabilityRejection {
                reason: "in_list_null_semantics_not_modeled",
                expression_family,
            });
        }
    }
    Ok(())
}

fn validate_literal_capability(
    value: &LiteralValue,
    expression_family: &'static str,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    if matches!(value, LiteralValue::IntervalMonthDayNano { .. }) {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_literal_requires_datetime_interval_arithmetic",
            expression_family,
        });
    }
    Ok(())
}

fn validate_interval_binary_expr_capability(
    left: &Expr,
    op: BinaryOp,
    right: &Expr,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    let left_interval = expr_is_interval_literal(left);
    let right_interval = expr_is_interval_literal(right);
    if left_interval == right_interval {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_arithmetic_requires_exactly_one_interval_literal",
            expression_family: "binary",
        });
    }
    if left_interval && op != BinaryOp::Add {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_left_operand_requires_add",
            expression_family: "binary",
        });
    }
    if right_interval && !matches!(op, BinaryOp::Add | BinaryOp::Subtract) {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_right_operand_requires_add_or_subtract",
            expression_family: "binary",
        });
    }
    validate_general_expr_capability(if left_interval { right } else { left })
}

fn validate_join_interval_binary_expr_capability(
    left: &Expr,
    op: BinaryOp,
    right: &Expr,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    let left_interval = expr_is_interval_literal(left);
    let right_interval = expr_is_interval_literal(right);
    if left_interval == right_interval {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_arithmetic_requires_exactly_one_interval_literal",
            expression_family: "binary",
        });
    }
    if left_interval && op != BinaryOp::Add {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_left_operand_requires_add",
            expression_family: "binary",
        });
    }
    if right_interval && !matches!(op, BinaryOp::Add | BinaryOp::Subtract) {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_right_operand_requires_add_or_subtract",
            expression_family: "binary",
        });
    }
    let interval = if left_interval { left } else { right };
    validate_fixed_day_interval_literal(interval)?;
    validate_join_residual_expr_capability(if left_interval { right } else { left })
}

/// The AST adds a fixed duration to a timestamp but has no calendar
/// arithmetic, so a residual interval may carry days only: no months and no
/// sub-day remainder.
fn validate_fixed_day_interval_literal(expr: &Expr) -> std::result::Result<(), ExpressionCapabilityRejection> {
    let Expr::Literal(LiteralValue::IntervalMonthDayNano { months, nanoseconds, .. }) = expr else {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_arithmetic_requires_interval_literal",
            expression_family: "binary",
        });
    };
    const NANOS_PER_DAY: i64 = 86_400_000_000_000;
    if *months != 0 || *nanoseconds % NANOS_PER_DAY != 0 {
        return Err(ExpressionCapabilityRejection {
            reason: "join_residual_interval_requires_fixed_day_resolution",
            expression_family: "binary",
        });
    }
    Ok(())
}

fn validate_post_join_interval_binary_expr_capability(
    left: &Expr,
    op: BinaryOp,
    right: &Expr,
) -> std::result::Result<(), ExpressionCapabilityRejection> {
    let left_interval = expr_is_interval_literal(left);
    let right_interval = expr_is_interval_literal(right);
    if left_interval == right_interval {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_arithmetic_requires_exactly_one_interval_literal",
            expression_family: "binary",
        });
    }
    if left_interval && op != BinaryOp::Add {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_left_operand_requires_add",
            expression_family: "binary",
        });
    }
    if right_interval && !matches!(op, BinaryOp::Add | BinaryOp::Subtract) {
        return Err(ExpressionCapabilityRejection {
            reason: "interval_right_operand_requires_add_or_subtract",
            expression_family: "binary",
        });
    }
    validate_post_join_residual_expr_capability(if left_interval { right } else { left })
}

fn expr_is_interval_literal(expr: &Expr) -> bool {
    matches!(expr, Expr::Literal(LiteralValue::IntervalMonthDayNano { .. }))
}

pub(super) fn expr_family(expr: &Expr) -> &'static str {
    match expr {
        Expr::Column(_) => "column",
        Expr::Literal(_) => "literal",
        Expr::Not(_) => "not",
        Expr::IsNull(_) => "is_null",
        Expr::IsNotNull(_) => "is_not_null",
        Expr::Cast { .. } => "cast",
        Expr::TryCast { .. } => "try_cast",
        Expr::Binary { .. } => "binary",
        Expr::Like { .. } => "like",
        Expr::Substring { .. } => "substring",
        Expr::Lower(_) => "lower",
        Expr::Upper(_) => "upper",
        Expr::Trim { .. } => "trim",
        Expr::LTrim { .. } => "ltrim",
        Expr::RTrim { .. } => "rtrim",
        Expr::StringContains { .. } => "string_contains",
        Expr::StartsWith { .. } => "starts_with",
        Expr::EndsWith { .. } => "ends_with",
        Expr::StringLength { .. } => "string_length",
        Expr::StringFunction { .. } => "string_function",
        Expr::ListFunction { .. } => "list_function",
        Expr::RegexpReplace { .. } => "regexp_replace",
        Expr::Concat(_) => "concat",
        Expr::Extremum { .. } => "extremum",
        Expr::Abs(_) => "abs",
        Expr::UnaryMath { op: UnaryMathOp::Negate, .. } => "negate",
        Expr::UnaryMath { op: UnaryMathOp::Sqrt, .. } => "sqrt",
        Expr::UnaryMath { op: UnaryMathOp::Ln, .. } => "ln",
        Expr::UnaryMath { op: UnaryMathOp::Exp, .. } => "exp",
        Expr::UnaryMath { op: UnaryMathOp::Floor, .. } => "floor",
        Expr::UnaryMath { op: UnaryMathOp::Ceil, .. } => "ceil",
        Expr::Round { .. } => "round",
        Expr::InList { .. } => "in_list",
        Expr::IsDistinctFrom { .. } => "is_distinct_from",
        Expr::IsNotDistinctFrom { .. } => "is_not_distinct_from",
        Expr::Case { .. } => "case",
        Expr::Extract { .. } => "extract",
        Expr::DateTrunc { .. } => "date_trunc",
        Expr::Alias { .. } => "alias",
    }
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::DataType;

    use super::*;

    #[test]
    fn regexp_replace_admits_only_patterns_that_match_once() {
        const ANCHOR: &str = "regexp_replace_pattern_must_start_with_anchor";
        const ALTERNATION: &str = "regexp_replace_pattern_must_not_alternate_at_top_level";
        const DOLLAR: &str = "regexp_replace_replacement_must_not_contain_dollar";
        for (pattern, replacement, reason) in [
            (r"^https?://(?:www\.)?([^/]+)/.*$", r"\1", None),
            ("^a(.*)$", r"\1", None),
            (r"^a\|b", "x", None),
            ("^(a|b)", "x", None),
            ("^[a|(]b", "x", None),
            ("a", "x", Some(ANCHOR)),
            ("(^a)", "x", Some(ANCHOR)),
            ("^*a", "x", Some(ANCHOR)),
            ("^?a", "x", Some(ANCHOR)),
            ("^{0,1}a", "x", Some(ANCHOR)),
            ("^a|b", "x", Some(ALTERNATION)),
            ("^(a)|b", "x", Some(ALTERNATION)),
            ("^[(]a|b", "x", Some(ALTERNATION)),
            ("^[](]|b", "x", Some(ALTERNATION)),
            ("^[[a](]|b", "x", Some(ALTERNATION)),
            (r"^\(a|b", "x", Some(ALTERNATION)),
            ("^(a)", "$1", Some(DOLLAR)),
            ("^a", "$$", Some(DOLLAR)),
            ("^a", "", Some("regexp_replace_replacement_must_not_be_empty")),
        ] {
            let expr = Expr::regexp_replace(Expr::column("s"), pattern, replacement, DataType::Utf8);
            let rejected = validate_general_expr_capability(&expr).err().map(|rejection| rejection.reason);
            assert_eq!(rejected, reason, "{pattern} -> {replacement}");
        }
    }
}
