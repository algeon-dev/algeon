//! Join node validation: key, residual and output projection contracts.
//!
//! Join keys, output columns and residual columns must be input-qualified
//! (`ColumnQualifier::Input` 0 or 1), because both inputs may produce a column
//! of one name; an unqualified or out-of-range qualifier is a malformed plan.
//! A residual predicate is checked against one of two evaluators, chosen by
//! the form `classify_join` assigns. The cuDF mixed join evaluates its
//! residual as an AST expression while matching, and the AST has no string
//! functions, no `CASE`, no temporal casts, compares a `NaN` as distinct from
//! itself, and divides integers without DataFusion's zero and overflow checks
//! (`validate_join_residual_expr`). When the form is `KeyedEquiPostFilter`,
//! the residual instead runs as a column-wise filter over the matched rows of
//! an inner or semi join, and `validate_post_join_residual_expr` admits the wider
//! column-wise set. Execution reads the same classification, so the set
//! validated here is the set that runs.

use std::collections::BTreeSet;

use arrow::datatypes::{DataType as ArrowDataType, SchemaRef};

use super::{
    Expr, QueryError, QueryErrorCode, Result,
    expressions::{
        validate_column, validate_extremum_types, validate_list_function_types, validate_literal,
        validate_string_function_types, validate_unary_math_types,
    },
    types::{
        is_integral_type, require_arithmetic_type, require_boolean, require_comparable_types, require_compatible_types,
        require_date_or_timestamp, require_integral_type, require_power_type, require_remainder_type,
        require_scalar_operator_key, require_scalar_operator_value, require_string,
        temporal_duration_binary_output_type,
    },
};
use crate::{
    backend::AnalysisContext,
    capability::{JoinForm, classify_join, expr_family},
    datatypes::{is_ast_null_aware_comparison_type, is_supported_arrow_cast, is_supported_ast_cast},
    expr::{BinaryOp, ColumnQualifier, ColumnRef, DatePart, LiteralValue, UnaryMathOp, power_operands_can_fail},
    plan::{JoinNode, JoinOutputColumn, JoinSide, JoinType, NodeId},
};

#[expect(
    clippy::too_many_arguments,
    reason = "join validation threads the node identity, both input schemas with their available columns, the output schema, and the backend context"
)]
pub(crate) fn validate_join_capability(
    node_id: NodeId,
    join: &JoinNode,
    left_schema: &SchemaRef,
    left_available: &BTreeSet<String>,
    right_schema: &SchemaRef,
    right_available: &BTreeSet<String>,
    output_schema: &SchemaRef,
    ctx: AnalysisContext<'_>,
) -> Result<()> {
    if join.spec.join_type.is_null_aware() && join.spec.keys.len() != 1 {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "native null-aware joins must be single-key left anti joins",
        )
        .with_fact("join_type", &join.spec.join_type)
        .with_fact("key_count", join.spec.keys.len()));
    }
    if join.spec.join_type == JoinType::Cross && !join.spec.keys.is_empty() {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "native cross join must not carry equality keys",
        )
        .with_fact("key_count", join.spec.keys.len()));
    }
    if join.spec.join_type != JoinType::Cross
        && !keyless_predicate_free_outer_join(join)
        && join.spec.keys.is_empty()
        && join.spec.residual_predicate.is_none()
    {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "native join requires equality keys or a residual predicate",
        ));
    }
    if join.spec.join_type == JoinType::Cross && join.spec.residual_predicate.is_some() {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedOperator,
            "query_engine.join.validate",
            "native cross join execution does not support residual predicates; use conditional join IR instead",
        )
        .with_fact("join_type", &join.spec.join_type));
    }
    // A left join probes with its preserved side, so no executor builds its
    // left input; `classify_join` assigns no form to that spec either.
    if join.spec.join_type == JoinType::Left && join.spec.build_side != JoinSide::Right {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedOperator,
            "query_engine.join.validate",
            "native reusable hash left join execution requires the right side to be the build side",
        )
        .with_fact("join_type", &join.spec.join_type)
        .with_fact("build_side", join.spec.build_side));
    }
    if matches!(join.spec.join_type, JoinType::LeftMark { .. }) && join.spec.build_side != JoinSide::Right {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedOperator,
            "query_engine.join.validate",
            "native left mark join execution requires the right side to be the build side",
        )
        .with_fact("join_type", &join.spec.join_type)
        .with_fact("build_side", join.spec.build_side));
    }
    let mark_column_name = join.spec.join_type.mark_column();
    if let Some(build_artifact_id) = &join.spec.build_artifact_id {
        if build_artifact_id.is_empty() {
            return Err(QueryError::new(
                QueryErrorCode::InvalidPlan,
                "query_engine.join.validate",
                "native reusable hash-join build artifact id must not be empty",
            )
            .with_fact("reason", "empty_build_artifact_id"));
        }
        if join.spec.keys.is_empty() {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedOperator,
                "query_engine.join.validate",
                "native reusable hash-join build artifacts require equality keys",
            )
            .with_fact("build_artifact_id", build_artifact_id)
            .with_fact("join_type", &join.spec.join_type));
        }
        if !matches!(join.spec.join_type, JoinType::Inner | JoinType::Left | JoinType::Full) {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedOperator,
                "query_engine.join.validate",
                "native durable hash-join build artifacts are supported only for reusable hash-join probe types",
            )
            .with_fact("build_artifact_id", build_artifact_id)
            .with_fact("join_type", &join.spec.join_type));
        }
    }

    for key in &join.spec.keys {
        validate_join_column_ref(&key.left, JoinSide::Left)?;
        validate_join_column_ref(&key.right, JoinSide::Right)?;
        let left_type = validate_column(key.left.name(), left_schema, left_available, ctx)?;
        let right_type = validate_column(key.right.name(), right_schema, right_available, ctx)?;
        require_scalar_operator_key(&left_type, "join left key")?;
        require_scalar_operator_key(&right_type, "join right key")?;
        require_comparable_types(&left_type, &right_type)?;
    }
    // The AST checker runs first. Only when it refuses and the join form runs
    // the residual as a post-join filter does the wider checker decide, so an
    // AST-evaluable residual is never reported against the filter rules.
    if let Some(predicate) = &join.spec.residual_predicate {
        let predicate_type = match validate_join_residual_expr(
            predicate,
            left_schema,
            left_available,
            right_schema,
            right_available,
            ctx,
        ) {
            Ok(data_type) => data_type,
            Err(_error)
                if matches!(
                    classify_join(node_id, join, &[left_schema.as_ref(), right_schema.as_ref()]),
                    Ok(JoinForm::KeyedEquiPostFilter)
                ) =>
            {
                validate_post_join_residual_expr(
                    predicate,
                    left_schema,
                    left_available,
                    right_schema,
                    right_available,
                    ctx,
                )?
            },
            Err(error) => return Err(error),
        };
        require_boolean(&predicate_type, "join residual predicate")?;
        validate_join_residual_column_sides(predicate)?;
    }

    validate_join_type_projection(join)?;
    if let Some(mark_column_name) = mark_column_name {
        validate_mark_join_output_projection(join, mark_column_name, left_schema, left_available, output_schema, ctx)?;
    } else {
        validate_join_output_projection(
            &join.spec.output_projection,
            left_schema,
            left_available,
            right_schema,
            right_available,
            output_schema,
            ctx,
        )?;
    }
    Ok(())
}

fn keyless_predicate_free_outer_join(join: &JoinNode) -> bool {
    join.spec.keys.is_empty()
        && join.spec.residual_predicate.is_none()
        && matches!(join.spec.join_type, JoinType::Left | JoinType::Full)
}

fn validate_join_type_projection(join: &JoinNode) -> Result<()> {
    if !matches!(join.spec.join_type, JoinType::LeftSemi | JoinType::LeftAnti { .. } | JoinType::LeftMark { .. }) {
        return Ok(());
    }

    if let Some(output) = join.spec.output_projection.iter().find(|column| column.side == JoinSide::Right) {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "left semi, left anti, and left mark joins can only project left-side output columns",
        )
        .with_fact("join_type", &join.spec.join_type)
        .with_fact("side", output.side)
        .with_fact("column", output.column.name())
        .with_fact("output_name", output.output_name.as_str()));
    }

    Ok(())
}

fn validate_join_column_ref(column: &ColumnRef, side: JoinSide) -> Result<()> {
    let expected_input = match side {
        JoinSide::Left => 0,
        JoinSide::Right => 1,
    };
    match column.qualifier() {
        Some(ColumnQualifier::Input { index }) if *index == expected_input => Ok(()),
        Some(ColumnQualifier::Input { index }) => Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "join column qualifier references the wrong input side",
        )
        .with_fact("column", column.name())
        .with_fact("side", side)
        .with_fact("qualifier_input", *index)
        .with_fact("expected_input", expected_input)),
        Some(qualifier) => Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "join execution requires input-qualified column references",
        )
        .with_fact("column", column.name())
        .with_fact("side", side)
        .with_fact("qualifier", qualifier)),
        None => Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "join execution requires input-qualified column references",
        )
        .with_fact("column", column.name())
        .with_fact("side", side)),
    }
}

fn validate_join_output_projection(
    projection: &[JoinOutputColumn],
    left_schema: &SchemaRef,
    left_available: &BTreeSet<String>,
    right_schema: &SchemaRef,
    right_available: &BTreeSet<String>,
    output_schema: &SchemaRef,
    ctx: AnalysisContext<'_>,
) -> Result<()> {
    let output_names = projection.iter().map(|column| column.output_name.clone()).collect::<Vec<_>>();
    let schema_names = output_schema.fields().iter().map(|field| field.name().clone()).collect::<Vec<_>>();
    if output_names != schema_names {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "join output projection names must match output schema fields",
        )
        .with_fact("projection_output_names", output_names.join(","))
        .with_fact("schema_output_names", schema_names.join(",")));
    }

    for (index, output) in projection.iter().enumerate() {
        validate_join_column_ref(&output.column, output.side)?;
        let (schema, available) = match output.side {
            JoinSide::Left => (left_schema, left_available),
            JoinSide::Right => (right_schema, right_available),
        };
        let data_type = validate_column(output.column.name(), schema, available, ctx)?;
        let expected = output_schema.field(index).data_type();
        if &data_type != expected {
            return Err(QueryError::new(
                QueryErrorCode::InvalidPlan,
                "query_engine.join.validate",
                "join output projection type must match output schema field",
            )
            .with_fact("output_name", output.output_name.as_str())
            .with_fact("column", output.column.name())
            .with_fact("side", output.side)
            .with_fact("column_type", format!("{data_type:?}"))
            .with_fact("output_type", format!("{expected:?}")));
        }
    }
    Ok(())
}

fn validate_mark_join_output_projection(
    join: &JoinNode,
    mark_column_name: &str,
    left_schema: &SchemaRef,
    left_available: &BTreeSet<String>,
    output_schema: &SchemaRef,
    ctx: AnalysisContext<'_>,
) -> Result<()> {
    let expected_output_count = join.spec.output_projection.len() + 1;
    if output_schema.fields().len() != expected_output_count {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "left mark join output schema must have projection columns plus one mark column",
        )
        .with_fact("output_schema_len", output_schema.fields().len())
        .with_fact("expected_output_count", expected_output_count));
    }
    for (index, output) in join.spec.output_projection.iter().enumerate() {
        validate_join_column_ref(&output.column, output.side)?;
        let data_type = validate_column(output.column.name(), left_schema, left_available, ctx)?;
        let schema_field = output_schema.field(index);
        if output.output_name != *schema_field.name() {
            return Err(QueryError::new(
                QueryErrorCode::InvalidPlan,
                "query_engine.join.validate",
                "left mark join output projection name must match output schema field",
            )
            .with_fact("output_name", output.output_name.as_str())
            .with_fact("schema_name", schema_field.name()));
        }
        if &data_type != schema_field.data_type() {
            return Err(QueryError::new(
                QueryErrorCode::InvalidPlan,
                "query_engine.join.validate",
                "left mark join output projection type must match output schema field",
            )
            .with_fact("output_name", output.output_name.as_str())
            .with_fact("column_type", format!("{data_type:?}"))
            .with_fact("output_type", format!("{:?}", schema_field.data_type())));
        }
    }
    let mark_field = output_schema.field(join.spec.output_projection.len());
    if mark_field.name() != mark_column_name {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "left mark join mark column name must match output schema",
        )
        .with_fact("mark_column_name", mark_column_name)
        .with_fact("schema_name", mark_field.name()));
    }
    if *mark_field.data_type() != ArrowDataType::Boolean {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.join.validate",
            "left mark join mark column must be Boolean",
        )
        .with_fact("mark_column_type", format!("{:?}", mark_field.data_type())));
    }
    Ok(())
}

/// A residual that reads only one input is a filter that belongs below the
/// join; evaluating it per candidate pair inside the mixed join would repeat
/// the work once for every row of the other side.
fn validate_join_residual_column_sides(expr: &Expr) -> Result<()> {
    let mut left = false;
    let mut right = false;
    let mut collect = |input, _name: &str| match input {
        0 => left = true,
        1 => right = true,
        _ => unreachable!("join residual walker only yields binary input columns"),
    };
    walk_join_residual_column_sides(
        expr,
        "query_engine.join.validate_residual",
        "join residual column must be input-qualified",
        &mut collect,
    )?;
    if !left || !right {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "native join residual predicates must reference at least one column from each input",
        )
        .with_fact("expression_family", expr_family(expr))
        .with_fact("expression", expr)
        .with_fact("references_left", left)
        .with_fact("references_right", right));
    }
    Ok(())
}

/// Visits every column of a join residual predicate with its input index.
///
/// A column that is not qualified with input 0 or 1 names no input of a
/// binary join, so the plan is malformed (`InvalidPlan`); `on_input` only ever
/// sees those two indices.
pub(crate) fn walk_join_residual_column_sides(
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
            qualifier => Err(QueryError::new(QueryErrorCode::InvalidPlan, operation, bad_qualifier_message)
                .with_fact("column", column.name())
                .with_fact("qualifier", qualifier.map(ToString::to_string).unwrap_or_else(|| "none".to_string()))),
        },
        Expr::Literal(_) => Ok(()),
        Expr::Not(inner)
        | Expr::IsNull(inner)
        | Expr::IsNotNull(inner)
        | Expr::Cast { expr: inner, .. }
        | Expr::TryCast { expr: inner, .. }
        | Expr::Like { expr: inner, .. }
        | Expr::Substring { expr: inner, .. }
        | Expr::Lower(inner)
        | Expr::Upper(inner)
        | Expr::Trim { expr: inner, .. }
        | Expr::LTrim { expr: inner, .. }
        | Expr::RTrim { expr: inner, .. }
        | Expr::StringContains { expr: inner, .. }
        | Expr::StartsWith { expr: inner, .. }
        | Expr::EndsWith { expr: inner, .. }
        | Expr::StringLength { expr: inner, .. }
        | Expr::StringFunction { expr: inner, .. }
        | Expr::ListFunction { expr: inner, .. }
        | Expr::RegexpReplace { expr: inner, .. }
        | Expr::Extract { expr: inner, .. }
        | Expr::DateTrunc { expr: inner, .. }
        | Expr::Abs(inner)
        | Expr::UnaryMath { expr: inner, .. }
        | Expr::Round { expr: inner, .. }
        | Expr::Alias { expr: inner, .. } => {
            walk_join_residual_column_sides(inner, operation, bad_qualifier_message, on_input)
        },
        Expr::Binary { left, right, .. }
        | Expr::IsDistinctFrom { left, right }
        | Expr::IsNotDistinctFrom { left, right } => {
            walk_join_residual_column_sides(left, operation, bad_qualifier_message, on_input)?;
            walk_join_residual_column_sides(right, operation, bad_qualifier_message, on_input)
        },
        Expr::InList { expr, list, .. } => {
            walk_join_residual_column_sides(expr, operation, bad_qualifier_message, on_input)?;
            for item in list {
                walk_join_residual_column_sides(item, operation, bad_qualifier_message, on_input)?;
            }
            Ok(())
        },
        Expr::Concat(exprs) | Expr::Extremum { exprs, .. } => {
            for expr in exprs {
                walk_join_residual_column_sides(expr, operation, bad_qualifier_message, on_input)?;
            }
            Ok(())
        },
        Expr::Case { branches, else_expr } => {
            for branch in branches {
                walk_join_residual_column_sides(&branch.when, operation, bad_qualifier_message, on_input)?;
                walk_join_residual_column_sides(&branch.then, operation, bad_qualifier_message, on_input)?;
            }
            walk_join_residual_column_sides(else_expr, operation, bad_qualifier_message, on_input)
        },
    }
}

/// Type check of a residual the cuDF mixed join evaluates as an AST expression
/// while matching. The AST admits columns, literals, `NOT`, null tests,
/// numeric casts (`is_supported_ast_cast`), arithmetic without integer
/// division, comparison, null-aware comparison of non-floating-point operands
/// (`is_ast_null_aware_comparison_type`), boolean logic, literal `IN` lists
/// and fixed-day `Date32` interval arithmetic. Every other family is
/// `UnsupportedExpression` here and may still run through the post-join filter
/// path.
fn validate_join_residual_expr(
    expr: &Expr,
    left_schema: &SchemaRef,
    left_available: &BTreeSet<String>,
    right_schema: &SchemaRef,
    right_available: &BTreeSet<String>,
    ctx: AnalysisContext<'_>,
) -> Result<ArrowDataType> {
    match expr {
        Expr::Column(column) => match column.qualifier() {
            Some(ColumnQualifier::Input { index: 0 }) => {
                validate_column(column.name(), left_schema, left_available, ctx)
            },
            Some(ColumnQualifier::Input { index: 1 }) => {
                validate_column(column.name(), right_schema, right_available, ctx)
            },
            qualifier => Err(QueryError::new(
                QueryErrorCode::InvalidPlan,
                "query_engine.join.validate_residual",
                "join residual column must be input-qualified",
            )
            .with_fact("column", column.name())
            .with_fact("qualifier", qualifier.map(ToString::to_string).unwrap_or_else(|| "none".to_string()))),
        },
        Expr::Literal(LiteralValue::Null(data_type)) => Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "native join residual AST has no NULL literal",
        )
        .with_fact("expression_family", expr_family(expr))
        .with_fact("expression", expr)
        .with_fact("data_type", format!("{data_type:?}"))),
        Expr::Literal(value) => validate_literal(value, ctx),
        Expr::Not(expr) => {
            let data_type =
                validate_join_residual_expr(expr, left_schema, left_available, right_schema, right_available, ctx)?;
            require_boolean(&data_type, "join residual NOT argument")?;
            Ok(ArrowDataType::Boolean)
        },
        Expr::IsNull(expr) | Expr::IsNotNull(expr) => {
            let data_type =
                validate_join_residual_expr(expr, left_schema, left_available, right_schema, right_available, ctx)?;
            require_scalar_operator_value(&data_type, "join residual IS NULL input")?;
            Ok(ArrowDataType::Boolean)
        },
        Expr::Cast { expr, target_type } => {
            let source_type =
                validate_join_residual_expr(expr, left_schema, left_available, right_schema, right_available, ctx)?;
            if !is_supported_ast_cast(&source_type, target_type, ctx.backend()) {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedExpression,
                    "query_engine.join.validate_residual",
                    "native join residual cast is not supported by the cudf AST contract",
                )
                .with_fact("source_type", format!("{source_type:?}"))
                .with_fact("target_type", format!("{target_type:?}")));
            }
            Ok(target_type.clone())
        },
        Expr::Binary { left, op, right, .. } if expr_is_interval_literal(left) || expr_is_interval_literal(right) => {
            validate_join_interval_binary_expr(
                left,
                *op,
                right,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )
        },
        Expr::Binary { left, op, right, .. } => {
            let left_type =
                validate_join_residual_expr(left, left_schema, left_available, right_schema, right_available, ctx)?;
            let right_type =
                validate_join_residual_expr(right, left_schema, left_available, right_schema, right_available, ctx)?;
            match op {
                BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply | BinaryOp::Divide => {
                    require_arithmetic_type(&left_type, "join residual arithmetic left operand")?;
                    require_arithmetic_type(&right_type, "join residual arithmetic right operand")?;
                    require_compatible_types(&left_type, &right_type, "join residual arithmetic operands", ctx)?;
                    if *op == BinaryOp::Divide {
                        require_no_ast_integer_division(&left_type)?;
                    }
                    Ok(left_type)
                },
                BinaryOp::Modulo => {
                    require_integral_type(&left_type, "join residual modulo left operand")?;
                    require_integral_type(&right_type, "join residual modulo right operand")?;
                    require_compatible_types(&left_type, &right_type, "join residual modulo operands", ctx)?;
                    require_no_ast_integer_division(&left_type)?;
                    Ok(left_type)
                },
                BinaryOp::Power => {
                    require_power_type(&left_type, "join residual POWER base")?;
                    require_power_type(&right_type, "join residual POWER exponent")?;
                    require_no_ast_checked_power(left, right)?;
                    Ok(ArrowDataType::Float64)
                },
                BinaryOp::BitwiseAnd | BinaryOp::BitwiseOr | BinaryOp::BitwiseXor => {
                    require_integral_type(&left_type, "join residual bitwise left operand")?;
                    require_integral_type(&right_type, "join residual bitwise right operand")?;
                    require_compatible_types(&left_type, &right_type, "join residual bitwise operands", ctx)?;
                    Ok(left_type)
                },
                BinaryOp::ShiftLeft | BinaryOp::ShiftRight => Err(QueryError::new(
                    QueryErrorCode::UnsupportedExpression,
                    "query_engine.join.validate_residual",
                    "native join residual AST does not support bit-shift operators",
                )
                .with_fact("operator", op.to_string())),
                BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => {
                    require_comparable_types(&left_type, &right_type)?;
                    Ok(ArrowDataType::Boolean)
                },
                BinaryOp::And | BinaryOp::Or => {
                    require_boolean(&left_type, "join residual logical left operand")?;
                    require_boolean(&right_type, "join residual logical right operand")?;
                    Ok(ArrowDataType::Boolean)
                },
            }
        },
        Expr::InList { expr, list, .. } => {
            let expr_type =
                validate_join_residual_expr(expr, left_schema, left_available, right_schema, right_available, ctx)?;
            if list.is_empty() {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedExpression,
                    "query_engine.join.validate_residual",
                    "native join residual IN list must not be empty",
                ));
            }
            for item in list {
                let Expr::Literal(value) = item else {
                    return Err(QueryError::new(
                        QueryErrorCode::UnsupportedExpression,
                        "query_engine.join.validate_residual",
                        "native join residual IN list values must be literals",
                    ));
                };
                if matches!(value, LiteralValue::Null(_)) {
                    return Err(QueryError::new(
                        QueryErrorCode::UnsupportedExpression,
                        "query_engine.join.validate_residual",
                        "native join residual IN list does not yet model SQL null-containing list semantics",
                    ));
                }
                let item_type = validate_literal(value, ctx)?;
                require_compatible_types(&expr_type, &item_type, "join residual IN list value", ctx)?;
            }
            Ok(ArrowDataType::Boolean)
        },
        Expr::IsDistinctFrom { left, right } | Expr::IsNotDistinctFrom { left, right } => {
            let left_type =
                validate_join_residual_expr(left, left_schema, left_available, right_schema, right_available, ctx)?;
            let right_type =
                validate_join_residual_expr(right, left_schema, left_available, right_schema, right_available, ctx)?;
            require_comparable_types(&left_type, &right_type)?;
            if !is_ast_null_aware_comparison_type(&left_type) || !is_ast_null_aware_comparison_type(&right_type) {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedType,
                    "query_engine.join.validate_residual",
                    "native join residual AST compares NaN as distinct from itself, unlike DataFusion",
                )
                .with_fact("reason", "join_residual_null_aware_float_comparison_unsupported")
                .with_fact("left_type", format!("{left_type:?}"))
                .with_fact("right_type", format!("{right_type:?}")));
            }
            Ok(ArrowDataType::Boolean)
        },
        Expr::Alias { expr, .. } => {
            validate_join_residual_expr(expr, left_schema, left_available, right_schema, right_available, ctx)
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
        | Expr::DateTrunc { .. } => Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "native join residual predicates do not yet support this expression family",
        )
        .with_fact("expression_family", expr_family(expr))
        .with_fact("expression", expr)),
    }
}

/// Type check of a residual that runs as a column-wise filter over the matched
/// rows of an inner or semi join (`JoinForm::KeyedEquiPostFilter`). The admitted set is
/// the single-input expression set with both inputs' columns in scope; the
/// declared output type of a binary arithmetic node is kept, since it carries
/// the decimal division scale.
fn validate_post_join_residual_expr(
    expr: &Expr,
    left_schema: &SchemaRef,
    left_available: &BTreeSet<String>,
    right_schema: &SchemaRef,
    right_available: &BTreeSet<String>,
    ctx: AnalysisContext<'_>,
) -> Result<ArrowDataType> {
    match expr {
        Expr::Column(column) => match column.qualifier() {
            Some(ColumnQualifier::Input { index: 0 }) => {
                validate_column(column.name(), left_schema, left_available, ctx)
            },
            Some(ColumnQualifier::Input { index: 1 }) => {
                validate_column(column.name(), right_schema, right_available, ctx)
            },
            qualifier => Err(QueryError::new(
                QueryErrorCode::InvalidPlan,
                "query_engine.join.validate_residual",
                "post-join residual column must be input-qualified",
            )
            .with_fact("column", column.name())
            .with_fact("qualifier", qualifier.map(ToString::to_string).unwrap_or_else(|| "none".to_string()))),
        },
        Expr::Literal(value) => validate_literal(value, ctx),
        Expr::Not(expr) => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            require_boolean(&data_type, "post-join residual NOT argument")?;
            Ok(ArrowDataType::Boolean)
        },
        Expr::IsNull(expr) | Expr::IsNotNull(expr) => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            require_scalar_operator_value(&data_type, "post-join residual IS NULL input")?;
            Ok(ArrowDataType::Boolean)
        },
        Expr::Cast { expr, target_type } => {
            let source_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            if !is_supported_arrow_cast(&source_type, target_type, ctx.backend()) {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedType,
                    "query_engine.join.validate_residual",
                    "native post-join residual cast source and target types are not supported",
                )
                .with_fact("source_type", format!("{source_type:?}"))
                .with_fact("target_type", format!("{target_type:?}")));
            }
            Ok(target_type.clone())
        },
        Expr::Lower(expr) | Expr::Upper(expr) => validate_post_join_string_unary_expr(
            expr,
            left_schema,
            left_available,
            right_schema,
            right_available,
            "post-join residual string case input",
            ctx,
        ),
        Expr::StringContains { expr, .. } | Expr::StartsWith { expr, .. } | Expr::EndsWith { expr, .. } => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            require_string(&data_type, "post-join residual string predicate input")?;
            Ok(ArrowDataType::Boolean)
        },
        Expr::StringLength { expr, output_type, .. } => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            require_string(&data_type, "post-join residual string length input")?;
            require_integral_type(output_type, "post-join residual string length output")?;
            Ok(output_type.clone())
        },
        Expr::StringFunction { function, expr, output_type } => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            validate_string_function_types(function, &data_type, output_type)?;
            Ok(output_type.clone())
        },
        Expr::ListFunction { function, expr, output_type } => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            validate_list_function_types(function, &data_type, output_type)?;
            Ok(output_type.clone())
        },
        Expr::Extremum { exprs, output_type, .. } => {
            for expr in exprs {
                let data_type = validate_post_join_residual_expr(
                    expr,
                    left_schema,
                    left_available,
                    right_schema,
                    right_available,
                    ctx,
                )?;
                validate_extremum_types(&data_type, output_type)?;
            }
            Ok(output_type.clone())
        },
        Expr::RegexpReplace { expr, output_type, .. } => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            require_string(&data_type, "post-join residual REGEXP_REPLACE input")?;
            require_string(output_type, "post-join residual REGEXP_REPLACE output")?;
            Ok(output_type.clone())
        },
        Expr::Extract { field, expr } => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            if !DatePart::POST_JOIN_EXTRACT_FIELDS.contains(field) {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedExpression,
                    "query_engine.join.validate_residual",
                    "post-join residual EXTRACT does not support this field",
                )
                .with_fact("field", field.to_string()));
            }
            require_date_or_timestamp(&data_type, "post-join residual EXTRACT input")?;
            Ok(ArrowDataType::Int32)
        },
        Expr::Abs(expr) => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            require_arithmetic_type(&data_type, "post-join residual ABS input")?;
            Ok(data_type)
        },
        Expr::UnaryMath { op, expr, output_type } => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            let (input_context, output_context) = post_join_residual_unary_math_type_contexts(*op);
            validate_unary_math_types(*op, &data_type, output_type)?;
            require_arithmetic_type(&data_type, input_context)?;
            require_arithmetic_type(output_type, output_context)?;
            Ok(output_type.clone())
        },
        Expr::Round { expr, output_type, .. } => {
            let data_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            require_arithmetic_type(&data_type, "post-join residual ROUND input")?;
            require_arithmetic_type(output_type, "post-join residual ROUND output")?;
            Ok(output_type.clone())
        },
        Expr::Concat(exprs) => {
            if exprs.is_empty() {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedExpression,
                    "query_engine.join.validate_residual",
                    "post-join residual CONCAT requires at least one argument",
                ));
            }
            let mut output_type = ArrowDataType::Utf8;
            for expr in exprs {
                let data_type = validate_post_join_residual_expr(
                    expr,
                    left_schema,
                    left_available,
                    right_schema,
                    right_available,
                    ctx,
                )?;
                require_string(&data_type, "post-join residual CONCAT input")?;
                if data_type == ArrowDataType::Utf8View {
                    output_type = ArrowDataType::Utf8View;
                } else if data_type == ArrowDataType::LargeUtf8 && output_type != ArrowDataType::Utf8View {
                    output_type = ArrowDataType::LargeUtf8;
                }
            }
            Ok(output_type)
        },
        Expr::Binary { left, op, right, .. } if expr_is_interval_literal(left) || expr_is_interval_literal(right) => {
            validate_post_join_interval_binary_expr(
                left,
                *op,
                right,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )
        },
        Expr::Binary { left, op, right, output_type } => {
            let left_type = validate_post_join_residual_expr(
                left,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            let right_type = validate_post_join_residual_expr(
                right,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            // Temporal arithmetic is resolved before the arithmetic rules
            // below, which would reject a timestamp or duration operand.
            if let Some(output_type) = temporal_duration_binary_output_type(*op, &left_type, &right_type)? {
                return Ok(output_type);
            }
            match op {
                BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply | BinaryOp::Divide => {
                    require_arithmetic_type(&left_type, "post-join residual arithmetic left operand")?;
                    require_arithmetic_type(&right_type, "post-join residual arithmetic right operand")?;
                    require_compatible_types(&left_type, &right_type, "post-join residual arithmetic operands", ctx)?;
                    Ok(output_type.clone().unwrap_or(left_type))
                },
                BinaryOp::Modulo => {
                    require_remainder_type(&left_type, "post-join residual modulo left operand")?;
                    require_remainder_type(&right_type, "post-join residual modulo right operand")?;
                    require_compatible_types(&left_type, &right_type, "post-join residual modulo operands", ctx)?;
                    Ok(left_type)
                },
                BinaryOp::Power => {
                    require_power_type(&left_type, "post-join residual POWER base")?;
                    require_power_type(&right_type, "post-join residual POWER exponent")?;
                    Ok(ArrowDataType::Float64)
                },
                BinaryOp::BitwiseAnd
                | BinaryOp::BitwiseOr
                | BinaryOp::BitwiseXor
                | BinaryOp::ShiftLeft
                | BinaryOp::ShiftRight => {
                    require_integral_type(&left_type, "post-join residual bitwise left operand")?;
                    require_integral_type(&right_type, "post-join residual bitwise right operand")?;
                    require_compatible_types(&left_type, &right_type, "post-join residual bitwise operands", ctx)?;
                    Ok(left_type)
                },
                BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => {
                    require_comparable_types(&left_type, &right_type)?;
                    Ok(ArrowDataType::Boolean)
                },
                BinaryOp::And | BinaryOp::Or => {
                    require_boolean(&left_type, "post-join residual logical left operand")?;
                    require_boolean(&right_type, "post-join residual logical right operand")?;
                    Ok(ArrowDataType::Boolean)
                },
            }
        },
        Expr::IsDistinctFrom { left, right } | Expr::IsNotDistinctFrom { left, right } => {
            let left_type = validate_post_join_residual_expr(
                left,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            let right_type = validate_post_join_residual_expr(
                right,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            require_comparable_types(&left_type, &right_type)?;
            Ok(ArrowDataType::Boolean)
        },
        Expr::InList { expr, list, .. } => {
            let expr_type = validate_post_join_residual_expr(
                expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            if list.is_empty() {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedExpression,
                    "query_engine.join.validate_residual",
                    "post-join residual IN list must not be empty",
                ));
            }
            for item in list {
                let Expr::Literal(value) = item else {
                    return Err(QueryError::new(
                        QueryErrorCode::UnsupportedExpression,
                        "query_engine.join.validate_residual",
                        "post-join residual IN list values must be literals",
                    ));
                };
                if matches!(value, LiteralValue::Null(_)) {
                    return Err(QueryError::new(
                        QueryErrorCode::UnsupportedExpression,
                        "query_engine.join.validate_residual",
                        "post-join residual IN list does not yet model SQL null-containing list semantics",
                    ));
                }
                let item_type = validate_literal(value, ctx)?;
                require_compatible_types(&expr_type, &item_type, "post-join residual IN list value", ctx)?;
            }
            Ok(ArrowDataType::Boolean)
        },
        Expr::Case { branches, else_expr } => {
            if branches.is_empty() {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedExpression,
                    "query_engine.join.validate_residual",
                    "post-join residual CASE requires at least one WHEN branch",
                ));
            }
            let else_type = validate_post_join_residual_expr(
                else_expr,
                left_schema,
                left_available,
                right_schema,
                right_available,
                ctx,
            )?;
            for branch in branches {
                let when_type = validate_post_join_residual_expr(
                    &branch.when,
                    left_schema,
                    left_available,
                    right_schema,
                    right_available,
                    ctx,
                )?;
                require_boolean(&when_type, "post-join residual CASE WHEN predicate")?;
                let then_type = validate_post_join_residual_expr(
                    &branch.then,
                    left_schema,
                    left_available,
                    right_schema,
                    right_available,
                    ctx,
                )?;
                require_compatible_types(&else_type, &then_type, "post-join residual CASE branch result", ctx)?;
            }
            Ok(else_type)
        },
        Expr::Alias { expr, .. } => {
            validate_post_join_residual_expr(expr, left_schema, left_available, right_schema, right_available, ctx)
        },
        Expr::TryCast { .. }
        | Expr::Like { .. }
        | Expr::Substring { .. }
        | Expr::Trim { .. }
        | Expr::LTrim { .. }
        | Expr::RTrim { .. }
        | Expr::DateTrunc { .. } => Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "post-join residual predicates do not yet support this expression family",
        )
        .with_fact("expression_family", expr_family(expr))
        .with_fact("expression", expr)),
    }
}

fn validate_post_join_string_unary_expr(
    expr: &Expr,
    left_schema: &SchemaRef,
    left_available: &BTreeSet<String>,
    right_schema: &SchemaRef,
    right_available: &BTreeSet<String>,
    context: &'static str,
    ctx: AnalysisContext<'_>,
) -> Result<ArrowDataType> {
    let data_type =
        validate_post_join_residual_expr(expr, left_schema, left_available, right_schema, right_available, ctx)?;
    require_string(&data_type, context)?;
    Ok(data_type)
}

#[expect(
    clippy::too_many_arguments,
    reason = "expression/join residual validation threads the shared schema pair plus the backend context"
)]
fn validate_join_interval_binary_expr(
    left: &Expr,
    op: BinaryOp,
    right: &Expr,
    left_schema: &SchemaRef,
    left_available: &BTreeSet<String>,
    right_schema: &SchemaRef,
    right_available: &BTreeSet<String>,
    ctx: AnalysisContext<'_>,
) -> Result<ArrowDataType> {
    let left_interval = expr_is_interval_literal(left);
    let right_interval = expr_is_interval_literal(right);
    if left_interval == right_interval {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "join residual interval arithmetic requires exactly one interval literal operand",
        ));
    }
    let interval = if left_interval { left } else { right };
    validate_fixed_day_interval_literal(interval)?;
    let operand = if left_interval {
        if op != BinaryOp::Add {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedExpression,
                "query_engine.join.validate_residual",
                "join residual interval arithmetic supports interval + datetime but not interval minus datetime",
            ));
        }
        right
    } else {
        if !matches!(op, BinaryOp::Add | BinaryOp::Subtract) {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedExpression,
                "query_engine.join.validate_residual",
                "join residual interval arithmetic supports only datetime plus/minus interval",
            ));
        }
        left
    };
    // The AST has no timestamp arithmetic. A Date32 plus a whole number of
    // days is an integer add on the day count, which is why the interval must
    // carry no months and a day-resolution nanosecond part.
    let operand_type =
        validate_join_residual_expr(operand, left_schema, left_available, right_schema, right_available, ctx)?;
    if operand_type != ArrowDataType::Date32 {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "join residual AST interval arithmetic currently supports only Date32 fixed-day operands",
        )
        .with_fact("operand_type", format!("{operand_type:?}")));
    }
    Ok(operand_type)
}

#[expect(
    clippy::too_many_arguments,
    reason = "expression/join residual validation threads the shared schema pair plus the backend context"
)]
fn validate_post_join_interval_binary_expr(
    left: &Expr,
    op: BinaryOp,
    right: &Expr,
    left_schema: &SchemaRef,
    left_available: &BTreeSet<String>,
    right_schema: &SchemaRef,
    right_available: &BTreeSet<String>,
    ctx: AnalysisContext<'_>,
) -> Result<ArrowDataType> {
    let left_interval = expr_is_interval_literal(left);
    let right_interval = expr_is_interval_literal(right);
    if left_interval == right_interval {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "post-join residual interval arithmetic requires exactly one interval literal operand",
        ));
    }
    let operand = if left_interval {
        if op != BinaryOp::Add {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedExpression,
                "query_engine.join.validate_residual",
                "post-join residual interval arithmetic supports interval + datetime but not interval minus datetime",
            ));
        }
        right
    } else {
        if !matches!(op, BinaryOp::Add | BinaryOp::Subtract) {
            return Err(QueryError::new(
                QueryErrorCode::UnsupportedExpression,
                "query_engine.join.validate_residual",
                "post-join residual interval arithmetic supports only datetime plus/minus interval",
            ));
        }
        right_interval.then_some(()).expect("right interval was checked above");
        left
    };
    let operand_type =
        validate_post_join_residual_expr(operand, left_schema, left_available, right_schema, right_available, ctx)?;
    require_date_or_timestamp(&operand_type, "post-join residual interval datetime operand")?;
    Ok(operand_type)
}

fn expr_is_interval_literal(expr: &Expr) -> bool {
    matches!(expr, Expr::Literal(LiteralValue::IntervalMonthDayNano { .. }))
}

fn validate_fixed_day_interval_literal(expr: &Expr) -> Result<()> {
    let Expr::Literal(LiteralValue::IntervalMonthDayNano { months, nanoseconds, .. }) = expr else {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "join residual interval arithmetic requires an interval literal",
        ));
    };
    const NANOS_PER_DAY: i64 = 86_400_000_000_000;
    if *months != 0 || *nanoseconds % NANOS_PER_DAY != 0 {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "join residual AST interval arithmetic currently supports only fixed day-resolution intervals",
        )
        .with_fact("months", *months)
        .with_fact("nanoseconds", *nanoseconds));
    }
    Ok(())
}

/// The cudf AST divides without the zero-divisor and overflow checks that
/// DataFusion applies to integer `/` and `%`.
fn require_no_ast_integer_division(operand_type: &ArrowDataType) -> Result<()> {
    if is_integral_type(operand_type) {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "native join residual AST does not evaluate integer division or remainder",
        )
        .with_fact("operand_type", format!("{operand_type:?}")));
    }
    Ok(())
}

/// The cudf AST raises zero to a negative power without failing, as IEEE 754
/// does, so it takes only a power whose literal operand rules that out.
fn require_no_ast_checked_power(base: &Expr, exponent: &Expr) -> Result<()> {
    if power_operands_can_fail(base, exponent) {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedExpression,
            "query_engine.join.validate_residual",
            "native join residual AST does not evaluate a POWER that can fail",
        )
        .with_fact("base", base.to_string())
        .with_fact("exponent", exponent.to_string()));
    }
    Ok(())
}

fn post_join_residual_unary_math_type_contexts(op: UnaryMathOp) -> (&'static str, &'static str) {
    match op {
        UnaryMathOp::Negate => ("post-join residual NEGATE input", "post-join residual NEGATE output"),
        UnaryMathOp::Sqrt => ("post-join residual SQRT input", "post-join residual SQRT output"),
        UnaryMathOp::Ln => ("post-join residual LN input", "post-join residual LN output"),
        UnaryMathOp::Exp => ("post-join residual EXP input", "post-join residual EXP output"),
        UnaryMathOp::Floor => ("post-join residual FLOOR input", "post-join residual FLOOR output"),
        UnaryMathOp::Ceil => ("post-join residual CEIL input", "post-join residual CEIL output"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn residual_column_sides_walks_post_join_string_predicate_inputs() {
        let expr = Expr::binary(
            Expr::string_contains(Expr::lower(Expr::input_column(0, "name", "left_name")), "x"),
            BinaryOp::And,
            Expr::binary(
                Expr::input_column(1, "payload", "right_payload"),
                BinaryOp::Gt,
                Expr::literal(LiteralValue::Int32(0)),
            ),
        );

        validate_join_residual_column_sides(&expr).expect("post-join string predicate should count both sides");
    }

    #[test]
    fn residual_column_sides_rejects_bad_qualifier_inside_post_join_string_predicate() {
        let expr = Expr::binary(
            Expr::string_contains(Expr::lower(Expr::input_column(2, "name", "bad_name")), "x"),
            BinaryOp::And,
            Expr::binary(
                Expr::input_column(1, "payload", "right_payload"),
                BinaryOp::Gt,
                Expr::literal(LiteralValue::Int32(0)),
            ),
        );

        let error = validate_join_residual_column_sides(&expr).expect_err("input2 should be rejected");

        // A binary join has no input 2, so the plan is malformed and reports InvalidPlan.
        assert_eq!(error.code(), QueryErrorCode::InvalidPlan);
        assert_eq!(error.operation(), "query_engine.join.validate_residual");
        assert_eq!(error.fact_value("column"), Some("name"));
        assert_eq!(error.fact_value("qualifier"), Some("input2"));
    }
}
