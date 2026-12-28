use std::sync::Arc;

use query_planning::expr::{CaseWhen, DatePart};

use super::*;

#[test]
fn native_query_rejects_unqualified_residual_column_before_source_read() {
    let error = residual_validation_error(
        JoinType::Inner,
        vec![id_join_key()],
        Expr::binary(Expr::column("id"), BinaryOp::Eq, Expr::input_column(1, "id", "right_id")),
    );

    // An unqualified residual column names no join input: a malformed plan,
    // while the one-sided predicate below is a legal backend gap.
    assert_eq!(error.code(), QueryErrorCode::InvalidPlan);
    assert_eq!(error.operation(), "query_engine.join.validate_residual");
    assert_eq!(error.fact_value("column"), Some("id"));
    assert_eq!(error.fact_value("qualifier"), Some("none"));
    assert!(error.fact_value("path").is_none());
}

#[test]
fn native_query_rejects_one_sided_residual_predicate_before_source_read() {
    let error = residual_validation_error(
        JoinType::Inner,
        vec![id_join_key()],
        Expr::binary(Expr::input_column(0, "id", "left_id"), BinaryOp::Gt, Expr::literal(LiteralValue::Int32(1))),
    );

    assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression);
    assert_eq!(error.operation(), "query_engine.join.validate_residual");
    assert_eq!(error.fact_value("references_left"), Some("true"));
    assert_eq!(error.fact_value("references_right"), Some("false"));
    assert!(error.fact_value("path").is_none());
}

#[test]
fn native_query_rejects_non_boolean_residual_predicate_before_source_read() {
    let error = residual_validation_error(
        JoinType::Inner,
        vec![id_join_key()],
        Expr::binary(Expr::input_column(0, "id", "left_id"), BinaryOp::Add, Expr::input_column(1, "id", "right_id")),
    );

    assert_eq!(error.code(), QueryErrorCode::UnsupportedType);
    assert_eq!(error.operation(), "query_engine.plan.validate_expr");
    assert_eq!(error.fact_value("context"), Some("join residual predicate"));
    assert!(error.fact_value("path").is_none());
}

#[test]
fn native_query_rejects_join_residual_in_list_with_non_literal_values_before_source_read() {
    let error = residual_validation_error(
        JoinType::Inner,
        vec![id_join_key()],
        Expr::binary(
            Expr::in_list(Expr::input_column(0, "id", "left_id"), vec![Expr::input_column(1, "id", "right_id")]),
            BinaryOp::And,
            Expr::binary(Expr::input_column(0, "id", "left_id"), BinaryOp::Eq, Expr::input_column(1, "id", "right_id")),
        ),
    );

    assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression);
    assert_eq!(error.operation(), "query_engine.join.validate_residual");
    assert!(error.message().contains("IN list values must be literals"), "unexpected error: {error}");
    assert!(error.fact_value("path").is_none());
}

#[test]
fn native_query_rejects_unsupported_join_residual_cast_before_source_read() {
    // An inner join would run this cast in its filter over matched pairs. A
    // left join keeps unmatched rows, so only the AST could run it, and the
    // AST casts only to Int64, UInt64 and Float64.
    let error = residual_validation_error(
        JoinType::Left,
        vec![id_join_key()],
        Expr::binary(
            Expr::cast(Expr::input_column(0, "id", "left_id"), DataType::Int32),
            BinaryOp::Eq,
            Expr::input_column(1, "id", "right_id"),
        ),
    );

    assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression);
    assert_eq!(error.operation(), "query_engine.join.validate_residual");
    assert_eq!(error.fact_value("reason"), Some("join_residual_cast_not_supported"));
    assert_eq!(error.fact_value("expression_family"), Some("cast"));
    assert!(error.fact_value("path").is_none());
}

#[test]
fn native_query_rejects_post_join_residual_cast_without_native_support_before_source_read() {
    // A cast to Binary runs the inner join's residual as the filter over
    // matched pairs, which casts only the pairs native casting supports.
    let to_binary = |side: usize, alias: &str| Expr::cast(Expr::input_column(side, "id", alias), DataType::Binary);
    let error = residual_validation_error(
        JoinType::Inner,
        vec![id_join_key()],
        Expr::binary(to_binary(0, "left_id"), BinaryOp::Eq, to_binary(1, "right_id")),
    );

    assert_eq!(error.code(), QueryErrorCode::UnsupportedType);
    assert_eq!(error.operation(), "query_engine.join.validate_residual");
    assert_eq!(error.fact_value("source_type"), Some("Int32"));
    assert_eq!(error.fact_value("target_type"), Some("Binary"));
    assert!(error.fact_value("path").is_none());
}

#[test]
fn native_query_rejects_join_residual_operations_the_ast_cannot_check() {
    // An inner join runs a residual that can fail as the checked filter over
    // its matched pairs. A left join keeps its unmatched rows, so that filter
    // would change them and the residual must be one the AST evaluates.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("score", DataType::Float64, false),
    ]));
    let widened_id =
        |side: usize, name: &str, alias: &str| Expr::cast(Expr::input_column(side, name, alias), DataType::Int64);

    // The AST casts NaN and out-of-range floats without the failure DataFusion raises.
    let float_to_integer = Expr::binary(
        Expr::cast(Expr::input_column(0, "score", "left_score"), DataType::Int64),
        BinaryOp::Eq,
        widened_id(1, "id", "right_id"),
    );
    let error = residual_validation_error_with_schema(
        JoinType::Left,
        vec![id_join_key()],
        float_to_integer,
        Arc::clone(&schema),
        vec!["id", "score"],
    );
    assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression);
    assert_eq!(error.operation(), "query_engine.join.validate_residual");
    assert_eq!(error.fact_value("reason"), Some("join_residual_cast_not_supported"));

    // The AST has no cast over temporal values, although the cast itself cannot fail.
    for (column, data_type) in [
        ("event_time", DataType::Timestamp(TimeUnit::Millisecond, None)),
        ("elapsed", DataType::Duration(TimeUnit::Millisecond)),
    ] {
        let temporal_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new(column, data_type.clone(), false),
        ]));
        let temporal_to_integer = Expr::binary(
            Expr::cast(Expr::input_column(0, column, "left_value"), DataType::Int64),
            BinaryOp::Eq,
            widened_id(1, "id", "right_id"),
        );
        let error = residual_validation_error_with_schema(
            JoinType::Left,
            vec![id_join_key()],
            temporal_to_integer,
            temporal_schema,
            vec!["id", column],
        );
        assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression, "{data_type:?}");
        assert_eq!(error.operation(), "query_engine.join.validate_residual", "{data_type:?}");
        assert_eq!(error.fact_value("reason"), Some("join_residual_cast_not_supported"), "{data_type:?}");
    }

    for (op, rule) in [
        (BinaryOp::Divide, "join_residual_integer_division_not_supported"),
        (BinaryOp::Modulo, "join_residual_operator_not_supported"),
    ] {
        let integer_arithmetic = Expr::binary(
            Expr::binary(widened_id(0, "id", "left_id"), op, widened_id(1, "id", "right_id")),
            BinaryOp::Gt,
            Expr::literal(LiteralValue::Int64(1)),
        );
        let error = residual_validation_error_with_schema(
            JoinType::Left,
            vec![id_join_key()],
            integer_arithmetic,
            Arc::clone(&schema),
            vec!["id", "score"],
        );
        assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression, "{op:?}");
        assert_eq!(error.operation(), "query_engine.join.validate_residual", "{op:?}");
        assert_eq!(error.fact_value("reason"), Some(rule), "{op:?}: {error}");
    }

    // The AST `pow` is not exact where SQL `POWER` is, whether or not the operands rule out a failure.
    let score = |side: usize, alias: &str| Expr::input_column(side, "score", alias);
    let difference = Expr::binary(score(0, "left_score"), BinaryOp::Subtract, score(1, "right_score"));
    for power in [
        Expr::binary(score(0, "left_score"), BinaryOp::Power, score(1, "right_score")),
        Expr::binary(difference, BinaryOp::Power, Expr::literal(LiteralValue::Float64(2.0))),
    ] {
        let error = residual_validation_error_with_schema(
            JoinType::Left,
            vec![id_join_key()],
            Expr::binary(power, BinaryOp::Gt, Expr::literal(LiteralValue::Float64(1.0))),
            Arc::clone(&schema),
            vec!["id", "score"],
        );
        assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression);
        assert_eq!(error.operation(), "query_engine.join.validate_residual");
        assert_eq!(error.fact_value("reason"), Some("join_residual_power_not_supported"), "{error}");
    }

    let integer_power = Expr::binary(
        Expr::binary(widened_id(0, "id", "left_id"), BinaryOp::Power, widened_id(1, "id", "right_id")),
        BinaryOp::Gt,
        Expr::literal(LiteralValue::Float64(1.0)),
    );
    for join_type in [JoinType::Left, JoinType::Inner] {
        let error = residual_validation_error_with_schema(
            join_type,
            vec![id_join_key()],
            integer_power.clone(),
            Arc::clone(&schema),
            vec!["id", "score"],
        );
        assert_eq!(error.code(), QueryErrorCode::UnsupportedType, "{error}");
    }
}

#[test]
fn native_query_rejects_unsupported_residual_expression_families_before_source_read() {
    let cases = vec![
        ("LIKE", Expr::like(Expr::input_column(0, "id", "left_id"), "1%")),
        ("SUBSTRING", Expr::substring(Expr::input_column(0, "id", "left_id"), 1, Some(1))),
    ];

    for (family, residual) in cases {
        let error = residual_validation_error(JoinType::Inner, vec![id_join_key()], residual);
        assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression, "{family}");
        assert_eq!(error.operation(), "query_engine.join.validate_residual", "{family}");
        assert!(
            error.fact_value("expression").is_some_and(|expression| expression.contains(family)),
            "{family} should be visible in expression fact: {:?}",
            error.fact_value("expression")
        );
        assert!(error.fact_value("path").is_none(), "{family}");
    }
}

#[test]
fn native_query_rejects_post_join_date_trunc_residual_before_source_read() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("event_ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
    ]));
    let left_ts = Expr::date_trunc(
        DatePart::Day,
        Expr::input_column(0, "event_ts", "left_event_ts"),
        DataType::Timestamp(TimeUnit::Nanosecond, None),
    );
    let right_ts = Expr::date_trunc(
        DatePart::Day,
        Expr::input_column(1, "event_ts", "right_event_ts"),
        DataType::Timestamp(TimeUnit::Nanosecond, None),
    );
    let residual = Expr::binary(
        Expr::case(
            vec![CaseWhen::new(
                Expr::binary(
                    Expr::input_column(0, "id", "left_id"),
                    BinaryOp::Eq,
                    Expr::input_column(1, "id", "right_id"),
                ),
                left_ts,
            )],
            right_ts.clone(),
        ),
        BinaryOp::Eq,
        right_ts,
    );

    let error = residual_validation_error_with_schema(
        JoinType::Inner,
        vec![id_join_key()],
        residual,
        schema,
        vec!["id", "event_ts"],
    );

    assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression);
    assert_eq!(error.operation(), "query_engine.join.validate_residual");
    assert!(
        error.fact_value("expression").is_some_and(|expression| expression.contains("DATE_TRUNC")),
        "DATE_TRUNC should be visible in expression fact: {:?}",
        error.fact_value("expression")
    );
    assert!(error.fact_value("path").is_none());
}

#[test]
fn native_query_rejects_post_join_extract_new_fields_before_source_read() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("event_ts", DataType::Timestamp(TimeUnit::Nanosecond, None), false),
    ]));
    let residual = Expr::binary(
        Expr::case(
            vec![CaseWhen::new(
                Expr::binary(
                    Expr::input_column(0, "id", "left_id"),
                    BinaryOp::Eq,
                    Expr::input_column(1, "id", "right_id"),
                ),
                Expr::extract(DatePart::Hour, Expr::input_column(0, "event_ts", "left_event_ts")),
            )],
            Expr::extract(DatePart::Hour, Expr::input_column(1, "event_ts", "right_event_ts")),
        ),
        BinaryOp::Gt,
        Expr::literal(LiteralValue::Int32(0)),
    );

    let error = residual_validation_error_with_schema(
        JoinType::Inner,
        vec![id_join_key()],
        residual,
        schema,
        vec!["id", "event_ts"],
    );

    assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression);
    assert_eq!(error.operation(), "query_engine.join.validate_residual");
    assert_eq!(error.fact_value("field"), Some("HOUR"));
    assert!(error.fact_value("path").is_none());
}
