use std::sync::Arc;

use arrow::datatypes::{DataType, Field, IntervalMonthDayNanoType, Schema, TimeUnit};
use datafusion::{
    common::{JoinSide as DataFusionJoinSide, Result as DataFusionResult, ScalarValue},
    config::ConfigOptions,
    functions::{core, datetime, math, regex, string, unicode},
    functions_aggregate::median::Median,
    functions_nested,
    logical_expr::{
        Accumulator, AggregateUDF, AggregateUDFImpl, ColumnarValue, Operator, ScalarFunctionArgs, ScalarUDF,
        ScalarUDFImpl, Signature, Volatility, function::AccumulatorArgs,
    },
    physical_expr::{
        PhysicalExpr, ScalarFunctionExpr,
        expressions::{
            BinaryExpr, CaseExpr, CastExpr, DynamicFilterPhysicalExpr, IsNotNullExpr, IsNullExpr, LikeExpr,
            NegativeExpr, NotExpr, TryCastExpr, binary, col, in_list, lit,
        },
    },
    physical_plan::joins::utils::{ColumnIndex, JoinFilter},
};
use query_planning::{
    expr::{
        AggregateFunction as NativeAggregateFunction, BinaryOp as NativeBinaryOp, DatePart as NativeDatePart,
        Expr as NativeExpr, LiteralValue as NativeLiteralValue, StringLengthUnit, UnaryMathOp,
    },
    plan::{JoinSide as NativeJoinSide, JoinType as NativeJoinType},
};

use super::{
    ExpressionCapability, ExpressionRejectionKind, ExpressionRejectionSubject, LiteralText, RenderedSql,
    ScalarFunctionKind, SupportedBinaryOperator, fallible_operand, native_aggregate_function_kind,
    validate_join_residual, validate_physical_expr_contract,
};
use crate::{capability::CapabilityReason, native::lowering::lower_physical_expr_for_test};

/// A keyed inner join that builds its right side, which can filter its matched pairs.
const KEYED_INNER_JOIN: Option<(&NativeJoinType, NativeJoinSide)> =
    Some((&NativeJoinType::Inner, NativeJoinSide::Right));

fn scalar_function(
    name: &str,
    function: Arc<ScalarUDF>,
    args: Vec<Arc<dyn PhysicalExpr>>,
    output_type: DataType,
) -> Arc<dyn PhysicalExpr> {
    Arc::new(ScalarFunctionExpr::new(
        name,
        function,
        args,
        Arc::new(Field::new(name, output_type, true)),
        Arc::new(ConfigOptions::new()),
    ))
}

fn assert_validation_lowering_parity(label: &str, expr: &Arc<dyn PhysicalExpr>, schema: &Arc<Schema>) {
    validate_physical_expr_contract(expr, schema).unwrap_or_else(|error| panic!("{label} must validate: {error:?}"));
    lower_physical_expr_for_test(expr, schema).unwrap_or_else(|error| panic!("{label} must lower: {error:?}"));
}

#[test]
fn binary_capability_rejection_is_structured_and_preserves_public_reason() {
    let rejection = SupportedBinaryOperator::from_datafusion(&Operator::AtArrow).unwrap_err();
    assert_eq!(rejection.kind(), super::rejection::ExpressionRejectionKind::UnsupportedExpression);
    assert_eq!(rejection.capability(), ExpressionCapability::BinaryOperator);
    assert_eq!(rejection.capability_reason(), CapabilityReason::UnsupportedExpression);
}

/// The left input reads `name`, `n` and `t`, the right input `r` and `label`;
/// the filter schema lists them in that order.
fn join_residual_schemas() -> (Arc<Schema>, Arc<Schema>, Arc<Schema>) {
    let timestamp = DataType::Timestamp(TimeUnit::Millisecond, None);
    let left = Arc::new(Schema::new(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("n", DataType::Int32, true),
        Field::new("t", timestamp.clone(), true),
    ]));
    let right =
        Arc::new(Schema::new(vec![Field::new("r", DataType::Int32, true), Field::new("label", DataType::Utf8, true)]));
    let filter = Arc::new(Schema::new(vec![
        Field::new("name", DataType::Utf8, true),
        Field::new("n", DataType::Int32, true),
        Field::new("t", timestamp, true),
        Field::new("r", DataType::Int32, true),
        Field::new("label", DataType::Utf8, true),
    ]));
    (left, right, filter)
}

fn join_residual_filter(expr: Arc<dyn PhysicalExpr>, filter_schema: &Arc<Schema>) -> JoinFilter {
    JoinFilter::new(
        expr,
        vec![
            ColumnIndex { index: 0, side: DataFusionJoinSide::Left },
            ColumnIndex { index: 1, side: DataFusionJoinSide::Left },
            ColumnIndex { index: 2, side: DataFusionJoinSide::Left },
            ColumnIndex { index: 0, side: DataFusionJoinSide::Right },
            ColumnIndex { index: 1, side: DataFusionJoinSide::Right },
        ],
        Arc::clone(filter_schema),
    )
}

#[test]
fn join_residual_moves_single_input_expressions_outside_the_ast_before_the_join() {
    let (left_schema, right_schema, schema) = join_residual_schemas();
    let column = |name: &str| col(name, &schema).unwrap();
    let text = |value: &str| lit(ScalarValue::Utf8(Some(value.to_string())));
    let int = |value: i32| lit(ScalarValue::Int32(Some(value)));
    let like = |negated: bool, expr: Arc<dyn PhysicalExpr>| -> Arc<dyn PhysicalExpr> {
        Arc::new(LikeExpr::new(negated, false, expr, text("%bar%")))
    };
    let abs = scalar_function("abs", math::abs(), vec![column("n")], DataType::Int32);
    let single_input_case: Arc<dyn PhysicalExpr> = Arc::new(
        CaseExpr::try_new(
            None,
            vec![(binary(column("n"), Operator::Gt, int(0), &schema).unwrap(), column("n"))],
            Some(int(0)),
        )
        .unwrap(),
    );
    let or_right_positive = |site: Arc<dyn PhysicalExpr>| {
        let right_positive = binary(column("r"), Operator::Gt, int(0), &schema).unwrap();
        (Arc::clone(&site), binary(site, Operator::Or, right_positive, &schema).unwrap())
    };
    let compared = |site: Arc<dyn PhysicalExpr>, operator: Operator, other: Arc<dyn PhysicalExpr>| {
        (Arc::clone(&site), binary(site, operator, other, &schema).unwrap())
    };
    let cases = vec![
        ("like", or_right_positive(like(false, column("name")))),
        ("not like", or_right_positive(like(true, column("name")))),
        (
            "like over lower",
            or_right_positive(like(
                false,
                scalar_function("lower", string::lower(), vec![column("name")], DataType::Utf8),
            )),
        ),
        (
            "is distinct from",
            or_right_positive(binary(column("n"), Operator::IsDistinctFrom, int(5), &schema).unwrap()),
        ),
        ("abs", compared(abs, Operator::Gt, column("r"))),
        (
            "concatenation",
            compared(
                binary(column("name"), Operator::StringConcat, text("!"), &schema).unwrap(),
                Operator::Eq,
                column("label"),
            ),
        ),
        ("try cast", compared(Arc::new(TryCastExpr::new(column("name"), DataType::Int32)), Operator::Eq, column("r"))),
        (
            "timestamp to bigint",
            compared(
                Arc::new(CastExpr::new(column("t"), DataType::Int64, None)),
                Operator::Gt,
                Arc::new(CastExpr::new(column("r"), DataType::Int64, None)),
            ),
        ),
        (
            "integer division by a literal",
            compared(binary(column("n"), Operator::Divide, int(2), &schema).unwrap(), Operator::Eq, column("r")),
        ),
        ("single-input case", compared(single_input_case, Operator::Eq, column("r"))),
    ];
    for (label, (site, residual)) in cases {
        let filter = join_residual_filter(residual, &schema);
        let validated = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN)
            .unwrap_or_else(|error| panic!("{label} must validate: {error:?}"));
        let sites = validated.materializations();
        assert_eq!(sites.len(), 1, "{label}: {sites:?}");
        assert!(Arc::ptr_eq(&sites[0].expr, &site), "{label} materializes {:?}", sites[0].expr);
        assert_eq!(sites[0].side, DataFusionJoinSide::Left, "{label}");
    }

    let ast_only = binary(
        binary(binary(column("n"), Operator::Plus, int(1), &schema).unwrap(), Operator::Gt, column("r"), &schema)
            .unwrap(),
        Operator::And,
        Arc::new(NotExpr::new(Arc::new(IsNullExpr::new(column("n"))))),
        &schema,
    )
    .unwrap();
    let filter = join_residual_filter(ast_only, &schema);
    let validated = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN).unwrap();
    assert!(validated.materializations().is_empty(), "the AST evaluates arithmetic, comparison and NOT");
}

#[test]
fn join_residual_keeps_operations_that_can_fail_out_of_pre_join_columns() {
    let (left_schema, right_schema, schema) = join_residual_schemas();
    let column = |name: &str| col(name, &schema).unwrap();
    let to_decimal = |name: &str, precision: u8| -> Arc<dyn PhysicalExpr> {
        Arc::new(CastExpr::new(column(name), DataType::Decimal128(precision, 0), None))
    };
    let to_unsigned =
        |name: &str| -> Arc<dyn PhysicalExpr> { Arc::new(CastExpr::new(column(name), DataType::UInt64, None)) };
    let validate = |residual: Arc<dyn PhysicalExpr>| {
        let filter = join_residual_filter(residual, &schema);
        validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN)
            .map(|validated| (validated.evaluates_after_matching(), validated.materializations().len()))
    };

    // An Int32 does not always fit four digits, and a pre-join column would
    // also cast rows that match no key. The cast stays in the residual, which
    // runs as the checked filter over matched pairs; the cast that always
    // fits still moves before the join.
    let narrowing = binary(to_decimal("n", 4), Operator::Eq, to_decimal("r", 10), &schema).unwrap();
    assert_eq!(validate(Arc::clone(&narrowing)).unwrap(), (true, 1));

    // Query planning filters the matched pairs of a keyed inner join and of a
    // semi join that builds its right side only. Any other join reports the
    // cast that keeps it on DataFusion.
    let filter = join_residual_filter(narrowing, &schema);
    let semi = Some((&NativeJoinType::LeftSemi, NativeJoinSide::Right));
    assert!(validate_join_residual(&filter, &left_schema, &right_schema, semi).unwrap().evaluates_after_matching());
    for join in [
        Some((&NativeJoinType::Left, NativeJoinSide::Right)),
        Some((&NativeJoinType::LEFT_ANTI, NativeJoinSide::Right)),
        Some((&NativeJoinType::LeftSemi, NativeJoinSide::Left)),
        None,
    ] {
        let rejection = validate_join_residual(&filter, &left_schema, &right_schema, join).unwrap_err();
        assert_eq!(rejection.capability(), ExpressionCapability::JoinResidualCastTarget, "{join:?}");
        assert_eq!(
            rejection.subject(),
            &ExpressionRejectionSubject::Cast { source: DataType::Int32, target: DataType::Decimal128(4, 0) },
            "{join:?}"
        );
    }

    let guarded: Arc<dyn PhysicalExpr> = Arc::new(
        CaseExpr::try_new(
            None,
            vec![(
                binary(column("n"), Operator::Gt, lit(ScalarValue::Int32(Some(0))), &schema).unwrap(),
                to_decimal("n", 4),
            )],
            None,
        )
        .unwrap(),
    );
    let guarded = binary(guarded, Operator::Eq, to_decimal("r", 10), &schema).unwrap();
    assert_eq!(validate(guarded).unwrap(), (true, 1), "the CASE around the narrowing cast stays in the residual");

    let left_cast = to_decimal("n", 4);
    let right_cast = to_decimal("r", 10);
    let quotient = binary(Arc::clone(&left_cast), Operator::Divide, Arc::clone(&right_cast), &schema).unwrap();
    let post_join = binary(quotient, Operator::Gt, lit(ScalarValue::Decimal128(Some(1), 10, 0)), &schema).unwrap();
    let filter = join_residual_filter(post_join, &schema);
    let validated = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN).unwrap();
    assert!(validated.evaluates_after_matching());
    let sites = validated.materializations();
    assert_eq!(sites.len(), 1, "{sites:?}");
    assert!(Arc::ptr_eq(&sites[0].expr, &right_cast), "only the cast that always fits moves before the join");

    // The cuDF AST casts to BIGINT UNSIGNED without the range check, so a
    // negative `n` would not fail there. The cast runs in the checked filter
    // over matched pairs, as a cast the AST has no target for does, and a
    // join that keeps unmatched rows reports it.
    let unsigned = binary(to_unsigned("n"), Operator::Eq, to_unsigned("r"), &schema).unwrap();
    assert_eq!(validate(Arc::clone(&unsigned)).unwrap(), (true, 0));
    let filter = join_residual_filter(Arc::clone(&unsigned), &schema);
    let left_join = Some((&NativeJoinType::Left, NativeJoinSide::Right));
    let rejection = validate_join_residual(&filter, &left_schema, &right_schema, left_join).unwrap_err();
    assert_eq!(rejection.capability(), ExpressionCapability::CastPair);
    assert_eq!(
        rejection.subject(),
        &ExpressionRejectionSubject::Cast { source: DataType::Int32, target: DataType::UInt64 }
    );
    assert_eq!(rejection.sql().map(|sql| sql.text(LiteralText::Shown)), Some("CAST(n AS UInt64)"));

    let beside_narrowing = binary(
        unsigned,
        Operator::And,
        binary(to_decimal("n", 4), Operator::Eq, to_decimal("r", 10), &schema).unwrap(),
        &schema,
    )
    .unwrap();
    assert!(
        validate(beside_narrowing).unwrap().0,
        "the checked filter of the narrowing cast also checks the unsigned cast"
    );
}

/// A bound parameter value is a literal wherever an operator keeps one.
#[test]
fn masked_sql_shows_no_literal() {
    let schema = Schema::new(vec![Field::new("n", DataType::Int64, true), Field::new("s", DataType::Utf8, true)]);
    let (n, s) = (|| col("n", &schema).unwrap(), || col("s", &schema).unwrap());
    let text = |value: &str| lit(ScalarValue::Utf8(Some(value.to_string())));
    let list = in_list(n(), vec![lit(71_i64), lit(72_i64), lit(73_i64), lit(74_i64)], &true, &schema).unwrap();
    let case = CaseExpr::try_new(None, vec![(Arc::clone(&list), text("71"))], Some(text("72"))).unwrap();
    for (expr, shown, masked) in [
        (list, "n NOT IN (71, 72, 73, 74)", "n NOT IN (?, ?, ?, ?)"),
        (Arc::new(LikeExpr::new(false, false, s(), text("71%"))), "s LIKE 71%", "s LIKE ?"),
        (
            Arc::new(CastExpr::new(binary(n(), Operator::Plus, lit(71_i64), &schema).unwrap(), DataType::Int8, None)),
            "CAST(n + 71 AS Int8)",
            "CAST(n + ? AS Int8)",
        ),
        (
            Arc::new(case),
            "CASE WHEN n NOT IN (71, 72, 73, 74) THEN 71 ELSE 72 END",
            "CASE WHEN n NOT IN (?, ?, ?, ?) THEN ? ELSE ? END",
        ),
    ] as [(Arc<dyn PhysicalExpr>, _, _); 4]
    {
        let sql = RenderedSql::of(&expr);
        assert_eq!((sql.text(LiteralText::Shown), sql.text(LiteralText::Masked)), (shown, masked));
    }
}

#[test]
fn join_residual_cast_to_an_ast_target_that_can_fail_evaluates_after_matching() {
    // `CAST(f AS BIGINT) < b`: the AST casts Float64 to Int64 without the
    // range check, which only the filter over matched pairs applies.
    let left_schema = Arc::new(Schema::new(vec![Field::new("f", DataType::Float64, true)]));
    let right_schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Int64, true)]));
    let schema =
        Arc::new(Schema::new(vec![Field::new("f", DataType::Float64, true), Field::new("b", DataType::Int64, true)]));
    let residual = binary(
        Arc::new(CastExpr::new(col("f", &schema).unwrap(), DataType::Int64, None)),
        Operator::Lt,
        col("b", &schema).unwrap(),
        &schema,
    )
    .unwrap();
    let filter = JoinFilter::new(
        residual,
        vec![
            ColumnIndex { index: 0, side: DataFusionJoinSide::Left },
            ColumnIndex { index: 0, side: DataFusionJoinSide::Right },
        ],
        Arc::clone(&schema),
    );

    let validated = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN).unwrap();
    assert!(validated.evaluates_after_matching());
    assert!(validated.materializations().is_empty(), "the cast stays in the residual");

    let left_join = Some((&NativeJoinType::Left, NativeJoinSide::Right));
    let rejection = validate_join_residual(&filter, &left_schema, &right_schema, left_join).unwrap_err();
    assert_eq!(rejection.capability(), ExpressionCapability::CastPair);
    assert_eq!(
        rejection.subject(),
        &ExpressionRejectionSubject::Cast { source: DataType::Float64, target: DataType::Int64 }
    );
}

#[test]
fn join_residual_moves_a_cast_into_the_branches_of_a_case_unless_it_can_fail() {
    let (left_schema, right_schema, schema) = join_residual_schemas();
    let column = |name: &str| col(name, &schema).unwrap();
    // `n < CAST(CASE WHEN n > r THEN r END AS target)`
    let compared = |target: &DataType| {
        let when = binary(column("n"), Operator::Gt, column("r"), &schema).unwrap();
        let case = Arc::new(CaseExpr::try_new(None, vec![(when, column("r"))], None).unwrap());
        let cast = |expr| Arc::new(CastExpr::new(expr, target.clone(), None)) as Arc<dyn PhysicalExpr>;
        join_residual_filter(binary(cast(column("n")), Operator::Lt, cast(case), &schema).unwrap(), &schema)
    };
    let left_join = Some((&NativeJoinType::Left, NativeJoinSide::Right));

    let filter = compared(&DataType::Decimal128(12, 0));
    let validated = validate_join_residual(&filter, &left_schema, &right_schema, left_join).unwrap();
    let sides = validated.materializations().iter().map(|site| site.side).collect::<Vec<_>>();
    assert_eq!(sides, [DataFusionJoinSide::Left, DataFusionJoinSide::Right], "each input computes its own cast");

    let filter = compared(&DataType::Int8);
    let rejection = validate_join_residual(&filter, &left_schema, &right_schema, left_join).unwrap_err();
    assert_eq!(
        rejection.subject(),
        &ExpressionRejectionSubject::Cast { source: DataType::Int32, target: DataType::Int8 }
    );
}

#[test]
fn join_residual_keeps_what_the_ast_lacks_only_where_a_filter_runs_on_matched_pairs() {
    let (left_schema, right_schema, schema) = join_residual_schemas();
    let column = |name: &str| col(name, &schema).unwrap();
    let rejection_without_the_filter = |expr: Arc<dyn PhysicalExpr>| {
        let filter = join_residual_filter(expr, &schema);
        let validated = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN).unwrap();
        assert!(validated.evaluates_after_matching());
        let left_join = Some((&NativeJoinType::Left, NativeJoinSide::Right));
        validate_join_residual(&filter, &left_schema, &right_schema, left_join).unwrap_err()
    };

    let concatenation = binary(
        binary(column("name"), Operator::StringConcat, column("label"), &schema).unwrap(),
        Operator::Eq,
        lit(ScalarValue::Utf8(Some("x".to_string()))),
        &schema,
    )
    .unwrap();
    let rejection = rejection_without_the_filter(concatenation);
    assert_eq!(rejection.capability(), ExpressionCapability::JoinResidualShape);
    assert!(matches!(
        rejection.subject(),
        ExpressionRejectionSubject::BinaryOperator { operator: Operator::StringConcat, .. }
    ));

    let difference = binary(column("n"), Operator::Minus, column("r"), &schema).unwrap();
    let distance = binary(
        scalar_function("abs", math::abs(), vec![difference], DataType::Int32),
        Operator::Lt,
        lit(ScalarValue::Int32(Some(5))),
        &schema,
    )
    .unwrap();
    let rejection = rejection_without_the_filter(distance);
    assert_eq!(rejection.capability(), ExpressionCapability::JoinResidualScalarFunction);
    assert_eq!(rejection.subject(), &ExpressionRejectionSubject::ScalarFunction("abs".to_string()));
}

#[test]
fn join_residual_keeps_a_null_aware_comparison_of_both_inputs_except_floats_outside_the_pair_filter() {
    let filter = |data_type: DataType, operator: Operator| {
        let field = |name: &str| Field::new(name, data_type.clone(), true);
        let schema = Arc::new(Schema::new(vec![field("l"), field("r")]));
        let residual = binary(col("l", &schema).unwrap(), operator, col("r", &schema).unwrap(), &schema).unwrap();
        let sides = [DataFusionJoinSide::Left, DataFusionJoinSide::Right];
        let filter = JoinFilter::new(residual, sides.map(|side| ColumnIndex { index: 0, side }).to_vec(), schema);
        (filter, Arc::new(Schema::new(vec![field("l")])), Arc::new(Schema::new(vec![field("r")])))
    };
    let filtering = [KEYED_INNER_JOIN, Some((&NativeJoinType::LeftSemi, NativeJoinSide::Right))];
    let matching = [
        Some((&NativeJoinType::Left, NativeJoinSide::Right)),
        Some((&NativeJoinType::Full, NativeJoinSide::Right)),
        Some((&NativeJoinType::LEFT_ANTI, NativeJoinSide::Right)),
        Some((&NativeJoinType::LeftSemi, NativeJoinSide::Left)),
        None,
    ];
    for operator in [Operator::IsDistinctFrom, Operator::IsNotDistinctFrom] {
        for data_type in [DataType::Int32, DataType::Utf8, DataType::Decimal128(12, 2)] {
            let (filter, left, right) = filter(data_type.clone(), operator);
            for join in filtering.into_iter().chain(matching) {
                let validated = validate_join_residual(&filter, &left, &right, join)
                    .unwrap_or_else(|error| panic!("{operator} over {data_type} in {join:?}: {error:?}"));
                assert!(!validated.evaluates_after_matching() && validated.materializations().is_empty());
            }
        }
        for data_type in [DataType::Float32, DataType::Float64] {
            let (filter, left, right) = filter(data_type.clone(), operator);
            for join in filtering {
                validate_join_residual(&filter, &left, &right, join)
                    .unwrap_or_else(|error| panic!("{operator} over {data_type} in {join:?}: {error:?}"));
            }
            for join in matching {
                let rejection = validate_join_residual(&filter, &left, &right, join).unwrap_err();
                assert_eq!(rejection.kind(), ExpressionRejectionKind::UnsupportedType, "{join:?}");
                assert_eq!(rejection.capability(), ExpressionCapability::JoinResidualShape, "{join:?}");
                assert_eq!(
                    rejection.subject(),
                    &ExpressionRejectionSubject::BinaryOperator {
                        operator,
                        left: data_type.clone(),
                        right: data_type.clone()
                    },
                    "{join:?}"
                );
            }
        }
    }
}

#[test]
fn join_residual_rejects_a_column_index_missing_from_its_declared_side_schema() {
    let left_schema = Arc::new(Schema::empty());
    let right_schema = Arc::new(Schema::new(vec![Field::new("right", DataType::Int32, false)]));
    let filter_schema = Arc::new(Schema::new(vec![
        Field::new("left", DataType::Int32, false),
        Field::new("right", DataType::Int32, false),
    ]));
    let expr = binary(
        col("left", &filter_schema).unwrap(),
        Operator::Eq,
        col("right", &filter_schema).unwrap(),
        &filter_schema,
    )
    .unwrap();
    let filter = JoinFilter::new(
        expr,
        vec![
            ColumnIndex { index: 1, side: DataFusionJoinSide::Left },
            ColumnIndex { index: 0, side: DataFusionJoinSide::Right },
        ],
        filter_schema,
    );

    let rejection = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN).unwrap_err();

    assert_eq!(rejection.capability(), ExpressionCapability::JoinResidualSideSchema);
    assert_eq!(rejection.capability_reason(), CapabilityReason::UnsupportedExpression);
}

#[test]
fn every_supported_top_level_expression_shape_validates_then_lowers() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("number", DataType::Int64, true),
        Field::new("text", DataType::Utf8, true),
        Field::new("flag", DataType::Boolean, true),
        Field::new("date", DataType::Date32, true),
    ]));
    let number = || col("number", &schema).unwrap();
    let text = || col("text", &schema).unwrap();
    let flag = || col("flag", &schema).unwrap();

    let interval = lit(ScalarValue::IntervalMonthDayNano(Some(IntervalMonthDayNanoType::make_value(0, 1, 0))));
    let case: Arc<dyn PhysicalExpr> = Arc::new(
        CaseExpr::try_new(
            None,
            vec![(flag(), lit(ScalarValue::Int64(Some(1))))],
            Some(lit(ScalarValue::Int64(Some(0)))),
        )
        .unwrap(),
    );
    let dynamic_filter: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(vec![flag()], flag()));
    let shapes: Vec<(&str, Arc<dyn PhysicalExpr>)> = vec![
        ("column", number()),
        ("literal", lit(ScalarValue::Int64(Some(1)))),
        ("binary", binary(number(), Operator::Plus, lit(ScalarValue::Int64(Some(1))), &schema).unwrap()),
        ("interval binary", Arc::new(BinaryExpr::new(col("date", &schema).unwrap(), Operator::Plus, interval))),
        ("not", Arc::new(NotExpr::new(flag()))),
        ("negative", Arc::new(NegativeExpr::new(number()))),
        ("is null", Arc::new(IsNullExpr::new(number()))),
        ("is not null", Arc::new(IsNotNullExpr::new(number()))),
        ("cast", Arc::new(CastExpr::new(number(), DataType::Float64, None))),
        ("like", Arc::new(LikeExpr::new(false, false, text(), lit(ScalarValue::Utf8(Some("a%".into())))))),
        ("in list", in_list(number(), vec![lit(ScalarValue::Int64(Some(1)))], &false, schema.as_ref()).unwrap()),
        ("case", case),
        ("dynamic filter", dynamic_filter),
        ("scalar function", scalar_function("lower", string::lower(), vec![text()], DataType::Utf8)),
        ("try cast", Arc::new(TryCastExpr::new(text(), DataType::Int64))),
    ];

    for (label, expr) in shapes {
        assert_validation_lowering_parity(label, &expr, &schema);
    }
}

#[test]
fn negative_expression_preserves_structured_rejection_for_scalar_overflow_and_temporal_types() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("number", DataType::Int64, false),
        Field::new("date", DataType::Date32, false),
    ]));
    let array_negation = Arc::new(NegativeExpr::new(col("number", &schema).unwrap())) as Arc<dyn PhysicalExpr>;
    assert_validation_lowering_parity("integer array negation", &array_negation, &schema);
    for expr in [
        Arc::new(NegativeExpr::new(lit(ScalarValue::Int64(Some(i64::MIN))))) as Arc<dyn PhysicalExpr>,
        Arc::new(NegativeExpr::new(Arc::new(CastExpr::new(
            lit(ScalarValue::Int64(Some(i64::MIN))),
            DataType::Int64,
            None,
        )))),
        Arc::new(NegativeExpr::new(col("date", &schema).unwrap())),
    ] {
        let rejection = validate_physical_expr_contract(&expr, &schema).unwrap_err();
        assert_eq!(rejection.capability(), ExpressionCapability::NegativeExpression);
        assert!(lower_physical_expr_for_test(&expr, &schema).is_err());
    }
}

#[test]
fn every_admitted_binary_operator_validates_then_lowers() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("integer", DataType::Int64, true),
        Field::new("float", DataType::Float64, true),
        Field::new("text", DataType::Utf8, true),
        Field::new("flag", DataType::Boolean, true),
    ]));
    let integer = || col("integer", &schema).unwrap();
    let float = || col("float", &schema).unwrap();
    let text = || col("text", &schema).unwrap();
    let flag = || col("flag", &schema).unwrap();
    let cases = [
        ("add", Operator::Plus, integer(), integer()),
        ("subtract", Operator::Minus, integer(), integer()),
        ("multiply", Operator::Multiply, integer(), integer()),
        ("divide", Operator::Divide, float(), float()),
        ("bitwise and", Operator::BitwiseAnd, integer(), integer()),
        ("bitwise or", Operator::BitwiseOr, integer(), integer()),
        ("bitwise xor", Operator::BitwiseXor, integer(), integer()),
        ("shift left", Operator::BitwiseShiftLeft, integer(), integer()),
        ("shift right", Operator::BitwiseShiftRight, integer(), integer()),
        ("equal", Operator::Eq, integer(), integer()),
        ("not equal", Operator::NotEq, integer(), integer()),
        ("less than", Operator::Lt, integer(), integer()),
        ("less than or equal", Operator::LtEq, integer(), integer()),
        ("greater than", Operator::Gt, integer(), integer()),
        ("greater than or equal", Operator::GtEq, integer(), integer()),
        ("and", Operator::And, flag(), flag()),
        ("or", Operator::Or, flag(), flag()),
        ("string concat", Operator::StringConcat, text(), text()),
        ("distinct", Operator::IsDistinctFrom, integer(), integer()),
        ("not distinct", Operator::IsNotDistinctFrom, integer(), integer()),
    ];

    for (label, operator, left, right) in cases {
        let expr: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(left, operator, right));
        assert_validation_lowering_parity(label, &expr, &schema);
    }
}

#[test]
fn floor_and_ceil_admit_only_floating_point_arguments() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("whole", DataType::Int64, true),
        Field::new("exact", DataType::Decimal128(10, 2), true),
        Field::new("single", DataType::Float32, true),
    ]));
    for (name, function) in [("floor", math::floor()), ("ceil", math::ceil())] {
        let single =
            scalar_function(name, Arc::clone(&function), vec![col("single", &schema).unwrap()], DataType::Float32);
        assert_validation_lowering_parity(name, &single, &schema);
        let whole = scalar_function(name, Arc::clone(&function), vec![col("whole", &schema).unwrap()], DataType::Int64);
        assert!(validate_physical_expr_contract(&whole, &schema).is_err(), "{name} over an integer");
        let exact = scalar_function(name, function, vec![col("exact", &schema).unwrap()], DataType::Decimal128(10, 2));
        assert!(validate_physical_expr_contract(&exact, &schema).is_err(), "{name} over a decimal");
    }
}

#[test]
fn timestamp_and_duration_counts_cast_to_int64_but_zoned_timestamps_are_rejected_by_name() {
    let event_time = DataType::Timestamp(TimeUnit::Millisecond, None);
    let zoned = DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into()));
    let schema = Arc::new(Schema::new(vec![
        Field::new("event_time", event_time.clone(), true),
        Field::new("next_view", event_time, true),
        Field::new("zoned", zoned.clone(), true),
    ]));
    let to_int64 =
        |expr: Arc<dyn PhysicalExpr>| Arc::new(CastExpr::new(expr, DataType::Int64, None)) as Arc<dyn PhysicalExpr>;

    let stored_count = to_int64(col("event_time", &schema).unwrap());
    assert_validation_lowering_parity("timestamp count", &stored_count, &schema);
    assert!(matches!(
        lower_physical_expr_for_test(&stored_count, &schema).unwrap(),
        NativeExpr::Cast { target_type: DataType::Int64, .. }
    ));

    let elapsed =
        binary(col("next_view", &schema).unwrap(), Operator::Minus, col("event_time", &schema).unwrap(), &schema)
            .unwrap();
    let elapsed_count = to_int64(elapsed);
    assert_validation_lowering_parity("duration count", &elapsed_count, &schema);

    let rejection = validate_physical_expr_contract(&to_int64(col("zoned", &schema).unwrap()), &schema).unwrap_err();
    assert_eq!(rejection.capability(), ExpressionCapability::CastPair);
    assert_eq!(rejection.subject(), &ExpressionRejectionSubject::Cast { source: zoned, target: DataType::Int64 });
}

#[test]
fn power_restricts_its_base_inside_case_branches_only_where_it_can_fail() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Float64, true),
        Field::new("y", DataType::Float64, true),
        Field::new("n", DataType::Int64, true),
        Field::new("flag", DataType::Boolean, true),
    ]));
    let column = |name: &str| col(name, &schema).unwrap();
    let float = |value: f64| lit(ScalarValue::Float64(Some(value)));
    let power = |base, exponent| scalar_function("power", math::power(), vec![base, exponent], DataType::Float64);
    let lowered_base = |expr: &NativeExpr| match expr {
        NativeExpr::Binary { left, op: NativeBinaryOp::Power, .. } => (**left).clone(),
        other => panic!("not a power: {other:?}"),
    };

    for (expr, can_fail) in [
        (power(column("x"), column("y")), true),
        (power(column("x"), float(-1.0)), true),
        (power(float(-0.0), column("y")), true),
        (power(column("x"), float(2.0)), false),
        (power(column("x"), float(f64::NAN)), false),
        (power(float(2.0), column("y")), false),
    ] {
        assert_validation_lowering_parity("power", &expr, &schema);
        assert_eq!(fallible_operand(&expr, &schema).is_some(), can_fail, "{expr}");
        let plain = lower_physical_expr_for_test(&expr, &schema).unwrap();
        assert!(!matches!(lowered_base(&plain), NativeExpr::Case { .. }), "{expr} outside a CASE runs on every row");

        let guarded: Arc<dyn PhysicalExpr> =
            Arc::new(CaseExpr::try_new(None, vec![(column("flag"), Arc::clone(&expr))], None).unwrap());
        let NativeExpr::Case { branches, .. } = lower_physical_expr_for_test(&guarded, &schema).unwrap() else {
            panic!("{guarded} is not a CASE");
        };
        assert_eq!(matches!(lowered_base(&branches[0].then), NativeExpr::Case { .. }), can_fail, "{expr}");
    }

    let uncoerced = power(column("n"), float(2.0));
    assert!(validate_physical_expr_contract(&uncoerced, &schema).is_err(), "DataFusion casts both arguments");
}

#[test]
fn timestamp_arithmetic_is_restricted_inside_case_branches() {
    let timestamp = DataType::Timestamp(TimeUnit::Nanosecond, None);
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", timestamp.clone(), true),
        Field::new("b", timestamp, true),
        Field::new("flag", DataType::Boolean, true),
    ]));
    let column = |name: &str| col(name, &schema).unwrap();
    let elapsed = || binary(column("a"), Operator::Minus, column("b"), &schema).unwrap();
    let shifted = binary(column("a"), Operator::Plus, elapsed(), &schema).unwrap();
    let unchecked = binary(column("flag"), Operator::And, column("flag"), &schema).unwrap();
    let guarded = |expr: Arc<dyn PhysicalExpr>| {
        Arc::new(CaseExpr::try_new(None, vec![(column("flag"), expr)], None).unwrap()) as Arc<dyn PhysicalExpr>
    };
    let right_operand = |expr: &NativeExpr| match expr {
        NativeExpr::Binary { right, .. } => (**right).clone(),
        other => panic!("not a binary operation: {other:?}"),
    };
    let lowered_then = |expr: Arc<dyn PhysicalExpr>| {
        assert_validation_lowering_parity("timestamp arithmetic", &expr, &schema);
        match lower_physical_expr_for_test(&expr, &schema).unwrap() {
            NativeExpr::Case { branches, .. } => branches[0].then.clone(),
            other => panic!("not a CASE: {other:?}"),
        }
    };

    for expr in [elapsed(), Arc::clone(&shifted)] {
        assert!(fallible_operand(&expr, &schema).is_some(), "{expr}");
    }
    assert!(fallible_operand(&unchecked, &schema).is_none());

    // Outside a CASE every row is evaluated, as DataFusion does.
    let plain = lower_physical_expr_for_test(&elapsed(), &schema).unwrap();
    assert!(matches!(right_operand(&plain), NativeExpr::Column(_)));
    // DataFusion evaluates a THEN value only on the rows where the condition holds. The checked operand is NULL on
    // the other rows, which exempts them from the overflow check.
    for expr in [elapsed(), shifted] {
        let then = lowered_then(guarded(expr));
        assert!(matches!(right_operand(&then), NativeExpr::Case { .. }), "{then:?}");
    }
}

#[test]
fn integer_division_remainder_and_checked_casts_validate_and_lower_inside_case_branches() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("y", DataType::Int64, true),
        Field::new("narrow", DataType::Int32, true),
        Field::new("flag", DataType::Boolean, true),
    ]));
    let x = || col("x", &schema).unwrap();
    let y = || col("y", &schema).unwrap();
    let flag = || col("flag", &schema).unwrap();
    let zero = || lit(ScalarValue::Int64(Some(0)));
    let case = |when: Arc<dyn PhysicalExpr>, then: Arc<dyn PhysicalExpr>, otherwise: Arc<dyn PhysicalExpr>| {
        Arc::new(CaseExpr::try_new(None, vec![(when, then)], Some(otherwise)).unwrap()) as Arc<dyn PhysicalExpr>
    };
    let divide = |left, divisor| binary(left, Operator::Divide, divisor, &schema).unwrap();
    let narrowing = || Arc::new(CastExpr::new(x(), DataType::Int32, None)) as Arc<dyn PhysicalExpr>;
    let lower = |label: &str, expr: &Arc<dyn PhysicalExpr>| {
        assert_validation_lowering_parity(label, expr, &schema);
        lower_physical_expr_for_test(expr, &schema).unwrap()
    };
    // The operand that native evaluation checks, which a CASE branch restricts to the rows that reach it.
    let checked_operand = |expr: &NativeExpr| match expr {
        NativeExpr::Binary { right, .. } => (**right).clone(),
        NativeExpr::Cast { expr, .. } => (**expr).clone(),
        other => panic!("not a division or cast: {other:?}"),
    };
    let then_of_first_branch = |expr: &NativeExpr| match expr {
        NativeExpr::Case { branches, .. } => branches[0].then.clone(),
        other => panic!("not a CASE: {other:?}"),
    };
    let else_of = |expr: &NativeExpr| match expr {
        NativeExpr::Case { else_expr, .. } => (**else_expr).clone(),
        other => panic!("not a CASE: {other:?}"),
    };
    let is_restricted = |operand: &NativeExpr| matches!(operand, NativeExpr::Case { .. });

    for (label, operator) in [("divide", Operator::Divide), ("modulo", Operator::Modulo)] {
        let expr = binary(x(), operator, y(), &schema).unwrap();
        let lowered = lower(label, &expr);
        assert!(
            !is_restricted(&checked_operand(&lowered)),
            "{label} outside CASE evaluates every row, as DataFusion does"
        );
    }
    let to_text: Arc<dyn PhysicalExpr> = Arc::new(CastExpr::new(x(), DataType::Utf8, None));
    lower("integer to text", &to_text);

    let divide_in_then = lower("variable divisor in THEN", &case(flag(), divide(x(), y()), zero()));
    assert!(is_restricted(&checked_operand(&then_of_first_branch(&divide_in_then))));
    let divide_in_else = lower("variable divisor in ELSE", &case(flag(), zero(), divide(x(), y())));
    assert!(is_restricted(&checked_operand(&else_of(&divide_in_else))));
    let cast_in_then = lower("narrowing cast in THEN", &case(flag(), narrowing(), lit(ScalarValue::Int32(Some(0)))));
    assert!(is_restricted(&checked_operand(&then_of_first_branch(&cast_in_then))));

    let second_when = Arc::new(
        CaseExpr::try_new(
            None,
            vec![(flag(), zero()), (binary(divide(x(), y()), Operator::Gt, zero(), &schema).unwrap(), zero())],
            Some(zero()),
        )
        .unwrap(),
    ) as Arc<dyn PhysicalExpr>;
    let lowered = lower("variable divisor in the second WHEN", &second_when);
    let NativeExpr::Case { branches, .. } = &lowered else { panic!("not a CASE: {lowered:?}") };
    let NativeExpr::Binary { left: second_quotient, .. } = &branches[1].when else {
        panic!("not a comparison: {:?}", branches[1].when)
    };
    assert!(is_restricted(&checked_operand(second_quotient)));

    let first_when = Arc::new(
        CaseExpr::try_new(
            None,
            vec![(binary(divide(x(), y()), Operator::Gt, zero(), &schema).unwrap(), zero())],
            Some(zero()),
        )
        .unwrap(),
    ) as Arc<dyn PhysicalExpr>;
    let lowered = lower("variable divisor in the first WHEN", &first_when);
    let NativeExpr::Case { branches, .. } = &lowered else { panic!("not a CASE: {lowered:?}") };
    let NativeExpr::Binary { left: first_quotient, .. } = &branches[0].when else {
        panic!("not a comparison: {:?}", branches[0].when)
    };
    assert!(!is_restricted(&checked_operand(first_quotient)), "the first WHEN is evaluated on every row");

    let literal_divisor =
        lower("literal divisor in THEN", &case(flag(), divide(x(), lit(ScalarValue::Int64(Some(20)))), zero()));
    assert!(!is_restricted(&checked_operand(&then_of_first_branch(&literal_divisor))));
    let widening =
        case(flag(), Arc::new(CastExpr::new(col("narrow", &schema).unwrap(), DataType::Int64, None)), zero());
    let lowered = lower("widening cast in THEN", &widening);
    assert!(!is_restricted(&checked_operand(&then_of_first_branch(&lowered))));
}

#[test]
fn a_long_chain_of_fallible_when_conditions_stays_on_datafusion_instead_of_growing_without_bound() {
    let schema =
        Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true), Field::new("y", DataType::Int64, true)]));
    let zero = || lit(ScalarValue::Int64(Some(0)));
    let case_of_dividing_conditions = |conditions: usize| -> Arc<dyn PhysicalExpr> {
        let whens = (0..conditions)
            .map(|_| {
                let quotient =
                    binary(col("x", &schema).unwrap(), Operator::Divide, col("y", &schema).unwrap(), &schema).unwrap();
                (binary(quotient, Operator::Gt, zero(), &schema).unwrap(), zero())
            })
            .collect();
        Arc::new(CaseExpr::try_new(None, whens, Some(zero())).unwrap())
    };

    assert_validation_lowering_parity("five dividing conditions", &case_of_dividing_conditions(5), &schema);

    let long_chain = case_of_dividing_conditions(16);
    validate_physical_expr_contract(&long_chain, &schema).expect("the contract admits the shape");
    let (reason, detail) = lower_physical_expr_for_test(&long_chain, &schema).unwrap_err().into_detail(None);
    assert_eq!(reason, CapabilityReason::UnsupportedExpression);
    let blocking = detail.blocking().expect("the rejection names the division");
    assert_eq!(blocking.kind(), "binary_operator");
}

fn right_operand(expr: &NativeExpr) -> &NativeExpr {
    let NativeExpr::Binary { right, .. } = expr else { panic!("not a binary expression: {expr:?}") };
    right
}

/// The divisor of the quotient on the left of the comparison `expr`.
fn compared_quotient_divisor(expr: &NativeExpr) -> &NativeExpr {
    let NativeExpr::Binary { left: quotient, .. } = expr else { panic!("not a comparison: {expr:?}") };
    let NativeExpr::Binary { right: divisor, .. } = quotient.as_ref() else { panic!("not a quotient: {quotient:?}") };
    divisor
}

/// Splits a divisor that lowering restricted into its activation and the operand it restricts.
fn restriction_of(divisor: &NativeExpr) -> (&NativeExpr, &NativeExpr) {
    let NativeExpr::Case { branches, .. } = divisor else { panic!("the divisor is not restricted: {divisor:?}") };
    let [branch] = branches.as_slice() else { panic!("a restriction has one branch: {divisor:?}") };
    (&branch.when, &branch.then)
}

/// Evaluates an activation, which is built from CASE, NOT, boolean literals, and columns, in three-valued logic.
fn activation_value(activation: &NativeExpr, columns: &[(&str, Option<bool>)]) -> Option<bool> {
    match activation {
        NativeExpr::Column(column) => columns.iter().find(|(name, _)| *name == column.name()).expect("column value").1,
        NativeExpr::Literal(NativeLiteralValue::Boolean(value)) => Some(*value),
        NativeExpr::Literal(NativeLiteralValue::Null(_)) => None,
        NativeExpr::Not(inner) => activation_value(inner, columns).map(|value| !value),
        NativeExpr::Case { branches, else_expr } => branches
            .iter()
            .find(|branch| activation_value(&branch.when, columns) == Some(true))
            .map_or_else(|| activation_value(else_expr, columns), |branch| activation_value(&branch.then, columns)),
        other => panic!("not an activation: {other:?}"),
    }
}

#[test]
fn a_fallible_right_operand_of_and_or_is_evaluated_only_where_the_left_operand_does_not_decide() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("y", DataType::Int64, true),
        Field::new("flag", DataType::Boolean, true),
        Field::new("gate", DataType::Boolean, true),
    ]));
    let x = || col("x", &schema).unwrap();
    let y = || col("y", &schema).unwrap();
    let flag = || col("flag", &schema).unwrap();
    let gate = || col("gate", &schema).unwrap();
    let logical = |left, operator, right| binary(left, operator, right, &schema).unwrap();
    let quotient_exceeds_one = || {
        let quotient = binary(y(), Operator::Divide, x(), &schema).unwrap();
        binary(quotient, Operator::Gt, lit(ScalarValue::Int64(Some(1))), &schema).unwrap()
    };
    let lower = |label: &str, expr: &Arc<dyn PhysicalExpr>| {
        assert_validation_lowering_parity(label, expr, &schema);
        lower_physical_expr_for_test(expr, &schema).unwrap()
    };
    let tri = [Some(true), Some(false), None];

    let and = lower("AND", &logical(flag(), Operator::And, quotient_exceeds_one()));
    let (activation, restricted) = restriction_of(compared_quotient_divisor(right_operand(&and)));
    assert_eq!(restricted, &NativeExpr::column("x"));
    for flag_value in tri {
        // FALSE decides an AND. A NULL left operand leaves the right operand's result open.
        let expected = flag_value != Some(false);
        assert_eq!(activation_value(activation, &[("flag", flag_value)]) == Some(true), expected, "AND {flag_value:?}");
    }

    let or = lower("OR", &logical(flag(), Operator::Or, quotient_exceeds_one()));
    let (activation, _) = restriction_of(compared_quotient_divisor(right_operand(&or)));
    for flag_value in tri {
        let expected = flag_value != Some(true);
        assert_eq!(activation_value(activation, &[("flag", flag_value)]) == Some(true), expected, "OR {flag_value:?}");
    }

    let left_division = lower("division on the left", &logical(quotient_exceeds_one(), Operator::And, flag()));
    let NativeExpr::Binary { left, .. } = &left_division else { panic!("not a binary expression") };
    assert_eq!(compared_quotient_divisor(left), &NativeExpr::column("x"), "the left operand is evaluated on every row");

    let infallible = lower(
        "no fallible operation on the right",
        &logical(flag(), Operator::And, binary(y(), Operator::Gt, lit(ScalarValue::Int64(Some(1))), &schema).unwrap()),
    );
    assert!(
        !infallible.any(|expr| matches!(expr, NativeExpr::Case { .. })),
        "no activation without a fallible operand"
    );

    // Inside a CASE branch the right operand also stays inside the branch.
    let guarded = Arc::new(
        CaseExpr::try_new(
            None,
            vec![(gate(), logical(flag(), Operator::And, quotient_exceeds_one()))],
            Some(lit(ScalarValue::Boolean(Some(false)))),
        )
        .unwrap(),
    ) as Arc<dyn PhysicalExpr>;
    let lowered = lower("AND in a CASE branch", &guarded);
    let NativeExpr::Case { branches, .. } = &lowered else { panic!("not a CASE: {lowered:?}") };
    let (activation, _) = restriction_of(compared_quotient_divisor(right_operand(&branches[0].then)));
    for (gate_value, flag_value) in tri.into_iter().flat_map(|gate| tri.into_iter().map(move |flag| (gate, flag))) {
        let expected = gate_value == Some(true) && flag_value != Some(false);
        assert_eq!(
            activation_value(activation, &[("gate", gate_value), ("flag", flag_value)]) == Some(true),
            expected,
            "gate {gate_value:?}, flag {flag_value:?}"
        );
    }

    // The right operand of an outer AND restricts an inner AND by both left operands.
    let nested = logical(flag(), Operator::And, logical(gate(), Operator::And, quotient_exceeds_one()));
    let lowered = lower("AND in the right operand of an AND", &nested);
    let (activation, _) = restriction_of(compared_quotient_divisor(right_operand(right_operand(&lowered))));
    for (gate_value, flag_value) in tri.into_iter().flat_map(|gate| tri.into_iter().map(move |flag| (gate, flag))) {
        let expected = gate_value != Some(false) && flag_value != Some(false);
        assert_eq!(
            activation_value(activation, &[("gate", gate_value), ("flag", flag_value)]) == Some(true),
            expected,
            "gate {gate_value:?}, flag {flag_value:?}"
        );
    }
}

#[test]
fn a_long_chain_of_fallible_and_conditions_stays_on_datafusion_instead_of_growing_without_bound() {
    let schema =
        Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, true), Field::new("y", DataType::Int64, true)]));
    let zero = || lit(ScalarValue::Int64(Some(0)));
    let conjunction_of_guarded_quotients = |conjuncts: usize| -> Arc<dyn PhysicalExpr> {
        (0..conjuncts)
            .map(|_| {
                let guard = binary(col("x", &schema).unwrap(), Operator::NotEq, zero(), &schema).unwrap();
                let quotient =
                    binary(col("y", &schema).unwrap(), Operator::Divide, col("x", &schema).unwrap(), &schema).unwrap();
                let exceeds = binary(quotient, Operator::Gt, zero(), &schema).unwrap();
                binary(guard, Operator::And, exceeds, &schema).unwrap()
            })
            .reduce(|left, right| binary(left, Operator::And, right, &schema).unwrap())
            .unwrap()
    };

    assert_validation_lowering_parity("three guarded quotients", &conjunction_of_guarded_quotients(3), &schema);

    let long_chain = conjunction_of_guarded_quotients(16);
    validate_physical_expr_contract(&long_chain, &schema).expect("the contract admits the shape");
    let (reason, detail) = lower_physical_expr_for_test(&long_chain, &schema).unwrap_err().into_detail(None);
    assert_eq!(reason, CapabilityReason::UnsupportedExpression);
    let blocking = detail.blocking().expect("the rejection names the division");
    assert_eq!(blocking.kind(), "binary_operator");
}

#[test]
fn decimal_division_is_restricted_inside_case_branches_whatever_the_divisor() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Decimal128(10, 2), true),
        Field::new("b", DataType::Decimal128(10, 2), true),
        Field::new("flag", DataType::Boolean, true),
    ]));
    let divisors: [(&str, Arc<dyn PhysicalExpr>); 2] = [
        ("column divisor", col("b", &schema).unwrap()),
        ("literal divisor", lit(ScalarValue::Decimal128(Some(250), 10, 2))),
    ];
    for (label, divisor) in divisors {
        let quotient = binary(col("a", &schema).unwrap(), Operator::Divide, divisor, &schema).unwrap();
        let lowered = lower_physical_expr_for_test(&quotient, &schema).unwrap();
        assert!(
            !matches!(right_operand(&lowered), NativeExpr::Case { .. }),
            "{label}: a division outside CASE evaluates every row, as DataFusion does"
        );

        let guarded = Arc::new(
            CaseExpr::try_new(None, vec![(col("flag", &schema).unwrap(), Arc::clone(&quotient))], None).unwrap(),
        ) as Arc<dyn PhysicalExpr>;
        assert_validation_lowering_parity(label, &guarded, &schema);
        let lowered = lower_physical_expr_for_test(&guarded, &schema).unwrap();
        let NativeExpr::Case { branches, .. } = &lowered else { panic!("not a CASE: {lowered:?}") };
        assert!(
            matches!(right_operand(&branches[0].then), NativeExpr::Case { .. }),
            "{label}: a division in a CASE branch checks only the rows that reach the branch"
        );
    }
}

#[test]
fn join_residual_admits_decimal_division_for_checked_post_join_evaluation() {
    let decimal = || DataType::Decimal128(10, 2);
    let left_schema = Arc::new(Schema::new(vec![Field::new("l", decimal(), false)]));
    let right_schema = Arc::new(Schema::new(vec![Field::new("r", decimal(), false)]));
    let filter_schema =
        Arc::new(Schema::new(vec![Field::new("l", decimal(), false), Field::new("r", decimal(), false)]));
    let filter = |expr: Arc<dyn PhysicalExpr>| {
        JoinFilter::new(
            expr,
            vec![
                ColumnIndex { index: 0, side: DataFusionJoinSide::Left },
                ColumnIndex { index: 0, side: DataFusionJoinSide::Right },
            ],
            Arc::clone(&filter_schema),
        )
    };
    let quotient =
        binary(col("l", &filter_schema).unwrap(), Operator::Divide, col("r", &filter_schema).unwrap(), &filter_schema)
            .unwrap();
    let comparison =
        binary(quotient, Operator::Gt, lit(ScalarValue::Decimal128(Some(100), 10, 2)), &filter_schema).unwrap();

    let filter = filter(comparison);
    let validated = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN)
        .expect("decimal residual uses checked GPU evaluation");
    assert!(validated.evaluates_after_matching());

    // Only the filter over matched pairs checks the division. A join without
    // keys, or one that keeps unmatched rows, would run it in the cuDF AST.
    for join in [None, Some((&NativeJoinType::Left, NativeJoinSide::Right))] {
        let rejection = validate_join_residual(&filter, &left_schema, &right_schema, join).unwrap_err();
        assert_eq!(rejection.capability(), ExpressionCapability::JoinResidualShape, "{join:?}");
        assert!(
            matches!(
                rejection.subject(),
                ExpressionRejectionSubject::BinaryOperator { operator: Operator::Divide, .. }
            ),
            "{join:?}: {:?}",
            rejection.subject()
        );
    }
}

#[test]
fn join_residual_casts_to_ast_targets_filter_matched_pairs_only_when_they_can_fail() {
    let left_schema = Arc::new(Schema::new(vec![Field::new("l", DataType::Int32, false)]));
    let right_schema = Arc::new(Schema::new(vec![Field::new("r", DataType::Int64, false)]));
    let filter_schema =
        Arc::new(Schema::new(vec![Field::new("l", DataType::Int32, false), Field::new("r", DataType::Int64, false)]));
    let cast = |name: &str, target: DataType| -> Arc<dyn PhysicalExpr> {
        Arc::new(CastExpr::new(col(name, &filter_schema).unwrap(), target, None))
    };
    let filter = |expr: Arc<dyn PhysicalExpr>| {
        JoinFilter::new(
            expr,
            vec![
                ColumnIndex { index: 0, side: DataFusionJoinSide::Left },
                ColumnIndex { index: 0, side: DataFusionJoinSide::Right },
            ],
            Arc::clone(&filter_schema),
        )
    };

    // The AST casts to BIGINT UNSIGNED without the range check, so an inner
    // join filters its matched pairs with the cast and a left join, which
    // keeps its unmatched rows, leaves it on DataFusion.
    let failing_cast =
        binary(cast("l", DataType::UInt64), Operator::Eq, cast("r", DataType::UInt64), &filter_schema).unwrap();
    let failing_cast = filter(failing_cast);
    let validated = validate_join_residual(&failing_cast, &left_schema, &right_schema, KEYED_INNER_JOIN)
        .expect("the inner join checks the cast on matched pairs");
    assert!(validated.evaluates_after_matching());
    let left_join = Some((&NativeJoinType::Left, NativeJoinSide::Right));
    let rejection = validate_join_residual(&failing_cast, &left_schema, &right_schema, left_join).unwrap_err();
    assert_eq!(rejection.capability(), ExpressionCapability::CastPair);

    let safe_cast =
        binary(cast("l", DataType::Int64), Operator::Eq, col("r", &filter_schema).unwrap(), &filter_schema).unwrap();
    let safe_cast = filter(safe_cast);
    let validated = validate_join_residual(&safe_cast, &left_schema, &right_schema, KEYED_INNER_JOIN)
        .expect("an Int32 to Int64 cast cannot fail");
    assert!(!validated.evaluates_after_matching(), "the AST evaluates a cast that cannot fail");
}

#[test]
fn join_residual_checked_arithmetic_filters_matched_pairs_and_is_rejected_where_unmatched_rows_stay() {
    let timestamp = DataType::Timestamp(TimeUnit::Millisecond, None);
    let left_schema = Arc::new(Schema::new(vec![
        Field::new("l", DataType::Int64, false),
        Field::new("t", timestamp.clone(), false),
        Field::new("f", DataType::Float64, false),
    ]));
    let right_schema = Arc::new(Schema::new(vec![
        Field::new("r", DataType::Int64, false),
        Field::new("u", timestamp.clone(), false),
        Field::new("g", DataType::Float64, false),
    ]));
    let filter_schema = Arc::new(Schema::new(vec![
        Field::new("l", DataType::Int64, false),
        Field::new("t", timestamp.clone(), false),
        Field::new("f", DataType::Float64, false),
        Field::new("r", DataType::Int64, false),
        Field::new("u", timestamp, false),
        Field::new("g", DataType::Float64, false),
    ]));
    let column = |name: &str| col(name, &filter_schema).unwrap();
    let op = |left, operator, right| binary(left, operator, right, &filter_schema).unwrap();
    let filter = |expr: Arc<dyn PhysicalExpr>| {
        JoinFilter::new(
            expr,
            vec![
                ColumnIndex { index: 0, side: DataFusionJoinSide::Left },
                ColumnIndex { index: 1, side: DataFusionJoinSide::Left },
                ColumnIndex { index: 2, side: DataFusionJoinSide::Left },
                ColumnIndex { index: 0, side: DataFusionJoinSide::Right },
                ColumnIndex { index: 1, side: DataFusionJoinSide::Right },
                ColumnIndex { index: 2, side: DataFusionJoinSide::Right },
            ],
            Arc::clone(&filter_schema),
        )
    };
    let one = || lit(ScalarValue::Int64(Some(1)));
    let five_ms = || lit(ScalarValue::DurationMillisecond(Some(5)));
    let left_join = Some((&NativeJoinType::Left, NativeJoinSide::Right));

    // Integer `/` and `%` fail on a zero divisor and timestamp `-` on
    // overflow, and the cuDF AST checks neither. Only the filter over matched
    // pairs evaluates them on the pairs DataFusion evaluates, whether they
    // read one input or both.
    for (label, residual, operator) in [
        (
            "integer / by a column of one input",
            op(op(column("l"), Operator::Divide, column("l")), Operator::Lt, column("r")),
            Operator::Divide,
        ),
        (
            "integer / across both inputs",
            op(op(column("l"), Operator::Divide, column("r")), Operator::Gt, one()),
            Operator::Divide,
        ),
        (
            "integer % across both inputs",
            op(op(column("l"), Operator::Modulo, column("r")), Operator::Eq, one()),
            Operator::Modulo,
        ),
        (
            "timestamp - of one input",
            op(
                op(op(column("t"), Operator::Minus, column("t")), Operator::Gt, five_ms()),
                Operator::And,
                op(column("l"), Operator::Eq, column("r")),
            ),
            Operator::Minus,
        ),
        (
            "timestamp - across both inputs",
            op(op(column("t"), Operator::Minus, column("u")), Operator::Gt, five_ms()),
            Operator::Minus,
        ),
    ] {
        let filter = filter(residual);
        let validated = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN)
            .unwrap_or_else(|error| panic!("{label} must validate in an inner join: {error:?}"));
        assert!(validated.evaluates_after_matching(), "{label}");
        assert!(validated.materializations().is_empty(), "{label}: the checked operation stays in the residual");

        let rejection = validate_join_residual(&filter, &left_schema, &right_schema, left_join).unwrap_err();
        assert_eq!(rejection.capability(), ExpressionCapability::JoinResidualShape, "{label}");
        assert!(
            matches!(rejection.subject(), ExpressionRejectionSubject::BinaryOperator { operator: subject, .. } if *subject == operator),
            "{label}: {:?}",
            rejection.subject()
        );
    }

    // `POWER` fails for a zero base with a negative exponent, which the AST
    // does not check either.
    let power = |base, exponent| scalar_function("power", math::power(), vec![base, exponent], DataType::Float64);
    let half = || lit(ScalarValue::Float64(Some(0.5)));
    for (label, residual) in [
        (
            "power of one input",
            op(
                op(power(column("f"), column("f")), Operator::Gt, half()),
                Operator::And,
                op(column("l"), Operator::Lt, column("r")),
            ),
        ),
        ("power across both inputs", op(power(column("f"), column("g")), Operator::Gt, half())),
    ] {
        let filter = filter(residual);
        let validated = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN).unwrap();
        assert!(validated.evaluates_after_matching(), "{label}");
        assert!(validated.materializations().is_empty(), "{label}");
        let rejection = validate_join_residual(&filter, &left_schema, &right_schema, left_join).unwrap_err();
        assert_eq!(rejection.capability(), ExpressionCapability::JoinResidualScalarFunction, "{label}");
        assert_eq!(rejection.subject(), &ExpressionRejectionSubject::ScalarFunction("power".to_string()), "{label}");
    }
    // The AST evaluates a small literal exponent as a product, in every join.
    // Its `pow` is not exact, so any other call that cannot fail runs after
    // matching or rejects the join.
    let difference = || op(column("f"), Operator::Minus, column("g"));
    let float = |value| lit(ScalarValue::Float64(Some(value)));
    for exponent in [1.0, 2.0, 3.0, 4.0] {
        let filter = filter(op(power(difference(), float(exponent)), Operator::Gt, half()));
        for join in [KEYED_INNER_JOIN, left_join, None] {
            let validated = validate_join_residual(&filter, &left_schema, &right_schema, join).unwrap();
            assert!(!validated.evaluates_after_matching(), "{exponent} {join:?}");
            assert!(validated.materializations().is_empty(), "{exponent} {join:?}");
        }
    }
    for (label, call) in [
        ("exponent 0", power(difference(), float(0.0))),
        ("exponent 0.5", power(difference(), float(0.5))),
        ("exponent 5", power(difference(), float(5.0))),
        ("literal base", power(float(2.0), difference())),
        ("nested", power(power(difference(), float(2.0)), float(2.0))),
    ] {
        let filter = filter(op(call, Operator::Gt, half()));
        let validated = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN).unwrap();
        assert!(validated.evaluates_after_matching(), "{label}");
        for join in [left_join, None] {
            let rejection = validate_join_residual(&filter, &left_schema, &right_schema, join).unwrap_err();
            assert_eq!(rejection.capability(), ExpressionCapability::JoinResidualScalarFunction, "{label}");
            let power = ExpressionRejectionSubject::ScalarFunction("power".to_string());
            assert_eq!(rejection.subject(), &power, "{label}");
        }
    }

    // A floating-point `%` cannot fail, but the AST has no verified
    // remainder, and the AST casts a sum to no decimal type. The filter over
    // matched pairs evaluates both, alone or beside a checked operation.
    let remainder =
        op(op(column("f"), Operator::Modulo, column("g")), Operator::Gt, lit(ScalarValue::Float64(Some(0.5))));
    let widened_sum: Arc<dyn PhysicalExpr> =
        Arc::new(CastExpr::new(op(column("l"), Operator::Plus, column("r")), DataType::Decimal128(20, 0), None));
    let widened = op(widened_sum, Operator::Gt, lit(ScalarValue::Decimal128(Some(5), 20, 0)));
    for (label, post_join_only, capability) in [
        ("floating-point %", remainder, ExpressionCapability::JoinResidualShape),
        ("cast of a sum to a decimal", widened, ExpressionCapability::JoinResidualCastTarget),
    ] {
        let alone = filter(Arc::clone(&post_join_only));
        let validated = validate_join_residual(&alone, &left_schema, &right_schema, KEYED_INNER_JOIN)
            .unwrap_or_else(|error| panic!("{label} alone: {error:?}"));
        assert!(validated.evaluates_after_matching(), "{label} alone");
        let rejection = validate_join_residual(&alone, &left_schema, &right_schema, left_join).unwrap_err();
        assert_eq!(rejection.capability(), capability, "{label} has no filter in a left join");

        let division = op(op(column("l"), Operator::Divide, column("r")), Operator::Gt, one());
        let filter = filter(op(post_join_only, Operator::And, division));
        let validated = validate_join_residual(&filter, &left_schema, &right_schema, KEYED_INNER_JOIN)
            .unwrap_or_else(|error| panic!("{label} beside a division: {error:?}"));
        assert!(validated.evaluates_after_matching(), "{label}");
        let rejection = validate_join_residual(&filter, &left_schema, &right_schema, left_join).unwrap_err();
        assert!(
            matches!(
                rejection.subject(),
                ExpressionRejectionSubject::BinaryOperator { operator: Operator::Divide, .. }
            ),
            "{label}: a left join reports the checked operation: {:?}",
            rejection.subject()
        );
    }
}

#[test]
fn every_supported_scalar_function_kind_validates_then_lowers() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("text", DataType::Utf8, true),
        Field::new("number", DataType::Float64, true),
        Field::new("epoch", DataType::Int64, true),
        Field::new("timestamp", DataType::Timestamp(TimeUnit::Second, None), true),
        Field::new("list", DataType::new_list(DataType::Utf8, true), true),
    ]));
    let list = || col("list", &schema).unwrap();
    let text = || col("text", &schema).unwrap();
    let number = || col("number", &schema).unwrap();
    let epoch = || col("epoch", &schema).unwrap();
    let timestamp = || col("timestamp", &schema).unwrap();
    let utf8 = |value: &str| lit(ScalarValue::Utf8(Some(value.to_string())));
    let integer = |value| lit(ScalarValue::Int64(Some(value)));
    let functions = vec![
        (
            ScalarFunctionKind::Substring,
            scalar_function("substring", unicode::substr(), vec![text(), integer(1), integer(2)], DataType::Utf8),
        ),
        (
            ScalarFunctionKind::Extract,
            scalar_function("date_part", datetime::date_part(), vec![utf8("year"), timestamp()], DataType::Float64),
        ),
        (
            ScalarFunctionKind::DateTrunc,
            scalar_function(
                "date_trunc",
                datetime::date_trunc(),
                vec![utf8("second"), timestamp()],
                DataType::Timestamp(TimeUnit::Second, None),
            ),
        ),
        (
            ScalarFunctionKind::ToTimestampSeconds,
            scalar_function(
                "to_timestamp_seconds",
                datetime::to_timestamp_seconds(&ConfigOptions::new()),
                vec![epoch()],
                DataType::Timestamp(TimeUnit::Second, None),
            ),
        ),
        (ScalarFunctionKind::Lower, scalar_function("lower", string::lower(), vec![text()], DataType::Utf8)),
        (ScalarFunctionKind::Upper, scalar_function("upper", string::upper(), vec![text()], DataType::Utf8)),
        (ScalarFunctionKind::Trim, scalar_function("btrim", string::btrim(), vec![text()], DataType::Utf8)),
        (
            ScalarFunctionKind::LeftTrim,
            scalar_function("ltrim", string::ltrim(), vec![text(), utf8("x")], DataType::Utf8),
        ),
        (
            ScalarFunctionKind::RightTrim,
            scalar_function("rtrim", string::rtrim(), vec![text(), utf8("x")], DataType::Utf8),
        ),
        (
            ScalarFunctionKind::Contains,
            scalar_function("contains", string::contains(), vec![text(), utf8("x")], DataType::Boolean),
        ),
        (
            ScalarFunctionKind::StartsWith,
            scalar_function("starts_with", string::starts_with(), vec![text(), utf8("x")], DataType::Boolean),
        ),
        (
            ScalarFunctionKind::EndsWith,
            scalar_function("ends_with", string::ends_with(), vec![text(), utf8("x")], DataType::Boolean),
        ),
        (
            ScalarFunctionKind::StringLength,
            scalar_function("character_length", unicode::character_length(), vec![text()], DataType::Int64),
        ),
        (
            ScalarFunctionKind::OctetLength,
            scalar_function("octet_length", string::octet_length(), vec![text()], DataType::Int32),
        ),
        (
            ScalarFunctionKind::ListElement,
            scalar_function(
                "array_element",
                functions_nested::extract::array_element_udf(),
                vec![list(), integer(-1)],
                DataType::Utf8,
            ),
        ),
        (
            ScalarFunctionKind::ListLength,
            scalar_function(
                "array_length",
                functions_nested::length::array_length_udf(),
                vec![list(), integer(1)],
                DataType::UInt64,
            ),
        ),
        (
            ScalarFunctionKind::ListLength,
            scalar_function(
                "cardinality",
                functions_nested::cardinality::cardinality_udf(),
                vec![list()],
                DataType::UInt64,
            ),
        ),
        (
            ScalarFunctionKind::RegexpReplace,
            scalar_function(
                "regexp_replace",
                regex::regexp_replace(),
                vec![text(), utf8("x"), utf8("y")],
                DataType::Utf8,
            ),
        ),
        (
            ScalarFunctionKind::Concat,
            scalar_function("concat", string::concat(), vec![text(), utf8("x")], DataType::Utf8),
        ),
        (ScalarFunctionKind::Abs, scalar_function("abs", math::abs(), vec![number()], DataType::Float64)),
        (
            ScalarFunctionKind::UnaryMath(UnaryMathOp::Sqrt),
            scalar_function("sqrt", math::sqrt(), vec![number()], DataType::Float64),
        ),
        (
            ScalarFunctionKind::UnaryMath(UnaryMathOp::Ln),
            scalar_function("ln", math::ln(), vec![number()], DataType::Float64),
        ),
        (
            ScalarFunctionKind::UnaryMath(UnaryMathOp::Exp),
            scalar_function("exp", math::exp(), vec![number()], DataType::Float64),
        ),
        (
            ScalarFunctionKind::UnaryMath(UnaryMathOp::Floor),
            scalar_function("floor", math::floor(), vec![number()], DataType::Float64),
        ),
        (
            ScalarFunctionKind::UnaryMath(UnaryMathOp::Ceil),
            scalar_function("ceil", math::ceil(), vec![number()], DataType::Float64),
        ),
        (
            ScalarFunctionKind::Power,
            scalar_function("power", math::power(), vec![number(), number()], DataType::Float64),
        ),
        (
            ScalarFunctionKind::Round,
            scalar_function("round", math::round(), vec![number(), integer(2)], DataType::Float64),
        ),
        (
            ScalarFunctionKind::NullIf,
            scalar_function(
                "nullif",
                core::nullif(),
                vec![number(), lit(ScalarValue::Float64(Some(0.0)))],
                DataType::Float64,
            ),
        ),
    ];

    for (kind, expr) in functions {
        let function = expr.downcast_ref::<ScalarFunctionExpr>().unwrap();
        assert_eq!(ScalarFunctionKind::from_scalar_function(function).unwrap(), kind);
        assert_validation_lowering_parity(function.name(), &expr, &schema);
    }
}

#[test]
fn string_length_functions_lower_to_their_own_unit() {
    let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, true)]));
    let characters = scalar_function(
        "character_length",
        unicode::character_length(),
        vec![col("text", &schema).unwrap()],
        DataType::Int32,
    );
    let bytes =
        scalar_function("octet_length", string::octet_length(), vec![col("text", &schema).unwrap()], DataType::Int32);

    match lower_physical_expr_for_test(&characters, &schema).unwrap() {
        NativeExpr::StringLength { unit: StringLengthUnit::Characters, output_type: DataType::Int32, .. } => {},
        other => panic!("character_length must lower to the character unit: {other:?}"),
    }
    match lower_physical_expr_for_test(&bytes, &schema).unwrap() {
        NativeExpr::StringLength { unit: StringLengthUnit::Bytes, output_type: DataType::Int32, .. } => {},
        other => panic!("octet_length must lower to the byte unit: {other:?}"),
    }
}

#[test]
fn extract_time_fields_validate_over_timestamps_and_reject_date32_timezone_and_nanosecond() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts_ns", DataType::Timestamp(TimeUnit::Nanosecond, None), true),
        Field::new("ts_s", DataType::Timestamp(TimeUnit::Second, None), true),
        Field::new("d", DataType::Date32, true),
        Field::new("ts_utc", DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())), true),
    ]));
    let date_part = |field: &str, column: &str| {
        scalar_function(
            "date_part",
            datetime::date_part(),
            vec![lit(ScalarValue::Utf8(Some(field.to_string()))), col(column, &schema).unwrap()],
            DataType::Int32,
        )
    };

    for (name, expected) in [
        ("hour", NativeDatePart::Hour),
        ("minute", NativeDatePart::Minute),
        ("second", NativeDatePart::Second),
        ("millisecond", NativeDatePart::Millisecond),
        ("microsecond", NativeDatePart::Microsecond),
    ] {
        for column in ["ts_ns", "ts_s"] {
            let expr = date_part(name, column);
            validate_physical_expr_contract(&expr, &schema)
                .unwrap_or_else(|error| panic!("{name} over {column} must validate: {error:?}"));
            match lower_physical_expr_for_test(&expr, &schema).unwrap() {
                NativeExpr::Extract { field, .. } => assert_eq!(field, expected, "{name} over {column}"),
                other => panic!("{name} over {column} must lower to EXTRACT: {other:?}"),
            }
        }
    }

    for (label, expr, reason) in [
        ("hour over Date32", date_part("hour", "d"), CapabilityReason::UnsupportedType),
        ("hour over a timezone timestamp", date_part("hour", "ts_utc"), CapabilityReason::UnsupportedType),
        ("nanosecond over a timestamp", date_part("nanosecond", "ts_ns"), CapabilityReason::UnsupportedExpression),
    ] {
        let rejection = validate_physical_expr_contract(&expr, &schema).unwrap_err();
        assert_eq!(rejection.capability_reason(), reason, "{label}");
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct ShadowingScalarFunc {
    signature: Signature,
}

impl ScalarUDFImpl for ShadowingScalarFunc {
    fn name(&self) -> &str {
        "upper"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> DataFusionResult<DataType> {
        Ok(DataType::Utf8)
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> DataFusionResult<ColumnarValue> {
        unreachable!("shadowing test UDFs are never executed")
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct ShadowingMedianFunc {
    signature: Signature,
}

impl AggregateUDFImpl for ShadowingMedianFunc {
    fn name(&self) -> &str {
        "median"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> DataFusionResult<DataType> {
        Ok(DataType::Float64)
    }

    fn accumulator(&self, _args: AccumulatorArgs) -> DataFusionResult<Box<dyn Accumulator>> {
        unreachable!("shadowing test UDAFs are never executed")
    }
}

#[test]
fn list_functions_reject_arguments_and_lists_without_a_native_form() {
    let item = |data_type| Arc::new(Field::new_list_field(data_type, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("list", DataType::List(item(DataType::Int32)), true),
        Field::new("nested", DataType::List(item(DataType::List(item(DataType::Int32)))), true),
        Field::new("fixed", DataType::FixedSizeList(item(DataType::Int32), 2), true),
        Field::new("position", DataType::Int64, true),
    ]));
    let column = |name| col(name, &schema).unwrap();
    let integer = |value| lit(ScalarValue::Int64(value));
    let element = |list, index| {
        let udf = functions_nested::extract::array_element_udf();
        scalar_function("array_element", udf, vec![column(list), index], DataType::Int32)
    };
    let length = |list, dimension| {
        let udf = functions_nested::length::array_length_udf();
        scalar_function("array_length", udf, vec![column(list), dimension], DataType::UInt64)
    };
    let beyond_i32 = i64::from(i32::MAX) + 1;

    assert_validation_lowering_parity("list[2]", &element("list", integer(Some(2))), &schema);
    for (label, expr, capability) in [
        ("a column index", element("list", column("position")), ExpressionCapability::ScalarFunctionArguments),
        ("a NULL index", element("list", integer(None)), ExpressionCapability::ScalarFunctionArguments),
        ("a wide index", element("list", integer(Some(beyond_i32))), ExpressionCapability::ScalarFunctionArguments),
        ("dimension 2", length("list", integer(Some(2))), ExpressionCapability::ScalarFunctionArguments),
        ("a nested list", element("nested", integer(Some(1))), ExpressionCapability::PhysicalExpression),
        ("a fixed-size list", length("fixed", integer(Some(1))), ExpressionCapability::PhysicalExpression),
    ] {
        let rejection = validate_physical_expr_contract(&expr, &schema).unwrap_err();
        assert_eq!(rejection.capability(), capability, "{label}");
    }
}

#[test]
fn scalar_function_shadowed_by_name_is_rejected() {
    let schema = Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, true)]));
    let shadowing = Arc::new(ScalarUDF::new_from_impl(ShadowingScalarFunc {
        signature: Signature::string(1, Volatility::Immutable),
    }));
    let expr = scalar_function("upper", shadowing, vec![col("text", &schema).unwrap()], DataType::Utf8);
    let function = expr.downcast_ref::<ScalarFunctionExpr>().unwrap();
    assert_eq!(function.name(), "upper");
    assert!(ScalarFunctionKind::from_scalar_function(function).is_err());
    assert!(validate_physical_expr_contract(&expr, &schema).is_err());
}

#[test]
fn aggregate_function_shadowed_by_name_resolves_to_no_native_kind() {
    let shadowing = AggregateUDF::new_from_impl(ShadowingMedianFunc {
        signature: Signature::uniform(1, vec![DataType::Float64], Volatility::Immutable),
    });
    assert_eq!(shadowing.name(), "median");
    assert_eq!(native_aggregate_function_kind(&shadowing), None);
    assert_eq!(
        native_aggregate_function_kind(&AggregateUDF::new_from_impl(Median::default())),
        Some(NativeAggregateFunction::Median)
    );
}
