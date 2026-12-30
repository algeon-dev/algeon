use std::sync::Arc;

use query_engine::rapids_backend::rapids_analysis_context;
use query_planning::{
    capability::{CapabilityDecision, Reason},
    expr::ColumnRef,
};

use super::*;

#[test]
fn bounded_native_multi_join_rejects_unsupported_mixed_residual_before_source_read() {
    let left_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
    ]));
    let orders_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
    ]));
    let region_schema = Arc::new(Schema::new(vec![Field::new("order_id", DataType::Int32, false)]));
    let first_join_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
    ]));
    let second_join_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
    ]));

    let mut builder = QueryPlanBuilder::new();
    let lineitem = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::from_path(
        "/tmp/bounded-multi-join-invalid-residual-left-does-not-need-to-exist.parquet",
        Arc::clone(&left_schema),
        vec!["order_id".into(), "qty".into()],
    )));
    let orders = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::from_path(
        "/tmp/bounded-multi-join-invalid-residual-orders-does-not-need-to-exist.parquet",
        Arc::clone(&orders_schema),
        vec!["order_id".into(), "category".into()],
    )));
    let regions = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::from_path(
        "/tmp/bounded-multi-join-invalid-residual-regions-does-not-need-to-exist.parquet",
        Arc::clone(&region_schema),
        vec!["order_id".into()],
    )));
    let first_join = builder
        .add_join(
            lineitem,
            orders,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            first_join_schema,
        )
        .unwrap();
    let second_join = builder
        .add_join(
            first_join,
            regions,
            JoinSpec::new(JoinType::Left, vec![join_order_id_key()])
                .with_residual_predicate(Expr::binary(
                    Expr::like(Expr::input_column(0, "category", "category"), "t%"),
                    BinaryOp::And,
                    Expr::binary(
                        Expr::input_column(0, "qty", "qty"),
                        BinaryOp::Gt,
                        Expr::input_column(1, "order_id", "right_order_id"),
                    ),
                ))
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                ])
                .with_build_side(JoinSide::Right),
            second_join_schema,
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(second_join).unwrap();
    let analysis = plan.capability_analysis(rapids_analysis_context(PlanningPolicy::default()));
    // The LIKE residual is a node-local expression rejection on the second
    // join; no plan-family admission carries it anymore.
    let rejected_node = analysis
        .nodes
        .iter()
        .find(|node| node.node_id == second_join && matches!(&node.executable, CapabilityDecision::Rejected { .. }))
        .expect("unsupported residual expression should reject the second join node");
    let CapabilityDecision::Rejected { reason, facts } = &rejected_node.executable else {
        unreachable!("rejected node carries a rejection");
    };
    assert_eq!(*reason, Reason::UnsupportedJoinResidualExpressionCapability);
    assert_eq!(facts.get("expression_family").map(String::as_str), Some("like"));
    assert_eq!(facts.get("rule").map(String::as_str), Some("join_residual_expression_family_not_supported"));

    let context = backend_context_with_grant(1024 * 1024_u64);
    let error = match execute_query_plan(&context, &plan) {
        Ok(_) => panic!("unsupported bounded multi-join residual should fail before source reads"),
        Err(error) => error,
    };

    assert_eq!(error.code(), QueryErrorCode::UnsupportedExpression);
    assert_eq!(error.operation(), "query_engine.join.validate_residual");
    assert!(
        error.fact_value("expression").is_some_and(|expression| expression.contains("LIKE")),
        "LIKE residual should be visible in expression fact: {:?}",
        error.fact_value("expression")
    );
    assert_eq!(error.fact_value("path"), None);
    assert_eq!(error.wire_fact("memory_boundary").as_deref(), None);
}
