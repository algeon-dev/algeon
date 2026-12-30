use std::sync::Arc;

use cudf::testing::run_named_cases;
use query_engine::rapids_backend::rapids_analysis_context;
use query_planning::{capability::Reason, expr::GroupingSetsSpec, policy::PlanningPolicy};

use super::*;

#[test]
fn native_plan_can_represent_proven_benchmark_shape() {
    let input_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::UInt32, false),
        Field::new("payload", DataType::Int64, false),
        Field::new("m00", DataType::Float64, false),
        Field::new("m01", DataType::Float64, false),
    ]));
    let projected_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::UInt32, false),
        Field::new("x00", DataType::Float64, false),
    ]));
    let aggregated_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::UInt32, false),
        Field::new("sum_x00", DataType::Float64, true),
    ]));

    let source = LocalParquetSource::from_files(
        vec![LocalParquetFile::new("/tmp/source-contract.parquet").with_file_size_bytes(3_235_196_281)],
        Arc::clone(&input_schema),
        vec!["key".to_string(), "payload".to_string(), "m00".to_string(), "m01".to_string()],
    );
    let filter = Expr::binary(Expr::column("payload"), BinaryOp::GtEq, Expr::literal(LiteralValue::Int64(10)));
    let projection =
        vec![Expr::column("key"), Expr::binary(Expr::column("m00"), BinaryOp::Add, Expr::column("m01")).alias("x00")];
    let aggregate = AggregateSpec::new(
        vec![Expr::column("key")],
        vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("x00"), "sum_x00")],
    );
    let sort = SortSpec::new(vec![
        SortExpr::new(Expr::column("sum_x00"), true, false),
        SortExpr::new(Expr::column("key"), false, true),
    ]);

    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(source));
    let filter = builder.add_filter(source, filter).unwrap();
    let projection = builder.add_projection(filter, projection_outputs(projection, projected_schema)).unwrap();
    let aggregate = builder.add_aggregate(projection, aggregate, Arc::clone(&aggregated_schema)).unwrap();
    let sort = builder.add_sort(aggregate, sort).unwrap();
    let limit = builder.add_limit(sort, LimitSpec::fetch(100)).unwrap();
    let plan = builder.finish_with_host_sink(limit).unwrap();

    assert_eq!(plan.output_schema().fields().len(), 2);
    assert!(matches!(plan.sink(), ResultSink::HostArrow { input, .. } if *input == limit));
    assert!(plan.sink().materializes_host_boundary());
    assert_eq!(plan.node(sort).unwrap().facts.output_ordering.len(), 2);
    assert_eq!(plan.node(limit).unwrap().facts.output_ordering.len(), 2);
    assert!(matches!(plan.root_node().kind, PlanNode::Limit(_)));
}

#[test]
fn t_agg_strategy_cases() {
    run_named_cases(&[
        (
            "plan_contracts::aggregate_strategy_capability_selects_partitioned_merge_for_final_merge_stage",
            aggregate_strategy_capability_selects_partitioned_merge_for_final_merge_stage,
        ),
        (
            "plan_contracts::aggregate_strategy_capability_treats_median_as_single_stage_only",
            aggregate_strategy_capability_treats_median_as_single_stage_only,
        ),
        (
            "plan_contracts::aggregate_strategy_capability_keeps_libcudf_groupby_for_single_stage",
            aggregate_strategy_capability_keeps_libcudf_groupby_for_single_stage,
        ),
        (
            "plan_contracts::aggregate_strategy_capability_rejects_partitioned_merge_for_unsupported_final_merge_shapes",
            aggregate_strategy_capability_rejects_partitioned_merge_for_unsupported_final_merge_shapes,
        ),
    ]);
}

fn aggregate_strategy_capability_selects_partitioned_merge_for_final_merge_stage() {
    let input_schema = Schema::new(vec![
        Field::new("returnflag", DataType::Utf8, true),
        Field::new("linestatus", DataType::Utf8, true),
        Field::new("sum_qty", DataType::Int64, true),
    ]);
    let aggregate = AggregateSpec::new(
        vec![Expr::column("returnflag"), Expr::column("linestatus")],
        vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("quantity"), "sum_qty")],
    );

    let rollup = GroupingSetsSpec::new(vec![vec![false, false], vec![false, true], vec![true, true]], "__grouping_id");

    for aggregate in [aggregate.clone(), aggregate.with_grouping_sets(rollup)] {
        let decision =
            aggregate_strategy_capability_decision(&aggregate, &input_schema, AggregateExecutionStage::FinalMerge);

        assert_eq!(decision.selected_strategy, AggregateExecutionStrategy::PartitionedMerge);
        assert_eq!(decision.facts.get("selected_strategy").map(String::as_str), Some("partitioned_merge"));
        assert_eq!(decision.facts.get("execution_stage").map(String::as_str), Some("final_merge"));
        assert_eq!(decision.facts.get("partitioned_merge_rejected_reason").map(String::as_str), Some("none"));
        assert_eq!(decision.facts.get("partitioned_merge_contract_status").map(String::as_str), Some("available"));
        assert_eq!(decision.rejected_candidate_summary(), "none");
    }
}

fn aggregate_strategy_capability_treats_median_as_single_stage_only() {
    let input_schema =
        Schema::new(vec![Field::new("key", DataType::Utf8, false), Field::new("value", DataType::Int64, false)]);
    let aggregate = AggregateSpec::new(
        vec![Expr::column("key")],
        vec![AggregateExpr::new(AggregateFunction::Median, Expr::column("value"), "median_value")],
    );

    let partial = aggregate_strategy_capability_decision(&aggregate, &input_schema, AggregateExecutionStage::Partial);
    assert_eq!(partial.selected_strategy, AggregateExecutionStrategy::LibcudfGroupby);
    assert_eq!(
        partial.facts.get("partitioned_merge_rejected_reason").map(String::as_str),
        Some("partitioned_merge_requires_final_merge_stage")
    );

    let final_merge =
        aggregate_strategy_capability_decision(&aggregate, &input_schema, AggregateExecutionStage::FinalMerge);
    assert_eq!(final_merge.selected_strategy, AggregateExecutionStrategy::LibcudfGroupby);
    assert_eq!(
        final_merge.facts.get("partitioned_merge_rejected_reason").map(String::as_str),
        Some("partitioned_merge_whole_group_aggregate_unsupported")
    );
}

#[test]
fn aggregate_node_capability_rejects_mixed_median_and_floating_statistical_functions() {
    let input_schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Float64, false)]));
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("stdev_value", DataType::Float64, true),
        Field::new("median_value", DataType::Float64, true),
    ]));
    let aggregate = AggregateSpec::new(
        vec![],
        vec![
            AggregateExpr::new(AggregateFunction::StddevSamp, Expr::column("value"), "stdev_value"),
            AggregateExpr::new(AggregateFunction::Median, Expr::column("value"), "median_value"),
        ],
    );

    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", input_schema)));
    let aggregate_id = builder.add_aggregate(source, aggregate, output_schema).unwrap();
    let plan = builder.finish_gpu_resident(aggregate_id).unwrap();
    let analysis = plan.capability_analysis(rapids_analysis_context(PlanningPolicy::default()));

    let node = analysis.nodes.iter().find(|node| node.node_id == aggregate_id).expect("aggregate node capability");
    let CapabilityDecision::Rejected { reason, facts } = &node.executable else {
        panic!("mixed median/statistical aggregate should reject, got {:?}", node.executable);
    };
    assert_eq!(*reason, Reason::UnsupportedAggregateExpressionCapability);
    assert_eq!(facts.get("rule").map(String::as_str), Some("whole_group_floating_statistical_mixed_unsupported"));
    assert_eq!(facts.get("expression_family").map(String::as_str), Some("aggregate"));
}

#[test]
fn aggregate_node_capability_rejects_whole_group_aggregates_it_cannot_run() {
    let rejected_rule = |expr: AggregateExpr, data_type: &DataType| {
        let schema = |data_type: &DataType| Arc::new(Schema::new(vec![Field::new("value", data_type.clone(), true)]));
        let output_type = match expr.function {
            AggregateFunction::ArrayAgg => DataType::new_list(data_type.clone(), true),
            AggregateFunction::StringAgg => DataType::LargeUtf8,
            _ => data_type.clone(),
        };
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", schema(data_type))));
        let aggregate_id =
            builder.add_aggregate(source, AggregateSpec::new(vec![], vec![expr]), schema(&output_type)).unwrap();
        let plan = builder.finish_gpu_resident(aggregate_id).unwrap();
        let analysis = plan.capability_analysis(rapids_analysis_context(PlanningPolicy::default()));

        let node = analysis.nodes.iter().find(|node| node.node_id == aggregate_id).expect("aggregate node capability");
        match &node.executable {
            CapabilityDecision::Rejected { reason, facts } => {
                assert_eq!(*reason, Reason::UnsupportedAggregateExpressionCapability);
                facts.get("rule").cloned()
            },
            _ => None,
        }
    };
    let over_value = |function| AggregateExpr::new(function, Expr::column("value"), "value");

    let fraction = |value| Some(LiteralValue::Float64(value));
    let delimiter = || Some(LiteralValue::Utf8(",".to_string()));
    let timestamp = DataType::Timestamp(TimeUnit::Microsecond, None);
    let input_type = "unsupported_whole_group_aggregate_input_type";
    let parameter = "aggregate_parameter_does_not_match_function";
    for (function, value, data_type, rejection) in [
        (AggregateFunction::Median, None, DataType::Float32, None),
        (AggregateFunction::Median, None, DataType::Decimal128(15, 2), Some(input_type)),
        (AggregateFunction::Median, fraction(0.5), DataType::Float64, Some(parameter)),
        (AggregateFunction::Percentile, fraction(0.0), DataType::Float64, None),
        (AggregateFunction::Percentile, fraction(1.0), DataType::Int64, None),
        (AggregateFunction::Percentile, fraction(1.5), DataType::Float64, Some(parameter)),
        (AggregateFunction::Percentile, fraction(f64::NAN), DataType::Float64, Some(parameter)),
        (AggregateFunction::Percentile, None, DataType::Float64, Some(parameter)),
        (AggregateFunction::Percentile, fraction(0.5), DataType::Utf8, Some(input_type)),
        (AggregateFunction::StringAgg, delimiter(), DataType::Utf8View, None),
        (AggregateFunction::StringAgg, None, DataType::Utf8, Some(parameter)),
        (AggregateFunction::StringAgg, delimiter(), DataType::Int64, Some(input_type)),
        (AggregateFunction::ArrayAgg, None, DataType::Utf8, None),
        (AggregateFunction::ArrayAgg, None, timestamp, Some(input_type)),
        (AggregateFunction::Sum, delimiter(), DataType::Int64, Some(parameter)),
        (AggregateFunction::FirstValue, None, DataType::new_list(DataType::Float32, true), None),
        (AggregateFunction::LastValue, delimiter(), DataType::Int64, Some(parameter)),
    ] {
        let case = format!("{function:?} {value:?} over {data_type:?}");
        let expr = over_value(function).with_parameter(value);
        assert_eq!(rejected_rule(expr, &data_type).as_deref(), rejection, "{case}");
    }
    for (function, rejection) in [
        (AggregateFunction::FirstValue, None),
        (AggregateFunction::LastValue, None),
        (AggregateFunction::ArrayAgg, Some("ignore_nulls_requires_first_or_last_value")),
        (AggregateFunction::Sum, Some("ignore_nulls_requires_first_or_last_value")),
    ] {
        let expr = over_value(function).with_ignore_nulls(true);
        assert_eq!(rejected_rule(expr, &DataType::Int64).as_deref(), rejection, "{function:?} IGNORE NULLS");
    }
    for (function, rejection) in [
        (AggregateFunction::LastValue, None),
        (AggregateFunction::ArrayAgg, Some("row_position_requires_first_or_last_value")),
    ] {
        let expr = over_value(function).with_row_position(Some(Expr::column("value")));
        assert_eq!(rejected_rule(expr, &DataType::Int32).as_deref(), rejection, "{function:?} by row position");
    }
}

fn aggregate_strategy_capability_keeps_libcudf_groupby_for_single_stage() {
    let input_schema =
        Schema::new(vec![Field::new("key", DataType::Utf8, false), Field::new("value", DataType::Int64, false)]);
    let aggregate = AggregateSpec::new(
        vec![Expr::column("key")],
        vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("value"), "sum_value")],
    );

    let decision = aggregate_strategy_capability_decision(&aggregate, &input_schema, AggregateExecutionStage::Single);

    assert_eq!(decision.selected_strategy, AggregateExecutionStrategy::LibcudfGroupby);
    assert_eq!(
        decision.facts.get("partitioned_merge_rejected_reason").map(String::as_str),
        Some("partitioned_merge_requires_final_merge_stage")
    );
}

fn aggregate_strategy_capability_rejects_partitioned_merge_for_unsupported_final_merge_shapes() {
    let input_schema =
        Schema::new(vec![Field::new("key", DataType::Utf8, false), Field::new("value", DataType::Int64, false)]);
    let scalar = AggregateSpec::new(
        vec![],
        vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("value"), "sum_value")],
    );
    let distinct = AggregateSpec::new(
        vec![Expr::column("key")],
        vec![
            AggregateExpr::new(AggregateFunction::Count, Expr::column("value"), "distinct_values").with_distinct(true),
        ],
    );
    let stddev = AggregateSpec::new(
        vec![Expr::column("key")],
        vec![AggregateExpr::new(AggregateFunction::StddevSamp, Expr::column("value"), "stddev_value")],
    );

    for (spec, reason) in [
        (&scalar, "partitioned_merge_requires_grouped_aggregate"),
        (&distinct, "partitioned_merge_distinct_aggregate_unsupported"),
        (&stddev, "partitioned_merge_floating_statistical_aggregate_unsupported"),
    ] {
        let decision = aggregate_strategy_capability_decision(spec, &input_schema, AggregateExecutionStage::FinalMerge);
        assert_ne!(decision.selected_strategy, AggregateExecutionStrategy::PartitionedMerge);
        assert_eq!(decision.facts.get("partitioned_merge_rejected_reason").map(String::as_str), Some(reason));
        assert_eq!(
            decision.facts.get("partitioned_merge_contract_status").map(String::as_str),
            Some("blocked_by_shape_or_stage")
        );
    }
}

#[test]
fn native_plan_can_represent_offset_only_limit() {
    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int32Array::from(vec![1, 2, 3]))]).unwrap();

    let mut builder = QueryPlanBuilder::new();
    let source =
        builder.add_source(SourceNode::LiteralBatch(LiteralBatchSource::new(Arc::clone(&schema), vec![batch])));
    let limit = builder.add_limit(source, LimitSpec::offset(2)).unwrap();
    let plan = builder.finish_with_host_sink(limit).unwrap();

    assert!(
        matches!(&plan.root_node().kind, PlanNode::Limit(node) if node.spec.skip == 2 && node.spec.fetch.is_none())
    );
    assert!(plan.to_string().contains("LiteralBatchSource batches=1 rows=3 schema_fields=1"));
    assert!(plan.to_string().contains("Limit input=n0 skip=2 fetch=none"));
    assert!(
        plan.capability_analysis(rapids_analysis_context(PlanningPolicy::default()))
            .nodes
            .iter()
            .all(|node| matches!(node.executable, CapabilityDecision::Satisfied))
    );
}

#[test]
fn projection_plan_facts_schema_is_derived_from_typed_outputs() {
    let input_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int32, false),
        Field::new("payload", DataType::Int64, false),
    ]));
    let output_field = Field::new("payload_copy", DataType::Int64, false);

    let mut builder = QueryPlanBuilder::new();
    let source =
        builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", Arc::clone(&input_schema))));
    let projection = builder
        .add_projection(
            source,
            vec![ProjectionOutput::new(Expr::column("payload").alias("payload_copy"), output_field.clone())],
        )
        .unwrap();
    let plan = builder.finish_gpu_resident(projection).unwrap();
    let node = plan.node(projection).unwrap();
    let PlanNode::Projection(projection_node) = &node.kind else {
        panic!("expected projection node");
    };

    assert_eq!(projection_node.outputs.len(), 1);
    assert_eq!(projection_node.outputs[0].field, output_field);
    assert_eq!(projection_node.output_schema().as_ref(), node.facts.output_schema.as_ref());
    assert_eq!(plan.output_schema().as_ref(), projection_node.output_schema().as_ref());
}

#[test]
fn native_plan_builder_rejects_empty_union() {
    let schema = Arc::new(Schema::new(vec![Field::new("key", DataType::Int32, false)]));

    let mut builder = QueryPlanBuilder::new();
    let error = builder.add_union(Vec::new(), schema).unwrap_err();
    assert_eq!(error.code(), QueryErrorCode::InvalidPlan);
    assert_eq!(error.operation(), "query_engine.plan.graph");
}

#[test]
fn with_host_sink_schema_attaches_metadata_above_frontend_named_sink() {
    // The executable root may run on synthetic unique names while the host
    // sink restores the frontend-visible schema (including duplicate names).
    // Replacing the host sink schema attaches schema-level metadata without
    // constraining the executable root.
    let executable_schema = Arc::new(Schema::new(vec![
        Field::new("__algeon_native_field_0_id", DataType::Int32, false),
        Field::new("__algeon_native_field_1_id", DataType::Int32, false),
    ]));
    let frontend_schema =
        Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false), Field::new("id", DataType::Int32, false)]));
    let source = LocalParquetSource::new(
        "/tmp/frontend-named.parquet",
        Arc::clone(&executable_schema),
        vec!["__algeon_native_field_0_id".into(), "__algeon_native_field_1_id".into()],
    );

    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(source));
    let plan = builder.finish_with_host_sink_schema(source, Arc::clone(&frontend_schema)).unwrap();

    let mut metadata = std::collections::HashMap::new();
    metadata.insert("owner".to_string(), "frontend".to_string());
    let annotated_schema = Arc::new(Schema::new_with_metadata(frontend_schema.fields().clone(), metadata.clone()));
    let plan = plan.with_host_sink_schema(Arc::clone(&annotated_schema)).unwrap();

    let ResultSink::HostArrow { schema, .. } = plan.sink() else {
        panic!("host sink schema replacement requires a host Arrow sink");
    };
    assert_eq!(schema.as_ref(), annotated_schema.as_ref());
    assert_eq!(plan.root_node().output_schema().fields(), executable_schema.fields());
}

#[test]
#[should_panic(expected = "host sink schema replacement must preserve the existing host sink fields")]
fn with_host_sink_schema_rejects_field_shape_changes() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let renamed = Arc::new(Schema::new(vec![Field::new("renamed", DataType::Int32, false)]));

    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::new(
        "/tmp/rename-reject.parquet",
        Arc::clone(&schema),
        vec!["id".into()],
    )));
    let plan = builder.finish_with_host_sink(source).unwrap();
    let _ = plan.with_host_sink_schema(renamed).unwrap();
}

#[test]
fn native_query_validation_rejects_unreachable_dag_nodes() {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let mut builder = QueryPlanBuilder::new();
    let root = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::new(
        "/tmp/root.parquet",
        Arc::clone(&schema),
        vec!["id".into()],
    )));
    let _unreachable = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::new(
        "/tmp/unreachable.parquet",
        Arc::clone(&schema),
        vec!["id".into()],
    )));
    let error = builder.finish_with_host_sink(root).unwrap_err();
    assert_eq!(error.code(), QueryErrorCode::InvalidPlan);
    assert_eq!(error.fact_value("node"), Some("n1"));
}
