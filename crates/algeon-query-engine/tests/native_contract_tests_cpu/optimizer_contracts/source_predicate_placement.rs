use super::*;

fn optimize(plan: QueryPlan, options: &NativeOptimizerOptions) -> QueryPlan {
    let result = optimize_query_plan(
        plan,
        options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();
    assert!(result.shared_resident_producers.is_empty());
    result.plan
}

/// Every pass of the table disabled, so the plan reaches placement as built.
fn placement_only() -> NativeOptimizerOptions {
    NativeOptimizerOptions {
        source_predicate_placement: SourcePredicatePlacementOptions::default(),
        ..NativeOptimizerOptions::disabled()
    }
}

fn local_sources(plan: &QueryPlan) -> Vec<(NodeId, &LocalParquetSource)> {
    plan.nodes().iter().filter_map(|node| local_parquet_source(plan, node.id).map(|source| (node.id, source))).collect()
}

fn key_equals(value: i32) -> Expr {
    Expr::binary(Expr::column("key"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(value)))
}

#[test]
fn placement_moves_a_reader_predicate_into_a_filter_above_its_source() {
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
        "fact",
        "fact",
        &["key", "value"],
        1024,
        100,
        key_equals(5),
    ));
    let projection = builder
        .add_projection(
            source,
            vec![ProjectionOutput::new(Expr::column("value"), Field::new("value", DataType::Int32, false))],
        )
        .unwrap();
    let plan = builder.finish_gpu_resident(projection).unwrap();
    let output_schema = Arc::clone(plan.output_schema());

    let placed = optimize(plan, &placement_only());

    let [(source_id, source)] = local_sources(&placed)[..] else { panic!("one source: {placed:?}") };
    assert_eq!(source.reader_predicate, None);
    assert_eq!(source.diagnostics.predicate_disposition, PredicateDisposition::PruningOnly);
    validate_local_parquet_source(source, rapids_analysis_context(PlanningPolicy::default())).unwrap();
    let filter = placed
        .nodes()
        .iter()
        .find_map(|node| match &node.kind {
            PlanNode::Filter(filter) if filter.input == source_id => Some(filter),
            _ => None,
        })
        .expect("a filter reads the source");
    assert_eq!(filter.predicate, key_equals(5));
    assert_eq!(placed.output_schema(), &output_schema);
}

/// Lowering keeps the whole frontend filter above a source whose reader
/// evaluates only some of its conjuncts, and that filter already evaluates the
/// reader predicate for every row.
#[test]
fn placement_adds_no_filter_below_a_filter_that_holds_the_predicate() {
    let value_positive = Expr::binary(Expr::column("value"), BinaryOp::Gt, Expr::literal(LiteralValue::Int32(0)));
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
        "fact",
        "fact",
        &["key", "value"],
        1024,
        100,
        key_equals(5),
    ));
    let filter = builder.add_filter(source, Expr::binary(key_equals(5), BinaryOp::And, value_positive)).unwrap();
    let plan = builder.finish_gpu_resident(filter).unwrap();

    let placed = optimize(plan, &placement_only());

    let [(source_id, source)] = local_sources(&placed)[..] else { panic!("one source: {placed:?}") };
    assert_eq!(source.reader_predicate, None);
    let PlanNode::Filter(filter) = &placed.root_node().kind else { panic!("the frontend filter stays: {placed:?}") };
    assert_eq!(filter.input, source_id, "no second filter between the source and the frontend filter");
    assert_eq!(placed.node_count(), 2);
}

#[test]
fn placement_leaves_the_reader_predicate_of_a_source_with_a_scan_limit() {
    let SourceNode::LocalParquet(source) =
        estimated_local_source_with_stable_id_and_predicate("fact", "fact", &["key"], 1024, 100, key_equals(5))
    else {
        unreachable!("the helper builds a local Parquet source")
    };
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(source.with_scan_limit(Some(10))));
    let plan = builder.finish_gpu_resident(source).unwrap();

    let placed = optimize(plan, &placement_only());

    let [(_, source)] = local_sources(&placed)[..] else { panic!("one source: {placed:?}") };
    assert_eq!(source.reader_predicate, Some(key_equals(5)));
    assert!(!placed.nodes().iter().any(|node| matches!(node.kind, PlanNode::Filter(_))));
}

/// The reader keeps `key = 5` only when every file is local and has Bloom filters of `key`
/// and the selected row groups hold at least 32 read bytes per filter byte and
/// 4 filter bits per row.
/// Ranges, conjunctions and a literal of another type leave the source.
#[test]
fn placement_leaves_an_equality_the_reader_can_look_up_in_bloom_filters() {
    let key_at_least = |value| Expr::binary(Expr::column("key"), BinaryOp::GtEq, Expr::literal(value));
    let reversed = Expr::binary(Expr::literal(LiteralValue::Int32(5)), BinaryOp::Eq, Expr::column("key"));
    let wide = Expr::binary(Expr::column("key"), BinaryOp::Eq, Expr::literal(LiteralValue::Int64(5)));
    let both = Expr::binary(key_equals(5), BinaryOp::And, key_at_least(LiteralValue::Int32(0)));
    // Two row groups with filters of 100 bytes each on one column.
    let with_filters = |file: LocalParquetFile, filtered_column: usize, read_bytes: [u64; 2]| {
        file.with_row_group_bytes(read_bytes.to_vec())
            .with_row_group_rows(vec![200, 200])
            .with_bloom_filter_bytes(filtered_column, vec![100, 100])
    };
    let file =
        |filtered_column, read_bytes| with_filters(LocalParquetFile::new("fact.parquet"), filtered_column, read_bytes);
    let enough = || file(0, [3200, 3200]);
    let on_s3 =
        || with_filters(LocalParquetFile::object_store_uri("s3://bucket/fact.parquet").unwrap(), 0, [3200, 3200]);
    let without_filter =
        || LocalParquetFile::new("plain.parquet").with_row_group_bytes(vec![3200]).with_row_group_rows(vec![200]);
    let cases = [
        ("one file", key_equals(5), vec![enough()], true),
        ("literal first", reversed, vec![enough()], true),
        ("large and small file", key_equals(5), vec![file(0, [9000, 9000]), file(0, [100, 100])], true),
        ("one byte short", key_equals(5), vec![file(0, [3200, 3199])], false),
        ("too few bytes in the selection", key_equals(5), vec![file(0, [100, 9000]).with_row_groups(vec![0])], false),
        ("enough bytes in the selection", key_equals(5), vec![file(0, [100, 9000]).with_row_groups(vec![1])], true),
        ("filter for a repeated key", key_equals(5), vec![enough().with_row_group_rows(vec![200, 201])], false),
        ("no row group selected", key_equals(5), vec![enough().with_row_groups(vec![])], false),
        ("one file without the filter", key_equals(5), vec![enough(), without_filter()], false),
        ("file on S3", key_equals(5), vec![on_s3()], false),
        ("one of two files on S3", key_equals(5), vec![enough(), on_s3()], false),
        ("filter of another column", key_equals(5), vec![file(1, [3200, 3200])], false),
        ("range", key_at_least(LiteralValue::Int32(5)), vec![enough()], false),
        ("conjunction", both, vec![enough()], false),
        ("wider literal", wide, vec![enough()], false),
    ];
    for (name, predicate, files, stays) in cases {
        let columns = vec!["key".to_string(), "value".to_string()];
        let source = LocalParquetSource::from_files(files, schema(&["key", "value"]), columns)
            .with_reader_predicate(predicate.clone());
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::LocalParquet(source));
        let plan = builder.finish_gpu_resident(source).unwrap();

        let placed = optimize(plan, &placement_only());

        let [(_, source)] = local_sources(&placed)[..] else { panic!("one source: {placed:?}") };
        assert_eq!(source.reader_predicate, stays.then_some(predicate), "{name}");
        let disposition = if stays { PredicateDisposition::ReaderPushdown } else { PredicateDisposition::PruningOnly };
        assert_eq!(source.diagnostics.predicate_disposition, disposition, "{name}");
    }
}

#[test]
fn placement_emits_a_column_only_the_predicate_reads_and_restores_the_source_output() {
    let SourceNode::LocalParquet(source) =
        estimated_local_source_with_stable_id("fact", "fact", &["key", "value"], 1024, 100)
    else {
        unreachable!("the helper builds a local Parquet source")
    };
    let source = source.with_column_roles(vec!["value".to_string()], Vec::new()).with_reader_predicate(key_equals(5));
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(source));
    let plan = builder.finish_gpu_resident(source).unwrap();
    assert_eq!(plan.output_schema().fields().len(), 1);
    let output_schema = Arc::clone(plan.output_schema());

    let placed = optimize(plan, &placement_only());

    let [(source_id, source)] = local_sources(&placed)[..] else { panic!("one source: {placed:?}") };
    assert_eq!(source.pure_filter_columns, vec!["key".to_string()]);
    assert!(source.output_schema().field_with_name("key").is_ok());
    validate_local_parquet_source(source, rapids_analysis_context(PlanningPolicy::default())).unwrap();
    let PlanNode::Projection(projection) = &placed.root_node().kind else { panic!("a projection restores the output") };
    let PlanNode::Filter(filter) = &placed.node(projection.input).unwrap().kind else { panic!("the filter feeds it") };
    assert_eq!(filter.input, source_id);
    assert_eq!(placed.output_schema(), &output_schema);
}

#[test]
fn placement_keeps_the_dynamic_filter_routes_of_a_placed_source() {
    let mut builder = QueryPlanBuilder::new();
    let fact = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
        "fact",
        "fact",
        &["fact_key"],
        1024 * 1024,
        10_000,
        Expr::binary(Expr::column("fact_key"), BinaryOp::Gt, Expr::literal(LiteralValue::Int32(0))),
    ));
    let dimension = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
        "dimension",
        "dimension",
        &["key"],
        1024,
        100,
        key_equals(5),
    ));
    let join = builder
        .add_join(
            fact,
            dimension,
            JoinSpec::new(
                JoinType::Inner,
                vec![JoinKey::new(ColumnRef::input(0, "fact_key", "fact_key"), ColumnRef::input(1, "key", "key"))],
            )
            .with_output_projection(left_projection(&["fact_key"]))
            .with_build_side(JoinSide::Right),
            schema(&["fact_key"]),
        )
        .unwrap();
    let route = DynamicFilterRoute::new(
        DynamicFilterId::new(0),
        DynamicFilterProducer::HashJoinBuild {
            join_node_id: join,
            build_side: JoinSide::Right,
            build_input: dimension,
        },
        DynamicFilterConsumer::LocalParquetSource { source_node_id: fact },
        vec!["key".to_string()],
        vec!["fact_key".to_string()],
        vec![DynamicFilterKind::Range],
        DynamicFilterConsumerLowering::MergedReaderPredicate,
    );
    let plan = builder.finish_gpu_resident(join).unwrap().with_dynamic_filter_routes_for_test(vec![route]);

    let placed = optimize(plan, &placement_only());

    let sources = local_sources(&placed);
    assert!(sources.iter().all(|(_, source)| source.reader_predicate.is_none()));
    let [route] = placed.dynamic_filter_routes() else { panic!("the route survives: {placed:?}") };
    let DynamicFilterConsumer::LocalParquetSource { source_node_id } = route.consumer else {
        panic!("the route still feeds a source")
    };
    let fact_source = local_parquet_source(&placed, source_node_id).expect("the consumer is a local Parquet source");
    assert_eq!(fact_source.read_columns, vec!["fact_key".to_string()]);
    assert_eq!(route.consumer_lowering, DynamicFilterConsumerLowering::ReaderPredicate);
    let DynamicFilterProducer::HashJoinBuild { join_node_id, build_input, .. } = route.producer else {
        panic!("the producer is the join build")
    };
    let PlanNode::Join(join) = &placed.node(join_node_id).unwrap().kind else { panic!("the producer is a join") };
    assert_eq!(join.inputs[1], build_input);
    assert!(matches!(placed.node(build_input).unwrap().kind, PlanNode::Filter(_)));
}
