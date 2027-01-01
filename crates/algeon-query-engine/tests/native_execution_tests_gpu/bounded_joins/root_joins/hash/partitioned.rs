use super::*;

fn bounded_native_query_routes_large_keyed_inner_build_to_partitioned_hash_join() {
    let context = backend_context_with_grant_and_planning_policy(1024 * 1024, planning_policy_with_large_build_rows(3));
    let runtime = context.runtime().unwrap();
    let dir = unique_temp_dir("query-engine-bounded-large-keyed-inner-partitioned-hash");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let left_schema = write_join_left_parquet(&runtime, &left_path);
    let right_schema = write_join_right_parquet(&runtime, &right_path);
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
    ]));

    // The three-row build is large under the policy's build-row threshold.
    let right_source = join_right_source(&right_path, &right_schema, &["order_id", "category"]);

    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&left_path, &left_schema, &["order_id", "qty"])));
    let right = builder.add_source(SourceNode::LocalParquet(right_source));
    let join = builder
        .add_join(
            left,
            right,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&output_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(join).unwrap();

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    // One hash table per build partition; the probe side arrives as one piece.
    assert_eq!(metrics.hash_join_build_count, 2);
    assert_eq!(metrics.one_shot_join_count, 0);
    let join_metrics =
        metrics.operators.iter().find_map(|operator| operator.join.as_ref()).expect("join metrics should be recorded");
    assert_eq!(join_metrics.execution_strategy, "bounded_partitioned_hash_equi_join");
    assert!(join_metrics.gather_map_bytes > 0);
    assert_eq!(join_metrics.output_rows, 3);
    assert!(metrics.join_strategy_decisions.iter().any(|decision| {
        decision.node_id == "n2"
            && decision.facts.get("join_strategy").map(String::as_str) == Some("partitioned_hash_equi")
            && decision.facts.get("partition_count").map(String::as_str) == Some("2")
            && decision.facts.get("partition_target_bytes").map(String::as_str) == Some("134217728")
    }));

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 3);
    assert_eq!(batch.num_columns(), 3);
    assert_eq!(int32_array(batch, 0).values().as_ref(), &[2, 2, 3]);
    assert_eq!(int32_array(batch, 1).values().as_ref(), &[20, 25, 30]);
    assert_eq!(string_array(batch, 2).iter().collect::<Vec<_>>(), vec![Some("two"), Some("two"), Some("three")]);

    fs::remove_dir_all(dir).unwrap();
}

// Cases whose builds are large by their counted rows under
// `planning_policy_with_large_build_rows(3)`; one process installs one policy.
#[test]
fn partitioned_counted_large_build_cases() {
    run_named_cases(&[
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_routes_large_keyed_inner_build_to_partitioned_hash_join",
            bounded_native_query_routes_large_keyed_inner_build_to_partitioned_hash_join,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_feeds_partitioned_root_join_stream_to_topk_without_concat",
            bounded_native_query_feeds_partitioned_root_join_stream_to_topk_without_concat,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_routes_large_keyed_inner_residual_build_to_partitioned_mixed_join",
            bounded_native_query_routes_large_keyed_inner_residual_build_to_partitioned_mixed_join,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::partitioned_mixed_semi_and_anti_joins_tell_signed_zeros_apart",
            partitioned_mixed_semi_and_anti_joins_tell_signed_zeros_apart,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_reads_filtered_partitioned_mixed_probe_ahead",
            bounded_native_query_reads_filtered_partitioned_mixed_probe_ahead,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_streams_partitioned_mixed_join_into_grouped_aggregate",
            bounded_native_query_streams_partitioned_mixed_join_into_grouped_aggregate,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_cuts_an_expanding_partitioned_mixed_join_into_probe_ranges",
            bounded_native_query_cuts_an_expanding_partitioned_mixed_join_into_probe_ranges,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_executes_q72_shaped_flat_string_hash_prebuild",
            bounded_native_query_executes_q72_shaped_flat_string_hash_prebuild,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_routes_large_keyed_left_build_to_partitioned_hash_with_null_padding",
            bounded_native_query_routes_large_keyed_left_build_to_partitioned_hash_with_null_padding,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_routes_large_keyed_full_build_to_partitioned_hash_with_null_padding",
            bounded_native_query_routes_large_keyed_full_build_to_partitioned_hash_with_null_padding,
        ),
    ]);
}

#[test]
fn partitioned_cases() {
    run_named_cases(&[
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_aliases_shared_partitioned_join_stream_for_probe_fanout",
            bounded_native_query_aliases_shared_partitioned_join_stream_for_probe_fanout,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_streams_shared_reusable_join_output_for_probe_fanout",
            bounded_native_query_streams_shared_reusable_join_output_for_probe_fanout,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_executes_or_residual_with_mixed_join",
            bounded_native_query_executes_or_residual_with_mixed_join,
        ),
        (
            "bounded_joins::root_joins::hash::partitioned::bounded_native_query_executes_keyed_inner_case_residual_as_one_shot_post_filter",
            bounded_native_query_executes_keyed_inner_case_residual_as_one_shot_post_filter,
        ),
    ]);
}

fn bounded_native_query_feeds_partitioned_root_join_stream_to_topk_without_concat() {
    let context = backend_context_with_grant_and_planning_policy(1024 * 1024, planning_policy_with_large_build_rows(3));
    let runtime = context.runtime().unwrap();
    let dir = unique_temp_dir("query-engine-bounded-root-hash-join-stream-topk");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let left_schema = write_join_left_parquet(&runtime, &left_path);
    let right_schema = write_join_right_parquet(&runtime, &right_path);
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
    ]));

    // The three-row build is large under the policy's build-row threshold.
    let right_source = join_right_source(&right_path, &right_schema, &["order_id", "category"]);

    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&left_path, &left_schema, &["order_id", "qty"])));
    let right = builder.add_source(SourceNode::LocalParquet(right_source));
    let join = builder
        .add_join(
            left,
            right,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&output_schema),
        )
        .unwrap();
    let sort = builder.add_sort(join, SortSpec::new(vec![SortExpr::new(Expr::column("qty"), true, false)])).unwrap();
    let limit = builder.add_limit(sort, LimitSpec::fetch(2)).unwrap();
    let plan = builder.finish_with_host_sink(limit).unwrap();

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    let join_metrics =
        metrics.operators.iter().find_map(|operator| operator.join.as_ref()).expect("join metrics should be recorded");
    assert_eq!(join_metrics.execution_strategy, "bounded_partitioned_hash_equi_join");
    assert!(metrics.budgeted_execution_events.iter().any(|event| {
        event.operation == "query_engine.final_sort.topk_prepare" && event.boundary == "final_sort_topk_stream_chunk"
    }));

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 2);
    assert_eq!(int32_array(batch, 0).values().as_ref(), &[3, 2]);
    assert_eq!(int32_array(batch, 1).values().as_ref(), &[30, 25]);

    fs::remove_dir_all(dir).unwrap();
}

fn bounded_native_query_aliases_shared_partitioned_join_stream_for_probe_fanout() {
    let runtime = backend_runtime();
    let dir = unique_temp_dir("query-engine-bounded-shared-hash-join-stream");
    let fact_path = dir.join("fact.parquet");
    let prefix_dim_path = dir.join("prefix_dim.parquet");
    let first_dim_path = dir.join("first_dim.parquet");
    let second_dim_path = dir.join("second_dim.parquet");
    let fact_schema = write_join_left_parquet(&runtime, &fact_path);
    let prefix_dim_schema = write_join_right_parquet(&runtime, &prefix_dim_path);
    let first_dim_schema = write_join_right_parquet(&runtime, &first_dim_path);
    let second_dim_schema = write_join_right_parquet(&runtime, &second_dim_path);
    let prefix_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
    ]));
    let branch_schema = Arc::new(Schema::new(vec![
        Field::new("branch", DataType::Int32, false),
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
    ]));

    let mut prefix_dim = join_right_source(&prefix_dim_path, &prefix_dim_schema, &["order_id", "category"]);
    prefix_dim.files[0].row_group_rows = Some(vec![100_000_000]);

    let mut builder = QueryPlanBuilder::new();
    let fact =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&fact_path, &fact_schema, &["order_id", "qty"])));
    let prefix_dim = builder.add_source(SourceNode::LocalParquet(prefix_dim));
    let prefix = builder
        .add_join(
            fact,
            prefix_dim,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&prefix_schema),
        )
        .unwrap();
    let prefix_projected = builder
        .add_projection(
            prefix,
            projection_outputs(vec![Expr::column("order_id"), Expr::column("qty")], Arc::clone(&prefix_schema)),
        )
        .unwrap();
    let first_dim = builder.add_source(SourceNode::LocalParquet(join_right_source(
        &first_dim_path,
        &first_dim_schema,
        &["order_id"],
    )));
    let second_dim = builder.add_source(SourceNode::LocalParquet(join_right_source(
        &second_dim_path,
        &second_dim_schema,
        &["order_id"],
    )));
    let first = builder
        .add_join(
            prefix_projected,
            first_dim,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&prefix_schema),
        )
        .unwrap();
    let second = builder
        .add_join(
            prefix_projected,
            second_dim,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&prefix_schema),
        )
        .unwrap();
    let first_projected = builder
        .add_projection(
            first,
            projection_outputs(
                vec![Expr::literal(LiteralValue::Int32(1)), Expr::column("order_id"), Expr::column("qty")],
                Arc::clone(&branch_schema),
            ),
        )
        .unwrap();
    let second_projected = builder
        .add_projection(
            second,
            projection_outputs(
                vec![Expr::literal(LiteralValue::Int32(2)), Expr::column("order_id"), Expr::column("qty")],
                Arc::clone(&branch_schema),
            ),
        )
        .unwrap();
    let union = builder.add_union(vec![first_projected, second_projected], Arc::clone(&branch_schema)).unwrap();
    let plan = builder.finish_with_host_sink(union).unwrap();
    let context = bounded_join_execution_context(&runtime);

    let result = execute_query_plan(&context, &plan).unwrap();
    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 6);

    fs::remove_dir_all(dir).unwrap();
}

fn bounded_native_query_streams_shared_reusable_join_output_for_probe_fanout() {
    let runtime = backend_runtime();
    let dir = unique_temp_dir("query-engine-bounded-shared-reusable-hash-join-stream");
    let fact_path = dir.join("fact.parquet");
    let prefix_dim_path = dir.join("prefix_dim.parquet");
    let first_dim_path = dir.join("first_dim.parquet");
    let second_dim_path = dir.join("second_dim.parquet");
    let fact_schema = write_join_left_parquet(&runtime, &fact_path);
    let prefix_dim_schema = write_join_right_parquet(&runtime, &prefix_dim_path);
    let first_dim_schema = write_join_right_parquet(&runtime, &first_dim_path);
    let second_dim_schema = write_join_right_parquet(&runtime, &second_dim_path);
    let prefix_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
    ]));
    let branch_schema = Arc::new(Schema::new(vec![
        Field::new("branch", DataType::Int32, false),
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
    ]));

    let mut builder = QueryPlanBuilder::new();
    let fact =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&fact_path, &fact_schema, &["order_id", "qty"])));
    let prefix_dim = builder.add_source(SourceNode::LocalParquet(join_right_source(
        &prefix_dim_path,
        &prefix_dim_schema,
        &["order_id", "category"],
    )));
    let prefix = builder
        .add_join(
            fact,
            prefix_dim,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&prefix_schema),
        )
        .unwrap();
    let prefix_projected = builder
        .add_projection(
            prefix,
            projection_outputs(vec![Expr::column("order_id"), Expr::column("qty")], Arc::clone(&prefix_schema)),
        )
        .unwrap();
    let first_dim = builder.add_source(SourceNode::LocalParquet(join_right_source(
        &first_dim_path,
        &first_dim_schema,
        &["order_id"],
    )));
    let second_dim = builder.add_source(SourceNode::LocalParquet(join_right_source(
        &second_dim_path,
        &second_dim_schema,
        &["order_id"],
    )));
    let first = builder
        .add_join(
            prefix_projected,
            first_dim,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&prefix_schema),
        )
        .unwrap();
    let second = builder
        .add_join(
            prefix_projected,
            second_dim,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&prefix_schema),
        )
        .unwrap();
    let first_projected = builder
        .add_projection(
            first,
            projection_outputs(
                vec![Expr::literal(LiteralValue::Int32(1)), Expr::column("order_id"), Expr::column("qty")],
                Arc::clone(&branch_schema),
            ),
        )
        .unwrap();
    let second_projected = builder
        .add_projection(
            second,
            projection_outputs(
                vec![Expr::literal(LiteralValue::Int32(2)), Expr::column("order_id"), Expr::column("qty")],
                Arc::clone(&branch_schema),
            ),
        )
        .unwrap();
    let union = builder.add_union(vec![first_projected, second_projected], Arc::clone(&branch_schema)).unwrap();
    let plan = builder.finish_with_host_sink(union).unwrap();
    let context = bounded_join_execution_context(&runtime);

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    assert!(metrics.join_strategy_decisions.iter().any(|decision| {
        decision.node_id == "n2"
            && decision.facts.get("join_strategy").is_some_and(|strategy| strategy == "reusable_hash_equi")
    }));

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 6);

    fs::remove_dir_all(dir).unwrap();
}

fn bounded_native_query_routes_large_keyed_inner_residual_build_to_partitioned_mixed_join() {
    let context = backend_context_with_grant_and_planning_policy(1024 * 1024, planning_policy_with_large_build_rows(3));
    let runtime = context.runtime().unwrap();
    let dir = unique_temp_dir("query-engine-bounded-large-keyed-inner-residual-one-shot");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let left_schema = write_join_left_parquet(&runtime, &left_path);
    let right_schema = write_join_right_parquet(&runtime, &right_path);
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
    ]));

    // The three-row build is large under the policy's build-row threshold.
    let right_source = join_right_source(&right_path, &right_schema, &["order_id", "category"]);

    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&left_path, &left_schema, &["order_id", "qty"])));
    let right = builder.add_source(SourceNode::LocalParquet(right_source));
    let join = builder
        .add_join(
            left,
            right,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_residual_predicate(qty_gt_right_order_id_times_ten())
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&output_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(join).unwrap();

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    assert_eq!(metrics.hash_join_build_count, 0);
    assert_eq!(metrics.one_shot_join_count, 0);
    assert!(metrics.mixed_join_size_data_bytes > 0);
    let join_metrics =
        metrics.operators.iter().find_map(|operator| operator.join.as_ref()).expect("join metrics should be recorded");
    assert_eq!(join_metrics.execution_strategy, "bounded_partitioned_mixed_keyed_residual_join");
    assert!(join_metrics.residual_predicate);
    assert_eq!(join_metrics.output_rows, 1);
    assert!(metrics.join_strategy_decisions.iter().any(|decision| {
        decision.node_id == "n2"
            && decision.facts.get("join_strategy").map(String::as_str) == Some("partitioned_mixed_keyed_residual")
            && decision.facts.get("partition_count").map(String::as_str) == Some("2")
    }));

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch.num_columns(), 3);
    assert_eq!(int32_array(batch, 0).values().as_ref(), &[2]);
    assert_eq!(int32_array(batch, 1).values().as_ref(), &[25]);
    assert_eq!(string_array(batch, 2).iter().collect::<Vec<_>>(), vec![Some("two")]);

    fs::remove_dir_all(dir).unwrap();
}

/// Each key has a `-0.0` and a `0.0` on the right side, in either order. cuDF compares them as equal,
/// and only the positive one satisfies the residual, which divides by it.
fn partitioned_mixed_semi_and_anti_joins_tell_signed_zeros_apart() {
    let context = backend_context_with_grant_and_planning_policy(1024 * 1024, planning_policy_with_large_build_rows(3));
    let dir = unique_temp_dir("query-engine-bounded-partitioned-mixed-signed-zeros");
    let schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("value", DataType::Float64, false),
    ]));
    let write = |name: &str, keys: Vec<i32>, values: Vec<f64>| {
        let path = dir.join(name);
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(keys)), Arc::new(Float64Array::from(values))],
        )
        .unwrap();
        // The dictionary of a file cuDF writes keeps one of the two zeros.
        write_record_batch_with_row_group_rows(&path, Arc::clone(&schema), batch, 8);
        path
    };
    let left_path = write("left.parquet", vec![1, 2, 3, 4, 5], vec![1.0; 5]);
    let right_path = write("right.parquet", vec![1, 1, 2, 2, 3, 3, 4, 4], [-0.0, 0.0, 0.0, -0.0].repeat(2));
    let quotient = Expr::binary(
        Expr::input_column(0, "value", "left_value"),
        BinaryOp::Divide,
        Expr::input_column(1, "value", "right_value"),
    );
    let residual = Expr::binary(quotient, BinaryOp::Gt, Expr::literal(LiteralValue::Float64(0.5)));

    for (join_type, expected) in
        [(JoinType::LeftSemi, vec![1, 2, 3, 4]), (JoinType::LeftAnti { null_aware: false }, vec![5])]
    {
        let mut builder = QueryPlanBuilder::new();
        let [left, right] = [&left_path, &right_path].map(|path| {
            builder.add_source(SourceNode::LocalParquet(join_right_source(path, &schema, &["order_id", "value"])))
        });
        let spec = JoinSpec::new(join_type.clone(), vec![join_order_id_key()])
            .with_residual_predicate(residual.clone())
            .with_output_projection(vec![JoinOutputColumn::left(
                ColumnRef::input(0, "order_id", "order_id"),
                "order_id",
            )])
            .with_build_side(JoinSide::Right);
        let output = Arc::new(Schema::new(vec![Field::new("order_id", DataType::Int32, false)]));
        let join = builder.add_join(left, right, spec, output).unwrap();
        let result = execute_query_plan(&context, &builder.finish_with_host_sink(join).unwrap()).unwrap();
        let joins = result.metrics().operators.iter().filter_map(|operator| operator.join.as_ref());
        let strategies = joins.map(|join| join.execution_strategy.to_string()).collect::<Vec<_>>();
        assert_eq!(strategies, ["bounded_partitioned_mixed_keyed_residual_join"], "{join_type:?}");
        let QueryOutput::HostArrow(batch) = result.output() else {
            panic!("host sink should materialize one RecordBatch");
        };
        let mut keys = int32_array(batch, 0).values().to_vec();
        keys.sort_unstable();
        assert_eq!(keys, expected, "{join_type:?}");
    }

    fs::remove_dir_all(dir).unwrap();
}

/// The partitioned mixed join materializes its probe leaf before it partitions it. A filter on that
/// probe runs per source batch, and the leaf still starts each batch's read ahead of the filter.
fn bounded_native_query_reads_filtered_partitioned_mixed_probe_ahead() {
    let context = backend_context_with_grant_and_planning_policy(
        8 * 1024 * 1024 * 1024,
        planning_policy_with_large_build_rows(3),
    );
    let runtime = context.runtime().unwrap();
    let dir = unique_temp_dir("query-engine-bounded-partitioned-mixed-filtered-probe-read-ahead");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let left_schema = write_row_grouped_join_left_parquet(&left_path);
    let right_schema = write_join_right_parquet(&runtime, &right_path);
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
    ]));

    // Each row group is declared as large as the source chunk cap, so it is read as its own batch.
    let row_group_bytes = vec![BackendTestPolicy::default().max_source_chunk_bytes; 4];
    let left_source = LocalParquetSource::from_files(
        vec![
            LocalParquetFile::new(&left_path)
                .with_file_size_bytes(fs::metadata(&left_path).unwrap().len())
                .with_row_group_bytes(row_group_bytes.clone())
                .with_projected_row_group_bytes(row_group_bytes.clone(), row_group_bytes.clone())
                .with_row_group_decoded_bytes(row_group_bytes)
                .with_row_group_rows(vec![1; 4]),
        ],
        Arc::clone(&left_schema),
        vec!["order_id".to_string(), "qty".to_string()],
    );

    let mut builder = QueryPlanBuilder::new();
    let left = builder.add_source(SourceNode::LocalParquet(left_source));
    let filtered_left = builder
        .add_filter(left, Expr::binary(Expr::column("qty"), BinaryOp::Gt, Expr::literal(LiteralValue::Int32(15))))
        .unwrap();
    let right = builder.add_source(SourceNode::LocalParquet(join_right_source(
        &right_path,
        &right_schema,
        &["order_id", "category"],
    )));
    let join = builder
        .add_join(
            filtered_left,
            right,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_residual_predicate(qty_gt_right_order_id_times_ten())
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&output_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(join).unwrap();

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    let join_metrics =
        metrics.operators.iter().find_map(|operator| operator.join.as_ref()).expect("join metrics should be recorded");
    assert_eq!(join_metrics.execution_strategy, "bounded_partitioned_mixed_keyed_residual_join");
    assert!(metrics.source_read_prefetches_started > 0, "the filtered probe must read ahead");
    assert_eq!(metrics.source_read_prefetches_completed, metrics.source_read_prefetches_started);
    assert_eq!(metrics.source_chunks_committed, metrics.source_chunks_planned);

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(int32_array(batch, 0).values().as_ref(), &[2]);
    assert_eq!(int32_array(batch, 1).values().as_ref(), &[25]);
    assert_eq!(string_array(batch, 2).iter().collect::<Vec<_>>(), vec![Some("two")]);

    fs::remove_dir_all(dir).unwrap();
}

fn bounded_native_query_executes_or_residual_with_mixed_join() {
    let runtime = backend_runtime();
    let dir = unique_temp_dir("query-engine-bounded-or-residual-mixed-join");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let left_schema = write_join_left_parquet(&runtime, &left_path);
    let right_schema = write_join_right_parquet(&runtime, &right_path);
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
    ]));

    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&left_path, &left_schema, &["order_id", "qty"])));
    let right = builder.add_source(SourceNode::LocalParquet(join_right_source(
        &right_path,
        &right_schema,
        &["order_id", "category"],
    )));
    let residual = Expr::binary(
        Expr::binary(Expr::input_column(0, "qty", "qty"), BinaryOp::Lt, Expr::literal(LiteralValue::Int32(25))),
        BinaryOp::Or,
        Expr::binary(
            Expr::input_column(1, "category", "category"),
            BinaryOp::Eq,
            Expr::literal(LiteralValue::Utf8("three".to_string())),
        ),
    );
    let join = builder
        .add_join(
            left,
            right,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_residual_predicate(residual)
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&output_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(join).unwrap();
    let context = bounded_join_execution_context(&runtime);

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    assert_eq!(metrics.hash_join_build_count, 0);
    assert_eq!(metrics.one_shot_join_count, 0);
    assert!(metrics.mixed_join_size_data_bytes > 0);
    let join_metrics =
        metrics.operators.iter().find_map(|operator| operator.join.as_ref()).expect("join metrics should be recorded");
    assert_eq!(join_metrics.execution_strategy, "bounded_mixed_keyed_residual_join");
    assert!(join_metrics.residual_predicate);
    assert_eq!(join_metrics.output_rows, 2);

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 2);
    assert_eq!(int32_array(batch, 0).values().as_ref(), &[2, 3]);
    assert_eq!(int32_array(batch, 1).values().as_ref(), &[20, 30]);
    assert_eq!(string_array(batch, 2).iter().collect::<Vec<_>>(), vec![Some("two"), Some("three")]);

    fs::remove_dir_all(dir).unwrap();
}

fn bounded_native_query_streams_partitioned_mixed_join_into_grouped_aggregate() {
    let context =
        backend_context_with_grant_and_planning_policy(512 * 1024 * 1024, planning_policy_with_large_build_rows(3));
    let runtime = context.runtime().unwrap();
    let dir = unique_temp_dir("query-engine-bounded-partitioned-mixed-stream-aggregate");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let left_schema = write_join_left_parquet(&runtime, &left_path);
    let right_schema = write_join_right_parquet(&runtime, &right_path);
    let join_schema = Arc::new(Schema::new(vec![
        Field::new("qty", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
    ]));
    let aggregate_schema = Arc::new(Schema::new(vec![
        Field::new("category", DataType::Utf8, false),
        Field::new("line_count", DataType::Int64, false),
    ]));

    // The three-row build is large under the policy's build-row threshold.
    let right_source = join_right_source(&right_path, &right_schema, &["order_id", "category"]);

    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&left_path, &left_schema, &["order_id", "qty"])));
    let right = builder.add_source(SourceNode::LocalParquet(right_source));
    let join = builder
        .add_join(
            left,
            right,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_residual_predicate(qty_gt_right_order_id_times_ten())
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&join_schema),
        )
        .unwrap();
    let filtered = builder.add_filter(join, Expr::is_not_null(Expr::column("category"))).unwrap();
    let projected = builder
        .add_projection(
            filtered,
            vec![
                ProjectionOutput::new(Expr::column("category"), Field::new("category", DataType::Utf8, false)),
                ProjectionOutput::new(Expr::column("qty"), Field::new("qty", DataType::Int32, false)),
            ],
        )
        .unwrap();
    let aggregate = builder
        .add_aggregate(
            projected,
            AggregateSpec::new(
                vec![Expr::column("category")],
                vec![AggregateExpr::new(AggregateFunction::Count, Expr::column("qty"), "line_count")],
            ),
            Arc::clone(&aggregate_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(aggregate).unwrap();

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    let join_metrics =
        metrics.operators.iter().find_map(|operator| operator.join.as_ref()).expect("join metrics should be recorded");
    assert_eq!(join_metrics.execution_strategy, "bounded_partitioned_mixed_keyed_residual_join");
    assert_eq!(join_metrics.output_rows, 1);
    assert!(metrics.partial_aggregate_count > 0);
    assert!(metrics.join_strategy_decisions.iter().any(|decision| {
        decision.facts.get("join_strategy").map(String::as_str) == Some("partitioned_mixed_keyed_residual")
            && decision
                .facts
                .get("partition_count")
                .and_then(|value| value.parse::<usize>().ok())
                .is_some_and(|partition_count| partition_count > 1)
    }));

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch.num_columns(), 2);
    assert_eq!(string_array(batch, 0).iter().collect::<Vec<_>>(), vec![Some("two")]);
    assert_eq!(int64_array(batch, 1).values().as_ref(), &[1]);

    fs::remove_dir_all(dir).unwrap();
}

/// One key with 4.7 million pairs, most of which pass the residual, under a cap that holds the
/// output but not the gather maps beside it. The join cuts the probe rows before it allocates a
/// map, so the cap rejects nothing.
fn bounded_native_query_cuts_an_expanding_partitioned_mixed_join_into_probe_ranges() {
    const PROBE_ROWS: i64 = 8000;
    const BUILD_ROWS: i64 = 590;
    let context = backend_context_with_grant_and_planning_policy(64 << 20, planning_policy_with_large_build_rows(3));
    let dir = unique_temp_dir("query-engine-bounded-expanding-partitioned-mixed");
    let mut builder = QueryPlanBuilder::new();
    let mut add_side = |value: &str, rows: i64| {
        let path = dir.join(format!("{value}.parquet"));
        let field = |name: &str| Field::new(name, DataType::Int64, false);
        let schema = Arc::new(Schema::new(vec![field("k"), field(value)]));
        let columns: Vec<ArrayRef> =
            vec![Arc::new(Int64Array::from(vec![7; rows as usize])), Arc::new(Int64Array::from_iter_values(0..rows))];
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
        write_record_batch_with_row_group_rows(&path, Arc::clone(&schema), batch, rows as usize);
        let file = LocalParquetFile::new(&path).with_file_size_bytes(fs::metadata(&path).unwrap().len());
        builder.add_source(SourceNode::LocalParquet(LocalParquetSource::from_files(
            vec![file],
            schema,
            vec!["k".to_string(), value.to_string()],
        )))
    };
    let (probe, build) = (add_side("id", PROBE_ROWS), add_side("v", BUILD_ROWS));
    let tenfold =
        Expr::binary(Expr::input_column(1, "v", "v"), BinaryOp::Multiply, Expr::literal(LiteralValue::Int64(10)));
    let join = builder
        .add_join(
            probe,
            build,
            JoinSpec::new(
                JoinType::Inner,
                vec![JoinKey::new(ColumnRef::input(0, "k", "k"), ColumnRef::input(1, "k", "k"))],
            )
            .with_residual_predicate(Expr::binary(Expr::input_column(0, "id", "id"), BinaryOp::Gt, tenfold))
            .with_output_projection(vec![
                JoinOutputColumn::left(ColumnRef::input(0, "id", "id"), "id"),
                JoinOutputColumn::right(ColumnRef::input(1, "v", "v"), "v"),
            ])
            .with_build_side(JoinSide::Right),
            Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int64, false),
                Field::new("v", DataType::Int64, false),
            ])),
        )
        .unwrap();
    let sums = ["id", "v"]
        .map(|column| AggregateExpr::new(AggregateFunction::Sum, Expr::column(column), format!("{column}_sum")));
    let aggregate = builder
        .add_aggregate(
            join,
            AggregateSpec::new(vec![], sums.to_vec()),
            Arc::new(Schema::new(vec![
                Field::new("id_sum", DataType::Int64, true),
                Field::new("v_sum", DataType::Int64, true),
            ])),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(aggregate).unwrap();

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    let join = metrics.operators.iter().find_map(|operator| operator.join.as_ref()).expect("join metrics");
    assert_eq!(join.execution_strategy, "bounded_partitioned_mixed_keyed_residual_join");
    // Build row `v` passes with the probe ids above `10 * v`.
    let passing_ids = |v: i64| 10 * v + 1..PROBE_ROWS;
    let rows = (0..BUILD_ROWS).map(|v| passing_ids(v).count() as u64).sum::<u64>();
    assert_eq!(join.output_rows, rows);
    assert_eq!(metrics.retry_count, 0);
    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    let id_sum = (0..BUILD_ROWS).map(|v| passing_ids(v).sum::<i64>()).sum::<i64>();
    let v_sum = (0..BUILD_ROWS).map(|v| v * passing_ids(v).count() as i64).sum::<i64>();
    assert_eq!(int64_array(batch, 0).values().as_ref(), &[id_sum]);
    assert_eq!(int64_array(batch, 1).values().as_ref(), &[v_sum]);

    fs::remove_dir_all(dir).unwrap();
}

fn bounded_native_query_executes_q72_shaped_flat_string_hash_prebuild() {
    let context = backend_context_with_grant_and_planning_policy(1024 * 1024, planning_policy_with_large_build_rows(3));
    let runtime = context.runtime().unwrap();
    let dir = unique_temp_dir("query-engine-bounded-q72-left-stream-aggregate");
    let left_path = dir.join("catalog_sales.parquet");
    let right_path = dir.join("catalog_returns.parquet");
    let dim_path = dir.join("category_dim.parquet");
    let left_schema = write_join_left_parquet(&runtime, &left_path);
    let right_schema = write_join_right_keys_parquet(&runtime, &right_path, &[2, 2, 4]);
    let dim_schema = write_category_bucket_parquet(&runtime, &dim_path);
    let join_schema = Arc::new(Schema::new(vec![
        Field::new("qty", DataType::Int32, false),
        Field::new("category", DataType::Utf8, true),
    ]));
    let hash_join_schema = Arc::new(Schema::new(vec![
        Field::new("qty", DataType::Int32, false),
        Field::new("bucket", DataType::Int32, false),
    ]));
    let aggregate_schema = Arc::new(Schema::new(vec![
        Field::new("bucket", DataType::Int32, false),
        Field::new("line_count", DataType::Int64, false),
    ]));

    // The three-row build is large under the policy's build-row threshold.
    let right_source = join_right_source(&right_path, &right_schema, &["order_id", "category"]);

    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&left_path, &left_schema, &["order_id", "qty"])));
    let right = builder.add_source(SourceNode::LocalParquet(right_source));
    let dim = builder.add_source(SourceNode::LocalParquet(join_right_source(
        &dim_path,
        &dim_schema,
        &["category", "bucket"],
    )));
    let left_join = builder
        .add_join(
            left,
            right,
            JoinSpec::new(JoinType::Left, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&join_schema),
        )
        .unwrap();
    let hash_join = builder
        .add_join(
            left_join,
            dim,
            JoinSpec::new(
                JoinType::Inner,
                vec![JoinKey::new(
                    ColumnRef::input(0, "category", "category"),
                    ColumnRef::input(1, "category", "dim_category"),
                )],
            )
            .with_output_projection(vec![
                JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                JoinOutputColumn::right(ColumnRef::input(1, "bucket", "bucket"), "bucket"),
            ])
            .with_build_side(JoinSide::Right),
            Arc::clone(&hash_join_schema),
        )
        .unwrap();
    let aggregate = builder
        .add_aggregate(
            hash_join,
            AggregateSpec::new(
                vec![Expr::column("bucket")],
                vec![AggregateExpr::new(AggregateFunction::Count, Expr::column("qty"), "line_count")],
            ),
            Arc::clone(&aggregate_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(aggregate).unwrap();

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    // The reusable dimension join builds one table and the partitioned left
    // join one per build partition.
    assert_eq!(metrics.hash_join_build_count, 3);

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch.num_columns(), 2);
    assert_eq!(int32_array(batch, 0).values().as_ref(), &[7]);
    assert_eq!(int64_array(batch, 1).values().as_ref(), &[4]);

    fs::remove_dir_all(dir).unwrap();
}

fn bounded_native_query_executes_keyed_inner_case_residual_as_one_shot_post_filter() {
    let runtime = backend_runtime();
    let dir = unique_temp_dir("query-engine-bounded-keyed-inner-case-residual-one-shot");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let left_schema = write_join_left_parquet(&runtime, &left_path);
    let right_schema = write_join_right_parquet(&runtime, &right_path);
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
    ]));
    let residual = Expr::case(
        vec![CaseWhen::new(qty_gt_right_order_id_times_ten(), Expr::literal(LiteralValue::Boolean(true)))],
        Expr::literal(LiteralValue::Boolean(false)),
    );

    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&left_path, &left_schema, &["order_id", "qty"])));
    let right = builder.add_source(SourceNode::LocalParquet(join_right_source(
        &right_path,
        &right_schema,
        &["order_id", "category"],
    )));
    let join = builder
        .add_join(
            left,
            right,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_residual_predicate(residual)
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&output_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(join).unwrap();
    assert_bounded_pipeline_admitted(&plan);
    let context = bounded_join_execution_context(&runtime);

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    assert_eq!(metrics.hash_join_build_count, 0);
    assert_eq!(metrics.one_shot_join_count, 1);
    let join_metrics =
        metrics.operators.iter().find_map(|operator| operator.join.as_ref()).expect("join metrics should be recorded");
    assert_eq!(join_metrics.execution_strategy, "bounded_one_shot_equi_join");
    assert!(join_metrics.residual_predicate);
    assert_eq!(join_metrics.output_rows, 1);
    assert!(metrics.join_strategy_decisions.iter().any(|decision| {
        decision.facts.get("join_strategy").map(String::as_str) == Some("one_shot_equi")
            && decision.facts.values().any(|value| value == "residual_requires_post_join_filter")
    }));

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 1);
    assert_eq!(batch.num_columns(), 3);
    assert_eq!(int32_array(batch, 0).values().as_ref(), &[2]);
    assert_eq!(int32_array(batch, 1).values().as_ref(), &[25]);
    assert_eq!(string_array(batch, 2).iter().collect::<Vec<_>>(), vec![Some("two")]);

    fs::remove_dir_all(dir).unwrap();
}

fn bounded_native_query_routes_large_keyed_left_build_to_partitioned_hash_with_null_padding() {
    let context = backend_context_with_grant_and_planning_policy(1024 * 1024, planning_policy_with_large_build_rows(3));
    let runtime = context.runtime().unwrap();
    let dir = unique_temp_dir("query-engine-bounded-large-keyed-left-partitioned-hash");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let left_schema = write_join_left_parquet(&runtime, &left_path);
    let right_schema = write_join_right_keys_parquet(&runtime, &right_path, &[2, 2, 4]);
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("qty", DataType::Int32, false),
        Field::new("category", DataType::Utf8, true),
    ]));

    // The three-row build is large under the policy's build-row threshold.
    let right_source = join_right_source(&right_path, &right_schema, &["order_id", "category"]);

    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&left_path, &left_schema, &["order_id", "qty"])));
    let right = builder.add_source(SourceNode::LocalParquet(right_source));
    let join = builder
        .add_join(
            left,
            right,
            JoinSpec::new(JoinType::Left, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&output_schema),
        )
        .unwrap();
    let sort = builder
        .add_sort(
            join,
            SortSpec::new(vec![
                SortExpr::new(Expr::column("order_id"), false, false),
                SortExpr::new(Expr::column("qty"), false, false),
                SortExpr::new(Expr::column("category"), false, false),
            ]),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(sort).unwrap();

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    // One hash table per build partition; the probe side arrives as one piece.
    assert_eq!(metrics.hash_join_build_count, 2);
    assert_eq!(metrics.one_shot_join_count, 0);
    let join_metrics =
        metrics.operators.iter().find_map(|operator| operator.join.as_ref()).expect("join metrics should be recorded");
    assert_eq!(join_metrics.join_type, "left");
    assert_eq!(join_metrics.execution_strategy, "bounded_partitioned_hash_equi_join");
    assert_eq!(join_metrics.output_rows, 6);

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 6);
    assert_eq!(int32_array(batch, 0).values().as_ref(), &[1, 2, 2, 2, 2, 3]);
    assert_eq!(int32_array(batch, 1).values().as_ref(), &[10, 20, 20, 25, 25, 30]);
    let category = string_array(batch, 2);
    assert!(category.is_null(0));
    assert_eq!(category.value(1), "category_2");
    assert_eq!(category.value(2), "category_2");
    assert_eq!(category.value(3), "category_2");
    assert_eq!(category.value(4), "category_2");
    assert!(category.is_null(5));

    fs::remove_dir_all(dir).unwrap();
}

fn bounded_native_query_routes_large_keyed_full_build_to_partitioned_hash_with_null_padding() {
    let context = backend_context_with_grant_and_planning_policy(1024 * 1024, planning_policy_with_large_build_rows(3));
    let runtime = context.runtime().unwrap();
    let dir = unique_temp_dir("query-engine-bounded-large-keyed-full-partitioned-hash");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let left_schema = write_join_left_parquet(&runtime, &left_path);
    let right_schema = write_join_right_keys_parquet(&runtime, &right_path, &[2, 2, 4]);
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("left_order_id", DataType::Int32, true),
        Field::new("right_order_id", DataType::Int32, true),
        Field::new("qty", DataType::Int32, true),
        Field::new("category", DataType::Utf8, true),
    ]));

    // The three-row build is large under the policy's build-row threshold.
    let right_source = join_right_source(&right_path, &right_schema, &["order_id", "category"]);

    let mut builder = QueryPlanBuilder::new();
    let left =
        builder.add_source(SourceNode::LocalParquet(join_left_source(&left_path, &left_schema, &["order_id", "qty"])));
    let right = builder.add_source(SourceNode::LocalParquet(right_source));
    let join = builder
        .add_join(
            left,
            right,
            JoinSpec::new(JoinType::Full, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "left_order_id"), "left_order_id"),
                    JoinOutputColumn::right(ColumnRef::input(1, "order_id", "right_order_id"), "right_order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "qty", "qty"), "qty"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&output_schema),
        )
        .unwrap();
    let sort = builder
        .add_sort(
            join,
            SortSpec::new(vec![
                SortExpr::new(Expr::column("left_order_id"), false, false),
                SortExpr::new(Expr::column("qty"), false, false),
                SortExpr::new(Expr::column("right_order_id"), false, false),
                SortExpr::new(Expr::column("category"), false, false),
            ]),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(sort).unwrap();

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    // One hash table per build partition; the probe side arrives as one piece.
    assert_eq!(metrics.hash_join_build_count, 2);
    assert_eq!(metrics.one_shot_join_count, 0);
    let join_metrics =
        metrics.operators.iter().find_map(|operator| operator.join.as_ref()).expect("join metrics should be recorded");
    assert_eq!(join_metrics.join_type, "full");
    assert_eq!(join_metrics.execution_strategy, "bounded_partitioned_hash_equi_join");
    assert_eq!(join_metrics.output_rows, 7);

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 7);
    let left_order_id = int32_array(batch, 0);
    assert_eq!(left_order_id.value(0), 1);
    assert_eq!(left_order_id.value(1), 2);
    assert_eq!(left_order_id.value(2), 2);
    assert_eq!(left_order_id.value(3), 2);
    assert_eq!(left_order_id.value(4), 2);
    assert_eq!(left_order_id.value(5), 3);
    assert!(left_order_id.is_null(6));

    let right_order_id = int32_array(batch, 1);
    assert!(right_order_id.is_null(0));
    assert_eq!(right_order_id.value(1), 2);
    assert_eq!(right_order_id.value(2), 2);
    assert_eq!(right_order_id.value(3), 2);
    assert_eq!(right_order_id.value(4), 2);
    assert!(right_order_id.is_null(5));
    assert_eq!(right_order_id.value(6), 4);

    let qty = int32_array(batch, 2);
    assert_eq!(qty.value(0), 10);
    assert_eq!(qty.value(1), 20);
    assert_eq!(qty.value(2), 20);
    assert_eq!(qty.value(3), 25);
    assert_eq!(qty.value(4), 25);
    assert_eq!(qty.value(5), 30);
    assert!(qty.is_null(6));

    let category = string_array(batch, 3);
    assert!(category.is_null(0));
    assert_eq!(category.value(1), "category_2");
    assert_eq!(category.value(2), "category_2");
    assert_eq!(category.value(3), "category_2");
    assert_eq!(category.value(4), "category_2");
    assert!(category.is_null(5));
    assert_eq!(category.value(6), "category_4");

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn bounded_native_query_consumes_partitioned_join_stream_directly_in_grouped_aggregate() {
    let (policy, device_budget_bytes) = BackendTestPolicy::from_memory_control_policy(MemoryControlPolicy {
        device_budget_bytes: 8 * 1024 * 1024 * 1024,
        max_source_chunk_bytes: 1,
        max_row_groups_per_chunk: 1,
        max_retry_attempts: 1,
        min_retry_chunk_row_groups: 1,
    });
    let context = backend_context_with_policy_and_grant(
        policy
            .with_source_scheduler_policy(SourceSchedulerPolicy::new(3))
            .with_planning_policy(planning_policy_with_large_build_rows(3)),
        Some(device_budget_bytes),
    );
    let runtime = Arc::new(context.runtime().unwrap());
    let dir = unique_temp_dir("query-engine-bounded-direct-aggregate-stream");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let left_schema = write_row_grouped_join_left_parquet(&left_path);
    let right_schema = write_join_right_parquet(&runtime, &right_path);
    let joined_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
    ]));
    let aggregate_schema = Arc::new(Schema::new(vec![
        Field::new("category", DataType::Utf8, false),
        Field::new("order_count", DataType::Int64, false),
    ]));

    // The three-row build is large under the policy's build-row threshold.
    let right_source = join_right_source(&right_path, &right_schema, &["order_id", "category"]);

    let mut builder = QueryPlanBuilder::new();
    let left = builder.add_source(SourceNode::LocalParquet(
        join_left_source(&left_path, &left_schema, &["order_id", "qty"])
            .with_column_roles(vec!["order_id".to_string()], vec!["qty".to_string()]),
    ));
    let filtered_left = builder
        .add_filter(left, Expr::binary(Expr::column("qty"), BinaryOp::Gt, Expr::literal(LiteralValue::Int32(15))))
        .unwrap();
    let projected_left = builder
        .add_projection(
            filtered_left,
            vec![ProjectionOutput::new(Expr::column("order_id"), Field::new("order_id", DataType::Int32, false))],
        )
        .unwrap();
    let right = builder.add_source(SourceNode::LocalParquet(right_source));
    let joined = builder
        .add_join(
            projected_left,
            right,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&joined_schema),
        )
        .unwrap();
    let aggregate = builder
        .add_aggregate(
            joined,
            AggregateSpec::new(
                vec![Expr::column("category")],
                vec![AggregateExpr::new(AggregateFunction::Count, Expr::column("order_id"), "order_count")],
            ),
            Arc::clone(&aggregate_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(aggregate).unwrap();
    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    assert!(
        metrics
            .operators
            .iter()
            .filter_map(|operator| operator.join.as_ref())
            .any(|join| join.execution_strategy == "bounded_partitioned_hash_equi_join")
    );
    assert!(
        metrics.aggregate_strategy_decisions.iter().any(|decision| decision
            .facts
            .get("source_adjacent_max_partition_fan_in")
            .and_then(|fan_in| fan_in.parse::<u64>().ok())
            .is_some_and(|fan_in| fan_in > 2)),
        "the aggregate should take a slice of each streamed join batch into its partitions"
    );
    assert!(
        metrics.partial_aggregate_input_rows >= metrics.partial_aggregate_rows,
        "partial aggregate metrics should distinguish input rows from retained state rows"
    );
    assert_eq!(metrics.final_merge_attempts, 0);
    assert_partitioned_final_merge_strategy(metrics);
    assert!(
        metrics.partial_aggregate_count <= metrics.source_chunks_committed.saturating_mul(2),
        "direct join-output aggregate should keep stream partial count proportional to source chunks, partials={}, source_chunks={}",
        metrics.partial_aggregate_count,
        metrics.source_chunks_committed
    );

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 2);
    let rows = string_array(batch, 0)
        .iter()
        .zip(int64_array(batch, 1).values())
        .map(|(category, count)| (category.expect("category should be non-null").to_string(), *count))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(rows.get("two"), Some(&2));
    assert_eq!(rows.get("three"), Some(&1));

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn bounded_native_query_preserves_partitioned_join_stream_through_filtered_join_into_aggregate() {
    // One row group per read gives the partitioned join several probe pieces,
    // and each piece reaches the aggregate as one frame.
    let context = backend_context_with_memory_control_and_planning_policy(
        MemoryControlPolicy {
            device_budget_bytes: 8 * 1024 * 1024 * 1024,
            max_source_chunk_bytes: 1,
            max_row_groups_per_chunk: 1,
            max_retry_attempts: 1,
            min_retry_chunk_row_groups: 1,
        },
        planning_policy_with_large_build_rows(3),
    );
    let runtime = context.runtime().unwrap();
    let dir = unique_temp_dir("query-engine-bounded-one-shot-filtered-aggregate-stream");
    let left_path = dir.join("lineitem.parquet");
    let right_path = dir.join("orders.parquet");
    let semi_path = dir.join("semi_orders.parquet");
    let left_schema = write_row_grouped_join_left_parquet(&left_path);
    let right_schema = write_join_right_parquet(&runtime, &right_path);
    let semi_schema = write_join_right_keys_parquet(&runtime, &semi_path, &[2, 3]);
    let joined_schema = Arc::new(Schema::new(vec![
        Field::new("order_id", DataType::Int32, false),
        Field::new("category", DataType::Utf8, false),
    ]));
    let aggregate_schema = Arc::new(Schema::new(vec![
        Field::new("category", DataType::Utf8, false),
        Field::new("order_count", DataType::Int64, false),
    ]));

    // The three-row build is large under the policy's build-row threshold.
    let right_source = join_right_source(&right_path, &right_schema, &["order_id", "category"]);

    let mut builder = QueryPlanBuilder::new();
    let left = builder.add_source(SourceNode::LocalParquet(
        join_left_source(&left_path, &left_schema, &["order_id", "qty"])
            .with_column_roles(vec!["order_id".to_string()], vec!["qty".to_string()]),
    ));
    let filtered_left = builder
        .add_filter(left, Expr::binary(Expr::column("qty"), BinaryOp::Gt, Expr::literal(LiteralValue::Int32(15))))
        .unwrap();
    let projected_left = builder
        .add_projection(
            filtered_left,
            vec![ProjectionOutput::new(Expr::column("order_id"), Field::new("order_id", DataType::Int32, false))],
        )
        .unwrap();
    let right = builder.add_source(SourceNode::LocalParquet(right_source));
    let joined = builder
        .add_join(
            projected_left,
            right,
            JoinSpec::new(JoinType::Inner, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::right(ColumnRef::input(1, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&joined_schema),
        )
        .unwrap();
    let semi_keys =
        builder.add_source(SourceNode::LocalParquet(join_right_source(&semi_path, &semi_schema, &["order_id"])));
    let semi_join = builder
        .add_join(
            joined,
            semi_keys,
            JoinSpec::new(JoinType::LeftSemi, vec![join_order_id_key()])
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "order_id", "order_id"), "order_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "category", "category"), "category"),
                ])
                .with_build_side(JoinSide::Right),
            Arc::clone(&joined_schema),
        )
        .unwrap();
    let aggregate = builder
        .add_aggregate(
            semi_join,
            AggregateSpec::new(
                vec![Expr::column("category")],
                vec![AggregateExpr::new(AggregateFunction::Count, Expr::column("order_id"), "order_count")],
            ),
            Arc::clone(&aggregate_schema),
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(aggregate).unwrap();

    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    assert_eq!(metrics.one_shot_join_count, 0);
    assert!(
        metrics
            .operators
            .iter()
            .filter_map(|operator| operator.join.as_ref())
            .any(|join| join.execution_strategy == "bounded_partitioned_hash_equi_join")
    );
    assert_eq!(metrics.filtered_join_build_count, 1);
    // Each probe row group is one probe piece and one semi join output frame,
    // whether the semi join hands the frames over at once or yields them as the
    // aggregate pulls. A partition holding slices of several frames shows the
    // stream reached the aggregate without being concatenated into one frame.
    let partial_decisions = metrics
        .aggregate_strategy_decisions
        .iter()
        .filter(|decision| decision.facts.get("execution_stage").map(String::as_str) == Some("partial"))
        .collect::<Vec<_>>();
    assert!(
        partial_decisions.iter().any(|decision| decision
            .facts
            .get("source_adjacent_max_partition_fan_in")
            .and_then(|fan_in| fan_in.parse::<u64>().ok())
            .is_some_and(|fan_in| fan_in > 1)),
        "the aggregate should take a slice of each streamed join frame into its partitions: {partial_decisions:?}"
    );
    // Three joined rows wait until the stream ends, so each partition is
    // aggregated once and its only partial state needs no merge.
    let partition_count = partial_decisions
        .iter()
        .find_map(|decision| decision.facts.get("source_adjacent_partition_count")?.parse::<u64>().ok())
        .expect("the partial stage should record its partition count");
    assert!(
        metrics.partial_aggregate_count <= partition_count,
        "partials={}, partitions={partition_count}",
        metrics.partial_aggregate_count
    );
    assert_eq!(metrics.partial_aggregate_input_rows, 3);
    assert_eq!(metrics.final_merge_attempts, 0);
    assert_partitioned_final_merge_strategy(metrics);

    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 2);
    let rows = string_array(batch, 0)
        .iter()
        .zip(int64_array(batch, 1).values())
        .map(|(category, count)| (category.expect("category should be non-null").to_string(), *count))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(rows.get("two"), Some(&2));
    assert_eq!(rows.get("three"), Some(&1));

    fs::remove_dir_all(dir).unwrap();
}
