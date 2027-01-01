use std::sync::Arc;

use super::*;

#[test]
fn bounded_native_query_uses_hierarchical_topk_without_full_sort_first() {
    let dir = unique_temp_dir("query-engine-bounded-final-sort-proactive-topk");
    let path = dir.join("input.parquet");
    let input_schema = write_single_row_group_final_sort_input_parquet(&path, 4096);
    let aggregated_schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int32, false),
        Field::new("sum_m00", DataType::Int64, true),
    ]));
    let final_sort_schema = wide_final_sort_schema(16);

    let source = LocalParquetSource::from_files(
        vec![LocalParquetFile::new(&path).with_file_size_bytes(fs::metadata(&path).unwrap().len())],
        Arc::clone(&input_schema),
        vec!["key".to_string(), "m00".to_string()],
    );
    let aggregate = AggregateSpec::new(
        vec![Expr::column("key")],
        vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("m00"), "sum_m00")],
    );
    let sort = SortSpec::new(vec![SortExpr::new(Expr::column("key"), true, false)]);
    let limit = LimitSpec::new(3, 7);

    let mut builder = QueryPlanBuilder::new();
    let source_id = builder.add_source(SourceNode::LocalParquet(source.clone()));
    let one_chunk_plan =
        plan_local_parquet_source_chunks(source_id, &source, SourceChunkPlanningPolicy::new(None, 1)).unwrap();
    assert_eq!(one_chunk_plan.chunk_count(), 1);
    let aggregate = builder.add_aggregate(source_id, aggregate, Arc::clone(&aggregated_schema)).unwrap();
    let projection = builder
        .add_projection(aggregate, projection_outputs(wide_final_sort_projection(16), Arc::clone(&final_sort_schema)))
        .unwrap();
    let sort = builder.add_sort(projection, sort).unwrap();
    let limit = builder.add_limit(sort, limit).unwrap();
    let plan = builder.finish_with_host_sink(limit).unwrap();

    let context = backend_context_with_memory_control_policy(MemoryControlPolicy {
        device_budget_bytes: 1_200_000,
        max_source_chunk_bytes: 1024 * 1024,
        max_row_groups_per_chunk: 1,
        max_retry_attempts: 1,
        min_retry_chunk_row_groups: 1,
    });
    let result = execute_query_plan(&context, &plan).unwrap();
    let metrics = result.metrics();
    assert_eq!(metrics.source_chunks_planned, 1);
    assert_eq!(metrics.source_chunks_committed, 1);
    assert_eq!(metrics.retry_count, 0);
    assert!(
        metrics.budgeted_execution_events.iter().all(|event| event.operation != "query_engine.final_sort.prepare"
            && event.operation != "query_engine.final_sort.materialize"),
        "selective ORDER BY LIMIT should not run full final sort before top-k"
    );
    // Distinct keys: the first-key reduction keeps exactly skip + fetch rows of the 4096.
    let prefilter = budgeted_events(metrics, "query_engine.final_sort.topk_prefilter");
    assert!(
        prefilter.iter().any(|event| event.boundary == "final_sort_topk_stream_chunk" && event.output_rows == Some(10)),
        "the candidate should sort only the rows its first key can place in the top 10: {prefilter:?}"
    );
    assert_final_sort_prepare_budget_event(
        metrics,
        "query_engine.final_sort.topk_prepare",
        "final_sort_topk_stream_chunk",
        None,
    );
    assert_final_sort_materialize_budget_event(
        metrics,
        "query_engine.final_sort.topk_materialize",
        "final_sort_topk_stream_chunk",
        None,
    );
    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), 7);
    assert_eq!(int32_array(batch, 0).values().as_ref(), &[4092, 4091, 4090, 4089, 4088, 4087, 4086]);
    assert_eq!(int64_array(batch, 1).values().as_ref(), &[1, 1, 1, 1, 1, 1, 1]);

    fs::remove_dir_all(dir).unwrap();
}

/// `gpu_resident_source -> sort -> limit`, the shape of a graph function's result ranked by
/// SQL, returns the rows of the full sort at the limit's offset and reaches them through the
/// fused top-k: the candidate keeps the rows tied on the first key's boundary and never runs
/// the full sort.
#[test]
fn bounded_native_resident_sort_limit_returns_the_full_sort_prefix_through_the_topk() {
    let context = backend_context_with_memory_control_policy(MemoryControlPolicy {
        device_budget_bytes: 512 * 1024 * 1024,
        max_source_chunk_bytes: 8 * 1024 * 1024,
        max_row_groups_per_chunk: 1,
        max_retry_attempts: 1,
        min_retry_chunk_row_groups: 1,
    });
    const ROWS: i64 = 4096;
    let schema = Arc::new(Schema::new(vec![
        Field::new("vertex", DataType::Int64, false),
        Field::new("value", DataType::Float64, false),
    ]));
    let vertices = (0..ROWS).map(|row| (row * 2731) % ROWS).collect::<Vec<_>>();
    let values = vertices.iter().map(|vertex| (vertex % 97) as f64 / 7.0).collect::<Vec<_>>();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from(vertices)), Arc::new(Float64Array::from(values.clone()))],
    )
    .unwrap();
    let sort = SortSpec::new(vec![
        SortExpr::new(Expr::column("value"), true, false),
        SortExpr::new(Expr::column("vertex"), false, false),
    ]);
    let run = |limit: Option<LimitSpec>| {
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("ranks", Arc::clone(&schema))));
        let sort = builder.add_sort(source, sort.clone()).unwrap();
        let root = limit.map_or(sort, |limit| builder.add_limit(sort, limit).unwrap());
        let plan = builder.finish_with_host_sink(root).unwrap();
        let admitted = context.admit_plan(&plan).unwrap();
        let runtime = Arc::new(admitted.runtime().unwrap());
        let mut inputs = GpuResidentInputMap::new();
        inputs.insert(
            "ranks".to_string(),
            GpuResultHandle::new(
                &admitted,
                GpuDataFrame::new(DataFrame::from_record_batch(&runtime, &batch).unwrap()),
                Arc::clone(&schema),
            )
            .unwrap(),
        );
        let result = execute_query_plan_with_gpu_inputs(&admitted, &plan, &inputs).unwrap();
        let QueryOutput::HostArrow(output) = result.output() else {
            panic!("host sink should materialize one RecordBatch");
        };
        let rows =
            int64_array(output, 0).values().iter().copied().zip(float64_array(output, 1).values().iter().copied());
        let rows = rows.collect::<Vec<_>>();
        let metrics = result.metrics().clone();
        admitted.finish();
        (rows, metrics)
    };

    let (full, _) = run(None);
    let (limited, metrics) = run(Some(LimitSpec::new(2, 10)));
    assert_eq!(limited, full[2..12]);
    assert!(
        metrics.budgeted_execution_events.iter().all(|event| event.operation != "query_engine.final_sort.prepare"),
        "a resident sort with a fetch limit should not run the full sort"
    );
    // Every row tied with the 12th value on the first key survives the reduction.
    let boundary = full[11].1;
    let survivors = values.iter().filter(|value| **value >= boundary).count() as u64;
    assert!(survivors > 12 && survivors < ROWS as u64 / 4);
    let prefilter = budgeted_events(&metrics, "query_engine.final_sort.topk_prefilter");
    assert!(
        prefilter.iter().any(|event| event.boundary == "final_sort_topk_chunk" && event.output_rows == Some(survivors)),
        "the candidate should keep only the rows tied with the boundary: {prefilter:?}"
    );
}

#[test]
fn bounded_native_full_sort_without_limit_fits_a_cap_below_input_plus_output() {
    let rows = 1 << 20;
    let computed_columns = 7;
    let dir = unique_temp_dir("query-engine-bounded-full-sort-releases-input");
    let path = dir.join("input.parquet");
    let input_schema = write_single_row_group_final_sort_input_parquet(&path, rows);
    let mut fields = vec![Field::new("key", DataType::Int32, false)];
    let mut projection = vec![Expr::column("key")];
    for index in 0..computed_columns {
        fields.push(Field::new(format!("x{index}"), DataType::Int64, true));
        projection.push(
            Expr::binary(Expr::column("m00"), BinaryOp::Add, Expr::literal(LiteralValue::Int64(index)))
                .alias(format!("x{index}")),
        );
    }
    let sorted_schema = Arc::new(Schema::new(fields));
    let source = LocalParquetSource::from_files(
        vec![LocalParquetFile::new(&path).with_file_size_bytes(fs::metadata(&path).unwrap().len())],
        Arc::clone(&input_schema),
        vec!["key".to_string(), "m00".to_string()],
    );

    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(source));
    let projection = builder.add_projection(source, projection_outputs(projection, sorted_schema)).unwrap();
    let sort =
        builder.add_sort(projection, SortSpec::new(vec![SortExpr::new(Expr::column("key"), true, false)])).unwrap();
    let plan = builder.finish_with_host_sink(sort).unwrap();

    // The sort input is 60 bytes per row and its order 4. Holding the input while the
    // whole output is gathered needs about 124 bytes per row; releasing each input column
    // after its sorted copy needs about 72.
    let context = backend_context_with_memory_control_policy(MemoryControlPolicy {
        device_budget_bytes: 100 * rows as u64,
        max_source_chunk_bytes: 1024 * 1024 * 1024,
        max_row_groups_per_chunk: 1,
        max_retry_attempts: 1,
        min_retry_chunk_row_groups: 1,
    });
    let result = execute_query_plan(&context, &plan).unwrap();
    assert_eq!(result.metrics().retry_count, 0);
    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    assert_eq!(batch.num_rows(), rows as usize);
    let keys = int32_array(batch, 0);
    assert_eq!(keys.value(0), rows - 1);
    assert_eq!(keys.value(rows as usize - 1), 0);
    assert!(int64_array(batch, computed_columns as usize).values().iter().all(|&value| value == computed_columns));

    fs::remove_dir_all(dir).unwrap();
}

/// Runs `rollup -> wide projection -> rank() over (order by <order_key> desc) -> rank <= 5` over
/// `ROLLUP_KEYS` distinct keys whose sums are constant, with a grant of `ROLLUP_BUDGET_BYTES`.
///
/// An aggregate partition holds at least 128 MiB, so the rollup carries `ROLLUP_SUMS` sums to get
/// about 512 MiB of state and several partitions. The projection widens each row to about 290
/// bytes, 1.2 GB in total, which is more than half of the grant and cannot be held twice.
fn execute_rolled_up_rank(order_key: &str) -> QueryEngineResult<QueryExecutionResult> {
    let dir = unique_temp_dir("query-engine-bounded-rank-bound");
    let path = dir.join("input.parquet");
    let input_schema = write_single_row_group_final_sort_input_parquet(&path, ROLLUP_KEYS);
    let source = LocalParquetSource::from_files(
        vec![LocalParquetFile::new(&path).with_file_size_bytes(fs::metadata(&path).unwrap().len())],
        input_schema,
        vec!["key".to_string(), "m00".to_string()],
    );
    let sum = |index: i64| format!("sum{index}");
    let mut measure_fields = vec![Field::new("key", DataType::Int32, false)];
    let mut measures = vec![Expr::column("key")];
    let mut sums = Vec::new();
    for index in 0..ROLLUP_SUMS {
        let measure = format!("m{index}");
        measure_fields.push(Field::new(&measure, DataType::Int64, true));
        measures.push(
            Expr::binary(Expr::column("m00"), BinaryOp::Add, Expr::literal(LiteralValue::Int64(index))).alias(&measure),
        );
        sums.push(AggregateExpr::new(AggregateFunction::Sum, Expr::column(&measure), sum(index)));
    }
    let mut aggregated_fields =
        vec![Field::new("key", DataType::Int32, true), Field::new("__grouping_id", DataType::UInt32, false)];
    aggregated_fields.extend((0..ROLLUP_SUMS).map(|index| Field::new(sum(index), DataType::Int64, true)));
    let mut projected_fields = vec![Field::new("key", DataType::Int32, true)];
    let mut projection = vec![Expr::column("key")];
    for index in 0..ROLLUP_COLUMNS {
        projected_fields.push(Field::new(format!("x{index}"), DataType::Int64, true));
        projection.push(Expr::column(sum(index % ROLLUP_SUMS)).alias(format!("x{index}")));
    }

    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(source));
    let measures =
        builder.add_projection(source, projection_outputs(measures, Arc::new(Schema::new(measure_fields)))).unwrap();
    let aggregate = builder
        .add_aggregate(
            measures,
            AggregateSpec::new(vec![Expr::column("key")], sums)
                .with_grouping_sets(GroupingSetsSpec::new(vec![vec![false], vec![true]], "__grouping_id")),
            Arc::new(Schema::new(aggregated_fields)),
        )
        .unwrap();
    let keys = builder
        .add_filter(
            aggregate,
            Expr::binary(Expr::column("__grouping_id"), BinaryOp::Eq, Expr::literal(LiteralValue::UInt32(0))),
        )
        .unwrap();
    let projection =
        builder.add_projection(keys, projection_outputs(projection, Arc::new(Schema::new(projected_fields)))).unwrap();
    let order_by = vec![SortExpr::new(Expr::column(order_key), true, false)];
    let sort = builder.add_sort(projection, SortSpec::new(order_by.clone())).unwrap();
    let window =
        builder.add_window(sort, WindowSpec::new(Vec::new(), order_by, vec![WindowFunction::rank("rk")])).unwrap();
    let filter = builder
        .add_filter(window, Expr::binary(Expr::column("rk"), BinaryOp::LtEq, Expr::literal(LiteralValue::UInt64(5))))
        .unwrap();
    let plan = builder.finish_with_host_sink(filter).unwrap();

    let context = backend_context_with_memory_control_policy(MemoryControlPolicy {
        device_budget_bytes: ROLLUP_BUDGET_BYTES,
        max_source_chunk_bytes: 1024 * 1024 * 1024,
        max_row_groups_per_chunk: 1,
        max_retry_attempts: 3,
        min_retry_chunk_row_groups: 1,
    });
    let result = execute_query_plan(&context, &plan);
    fs::remove_dir_all(dir).unwrap();
    result
}

const ROLLUP_KEYS: i32 = 1 << 22;
const ROLLUP_SUMS: i64 = 15;
const ROLLUP_COLUMNS: i64 = 36;
const ROLLUP_BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[test]
fn bounded_native_rank_bound_sorts_an_aggregate_larger_than_half_the_grant() {
    let result = execute_rolled_up_rank("key").unwrap();
    let metrics = result.metrics();
    let kept = budgeted_events(metrics, "query_engine.final_sort.rank_bound");
    assert!(
        kept.iter().filter(|event| event.boundary == "final_sort_topk_stream_chunk").count() > 1,
        "the aggregate should reach the sort in several frames: {kept:?}"
    );
    assert!(kept.iter().all(|event| event.output_rows == Some(5)), "{kept:?}");
    let QueryOutput::HostArrow(batch) = result.output() else {
        panic!("host sink should materialize one RecordBatch");
    };
    let mut keys = int32_array(batch, 0).values().to_vec();
    keys.sort_unstable();
    assert_eq!(keys, (ROLLUP_KEYS - 5..ROLLUP_KEYS).collect::<Vec<_>>());
}

/// Every row ties at rank 1, so the bound removes nothing and the merge needs a full sort's memory.
#[test]
fn bounded_native_rank_bound_reports_the_merge_when_every_row_ties() {
    let error = execute_rolled_up_rank("x0").map(|_| ()).expect_err("the tied rows exceed the grant");
    assert_eq!(error.code().as_str(), "query_memory_limit_exceeded", "{error:?}");
    assert_eq!(error.fact_value("retry_action"), Some("fail_min_topk_fan_in"), "{error:?}");
}
