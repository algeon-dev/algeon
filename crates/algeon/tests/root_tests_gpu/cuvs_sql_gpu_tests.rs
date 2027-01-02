#![cfg(feature = "cuvs")]

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    ops::Range,
    sync::{Arc, Mutex},
    time::Duration,
};

use algeon::{
    attempt::AttemptOptions,
    backend::{
        GpuBackend, GpuBackendBuilder, GpuDeviceConfig, GpuDeviceMemoryLimit, GpuDeviceProfile, GpuMemoryOwnership,
        VectorIndexStoreConfig,
    },
    cuvs_sql::CuvsAlgoExec,
    error::{DataFusionErrorExt, ErrorCode},
    native_exec::{NativeExecutionConfig, SourceChunking},
    planner::GpuExecutionMode,
    session::AlgeonSessionStateBuilderExt,
};
#[cfg(feature = "cugraph")]
use algeon::{
    attempt::AttemptOutcome,
    cugraph_sql::CugraphSqlConfig,
    native_report::NativeDataFusionExecutionMetrics,
    planner::{FinalPlanDisposition, classify_final_plan},
};
use arrow::{
    array::{
        ArrayRef, BooleanArray, Date32Array, Decimal128Array, FixedSizeListArray, Float32Array, Float64Array,
        Int8Array, Int64Array, ListArray, ListBuilder, StringArray, StringBuilder, TimestampMicrosecondArray,
        UInt8Array, UInt32Array, UInt64Array,
    },
    buffer::{NullBuffer, OffsetBuffer},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
    util::display::{ArrayFormatter, FormatOptions},
};
use cudf::{
    testing,
    testing::{
        arrow::{
            arrow_host_export_call_count_for_test, arrow_host_import_call_count_for_test,
            reset_arrow_host_interop_observation_for_test,
        },
        stream_submissions::{self, StreamSubmission, StreamSubmissionKind},
    },
};
#[cfg(feature = "cugraph")]
use datafusion::physical_plan::{execute_stream, metrics::MetricsSet};
use datafusion::{
    common::ScalarValue,
    datasource::MemTable,
    error::DataFusionError,
    execution::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, displayable},
    prelude::{ParquetReadOptions, SessionContext},
};
use futures::{StreamExt, TryStreamExt};
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};
use query_engine::exec::{
    set_vector_after_index_build_hook_for_tests, set_vector_after_row_filter_hook_for_tests,
    set_vector_shard_element_limit_for_tests,
};
use query_runtime::runtime::ExecutionContext;
use tokio::runtime::Builder as TestRuntimeBuilder;
#[cfg(feature = "cugraph")]
use tokio::{
    task::yield_now,
    time::{sleep, timeout},
};

#[cfg(feature = "cugraph")]
#[test]
fn cuvs_sql_cugraph_lineage_cases_1() {
    testing::run_named_cases(&[
        ("native_required_accepts_a_raw_cugraph_function_root", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(native_required_accepts_a_raw_cugraph_function_root())
        }),
        ("functions_only_executes_cugraph_through_cpu_join_into_cuvs_under_one_admission", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(functions_only_executes_cugraph_through_cpu_join_into_cuvs_under_one_admission())
        }),
        ("functions_only_binds_shared_cugraph_cte_lineage_to_two_cuvs_consumers", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(functions_only_binds_shared_cugraph_cte_lineage_to_two_cuvs_consumers())
        }),
        ("native_preferred_binds_nested_host_lineage_inside_composed_consumers", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(native_preferred_binds_nested_host_lineage_inside_composed_consumers())
        }),
        ("functions_only_executes_two_gpu_branches_through_a_cpu_join_under_one_admission", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(functions_only_executes_two_gpu_branches_through_a_cpu_join_under_one_admission())
        }),
    ]);
}
#[cfg(feature = "cugraph")]
async fn native_required_accepts_a_raw_cugraph_function_root() {
    let backend = cuvs_test_backend_with_mode(GpuExecutionMode::NativeRequired);
    let state = backend
        .install_on(SessionStateBuilder::new_with_default_features())
        .expect("install strict backend")
        .try_with_cugraph_sql(CugraphSqlConfig::default())
        .expect("install cuGraph SQL")
        .try_with_cuvs_sql()
        .expect("install cuVS SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);
    register_tables(&ctx);

    let graph = ctx
        .sql("SELECT * FROM cugraph_degrees_all(edges => (SELECT src, dst, weight FROM edges))")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .expect("strict mode accepts a raw cuGraph function root");
    assert_eq!(classify_final_plan(graph.as_ref()), FinalPlanDisposition::Native);
    assert_eq!(collect(graph, ctx.task_ctx()).await.unwrap().iter().map(RecordBatch::num_rows).sum::<usize>(), 4);
    close_cuvs_test_backend(backend, ctx);
}

async fn cagra_sql_executes_with_admitted_pool_coverage() {
    let (backend, ctx) = cuvs_bounded_context();
    let rows = 512;
    let fields = std::iter::once(Field::new("id", DataType::Int64, false))
        .chain((0..8).map(|dim| Field::new(format!("d{dim}"), DataType::Float32, false)))
        .collect::<Vec<_>>();
    let schema = Arc::new(Schema::new(fields));
    let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(0..rows))];
    columns.extend((0..8).map(|dim| {
        Arc::new(Float32Array::from_iter_values(
            (0..rows).map(move |row| if row % 8 == dim { 4.0 + row as f32 * 0.01 } else { row as f32 * 0.001 }),
        )) as ArrayRef
    }));
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    ctx.register_table("cagra_vectors", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    let relations = "dataset => (SELECT * FROM cagra_vectors), \
                     queries => (SELECT * FROM cagra_vectors WHERE id = 7)";
    let exact =
        format!("SELECT neighbor_id, distance FROM cuvs_brute_force_knn({relations}, k => 1, metric => 'sqeuclidean')");
    let cagra = format!(
        "SELECT neighbor_id, distance FROM cuvs_cagra({relations}, k => 1, metric => 'sqeuclidean', \
         graph_degree => 16, intermediate_graph_degree => 32)"
    );
    let exact = collect(plan_sql(&ctx, &exact).await, ctx.task_ctx()).await.expect("exact oracle");
    let actual = collect(plan_sql(&ctx, &cagra).await, ctx.task_ctx()).await.expect("CAGRA SQL");
    assert_eq!(actual.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    assert_eq!(
        actual[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0),
        exact[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0)
    );
    assert!(actual[0].column(1).as_any().downcast_ref::<Float32Array>().unwrap().value(0).abs() < 1e-4);
    close_cuvs_test_backend(backend, ctx);
}

async fn int8_fixed_size_list_ivf_flat_matches_self_distance_oracle() {
    let (backend, ctx) = cuvs_bounded_context();
    let item = Arc::new(Field::new("item", DataType::Int8, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("vector", DataType::FixedSizeList(Arc::clone(&item), 2), false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0, 1, 2, 3])) as ArrayRef,
            Arc::new(FixedSizeListArray::new(
                item,
                2,
                Arc::new(Int8Array::from(vec![0, 0, 2, 0, 10, 10, 12, 10])),
                None,
            )) as ArrayRef,
        ],
    )
    .unwrap();
    ctx.register_table("int8_vectors", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    let sql = "SELECT neighbor_id, distance FROM cuvs_ivf_flat(\
        dataset => (SELECT id, vector FROM int8_vectors), \
        queries => (SELECT id, vector FROM int8_vectors WHERE id = 1), \
        k => 1, metric => 'sqeuclidean', n_lists => 1, n_probes => 1)";
    let batches = collect(plan_sql(&ctx, sql).await, ctx.task_ctx()).await.expect("Int8 list IVF-Flat");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    assert_eq!(batches[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0), 1);
    assert!(batches[0].column(1).as_any().downcast_ref::<Float32Array>().unwrap().value(0).abs() < 1e-4);
    close_cuvs_test_backend(backend, ctx);
}

async fn uint8_wide_ivf_flat_and_float64_pairwise_kmeans_execute() {
    let (backend, ctx) = cuvs_bounded_context();
    register_tables(&ctx);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d0", DataType::UInt8, false),
        Field::new("d1", DataType::UInt8, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0, 1, 2, 3])) as ArrayRef,
            Arc::new(UInt8Array::from(vec![0, 2, 10, 12])) as ArrayRef,
            Arc::new(UInt8Array::from(vec![0, 0, 10, 10])) as ArrayRef,
        ],
    )
    .unwrap();
    ctx.register_table("uint8_vectors", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    let unsigned = "SELECT neighbor_id, distance FROM cuvs_ivf_flat(\
        dataset => (SELECT id, d0, d1 FROM uint8_vectors), \
        queries => (SELECT id, d0, d1 FROM uint8_vectors WHERE id = 1), \
        k => 1, metric => 'sqeuclidean', n_lists => 1, n_probes => 1)";
    let batches = collect(plan_sql(&ctx, unsigned).await, ctx.task_ctx()).await.expect("UInt8 wide IVF-Flat");
    assert_eq!(batches[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0), 1);
    assert!(batches[0].column(1).as_any().downcast_ref::<Float32Array>().unwrap().value(0).abs() < 1e-4);
    let pairwise = "SELECT distance FROM cuvs_pairwise_distance(\
        x => (SELECT item_id AS id, CAST(d0 AS DOUBLE) AS d0, CAST(d1 AS DOUBLE) AS d1 FROM dataset_vectors WHERE item_id = 1), \
        y => (SELECT item_id AS id, CAST(d0 AS DOUBLE) AS d0, CAST(d1 AS DOUBLE) AS d1 FROM dataset_vectors WHERE item_id = 2), \
        metric => 'sqeuclidean')";
    let batches = collect(plan_sql(&ctx, pairwise).await, ctx.task_ctx()).await.expect("Float64 pairwise");
    assert_eq!(batches[0].schema().field(0).data_type(), &DataType::Float64);
    assert!((batches[0].column(0).as_any().downcast_ref::<Float64Array>().unwrap().value(0) - 8.0).abs() < 1e-8);
    let kmeans = "SELECT id, cluster_id FROM cuvs_kmeans(\
        input => (SELECT item_id AS id, CAST(d0 AS DOUBLE) AS d0, CAST(d1 AS DOUBLE) AS d1 FROM dataset_vectors), \
        n_clusters => 2, metric => 'sqeuclidean')";
    let batches = collect(plan_sql(&ctx, kmeans).await, ctx.task_ctx()).await.expect("Float64 KMeans");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 4);
    assert_eq!(batches[0].schema().field(1).data_type(), &DataType::Int32);
    close_cuvs_test_backend(backend, ctx);
}

async fn ivf_flat_sql_matches_exact_search_and_omits_missing_neighbors() {
    let (backend, ctx) = cuvs_bounded_context();
    register_tables(&ctx);
    let exact = "SELECT query_id, neighbor_id, rank FROM cuvs_brute_force_knn(\
        dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
        queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
        k => 2, metric => 'sqeuclidean') ORDER BY query_ordinal, rank";
    let approximate = "SELECT query_id, neighbor_id, rank FROM cuvs_ivf_flat(\
        dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
        queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
        k => 2, metric => 'sqeuclidean', n_lists => 2, n_probes => 2) ORDER BY query_ordinal, rank";
    let exact = collect(plan_sql(&ctx, exact).await, ctx.task_ctx()).await.expect("exact oracle");
    let actual = collect(plan_sql(&ctx, approximate).await, ctx.task_ctx()).await.expect("IVF-Flat SQL");
    let exact = &exact[0];
    let actual = &actual[0];
    assert_eq!(actual.num_rows(), 2, "n_probes = n_lists gives recall@2 = 1");
    for column in 0..3 {
        assert_eq!(format!("{:?}", actual.column(column)), format!("{:?}", exact.column(column)));
    }
    let partial = "SELECT query_ordinal, rank, neighbor_id FROM cuvs_ivf_flat(\
        dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
        queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
        k => 4, metric => 'sqeuclidean', n_lists => 2, n_probes => 1) ORDER BY query_ordinal, rank";
    let partial = collect(plan_sql(&ctx, partial).await, ctx.task_ctx()).await.expect("IVF-Flat sentinel omission");
    let rows: usize = partial.iter().map(RecordBatch::num_rows).sum();
    assert!((1..4).contains(&rows), "a single list has fewer than four of four dataset rows");
    let ranks = partial[0].column(1).as_any().downcast_ref::<UInt32Array>().unwrap();
    assert_eq!(ranks.values().as_ref(), &(1..=rows as u32).collect::<Vec<_>>());
    close_cuvs_test_backend(backend, ctx);
}

async fn ivf_pq_sql_executes_and_omits_missing_neighbors() {
    let (backend, ctx) = cuvs_bounded_context();
    register_tables(&ctx);
    // Two separated groups of 16 rows. Half of the 32 rows trains the 16 entries of a 4-bit codebook.
    let rows = 32;
    let schema = Arc::new(Schema::new(vec![
        Field::new("item_id", DataType::Int64, false),
        Field::new("d0", DataType::Float32, false),
        Field::new("d1", DataType::Float32, false),
    ]));
    let offset = |row: i64| (row % 16) as f32 * 0.01;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..rows)) as ArrayRef,
            Arc::new(Float32Array::from_iter_values(
                (0..rows).map(|row| offset(row) + if row < 16 { 1.0 } else { 0.1 }),
            )),
            Arc::new(Float32Array::from_iter_values(
                (0..rows).map(|row| offset(row) + if row < 16 { 0.1 } else { 1.0 }),
            )),
        ],
    )
    .unwrap();
    ctx.register_table("ivf_pq_vectors", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    let sql = "SELECT query_id, neighbor_id, rank FROM cuvs_ivf_pq(\
        dataset => (SELECT item_id AS id, d0, d1 FROM ivf_pq_vectors), \
        queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
        k => 1, metric => 'sqeuclidean', n_lists => 2, n_probes => 2, pq_dim => 2, pq_bits => 4)";
    let batches = collect(plan_sql(&ctx, sql).await, ctx.task_ctx()).await.expect("IVF-PQ SQL");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let partial = "SELECT query_ordinal, rank, neighbor_id FROM cuvs_ivf_pq(\
        dataset => (SELECT item_id AS id, d0, d1 FROM ivf_pq_vectors), \
        queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
        k => 32, metric => 'sqeuclidean', n_lists => 2, n_probes => 1, pq_dim => 2, pq_bits => 4)";
    let batches = collect(plan_sql(&ctx, partial).await, ctx.task_ctx()).await.expect("IVF-PQ sentinel omission");
    let returned = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
    assert!((1..32).contains(&returned), "one probed list has fewer than 32 dataset rows, got {returned}");
    let cosine = "SELECT neighbor_id, distance FROM cuvs_ivf_pq(\
        dataset => (SELECT item_id AS id, d0, d1 FROM ivf_pq_vectors), \
        queries => (SELECT item_id AS id, d0, d1 FROM ivf_pq_vectors WHERE item_id = 1), \
        k => 1, metric => 'cosine', n_lists => 2, n_probes => 2, pq_dim => 2, pq_bits => 4)";
    let cosine = collect(plan_sql(&ctx, cosine).await, ctx.task_ctx()).await.expect("IVF-PQ cosine SQL");
    assert_eq!(cosine.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let row = &cosine[0];
    let distance = row.column(1).as_any().downcast_ref::<Float32Array>().unwrap().value(0);
    assert!((0.0..=2.0).contains(&distance), "cosine distance must be nonnegative, got {distance}");
    // Four rows cannot train the 16 entries of the smallest, 4-bit, codebook.
    let undertrained = "SELECT neighbor_id FROM cuvs_ivf_pq(\
        dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
        queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
        k => 1, metric => 'sqeuclidean', n_lists => 2, n_probes => 2, pq_dim => 2, pq_bits => 4)";
    let error = collect(plan_sql(&ctx, undertrained).await, ctx.task_ctx())
        .await
        .expect_err("IVF-PQ codebook training needs as many training rows as codebook entries");
    let typed = error.find_algeon_error().unwrap_or_else(|| panic!("typed error expected: {error:?}"));
    assert_eq!(typed.code(), ErrorCode::RapidsInvalidInput, "{error}");
    close_cuvs_test_backend(backend, ctx);
}

async fn pairwise_and_top_k_sql_produce_ranked_device_results() {
    let (backend, ctx) = cuvs_bounded_context();
    register_tables(&ctx);
    let pairwise = plan_sql(
        &ctx,
        "SELECT x_id, y_id, distance FROM cuvs_pairwise_distance(\
             x => (SELECT item_id AS id, d0, d1 FROM dataset_vectors WHERE item_id = 1), \
             y => (SELECT item_id AS id, d0, d1 FROM dataset_vectors WHERE item_id = 2), \
             metric => 'sqeuclidean')",
    )
    .await;
    let batches = collect(pairwise, ctx.task_ctx()).await.expect("pairwise SQL");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let batch = &batches[0];
    assert_eq!(batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0), 1);
    assert_eq!(batch.column(1).as_any().downcast_ref::<Int64Array>().unwrap().value(0), 2);
    assert!((batch.column(2).as_any().downcast_ref::<Float32Array>().unwrap().value(0) - 8.0).abs() < 1e-4);

    let top_k = plan_sql(
        &ctx,
        "SELECT id, rank, position, value FROM cuvs_top_k(\
             input => (SELECT item_id AS id, d0, d1 FROM dataset_vectors WHERE item_id = 1), \
             k => 2, select => 'max') ORDER BY rank",
    )
    .await;
    let batches = collect(top_k, ctx.task_ctx()).await.expect("Top-K SQL");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    let batch = &batches[0];
    assert_eq!(batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(), &[1, 1]);
    assert_eq!(batch.column(1).as_any().downcast_ref::<UInt32Array>().unwrap().values().as_ref(), &[1, 2]);
    assert_eq!(batch.column(2).as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(), &[0, 1]);
    assert_eq!(batch.column(3).as_any().downcast_ref::<Float32Array>().unwrap().values().as_ref(), &[2.0, 0.0]);
    close_cuvs_test_backend(backend, ctx);
}

async fn pairwise_and_top_k_preserve_empty_schemas_and_order_ties_by_position() {
    let (backend, ctx) = cuvs_bounded_context();
    register_tables(&ctx);
    let schema = wide_vector_schema("item_id");
    let empty = wide_vector_batch(Arc::clone(&schema), "item_id", &[], &[], &[]);
    ctx.register_table("empty_vectors", Arc::new(MemTable::try_new(schema, vec![vec![empty]]).unwrap())).unwrap();
    for sql in [
        "SELECT * FROM cuvs_pairwise_distance(x => (SELECT item_id AS id, d0, d1 FROM empty_vectors), y => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), metric => 'sqeuclidean')",
        "SELECT * FROM cuvs_pairwise_distance(x => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), y => (SELECT item_id AS id, d0, d1 FROM empty_vectors), metric => 'sqeuclidean')",
        "SELECT * FROM cuvs_top_k(input => (SELECT item_id AS id, d0, d1 FROM empty_vectors), k => 1, select => 'min')",
    ] {
        let plan = plan_sql(&ctx, sql).await;
        assert_eq!(plan.schema().fields().len(), 5);
        let batches = collect(plan, ctx.task_ctx()).await.expect("empty vector result");
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0, "{sql}");
    }
    let tie_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d0", DataType::Float32, false),
        Field::new("d1", DataType::Float32, false),
        Field::new("d2", DataType::Float32, false),
        Field::new("d3", DataType::Float32, false),
    ]));
    let tie_batch = RecordBatch::try_new(
        Arc::clone(&tie_schema),
        vec![
            Arc::new(Int64Array::from(vec![42_i64])) as ArrayRef,
            Arc::new(Float32Array::from(vec![1.0_f32])) as ArrayRef,
            Arc::new(Float32Array::from(vec![2.0_f32])) as ArrayRef,
            Arc::new(Float32Array::from(vec![1.0_f32])) as ArrayRef,
            Arc::new(Float32Array::from(vec![3.0_f32])) as ArrayRef,
        ],
    )
    .unwrap();
    ctx.register_table("tie_vectors", Arc::new(MemTable::try_new(tie_schema, vec![vec![tie_batch]]).unwrap())).unwrap();
    let plan = plan_sql(&ctx,
        "SELECT position, value FROM cuvs_top_k(input => (SELECT id, d0, d1, d2, d3 FROM tie_vectors), k => 4, select => 'min') ORDER BY rank"
    ).await;
    let batches = collect(plan, ctx.task_ctx()).await.expect("tie ordering");
    let batch = &batches[0];
    assert_eq!(batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(), &[0, 2, 1, 3]);
    assert_eq!(
        batch.column(1).as_any().downcast_ref::<Float32Array>().unwrap().values().as_ref(),
        &[1.0, 1.0, 2.0, 3.0]
    );
    close_cuvs_test_backend(backend, ctx);
}

async fn top_k_rejects_k_above_evaluated_list_dimension() {
    let (backend, ctx) = cuvs_bounded_context();
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("vector", DataType::List(Arc::clone(&item)), false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![7_i64])) as ArrayRef,
            Arc::new(uniform_list_f32_array(item, &[1.0, 2.0], 2)) as ArrayRef,
        ],
    )
    .unwrap();
    ctx.register_table("list_top_k", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    let plan = plan_sql(
        &ctx,
        "SELECT * FROM cuvs_top_k(input => (SELECT id, vector FROM list_top_k), k => 3, select => 'min')",
    )
    .await;
    let error = collect(plan, ctx.task_ctx()).await.expect_err("evaluated list dimension must bound k");
    assert_eq!(error.find_algeon_error().and_then(|error| error.fact_value("reason")), Some("k_exceeds_dimension"));
    close_cuvs_test_backend(backend, ctx);
}

/// Dataset or query relations whose fields are nullable by schema but hold no
/// null value: nullable-typed wide columns, lists built in SQL, which
/// DataFusion computes on the CPU with always-nullable fields, and stored
/// columns that carry a validity mask without a null (`masked_*` tables).
const NULLABLE_TYPED_DATASETS: [&str; 5] = [
    "SELECT CASE WHEN item_id < 0 THEN NULL ELSE item_id END AS id, \
            CASE WHEN item_id < 0 THEN NULL ELSE d0 END AS d0, CASE WHEN item_id < 0 THEN NULL ELSE d1 END AS d1 \
     FROM dataset_vectors",
    "SELECT item_id AS id, make_array(d0, d1) AS vector FROM dataset_vectors",
    "SELECT CASE WHEN item_id < 0 THEN NULL ELSE item_id END AS id, \
            CASE WHEN item_id < 0 THEN NULL ELSE make_array(d0, d1) END AS vector FROM dataset_vectors",
    "SELECT item_id AS id, d0, d1 FROM masked_vectors",
    "SELECT item_id AS id, vector FROM masked_list_vectors",
];

/// Lists aggregated per entity with `ARRAY_AGG`: group order is unspecified,
/// so the result is compared without distance ties.
const ARRAY_AGG_DATASET: &str = "SELECT id, array_agg(v ORDER BY k) AS vector FROM (\
         SELECT item_id AS id, 0 AS k, d0 AS v FROM dataset_vectors \
         UNION ALL SELECT item_id AS id, 1 AS k, d1 AS v FROM dataset_vectors) GROUP BY id";

async fn nullable_typed_null_free_relations_match_the_non_null_results() {
    let (backend, ctx) = cuvs_bounded_context();
    register_tables(&ctx);
    register_masked_tables(&ctx);
    let query = |dataset: &str, k: usize| {
        format!(
            "SELECT query_id, neighbor_id, rank, distance FROM cuvs_brute_force_knn(\
                 dataset => ({dataset}), \
                 queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
                 k => {k}, metric => 'sqeuclidean') ORDER BY query_ordinal, rank"
        )
    };
    let non_null = "SELECT item_id AS id, d0, d1 FROM dataset_vectors";
    let oracle = collect(plan_sql(&ctx, &query(non_null, 2)).await, ctx.task_ctx()).await.expect("non-null oracle");
    for dataset in NULLABLE_TYPED_DATASETS {
        let actual = collect(plan_sql(&ctx, &query(dataset, 2)).await, ctx.task_ctx())
            .await
            .unwrap_or_else(|error| panic!("{dataset}: {error}"));
        assert_eq!(format!("{actual:?}"), format!("{oracle:?}"), "{dataset}");
    }
    let oracle = collect(plan_sql(&ctx, &query(non_null, 1)).await, ctx.task_ctx()).await.expect("k = 1 oracle");
    let actual = collect(plan_sql(&ctx, &query(ARRAY_AGG_DATASET, 1)).await, ctx.task_ctx())
        .await
        .expect("ARRAY_AGG list dataset");
    assert_eq!(format!("{actual:?}"), format!("{oracle:?}"));

    let pca = |input: &str| {
        format!("SELECT id, pc_0 FROM cuvs_pca(input => ({input}), n_components => 1) ORDER BY row_ordinal")
    };
    let oracle = collect(plan_sql(&ctx, &pca(non_null)).await, ctx.task_ctx()).await.expect("non-null PCA oracle");
    for input in NULLABLE_TYPED_DATASETS {
        let actual = collect(plan_sql(&ctx, &pca(input)).await, ctx.task_ctx())
            .await
            .unwrap_or_else(|error| panic!("{input}: {error}"));
        assert_eq!(format!("{actual:?}"), format!("{oracle:?}"), "{input}");
    }
    close_cuvs_test_backend(backend, ctx);
}

async fn null_ids_features_and_list_values_fail_naming_the_function_role_and_column() {
    let (backend, ctx) = cuvs_bounded_context();
    register_tables(&ctx);
    let cases = [
        (
            "cuvs_brute_force_knn",
            "dataset",
            "id",
            "null_id_value",
            "SELECT CASE WHEN item_id = 2 THEN NULL ELSE item_id END AS id, d0, d1 FROM dataset_vectors",
        ),
        (
            "cuvs_brute_force_knn",
            "dataset",
            "d1",
            "null_feature_value",
            "SELECT item_id AS id, d0, CASE WHEN item_id = 2 THEN NULL ELSE d1 END AS d1 FROM dataset_vectors",
        ),
        (
            "cuvs_brute_force_knn",
            "dataset",
            "vector",
            "null_vector_row",
            "SELECT item_id AS id, CASE WHEN item_id = 2 THEN NULL ELSE make_array(d0, d1) END AS vector \
             FROM dataset_vectors",
        ),
        (
            "cuvs_brute_force_knn",
            "dataset",
            "vector",
            "null_vector_value",
            "SELECT item_id AS id, make_array(d0, CASE WHEN item_id = 2 THEN NULL ELSE d1 END) AS vector \
             FROM dataset_vectors",
        ),
    ];
    for (function, role, column, reason, relation) in cases {
        let sql = format!(
            "SELECT * FROM {function}(\
                 dataset => ({relation}), \
                 queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
                 k => 1, metric => 'sqeuclidean')"
        );
        let error = collect(plan_sql(&ctx, &sql).await, ctx.task_ctx()).await.expect_err(&sql);
        assert_rejected_input_error(&error, function, role, column, reason);
    }
    // PCA packs through the shared dense-relation path rather than the zero-copy tensor path.
    for (column, reason, relation) in [
        (
            "d0",
            "null_feature_value",
            "SELECT item_id AS id, CASE WHEN item_id = 2 THEN NULL ELSE d0 END AS d0, d1 FROM dataset_vectors",
        ),
        (
            "vector",
            "null_vector_value",
            "SELECT item_id AS id, make_array(d0, CASE WHEN item_id = 2 THEN NULL ELSE d1 END) AS vector \
             FROM dataset_vectors",
        ),
    ] {
        let sql = format!("SELECT * FROM cuvs_pca(input => ({relation}), n_components => 1)");
        let error = collect(plan_sql(&ctx, &sql).await, ctx.task_ctx()).await.expect_err(&sql);
        assert_rejected_input_error(&error, "cuvs_pca", "input", column, reason);
    }
    close_cuvs_test_backend(backend, ctx);
}

/// The filter leaves 36 rows, which only execution can count. Without `n_probes`
/// the IVF functions probe both of their two lists.
async fn knn_functions_return_every_row_of_a_dataset_smaller_than_k() {
    let (backend, ctx) = cuvs_bounded_context();
    register_tables(&ctx);
    let rows = 40;
    let schema = wide_vector_schema("id");
    let ids = (0..rows).collect::<Vec<i64>>();
    let d0 = ids.iter().map(|id| *id as f32 * 0.5).collect::<Vec<_>>();
    let d1 = ids.iter().map(|id| (id % 7) as f32).collect::<Vec<_>>();
    let batch = wide_vector_batch(Arc::clone(&schema), "id", &ids, &d0, &d1);
    ctx.register_table("points", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    for (function, options) in [
        ("cuvs_brute_force_knn", ""),
        ("cuvs_ivf_flat", ", n_lists => 2"),
        ("cuvs_ivf_pq", ", n_lists => 2, pq_dim => 2, pq_bits => 4"),
        ("cuvs_cagra", ", graph_degree => 8, intermediate_graph_degree => 16, build_algo => 'nn_descent'"),
    ] {
        let sql = format!(
            "SELECT neighbor_id, rank FROM {function}(\
                 dataset => (SELECT id, d0, d1 FROM points WHERE id < 36), \
                 queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
                 k => 60, metric => 'sqeuclidean'{options}) ORDER BY neighbor_id"
        );
        let batches = collect(plan_sql(&ctx, &sql).await, ctx.task_ctx())
            .await
            .unwrap_or_else(|error| panic!("{function}: {error}"));
        let neighbors = batches
            .iter()
            .flat_map(|batch| batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().to_vec())
            .collect::<Vec<_>>();
        assert_eq!(neighbors, (0..36).collect::<Vec<_>>(), "{function}");
    }
    close_cuvs_test_backend(backend, ctx);
}

async fn non_finite_values_fail_naming_the_function_role_and_column() {
    let (backend, ctx) = cuvs_bounded_context();
    register_tables(&ctx);
    let dataset = "SELECT item_id AS id, d0, d1 FROM dataset_vectors";
    let queries = "SELECT query_id AS id, d0, d1 FROM query_vectors";
    for (role, column, reason, dataset, queries) in [
        (
            "dataset",
            "d1",
            "non_finite_feature_value",
            "SELECT item_id AS id, d0, CASE WHEN item_id = 2 THEN CAST('NaN' AS REAL) ELSE d1 END AS d1 \
             FROM dataset_vectors",
            queries,
        ),
        (
            "queries",
            "d0",
            "non_finite_feature_value",
            dataset,
            "SELECT query_id AS id, CASE WHEN query_id = 99 THEN CAST('Infinity' AS REAL) ELSE d0 END AS d0, d1 \
             FROM query_vectors",
        ),
        (
            "queries",
            "vector",
            "non_finite_vector_value",
            dataset,
            "SELECT query_id AS id, \
                 make_array(d0, CASE WHEN query_id = 99 THEN CAST('NaN' AS REAL) ELSE d1 END) AS vector \
             FROM query_vectors",
        ),
    ] {
        let sql = format!(
            "SELECT * FROM cuvs_brute_force_knn(\
                 dataset => ({dataset}), queries => ({queries}), k => 1, metric => 'sqeuclidean')"
        );
        let error = collect(plan_sql(&ctx, &sql).await, ctx.task_ctx()).await.expect_err(&sql);
        assert_rejected_input_error(&error, "cuvs_brute_force_knn", role, column, reason);
    }
    close_cuvs_test_backend(backend, ctx);
}

/// The `dataset_vectors` rows with nullable fields whose arrays carry an
/// all-valid null buffer: a mask is present, no value is null.
fn register_masked_tables(ctx: &SessionContext) {
    let valid = |len: usize| Some(NullBuffer::new_valid(len));
    let ids = Int64Array::new(vec![0_i64, 1, 2, 3].into(), valid(4));
    let d0 = Float32Array::new(vec![0.0_f32, 2.0, 0.0, 3.0].into(), valid(4));
    let d1 = Float32Array::new(vec![0.0_f32, 0.0, 2.0, 3.0].into(), valid(4));
    let schema = Arc::new(Schema::new(vec![
        Field::new("item_id", DataType::Int64, true),
        Field::new("d0", DataType::Float32, true),
        Field::new("d1", DataType::Float32, true),
    ]));
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids.clone()) as ArrayRef, Arc::new(d0), Arc::new(d1)])
            .expect("masked wide fixture");
    ctx.register_table("masked_vectors", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();

    let item = Arc::new(Field::new("item", DataType::Float32, true));
    let values = Float32Array::new(vec![0.0_f32, 0.0, 2.0, 0.0, 0.0, 2.0, 3.0, 3.0].into(), valid(8));
    let vectors = ListArray::new(
        Arc::clone(&item),
        OffsetBuffer::new(vec![0_i32, 2, 4, 6, 8].into()),
        Arc::new(values),
        valid(4),
    );
    let schema = Arc::new(Schema::new(vec![
        Field::new("item_id", DataType::Int64, true),
        Field::new("vector", DataType::List(item), true),
    ]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids) as ArrayRef, Arc::new(vectors)])
        .expect("masked list fixture");
    ctx.register_table("masked_list_vectors", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
}

fn assert_rejected_input_error(error: &DataFusionError, function: &str, role: &str, column: &str, reason: &str) {
    let typed = error.find_algeon_error().unwrap_or_else(|| panic!("typed error expected: {error:?}"));
    assert_eq!(typed.code(), ErrorCode::RapidsInvalidInput, "{error}");
    assert!(typed.message().contains(function), "{}", typed.message());
    assert_eq!(typed.fact_value("relation_role"), Some(role), "{error}");
    assert_eq!(typed.fact_value("reason"), Some(reason), "{error}");
    let detail = typed.client_detail().expect("the rejected column travels as client detail");
    assert_eq!(detail.value("column").as_deref(), Some(column), "{error}");
}

#[tokio::test]
async fn functions_only_keeps_native_supported_sql_on_cpu_without_gpu_activity() {
    let backend = cuvs_test_backend_with_mode(GpuExecutionMode::FunctionsOnly);
    let state = backend
        .install_on(SessionStateBuilder::new_with_default_features())
        .expect("install functions-only backend")
        .try_with_cuvs_sql()
        .expect("install cuVS SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);
    register_tables(&ctx);

    let plan = ctx
        .sql("SELECT SUM(item_id) AS total FROM dataset_vectors")
        .await
        .expect("plan ordinary SQL")
        .create_physical_plan()
        .await
        .expect("physical ordinary SQL plan");
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    assert!(rendered.contains("AggregateExec"), "ordinary SQL must remain in DataFusion:\n{rendered}");
    assert!(!rendered.contains("AlgeonNative"), "ordinary SQL must not be rewritten in functions-only:\n{rendered}");

    reset_arrow_host_interop_observation_for_test();
    let batches = collect(plan, ctx.task_ctx()).await.expect("ordinary CPU SQL executes");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    assert_eq!(arrow_host_import_call_count_for_test(), 0);
    assert_eq!(arrow_host_export_call_count_for_test(), 0);
    let admission = backend.diagnostics().expect("post-query admission snapshot").admission;
    assert_eq!(admission.active_queries, 0);
    let device = backend.metrics_snapshot().device(0).expect("device metrics");
    assert_eq!(device.admission.active_attempts, 0);
    assert_eq!(device.admission.live_grant_bytes, 0);
    close_cuvs_test_backend(backend, ctx);
}

#[cfg(feature = "cugraph")]
async fn functions_only_executes_cugraph_through_cpu_join_into_cuvs_under_one_admission() {
    let backend = cuvs_test_backend_with_mode(GpuExecutionMode::FunctionsOnly);
    let state = backend
        .install_on(SessionStateBuilder::new_with_default_features())
        .expect("install backend")
        .try_with_cugraph_sql(CugraphSqlConfig::default())
        .expect("install cuGraph SQL")
        .try_with_cuvs_sql()
        .expect("install cuGraph and cuVS SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);

    register_tables(&ctx);
    let sql = String::from(
        "WITH candidates AS (\
             SELECT e.item_id, e.d0, e.d1 \
             FROM cugraph_force_atlas2(\
                 edges => (SELECT src, dst, weight FROM edges),\
                 max_iterations => 5, seed => 42\
             ) AS g \
             JOIN dataset_vectors AS e ON e.item_id = g.vertex \
             WHERE g.x IS NOT NULL\
         ) \
         SELECT * FROM cuvs_brute_force_knn(\
             dataset => (SELECT item_id AS id, d0, d1 FROM candidates), \
             queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
             k => 1, metric => 'euclidean')",
    );

    let plan = ctx
        .sql(&sql)
        .await
        .expect("plan combined cuGraph/cuVS SQL")
        .create_physical_plan()
        .await
        .expect("physical plan");
    find_cuvs_exec(plan.as_ref()).expect("CuvsAlgoExec");
    let rendered_plan = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        rendered_plan.contains("CugraphAlgoExec: algorithm=ForceAtlas2"),
        "the cuVS relation must retain its planned cuGraph producer:\n{rendered_plan}"
    );
    assert!(
        rendered_plan.contains("HashJoinExec"),
        "the SQL join must remain a DataFusion CPU operator:\n{rendered_plan}"
    );
    assert!(
        !rendered_plan.contains("AlgeonNativeComposedExec:"),
        "functions-only must not absorb ordinary relational SQL into a native consumer:\n{rendered_plan}"
    );

    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.expect("GPU -> CPU -> GPU composition must execute");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&recursive_plan_metrics(plan.as_ref()));
    assert!(metrics.admission_sequence.is_some(), "both GPU functions must retain one admission sequence");
    assert_eq!(metrics.graph_runtime_rows.len(), 1, "the graph occurrence must execute exactly once");
    // The internal attempt publishes its report after GPU cleanup, which can
    // finish after the result stream ends.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut reports = backend.take_abandoned_attempt_reports(8);
    while reports.is_empty() && std::time::Instant::now() < deadline {
        sleep(Duration::from_millis(5)).await;
        reports = backend.take_abandoned_attempt_reports(8);
    }
    assert_eq!(reports.len(), 1, "a plain collect of the mixed plan runs as one internal attempt");
    assert!(matches!(reports[0].outcome, AttemptOutcome::Succeeded));
    assert!(reports[0].admission.is_some(), "both native fragments execute under the attempt's one grant");
    close_cuvs_test_backend(backend, ctx);
}

#[cfg(feature = "cugraph")]
async fn assert_shared_cugraph_cte_lineage_to_two_cuvs_consumers(mode: GpuExecutionMode) {
    let backend = cuvs_test_backend_with_mode(mode);
    let state = backend
        .install_on(SessionStateBuilder::new_with_default_features())
        .expect("install backend")
        .try_with_cugraph_sql(CugraphSqlConfig::default())
        .expect("install cuGraph SQL")
        .try_with_cuvs_sql()
        .expect("install cuGraph and cuVS SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);
    register_tables(&ctx);
    let sql = String::from(
        "WITH graph_result AS (\
             SELECT vertex, x, y FROM cugraph_force_atlas2(\
                 edges => (SELECT src, dst, weight FROM edges),\
                 max_iterations => 5, seed => 42\
             )\
         ), left_queries AS (\
             SELECT d.item_id AS query_id, d.d0, d.d1 \
             FROM graph_result g JOIN dataset_vectors d ON d.item_id = g.vertex \
             WHERE g.x IS NOT NULL\
         ), right_queries AS (\
             SELECT d.item_id AS query_id, d.d0, d.d1 \
             FROM graph_result g JOIN dataset_vectors d ON d.item_id = g.vertex \
             WHERE g.y IS NOT NULL\
         ), left_knn AS (\
             SELECT query_id, neighbor_id FROM cuvs_brute_force_knn(\
                 dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
                 queries => (SELECT query_id AS id, d0, d1 FROM left_queries), \
                 k => 1, metric => 'euclidean')\
         ), right_knn AS (\
             SELECT query_id, neighbor_id FROM cuvs_brute_force_knn(\
                 dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
                 queries => (SELECT query_id AS id, d0, d1 FROM right_queries), \
                 k => 1, metric => 'euclidean')\
         ) \
         SELECT query_id, neighbor_id FROM left_knn \
         UNION ALL \
         SELECT query_id, neighbor_id FROM right_knn",
    );
    let plan = ctx.sql(&sql).await.unwrap().create_physical_plan().await.unwrap();
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    assert_eq!(rendered.matches("CugraphAlgoExec: algorithm=ForceAtlas2").count(), 2, "{rendered}");
    assert_eq!(rendered.matches("CuvsAlgoExec").count(), 2, "{rendered}");

    let batches = collect(Arc::clone(&plan), ctx.task_ctx())
        .await
        .expect("both shared-producer branches must satisfy their own downstream occurrence");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 8);
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&recursive_plan_metrics(plan.as_ref()));
    assert_eq!(metrics.graph_runtime_rows.len(), 1, "both references of the ForceAtlas2 CTE read one evaluation");
    close_cuvs_test_backend(backend, ctx);
}

#[cfg(feature = "cugraph")]
async fn functions_only_binds_shared_cugraph_cte_lineage_to_two_cuvs_consumers() {
    assert_shared_cugraph_cte_lineage_to_two_cuvs_consumers(GpuExecutionMode::FunctionsOnly).await;
}

#[cfg(feature = "cugraph")]
async fn native_preferred_binds_nested_host_lineage_inside_composed_consumers() {
    assert_shared_cugraph_cte_lineage_to_two_cuvs_consumers(GpuExecutionMode::NativePreferred).await;
}

async fn functions_only_executes_cuvs_through_cpu_limit_into_cuvs() {
    let (backend, ctx) = cuvs_bounded_context_with_mode(GpuExecutionMode::FunctionsOnly);
    register_tables(&ctx);
    let sql = String::from(
        "WITH first_neighbors AS (\
             SELECT neighbor_id \
             FROM cuvs_brute_force_knn(\
                 dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
                 queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
                 k => 1, metric => 'euclidean') \
             LIMIT 1\
         ), second_queries AS (\
             SELECT d.item_id AS query_id, d.d0, d.d1 \
             FROM first_neighbors n \
             JOIN dataset_vectors d ON d.item_id = n.neighbor_id\
         ) \
         SELECT * FROM cuvs_brute_force_knn(\
             dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
             queries => (SELECT query_id AS id, d0, d1 FROM second_queries), \
             k => 1, metric => 'euclidean')",
    );
    let plan = ctx.sql(&sql).await.unwrap().create_physical_plan().await.unwrap();
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    assert_eq!(
        rendered.matches("CuvsAlgoExec").count(),
        2,
        "both cuVS function occurrences must remain explicit:\n{rendered}"
    );
    assert!(
        rendered.contains("GlobalLimitExec") || rendered.contains("LocalLimitExec"),
        "the intermediate LIMIT must remain a DataFusion CPU boundary:\n{rendered}"
    );

    let batches = collect(plan, ctx.task_ctx())
        .await
        .expect("a CPU LIMIT may stop the first host cursor before EOF and still feed the second cuVS occurrence");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    close_cuvs_test_backend(backend, ctx);
}

#[cfg(feature = "cugraph")]
async fn functions_only_executes_two_gpu_branches_through_a_cpu_join_under_one_admission() {
    let backend = cuvs_test_backend_with_mode(GpuExecutionMode::FunctionsOnly);
    let state = backend
        .install_on(SessionStateBuilder::new_with_default_features())
        .expect("install backend")
        .try_with_cugraph_sql(CugraphSqlConfig::default())
        .expect("install cuGraph SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);
    register_tables(&ctx);

    let sql = "WITH left_layout AS (\
                   SELECT vertex, x FROM cugraph_force_atlas2(\
                       edges => (SELECT src, dst, weight FROM edges), max_iterations => 5, seed => 42)\
               ), right_layout AS (\
                   SELECT vertex, y FROM cugraph_force_atlas2(\
                       edges => (SELECT src, dst, weight FROM edges), max_iterations => 5, seed => 43)\
               ) \
               SELECT l.vertex, l.x, r.y \
               FROM left_layout l JOIN right_layout r ON l.vertex = r.vertex \
               ORDER BY l.vertex";
    let plan = ctx.sql(sql).await.unwrap().create_physical_plan().await.unwrap();
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    assert!(rendered.contains("HashJoinExec"), "the branch join must remain on DataFusion CPU:\n{rendered}");

    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.expect("two GPU branches must execute");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 4);
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&recursive_plan_metrics(plan.as_ref()));
    assert!(metrics.admission_sequence.is_some());
    assert_eq!(metrics.graph_runtime_rows.len(), 2, "each graph occurrence must execute once");
    close_cuvs_test_backend(backend, ctx);
}

#[cfg(feature = "cugraph")]
#[tokio::test]
async fn functions_only_stream_drop_releases_admission_and_the_plan_can_run_again() {
    let backend = cuvs_test_backend_with_mode(GpuExecutionMode::FunctionsOnly);
    let state = backend
        .install_on(SessionStateBuilder::new_with_default_features())
        .expect("install backend")
        .try_with_cuvs_sql()
        .expect("install cuVS SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);
    register_tables(&ctx);
    let sql = String::from(
        "SELECT * FROM cuvs_brute_force_knn(\
             dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
             queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
             k => 1, metric => 'euclidean')",
    );
    let plan = ctx.sql(&sql).await.unwrap().create_physical_plan().await.unwrap();

    let mut stream = execute_stream(Arc::clone(&plan), ctx.task_ctx()).unwrap();
    assert!(stream.next().await.transpose().unwrap().is_some());
    drop(stream);
    timeout(Duration::from_secs(5), async {
        while backend.diagnostics().unwrap().admission.active_queries != 0 {
            yield_now().await;
        }
    })
    .await
    .expect("dropping the stream must release query admission");
    assert_eq!(backend.diagnostics().unwrap().admission.active_queries, 0);

    let batches =
        collect(plan, ctx.task_ctx()).await.expect("the same physical plan must start a fresh invocation round");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    timeout(Duration::from_secs(5), async {
        while backend.diagnostics().unwrap().admission.active_queries != 0 {
            yield_now().await;
        }
    })
    .await
    .expect("completed reuse must release query admission");
    assert_eq!(backend.diagnostics().unwrap().admission.active_queries, 0);
    close_cuvs_test_backend(backend, ctx);
}

async fn cuvs_sql_executes_uniform_list_float32_vectors_with_bounded_memory() {
    let (backend, ctx) = cuvs_bounded_context();
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let dataset_schema = Arc::new(Schema::new(vec![
        Field::new("item_id", DataType::Int64, false),
        Field::new("embedding", DataType::List(Arc::clone(&item)), false),
    ]));
    let dataset = RecordBatch::try_new(
        Arc::clone(&dataset_schema),
        vec![
            Arc::new(Int64Array::from(vec![10_i64, 20])) as ArrayRef,
            Arc::new(uniform_list_f32_array(Arc::clone(&item), &[0.0, 0.0, 3.0, 3.0], 2)) as ArrayRef,
        ],
    )
    .expect("List<Float32> dataset fixture");
    ctx.register_table(
        "list_dataset_vectors",
        Arc::new(MemTable::try_new(dataset_schema, vec![vec![dataset]]).expect("List dataset table")),
    )
    .expect("register List dataset");

    let query_item = Arc::new(Field::new("item", DataType::Float32, false));
    let query_schema = Arc::new(Schema::new(vec![
        Field::new("query_id", DataType::Int64, false),
        Field::new("embedding", DataType::List(Arc::clone(&query_item)), false),
    ]));
    let queries = RecordBatch::try_new(
        Arc::clone(&query_schema),
        vec![
            Arc::new(Int64Array::from(vec![99_i64])) as ArrayRef,
            Arc::new(uniform_list_f32_array(query_item, &[0.0, 0.0], 2)) as ArrayRef,
        ],
    )
    .expect("List<Float32> query fixture");
    ctx.register_table(
        "list_query_vectors",
        Arc::new(MemTable::try_new(query_schema, vec![vec![queries]]).expect("List query table")),
    )
    .expect("register List queries");

    let sql = String::from(
        "SELECT query_id, neighbor_id, rank \
         FROM cuvs_brute_force_knn(\
             dataset => (SELECT item_id AS id, embedding AS vector FROM list_dataset_vectors), \
             queries => (SELECT query_id AS id, embedding AS vector FROM list_query_vectors), \
             k => 1, metric => 'sqeuclidean')",
    );
    let plan = ctx
        .sql(&sql)
        .await
        .expect("plan List<Float32> cuVS SQL")
        .create_physical_plan()
        .await
        .expect("physical List plan");
    find_cuvs_exec(plan.as_ref()).expect("List<Float32> inputs must plan a CuvsAlgoExec");
    assert_eq!(plan.schema().field(0).name(), "query_id");
    assert_eq!(plan.schema().field(1).name(), "neighbor_id");
    assert_eq!(plan.schema().field(2).name(), "rank");
    assert_cuvs_results(plan, &ctx).await;
    close_cuvs_test_backend(backend, ctx);
}

async fn cuvs_sql_executes_multi_partition_input_and_relational_operators_with_bounded_memory() {
    let (backend, ctx) = cuvs_bounded_context();
    let dataset_schema = wide_vector_schema("item_id");
    let first_partition = wide_vector_batch(Arc::clone(&dataset_schema), "item_id", &[1], &[0.0], &[0.0]);
    let second_partition = wide_vector_batch(Arc::clone(&dataset_schema), "item_id", &[2], &[5.0], &[5.0]);
    ctx.register_table(
        "partitioned_dataset_vectors",
        Arc::new(
            MemTable::try_new(dataset_schema, vec![vec![first_partition], vec![second_partition]])
                .expect("multi-partition dataset table"),
        ),
    )
    .expect("register multi-partition dataset");

    let query_schema = wide_vector_schema("query_id");
    let queries = wide_vector_batch(Arc::clone(&query_schema), "query_id", &[11, 12], &[0.0, 5.0], &[0.0, 5.0]);
    ctx.register_table(
        "partitioned_query_vectors",
        Arc::new(MemTable::try_new(query_schema, vec![vec![queries]]).expect("query table")),
    )
    .expect("register queries");

    let labels_schema = Arc::new(Schema::new(vec![
        Field::new("item_id", DataType::Int64, false),
        Field::new("label", DataType::Utf8, false),
    ]));
    let labels = RecordBatch::try_new(
        Arc::clone(&labels_schema),
        vec![
            Arc::new(Int64Array::from(vec![1_i64, 2])) as ArrayRef,
            Arc::new(StringArray::from(vec!["nearest-one", "nearest-two"])) as ArrayRef,
        ],
    )
    .expect("labels fixture");
    ctx.register_table("labels", Arc::new(MemTable::try_new(labels_schema, vec![vec![labels]]).expect("labels table")))
        .expect("register labels");

    let plan = plan_sql(
        &ctx,
        "SELECT knn.query_id, labels.label \
             FROM (\
                 SELECT * FROM cuvs_brute_force_knn(\
                     dataset => (SELECT item_id AS id, d0, d1 FROM partitioned_dataset_vectors), \
                     queries => (SELECT query_id AS id, d0, d1 FROM partitioned_query_vectors), \
                     k => 1, metric => 'euclidean')\
                 WHERE rank = 1\
             ) AS knn \
             JOIN labels ON knn.neighbor_id = labels.item_id \
             WHERE knn.neighbor_id = 1 \
             ORDER BY knn.query_id \
             LIMIT 1",
    )
    .await;
    find_cuvs_exec(plan.as_ref()).expect("relational composition must retain CuvsAlgoExec");
    assert_eq!(plan.schema().field(0).name(), "query_id");
    assert_eq!(plan.schema().field(1).name(), "label");
    assert_cuvs_results(plan, &ctx).await;
    close_cuvs_test_backend(backend, ctx);
}

async fn row_ordinal_follows_the_input_order_by_across_partitions() {
    for (mode, planned_input) in [
        (GpuExecutionMode::NativePreferred, "AlgeonNativeGpuProducerExec"),
        (GpuExecutionMode::FunctionsOnly, "SortPreservingMergeExec"),
    ] {
        let (backend, ctx) = cuvs_bounded_context_with_mode(mode);
        let schema = wide_vector_schema("item_id");
        let partitions = [[5_i64, 3], [9, 1], [7, 2]]
            .into_iter()
            .map(|ids| {
                let values = ids.map(|id| id as f32);
                vec![wide_vector_batch(Arc::clone(&schema), "item_id", &ids, &values, &values)]
            })
            .collect();
        ctx.register_table("scrambled_vectors", Arc::new(MemTable::try_new(schema, partitions).unwrap())).unwrap();
        let plan = plan_sql(
            &ctx,
            "SELECT row_ordinal, id FROM cuvs_top_k(\
                 input => (SELECT item_id AS id, d0, d1 FROM scrambled_vectors ORDER BY id DESC), \
                 k => 1, select => 'max') \
             ORDER BY row_ordinal",
        )
        .await;
        let exec = find_cuvs_exec(plan.as_ref()).expect("ordered input must plan a CuvsAlgoExec");
        assert_eq!(exec.children()[0].name(), planned_input, "{mode:?}");
        let batches = collect(plan, ctx.task_ctx()).await.expect("ordered Top-K SQL");
        let ids = batches
            .iter()
            .flat_map(|batch| batch.column(1).as_any().downcast_ref::<Int64Array>().unwrap().values().to_vec())
            .collect::<Vec<_>>();
        assert_eq!(ids, [9, 7, 5, 3, 2, 1], "{mode:?}");
        close_cuvs_test_backend(backend, ctx);
    }
}

async fn cuvs_sql_executes_parquet_relations_with_bounded_memory() {
    let (backend, ctx) = cuvs_bounded_context_with_mode(GpuExecutionMode::FunctionsOnly);
    let temp_dir = tempfile::tempdir().expect("temporary Parquet directory");
    let dataset_path = temp_dir.path().join("dataset.parquet");
    let dataset_schema = wide_vector_schema("item_id");
    let dataset = wide_vector_batch(Arc::clone(&dataset_schema), "item_id", &[7, 8], &[1.0, 9.0], &[1.0, 9.0]);
    let file = File::create(&dataset_path).expect("create Parquet fixture");
    let mut writer = ArrowWriter::try_new(file, Arc::clone(&dataset_schema), None).expect("create Parquet writer");
    writer.write(&dataset).expect("write Parquet fixture");
    writer.close().expect("finish Parquet fixture");
    ctx.register_parquet(
        "parquet_dataset_vectors",
        dataset_path.to_str().expect("UTF-8 Parquet path"),
        ParquetReadOptions::default(),
    )
    .await
    .expect("register Parquet dataset");

    let query_schema = wide_vector_schema("query_id");
    let queries = wide_vector_batch(Arc::clone(&query_schema), "query_id", &[77], &[1.0], &[1.0]);
    ctx.register_table(
        "parquet_query_vectors",
        Arc::new(MemTable::try_new(query_schema, vec![vec![queries]]).expect("query table")),
    )
    .expect("register queries");

    let plan = plan_sql(
        &ctx,
        "SELECT query_id, neighbor_id \
             FROM cuvs_brute_force_knn(\
                 dataset => (SELECT item_id AS id, d0, d1 FROM parquet_dataset_vectors), \
                 queries => (SELECT query_id AS id, d0, d1 FROM parquet_query_vectors), \
                 k => 1, metric => 'euclidean')",
    )
    .await;
    find_cuvs_exec(plan.as_ref()).expect("Parquet relation must plan a CuvsAlgoExec");
    assert_eq!(plan.schema().field(0).name(), "query_id");
    assert_eq!(plan.schema().field(1).name(), "neighbor_id");
    assert_cuvs_results(plan, &ctx).await;
    close_cuvs_test_backend(backend, ctx);
}

#[test]
fn cuvs_sql_gpu_tests_cases_1() {
    testing::run_named_cases(&[
        ("cuvs_sql_executes_fixed_size_list_float32_parquet_relations_with_bounded_memory", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cuvs_sql_executes_fixed_size_list_float32_parquet_relations_with_bounded_memory())
        }),
        ("cuvs_kmeans_and_pca_execute_over_parquet_with_bounded_memory", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cuvs_kmeans_and_pca_execute_over_parquet_with_bounded_memory())
        }),
        ("int8_fixed_size_list_ivf_flat_matches_self_distance_oracle", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(int8_fixed_size_list_ivf_flat_matches_self_distance_oracle())
        }),
        ("a_disabled_cache_is_reported_and_keeps_the_query_local_index", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(a_disabled_cache_is_reported_and_keeps_the_query_local_index())
        }),
        ("composed_cuvs_attempt_seals_metrics_of_every_native_wrapper", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(composed_cuvs_attempt_seals_metrics_of_every_native_wrapper())
        }),
        ("uint8_wide_ivf_flat_and_float64_pairwise_kmeans_execute", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(uint8_wide_ivf_flat_and_float64_pairwise_kmeans_execute())
        }),
        ("ivf_flat_sql_matches_exact_search_and_omits_missing_neighbors", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(ivf_flat_sql_matches_exact_search_and_omits_missing_neighbors())
        }),
    ]);
}

#[test]
fn cuvs_sql_gpu_tests_cases_2() {
    testing::run_named_cases(&[
        ("ivf_pq_sql_executes_and_omits_missing_neighbors", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(ivf_pq_sql_executes_and_omits_missing_neighbors())
        }),
        ("pairwise_and_top_k_sql_produce_ranked_device_results", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(pairwise_and_top_k_sql_produce_ranked_device_results())
        }),
        ("pairwise_and_top_k_preserve_empty_schemas_and_order_ties_by_position", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(pairwise_and_top_k_preserve_empty_schemas_and_order_ties_by_position())
        }),
        ("top_k_rejects_k_above_evaluated_list_dimension", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(top_k_rejects_k_above_evaluated_list_dimension())
        }),
        ("nullable_typed_null_free_relations_match_the_non_null_results", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(nullable_typed_null_free_relations_match_the_non_null_results())
        }),
        ("knn_functions_return_every_row_of_a_dataset_smaller_than_k", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(knn_functions_return_every_row_of_a_dataset_smaller_than_k())
        }),
        ("non_finite_values_fail_naming_the_function_role_and_column", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(non_finite_values_fail_naming_the_function_role_and_column())
        }),
        ("null_ids_features_and_list_values_fail_naming_the_function_role_and_column", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(null_ids_features_and_list_values_fail_naming_the_function_role_and_column())
        }),
    ]);
}

#[test]
fn cuvs_sql_gpu_tests_cases_3() {
    testing::run_named_cases(&[
        ("functions_only_executes_cuvs_through_cpu_limit_into_cuvs", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(functions_only_executes_cuvs_through_cpu_limit_into_cuvs())
        }),
        ("cagra_sql_executes_with_admitted_pool_coverage", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cagra_sql_executes_with_admitted_pool_coverage())
        }),
        ("cuvs_sql_executes_uniform_list_float32_vectors_with_bounded_memory", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cuvs_sql_executes_uniform_list_float32_vectors_with_bounded_memory())
        }),
        ("cuvs_sql_executes_multi_partition_input_and_relational_operators_with_bounded_memory", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cuvs_sql_executes_multi_partition_input_and_relational_operators_with_bounded_memory())
        }),
        ("row_ordinal_follows_the_input_order_by_across_partitions", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(row_ordinal_follows_the_input_order_by_across_partitions())
        }),
        ("cuvs_sql_executes_parquet_relations_with_bounded_memory", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cuvs_sql_executes_parquet_relations_with_bounded_memory())
        }),
    ]);
}

async fn cuvs_sql_executes_fixed_size_list_float32_parquet_relations_with_bounded_memory() {
    let (backend, ctx) = cuvs_bounded_context();
    let temp_dir = tempfile::tempdir().expect("temporary Parquet directory");
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let dataset_schema = Arc::new(Schema::new(vec![
        Field::new("item_id", DataType::Int64, false),
        Field::new("embedding", DataType::FixedSizeList(Arc::clone(&item), 2), false),
    ]));
    let dataset = RecordBatch::try_new(
        Arc::clone(&dataset_schema),
        vec![
            Arc::new(Int64Array::from(vec![10_i64, 20])) as ArrayRef,
            Arc::new(fixed_size_list_f32_array(Arc::clone(&item), &[0.0, 0.0, 3.0, 3.0], 2)) as ArrayRef,
        ],
    )
    .expect("FixedSizeList<Float32> Parquet dataset fixture");
    let dataset_path = temp_dir.path().join("fixed_dataset.parquet");
    let file = File::create(&dataset_path).expect("create fixed-size dataset Parquet fixture");
    let mut writer =
        ArrowWriter::try_new(file, Arc::clone(&dataset_schema), None).expect("create fixed-size dataset writer");
    writer.write(&dataset).expect("write fixed-size dataset fixture");
    writer.close().expect("finish fixed-size dataset fixture");
    ctx.register_parquet(
        "fixed_parquet_dataset_vectors",
        dataset_path.to_str().expect("UTF-8 Parquet path"),
        ParquetReadOptions::default(),
    )
    .await
    .expect("register fixed-size dataset Parquet table");

    let query_item = Arc::new(Field::new("item", DataType::Float32, false));
    let query_schema = Arc::new(Schema::new(vec![
        Field::new("query_id", DataType::Int64, false),
        Field::new("embedding", DataType::FixedSizeList(Arc::clone(&query_item), 2), false),
    ]));
    let query = RecordBatch::try_new(
        Arc::clone(&query_schema),
        vec![
            Arc::new(Int64Array::from(vec![99_i64])) as ArrayRef,
            Arc::new(fixed_size_list_f32_array(query_item, &[0.0, 0.0], 2)) as ArrayRef,
        ],
    )
    .expect("FixedSizeList<Float32> Parquet query fixture");
    let query_path = temp_dir.path().join("fixed_query.parquet");
    let file = File::create(&query_path).expect("create fixed-size query Parquet fixture");
    let mut writer =
        ArrowWriter::try_new(file, Arc::clone(&query_schema), None).expect("create fixed-size query writer");
    writer.write(&query).expect("write fixed-size query fixture");
    writer.close().expect("finish fixed-size query fixture");
    ctx.register_parquet(
        "fixed_parquet_query_vectors",
        query_path.to_str().expect("UTF-8 Parquet path"),
        ParquetReadOptions::default(),
    )
    .await
    .expect("register fixed-size query Parquet table");

    let plan = plan_sql(
        &ctx,
        "SELECT query_id, neighbor_id, rank \
             FROM cuvs_brute_force_knn(\
                 dataset => (SELECT item_id AS id, embedding AS vector FROM fixed_parquet_dataset_vectors), \
                 queries => (SELECT query_id AS id, embedding AS vector FROM fixed_parquet_query_vectors), \
                 k => 1, metric => 'sqeuclidean')",
    )
    .await;
    find_cuvs_exec(plan.as_ref()).expect("FixedSizeList<Float32> Parquet inputs must plan a CuvsAlgoExec");
    assert_eq!(plan.schema().field(0).name(), "query_id");
    assert_eq!(plan.schema().field(1).name(), "neighbor_id");
    assert_eq!(plan.schema().field(2).name(), "rank");
    assert_cuvs_results(plan, &ctx).await;
    close_cuvs_test_backend(backend, ctx);
}

async fn cuvs_kmeans_and_pca_execute_over_parquet_with_bounded_memory() {
    let (backend, ctx) = cuvs_bounded_context();
    let temp_dir = tempfile::tempdir().expect("temporary Parquet directory");
    let input_path = temp_dir.path().join("vector_input.parquet");
    let input_schema = wide_vector_schema("item_id");
    let input = wide_vector_batch(
        Arc::clone(&input_schema),
        "item_id",
        &[1, 2, 3, 4],
        &[0.0, 0.2, 10.0, 10.2],
        &[0.0, 0.1, 10.0, 10.1],
    );
    let file = File::create(&input_path).expect("create Parquet fixture");
    let mut writer = ArrowWriter::try_new(file, Arc::clone(&input_schema), None).expect("create Parquet writer");
    writer.write(&input).expect("write Parquet fixture");
    writer.close().expect("finish Parquet fixture");
    ctx.register_parquet(
        "parquet_vector_input",
        input_path.to_str().expect("UTF-8 Parquet path"),
        ParquetReadOptions::default(),
    )
    .await
    .expect("register Parquet vector input");

    let kmeans = plan_sql(
        &ctx,
        "SELECT id, cluster_id \
             FROM cuvs_kmeans(\
                 input => (SELECT item_id AS id, d0, d1 FROM parquet_vector_input), \
                 n_clusters => 2, metric => 'sqeuclidean', init => 'kmeans++') \
             ORDER BY row_ordinal",
    )
    .await;
    find_cuvs_exec(kmeans.as_ref()).expect("K-means Parquet input must plan a CuvsAlgoExec");
    assert_eq!(kmeans.schema().field(0).name(), "id");
    assert_eq!(kmeans.schema().field(1).name(), "cluster_id");
    assert_cuvs_results(kmeans, &ctx).await;

    let pca = plan_sql(
        &ctx,
        "SELECT id, pc_0 \
             FROM cuvs_pca(\
                 input => (SELECT item_id AS id, d0, d1 FROM parquet_vector_input), \
                 n_components => 1) \
             ORDER BY row_ordinal",
    )
    .await;
    find_cuvs_exec(pca.as_ref()).expect("PCA Parquet input must plan a CuvsAlgoExec");
    assert_eq!(pca.schema().field(0).name(), "id");
    assert_eq!(pca.schema().field(1).name(), "pc_0");
    assert_cuvs_results(pca, &ctx).await;
    close_cuvs_test_backend(backend, ctx);
}

async fn composed_cuvs_attempt_seals_metrics_of_every_native_wrapper() {
    let (backend, ctx) = cuvs_bounded_context();
    let temp_dir = tempfile::tempdir().expect("temporary Parquet directory");
    let input_path = temp_dir.path().join("sealed_vector_input.parquet");
    let input_schema = wide_vector_schema("item_id");
    let input = wide_vector_batch(
        Arc::clone(&input_schema),
        "item_id",
        &[1, 2, 3, 4],
        &[0.0, 0.2, 10.0, 10.2],
        &[0.0, 0.1, 10.0, 10.1],
    );
    let file = File::create(&input_path).expect("create Parquet fixture");
    let mut writer = ArrowWriter::try_new(file, Arc::clone(&input_schema), None).expect("create Parquet writer");
    writer.write(&input).expect("write Parquet fixture");
    writer.close().expect("finish Parquet fixture");
    ctx.register_parquet(
        "sealed_vector_input",
        input_path.to_str().expect("UTF-8 Parquet path"),
        ParquetReadOptions::default(),
    )
    .await
    .expect("register Parquet vector input");

    let attempt = backend.begin_attempt(AttemptOptions::default()).expect("begin cuVS attempt");
    let completion = attempt.completion();
    let plan = attempt
        .plan_sql(
            &ctx,
            "SELECT id, cluster_id \
             FROM cuvs_kmeans(\
                 input => (SELECT item_id AS id, d0, d1 FROM sealed_vector_input WHERE item_id > 0), \
                 n_clusters => 2, metric => 'sqeuclidean', init => 'kmeans++')",
        )
        .await
        .expect("plan composed cuVS K-means");
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    assert!(rendered.contains("AlgeonNativeComposedExec:"), "{rendered}");
    assert!(rendered.contains("AlgeonNativeGpuProducerExec:"), "{rendered}");
    let mut stream = attempt.execute_physical_plan(plan, &ctx).expect("execute composed cuVS K-means");
    let mut rows = 0;
    while let Some(batch) = stream.next().await {
        rows += batch.expect("composed cuVS K-means batch").num_rows();
    }
    assert_eq!(rows, 4);
    drop(stream);
    let report = completion.await;
    let admission = report.admission.as_ref().expect("composed cuVS attempt is admitted");
    let execution = attempt.sealed_native_execution_snapshot().expect("sealed native execution snapshot");
    let metrics = &execution.metrics;
    assert_eq!(metrics.device_ordinal, Some(admission.device_ordinal));
    assert_eq!(metrics.query_grant_bytes, Some(usize::try_from(admission.grant_bytes).unwrap()));
    // The GPU producer below the relation function reads Parquet; the composed
    // root only consumes GPU-resident inputs.
    assert_eq!(metrics.parquet_files, 1, "{metrics:?}");
    // One handoff into the relation function and one into the composed root.
    assert_eq!(metrics.gpu_resident_input_handoffs, 2, "{metrics:?}");
    assert_eq!(metrics.device_to_host_materialized_rows, 4, "{metrics:?}");
    assert!(metrics.device_to_host_materialized_bytes > 0, "{metrics:?}");
    assert!(metrics.max_task_observed_peak_bytes.is_some(), "{metrics:?}");
    drop(attempt);
    close_cuvs_test_backend(backend, ctx);
}

/// One kNN query's rows with the index cache outcomes and Parquet files of
/// its attempt.
#[derive(Debug)]
struct KnnRun {
    neighbors: Vec<(i64, i64, f32)>,
    /// `neighbor_ordinal` of each row in `neighbors`.
    ordinals: Vec<u64>,
    /// Rows as `<outcome>` or `bypass(<reason>)`, with the dataset shard as
    /// ` #<index>/<count>` and the rows that a filter keeps as
    /// ` <matching>/<dataset>`.
    outcomes: Vec<String>,
    /// `exact_search` of each index cache row.
    exact_searches: Vec<Option<String>>,
    parquet_files: usize,
}

async fn run_knn(backend: &GpuBackend, ctx: &SessionContext, call: &str) -> KnnRun {
    try_knn(backend, ctx, call, AttemptOptions::default(), || {}).await.expect("kNN rows")
}

/// Runs `call` with a query memory limit of `cap_bytes`.
async fn run_capped_knn(
    backend: &GpuBackend,
    ctx: &SessionContext,
    call: &str,
    cap_bytes: u64,
) -> Result<KnnRun, DataFusionError> {
    try_knn(backend, ctx, call, AttemptOptions::default().with_query_cap_bytes(cap_bytes), || {}).await
}

/// Runs `call` and `after_planning` between its planning and its execution.
async fn try_knn(
    backend: &GpuBackend,
    ctx: &SessionContext,
    call: &str,
    options: AttemptOptions,
    after_planning: impl FnOnce(),
) -> Result<KnnRun, DataFusionError> {
    let (batches, mut run) = attempt_knn(backend, ctx, call, options, after_planning).await;
    for batch in &batches? {
        run.ordinals.extend(batch.column(3).as_any().downcast_ref::<UInt64Array>().expect("UInt64 ordinals").values());
        let queries = batch.column(0).as_any().downcast_ref::<Int64Array>().expect("Int64 query ids");
        let ids = batch.column(1).as_any().downcast_ref::<Int64Array>().expect("Int64 neighbor ids");
        let distances = batch.column(2).as_any().downcast_ref::<Float32Array>().expect("Float32 distances");
        run.neighbors
            .extend((0..batch.num_rows()).map(|row| (queries.value(row), ids.value(row), distances.value(row))));
    }
    Ok(run)
}

/// The index cache outcomes of `call`, which `after_planning` ends by changing
/// a source file after its planning.
async fn run_changed_knn(
    backend: &GpuBackend,
    ctx: &SessionContext,
    call: &str,
    after_planning: impl FnOnce(),
) -> Vec<String> {
    let (batches, run) = attempt_knn(backend, ctx, call, AttemptOptions::default(), after_planning).await;
    let error = batches.expect_err("a source file changed");
    assert_source_changed(&error, call);
    run.outcomes
}

fn assert_source_changed(error: &DataFusionError, context: &str) {
    let adapter = error.find_algeon_error().expect("adapter error");
    assert_eq!(adapter.code(), ErrorCode::SourceChanged, "{context}: {error}");
    assert!(error.to_string().contains("a source file changed after the query was planned"), "{context}: {error}");
}

/// The rows of `call`, and its cache outcomes without neighbors.
async fn attempt_knn(
    backend: &GpuBackend,
    ctx: &SessionContext,
    call: &str,
    options: AttemptOptions,
    after_planning: impl FnOnce(),
) -> (Result<Vec<RecordBatch>, DataFusionError>, KnnRun) {
    let attempt = backend.begin_attempt(options).expect("begin kNN attempt");
    let sql = format!("SELECT query_id, neighbor_id, distance, neighbor_ordinal FROM {call} ORDER BY query_id, rank");
    let plan = attempt.plan_sql(ctx, &sql).await.expect("plan kNN");
    after_planning();
    let batches = match attempt.execute_physical_plan(plan, ctx) {
        Ok(stream) => stream.try_collect::<Vec<_>>().await,
        Err(error) => Err(error),
    };
    attempt.completion().await;
    let execution = attempt.sealed_native_execution_snapshot().expect("sealed kNN execution");
    let cache_rows = &execution.metrics.vector_index_cache_rows;
    let run = KnnRun {
        neighbors: Vec::new(),
        ordinals: Vec::new(),
        exact_searches: cache_rows.iter().map(|row| row.exact_search.clone()).collect(),
        outcomes: cache_rows
            .iter()
            .map(|row| {
                let mut outcome = match &row.bypass_reason {
                    Some(reason) => format!("{}({reason})", row.outcome),
                    None => row.outcome.clone(),
                };
                if let (Some(shard), Some(count)) = (row.shard, row.shard_count) {
                    outcome = format!("{outcome} #{shard}/{count}");
                }
                match (row.matching_rows, row.dataset_rows) {
                    (Some(matching), Some(dataset)) => format!("{outcome} {matching}/{dataset}"),
                    _ => outcome,
                }
            })
            .collect(),
        parquet_files: execution.metrics.parquet_files,
    };
    (batches, run)
}

/// Writes `rows` distinct 8-dimensional points whose first coordinate starts at `offset`.
fn write_index_vectors(path: &std::path::Path, rows: i64, offset: f32, row_group_rows: usize) {
    let fields = std::iter::once(Field::new("id", DataType::Int64, false))
        .chain((0..8).map(|dim| Field::new(format!("d{dim}"), DataType::Float32, false)))
        .collect::<Vec<_>>();
    let schema = Arc::new(Schema::new(fields));
    let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(1_000..1_000 + rows))];
    columns.extend((0..8_i64).map(|dim| {
        Arc::new(Float32Array::from_iter_values((0..rows).map(move |row| {
            let scattered = ((row * (dim + 3) * 7_919) % 10_007) as f32 / 10_007.0;
            if dim == 0 { offset + scattered } else { scattered }
        }))) as ArrayRef
    }));
    let properties = WriterProperties::builder().set_max_row_group_row_count(Some(row_group_rows)).build();
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("vector batch");
    let mut writer =
        ArrowWriter::try_new(File::create(path).expect("create vectors"), schema, Some(properties)).expect("writer");
    writer.write(&batch).expect("write vectors");
    writer.close().expect("finish vectors");
}

/// Streams that own storage which a thread read on another stream between two
/// events, instead of under a read grant.
fn fenced_streams(log: &[StreamSubmission]) -> Vec<usize> {
    log.windows(4)
        .filter(|steps| {
            let (owner, reader) = (steps[0].stream, steps[1].stream);
            let fence = [
                (StreamSubmissionKind::EventRecord, owner),
                (StreamSubmissionKind::EventWait, reader),
                (StreamSubmissionKind::EventRecord, reader),
                (StreamSubmissionKind::EventWait, owner),
            ];
            owner != reader && steps.iter().map(|step| (step.kind, step.stream)).eq(fence)
        })
        .map(|steps| steps[0].stream)
        .collect()
}

// The cache share raises the device limit, which one process installs once.
#[tokio::test]
async fn repeated_index_searches_reuse_one_index_until_its_key_changes() {
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    let path = dir.path().join("vectors.parquet");
    write_index_vectors(&path, 2_048, 0.0, 4_096);
    // A new session for each file version, so that no listing cache outlives a rewrite.
    let session = || async {
        let ctx = cuvs_session(&backend);
        ctx.register_parquet("vectors", path.to_str().expect("UTF-8 path"), ParquetReadOptions::default())
            .await
            .expect("register vectors");
        ctx
    };
    let ctx = session().await;
    let relations = "dataset => (SELECT * FROM vectors), queries => (SELECT * FROM vectors WHERE id < 1008)";
    let exact =
        run_knn(&backend, &ctx, &format!("cuvs_brute_force_knn({relations}, k => 5, metric => 'sqeuclidean')")).await;
    assert!(exact.outcomes.is_empty(), "{:?}", exact.outcomes);

    // The first call builds. The second changes only search settings.
    let calls = [
        ("cuvs_cagra", "graph_degree => 32, intermediate_graph_degree => 64", "itopk_size => 128"),
        ("cuvs_ivf_flat", "n_lists => 8, n_probes => 8", ""),
        ("cuvs_ivf_pq", "n_lists => 8, n_probes => 8, pq_dim => 8", ""),
    ];
    for (function, build, search) in calls {
        let call = |k: usize, metric: &str, search: &str| {
            let separator = if search.is_empty() { "" } else { ", " };
            format!("{function}({relations}, k => {k}, metric => '{metric}', {build}{separator}{search})")
        };
        stream_submissions::start();
        let built = run_knn(&backend, &ctx, &call(5, "sqeuclidean", "")).await;
        let build_log = stream_submissions::finish();
        assert_eq!(built.outcomes, ["built"], "{function}");
        stream_submissions::start();
        let hit = run_knn(&backend, &ctx, &call(5, "sqeuclidean", "")).await;
        let hit_log = stream_submissions::finish();
        assert_eq!(hit.outcomes, ["hit"], "{function}");
        for (outcome, log) in [("built", build_log), ("hit", hit_log)] {
            let fenced = fenced_streams(&log);
            assert!(fenced.is_empty(), "{function}, {outcome}: these streams were read without a grant: {fenced:?}");
        }
        assert_eq!(hit.neighbors, built.neighbors, "{function}");
        assert!(hit.parquet_files < built.parquet_files, "{function}: a hit reads only the query relation");
        if function != "cuvs_ivf_pq" {
            let ids = |run: &KnnRun| run.neighbors.iter().map(|(query, id, _)| (*query, *id)).collect::<Vec<_>>();
            assert_eq!(ids(&hit), ids(&exact), "{function}");
        }
        let other_search = run_knn(&backend, &ctx, &call(3, "sqeuclidean", search)).await;
        assert_eq!(other_search.outcomes, ["hit"], "{function}");
        assert_eq!(other_search.neighbors.len(), 24, "{function}");
        let other_metric = run_knn(&backend, &ctx, &call(5, "inner_product", "")).await;
        assert_eq!(other_metric.outcomes, ["built"], "{function}");
    }

    // DataFusion evaluates `md5`, so this result leaves the GPU at the function boundary.
    let cagra = "graph_degree => 32, intermediate_graph_degree => 64";
    let host_result = format!(
        "(SELECT *, md5(CAST(neighbor_id AS VARCHAR)) AS digest \
          FROM cuvs_cagra({relations}, k => 5, metric => 'sqeuclidean', {cagra}))"
    );
    let hosted = run_knn(&backend, &ctx, &host_result).await;
    assert_eq!(hosted.outcomes, ["hit"]);
    assert_eq!(hosted.neighbors.len(), 40);
    let limited = format!(
        "cuvs_cagra(dataset => (SELECT * FROM vectors ORDER BY id LIMIT 1024), \
         queries => (SELECT * FROM vectors WHERE id < 1008), k => 5, metric => 'sqeuclidean', {cagra})"
    );
    let bypassed = run_knn(&backend, &ctx, &limited).await;
    assert_eq!(bypassed.outcomes, ["bypass(transformed_input)"]);
    for (call, expected) in [
        (limited, "index_cache=bypass(transformed_input)"),
        (format!("cuvs_cagra({relations}, k => 5, metric => 'sqeuclidean', {cagra})"), "index_cache=eligible"),
    ] {
        let plan = plan_sql(&ctx, &format!("SELECT * FROM {call}")).await;
        let rendered = displayable(plan.as_ref()).indent(false).to_string();
        assert!(rendered.contains(expected), "{rendered}");
    }

    // Rewritten data has another key, and the old index no longer answers.
    write_index_vectors(&path, 2_048, 100.0, 4_096);
    let ctx = session().await;
    let call = format!(
        "cuvs_cagra(dataset => (SELECT * FROM vectors), queries => (SELECT 1 AS id, {} ), k => 1,          metric => 'sqeuclidean', {cagra})",
        (0..8).map(|dim| format!("CAST(0 AS REAL) AS d{dim}")).collect::<Vec<_>>().join(", ")
    );
    let rewritten = run_knn(&backend, &ctx, &call).await;
    assert_eq!(rewritten.outcomes, ["built"]);
    assert!(rewritten.neighbors[0].2 >= 10_000.0, "{:?}", rewritten.neighbors);
    cached_searches_treat_a_large_k_and_nan_like_query_local_ones(&backend, &ctx, dir.path()).await;
    close_cuvs_test_backend(backend, ctx);
}

#[test]
fn filtered_index_search_cases() {
    testing::run_named_cases(&[
        ("filtered_searches_read_the_index_of_the_whole_table_and_match_brute_force", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(filtered_searches_read_the_index_of_the_whole_table_and_match_brute_force())
        }),
        ("filtered_searches_bypass_indexes_with_empty_or_ragged_vectors", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(filtered_searches_bypass_indexes_with_empty_or_ragged_vectors())
        }),
        ("a_new_backend_loads_the_stored_indexes_and_rebuilds_the_damaged_ones", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(a_new_backend_loads_the_stored_indexes_and_rebuilds_the_damaged_ones())
        }),
    ]);
}

/// `few` has 40 rows, below both `k` and the native default of `n_probes`.
async fn cached_searches_treat_a_large_k_and_nan_like_query_local_ones(
    backend: &GpuBackend,
    ctx: &SessionContext,
    dir: &std::path::Path,
) {
    for (table, offset) in [("few", 0.0), ("few_nan", f32::NAN)] {
        let path = dir.join(format!("{table}.parquet"));
        write_index_vectors(&path, 40, offset, 4_096);
        ctx.register_parquet(table, path.to_str().expect("UTF-8 path"), ParquetReadOptions::default())
            .await
            .expect("register few vectors");
    }
    let call = |function: &str, dataset: &str, queries: &str, options: &str| {
        format!(
            "{function}(dataset => (SELECT * FROM {dataset}), queries => (SELECT * FROM {queries} WHERE id < 1002), \
                 k => 60, metric => 'sqeuclidean'{options})"
        )
    };
    let exact = run_knn(backend, ctx, &call("cuvs_brute_force_knn", "few", "few", "")).await;
    let sorted_ids = |run: &KnnRun| {
        let mut ids = run.neighbors.iter().map(|(query, id, _)| (*query, *id)).collect::<Vec<_>>();
        ids.sort_unstable();
        ids
    };
    assert_eq!(exact.neighbors.len(), 80);
    for (function, options) in [
        ("cuvs_ivf_flat", ", n_lists => 2"),
        ("cuvs_ivf_pq", ", n_lists => 2, pq_dim => 8, pq_bits => 4"),
        ("cuvs_cagra", ", graph_degree => 8, intermediate_graph_degree => 16, build_algo => 'nn_descent'"),
    ] {
        for outcome in ["built", "hit"] {
            let run = run_knn(backend, ctx, &call(function, "few", "few", options)).await;
            assert_eq!(run.outcomes, [outcome], "{function}");
            assert_eq!(sorted_ids(&run), sorted_ids(&exact), "{function} {outcome}");
        }
        // The first call fails in the index build, the second in the search of the index built above.
        for (role, dataset, queries) in [("dataset", "few_nan", "few"), ("queries", "few", "few_nan")] {
            let attempt = backend.begin_attempt(AttemptOptions::default()).expect("begin kNN attempt");
            let sql = format!("SELECT * FROM {}", call(function, dataset, queries, options));
            let plan = attempt.plan_sql(ctx, &sql).await.expect("plan kNN");
            let error = attempt
                .execute_physical_plan(plan, ctx)
                .expect("execute kNN")
                .try_collect::<Vec<_>>()
                .await
                .expect_err("NaN is not a vector value");
            assert_rejected_input_error(&error, function, role, "d0", "non_finite_feature_value");
        }
    }
}

const ITEM_ROWS: i64 = 131_072;

/// Whether a predicate is true for a row of `items`.
type RowPredicate<'a> = &'a dyn Fn(i64) -> bool;
/// Changes the bytes of an index file.
type Damage<'a> = &'a dyn Fn(&mut Vec<u8>);

/// Category of one row of `items`; every fourth row has none.
fn item_category(row: i64) -> Option<&'static str> {
    match row {
        17 | 1_900 | 4_000 => Some("rare"),
        _ => [Some("shoes"), Some("hats"), None, Some("socks")][usize::try_from(row % 4).unwrap()],
    }
}

/// No id equals the position of its row, so an exchanged row shows in the result.
fn item_id(row: i64) -> i64 {
    200_000 - row
}

/// A coordinate in the unit interval that no other row or dimension repeats.
fn item_coordinate(row: i64, dim: i64) -> f32 {
    let mut bits = (row * 8 + dim) as u64;
    for factor in [0xBF58_476D_1CE4_E5B9, 0x94D0_49BB_1331_11EB] {
        bits = (bits ^ (bits >> 30)).wrapping_mul(factor);
    }
    (bits >> 40) as f32 / (1_u32 << 24) as f32
}

/// Writes the items to two files of 16,384-row groups. `socks_offset` moves the
/// vectors of the socks away from the others.
fn write_items(dir: &std::path::Path, socks_offset: f32) {
    write_items_file(dir, "a.parquet", 0..49_152, socks_offset);
    write_items_file(dir, "b.parquet", 49_152..ITEM_ROWS, socks_offset);
}

fn write_items_file(dir: &std::path::Path, file: &str, rows: Range<i64>, socks_offset: f32) {
    let schema = Arc::new(Schema::new(
        [
            Field::new("id", DataType::Int64, false),
            Field::new("category", DataType::Utf8, true),
            Field::new("price", DataType::Int64, true),
        ]
        .into_iter()
        .chain((0..8).map(|dim| Field::new(format!("d{dim}"), DataType::Float32, false)))
        .collect::<Vec<_>>(),
    ));
    let properties = WriterProperties::builder().set_max_row_group_row_count(Some(16_384)).build();
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from_iter_values(rows.clone().map(item_id))),
        Arc::new(rows.clone().map(item_category).collect::<StringArray>()),
        Arc::new(rows.clone().map(|row| (row % 5 != 0).then_some(row * 37 % 1_000)).collect::<Int64Array>()),
    ];
    columns.extend((0..8_i64).map(|dim| {
        Arc::new(Float32Array::from_iter_values(rows.clone().map(|row| {
            let offset = if item_category(row) == Some("socks") { socks_offset } else { 0.0 };
            offset + item_coordinate(row, dim)
        }))) as ArrayRef
    }));
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("item batch");
    let file = File::create(dir.join(file)).expect("create items");
    let mut writer = ArrowWriter::try_new(file, schema, Some(properties)).expect("writer");
    writer.write(&batch).expect("write items");
    writer.close().expect("finish items");
}

async fn register_items(ctx: &SessionContext, table: &str, dir: &std::path::Path) {
    ctx.register_parquet(table, dir.to_str().expect("UTF-8 path"), ParquetReadOptions::default())
        .await
        .expect("register items");
}

/// Relations of a search among the items of `table` that pass `predicate`. The
/// vector relation leaves out the columns that the predicate reads.
fn item_relations(table: &str, predicate: &str) -> String {
    let vector = "d0, d1, d2, d3, d4, d5, d6, d7";
    format!(
        "dataset => (SELECT id, {vector} FROM {table} WHERE {predicate}), \
         queries => (SELECT id, {vector} FROM {table} WHERE id > 199990)"
    )
}

/// Compares the distances of the neighbors of each query. Two formulas compute
/// them, so equal distances differ in their last bits, and neighbors that are
/// that close can replace each other.
fn assert_same_distances(actual: &[(i64, i64, f32)], expected: &[(i64, i64, f32)], context: &str) {
    let by_query = |neighbors: &[(i64, i64, f32)]| {
        let mut queries = BTreeMap::<i64, Vec<f32>>::new();
        for (query, _, distance) in neighbors {
            queries.entry(*query).or_default().push(*distance);
        }
        queries.values_mut().for_each(|distances| distances.sort_by(f32::total_cmp));
        queries
    };
    let distinct = actual.iter().map(|(query, id, _)| (query, id)).collect::<BTreeSet<_>>();
    assert_eq!(distinct.len(), actual.len(), "{context}: a neighbor is repeated");
    let (actual, expected) = (by_query(actual), by_query(expected));
    assert!(actual.keys().eq(expected.keys()), "{context}: {actual:?} {expected:?}");
    for (query, distances) in &actual {
        assert_eq!(distances.len(), expected[query].len(), "{context}: query {query}");
        let close = distances.iter().zip(&expected[query]).all(|(left, right)| (left - right).abs() < 1e-3);
        assert!(close, "{context}: query {query}: {distances:?} {:?}", expected[query]);
    }
}

/// The functions with settings that search every list or a wide part of the graph.
const WIDE_SEARCHES: [(&str, &str); 3] = [
    ("cuvs_ivf_flat", "n_lists => 8, n_probes => 8"),
    ("cuvs_ivf_pq", "n_lists => 8, n_probes => 8, pq_dim => 8"),
    ("cuvs_cagra", "graph_degree => 32, intermediate_graph_degree => 64, itopk_size => 512"),
];

async fn filtered_searches_read_the_index_of_the_whole_table_and_match_brute_force() {
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    write_items(dir.path(), 0.0);
    let ctx = cuvs_session(&backend);
    register_items(&ctx, "items", dir.path()).await;

    // Each case names the rows for which the predicate is true. A null
    // predicate value rejects its row, also below a negation.
    let price = |row: i64| (row % 5 != 0).then_some(row * 37 % 1_000);
    let shoes = |row: i64| item_category(row) == Some("shoes");
    let cases: [(&str, RowPredicate<'_>); 7] = [
        ("category = 'shoes'", &shoes),
        ("NOT (category = 'shoes')", &|row| item_category(row).is_some_and(|category| category != "shoes")),
        ("category IS NULL", &|row| item_category(row).is_none()),
        ("price < 700 OR category = 'hats'", &|row| {
            price(row).is_some_and(|price| price < 700) || item_category(row) == Some("hats")
        }),
        ("id <= 160000 AND category = 'shoes'", &|row| item_id(row) <= 160_000 && shoes(row)),
        ("category = 'rare'", &|row| item_category(row) == Some("rare")),
        ("category = 'none'", &|_row| false),
    ];
    for (function, options) in WIDE_SEARCHES {
        // The first search builds the index although it selects part of the table.
        let mut indexed = "built";
        for (predicate, matches) in &cases {
            let kept = (0..ITEM_ROWS).filter(|row| matches(*row)).map(item_id).collect::<BTreeSet<_>>();
            let relations = item_relations("items", predicate);
            for k in [5, 300] {
                let call = |function: &str, options: &str| {
                    format!("{function}({relations}, k => {k}, metric => 'sqeuclidean'{options})")
                };
                let run = run_knn(&backend, &ctx, &call(function, &format!(", {options}"))).await;
                let context = format!("{function} k={k} {predicate}: {:?}", run.outcomes);
                let exact_search = kept.len() < 10;
                let expected = if exact_search { "bypass(selective_filter)" } else { indexed };
                assert_eq!(run.outcomes, [format!("{expected} {}/{ITEM_ROWS}", kept.len())], "{context}");
                if !exact_search {
                    indexed = "hit";
                }
                assert!(run.neighbors.iter().all(|(_, id, _)| kept.contains(id)), "{context}");
                assert_eq!(run.neighbors.len(), 10 * k.min(kept.len()), "{context}");
                let brute_force = run_knn(&backend, &ctx, &call("cuvs_brute_force_knn", "")).await;
                if exact_search || function == "cuvs_ivf_flat" {
                    assert_same_distances(&run.neighbors, &brute_force.neighbors, &context);
                } else {
                    let found = |run: &KnnRun| run.neighbors.iter().map(|row| (row.0, row.1)).collect::<BTreeSet<_>>();
                    let hits = found(&run).intersection(&found(&brute_force)).count();
                    let required = if function == "cuvs_cagra" { 98 } else { 80 };
                    assert!(hits * 100 >= brute_force.neighbors.len() * required, "{context}: {hits} hits");
                }
            }
        }
        let whole =
            format!("{function}({}, k => 5, metric => 'sqeuclidean', {options})", item_relations("items", "true"));
        assert_eq!(run_knn(&backend, &ctx, &whole).await.outcomes, ["hit"], "{function}");
    }
    a_bound_filter_value_selects_other_rows_of_the_same_index(&backend, &ctx).await;
    a_partition_predicate_follows_the_rules_of_every_filter(&backend, &ctx).await;
    a_search_that_misses_kept_rows_runs_again_without_the_index(&backend, &ctx).await;
    predicates_that_need_more_than_one_row_keep_their_meaning(&backend, &ctx).await;
    close_cuvs_test_backend(backend, ctx);
}

async fn filtered_searches_bypass_indexes_with_empty_or_ragged_vectors() {
    // Keep enough valid rows for the filtered search to try a whole-table index.
    const ROWS: i32 = 20_001;
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let ctx = cuvs_session(&backend);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    for (table, bad_width, reason) in
        [("empty_vector", 0, "non_positive_vector_dimension"), ("ragged_vectors", 3, "non_uniform_vector_dimension")]
    {
        let item = Arc::new(Field::new("item", DataType::Float32, false));
        let offsets = (0..=ROWS).map(|row| row * 2).chain([ROWS * 2 + bad_width]).collect::<Vec<_>>();
        let values = Float32Array::from_iter_values(
            (0..ROWS).flat_map(|row| [row as f32, 0.0]).chain((0..bad_width).map(|_| 0.0)),
        );
        let vectors = ListArray::new(Arc::clone(&item), OffsetBuffer::new(offsets.into()), Arc::new(values), None);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("vector", DataType::List(item), false),
        ]));
        let ids = Int64Array::from_iter_values(0..=i64::from(ROWS));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(vectors)]).expect("vector batch");
        let path = dir.path().join(format!("{table}.parquet"));
        let mut writer =
            ArrowWriter::try_new(File::create(&path).expect("create vectors"), schema, None).expect("Parquet writer");
        writer.write(&batch).expect("write vectors");
        writer.close().expect("finish vectors");
        ctx.register_parquet(table, path.to_str().expect("UTF-8 path"), ParquetReadOptions::default())
            .await
            .expect("register vectors");

        let call = |function: &str, predicate: &str, options: &str| {
            format!(
                "{function}(dataset => (SELECT id, vector FROM {table} WHERE {predicate}), \
                 queries => (SELECT id, vector FROM {table} WHERE id = 0), k => 5, metric => 'sqeuclidean'{options})"
            )
        };
        let options = ", n_lists => 2, n_probes => 2";
        let predicate = format!("id < {ROWS}");
        let filtered = run_knn(&backend, &ctx, &call("cuvs_ivf_flat", &predicate, options)).await;
        assert_eq!(filtered.outcomes, [format!("bypass(unindexable_rows) {ROWS}/{}", ROWS + 1)]);
        let exact = run_knn(&backend, &ctx, &call("cuvs_brute_force_knn", &predicate, "")).await;
        assert_eq!(filtered.neighbors.len(), 5, "{table}");
        assert_eq!(filtered.neighbors, exact.neighbors, "{table}");

        let including_bad_row = call("cuvs_ivf_flat", "id > 0", options);
        let error = try_knn(&backend, &ctx, &including_bad_row, AttemptOptions::default(), || {})
            .await
            .expect_err("the selected dataset still contains an invalid vector");
        let typed = error.find_algeon_error().expect("typed input error");
        assert_eq!(typed.code(), ErrorCode::RapidsInvalidInput, "{error}");
        assert_eq!(typed.fact_value("relation_role"), Some("dataset"), "{error}");
        assert_eq!(typed.fact_value("validation_reason"), Some(reason), "{error}");
    }
    close_cuvs_test_backend(backend, ctx);
}

/// A predicate that is evaluated apart from the scan must have the same value
/// for a row there. The branches of a union have predicates of their own.
async fn predicates_that_need_more_than_one_row_keep_their_meaning(backend: &GpuBackend, ctx: &SessionContext) {
    let vector = "d0, d1, d2, d3, d4, d5, d6, d7";
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    write_items(dir.path(), 0.5);
    register_items(ctx, "moved_items", dir.path()).await;
    let (function, options) = WIDE_SEARCHES[0];
    let single = |predicate: &str| item_relations("items", predicate);
    let union = item_relations("items", "category = 'shoes'").replace(
        "category = 'shoes')",
        &format!("category = 'shoes' UNION ALL SELECT id, {vector} FROM moved_items WHERE price < 700)"),
    );
    let shoes = (0..ITEM_ROWS).filter(|row| item_category(*row) == Some("shoes")).count() as i64;
    let cheap = (0..ITEM_ROWS).filter(|row| row % 5 != 0 && row * 37 % 1_000 < 700).count() as i64;
    let indexed = |outcome: &str| format!("{outcome} {}/{}", shoes + cheap, 2 * ITEM_ROWS);
    let bypassed = |reason: &str| format!("bypass({reason})");
    let average = "price > (SELECT avg(price) FROM items)";
    let list = "id IN (SELECT id FROM moved_items WHERE price < 700)";
    for (relations, outcome) in [
        (single("random() >= 0.0 AND category = 'shoes'"), bypassed("host_staged_input")),
        // Planning replaces the current time by its value, which is the same for every row.
        (single("category = 'shoes' AND now() > '2020-01-01T00:00:00Z'"), format!("hit {shoes}/{ITEM_ROWS}")),
        (single(average), bypassed("transformed_input")),
        (single(list), bypassed("transformed_input")),
        (union.clone(), indexed("built")),
        (union, indexed("hit")),
    ] {
        let call = |function: &str, options: &str| {
            format!("{function}({relations}, k => 5, metric => 'sqeuclidean'{options})")
        };
        let run = run_knn(backend, ctx, &call(function, &format!(", {options}"))).await;
        let exact = run_knn(backend, ctx, &call("cuvs_brute_force_knn", "")).await;
        assert_eq!(run.neighbors.len(), 50, "{relations}");
        // Both tables hold most items, so only an ordinal names one neighbor.
        let by_ordinal = |run: &KnnRun| {
            let rows = run.neighbors.iter().zip(&run.ordinals);
            rows.map(|((query, _, distance), ordinal)| (*query, *ordinal as i64, *distance)).collect::<Vec<_>>()
        };
        assert_same_distances(&by_ordinal(&run), &by_ordinal(&exact), &relations);
        assert_eq!(run.outcomes, [outcome], "{relations}");
    }
}

/// Rows of the file `b.parquet` that a rewrite leaves. The file has five row
/// groups with the last rows of the items.
const REWRITES: [(&str, Range<i64>); 4] = [
    ("the same rows", 49_152..ITEM_ROWS),
    ("fewer row groups", 49_152..98_304),
    ("more row groups", 49_152..ITEM_ROWS + 32_768),
    // The rows of a predicate over the ids move to other row groups.
    ("shifted rows", 65_536..ITEM_ROWS + 16_384),
];

/// A file that changes after planning ends a search that reads it. Without the
/// error, the search would read the planned row groups of the new file.
// The cache share sets the device limit, which one process installs once.
#[tokio::test]
async fn a_search_that_reads_a_changed_file_fails_and_the_next_one_answers() {
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    let (function, options) = WIDE_SEARCHES[0];
    let shards = Some(2 * ITEM_GROUP_ELEMENTS);
    for (table, predicate, shard_elements, rewrites) in [
        ("filtered", "category = 'socks'", None, &REWRITES[..]),
        ("pruned", "id > 110000 AND id <= 130000", None, &REWRITES[3..]),
        ("whole", "true", None, &REWRITES[..1]),
        ("sharded", "category = 'socks'", shards, &REWRITES[1..3]),
        ("sharded_whole", "true", shards, &REWRITES[..1]),
    ] {
        set_vector_shard_element_limit_for_tests(shard_elements);
        let path = dir.path().join(table);
        std::fs::create_dir(&path).expect("table directory");
        write_items(&path, 0.0);
        let relations = item_relations(table, predicate);
        let call = |function: &str, options: &str| {
            format!("{function}({relations}, k => 5, metric => 'sqeuclidean'{options})")
        };
        let indexed = call(function, &format!(", {options}"));
        let exact = call("cuvs_brute_force_knn", "");
        for (rewrite, rows) in rewrites {
            let context = format!("{table}: {rewrite}");
            // A new session lists the files again.
            let ctx = cuvs_session(&backend);
            register_items(&ctx, table, &path).await;
            let before = run_knn(&backend, &ctx, &exact).await;
            let change = |rows: Range<i64>, socks_offset| write_items_file(&path, "b.parquet", rows, socks_offset);
            assert!(
                run_changed_knn(&backend, &ctx, &exact, || change(rows.clone(), 2.0)).await.is_empty(),
                "{context}"
            );

            // The index is missing, so the search reads the changed file.
            let ctx = cuvs_session(&backend);
            register_items(&ctx, table, &path).await;
            let outcomes = run_changed_knn(&backend, &ctx, &indexed, || change(rows.clone(), 3.0)).await;
            // Only the first shard has no row of the changed file.
            let (changed, others) =
                outcomes.iter().partition::<Vec<_>, _>(|outcome| *outcome == "bypass(source_changed)");
            assert_eq!(changed.len(), 1, "{context}: {outcomes:?}");
            assert!(others.iter().all(|outcome| outcome.contains("#0/")), "{context}: {outcomes:?}");

            // The next query plans the new version, and no index of the failed one answers it.
            let ctx = cuvs_session(&backend);
            register_items(&ctx, table, &path).await;
            let after = run_knn(&backend, &ctx, &exact).await;
            assert_ne!(after.neighbors, before.neighbors, "{context}");
            for _ in 0..2 {
                assert_same_distances(&run_knn(&backend, &ctx, &indexed).await.neighbors, &after.neighbors, &context);
            }

            // Without a filter, the retained index of the planned version answers. The queries read the first file.
            if predicate == "true" {
                let retained =
                    try_knn(&backend, &ctx, &indexed, AttemptOptions::default(), || change(rows.clone(), 4.0)).await;
                assert_same_distances(&retained.expect("the index answers").neighbors, &after.neighbors, &context);
            }
            change(49_152..ITEM_ROWS, 0.0);
        }

        // The read of a file that is gone fails for the same reason.
        let ctx = cuvs_session(&backend);
        register_items(&ctx, table, &path).await;
        let changed = path.join("b.parquet");
        for call in [&exact, &indexed] {
            run_changed_knn(&backend, &ctx, call, || std::fs::remove_file(&changed).expect("remove the file")).await;
            write_items_file(&path, "b.parquet", 49_152..ITEM_ROWS, 5.0);
        }

        // The file changes between two reads of one search.
        if predicate != "true" {
            let changed = path.clone();
            set_vector_after_row_filter_hook_for_tests(move || {
                write_items_file(&changed, "b.parquet", 49_152..ITEM_ROWS, 6.0);
            });
            let outcomes = run_changed_knn(&backend, &ctx, &indexed, || {}).await;
            assert!(outcomes.iter().any(|outcome| outcome == "bypass(source_changed)"), "{table}: {outcomes:?}");
        }
        if shard_elements.is_some() {
            *REPLACED_FILE.lock().expect("replaced file") = Some(changed);
            set_vector_after_index_build_hook_for_tests(Some(replace_file_once));
            // The replaced file spans the shards after the first one.
            assert!(run_changed_knn(&backend, &ctx, &exact, || {}).await.is_empty(), "{table}");
            set_vector_after_index_build_hook_for_tests(None);
            assert!(REPLACED_FILE.lock().expect("replaced file").is_none(), "{table}: the hook ran");
        }
    }
    set_vector_shard_element_limit_for_tests(None);
    let ctx = cuvs_session(&backend);
    close_cuvs_test_backend(backend, ctx);
}

#[tokio::test]
async fn a_search_that_stages_a_changed_parquet_file_fails() {
    const CALL: &str = "cuvs_brute_force_knn(\
        dataset => (SELECT item_id AS id, d0, d1 FROM staged_vectors WHERE random() >= 0.0), \
        queries => (SELECT 99::BIGINT AS id, 0::REAL AS d0, 0::REAL AS d1), \
        k => 1, metric => 'sqeuclidean')";
    for mode in [GpuExecutionMode::FunctionsOnly, GpuExecutionMode::NativePreferred] {
        let backend = cuvs_test_backend_with_mode(mode);
        let dir = tempfile::tempdir().expect("temporary Parquet directory");
        let path = dir.path().join("vectors.parquet");
        let write = |first| {
            let schema = wide_vector_schema("item_id");
            let batch = wide_vector_batch(Arc::clone(&schema), "item_id", &[7, 8], &[first, 9.0], &[first, 9.0]);
            let file = File::create(&path).expect("create Parquet file");
            let mut writer = ArrowWriter::try_new(file, schema, None).expect("Parquet writer");
            writer.write(&batch).expect("write vectors");
            writer.close().expect("finish vectors");
        };
        write(1.0);
        let ctx = cuvs_session(&backend);
        register_items(&ctx, "staged_vectors", dir.path()).await;
        assert_eq!(run_knn(&backend, &ctx, CALL).await.neighbors, [(99, 7, 2.0)], "{mode:?}");
        run_changed_knn(&backend, &ctx, CALL, || write(3.0)).await;
        drop(ctx);

        let ctx = cuvs_session(&backend);
        register_items(&ctx, "staged_vectors", dir.path()).await;
        assert_eq!(run_knn(&backend, &ctx, CALL).await.neighbors, [(99, 7, 18.0)], "{mode:?}");
        run_changed_knn(&backend, &ctx, CALL, || std::fs::remove_file(&path).expect("remove file")).await;
        close_cuvs_test_backend(backend, ctx);
    }
}

/// The file `b.parquet` that the search of the next shard replaces.
static REPLACED_FILE: Mutex<Option<std::path::PathBuf>> = Mutex::new(None);

fn replace_file_once(_context: &ExecutionContext) {
    if let Some(path) = REPLACED_FILE.lock().expect("replaced file").take() {
        write_items_file(path.parent().expect("table directory"), "b.parquet", 49_152..ITEM_ROWS, 7.0);
    }
}

const WIDE_ITEM_ROWS: i64 = 250_000;
const WIDE_ITEM_DIMENSIONS: i64 = 64;

/// Writes 61 MiB of vectors in one list column with the categories of the
/// items. The identifiers are integers, or strings of `id_bytes` bytes.
fn write_wide_items(path: &std::path::Path, id_bytes: Option<usize>, socks_offset: f32) {
    let ids: ArrayRef = match id_bytes {
        None => Arc::new(Int64Array::from_iter_values(0..WIDE_ITEM_ROWS)),
        Some(bytes) => Arc::new(StringArray::from_iter_values((0..WIDE_ITEM_ROWS).map(|row| format!("{row:0bytes$}")))),
    };
    let values = (0..WIDE_ITEM_ROWS).flat_map(|row| {
        let offset = if item_category(row) == Some("socks") { socks_offset } else { 0.0 };
        (0..WIDE_ITEM_DIMENSIONS).map(move |dim| offset + item_coordinate(row * WIDE_ITEM_DIMENSIONS / 8, dim))
    });
    let dimensions = WIDE_ITEM_DIMENSIONS as i32;
    let vectors = ListArray::new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        OffsetBuffer::new((0..=WIDE_ITEM_ROWS as i32).map(|row| row * dimensions).collect::<Vec<_>>().into()),
        Arc::new(Float32Array::from_iter_values(values)),
        None,
    );
    let batch = RecordBatch::try_from_iter([
        ("id", ids),
        ("position", Arc::new(Int64Array::from_iter_values(0..WIDE_ITEM_ROWS)) as ArrayRef),
        ("category", Arc::new((0..WIDE_ITEM_ROWS).map(item_category).collect::<StringArray>()) as ArrayRef),
        ("vector", Arc::new(vectors) as ArrayRef),
    ])
    .expect("wide item batch");
    let properties = WriterProperties::builder().set_max_row_group_row_count(Some(50_000)).build();
    let file = File::create(path).expect("create wide items");
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(properties)).expect("writer");
    writer.write(&batch).expect("write wide items");
    writer.close().expect("finish wide items");
}

/// The table has 61 MiB of vectors, and the queries may use less than its read takes.
// The cache share sets the device limit, which one process installs once.
#[tokio::test]
async fn a_filtered_search_stays_within_the_query_memory() {
    const MIB: u64 = 1024 * 1024;
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let ctx = cuvs_session(&backend);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    for (table, id_bytes, socks_offset) in [("wide", None, 0.0), ("named", Some(100), 0.0), ("far", None, 8.0)] {
        let path = dir.path().join(format!("{table}.parquet"));
        write_wide_items(&path, id_bytes, socks_offset);
        ctx.register_parquet(table, path.to_str().expect("UTF-8 path"), ParquetReadOptions::default())
            .await
            .expect("register wide items");
    }
    // The queries have integer identifiers in every table, and the neighbors as well.
    let call = |function: &str, table: &str, predicate: &str, queries: &str, options: &str| {
        let relations = format!(
            "dataset => (SELECT id, vector FROM {table} WHERE {predicate}), \
             queries => (SELECT position AS id, vector FROM {table} WHERE {queries})"
        );
        let search = format!("{function}({relations}, metric => 'sqeuclidean', {options})");
        format!(
            "(SELECT query_id, CAST(neighbor_id AS BIGINT) AS neighbor_id, distance, neighbor_ordinal, rank FROM {search})"
        )
    };
    let kept = "position < 30000";

    // The guard refuses to read the whole table, and the query needs only the rows that pass.
    // String identifiers are not in its estimate: the first read runs out of memory, and no
    // later query repeats it.
    for (table, cap_bytes) in [("wide", 90 * MIB), ("named", 140 * MIB)] {
        let search = call("cuvs_ivf_flat", table, kept, "position < 10", "k => 5, n_lists => 8, n_probes => 8");
        let exact = call("cuvs_brute_force_knn", table, kept, "position < 10", "k => 5");
        let exact = run_knn(&backend, &ctx, &exact).await;
        let mut files = Vec::new();
        for _ in 0..2 {
            let run = run_capped_knn(&backend, &ctx, &search, cap_bytes).await.expect("the kept rows fit");
            assert_eq!(run.outcomes, ["bypass(dataset_larger_than_query_memory) 30000/250000"], "{table}");
            assert_same_distances(&run.neighbors, &exact.neighbors, table);
            files.push(run.parquet_files);
        }
        assert_eq!(files[0] - files[1], usize::from(table == "named"), "{table}: {files:?}");
        // A query with more memory builds the index.
        let run = run_knn(&backend, &ctx, &search).await;
        assert_eq!(run.outcomes, ["built 30000/250000"], "{table}");
    }

    // The index has no copy of the vectors, and the copies of all rows do not fit. Those
    // of the kept rows do, so only a search of the whole table fails.
    let repeat = |predicate: &str| {
        let search = call("cuvs_ivf_flat", "wide", predicate, "position < 10", "k => 5, n_lists => 8, n_probes => 8");
        search
            .replace("SELECT id, vector FROM", "SELECT id, vector, vector AS copy FROM")
            .replace("k => 5", "k => 5, dataset_columns => ['copy']")
            .replace("neighbor_ordinal, rank FROM", "neighbor_ordinal, rank, copy FROM")
    };
    let run = run_capped_knn(&backend, &ctx, &repeat(kept), 90 * MIB).await.expect("the kept rows fit");
    assert_eq!(run.outcomes, ["bypass(dataset_larger_than_query_memory) 30000/250000"]);
    assert_eq!(run.neighbors.len(), 50);
    let plain = repeat("true").replace(", dataset_columns => ['copy']", "").replace(", vector AS copy", "");
    let plain = plain.replace("rank, copy", "rank");
    assert_eq!(run_capped_knn(&backend, &ctx, &plain, 90 * MIB).await.expect("the index answers").outcomes, ["hit"]);
    let error = run_capped_knn(&backend, &ctx, &repeat("true"), 90 * MIB).await.expect_err("the copies do not fit");
    assert_eq!(error.find_algeon_error().map(|error| error.code()), Some(ErrorCode::QueryMemoryLimitExceeded));

    // The names have 100 bytes, so the table fits without them only. A call that repeats them
    // reads the kept rows, and it does not keep the next one from building the index.
    let named = |columns: &str, options: &str| {
        let options = format!("k => 5, n_lists => 16, n_probes => 16{options}");
        call("cuvs_ivf_flat", "named", kept, "position < 10", &options)
            .replace("SELECT id, vector FROM", &format!("SELECT position AS id, vector{columns} FROM"))
    };
    let mut files = Vec::new();
    for _ in 0..2 {
        let run = run_capped_knn(&backend, &ctx, &named(", id AS name", ", dataset_columns => ['name']"), 150 * MIB)
            .await
            .expect("the kept rows fit");
        assert_eq!(run.outcomes, ["bypass(dataset_larger_than_query_memory) 30000/250000"]);
        files.push(run.parquet_files);
    }
    assert_eq!(files[0], files[1], "the size of the names is known before the read");
    let run = run_capped_knn(&backend, &ctx, &named("", ""), 150 * MIB).await.expect("the vectors fit");
    assert_eq!(run.outcomes, ["built 30000/250000"]);

    // Few rows pass by the rule, but an exact search over them does not fit.
    let options = "k => 100, n_lists => 1024, n_probes => 16";
    let most = "position < 150000";
    let search = call("cuvs_ivf_flat", "wide", most, "position < 10", options);
    let exact = run_knn(&backend, &ctx, &search).await;
    assert_eq!(exact.outcomes, ["bypass(selective_filter) 150000/250000"]);
    assert_eq!(exact.exact_searches, [Some("used".to_string())]);
    run_knn(&backend, &ctx, &call("cuvs_ivf_flat", "wide", "true", "position < 10", options)).await;
    let plan = plan_sql(&ctx, &format!("SELECT * FROM {search}")).await;
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    let rule = "index_cache=eligible, exact_search_if=matching_rows<=max(20000, 32*k*n_lists/n_probes) \
                AND rows_fit_query_memory";
    assert!(rendered.contains(rule), "{rendered}");
    let run = run_capped_knn(&backend, &ctx, &search, 60 * MIB).await.expect("the index answers");
    assert_eq!(run.outcomes, ["hit 150000/250000"]);
    assert_eq!(run.exact_searches, [Some("exceeds_query_memory".to_string())]);
    assert_eq!(run.neighbors.len(), 1_000);

    // The socks lie in another list than the one that a shoe probes, so the
    // index search returns too few neighbors for the shoes alone.
    let search =
        |queries: &str, function: &str, options: &str| call(function, "far", "category = 'socks'", queries, options);
    let options = "k => 5, n_lists => 2, n_probes => 1, pq_dim => 16";
    let run = run_knn(&backend, &ctx, &search("position < 8", "cuvs_ivf_pq", options)).await;
    assert_eq!(run.outcomes, ["built 62500/250000", "bypass(incomplete_search) 62500/250000"]);
    assert_eq!(run.exact_searches, [Some("many_rows".to_string()), Some("used".to_string())]);
    let of = |run: &KnnRun, socks: bool| {
        run.neighbors
            .iter()
            .zip(&run.ordinals)
            .filter(|((query, ..), _)| (item_category(*query) == Some("socks")) == socks)
            .map(|(neighbor, ordinal)| (*neighbor, *ordinal))
            .collect::<Vec<_>>()
    };
    let socks = run_knn(&backend, &ctx, &search("position < 8 AND category = 'socks'", "cuvs_ivf_pq", options)).await;
    assert_eq!(socks.outcomes, ["hit 62500/250000"]);
    let exact = run_knn(&backend, &ctx, &search("position < 8", "cuvs_brute_force_knn", "k => 5")).await;
    assert_eq!(run.neighbors.len(), 40);
    assert_eq!(of(&run, true), of(&socks, true), "a complete query keeps the result of the index");
    assert_eq!(of(&run, false), of(&exact, false), "the other queries have exact neighbors");

    // The repeated search does not fit. Its error reaches the client instead of a short result.
    let error = run_capped_knn(&backend, &ctx, &search("position < 8", "cuvs_ivf_pq", options), 25 * MIB)
        .await
        .expect_err("the kept rows exceed the query memory");
    let adapter = error.find_algeon_error().expect("adapter error");
    assert_eq!(adapter.code(), ErrorCode::QueryMemoryLimitExceeded, "{error}");
    assert!(error.to_string().contains("found too few neighbors for 6 queries"), "{error}");
    close_cuvs_test_backend(backend, ctx);
}

/// The files of a region hold its rows, so a predicate over the region selects
/// whole files. DataFusion alone evaluates `md5`, and then the call has only the
/// relation of the selected files.
async fn a_partition_predicate_follows_the_rules_of_every_filter(backend: &GpuBackend, ctx: &SessionContext) {
    const SMALL_ROWS: i64 = 500;
    const ROWS: i64 = 65_536;
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    for (region, rows) in [("large", 0..ROWS - SMALL_ROWS), ("small", ROWS - SMALL_ROWS..ROWS)] {
        let path = dir.path().join(format!("region={region}"));
        std::fs::create_dir(&path).expect("region directory");
        write_items_file(&path, "part.parquet", rows, 0.0);
    }
    let partitioned = ParquetReadOptions::default().table_partition_cols(vec![("region".into(), DataType::Utf8)]);
    ctx.register_parquet("regional", dir.path().to_str().expect("UTF-8 path"), partitioned).await.expect("regional");
    let host_only = |region: &str| format!("md5(region) = md5('{region}')");
    let cheap = (0..ROWS - SMALL_ROWS).filter(|row| row % 5 != 0 && row * 37 % 1_000 < 700).count();
    let call = |function: &str, predicate: &str, options: &str| {
        let relations =
            item_relations("regional", predicate).replace("id > 199990", "id > 199990 AND region = 'large'");
        format!("{function}({relations}, k => 5, metric => 'sqeuclidean'{options})")
    };
    for (function, options, few_rows_options) in [
        (WIDE_SEARCHES[0].0, WIDE_SEARCHES[0].1, "n_lists => 1024, n_probes => 1024"),
        (WIDE_SEARCHES[1].0, WIDE_SEARCHES[1].1, "n_lists => 1024, n_probes => 1024, pq_dim => 8"),
        (WIDE_SEARCHES[2].0, WIDE_SEARCHES[2].1, "graph_degree => 512, intermediate_graph_degree => 1024"),
    ] {
        // No index can be built over the small region with these options.
        for (predicate, rows) in [("region = 'small'".to_string(), " 500/65536"), (host_only("small"), "")] {
            let search = call(function, &predicate, &format!(", {few_rows_options}"));
            let plan = plan_sql(ctx, &format!("SELECT * FROM {search}")).await;
            let rendered = displayable(plan.as_ref()).indent(false).to_string();
            assert!(rendered.contains("index_cache=eligible, exact_search_if=matching_rows<="), "{rendered}");
            let run = run_knn(backend, ctx, &search).await;
            assert_eq!(run.outcomes, [format!("bypass(selective_filter){rows}")], "{search}");
            assert_eq!(run.exact_searches, [Some("used".to_string())], "{search}");
            let brute_force = run_knn(backend, ctx, &call("cuvs_brute_force_knn", &predicate, "")).await;
            assert_same_distances(&run.neighbors, &brute_force.neighbors, &search);
        }

        // A region and a condition on its rows select part of one index of the whole table.
        let mixed = "region = 'large' AND price < 700";
        let large = ROWS - SMALL_ROWS;
        for (predicate, outcome) in [
            (mixed, format!("built {cheap}/{ROWS}")),
            ("region = 'large'", format!("hit {large}/{ROWS}")),
            ("true", "hit".to_string()),
        ] {
            let search = call(function, predicate, &format!(", {options}"));
            assert_eq!(run_knn(backend, ctx, &search).await.outcomes, [outcome], "{search}");
        }
        let search = call(function, &host_only("large"), &format!(", {options}"));
        for outcome in ["built", "hit"] {
            let run = run_knn(backend, ctx, &search).await;
            assert_eq!(run.outcomes, [outcome], "{search}");
            assert_eq!(run.exact_searches, [Some("many_rows".to_string())], "{search}");
        }
    }

    // The query lies among the 300 rows of the second file. They fill one list, and `k` is larger.
    let far = dir.path().join("region=far");
    std::fs::create_dir(&far).expect("region directory");
    write_index_vectors(&far.join("near.parquet"), 60_000, 0.0, 16_384);
    write_index_vectors(&far.join("far.parquet"), 300, 100.0, 16_384);
    let partitioned = ParquetReadOptions::default().table_partition_cols(vec![("region".into(), DataType::Utf8)]);
    ctx.register_parquet("clustered", dir.path().to_str().expect("UTF-8 path"), partitioned).await.expect("clustered");
    let vector = "d0, d1, d2, d3, d4, d5, d6, d7";
    let search = |function: &str, options: &str| {
        format!(
            "{function}(dataset => (SELECT id, {vector} FROM clustered WHERE {}), \
             queries => (SELECT id, {vector} FROM clustered WHERE region = 'far' AND d0 >= 100 AND id < 1010), \
             k => 400, metric => 'sqeuclidean'{options})",
            host_only("far")
        )
    };
    let exact = run_knn(backend, ctx, &search("cuvs_brute_force_knn", "")).await;
    for outcome in ["built", "hit"] {
        let run = run_knn(backend, ctx, &search("cuvs_ivf_flat", ", n_lists => 4, n_probes => 1")).await;
        let outcomes = run.outcomes.iter().map(String::as_str).collect::<BTreeSet<_>>();
        assert_eq!(outcomes, BTreeSet::from([outcome, "bypass(incomplete_search)"]));
        assert_eq!(run.neighbors.len(), 4_000);
        // Both files count their identifiers from the same value.
        let distances = |run: &KnnRun| run.neighbors.iter().map(|row| row.2).collect::<Vec<_>>();
        let close = distances(&run).iter().zip(distances(&exact)).all(|(left, right)| (left - right).abs() < 1e-1);
        assert!(close, "{:?} {:?}", run.neighbors, exact.neighbors);
    }
}

/// The filter follows the bound value, which the index key does not contain.
async fn a_bound_filter_value_selects_other_rows_of_the_same_index(backend: &GpuBackend, ctx: &SessionContext) {
    let (function, options) = WIDE_SEARCHES[0];
    let sql = format!(
        "SELECT neighbor_id FROM {function}({}, k => 5, metric => 'sqeuclidean', {options})",
        item_relations("items", "category = $1")
    );
    for category in ["shoes", "hats"] {
        let attempt = backend.begin_attempt(AttemptOptions::default()).expect("begin kNN attempt");
        let logical = ctx.state().create_logical_plan(&sql).await.expect("logical plan");
        let bound = logical.with_param_values(vec![ScalarValue::from(category)]).expect("bind the category");
        let plan = ctx.state().create_physical_plan(&bound).await.expect("physical plan");
        let batches = attempt
            .execute_physical_plan(plan, ctx)
            .expect("execute kNN")
            .try_collect::<Vec<_>>()
            .await
            .expect("kNN rows");
        let ids = batches
            .iter()
            .flat_map(|batch| batch.column(0).as_any().downcast_ref::<Int64Array>().expect("Int64 ids").values())
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(ids.len(), 50, "{category}");
        assert!(ids.iter().all(|id| item_category(200_000 - id) == Some(category)), "{category}: {ids:?}");
        attempt.completion().await;
        let execution = attempt.sealed_native_execution_snapshot().expect("sealed kNN execution");
        assert_eq!(execution.metrics.vector_index_cache_rows[0].outcome, "hit", "{category}");
    }
}

/// The socks lie in another list than the one that most queries probe.
async fn a_search_that_misses_kept_rows_runs_again_without_the_index(backend: &GpuBackend, ctx: &SessionContext) {
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    write_items(dir.path(), 4.0);
    register_items(ctx, "far_items", dir.path()).await;
    let relations = item_relations("far_items", "category = 'socks'");
    let call = format!("cuvs_ivf_flat({relations}, k => 5, metric => 'sqeuclidean', n_lists => 4, n_probes => 1)");
    let run = run_knn(backend, ctx, &call).await;
    assert_eq!(run.outcomes, ["built 32768/131072", "bypass(incomplete_search) 32768/131072"]);
    let brute_force = format!("cuvs_brute_force_knn({relations}, k => 5, metric => 'sqeuclidean')");
    assert_same_distances(&run.neighbors, &run_knn(backend, ctx, &brute_force).await.neighbors, &call);
}

async fn a_new_backend_loads_the_stored_indexes_and_rebuilds_the_damaged_ones() {
    let store = tempfile::tempdir().expect("index directory");
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    let path = dir.path().join("vectors.parquet");
    write_index_vectors(&path, 2_048, 0.0, 4_096);
    let calls = WIDE_SEARCHES.map(|(function, options)| {
        format!(
            "{function}(dataset => (SELECT * FROM vectors), queries => (SELECT * FROM vectors WHERE id < 1008), \
             k => 5, metric => 'sqeuclidean', {options})"
        )
    });
    let run_all = async |expected: &str| {
        let backend = cuvs_backend_builder(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024)
            .with_vector_index_store(VectorIndexStoreConfig::new(store.path().join("indexes")))
            .build()
            .expect("cuVS SQL tests require a backend-owned GPU");
        let ctx = cuvs_session(&backend);
        ctx.register_parquet("vectors", path.to_str().expect("UTF-8 path"), ParquetReadOptions::default())
            .await
            .expect("register vectors");
        let mut neighbors = Vec::new();
        for call in &calls {
            let first = run_knn(&backend, &ctx, call).await;
            assert_eq!(first.outcomes, [expected], "{call}");
            let second = run_knn(&backend, &ctx, call).await;
            assert_eq!(second.outcomes, ["hit"], "{call}");
            assert_eq!(second.neighbors, first.neighbors, "{call}");
            neighbors.push(first.neighbors);
        }
        // Closing the backend finishes the writes, which wait for the disk.
        close_cuvs_test_backend_within(backend, ctx, Duration::from_secs(120));
        neighbors
    };
    let index_files = || stored_indexes(store.path()).into_iter().map(|entry| entry.join("index")).collect::<Vec<_>>();
    let built = run_all("built").await;
    assert_eq!(index_files().len(), 3);
    assert_eq!(run_all("loaded").await, built, "a loaded index returns the neighbors of the built one");

    let damage: [(&str, Damage<'_>); 2] = [
        ("truncated", &|bytes| bytes.truncate(bytes.len() / 2)),
        ("changed", &|bytes| {
            let last = bytes.len() - 1;
            bytes[last] ^= 0xff;
        }),
    ];
    for (kind, apply) in damage {
        for path in index_files() {
            let mut bytes = std::fs::read(&path).expect("index file");
            apply(&mut bytes);
            std::fs::write(&path, bytes).expect("damaged index file");
        }
        let rebuilt = run_all("built").await;
        assert_eq!(rebuilt[0], built[0], "{kind}");
        assert_eq!(run_all("loaded").await, rebuilt, "{kind}");
    }
}

/// The entries that a backend wrote to its directory `indexes` in `parent`.
fn stored_indexes(parent: &std::path::Path) -> Vec<std::path::PathBuf> {
    std::fs::read_dir(parent.join("indexes/algeon-vector-indexes"))
        .expect("index directory")
        .map(|entry| entry.expect("index entry").path())
        .filter(|path| path.is_dir())
        .collect()
}

/// Elements of the item vectors in one row group.
const ITEM_GROUP_ELEMENTS: u64 = 16_384 * 8;

#[test]
fn sharded_search_cases() {
    // A failed case must not leave its limit to the next one.
    fn run(case: impl Future<Output = ()>) {
        set_vector_shard_element_limit_for_tests(None);
        TestRuntimeBuilder::new_current_thread().enable_all().build().expect("case runtime").block_on(case);
    }
    testing::run_named_cases(&[
        ("shards_return_the_neighbors_and_ordinals_of_one_search", || {
            run(shards_return_the_neighbors_and_ordinals_of_one_search())
        }),
        ("a_filter_applies_to_each_shard_and_its_rule_to_the_whole_dataset", || {
            run(a_filter_applies_to_each_shard_and_its_rule_to_the_whole_dataset())
        }),
        ("each_shard_is_stored_and_rebuilt_on_its_own", || run(each_shard_is_stored_and_rebuilt_on_its_own())),
    ]);
}

/// `outcome` for every one of `count` shards.
fn shard_outcomes(outcome: &str, count: usize, rows: &str) -> Vec<String> {
    (0..count).map(|shard| format!("{outcome} #{shard}/{count}{rows}")).collect()
}

/// The part of `expected` that `run` found.
fn recall(run: &KnnRun, expected: &KnnRun) -> f64 {
    let found = |run: &KnnRun| run.neighbors.iter().map(|row| (row.0, row.1)).collect::<BTreeSet<_>>();
    found(run).intersection(&found(expected)).count() as f64 / expected.neighbors.len() as f64
}

async fn shards_return_the_neighbors_and_ordinals_of_one_search() {
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    write_items(dir.path(), 0.0);
    let ctx = cuvs_session(&backend);
    register_items(&ctx, "items", dir.path()).await;
    let relations = item_relations("items", "true");
    let position_of = |run: &KnnRun| run.neighbors.iter().map(|(_, id, _)| (200_000 - id) as u64).collect::<Vec<_>>();

    // Two of the eight row groups fit, so the second shard spans both files.
    // Seven fit in the second round, which leaves a last shard without an index.
    // Its exact distances then merge with those of the index.
    for (groups, shards, indexed, metrics) in
        [(2, 4, 4, ["sqeuclidean"].as_slice()), (7, 2, 1, ["sqeuclidean", "cosine", "inner_product"].as_slice())]
    {
        for metric in metrics {
            let call = |function: &str, k: usize, options: &str| {
                format!("{function}({relations}, k => {k}, metric => '{metric}'{options})")
            };
            for k in [10, 40_000] {
                let brute_force = call("cuvs_brute_force_knn", k, "");
                set_vector_shard_element_limit_for_tests(None);
                let whole = run_knn(&backend, &ctx, &brute_force).await;
                set_vector_shard_element_limit_for_tests(Some(groups * ITEM_GROUP_ELEMENTS + 1));
                let sharded = run_knn(&backend, &ctx, &brute_force).await;
                assert_eq!(whole.neighbors.len(), 10 * k);
                assert_same_distances(&sharded.neighbors, &whole.neighbors, &brute_force);
                assert_eq!(sharded.ordinals, position_of(&sharded), "{brute_force}");
                assert!(sharded.outcomes.is_empty(), "{:?}", sharded.outcomes);
            }
            // 500 queries, so that the recall of one index varies little.
            let call = |function: &str, k: usize, options: &str| {
                call(function, k, options).replace("id > 199990", "id > 199500")
            };
            let exact = run_knn(&backend, &ctx, &call("cuvs_brute_force_knn", 10, "")).await;
            for (function, options) in WIDE_SEARCHES {
                let call = call(function, 10, &format!(", {options}"));
                set_vector_shard_element_limit_for_tests(None);
                let whole = run_knn(&backend, &ctx, &call).await;
                set_vector_shard_element_limit_for_tests(Some(groups * ITEM_GROUP_ELEMENTS + 1));
                for outcome in ["built", "hit"] {
                    let run = run_knn(&backend, &ctx, &call).await;
                    let mut expected = shard_outcomes(outcome, shards, "");
                    for (shard, row) in expected.iter_mut().enumerate().skip(indexed) {
                        *row = format!("bypass(small_shard) #{shard}/{shards}");
                    }
                    expected.sort();
                    assert_eq!(run.outcomes, expected, "{call}");
                    assert_eq!(run.neighbors.len(), 5_000, "{call}");
                    assert_eq!(run.ordinals, position_of(&run), "{call}");
                    let (sharded, whole) = (recall(&run, &exact), recall(&whole, &exact));
                    // The codebooks of two IVF-PQ shards round distances differently.
                    let margin = if function == "cuvs_ivf_pq" { 0.04 } else { 0.0 };
                    assert!(sharded + margin >= whole, "{call}: recall {sharded} below {whole}");
                }
            }
        }
    }

    // The same call with a result that leaves the GPU, and its plan.
    let call = format!("cuvs_ivf_flat({relations}, k => 10, metric => 'sqeuclidean', n_lists => 8, n_probes => 8)");
    let hosted = format!("(SELECT *, md5(CAST(neighbor_id AS VARCHAR)) AS digest FROM {call})");
    set_vector_shard_element_limit_for_tests(Some(2 * ITEM_GROUP_ELEMENTS));
    let native = run_knn(&backend, &ctx, &call).await;
    assert_eq!(run_knn(&backend, &ctx, &hosted).await.neighbors, native.neighbors);
    let plan = plan_sql(&ctx, &format!("SELECT * FROM {call}")).await;
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    assert!(rendered.contains("index_cache=eligible, dataset_shards=4"), "{rendered}");
    let no_queries = call.replace("id > 199990", "id > 200000");
    assert!(run_knn(&backend, &ctx, &no_queries).await.neighbors.is_empty());

    // Shards of a union can read one of its tables only.
    let far = tempfile::tempdir().expect("temporary Parquet directory");
    write_items(far.path(), 4.0);
    register_items(&ctx, "far_items", far.path()).await;
    let union =
        call.replace("cuvs_ivf_flat", "cuvs_brute_force_knn").replace(", n_lists => 8, n_probes => 8", "").replace(
            "FROM items WHERE true",
            "FROM items UNION ALL SELECT id, d0, d1, d2, d3, d4, d5, d6, d7 FROM far_items",
        );
    let sharded = run_knn(&backend, &ctx, &union).await;
    set_vector_shard_element_limit_for_tests(None);
    let whole = run_knn(&backend, &ctx, &union).await;
    // Both tables hold most items, so an id does not name a neighbor.
    let distances = |run: &KnnRun| run.neighbors.iter().map(|row| (row.0, row.2)).collect::<Vec<_>>();
    assert_eq!(sharded.neighbors.len(), 100);
    assert!(
        distances(&sharded)
            .iter()
            .zip(distances(&whole))
            .all(|(left, right)| { left.0 == right.0 && (left.1 - right.1).abs() < 1e-5 }),
        "{:?} {:?}",
        sharded.neighbors,
        whole.neighbors
    );
    assert!(sharded.ordinals.iter().any(|ordinal| *ordinal >= ITEM_ROWS as u64));
    for ((_, id, _), ordinal) in sharded.neighbors.iter().zip(&sharded.ordinals) {
        assert_eq!(item_id(*ordinal as i64 % ITEM_ROWS), *id, "{ordinal}");
    }

    // A shard and the whole dataset have fewer rows than `k`.
    let few = dir.path().join("few.parquet");
    write_index_vectors(&few, 40, 0.0, 16);
    ctx.register_parquet("few", few.to_str().expect("UTF-8 path"), ParquetReadOptions::default())
        .await
        .expect("register few vectors");
    let few = |function: &str, options: &str| {
        format!(
            "{function}(dataset => (SELECT * FROM few), queries => (SELECT * FROM few WHERE id < 1002), k => 60, \
                 metric => 'sqeuclidean'{options})"
        )
    };
    let whole = run_knn(&backend, &ctx, &few("cuvs_brute_force_knn", "")).await;
    assert_eq!(whole.neighbors.len(), 80);
    set_vector_shard_element_limit_for_tests(Some(16 * 8));
    for (function, options) in [("cuvs_brute_force_knn", ""), ("cuvs_cagra", ""), ("cuvs_ivf_pq", ", n_lists => 30")] {
        let run = run_knn(&backend, &ctx, &few(function, options)).await;
        assert_same_distances(&run.neighbors, &whole.neighbors, function);
        assert_eq!(run.ordinals, whole.ordinals, "{function}");
    }
    // The lists of a call are checked against all rows, as in a single search.
    let attempt = backend.begin_attempt(AttemptOptions::default()).expect("begin kNN attempt");
    let too_many_lists = format!("SELECT * FROM {}", few("cuvs_ivf_flat", ", n_lists => 41"));
    let plan = attempt.plan_sql(&ctx, &too_many_lists).await.expect("plan kNN");
    let error = attempt
        .execute_physical_plan(plan, &ctx)
        .expect("execute kNN")
        .try_collect::<Vec<_>>()
        .await
        .expect_err("41 lists for 40 rows");
    assert!(error.to_string().contains("n_lists must not exceed the evaluated dataset row count"), "{error}");
    drop(attempt);
    close_cuvs_test_backend(backend, ctx);
}

async fn a_filter_applies_to_each_shard_and_its_rule_to_the_whole_dataset() {
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    write_items(dir.path(), 0.0);
    let ctx = cuvs_session(&backend);
    register_items(&ctx, "items", dir.path()).await;
    let shoes = |row: i64| item_category(row) == Some("shoes");
    // The rows of the second case are all in the first of the four shards.
    let cases: [(&str, RowPredicate<'_>, &str); 3] = [
        ("category = 'shoes'", &shoes, "built"),
        ("id > 170000", &|row| item_id(row) > 170_000, "hit"),
        ("category = 'rare'", &|row| item_category(row) == Some("rare"), "exact"),
    ];
    for (function, options) in WIDE_SEARCHES {
        for (predicate, matches, outcome) in &cases {
            let kept = (0..ITEM_ROWS).filter(|row| matches(*row)).map(item_id).collect::<Vec<_>>();
            let relations = item_relations("items", predicate);
            let call = |function: &str, options: &str| {
                format!("{function}({relations}, k => 5, metric => 'sqeuclidean'{options})")
            };
            set_vector_shard_element_limit_for_tests(None);
            let exact = run_knn(&backend, &ctx, &call("cuvs_brute_force_knn", "")).await;
            set_vector_shard_element_limit_for_tests(Some(2 * ITEM_GROUP_ELEMENTS));
            let run = run_knn(&backend, &ctx, &call(function, &format!(", {options}"))).await;
            let context = format!("{function} {predicate}: {:?}", run.outcomes);
            let rows = format!(" {}/{ITEM_ROWS}", kept.len());
            let expected = match *outcome {
                "exact" => vec![format!("bypass(selective_filter){rows}")],
                outcome => shard_outcomes(outcome, 4, &rows),
            };
            assert_eq!(run.outcomes, expected, "{context}");
            assert_eq!(run.neighbors.len(), 10 * kept.len().min(5), "{context}");
            // A filtered search numbers the rows that pass the filter.
            for ((_, id, _), ordinal) in run.neighbors.iter().zip(&run.ordinals) {
                assert_eq!(kept.get(*ordinal as usize), Some(id), "{context}");
            }
            assert!(recall(&run, &exact) >= if function == "cuvs_ivf_pq" { 0.8 } else { 0.98 }, "{context}");
        }
    }

    // The search of the four indexes misses kept rows, so an exact one follows for some queries.
    let far = tempfile::tempdir().expect("temporary Parquet directory");
    write_items(far.path(), 4.0);
    register_items(&ctx, "far_items", far.path()).await;
    let relations = item_relations("far_items", "category = 'socks'");
    let call = format!("cuvs_ivf_flat({relations}, k => 5, metric => 'sqeuclidean', n_lists => 4, n_probes => 1)");
    let run = run_knn(&backend, &ctx, &call).await;
    let mut expected = shard_outcomes("built", 4, " 32768/131072");
    expected.push("bypass(incomplete_search) 32768/131072".to_string());
    assert_eq!(run.outcomes, expected);
    // Most queries find neighbors in the lists of some shards. The others get exact ones.
    assert_eq!(run.neighbors.len(), 50);
    let kept = (0..ITEM_ROWS).filter(|row| item_category(*row) == Some("socks")).map(item_id).collect::<Vec<_>>();
    for ((_, id, _), ordinal) in run.neighbors.iter().zip(&run.ordinals) {
        assert_eq!(kept.get(*ordinal as usize), Some(id), "{call}");
    }
    let brute_force = format!("cuvs_brute_force_knn({relations}, k => 5, metric => 'sqeuclidean')");
    let exact = run_knn(&backend, &ctx, &brute_force).await;
    assert!(recall(&run, &exact) >= 0.3, "{call}: {}", recall(&run, &exact));
    close_cuvs_test_backend(backend, ctx);
}

/// Without a cache, the shards split the rows of the filtered relation.
// This backend has another device limit, which one process installs once.
#[tokio::test]
async fn shards_of_a_filtered_relation_number_the_kept_rows() {
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    write_items(dir.path(), 0.0);
    set_vector_shard_element_limit_for_tests(Some(2 * ITEM_GROUP_ELEMENTS));
    let (backend, ctx) = cuvs_bounded_context();
    register_items(&ctx, "items", dir.path()).await;
    let relations = item_relations("items", "category = 'rare'");
    for function in ["cuvs_brute_force_knn", "cuvs_cagra"] {
        let run = run_knn(&backend, &ctx, &format!("{function}({relations}, k => 5, metric => 'sqeuclidean')")).await;
        let expected: &[&str] = if function == "cuvs_cagra" { &["bypass(cache_disabled)"] } else { &[] };
        assert_eq!(run.outcomes, expected);
        for query in run.neighbors.chunks(3).zip(run.ordinals.chunks(3)) {
            let mut rows = query.0.iter().map(|(_, id, _)| *id).zip(query.1.iter().copied()).collect::<Vec<_>>();
            rows.sort_by_key(|(_, ordinal)| *ordinal);
            assert_eq!(rows, [(item_id(17), 0), (item_id(1_900), 1), (item_id(4_000), 2)], "{function}");
        }
        assert_eq!(run.neighbors.len(), 30, "{function}");
    }
    close_cuvs_test_backend(backend, ctx);
}

async fn each_shard_is_stored_and_rebuilt_on_its_own() {
    let store = tempfile::tempdir().expect("index directory");
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    write_items(dir.path(), 0.0);
    let (function, options) = WIDE_SEARCHES[0];
    let call = format!("{function}({}, k => 5, metric => 'sqeuclidean', {options})", item_relations("items", "true"));
    set_vector_shard_element_limit_for_tests(Some(2 * ITEM_GROUP_ELEMENTS));
    // Any index of a shard fits this share, also together with the margin that a load asks for.
    let run = async || {
        // One process keeps one device limit.
        let limit_bytes = 1536 * 1024 * 1024;
        let backend = cuvs_backend_builder_with_limit(GpuExecutionMode::NativePreferred, limit_bytes, 32 * 1024 * 1024)
            .with_vector_index_store(VectorIndexStoreConfig::new(store.path().join("indexes")))
            .build()
            .expect("cuVS SQL tests require a backend-owned GPU");
        let ctx = cuvs_session(&backend);
        register_items(&ctx, "items", dir.path()).await;
        let run = run_knn(&backend, &ctx, &call).await;
        // Closing the backend finishes the writes, which wait for the disk.
        close_cuvs_test_backend_within(backend, ctx, Duration::from_secs(120));
        run
    };
    let built = run().await;
    assert_eq!(built.outcomes, shard_outcomes("built", 4, ""));
    let entries = stored_indexes(store.path());
    assert_eq!(entries.len(), 4);
    let loaded = run().await;
    assert_eq!(loaded.outcomes, shard_outcomes("loaded", 4, ""));
    assert_eq!(loaded.neighbors, built.neighbors);

    std::fs::remove_dir_all(&entries[0]).expect("remove one stored index");
    let partly = run().await;
    let count = |outcome: &str| partly.outcomes.iter().filter(|row| row.starts_with(outcome)).count();
    assert_eq!((count("built"), count("loaded")), (1, 3), "{:?}", partly.outcomes);
    assert_same_distances(&partly.neighbors, &built.neighbors, &call);

    // Only the first shard has no row of the second file.
    write_items_file(dir.path(), "b.parquet", 49_152..ITEM_ROWS, 0.0);
    let rewritten = run().await;
    assert_eq!(rewritten.outcomes, ["built #1/4", "built #2/4", "built #3/4", "loaded #0/4"]);
}

/// The cache keeps the shards that fit, and every query finds them there.
// The cache share sets the device limit, which one process installs once. The
// Parquet column cache shares it with the indexes.
#[tokio::test]
async fn shards_above_the_cache_share_leave_the_others_in_the_cache() {
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    // The first file is the first shard.
    write_items_file(dir.path(), "a.parquet", 0..32_768, 0.0);
    write_items_file(dir.path(), "b.parquet", 32_768..ITEM_ROWS, 0.0);
    let (function, options) = WIDE_SEARCHES[0];
    let relations = item_relations("items", "true");
    let call = format!("{function}({relations}, k => 5, metric => 'sqeuclidean', {options})");
    set_vector_shard_element_limit_for_tests(Some(2 * ITEM_GROUP_ELEMENTS));
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 5 * 1024 * 1024);
    let ctx = cuvs_session(&backend);
    register_items(&ctx, "items", dir.path()).await;
    let exact =
        run_knn(&backend, &ctx, &format!("cuvs_brute_force_knn({relations}, k => 5, metric => 'sqeuclidean')")).await;
    let first = run_knn(&backend, &ctx, &call).await;
    assert_same_distances(&first.neighbors, &exact.neighbors, &call);
    let mut previous = Vec::new();
    for _ in 0..3 {
        let run = run_knn(&backend, &ctx, &call).await;
        assert_same_distances(&run.neighbors, &exact.neighbors, &call);
        previous.push(run.outcomes);
    }
    let count = |outcome: &str| previous[2].iter().filter(|row| row.starts_with(outcome)).count();
    assert!(count("hit") > 0 && count("bypass(cache_share_in_use)") > 0, "{previous:?}");
    assert_eq!(count("hit") + count("bypass(cache_share_in_use)"), 4, "{previous:?}");
    assert_eq!(previous[1], previous[2]);

    // A new first file changes the first shard. Its build does not evict the
    // index of the second one, which the same search reads next.
    assert!(previous[2].contains(&"hit #1/4".to_string()), "{previous:?}");
    write_items_file(dir.path(), "a.parquet", 0..32_768, 0.0);
    let rewritten = run_knn(&backend, &ctx, &call).await;
    assert_same_distances(&rewritten.neighbors, &exact.neighbors, &call);
    assert!(rewritten.outcomes.contains(&"hit #1/4".to_string()), "{:?}", rewritten.outcomes);
    close_cuvs_test_backend(backend, ctx);
}

/// Columns of `products` that no vector search reads, with one type each.
const PRODUCT_COLUMNS: &str = "title, price, released, in_stock, tags, stars, updated";
const PRODUCT_ROWS: i64 = 40_000;

/// Writes the vectors of the items with attributes to two files of
/// 10,000-row groups. The titles start with `edition`, and `id_offset` is added
/// to the identifiers.
fn write_products(dir: &std::path::Path, edition: &str, id_offset: i64) {
    for (file, rows) in [("a.parquet", 0..30_000), ("b.parquet", 30_000..PRODUCT_ROWS)] {
        let tags = {
            let mut tags = ListBuilder::new(StringBuilder::new());
            for row in rows.clone() {
                (0..row % 3).for_each(|tag| tags.values().append_value(format!("tag {tag} of {row}")));
                tags.append(row % 11 != 0);
            }
            tags.finish()
        };
        let decimals = rows.clone().map(|row| (row % 7 != 0).then_some(i128::from(row) * 101));
        let columns = [
            (
                "id",
                Arc::new(Int64Array::from_iter_values(rows.clone().map(|row| id_offset + item_id(row)))) as ArrayRef,
            ),
            (
                "title",
                Arc::new(
                    rows.clone()
                        .map(|row| (row % 13 != 0).then(|| format!("{edition} {row}")))
                        .collect::<StringArray>(),
                ),
            ),
            (
                "price",
                Arc::new(decimals.collect::<Decimal128Array>().with_precision_and_scale(12, 2).expect("price type")),
            ),
            ("released", Arc::new(Date32Array::from_iter_values(rows.clone().map(|row| (row % 9_000) as i32)))),
            (
                "in_stock",
                Arc::new(rows.clone().map(|row| (row % 5 != 0).then_some(row % 2 == 0)).collect::<BooleanArray>()),
            ),
            ("tags", Arc::new(tags)),
            ("stars", Arc::new(Float32Array::from_iter_values(rows.clone().map(|row| (row % 50) as f32 / 10.0)))),
            (
                "updated",
                Arc::new(
                    TimestampMicrosecondArray::from_iter_values(rows.clone().map(|row| row * 1_000_003))
                        .with_timezone("UTC"),
                ),
            ),
        ]
        .into_iter()
        .map(|(name, column)| (name.to_string(), column))
        .chain((0..8_i64).map(|dim| {
            let values = rows.clone().map(|row| item_coordinate(row, dim));
            (format!("d{dim}"), Arc::new(Float32Array::from_iter_values(values)) as ArrayRef)
        }));
        let batch = RecordBatch::try_from_iter_with_nullable(columns.map(|(name, column)| {
            let nullable = !matches!(name.as_str(), "id" | "released" | "stars" | "updated") && !name.starts_with('d');
            (name, column, nullable)
        }))
        .expect("product batch");
        let properties = WriterProperties::builder().set_max_row_group_row_count(Some(10_000)).build();
        let file = File::create(dir.join(file)).expect("create products");
        let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(properties)).expect("writer");
        writer.write(&batch).expect("write products");
        writer.close().expect("finish products");
    }
}

/// The rows of `batches` as text, all columns in order.
fn text_rows(batches: &[RecordBatch]) -> Vec<Vec<String>> {
    let options = FormatOptions::new().with_null("NULL");
    let mut rows = Vec::new();
    for batch in batches {
        let columns = batch
            .columns()
            .iter()
            .map(|column| ArrayFormatter::try_new(column.as_ref(), &options).expect("text format"))
            .collect::<Vec<_>>();
        rows.extend(
            (0..batch.num_rows()).map(|row| columns.iter().map(|column| column.value(row).to_string()).collect()),
        );
    }
    rows
}

/// Rows of `sql` as text, with the index cache outcomes and the number of
/// Parquet columns that its attempt read.
async fn run_text(
    backend: &GpuBackend,
    ctx: &SessionContext,
    sql: &str,
    options: AttemptOptions,
    after_planning: impl FnOnce(),
) -> Result<(Vec<Vec<String>>, Vec<String>, usize), DataFusionError> {
    let attempt = backend.begin_attempt(options).expect("begin attempt");
    let plan = attempt.plan_sql(ctx, sql).await?;
    after_planning();
    let batches = attempt.execute_physical_plan(plan, ctx)?.try_collect::<Vec<_>>().await?;
    attempt.completion().await;
    let execution = attempt.sealed_native_execution_snapshot().expect("sealed execution");
    let outcomes = execution
        .metrics
        .vector_index_cache_rows
        .iter()
        .map(|row| match &row.bypass_reason {
            Some(reason) => format!("{}({reason})", row.outcome),
            None => row.outcome.clone(),
        })
        .collect();
    Ok((text_rows(&batches), outcomes, execution.metrics.read_columns))
}

/// The attributes of every product by its id, read without a GPU function.
async fn product_attributes(dir: &std::path::Path) -> BTreeMap<String, Vec<String>> {
    let ctx = SessionContext::new();
    register_items(&ctx, "products", dir).await;
    let sql = format!("SELECT id, {PRODUCT_COLUMNS} FROM products");
    let batches = ctx.sql(&sql).await.expect("plan products").collect().await.expect("products");
    text_rows(&batches).into_iter().map(|mut row| (row.remove(0), row)).collect()
}

fn quoted_list(columns: &str) -> String {
    let names = columns.split(", ").map(|column| format!("'{column}'")).collect::<Vec<_>>();
    format!("[{}]", names.join(", "))
}

#[test]
fn passthrough_column_cases() {
    fn run(case: impl Future<Output = ()>) {
        set_vector_shard_element_limit_for_tests(None);
        TestRuntimeBuilder::new_current_thread().enable_all().build().expect("case runtime").block_on(case);
    }
    testing::run_named_cases(&[
        ("neighbors_carry_the_columns_of_their_dataset_and_query_rows", || {
            run(neighbors_carry_the_columns_of_their_dataset_and_query_rows())
        }),
        ("filtered_passthrough_columns_keep_their_guard", || run(filtered_passthrough_columns_keep_their_guard())),
        ("repeated_columns_and_index_come_from_one_version_of_a_file", || {
            run(repeated_columns_and_index_come_from_one_version_of_a_file())
        }),
        ("results_with_one_or_more_rows_per_input_row_carry_its_columns", || {
            run(results_with_one_or_more_rows_per_input_row_carry_its_columns())
        }),
    ]);
}

async fn neighbors_carry_the_columns_of_their_dataset_and_query_rows() {
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    write_products(dir.path(), "product", 0);
    let ctx = cuvs_session(&backend);
    register_items(&ctx, "products", dir.path()).await;
    let attributes = product_attributes(dir.path()).await;
    let vector = "d0, d1, d2, d3, d4, d5, d6, d7";
    let query_columns = "title AS query_title, tags AS query_tags";
    let functions = [("cuvs_brute_force_knn", "")]
        .into_iter()
        .chain(WIDE_SEARCHES.map(|(function, options)| (function, options)))
        .collect::<Vec<_>>();
    // Three of the four row groups fit in the second round, so the last shard is searched exactly.
    for (shard_elements, shards) in [(None, 1), (Some(3 * 10_000 * 8), 2)] {
        set_vector_shard_element_limit_for_tests(shard_elements);
        for (function, options) in &functions {
            let cached = *function != "cuvs_brute_force_knn";
            // The first search builds the index, the others find it.
            let mut first = true;
            let mut columns_of_build = 0;
            for predicate in
                ["true", "true", "in_stock IS NOT NULL", "released < 8000 AND title IS NOT NULL", "id > 199950"]
            {
                let separator = if options.is_empty() { "" } else { ", " };
                let call = |attributes: &str, passthrough: &str| {
                    format!(
                        "{function}(dataset => (SELECT id, {attributes}{vector} FROM products WHERE {predicate}), \
                         queries => (SELECT id, {query_columns}, {vector} FROM products WHERE id > 199980), \
                         k => 7, metric => 'sqeuclidean', queries_columns => ['query_title', 'query_tags']\
                         {passthrough}{separator}{options})"
                    )
                };
                let with_columns = call(
                    &format!("{PRODUCT_COLUMNS}, "),
                    &format!(", dataset_columns => {}", quoted_list(PRODUCT_COLUMNS)),
                );
                let sql = format!(
                    "SELECT neighbor_id, {PRODUCT_COLUMNS}, query_id, query_title, query_tags, query_ordinal, rank \
                     FROM {with_columns} ORDER BY query_ordinal, rank"
                );
                let (rows, outcomes, read_columns) =
                    run_text(&backend, &ctx, &sql, AttemptOptions::default(), || {}).await.expect(&with_columns);
                let context = format!("{with_columns}: {outcomes:?}");
                assert_eq!(rows.len(), 20 * 7, "{context}");
                for row in &rows {
                    assert_eq!(row[1..8], attributes[&row[0]], "{context}");
                    let query = &attributes[&row[8]];
                    assert_eq!(row[9..11], [query[0].clone(), query[4].clone()], "{context}");
                }
                if cached {
                    let indexed = if std::mem::take(&mut first) { "built" } else { "hit" };
                    let expected = match (predicate, shards) {
                        ("id > 199950", _) => vec!["bypass(selective_filter)"],
                        (_, 2) if indexed == "built" => vec!["built", "bypass(small_shard)"],
                        (_, 2) => vec!["bypass(small_shard)", "hit"],
                        _ => vec![indexed],
                    };
                    if indexed == "built" {
                        columns_of_build = read_columns;
                    } else if predicate == "true" {
                        // A hit reads neither the id nor the eight coordinates from the two files.
                        let saved = columns_of_build - read_columns;
                        assert_eq!(saved, 2 * 9, "{context}");
                    }
                    let distinct = outcomes.iter().map(String::as_str).collect::<BTreeSet<_>>();
                    assert_eq!(distinct.into_iter().collect::<Vec<_>>(), expected, "{context}");
                }

                // Joining the plain result back to the table gives the same rows.
                let selected =
                    PRODUCT_COLUMNS.split(", ").map(|column| format!("p.{column}")).collect::<Vec<_>>().join(", ");
                let join_back = format!(
                    "SELECT neighbor_id, {selected}, query_id, query_title, query_tags, query_ordinal, rank \
                     FROM {} n JOIN products p ON p.id = n.neighbor_id ORDER BY query_ordinal, rank",
                    call("", "")
                );
                if cached && predicate == "id > 199950" || !cached || shards == 1 {
                    let (joined, ..) =
                        run_text(&backend, &ctx, &join_back, AttemptOptions::default(), || {}).await.expect(&join_back);
                    assert_eq!(rows, joined, "{context}");
                }
            }
        }
    }
    set_vector_shard_element_limit_for_tests(None);

    let (function, options) = WIDE_SEARCHES[0];
    let call = format!(
        "{function}(dataset => (SELECT id, title, price, {vector} FROM products), \
         queries => (SELECT id, {vector} FROM products WHERE id > 199980), k => 7, metric => 'sqeuclidean', \
         dataset_columns => ['title', 'price'], {options})"
    );
    let plan = plan_sql(&ctx, &format!("SELECT * FROM {call}")).await;
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        rendered.contains("passthrough_columns=[dataset.title, dataset.price], index_cache=eligible"),
        "{rendered}"
    );
    let names = plan.schema().fields().iter().map(|field| field.name().clone()).collect::<Vec<_>>();
    assert_eq!(names[6..], ["title", "price"]);
    assert_eq!(plan.schema().field(7), &Field::new("price", DataType::Decimal128(12, 2), true));

    // The branches of a union, and a column that only the directory names state.
    let regions = tempfile::tempdir().expect("temporary Parquet directory");
    for region in ["east", "west"] {
        let path = regions.path().join(format!("region={region}"));
        std::fs::create_dir(&path).expect("region directory");
        write_products(&path, region, if region == "west" { 1_000_000 } else { 0 });
    }
    let partitioned = ParquetReadOptions::default().table_partition_cols(vec![("region".into(), DataType::Utf8)]);
    ctx.register_parquet("regions", regions.path().to_str().expect("UTF-8 path"), partitioned).await.expect("regions");
    let without_columns = format!(
        "{function}(dataset => (SELECT id, {vector} FROM regions), \
         queries => (SELECT id, {vector} FROM products WHERE id > 199980), k => 8, metric => 'sqeuclidean', {options})"
    );
    assert_eq!(run_knn(&backend, &ctx, &without_columns).await.outcomes, ["built"]);
    for (dataset, column, outcomes_of_calls) in [
        // The index does not depend on a column that the result repeats.
        (format!("SELECT id, region AS place, {vector} FROM regions"), "place", ["hit", "hit"]),
        (
            format!(
                "SELECT id, 'east' AS place, title, {vector} FROM regions WHERE region = 'east' \
                 UNION ALL SELECT id, 'west', title, {vector} FROM regions WHERE region = 'west'"
            ),
            "title",
            ["built", "hit"],
        ),
    ] {
        let call = format!(
            "{function}(dataset => (SELECT id, {column}, {vector} FROM ({dataset})), \
             queries => (SELECT id, {vector} FROM products WHERE id > 199980), k => 8, metric => 'sqeuclidean', \
             dataset_columns => ['{column}'], {options})"
        );
        let sql = format!("SELECT neighbor_id, {column} FROM {call}");
        for outcome in outcomes_of_calls {
            let (rows, outcomes, _) =
                run_text(&backend, &ctx, &sql, AttemptOptions::default(), || {}).await.expect(&call);
            assert_eq!(outcomes, [outcome], "{call}");
            assert_eq!(rows.len(), 160, "{call}");
            for row in rows.iter().filter(|row| row[1] != "NULL") {
                let region = if row[0].len() == 7 { "west" } else { "east" };
                assert!(row[1].starts_with(region), "{row:?}");
            }
        }
    }

    // A dataset without files has its columns on the device, or is staged on the host.
    for dataset in [
        "SELECT * FROM products ORDER BY id LIMIT 30000".to_string(),
        format!(
            "SELECT p.id, upper(q.title) AS title, p.price, p.{} FROM products p JOIN products q ON p.id = q.id",
            vector.replace(", ", ", p.")
        ),
    ] {
        let call = format!(
            "{function}(dataset => (SELECT id, title, price, {vector} FROM ({dataset})), \
             queries => (SELECT id, {vector} FROM products WHERE id > 199980), k => 7, metric => 'sqeuclidean', \
             dataset_columns => ['title', 'price'], {options})"
        );
        let sql = format!("SELECT neighbor_id, title, price FROM {call}");
        let (rows, outcomes, _) = run_text(&backend, &ctx, &sql, AttemptOptions::default(), || {}).await.expect(&call);
        assert_eq!(rows.len(), 140, "{outcomes:?}");
        assert!(outcomes.iter().all(|outcome| outcome.starts_with("bypass")), "{outcomes:?}");
        for row in rows {
            let expected = &attributes[&row[0]];
            assert!(row[1].eq_ignore_ascii_case(&expected[0]) && row[2] == expected[1], "{row:?} {expected:?}");
        }
    }
    close_cuvs_test_backend(backend, ctx);
}

async fn filtered_passthrough_columns_keep_their_guard() {
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    let rows = 0..48_000;
    let quantities = rows.clone().map(|row| match row % 4 {
        0 => Some(0),
        1 => Some(2),
        2 => Some(5),
        _ => None,
    });
    let batch = RecordBatch::try_from_iter_with_nullable([
        ("id", Arc::new(Int64Array::from_iter_values(rows.clone())) as ArrayRef, false),
        ("quantity", Arc::new(quantities.collect::<Int64Array>()), true),
        ("d0", Arc::new(Float32Array::from_iter_values(rows.clone().map(|row| item_coordinate(row, 0)))), false),
        ("d1", Arc::new(Float32Array::from_iter_values(rows.map(|row| item_coordinate(row, 1)))), false),
    ])
    .expect("dataset batch");
    let file = File::create(dir.path().join("items.parquet")).expect("create items");
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).expect("writer");
    writer.write(&batch).expect("write items");
    writer.close().expect("finish items");
    let ctx = cuvs_session(&backend);
    register_items(&ctx, "items", dir.path()).await;

    let (function, options) = WIDE_SEARCHES[0];
    let queries = "queries => (SELECT id, d0, d1 FROM items WHERE id < 4 AND quantity <> 0)";
    let whole = format!(
        "{function}(dataset => (SELECT id, d0, d1 FROM items), {queries}, k => 1, metric => 'sqeuclidean', {options})"
    );
    assert_eq!(run_knn(&backend, &ctx, &whole).await.outcomes, ["built"]);

    let sql = format!(
        "SELECT neighbor_id, query_id, ratio FROM {function}(\
         dataset => (SELECT id, d0, d1, 100 / quantity AS ratio FROM items WHERE quantity <> 0), \
         {queries}, k => 1, metric => 'sqeuclidean', dataset_columns => ['ratio'], {options}) ORDER BY query_id"
    );
    let (rows, outcomes, _) =
        run_text(&backend, &ctx, &sql, AttemptOptions::default(), || {}).await.expect("filtered passthrough");
    assert_eq!(outcomes, ["bypass(filtered_input)"]);
    assert_eq!(rows, [["1", "1", "50"], ["2", "2", "20"]]);
    close_cuvs_test_backend(backend, ctx);
}

/// Both versions of the table have the same vectors. A title belongs to the
/// identifiers of its own version.
async fn repeated_columns_and_index_come_from_one_version_of_a_file() {
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    let vector = "d0, d1, d2, d3, d4, d5, d6, d7";
    for (table, predicate, shard_elements) in
        [("whole", "true", None), ("filtered", "in_stock IS NOT NULL", None), ("sharded", "true", Some(3 * 10_000 * 8))]
    {
        let path = dir.path().join(table);
        std::fs::create_dir(&path).expect("table directory");
        write_products(&path, "first", 0);
        set_vector_shard_element_limit_for_tests(shard_elements);
        let ctx = cuvs_session(&backend);
        register_items(&ctx, table, &path).await;
        let sql = format!(
            "SELECT neighbor_id, title FROM cuvs_ivf_flat(\
             dataset => (SELECT id, title, {vector} FROM {table} WHERE {predicate}), \
             queries => (SELECT id, {vector} FROM {table} ORDER BY id DESC LIMIT 20), \
             k => 5, metric => 'sqeuclidean', n_lists => 8, n_probes => 8, dataset_columns => ['title'])"
        );
        let run = async || {
            let (rows, outcomes, _) =
                run_text(&backend, &ctx, &sql, AttemptOptions::default(), || {}).await.expect(table);
            assert_eq!(rows.len(), 100, "{table}: {outcomes:?}");
            for row in rows.iter().filter(|row| row[1] != "NULL") {
                assert_eq!(row[1].starts_with("second"), row[0].len() == 7, "{table}: {row:?} {outcomes:?}");
            }
            outcomes
        };
        let has = |outcomes: &[String], outcome: &str| outcomes.iter().any(|other| other == outcome);
        let built = run().await;
        assert!(has(&built, "built"), "{table}: {built:?}");
        // The index of the planned version is found, but its columns are gone.
        let changed = run_text(&backend, &ctx, &sql, AttemptOptions::default(), || {
            write_products(&path, "second", 1_000_000);
        });
        assert_source_changed(&changed.await.expect_err("the columns changed"), table);
        for outcome in ["built", "hit"] {
            let outcomes = run().await;
            assert!(has(&outcomes, outcome), "{table}: {outcomes:?}");
        }
        drop(ctx);
    }
    set_vector_shard_element_limit_for_tests(None);
    let ctx = cuvs_session(&backend);
    close_cuvs_test_backend(backend, ctx);
}

async fn results_with_one_or_more_rows_per_input_row_carry_its_columns() {
    let backend = cuvs_test_backend(GpuExecutionMode::NativePreferred, 1024 * 1024 * 1024);
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    write_products(dir.path(), "product", 0);
    let ctx = cuvs_session(&backend);
    register_items(&ctx, "products", dir.path()).await;
    let attributes = product_attributes(dir.path()).await;
    let input = format!("(SELECT id, d0, d1, d2, {PRODUCT_COLUMNS} FROM products WHERE id > 199000)");
    let columns = quoted_list(PRODUCT_COLUMNS);
    for (call, rows_per_input) in [
        (
            format!(
                "cuvs_kmeans(input => {input}, n_clusters => 4, metric => 'sqeuclidean', input_columns => {columns})"
            ),
            1,
        ),
        (format!("cuvs_pca(input => {input}, n_components => 2, input_columns => {columns})"), 1),
        (format!("cuvs_top_k(input => {input}, k => 2, select => 'max', input_columns => {columns})"), 2),
    ] {
        let sql = format!("SELECT id, {PRODUCT_COLUMNS} FROM {call}");
        let (rows, ..) = run_text(&backend, &ctx, &sql, AttemptOptions::default(), || {}).await.expect(&call);
        assert_eq!(rows.len(), 1_000 * rows_per_input, "{call}");
        assert!(rows.iter().all(|row| row[1..] == attributes[&row[0]]), "{call}");
    }
    let axis = |name: &str, ids: &str| {
        format!("(SELECT id, d0, d1, title AS {name}_title, tags AS {name}_tags FROM products WHERE {ids})")
    };
    let call = format!(
        "cuvs_pairwise_distance(x => {}, y => {}, metric => 'sqeuclidean', x_columns => ['x_title', 'x_tags'], y_columns => ['y_tags', 'y_title'])",
        axis("x", "id > 199990"),
        axis("y", "id < 160020")
    );
    let sql = format!("SELECT x_id, x_title, x_tags, y_id, y_title, y_tags FROM {call}");
    let (rows, ..) = run_text(&backend, &ctx, &sql, AttemptOptions::default(), || {}).await.expect(&call);
    assert_eq!(rows.len(), 10 * 19);
    for row in rows {
        let (x, y) = (&attributes[&row[0]], &attributes[&row[3]]);
        assert_eq!((&row[1], &row[2], &row[4], &row[5]), (&x[0], &x[4], &y[0], &y[4]));
    }
    // No row, but the columns of the call.
    let empty = "SELECT * FROM cuvs_top_k(input => (SELECT id, d0, d1, tags, title FROM products WHERE id < 0), \
                 k => 1, select => 'min', input_columns => ['tags', 'title'])";
    let plan = plan_sql(&ctx, empty).await;
    let names = plan.schema().fields().iter().map(|field| field.name().clone()).collect::<Vec<_>>();
    assert_eq!(names[5..], ["tags", "title"]);
    let batches = collect(plan, ctx.task_ctx()).await.expect("empty result");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    close_cuvs_test_backend(backend, ctx);
}

async fn a_disabled_cache_is_reported_and_keeps_the_query_local_index() {
    let (backend, ctx) = cuvs_bounded_context();
    let dir = tempfile::tempdir().expect("temporary Parquet directory");
    let path = dir.path().join("vectors.parquet");
    write_index_vectors(&path, 512, 0.0, 4_096);
    ctx.register_parquet("vectors", path.to_str().expect("UTF-8 path"), ParquetReadOptions::default())
        .await
        .expect("register vectors");
    for _ in 0..2 {
        let run = run_knn(
            &backend,
            &ctx,
            "cuvs_ivf_flat(dataset => (SELECT * FROM vectors), queries => (SELECT * FROM vectors WHERE id = 1007),              k => 1, metric => 'sqeuclidean', n_lists => 4, n_probes => 4)",
        )
        .await;
        assert_eq!(run.outcomes, ["bypass(cache_disabled)"]);
        assert_eq!(run.neighbors, [(1_007, 1_007, 0.0)]);
    }

    // The filter leaves fewer rows than the call has lists, or few enough for an exact search.
    let items = tempfile::tempdir().expect("temporary Parquet directory");
    write_items(items.path(), 0.0);
    register_items(&ctx, "items", items.path()).await;
    for (predicate, options, exact_search) in [
        ("category = 'rare'", "n_lists => 8", "used"),
        ("category = 'shoes'", "n_lists => 40000, n_probes => 40000", "used"),
        ("category = 'shoes'", "n_lists => 8, n_probes => 8", "many_rows"),
    ] {
        let relations = item_relations("items", predicate);
        let search = format!("cuvs_ivf_flat({relations}, k => 5, metric => 'sqeuclidean', {options})");
        let run = run_knn(&backend, &ctx, &search).await;
        assert_eq!(run.outcomes, ["bypass(cache_disabled)"], "{search}");
        assert_eq!(run.exact_searches, [Some(exact_search.to_string())], "{search}");
        let brute_force = format!("cuvs_brute_force_knn({relations}, k => 5, metric => 'sqeuclidean')");
        assert_same_distances(&run.neighbors, &run_knn(&backend, &ctx, &brute_force).await.neighbors, &search);
        // Without a cache, the plan does not read the rows that the filter rejects.
        let plan = plan_sql(&ctx, &format!("SELECT * FROM {search}")).await;
        let rendered = displayable(plan.as_ref()).indent(false).to_string();
        assert!(rendered.contains("index_cache=bypass(cache_disabled)"), "{rendered}");
        assert_eq!(find_cuvs_exec(plan.as_ref()).expect("cuVS call").children().len(), 2, "{rendered}");
    }
    close_cuvs_test_backend(backend, ctx);
}

/// K-means reads the CTE's columns; the join reads the same columns again.
const KMEANS_JOIN_SQL: &str = "WITH centers AS (\
       SELECT id, CAST(SUM(d0) AS REAL) AS d0, CAST(SUM(d1) AS REAL) AS d1 FROM shared_points GROUP BY id), \
     assignments AS (\
       SELECT id, cluster_id FROM cuvs_kmeans(\
         input => (SELECT id, d0, d1 FROM centers ORDER BY id), n_clusters => 2, metric => 'sqeuclidean', init => 'kmeans++')) \
     SELECT COUNT(*) AS members, SUM(c.d0) AS d0_total, SUM(c.d1) AS d1_total \
     FROM assignments a JOIN centers c ON c.id = a.id \
     GROUP BY a.cluster_id ORDER BY d0_total";

/// `personas` is inlined twice, so K-means and its input run under both the
/// top-k input and the final join. The three feature-only copies of
/// `centers` match; the final join also needs `n`, so its copy differs.
const NESTED_PERSONAS_SQL: &str = "WITH centers AS (\
       SELECT id, CAST(SUM(d0) AS REAL) AS d0, CAST(SUM(d1) AS REAL) AS d1, COUNT(*) AS n \
       FROM shared_points GROUP BY id), \
     assignments AS (\
       SELECT id, cluster_id FROM cuvs_kmeans(\
         input => (SELECT id, d0, d1 FROM centers ORDER BY id), n_clusters => 2, metric => 'sqeuclidean', init => 'kmeans++')), \
     personas AS (\
       SELECT a.cluster_id AS id, COUNT(*) AS members, SUM(c.n) AS rows, \
         CAST(AVG(c.d0) AS REAL) AS d0, CAST(AVG(c.d1) AS REAL) AS d1 \
       FROM assignments a JOIN centers c ON c.id = a.id GROUP BY a.cluster_id), \
     leading AS (\
       SELECT id, position, value FROM cuvs_top_k(\
         input => (SELECT id, d0, d1 FROM personas ORDER BY id), k => 1, select => 'max')) \
     SELECT p.members, CAST(p.rows AS DOUBLE) AS rows, CAST(l.value AS DOUBLE) AS value \
     FROM leading l JOIN personas p ON p.id = l.id ORDER BY value";

/// Registers eight ids with two rows each around (0, 1) and (10, 11), so
/// K-means assigns the same two clusters on every run.
async fn register_shared_points(ctx: &SessionContext, dir: &std::path::Path) {
    let path = dir.join("shared_points.parquet");
    let schema = wide_vector_schema("id");
    let ids = (0..16).map(|row| row % 8).collect::<Vec<i64>>();
    let d0 = ids.iter().map(|id| if *id < 4 { 0.0 } else { 10.0 }).collect::<Vec<f32>>();
    let d1 = ids.iter().map(|id| if *id < 4 { 1.0 } else { 11.0 }).collect::<Vec<f32>>();
    let batch = wide_vector_batch(Arc::clone(&schema), "id", &ids, &d0, &d1);
    let mut writer = ArrowWriter::try_new(File::create(&path).expect("create Parquet fixture"), schema, None)
        .expect("create Parquet writer");
    writer.write(&batch).expect("write Parquet fixture");
    writer.close().expect("finish Parquet fixture");
    ctx.register_parquet("shared_points", path.to_str().expect("UTF-8 Parquet path"), ParquetReadOptions::default())
        .await
        .expect("register shared points");
}

fn shared_cte_rows(batches: &[RecordBatch]) -> Vec<(i64, f64, f64)> {
    batches
        .iter()
        .flat_map(|batch| {
            let members = batch.column(0).as_any().downcast_ref::<Int64Array>().expect("member count");
            let first = batch.column(1).as_any().downcast_ref::<Float64Array>().expect("first total");
            let second = batch.column(2).as_any().downcast_ref::<Float64Array>().expect("second total");
            (0..batch.num_rows())
                .map(|row| (members.value(row), first.value(row), second.value(row)))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Runs `sql` natively and returns its rows, the largest number of units
/// that read one shared producer, and the Parquet file scans it made.
async fn run_shared_cte_natively(sql: &str, dir: &std::path::Path) -> (Vec<(i64, f64, f64)>, usize, usize) {
    let (backend, ctx) = cuvs_bounded_context();
    register_shared_points(&ctx, dir).await;
    let attempt = backend.begin_attempt(AttemptOptions::default()).expect("begin cuVS attempt");
    let completion = attempt.completion();
    let plan = attempt.plan_sql(&ctx, sql).await.expect("plan the shared CTE");
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    let shared_consumers = rendered
        .split("shared_consumers=")
        .skip(1)
        .filter_map(|tail| tail.split(',').next()?.parse::<usize>().ok())
        .max()
        .unwrap_or(0);
    let mut stream = attempt.execute_physical_plan(plan, &ctx).expect("execute the shared CTE");
    let mut batches = Vec::new();
    while let Some(batch) = stream.next().await {
        batches.push(batch.expect("shared CTE batch"));
    }
    drop(stream);
    let _report = completion.await;
    let parquet_files =
        attempt.sealed_native_execution_snapshot().expect("sealed native execution snapshot").metrics.parquet_files;
    drop(attempt);
    close_cuvs_test_backend(backend, ctx);
    (shared_cte_rows(&batches), shared_consumers, parquet_files)
}

/// Runs `sql` with only GPU functions native: DataFusion computes the CTE
/// once for each reader.
async fn run_shared_cte_functions_only(sql: &str, dir: &std::path::Path) -> Vec<(i64, f64, f64)> {
    let (backend, ctx) = cuvs_bounded_context_with_mode(GpuExecutionMode::FunctionsOnly);
    register_shared_points(&ctx, dir).await;
    let batches = collect(plan_sql(&ctx, sql).await, ctx.task_ctx()).await.expect("functions-only run");
    close_cuvs_test_backend(backend, ctx);
    shared_cte_rows(&batches)
}

#[tokio::test]
async fn cte_aggregate_read_by_gpu_function_inputs_and_joins_is_computed_once() {
    let temp_dir = tempfile::tempdir().expect("temporary Parquet directory");

    // The root and the K-means input read one aggregate of the points, so
    // the file is scanned once.
    let (rows, shared_consumers, parquet_files) = run_shared_cte_natively(KMEANS_JOIN_SQL, temp_dir.path()).await;
    assert_eq!((shared_consumers, parquet_files), (2, 1));
    assert_eq!(rows, [(4, 0.0, 8.0), (4, 80.0, 88.0)]);
    assert_eq!(run_shared_cte_functions_only(KMEANS_JOIN_SQL, temp_dir.path()).await, rows);

    // Both K-means inputs and the top-k input read one aggregate inside
    // nested units; the final join's own copy is the second scan.
    let (rows, shared_consumers, parquet_files) = run_shared_cte_natively(NESTED_PERSONAS_SQL, temp_dir.path()).await;
    assert_eq!((shared_consumers, parquet_files), (3, 2));
    assert_eq!(rows, [(4, 8.0, 2.0), (4, 8.0, 22.0)]);
    assert_eq!(run_shared_cte_functions_only(NESTED_PERSONAS_SQL, temp_dir.path()).await, rows);
}

/// Both references of the `km` CTE read one K-means call site.
const KMEANS_SELF_JOIN_SQL: &str = "WITH km AS (\
       SELECT id, cluster_id FROM cuvs_kmeans(\
         input => (SELECT id, d0, d1 FROM cluster_points), n_clusters => 2, metric => 'sqeuclidean', max_iterations => 5, init => 'random')) \
     SELECT COUNT(*) AS rows_joined, SUM(CASE WHEN a.cluster_id <> b.cluster_id THEN 1 ELSE 0 END) AS disagreeing \
     FROM km a JOIN km b ON a.id = b.id";

/// Two call sites with identical text.
const KMEANS_TWO_CALLS_SQL: &str = "SELECT COUNT(*) AS rows_joined, \
       SUM(CASE WHEN a.cluster_id <> b.cluster_id THEN 1 ELSE 0 END) AS disagreeing \
     FROM cuvs_kmeans(\
         input => (SELECT id, d0, d1 FROM cluster_points), n_clusters => 2, metric => 'sqeuclidean', max_iterations => 5, init => 'random') a \
     JOIN cuvs_kmeans(\
         input => (SELECT id, d0, d1 FROM cluster_points), n_clusters => 2, metric => 'sqeuclidean', max_iterations => 5, init => 'random') b \
       ON a.id = b.id";

/// Registers 64 points with unique ids, half at (0, 1) and half at (10, 11).
async fn register_cluster_points(ctx: &SessionContext, dir: &std::path::Path) {
    let path = dir.join("cluster_points.parquet");
    let schema = wide_vector_schema("id");
    let ids = (0..64).collect::<Vec<i64>>();
    let d0 = ids.iter().map(|id| if *id < 32 { 0.0 } else { 10.0 }).collect::<Vec<f32>>();
    let d1 = ids.iter().map(|id| if *id < 32 { 1.0 } else { 11.0 }).collect::<Vec<f32>>();
    let batch = wide_vector_batch(Arc::clone(&schema), "id", &ids, &d0, &d1);
    let mut writer = ArrowWriter::try_new(File::create(&path).expect("create Parquet fixture"), schema, None)
        .expect("create Parquet writer");
    writer.write(&batch).expect("write Parquet fixture");
    writer.close().expect("finish Parquet fixture");
    ctx.register_parquet("cluster_points", path.to_str().expect("UTF-8 Parquet path"), ParquetReadOptions::default())
        .await
        .expect("register cluster points");
}

/// Runs `sql` under `mode` in one attempt and returns its joined and
/// disagreeing row counts with the number of vector algorithm tasks executed.
async fn run_kmeans_join(mode: GpuExecutionMode, sql: &str, dir: &std::path::Path) -> (i64, i64, usize) {
    let (backend, ctx) = cuvs_bounded_context_with_mode(mode);
    register_cluster_points(&ctx, dir).await;
    let attempt = backend.begin_attempt(AttemptOptions::default()).expect("begin cuVS attempt");
    let completion = attempt.completion();
    let plan = attempt.plan_sql(&ctx, sql).await.expect("plan the K-means join");
    let mut stream = attempt.execute_physical_plan(plan, &ctx).expect("execute the K-means join");
    let mut batches = Vec::new();
    while let Some(batch) = stream.next().await {
        batches.push(batch.expect("K-means join batch"));
    }
    drop(stream);
    let _report = completion.await;
    let metrics = attempt.sealed_native_execution_snapshot().expect("sealed native execution snapshot").metrics;
    let vector_tasks = metrics
        .task_operator_rows
        .iter()
        .filter(|row| row.operator_kind == "vector_algorithm")
        .map(|row| row.task_count)
        .sum::<usize>();
    drop(attempt);
    close_cuvs_test_backend(backend, ctx);
    let [batch] = batches.as_slice() else {
        panic!("the aggregate returns one batch: {batches:?}");
    };
    let count = |column: usize| batch.column(column).as_any().downcast_ref::<Int64Array>().expect("count").value(0);
    (count(0), count(1), vector_tasks)
}

#[tokio::test]
async fn kmeans_cte_references_read_one_evaluation_and_separate_calls_do_not() {
    let temp_dir = tempfile::tempdir().expect("temporary Parquet directory");
    // A native join reads one K-means producer for both references.
    assert_eq!(
        run_kmeans_join(GpuExecutionMode::NativePreferred, KMEANS_SELF_JOIN_SQL, temp_dir.path()).await,
        (64, 0, 1)
    );
    // A CPU join reads two host occurrences that replay one evaluation.
    assert_eq!(
        run_kmeans_join(GpuExecutionMode::FunctionsOnly, KMEANS_SELF_JOIN_SQL, temp_dir.path()).await,
        (64, 0, 1)
    );
    for mode in [GpuExecutionMode::NativePreferred, GpuExecutionMode::FunctionsOnly] {
        let (rows_joined, _, vector_tasks) = run_kmeans_join(mode, KMEANS_TWO_CALLS_SQL, temp_dir.path()).await;
        assert_eq!((rows_joined, vector_tasks), (64, 2), "identical call sites evaluate independently under {mode:?}");
    }
}

fn cuvs_test_backend_with_mode(mode: GpuExecutionMode) -> GpuBackend {
    cuvs_test_backend(mode, 0)
}

fn cuvs_test_backend(mode: GpuExecutionMode, cache_cap_bytes: u64) -> GpuBackend {
    cuvs_backend_builder(mode, cache_cap_bytes).build().expect("cuVS SQL tests require a backend-owned GPU")
}

fn cuvs_backend_builder(mode: GpuExecutionMode, cache_cap_bytes: u64) -> GpuBackendBuilder {
    cuvs_backend_builder_with_limit(mode, 512 * 1024 * 1024 + cache_cap_bytes, cache_cap_bytes)
}

fn cuvs_backend_builder_with_limit(
    mode: GpuExecutionMode,
    limit_bytes: u64,
    cache_cap_bytes: u64,
) -> GpuBackendBuilder {
    let profile = GpuDeviceProfile::new(0)
        .with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes })
        .with_cache_cap_bytes(cache_cap_bytes);
    let device = GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive);
    GpuBackend::builder()
        .with_execution_mode(mode)
        .with_native_execution_config(NativeExecutionConfig::new(
            SourceChunking::try_new(256 * 1024 * 1024, 1, 3, 1).expect("valid source chunking"),
        ))
        .with_devices([device])
        .with_attempt_completion_queue_capacity(8)
}

fn cuvs_bounded_context() -> (GpuBackend, SessionContext) {
    cuvs_bounded_context_with_mode(GpuExecutionMode::NativePreferred)
}

fn cuvs_bounded_context_with_mode(mode: GpuExecutionMode) -> (GpuBackend, SessionContext) {
    let backend = cuvs_test_backend_with_mode(mode);
    let ctx = cuvs_session(&backend);
    (backend, ctx)
}

fn cuvs_session(backend: &GpuBackend) -> SessionContext {
    let state = backend
        .install_on(SessionStateBuilder::new_with_default_features())
        .expect("install backend admission on the cuVS SQL session")
        .try_with_cuvs_sql()
        .expect("install cuVS SQL")
        .build();
    SessionContext::new_with_state(state)
}

fn close_cuvs_test_backend(backend: GpuBackend, ctx: SessionContext) {
    close_cuvs_test_backend_within(backend, ctx, Duration::from_secs(10));
}

fn close_cuvs_test_backend_within(backend: GpuBackend, ctx: SessionContext, timeout: Duration) {
    drop(ctx);
    let close = backend.close_and_wait(timeout).expect("drain cuVS SQL test backend");
    assert!(close.gpu_resource_quiescent);
    assert!(close.observation_quiescent);
}

fn wide_vector_schema(id: &str) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new(id, DataType::Int64, false),
        Field::new("d0", DataType::Float32, false),
        Field::new("d1", DataType::Float32, false),
    ]))
}

fn wide_vector_batch(schema: Arc<Schema>, id: &str, ids: &[i64], d0: &[f32], d1: &[f32]) -> RecordBatch {
    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef,
            Arc::new(Float32Array::from(d0.to_vec())) as ArrayRef,
            Arc::new(Float32Array::from(d1.to_vec())) as ArrayRef,
        ],
    )
    .unwrap_or_else(|error| panic!("wide vector batch for {id} must be valid: {error}"))
}

fn uniform_list_f32_array(item: Arc<Field>, values: &[f32], dimension: usize) -> ListArray {
    assert!(dimension > 0 && values.len().is_multiple_of(dimension), "uniform List fixture shape must be valid");
    let offsets = (0..=values.len() / dimension)
        .map(|row| i32::try_from(row * dimension).expect("small test List offset"))
        .collect::<Vec<_>>();
    ListArray::new(item, OffsetBuffer::new(offsets.into()), Arc::new(Float32Array::from(values.to_vec())), None)
}

fn fixed_size_list_f32_array(item: Arc<Field>, values: &[f32], dimension: i32) -> FixedSizeListArray {
    assert!(
        dimension > 0 && values.len().is_multiple_of(dimension as usize),
        "fixed-size List fixture shape must be valid"
    );
    FixedSizeListArray::new(item, dimension, Arc::new(Float32Array::from(values.to_vec())), None)
}

async fn plan_sql(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    ctx.sql(sql).await.expect("plan cuVS SQL").create_physical_plan().await.expect("physical cuVS plan")
}

async fn assert_cuvs_results(plan: Arc<dyn ExecutionPlan>, ctx: &SessionContext) {
    let batches = collect(plan, ctx.task_ctx()).await.expect("bounded cuVS execution");
    assert!(batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0, "cuVS execution must return rows");
}

fn register_tables(ctx: &SessionContext) {
    #[cfg(feature = "cugraph")]
    {
        let edges_schema = Arc::new(Schema::new(vec![
            Field::new("src", DataType::Int64, false),
            Field::new("dst", DataType::Int64, false),
            Field::new("weight", DataType::Float32, false),
        ]));
        let edges = RecordBatch::try_new(
            Arc::clone(&edges_schema),
            vec![
                Arc::new(Int64Array::from(vec![0_i64, 1, 2, 2])) as ArrayRef,
                Arc::new(Int64Array::from(vec![1_i64, 2, 0, 3])) as ArrayRef,
                Arc::new(Float32Array::from(vec![1.0_f32, 1.5, 1.0, 0.5])) as ArrayRef,
            ],
        )
        .expect("edge fixture");
        ctx.register_table("edges", Arc::new(MemTable::try_new(edges_schema, vec![vec![edges]]).expect("edge table")))
            .expect("register edge table");
    }

    let dataset_schema = Arc::new(Schema::new(vec![
        Field::new("item_id", DataType::Int64, false),
        Field::new("d0", DataType::Float32, false),
        Field::new("d1", DataType::Float32, false),
    ]));
    let dataset = RecordBatch::try_new(
        Arc::clone(&dataset_schema),
        vec![
            Arc::new(Int64Array::from(vec![0_i64, 1, 2, 3])) as ArrayRef,
            Arc::new(Float32Array::from(vec![0.0_f32, 2.0, 0.0, 3.0])) as ArrayRef,
            Arc::new(Float32Array::from(vec![0.0_f32, 0.0, 2.0, 3.0])) as ArrayRef,
        ],
    )
    .expect("dataset fixture");
    ctx.register_table(
        "dataset_vectors",
        Arc::new(MemTable::try_new(dataset_schema, vec![vec![dataset]]).expect("dataset table")),
    )
    .expect("register dataset table");

    let queries_schema = Arc::new(Schema::new(vec![
        Field::new("query_id", DataType::Int64, false),
        Field::new("d0", DataType::Float32, false),
        Field::new("d1", DataType::Float32, false),
    ]));
    let queries = RecordBatch::try_new(
        Arc::clone(&queries_schema),
        vec![
            Arc::new(Int64Array::from(vec![99_i64])) as ArrayRef,
            Arc::new(Float32Array::from(vec![0.0_f32])) as ArrayRef,
            Arc::new(Float32Array::from(vec![0.0_f32])) as ArrayRef,
        ],
    )
    .expect("query fixture");
    ctx.register_table(
        "query_vectors",
        Arc::new(MemTable::try_new(queries_schema, vec![vec![queries]]).expect("query table")),
    )
    .expect("register query table");
}

fn find_cuvs_exec(plan: &dyn ExecutionPlan) -> Option<&CuvsAlgoExec> {
    if let Some(exec) = plan.downcast_ref::<CuvsAlgoExec>() {
        return Some(exec);
    }
    plan.children().into_iter().find_map(|child| find_cuvs_exec(child.as_ref()))
}

#[cfg(feature = "cugraph")]
fn recursive_plan_metrics(plan: &dyn ExecutionPlan) -> MetricsSet {
    fn append(metrics: &mut MetricsSet, plan: &dyn ExecutionPlan) {
        if let Some(plan_metrics) = plan.metrics() {
            for metric in plan_metrics.iter() {
                metrics.push(Arc::clone(metric));
            }
        }
        for child in plan.children() {
            append(metrics, child.as_ref());
        }
    }

    let mut metrics = MetricsSet::new();
    append(&mut metrics, plan);
    metrics
}
