use std::{
    fmt::Debug,
    fs::{self, File},
    iter,
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
    time::Duration,
};

use algeon::{
    backend::{GpuBackend, GpuDeviceConfig, GpuDeviceMemoryLimit, GpuDeviceProfile, GpuMemoryOwnership},
    cuml_sql::{CumlAlgoExec, CumlModelStoreConfig, CumlSqlConfig},
    error::{DataFusionErrorExt, ErrorCode},
    native_exec::{NativeExecutionConfig, SourceChunking},
    native_report::NativeDataFusionExecutionMetrics,
    planner::{FinalPlanDisposition, GpuExecutionMode, classify_final_plan},
    session::AlgeonSessionStateBuilderExt,
};
use arrow::{
    array::{
        Array, ArrayRef, FixedSizeListArray, Float32Array, Float64Array, Int32Array, Int64Array, StringArray,
        UInt64Array,
    },
    compute::concat_batches,
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use cudf::testing;
use datafusion::{
    datasource::MemTable,
    error::DataFusionError,
    execution::SessionStateBuilder,
    physical_plan::{ExecutionPlan, collect, execute_stream, metrics::MetricsSet},
    prelude::{ParquetReadOptions, SessionContext},
};
use futures::StreamExt;
use parquet::arrow::ArrowWriter;
use tokio::{runtime::Builder as TestRuntimeBuilder, task::yield_now, time::timeout};

fn backend() -> GpuBackend {
    let profile =
        GpuDeviceProfile::new(0).with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 512 * 1024 * 1024 });
    GpuBackend::builder()
        .with_execution_mode(GpuExecutionMode::NativePreferred)
        .with_native_execution_config(NativeExecutionConfig::new(
            SourceChunking::try_new(256 * 1024 * 1024, 1, 3, 1).expect("valid source chunking"),
        ))
        .with_devices([GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive)])
        .build()
        .expect("cuML GPU backend")
}

fn context() -> (GpuBackend, SessionContext) {
    context_with(CumlSqlConfig::default())
}

fn context_with(config: CumlSqlConfig) -> (GpuBackend, SessionContext) {
    let backend = backend();
    let state = backend
        .install_on(SessionStateBuilder::new_with_default_features())
        .unwrap()
        .try_with_cuvs_sql()
        .unwrap()
        .try_with_cuml_sql(config)
        .unwrap()
        .build();
    let ctx = SessionContext::new_with_state(state);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d0", DataType::Float32, false),
        Field::new("d1", DataType::Float32, false),
        Field::new("d2", DataType::Float32, false),
    ]));
    let x = (0..8).map(|i| i as f32 - 3.0).collect::<Vec<_>>();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..8)) as ArrayRef,
            Arc::new(Float32Array::from(x.clone())),
            Arc::new(Float32Array::from(x.iter().map(|v| 2.0 * v).collect::<Vec<_>>())),
            Arc::new(Float32Array::from(x.iter().map(|v| -v).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    ctx.register_table("t", Arc::new(MemTable::try_new(Arc::clone(&schema), vec![vec![batch]]).unwrap())).unwrap();
    (backend, ctx)
}

fn close(backend: GpuBackend, ctx: SessionContext) {
    drop(ctx);
    let close = backend.close_and_wait(Duration::from_secs(10)).unwrap();
    assert!(close.gpu_resource_quiescent && close.observation_quiescent);
}

async fn plan(ctx: &SessionContext, sql: &str) -> Arc<dyn ExecutionPlan> {
    ctx.sql(sql).await.unwrap().create_physical_plan().await.unwrap()
}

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

fn find_exec(plan: &dyn ExecutionPlan) -> Option<&CumlAlgoExec> {
    plan.downcast_ref::<CumlAlgoExec>()
        .or_else(|| plan.children().into_iter().find_map(|child| find_exec(child.as_ref())))
}

fn check_oracle(batches: &[RecordBatch]) {
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 8);
    let ids = batches[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    let score = batches[0].column(1).as_any().downcast_ref::<Float32Array>().unwrap();
    let second = batches[0].column(2).as_any().downcast_ref::<Float32Array>().unwrap();
    for i in 0..8 {
        assert_eq!(ids.value(i), i as i64);
        let x = i as f32 - 3.0;
        let expected = x.abs() * 6.0_f32.sqrt();
        assert!((score.value(i).abs() - expected).abs() < 1e-2, "score {} expected {expected}", score.value(i));
        assert!(second.value(i).abs() < 1e-2);
    }
}

#[test]
fn cuml_sql_gpu_tests_cases_1() {
    testing::run_named_cases(&[
        ("tsvd_wide_sql_matches_host_oracle_with_gpu_resident_input", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(tsvd_wide_sql_matches_host_oracle_with_gpu_resident_input())
        }),
        ("nullable_typed_null_free_relations_match_the_non_null_results", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(nullable_typed_null_free_relations_match_the_non_null_results())
        }),
        ("tsvd_float64_wide_and_list_features_match_the_float32_oracle", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(tsvd_float64_wide_and_list_features_match_the_float32_oracle())
        }),
        ("null_ids_features_list_values_and_labels_fail_naming_the_function_role_and_column", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(null_ids_features_list_values_and_labels_fail_naming_the_function_role_and_column())
        }),
        ("hdbscan_and_umap_wide_and_fixed_list_sql_return_stable_shapes", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(hdbscan_and_umap_wide_and_fixed_list_sql_return_stable_shapes())
        }),
        ("hdbscan_three_blob_sql_preserves_noise_and_row_identity", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(hdbscan_three_blob_sql_preserves_noise_and_row_identity())
        }),
        ("logistic_sql_scores_independent_predict_relation_for_binary_and_three_classes", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(logistic_sql_scores_independent_predict_relation_for_binary_and_three_classes())
        }),
        ("random_forest_sql_classifies_and_regresses_independent_relations", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(random_forest_sql_classifies_and_regresses_independent_relations())
        }),
        ("fixed_size_list_and_parquet_sources_execute", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(fixed_size_list_and_parquet_sources_execute())
        }),
        ("forest_predict_sql_matches_reference_scores_and_class_indices", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(forest_predict_sql_matches_reference_scores_and_class_indices())
        }),
        ("forest_predict_sql_scores_missing_values_and_mixed_types_like_the_training_library", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(forest_predict_sql_scores_missing_values_and_mixed_types_like_the_training_library())
        }),
        ("forest_predict_sql_scores_named_columns_in_any_order", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(forest_predict_sql_scores_named_columns_in_any_order())
        }),
        ("results_carry_the_columns_of_their_input_rows", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(results_carry_the_columns_of_their_input_rows())
        }),
        ("logistic_sql_nonconvergence_fails_unless_allowed", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(logistic_sql_nonconvergence_fails_unless_allowed())
        }),
    ]);
}

async fn tsvd_wide_sql_matches_host_oracle_with_gpu_resident_input() {
    let (backend, ctx) = context();
    let sql = "SELECT id, pc_0, pc_1 FROM cuml_tsvd(input => (SELECT id, d0, d1, d2 FROM t), n_components => 2)";
    let physical = plan(&ctx, sql).await;
    assert!(find_exec(physical.as_ref()).is_some());
    assert_eq!(classify_final_plan(physical.as_ref()), FinalPlanDisposition::Native);
    check_oracle(&collect(physical, ctx.task_ctx()).await.unwrap());
    close(backend, ctx);
}

/// Relations whose fields are nullable by schema but hold no null value:
/// nullable-typed wide columns, and a list built in SQL, which DataFusion
/// computes on the CPU with always-nullable fields.
const NULLABLE_TYPED_INPUTS: [&str; 2] = [
    "SELECT CASE WHEN id < 0 THEN NULL ELSE id END AS id, CASE WHEN id < 0 THEN NULL ELSE d0 END AS d0, d1, d2 FROM t",
    "SELECT id, make_array(d0, d1, d2) AS vector FROM t",
];

async fn nullable_typed_null_free_relations_match_the_non_null_results() {
    let (backend, ctx) = context();
    for input in NULLABLE_TYPED_INPUTS {
        let sql = format!("SELECT id, pc_0, pc_1 FROM cuml_tsvd(input => ({input}), n_components => 2)");
        check_oracle(&collect(plan(&ctx, &sql).await, ctx.task_ctx()).await.unwrap_or_else(|error| panic!("{error}")));
    }
    let logistic = |label: &str| {
        format!(
            "SELECT id, prediction FROM cuml_logistic_regression(\
                 training => (SELECT id, d0, d1, {label} AS label FROM t), \
                 predict => (SELECT id, d0, d1 FROM t)) ORDER BY row_ordinal"
        )
    };
    let oracle = collect(plan(&ctx, &logistic("CAST(id >= 4 AS INT)")).await, ctx.task_ctx()).await.unwrap();
    let nullable = logistic("CASE WHEN id < 0 THEN NULL ELSE CAST(id >= 4 AS INT) END");
    let actual = collect(plan(&ctx, &nullable).await, ctx.task_ctx()).await.unwrap();
    assert_eq!(format!("{actual:?}"), format!("{oracle:?}"));
    close(backend, ctx);
}

/// Float64 wide columns and a List<Float64> built in SQL are narrowed to
/// Float32 on the device and reproduce the Float32 oracle; the fixture values
/// are exact in both widths.
async fn tsvd_float64_wide_and_list_features_match_the_float32_oracle() {
    let (backend, ctx) = context();
    for input in [
        "SELECT id, CAST(d0 AS DOUBLE) AS d0, CAST(d1 AS DOUBLE) AS d1, CAST(d2 AS DOUBLE) AS d2 FROM t",
        "SELECT id, make_array(CAST(d0 AS DOUBLE), CAST(d1 AS DOUBLE), CAST(d2 AS DOUBLE)) AS embedding FROM t",
    ] {
        let sql = format!("SELECT id, pc_0, pc_1 FROM cuml_tsvd(input => ({input}), n_components => 2)");
        check_oracle(&collect(plan(&ctx, &sql).await, ctx.task_ctx()).await.unwrap_or_else(|error| panic!("{error}")));
    }
    close(backend, ctx);
}

async fn null_ids_features_list_values_and_labels_fail_naming_the_function_role_and_column() {
    let (backend, ctx) = context();
    let tsvd = [
        ("id", "null_id_value", "SELECT CASE WHEN id = 3 THEN NULL ELSE id END AS id, d0, d1, d2 FROM t"),
        ("d1", "null_feature_value", "SELECT id, d0, CASE WHEN id = 3 THEN NULL ELSE d1 END AS d1, d2 FROM t"),
        (
            "vector",
            "null_vector_row",
            "SELECT id, CASE WHEN id = 3 THEN NULL ELSE make_array(d0, d1, d2) END AS vector FROM t",
        ),
        (
            "vector",
            "null_vector_value",
            "SELECT id, make_array(d0, CASE WHEN id = 3 THEN NULL ELSE d1 END, d2) AS vector FROM t",
        ),
    ];
    for (column, reason, input) in tsvd {
        let sql = format!("SELECT * FROM cuml_tsvd(input => ({input}), n_components => 2)");
        let error = collect(plan(&ctx, &sql).await, ctx.task_ctx()).await.expect_err(&sql);
        assert_null_input_error(&error, "cuml_tsvd", "input", column, reason);
    }
    let logistic = [
        (
            "training",
            "label",
            "null_label_value",
            "SELECT id, d0, d1, CASE WHEN id = 3 THEN NULL ELSE CAST(id >= 4 AS INT) END AS label FROM t",
            "SELECT id, d0, d1 FROM t",
        ),
        (
            "training",
            "id",
            "null_id_value",
            "SELECT CASE WHEN id = 3 THEN NULL ELSE id END AS id, d0, d1, CAST(id >= 4 AS INT) AS label FROM t",
            "SELECT id, d0, d1 FROM t",
        ),
        (
            "predict",
            "d0",
            "null_feature_value",
            "SELECT id, d0, d1, CAST(id >= 4 AS INT) AS label FROM t",
            "SELECT id, CASE WHEN id = 3 THEN NULL ELSE d0 END AS d0, d1 FROM t",
        ),
    ];
    for (role, column, reason, training, predict) in logistic {
        let sql = format!("SELECT * FROM cuml_logistic_regression(training => ({training}), predict => ({predict}))");
        let error = collect(plan(&ctx, &sql).await, ctx.task_ctx()).await.expect_err(&sql);
        assert_null_input_error(&error, "cuml_logistic_regression", role, column, reason);
    }
    close(backend, ctx);
}

fn assert_null_input_error(error: &DataFusionError, function: &str, role: &str, column: &str, reason: &str) {
    let typed = error.find_algeon_error().unwrap_or_else(|| panic!("typed error expected: {error:?}"));
    assert_eq!(typed.code(), ErrorCode::RapidsInvalidInput, "{error}");
    assert!(typed.message().contains(function), "{}", typed.message());
    assert_eq!(typed.fact_value("relation_role"), Some(role), "{error}");
    assert_eq!(typed.fact_value("reason"), Some(reason), "{error}");
    let detail = typed.client_detail().expect("the null column travels as client detail");
    assert_eq!(detail.value("column").as_deref(), Some(column), "{error}");
}

async fn hdbscan_and_umap_wide_and_fixed_list_sql_return_stable_shapes() {
    let (backend, ctx) = context();
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("vector", DataType::FixedSizeList(Arc::clone(&item), 3), false),
    ]));
    let values = (0..8)
        .flat_map(|i| {
            let x = i as f32;
            [x, 2.0 * x, -x]
        })
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..8)),
            Arc::new(FixedSizeListArray::new(item, 3, Arc::new(Float32Array::from(values)), None)),
        ],
    )
    .unwrap();
    ctx.register_table("lists", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    for (name, options, outputs) in [
        ("cuml_hdbscan", "min_samples => 2, min_cluster_size => 2", ["cluster_id", "probability"]),
        ("cuml_umap", "n_components => 2, n_neighbors => 3, init => 'random'", ["dim_0", "dim_1"]),
    ] {
        for (table, features) in [("t", "d0, d1, d2"), ("lists", "vector")] {
            let sql = format!("SELECT * FROM {name}(input => (SELECT id, {features} FROM {table}), {options})");
            let batches = collect(plan(&ctx, &sql).await, ctx.task_ctx()).await.unwrap();
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 8);
            let schema = batches[0].schema();
            assert_eq!(schema.field(0).name(), "row_ordinal");
            assert_eq!(schema.field(2).name(), outputs[0]);
            assert_eq!(schema.field(3).name(), outputs[1]);
            assert_eq!(schema.field(3).data_type(), &DataType::Float32);
            let ids = batches[0].column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            assert_eq!(ids.values().as_ref(), &(0..8_i64).collect::<Vec<_>>());
        }
    }
    for (name, options, columns) in [
        ("cuml_tsvd", "n_components => 2", ["pc_0", "pc_1"]),
        ("cuml_hdbscan", "min_samples => 2, min_cluster_size => 2", ["cluster_id", "probability"]),
        ("cuml_umap", "n_neighbors => 3, init => 'random'", ["dim_0", "dim_1"]),
    ] {
        let sql = format!("SELECT * FROM {name}(input => (SELECT id, d0, d1, d2 FROM t WHERE false), {options})");
        let batches = collect(plan(&ctx, &sql).await, ctx.task_ctx()).await.unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0, "{name}");
        let schema = batches[0].schema();
        assert_eq!(schema.field(2).name(), columns[0]);
        assert_eq!(schema.field(3).name(), columns[1]);
    }
    close(backend, ctx);
}

async fn hdbscan_three_blob_sql_preserves_noise_and_row_identity() {
    let (backend, ctx) = context();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d0", DataType::Float32, false),
        Field::new("d1", DataType::Float32, false),
    ]));
    let mut x = Vec::new();
    let mut y = Vec::new();
    for index in 0..30 {
        let center = (index / 10) as f32 * 50.0;
        x.push(center + (index % 3) as f32 * 0.03);
        y.push(center + (index % 10 / 3) as f32 * 0.03);
    }
    x.push(500.0);
    y.push(-500.0);
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(100..131)) as ArrayRef,
            Arc::new(Float32Array::from(x)),
            Arc::new(Float32Array::from(y)),
        ],
    )
    .unwrap();
    ctx.register_table("blobs", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    let sql =
        "SELECT * FROM cuml_hdbscan(input => (SELECT id, d0, d1 FROM blobs), min_samples => 5, min_cluster_size => 5)";
    let output = collect(plan(&ctx, sql).await, ctx.task_ctx()).await.unwrap();
    assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), 31);
    let ordinals = output[0].column(0).as_any().downcast_ref::<UInt64Array>().unwrap();
    let ids = output[0].column(1).as_any().downcast_ref::<Int64Array>().unwrap();
    let labels = output[0].column(2).as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(ordinals.values().as_ref(), &(0..31_u64).collect::<Vec<_>>());
    assert_eq!(ids.values().as_ref(), &(100..131_i64).collect::<Vec<_>>());
    assert_eq!(labels.value(30), -1);
    assert_eq!(
        (0..30).map(|i| labels.value(i)).filter(|id| *id >= 0).collect::<std::collections::BTreeSet<_>>().len(),
        3
    );
    close(backend, ctx);
}

async fn logistic_sql_scores_independent_predict_relation_for_binary_and_three_classes() {
    let (backend, ctx) = context();
    for classes in [2, 3] {
        let centers = if classes == 2 { vec![-8.0_f32, 8.0] } else { vec![-8.0_f32, 0.0, 8.0] };
        let training_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("d0", DataType::Float32, false),
            Field::new("d1", DataType::Float32, false),
            Field::new("label", DataType::Int32, false),
        ]));
        let training_x =
            centers.iter().flat_map(|center| (0..6).map(move |i| center + (i as f32 - 2.5) * 0.1)).collect::<Vec<_>>();
        let training = RecordBatch::try_new(
            Arc::clone(&training_schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..training_x.len() as i64)) as ArrayRef,
                Arc::new(Float32Array::from(training_x.clone())),
                Arc::new(Float32Array::from(training_x.iter().map(|value| value * 0.25).collect::<Vec<_>>())),
                Arc::new(Int32Array::from((0..classes).flat_map(|class| [class as i32; 6]).collect::<Vec<_>>())),
            ],
        )
        .unwrap();
        let training_name = format!("train_{classes}");
        ctx.register_table(&training_name, Arc::new(MemTable::try_new(training_schema, vec![vec![training]]).unwrap()))
            .unwrap();
        let predict_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("d0", DataType::Float32, false),
            Field::new("d1", DataType::Float32, false),
        ]));
        let predict = RecordBatch::try_new(
            Arc::clone(&predict_schema),
            vec![
                Arc::new(StringArray::from((0..classes).map(|index| format!("p{index}")).collect::<Vec<_>>()))
                    as ArrayRef,
                Arc::new(Float32Array::from(centers.clone())),
                Arc::new(Float32Array::from(centers.iter().map(|value| value * 0.25).collect::<Vec<_>>())),
            ],
        )
        .unwrap();
        let predict_name = format!("predict_{classes}");
        ctx.register_table(&predict_name, Arc::new(MemTable::try_new(predict_schema, vec![vec![predict]]).unwrap()))
            .unwrap();
        for empty in [false, true] {
            let predicate = if empty { " WHERE false" } else { "" };
            let sql = format!(
                "SELECT * FROM cuml_logistic_regression(\
                training => (SELECT id, d0, d1, label FROM {training_name}), \
                predict => (SELECT id, d0, d1 FROM {predict_name}{predicate}))"
            );
            let output = collect(plan(&ctx, &sql).await, ctx.task_ctx()).await.unwrap();
            assert_eq!(output[0].schema().field(1).data_type(), &DataType::Utf8);
            assert_eq!(output[0].schema().field(2).data_type(), &DataType::Int32);
            assert_eq!(output[0].schema().field(3).name(), "probability");
            assert_eq!(output[0].schema().field(3).data_type(), &DataType::Float32);
            assert_eq!(output.iter().map(RecordBatch::num_rows).sum::<usize>(), if empty { 0 } else { classes });
            if !empty {
                let ids = output[0].column(1).as_any().downcast_ref::<StringArray>().unwrap();
                let labels = output[0].column(2).as_any().downcast_ref::<Int32Array>().unwrap();
                let probabilities = output[0].column(3).as_any().downcast_ref::<Float32Array>().unwrap();
                for index in 0..classes {
                    assert_eq!(ids.value(index), format!("p{index}"));
                    assert_eq!(labels.value(index), index as i32);
                    assert!((1.0 / classes as f32..=1.0).contains(&probabilities.value(index)));
                }
            }
        }
    }
    close(backend, ctx);
}

async fn random_forest_sql_classifies_and_regresses_independent_relations() {
    let (backend, ctx) = context();
    let x = (0..48).map(|i| i as f32 - 24.0).collect::<Vec<_>>();
    let predict_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("d0", DataType::Float32, false),
    ]));
    let predicted = RecordBatch::try_new(
        Arc::clone(&predict_schema),
        vec![Arc::new(Int64Array::from_iter_values(100..148)) as ArrayRef, Arc::new(Float32Array::from(x.clone()))],
    )
    .unwrap();
    ctx.register_table("rf_predict", Arc::new(MemTable::try_new(predict_schema, vec![vec![predicted]]).unwrap()))
        .unwrap();
    for (function, target_type) in
        [("cuml_random_forest_classifier", DataType::Int32), ("cuml_random_forest_regressor", DataType::Float32)]
    {
        let training_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("d0", DataType::Float32, false),
            Field::new("label", target_type.clone(), false),
        ]));
        let labels: ArrayRef = if target_type == DataType::Int32 {
            Arc::new(Int32Array::from(x.iter().map(|v| i32::from(*v >= 0.0)).collect::<Vec<_>>()))
        } else {
            Arc::new(Float32Array::from(x.iter().map(|v| 2.0 * v + 1.0).collect::<Vec<_>>()))
        };
        let batch = RecordBatch::try_new(
            Arc::clone(&training_schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..48)) as ArrayRef,
                Arc::new(Float32Array::from(x.clone())),
                labels,
            ],
        )
        .unwrap();
        let table = format!("rf_train_{function}");
        ctx.register_table(&table, Arc::new(MemTable::try_new(training_schema, vec![vec![batch]]).unwrap())).unwrap();
        for empty in [false, true] {
            let condition = if empty { " WHERE false" } else { "" };
            let sql = format!(
                "SELECT * FROM {function}(training => (SELECT id, d0, label FROM {table}), predict => (SELECT id, d0 FROM rf_predict{condition}), n_trees => 64)"
            );
            let batches = collect(plan(&ctx, &sql).await, ctx.task_ctx()).await.unwrap();
            let total = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
            assert_eq!(total, if empty { 0 } else { 48 });
            assert_eq!(batches[0].schema().field(2).data_type(), &target_type);
            if target_type == DataType::Int32 {
                assert_eq!(batches[0].schema().field(3).name(), "probability");
                assert_eq!(batches[0].schema().field(3).data_type(), &DataType::Float32);
            } else {
                assert_eq!(batches[0].num_columns(), 3);
            }
            if !empty {
                let ids = batches[0].column(1).as_any().downcast_ref::<Int64Array>().unwrap();
                assert_eq!(ids.value(0), 100);
                if target_type == DataType::Int32 {
                    let predictions = batches[0].column(2).as_any().downcast_ref::<Int32Array>().unwrap();
                    let accuracy =
                        (0..48).filter(|&i| predictions.value(i) == i32::from(i >= 24)).count() as f32 / 48.0;
                    assert!(accuracy >= 0.95, "RF SQL accuracy {accuracy}");
                    let probabilities = batches[0].column(3).as_any().downcast_ref::<Float32Array>().unwrap();
                    assert!((0..48).all(|i| (0.5..=1.0).contains(&probabilities.value(i))));
                } else {
                    let predictions = batches[0].column(2).as_any().downcast_ref::<Float32Array>().unwrap();
                    let mse = (0..48).map(|i| (predictions.value(i) - (2.0 * x[i] + 1.0)).powi(2)).sum::<f32>() / 48.0;
                    assert!(mse < 12.0, "RF SQL MSE {mse}");
                }
            }
        }
    }
    close(backend, ctx);
}

async fn fixed_size_list_and_parquet_sources_execute() {
    let (backend, ctx) = context();
    let item = Arc::new(Field::new("item", DataType::Float32, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("vector", DataType::FixedSizeList(Arc::clone(&item), 3), false),
    ]));
    let values = (0..8)
        .flat_map(|i| {
            let x = i as f32 - 3.0;
            [x, 2.0 * x, -x]
        })
        .collect::<Vec<_>>();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..8)),
            Arc::new(FixedSizeListArray::new(item, 3, Arc::new(Float32Array::from(values)), None)),
        ],
    )
    .unwrap();
    ctx.register_table("lists", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    let sql = "SELECT id, pc_0, pc_1 FROM cuml_tsvd(input => (SELECT id, vector FROM lists), n_components => 2)";
    let physical = plan(&ctx, sql).await;
    check_oracle(&collect(Arc::clone(&physical), ctx.task_ctx()).await.unwrap());
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&recursive_plan_metrics(physical.as_ref()));
    assert!(metrics.host_to_device_uploaded_bytes > 0, "an in-memory input is uploaded by its literal source");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("vectors.parquet");
    let batches = ctx.table("t").await.unwrap().collect().await.unwrap();
    let mut writer = ArrowWriter::try_new(File::create(&path).unwrap(), batches[0].schema(), None).unwrap();
    writer.write(&batches[0]).unwrap();
    writer.close().unwrap();
    ctx.register_parquet("parquet_vectors", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
    let sql = "SELECT id, pc_0, pc_1 FROM cuml_tsvd(input => (SELECT id, d0, d1, d2 FROM parquet_vectors), n_components => 2)";
    let physical = plan(&ctx, sql).await;
    check_oracle(&collect(Arc::clone(&physical), ctx.task_ctx()).await.unwrap());
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&recursive_plan_metrics(physical.as_ref()));
    assert_eq!(metrics.host_to_device_uploaded_bytes, 0, "a Parquet input is read on the GPU, not host-staged");
    assert!(metrics.admission_sequence.is_some());
    close(backend, ctx);
}

#[cfg(feature = "cuvs")]
#[tokio::test]
async fn relational_composition_and_cuvs_share_one_admission() {
    let (backend, ctx) = context();
    let sql = "WITH components AS (
        SELECT id, pc_0 FROM cuml_tsvd(input => (SELECT id, d0, d1, d2 FROM t), n_components => 1)),
        neighbors AS (
        SELECT neighbor_id FROM cuvs_brute_force_knn(
            dataset => (SELECT id, d0, d1, d2 FROM t),
            queries => (SELECT id, d0, d1, d2 FROM t WHERE id = 0),
            k => 1, metric => 'sqeuclidean'))
        SELECT c.id, c.pc_0 FROM components c JOIN neighbors n ON c.id = n.neighbor_id
        WHERE c.id >= 0 ORDER BY c.id";
    let physical = plan(&ctx, sql).await;
    assert!(find_exec(physical.as_ref()).is_some());
    let result = collect(Arc::clone(&physical), ctx.task_ctx()).await.unwrap();
    assert_eq!(result.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&recursive_plan_metrics(physical.as_ref()));
    assert!(metrics.admission_sequence.is_some(), "both GPU function occurrences must share admission");
    assert_eq!(result[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0), 0);
    timeout(Duration::from_secs(5), async {
        while backend.diagnostics().unwrap().admission.active_queries != 0 {
            yield_now().await;
        }
    })
    .await
    .expect("combined GPU function admission must be released");
    close(backend, ctx);
}

#[tokio::test]
async fn dropping_result_stream_releases_admission_and_plan_can_run_again() {
    let (backend, ctx) = context();
    let sql = "SELECT * FROM cuml_tsvd(input => (SELECT id, d0, d1, d2 FROM t), n_components => 1)";
    let physical = plan(&ctx, sql).await;
    let mut stream = execute_stream(Arc::clone(&physical), ctx.task_ctx()).unwrap();
    assert!(stream.next().await.transpose().unwrap().is_some());
    drop(stream);
    timeout(Duration::from_secs(5), async {
        while backend.diagnostics().unwrap().admission.active_queries != 0 {
            yield_now().await;
        }
    })
    .await
    .unwrap();
    assert_eq!(collect(physical, ctx.task_ctx()).await.unwrap().iter().map(RecordBatch::num_rows).sum::<usize>(), 8);
    timeout(Duration::from_secs(5), async {
        while backend.diagnostics().unwrap().admission.active_queries != 0 {
            yield_now().await;
        }
    })
    .await
    .unwrap();
    close(backend, ctx);
}

fn forest_fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../components/cuml/algeon-cuml/tests/fixtures/forest").join(name)
}

fn forest_csv(name: &str) -> Vec<Vec<f64>> {
    fs::read_to_string(forest_fixture(name))
        .unwrap()
        .lines()
        .map(|line| line.split(',').map(|value| value.parse().unwrap()).collect())
        .collect()
}

/// Registers `<fixture>.input.csv` as table `<fixture>` with `id` 0..rows and
/// Float32 features `d0..`.
fn register_forest_input(ctx: &SessionContext, fixture: &str) {
    let rows = forest_csv(&format!("{fixture}.input.csv"));
    let features = rows[0].len();
    let schema = Arc::new(Schema::new(
        iter::once(Field::new("id", DataType::Int64, false))
            .chain((0..features).map(|index| Field::new(format!("d{index}"), DataType::Float32, false)))
            .collect::<Vec<_>>(),
    ));
    let columns = iter::once(Arc::new(Int64Array::from_iter_values(0..rows.len() as i64)) as ArrayRef)
        .chain((0..features).map(|index| {
            Arc::new(Float32Array::from(rows.iter().map(|row| row[index] as f32).collect::<Vec<_>>())) as ArrayRef
        }))
        .collect();
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    ctx.register_table(fixture, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
}

/// The reference scores are the predictions of XGBoost and LightGBM on the CPU
/// for the same typed columns, so they also pin how each type converts.
async fn forest_predict_sql_scores_missing_values_and_mixed_types_like_the_training_library() {
    fn column<T: FromStr<Err: Debug>>(text: &str, index: usize) -> impl Iterator<Item = Option<T>> {
        text.lines().map(move |line| {
            let cell = line.split(',').nth(index).unwrap();
            (!cell.is_empty()).then(|| cell.parse().unwrap())
        })
    }
    let models = tempfile::tempdir().unwrap();
    for name in ["xgb_missing_values.json", "lgb_missing_values.txt"] {
        fs::copy(forest_fixture(name), models.path().join(name)).unwrap();
    }
    let (backend, ctx) = context_with(CumlSqlConfig { model_store: Some(CumlModelStoreConfig::new(models.path())) });
    let input = fs::read_to_string(forest_fixture("missing_values.input.csv")).unwrap();
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int64Array::from_iter_values(0..input.lines().count() as i64)) as ArrayRef),
        ("f0", Arc::new(column::<f32>(&input, 0).collect::<Float32Array>())),
        ("f1", Arc::new(column::<i32>(&input, 1).collect::<Int32Array>())),
        ("f2", Arc::new(column::<i64>(&input, 2).collect::<Int64Array>())),
        ("f3", Arc::new(column::<f64>(&input, 3).collect::<Float64Array>())),
        ("f4", Arc::new(column::<f64>(&input, 4).collect::<Float64Array>())),
    ])
    .unwrap();
    assert!(batch.columns()[1..].iter().all(|column| column.null_count() > 0));
    ctx.register_batch("missing_values", batch).unwrap();

    let wide = "SELECT id, f0, f1, f2, f3, f4 FROM missing_values";
    let list = "SELECT id, make_array(CAST(f0 AS DOUBLE), CAST(f1 AS DOUBLE), CAST(f2 AS DOUBLE), f3, f4) AS features \
                FROM missing_values";
    let call = |model: &str, format: &str, relation: &str| {
        format!(
            "SELECT prediction FROM cuml_forest_predict(input => ({relation}), model => '{model}', \
             model_format => '{format}') ORDER BY id"
        )
    };
    for (name, model, format) in [
        ("xgb_missing_values", "xgb_missing_values.json", "xgboost_json"),
        ("lgb_missing_values", "lgb_missing_values.txt", "lightgbm"),
    ] {
        let expected = forest_csv(&format!("{name}.expected.csv"));
        for relation in [wide, list] {
            let batches = collect(plan(&ctx, &call(model, format, relation)).await, ctx.task_ctx()).await.unwrap();
            let result = concat_batches(&batches[0].schema(), &batches).unwrap();
            let scores = result.column(0).as_any().downcast_ref::<Float32Array>().unwrap();
            assert_eq!(scores.len(), expected.len(), "{name}");
            for (row, (score, expected)) in scores.values().iter().zip(&expected).enumerate() {
                assert!((f64::from(*score) - expected[0]).abs() <= 1e-5, "{name} row {row}: {score} vs {expected:?}");
            }
        }
        for relation in [
            "SELECT NULLIF(id, 3) AS id, f0, f1, f2, f3, f4 FROM missing_values",
            "SELECT id, CASE WHEN id <> 3 THEN make_array(f3, f3, f3, f3, f4) END AS features FROM missing_values",
        ] {
            let error = collect(plan(&ctx, &call(model, format, relation)).await, ctx.task_ctx()).await.unwrap_err();
            let typed = error.find_algeon_error().unwrap_or_else(|| panic!("{relation}: {error}"));
            assert_eq!(typed.code(), ErrorCode::RapidsInvalidInput, "{relation}: {typed:?}");
        }
        // NaN values in the same column are not part of the count.
        let infinite = "CASE WHEN id IN (3, 4) THEN CAST('-Infinity' AS DOUBLE) ELSE f4 END";
        for (relation, column, reason) in [
            (
                format!("SELECT id, f0, f1, f2, f3, {infinite} AS f4 FROM missing_values"),
                "f4",
                "infinite_feature_value",
            ),
            (
                format!("SELECT id, make_array(f3, f3, f3, f3, {infinite}) AS features FROM missing_values"),
                "features",
                "infinite_vector_value",
            ),
        ] {
            let error = collect(plan(&ctx, &call(model, format, &relation)).await, ctx.task_ctx()).await.unwrap_err();
            let typed = error.find_algeon_error().unwrap_or_else(|| panic!("{relation}: {error}"));
            assert_eq!(typed.code(), ErrorCode::RapidsInvalidInput, "{relation}: {typed:?}");
            for (fact, value) in
                [("relation_role", "input"), ("column", column), ("reason", reason), ("infinite_count", "2")]
            {
                assert_eq!(typed.fact_value(fact), Some(value), "{relation}: {typed:?}");
            }
        }
    }
    // Only a model that compares Float32 rejects a finite value beyond its range.
    let large = "SELECT id, f0, f1, f2, f3, CASE WHEN id = 3 THEN 1e300 ELSE f4 END AS f4 FROM missing_values";
    let error = collect(plan(&ctx, &call("xgb_missing_values.json", "xgboost_json", large)).await, ctx.task_ctx())
        .await
        .unwrap_err();
    let typed = error.find_algeon_error().unwrap();
    assert_eq!((typed.fact_value("column"), typed.fact_value("infinite_count")), (Some("f4"), Some("1")), "{typed:?}");
    collect(plan(&ctx, &call("lgb_missing_values.txt", "lightgbm", large)).await, ctx.task_ctx()).await.unwrap();
    close(backend, ctx);
}

/// Columns in another order than the model's features score like the reference
/// when they carry the feature names. Bound by position, the same columns give
/// other scores.
async fn forest_predict_sql_scores_named_columns_in_any_order() {
    let models = tempfile::tempdir().unwrap();
    for name in ["xgb_named_features.json", "xgb_named_features_ubj.ubj", "lgb_named_features.txt"] {
        fs::copy(forest_fixture(name), models.path().join(name)).unwrap();
    }
    let (backend, ctx) = context_with(CumlSqlConfig { model_store: Some(CumlModelStoreConfig::new(models.path())) });
    for (model, format, input) in [
        ("xgb_named_features.json", "xgboost_json", "xgb_binary_logistic"),
        ("xgb_named_features_ubj.ubj", "xgboost_ubjson", "xgb_binary_logistic"),
        ("lgb_named_features.txt", "lightgbm", "lgb_regression_double"),
    ] {
        ctx.deregister_table(input).unwrap();
        register_forest_input(&ctx, input);
        let expected = forest_csv(&format!("{input}.gtil.csv"));
        for (binding, matches) in [("name", true), ("position", false)] {
            let sql = format!(
                "SELECT prediction FROM cuml_forest_predict(\
                 input => (SELECT id, d3 AS visits, d1 AS \"Country\", d0 AS amount, d2 AS age_days FROM {input}), \
                 model => '{model}', model_format => '{format}', feature_binding => '{binding}') ORDER BY row_ordinal"
            );
            let batches = collect(plan(&ctx, &sql).await, ctx.task_ctx()).await.unwrap();
            let result = concat_batches(&batches[0].schema(), &batches).unwrap();
            let scores = result.column(0).as_any().downcast_ref::<Float32Array>().unwrap();
            assert_eq!(scores.len(), expected.len(), "{model}");
            let close =
                scores.values().iter().zip(&expected).all(|(score, row)| (f64::from(*score) - row[0]).abs() <= 1e-5);
            assert_eq!(close, matches, "{model} feature_binding={binding}: {scores:?}");
        }
    }
    close(backend, ctx);
}

/// The carried columns equal those of the plain result joined back to its input.
async fn results_carry_the_columns_of_their_input_rows() {
    let models = tempfile::tempdir().unwrap();
    fs::copy(forest_fixture("xgb_named_features.json"), models.path().join("scorer.json")).unwrap();
    let (backend, ctx) = context_with(CumlSqlConfig { model_store: Some(CumlModelStoreConfig::new(models.path())) });
    ctx.sql(
        "CREATE TABLE points AS SELECT 5000 - value AS id, CAST(value % 7 AS REAL) AS d0, \
         CAST(value % 11 AS REAL) AS d1, CAST(value % 7 > 3 AS INT) AS label, \
         CASE WHEN value % 3 > 0 THEN 'point ' || value END AS name, \
         CAST(value AS DECIMAL(10, 2)) AS price, make_array(value, value + 1) AS pair \
         FROM generate_series(1, 200) AS t(value)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let columns = "name, price, pair, label";
    let names = "['name', 'price', 'pair', 'label']";
    let training = "training => (SELECT id, d0, d1, label FROM points)";
    let regression = "training => (SELECT id, d0, d1, CAST(label AS REAL) AS label FROM points)";
    let single = "SELECT id, d0, d1";
    let named = "SELECT id, d1 AS \"Country\", d0 AS visits, d0 AS amount, d1 AS age_days";
    for (function, role, before, select, options) in [
        ("cuml_tsvd", "input", "", single, ", n_components => 2"),
        ("cuml_hdbscan", "input", "", single, ""),
        ("cuml_umap", "input", "", single, ", n_neighbors => 5"),
        ("cuml_logistic_regression", "predict", training, single, ", fail_on_nonconvergence => false"),
        ("cuml_random_forest_classifier", "predict", training, single, ", n_trees => 4"),
        ("cuml_random_forest_regressor", "predict", regression, single, ", n_trees => 4"),
        ("cuml_forest_predict", "input", "", named, ", model => 'scorer.json', model_format => 'xgboost_json'"),
    ] {
        let separator = if before.is_empty() { "" } else { ", " };
        for (filter, rows) in [("true", 200), ("id < 0", 0)] {
            let carried = format!(
                "SELECT id, {columns} FROM {function}({before}{separator}{role} => ({select}, {columns} FROM points \
                 WHERE {filter}), {role}_columns => {names}{options}) ORDER BY row_ordinal"
            );
            let joined = format!(
                "SELECT f.id, p.name, p.price, p.pair, p.label FROM {function}({before}{separator}{role} => \
                 ({select} FROM points WHERE {filter}){options}) f JOIN points p ON p.id = f.id ORDER BY f.row_ordinal"
            );
            let run = |sql: String| {
                let ctx = &ctx;
                async move {
                    let batches = collect(plan(ctx, &sql).await, ctx.task_ctx()).await.expect(&sql);
                    let columns = batches.first().map_or(0, |batch| batch.num_columns());
                    assert!(columns == 0 || columns == 5, "{sql}");
                    concat_batches(
                        &batches.first().map_or_else(|| Arc::new(Schema::empty()), RecordBatch::schema),
                        &batches,
                    )
                    .unwrap()
                }
            };
            let (carried, joined) = (run(carried).await, run(joined).await);
            assert_eq!(carried.num_rows(), rows, "{function}");
            if rows > 0 {
                assert_eq!(carried.columns(), joined.columns(), "{function}");
            }
        }
    }
    close(backend, ctx);
}

/// A fit that stops at `max_iterations` fails with the option that accepts it.
async fn logistic_sql_nonconvergence_fails_unless_allowed() {
    let (backend, ctx) = context();
    let relation = "SELECT id, d0, d1, d2 FROM t";
    let call = |option: &str| {
        format!(
            "SELECT prediction FROM cuml_logistic_regression(\
             training => (SELECT id, d0, d1, d2, CAST(id >= 4 AS INT) AS label FROM t), \
             predict => ({relation}), max_iterations => 1{option})"
        )
    };
    let error = collect(plan(&ctx, &call("")).await, ctx.task_ctx()).await.unwrap_err();
    let error = error.find_algeon_error().unwrap();
    assert_eq!(error.code(), ErrorCode::AlgorithmDidNotConverge);
    assert_eq!(error.fact_value("algorithm"), Some("logistic_regression"));
    assert_eq!(error.fact_value("max_iterations"), Some("1"));
    assert!(error.fact_value("remedy").is_some_and(|remedy| remedy.contains("fail_on_nonconvergence")));
    let batches = collect(plan(&ctx, &call(", fail_on_nonconvergence => false")).await, ctx.task_ctx()).await.unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 8);

    // On overlapping classes, features of very different ranges stop the
    // solver before the limit.
    let scaled = |scale: &str| {
        format!(
            "SELECT prediction FROM cuml_logistic_regression(\
             training => (SELECT a.id * 8 + b.id AS id, CAST(a.id AS REAL) AS d0, CAST(b.id * {scale} AS REAL) AS d1, \
                                 CAST(a.id * 2 + (a.id * 3 + b.id * 5) % 7 > b.id + 6 AS INT) AS label \
                          FROM t a CROSS JOIN t b), \
             predict => (SELECT id, d0, d1 FROM t))"
        )
    };
    collect(plan(&ctx, &scaled("1.0")).await, ctx.task_ctx()).await.unwrap();
    let error = collect(plan(&ctx, &scaled("1e6")).await, ctx.task_ctx()).await.unwrap_err();
    let error = error.find_algeon_error().unwrap();
    assert_eq!(error.code(), ErrorCode::AlgorithmDidNotConverge);
    assert!(error.fact_value("remedy").is_some_and(|remedy| remedy.contains("similar ranges")));
    close(backend, ctx);
}

async fn forest_predict_sql_matches_reference_scores_and_class_indices() {
    let models = tempfile::tempdir().unwrap();
    for name in [
        "xgb_binary_logistic.json",
        "xgb_multiclass_softprob.json",
        "xgb_multiclass_softprob_ubj.ubj",
        "xgb_multiclass_softmax.json",
        "xgb_multiclass_tie.json",
        "lgb_regression_double.txt",
        "lgb_threshold_boundary.txt",
    ] {
        fs::copy(forest_fixture(name), models.path().join(name)).unwrap();
    }
    let (backend, ctx) = context_with(CumlSqlConfig { model_store: Some(CumlModelStoreConfig::new(models.path())) });
    for input in [
        "xgb_binary_logistic",
        "xgb_multiclass_softprob",
        "xgb_multiclass_softmax",
        "xgb_multiclass_tie",
        "lgb_regression_double",
        "lgb_threshold_boundary",
    ] {
        register_forest_input(&ctx, input);
    }
    // (input fixture, model file, format, output option, reference file, class index output)
    for (input, model, format, output, reference, class_index) in [
        (
            "xgb_binary_logistic",
            "xgb_binary_logistic.json",
            "xgboost_json",
            "scores",
            "xgb_binary_logistic.gtil.csv",
            false,
        ),
        (
            "xgb_multiclass_softprob",
            "xgb_multiclass_softprob.json",
            "xgboost_json",
            "scores",
            "xgb_multiclass_softprob.gtil.csv",
            false,
        ),
        (
            "xgb_multiclass_softprob",
            "xgb_multiclass_softprob_ubj.ubj",
            "xgboost_ubjson",
            "scores",
            "xgb_multiclass_softprob.gtil.csv",
            false,
        ),
        (
            "lgb_regression_double",
            "lgb_regression_double.txt",
            "lightgbm",
            "scores",
            "lgb_regression_double.gtil.csv",
            false,
        ),
        (
            "lgb_threshold_boundary",
            "lgb_threshold_boundary.txt",
            "lightgbm",
            "scores",
            "lgb_threshold_boundary.gtil.csv",
            false,
        ),
        (
            "xgb_multiclass_softmax",
            "xgb_multiclass_softmax.json",
            "xgboost_json",
            "class_index",
            "xgb_multiclass_softmax.expected.csv",
            true,
        ),
        (
            "xgb_multiclass_tie",
            "xgb_multiclass_tie.json",
            "xgboost_json",
            "class_index",
            "xgb_multiclass_tie.expected.csv",
            true,
        ),
    ] {
        let features = (0..forest_csv(&format!("{input}.input.csv"))[0].len())
            .map(|index| format!("d{index}"))
            .collect::<Vec<_>>()
            .join(", ");
        let expected = forest_csv(reference);
        let sql = format!(
            "SELECT * FROM cuml_forest_predict(input => (SELECT id, {features} FROM {input}), model => '{model}', model_format => '{format}', output => '{output}')"
        );
        let physical = plan(&ctx, &sql).await;
        assert!(find_exec(physical.as_ref()).is_some(), "{model}");
        let batches = collect(physical, ctx.task_ctx()).await.unwrap();
        let result = concat_batches(&batches[0].schema(), &batches).unwrap();
        assert_eq!(result.num_rows(), expected.len(), "{model}");
        let ids = result.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(ids.values().as_ref(), &(0..expected.len() as i64).collect::<Vec<_>>(), "{model}");
        if class_index {
            assert_eq!(result.schema().field(2).name(), "prediction");
            let predicted = result.column(2).as_any().downcast_ref::<Int32Array>().unwrap();
            let expected = expected.iter().map(|row| row[0] as i32).collect::<Vec<_>>();
            assert_eq!(predicted.values().as_ref(), expected.as_slice(), "{model}");
            continue;
        }
        let width = expected[0].len();
        let names = if width == 1 {
            vec!["prediction".to_string()]
        } else {
            (0..width).map(|index| format!("output_{index}")).collect()
        };
        for (column, name) in names.iter().enumerate() {
            assert_eq!(result.schema().field(column + 2).name(), name, "{model}");
            let values = result.column(column + 2).as_any().downcast_ref::<Float32Array>().unwrap();
            for (row, expected) in expected.iter().enumerate() {
                assert!(
                    (f64::from(values.value(row)) - expected[column]).abs() <= 1e-5,
                    "{model} row {row} {name}: {} vs {}",
                    values.value(row),
                    expected[column]
                );
            }
        }
    }
    let sql = "SELECT * FROM cuml_forest_predict(input => (SELECT id, d0, d1, d2, d3 FROM xgb_binary_logistic WHERE false), model => 'xgb_binary_logistic.json', model_format => 'xgboost_json')";
    let batches = collect(plan(&ctx, sql).await, ctx.task_ctx()).await.unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    assert_eq!(
        batches[0].schema().fields().iter().map(|field| field.name().as_str()).collect::<Vec<_>>(),
        ["row_ordinal", "id", "prediction"]
    );
    close(backend, ctx);
}
