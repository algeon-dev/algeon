use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    sync::Arc,
    time::Duration,
};

use algeon::{
    attempt::AttemptOptions,
    backend::{GpuDeviceInstallationBounds, GpuDeviceMemoryLimit, GpuDeviceProfile},
    cugraph_sql::GpuIslandHostBoundaryConfig,
    gpu_coverage::validate_query,
    native_exec::below_native_admission,
    planner::{AlgeonNativePhysicalOptimizerRule, FinalPlanDisposition, GpuExecutionMode, classify_final_plan},
};
use arrow::{array::ListArray, buffer::OffsetBuffer, util::display::array_value_to_string};
use cudf::{
    frame::dataframe::HostBatchCursorConfig,
    testing,
    testing::arrow::{
        arrow_host_export_call_count_for_test, arrow_host_import_call_count_for_test,
        reset_arrow_host_interop_observation_for_test,
    },
};
use datafusion::{
    common::{Constraint, Constraints, ScalarValue, config::ConfigOptions},
    datasource::{
        file_format::parquet::ParquetFormat,
        listing::{ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl},
    },
    execution::SessionStateBuilder,
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{ExecutionPlan, collect},
};
use futures::StreamExt;
use query_planning::optimizer::SharedResidentExtractionDecision;
use query_runtime::observability::{AttemptCapacityDisposition, AttemptCleanupDisposition, AttemptOutcome};
use tempfile::tempdir;
use tokio::{
    runtime::Builder as TestRuntimeBuilder,
    sync::Barrier,
    task::yield_now,
    time::{sleep, timeout},
};

use super::{support::*, *};

const CPU_INPUT_BFS_SQL: &str = "SELECT vertex, distance, predecessor \
     FROM cugraph_bfs(\
          edges => (SELECT src, dst FROM raw_edges), source_vertex => 0, \
          construction_policy => 'raw_libcugraph') \
     ORDER BY vertex";

const BFS_TOP_K_SQL: &str = "SELECT vertex, distance, predecessor \
     FROM cugraph_bfs(\
          edges => (SELECT src, dst FROM phase_c_top_k_edges), source_vertex => 0, \
          construction_policy => 'raw_libcugraph') \
     ORDER BY distance \
     LIMIT 100";

const PAGERANK_TOP_K_SQL: &str = "SELECT vertex, value \
     FROM cugraph_pagerank(edges => (SELECT src, dst, weight FROM phase_c_top_k_edges)) \
     ORDER BY value DESC \
     LIMIT 100";

const PAGERANK_FLOAT32_TOP_K_SQL: &str = "SELECT vertex, value \
     FROM cugraph_pagerank(edges => (SELECT src, dst, weight FROM phase_c_top_k_edges_float32)) \
     ORDER BY value DESC \
     LIMIT 100";

const PAGERANK_FORCEATLAS2_JOIN_SQL: &str = "WITH pagerank AS (\n\
        SELECT vertex, value AS pagerank_value\n\
        FROM cugraph_pagerank(edges => (SELECT src, dst, weight FROM graph_edges), duplicate_edges => 'last')\n\
    ), layout AS (\n\
        SELECT vertex, x, y\n\
        FROM cugraph_force_atlas2(edges => (SELECT src, dst, weight FROM graph_edges), duplicate_edges => 'last')\n\
    )\n\
    SELECT p.vertex, p.pagerank_value, l.x, l.y\n\
    FROM layout l JOIN pagerank p ON p.vertex = l.vertex\n\
    WHERE p.pagerank_value > 0";

fn identity_value(array: &dyn Array, row: usize) -> i64 {
    if array.is_null(row) {
        return i64::MIN;
    }
    match array.data_type() {
        DataType::Utf8 => {
            i64::from(array.as_any().downcast_ref::<StringArray>().unwrap().value(row).as_bytes()[0] - b'a' + 1)
        },
        DataType::Int64 => {
            let value = array.as_any().downcast_ref::<Int64Array>().unwrap().value(row);
            if value < 0 { i64::MIN } else { value }
        },
        other => panic!("unexpected vertex identity dtype {other:?}"),
    }
}

async fn identity_rows(ctx: &SessionContext, sql: &str, identity_columns: usize) -> Vec<Vec<i64>> {
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    let mut rows = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            rows.push((0..identity_columns).map(|column| identity_value(batch.column(column).as_ref(), row)).collect());
        }
    }
    rows.sort_unstable();
    rows
}

fn plan_contains_named_node(plan: &dyn ExecutionPlan, name: &str) -> bool {
    plan.name() == name || plan.children().into_iter().any(|child| plan_contains_named_node(child.as_ref(), name))
}

fn register_edges_with_upstream_only_list(ctx: &SessionContext, table_name: &str) {
    let tag_field = Arc::new(Field::new("item", DataType::Int64, true));
    let schema = Arc::new(Schema::new(vec![
        Field::new("src", DataType::Int64, false),
        Field::new("dst", DataType::Int64, false),
        Field::new("tags", DataType::List(Arc::clone(&tag_field)), false),
    ]));
    let tags = ListArray::new(
        tag_field,
        OffsetBuffer::new(vec![0_i32, 1, 2, 3].into()),
        Arc::new(Int64Array::from(vec![1_i64, 2, 3])),
        None,
    );
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0_i64, 1, 2])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1_i64, 2, 3])) as ArrayRef,
            Arc::new(tags) as ArrayRef,
        ],
    )
    .unwrap();
    ctx.register_table(table_name, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
}

fn register_phase_c_top_k_edges(ctx: &SessionContext, table_name: &str, weight_type: DataType) {
    let sources = (0_i64..=256).collect::<Vec<_>>();
    let mut destinations = (1_i64..=256).collect::<Vec<_>>();
    destinations.push(0);
    let weights = match &weight_type {
        DataType::Float32 => Arc::new(Float32Array::from(vec![1.0_f32; sources.len()])) as ArrayRef,
        DataType::Float64 => Arc::new(Float64Array::from(vec![1.0_f64; sources.len()])) as ArrayRef,
        other => panic!("PageRank fixture does not support {other:?}"),
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("src", DataType::Int64, false),
        Field::new("dst", DataType::Int64, false),
        Field::new("weight", weight_type, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(sources)) as ArrayRef,
            Arc::new(Int64Array::from(destinations)) as ArrayRef,
            weights,
        ],
    )
    .unwrap();
    ctx.register_table(table_name, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
}

#[tokio::test]
async fn cugraph_sql_cpu_to_gpu_to_cpu_projects_away_unsupported_upstream_type() {
    let (backend, ctx) = backend_cugraph_sql_context_with_mode(
        SessionStateBuilder::new_with_default_features(),
        GpuExecutionMode::FunctionsOnly,
    );
    register_edges_with_upstream_only_list(&ctx, "raw_edges");
    ctx.sql(
        "CREATE VIEW filtered_edges AS \
         SELECT src, dst FROM raw_edges WHERE array_length(tags) > 0",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let df = ctx
        .sql(
            "SELECT vertex, out_degree \
             FROM cugraph_degrees_all(edges => (SELECT src, dst FROM filtered_edges)) \
             WHERE out_degree > 0 ORDER BY vertex",
        )
        .await
        .unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    let cugraph =
        find_cugraph_algo_exec(plan.as_ref()).expect("physical plan should contain the explicit cuGraph island");
    let cugraph_children = cugraph.children();
    let [edge_input] = cugraph_children.as_slice() else {
        panic!("degrees should have one edge input");
    };

    assert_eq!(classify_final_plan(plan.as_ref()), FinalPlanDisposition::Mixed);
    assert_ne!(
        plan.name(),
        "CugraphAlgoExec",
        "the public SQL filter/order must retain a CPU operator downstream of the graph island"
    );
    assert!(
        plan_contains_named_node(edge_input.as_ref(), "FilterExec"),
        "the unsupported list must be consumed by a CPU filter before the graph island"
    );
    assert!(
        edge_input.schema().field_with_name("tags").is_err(),
        "the optimized CPU projection must remove the upstream-only list before the cuGraph boundary"
    );
    assert!(!plan_contains_native_exec(edge_input.as_ref()), "the upstream view must execute through DataFusion CPU");

    let reject_rule = AlgeonNativePhysicalOptimizerRule::new(
        backend.optimizer_config().clone().with_execution_mode(GpuExecutionMode::NativeRequired),
    );
    let error = reject_rule
        .optimize(Arc::clone(&plan), &ConfigOptions::default())
        .expect_err("NoDataFusionCpu must reject this exact already-planned mixed island");
    let algeon = typed_algeon_error(&error);
    assert_eq!(algeon.code(), ErrorCode::FinalPlanRequirementUnsatisfied);
    assert_eq!(algeon.fact_value("observed_final_plan_disposition"), Some("mixed"));

    reset_arrow_host_interop_observation_for_test();
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    assert!(
        arrow_host_import_call_count_for_test() >= 1,
        "the CPU edge view must cross the explicit host-to-GPU boundary"
    );
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&plan_metrics_recursive(plan.as_ref()));
    assert_eq!(metrics.graph_runtime_rows.len(), 1, "the explicit island must record one terminal GPU observation");
    let observation = &metrics.graph_runtime_rows[0];
    assert_eq!(observation.algorithm, "degrees_all");
    assert_eq!(observation.runtime_outcome, "succeeded");
}

#[tokio::test]
async fn functions_only_keeps_sql_limit_outside_the_cugraph_function() {
    let (_backend, ctx) = backend_cugraph_sql_context_with_mode(
        SessionStateBuilder::new_with_default_features(),
        GpuExecutionMode::FunctionsOnly,
    );
    register_edge_memtable(&ctx, "limit_edges", DataType::Int64, DataType::Int64, DataType::Float64);
    let plan = ctx
        .sql("SELECT vertex, value FROM cugraph_pagerank(edges => (SELECT src, dst, weight FROM limit_edges)) LIMIT 2")
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();

    assert!(
        plan_contains_named_node(plan.as_ref(), "GlobalLimitExec")
            || plan_contains_named_node(plan.as_ref(), "LocalLimitExec"),
        "the SQL LIMIT must remain a DataFusion operator outside the cuGraph function"
    );
    let batches = collect(plan, ctx.task_ctx()).await.unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
}

/// DataFusion copies the CTE at both references. Functions-only execution
/// keeps both copies as host occurrences and a native join reads one producer;
/// either way the two references read one evaluation.
async fn assert_repeated_cugraph_cte_executes(mode: GpuExecutionMode, displayed_occurrences: usize) {
    let (_backend, ctx) = backend_cugraph_sql_context_with_mode(SessionStateBuilder::new_with_default_features(), mode);
    register_edge_memtable(&ctx, "shared_cte_edges", DataType::Int64, DataType::Int64, DataType::Float64);
    let plan = ctx
        .sql(
            "WITH graph_result AS (\
                 SELECT vertex, in_degree, out_degree \
                 FROM cugraph_degrees_all(edges => (SELECT src, dst, weight FROM shared_cte_edges))\
             ) \
             SELECT a.vertex, a.out_degree, b.in_degree \
             FROM graph_result a JOIN graph_result b ON a.vertex = b.vertex \
             ORDER BY a.vertex",
        )
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    assert_eq!(
        rendered.matches("CugraphAlgoExec: algorithm=DegreesAll").count(),
        displayed_occurrences,
        "the execution policy must preserve its declared CTE placement:\n{rendered}"
    );
    let batches = collect(Arc::clone(&plan), ctx.task_ctx())
        .await
        .expect("both references to one cuGraph table provider must execute");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&plan_metrics_recursive(plan.as_ref()));
    assert_eq!(metrics.graph_runtime_rows.len(), 1, "both CTE references must read one graph evaluation");
}

#[tokio::test]
async fn functions_only_executes_repeated_cugraph_cte_occurrences() {
    assert_repeated_cugraph_cte_executes(GpuExecutionMode::FunctionsOnly, 2).await;
}

async fn native_preferred_executes_repeated_cugraph_cte_occurrences() {
    assert_repeated_cugraph_cte_executes(GpuExecutionMode::NativePreferred, 1).await;
}

async fn cugraph_sql_keeps_native_inputs_device_resident_for_native_downstream() {
    let (backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_phase_c_top_k_edges(&ctx, "phase_c_top_k_edges", DataType::Float64);

    let df = ctx.sql(CPU_INPUT_BFS_SQL).await.unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    let cugraph = find_cugraph_algo_exec(plan.as_ref()).expect("physical plan should contain CugraphAlgoExec");
    let cugraph_display = displayable(cugraph).indent(false).to_string();
    let cugraph_children = cugraph.children();
    assert_eq!(cugraph_children.len(), 1, "BFS should retain its edge child");
    assert!(
        cugraph_children.iter().all(|child| cugraph_input_is_native_gpu_producer(child.as_ref())),
        "backend-managed edge and side inputs should remain native or transparently cooperative:\n{cugraph_display}"
    );

    reset_arrow_host_interop_observation_for_test();
    let batches = collect(plan, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        arrow_host_import_call_count_for_test(),
        1,
        "the native edge source should import once without an extra cuGraph boundary"
    );
    assert_eq!(
        arrow_host_export_call_count_for_test(),
        1,
        "cuGraph output must stay device-resident until the composed root materializes"
    );
    let batch = single_batch(&batches);
    assert_eq!(batch.num_rows(), 4);
    assert_eq!(bfs_distance_for(batch, 0), Some(0));
    assert_eq!(bfs_distance_for(batch, 1), Some(1));
    assert_eq!(bfs_distance_for(batch, 2), Some(1));
    assert_eq!(bfs_distance_for(batch, 3), Some(2));

    let top_k_attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let top_k_completion = top_k_attempt.completion();
    let top_k_plan = top_k_attempt.plan_sql(&ctx, BFS_TOP_K_SQL).await.unwrap();
    assert_eq!(schema_field_names(top_k_plan.schema().as_ref()), vec!["vertex", "distance", "predecessor"]);
    assert!(top_k_plan.schema().field_with_name("predecessor").unwrap().is_nullable());
    let mut top_k_stream = top_k_attempt.execute_physical_plan(Arc::clone(&top_k_plan), &ctx).unwrap();
    let mut top_k_batches = Vec::new();
    while let Some(batch) = top_k_stream.next().await {
        top_k_batches.push(batch.expect("BFS top-k must execute through the admitted composed schedule"));
    }
    let report = top_k_completion.await;
    assert!(matches!(report.outcome, AttemptOutcome::Succeeded));
    assert!(report.admission.is_some(), "BFS top-k must execute under one admitted fixed cap");
    assert_eq!(top_k_batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 100);
    let distances = top_k_batches
        .iter()
        .flat_map(|batch| {
            batch.column(1).as_any().downcast_ref::<Int64Array>().unwrap().values().iter().copied().collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    assert_eq!(distances, (0_i64..100).collect::<Vec<_>>());
}

#[tokio::test]
async fn cugraph_sql_native_required_composes_bipartite_aggregate_edges_and_result_relations() {
    let dir = unique_temp_dir("algeon-datafusion-cugraph-bipartite-composition");
    let events_path = dir.join("events.parquet");
    let metadata_path = dir.join("metadata.parquet");
    let events_schema = Arc::new(Schema::new(vec![
        Field::new("item_id", DataType::Int64, false),
        Field::new("user_id", DataType::Int64, false),
        Field::new("event_type", DataType::Utf8, false),
    ]));
    let events = RecordBatch::try_new(
        Arc::clone(&events_schema),
        vec![
            Arc::new(Int64Array::from(vec![0, 0, 1, 1, 9])),
            Arc::new(Int64Array::from(vec![0, 0, 0, 0, 9])),
            Arc::new(StringArray::from(vec!["item_view", "item_view", "item_view", "item_view", "purchase"])),
        ],
    )
    .unwrap();
    let mut writer = ArrowWriter::try_new(
        fs::File::create(&events_path).unwrap(),
        events_schema,
        Some(WriterProperties::builder().set_max_row_group_row_count(Some(2)).build()),
    )
    .unwrap();
    writer.write(&events).unwrap();
    writer.close().unwrap();
    let metadata_schema = Arc::new(Schema::new(vec![
        Field::new("item_id", DataType::Int64, false),
        Field::new("segment", DataType::Utf8, false),
        Field::new("active", DataType::Boolean, false),
    ]));
    let metadata = RecordBatch::try_new(
        Arc::clone(&metadata_schema),
        vec![
            Arc::new(Int64Array::from(vec![0, 1, 9])),
            Arc::new(StringArray::from(vec!["viewed", "viewed", "excluded"])),
            Arc::new(BooleanArray::from(vec![true, true, false])),
        ],
    )
    .unwrap();
    let mut writer = ArrowWriter::try_new(fs::File::create(&metadata_path).unwrap(), metadata_schema, None).unwrap();
    writer.write(&metadata).unwrap();
    writer.close().unwrap();
    let (backend, ctx) = backend_cugraph_sql_context_with_mode(
        SessionStateBuilder::new_with_default_features().with_config(SessionConfig::new().with_target_partitions(4)),
        GpuExecutionMode::NativeRequired,
    );
    ctx.register_parquet("merrec_events", events_path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
    ctx.register_parquet("item_metadata", metadata_path.to_str().unwrap(), ParquetReadOptions::default())
        .await
        .unwrap();
    let queries = [
        "SELECT vertex, value FROM cugraph_pagerank(\
             edges => (SELECT item_id AS src, -(user_id + 1) AS dst, CAST(COUNT(*) AS DOUBLE) AS weight \
                       FROM merrec_events WHERE event_type = 'item_view' GROUP BY item_id, user_id), \
             directed => false) WHERE vertex >= 0 ORDER BY value DESC, vertex LIMIT 20",
        "WITH ranked AS (SELECT vertex, value FROM cugraph_pagerank(\
             edges => (SELECT e.item_id AS src, -(e.user_id + 1) AS dst, CAST(COUNT(*) AS DOUBLE) AS weight \
                       FROM merrec_events e JOIN item_metadata m ON e.item_id = m.item_id \
                       WHERE e.event_type = 'item_view' AND m.active GROUP BY e.item_id, e.user_id), \
             directed => false)) \
         SELECT m.segment, COUNT(*) AS item_count, SUM(r.value) AS rank_sum \
         FROM ranked r JOIN item_metadata m ON r.vertex = m.item_id \
         WHERE r.vertex >= 0 AND r.value > 0 GROUP BY m.segment ORDER BY rank_sum DESC LIMIT 20",
    ];
    let mut expected_rank_sum = 0.0;
    for (index, sql) in queries.into_iter().enumerate() {
        let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
        let completion = attempt.completion();
        let plan = attempt.plan_sql(&ctx, sql).await.unwrap();
        assert_eq!(
            classify_final_plan(plan.as_ref()),
            FinalPlanDisposition::Native,
            "{}",
            displayable(plan.as_ref()).indent(false)
        );
        let graph = find_cugraph_algo_exec(plan.as_ref()).unwrap();
        assert!(
            graph.children().into_iter().all(|child| cugraph_input_is_native_gpu_producer(child.as_ref())),
            "{}",
            displayable(plan.as_ref()).indent(false)
        );
        let mut stream = attempt.execute_physical_plan(Arc::clone(&plan), &ctx).unwrap();
        let first = stream.next().await.unwrap().unwrap();
        let live_ledgers = backend.diagnostics().unwrap().ledgers;
        assert_eq!(live_ledgers[0].active_attempts, 1);
        assert_eq!(live_ledgers[0].grants.len(), 1);
        assert!(!completion.is_ready());
        let mut batches = vec![first];
        while let Some(batch) = stream.next().await {
            batches.push(batch.unwrap());
        }
        let report = completion.await;
        assert!(matches!(report.outcome, AttemptOutcome::Succeeded));
        assert_eq!(report.capacity_disposition, AttemptCapacityDisposition::Released);
        assert_eq!(report.cleanup_disposition, AttemptCleanupDisposition::Completed);
        assert!(report.admission.is_some());
        let metrics = NativeDataFusionExecutionMetrics::from_metrics(&plan_metrics_recursive(plan.as_ref()));
        assert_eq!(metrics.graph_runtime_rows.len(), 1);
        assert!(metrics.graph_runtime_rows.iter().all(|row| row.input_boundary == "gpu_resident"
            && row.output_boundary == "gpu_resident"
            && row.device_to_host_materializations == 0));
        let batch = single_batch(&batches);
        if index == 0 {
            let rows = pagerank_rows(&batches);
            assert_eq!(rows.len(), 2);
            let mut vertices = rows.iter().map(|row| row.vertex).collect::<Vec<_>>();
            vertices.sort_unstable();
            assert_eq!(vertices, vec![0, 1]);
            assert!((rows[0].value - rows[1].value).abs() < 1e-12);
            expected_rank_sum = rows.iter().map(|row| row.value).sum();
        } else {
            assert_eq!(batch.num_rows(), 1);
            assert_eq!(array_value_to_string(batch.column(0).as_ref(), 0).unwrap(), "viewed");
            assert_eq!(batch.column(1).as_any().downcast_ref::<Int64Array>().unwrap().value(0), 2);
            assert!(
                (batch.column(2).as_any().downcast_ref::<Float64Array>().unwrap().value(0) - expected_rank_sum).abs()
                    < 1e-12
            );
        }
        // The report seal precedes the envelope drop that releases ledger capacity.
        timeout(Duration::from_secs(5), async {
            loop {
                let ledgers = backend.diagnostics().unwrap().ledgers;
                if ledgers.iter().all(|ledger| ledger.active_attempts == 0 && ledger.grants.is_empty()) {
                    break;
                }
                yield_now().await;
            }
        })
        .await
        .expect("completed PageRank query must release its attempt and immutable grant");
    }
    drop_session_context_on_blocking_thread(ctx).await;
    fs::remove_dir_all(dir).unwrap();
}

/// The MerRec Barbie statement over two small tables. Each period's DISTINCT
/// of the joined likes is inlined into one personalized PageRank and one
/// PageRank edge input, with the period filter pushed below the DISTINCT.
/// `fans` reads the DISTINCT without that filter.
const PERIOD_LIFT_SQL: &str = "WITH likes AS (\
       SELECT DISTINCT -(e.user_id + 1) AS src, i.brand_id AS dst, e.day >= 10 AS late \
       FROM events e JOIN items i ON i.item_id = e.item_id WHERE e.event_type = 'like'), \
     lift_early AS (\
       SELECT p.vertex, p.value / r.value AS lift \
       FROM cugraph_personalized_pagerank(\
         edges => (SELECT src, dst FROM likes WHERE NOT late), \
         personalization => (SELECT 1 AS vertex, 1.0 AS value), directed => false) p \
       JOIN cugraph_pagerank(edges => (SELECT src, dst FROM likes WHERE NOT late), directed => false) r \
         ON r.vertex = p.vertex), \
     lift_late AS (\
       SELECT p.vertex, p.value / r.value AS lift \
       FROM cugraph_personalized_pagerank(\
         edges => (SELECT src, dst FROM likes WHERE late), \
         personalization => (SELECT 1 AS vertex, 1.0 AS value), directed => false) p \
       JOIN cugraph_pagerank(edges => (SELECT src, dst FROM likes WHERE late), directed => false) r \
         ON r.vertex = p.vertex), \
     fans AS (\
       SELECT dst AS brand_id, SUM(CASE WHEN late THEN 0 ELSE 1 END) AS fans_early, \
         SUM(CASE WHEN late THEN 1 ELSE 0 END) AS fans_late \
       FROM likes GROUP BY dst) \
     SELECT l.vertex, f.fans_early, f.fans_late, e.lift AS lift_early, l.lift AS lift_late, \
       l.lift / e.lift AS lift_change \
     FROM lift_late l JOIN lift_early e ON e.vertex = l.vertex JOIN fans f ON f.brand_id = l.vertex \
     WHERE l.vertex > 0 ORDER BY lift_change DESC, l.vertex LIMIT 25";

/// Registers `events(user_id, item_id, event_type, day)` and
/// `items(item_id, brand_id)`. Repeated likes of one brand collapse in the
/// DISTINCT, and the `view` row drops out before it.
async fn register_brand_likes(ctx: &SessionContext, dir: &std::path::Path) {
    let events_schema = Arc::new(Schema::new(vec![
        Field::new("user_id", DataType::Int64, false),
        Field::new("item_id", DataType::Int64, false),
        Field::new("event_type", DataType::Utf8, false),
        Field::new("day", DataType::Int64, false),
    ]));
    let events = RecordBatch::try_new(
        Arc::clone(&events_schema),
        vec![
            Arc::new(Int64Array::from(vec![0, 0, 0, 1, 1, 2, 2, 0, 3, 3, 1])),
            Arc::new(Int64Array::from(vec![0, 1, 2, 2, 4, 4, 0, 4, 0, 2, 1])),
            Arc::new(StringArray::from(vec![
                "like", "like", "like", "like", "like", "like", "view", "like", "like", "like", "like",
            ])),
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14])),
        ],
    )
    .unwrap();
    let items_schema = Arc::new(Schema::new(vec![
        Field::new("item_id", DataType::Int64, false),
        Field::new("brand_id", DataType::Int64, false),
    ]));
    let items = RecordBatch::try_new(
        Arc::clone(&items_schema),
        vec![Arc::new(Int64Array::from(vec![0, 1, 2, 3, 4])), Arc::new(Int64Array::from(vec![1, 1, 2, 2, 3]))],
    )
    .unwrap();
    for (name, schema, batch) in [("events", events_schema, events), ("items", items_schema, items)] {
        let path = dir.join(format!("{name}.parquet"));
        let mut writer = ArrowWriter::try_new(fs::File::create(&path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        ctx.register_parquet(name, path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
    }
}

/// `(vertex, fans_early, fans_late, lift_early, lift_late)` rows by vertex.
fn period_lift_rows(batches: &[RecordBatch]) -> Vec<(i64, i64, i64, f64, f64)> {
    let mut rows = batches
        .iter()
        .flat_map(|batch| {
            let int = |column: usize| batch.column(column).as_any().downcast_ref::<Int64Array>().unwrap();
            let float = |column: usize| batch.column(column).as_any().downcast_ref::<Float64Array>().unwrap();
            (0..batch.num_rows())
                .map(|row| {
                    (int(0).value(row), int(1).value(row), int(2).value(row), float(3).value(row), float(4).value(row))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    rows.sort_by_key(|row| row.0);
    rows
}

#[tokio::test]
async fn cugraph_edge_inputs_of_one_period_read_one_shared_distinct() {
    let dir = unique_temp_dir("algeon-datafusion-cugraph-shared-edges");
    // The strict single-partition session of the MerRec server, where
    // DataFusion wraps each graph input in a `CooperativeExec`.
    let (backend, ctx) = backend_cugraph_sql_context_with_mode(
        SessionStateBuilder::new_with_default_features().with_config(SessionConfig::new().with_target_partitions(1)),
        GpuExecutionMode::NativeRequired,
    );
    register_brand_likes(&ctx, &dir).await;
    let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let completion = attempt.completion();
    let plan = attempt.plan_sql(&ctx, PERIOD_LIFT_SQL).await.unwrap();
    // The display repeats a producer under each unit that reads it.
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    let producers =
        rendered.lines().filter(|line| line.contains("shared_consumers=5")).map(str::trim).collect::<BTreeSet<_>>();
    assert_eq!(producers.len(), 1, "one producer for both periods and the root:\n{rendered}");

    // Both edge units of each period and the root's `fans` copy read the one
    // producer, each under a filter over its own period or brands.
    let mut readers = BTreeMap::<String, BTreeSet<usize>>::new();
    let diagnostics = attempt.planning_diagnostics().expect("native planning diagnostics");
    for candidate in &diagnostics.native_optimizer.shared_resident_extraction.candidates {
        if candidate.decision == SharedResidentExtractionDecision::Extracted {
            readers
                .entry(candidate.resident_input_name.clone().expect("an extracted candidate names its producer"))
                .or_default()
                .insert(candidate.attempt_fragment.expect("island candidates name their unit"));
        }
    }
    assert_eq!(readers.into_values().collect::<Vec<_>>(), [BTreeSet::from([0, 1, 3, 4, 6])]);

    let mut stream = attempt.execute_physical_plan(Arc::clone(&plan), &ctx).unwrap();
    let mut batches = Vec::new();
    while let Some(batch) = stream.next().await {
        batches.push(batch.expect("both periods execute under one attempt"));
    }
    let report = completion.await;
    assert!(matches!(report.outcome, AttemptOutcome::Succeeded));
    assert_eq!(report.capacity_disposition, AttemptCapacityDisposition::Released);
    assert_eq!(report.cleanup_disposition, AttemptCleanupDisposition::Completed);
    let metrics = attempt.sealed_native_execution_snapshot().expect("sealed native execution snapshot").metrics;
    // The one producer scans both files once.
    assert_eq!(metrics.parquet_files, 2, "{metrics:?}");
    assert_eq!(metrics.graph_runtime_rows.len(), 4, "{metrics:?}");
    drop(attempt);
    let rows = period_lift_rows(&batches);
    assert_eq!(rows.iter().map(|row| (row.0, row.1, row.2)).collect::<Vec<_>>(), [(1, 1, 2), (2, 2, 1), (3, 2, 1)]);
    drop_session_context_on_blocking_thread(ctx).await;
    // One backend may be live in a process.
    assert!(backend.close_and_wait(Duration::from_secs(10)).unwrap().gpu_resource_quiescent);

    // DataFusion computes the CTE once for each reader.
    let (_cpu_backend, cpu_ctx) = backend_cugraph_sql_context_with_mode(
        SessionStateBuilder::new_with_default_features(),
        GpuExecutionMode::FunctionsOnly,
    );
    register_brand_likes(&cpu_ctx, &dir).await;
    let cpu_plan = cpu_ctx.sql(PERIOD_LIFT_SQL).await.unwrap().create_physical_plan().await.unwrap();
    let cpu_rows = period_lift_rows(&collect(cpu_plan, cpu_ctx.task_ctx()).await.unwrap());
    assert_eq!(cpu_rows.len(), rows.len());
    for (native, reference) in rows.iter().zip(&cpu_rows) {
        assert_eq!((native.0, native.1, native.2), (reference.0, reference.1, reference.2));
        assert!(
            (native.3 - reference.3).abs() < 1e-9 && (native.4 - reference.4).abs() < 1e-9,
            "{rows:?} {cpu_rows:?}"
        );
    }
    drop_session_context_on_blocking_thread(cpu_ctx).await;
    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn cugraph_sql_gpu_pagerank_forceatlas2_join_executes_as_one_scheduled_composed_attempt() {
    let (backend, ctx) = default_backend_cugraph_sql_context();
    register_edge_memtable(&ctx, "graph_edges", DataType::Int64, DataType::Int64, DataType::Float64);
    register_phase_c_top_k_edges(&ctx, "phase_c_top_k_edges", DataType::Float64);
    register_phase_c_top_k_edges(&ctx, "phase_c_top_k_edges_float32", DataType::Float32);
    let plan = ctx.sql(PAGERANK_FORCEATLAS2_JOIN_SQL).await.unwrap().create_physical_plan().await.unwrap();
    let composed =
        find_composed_exec(plan.as_ref()).expect("the canonical two-producer topology lowers to one composed root");
    assert_eq!(composed.children().len(), 2, "the composed root keeps both scheduled graph occurrences");

    reset_arrow_host_interop_observation_for_test();
    let batches = collect(plan, ctx.task_ctx())
        .await
        .expect("the complete composed schedule must execute both graph producers and their join");
    let batch = single_batch(&batches);
    assert_eq!(schema_field_names(batch.schema().as_ref()), vec!["vertex", "pagerank_value", "x", "y"]);
    assert_eq!(batch.num_rows(), 2);
    let mut vertices = int64_column(batch, 0);
    vertices.sort_unstable();
    assert_eq!(vertices, vec![0, 1]);
    let pagerank = batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap();
    let x = batch.column(2).as_any().downcast_ref::<Float32Array>().unwrap();
    let y = batch.column(3).as_any().downcast_ref::<Float32Array>().unwrap();
    for row in 0..batch.num_rows() {
        assert!(pagerank.value(row).is_finite() && pagerank.value(row) > 0.0);
        assert!(x.value(row).is_finite());
        assert!(y.value(row).is_finite());
    }

    for (_weight_type, sql) in
        [(DataType::Float32, PAGERANK_FLOAT32_TOP_K_SQL), (DataType::Float64, PAGERANK_TOP_K_SQL)]
    {
        let top_k_attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
        let top_k_completion = top_k_attempt.completion();
        let top_k_plan = top_k_attempt.plan_sql(&ctx, sql).await.unwrap();
        assert_eq!(schema_field_names(top_k_plan.schema().as_ref()), vec!["vertex", "value"]);
        assert_eq!(top_k_plan.schema().field_with_name("value").unwrap().data_type(), &DataType::Float64);
        let mut top_k_stream = top_k_attempt.execute_physical_plan(Arc::clone(&top_k_plan), &ctx).unwrap();
        let mut top_k_batches = Vec::new();
        while let Some(batch) = top_k_stream.next().await {
            top_k_batches.push(batch.expect("PageRank top-k must execute through the admitted composed schedule"));
        }
        let report = top_k_completion.await;
        assert!(matches!(report.outcome, AttemptOutcome::Succeeded));
        assert!(report.admission.is_some(), "PageRank top-k must execute under one admitted fixed cap");
        let rows = pagerank_rows(&top_k_batches);
        assert_eq!(rows.len(), 100);
        assert!(rows.windows(2).all(|pair| pair[0].value >= pair[1].value));
    }

    for (algorithm, sql) in [
        (
            "PageRank",
            "SELECT vertex, value FROM cugraph_pagerank(\
             edges => (SELECT src, dst, weight FROM phase_c_top_k_edges)) LIMIT 3",
        ),
        (
            "Eigenvector",
            "SELECT vertex, value FROM cugraph_eigenvector_centrality(\
             edges => (SELECT src, dst, weight FROM phase_c_top_k_edges)) LIMIT 3",
        ),
    ] {
        let plan = ctx.sql(sql).await.unwrap().create_physical_plan().await.unwrap();
        let batches = collect(plan, ctx.task_ctx())
            .await
            .unwrap_or_else(|error| panic!("{algorithm} bare limit must execute: {error}"));
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    }
}

#[tokio::test]
async fn cugraph_sql_gpu_composed_attempt_retains_context_grant_and_gpu_results_until_consumer_output_drains() {
    let (backend, ctx) = default_backend_cugraph_sql_context();
    register_edge_memtable(&ctx, "graph_edges", DataType::Int64, DataType::Int64, DataType::Float64);

    let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let completion = attempt.completion();
    reset_arrow_host_interop_observation_for_test();
    let plan = attempt.plan_sql(&ctx, PAGERANK_FORCEATLAS2_JOIN_SQL).await.unwrap();
    let mut stream = attempt.execute_physical_plan(Arc::clone(&plan), &ctx).unwrap();

    // The first result batch is materialized only after both graph producer
    // handles feed the native join consumer. The deferred cursor still owns
    // the final GPU result and its admitted context until the stream reaches
    // EOF, so admission must remain live here.
    let first = stream.next().await.expect("the composed consumer must produce a host batch").unwrap();
    assert_eq!(first.num_rows(), 2);
    assert!(!completion.is_ready(), "the attempt cannot seal while its deferred native cursor remains live");

    let admission = backend.diagnostics().unwrap().admission;
    assert_eq!(admission.active_queries, 1, "the context lease must survive the first deferred host batch");
    let live_ledgers = backend.diagnostics().unwrap().ledgers;
    let [live_ledger] = live_ledgers.as_slice() else {
        panic!("one-device fixture must expose exactly one ledger: {live_ledgers:#?}");
    };
    assert_eq!(live_ledger.active_attempts, 1);
    assert_eq!(live_ledger.grants.len(), 1, "the immutable attempt grant remains owned by the deferred cursor");
    let live_grant = &live_ledger.grants[0];
    assert!(live_grant.grant_bytes > 0);
    let live_ledger_sequence = live_ledger.sequence;

    while let Some(batch) = stream.next().await {
        batch.expect("the composed consumer stream must complete without a second execution path");
    }
    // The deferred consumer's metrics reach DataFusion once its cursor ends.
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&plan_metrics_recursive(plan.as_ref()));
    assert_eq!(metrics.graph_runtime_rows.len(), 2, "the composed attempt must record both graph producers");
    assert!(metrics.graph_runtime_rows.iter().all(|row| {
        row.runtime_outcome == "succeeded"
            && row.input_boundary == "gpu_resident"
            && row.output_boundary == "gpu_resident"
            && row.device_to_host_materializations == 0
    }));

    let dynamic_filter_producers =
        metrics.dynamic_filter_runtime_rows.iter().filter(|row| row.event == "produced").collect::<Vec<_>>();
    assert_eq!(
        metrics.dynamic_filter_produced_count, 1,
        "the filter predicate must produce one bounded dynamic-filter payload"
    );
    assert_eq!(dynamic_filter_producers.len(), 1, "the composed join must produce one dynamic-filter payload");
    assert_eq!(dynamic_filter_producers[0].producer_kind, "hash_join_build");
    assert!(dynamic_filter_producers[0].producer_rows.is_some_and(|rows| rows > 0));
    assert_eq!(
        plan_metric_usize(plan.as_ref(), "compiled_pipeline_host_arrow_sinks"),
        1,
        "the composed consumer must retain one deferred host-output sink",
    );
    assert_eq!(
        metrics.device_to_host_materializations, 1,
        "dynamic-filter keys stay on the GPU; only the deferred composed consumer output materializes host Arrow",
    );
    assert_eq!(
        arrow_host_export_call_count_for_test(),
        metrics.device_to_host_materializations,
        "the cuDF interop observation must match the categorized native D2H boundaries",
    );

    let report = completion.await;
    assert!(matches!(report.outcome, AttemptOutcome::Succeeded));
    assert_eq!(
        report.cleanup_disposition,
        AttemptCleanupDisposition::Completed,
        "the terminal owner must complete one context/grant cleanup before it seals",
    );
    assert_eq!(
        report.capacity_disposition,
        AttemptCapacityDisposition::Released,
        "the successful attempt must release rather than retain its immutable grant",
    );
    assert_eq!(report.cleanup_failure_count, 0);
    assert!(report.cleanup_failure_count_complete);

    let admission_fact = report.admission.as_ref().expect("the composed query must be admitted");
    assert_eq!(report.device_ordinal, Some(live_ledger.device_ordinal));
    assert_eq!(admission_fact.device_ordinal, live_ledger.device_ordinal);
    assert_eq!(admission_fact.grant_bytes, live_grant.grant_bytes);

    timeout(Duration::from_secs(5), async {
        loop {
            let admission = backend.diagnostics().unwrap().admission;
            let released_ledgers = backend.diagnostics().unwrap().ledgers;
            if admission.active_queries == 0
                && released_ledgers.iter().all(|ledger| ledger.active_attempts == 0 && ledger.grants.is_empty())
            {
                break;
            }
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("stream EOF must release the context lease and immutable grant exactly once");

    let released_ledgers = backend.diagnostics().unwrap().ledgers;
    let [released_ledger] = released_ledgers.as_slice() else {
        panic!("one-device fixture must expose exactly one ledger after cleanup: {released_ledgers:#?}");
    };
    assert_eq!(released_ledger.active_attempts, 0);
    assert_eq!(released_ledger.live_grants_bytes, 0);
    assert!(released_ledger.grants.is_empty());
    assert!(
        released_ledger.sequence > live_ledger_sequence,
        "the live grant must transition to one completed release after the cursor drains",
    );
}

#[tokio::test]
async fn cugraph_sql_gpu_composed_attempt_returns_cache_checkouts_before_deferred_output_and_preserves_cache_affinity()
{
    const CACHE_CAP_BYTES: u64 = 16 * 1024 * 1024;

    let dir = unique_temp_dir("algeon-datafusion-cugraph-composed-cache-lifecycle");
    let path = dir.join("graph_edges.parquet");
    write_tiny_directed_edges(&path);

    let profile = GpuDeviceProfile::new(0)
        .with_default_query_limit_bytes(128 * 1024 * 1024)
        .with_cache_cap_bytes(CACHE_CAP_BYTES);
    let device = GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder().with_devices([device]).build().unwrap();
    let cugraph = CugraphSqlConfig::default();
    let mut config = SessionConfig::new()
        .with_target_partitions(1)
        .with_repartition_file_scans(false)
        .with_repartition_aggregations(false)
        .with_repartition_sorts(false);
    config.options_mut().optimizer.enable_dynamic_filter_pushdown = false;
    let state = backend
        .install_on(SessionStateBuilder::new().with_config(config).with_default_features())
        .unwrap()
        .try_with_cugraph_sql(cugraph)
        .expect("install cuGraph SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);
    ctx.register_parquet("graph_edges", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();

    // Prime the graph cache from the production two-producer SQL shape. The
    // local Parquet source gives PageRank a stable cacheable identity;
    // ForceAtlas2 currently stays on its owning uncached graph-builder path.
    let primer = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let primer_completion = primer.completion();
    let mut primer_stream = primer.execute_sql(&ctx, PAGERANK_FORCEATLAS2_JOIN_SQL).await.unwrap();
    while let Some(batch) = primer_stream.next().await {
        batch.expect("the cache-primer attempt must complete");
    }
    let primer_report = primer_completion.await;
    assert!(matches!(primer_report.outcome, AttemptOutcome::Succeeded));

    let primed_ledgers = backend.diagnostics().unwrap().ledgers;
    let [primed_ledger] = primed_ledgers.as_slice() else {
        panic!("one-device fixture must expose one cache-backed ledger: {primed_ledgers:#?}");
    };
    let primed_caches = backend.diagnostics().unwrap().caches;
    let [primed_cache] = primed_caches.as_slice() else {
        panic!("one cache-enabled device must expose one cache report: {primed_caches:#?}");
    };
    assert_eq!(primed_cache.device_ordinal, primed_ledger.device_ordinal);
    assert_eq!(primed_cache.cache_cap_bytes, CACHE_CAP_BYTES);
    assert!(primed_cache.ledger_sequence >= primed_ledger.sequence);
    assert_eq!(primed_cache.ledger_evictable_resident_bytes, primed_ledger.cache_evictable_resident_bytes);
    assert_eq!(primed_cache.ledger_pinned_in_use_bytes, primed_ledger.cache_pinned_in_use_bytes);
    assert!(primed_cache.ledger_evictable_resident_bytes > 0, "the primed graphs must remain cache-owned");
    assert_eq!(primed_cache.ledger_pinned_in_use_bytes, 0, "the primer must not strand a graph checkout pin");
    assert_eq!(primed_cache.graph.insertions, 1, "the cacheable PageRank producer must retain one parked graph");
    assert_eq!(primed_cache.graph.available_entries, 1);
    assert_eq!(primed_cache.graph.checked_out_entries, 0);
    assert_eq!(primed_cache.graph.preparation_pins, 0);

    let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let completion = attempt.completion();
    let plan = attempt.plan_sql(&ctx, PAGERANK_FORCEATLAS2_JOIN_SQL).await.unwrap();
    let mut stream = attempt.execute_physical_plan(Arc::clone(&plan), &ctx).unwrap();
    let first =
        stream.next().await.expect("the composed cache-hit attempt must yield its deferred host output").unwrap();
    assert!(first.num_rows() > 0);
    assert!(!completion.is_ready(), "the deferred host cursor must still own the live attempt after its first batch");

    let live_ledgers = backend.diagnostics().unwrap().ledgers;
    let [live_ledger] = live_ledgers.as_slice() else {
        panic!("one-device fixture must expose one live cache-backed ledger: {live_ledgers:#?}");
    };
    assert_eq!(live_ledger.active_attempts, 1);
    assert_eq!(live_ledger.grants.len(), 1);
    let live_caches = backend.diagnostics().unwrap().caches;
    let [live_cache] = live_caches.as_slice() else {
        panic!("one cache-enabled device must expose one live cache report: {live_caches:#?}");
    };
    assert_eq!(live_cache.device_ordinal, live_ledger.device_ordinal);
    assert_eq!(live_cache.allocation_domain_id, primed_cache.allocation_domain_id);
    assert_eq!(live_cache.cache_cap_bytes, CACHE_CAP_BYTES);
    assert!(live_cache.ledger_sequence >= live_ledger.sequence);
    assert_eq!(live_cache.ledger_evictable_resident_bytes, live_ledger.cache_evictable_resident_bytes);
    assert_eq!(live_cache.ledger_pinned_in_use_bytes, live_ledger.cache_pinned_in_use_bytes);
    assert_eq!(live_cache.graph.lookup_hits, primed_cache.graph.lookup_hits + 1);
    assert_eq!(live_cache.graph.available_entries, 1);
    assert_eq!(
        live_cache.graph.checked_out_entries, 0,
        "the PageRank graph checkout must return before the composed host cursor drains"
    );
    assert_eq!(live_cache.graph.preparation_pins, 0);
    assert_eq!(
        live_cache.ledger_pinned_in_use_bytes, 0,
        "the retained consumer output must not retain a graph-cache pin"
    );
    assert!(
        live_cache.ledger_evictable_resident_bytes > 0,
        "the returned graphs must remain owned by the cache domain"
    );

    while let Some(batch) = stream.next().await {
        batch.expect("the cache-hit composed consumer stream must complete");
    }
    let report = completion.await;
    let admission = report.admission.as_ref().expect("cache-hit attempt must retain its admission fact");
    assert_eq!(
        admission.device_ordinal, live_cache.device_ordinal,
        "the cache domain and admitted attempt must retain device affinity"
    );
    let evidence = report.resource_evidence.expect("cache-backed attempt must seal resource evidence");
    assert_eq!(evidence.cache_evictable_resident_bytes.value, Some(live_ledger.cache_evictable_resident_bytes));
    assert_eq!(evidence.cache_pinned_in_use_bytes.value, Some(0));

    let released_caches = backend.diagnostics().unwrap().caches;
    let [released_cache] = released_caches.as_slice() else {
        panic!("one cache-enabled device must retain one report after attempt cleanup: {released_caches:#?}");
    };
    assert_eq!(released_cache.allocation_domain_id, live_cache.allocation_domain_id);
    assert_eq!(released_cache.graph.lookup_hits, live_cache.graph.lookup_hits);
    assert_eq!(released_cache.graph.available_entries, 1);
    assert_eq!(released_cache.graph.checked_out_entries, 0);
    assert_eq!(released_cache.graph.preparation_pins, 0);

    fs::remove_dir_all(dir).ok();
}

/// A resident graph key names the vertex type of the graph it caches. BFS
/// from a source inside the Int32 range caches a graph built from Int32 ids,
/// and a repeat checks it out. A source above the Int32 range keeps the call
/// on Int64 ids, so it builds its own graph without checking out the Int32
/// one and fails as an absent source does on an Int64 graph.
#[tokio::test]
async fn cugraph_sql_resident_graph_key_names_the_narrowed_vertex_type() {
    const CACHE_CAP_BYTES: u64 = 16 * 1024 * 1024;

    let dir = unique_temp_dir("algeon-datafusion-cugraph-narrowed-graph-key");
    let path = dir.join("graph_edges.parquet");
    write_tiny_directed_edges(&path);
    let profile = GpuDeviceProfile::new(0)
        .with_default_query_limit_bytes(128 * 1024 * 1024)
        .with_cache_cap_bytes(CACHE_CAP_BYTES);
    let device = GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder().with_devices([device]).build().unwrap();
    let state = backend
        .install_on(
            SessionStateBuilder::new()
                .with_config(SessionConfig::new().with_target_partitions(1))
                .with_default_features(),
        )
        .unwrap()
        .try_with_cugraph_sql(CugraphSqlConfig::default())
        .expect("install cuGraph SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);
    ctx.register_parquet("graph_edges", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();

    let run_bfs = |source_vertex: i64| {
        let backend = &backend;
        let ctx = &ctx;
        async move {
            let sql = format!(
                "SELECT vertex, distance FROM cugraph_bfs(edges => (SELECT src, dst FROM graph_edges), \
                 source_vertex => {source_vertex})"
            );
            let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
            let completion = attempt.completion();
            let mut stream = attempt.execute_sql(ctx, &sql).await.unwrap();
            let mut outcome = Ok(0);
            while let Some(batch) = stream.next().await {
                outcome = match (outcome, batch) {
                    (Ok(rows), Ok(batch)) => Ok(rows + batch.num_rows()),
                    (Ok(_), Err(error)) => Err(error.to_string()),
                    (failed, _) => failed,
                };
            }
            completion.await;
            let caches = backend.diagnostics().unwrap().caches;
            let [cache] = caches.as_slice() else {
                panic!("one cache-enabled device must expose one cache report: {caches:#?}");
            };
            (outcome, cache.graph.insertions, cache.graph.lookup_hits)
        }
    };

    let (rows, insertions, hits) = run_bfs(0).await;
    assert_eq!((rows, insertions), (Ok(6), 1), "the first in-range call caches one graph");
    let (rows, insertions, repeat_hits) = run_bfs(0).await;
    assert_eq!((rows, insertions, repeat_hits), (Ok(6), 1, hits + 1), "the repeat checks the graph out");
    let (outcome, insertions, wide_hits) = run_bfs(1 << 32).await;
    assert_eq!((insertions, wide_hits), (1, repeat_hits), "the Int32 graph's key does not name an Int64 graph");
    let error = outcome.expect_err("a source absent from the graph must fail");
    assert!(error.contains("BFS sources contain a vertex that is not in the graph"), "{error}");
    fs::remove_dir_all(dir).ok();
}

// Per-algorithm Python-oracle GPU tests for PageRank, BFS, and Louvain
// previously lived here. They have been subsumed by the registry-driven
// `tests/cugraph/cugraph_parity.rs` harness, which reads local oracle JSON
// produced by `fixture/graph/cugraph_oracle.py`. The composition test below
// stays in place until the harness has a composition entry for it.

#[tokio::test]
async fn cugraph_sql_backend_session_records_query_service_admission_metrics() {
    let dir = unique_temp_dir("algeon-datafusion-cugraph-backend-admission");
    let path = dir.join("tiny_directed_edges.parquet");
    write_tiny_directed_edges(&path);

    let device = GpuDeviceConfig::new(GpuDeviceProfile::new(0), GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder().with_devices([device]).build().unwrap();
    let cugraph = CugraphSqlConfig::default();
    let mut config = SessionConfig::new()
        .with_target_partitions(1)
        .with_repartition_file_scans(false)
        .with_repartition_aggregations(false)
        .with_repartition_sorts(false);
    config.options_mut().optimizer.enable_dynamic_filter_pushdown = false;
    let state = backend
        .install_on(SessionStateBuilder::new().with_config(config).with_default_features())
        .unwrap()
        .try_with_cugraph_sql(cugraph)
        .expect("install cuGraph SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);
    ctx.register_parquet("tiny_directed_edges", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();

    let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let completion = attempt.completion();
    let plan = attempt
        .plan_sql(&ctx, "SELECT * FROM cugraph_degrees_all(edges => (SELECT src, dst FROM tiny_directed_edges))")
        .await
        .unwrap();
    let mut stream = attempt.execute_physical_plan(Arc::clone(&plan), &ctx).unwrap();
    let mut batches = Vec::new();
    while let Some(batch) = stream.next().await {
        batches.push(batch.unwrap());
    }
    let report = completion.await;
    assert!(!batches.is_empty());
    let physical = report.timestamps.physical_execution_started_ns.expect("cuGraph attempt records physical start");
    let gpu = report.timestamps.gpu_execution_started_ns.expect("cuGraph attempt records GPU start");
    assert!(gpu >= physical);

    let cugraph_plan = find_cugraph_algo_exec(plan.as_ref()).expect("physical plan should contain CugraphAlgoExec");
    let cugraph_display = displayable(cugraph_plan).indent(false).to_string();
    assert!(
        plan_contains_native_exec(cugraph_plan),
        "backend-managed cuGraph plan should have a native edge-source child:\n{cugraph_display}"
    );
    let metrics =
        below_native_admission(&plan).metrics().expect("backend-managed cuGraph plan should expose native metrics");

    assert_eq!(metric_usize(&metrics, "admission_sequence_observed"), 1);
    assert!(metric_usize(&metrics, "admission_sequence") > 0);
    assert_eq!(metric_usize(&metrics, "admission_wait_time_observed"), 1);
    assert_eq!(metric_usize(&metrics, "device_ordinal_observed"), 1);
    assert_eq!(metric_usize(&metrics, "query_grant_bytes_observed"), 1);
    assert!(metric_usize(&metrics, "query_grant_bytes") > 0);
    assert_eq!(plan_metric_usize(plan.as_ref(), "admission_sequence_observed"), 1);
    assert_eq!(plan_metric_usize(plan.as_ref(), "admission_wait_time_observed"), 1);
    assert_eq!(plan_metric_usize(plan.as_ref(), "query_grant_bytes_observed"), 1);
    timeout(Duration::from_secs(5), async {
        while backend.diagnostics().unwrap().admission.active_queries != 0 {
            sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("ordered query-service cleanup should release admission");
    assert_eq!(backend.diagnostics().unwrap().admission.active_queries, 0);

    fs::remove_dir_all(dir).ok();
}

async fn filtered_local_parquet_context(
    path: &std::path::Path,
    device_capacity_bytes: u64,
) -> (GpuBackend, SessionContext) {
    let profile = GpuDeviceProfile::new(0)
        .with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: device_capacity_bytes });
    let device = GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder().with_devices([device]).build().unwrap();
    let cugraph = CugraphSqlConfig::default();
    let mut config = SessionConfig::new()
        .with_target_partitions(1)
        .with_repartition_file_scans(false)
        .with_repartition_aggregations(false)
        .with_repartition_sorts(false);
    config.options_mut().execution.parquet.pushdown_filters = false;
    config.options_mut().optimizer.enable_dynamic_filter_pushdown = false;
    let state = backend
        .install_on(SessionStateBuilder::new().with_config(config).with_default_features())
        .unwrap()
        .try_with_cugraph_sql(cugraph)
        .expect("install cuGraph SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);
    ctx.register_parquet("large_edges", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
    ctx.sql("CREATE VIEW filtered_edges AS SELECT src, dst FROM large_edges WHERE active")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    (backend, ctx)
}

#[tokio::test]
async fn cugraph_sql_gpu_filtered_local_parquet_hits_and_bfs_use_materialized_edge_rows() {
    const DEVICE_CAPACITY_BYTES: u64 = 128 * 1024 * 1024;

    let dir = unique_temp_dir("algeon-datafusion-cugraph-filtered-local-parquet-phase");
    let path = dir.join("large_filtered_edges.parquet");
    write_large_filtered_directed_edges(&path);
    let (_backend, ctx) = filtered_local_parquet_context(&path, DEVICE_CAPACITY_BYTES).await;

    // One million source rows would exceed this device capacity under the
    // static graph model; only the four rows surviving Filter should price the
    // deferred graph phase.
    let hits_batches = ctx
        .sql("SELECT * FROM cugraph_hits(edges => (SELECT src, dst FROM filtered_edges))")
        .await
        .unwrap()
        .collect()
        .await
        .expect("HITS must execute after runtime filtered-row phase admission");
    assert_eq!(
        hits_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        FILTERED_GRAPH_ACTIVE_ROWS,
        "HITS must see only the active materialized edge set"
    );

    let bfs_batches = ctx
        .sql("SELECT * FROM cugraph_bfs(edges => (SELECT src, dst FROM filtered_edges), source_vertex => 0)")
        .await
        .unwrap()
        .collect()
        .await
        .expect("BFS must execute after runtime filtered-row phase admission");
    assert_eq!(
        bfs_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        FILTERED_GRAPH_ACTIVE_ROWS,
        "BFS must see only the active materialized edge set"
    );

    drop_session_context_on_blocking_thread(ctx).await;
    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn cugraph_sql_gpu_overlapping_same_key_bfs_share_one_traversal() {
    const DEVICE_CAPACITY_BYTES: u64 = 256 * 1024 * 1024;
    const VERTICES: i64 = 12_000;
    const BFS_SQL: &str = "SELECT COUNT(*) AS reached, SUM(distance) AS total \
         FROM cugraph_bfs(edges => (SELECT src, dst FROM overlap_edges), source_vertex => 0, output_mode => 'vertices')";

    // Parquet edges (not a MemTable) so the planner attaches graph residency
    // and mints a singleflight key: a directed cycle plus antipodal chords
    // where every vertex is reachable from 0, large enough that two
    // barrier-released queries overlap inside one generation.
    let dir = unique_temp_dir("algeon-datafusion-cugraph-overlap-same-key-bfs");
    let path = dir.join("overlap_edges.parquet");
    write_overlap_cycle_chord_edges(&path, VERTICES);

    let profile = GpuDeviceProfile::new(0)
        .with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: DEVICE_CAPACITY_BYTES })
        .with_max_active_attempts(2)
        .with_installation_bounds(GpuDeviceInstallationBounds::new(8, 8, 2));
    let device = GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder().with_devices([device]).build().unwrap();
    let cugraph = CugraphSqlConfig {
        host_boundary_config: GpuIslandHostBoundaryConfig::try_new(1024 * 1024, 1).unwrap(),
        ..CugraphSqlConfig::default()
    };
    let state = backend
        .install_on(SessionStateBuilder::new_with_default_features())
        .unwrap()
        .try_with_cugraph_sql(cugraph)
        .expect("install cuGraph SQL")
        .build();
    let ctx = SessionContext::new_with_state(state);
    ctx.register_parquet("overlap_edges", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();

    // The BFS result exceeds the graph island's host-output limit. Native
    // aggregation consumes it on device, including a follower's independent copy.
    reset_arrow_host_interop_observation_for_test();
    let baseline = ctx.sql(BFS_SQL).await.unwrap().collect().await.expect("sequential BFS baseline succeeds");
    let baseline_exports = arrow_host_export_call_count_for_test();
    let baseline_imports = arrow_host_import_call_count_for_test();
    reset_arrow_host_interop_observation_for_test();

    let device_copies_before = testing::device_copy::device_to_device_copy_count_for_test();

    // Release both queries at the same barrier instant so the second joins
    // the first's singleflight generation instead of leading its own. Each
    // round is an independent race between the follower copy and leader
    // teardown; repeating rounds keeps a single lost race from escaping as a
    // pass, and the first lost race quarantines the device so later rounds
    // fail fast instead of passing independently.
    for round in 0..3 {
        let barrier = Arc::new(Barrier::new(3));
        let leader_barrier = Arc::clone(&barrier);
        let follower_barrier = Arc::clone(&barrier);
        let leader_ctx = ctx.clone();
        let follower_ctx = ctx.clone();
        let leader_task = tokio::spawn(async move {
            leader_barrier.wait().await;
            leader_ctx.sql(BFS_SQL).await.unwrap().collect().await
        });
        let follower_task = tokio::spawn(async move {
            follower_barrier.wait().await;
            follower_ctx.sql(BFS_SQL).await.unwrap().collect().await
        });
        barrier.wait().await;
        let leader_batches = leader_task
            .await
            .expect("leader task joins")
            .unwrap_or_else(|error| panic!("overlapped BFS leader succeeds in round {round}: {error}"));
        let follower_batches = follower_task
            .await
            .expect("follower task joins")
            .unwrap_or_else(|error| panic!("overlapped BFS follower succeeds in round {round}: {error}"));
        assert_eq!(leader_batches, baseline, "overlapped leader matches its sequential baseline");
        assert_eq!(follower_batches, baseline, "singleflight follower matches its sequential baseline");
    }

    // Engagement is asserted, not assumed: every round must coalesce exactly
    // one traversal and one follower copy, otherwise the race above never ran
    // and the parity assertions prove nothing.
    let snapshot = backend.cugraph_bfs_singleflight_snapshot();
    assert_eq!(snapshot.eligible_requests, 7, "baseline plus three rounds join singleflight");
    assert_eq!(snapshot.physical_traversals, 4, "each round shares one traversal");
    assert_eq!(snapshot.follower_copies, 3, "each round produces one follower copy");
    assert!(snapshot.peak_width >= 2, "barrier-released queries join one generation");
    assert!(
        testing::device_copy::device_to_device_copy_count_for_test() >= device_copies_before + 3,
        "each GPU follower must copy the publication into its own runtime",
    );
    assert_eq!(
        arrow_host_export_call_count_for_test(),
        6 * baseline_exports,
        "GPU follower copies must add no host Arrow exports",
    );
    assert_eq!(
        arrow_host_import_call_count_for_test(),
        6 * baseline_imports,
        "GPU follower copies must add no host Arrow imports",
    );

    drop_session_context_on_blocking_thread(ctx).await;
    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn cugraph_sql_gpu_filtered_local_parquet_executes_under_the_fixed_cap_and_releases_the_grant() {
    const DEVICE_CAPACITY_BYTES: u64 = 128 * 1024 * 1024;
    const ACTIVE_EDGE_ROWS: usize = 600_000;

    let dir = unique_temp_dir("algeon-datafusion-cugraph-filtered-local-parquet-phase-rejection");
    let path = dir.join("large_filtered_edges.parquet");
    write_large_filtered_directed_edges_with_active_rows(&path, ACTIVE_EDGE_ROWS);
    let (backend, ctx) = filtered_local_parquet_context(&path, DEVICE_CAPACITY_BYTES).await;

    let batches = ctx
        .sql("SELECT * FROM cugraph_hits(edges => (SELECT src, dst FROM filtered_edges))")
        .await
        .unwrap()
        .collect()
        .await
        .expect("modeled graph memory must not reject an executable workload before actual allocation");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1024);

    drop_session_context_on_blocking_thread(ctx).await;
    timeout(Duration::from_secs(5), async {
        loop {
            let reports = backend.diagnostics().unwrap().ledgers;
            if reports.iter().all(|report| report.active_attempts == 0 && report.grants.is_empty()) {
                break;
            }
            yield_now().await;
        }
    })
    .await
    .expect("graph execution must release the attempt and immutable grant");
    let ledgers = backend.diagnostics().unwrap().ledgers;
    let [ledger] = ledgers.as_slice() else {
        panic!("one-device fixture must expose exactly one ledger after rejection: {ledgers:#?}");
    };
    assert_eq!(ledger.active_attempts, 0);
    assert_eq!(ledger.live_grants_bytes, 0);
    assert_eq!(ledger.resident_owner_bytes, 0);
    assert!(ledger.grants.is_empty());
    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn cugraph_sql_gpu_actual_allocation_exceeding_query_cap_reports_memory_limit() {
    let device = GpuDeviceConfig::new(
        GpuDeviceProfile::new(0).with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 1024 }),
        GpuMemoryOwnership::WholeDeviceExclusive,
    );
    let backend = GpuBackend::builder().with_devices([device]).build().unwrap();
    let state = backend
        .install_on(SessionStateBuilder::new_with_default_features())
        .unwrap()
        .try_with_cugraph_sql(CugraphSqlConfig::default())
        .unwrap()
        .build();
    let ctx = SessionContext::new_with_state(state);
    register_directed_bfs_edges(&ctx, "raw_edges");

    let error = ctx
        .sql(
            "SELECT vertex, value \
             FROM cugraph_betweenness_centrality(edges => (SELECT src, dst FROM raw_edges), k => 2) \
             ORDER BY vertex",
        )
        .await
        .unwrap()
        .collect()
        .await
        .expect_err("actual graph allocation must fail against the one-kibibyte query cap");
    let algeon = typed_algeon_error(&error);
    assert_eq!(algeon.code(), ErrorCode::QueryMemoryLimitExceeded);
    assert_eq!(algeon.fact_value("native_code"), Some("query_memory_limit_exceeded"));
}

#[test]
fn gpu_cases_1() {
    testing::run_named_cases(&[
        ("cugraph_sql_gpu_force_atlas2_executes_with_vertex_side_inputs", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_force_atlas2_executes_with_vertex_side_inputs())
        }),
        ("cugraph_sql_gpu_string_jaccard_70_by_70_executes_with_bounded_producers", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_string_jaccard_70_by_70_executes_with_bounded_producers())
        }),
        ("cugraph_sql_gpu_similarity_rejects_actual_null_pair_values", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_similarity_rejects_actual_null_pair_values())
        }),
        ("cugraph_sql_gpu_similarity_executes_weighted_jaccard_for_nullable_int64_pairs", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_similarity_executes_weighted_jaccard_for_nullable_int64_pairs())
        }),
        ("cugraph_sql_gpu_similarity_short_circuits_empty_pairs_and_rejects_absent_endpoints", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_similarity_short_circuits_empty_pairs_and_rejects_absent_endpoints())
        }),
        ("cugraph_sql_gpu_bfs_include_edges_predicate_executes_end_to_end", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_include_edges_predicate_executes_end_to_end())
        }),
        ("cugraph_sql_gpu_pagerank_tolerance_zero_runs_every_iteration", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_pagerank_tolerance_zero_runs_every_iteration())
        }),
        ("cugraph_sql_gpu_pagerank_nonconvergence_fails_unless_allowed", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_pagerank_nonconvergence_fails_unless_allowed())
        }),
        ("cugraph_sql_gpu_duplicate_edges_follow_the_selected_rule", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_duplicate_edges_follow_the_selected_rule())
        }),
        ("cugraph_sql_gpu_mixed_integer_vertex_ids_match_explicit_casts", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_mixed_integer_vertex_ids_match_explicit_casts())
        }),
        ("cugraph_sql_gpu_widened_edges_keep_the_dedupe_plan_and_scores", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_widened_edges_keep_the_dedupe_plan_and_scores())
        }),
        ("cugraph_sql_gpu_reverse_edge_proof_keeps_the_scores", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_reverse_edge_proof_keeps_the_scores())
        }),
        ("cugraph_sql_gpu_weights_out_of_range_fail_before_the_algorithm", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_weights_out_of_range_fail_before_the_algorithm())
        }),
        ("cugraph_sql_gpu_duplicate_weights_that_overflow_are_not_infinite_input", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_duplicate_weights_that_overflow_are_not_infinite_input())
        }),
        ("cugraph_sql_gpu_sssp_ends_and_misses_no_reachable_vertex", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_sssp_ends_and_misses_no_reachable_vertex())
        }),
        ("cugraph_sql_gpu_scores_do_not_depend_on_the_size_of_the_weights", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_scores_do_not_depend_on_the_size_of_the_weights())
        }),
        ("cugraph_sql_gpu_personalization_values_out_of_range_fail", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_personalization_values_out_of_range_fail())
        }),
        ("cugraph_sql_gpu_force_atlas2_rejects_positions_that_are_not_finite", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_force_atlas2_rejects_positions_that_are_not_finite())
        }),
        ("cugraph_sql_gpu_vertex_type_agrees_with_the_catalog", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_vertex_type_agrees_with_the_catalog())
        }),
    ]);
}

#[test]
fn gpu_cases_2() {
    testing::run_named_cases(&[
        ("cugraph_sql_gpu_camel_case_side_inputs_execute_every_shared_relation_shape", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_camel_case_side_inputs_execute_every_shared_relation_shape())
        }),
        ("cugraph_sql_gpu_bfs_numeric_source_list_executes_multi_source", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_numeric_source_list_executes_multi_source())
        }),
        ("cugraph_sql_gpu_bfs_utf8_source_list_executes_multi_source", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_utf8_source_list_executes_multi_source())
        }),
        ("cugraph_sql_bfs_path_ordering_satisfies_strict_final_plan_without_sort_exec", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_bfs_path_ordering_satisfies_strict_final_plan_without_sort_exec())
        }),
        ("cugraph_sql_gpu_bfs_path_depth_zero_returns_the_source_target_vertex", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_depth_zero_returns_the_source_target_vertex())
        }),
        ("cugraph_sql_gpu_bfs_vertices_normalize_each_domain_and_depth_zero", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_vertices_normalize_each_domain_and_depth_zero())
        }),
        ("cugraph_sql_gpu_bfs_target_join_retains_distant_unreached_and_absent_targets", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_target_join_retains_distant_unreached_and_absent_targets())
        }),
        ("cugraph_sql_gpu_bfs_depth_limit_counts_hops_and_clamps_to_the_vertex_type", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_depth_limit_counts_hops_and_clamps_to_the_vertex_type())
        }),
    ]);
}

#[test]
fn gpu_cases_3() {
    testing::run_named_cases(&[
        ("cugraph_sql_gpu_bfs_path_output_treats_an_oversized_depth_limit_as_unlimited", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_output_treats_an_oversized_depth_limit_as_unlimited())
        }),
        ("cugraph_sql_gpu_bfs_source_table_combines_with_target_path", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_source_table_combines_with_target_path())
        }),
        ("cugraph_sql_gpu_bfs_path_absent_source_returns_empty_batch", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_absent_source_returns_empty_batch())
        }),
        ("cugraph_sql_gpu_bfs_path_empty_source_table_returns_empty_batch", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_empty_source_table_returns_empty_batch())
        }),
        ("cugraph_sql_gpu_bfs_path_empty_source_with_bad_include_vertices_is_rejected", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_empty_source_with_bad_include_vertices_is_rejected())
        }),
        ("cugraph_sql_gpu_bfs_path_absent_source_with_bad_include_vertices_is_rejected", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_absent_source_with_bad_include_vertices_is_rejected())
        }),
    ]);
}

#[test]
fn gpu_cases_4() {
    testing::run_named_cases(&[
        ("cugraph_sql_gpu_bfs_path_partial_absent_sources_are_rejected", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_partial_absent_sources_are_rejected())
        }),
        ("cugraph_sql_gpu_absent_traversal_sources_reach_the_client_as_invalid_input", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_absent_traversal_sources_reach_the_client_as_invalid_input())
        }),
        ("cugraph_sql_gpu_bfs_path_unreached_targets_are_empty_and_cardinality_is_required", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_unreached_targets_are_empty_and_cardinality_is_required())
        }),
        ("cugraph_sql_gpu_bfs_path_empty_edge_source_returns_empty_batch", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_empty_edge_source_returns_empty_batch())
        }),
        ("cugraph_sql_gpu_bfs_path_empty_edge_source_with_bad_include_vertices_is_rejected", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_empty_edge_source_with_bad_include_vertices_is_rejected())
        }),
        ("cugraph_sql_gpu_m1_string_algorithms_preserve_numeric_vertex_identity_coverage", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_m1_string_algorithms_preserve_numeric_vertex_identity_coverage())
        }),
    ]);
}

#[test]
fn gpu_cases_5() {
    testing::run_named_cases(&[
        ("cugraph_sql_gpu_legacy_int32_algorithms_accept_int64_and_string_vertices", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_legacy_int32_algorithms_accept_int64_and_string_vertices())
        }),
        ("cugraph_sql_gpu_m2_string_side_inputs_and_edge_subset_match_numeric_identity_rows", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_m2_string_side_inputs_and_edge_subset_match_numeric_identity_rows())
        }),
        ("cugraph_graph_outputs_feed_an_outer_graph_and_personalization_side_input_on_device", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_graph_outputs_feed_an_outer_graph_and_personalization_side_input_on_device())
        }),
        ("graph_results_support_aggregate_provenance_union_and_global_row_number_composition", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(graph_results_support_aggregate_provenance_union_and_global_row_number_composition())
        }),
        ("cugraph_sql_gpu_m3_string_selectors_match_numeric_identity_rows", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_m3_string_selectors_match_numeric_identity_rows())
        }),
    ]);
}

#[test]
fn gpu_cases_6() {
    testing::run_named_cases(&[
        ("cugraph_sql_gpu_bfs_utf8_source_table_maps_logical_ids_end_to_end", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_utf8_source_table_maps_logical_ids_end_to_end())
        }),
        ("native_preferred_executes_repeated_cugraph_cte_occurrences", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(native_preferred_executes_repeated_cugraph_cte_occurrences())
        }),
        ("cugraph_sql_keeps_native_inputs_device_resident_for_native_downstream", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_keeps_native_inputs_device_resident_for_native_downstream())
        }),
        ("native_metadata_join_limit_and_distinct_keep_the_same_empty_and_nonempty_plan_contract", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(native_metadata_join_limit_and_distinct_keep_the_same_empty_and_nonempty_plan_contract())
        }),
        ("cugraph_sql_gpu_bfs_utf8_include_edges_maps_logical_ids_end_to_end", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_utf8_include_edges_maps_logical_ids_end_to_end())
        }),
    ]);
}

#[test]
fn gpu_cases_7() {
    testing::run_named_cases(&[
        ("cugraph_sql_gpu_bfs_utf8_nullable_edges_drop_actual_null_rows", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_utf8_nullable_edges_drop_actual_null_rows())
        }),
        ("cugraph_sql_gpu_bfs_path_reconstructs_utf8_target_path_end_to_end", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_path_reconstructs_utf8_target_path_end_to_end())
        }),
        ("cugraph_sql_gpu_bfs_include_edges_drops_actual_null_predicate_rows", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_include_edges_drops_actual_null_predicate_rows())
        }),
        ("cugraph_sql_gpu_bfs_target_vertices_with_null_values_is_rejected", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_target_vertices_with_null_values_is_rejected())
        }),
        ("cugraph_sql_gpu_bfs_include_edges_empty_after_drop_is_explicit_error", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(cugraph_sql_gpu_bfs_include_edges_empty_after_drop_is_explicit_error())
        }),
    ]);
}

async fn cugraph_sql_gpu_force_atlas2_executes_with_vertex_side_inputs() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let schema = Arc::new(Schema::new(vec![
        Field::new("src", DataType::Int64, false),
        Field::new("dst", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0_i64, 1, 2, 2])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1_i64, 2, 0, 3])) as ArrayRef,
        ],
    )
    .unwrap();
    ctx.register_table("layout_edges", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    for ddl in [
        "CREATE VIEW layout_vertices AS SELECT * FROM (VALUES (CAST(0 AS BIGINT)), (1), (2), (3)) AS v(vertex)",
        "CREATE VIEW layout_attributes AS \
         SELECT vertex, CAST(0.75 AS REAL) AS radius, CAST(1.0 AS REAL) AS mass FROM layout_vertices",
        "CREATE VIEW layout_positions AS \
         SELECT vertex, CAST(vertex AS REAL) AS x, CAST(-vertex AS REAL) AS y FROM layout_vertices",
    ] {
        ctx.sql(ddl).await.unwrap().collect().await.unwrap();
    }

    // Side-input validation runs while the cuGraph handle routes the query stream, so it must
    // use the query runtime rather than cuDF's default execution context.
    let batches = ctx
        .sql(
            "SELECT vertex, x, y \
             FROM cugraph_force_atlas2(\
                  edges => (SELECT src, dst FROM layout_edges), max_iterations => 5, seed => 42, \
                  prevent_overlapping => true, \
                  vertex_attributes => (SELECT vertex, radius, mass FROM layout_attributes), \
                  initial_positions => (SELECT vertex, x, y FROM layout_positions)) \
             ORDER BY vertex",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = single_batch(&batches);
    assert_eq!(int64_column(batch, 0), vec![0, 1, 2, 3]);
    let x = batch.column(1).as_any().downcast_ref::<Float32Array>().unwrap();
    let y = batch.column(2).as_any().downcast_ref::<Float32Array>().unwrap();
    for row in 0..batch.num_rows() {
        assert!(x.value(row).is_finite() && y.value(row).is_finite(), "coordinates must be finite at row {row}");
    }
}

async fn cugraph_sql_gpu_string_jaccard_70_by_70_executes_with_bounded_producers() {
    let dir = unique_temp_dir("algeon-datafusion-cugraph-string-jaccard-70-by-70");
    let edge_path = dir.join("edges.parquet");
    let pair_path = dir.join("pairs.parquet");
    let edge_schema =
        Arc::new(Schema::new(vec![Field::new("src", DataType::Utf8, false), Field::new("dst", DataType::Utf8, false)]));
    let pair_schema = Arc::new(Schema::new(vec![
        Field::new("first", DataType::Utf8, false),
        Field::new("second", DataType::Utf8, false),
    ]));
    let vertices = (0..10).map(|vertex| format!("vertex-{vertex}")).collect::<Vec<_>>();
    let edge_batch = RecordBatch::try_new(
        Arc::clone(&edge_schema),
        vec![
            Arc::new(StringArray::from((0..70).map(|row| vertices[row % vertices.len()].as_str()).collect::<Vec<_>>()))
                as ArrayRef,
            Arc::new(StringArray::from(
                (0..70).map(|row| vertices[(row + 1) % vertices.len()].as_str()).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap();
    let pair_batch = RecordBatch::try_new(
        Arc::clone(&pair_schema),
        vec![
            Arc::new(StringArray::from((0..70).map(|row| vertices[row % vertices.len()].as_str()).collect::<Vec<_>>()))
                as ArrayRef,
            Arc::new(StringArray::from(
                (0..70).map(|row| vertices[(row + 2) % vertices.len()].as_str()).collect::<Vec<_>>(),
            )) as ArrayRef,
        ],
    )
    .unwrap();
    for (path, schema, batch) in
        [(&edge_path, Arc::clone(&edge_schema), edge_batch), (&pair_path, Arc::clone(&pair_schema), pair_batch)]
    {
        let mut writer = ArrowWriter::try_new(fs::File::create(path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    let (_backend, ctx) = default_backend_cugraph_sql_context();
    ctx.register_parquet("string_similarity_edges", edge_path.to_str().unwrap(), ParquetReadOptions::default())
        .await
        .unwrap();
    ctx.register_parquet("string_candidate_pairs", pair_path.to_str().unwrap(), ParquetReadOptions::default())
        .await
        .unwrap();
    let df = ctx
        .sql(
            "SELECT first, second, similarity \
             FROM cugraph_jaccard(\
               edges => (SELECT src, dst FROM string_similarity_edges), \
               vertex_pairs => (SELECT first, second FROM string_candidate_pairs)\
             ) ORDER BY similarity DESC LIMIT 70",
        )
        .await
        .unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    assert_eq!(classify_final_plan(plan.as_ref()), FinalPlanDisposition::Native);
    assert!(find_composed_exec(plan.as_ref()).is_some(), "string Jaccard must remain one native composed GPU island");
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
    let output_rows = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
    assert_eq!(output_rows, 70, "explicit pair multiplicity must be preserved without exceeding the 70-row bound");
    let schema = plan.schema();
    assert_eq!(schema.field(0).data_type(), &DataType::Utf8);
    assert_eq!(schema.field(1).data_type(), &DataType::Utf8);
    assert_eq!(schema.field(2).data_type(), &DataType::Float64);
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&plan_metrics_recursive(plan.as_ref()));
    assert_eq!(metrics.graph_runtime_rows.len(), 1);

    ctx.sql(
        "CREATE VIEW string_candidate_pairs_values AS \
         SELECT first, second FROM (VALUES \
           ('vertex-0', 'vertex-2'), \
           ('vertex-0', 'vertex-3'), \
           ('vertex-0', 'vertex-4'), \
           ('vertex-1', 'vertex-3'), \
           ('vertex-1', 'vertex-4'), \
           ('vertex-2', 'vertex-4') \
         ) AS pairs(first, second)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let values_df = ctx
        .sql(
            "SELECT first, second, similarity \
             FROM cugraph_jaccard(\
               edges => (SELECT src, dst FROM string_similarity_edges), \
               vertex_pairs => (SELECT first, second FROM string_candidate_pairs_values)\
             ) ORDER BY similarity DESC",
        )
        .await
        .unwrap();
    let values_plan = values_df.create_physical_plan().await.unwrap();
    assert_eq!(classify_final_plan(values_plan.as_ref()), FinalPlanDisposition::Native);
    assert!(
        find_composed_exec(values_plan.as_ref()).is_some(),
        "VALUES-backed string Jaccard must remain one native composed GPU island",
    );
    let values_batches = collect(Arc::clone(&values_plan), ctx.task_ctx()).await.unwrap();
    let values_batch = single_batch(&values_batches);
    assert_eq!(values_batch.num_rows(), 6);
    assert_eq!(values_batch.schema().field(0).data_type(), &DataType::Utf8);
    assert_eq!(values_batch.schema().field(1).data_type(), &DataType::Utf8);
    assert_eq!(values_batch.schema().field(2).data_type(), &DataType::Float64);
    let similarities = values_batch.column(2).as_any().downcast_ref::<Float64Array>().unwrap();
    assert!((1..similarities.len()).all(|row| similarities.value(row - 1) >= similarities.value(row)));

    drop_session_context_on_blocking_thread(ctx).await;
    fs::remove_dir_all(dir).unwrap();
}

async fn cugraph_sql_gpu_similarity_rejects_actual_null_pair_values() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let edge_schema = Arc::new(Schema::new(vec![
        Field::new("src", DataType::Int32, false),
        Field::new("dst", DataType::Int32, false),
    ]));
    let edge_batch = RecordBatch::try_new(
        Arc::clone(&edge_schema),
        vec![
            Arc::new(Int32Array::from(vec![0_i32, 0, 1, 2])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1_i32, 2, 2, 3])) as ArrayRef,
        ],
    )
    .unwrap();
    ctx.register_table("similarity_edges", Arc::new(MemTable::try_new(edge_schema, vec![vec![edge_batch]]).unwrap()))
        .unwrap();

    let pair_schema = Arc::new(Schema::new(vec![
        Field::new("first", DataType::Int32, true),
        Field::new("second", DataType::Int32, true),
    ]));
    let pair_batch = RecordBatch::try_new(
        Arc::clone(&pair_schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(0_i32), None])) as ArrayRef,
            Arc::new(Int32Array::from(vec![Some(1_i32), Some(2_i32)])) as ArrayRef,
        ],
    )
    .unwrap();
    ctx.register_table("candidate_pairs", Arc::new(MemTable::try_new(pair_schema, vec![vec![pair_batch]]).unwrap()))
        .unwrap();

    let error = ctx
        .sql(
            "SELECT * FROM cugraph_jaccard(\
             edges => (SELECT src, dst FROM similarity_edges), \
             vertex_pairs => (SELECT first, second FROM candidate_pairs))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    let algeon = typed_algeon_error(&error);
    assert_eq!(algeon.code(), ErrorCode::GraphInputInvalid);
    assert_eq!(algeon.fact_value("algorithm"), Some("jaccard"));
    assert_eq!(algeon.fact_value("input_role"), Some("vertex_pairs"));
    let facts = ["function_name", "reason", "relation_role", "field"].map(|key| algeon.fact_value(key));
    assert_eq!(facts, ["cugraph_jaccard", "null_value", "vertex_pairs", "first"].map(Some));
}

async fn cugraph_sql_gpu_similarity_executes_weighted_jaccard_for_nullable_int64_pairs() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_weighted_similarity_edges_i64(&ctx, "similarity_edges");
    // A nullable Arrow schema is admitted when the materialized pair values are
    // all present. This is distinct from the null-rejection coverage above.
    register_i64_similarity_pairs(&ctx, "candidate_pairs", true, vec![Some(0)], vec![Some(1)]);

    let sql = "SELECT first, second, similarity \
               FROM cugraph_jaccard(\
                 edges => (SELECT src, dst, weight FROM similarity_edges), \
                 vertex_pairs => (SELECT first, second FROM candidate_pairs)\
               )";
    let df = ctx.sql(sql).await.unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
    let batch = single_batch(&batches);
    assert_eq!(batch.schema().field(0).data_type(), &DataType::Int64);
    assert_eq!(batch.schema().field(1).data_type(), &DataType::Int64);
    assert_eq!(batch.schema().field(2).data_type(), &DataType::Float64);
    assert_eq!(int64_column(batch, 0), vec![0]);
    assert_eq!(int64_column(batch, 1), vec![1]);
    let score = batch.column(2).as_any().downcast_ref::<Float64Array>().unwrap().value(0);
    // The fixture has weighted-intersection sum 2 and weighted-union max sum
    // 5 for pair (0, 1), so the hand-verifiable score is 2 / 5.
    assert!((score - 0.4).abs() <= 1.0e-6, "weighted Jaccard score was {score}");

    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&plan_metrics_recursive(plan.as_ref()));
    assert_eq!(metrics.graph_runtime_rows.len(), 1);
    assert!(metrics.graph_runtime_rows[0].algorithm_metadata.contains("use_weight=true"));
}

async fn cugraph_sql_gpu_similarity_short_circuits_empty_pairs_and_rejects_absent_endpoints() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_weighted_similarity_edges_i64(&ctx, "similarity_edges");
    register_i64_similarity_pairs(&ctx, "empty_pairs", false, vec![], vec![]);
    register_i64_similarity_pairs(&ctx, "absent_pairs", false, vec![Some(99)], vec![Some(0)]);

    let empty_sql = "SELECT * FROM cugraph_jaccard(\
                     edges => (SELECT src, dst FROM similarity_edges), \
                     vertex_pairs => (SELECT first, second FROM empty_pairs)\
                   )";
    let empty_df = ctx.sql(empty_sql).await.unwrap();
    let empty_plan = empty_df.create_physical_plan().await.unwrap();
    let empty_batches = collect(Arc::clone(&empty_plan), ctx.task_ctx()).await.unwrap();
    let empty = single_batch(&empty_batches);
    assert_eq!(empty.schema().field(0).data_type(), &DataType::Int64);
    assert_eq!(empty.schema().field(1).data_type(), &DataType::Int64);
    assert_eq!(empty.schema().field(2).data_type(), &DataType::Float64);
    assert_eq!(empty.num_rows(), 0);
    let empty_metrics = NativeDataFusionExecutionMetrics::from_metrics(&plan_metrics_recursive(empty_plan.as_ref()));
    assert_eq!(empty_metrics.graph_runtime_rows.len(), 1);
    assert!(empty_metrics.graph_runtime_rows[0].algorithm_metadata.contains("vertex_pairs_empty"));

    let error = ctx
        .sql(
            "SELECT * FROM cugraph_jaccard(\
               edges => (SELECT src, dst FROM similarity_edges), \
               vertex_pairs => (SELECT first, second FROM absent_pairs))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    let algeon = typed_algeon_error(&error);
    assert_eq!(algeon.code(), ErrorCode::RapidsInvalidInput);
    assert_eq!(algeon.fact_value("algorithm"), Some("jaccard"));
    assert_eq!(algeon.fact_value("input_role"), Some("vertex_pairs"));
}

async fn cugraph_sql_gpu_pagerank_tolerance_zero_runs_every_iteration() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    // Undirected, these edges form a 4-cycle. The uniform start vector is its
    // PageRank fixed point, so the default tolerance stops below the cap and
    // only a zero tolerance reaches it.
    register_directed_bfs_edges(&ctx, "cycle_edges");

    for (tolerance, expected) in
        [("", "converged=true"), (", tolerance => 0, fail_on_nonconvergence => false", "converged=false,iterations=7")]
    {
        let sql = format!(
            "SELECT vertex, value FROM cugraph_pagerank(\
               edges => (SELECT src, dst FROM cycle_edges), directed => false, max_iterations => 7{tolerance})"
        );
        let plan = ctx.sql(&sql).await.unwrap().create_physical_plan().await.unwrap();
        let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 4, "{sql}");

        let metrics = NativeDataFusionExecutionMetrics::from_metrics(&plan_metrics_recursive(plan.as_ref()));
        assert_eq!(metrics.graph_runtime_rows.len(), 1, "{sql}");
        let metadata = &metrics.graph_runtime_rows[0].algorithm_metadata;
        assert!(metadata.contains(expected), "{sql}: {metadata}");
    }
}

/// PageRank and personalized PageRank fail a call that stops at its iteration
/// limit, as the other iterative functions do, unless the call allows it.
async fn cugraph_sql_gpu_pagerank_nonconvergence_fails_unless_allowed() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let edges = "edges => (SELECT * FROM (VALUES (0, 1), (1, 2), (2, 0), (2, 3), (3, 0)) AS t(src, dst))";
    let personalization = "personalization => (SELECT * FROM (VALUES (0, 1.0)) AS p(vertex, value))";
    for (algorithm, call) in [
        ("pagerank", format!("cugraph_pagerank({edges}, tolerance => 1e-12, max_iterations => 2")),
        (
            "personalized_pagerank",
            format!(
                "cugraph_personalized_pagerank({edges}, {personalization}, tolerance => 1e-12, max_iterations => 2"
            ),
        ),
    ] {
        let error = ctx.sql(&format!("SELECT * FROM {call})")).await.unwrap().collect().await.expect_err(algorithm);
        let error = typed_algeon_error(&error);
        assert_eq!(error.code(), ErrorCode::AlgorithmDidNotConverge, "{algorithm}");
        assert_eq!(error.fact_value("max_iterations"), Some("2"), "{algorithm}");
        assert!(error.fact_value("remedy").is_some_and(|remedy| remedy.contains("fail_on_nonconvergence")));
        let allowed = format!("SELECT * FROM {call}, fail_on_nonconvergence => false)");
        let batches = ctx.sql(&allowed).await.unwrap().collect().await.expect(algorithm);
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 4, "{algorithm}");
    }
}

/// Parallel edges of a weighted graph fail by default, and each rule gives the
/// shortest path its own weight. The last rule follows edge input ordering
/// for both staged values and a resident Parquet scan.
async fn cugraph_sql_gpu_duplicate_edges_follow_the_selected_rule() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let parallel = "SELECT * FROM (VALUES (0, 1, 5.0), (0, 1, 1.0), (1, 2, 2.0)) AS t(src, dst, weight)";
    let both_directions = "SELECT * FROM (VALUES (0, 1, 5.0), (1, 0, 1.0), (1, 2, 2.0)) AS t(src, dst, weight)";
    let sssp = |edges: &str, options: &str| {
        format!(
            "SELECT vertex, distance FROM cugraph_sssp(edges => ({edges}), source_vertex => 0{options}) ORDER BY vertex"
        )
    };
    let plan = async |sql: &str| ctx.sql(sql).await.unwrap().create_physical_plan().await.unwrap();
    for (edges, directed) in [(parallel, "true"), (both_directions, "false")] {
        for (rule, expected) in [("", None), ("error", None), ("sum", Some(6.0)), ("last", Some(1.0))] {
            let option = if rule.is_empty() { String::new() } else { format!(", duplicate_edges => '{rule}'") };
            let sql = sssp(edges, &format!(", directed => {directed}{option}"));
            let physical = plan(&sql).await;
            let display = displayable(physical.as_ref()).indent(false).to_string();
            let shown = if rule.is_empty() { "error" } else { rule };
            assert!(display.contains(&format!("duplicate_edges={shown}")), "{sql}: {display}");
            let result = collect(physical, ctx.task_ctx()).await;
            let Some(expected) = expected else {
                let error = result.expect_err(&sql);
                let error = typed_algeon_error(&error);
                assert_eq!(error.code(), ErrorCode::GraphInputInvalid, "{sql}");
                assert_eq!(error.fact_value("duplicate_edge_rows"), Some("1"), "{sql}");
                continue;
            };
            let batches = result.unwrap();
            let batch = single_batch(&batches);
            let distances = batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap();
            assert_eq!(distances.values().as_ref(), [0.0, expected, expected + 2.0], "{sql}");
        }
    }

    let dir = tempdir().unwrap();
    let path = dir.path().join("parallel.parquet");
    let batch = RecordBatch::try_from_iter([
        ("src", Arc::new(Int64Array::from(vec![0, 0, 1])) as ArrayRef),
        ("dst", Arc::new(Int64Array::from(vec![1, 1, 2])) as ArrayRef),
        ("weight", Arc::new(Float64Array::from(vec![5.0, 1.0, 2.0])) as ArrayRef),
    ])
    .unwrap();
    let mut writer = ArrowWriter::try_new(fs::File::create(&path).unwrap(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    ctx.register_parquet("parallel_edges", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
    let parquet = "SELECT src, dst, weight FROM parallel_edges";
    for (edges, native) in [(parallel, false), (parquet, true)] {
        for (ordering, expected) in [("weight ASC", 5.0), ("3 DESC", 1.0)] {
            let edges = format!("{edges} ORDER BY {ordering}");
            let rule = if native { "$1" } else { "'last'" };
            let sql = sssp(&edges, &format!(", duplicate_edges => {rule}"));
            let call = ctx.sql(&sql).await.unwrap();
            let physical = if native {
                call.with_param_values(vec![ScalarValue::from("last")]).unwrap().create_physical_plan().await.unwrap()
            } else {
                call.create_physical_plan().await.unwrap()
            };
            if native {
                let graph = find_cugraph_algo_exec(physical.as_ref()).expect("expected a cuGraph operator");
                assert!(
                    cugraph_input_is_native_gpu_producer(graph.children()[0].as_ref()),
                    "{sql}: {}",
                    displayable(physical.as_ref()).indent(false)
                );
            }
            let batches = collect(physical, ctx.task_ctx()).await.expect(&sql);
            let distances = single_batch(&batches).column(1).as_any().downcast_ref::<Float64Array>().unwrap();
            assert_eq!(distances.values().as_ref(), [0.0, expected, expected + 2.0], "{sql}");
        }
    }

    let string_edges = "SELECT * FROM (VALUES ('a', 'b', 5.0), ('b', 'a', 1.0), ('b', 'c', 2.0)) \
                        AS t(src, dst, weight)";
    for (direction, expected) in [("ASC", 5.0), ("DESC", 1.0)] {
        let sql = format!(
            "SELECT vertex, distance FROM cugraph_sssp(edges => ({string_edges} ORDER BY weight {direction}), \
             source_vertex => 'a', directed => false, duplicate_edges => 'last') ORDER BY vertex"
        );
        let batches = collect(plan(&sql).await, ctx.task_ctx()).await.expect(&sql);
        let distances = single_batch(&batches).column(1).as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(distances.values().as_ref(), [0.0, expected, expected + 2.0], "{sql}");
    }

    let expression_sort = format!("{parallel} ORDER BY weight + 0");
    let sql = sssp(&expression_sort, ", duplicate_edges => $1");
    let call = ctx.sql(&sql).await.unwrap();
    let error = call.clone().with_param_values(vec![ScalarValue::from("last")]).unwrap_err();
    assert_eq!(typed_algeon_error(&error).fact_value("reason"), Some("input_ordering_key_not_projected"));
    let batches = call.with_param_values(vec![ScalarValue::from("sum")]).unwrap().collect().await.expect(&sql);
    let distances = single_batch(&batches).column(1).as_any().downcast_ref::<Float64Array>().unwrap();
    assert_eq!(distances.values().as_ref(), [0.0, 6.0, 8.0], "{sql}");

    // A row without an edge id is dropped before the rule applies.
    let missing_id = "SELECT * FROM (VALUES (0, 1, 10), (0, 1, NULL), (1, 2, 11)) AS t(src, dst, edge_id) \
                      ORDER BY edge_id";
    for rule in ["last", "error"] {
        let sql = format!(
            "SELECT vertex, distance FROM cugraph_bfs(edges => ({missing_id}), source_vertices => [0], \
             duplicate_edges => '{rule}') ORDER BY vertex"
        );
        let batches = collect(plan(&sql).await, ctx.task_ctx()).await.expect(&sql);
        let distances = single_batch(&batches).column(1).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(distances.values().as_ref(), [0, 1, 2], "{sql}");
    }

    let unweighted = "SELECT src, dst FROM (VALUES (0, 1), (0, 1), (1, 2)) AS t(src, dst)";
    let physical = plan(&sssp(unweighted, "")).await;
    assert!(displayable(physical.as_ref()).indent(false).to_string().contains("duplicate_edges=last"));
    let batches = collect(physical, ctx.task_ctx()).await.expect("an unweighted graph deduplicates");
    assert_eq!(single_batch(&batches).num_rows(), 3);
    let raw = plan(&sssp(unweighted, ", construction_policy => 'raw_libcugraph'")).await;
    assert!(displayable(raw.as_ref()).indent(false).to_string().contains("duplicate_edges=unchecked"));
}

/// A call over `Int32` and `Int64` vertex columns returns what the same call
/// returns after casting them by hand. The `Int64` side holds an ID beyond the
/// `Int32` range, and the edges are read by a resident Parquet scan.
async fn cugraph_sql_gpu_mixed_integer_vertex_ids_match_explicit_casts() {
    const FAR: i64 = 5_000_000_000;
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let dir = tempdir().unwrap();
    let path = dir.path().join("mixed.parquet");
    // Two edges join 1 and 2, and only their order tells which one is last.
    let batch = RecordBatch::try_from_iter([
        ("a", Arc::new(Int32Array::from(vec![0, 1, 1, 2, 3])) as ArrayRef),
        ("b", Arc::new(Int64Array::from(vec![1, 2, 2, FAR, 0])) as ArrayRef),
        ("w", Arc::new(Float64Array::from(vec![1.0, 7.0, 2.0, 1.0, 1.0])) as ArrayRef),
        ("id", Arc::new(Int32Array::from(vec![10, 11, 12, 13, 14])) as ArrayRef),
    ])
    .unwrap();
    let mut writer = ArrowWriter::try_new(fs::File::create(&path).unwrap(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    ctx.register_parquet("mixed", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();

    for template in [
        "SELECT * FROM cugraph_pagerank(edges => (SELECT {a} AS src, b AS dst FROM mixed)) ORDER BY vertex",
        "SELECT * FROM cugraph_pagerank(edges => (SELECT b AS src, {a} AS dst FROM mixed)) ORDER BY vertex",
        "SELECT * FROM cugraph_sssp(edges => (SELECT {a} AS src, b AS dst, w AS weight FROM mixed ORDER BY src, weight), \
         source_vertex => 0, duplicate_edges => 'last') ORDER BY vertex",
        "SELECT * FROM cugraph_sssp(edges => (SELECT {a} AS src, b AS dst, w AS weight FROM mixed ORDER BY 1, 3 DESC), \
         source_vertex => 0, duplicate_edges => 'last') ORDER BY vertex",
        "SELECT * FROM cugraph_bfs(edges => (SELECT {a} AS src, b AS dst, {id} AS edge_id FROM mixed), \
         sources => (SELECT {a} AS vertex FROM mixed WHERE a = 0), \
         include_edge_ids => (SELECT {id} AS edge_id FROM mixed WHERE id <> 13)) ORDER BY vertex",
        "SELECT * FROM cugraph_bfs(edges => (SELECT {a} AS src, {a} + CAST(1 AS INT) AS dst FROM mixed WHERE a < 3), \
         sources => (SELECT b AS vertex FROM mixed WHERE b = 0)) ORDER BY vertex",
        "SELECT * FROM cugraph_jaccard(edges => (SELECT {a} AS src, {a} + CAST(1 AS INT) AS dst FROM mixed WHERE a < 3), \
         vertex_pairs => (SELECT {a} AS first, b AS second FROM mixed WHERE b < 4)) ORDER BY first, second",
        "SELECT * FROM cugraph_minimum_spanning_tree(edges => (SELECT {a} AS src, b AS dst, w AS weight FROM mixed), \
         directed => false, duplicate_edges => 'sum') ORDER BY src, dst",
        // Only the edge ID is BIGINT.
        "SELECT * FROM cugraph_bfs(edges => (SELECT {a} AS src, {a} + CAST(1 AS INT) AS dst, b AS edge_id FROM mixed), \
         source_vertex => 0) ORDER BY vertex",
        // Integer weights and values, whose order still selects the last edge.
        "SELECT * FROM cugraph_sssp(edges => (SELECT {a} AS src, b AS dst, {w} AS weight FROM mixed ORDER BY src, weight), \
         source_vertex => 0, duplicate_edges => 'last') ORDER BY vertex",
        "SELECT * FROM cugraph_sssp(edges => (SELECT {a} AS src, b AS dst, {w} AS weight FROM mixed ORDER BY 1, 3 DESC), \
         source_vertex => 0, duplicate_edges => 'last') ORDER BY vertex",
        "SELECT * FROM cugraph_personalized_pagerank(edges => (SELECT {a} AS src, b AS dst, {w} AS weight FROM mixed), \
         personalization => (SELECT CAST(1 AS INT) AS vertex, {one} AS value), duplicate_edges => 'sum') ORDER BY vertex",
    ] {
        let mut results = Vec::new();
        for (a, id, w, one) in [
            ("a", "id", "id", "1"),
            ("CAST(a AS BIGINT)", "CAST(id AS BIGINT)", "CAST(id AS DOUBLE)", "CAST(1 AS DOUBLE)"),
        ] {
            let sql = template.replace("{a}", a).replace("{id}", id).replace("{w}", w).replace("{one}", one);
            let physical = ctx.sql(&sql).await.expect(&sql).create_physical_plan().await.expect(&sql);
            let graph = find_cugraph_algo_exec(physical.as_ref()).expect("expected a cuGraph operator");
            assert!(
                cugraph_input_is_native_gpu_producer(graph.children()[0].as_ref()),
                "{sql}: {}",
                displayable(physical.as_ref()).indent(false)
            );
            let batches = collect(physical, ctx.task_ctx()).await.expect(&sql);
            results.push(single_batch(&batches).clone());
        }
        assert_eq!(results[0].column(0).data_type(), &DataType::Int64, "{template}");
        assert!(results[0].num_rows() > 0, "{template}");
        assert_eq!(results[0], results[1], "{template}");
    }
}

/// Widening the endpoints of distinct or symmetric edges leaves the same
/// normalization steps in the plan as edges of one width, and the same scores.
async fn cugraph_sql_gpu_widened_edges_keep_the_dedupe_plan_and_scores() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let dir = tempdir().unwrap();
    let path = dir.path().join("narrow.parquet");
    let batch = RecordBatch::try_from_iter([
        ("src", Arc::new(Int32Array::from(vec![0, 1, 1, 2, 3])) as ArrayRef),
        ("dst", Arc::new(Int32Array::from(vec![1, 2, 2, 3, 0])) as ArrayRef),
    ])
    .unwrap();
    let mut writer = ArrowWriter::try_new(fs::File::create(&path).unwrap(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    ctx.register_parquet("narrow", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();

    let distinct = "SELECT DISTINCT src, dst FROM narrow";
    let symmetric = "SELECT src, dst FROM (SELECT src, dst FROM narrow UNION ALL \
                     SELECT dst AS src, src AS dst FROM narrow) AS e GROUP BY src, dst";
    for (edges, directed, normalizes, distinct_pairs) in [
        (distinct, true, false, true),
        (distinct, false, true, true),
        (symmetric, false, false, true),
        ("SELECT src, dst FROM narrow", true, true, false),
    ] {
        let widened = format!("SELECT CAST(src AS BIGINT) AS src, CAST(dst AS BIGINT) AS dst FROM ({edges}) AS w");
        let mut scores = Vec::new();
        for (edges, vertex, output) in [
            (edges, "INT", DataType::Int32),
            (edges, "BIGINT", DataType::Int64),
            (widened.as_str(), "BIGINT", DataType::Int64),
        ] {
            let sql = format!(
                "SELECT * FROM cugraph_personalized_pagerank(edges => ({edges}), \
                 personalization => (SELECT CAST(1 AS {vertex}) AS vertex, 1 AS value), directed => {directed}) \
                 ORDER BY vertex"
            );
            let physical = ctx.sql(&sql).await.expect(&sql).create_physical_plan().await.expect(&sql);
            let node = cugraph_node_display(physical.as_ref());
            let facts = format!("edge_normalize_inserted={normalizes}, distinct_edge_pairs={distinct_pairs},");
            assert!(node.contains(&facts), "{sql}: {node}");
            let batches = collect(physical, ctx.task_ctx()).await.expect(&sql);
            let batch = single_batch(&batches);
            assert_eq!(batch.column(0).data_type(), &output, "{sql}");
            scores.push(batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap().clone());
        }
        assert_eq!(scores[0].len(), 4);
        for other in &scores[1..] {
            for (left, right) in scores[0].iter().zip(other.iter()) {
                assert!((left.unwrap() - right.unwrap()).abs() < 1e-9, "{edges}: {scores:?}");
            }
        }
    }
}

/// A union of the edges and their swap that a `GROUP BY` or `UNION` makes
/// distinct skips normalization and gives the results that normalization gives
/// for the same edges. A union with a branch that reads other rows does not
/// skip it. Such a union can lack the reverse of an edge, and its scores match
/// those of its rows in a table of their own.
async fn cugraph_sql_gpu_reverse_edge_proof_keeps_the_scores() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let dir = tempdir().unwrap();
    // Asymmetric edges, partly symmetric edges, and duplicates with a self-loop
    // and null endpoints.
    for (table, src, dst) in [
        ("asymmetric", vec![Some(0), Some(1), Some(2), Some(0)], vec![Some(1), Some(2), Some(3), Some(4)]),
        (
            "partial",
            vec![Some(0), Some(1), Some(1), Some(3), Some(4)],
            vec![Some(1), Some(0), Some(2), Some(1), Some(3)],
        ),
        (
            "duplicates",
            vec![Some(0), Some(0), Some(1), Some(2), Some(2), None, Some(3), None],
            vec![Some(1), Some(1), Some(0), Some(2), Some(3), Some(1), None, None],
        ),
    ] {
        let batch = RecordBatch::try_from_iter([
            ("src", Arc::new(Int32Array::from(src)) as ArrayRef),
            ("dst", Arc::new(Int32Array::from(dst)) as ArrayRef),
        ])
        .unwrap();
        let path = dir.path().join(format!("{table}.parquet"));
        let mut writer = ArrowWriter::try_new(fs::File::create(&path).unwrap(), batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        ctx.register_parquet(table, path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
        let memory = MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap();
        ctx.register_table(format!("memory_{table}"), Arc::new(memory)).unwrap();
    }

    // The rows of each function as a key and a value.
    let functions = [
        ("vertex, value", "pagerank"),
        ("vertex, CAST(community AS DOUBLE) AS value", "louvain"),
        ("vertex, CAST(component AS DOUBLE) AS value", "weakly_connected_components"),
        ("10 * first + second AS vertex, similarity AS value", "jaccard"),
    ];
    let pagerank = &functions[..1];
    let scores = async |edges: &str, normalizes: bool, functions: &[(&str, &str)]| {
        let mut scores = Vec::<PageRankRow>::new();
        for &(columns, function) in functions {
            // PageRank has returned every vertex.
            let options = if function == "jaccard" {
                let vertices = scores.iter().map(|row| row.vertex).collect::<BTreeSet<_>>();
                let pairs = vertices
                    .iter()
                    .flat_map(|first| vertices.iter().map(move |second| format!("({first}, {second})")))
                    .collect::<Vec<_>>();
                format!(
                    ", vertex_pairs => (SELECT CAST(a AS INT) AS first, CAST(b AS INT) AS second \
                     FROM (VALUES {}) AS p (a, b))",
                    pairs.join(", ")
                )
            } else {
                String::new()
            };
            let sql = format!(
                "SELECT CAST(vertex AS BIGINT) AS vertex, value FROM (SELECT {columns} \
                 FROM cugraph_{function}(edges => ({edges}), directed => false{options})) AS g ORDER BY vertex"
            );
            let physical = ctx.sql(&sql).await.expect(&sql).create_physical_plan().await.expect(&sql);
            let node = cugraph_node_display(physical.as_ref());
            assert!(node.contains(&format!("edge_normalize_inserted={normalizes},")), "{sql}: {node}");
            let mut rows = pagerank_rows(&collect(physical, ctx.task_ctx()).await.expect(&sql));
            if ["louvain", "weakly_connected_components"].contains(&function) {
                // The number of a group is arbitrary, so its first vertex names it.
                let groups = rows.clone();
                for row in &mut rows {
                    row.value = groups.iter().find(|other| other.value == row.value).unwrap().vertex as f64;
                }
            }
            scores.extend(rows);
        }
        scores
    };
    for table in ["asymmetric", "partial", "duplicates"] {
        for (table, functions) in [(table.to_owned(), functions.as_slice()), (format!("memory_{table}"), pagerank)] {
            for (filter, functions) in [("", functions), (" WHERE src > 0", pagerank)] {
                let forward = format!("SELECT src, dst FROM {table}{filter}");
                let reverse = format!("SELECT dst AS src, src AS dst FROM {table}{filter}");
                let expected = scores(&forward, true, functions).await;
                assert!(expected.len() > 1, "{forward}");
                for edges in [
                    format!("SELECT src, dst FROM ({forward} UNION ALL {reverse}) AS e GROUP BY src, dst"),
                    format!("{reverse} UNION {forward}"),
                    format!(
                        "SELECT DISTINCT CAST(src AS BIGINT) AS src, CAST(dst AS BIGINT) AS dst \
                         FROM ({forward} UNION ALL {reverse}) AS e"
                    ),
                ] {
                    assert_same_scores(&scores(&edges, false, functions).await, &expected, &edges);
                }
            }

            for edges in [
                format!("SELECT src, dst FROM {table} UNION SELECT dst, src FROM {table} WHERE src > 1"),
                format!("SELECT src, dst FROM {table} WHERE dst > 1 UNION SELECT dst, src FROM {table} WHERE src > 1"),
                format!("SELECT src, dst FROM {table} UNION SELECT src, dst FROM {table}"),
            ] {
                ctx.sql(&format!("CREATE OR REPLACE TABLE rows_of_union AS {edges}"))
                    .await
                    .unwrap()
                    .collect()
                    .await
                    .unwrap();
                let expected = scores("SELECT src, dst FROM rows_of_union", true, pagerank).await;
                assert_same_scores(&scores(&edges, true, pagerank).await, &expected, &edges);
            }
        }
    }
}

fn assert_same_scores(actual: &[PageRankRow], expected: &[PageRankRow], edges: &str) {
    assert_eq!(actual.len(), expected.len(), "{edges}");
    for (actual, expected) in actual.iter().zip(expected) {
        assert_eq!(actual.vertex, expected.vertex, "{edges}");
        assert!((actual.value - expected.value).abs() < 1e-9, "{edges}: {} {}", actual.value, expected.value);
    }
}

/// A weight that the function gives no result for fails the call before the
/// algorithm starts. A literal weight fails like a column, and only when the
/// relation has a row.
async fn cugraph_sql_gpu_weights_out_of_range_fail_before_the_algorithm() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let double = |values: Vec<f64>| Arc::new(Float64Array::from(values)) as ArrayRef;
    let float = |values: Vec<f32>| Arc::new(Float32Array::from(values)) as ArrayRef;
    for (table, weights) in [
        ("negative", double(vec![1.0, 0.25, 0.5, -1.0, 2.0])),
        ("negative_float", float(vec![1.0, 0.25, 0.5, -1.0, 2.0])),
        ("nan", double(vec![1.0, 0.25, 0.5, f64::NAN, 2.0])),
        ("infinite", double(vec![1.0, 0.25, 0.5, f64::INFINITY, 2.0])),
        ("infinite_float", float(vec![1.0, 0.25, 0.5, f32::INFINITY, 2.0])),
        ("zero", double(vec![0.0; 5])),
        ("large", double(vec![1e308; 5])),
        ("large_float", float(vec![3e38; 5])),
        ("large_square", double(vec![1e200; 5])),
        ("large_square_float", float(vec![1e20; 5])),
    ] {
        let batch = RecordBatch::try_from_iter([
            ("src", Arc::new(Int32Array::from(vec![0, 0, 1, 2, 3])) as ArrayRef),
            ("dst", Arc::new(Int32Array::from(vec![1, 2, 2, 3, 0])) as ArrayRef),
            ("weight", weights),
        ])
        .unwrap();
        ctx.register_table(table, Arc::new(MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap())).unwrap();
    }
    let run = async |function: &str, edges: &str, options: &str| {
        let sql = format!("SELECT * FROM cugraph_{function}(edges => ({edges}){options})");
        match ctx.sql(&sql).await.expect(&sql).collect().await {
            Ok(batches) => Ok(batches.iter().map(RecordBatch::num_rows).sum::<usize>()),
            Err(error) => Err(QueryFailure::from(error)),
        }
    };

    const OUT_OF_RANGE: &str = "weight_out_of_range";
    const FILTER_SIGN: &str = "filter out or transform the edges whose weight is negative or NaN";
    const FILTER_INFINITE: &str = "filter out or transform the edges whose weight is infinite";
    const TO_DOUBLE: &str = "cast the weight column to DOUBLE";
    const SCALE: &str = "divide every weight by the same number";
    let pairs = ", vertex_pairs => (SELECT src AS first, dst AS second FROM zero), directed => false";
    for (function, options) in [
        ("sssp", ", source_vertex => 0"),
        ("pagerank", ""),
        ("personalized_pagerank", ", personalization => (SELECT CAST(0 AS INT) AS vertex, 1 AS value)"),
        ("force_atlas2", ", directed => false"),
        ("jaccard", pairs),
        ("sorensen", pairs),
        ("overlap", pairs),
        ("cosine", pairs),
    ] {
        // ForceAtlas2 computes in FLOAT for weights of either type.
        let float_remedy = if function == "force_atlas2" { SCALE } else { TO_DOUBLE };
        // Cosine is the only function that squares the weights.
        let (double_rule, float_rule) = if function == "cosine" {
            (
                "weights whose sum of squares is too large for DOUBLE",
                "weights whose sum of squares is too large for FLOAT",
            )
        } else if function == "sssp" {
            (
                "weights whose sum over a path is too large for DOUBLE",
                "weights whose sum over a path is too large for FLOAT",
            )
        } else {
            ("weights whose sum is too large for DOUBLE", "weights whose sum is too large for FLOAT")
        };
        for (edges, reason, rule, remedy) in [
            ("SELECT * FROM negative", OUT_OF_RANGE, "a negative or NaN weight", FILTER_SIGN),
            ("SELECT * FROM negative_float", OUT_OF_RANGE, "a negative or NaN weight", FILTER_SIGN),
            ("SELECT * FROM nan", OUT_OF_RANGE, "a negative or NaN weight", FILTER_SIGN),
            ("SELECT src, dst, -1 AS weight FROM zero", OUT_OF_RANGE, "a negative or NaN weight", FILTER_SIGN),
            ("SELECT * FROM infinite", OUT_OF_RANGE, "an infinite weight", FILTER_INFINITE),
            ("SELECT * FROM infinite_float", OUT_OF_RANGE, "an infinite weight", FILTER_INFINITE),
            ("SELECT * FROM large", "weight_sum_overflow", double_rule, SCALE),
            ("SELECT * FROM large_float", "weight_sum_overflow", float_rule, float_remedy),
        ] {
            let outcome = run(function, edges, options).await;
            // An infinite weight is no edge for SSSP, which adds the weights of
            // each path.
            if function == "sssp" && remedy == FILTER_INFINITE {
                assert!(outcome.is_ok_and(|rows| rows > 0), "{function} on {edges}");
                continue;
            }
            assert_values_rejected(outcome, function, ("edges", "weight"), reason, rule, remedy);
        }
        let followed = if function == "force_atlas2" { "weight / 3e38" } else { "CAST(weight AS DOUBLE)" };
        let followed = format!("SELECT src, dst, {followed} AS weight FROM large_float");
        // The search of SSSP does not advance if every weight is zero.
        let zero = (function != "sssp").then_some("SELECT * FROM zero");
        for edges in zero.into_iter().chain([followed.as_str()]) {
            assert!(run(function, edges, options).await.is_ok_and(|rows| rows > 0), "{function} on {edges}");
        }
    }

    // The square of a weight overflows although the sum is finite.
    for (edges, rule, remedy) in [
        ("SELECT * FROM large_square", "weights whose sum of squares is too large for DOUBLE", SCALE),
        ("SELECT * FROM large_square_float", "weights whose sum of squares is too large for FLOAT", TO_DOUBLE),
    ] {
        let outcome = run("cosine", edges, pairs).await;
        assert_values_rejected(outcome, "cosine", ("edges", "weight"), "weight_sum_overflow", rule, remedy);
    }
    for (function, edges) in [
        ("jaccard", "SELECT * FROM large_square_float"),
        ("sorensen", "SELECT * FROM large_square_float"),
        ("overlap", "SELECT * FROM large_square_float"),
        ("cosine", "SELECT src, dst, CAST(weight AS DOUBLE) AS weight FROM large_square_float"),
        ("cosine", "SELECT src, dst, weight / 1e200 AS weight FROM large_square"),
    ] {
        let sql = format!(
            "SELECT count(*) FROM cugraph_{function}(edges => ({edges}){pairs}) WHERE similarity > 0 AND similarity < 1.1"
        );
        let batches = ctx.sql(&sql).await.unwrap().collect().await.expect(&sql);
        assert_eq!(identity_value(single_batch(&batches).column(0), 0), 5, "{sql}");
    }

    // Duplicate edges are resolved before the check. A minimum spanning tree
    // orders the weights, and an influence of zero ignores them.
    let summed = "SELECT * FROM negative UNION ALL SELECT src, dst, CAST(3 AS DOUBLE) FROM negative";
    let ignores_weight = ", directed => false, edge_weight_influence => 0.0";
    for (function, edges, options) in [
        ("sssp", summed, ", source_vertex => 0, duplicate_edges => 'sum'"),
        ("minimum_spanning_tree", "SELECT * FROM negative", ", directed => false"),
        ("force_atlas2", "SELECT * FROM negative", ignores_weight),
        ("force_atlas2", "SELECT * FROM nan", ignores_weight),
        ("force_atlas2", "SELECT * FROM infinite", ignores_weight),
    ] {
        assert!(run(function, edges, options).await.is_ok_and(|rows| rows > 0), "{function} on {edges}");
    }
    for weight in ["-1", "weight"] {
        let edges = format!("SELECT src, dst, {weight} AS weight FROM negative WHERE src > 100");
        assert_eq!(run("pagerank", &edges, "").await.unwrap(), 0, "{edges}");
    }
}

/// Finite weights of duplicate edges whose sum is infinite fail every function
/// that reads weights, and the remedy gives a call that runs. An infinite weight
/// of the input is reported as such, or accepted.
async fn cugraph_sql_gpu_duplicate_weights_that_overflow_are_not_infinite_input() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let run = async |function: &str, edges: &str, options: &str| {
        let sql = format!("SELECT * FROM cugraph_{function}(edges => ({edges}), duplicate_edges => 'sum'{options})");
        match ctx.sql(&sql).await.expect(&sql).collect().await {
            Ok(batches) => Ok(batches.iter().map(RecordBatch::num_rows).sum::<usize>()),
            Err(error) => Err(QueryFailure::from(error)),
        }
    };
    // Two edges share a pair, and `repeated` is the direction of the second one.
    // The others have a weight that is not too small after a division.
    let edges = |repeated: &str, large: &str, data_type: &str, weight: &str| {
        let other = if data_type == "FLOAT" { "1e30" } else { "1e200" };
        format!(
            "SELECT src, dst, {weight} AS weight \
             FROM (SELECT CAST(s AS INT) AS src, CAST(d AS INT) AS dst, CAST(w AS {data_type}) AS weight \
                   FROM (VALUES (0, 1, '{large}'), ({repeated}, '{large}'), (1, 2, '{other}'), (2, 0, '{other}')) AS v (s, d, w))"
        )
    };

    const TO_DOUBLE: &str = "cast the weight column to DOUBLE";
    const SCALE: &str = "divide every weight by the same number";
    let rule = |data_type: &str| format!("weights whose sum over duplicate edges is too large for {data_type}");
    let pairs = ", vertex_pairs => (SELECT CAST(0 AS INT) AS first, CAST(1 AS INT) AS second), directed => false";
    for (function, options) in [
        ("sssp", ", source_vertex => 0"),
        ("pagerank", ""),
        ("pagerank", ", directed => false"),
        ("personalized_pagerank", ", personalization => (SELECT CAST(0 AS INT) AS vertex, 1 AS value)"),
        ("minimum_spanning_tree", ", directed => false"),
        ("force_atlas2", ", directed => false"),
        ("jaccard", pairs),
        ("sorensen", pairs),
        ("overlap", pairs),
        ("cosine", pairs),
    ] {
        let repeated = if options.contains("directed => false") { "1, 0" } else { "0, 1" };
        for (data_type, large) in [("FLOAT", "3e38"), ("DOUBLE", "1.5e308")] {
            let (remedy, followed) = match data_type {
                "FLOAT" if function != "force_atlas2" => (TO_DOUBLE, "CAST(weight AS DOUBLE)".to_owned()),
                _ => (SCALE, format!("weight / {large}")),
            };
            let outcome = run(function, &edges(repeated, large, data_type, "weight"), options).await;
            let field = ("edges", "weight");
            assert_values_rejected(outcome, function, field, "weight_sum_overflow", &rule(data_type), remedy);
            let followed = edges(repeated, large, data_type, &followed);
            let rows = run(function, &followed, options).await.expect(&followed);
            assert!(rows > 0, "{function} on {followed}");

            let outcome = run(function, &edges(repeated, "inf", data_type, "weight"), options).await;
            if matches!(function, "sssp" | "minimum_spanning_tree") {
                assert!(outcome.is_ok_and(|rows| rows > 0), "{function} on infinite {data_type}");
                continue;
            }
            let remedy = "filter out or transform the edges whose weight is infinite";
            assert_values_rejected(outcome, function, field, "weight_out_of_range", "an infinite weight", remedy);
        }
    }

    // Negative weights overflow in the other direction, and ForceAtlas2 ignores
    // the weights with an influence of zero.
    let directed = ", directed => false";
    let outcome = run("minimum_spanning_tree", &edges("1, 0", "-3e38", "FLOAT", "weight"), directed).await;
    let field = ("edges", "weight");
    assert_values_rejected(outcome, "minimum_spanning_tree", field, "weight_sum_overflow", &rule("FLOAT"), TO_DOUBLE);
    let ignores_weight = ", directed => false, edge_weight_influence => 0.0";
    let rows = run("force_atlas2", &edges("1, 0", "3e38", "FLOAT", "weight"), ignores_weight).await.unwrap();
    assert_eq!(rows, 3);

    // An infinite or NaN weight of one pair does not hide the overflow of
    // another one. The sum of both infinities is no weight.
    let values = |values: &str| {
        format!(
            "SELECT CAST(s AS INT) AS src, CAST(d AS INT) AS dst, CAST(w AS FLOAT) AS weight \
             FROM (VALUES {values}) AS v (s, d, w)"
        )
    };
    let source = ", source_vertex => 0";
    for (function, options, weights) in [
        ("sssp", source, "(0, 1, '3e38'), (0, 1, '3e38'), (1, 2, 'inf')"),
        ("minimum_spanning_tree", directed, "(0, 1, '3e38'), (1, 0, '3e38'), (1, 2, 'inf')"),
        ("minimum_spanning_tree", directed, "(0, 1, '-3e38'), (1, 0, '-3e38'), (1, 2, '-inf')"),
        // The sum of the infinite pair is NaN.
        ("minimum_spanning_tree", directed, "(0, 1, '3e38'), (1, 0, '3e38'), (1, 2, 'inf'), (2, 1, 'NaN')"),
    ] {
        let outcome = run(function, &values(weights), options).await;
        assert_values_rejected(outcome, function, field, "weight_sum_overflow", &rule("FLOAT"), TO_DOUBLE);
    }
    // The finite weights of one pair can overflow in some orders of the rows only.
    // SQL does not fix the order, so the call fails in every order, and the
    // remedy gives a sum in every order.
    for (data_type, large) in [("FLOAT", "3e38"), ("DOUBLE", "1.7e308")] {
        for [first, second, third] in [
            ["-inf", large, large],
            [large, large, "-inf"],
            [large, large, "-LARGE"],
            [large, "-LARGE", large],
            ["-LARGE", large, large],
            ["-LARGE", "-LARGE", large],
            ["-LARGE", large, "-LARGE"],
            [large, "-LARGE", "-LARGE"],
        ] {
            let edges = format!("(0, 1, '{first}'), (1, 0, '{second}'), (0, 1, '{third}')");
            let edges = values(&edges.replace("LARGE", large)).replace("AS FLOAT", &format!("AS {data_type}"));
            let (remedy, followed) =
                if data_type == "FLOAT" { (TO_DOUBLE, "CAST(weight AS DOUBLE)") } else { (SCALE, "weight / 1e10") };
            let outcome = run("minimum_spanning_tree", &edges, directed).await;
            let rule = rule(data_type);
            assert_values_rejected(outcome, "minimum_spanning_tree", field, "weight_sum_overflow", &rule, remedy);
            let followed = format!("SELECT src, dst, {followed} AS weight FROM ({edges}) AS edges");
            assert_eq!(run("minimum_spanning_tree", &followed, directed).await.expect(&followed), 2, "{followed}");
        }
    }
    let outcome = run("minimum_spanning_tree", &values("(0, 1, 'inf'), (1, 0, '-inf'), (1, 2, '1')"), directed).await;
    assert_values_rejected(
        outcome,
        "minimum_spanning_tree",
        field,
        "weight_out_of_range",
        "duplicate edges with the weights Infinity and -Infinity, which have no sum",
        "filter out or transform the edges whose weight is infinite",
    );
    // A function that accepts no negative weight checks the sums. If the weights
    // of one sign overflow, the sum of the pair in DOUBLE gives the reason. Every
    // order of the rows has the same outcome.
    let negative = ("weight_out_of_range", "a negative or NaN weight");
    let overflow = ("weight_sum_overflow", "weights whose sum over duplicate edges is too large for ");
    let personalized = ", personalization => (SELECT CAST(0 AS INT) AS vertex, 1 AS value)";
    for (data_type, function, options, weights, rejection) in [
        // The sum in DOUBLE is infinite, which is no edge for SSSP.
        ("FLOAT", "sssp", source, ["inf", "-3e38", "-3e38"], Some(overflow)),
        ("DOUBLE", "sssp", source, ["inf", "-3e38", "-3e38"], None),
        ("DOUBLE", "sssp", source, ["inf", "-1.7e308", "-1.7e308"], Some(negative)),
        ("FLOAT", "sssp", source, ["-3e38", "-3e38", "1"], Some(negative)),
        ("DOUBLE", "sssp", source, ["-1.7e308", "-1.7e308", "1"], Some(negative)),
        ("FLOAT", "pagerank", "", ["-3e38", "-3e38", "1"], Some(negative)),
        ("FLOAT", "sssp", source, ["3e38", "3e38", "-3e38"], Some(overflow)),
        ("DOUBLE", "sssp", source, ["1.7e308", "1.7e308", "-1.7e308"], Some(overflow)),
        ("DOUBLE", "personalized_pagerank", personalized, ["1.7e308", "1.7e308", "-1.7e308"], Some(overflow)),
        ("FLOAT", "sssp", source, ["3e38", "3e38", "NaN"], Some(negative)),
        ("FLOAT", "sssp", source, ["3", "-1", "1"], None),
        ("FLOAT", "sssp", source, ["1", "-1", "3"], None),
        ("DOUBLE", "pagerank", "", ["3", "-1", "1"], None),
        ("DOUBLE", "pagerank", "", ["1", "-1", "3"], None),
        ("FLOAT", "cosine", pairs, ["3", "-1", "1"], None),
        ("FLOAT", "cosine", pairs, ["1", "-1", "3"], None),
        ("FLOAT", "sssp", source, ["1", "-3", "1"], Some(negative)),
        ("DOUBLE", "cosine", pairs, ["1", "-3", "1"], Some(negative)),
    ] {
        for shift in 0..3 {
            let [first, second, third] = [0, 1, 2].map(|row| weights[(row + shift) % 3]);
            let edges = format!("(0, 1, '{first}'), (0, 1, '{second}'), (0, 1, '{third}'), (1, 2, '1')");
            let edges = values(&edges).replace("AS FLOAT", &format!("AS {data_type}"));
            let outcome = run(function, &edges, options).await;
            let Some((reason, rule)) = rejection else {
                assert!(outcome.expect(&edges) > 0, "{function} on {edges}");
                continue;
            };
            let remedy = match (reason, data_type) {
                ("weight_out_of_range", _) => "filter out or transform the edges whose weight is negative or NaN",
                (_, "FLOAT") => TO_DOUBLE,
                _ => SCALE,
            };
            assert_values_rejected(outcome, function, field, reason, rule, remedy);
        }
    }
    for (function, options, weights, rows) in [
        ("sssp", source, "(0, 1, 'inf'), (0, 1, '1'), (0, 2, '1e38'), (1, 2, '1')", 3),
        ("minimum_spanning_tree", directed, "(0, 1, 'inf'), (1, 0, 'inf'), (1, 2, '-inf'), (2, 1, '1')", 4),
        ("minimum_spanning_tree", directed, "(0, 1, 'NaN'), (1, 0, '1'), (1, 2, '1')", 4),
        // The finite weights of each pair fit the type.
        ("minimum_spanning_tree", directed, "(0, 1, '3e38'), (1, 0, '1e37'), (0, 1, '-inf')", 2),
        ("minimum_spanning_tree", directed, "(0, 1, '2e38'), (1, 0, '-1e38'), (1, 2, '3e38'), (2, 1, '1')", 4),
        // No order goes beyond the sum of either sign.
        ("minimum_spanning_tree", directed, "(0, 1, '2e38'), (1, 0, '-2e38'), (1, 2, '1')", 4),
        ("minimum_spanning_tree", directed, "(0, 1, '-2e38'), (1, 0, '2e38'), (1, 2, '1')", 4),
        ("minimum_spanning_tree", directed, "(0, 1, '3e38'), (1, 0, '-3e38'), (0, 1, '-3e37')", 2),
        ("sssp", source, "(0, 1, '3e38'), (0, 1, '-1e38'), (0, 2, '3e38')", 3),
    ] {
        assert_eq!(run(function, &values(weights), options).await.expect(weights), rows, "{function} on {weights}");
    }
}

/// SSSP raises a distance threshold by a multiple of the mean weight, for a
/// limited number of steps. A call fails if the threshold does not move, or if a
/// vertex that the call has to report is out of reach. Every search here ends
/// under that rule, whatever its result.
async fn cugraph_sql_gpu_sssp_ends_and_misses_no_reachable_vertex() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    // Every pair of the vertices 0 to 999 has the weight 0.
    for data_type in ["FLOAT", "DOUBLE"] {
        let sql = format!(
            "CREATE TABLE zeros_{data_type} AS \
             SELECT CAST(a.value AS INT) AS src, CAST(b.value AS INT) AS dst, CAST(0 AS {data_type}) AS weight \
             FROM generate_series(0, 999) AS a (value) CROSS JOIN generate_series(0, 999) AS b (value)"
        );
        ctx.sql(&sql).await.unwrap().collect().await.unwrap();
    }
    let values = |data_type: &str, values: &str| {
        format!(
            "SELECT CAST(s AS INT) AS src, CAST(d AS INT) AS dst, CAST(w AS {data_type}) AS weight \
             FROM (VALUES {values}) AS v (s, d, w)"
        )
    };
    let dense = |data_type: &str, edges: &str| {
        format!("SELECT * FROM zeros_{data_type} UNION ALL {}", values(data_type, edges))
    };
    // The sum of these weights is a normal FLOAT, but cuGraph adds them in
    // blocks whose sums are subnormal.
    let star = |data_type: &str| {
        format!(
            "SELECT CAST(0 AS INT) AS src, CAST(value AS INT) AS dst, CAST('1e-42' AS {data_type}) AS weight \
             FROM generate_series(1, 300001) AS s (value)"
        )
    };
    let cycle = |weight: &str, data_type: &str| {
        values(data_type, &format!("(0, 1, '0'), (1, 2, '0'), (2, 3, '{weight}'), (3, 0, '0')"))
    };
    // The distances above zero by vertex, with `None` for an unreached vertex,
    // and the number of vertices at distance zero.
    let run = async |edges: &str, source: i32, options: &str| {
        let sql = format!(
            "SELECT CAST(vertex AS BIGINT) AS vertex, CAST(distance AS DOUBLE) AS distance \
             FROM cugraph_sssp(edges => ({edges}), source_vertex => {source}{options})"
        );
        let batches = match ctx.sql(&sql).await.expect(&sql).collect().await {
            Ok(batches) => batches,
            Err(error) => return Err(QueryFailure::from(error)),
        };
        let mut at_zero = 0;
        let mut others = Vec::new();
        for batch in &batches {
            let distances = batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap();
            for (row, distance) in distances.values().iter().enumerate() {
                if *distance == 0.0 {
                    at_zero += 1;
                } else {
                    let unreached = [f64::from(f32::MAX), f64::MAX].contains(distance);
                    others.push((identity_value(batch.column(0), row), (!unreached).then_some(*distance)));
                }
            }
        }
        others.sort_by_key(|(vertex, _)| *vertex);
        Ok((at_zero, others))
    };

    let bfs = "use cugraph_bfs, which ignores weights, to find the reachable vertices";
    let multiply = "multiply every weight by the same large number";
    let to_double = "cast the weight column to DOUBLE";
    let too_far = "set a cutoff of at most ";
    let subnormal = "a weight between zero and 1.1754944e-38, the smallest normal FLOAT";
    for (edges, rule, remedy) in [
        (cycle("0", "FLOAT"), "a mean weight of zero, ", bfs),
        (cycle("0", "DOUBLE"), "a mean weight of zero, ", bfs),
        (cycle("1.4e-45", "FLOAT"), subnormal, to_double),
        (cycle("1.1754944e-38", "FLOAT"), "a mean weight of 2.938736e-39, ", to_double),
        (cycle("1.1e-38", "FLOAT"), subnormal, to_double),
        (star("FLOAT"), subnormal, to_double),
        (cycle("5e-324", "DOUBLE"), "a mean weight of 0, which makes the search advance by 0, ", multiply),
    ] {
        let outcome = run(&edges, 0, "").await.map(|(at_zero, _)| at_zero);
        assert_values_rejected(outcome, "sssp", ("edges", "weight"), "distance_step_too_small", rule, remedy);
    }

    let steps = "weights too far apart: a search of at most 524288 steps is certain to find only distances below ";
    // No single edge is as long as the path.
    let path = "(0, 1000, '0.75'), (1000, 1001, '0.75')";
    for data_type in ["FLOAT", "DOUBLE"] {
        for (edges, options, found) in [
            (path, "", ["2.44", "a reachable vertex is at that distance or more"]),
            // Vertex 1000 is nearer than the cutoff, and the search cannot
            // tell whether vertex 1001 is.
            (path, ", cutoff => 1.0", ["2.44", "a reachable vertex may be at that distance or more"]),
            (
                "(0, 1000, '1.05'), (0, 1001, '1.01')",
                ", cutoff => 1.02",
                ["", "a reachable vertex may be at that distance or more"],
            ),
        ] {
            let failure = run(&dense(data_type, edges), 0, options).await.expect_err(edges);
            let client = failure.client_message();
            assert!(found.iter().all(|part| client.contains(part)), "{client}");
            let remedy = failure.algeon_error().and_then(|error| error.fact_value("remedy")).unwrap().to_owned();
            assert!(remedy.starts_with(too_far), "{remedy}");
            let reason = "distance_step_too_small";
            assert_values_rejected(Err(failure), "sssp", ("edges", "weight"), reason, steps, &remedy);
        }
        for (edges, source, options, at_zero, others) in [
            (path, 0, ", cutoff => 0.0244", 1000, vec![(1000, None), (1001, None)]),
            (
                "(0, 1000, '0.75'), (1000, 1001, '0.75'), (0, 1002, '0.0001')",
                0,
                ", cutoff => 0.0244",
                1000,
                vec![(1000, None), (1001, None), (1002, Some(0.0001))],
            ),
            // The search does not need the heaviest edge: it is in another
            // component, a path of weight 0 avoids it, no edge leaves the
            // source, or the cutoff drops it.
            ("(1000, 1001, '1')", 0, "", 1000, vec![(1000, None), (1001, None)]),
            ("(0, 1000, '1'), (1, 1000, '0')", 0, "", 1001, vec![]),
            ("(0, 1000, '1')", 1000, "", 1, (0..1000).map(|vertex| (vertex, None)).collect()),
            ("(0, 1000, '5')", 0, ", cutoff => 4.5", 1000, vec![(1000, None)]),
            ("(0, 1000, '1')", 0, ", cutoff => 1", 1000, vec![(1000, None)]),
            // A cutoff beyond the last step fails no call that succeeds
            // without one.
            ("(1000, 1001, '1')", 0, ", cutoff => 2", 1000, vec![(1000, None), (1001, None)]),
            ("(0, 1000, '1'), (1, 1000, '0')", 0, ", cutoff => 2", 1001, vec![]),
        ] {
            let context = format!("{data_type} {edges} from {source}{options}");
            let found = run(&dense(data_type, edges), source, options).await.expect(&context);
            assert_eq!((found.0, found.1.len()), (at_zero, others.len()), "{context}");
            for (found, expected) in found.1.iter().zip(&others) {
                assert_eq!((found.0, found.1.is_some()), (expected.0, expected.1.is_some()), "{context}");
                let difference = found.1.unwrap_or(0.0) - expected.1.unwrap_or(0.0);
                assert!(difference.abs() < 1e-9, "{context}: {found:?} {expected:?}");
            }
        }
    }

    // Neither a cast nor a common factor brings these distances within reach.
    // The change that the message names is sufficient.
    let short_paths = (0..20)
        .map(|path| 1000 + 2 * path)
        .map(|vertex| format!("(0, {vertex}, '1'), ({vertex}, {}, '1')", vertex + 1))
        .chain(["(1, 2000, '1e-40')".to_owned()])
        .collect::<Vec<_>>()
        .join(", ");
    let sum_overflow = "weight_sum_overflow";
    let small_step = "distance_step_too_small";
    let three = "(0, 1000, '3e38'), (1000, 1001, '3e38'), (1001, 1002, '3e38')";
    for (data_type, edges, reason, change, factor, reached) in [
        ("FLOAT", "(0, 1000, '3e38'), (1000, 1001, '3e38')", small_step, too_far, "", 1000),
        ("DOUBLE", "(0, 1000, '1.5e308'), (1000, 1001, '1.5e308')", small_step, too_far, "", 1000),
        ("FLOAT", three, sum_overflow, "set a cutoff of at most 3.40282346e38", "", 1001),
        ("FLOAT", &short_paths, small_step, "cast the weight column to DOUBLE, and set a cutoff of at most ", "", 1001),
        (
            "DOUBLE",
            "(0, 1000, '5e-324'), (1000, 1001, '5e-324')",
            small_step,
            "multiply every weight by 1e100, and set a cutoff of at most ",
            " * 1e100",
            1000,
        ),
    ] {
        let edges = dense(data_type, edges);
        let failure = run(&edges, 0, "").await.expect_err(&edges);
        let typed = failure.algeon_error().expect("typed rejection");
        assert_eq!((typed.fact_value("reason"), typed.fact_value("remedy_code")), (Some(reason), None), "{edges}");
        assert_message_fits_the_status(typed);
        let remedy = typed.fact_value("remedy").unwrap();
        assert!(remedy.starts_with(change), "{remedy}");
        assert!(failure.client_message().contains(remedy), "{}", failure.client_message());
        let cutoff = remedy.split_once("a cutoff of at most ").unwrap().1;
        let followed_type = if change.starts_with("cast") { "DOUBLE" } else { data_type };
        let followed =
            format!("SELECT src, dst, CAST(weight AS {followed_type}){factor} AS weight FROM ({edges}) AS edges");
        let (at_zero, others) = run(&followed, 0, &format!(", cutoff => {cutoff}")).await.expect(&followed);
        let found = at_zero + others.iter().filter(|(_, distance)| distance.is_some()).count();
        assert_eq!(found, reached, "{followed} {cutoff}");
    }

    // cuGraph returns the largest value of the type for an unreached vertex.
    let is = |data_type: &str| format!("weights whose sum over a path is too large for {data_type}");
    let divide = "divide every weight by the same number";
    let float_max = "(0, 1, '3.4028235e38'), (1, 2, '0')";
    for (edges, options, rule, remedy) in [
        (values("FLOAT", float_max), "", is("FLOAT"), to_double),
        (values("FLOAT", "(0, 1, '3e38'), (1, 2, '3e38')"), "", is("FLOAT"), to_double),
        (values("DOUBLE", "(0, 1, '1.7976931348623157e308'), (1, 2, '0')"), "", is("DOUBLE"), divide),
        (values("DOUBLE", "(0, 1, '1.5e308'), (1, 2, '1.5e308')"), "", is("DOUBLE"), divide),
        // The infinite weight is no edge for SSSP, and is one for a search that
        // ignores the weights.
        (
            values("FLOAT", &format!("{float_max}, (1, 3, 'inf')")),
            "",
            is("FLOAT").replace(" is ", " may be "),
            to_double,
        ),
        (values("FLOAT", float_max), ", cutoff => 1e39", is("FLOAT").replace(" is ", " may be "), to_double),
    ] {
        let outcome = run(&edges, 0, options).await.map(|(at_zero, _)| at_zero);
        assert_values_rejected(outcome, "sssp", ("edges", "weight"), "weight_sum_overflow", &rule, remedy);
    }
    let float = |value: f32| Some(f64::from(value));
    for (edges, options, expected) in [
        (cycle("1e-36", "FLOAT"), "", (3, vec![(3, float(1e-36))])),
        (cycle("1.1754944e-38", "DOUBLE"), "", (3, vec![(3, Some(1.1754944e-38))])),
        (cycle("1.4e-45", "DOUBLE"), "", (3, vec![(3, Some(1.4e-45))])),
        (values("FLOAT", "(0, 1, '1'), (1, 2, 'inf')"), "", (1, vec![(1, Some(1.0)), (2, None)])),
        (
            values("FLOAT", "(0, 1, '3e38'), (1, 2, '3e38')"),
            ", cutoff => 3.2e38",
            (1, vec![(1, float(3e38)), (2, None)]),
        ),
        // A cutoff between two FLOAT numbers does not drop the lower one.
        (
            values("FLOAT", "(0, 1, '16777184'), (0, 2, '0.1')"),
            ", cutoff => 16777184.4",
            (1, vec![(1, Some(16_777_184.0)), (2, float(0.1))]),
        ),
        (
            values("FLOAT", "(0, 1, '16777184'), (0, 2, '0.1')"),
            ", cutoff => 16777184",
            (1, vec![(1, None), (2, float(0.1))]),
        ),
        // The heaviest edge could take a path past the largest FLOAT, but every
        // vertex that has a path has a distance.
        (
            values("FLOAT", "(0, 1, '3e38'), (1, 2, '0'), (0, 2, 'inf')"),
            "",
            (1, vec![(1, float(3e38)), (2, float(3e38))]),
        ),
        (
            values("FLOAT", "(0, 1, '3e38'), (1, 2, '0')"),
            ", cutoff => 1e39",
            (1, vec![(1, float(3e38)), (2, float(3e38))]),
        ),
        // The remedies of the rejections above.
        (values("DOUBLE", "(0, 1, '3e38'), (1, 2, '3e38')"), "", (1, vec![(1, Some(3e38)), (2, Some(6e38))])),
        (values("DOUBLE", "(0, 1, '1.5'), (1, 2, '1.5')"), "", (1, vec![(1, Some(1.5)), (2, Some(3.0))])),
    ] {
        assert_eq!(run(&edges, 0, options).await.expect(&edges), expected, "{edges}{options}");
    }
    let (at_zero, others) = run(&star("DOUBLE"), 0, "").await.unwrap();
    assert_eq!((at_zero, others.len()), (1, 300_001));
}

/// A common factor of the weights changes no score. A weight that is so small
/// that cuGraph loses digits of a sum fails the call, and a cast or a common
/// factor gives the scores back. A weight of zero is no small weight.
async fn cugraph_sql_gpu_scores_do_not_depend_on_the_size_of_the_weights() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let scores = async |function: &str, data_type: &str, unit: &str, factor: &str| {
        // Every weight is a small multiple of `unit`, and one of them is zero.
        let edges = format!(
            "SELECT CAST(s AS INT) AS src, CAST(d AS INT) AS dst, \
                    CAST('{unit}' AS {data_type}) * CAST(w AS {data_type}){factor} AS weight \
             FROM (VALUES (0, 1, 1), (0, 2, 3), (1, 2, 2), (2, 3, 1), (3, 0, 2), (1, 3, 0)) AS v (s, d, w)"
        );
        let (columns, options) = match function {
            "pagerank" => ("vertex, value", ""),
            "personalized_pagerank" => {
                ("vertex, value", ", personalization => (SELECT CAST(0 AS INT) AS vertex, 1 AS value)")
            },
            _ => (
                "10 * first + second AS vertex, similarity AS value",
                ", directed => false, vertex_pairs => (SELECT CAST(f AS INT) AS first, CAST(s AS INT) AS second \
                 FROM (VALUES (0, 1), (0, 2), (1, 3)) AS p (f, s))",
            ),
        };
        let sql = format!("SELECT {columns} FROM cugraph_{function}(edges => ({edges}){options}) ORDER BY vertex");
        match ctx.sql(&sql).await.expect(&sql).collect().await {
            Ok(batches) => Ok(pagerank_values(&batches)),
            Err(error) => Err(QueryFailure::from(error)),
        }
    };
    let to_double = "cast the weight column to DOUBLE";
    let multiply = "multiply every weight by the same large number";
    for function in ["pagerank", "personalized_pagerank", "jaccard", "sorensen", "overlap", "cosine"] {
        let expected = scores(function, "DOUBLE", "1", "").await.unwrap();
        assert!(expected.iter().any(|score| *score > 0.0), "{function}: {expected:?}");
        let same = |scores: Vec<f64>, call: &str| {
            assert_eq!(scores.len(), expected.len(), "{function} {call}");
            for (score, expected) in scores.iter().zip(&expected) {
                assert!((score - expected).abs() < 1e-5, "{function} {call}: {scores:?} {expected}");
            }
        };
        // The powers 2^-40 and 2^40, and the smallest weight of each rule.
        let (float_limit, double_limit) = match function {
            "cosine" => ("1.0842022e-19", "1.5e-154"),
            "jaccard" | "overlap" => ("1.1754945e-38", "2.3e-308"),
            _ => ("1.1754944e-38", "2.3e-308"),
        };
        for (data_type, unit) in [
            ("FLOAT", "1"),
            ("FLOAT", "9.094947017729282e-13"),
            ("FLOAT", "1099511627776"),
            ("FLOAT", float_limit),
            ("DOUBLE", "1e-100"),
            ("DOUBLE", "1e100"),
            ("DOUBLE", double_limit),
        ] {
            same(scores(function, data_type, unit, "").await.expect(function), &format!("{data_type} {unit}"));
        }

        let mut too_small = vec![("FLOAT", "1e-40", "1.1754944e-38"), ("DOUBLE", "1e-310", "2.2250738585072014e-308")];
        if function == "cosine" {
            let (float_bound, double_bound) = ("1.0842022e-19", "1.4916681462400413e-154");
            too_small = vec![
                ("FLOAT", "1e-25", float_bound),
                ("FLOAT", "1e-40", float_bound),
                ("DOUBLE", "1e-170", double_bound),
                ("DOUBLE", "1e-310", double_bound),
            ];
        }
        for (data_type, unit, bound) in too_small {
            let outcome = scores(function, data_type, unit, "").await.map(|scores| scores.len());
            let remedy = if data_type == "FLOAT" { to_double } else { multiply };
            let rule = format!("a weight above zero and below {bound}, ");
            let field = ("edges", "weight");
            assert_values_rejected(outcome, function, field, "weight_out_of_range", &rule, remedy);
            let (data_type, factor) = if data_type == "FLOAT" { ("DOUBLE", "") } else { (data_type, " * 1e200") };
            let followed = scores(function, data_type, unit, factor).await.expect(function);
            // The factor 1e200 does not restore the digits that 1e-310 lost.
            same(followed, &format!("{data_type} {unit}{factor}"));
        }
    }

    // Two vertices whose only weight is `weight`, for their common neighbor.
    let similarity = async |function: &str, weight: &str| {
        let sql = format!(
            "SELECT 1 AS vertex, similarity AS value FROM cugraph_{function}(\
             edges => (SELECT CAST(s AS INT) AS src, CAST(2 AS INT) AS dst, {weight} AS weight \
                       FROM (VALUES (0), (1)) AS v (s)), \
             vertex_pairs => (SELECT CAST(0 AS INT) AS first, CAST(1 AS INT) AS second), directed => false)"
        );
        match ctx.sql(&sql).await.expect(&sql).collect().await {
            Ok(batches) => Ok(pagerank_values(&batches)),
            Err(error) => Err(QueryFailure::from(error)),
        }
    };
    for (function, data_type, limit, above) in [
        ("jaccard", "FLOAT", "1.1754944e-38", "1.1754945e-38"),
        ("jaccard", "DOUBLE", "2.2250738585072014e-308", "2.225073858507202e-308"),
        ("overlap", "FLOAT", "1.1754944e-38", "1.1754945e-38"),
        ("overlap", "DOUBLE", "2.2250738585072014e-308", "2.225073858507202e-308"),
        ("sorensen", "FLOAT", "", "1.1754944e-38"),
        ("sorensen", "DOUBLE", "", "2.2250738585072014e-308"),
        ("cosine", "FLOAT", "", "1.0842022e-19"),
        ("cosine", "DOUBLE", "", "1.4916681462400413e-154"),
    ] {
        let cast = |weight: &str, data_type: &str| format!("CAST('{weight}' AS {data_type})");
        let mut accepted = vec![cast(above, data_type)];
        if !limit.is_empty() {
            let outcome = similarity(function, &cast(limit, data_type)).await.map(|scores| scores.len());
            let rule = format!("a weight above zero and equal to {limit}, ");
            let (remedy, followed) = match data_type {
                "FLOAT" => (to_double, cast(limit, "DOUBLE")),
                _ => (multiply, format!("{} * 1e100", cast(limit, data_type))),
            };
            assert_values_rejected(outcome, function, ("edges", "weight"), "weight_out_of_range", &rule, remedy);
            accepted.push(followed);
        }
        for weight in accepted {
            let scores = similarity(function, &weight).await.expect(&weight);
            assert!(scores.len() == 1 && (scores[0] - 1.0).abs() < 1e-5, "{function} {weight}: {scores:?}");
        }
    }

    // A chain whose first edge is heavy. The score of its first vertex divided
    // by the weight is a subnormal FLOAT.
    let chain = async |function: &str, data_type: &str, first: &str| {
        let personalization = match function {
            "pagerank" => "",
            _ => {
                ", personalization => (SELECT CAST(value AS INT) AS vertex, 1 AS value FROM generate_series(0, 20000) AS p (value))"
            },
        };
        let sql = format!(
            "SELECT vertex, value FROM cugraph_{function}(\
             edges => (SELECT CAST(value AS INT) AS src, CAST(value + 1 AS INT) AS dst, \
                              CAST(CASE WHEN value = 0 THEN '{first}' ELSE '1' END AS {data_type}) AS weight \
                       FROM generate_series(0, 19999) AS s (value)){personalization}) ORDER BY vertex"
        );
        match ctx.sql(&sql).await.expect(&sql).collect().await {
            Ok(batches) => Ok(pagerank_values(&batches)),
            Err(error) => Err(QueryFailure::from(error)),
        }
    };
    for function in ["pagerank", "personalized_pagerank"] {
        let expected = chain(function, "DOUBLE", "1").await.unwrap();
        for (data_type, first) in [("FLOAT", "18446744073709551616"), ("DOUBLE", "3e38"), ("DOUBLE", "1.7e308")] {
            let scores = chain(function, data_type, first).await.expect(first);
            assert_eq!(scores.len(), expected.len());
            for (vertex, (score, expected)) in scores.iter().zip(&expected).enumerate() {
                assert!((score / expected - 1.0).abs() < 1e-4, "{function} {first} {vertex}: {score:e} {expected:e}");
            }
        }
        let outcome = chain(function, "FLOAT", "18446746272732807168").await.map(|scores| scores.len());
        let rule = "a weight above 1.8446744e19, too large for full precision in FLOAT";
        assert_values_rejected(outcome, function, ("edges", "weight"), "weight_out_of_range", rule, to_double);
    }
}

/// Personalization values are finite and zero or greater in the type that the
/// caller supplied, and scores do not depend on a common factor of the values,
/// also if the type of the graph weights cannot represent them.
async fn cugraph_sql_gpu_personalization_values_out_of_range_fail() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let run = async |weight_type: &str, first: &str, second: &str| {
        let sql = format!(
            "SELECT vertex, value FROM cugraph_personalized_pagerank(\
                 edges => (SELECT CAST(s AS INT) AS src, CAST(d AS INT) AS dst, CAST(1 AS {weight_type}) AS weight \
                           FROM (VALUES (1, 2), (2, 3), (1, 3), (3, 1)) AS v (s, d)), \
                 personalization => (SELECT CAST(v AS INT) AS vertex, {first} AS value FROM (VALUES (1)) AS a (v) \
                                     UNION ALL SELECT CAST(v AS INT), {second} FROM (VALUES (2)) AS b (v))) \
             ORDER BY vertex"
        );
        match ctx.sql(&sql).await.expect(&sql).collect().await {
            Ok(batches) => Ok(pagerank_values(&batches)),
            Err(error) => Err(QueryFailure::from(error)),
        }
    };
    let equal = run("DOUBLE", "CAST(1 AS DOUBLE)", "CAST(1 AS DOUBLE)").await.unwrap();
    let double = run("DOUBLE", "CAST(1 AS DOUBLE)", "CAST(2 AS DOUBLE)").await.unwrap();
    assert_eq!((equal.len(), double.len()), (3, 3));
    assert!((equal[0] - double[0]).abs() > 0.01, "{equal:?} {double:?}");

    const FILTER_SIGN: &str = "filter out or transform the rows whose value is negative or NaN";
    const FILTER_INFINITE: &str = "filter out or transform the rows whose value is infinite";
    const POSITIVE: &str = "give at least one row a value above zero";
    for weight_type in ["FLOAT", "DOUBLE"] {
        for (value_type, first, second, rule, remedy) in [
            ("FLOAT", "NaN", "1", "a negative or NaN value", FILTER_SIGN),
            ("DOUBLE", "NaN", "1", "a negative or NaN value", FILTER_SIGN),
            ("FLOAT", "-1", "3", "a negative or NaN value", FILTER_SIGN),
            // As FLOAT, this value is -0.0.
            ("DOUBLE", "-1e-50", "1", "a negative or NaN value", FILTER_SIGN),
            ("FLOAT", "inf", "1", "an infinite value", FILTER_INFINITE),
            ("DOUBLE", "inf", "1", "an infinite value", FILTER_INFINITE),
            ("FLOAT", "0", "0", "no value above zero", POSITIVE),
            ("DOUBLE", "0", "-0.0", "no value above zero", POSITIVE),
        ] {
            let [first, second] = [first, second].map(|value| format!("CAST('{value}' AS {value_type})"));
            let outcome = run(weight_type, &first, &second).await.map(|scores| scores.len());
            let field = ("personalization", "value");
            assert_values_rejected(outcome, "personalized_pagerank", field, "weight_out_of_range", rule, remedy);
        }
        for (value_type, first, second, expected) in [
            ("FLOAT", "3e38", "3e38", &equal),
            ("DOUBLE", "3e38", "3e38", &equal),
            ("DOUBLE", "1.5e308", "1.5e308", &equal),
            ("DOUBLE", "1e-50", "2e-50", &double),
            ("FLOAT", "1.4e-45", "2.8e-45", &double),
            ("DOUBLE", "5e-324", "1e-323", &double),
        ] {
            let [first, second] = [first, second].map(|value| format!("CAST('{value}' AS {value_type})"));
            let scores = run(weight_type, &first, &second).await.expect(&first);
            for (score, expected) in scores.iter().zip(expected) {
                assert!((score - expected).abs() < 1e-5, "{weight_type} {first}: {scores:?} {expected:?}");
            }
        }
    }
}

/// ForceAtlas2 returns finite positions or fails, whichever input makes a force
/// overflow `FLOAT`, and a call that follows the remedy succeeds.
async fn cugraph_sql_gpu_force_atlas2_rejects_positions_that_are_not_finite() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let run = async |weight: &str, options: &str| {
        let sql = format!(
            "SELECT count(*) FROM cugraph_force_atlas2(\
                 edges => (SELECT CAST(s AS INT) AS src, CAST(d AS INT) AS dst, {weight} AS weight \
                           FROM (VALUES (1, 2), (2, 3), (1, 3)) AS v (s, d)), \
                 directed => false{options}) \
             WHERE abs(x) < 1e30 AND abs(y) < 1e30"
        );
        match ctx.sql(&sql).await.expect(&sql).collect().await {
            Ok(batches) => Ok(identity_value(single_batch(&batches).column(0), 0)),
            Err(error) => Err(QueryFailure::from(error)),
        }
    };
    let attribute = |name: &str, value: &str| {
        format!(
            ", vertex_attributes => (SELECT CAST(v AS INT) AS vertex, CAST('{value}' AS FLOAT) AS {name} \
             FROM (VALUES (1), (2), (3)) AS a (v))"
        )
    };
    let position = |value: &str| {
        format!(
            ", initial_positions => (SELECT CAST(v AS INT) AS vertex, CAST(x AS FLOAT) AS x, CAST(v AS FLOAT) AS y \
             FROM (VALUES (1, '{value}'), (2, '1'), (3, '2')) AS a (v, x))"
        )
    };
    let one = "CAST(1 AS FLOAT)";
    let influence = ", edge_weight_influence => 9.0".to_owned();
    for (weight, options, followed_weight, followed_options) in [
        ("CAST(1e20 AS FLOAT)", String::new(), "CAST(1e20 AS FLOAT) / CAST(1e20 AS FLOAT)", String::new()),
        // The cast of weights whose FLOAT sum overflows.
        ("CAST(3e38 AS DOUBLE)", String::new(), "CAST(3e38 AS DOUBLE) / 3e38", String::new()),
        ("CAST(1e5 AS FLOAT)", influence.clone(), "CAST(1e5 AS FLOAT) / CAST(1e5 AS FLOAT)", influence),
        (one, attribute("mass", "NaN"), one, attribute("mass", "2")),
        (one, attribute("mass", "-1"), one, attribute("mass", "1")),
        (one, attribute("mobility", "inf"), one, attribute("mobility", "1")),
        (one, position("NaN"), one, position("0")),
        (one, position("1e38"), one, position("100")),
        (one, ", gravity => 1e30".to_owned(), one, ", gravity => 10.0".to_owned()),
    ] {
        let failure = run(weight, &options).await.expect_err(&options);
        let typed = failure.algeon_error().expect("typed rejection");
        assert_eq!(typed.code(), ErrorCode::GraphInputInvalid, "{weight}{options}: {typed:?}");
        for (key, value) in [("reason", "positions_not_finite"), ("function_name", "cugraph_force_atlas2")] {
            assert_eq!(typed.fact_value(key), Some(value), "{weight}{options}");
        }
        assert_message_fits_the_status(typed);
        let client = failure.client_message();
        for part in ["cugraph_force_atlas2: the layout has positions", "divide every weight by the same number"] {
            assert!(client.contains(part), "{client}");
        }
        let finite = run(followed_weight, &followed_options).await.expect(&followed_options);
        assert_eq!(finite, 3, "{followed_weight}{followed_options}");
    }
}

/// The Flight SQL status cuts a longer `x-algeon-native-message`. The caller
/// cannot make these messages shorter, because they name no value of the call.
fn assert_message_fits_the_status(error: &Error) {
    const LONGEST_METADATA_VALUE: usize = 256;
    let message = error.fact_value("native_message").expect("native message");
    assert!(message.len() <= LONGEST_METADATA_VALUE, "{} bytes: {message}", message.len());
}

/// A rejection of the values of a relation field has the facts of a planning
/// rejection of the field, and the remedy code when the catalog has the change.
fn assert_values_rejected(
    outcome: Result<usize, QueryFailure>,
    function: &str,
    (relation_role, field): (&str, &str),
    reason: &str,
    rule: &str,
    remedy: &str,
) {
    let failure = outcome.expect_err(function);
    let typed = failure.algeon_error().expect("typed rejection");
    assert_eq!(typed.code(), ErrorCode::GraphInputInvalid, "{function}: {typed:?}");
    let function_name = format!("cugraph_{function}");
    let remedy_code = match remedy {
        "cast the weight column to DOUBLE" => Some("cast_to_double"),
        "divide every weight by the same number" => Some("scale_down_values"),
        "multiply every weight by the same large number" => Some("scale_up_values"),
        "give at least one row a value above zero" => Some("provide_positive_value"),
        _ => None,
    };
    for (key, value) in [
        ("cugraph_operation", Some(function_name.as_str())),
        ("function_name", Some(&function_name)),
        ("relation_role", Some(relation_role)),
        ("field", Some(field)),
        ("reason", Some(reason)),
        ("remedy", Some(remedy)),
        ("remedy_code", remedy_code),
    ] {
        assert_eq!(typed.fact_value(key), value, "{function} {key}: {typed:?}");
    }
    assert_message_fits_the_status(typed);
    let client = failure.client_message();
    let problem = format!("{function_name}: the {relation_role} relation has {rule}");
    for part in [problem, format!("(field '{field}')")] {
        assert!(client.contains(&part), "{client}");
    }
}

/// The vertex type of the catalog, of `gpu_validate_call`, of the planned SQL
/// and of the Arrow result agree for all-`Int32` edges and for edges whose edge
/// ID alone is `Int64`.
async fn cugraph_sql_gpu_vertex_type_agrees_with_the_catalog() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    for (table, wide_id, expected) in [("narrow", false, DataType::Int32), ("wide_id", true, DataType::Int64)] {
        let ids: ArrayRef = if wide_id {
            Arc::new(Int64Array::from(vec![10, 11, 5_000_000_000]))
        } else {
            Arc::new(Int32Array::from(vec![10, 11, 12]))
        };
        let batch = RecordBatch::try_from_iter([
            ("src", Arc::new(Int32Array::from(vec![0, 1, 2])) as ArrayRef),
            ("dst", Arc::new(Int32Array::from(vec![1, 2, 0])) as ArrayRef),
            ("edge_id", ids),
        ])
        .unwrap();
        ctx.register_table(table, Arc::new(MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap())).unwrap();

        for (function, options) in [
            ("cugraph_pagerank", serde_json::json!({})),
            ("cugraph_bfs", serde_json::json!({"source_vertex": 0})),
            ("cugraph_sssp", serde_json::json!({"source_vertex": 0})),
        ] {
            let described = format!("SELECT result_schemas_json FROM gpu_describe_function('{function}')");
            let batches = ctx.sql(&described).await.unwrap().collect().await.unwrap();
            let schemas = json_value(string_value(single_batch(&batches), 0, 0));
            let default_schema = schemas["default_schema"].as_str().unwrap();
            let advertised = schemas["schemas"][default_schema]["fields"][0]["data_type"].as_str().unwrap();
            assert!(advertised.split('|').any(|name| name == expected.to_string()), "{function}: {advertised}");

            let validated = validate(&ctx, function, table, options.clone()).await;
            assert!(bool_value(&validated, 0, 0), "{function}: {}", string_value(&validated, 2, 0));
            let output = json_value(string_value(&validated, 6, 0));
            assert_eq!(output["fields"][0]["data_type"], expected.to_string(), "{function} on {table}");

            let source = if options.get("source_vertex").is_some() { ", source_vertex => 0" } else { "" };
            let sql = format!("SELECT * FROM {function}(edges => (SELECT * FROM {table}){source})");
            let call = ctx.sql(&sql).await.unwrap();
            assert_eq!(call.schema().field(0).data_type(), &expected, "{sql}");
            let batches = call.collect().await.expect(&sql);
            assert_eq!(single_batch(&batches).column(0).data_type(), &expected, "{sql}");
            assert_eq!(single_batch(&batches).num_rows(), 3, "{sql}");
        }
    }
}

async fn cugraph_sql_gpu_bfs_include_edges_predicate_executes_end_to_end() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_allowed_bfs_edges(&ctx, "allowed_edges");

    let df = ctx
        .sql(
            "SELECT vertex, distance, predecessor \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertex => 0, \
                  construction_policy => 'raw_libcugraph', \
                  include_edges => (SELECT allowed_src AS src, allowed_dst AS dst FROM allowed_edges))",
        )
        .await
        .unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
    let batch = single_batch(&batches);
    assert_eq!(bfs_distance_for(batch, 0), Some(0));
    assert_eq!(bfs_distance_for(batch, 2), Some(1));
    assert_eq!(bfs_distance_for(batch, 3), Some(2));
    assert_eq!(bfs_distance_for(batch, 1), None);
    let metrics = NativeDataFusionExecutionMetrics::from_metrics(&plan_metrics_recursive(plan.as_ref()));
    assert_eq!(metrics.graph_runtime_rows.len(), 1);
}

async fn cugraph_sql_gpu_camel_case_side_inputs_execute_every_shared_relation_shape() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let register = |table_name: &str, fields: Vec<Field>, columns: Vec<ArrayRef>| {
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
        ctx.register_table(table_name, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    };
    register(
        "camelEdges",
        vec![
            Field::new("edgeSrc", DataType::Int64, false),
            Field::new("edgeDst", DataType::Int64, false),
            Field::new("edgeWeight", DataType::Float64, false),
            Field::new("edgeKey", DataType::Int64, false),
        ],
        vec![
            Arc::new(Int64Array::from(vec![0_i64, 0, 1, 2])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1_i64, 2, 2, 0])) as ArrayRef,
            Arc::new(Float64Array::from(vec![1.0_f64, 1.0, 1.0, 1.0])) as ArrayRef,
            Arc::new(Int64Array::from(vec![10_i64, 11, 12, 13])) as ArrayRef,
        ],
    );
    register(
        "camelSources",
        vec![Field::new("sourceVertex", DataType::Int64, false)],
        vec![Arc::new(Int64Array::from(vec![0_i64])) as ArrayRef],
    );
    register(
        "camelIncluded",
        vec![Field::new("includeVertex", DataType::Int64, false)],
        vec![Arc::new(Int64Array::from(vec![0_i64, 1, 2])) as ArrayRef],
    );
    register(
        "camelExcluded",
        vec![Field::new("excludeVertex", DataType::Int64, false)],
        vec![Arc::new(Int64Array::from(vec![2_i64])) as ArrayRef],
    );
    register(
        "camelTargets",
        vec![Field::new("targetVertex", DataType::Int64, false)],
        vec![Arc::new(Int64Array::from(vec![2_i64])) as ArrayRef],
    );
    register(
        "camelAllowedEdges",
        vec![
            Field::new("edgeSource", DataType::Int64, false),
            Field::new("edgeDestination", DataType::Int64, false),
            Field::new("edgeId", DataType::Int64, false),
        ],
        vec![
            Arc::new(Int64Array::from(vec![0_i64, 0, 1, 2])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1_i64, 2, 2, 0])) as ArrayRef,
            Arc::new(Int64Array::from(vec![10_i64, 11, 12, 13])) as ArrayRef,
        ],
    );
    register(
        "camelSeeds",
        vec![Field::new("seedVertex", DataType::Int64, false), Field::new("seedValue", DataType::Float64, false)],
        vec![
            Arc::new(Int64Array::from(vec![0_i64])) as ArrayRef,
            Arc::new(Float64Array::from(vec![1.0_f64])) as ArrayRef,
        ],
    );
    register(
        "camelPairs",
        vec![Field::new("pairLeft", DataType::Int64, false), Field::new("pairRight", DataType::Int64, false)],
        vec![Arc::new(Int64Array::from(vec![0_i64])) as ArrayRef, Arc::new(Int64Array::from(vec![1_i64])) as ArrayRef],
    );

    let cases = [
        (
            "source_vertices",
            "SELECT * FROM cugraph_bfs(\
             edges => (SELECT \"edgeSrc\" AS src, \"edgeDst\" AS dst FROM camelEdges), \
             sources => (SELECT \"sourceVertex\" AS vertex FROM camelSources))",
        ),
        (
            "include_vertices",
            "SELECT * FROM cugraph_bfs(\
             edges => (SELECT \"edgeSrc\" AS src, \"edgeDst\" AS dst FROM camelEdges), source_vertex => 0, \
             include_vertices => (SELECT \"includeVertex\" AS vertex FROM camelIncluded))",
        ),
        (
            "exclude_vertices",
            "SELECT * FROM cugraph_bfs(\
             edges => (SELECT \"edgeSrc\" AS src, \"edgeDst\" AS dst FROM camelEdges), source_vertex => 0, \
             exclude_vertices => (SELECT \"excludeVertex\" AS vertex FROM camelExcluded))",
        ),
        (
            "target_vertices",
            "SELECT * FROM cugraph_bfs(\
             edges => (SELECT \"edgeSrc\" AS src, \"edgeDst\" AS dst FROM camelEdges), source_vertex => 0, output_mode => 'path', \
             target_vertices => (SELECT \"targetVertex\" AS vertex FROM camelTargets))",
        ),
        (
            "include_edges",
            "SELECT * FROM cugraph_bfs(\
             edges => (SELECT \"edgeSrc\" AS src, \"edgeDst\" AS dst, \"edgeKey\" AS edge_id FROM camelEdges), source_vertex => 0, \
             include_edges => (SELECT \"edgeSource\" AS src, \"edgeDestination\" AS dst, \"edgeId\" AS edge_id FROM camelAllowedEdges))",
        ),
        (
            "personalization",
            "SELECT * FROM cugraph_personalized_pagerank(\
             edges => (SELECT \"edgeSrc\" AS src, \"edgeDst\" AS dst, \"edgeWeight\" AS weight FROM camelEdges), \
             personalization => (SELECT \"seedVertex\" AS vertex, \"seedValue\" AS value FROM camelSeeds))",
        ),
        (
            "vertex_pairs",
            "SELECT * FROM cugraph_jaccard(\
             edges => (SELECT \"edgeSrc\" AS src, \"edgeDst\" AS dst, \"edgeWeight\" AS weight FROM camelEdges), \
             duplicate_edges => 'last', vertex_pairs => (SELECT \"pairLeft\" AS first, \"pairRight\" AS second FROM camelPairs))",
        ),
    ];
    for (role, sql) in cases {
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap_or_else(|error| panic!("{role}: {error:?}"));
        assert!(batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0, "{role} returned no rows");
    }
}

async fn cugraph_sql_gpu_bfs_numeric_source_list_executes_multi_source() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_disconnected_bfs_edges(&ctx, "raw_edges");

    let batches = ctx
        .sql(
            "SELECT vertex, distance, reachable \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertices => [0, 10], \
                  construction_policy => 'raw_libcugraph', output_mode => 'vertices')",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = single_batch(&batches);
    assert_eq!(bfs_distance_for(batch, 0), Some(0));
    assert_eq!(bfs_distance_for(batch, 2), Some(1));
    assert_eq!(bfs_distance_for(batch, 3), Some(2));
    assert_eq!(bfs_distance_for(batch, 10), Some(0));
    assert_eq!(bfs_distance_for(batch, 11), Some(1));
}

async fn cugraph_sql_gpu_bfs_utf8_source_list_executes_multi_source() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_disconnected_string_bfs_edges(&ctx, "raw_edges");

    let batches = ctx
        .sql(
            "SELECT vertex, distance, predecessor, reachable \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertices => ['a', 'x'], \
                  construction_policy => 'raw_libcugraph', output_mode => 'vertices')",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = single_batch(&batches);
    assert_eq!(string_bfs_distance_for(batch, "a"), Some(0));
    assert_eq!(string_bfs_distance_for(batch, "b"), Some(1));
    assert_eq!(string_bfs_distance_for(batch, "c"), Some(2));
    assert_eq!(string_bfs_distance_for(batch, "x"), Some(0));
    assert_eq!(string_bfs_distance_for(batch, "y"), Some(1));
    assert_eq!(string_bfs_predecessor_for(batch, "c"), Some("b".to_string()));
    assert_eq!(string_bfs_predecessor_for(batch, "y"), Some("x".to_string()));
}

async fn cugraph_sql_bfs_path_ordering_satisfies_strict_final_plan_without_sort_exec() {
    let dir = unique_temp_dir("algeon-datafusion-cugraph-bfs-path-metadata");
    let metadata_path = dir.join("metadata.parquet");
    let (backend, ctx) = default_backend_cugraph_sql_context();
    let vertices = [
        "bd2f79216e59522ab2ce48a860bcbfdf",
        "9c369bda5e2752df7dda44ad8bffd4209afa2324",
        "0506fd4818344024781bd1ccd573e9cf1f0f9dd8",
        "80010341c28f2c670107a85423d7108b",
        "78e4713e48a0fad2bec00cb8ace0a7481568b54a",
        "1563260218f042627fff19494703c405613aa573",
        "f24db1a10764c275d5cd2e3ab17bca31",
    ];
    let edge_schema =
        Arc::new(Schema::new(vec![Field::new("src", DataType::Utf8, false), Field::new("dst", DataType::Utf8, false)]));
    let edge_batch = RecordBatch::try_new(
        Arc::clone(&edge_schema),
        vec![
            Arc::new(StringArray::from(vertices[..6].to_vec())) as ArrayRef,
            Arc::new(StringArray::from(vertices[1..].to_vec())) as ArrayRef,
        ],
    )
    .unwrap();
    ctx.register_table("raw_edges", Arc::new(MemTable::try_new(edge_schema, vec![vec![edge_batch]]).unwrap())).unwrap();
    register_string_vertex_memtable(&ctx, "targets", "vertex_id", &vertices[6..]);
    let metadata_schema = Arc::new(Schema::new(vec![
        Field::new("vertex", DataType::Utf8, false),
        Field::new("label", DataType::Utf8, false),
    ]));
    let metadata_batch = RecordBatch::try_new(
        Arc::clone(&metadata_schema),
        vec![
            Arc::new(StringArray::from(vertices.to_vec())) as ArrayRef,
            Arc::new(StringArray::from((0..vertices.len()).map(|index| format!("node-{index}")).collect::<Vec<_>>()))
                as ArrayRef,
        ],
    )
    .unwrap();
    let mut writer = ArrowWriter::try_new(fs::File::create(&metadata_path).unwrap(), metadata_schema, None).unwrap();
    writer.write(&metadata_batch).unwrap();
    writer.close().unwrap();
    ctx.register_parquet("path_metadata", metadata_path.to_str().unwrap(), ParquetReadOptions::default())
        .await
        .unwrap();

    let plan = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertex => 'bd2f79216e59522ab2ce48a860bcbfdf',\
                  construction_policy => 'raw_libcugraph', depth_limit => 6, output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets)) \
             ORDER BY path_index",
        )
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();

    assert!(find_cugraph_algo_exec(plan.as_ref()).is_some());
    assert!(!plan_contains_named_node(plan.as_ref(), "SortExec"));
    let reject_rule = AlgeonNativePhysicalOptimizerRule::new(
        backend.optimizer_config().clone().with_execution_mode(GpuExecutionMode::NativeRequired),
    );
    reject_rule
        .optimize(Arc::clone(&plan), &ConfigOptions::default())
        .expect("path_index ordering must satisfy NoDataFusionCpu without a DataFusion sort");
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
    let batch = single_batch(&batches);
    assert_eq!(int64_column(batch, 0), (0_i64..=6).collect::<Vec<_>>());
    let path = batch.column(3).as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!((0..batch.num_rows()).map(|row| path.value(row)).collect::<Vec<_>>(), vertices);

    let joined = ctx
        .sql(
            "WITH path AS (\
                 SELECT path_index, source, target, vertex, distance \
                 FROM cugraph_bfs(\
                      edges => (SELECT src, dst FROM raw_edges), source_vertex => 'bd2f79216e59522ab2ce48a860bcbfdf',\
                      construction_policy => 'raw_libcugraph', depth_limit => 6, output_mode => 'path',\
                      target_vertices => (SELECT vertex_id AS vertex FROM targets))\
             ) \
             SELECT path.vertex, metadata.label \
             FROM path LEFT JOIN path_metadata metadata ON path.vertex = metadata.vertex",
        )
        .await
        .unwrap();
    let joined_plan = joined.create_physical_plan().await.unwrap();
    assert_eq!(classify_final_plan(joined_plan.as_ref()), FinalPlanDisposition::Native);
    assert!(find_composed_exec(joined_plan.as_ref()).is_some(), "BFS path join must form one composed GPU island");
    let joined_batches = collect(joined_plan, ctx.task_ctx()).await.unwrap();
    let joined = single_batch(&joined_batches);
    assert_eq!(joined.num_rows(), 7);
    let labels = joined.column(1);
    let mut labels = match labels.data_type() {
        DataType::Utf8 => labels
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap()
            .iter()
            .map(|value| value.unwrap().to_string())
            .collect::<Vec<_>>(),
        DataType::LargeUtf8 => labels
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .unwrap()
            .iter()
            .map(|value| value.unwrap().to_string())
            .collect::<Vec<_>>(),
        DataType::Utf8View => labels
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap()
            .iter()
            .map(|value| value.unwrap().to_string())
            .collect::<Vec<_>>(),
        data_type => panic!("unexpected label type: {data_type}"),
    };
    labels.sort_unstable();
    assert_eq!(labels, (0..7).map(|index| format!("node-{index}")).collect::<Vec<_>>());

    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_sql_gpu_bfs_vertices_normalize_each_domain_and_depth_zero() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    for (index, input_type) in
        [DataType::Int32, DataType::Int64, DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View]
            .into_iter()
            .enumerate()
    {
        let table = format!("nullable_bfs_edges_{index}");
        let schema = Arc::new(Schema::new(vec![
            Field::new("src", input_type.clone(), false),
            Field::new("dst", input_type.clone(), false),
        ]));
        let column = |values: &[i64]| -> ArrayRef {
            match input_type {
                DataType::Int32 => {
                    Arc::new(Int32Array::from(values.iter().map(|value| *value as i32).collect::<Vec<_>>()))
                },
                DataType::Int64 => Arc::new(Int64Array::from(values.to_vec())),
                DataType::Utf8 => Arc::new(StringArray::from(
                    values.iter().map(|value| ((b'a' + *value as u8) as char).to_string()).collect::<Vec<_>>(),
                )),
                DataType::LargeUtf8 => Arc::new(LargeStringArray::from(
                    values.iter().map(|value| ((b'a' + *value as u8) as char).to_string()).collect::<Vec<_>>(),
                )),
                DataType::Utf8View => Arc::new(StringViewArray::from(
                    values.iter().map(|value| ((b'a' + *value as u8) as char).to_string()).collect::<Vec<_>>(),
                )),
                _ => unreachable!(),
            }
        };
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![column(&[0, 1, 2, 4]), column(&[1, 2, 3, 5])]).unwrap();
        ctx.register_table(&table, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
        let (source, output_type) = match input_type {
            DataType::Int32 | DataType::Int64 => ("0", input_type),
            _ => ("'a'", DataType::Utf8),
        };
        let expected_schema = Schema::new(vec![
            Field::new("vertex", output_type.clone(), false),
            Field::new("distance", DataType::Int64, true),
            Field::new("predecessor", output_type, true),
            Field::new("reachable", DataType::Boolean, false),
        ]);
        let identity = |array: &dyn Array, row: usize| -> i64 {
            match array.data_type() {
                DataType::Int32 => i64::from(array.as_any().downcast_ref::<Int32Array>().unwrap().value(row)),
                DataType::Int64 => array.as_any().downcast_ref::<Int64Array>().unwrap().value(row),
                DataType::Utf8 => {
                    i64::from(array.as_any().downcast_ref::<StringArray>().unwrap().value(row).as_bytes()[0] - b'a')
                },
                other => panic!("unexpected BFS vertex type {other:?}"),
            }
        };
        for depth in [0, 2, 3] {
            for mode in ["", ", output_mode => 'vertices'"] {
                let sql = format!(
                    "SELECT * FROM cugraph_bfs(edges => (SELECT src, dst FROM {table}), source_vertex => {source}, depth_limit => {depth}{mode}) ORDER BY vertex"
                );
                let df = ctx.sql(&sql).await.unwrap();
                assert_eq!(df.schema().inner().as_ref(), &expected_schema);
                let batches = df.collect().await.unwrap();
                let mut observed = Vec::new();
                for batch in &batches {
                    assert_eq!(batch.schema().as_ref(), &expected_schema);
                    let distances = batch.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
                    let predecessors = batch.column(2);
                    let reachable = batch.column(3).as_any().downcast_ref::<BooleanArray>().unwrap();
                    for row in 0..batch.num_rows() {
                        let vertex = identity(batch.column(0).as_ref(), row);
                        let distance = (!distances.is_null(row)).then(|| distances.value(row));
                        let predecessor = (!predecessors.is_null(row)).then(|| identity(predecessors.as_ref(), row));
                        assert_eq!(reachable.value(row), distance.is_some(), "{sql}: vertex {vertex}");
                        observed.push((vertex, distance, predecessor, reachable.value(row)));
                    }
                }
                let expected = (0..6)
                    .map(|vertex| {
                        let reached = vertex <= depth && vertex <= 3;
                        (vertex, reached.then_some(vertex), (reached && vertex > 0).then_some(vertex - 1), reached)
                    })
                    .collect::<Vec<_>>();
                assert_eq!(observed, expected, "{sql}");
            }
        }
        let empty = ctx
            .sql(&format!(
                "SELECT * FROM cugraph_bfs(edges => (SELECT src, dst FROM {table}), source_vertex => {source}) LIMIT 0"
            ))
            .await
            .unwrap();
        assert_eq!(empty.schema().inner().as_ref(), &expected_schema);
        assert_eq!(empty.collect().await.unwrap().iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    }
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_sql_gpu_bfs_target_join_retains_distant_unreached_and_absent_targets() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_disconnected_bfs_edges(&ctx, "target_join_edges");
    register_i64_vertex_values(&ctx, "distance_targets", "vertex", vec![2, 3, 11, 99]);
    let joined = "WITH bfs AS (SELECT vertex, distance FROM cugraph_bfs(edges => (SELECT src, dst FROM target_join_edges), source_vertex => 0, depth_limit => 2)) \
         SELECT t.vertex AS target, b.distance, b.distance IS NOT NULL AS reachable \
         FROM distance_targets t LEFT JOIN bfs b ON b.vertex = t.vertex";
    let batches = ctx.sql(&format!("{joined} ORDER BY target")).await.unwrap().collect().await.unwrap();
    let batch = single_batch(&batches);
    assert_eq!(int64_column(batch, 0), vec![2, 3, 11, 99]);
    let distances = batch.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(distances.iter().collect::<Vec<_>>(), vec![Some(1), Some(2), None, None]);
    let reachable = batch.column(2).as_any().downcast_ref::<BooleanArray>().unwrap();
    assert_eq!(reachable.iter().collect::<Vec<_>>(), vec![Some(true), Some(true), Some(false), Some(false)]);
    let summary = ctx
        .sql(&format!(
            "SELECT COUNT(distance) > 0 AS target_found, MIN(distance) AS nearest_distance FROM ({joined}) hits"
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let summary = single_batch(&summary);
    assert!(bool_value(summary, 0, 0));
    assert_eq!(int64_column(summary, 1), vec![1]);
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_sql_gpu_bfs_path_depth_zero_returns_the_source_target_vertex() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_i64_vertex_values(&ctx, "targets", "vertex_id", vec![0]);

    let batches = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertex => 0,\
                  construction_policy => 'raw_libcugraph', depth_limit => 0, output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = single_batch(&batches);
    for column in 0..5 {
        assert_eq!(int64_column(batch, column), vec![0]);
    }
}

/// `depth_limit` is the number of hops to expand: 0 reaches only the source,
/// absent is unlimited, and a limit beyond what the Int32 vertex type can index
/// behaves as unlimited instead of wrapping to a negative limit.
async fn cugraph_sql_gpu_bfs_depth_limit_counts_hops_and_clamps_to_the_vertex_type() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_legacy_edges(&ctx, "hop_edges", &DataType::Int32);
    let everything = (0..=5).collect::<Vec<_>>();

    for (depth_limit, reached) in [
        (Some(0_i64), vec![0]),
        (Some(1), vec![0, 1, 2]),
        (Some(2), vec![0, 1, 2, 3]),
        (Some(LEGACY_INT64_OFFSET), everything.clone()),
        (None, everything.clone()),
    ] {
        let depth = depth_limit.map(|limit| format!(", depth_limit => {limit}")).unwrap_or_default();
        let batches = ctx
            .sql(&format!(
                "SELECT vertex, reachable FROM cugraph_bfs(\
                 edges => (SELECT src, dst FROM hop_edges), source_vertex => 0, output_mode => 'vertices'{depth})"
            ))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let mut actual = Vec::new();
        for batch in &batches {
            let vertices = batch.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
            let reachable = batch.column(1).as_any().downcast_ref::<BooleanArray>().unwrap();
            actual.extend((0..batch.num_rows()).filter(|row| reachable.value(*row)).map(|row| vertices.value(row)));
        }
        actual.sort_unstable();
        assert_eq!(actual, reached, "depth {depth_limit:?}");
    }
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_sql_gpu_bfs_path_output_treats_an_oversized_depth_limit_as_unlimited() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_i64_vertex_values(&ctx, "targets", "vertex_id", vec![3]);

    let batches = ctx
        .sql(&format!(
            "SELECT path_index, vertex FROM cugraph_bfs(\
             edges => (SELECT src, dst FROM raw_edges), source_vertex => 0,\
             construction_policy => 'raw_libcugraph', depth_limit => {i64_max}, output_mode => 'path',\
             target_vertices => (SELECT vertex_id AS vertex FROM targets)) ORDER BY path_index",
            i64_max = i64::MAX,
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = single_batch(&batches);
    assert_eq!(int64_column(batch, 0), vec![0, 1, 2]);
    assert_eq!(int64_column(batch, 1)[0], 0);
    assert_eq!(int64_column(batch, 1)[2], 3);
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_sql_gpu_bfs_source_table_combines_with_target_path() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_disconnected_bfs_edges(&ctx, "raw_edges");
    register_i64_vertex_values(&ctx, "bfs_sources", "vertex_id", vec![0, 10]);
    register_i64_vertex_values(&ctx, "targets", "vertex_id", vec![3]);

    let batches = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges),\
                  sources => (SELECT vertex_id AS vertex FROM bfs_sources), output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets)) \
             ORDER BY path_index",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = single_batch(&batches);
    assert_eq!(int64_column(batch, 0), vec![0, 1, 2]);
    assert_eq!(int64_column(batch, 1), vec![0, 0, 0]);
    assert_eq!(int64_column(batch, 2), vec![3, 3, 3]);
    assert_eq!(int64_column(batch, 3), vec![0, 2, 3]);
    assert_eq!(int64_column(batch, 4), vec![0, 1, 2]);
}

async fn cugraph_sql_gpu_bfs_path_absent_source_returns_empty_batch() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_i64_vertex_values(&ctx, "bfs_sources", "vertex_id", vec![99]);
    register_i64_vertex_values(&ctx, "targets", "vertex_id", vec![3]);

    let batches = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges),\
                  sources => (SELECT vertex_id AS vertex FROM bfs_sources), output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    drop_session_context_on_blocking_thread(ctx).await;
    assert_empty_i64_path_batch(single_batch(&batches));
}

async fn cugraph_sql_gpu_bfs_path_empty_source_table_returns_empty_batch() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_i64_vertex_values(&ctx, "bfs_sources", "vertex_id", Vec::new());
    register_i64_vertex_values(&ctx, "targets", "vertex_id", vec![3]);

    let batches = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges),\
                  sources => (SELECT vertex_id AS vertex FROM bfs_sources), output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    drop_session_context_on_blocking_thread(ctx).await;
    assert_empty_i64_path_batch(single_batch(&batches));
}

async fn cugraph_sql_gpu_bfs_path_empty_source_with_bad_include_vertices_is_rejected() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_i64_vertex_values(&ctx, "bfs_sources", "vertex_id", Vec::new());
    register_i64_vertex_values(&ctx, "targets", "vertex_id", vec![3]);
    register_i64_vertex_values(&ctx, "included", "vertex_id", vec![123]);

    let error = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges),\
                  sources => (SELECT vertex_id AS vertex FROM bfs_sources), output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets),\
                  include_vertices => (SELECT vertex_id AS vertex FROM included))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    drop_session_context_on_blocking_thread(ctx).await;
    let algeon = typed_algeon_error(&error);
    assert_eq!(algeon.fact_value("reason"), Some("predicate_vertices_absent"));
    assert_eq!(algeon.fact_value("predicate_role"), Some("include_vertices"));
    let native_message =
        algeon.fact_value("native_message").expect("native diagnostic must be preserved as a typed fact");
    assert!(!native_message.contains("Found invalid vertex"));
}

async fn cugraph_sql_gpu_bfs_path_absent_source_with_bad_include_vertices_is_rejected() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_i64_vertex_values(&ctx, "bfs_sources", "vertex_id", vec![99]);
    register_i64_vertex_values(&ctx, "targets", "vertex_id", vec![3]);
    register_i64_vertex_values(&ctx, "included", "vertex_id", vec![123]);

    let error = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges),\
                  sources => (SELECT vertex_id AS vertex FROM bfs_sources), output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets),\
                  include_vertices => (SELECT vertex_id AS vertex FROM included))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    drop_session_context_on_blocking_thread(ctx).await;
    let algeon = typed_algeon_error(&error);
    assert_eq!(algeon.fact_value("reason"), Some("predicate_vertices_absent"));
    assert_eq!(algeon.fact_value("predicate_role"), Some("include_vertices"));
    let native_message =
        algeon.fact_value("native_message").expect("native diagnostic must be preserved as a typed fact");
    assert!(!native_message.contains("Found invalid vertex"));
}

async fn cugraph_sql_gpu_bfs_path_partial_absent_sources_are_rejected() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_i64_vertex_values(&ctx, "bfs_sources", "vertex_id", vec![0, 99]);
    register_i64_vertex_values(&ctx, "targets", "vertex_id", vec![3]);

    let error = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges),\
                  sources => (SELECT vertex_id AS vertex FROM bfs_sources), output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    drop_session_context_on_blocking_thread(ctx).await;
    let algeon = typed_algeon_error(&error);
    assert_eq!(algeon.fact_value("reason"), Some("partial_source_vertices_absent"));
    assert_eq!(algeon.fact_value("predicate_role"), Some("source_vertices"));
    let native_message =
        algeon.fact_value("native_message").expect("native diagnostic must be preserved as a typed fact");
    assert!(!native_message.contains("Found invalid vertex"));
}

async fn cugraph_sql_gpu_absent_traversal_sources_reach_the_client_as_invalid_input() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");

    for (sql, native_reason) in [
        (
            "SELECT vertex FROM cugraph_sssp(edges => (SELECT src, dst FROM raw_edges), source_vertex => 99)",
            "SSSP source vertex is not in the graph",
        ),
        (
            "SELECT vertex FROM cugraph_sssp(edges => (SELECT src, dst FROM raw_edges), source_vertex => -5)",
            "the SSSP source vertex is negative; SSSP requires a non-negative vertex id",
        ),
        (
            "SELECT vertex FROM cugraph_bfs(edges => (SELECT src, dst FROM raw_edges), source_vertex => 99)",
            "BFS sources contain a vertex that is not in the graph",
        ),
    ] {
        let error = ctx.sql(sql).await.unwrap().collect().await.unwrap_err();
        let algeon = typed_algeon_error(&error);
        assert_eq!(algeon.code(), ErrorCode::RapidsInvalidInput, "{sql}");
        assert_eq!(algeon.fact_value("rapids_library"), Some("cugraph"), "{sql}");
        let native_message = algeon.fact_value("native_message").expect("native message fact");
        assert!(native_message.ends_with(native_reason), "{sql}: {native_message}");
        // The client status of an invalid-input error carries the adapter message verbatim.
        assert!(algeon.message().contains(native_reason), "{sql}: {}", algeon.message());
    }
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_sql_gpu_bfs_path_unreached_targets_are_empty_and_cardinality_is_required() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_disconnected_bfs_edges(&ctx, "path_edges");
    register_i64_vertex_values(&ctx, "bfs_sources", "vertex_id", vec![0]);
    for (index, target, depth) in [(0, 99, 2), (1, 11, 2), (2, 3, 1)] {
        let table = format!("unreached_target_{index}");
        register_i64_vertex_values(&ctx, &table, "vertex_id", vec![target]);
        let batches = ctx
            .sql(&format!(
                "SELECT * FROM cugraph_bfs(edges => (SELECT src, dst FROM path_edges), \
             sources => (SELECT vertex_id AS vertex FROM bfs_sources), output_mode => 'path', \
             target_vertices => (SELECT vertex_id AS vertex FROM {table}), depth_limit => {depth})"
            ))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_empty_i64_path_batch(single_batch(&batches));
    }
    for (table, targets) in [("no_targets", vec![]), ("multiple_targets", vec![2, 3])] {
        register_i64_vertex_values(&ctx, table, "vertex_id", targets.clone());
        let error = ctx
            .sql(&format!(
                "SELECT * FROM cugraph_bfs(edges => (SELECT src, dst FROM path_edges), source_vertex => 0, \
             output_mode => 'path', target_vertices => (SELECT vertex_id AS vertex FROM {table}))"
            ))
            .await
            .unwrap()
            .collect()
            .await
            .expect_err("path requires exactly one target row");
        assert!(error.to_string().contains("exactly one target vertex"), "{error}");
        let target_rows = targets.len().to_string();
        assert_eq!(typed_algeon_error(&error).fact_value("target_rows"), Some(target_rows.as_str()));
    }
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_sql_gpu_bfs_path_empty_edge_source_returns_empty_batch() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_empty_directed_bfs_edges(&ctx, "raw_edges");
    register_i64_vertex_values(&ctx, "bfs_sources", "vertex_id", vec![0]);
    register_i64_vertex_values(&ctx, "targets", "vertex_id", vec![3]);

    let batches = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges),\
                  sources => (SELECT vertex_id AS vertex FROM bfs_sources), output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    drop_session_context_on_blocking_thread(ctx).await;
    assert_empty_i64_path_batch(single_batch(&batches));
}

async fn cugraph_sql_gpu_bfs_path_empty_edge_source_with_bad_include_vertices_is_rejected() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_empty_directed_bfs_edges(&ctx, "raw_edges");
    register_i64_vertex_values(&ctx, "bfs_sources", "vertex_id", vec![0]);
    register_i64_vertex_values(&ctx, "targets", "vertex_id", vec![3]);
    register_i64_vertex_values(&ctx, "included", "vertex_id", vec![123]);

    let error = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges),\
                  sources => (SELECT vertex_id AS vertex FROM bfs_sources), output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets),\
                  include_vertices => (SELECT vertex_id AS vertex FROM included))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    drop_session_context_on_blocking_thread(ctx).await;
    let algeon = typed_algeon_error(&error);
    assert_eq!(algeon.fact_value("reason"), Some("predicate_vertices_absent"));
    assert_eq!(algeon.fact_value("predicate_role"), Some("include_vertices"));
    let native_message =
        algeon.fact_value("native_message").expect("native diagnostic must be preserved as a typed fact");
    assert!(!native_message.contains("Found invalid vertex"));
}

async fn cugraph_sql_gpu_m1_string_algorithms_preserve_numeric_vertex_identity_coverage() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_mixed_string_algorithm_parity_edges(&ctx, "string_edges", "numeric_edges");

    let cases = [
        ("louvain", "SELECT vertex FROM cugraph_louvain(edges => (SELECT src, dst FROM {table}))"),
        ("eigenvector", "SELECT vertex FROM cugraph_eigenvector_centrality(edges => (SELECT src, dst FROM {table}))"),
        ("katz", "SELECT vertex FROM cugraph_katz_centrality(edges => (SELECT src, dst FROM {table}))"),
        ("hits", "SELECT vertex FROM cugraph_hits(edges => (SELECT src, dst FROM {table}))"),
        ("degrees", "SELECT vertex FROM cugraph_degrees_all(edges => (SELECT src, dst FROM {table}))"),
        ("in-degrees", "SELECT vertex FROM cugraph_in_degrees_all(edges => (SELECT src, dst FROM {table}))"),
        ("out-degrees", "SELECT vertex FROM cugraph_out_degrees_all(edges => (SELECT src, dst FROM {table}))"),
        (
            "weak components",
            "SELECT vertex FROM cugraph_weakly_connected_components(edges => (SELECT src, dst FROM {table}))",
        ),
        (
            "strong components",
            "SELECT vertex FROM cugraph_strongly_connected_components(edges => (SELECT src, dst FROM {table}))",
        ),
        ("triangle count", "SELECT vertex FROM cugraph_triangle_count_all(edges => (SELECT src, dst FROM {table}))"),
        ("core number", "SELECT vertex FROM cugraph_core_number(edges => (SELECT src, dst FROM {table}))"),
        ("leiden", "SELECT vertex FROM cugraph_leiden(edges => (SELECT src, dst FROM {table}))"),
        ("ecg", "SELECT vertex FROM cugraph_ecg(edges => (SELECT src, dst FROM {table}))"),
        (
            "force atlas 2",
            "SELECT vertex FROM cugraph_force_atlas2(edges => (SELECT src, dst FROM {table}), max_iterations => 5, seed => 42)",
        ),
    ];

    for (label, template) in cases {
        let string_rows = identity_rows(&ctx, &template.replace("{table}", "string_edges"), 1).await;
        let numeric_rows = identity_rows(&ctx, &template.replace("{table}", "numeric_edges"), 1).await;
        assert_eq!(string_rows, numeric_rows, "{label} logical string vertex coverage");
        assert_eq!(string_rows, vec![vec![1], vec![2], vec![3], vec![4]], "{label} vertex set");
    }
    drop_session_context_on_blocking_thread(ctx).await;
}

/// Two weighted triangles (vertices 0..=2 and 3..=5) joined by one edge.
/// Weights are distinct, so the minimum spanning tree is unique. libcugraph's
/// spectral clustering splits only some clique pairs cleanly (a pair of
/// triangles is one), which keeps the expected partition unambiguous.
fn legacy_edges() -> Vec<(i64, i64, f64)> {
    let mut edges = Vec::new();
    for first in [0_i64, 3] {
        for src in first..first + 3 {
            for dst in src + 1..first + 3 {
                edges.push((src, dst, 1.0 + edges.len() as f64 * 0.5));
            }
        }
    }
    edges.push((2, 3, 1000.0));
    edges
}
const LEGACY_INT64_OFFSET: i64 = 1 << 40;

fn register_legacy_edges(ctx: &SessionContext, table_name: &str, vertex_type: &DataType) {
    let edges = legacy_edges();
    let column = |select: fn(&(i64, i64, f64)) -> i64| -> ArrayRef {
        let ids = edges.iter().map(select);
        match vertex_type {
            DataType::Int32 => Arc::new(Int32Array::from(ids.map(|id| id as i32).collect::<Vec<_>>())),
            DataType::Int64 => Arc::new(Int64Array::from(ids.map(|id| id + LEGACY_INT64_OFFSET).collect::<Vec<_>>())),
            DataType::Utf8 => Arc::new(StringArray::from(ids.map(|id| format!("v{id}")).collect::<Vec<_>>())),
            other => panic!("unsupported legacy test vertex type {other:?}"),
        }
    };
    let schema = Arc::new(Schema::new(vec![
        Field::new("src", vertex_type.clone(), false),
        Field::new("dst", vertex_type.clone(), false),
        Field::new("weight", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            column(|edge| edge.0),
            column(|edge| edge.1),
            Arc::new(Float64Array::from(edges.iter().map(|edge| edge.2).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    ctx.register_table(table_name, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
}

/// The Int32 vertex number behind a result value of the legacy test graph.
fn legacy_vertex_number(array: &dyn Array, row: usize) -> i64 {
    match array.data_type() {
        DataType::Int32 => i64::from(array.as_any().downcast_ref::<Int32Array>().unwrap().value(row)),
        DataType::Int64 => array.as_any().downcast_ref::<Int64Array>().unwrap().value(row) - LEGACY_INT64_OFFSET,
        DataType::Utf8 => {
            array.as_any().downcast_ref::<StringArray>().unwrap().value(row).trim_start_matches('v').parse().unwrap()
        },
        other => panic!("unexpected legacy vertex dtype {other:?}"),
    }
}

/// Rows of a legacy-algorithm result: the first `vertex_columns` columns carry
/// vertices in `vertex_type` and are mapped back to vertex numbers, the rest
/// are Int64.
async fn legacy_result_rows(
    ctx: &SessionContext,
    sql: &str,
    vertex_type: &DataType,
    vertex_columns: usize,
) -> Vec<Vec<i64>> {
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    let mut rows = Vec::new();
    for batch in &batches {
        for column in 0..vertex_columns {
            assert_eq!(batch.schema().field(column).data_type(), vertex_type, "{sql}");
        }
        for row in 0..batch.num_rows() {
            rows.push(
                (0..batch.num_columns())
                    .map(|column| {
                        let values = batch.column(column);
                        if column < vertex_columns {
                            legacy_vertex_number(values.as_ref(), row)
                        } else {
                            values.as_any().downcast_ref::<Int64Array>().unwrap().value(row)
                        }
                    })
                    .collect(),
            );
        }
    }
    rows
}

async fn cugraph_sql_gpu_legacy_int32_algorithms_accept_int64_and_string_vertices() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    let domains = [("legacy_i32", DataType::Int32), ("legacy_i64", DataType::Int64), ("legacy_utf8", DataType::Utf8)];
    for (table, vertex_type) in &domains {
        register_legacy_edges(&ctx, table, vertex_type);
    }

    let mut expected_tree = None;
    for (table, vertex_type) in &domains {
        let sql = format!(
            "SELECT src, dst FROM cugraph_minimum_spanning_tree(edges => (SELECT src, dst, weight FROM {table}))"
        );
        // The undirected graph reports each tree edge in both directions.
        let tree = legacy_result_rows(&ctx, &sql, vertex_type, 2)
            .await
            .into_iter()
            .map(|edge| (edge[0].min(edge[1]), edge[0].max(edge[1])))
            .collect::<BTreeSet<_>>();
        assert_eq!(tree.len(), 5, "{table}: a spanning tree of 6 vertices has 5 edges");
        assert!(tree.contains(&(2, 3)), "{table}: the bridge is the only connection between the triangles");
        assert_eq!(expected_tree.get_or_insert_with(|| tree.clone()), &tree, "{table}: MST edges");
    }

    let two_triangles = BTreeSet::from([BTreeSet::from([0, 1, 2]), BTreeSet::from([3, 4, 5])]);
    for (table, vertex_type) in &domains {
        let sql = format!(
            "SELECT vertex, community FROM cugraph_spectral_modularity_maximization(\
             edges => (SELECT src, dst FROM {table}), n_clusters => 2, seed => 7)"
        );
        let mut groups = BTreeMap::<i64, BTreeSet<i64>>::new();
        for row in legacy_result_rows(&ctx, &sql, vertex_type, 1).await {
            groups.entry(row[1]).or_default().insert(row[0]);
        }
        assert_eq!(groups.into_values().collect::<BTreeSet<_>>(), two_triangles, "{table}: spectral communities");
    }
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_sql_gpu_m2_string_side_inputs_and_edge_subset_match_numeric_identity_rows() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_mixed_string_algorithm_parity_edges(&ctx, "string_edges", "numeric_edges");
    register_string_algorithm_parity_side_inputs(&ctx);

    let string_ppr = "SELECT vertex FROM cugraph_personalized_pagerank(\
        edges => (SELECT src, dst FROM string_edges), \
        personalization => (SELECT vertex, value FROM string_ppr_seeds))";
    let numeric_ppr =
        string_ppr.replace("string_edges", "numeric_edges").replace("string_ppr_seeds", "numeric_ppr_seeds");
    assert_eq!(identity_rows(&ctx, string_ppr, 1).await, identity_rows(&ctx, &numeric_ppr, 1).await);

    for function in ["cugraph_jaccard", "cugraph_sorensen", "cugraph_overlap", "cugraph_cosine"] {
        let string_sql = format!(
            "SELECT first, second FROM {function}(\
             edges => (SELECT src, dst FROM string_edges), \
             vertex_pairs => (SELECT first, second FROM string_candidate_pairs))"
        );
        let numeric_sql = string_sql
            .replace("string_edges", "numeric_edges")
            .replace("string_candidate_pairs", "numeric_candidate_pairs");
        assert_eq!(
            identity_rows(&ctx, &string_sql, 2).await,
            identity_rows(&ctx, &numeric_sql, 2).await,
            "{function} candidate-pair multiplicity and identity"
        );
    }

    let string_k_core = "SELECT src, dst FROM cugraph_k_core(edges => (SELECT src, dst FROM string_edges))";
    let numeric_k_core = "SELECT src, dst FROM cugraph_k_core(edges => (SELECT src, dst FROM numeric_edges))";
    assert_eq!(identity_rows(&ctx, string_k_core, 2).await, identity_rows(&ctx, numeric_k_core, 2).await);
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_graph_outputs_feed_an_outer_graph_and_personalization_side_input_on_device() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_mixed_string_algorithm_parity_edges(&ctx, "string_edges", "numeric_edges");
    let edge_schema = Arc::new(Schema::new(vec![
        Field::new("src", DataType::Int32, false),
        Field::new("dst", DataType::Int32, false),
    ]));
    let edge_batch = RecordBatch::try_new(
        Arc::clone(&edge_schema),
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2, 2])) as ArrayRef,
            Arc::new(Int32Array::from(vec![1, 2, 0, 3])) as ArrayRef,
        ],
    )
    .unwrap();
    ctx.register_table("graph_edges_i32", Arc::new(MemTable::try_new(edge_schema, vec![vec![edge_batch]]).unwrap()))
        .unwrap();
    ctx.sql(
        "CREATE VIEW core_edges AS \
         SELECT src, dst FROM cugraph_k_core(edges => (SELECT src, dst FROM graph_edges_i32), k => 1)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let outer = ctx
        .sql("SELECT vertex, value FROM cugraph_pagerank(edges => (SELECT src, dst FROM core_edges)) ORDER BY vertex")
        .await
        .unwrap();
    assert_eq!(outer.schema().field(0).data_type(), &DataType::Int32);
    let outer_plan = outer.create_physical_plan().await.unwrap();
    assert_eq!(
        classify_final_plan(outer_plan.as_ref()),
        FinalPlanDisposition::Native,
        "{}",
        displayable(outer_plan.as_ref()).indent(false)
    );
    let outer_batches = collect(outer_plan, ctx.task_ctx()).await.unwrap();
    assert!(outer_batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0);

    ctx.sql(
        "CREATE VIEW top_seeds AS \
         SELECT vertex, value FROM cugraph_pagerank(edges => (SELECT src, dst FROM graph_edges_i32)) \
         ORDER BY value DESC, vertex LIMIT 2",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let personalized = ctx
        .sql(
            "SELECT vertex, value FROM cugraph_personalized_pagerank(\
                 edges => (SELECT src, dst FROM graph_edges_i32), \
                 personalization => (SELECT vertex, value FROM top_seeds)) \
             ORDER BY vertex",
        )
        .await
        .unwrap();
    assert_eq!(personalized.schema().field(0).data_type(), &DataType::Int32);
    let personalized_plan = personalized.create_physical_plan().await.unwrap();
    assert_eq!(
        classify_final_plan(personalized_plan.as_ref()),
        FinalPlanDisposition::Native,
        "{}",
        displayable(personalized_plan.as_ref()).indent(false)
    );
    let personalized_batches = collect(personalized_plan, ctx.task_ctx()).await.unwrap();
    assert!(personalized_batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0);

    ctx.sql(
        "CREATE VIEW string_top_seeds AS \
         SELECT vertex, value FROM cugraph_pagerank(edges => (SELECT src, dst FROM string_edges)) \
         ORDER BY value DESC, vertex LIMIT 2",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let string_personalized = ctx
        .sql(
            "SELECT vertex, value FROM cugraph_personalized_pagerank(\
                 edges => (SELECT src, dst FROM string_edges), \
                 personalization => (SELECT vertex, value FROM string_top_seeds)) \
             ORDER BY value DESC, vertex LIMIT 5",
        )
        .await
        .unwrap();
    assert_eq!(string_personalized.schema().field(0).data_type(), &DataType::Utf8);
    let string_personalized_plan = string_personalized.create_physical_plan().await.unwrap();
    assert_eq!(
        classify_final_plan(string_personalized_plan.as_ref()),
        FinalPlanDisposition::Native,
        "{}",
        displayable(string_personalized_plan.as_ref()).indent(false)
    );
    let string_personalized_batches = collect(string_personalized_plan, ctx.task_ctx()).await.unwrap();
    assert!(string_personalized_batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0);
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn graph_results_support_aggregate_provenance_union_and_global_row_number_composition() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_edge_memtable(&ctx, "ordinary_graph_edges", DataType::Int64, DataType::Int64, DataType::Float64);
    register_phase_c_top_k_edges(&ctx, "row_number_limit_edges", DataType::Float64);
    let queries = [
        (
            "aggregate",
            "SELECT COUNT(value) AS count_value, SUM(value) AS sum_value, \
                    MIN(value) AS min_value, MAX(value) AS max_value \
             FROM cugraph_pagerank(edges => (SELECT src, dst, weight FROM ordinary_graph_edges))",
        ),
        (
            "provenance union",
            "SELECT vertex, 'pagerank' AS provenance \
             FROM cugraph_pagerank(edges => (SELECT src, dst, weight FROM ordinary_graph_edges)) \
             UNION ALL \
             SELECT vertex, 'katz' AS provenance \
             FROM cugraph_katz_centrality(edges => (SELECT src, dst, weight FROM ordinary_graph_edges)) \
             ORDER BY provenance",
        ),
        (
            "global row number",
            "SELECT vertex, value, \
                    ROW_NUMBER() OVER (ORDER BY value DESC, vertex) AS row_number \
             FROM cugraph_pagerank(edges => (SELECT src, dst, weight FROM ordinary_graph_edges)) \
             ORDER BY row_number",
        ),
        (
            "global row number limit",
            "SELECT vertex, value, \
                    ROW_NUMBER() OVER (ORDER BY value DESC, vertex) AS row_number \
             FROM cugraph_pagerank(edges => (SELECT src, dst, weight FROM row_number_limit_edges)) \
             ORDER BY row_number \
             LIMIT 3",
        ),
    ];
    for (label, sql) in queries {
        let dataframe = ctx.sql(sql).await.unwrap_or_else(|error| panic!("{label} SQL must plan: {error}"));
        let plan = dataframe.create_physical_plan().await.unwrap();
        assert_eq!(
            classify_final_plan(plan.as_ref()),
            FinalPlanDisposition::Native,
            "{label}\n{}",
            displayable(plan.as_ref()).indent(false),
        );
        let batches =
            collect(plan, ctx.task_ctx()).await.unwrap_or_else(|error| panic!("{label} must execute: {error}"));
        let row_count = batches.iter().map(RecordBatch::num_rows).sum::<usize>();
        if label == "global row number limit" {
            assert_eq!(row_count, 3);
        } else {
            assert!(row_count > 0, "{label}");
        }
    }
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_sql_gpu_m3_string_selectors_match_numeric_identity_rows() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_mixed_string_algorithm_parity_edges(&ctx, "string_edges", "numeric_edges");

    let selectors = [
        (
            "sssp",
            "SELECT vertex, predecessor FROM cugraph_sssp(edges => (SELECT src, dst, weight FROM string_edges), source_vertex => 'a')",
            "SELECT vertex, predecessor FROM cugraph_sssp(edges => (SELECT src, dst, weight FROM numeric_edges), source_vertex => 1)",
            2,
        ),
        (
            "betweenness",
            "SELECT vertex FROM cugraph_betweenness_centrality(edges => (SELECT src, dst FROM string_edges), seeds => ['a', 'c'])",
            "SELECT vertex FROM cugraph_betweenness_centrality(edges => (SELECT src, dst FROM numeric_edges), seeds => [1, 3])",
            1,
        ),
        (
            "edge betweenness",
            "SELECT src, dst FROM cugraph_edge_betweenness_centrality(edges => (SELECT src, dst FROM string_edges), seeds => ['a', 'c'])",
            "SELECT src, dst FROM cugraph_edge_betweenness_centrality(edges => (SELECT src, dst FROM numeric_edges), seeds => [1, 3])",
            2,
        ),
    ];
    for (label, string_sql, numeric_sql, identity_columns) in selectors {
        let numeric_rows = identity_rows(&ctx, numeric_sql, identity_columns).await;
        let string_rows = identity_rows(&ctx, string_sql, identity_columns).await;
        assert_eq!(string_rows, numeric_rows, "{label} encoded selector and decoded output identity");
    }
    drop_session_context_on_blocking_thread(ctx).await;
}

async fn cugraph_sql_gpu_bfs_utf8_source_table_maps_logical_ids_end_to_end() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_string_bfs_edges(&ctx, "raw_edges");
    register_string_vertex_memtable(&ctx, "bfs_sources", "vertex_id", &["a"]);

    let batches = ctx
        .sql(
            "SELECT vertex, distance, predecessor, reachable \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges),\
                  sources => (SELECT vertex_id AS vertex FROM bfs_sources), output_mode => 'vertices',\
                  construction_policy => 'raw_libcugraph')",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    drop_session_context_on_blocking_thread(ctx).await;
    let batch = single_batch(&batches);
    assert_eq!(string_bfs_distance_for(batch, "a"), Some(0));
    assert_eq!(string_bfs_distance_for(batch, "b"), Some(1));
    assert_eq!(string_bfs_distance_for(batch, "c"), Some(1));
    assert_eq!(string_bfs_distance_for(batch, "d"), Some(2));
}

#[tokio::test]
async fn cugraph_sql_gpu_pagerank_utf8_is_native_and_matches_dense_numeric_ids() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_string_pagerank_parity_edges(&ctx, "string_edges", "numeric_edges");
    register_string_vertex_memtable(&ctx, "node_universe", "vertex", &["a", "b", "c", "d", "isolated"]);
    let large_limit = HostBatchCursorConfig::DEFAULT_MAX_ROWS + 1;
    register_large_string_pagerank_edges(&ctx, "large_string_edges", "large_numeric_edges", large_limit);
    let string_sql = "SELECT vertex, value FROM cugraph_pagerank(edges => (SELECT src, dst FROM string_edges))";

    let coverage = validate_query(&ctx, string_sql).await.unwrap();
    assert_eq!(coverage.gpu_path(), "native");
    let plan_cov = coverage.final_plan_coverage().expect("final plan coverage");
    assert_eq!(plan_cov.disposition(), FinalPlanDisposition::Native);
    assert_eq!(plan_cov.datafusion_boundary_count(), 0);

    let string_df = ctx.sql(string_sql).await.unwrap();
    assert_eq!(string_df.schema().field(0).data_type(), &DataType::Utf8);
    let string_plan = string_df.create_physical_plan().await.unwrap();
    assert_eq!(classify_final_plan(string_plan.as_ref()), FinalPlanDisposition::Native);
    let string_batches = collect(Arc::clone(&string_plan), ctx.task_ctx()).await.unwrap();
    let algo = find_cugraph_algo_exec(string_plan.as_ref()).expect("string PageRank runs a cuGraph producer");
    assert_eq!(
        plan_metric_usize(algo, "compiled_pipeline_attempts"),
        2,
        "the edge-source producer and the logical-mapping graph plan must each run as one compiled pipeline",
    );

    let numeric_batches = ctx
        .sql("SELECT vertex, value FROM cugraph_pagerank(edges => (SELECT src, dst FROM numeric_edges))")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let limited_df = ctx
        .sql("SELECT vertex, value FROM cugraph_pagerank(edges => (SELECT src, dst FROM string_edges)) LIMIT 2")
        .await
        .unwrap();
    let limited_plan = limited_df.create_physical_plan().await.unwrap();
    let limited_rows = collect(limited_plan, ctx.task_ctx()).await.unwrap();
    assert_eq!(limited_rows.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
    let top_k_df = ctx
        .sql(
            "SELECT vertex, value FROM cugraph_pagerank(edges => (SELECT src, dst FROM string_edges)) \
             ORDER BY value DESC LIMIT 2",
        )
        .await
        .unwrap();
    let top_k_plan = top_k_df.create_physical_plan().await.unwrap();
    let top_k_rows = collect(top_k_plan, ctx.task_ctx()).await.unwrap();
    let top_k_batch = single_batch(&top_k_rows);
    let top_k_values = top_k_batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap();
    assert_eq!(top_k_batch.num_rows(), 2);
    assert!(top_k_values.value(0) >= top_k_values.value(1));

    let direct_large_sql = format!(
        "SELECT vertex, value \
         FROM cugraph_pagerank(edges => (SELECT src, dst FROM large_string_edges)) \
         ORDER BY value DESC \
         LIMIT {large_limit}"
    );
    let nested_large_sql = format!(
        "SELECT vertex, value \
         FROM (SELECT vertex, value \
               FROM cugraph_pagerank(edges => (SELECT src, dst FROM large_string_edges)) \
               ORDER BY value DESC \
               LIMIT {large_limit}) AS ranked"
    );
    let outer_large_sql = format!(
        "SELECT vertex, value \
         FROM (SELECT vertex, value FROM cugraph_pagerank(edges => (SELECT src, dst FROM large_string_edges))) AS ranked \
         ORDER BY value DESC \
         LIMIT {large_limit}"
    );
    let mut large_values = Vec::new();
    for (shape, sql) in [
        ("direct", direct_large_sql.as_str()),
        ("nested", nested_large_sql.as_str()),
        ("outer", outer_large_sql.as_str()),
    ] {
        let df = ctx.sql(sql).await.unwrap();
        assert_eq!(df.schema().field(0).data_type(), &DataType::Utf8, "{shape} PageRank schema");
        let plan = df.create_physical_plan().await.unwrap();
        assert_eq!(classify_final_plan(plan.as_ref()), FinalPlanDisposition::Native, "{shape} PageRank plan");
        let batches = collect(plan, ctx.task_ctx()).await.unwrap();
        assert!(batches.len() > 1, "{shape} string PageRank top-k must span multiple host batches");
        let values = pagerank_values(&batches);
        assert_eq!(values.len(), large_limit, "{shape} string PageRank top-k row count");
        assert!(values.iter().all(|value| value.is_finite()), "{shape} PageRank values must be finite");
        assert!(values.windows(2).all(|pair| pair[0] >= pair[1]), "{shape} string PageRank top-k must be descending");
        large_values.push((shape, values));
    }
    let direct_values = &large_values[0].1;
    for (shape, values) in large_values.iter().skip(1) {
        assert!(
            values.iter().zip(direct_values).all(|(actual, expected)| (actual - expected).abs() <= 1.0e-12),
            "{shape} PageRank top-k must agree with the direct shape"
        );
    }

    let numeric_large_sql = format!(
        "SELECT vertex, value \
         FROM cugraph_pagerank(edges => (SELECT src, dst FROM large_numeric_edges)) \
         ORDER BY value DESC \
         LIMIT {large_limit}"
    );
    let numeric_large_df = ctx.sql(&numeric_large_sql).await.unwrap();
    let numeric_large_plan = numeric_large_df.create_physical_plan().await.unwrap();
    let numeric_large_batches = collect(numeric_large_plan, ctx.task_ctx()).await.unwrap();
    assert!(numeric_large_batches.len() > 1, "numeric PageRank top-k must span multiple host batches");
    let numeric_large_values = pagerank_values(&numeric_large_batches);
    assert_eq!(numeric_large_values.len(), large_limit);
    assert!(numeric_large_values.windows(2).all(|pair| pair[0] >= pair[1]));
    drop_session_context_on_blocking_thread(ctx).await;

    let string_batch = single_batch(&string_batches);
    let numeric_batch = single_batch(&numeric_batches);
    let vertices = string_batch.column(0).as_any().downcast_ref::<StringArray>().unwrap();
    let string_values = string_batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap();
    let numeric_vertices = numeric_batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    let numeric_values = numeric_batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap();

    let mut vertex_names = (0..vertices.len()).map(|row| vertices.value(row)).collect::<Vec<_>>();
    vertex_names.sort_unstable();
    assert_eq!(vertex_names, vec!["a", "b", "c", "d"]);
    for row in 0..string_values.len() {
        let expected_id = i64::from(vertices.value(row).as_bytes()[0] - b'a' + 1);
        let numeric_row = (0..numeric_vertices.len())
            .find(|numeric_row| numeric_vertices.value(*numeric_row) == expected_id)
            .expect("dense numeric fixture must contain every string endpoint");
        assert!(
            (string_values.value(row) - numeric_values.value(numeric_row)).abs() <= 1.0e-12,
            "PageRank mismatch for {}: string={} numeric={}",
            vertices.value(row),
            string_values.value(row),
            numeric_values.value(numeric_row),
        );
    }
}

#[tokio::test]
async fn cugraph_string_pagerank_and_bfs_bounded_metadata_joins_execute_natively() {
    let dir = unique_temp_dir("algeon-datafusion-cugraph-string-metadata-enrichment");
    let metadata_path = dir.join("metadata.parquet");
    let unique_metadata_path = dir.join("unique-metadata.parquet");
    let ranked_metadata_path = dir.join("ranked-metadata.parquet");
    let metadata_schema = Arc::new(Schema::new(vec![
        Field::new("vertexId", DataType::Utf8, false),
        Field::new("vertexName", DataType::Utf8, false),
        Field::new("vertexPriority", DataType::Int64, false),
    ]));
    let metadata_batch = RecordBatch::try_new(
        Arc::clone(&metadata_schema),
        vec![
            Arc::new(StringArray::from(vec!["a", "a", "b", "c", "d", "isolated"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["A", "A2", "B", "C", "D", "Isolated"])) as ArrayRef,
            Arc::new(Int64Array::from(vec![9, 10, 8, 7, 6, 5])) as ArrayRef,
        ],
    )
    .unwrap();
    let unique_metadata_batch = RecordBatch::try_new(
        Arc::clone(&metadata_schema),
        vec![
            Arc::new(StringArray::from(vec!["a", "b", "c", "d", "isolated"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["A", "B", "C", "D", "Isolated"])) as ArrayRef,
            Arc::new(Int64Array::from(vec![9, 8, 7, 6, 5])) as ArrayRef,
        ],
    )
    .unwrap();
    let ranked_metadata_batch = RecordBatch::try_new(
        Arc::clone(&metadata_schema),
        vec![
            Arc::new(StringArray::from(vec!["a", "a", "b", "c"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["A", "A2", "B", "C"])) as ArrayRef,
            Arc::new(Int64Array::from(vec![9, 10, 8, 7])) as ArrayRef,
        ],
    )
    .unwrap();
    for (path, batch) in [
        (&metadata_path, metadata_batch),
        (&unique_metadata_path, unique_metadata_batch),
        (&ranked_metadata_path, ranked_metadata_batch),
    ] {
        let mut writer =
            ArrowWriter::try_new(fs::File::create(path).unwrap(), Arc::clone(&metadata_schema), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    let (backend, ctx) = default_backend_cugraph_sql_context();
    register_string_pagerank_parity_edges(&ctx, "string_edges", "numeric_edges");
    ctx.register_parquet("vertex_metadata", metadata_path.to_str().unwrap(), ParquetReadOptions::default())
        .await
        .unwrap();
    ctx.register_parquet("ranked_metadata", ranked_metadata_path.to_str().unwrap(), ParquetReadOptions::default())
        .await
        .unwrap();
    let metadata_url = ListingTableUrl::parse(unique_metadata_path.to_str().unwrap()).unwrap();
    let metadata_options = ListingOptions::new(Arc::new(ParquetFormat::default())).with_file_extension(".parquet");
    let metadata_config =
        ListingTableConfig::new(metadata_url).with_listing_options(metadata_options).with_schema(metadata_schema);
    let unique_metadata = ListingTable::try_new(metadata_config)
        .unwrap()
        .with_constraints(Constraints::new_unverified(vec![Constraint::Unique(vec![0])]));
    ctx.register_table("vertex_metadata_unique", Arc::new(unique_metadata)).unwrap();

    let queries = [
        (
            "PageRank",
            "SELECT g.vertex, g.value, m.\"vertexName\", m.\"vertexPriority\" \
             FROM cugraph_pagerank(edges => (SELECT src, dst FROM string_edges)) g \
             JOIN vertex_metadata m ON g.vertex = m.\"vertexId\" \
             ORDER BY g.value DESC LIMIT 3",
        ),
        (
            "BFS",
            "SELECT g.vertex, g.distance, m.\"vertexName\", m.\"vertexPriority\" \
             FROM cugraph_bfs(edges => (SELECT src, dst FROM string_edges), source_vertex => 'a') g \
             JOIN vertex_metadata m ON g.vertex = m.\"vertexId\" \
             ORDER BY g.distance, g.vertex LIMIT 10",
        ),
        (
            "PageRank non-unique Left",
            "SELECT g.vertex, g.value, m.\"vertexName\", m.\"vertexPriority\" \
             FROM cugraph_pagerank(edges => (SELECT src, dst FROM string_edges)) g \
             LEFT JOIN vertex_metadata m ON g.vertex = m.\"vertexId\"",
        ),
        (
            "BFS non-unique Left",
            "SELECT g.vertex, g.distance, m.\"vertexName\", m.\"vertexPriority\" \
             FROM cugraph_bfs(edges => (SELECT src, dst FROM string_edges), source_vertex => 'a') g \
             LEFT JOIN vertex_metadata m ON g.vertex = m.\"vertexId\"",
        ),
        (
            "PageRank Left pre-enrichment Top-K",
            "SELECT g.vertex, g.value, m.\"vertexName\", m.\"vertexPriority\" \
             FROM (SELECT vertex, value FROM cugraph_pagerank(edges => (SELECT src, dst FROM string_edges)) \
                   ORDER BY value DESC LIMIT 3) g \
             LEFT JOIN vertex_metadata_unique m ON g.vertex = m.\"vertexId\"",
        ),
        (
            "PageRank Left post-enrichment Top-K",
            "SELECT g.vertex, g.value, m.\"vertexName\", m.\"vertexPriority\" \
             FROM cugraph_pagerank(edges => (SELECT src, dst FROM string_edges)) g \
             LEFT JOIN vertex_metadata_unique m ON g.vertex = m.\"vertexId\" \
             ORDER BY g.value DESC LIMIT 3",
        ),
        (
            "BFS Left pre-enrichment Top-K",
            "SELECT g.vertex, g.distance, m.\"vertexName\", m.\"vertexPriority\" \
             FROM (SELECT vertex, distance FROM cugraph_bfs(edges => (SELECT src, dst FROM string_edges), source_vertex => 'a') \
                   ORDER BY distance, vertex LIMIT 3) g \
             LEFT JOIN vertex_metadata_unique m ON g.vertex = m.\"vertexId\"",
        ),
        (
            "BFS Left post-enrichment Top-K",
            "SELECT g.vertex, g.distance, m.\"vertexName\", m.\"vertexPriority\" \
             FROM cugraph_bfs(edges => (SELECT src, dst FROM string_edges), source_vertex => 'a') g \
             LEFT JOIN vertex_metadata_unique m ON g.vertex = m.\"vertexId\" \
             ORDER BY g.distance, g.vertex LIMIT 3",
        ),
    ];
    for (algorithm, sql) in queries {
        let df = ctx.sql(sql).await.unwrap_or_else(|error| panic!("{algorithm} metadata SQL must plan: {error}"));
        let plan = df.create_physical_plan().await.unwrap();
        assert_eq!(
            classify_final_plan(plan.as_ref()),
            FinalPlanDisposition::Native,
            "{algorithm} metadata join\n{}",
            displayable(plan.as_ref()).indent(false)
        );
        let batches = collect(plan, ctx.task_ctx())
            .await
            .unwrap_or_else(|error| panic!("{algorithm} metadata join must execute: {error}"));
        assert!(batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0);
    }

    ctx.sql(
        "CREATE VIEW role_pairs AS \
         SELECT first, second FROM (VALUES ('a', 'b'), ('c', 'd')) AS pairs(first, second)",
    )
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    let filtered_roles_sql = "WITH scores AS (\
             SELECT first, second, similarity \
             FROM cugraph_jaccard(\
               edges => (SELECT src, dst FROM string_edges),\
               vertex_pairs => (SELECT first, second FROM role_pairs)\
             )\
         ), roles AS (\
             SELECT \"vertexId\", \"vertexName\" \
             FROM vertex_metadata \
             WHERE \"vertexId\" IN ('a', 'b', 'c')\
         ) \
         SELECT a.\"vertexName\" AS role_a, b.\"vertexName\" AS role_b, s.similarity \
         FROM scores s \
         LEFT JOIN roles a ON a.\"vertexId\" = s.first \
         LEFT JOIN roles b ON b.\"vertexId\" = s.second \
         ORDER BY s.similarity DESC, s.first, s.second";
    let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let completion = attempt.completion();
    let plan = attempt.plan_sql(&ctx, filtered_roles_sql).await.unwrap();
    assert_eq!(
        classify_final_plan(plan.as_ref()),
        FinalPlanDisposition::Native,
        "filtered two-alias role enrichment\n{}",
        displayable(plan.as_ref()).indent(false)
    );
    let mut stream = attempt.execute_physical_plan(plan, &ctx).unwrap();
    let mut batches = Vec::new();
    while let Some(batch) = stream.next().await {
        batches.push(batch.expect("filtered two-alias role enrichment must execute"));
    }
    let report = completion.await;
    assert!(matches!(report.outcome, AttemptOutcome::Succeeded));
    assert!(report.admission.is_some(), "the retained filtered producers must execute under one admitted fixed cap");
    let batch = single_batch(&batches);
    assert_eq!(batch.num_rows(), 3, "duplicate role metadata must preserve left-join multiplicity");
    assert_eq!(batch.column(0).null_count(), 0);
    assert_eq!(batch.column(1).null_count(), 1, "missing role metadata must preserve the graph result row");

    let ranked_metadata_sql = "WITH ranked AS (\
             SELECT vertex, value \
             FROM cugraph_pagerank(edges => (SELECT src, dst FROM string_edges)) \
             ORDER BY value DESC, vertex \
             LIMIT 5\
         ), metadata AS (\
             SELECT \"vertexId\", \"vertexName\" \
             FROM ranked_metadata \
             WHERE \"vertexId\" IN (SELECT vertex FROM ranked)\
         ) \
         SELECT r.vertex, r.value, a.\"vertexName\" \
         FROM ranked r \
         LEFT JOIN metadata a ON a.\"vertexId\" = r.vertex \
         ORDER BY r.value DESC, r.vertex";
    let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let completion = attempt.completion();
    let plan = attempt.plan_sql(&ctx, ranked_metadata_sql).await.unwrap();
    assert_eq!(
        classify_final_plan(plan.as_ref()),
        FinalPlanDisposition::Native,
        "shared graph Top-K metadata filter and enrichment\n{}",
        displayable(plan.as_ref()).indent(false)
    );
    find_composed_exec(plan.as_ref()).expect("shared graph Top-K must use one composed execution");
    let mut stream = attempt.execute_physical_plan(plan, &ctx).unwrap();
    let first = stream.next().await.expect("ranked metadata enrichment must produce a batch").unwrap();
    let active = backend.diagnostics().unwrap().ledgers;
    assert_eq!(active.iter().map(|report| report.grants.len()).sum::<usize>(), 1);
    let mut batches = vec![first];
    while let Some(batch) = stream.next().await {
        batches.push(batch.expect("ranked metadata enrichment must finish"));
    }
    let report = completion.await;
    assert!(matches!(report.outcome, AttemptOutcome::Succeeded));
    assert!(report.admission.is_some(), "shared graph Top-K must execute under one admitted fixed cap");
    let batch = single_batch(&batches);
    assert_eq!(batch.num_rows(), 5, "duplicate metadata must preserve LEFT JOIN multiplicity");
    assert_eq!(batch.column(2).null_count(), 1, "missing metadata must preserve the ranked graph row");

    drop_session_context_on_blocking_thread(ctx).await;
    fs::remove_dir_all(dir).unwrap();
}

async fn native_metadata_join_limit_and_distinct_keep_the_same_empty_and_nonempty_plan_contract() {
    let dir = unique_temp_dir("algeon-datafusion-empty-metadata-join-contract");
    let relationship_path = dir.join("relationships.parquet");
    let empty_metadata_path = dir.join("empty-metadata.parquet");
    let nonempty_metadata_path = dir.join("nonempty-metadata.parquet");
    let relationship_schema = Arc::new(Schema::new(vec![
        Field::new("semantic", DataType::Utf8, false),
        Field::new("targetId", DataType::Utf8, false),
        Field::new("sourceId", DataType::Utf8, false),
    ]));
    let relationship_batch = RecordBatch::try_new(
        Arc::clone(&relationship_schema),
        vec![
            Arc::new(StringArray::from(vec!["depends_on"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["vertex-1"])) as ArrayRef,
            Arc::new(StringArray::from(vec!["source-1"])) as ArrayRef,
        ],
    )
    .unwrap();
    let metadata_schema = Arc::new(Schema::new(vec![
        Field::new("vertexId", DataType::Utf8, false),
        Field::new("vertexPriority", DataType::Int64, false),
    ]));
    let empty_metadata_batch = RecordBatch::try_new(
        Arc::clone(&metadata_schema),
        vec![
            Arc::new(StringArray::from(vec!["vertex-2"])) as ArrayRef,
            Arc::new(Int64Array::from(vec![7])) as ArrayRef,
        ],
    )
    .unwrap();
    let nonempty_metadata_batch = RecordBatch::try_new(
        Arc::clone(&metadata_schema),
        vec![
            Arc::new(StringArray::from(vec!["vertex-1"])) as ArrayRef,
            Arc::new(Int64Array::from(vec![7])) as ArrayRef,
        ],
    )
    .unwrap();
    for (path, schema, batch) in [
        (&relationship_path, relationship_schema, relationship_batch),
        (&empty_metadata_path, Arc::clone(&metadata_schema), empty_metadata_batch),
        (&nonempty_metadata_path, metadata_schema, nonempty_metadata_batch),
    ] {
        let mut writer = ArrowWriter::try_new(fs::File::create(path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    let (_backend, ctx) = default_backend_cugraph_sql_context();
    for (table, path) in [
        ("relationships", &relationship_path),
        ("metadata_empty", &empty_metadata_path),
        ("metadata_nonempty", &nonempty_metadata_path),
    ] {
        ctx.register_parquet(table, path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
    }

    let select = "e.\"semantic\", n.\"vertexId\", n.\"vertexPriority\"";
    for (metadata, expected_rows) in [("metadata_empty", 0), ("metadata_nonempty", 1)] {
        let from = format!(
            "FROM relationships e JOIN {metadata} n ON e.\"targetId\" = n.\"vertexId\" \
             WHERE e.\"sourceId\" = 'source-1' AND n.\"vertexPriority\" >= 7"
        );
        let queries = [
            format!("SELECT {select} {from} LIMIT 100"),
            format!("SELECT DISTINCT {select} {from} LIMIT 100"),
            format!("SELECT DISTINCT {select} {from} ORDER BY n.\"vertexPriority\" DESC, n.\"vertexId\" LIMIT 100"),
        ];
        for sql in queries {
            let df = ctx.sql(&sql).await.unwrap();
            let plan = df.create_physical_plan().await.unwrap();
            assert_eq!(
                classify_final_plan(plan.as_ref()),
                FinalPlanDisposition::Native,
                "{sql}\n{}",
                displayable(plan.as_ref()).indent(false)
            );
            let batches = collect(plan, ctx.task_ctx()).await.unwrap();
            assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), expected_rows, "{sql}");
        }
    }

    drop_session_context_on_blocking_thread(ctx).await;
    fs::remove_dir_all(dir).unwrap();
}

async fn cugraph_sql_gpu_bfs_utf8_include_edges_maps_logical_ids_end_to_end() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_string_bfs_edges(&ctx, "raw_edges");
    register_string_allowed_bfs_edges(&ctx, "allowed_edges");

    let df = ctx
        .sql(
            "SELECT vertex, distance, predecessor, reachable \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertex => 'a',\
                  construction_policy => 'raw_libcugraph', output_mode => 'vertices',\
                  include_edges => (SELECT allowed_src AS src, allowed_dst AS dst FROM allowed_edges))",
        )
        .await
        .unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
    drop_session_context_on_blocking_thread(ctx).await;
    let batch = single_batch(&batches);
    assert_eq!(string_bfs_distance_for(batch, "a"), Some(0));
    assert_eq!(string_bfs_distance_for(batch, "c"), Some(1));
    assert_eq!(string_bfs_distance_for(batch, "d"), Some(2));
    assert_eq!(string_bfs_distance_for(batch, "b"), None);
}

async fn cugraph_sql_gpu_bfs_utf8_nullable_edges_drop_actual_null_rows() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_nullable_string_bfs_edges_with_nulls(&ctx, "raw_edges");

    let batches = ctx
        .sql(
            "SELECT vertex, distance, predecessor, reachable \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertex => 'a',\
                  construction_policy => 'raw_libcugraph', output_mode => 'vertices')",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = single_batch(&batches);
    assert_eq!(string_bfs_distance_for(batch, "a"), Some(0));
    assert_eq!(string_bfs_distance_for(batch, "b"), Some(1));
    assert_eq!(string_bfs_distance_for(batch, "c"), Some(2));
    assert_eq!(string_bfs_distance_for(batch, "d"), Some(3));
    assert_eq!(string_bfs_distance_for(batch, "x"), None);
}

async fn cugraph_sql_gpu_bfs_path_reconstructs_utf8_target_path_end_to_end() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_string_bfs_edges(&ctx, "raw_edges");
    register_string_allowed_bfs_edges(&ctx, "allowed_edges");
    register_string_vertex_memtable(&ctx, "targets", "vertex_id", &["d"]);

    let df = ctx
        .sql(
            "SELECT path_index, source, target, vertex, distance \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertex => 'a',\
                  construction_policy => 'raw_libcugraph', output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets),\
                  include_edges => (SELECT allowed_src AS src, allowed_dst AS dst FROM allowed_edges)) \
             ORDER BY path_index",
        )
        .await
        .unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap();
    drop_session_context_on_blocking_thread(ctx).await;
    let batch = single_batch(&batches);
    assert_eq!(int64_column(batch, 0), vec![0, 1, 2]);
    let vertices = batch.column(3).as_any().downcast_ref::<StringArray>().unwrap();
    assert_eq!((0..batch.num_rows()).map(|row| vertices.value(row)).collect::<Vec<_>>(), vec!["a", "c", "d"]);
    assert_eq!(int64_column(batch, 4), vec![0, 1, 2]);
}

async fn cugraph_sql_gpu_bfs_include_edges_drops_actual_null_predicate_rows() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_nullable_allowed_bfs_edges_with_nulls(&ctx, "allowed_edges");

    let batches = ctx
        .sql(
            "SELECT vertex, distance, predecessor \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertex => 0,\
                  construction_policy => 'raw_libcugraph',\
                  include_edges => (SELECT allowed_src AS src, allowed_dst AS dst FROM allowed_edges))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let batch = single_batch(&batches);
    assert_eq!(bfs_distance_for(batch, 0), Some(0));
    assert_eq!(bfs_distance_for(batch, 2), Some(1));
    assert_eq!(bfs_distance_for(batch, 3), Some(2));
    assert_eq!(bfs_distance_for(batch, 1), None);
}

async fn cugraph_sql_gpu_bfs_target_vertices_with_null_values_is_rejected() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_nullable_vertex_memtable_with_nulls(&ctx, "targets", "vertex_id");

    let error = ctx
        .sql(
            "SELECT * \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertex => 0,\
                  construction_policy => 'raw_libcugraph', output_mode => 'path',\
                  target_vertices => (SELECT vertex_id AS vertex FROM targets))",
        )
        .await
        .unwrap()
        .collect()
        .await
        .unwrap_err();
    // Vertex-set predicate values that are actually null are rejected at
    // execution with the value-level diagnostic code carrying the role/column.
    let algeon = typed_algeon_error(&error);
    assert_eq!(algeon.fact_value("reason"), Some("predicate_column_contains_nulls"));
    assert_eq!(algeon.fact_value("predicate_role"), Some("target_vertices"));
    assert_eq!(algeon.fact_value("column"), Some("vertex"));
}

async fn cugraph_sql_gpu_bfs_include_edges_empty_after_drop_is_explicit_error() {
    let (_backend, ctx) = default_backend_cugraph_sql_context();
    register_directed_bfs_edges(&ctx, "raw_edges");
    register_all_null_allowed_bfs_edges(&ctx, "allowed_edges");

    let df = ctx
        .sql(
            "SELECT vertex, distance, predecessor \
             FROM cugraph_bfs(\
                  edges => (SELECT src, dst FROM raw_edges), source_vertex => 0,\
                  construction_policy => 'raw_libcugraph',\
                  include_edges => (SELECT allowed_src AS src, allowed_dst AS dst FROM allowed_edges))",
        )
        .await
        .unwrap();
    let plan = df.create_physical_plan().await.unwrap();
    let error = collect(Arc::clone(&plan), ctx.task_ctx()).await.unwrap_err();
    let algeon = typed_algeon_error(&error);
    assert_eq!(algeon.fact_value("predicate_role"), Some("include_edges"));
    assert_eq!(algeon.fact_value("input_rows"), Some("2"));
    assert_eq!(algeon.fact_value("null_rows_dropped"), Some("2"));
}

mod gpu_exclusive {
    use super::{ErrorCode, Float64Array, Int64Array, QueryFailure, default_backend_cugraph_sql_context};

    /// Every edge of a call without weights costs 1, and the number of steps has
    /// the same limit. The farthest vertex is nearer than the number of vertices, so
    /// a search can need too many steps only with more than 32 edges for each step,
    /// and it takes all of them before the call fails. Beside other GPU tests that
    /// takes several times as long as alone on the device.
    #[tokio::test]
    async fn cugraph_sql_gpu_sssp_without_weights_ends_after_the_same_steps() {
        let (_backend, ctx) = default_backend_cugraph_sql_context();
        // A clique of 6,000 vertices, and a path from it to vertex 12,199. A cross
        // join on the GPU is faster than an import of its rows.
        for sql in [
            "CREATE TABLE clique AS SELECT CAST(value AS INT) AS v FROM generate_series(0, 5999) AS s (value)",
            "CREATE TABLE path AS SELECT CAST(value AS INT) AS src, CAST(value + 1 AS INT) AS dst \
             FROM generate_series(5999, 12198) AS s (value)",
        ] {
            ctx.sql(sql).await.unwrap().collect().await.unwrap();
        }
        let run = async |options: &str| {
            let sql = format!(
                "SELECT count(*) AS reached, CAST(max(distance) AS DOUBLE) AS farthest \
                 FROM cugraph_sssp(edges => (SELECT a.v AS src, b.v AS dst FROM clique AS a CROSS JOIN clique AS b \
                                             UNION ALL SELECT src, dst FROM path), source_vertex => 0{options}) \
                 WHERE distance < 1e30"
            );
            ctx.sql(&sql).await.expect(&sql).collect().await.map_err(QueryFailure::from)
        };

        // Vertex 5,999 is at a distance of 1.
        let batches = run(", cutoff => 100").await.unwrap();
        let batch = batches.iter().find(|batch| batch.num_rows() == 1).unwrap();
        let reached = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
        let farthest = batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap().value(0);
        assert_eq!((reached, farthest), (6_098, 99.0));

        let failure = run("").await.expect_err("the last vertex is out of reach");
        let typed = failure.algeon_error().expect("typed rejection");
        assert_eq!(typed.code(), ErrorCode::GraphInputInvalid, "{typed:?}");
        for (key, value) in [
            ("reason", Some("distance_step_too_small")),
            ("relation_role", Some("edges")),
            // The call has no weight column to name.
            ("field", None),
            ("remedy_code", None),
        ] {
            assert_eq!(typed.fact_value(key), value, "{key}: {typed:?}");
        }
        let client = failure.client_message();
        for part in ["certain to find only distances below 5.421", "is at that distance or more", "use cugraph_bfs"] {
            assert!(client.contains(part), "{client}");
        }
    }

    /// The reach of a search is a number of the weight type, also if the number
    /// of steps is no power of two, which needs millions of edges without
    /// renumbering. A vertex at the reach is no vertex without a path, and the
    /// cutoff that the message names is sufficient.
    #[tokio::test]
    async fn cugraph_sql_gpu_sssp_reports_a_vertex_at_its_reach() {
        let (_backend, ctx) = default_backend_cugraph_sql_context();
        for (table, last) in [("hubs", 2101), ("spokes", 8191)] {
            let sql = format!(
                "CREATE TABLE {table} AS SELECT CAST(value AS INT) AS v FROM generate_series(0, {last}) AS s (value)"
            );
            ctx.sql(&sql).await.unwrap().collect().await.unwrap();
        }
        let run = async |options: &str| {
            // Vertex 17,219,585 is at a distance of 15,041,629, and the unrounded
            // reach is 15,041,629.28.
            let sql = format!(
                "SELECT count(*) AS reached, CAST(max(distance) AS DOUBLE) AS farthest \
                 FROM cugraph_sssp(edges => (SELECT CAST(0 AS INT) AS src, h.v * 8192 + s.v + 1 AS dst, CAST(1 AS FLOAT) AS weight \
                                             FROM hubs AS h CROSS JOIN spokes AS s \
                                             UNION ALL SELECT 2, 17219585, CAST(15041628 AS FLOAT)), \
                                   source_vertex => 0, renumber => false{options}) \
                 WHERE distance < 1e30"
            );
            ctx.sql(&sql).await.expect(&sql).collect().await.map_err(QueryFailure::from)
        };
        let failure = run("").await.expect_err("the last vertex is at the reach");
        let typed = failure.algeon_error().expect("typed rejection");
        assert_eq!(typed.fact_value("reason"), Some("distance_step_too_small"), "{typed:?}");
        assert_eq!(typed.fact_value("remedy"), Some("set a cutoff of at most 1.5041629e7"), "{typed:?}");
        let batches = run(", cutoff => 1.5041629e7").await.unwrap();
        let batch = batches.iter().find(|batch| batch.num_rows() == 1).unwrap();
        let reached = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
        let farthest = batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap().value(0);
        assert_eq!((reached, farthest), (17_219_585, 1.0));
    }

    /// A vertex at 99% of the reach gets its distance after almost 2^19 steps.
    #[tokio::test]
    async fn cugraph_sql_gpu_sssp_finds_a_vertex_near_its_last_step() {
        let (_backend, ctx) = default_backend_cugraph_sql_context();
        let sql = "SELECT count(*) AS reached, CAST(max(distance) AS DOUBLE) AS farthest \
                   FROM cugraph_sssp(edges => (\
                        SELECT CAST(a.value AS INT) AS src, CAST(b.value AS INT) AS dst, CAST(0 AS FLOAT) AS weight \
                        FROM generate_series(0, 999) AS a (value) CROSS JOIN generate_series(0, 999) AS b (value) \
                        UNION ALL SELECT 0, 1000, CAST('0.0123' AS FLOAT) \
                        UNION ALL SELECT 1001, 1002, CAST('0.75' AS FLOAT)), source_vertex => 0) \
                   WHERE distance < 1e30";
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
        let batch = batches.iter().find(|batch| batch.num_rows() == 1).unwrap();
        let reached = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
        let farthest = batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap().value(0);
        assert_eq!((reached, farthest), (1_001, f64::from(0.0123_f32)));
    }
}
