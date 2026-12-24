// Metrics and query statistics labeled with GPU table function names.

use std::collections::BTreeMap;

use algeon::{cuml_sql::CumlModelStoreConfig, server::ServerOtlpConfig};
use arrow::array::{Float32Array, UInt64Array};
use opentelemetry_proto::tonic::metrics::v1::{Metric, metric};
use query_engine::exec::set_vector_after_index_build_hook_for_tests;

use super::{
    metrics_export::{Collector, series, sums},
    support::{INDEX_BUILD_HELD, hold_second_index_build, split_points_by_row_group, write_points_parquet},
    *,
};

fn duration_counts(metrics: &BTreeMap<String, Metric>) -> BTreeMap<String, u64> {
    let Some(metric::Data::Histogram(histogram)) = &metrics["algeon.gpu.function.duration"].data else {
        panic!("{metrics:?}");
    };
    histogram.data_points.iter().map(|point| (series(&point.attributes), point.count)).collect()
}

async fn sealed_query_stats(client: &mut FlightSqlServiceClient<Channel>, correlation_id: &str) -> String {
    timeout(Duration::from_secs(30), async {
        loop {
            let payload = get_query_stats_raw(client, correlation_id).await;
            if payload.contains("# sealed=true\n") {
                return payload;
            }
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the query statistics seal")
}

/// A server that serves Parquet files and exports to a collector once at start
/// and once at shutdown.
struct ExportingServer {
    client: FlightSqlServiceClient<Channel>,
    shutdown: CancellationToken,
    server: JoinHandle<ServerResult<()>>,
}

impl ExportingServer {
    /// Serves `toml` with a model store in `dir` and the `tables` of `dir`.
    async fn start(dir: &Path, toml: &str, tables: &[&str], collector: &Collector) -> Self {
        let (listener, addr) = free_local_addr();
        let config_path = dir.join("server.toml");
        std::fs::write(&config_path, toml).unwrap();
        let mut config =
            ServerConfig::from_vars([(ALGEON_SERVER_CONFIG_FILE_ENV, config_path.to_str().unwrap())]).unwrap();
        declare_test_gpu_ownership(&mut config);
        config.bind_addr = addr;
        config.models = Some(CumlModelStoreConfig::new(dir));
        // Only the first tick and the final export fall inside the test.
        let endpoint = collector.serve().await;
        config.observability.otlp = Some(ServerOtlpConfig { endpoint, export_interval: Duration::from_secs(3600) });
        let shutdown = CancellationToken::new();
        let server = FlightSqlServer::builder()
            .config(config)
            .listener(listener)
            .shutdown(ServerShutdown::Token(shutdown.clone()))
            .build()
            .await
            .unwrap();
        for table in tables {
            let path = dir.join(format!("{table}.parquet"));
            server
                .session_context()
                .register_parquet(*table, path.to_str().unwrap(), ParquetReadOptions::default())
                .await
                .unwrap();
        }
        let server = tokio::spawn(server.serve());
        Self { client: connect_with_retry(addr).await, shutdown, server }
    }

    async fn stop(self) {
        self.shutdown.cancel();
        timeout(Duration::from_secs(30), self.server).await.unwrap().unwrap().unwrap();
    }

    /// The column `column` of the statistics of the query `correlation_id`.
    async fn execution_stat(&mut self, correlation_id: &str, column: &str) -> String {
        let stats = sealed_query_stats(&mut self.client, correlation_id).await;
        let (header, row) = query_stats_tsv_single_row(&stats, "execution");
        tsv_value(&header, &row, column).to_string()
    }
}

/// One index and graph cache share, without which both caches are off.
const CACHED_DEVICE: &str = "[[admission.device_profiles]]\ndevice_ordinal = 0\ncache_cap_bytes = 1073741824\n";

/// The status of a query that fails while it runs.
async fn failed_status(client: &mut FlightSqlServiceClient<Channel>, sql: &str) -> tonic::Status {
    let info = client.execute(sql.to_string(), None).await.unwrap();
    let ticket = info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
    match client.do_get(ticket).await {
        Ok(stream) => unwrap_flight_status(stream.try_collect::<Vec<_>>().await.unwrap_err()),
        Err(error) => unwrap_flight_status(error),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn exported_function_metrics_count_calls_outcomes_and_cache_lookups() {
    let collector = Collector::default();
    let dir = FlightSqlTempfileBuilder::new().prefix("algeon-function-metrics-").tempdir().unwrap();
    write_points_parquet(&dir.path().join("points.parquet"), 512);
    write_update_edges_parquet(&dir.path().join("edges.parquet"));
    let model = "xgb_binary_logistic.json";
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../components/cuml/algeon-cuml/tests/fixtures/forest")
            .join(model),
        dir.path().join(model),
    )
    .unwrap();
    let out = dir.path().join("out");
    std::fs::create_dir(&out).unwrap();
    let toml = format!("{CACHED_DEVICE}\n[copy]\nallowed_targets = [{out:?}]\n");
    let mut server = ExportingServer::start(dir.path(), &toml, &["points", "edges"], &collector).await;

    let search = "SELECT neighbor_id FROM cuvs_cagra(dataset => (SELECT * FROM points), \
                  queries => (SELECT * FROM points WHERE id = 7), k => 2, metric => 'sqeuclidean')";
    let rank = "SELECT vertex FROM cugraph_pagerank(edges => (SELECT src, dst FROM edges))";
    let predict = "SELECT * FROM cuml_forest_predict(input => (SELECT CAST(1 AS BIGINT) AS id, \
                   CAST(0.5 AS REAL) AS d0, CAST(0.5 AS REAL) AS d1, CAST(0.5 AS REAL) AS d2, \
                   CAST(0.5 AS REAL) AS d3), model => 'xgb_binary_logistic.json', \
                   model_format => 'xgboost_json', output => 'scores')";
    for (correlation_id, sql) in [("search-build", search), ("search-hit", search)] {
        server.client.set_header("x-algeon-correlation-id", correlation_id);
        execute_batches(&mut server.client, sql).await;
    }
    let call = server.execution_stat("search-hit", "gpu_function_rows").await;
    assert!(call.starts_with("function=cuvs_cagra,outcome=ok,error_code=none,elapsed_ns="), "{call}");
    // The retained index is searched without reading its dataset.
    assert!(call.ends_with(",input_rows=1,output_rows=2"), "{call}");

    server.client.set_header("x-algeon-correlation-id", "function-metrics");
    for sql in [rank, rank, predict, predict] {
        execute_batches(&mut server.client, sql).await;
    }
    // COPY runs the function once, like the query that it writes.
    server.client.set_header("x-algeon-correlation-id", "copy");
    let copy = format!(
        "COPY (SELECT * FROM cugraph_bfs(edges => (SELECT src, dst FROM edges), source_vertex => 1)) \
         TO '{}' STORED AS PARQUET",
        out.join("bfs.parquet").display()
    );
    let written = execute_batches(&mut server.client, &copy).await;
    let written = written.iter().find(|batch| batch.num_rows() == 1).unwrap();
    let written = written.column(0).as_any().downcast_ref::<UInt64Array>().unwrap().value(0);
    let call = server.execution_stat("copy", "gpu_function_rows").await;
    assert!(call.starts_with("function=cugraph_bfs,outcome=ok,") && !call.contains('|'), "{call}");
    server.client.set_header("x-algeon-correlation-id", "function-metrics");
    let diverging = "SELECT vertex FROM cugraph_pagerank(edges => (SELECT src, dst FROM edges), \
                     tolerance => 1e-12, max_iterations => 2)";
    let status = failed_status(&mut server.client, diverging).await;
    // An input query that fails is not a call of the function that reads it.
    for failing_input in [
        "SELECT vertex FROM cugraph_pagerank(edges => (SELECT src, dst / (src - src) AS dst FROM edges))",
        "SELECT neighbor_id FROM cuvs_cagra(dataset => (SELECT * FROM points), \
         queries => (SELECT id / (id - id) AS id, d0, d1 FROM points), k => 2, metric => 'sqeuclidean')",
    ] {
        failed_status(&mut server.client, failing_input).await;
    }
    let error_code = status.metadata().get(ERROR_CODE_METADATA_KEY).unwrap().to_str().unwrap().to_string();

    server.stop().await;
    let metrics = collector.last_metrics();

    let failed = format!("cugraph_pagerank error {error_code}");
    let calls = BTreeMap::from([
        ("cugraph_bfs cancelled none".to_string(), 0),
        ("cugraph_bfs ok none".to_string(), 1),
        ("cugraph_pagerank cancelled none".to_string(), 0),
        ("cugraph_pagerank ok none".to_string(), 2),
        (failed, 1),
        ("cuml_forest_predict cancelled none".to_string(), 0),
        ("cuml_forest_predict ok none".to_string(), 2),
        ("cuvs_cagra cancelled none".to_string(), 0),
        ("cuvs_cagra ok none".to_string(), 2),
    ]);
    assert_eq!(sums(&metrics, "algeon.gpu.function.calls"), calls);
    let durations = duration_counts(&metrics);
    assert_eq!(durations["cuvs_cagra ok"], 2);
    assert_eq!(durations["cugraph_pagerank ok"], 2);
    assert_eq!(durations["cugraph_pagerank error"], 1);
    assert_eq!(durations["cuml_forest_predict ok"], 2);
    assert_eq!(durations["cugraph_bfs ok"], 1);

    let rows = sums(&metrics, "algeon.gpu.function.rows");
    // The first search reads the dataset and the query, the second the query.
    assert_eq!(rows["cuvs_cagra input"], 512 + 1 + 1);
    assert_eq!(rows["cuvs_cagra output"], 4);
    assert_eq!(rows["cuml_forest_predict input"], 2);
    assert_eq!(rows["cuml_forest_predict output"], 2);
    assert_eq!(rows["cugraph_bfs output"], i64::try_from(written).unwrap());

    let lookups = sums(&metrics, "algeon.gpu.cache.lookups");
    for (series, count) in [
        ("cuvs_cagra vector_index built", 1),
        ("cuvs_cagra vector_index hit", 1),
        ("cuvs_cagra vector_index bypass", 0),
        ("cugraph_pagerank resident_graph built", 1),
        ("cugraph_pagerank resident_graph hit", 1),
        ("cugraph_pagerank resident_graph bypass", 0),
        ("cuml_forest_predict forest_model miss", 1),
    ] {
        assert_eq!(lookups.get(series), Some(&count), "{series}: {lookups:?}");
    }
    // Lookups follow planning passes, which each of the two queries may repeat.
    assert!(lookups["cuml_forest_predict forest_model hit"] >= 1, "{lookups:?}");
    let copied: i64 = ["hit", "built", "bypass"]
        .map(|outcome| lookups[&format!("cugraph_bfs resident_graph {outcome}")])
        .iter()
        .sum();
    assert_eq!(copied, 1, "{lookups:?}");
}

/// Writes rows in two categories that lie far apart. Every fourth row is a sock.
fn write_items_parquet(path: &Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("category", DataType::Utf8, false),
        Field::new("d0", DataType::Float32, false),
        Field::new("d1", DataType::Float32, false),
    ]));
    let ids = 0..100_000_i64;
    let socks = |id: i64| id % 4 == 3;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(ids.clone())),
            Arc::new(StringArray::from_iter_values(ids.clone().map(|id| if socks(id) { "socks" } else { "shoes" }))),
            Arc::new(Float32Array::from_iter_values(
                ids.clone().map(|id| (id % 317) as f32 + if socks(id) { 10_000.0 } else { 0.0 }),
            )),
            Arc::new(Float32Array::from_iter_values(ids.map(|id| (id / 317) as f32))),
        ],
    )
    .unwrap();
    let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

/// A search for the five socks nearest to three shoes. The index list that the
/// shoes probe holds no sock, so an index search returns too few neighbors. The
/// result repeats the category of both.
fn sock_search(filter: &str) -> String {
    format!(
        "SELECT neighbor_id, category, query_category FROM cuvs_ivf_flat(\
         dataset => (SELECT id, d0, d1, category FROM items WHERE {filter}), dataset_columns => ['category'], \
         queries => (SELECT id, d0, d1, category AS query_category FROM items WHERE id < 3), \
         queries_columns => ['query_category'], k => 5, metric => 'sqeuclidean', n_lists => 4, n_probes => 1)"
    )
}

/// One lookup is counted for each `vector_index_cache_rows` entry, and a call
/// that runs a second, exact search is still one call.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn exported_lookups_follow_the_rows_of_filtered_and_stored_index_searches() {
    let dir = FlightSqlTempfileBuilder::new().prefix("algeon-filtered-metrics-").tempdir().unwrap();
    write_items_parquet(&dir.path().join("items.parquet"));
    let toml = format!("{CACHED_DEVICE}\n[vector_indexes]\ndirectory = {:?}\n", dir.path().join("indexes"));
    let rerun = sock_search("category = 'socks'");
    let entry = |outcome: &str, reason: &str, matching: u64| {
        let exact_search = if outcome == "bypass" { "used" } else { "many_rows" };
        format!(
            "outcome={outcome},bypass_reason={reason},shard=none,shard_count=none,\
             matching_rows={matching},dataset_rows=100000,exact_search={exact_search},evicted_bytes=0"
        )
    };

    let collector = Collector::default();
    let mut server = ExportingServer::start(dir.path(), &toml, &["items"], &collector).await;
    let mut neighbors = Vec::new();
    for (correlation_id, sql) in [("rerun", &rerun), ("selective", &sock_search("category = 'socks' AND id < 100"))] {
        server.client.set_header("x-algeon-correlation-id", correlation_id);
        neighbors.push(execute_batches(&mut server.client, sql).await);
    }
    assert_eq!(
        server.execution_stat("rerun", "vector_index_cache_rows").await,
        format!("{}|{}", entry("built", "none", 25_000), entry("bypass", "incomplete_search", 25_000))
    );
    assert_eq!(
        server.execution_stat("selective", "vector_index_cache_rows").await,
        entry("bypass", "selective_filter", 25)
    );
    for batch in neighbors.iter().flatten() {
        for (column, category) in [("category", "socks"), ("query_category", "shoes")] {
            let column = batch.column_by_name(column).unwrap();
            assert!(
                (0..batch.num_rows()).all(|row| array_value_to_string(column, row).unwrap() == category),
                "{batch:?}"
            );
        }
    }
    // Three queries, a predicate value for every row, the table that the index
    // covers and the rows that the exact rerun compares.
    let call = server.execution_stat("rerun", "gpu_function_rows").await;
    assert!(call.ends_with(",input_rows=225003,output_rows=15") && !call.contains('|'), "{call}");
    server.stop().await;
    let metrics = collector.last_metrics();
    let lookups = |hit, loaded, built, bypass| {
        BTreeMap::from(
            [("hit", hit), ("loaded", loaded), ("built", built), ("bypass", bypass)]
                .map(|(outcome, count)| (format!("cuvs_ivf_flat vector_index {outcome}"), count)),
        )
    };
    assert_eq!(sums(&metrics, "algeon.gpu.cache.lookups"), lookups(0, 0, 1, 2));
    assert_eq!(sums(&metrics, "algeon.gpu.function.calls")["cuvs_ivf_flat ok none"], 2);
    let rows = sums(&metrics, "algeon.gpu.function.rows");
    // The selective search reads the queries, the predicate and 25 rows.
    assert_eq!(rows["cuvs_ivf_flat input"], 225_003 + 100_028);
    assert_eq!(rows["cuvs_ivf_flat output"], 30);

    // A new server loads the index from the directory.
    let collector = Collector::default();
    let mut server = ExportingServer::start(dir.path(), &toml, &["items"], &collector).await;
    server.client.set_header("x-algeon-correlation-id", "loaded");
    assert_eq!(execute_batches(&mut server.client, &rerun).await, neighbors[0]);
    assert_eq!(
        server.execution_stat("loaded", "vector_index_cache_rows").await,
        format!("{}|{}", entry("bypass", "incomplete_search", 25_000), entry("loaded", "none", 25_000))
    );
    server.stop().await;
    let metrics = collector.last_metrics();
    assert_eq!(sums(&metrics, "algeon.gpu.cache.lookups"), lookups(0, 1, 0, 1));
    // The categories of the indexed rows are read for the result only, so they are no input rows.
    assert_eq!(sums(&metrics, "algeon.gpu.function.rows")["cuvs_ivf_flat input"], 3 + 100_000 + 25_000);
}

/// A search for the two nearest points of three points of `table`.
fn point_search(table: &str) -> String {
    format!(
        "SELECT neighbor_id FROM cuvs_cagra(dataset => (SELECT * FROM {table}), \
         queries => (SELECT * FROM {table} WHERE id < 3), k => 2, metric => 'sqeuclidean')"
    )
}

/// One `vector_index_cache_rows` entry of a two-shard search.
fn shard_entry(outcome: &str, reason: &str, shard: u64) -> String {
    format!(
        "outcome={outcome},bypass_reason={reason},shard={shard},shard_count=2,matching_rows=none,dataset_rows=none,exact_search=none,evicted_bytes=0"
    )
}

/// Each row group is one shard. A shard of 20,000 rows or fewer is searched
/// without an index.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_search_over_shards_counts_one_call_and_a_lookup_per_shard() {
    let dir = FlightSqlTempfileBuilder::new().prefix("algeon-shard-metrics-").tempdir().unwrap();
    write_points_parquet(&dir.path().join("big.parquet"), 60_000);
    write_points_parquet(&dir.path().join("tail.parquet"), 40_000);
    split_points_by_row_group();
    let collector = Collector::default();
    let mut server = ExportingServer::start(dir.path(), CACHED_DEVICE, &["big", "tail"], &collector).await;
    for (correlation_id, table) in [("build", "big"), ("hit", "big"), ("tail", "tail")] {
        server.client.set_header("x-algeon-correlation-id", correlation_id);
        execute_batches(&mut server.client, &point_search(table)).await;
    }
    server.client.set_header("x-algeon-correlation-id", "failing-input");
    failed_status(
        &mut server.client,
        "SELECT neighbor_id FROM cuvs_cagra(dataset => (SELECT * FROM big), \
         queries => (SELECT id / (id - id) AS id, d0, d1 FROM big), k => 2, metric => 'sqeuclidean')",
    )
    .await;

    let call = server.execution_stat("build", "gpu_function_rows").await;
    assert!(call.ends_with(",input_rows=60003,output_rows=6") && !call.contains('|'), "{call}");
    assert_eq!(
        server.execution_stat("build", "vector_index_cache_rows").await,
        format!("{}|{}", shard_entry("built", "none", 0), shard_entry("built", "none", 1))
    );
    assert_eq!(
        server.execution_stat("tail", "vector_index_cache_rows").await,
        format!("{}|{}", shard_entry("built", "none", 0), shard_entry("bypass", "small_shard", 1))
    );
    server.stop().await;
    let metrics = collector.last_metrics();

    let calls = BTreeMap::from([("cuvs_cagra cancelled none".to_string(), 0), ("cuvs_cagra ok none".to_string(), 3)]);
    assert_eq!(sums(&metrics, "algeon.gpu.function.calls"), calls);
    assert_eq!(duration_counts(&metrics)["cuvs_cagra ok"], 3);
    let rows = sums(&metrics, "algeon.gpu.function.rows");
    // The queries and every shard of a build; the queries alone on a hit.
    assert_eq!(rows["cuvs_cagra input"], (3 + 60_000) + 3 + (3 + 40_000));
    assert_eq!(rows["cuvs_cagra output"], 3 * 6);
    let lookups = [("hit", 2), ("loaded", 0), ("built", 3), ("bypass", 1)]
        .map(|(outcome, count)| (format!("cuvs_cagra vector_index {outcome}"), count));
    assert_eq!(sums(&metrics, "algeon.gpu.cache.lookups"), lookups.into_iter().collect());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cancelled_search_keeps_the_lookups_of_the_shards_that_it_searched() {
    let dir = FlightSqlTempfileBuilder::new().prefix("algeon-cancelled-shard-").tempdir().unwrap();
    write_points_parquet(&dir.path().join("big.parquet"), 60_000);
    split_points_by_row_group();
    let collector = Collector::default();
    let mut server = ExportingServer::start(dir.path(), CACHED_DEVICE, &["big"], &collector).await;
    set_vector_after_index_build_hook_for_tests(Some(hold_second_index_build));

    let info = server.client.execute(point_search("big"), None).await.unwrap();
    let ticket = info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
    let mut reader = server.client.clone();
    let result = tokio::spawn(async move { reader.do_get(ticket).await?.try_collect::<Vec<_>>().await });
    timeout(Duration::from_secs(60), async {
        while !INDEX_BUILD_HELD.load(Ordering::SeqCst) {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the second shard starts its index build");
    cancel_query_raw(&mut server.client, &info).await;
    assert!(result.await.unwrap().is_err(), "the cancelled search returns no result");

    server.stop().await;
    let metrics = collector.last_metrics();
    let calls = BTreeMap::from([("cuvs_cagra cancelled none".to_string(), 1), ("cuvs_cagra ok none".to_string(), 0)]);
    assert_eq!(sums(&metrics, "algeon.gpu.function.calls"), calls);
    assert_eq!(duration_counts(&metrics)["cuvs_cagra cancelled"], 1);
    let lookups = [("hit", 0), ("loaded", 0), ("built", 1), ("bypass", 0)]
        .map(|(outcome, count)| (format!("cuvs_cagra vector_index {outcome}"), count));
    assert_eq!(sums(&metrics, "algeon.gpu.cache.lookups"), lookups.into_iter().collect());
    assert_eq!(sums(&metrics, "algeon.gpu.function.rows")["cuvs_cagra input"], 3 + 60_000);
}
