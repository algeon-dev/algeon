#[path = "support/server_gpu_fixture.rs"]
mod server_gpu_fixture;

use std::{
    fs::File,
    net::{SocketAddr, TcpListener},
    path::Path,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use algeon::{
    backend::GpuMemoryOwnership,
    gpu_functions::GPU_LIST_FUNCTIONS_FUNCTION,
    server::{
        ALGEON_SERVER_CONFIG_FILE_ENV, Result as ServerResult, ServerConfig, init_cuda_device, serve_with_listener,
    },
};
use arrow::{
    array::{Array, ArrayRef, Float32Array, Int64Array, ListArray, StringArray},
    datatypes::{DataType, Field, Float32Type, Schema},
    record_batch::RecordBatch,
};
use arrow_flight::{FlightInfo, error::FlightError, sql::client::FlightSqlServiceClient};
use futures::{TryStreamExt, future::join_all};
use parquet::{
    arrow::{ArrowWriter, arrow_reader::ParquetRecordBatchReaderBuilder},
    file::properties::WriterProperties,
};
use query_engine::exec::set_vector_shard_element_limit_for_tests;
use server_gpu_fixture::lock_async;
use tokio::{task::JoinHandle, time::sleep};
use tonic::{
    Status,
    transport::{Channel, Endpoint},
};

fn test_server_config(profile: &str) -> ServerConfig {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("server.toml");
    std::fs::write(&path, format!("[[admission.device_profiles]]\ndevice_ordinal = 0\n{profile}"))
        .expect("write server config");
    let path = path.to_string_lossy().into_owned();
    ServerConfig::from_vars([(ALGEON_SERVER_CONFIG_FILE_ENV, path)]).expect("explicit test device profile")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bounded_flight_sql_lists_and_executes_all_cuvs_operations() {
    let _guard = lock_async().await;
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config("");
    config.gpu_memory_ownership = vec![(0, GpuMemoryOwnership::WholeDeviceExclusive)];
    config.bind_addr = addr;

    let _server = ScopedServer::spawn(config, listener);
    let mut client = connect_with_retry(addr).await;
    register_vector_views(&mut client).await;

    let metadata = execute_batches(
        &mut client,
        &format!(
            "SELECT function_name FROM {GPU_LIST_FUNCTIONS_FUNCTION}() WHERE provider = 'cuvs' ORDER BY function_name"
        ),
    )
    .await;
    let metadata = single_batch(&metadata);
    let operations =
        metadata.column(0).as_any().downcast_ref::<StringArray>().expect("metadata function_name must be Utf8");
    assert_eq!(
        (0..operations.len()).map(|row| operations.value(row)).collect::<Vec<_>>(),
        vec![
            "cuvs_brute_force_knn",
            "cuvs_cagra",
            "cuvs_ivf_flat",
            "cuvs_ivf_pq",
            "cuvs_kmeans",
            "cuvs_pairwise_distance",
            "cuvs_pca",
            "cuvs_top_k"
        ],
    );

    let knn = execute_batches(
        &mut client,
        "SELECT query_id, neighbor_id, rank \
         FROM cuvs_brute_force_knn(\
             dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
             queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
             k => 1, metric => 'sqeuclidean') \
         ORDER BY query_ordinal, rank",
    )
    .await;
    assert_nonempty(&knn);

    let ivf = execute_batches(
        &mut client,
        "SELECT query_id, neighbor_id, rank FROM cuvs_ivf_flat(\
             dataset => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
             queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
             k => 1, metric => 'sqeuclidean', n_lists => 2, n_probes => 2) \
         ORDER BY query_ordinal, rank",
    )
    .await;
    assert_nonempty(&ivf);

    let ivf_pq = execute_batches(
        &mut client,
        "SELECT query_id, neighbor_id, rank FROM cuvs_ivf_pq(\
             dataset => (SELECT item_id AS id, d0, d1 FROM ivf_pq_vectors), \
             queries => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
             k => 1, metric => 'sqeuclidean', n_lists => 2, n_probes => 2, pq_dim => 2, pq_bits => 4) \
         ORDER BY query_ordinal, rank",
    )
    .await;
    assert_nonempty(&ivf_pq);

    let pairwise = execute_batches(
        &mut client,
        "SELECT x_id, y_id, distance FROM cuvs_pairwise_distance(\
             x => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
             y => (SELECT query_id AS id, d0, d1 FROM query_vectors), \
             metric => 'sqeuclidean') ORDER BY x_ordinal, y_ordinal",
    )
    .await;
    assert_nonempty(&pairwise);

    let top_k = execute_batches(
        &mut client,
        "SELECT id, rank, position, value FROM cuvs_top_k(\
             input => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
             k => 1, select => 'max') ORDER BY row_ordinal, rank",
    )
    .await;
    assert_nonempty(&top_k);

    let kmeans = execute_batches(
        &mut client,
        "SELECT id, cluster_id \
         FROM cuvs_kmeans(\
             input => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
             n_clusters => 2, metric => 'sqeuclidean', init => 'kmeans++') \
         ORDER BY row_ordinal",
    )
    .await;
    assert_nonempty(&kmeans);

    let pca = execute_batches(
        &mut client,
        "SELECT id, pc_0 \
         FROM cuvs_pca(\
             input => (SELECT item_id AS id, d0, d1 FROM dataset_vectors), \
             n_components => 1) \
         ORDER BY row_ordinal",
    )
    .await;
    assert_nonempty(&pca);

    let status = execute_error_status(
        &mut client,
        "SELECT id, cluster_id \
         FROM cuvs_kmeans(\
             input => (SELECT item_id AS id, \
                 CASE WHEN item_id = 2 THEN CAST('NaN' AS REAL) ELSE d0 END AS d0, d1 FROM dataset_vectors), \
             n_clusters => 2, metric => 'sqeuclidean')",
    )
    .await;
    for expected in [
        "cuvs_kmeans",
        "relation_role=input",
        "(column 'd0')",
        "reason=non_finite_feature_value",
        "non_finite_count=1",
        "replace the values",
    ] {
        assert!(status.message().contains(expected), "{expected}: {status:?}");
    }

    // Schema nullability is not part of the input contract: nullable-typed
    // columns without null values run, and a real null fails the query with an
    // invalid-input status that names the function, relation role, and column.
    let nullable = execute_batches(
        &mut client,
        "SELECT id, cluster_id \
         FROM cuvs_kmeans(\
             input => (SELECT CASE WHEN item_id < 0 THEN NULL ELSE item_id END AS id, \
                 CASE WHEN item_id < 0 THEN NULL ELSE d0 END AS d0, d1 FROM dataset_vectors), \
             n_clusters => 2, metric => 'sqeuclidean', init => 'kmeans++')",
    )
    .await;
    assert_nonempty(&nullable);
    let status = execute_error_status(
        &mut client,
        "SELECT id, cluster_id \
         FROM cuvs_kmeans(\
             input => (SELECT item_id AS id, \
                 CASE WHEN item_id = 2 THEN NULL ELSE d0 END AS d0, d1 FROM dataset_vectors), \
             n_clusters => 2, metric => 'sqeuclidean')",
    )
    .await;
    assert_eq!(status.code(), tonic::Code::InvalidArgument, "{status:?}");
    for expected in ["cuvs_kmeans", "relation_role=input", "reason=null_feature_value", "null_count=1", "(column 'd0')"]
    {
        assert!(status.message().contains(expected), "{expected}: {status:?}");
    }
    assert_eq!(
        status.metadata().get("x-algeon-error-code").and_then(|code| code.to_str().ok()),
        Some("rapids_invalid_input")
    );
    assert_eq!(
        status.metadata().get("x-algeon-reason").and_then(|reason| reason.to_str().ok()),
        Some("null_feature_value")
    );
    // The library name is a log and query-stats fact, never Flight metadata.
    assert!(status.metadata().get("x-algeon-rapids-library").is_none(), "{status:?}");
    let query_id = status
        .metadata()
        .get("x-algeon-query-id")
        .and_then(|query_id| query_id.to_str().ok())
        .expect("query id metadata")
        .to_string();
    // The structured error is retained once the attempt report seals.
    let stats = sealed_query_stats(&mut client, &query_id).await;
    assert!(stats.contains("fact.rapids_library=cuvs\n"), "{stats}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_flight_sql_clients_build_a_missing_index_once_and_share_it() {
    const CLIENTS: usize = 8;
    const ROWS: i64 = 4096;
    let _guard = lock_async().await;
    let (listener, addr) = free_local_addr();
    let dir = tempfile::tempdir().expect("vector directory");
    let mut config = test_server_config(&format!(
        "memory_limit_bytes = 4294967296\nbackend_reserve_bytes = 0\n\
         max_active_attempts = 4\ncache_cap_bytes = 1073741824\n\n[copy]\nallowed_targets = [{:?}]\n",
        dir.path()
    ));
    config.gpu_memory_ownership = vec![(0, GpuMemoryOwnership::WholeDeviceExclusive)];
    config.bind_addr = addr;
    let _server = ScopedServer::spawn(config, listener);
    let mut client = connect_with_retry(addr).await;

    let path = dir.path().join("vectors.parquet");
    write_vectors(&path, ROWS);
    execute_batches(
        &mut client,
        &format!("CREATE EXTERNAL TABLE vectors STORED AS PARQUET LOCATION '{}'", path.display()),
    )
    .await;
    let search = |function: &str, query: usize, options: &str| {
        format!(
            "SELECT neighbor_id FROM {function}(\
                 dataset => (SELECT * FROM vectors), queries => (SELECT * FROM vectors WHERE id = {query}), \
                 k => 4, metric => 'sqeuclidean'{options}) ORDER BY rank"
        )
    };
    let mut exact = Vec::new();
    for query in 0..CLIENTS {
        exact.push(neighbor_ids(&execute_batches(&mut client, &search("cuvs_brute_force_knn", query, "")).await));
    }

    let cagra = ", graph_degree => 32, intermediate_graph_degree => 64, itopk_size => 128";
    for round in ["build", "reuse"] {
        let searches = (0..CLIENTS).map(|query| {
            let sql = search("cuvs_cagra", query, cagra);
            async move {
                let correlation_id = format!("{round}-{query}");
                let mut client = connect_with_retry(addr).await;
                client.set_header("x-algeon-correlation-id", correlation_id.clone());
                let batches = execute_batches(&mut client, &sql).await;
                let stats = sealed_query_stats(&mut client, &correlation_id).await;
                (neighbor_ids(&batches), index_cache_outcome(&stats))
            }
        });
        let (neighbors, outcomes): (Vec<_>, Vec<_>) = join_all(searches).await.into_iter().unzip();
        assert_eq!(neighbors, exact, "{round}");
        let count = |expected| outcomes.iter().filter(|outcome| **outcome == unfiltered_outcome(expected)).count();
        let (built, hit) = (count("built"), count("hit"));
        let expected = if round == "build" { (1, CLIENTS - 1) } else { (0, CLIENTS) };
        assert_eq!((built, hit), expected, "{round}: {outcomes:?}");
    }

    // Bound values reach the index that the literal options above built. The
    // stats show the outcome of the cache but not the bound values.
    for (query, k, itopk_size) in [(3_usize, 4_i64, 128_i64), (5, 2, 64)] {
        let correlation_id = format!("bound-{query}");
        let mut client = connect_with_retry(addr).await;
        client.set_header("x-algeon-correlation-id", correlation_id.clone());
        let sql = "SELECT neighbor_id FROM cuvs_cagra(\
                 dataset => (SELECT * FROM vectors), \
                 queries => (SELECT 1 AS id, CAST($1 AS FLOAT[]) AS vector), \
                 k => $2, metric => $3, itopk_size => $4, graph_degree => $5, intermediate_graph_degree => 64) \
             WHERE neighbor_id < $6 ORDER BY rank";
        let mut prepared = client.prepare(sql.to_string(), None).await.expect("prepare kNN");
        let vector = (0..8).map(|dim| Some(vector_value(query as i64, dim)));
        let values: [ArrayRef; 6] = [
            Arc::new(ListArray::from_iter_primitive::<Float32Type, _, _>([Some(vector)])),
            Arc::new(Int64Array::from(vec![k])),
            Arc::new(StringArray::from(vec!["sqeuclidean"])),
            Arc::new(Int64Array::from(vec![itopk_size])),
            Arc::new(Int64Array::from(vec![32])),
            Arc::new(Int64Array::from(vec![8_675_309])),
        ];
        let row = values.into_iter().enumerate().map(|(index, value)| (format!("p{index}"), value));
        prepared.set_parameters(RecordBatch::try_from_iter(row).expect("parameter row")).expect("bind kNN");
        let info = prepared.execute().await.expect("execute bound kNN");
        let neighbors = neighbor_ids(&fetch_batches(&mut client, info).await);
        assert_eq!(neighbors, exact[query][..k as usize], "{correlation_id}");
        let stats = sealed_query_stats(&mut client, &correlation_id).await;
        assert_eq!(index_cache_outcome(&stats), unfiltered_outcome("hit"), "{correlation_id}");
        assert!(!stats.contains("8675309"), "{stats}");
    }

    // A filtered dataset searches the index of the whole table. A bound filter
    // value reaches the search, but neither the index key nor the stats.
    let items = dir.path().join("items.parquet");
    write_vectors(&items, 65_536);
    let create = format!("CREATE EXTERNAL TABLE items STORED AS PARQUET LOCATION '{}'", items.display());
    execute_batches(&mut client, &create).await;
    for (query, outcome) in ["built", "hit"].into_iter().enumerate() {
        let mut neighbors = Vec::new();
        for (function, options) in [("cuvs_brute_force_knn", ""), ("cuvs_ivf_flat", ", n_lists => 8, n_probes => 8")] {
            let mut client = connect_with_retry(addr).await;
            client.set_header("x-algeon-correlation-id", format!("{function}-{query}"));
            let sql = format!(
                "SELECT neighbor_id FROM {function}(\
                     dataset => (SELECT * FROM items WHERE id % 2 = 1 AND id <> $1), \
                     queries => (SELECT * FROM items WHERE id = {query}), \
                     k => 4, metric => 'sqeuclidean'{options}) ORDER BY rank"
            );
            let mut prepared = client.prepare(sql, None).await.expect("prepare kNN");
            let value: ArrayRef = Arc::new(Int64Array::from(vec![8_675_309]));
            prepared.set_parameters(RecordBatch::try_from_iter([("p0", value)]).expect("row")).expect("bind filter");
            let info = prepared.execute().await.expect("execute filtered kNN");
            neighbors.push(neighbor_ids(&fetch_batches(&mut client, info).await));
        }
        assert_eq!(neighbors[0].len(), 4, "{neighbors:?}");
        assert!(neighbors[0].iter().all(|id| id % 2 == 1), "{neighbors:?}");
        assert_eq!(neighbors[1], neighbors[0], "{query}");
        let stats = sealed_query_stats(&mut client, &format!("cuvs_ivf_flat-{query}")).await;
        let expected = format!(
            "outcome={outcome},bypass_reason=none,shard=none,shard_count=none,matching_rows=32768,dataset_rows=65536,exact_search=many_rows"
        );
        assert_eq!(index_cache_outcome(&stats), expected, "{query}");
        assert!(!stats.contains("8675309"), "{stats}");
    }

    // Two row groups fit in one shard, so these list vectors have two shards.
    // The clients that need the same shard share one build of it.
    let lists = dir.path().join("lists.parquet");
    write_list_vectors(&lists, 65_536);
    let create = format!("CREATE EXTERNAL TABLE lists STORED AS PARQUET LOCATION '{}'", lists.display());
    execute_batches(&mut client, &create).await;
    let search_lists = |function: &str, query: usize, options: &str| {
        search(function, query, options).replace("FROM vectors", "FROM lists")
    };
    let mut exact_lists = Vec::new();
    for query in 0..CLIENTS {
        let batches = execute_batches(&mut client, &search_lists("cuvs_brute_force_knn", query, "")).await;
        exact_lists.push(neighbor_ids(&batches));
    }
    set_vector_shard_element_limit_for_tests(Some(2 * 16_384 * 8));
    let searches = (0..CLIENTS).map(|query| {
        let sql = search_lists("cuvs_cagra", query, cagra);
        async move {
            let correlation_id = format!("shards-{query}");
            let mut client = connect_with_retry(addr).await;
            client.set_header("x-algeon-correlation-id", correlation_id.clone());
            let batches = execute_batches(&mut client, &sql).await;
            let stats = sealed_query_stats(&mut client, &correlation_id).await;
            (neighbor_ids(&batches), index_cache_outcome(&stats))
        }
    });
    let (neighbors, outcomes): (Vec<_>, Vec<_>) = join_all(searches).await.into_iter().unzip();
    set_vector_shard_element_limit_for_tests(None);
    assert_eq!(neighbors, exact_lists);
    for shard in 0..2 {
        let count = |outcome: &str| {
            let row = format!(
                "outcome={outcome},bypass_reason=none,shard={shard},shard_count=2,matching_rows=none,dataset_rows=none,exact_search=none"
            );
            outcomes.iter().filter(|cell| cell.contains(&row)).count()
        };
        assert_eq!((count("built"), count("hit")), (1, CLIENTS - 1), "shard {shard}: {outcomes:?}");
    }

    // COPY builds a missing index for later queries and reads one that exists.
    let select = search("cuvs_cagra", 3, ", graph_degree => 16, intermediate_graph_degree => 64, itopk_size => 128");
    for (round, copies, outcome) in [("copy-build", true, "built"), ("select", false, "hit"), ("copy-hit", true, "hit")]
    {
        let mut client = connect_with_retry(addr).await;
        client.set_header("x-algeon-correlation-id", round);
        let neighbors = if copies {
            let target = dir.path().join(format!("{round}.parquet"));
            let sql = format!("COPY ({select}) TO '{}' STORED AS PARQUET", target.display());
            execute_batches(&mut client, &sql).await;
            read_parquet(&target)
        } else {
            execute_batches(&mut client, &select).await
        };
        assert_eq!(neighbor_ids(&neighbors), exact[3], "{round}");
        let stats = sealed_query_stats(&mut client, round).await;
        assert_eq!(index_cache_outcome(&stats), unfiltered_outcome(outcome), "{round}");
    }
}

fn read_parquet(path: &Path) -> Vec<RecordBatch> {
    let file = File::open(path).expect("open copied neighbors");
    let reader = ParquetRecordBatchReaderBuilder::try_new(file).expect("Parquet metadata").build().expect("reader");
    reader.map(|batch| batch.expect("copied batch")).collect()
}

fn vector_value(row: i64, dim: i64) -> f32 {
    ((row * (dim + 3) * 7_919 + row * row * (dim + 1)) % 1_000_003) as f32 / 1_000_003.0
}

/// Distinct points spread over the unit cube, so every search has one exact answer.
fn write_vectors(path: &Path, rows: i64) {
    let fields = std::iter::once(Field::new("id", DataType::Int64, false))
        .chain((0..8).map(|dim| Field::new(format!("d{dim}"), DataType::Float32, false)))
        .collect::<Vec<_>>();
    let schema = Arc::new(Schema::new(fields));
    let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(0..rows))];
    columns.extend(
        (0..8_i64).map(|dim| {
            Arc::new(Float32Array::from_iter_values((0..rows).map(|row| vector_value(row, dim)))) as ArrayRef
        }),
    );
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("vector batch");
    let mut writer = ArrowWriter::try_new(File::create(path).expect("create vectors"), schema, None).expect("writer");
    writer.write(&batch).expect("write vectors");
    writer.close().expect("finish vectors");
}

/// The points of [`write_vectors`] as one list column in row groups of 16,384.
fn write_list_vectors(path: &Path, rows: i64) {
    let vectors = ListArray::from_iter_primitive::<Float32Type, _, _>(
        (0..rows).map(|row| Some((0..8).map(move |dim| Some(vector_value(row, dim))))),
    );
    let ids: ArrayRef = Arc::new(Int64Array::from_iter_values(0..rows));
    let batch =
        RecordBatch::try_from_iter([("id", ids), ("vector", Arc::new(vectors) as ArrayRef)]).expect("vector batch");
    let properties = WriterProperties::builder().set_max_row_group_row_count(Some(16_384)).build();
    let file = File::create(path).expect("create vectors");
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(properties)).expect("writer");
    writer.write(&batch).expect("write vectors");
    writer.close().expect("finish vectors");
}

fn neighbor_ids(batches: &[RecordBatch]) -> Vec<i64> {
    batches
        .iter()
        .flat_map(|batch| {
            batch.column(0).as_any().downcast_ref::<Int64Array>().expect("Int64 neighbors").values().to_vec()
        })
        .collect()
}

/// The `vector_index_cache_rows` cell of one search over a whole table.
fn unfiltered_outcome(outcome: &str) -> String {
    format!(
        "outcome={outcome},bypass_reason=none,shard=none,shard_count=none,matching_rows=none,dataset_rows=none,exact_search=none"
    )
}

/// Reads the `vector_index_cache_rows` cell of the `[execution]` report without
/// the evicted bytes, which depend on the column copies in the cache.
fn index_cache_outcome(stats: &str) -> String {
    let (_, execution) = stats.split_once("\n[execution]\n").expect("execution section");
    let mut lines = execution.lines().filter(|line| !line.starts_with('#'));
    let column = lines
        .next()
        .and_then(|header| header.split('\t').position(|name| name == "vector_index_cache_rows"))
        .expect("index cache column");
    let cell = lines.next().and_then(|row| row.split('\t').nth(column)).expect("index cache cell");
    let rows = cell.split('|').map(|row| row.split_once(",evicted_bytes=").expect("evicted bytes").0);
    rows.collect::<Vec<_>>().join("|")
}

/// Polls `GetQueryStats` for a query or correlation ID until the attempt report seals.
async fn sealed_query_stats(client: &mut FlightSqlServiceClient<Channel>, id: &str) -> String {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let action = arrow_flight::Action { r#type: "GetQueryStats".to_string(), body: id.as_bytes().to_vec().into() };
        let mut results = client.do_action(action).await.expect("GetQueryStats action");
        let result = results.message().await.expect("GetQueryStats result").expect("one GetQueryStats result");
        let stats = String::from_utf8(result.body.to_vec()).expect("stats are UTF-8 text");
        if stats.contains("# sealed=true\n") {
            return stats;
        }
        assert!(Instant::now() < deadline, "stats never sealed:\n{stats}");
        sleep(Duration::from_millis(20)).await;
    }
}

async fn register_vector_views(client: &mut FlightSqlServiceClient<Channel>) {
    execute_batches(
        client,
        "CREATE VIEW dataset_vectors AS \
         SELECT CAST(0 AS BIGINT) AS item_id, CAST(0.0 AS REAL) AS d0, CAST(0.0 AS REAL) AS d1 \
         UNION ALL SELECT CAST(1 AS BIGINT), CAST(0.2 AS REAL), CAST(0.0 AS REAL) \
         UNION ALL SELECT CAST(2 AS BIGINT), CAST(10.0 AS REAL), CAST(10.0 AS REAL) \
         UNION ALL SELECT CAST(3 AS BIGINT), CAST(10.0 AS REAL), CAST(10.2 AS REAL)",
    )
    .await;
    // Half of these 32 rows trains the 16 entries of a 4-bit IVF-PQ codebook.
    let ivf_pq_rows = (0..32)
        .map(|row| {
            let (d0, d1) = if row < 16 { (0.0, 0.0) } else { (10.0, 10.0) };
            let offset = f64::from(row % 16) * 0.01;
            format!(
                "SELECT CAST({row} AS BIGINT) AS item_id, CAST({} AS REAL) AS d0, CAST({} AS REAL) AS d1",
                d0 + offset,
                d1 + offset
            )
        })
        .collect::<Vec<_>>()
        .join(" UNION ALL ");
    execute_batches(client, &format!("CREATE VIEW ivf_pq_vectors AS {ivf_pq_rows}")).await;
    execute_batches(
        client,
        "CREATE VIEW query_vectors AS \
         SELECT CAST(99 AS BIGINT) AS query_id, CAST(0.0 AS REAL) AS d0, CAST(0.0 AS REAL) AS d1",
    )
    .await;
}

fn warm_cuda_once() {
    static CUDA_WARM: OnceLock<()> = OnceLock::new();
    CUDA_WARM.get_or_init(|| {
        let _ = init_cuda_device(0);
    });
}

fn free_local_addr() -> (TcpListener, SocketAddr) {
    warm_cuda_once();
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
    let addr = listener.local_addr().expect("test listener address");
    (listener, addr)
}

struct ScopedServer {
    handle: JoinHandle<ServerResult<()>>,
}

impl ScopedServer {
    fn spawn(config: ServerConfig, listener: TcpListener) -> Self {
        Self { handle: tokio::spawn(async move { serve_with_listener(config, listener).await }) }
    }
}

impl Drop for ScopedServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn connect_with_retry(addr: SocketAddr) -> FlightSqlServiceClient<Channel> {
    let uri = format!("http://{addr}");
    let deadline = Instant::now() + Duration::from_secs(15);
    let mut backoff = Duration::from_millis(10);
    loop {
        match Endpoint::from_shared(uri.clone()).expect("Flight endpoint").connect().await {
            Ok(channel) => return FlightSqlServiceClient::new(channel),
            Err(error) if Instant::now() < deadline => {
                sleep(backoff).await;
                backoff = (backoff * 2).min(Duration::from_millis(500));
                let _ = error;
            },
            Err(error) => panic!("Flight SQL server did not accept connections at {addr}: {error:?}"),
        }
    }
}

async fn execute_batches(client: &mut FlightSqlServiceClient<Channel>, sql: &str) -> Vec<RecordBatch> {
    let info = client.execute(sql.to_string(), None).await.expect("Flight SQL statement");
    fetch_batches(client, info).await
}

async fn fetch_batches(client: &mut FlightSqlServiceClient<Channel>, info: FlightInfo) -> Vec<RecordBatch> {
    let ticket = info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).expect("statement ticket");
    client
        .do_get(ticket)
        .await
        .expect("Flight SQL result stream")
        .try_collect::<Vec<_>>()
        .await
        .expect("Flight SQL batches")
}

async fn execute_error_status(client: &mut FlightSqlServiceClient<Channel>, sql: &str) -> Status {
    let error = match client.execute(sql.to_string(), None).await {
        Ok(info) => {
            let ticket = info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).expect("statement ticket");
            match client.do_get(ticket).await {
                Ok(stream) => stream.try_collect::<Vec<_>>().await.expect_err("statement must fail"),
                Err(error) => error,
            }
        },
        Err(error) => error,
    };
    let FlightError::Tonic(status) = error else {
        panic!("expected a tonic Flight error, got {error:?}");
    };
    *status
}

fn single_batch(batches: &[RecordBatch]) -> &RecordBatch {
    assert_eq!(batches.len(), 1, "expected exactly one result batch");
    &batches[0]
}

fn assert_nonempty(batches: &[RecordBatch]) {
    assert!(batches.iter().map(RecordBatch::num_rows).sum::<usize>() > 0, "cuVS execution must return rows");
}
