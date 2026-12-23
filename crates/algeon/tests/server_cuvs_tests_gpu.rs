#[path = "support/server_gpu_fixture.rs"]
mod server_gpu_fixture;

use std::{
    net::{SocketAddr, TcpListener},
    sync::OnceLock,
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
    array::{Array, StringArray},
    record_batch::RecordBatch,
};
use arrow_flight::{error::FlightError, sql::client::FlightSqlServiceClient};
use futures::TryStreamExt;
use server_gpu_fixture::lock_async;
use tokio::{task::JoinHandle, time::sleep};
use tonic::{
    Status,
    transport::{Channel, Endpoint},
};

fn test_server_config() -> ServerConfig {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("server.toml");
    std::fs::write(&path, "[[admission.device_profiles]]\ndevice_ordinal = 0\n").expect("write server config");
    let path = path.to_string_lossy().into_owned();
    ServerConfig::from_vars([(ALGEON_SERVER_CONFIG_FILE_ENV, path)]).expect("explicit test device profile")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bounded_flight_sql_lists_and_executes_all_cuvs_operations() {
    let _guard = lock_async().await;
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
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
    let deadline = Instant::now() + Duration::from_secs(30);
    let stats = loop {
        let action =
            arrow_flight::Action { r#type: "GetQueryStats".to_string(), body: query_id.clone().into_bytes().into() };
        let mut results = client.do_action(action).await.expect("GetQueryStats action");
        let result = results.message().await.expect("GetQueryStats result").expect("one GetQueryStats result");
        let stats = String::from_utf8(result.body.to_vec()).expect("stats are UTF-8 text");
        if stats.contains("# sealed=true\n") {
            break stats;
        }
        assert!(Instant::now() < deadline, "stats never sealed:\n{stats}");
        sleep(Duration::from_millis(20)).await;
    };
    assert!(stats.contains("fact.rapids_library=cuvs\n"), "{stats}");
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
