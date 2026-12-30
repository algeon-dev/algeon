use std::{
    collections::BTreeMap,
    fs,
    net::TcpListener,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use algeon::{
    backend::GpuMemoryOwnership,
    server::{
        ALGEON_SERVER_CONFIG_FILE_ENV, PREDICATE_ROLE_METADATA_KEY, REASON_METADATA_KEY, Result as ServerResult,
        ServerConfig, init_cuda_device, serve_with_listener,
    },
};
use arrow::{
    array::{Array, ArrayRef, BooleanArray, Float64Array, Int64Array, LargeStringArray, StringArray},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use arrow_flight::{error::FlightError, sql::client::FlightSqlServiceClient};
use futures::TryStreamExt;
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};
use server_gpu_fixture::lock_async;
use tokio::{task::JoinHandle, time::sleep};
use tonic::transport::{Channel, Endpoint};

#[path = "support/server_gpu_fixture.rs"]
mod server_gpu_fixture;

fn declare_test_gpu_ownership(config: &mut ServerConfig) {
    config.gpu_memory_ownership =
        config.gpu_devices().into_iter().map(|ordinal| (ordinal, GpuMemoryOwnership::WholeDeviceExclusive)).collect();
}

fn test_server_config(mut env: BTreeMap<&'static str, String>) -> ServerConfig {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("server.toml");
    fs::write(&path, "[[admission.device_profiles]]\ndevice_ordinal = 0\n").expect("write server config");
    env.insert(ALGEON_SERVER_CONFIG_FILE_ENV, path.to_string_lossy().into_owned());
    ServerConfig::from_vars(env).expect("explicit test device profile")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cugraph_dsl_metadata_and_dry_run_work_over_flight_sql_view() {
    let _guard = lock_async().await;
    let (listener, addr) = free_local_addr();
    let env = BTreeMap::from([("ALGEON_SERVER_CUGRAPH_ENABLED", "true".to_string())]);
    let mut config = test_server_config(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;
    let dir = unique_temp_dir("algeon-server-cugraph-flight");
    let parquet_path = dir.join("edges.parquet");
    write_edge_parquet(&parquet_path);

    execute_batches(
        &mut client,
        &format!("CREATE EXTERNAL TABLE raw_edges STORED AS PARQUET LOCATION '{}'", parquet_path.to_string_lossy()),
    )
    .await;
    execute_batches(&mut client, "CREATE VIEW target_edges AS SELECT src, dst, weight FROM raw_edges WHERE src >= 0")
        .await;

    let uuid_schema = "3f1c2b8e-6d4a-4e0b-9a7c-5b2d8e1f4a60";
    execute_batches(&mut client, &format!(r#"CREATE SCHEMA "{uuid_schema}""#)).await;
    execute_batches(
        &mut client,
        &format!(
            r#"CREATE EXTERNAL TABLE "{uuid_schema}".edgesummary STORED AS PARQUET LOCATION '{}'"#,
            parquet_path.to_string_lossy()
        ),
    )
    .await;

    let batches = execute_batches(
        &mut client,
        "SELECT function_name \
         FROM gpu_list_functions() \
         WHERE function_name IN ('cugraph_bfs', 'cugraph_pagerank') \
         ORDER BY function_name",
    )
    .await;
    let batch = single_batch(&batches);
    assert_eq!(string_value(batch, 0, 0), "cugraph_bfs");
    assert_eq!(string_value(batch, 0, 1), "cugraph_pagerank");

    let batches = execute_batches(
        &mut client,
        r#"SELECT valid, error_code, relations_resolved, details_json, would_execute_gpu
           FROM gpu_validate_call(
             'cugraph_bfs',
             '{"relations":{"edges":{"table":"target_edges"}},"options":{"source_vertex":0,"depth_limit":2}}'
           )"#,
    )
    .await;
    let batch = single_batch(&batches);
    assert!(bool_value(batch, 0, 0));
    assert!(is_null_value(batch, 1, 0));
    assert!(bool_value(batch, 2, 0));
    let details: serde_json::Value = serde_json::from_str(&string_value(batch, 3, 0)).unwrap();
    assert_eq!(details["edges"]["src_dtype"], "Int64");
    assert_eq!(details["edges"]["dst_dtype"], "Int64");
    assert_eq!(details["edges"]["weight_dtype"], "Float64");
    assert!(bool_value(batch, 4, 0));

    for table in [format!(r#""{uuid_schema}".edgesummary"#), format!(r#"datafusion."{uuid_schema}".edgesummary"#)] {
        let call = serde_json::json!({
            "relations": { "edges": { "table": table } },
            "options": {
                "source_vertex": 0,
            }
        })
        .to_string()
        .replace('\'', "''");
        let validated = execute_batches(
            &mut client,
            &format!("SELECT valid, error_code FROM gpu_validate_call('cugraph_bfs', '{call}')"),
        )
        .await;
        let validated = single_batch(&validated);
        assert!(bool_value(validated, 0, 0));
        assert!(is_null_value(validated, 1, 0));
    }

    for sql in [
        format!(
            r#"SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst, weight FROM "{uuid_schema}".edgesummary)) LIMIT 0"#
        ),
        format!(
            r#"SELECT * FROM cugraph_bfs(edges => (SELECT src, dst, weight FROM datafusion."{uuid_schema}".edgesummary), source_vertex => 0) LIMIT 0"#
        ),
    ] {
        client.execute(sql, None).await.unwrap().try_decode_schema().unwrap();
    }

    // A parameter filters the relation of a graph function.
    let sql = "SELECT * FROM cugraph_bfs(edges => (SELECT src, dst, weight FROM target_edges WHERE src >= $1), source_vertex => 0)";
    let mut prepared = client.prepare(sql.to_string(), None).await.unwrap();
    let parameters = RecordBatch::try_from_iter([("src", Arc::new(Int64Array::from(vec![0])) as ArrayRef)]).unwrap();
    prepared.set_parameters(parameters).unwrap();
    let info = prepared.execute().await.unwrap();
    let ticket = info.endpoint[0].ticket.clone().unwrap();
    let bound = client.do_get(ticket).await.unwrap().try_collect::<Vec<_>>().await.unwrap();
    let literal = execute_batches(&mut client, &sql.replace("$1", "0")).await;
    let rows = |batches: &[RecordBatch]| batches.iter().map(RecordBatch::num_rows).sum::<usize>();
    assert_eq!(rows(&bound), rows(&literal));
    assert!(rows(&bound) > 0);

    execute_batches(
        &mut client,
        r#"CREATE VIEW graph_hits AS
           SELECT *
           FROM cugraph_bfs(edges => (SELECT src, dst, weight FROM target_edges), source_vertex => 0, depth_limit => 2)"#,
    )
    .await;
    let schema = client
        .execute("SELECT vertex, distance FROM graph_hits LIMIT 0".to_string(), None)
        .await
        .unwrap()
        .try_decode_schema()
        .unwrap();

    for mode in ["", ", output_mode => 'vertices'"] {
        let sql = format!(
            "SELECT * FROM cugraph_bfs(edges => (SELECT src, dst FROM target_edges), source_vertex => 0{mode}) ORDER BY vertex"
        );
        let info = client.execute(sql, None).await.unwrap();
        let advertised = info.clone().try_decode_schema().unwrap();
        assert_eq!(
            advertised.fields().iter().map(|field| field.as_ref().clone()).collect::<Vec<_>>(),
            vec![
                Field::new("vertex", DataType::Int64, false),
                Field::new("distance", DataType::Int64, true),
                Field::new("predecessor", DataType::Int64, true),
                Field::new("reachable", DataType::Boolean, false),
            ]
        );
        let ticket = info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
        let batches = client.do_get(ticket).await.unwrap().try_collect::<Vec<_>>().await.unwrap();
        let batch = single_batch(&batches);
        assert_eq!(batch.schema().as_ref(), &advertised);
        assert_eq!(int64_column(batch, 0), vec![0, 1, 2, 3]);
        assert_eq!(int64_column(batch, 1), vec![0, 1, 2, 1]);
        assert!(batch.column(2).is_null(0));
        assert!((0..batch.num_rows()).all(|row| bool_value(batch, 3, row)));
    }

    server.abort();
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(schema.fields().len(), 2);
    assert_eq!(schema.field(0).name(), "vertex");
    assert_eq!(schema.field(1).name(), "distance");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cugraph_dsl_nullable_parquet_edge_schema_validates_over_flight_sql() {
    let _guard = lock_async().await;
    let (listener, addr) = free_local_addr();
    let env = BTreeMap::from([("ALGEON_SERVER_CUGRAPH_ENABLED", "true".to_string())]);
    let mut config = test_server_config(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;
    let dir = unique_temp_dir("algeon-server-cugraph-nullable-flight");
    let parquet_path = dir.join("edges.parquet");
    write_nullable_edge_parquet(&parquet_path);

    execute_batches(
        &mut client,
        &format!(
            "CREATE EXTERNAL TABLE nullable_edges STORED AS PARQUET LOCATION '{}'",
            parquet_path.to_string_lossy()
        ),
    )
    .await;

    let batches = execute_batches(
        &mut client,
        r#"SELECT valid, error_code, relations_resolved, details_json, would_execute_gpu
           FROM gpu_validate_call(
             'cugraph_bfs',
             '{"relations":{"edges":{"table":"nullable_edges"}},"options":{"source_vertex":0,"depth_limit":2}}'
           )"#,
    )
    .await;
    let batch = single_batch(&batches);

    server.abort();
    let _ = fs::remove_dir_all(&dir);

    assert!(bool_value(batch, 0, 0));
    assert!(is_null_value(batch, 1, 0));
    assert!(bool_value(batch, 2, 0));
    let details: serde_json::Value = serde_json::from_str(&string_value(batch, 3, 0)).unwrap();
    assert_eq!(details["edges"]["src_dtype"], "Int64");
    assert_eq!(details["edges"]["dst_dtype"], "Int64");
    assert_eq!(details["edges"]["weight_dtype"], "Float64");
    assert!(bool_value(batch, 4, 0));
}

/// A view over a graph call without an alias keeps the column names, types and
/// rows of the call. The server's catalog holds only what this test creates.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn view_over_a_cugraph_call_without_an_alias_returns_the_call_over_flight_sql() {
    let _guard = lock_async().await;
    let (listener, addr) = free_local_addr();
    let env = BTreeMap::from([
        ("ALGEON_SERVER_CUGRAPH_ENABLED", "true".to_string()),
        ("ALGEON_SERVER_NATIVE_EXECUTION_MODE", "native_required".to_string()),
    ]);
    let mut config = test_server_config(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let _server = ScopedServer::spawn(config, listener);
    let mut client = connect_with_retry(addr).await;
    let dir = ScopedTempDir::new("algeon-server-cugraph-view");
    let parquet_path = dir.path().join("edges.parquet");
    write_edge_parquet(&parquet_path);
    execute_batches(
        &mut client,
        &format!("CREATE EXTERNAL TABLE raw_edges STORED AS PARQUET LOCATION '{}'", parquet_path.to_string_lossy()),
    )
    .await;

    let call = "SELECT * FROM cugraph_personalized_pagerank(
                    edges => (SELECT src, dst, CAST(weight AS INT) AS weight FROM raw_edges),
                    personalization => (SELECT CAST(0 AS INT) AS vertex, 1 AS value))";
    execute_batches(&mut client, &format!("CREATE VIEW ranked AS {call}")).await;
    let direct = execute_batches(&mut client, &format!("{call} ORDER BY vertex")).await;
    let viewed = execute_batches(&mut client, "SELECT * FROM ranked ORDER BY vertex").await;
    let (direct, viewed) = (single_batch(&direct), single_batch(&viewed));
    let names = |batch: &RecordBatch| {
        batch
            .schema()
            .fields()
            .iter()
            .map(|field| (field.name().clone(), field.data_type().clone()))
            .collect::<Vec<_>>()
    };
    let expected = [("vertex".to_string(), DataType::Int64), ("value".to_string(), DataType::Float64)];
    assert_eq!(names(direct), expected);
    assert_eq!(names(viewed), expected);
    assert!(direct.num_rows() > 0);
    assert_eq!(int64_column(viewed, 0), int64_column(direct, 0));
    let scores = |batch: &RecordBatch| {
        batch.column(1).as_any().downcast_ref::<Float64Array>().unwrap().values().iter().copied().collect::<Vec<_>>()
    };
    for (viewed, direct) in scores(viewed).into_iter().zip(scores(direct)) {
        assert!((viewed - direct).abs() < 1e-9, "{viewed} != {direct}");
    }
    let qualified = execute_batches(&mut client, "SELECT ranked.vertex FROM ranked ORDER BY ranked.vertex").await;
    assert_eq!(int64_column(single_batch(&qualified), 0), int64_column(direct, 0));

    // A type error arrives with the flight info, and the rejection of a plan
    // that needs the CPU with the ticket.
    let type_error = client
        .execute(call.replace("CAST(0 AS INT)", "'a'"), None)
        .await
        .expect_err("a string seed on an integer graph")
        .to_string();
    for named in ["personalization column 'vertex'", "field 'vertex' has Arrow type `Utf8`"] {
        assert!(type_error.contains(named), "{type_error}");
    }
    let flight_info = client.execute("SELECT * FROM generate_series(1, 3)".to_string(), None).await.unwrap();
    let ticket = flight_info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
    let blocked = client.do_get(ticket).await.expect_err("generate_series runs on the CPU").to_string();
    assert!(blocked.contains("native_required mode rejected a plan"), "{blocked}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cugraph_bfs_path_uses_gpu_resident_join_side_inputs_over_flight_sql() {
    let _guard = lock_async().await;
    let (listener, addr) = free_local_addr();
    let env = BTreeMap::from([("ALGEON_SERVER_CUGRAPH_ENABLED", "true".to_string())]);
    let mut config = test_server_config(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let _server = ScopedServer::spawn(config, listener);
    let mut client = connect_with_retry(addr).await;
    let dir = ScopedTempDir::new("algeon-server-cugraph-bfs-gpu-sides");
    let edges_path = dir.path().join("edges.parquet");
    let source_candidates_path = dir.path().join("source_candidates.parquet");
    let source_keep_path = dir.path().join("source_keep.parquet");
    let target_candidates_path = dir.path().join("target_candidates.parquet");
    let target_keep_path = dir.path().join("target_keep.parquet");
    write_disconnected_edge_parquet(&edges_path);
    write_vertex_key_parquet(&source_candidates_path, "vertex_id", "keep_id", &[(0, 1), (10, 2), (99, 9)]);
    write_key_parquet(&source_keep_path, "keep_id", &[1, 2]);
    write_vertex_key_parquet(&target_candidates_path, "vertex_id", "keep_id", &[(3, 7), (11, 8)]);
    write_key_parquet(&target_keep_path, "keep_id", &[7]);

    execute_batches(
        &mut client,
        &format!("CREATE EXTERNAL TABLE raw_edges STORED AS PARQUET LOCATION '{}'", edges_path.to_string_lossy()),
    )
    .await;
    execute_batches(
        &mut client,
        &format!(
            "CREATE EXTERNAL TABLE source_candidates STORED AS PARQUET LOCATION '{}'",
            source_candidates_path.to_string_lossy()
        ),
    )
    .await;
    execute_batches(
        &mut client,
        &format!(
            "CREATE EXTERNAL TABLE source_keep STORED AS PARQUET LOCATION '{}'",
            source_keep_path.to_string_lossy()
        ),
    )
    .await;
    execute_batches(
        &mut client,
        &format!(
            "CREATE EXTERNAL TABLE target_candidates STORED AS PARQUET LOCATION '{}'",
            target_candidates_path.to_string_lossy()
        ),
    )
    .await;
    execute_batches(
        &mut client,
        &format!(
            "CREATE EXTERNAL TABLE target_keep STORED AS PARQUET LOCATION '{}'",
            target_keep_path.to_string_lossy()
        ),
    )
    .await;
    execute_batches(&mut client, "CREATE VIEW graph_edges AS SELECT src, dst, weight FROM raw_edges WHERE src >= 0")
        .await;
    execute_batches(
        &mut client,
        "CREATE VIEW bfs_sources AS \
         SELECT c.vertex_id \
         FROM source_candidates c \
         JOIN source_keep k ON c.keep_id = k.keep_id",
    )
    .await;
    execute_batches(
        &mut client,
        "CREATE VIEW bfs_targets AS \
         SELECT c.vertex_id \
         FROM target_candidates c \
         JOIN target_keep k ON c.keep_id = k.keep_id",
    )
    .await;

    let bfs_sql = r#"SELECT path_index, source, target, vertex, distance
           FROM cugraph_bfs(
             edges => (SELECT src, dst, weight FROM graph_edges),
             sources => (SELECT vertex_id AS vertex FROM bfs_sources),
             directed => true,
             renumber => true,
             construction_policy => 'raw_libcugraph',
             output_mode => 'path',
             target_vertices => (SELECT vertex_id AS vertex FROM bfs_targets)
           )
           ORDER BY path_index"#;
    let explain = execute_batches(&mut client, &format!("EXPLAIN {bfs_sql}")).await;
    let explain_text = string_values(&explain);
    assert!(
        explain_text.contains("CugraphAlgoExec"),
        "Flight SQL EXPLAIN should expose the cuGraph physical operator:\n{explain_text}",
    );
    assert!(
        explain_text.contains("predicate_source_count=2"),
        "Flight SQL EXPLAIN should show the source and target relation inputs:\n{explain_text}",
    );
    assert!(
        explain_text.matches("AlgeonNativeGpuProducerExec:").count() >= 3,
        "edge, source, and target relation inputs should all be planned as GPU-resident native producers:\n{explain_text}",
    );
    assert!(
        !explain_text.contains("HashJoinExec"),
        "join-backed BFS relation inputs should not fall back to a DataFusion join child:\n{explain_text}",
    );

    let batches = execute_batches(&mut client, bfs_sql).await;

    let batch = single_batch(&batches);
    assert_eq!(int64_column(batch, 0), vec![0, 1, 2]);
    assert_eq!(int64_column(batch, 1), vec![0, 0, 0]);
    assert_eq!(int64_column(batch, 2), vec![3, 3, 3]);
    assert_eq!(int64_column(batch, 3), vec![0, 2, 3]);
    assert_eq!(int64_column(batch, 4), vec![0, 1, 2]);

    execute_batches(&mut client, "CREATE VIEW missing_bfs_sources AS SELECT CAST(12345 AS BIGINT) AS vertex_id").await;
    let empty_bfs_sql = r#"SELECT path_index, source, target, vertex, distance
           FROM cugraph_bfs(
             edges => (SELECT src, dst, weight FROM graph_edges),
             sources => (SELECT vertex_id AS vertex FROM missing_bfs_sources),
             directed => true,
             renumber => true,
             construction_policy => 'raw_libcugraph',
             output_mode => 'path',
             target_vertices => (SELECT vertex_id AS vertex FROM bfs_targets)
           )
           ORDER BY path_index"#;
    let empty_flight_info = client.execute(empty_bfs_sql.to_string(), None).await.unwrap();
    let ticket = empty_flight_info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
    let empty_schema = empty_flight_info.try_decode_schema().unwrap();
    let empty_batches = client.do_get(ticket).await.unwrap().try_collect::<Vec<_>>().await.unwrap();
    assert_eq!(empty_batches.iter().map(|batch| batch.num_rows()).sum::<usize>(), 0);
    assert_eq!(empty_schema.field(0).name(), "path_index");
    assert_eq!(empty_schema.field(4).name(), "distance");

    execute_batches(
        &mut client,
        "CREATE VIEW partial_bfs_sources AS \
         SELECT CAST(0 AS BIGINT) AS vertex_id \
         UNION ALL \
         SELECT CAST(12345 AS BIGINT) AS vertex_id",
    )
    .await;
    let partial_error_sql = r#"SELECT path_index, source, target, vertex, distance
           FROM cugraph_bfs(
             edges => (SELECT src, dst, weight FROM graph_edges),
             sources => (SELECT vertex_id AS vertex FROM partial_bfs_sources),
             directed => true,
             renumber => true,
             construction_policy => 'raw_libcugraph',
             output_mode => 'path',
             target_vertices => (SELECT vertex_id AS vertex FROM bfs_targets)
           )
           ORDER BY path_index"#;
    let partial_flight_info = client.execute(partial_error_sql.to_string(), None).await.unwrap();
    let ticket = partial_flight_info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
    let error = client.do_get(ticket).await.unwrap().try_collect::<Vec<_>>().await.unwrap_err();
    let FlightError::Tonic(status) = error else {
        panic!("expected tonic Flight error, got {error:?}");
    };
    assert_eq!(
        status.metadata().get(REASON_METADATA_KEY).and_then(|value| value.to_str().ok()),
        Some("partial_source_vertices_absent"),
        "Flight SQL error reason trailer",
    );

    execute_batches(&mut client, "CREATE VIEW empty_bfs_sources AS SELECT CAST(0 AS BIGINT) AS vertex_id WHERE 1 = 0")
        .await;
    execute_batches(&mut client, "CREATE VIEW bad_included_vertices AS SELECT CAST(12345 AS BIGINT) AS vertex_id")
        .await;
    let bad_predicate_sql = r#"SELECT path_index, source, target, vertex, distance
           FROM cugraph_bfs(
             edges => (SELECT src, dst, weight FROM graph_edges),
             sources => (SELECT vertex_id AS vertex FROM empty_bfs_sources),
             directed => true,
             renumber => true,
             construction_policy => 'raw_libcugraph',
             include_vertices => (SELECT vertex_id AS vertex FROM bad_included_vertices),
             output_mode => 'path',
             target_vertices => (SELECT vertex_id AS vertex FROM bfs_targets)
           )
           ORDER BY path_index"#;
    let bad_predicate_flight_info = client.execute(bad_predicate_sql.to_string(), None).await.unwrap();
    let ticket = bad_predicate_flight_info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
    let error = client.do_get(ticket).await.unwrap().try_collect::<Vec<_>>().await.unwrap_err();
    let FlightError::Tonic(status) = error else {
        panic!("expected tonic Flight error, got {error:?}");
    };
    assert_eq!(
        status.metadata().get(REASON_METADATA_KEY).and_then(|value| value.to_str().ok()),
        Some("predicate_vertices_absent"),
        "Flight SQL error reason trailer",
    );
    assert_eq!(
        status.metadata().get(PREDICATE_ROLE_METADATA_KEY).and_then(|value| value.to_str().ok()),
        Some("include_vertices"),
        "Flight SQL error predicate-role trailer",
    );
}

/// Warm the process-wide CUDA context exactly once. The first CUDA call pays a
/// multi-second `cuInit()` cost; doing it here (every test reserves an address
/// before spawning a server) keeps that cost off each server's connect window,
/// and the `OnceLock` collapses concurrent callers onto a single init.
fn warm_cuda_once() {
    static CUDA_WARM: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    CUDA_WARM.get_or_init(|| {
        // Best-effort: serve_with_listener re-runs (and surfaces) any error.
        let _ = init_cuda_device(0);
    });
}

/// Reserve a loopback port and hand back the live listener so the caller can
/// pass it straight to `serve_with_listener`. Keeping the socket bound closes
/// the bind/serve gap where a parallel test could steal the port.
fn free_local_addr() -> (TcpListener, std::net::SocketAddr) {
    warm_cuda_once();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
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

struct ScopedTempDir {
    path: PathBuf,
}

impl ScopedTempDir {
    fn new(prefix: &str) -> Self {
        Self { path: unique_temp_dir(prefix) }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn unique_temp_dir(prefix: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_edge_parquet(path: &Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("src", DataType::Int64, false),
        Field::new("dst", DataType::Int64, false),
        Field::new("weight", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0_i64, 1, 0])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1_i64, 2, 3])) as ArrayRef,
            Arc::new(Float64Array::from(vec![1.0_f64, 1.0, 1.0])) as ArrayRef,
        ],
    )
    .unwrap();
    let file = fs::File::create(path).unwrap();
    let props = WriterProperties::builder().build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn write_nullable_edge_parquet(path: &Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("src", DataType::Int64, true),
        Field::new("dst", DataType::Int64, true),
        Field::new("weight", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0_i64, 1, 0])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1_i64, 2, 3])) as ArrayRef,
            Arc::new(Float64Array::from(vec![1.0_f64, 1.0, 1.0])) as ArrayRef,
        ],
    )
    .unwrap();
    let file = fs::File::create(path).unwrap();
    let props = WriterProperties::builder().build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn write_disconnected_edge_parquet(path: &Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("src", DataType::Int64, false),
        Field::new("dst", DataType::Int64, false),
        Field::new("weight", DataType::Float64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![0_i64, 0, 2, 10, 99])) as ArrayRef,
            Arc::new(Int64Array::from(vec![1_i64, 2, 3, 11, 3])) as ArrayRef,
            Arc::new(Float64Array::from(vec![1.0_f64, 1.0, 1.0, 1.0, 1.0])) as ArrayRef,
        ],
    )
    .unwrap();
    let file = fs::File::create(path).unwrap();
    let props = WriterProperties::builder().build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn write_vertex_key_parquet(path: &Path, vertex_col: &str, key_col: &str, rows: &[(i64, i64)]) {
    let schema = Arc::new(Schema::new(vec![
        Field::new(vertex_col, DataType::Int64, false),
        Field::new(key_col, DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(rows.iter().map(|(vertex, _)| *vertex).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(Int64Array::from(rows.iter().map(|(_, key)| *key).collect::<Vec<_>>())) as ArrayRef,
        ],
    )
    .unwrap();
    let file = fs::File::create(path).unwrap();
    let props = WriterProperties::builder().build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn write_key_parquet(path: &Path, key_col: &str, keys: &[i64]) {
    let schema = Arc::new(Schema::new(vec![Field::new(key_col, DataType::Int64, false)]));
    let batch =
        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(keys.to_vec())) as ArrayRef]).unwrap();
    let file = fs::File::create(path).unwrap();
    let props = WriterProperties::builder().build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

async fn connect_with_retry(addr: std::net::SocketAddr) -> FlightSqlServiceClient<Channel> {
    let uri = format!("http://{addr}");
    let deadline = std::time::Instant::now() + Duration::from_secs(15);
    let mut backoff = Duration::from_millis(10);
    loop {
        match Endpoint::from_shared(uri.clone()).unwrap().connect().await {
            Ok(channel) => return FlightSqlServiceClient::new(channel),
            Err(error) => {
                if std::time::Instant::now() >= deadline {
                    panic!("Flight SQL server did not accept connections at {addr} within 15s: {error:?}");
                }
                sleep(backoff).await;
                backoff = (backoff * 2).min(Duration::from_millis(500));
            },
        }
    }
}

async fn execute_batches(client: &mut FlightSqlServiceClient<Channel>, sql: &str) -> Vec<RecordBatch> {
    let flight_info = client.execute(sql.to_string(), None).await.unwrap();
    let ticket = flight_info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
    client.do_get(ticket).await.unwrap().try_collect::<Vec<_>>().await.unwrap()
}

fn single_batch(batches: &[RecordBatch]) -> &RecordBatch {
    assert_eq!(batches.len(), 1);
    &batches[0]
}

fn string_value(batch: &RecordBatch, column: usize, row: usize) -> String {
    batch
        .column(column)
        .as_any()
        .downcast_ref::<StringArray>()
        .expect("column must be StringArray")
        .value(row)
        .to_string()
}

fn string_values(batches: &[RecordBatch]) -> String {
    let mut values = Vec::new();
    for batch in batches {
        for column in batch.columns() {
            if let Some(strings) = column.as_any().downcast_ref::<StringArray>() {
                values.extend((0..strings.len()).map(|row| strings.value(row).to_string()));
            } else if let Some(strings) = column.as_any().downcast_ref::<LargeStringArray>() {
                values.extend((0..strings.len()).map(|row| strings.value(row).to_string()));
            }
        }
    }
    values.join("\n")
}

fn bool_value(batch: &RecordBatch, column: usize, row: usize) -> bool {
    batch.column(column).as_any().downcast_ref::<BooleanArray>().expect("column must be BooleanArray").value(row)
}

fn is_null_value(batch: &RecordBatch, column: usize, row: usize) -> bool {
    batch.column(column).is_null(row)
}

fn int64_column(batch: &RecordBatch, column: usize) -> Vec<i64> {
    let array = batch.column(column).as_any().downcast_ref::<Int64Array>().expect("column must be Int64Array");
    (0..array.len()).map(|row| array.value(row)).collect()
}
