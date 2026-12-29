use super::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn statement_update_invalid_sql_uses_server_error_presentation() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let error = client.execute_update("selekt 1".to_string(), None).await.unwrap_err();

    server.abort();

    let status = unwrap_flight_status(error);
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_query_id_metadata(&status);
    assert_error_metadata(&status, "sql_parse", "invalid_input", "permanent");
    assert_no_diagnostic_fields(status.message());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn statement_update_rejects_transaction_id_with_structured_error() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let txn_id = Bytes::from_static(b"fake-txn");
    let error = client
        .execute_update("CREATE VIEW tx_update_probe AS SELECT 1 AS x".to_string(), Some(txn_id))
        .await
        .unwrap_err();
    let status = unwrap_flight_status(error);
    assert_eq!(status.code(), Code::Unimplemented);
    assert_query_id_metadata(&status);
    assert_error_metadata(&status, "unsupported_operator", "unsupported", "permanent");
    assert!(status.message().contains("transactions are not supported"));
    assert_no_diagnostic_fields(status.message());

    let query_id = query_id_from_status(&status);
    let payload = get_query_stats_raw(&mut client, &query_id).await;
    assert!(payload.contains("# outcome=failed"), "{payload}");
    assert!(payload.contains("# sealed=true"), "{payload}");
    assert!(
        !payload.contains("# attempt_id="),
        "a DoPut preflight rejection has no attempt owner and must not retain an attempt-owned coordinator record: {payload}"
    );

    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn statement_update_rejects_select_without_side_effect_path() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let error = client.execute_update("SELECT 1 AS one".to_string(), None).await.unwrap_err();

    server.abort();

    let status = unwrap_flight_status(error);
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_query_id_metadata(&status);
    assert_error_metadata(&status, "invalid_request", "invalid_input", "permanent");
    assert!(status.message().contains("statement query endpoint"));
    assert_no_diagnostic_fields(status.message());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn statement_query_rejects_sql_prepare_namespace() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let error = client.execute("PREPARE local_stmt AS SELECT 1".to_string(), None).await.unwrap_err();

    server.abort();

    let status = unwrap_flight_status(error);
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_query_id_metadata(&status);
    assert_error_metadata(&status, "invalid_request", "invalid_input", "permanent");
    assert!(status.message().contains("SQL PREPARE"));
    assert_no_diagnostic_fields(status.message());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn statement_planning_errors_include_query_id_metadata() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let error = client.execute("selekt 1".to_string(), None).await.unwrap_err();

    server.abort();

    let FlightError::Tonic(status) = error else {
        panic!("expected tonic status, got {error:?}");
    };
    assert_eq!(status.code(), Code::InvalidArgument);
    let query_id = status.metadata().get(QUERY_ID_METADATA_KEY).expect("query_id metadata must be present");
    let query_id = query_id.to_str().expect("query_id metadata must be ASCII");
    assert!(!query_id.is_empty());
    assert_error_metadata(&status, "sql_parse", "invalid_input", "permanent");
    assert_no_diagnostic_fields(status.message());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_table_errors_remain_generic_planning_without_message_parsing() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let error = client.execute("select * from does_not_exist".to_string(), None).await.unwrap_err();

    server.abort();

    let FlightError::Tonic(status) = error else {
        panic!("expected tonic status, got {error:?}");
    };
    assert_eq!(status.code(), Code::InvalidArgument);
    let query_id = status.metadata().get(QUERY_ID_METADATA_KEY).expect("query_id metadata must be present");
    let query_id = query_id.to_str().expect("query_id metadata must be ASCII");
    assert!(!query_id.is_empty());
    assert_error_metadata(&status, "datafusion_planning", "planning", "permanent");
    assert!(status.message().contains("does_not_exist"));
    assert_no_diagnostic_fields(status.message());
}

#[cfg(not(feature = "cugraph"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn feature_off_cugraph_ticket_returns_structured_capability_error() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config_with_env(std::collections::BTreeMap::from([(
        "ALGEON_SERVER_CUGRAPH_ENABLED",
        "true".to_string(),
    )]));
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;
    execute_batches(
        &mut client,
        "CREATE VIEW feature_off_cugraph_edges AS \
         SELECT * FROM (VALUES (0::BIGINT, 1::BIGINT), (1::BIGINT, 2::BIGINT)) AS t(src, dst)",
    )
    .await;

    let flight_info = client
        .execute(
            "SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst FROM feature_off_cugraph_edges))".to_string(),
            None,
        )
        .await
        .expect("the enabled feature-off frontend must issue a statement ticket");
    let ticket = flight_info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
    let error = client
        .do_get(ticket)
        .await
        .expect("ticket execution must begin before the disabled executor rejects it")
        .try_collect::<Vec<_>>()
        .await
        .expect_err("feature-off cuGraph execution must reject through the Flight result stream");

    server.abort();

    let status = unwrap_flight_status(error);
    assert_eq!(status.code(), Code::Unimplemented);
    assert_query_id_metadata(&status);
    assert_error_metadata(&status, "unsupported_operator", "unsupported", "permanent");
    assert_eq!(
        status.metadata().get(ERROR_OPERATION_METADATA_KEY).and_then(|value| value.to_str().ok()),
        Some("algeon_datafusion.cugraph_sql.execute")
    );
    assert!(status.message().contains("cuGraph SQL execution requires the cugraph Cargo feature"));
    assert_no_diagnostic_fields(status.message());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn missing_column_errors_are_invalid_input_with_structured_code() {
    let (listener, addr) = free_local_addr();
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;

    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let error = client.execute("select missing from (select 1 as one) as t".to_string(), None).await.unwrap_err();

    server.abort();

    let status = unwrap_flight_status(error);
    assert_eq!(status.code(), Code::InvalidArgument);
    let query_id = status.metadata().get(QUERY_ID_METADATA_KEY).expect("query_id metadata must be present");
    let query_id = query_id.to_str().expect("query_id metadata must be ASCII");
    assert!(!query_id.is_empty());
    assert_error_metadata(&status, "field_not_found", "invalid_input", "permanent");
    assert!(status.message().contains("missing"), "missing field absent from message: {}", status.message());
    assert!(status.message().contains("one"), "valid field absent from message: {}", status.message());
    assert_no_diagnostic_fields(status.message());
}

#[test]
fn server_startup_rejects_a_device_memory_limit_above_owned_memory_with_the_figures() {
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    let limit_bytes: u64 = 1 << 50;
    config.gpu_device_profiles[0] = config.gpu_device_profiles[0]
        .clone()
        .with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes })
        .with_backend_reserve_bytes(0);
    let probe = GpuBackend::probe_device_capacity(0, GpuMemoryOwnership::WholeDeviceExclusive, 0)
        .expect("GPU lane provides device 0 for capacity probing");

    let error = backend_from_server_config(&config).expect_err("an unowned capacity must fail startup");

    assert_eq!(error.code(), ErrorCode::InvalidConfiguration);
    assert_eq!(error.fact_value("reason"), Some("explicit_capacity_exceeds_owned_capacity"));
    let message = error.message();
    assert!(message.starts_with("invalid server configuration: "), "{message}");
    assert!(message.contains(&format!("memory_limit_bytes is {}", bytes_with_gib(limit_bytes))), "{message}");
    assert!(
        message.contains(&format!(
            "the largest accepted memory_limit_bytes is {}",
            bytes_with_gib(probe.max_declarable_limit_bytes)
        )),
        "{message}"
    );
}

/// `EXPLAIN ANALYZE` runs the statement below it, so a write has to be refused
/// at any depth of `EXPLAIN`, not only as the outermost statement.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_write_inside_explain_is_refused_like_the_bare_write() {
    let (listener, addr) = free_local_addr();
    let dir = tempfile::tempdir().unwrap();
    let edges = dir.path().join("edges.parquet");
    write_update_edges_parquet(&edges);
    let sink = dir.path().join("sink");
    std::fs::create_dir(&sink).unwrap();
    write_update_edges_parquet(&sink.join("part-0.parquet"));
    let copied = dir.path().join("copied.parquet");
    // `native_required` rejects the sink operator when it plans, so only the
    // other modes get as far as writing.
    let mut config = test_server_config_with_env(std::collections::BTreeMap::from([(
        "ALGEON_SERVER_NATIVE_EXECUTION_MODE",
        "native_preferred".to_string(),
    )]));
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;
    for (table, location) in [("edges", edges.display().to_string()), ("sink", format!("{}/", sink.display()))] {
        let ddl = format!("CREATE EXTERNAL TABLE {table} STORED AS PARQUET LOCATION '{location}'");
        execute_batches(&mut client, &ddl).await;
    }

    let mut problems = Vec::new();
    for write in [
        format!("COPY (SELECT src FROM edges) TO '{}' STORED AS PARQUET", copied.display()),
        "INSERT INTO sink SELECT src, dst FROM edges".to_string(),
        "DELETE FROM sink WHERE src = 0".to_string(),
        "UPDATE sink SET dst = 9".to_string(),
    ] {
        for explain in [
            "",
            "EXPLAIN ",
            "EXPLAIN VERBOSE ",
            "EXPLAIN ANALYZE ",
            "EXPLAIN ANALYZE VERBOSE ",
            "EXPLAIN (ANALYZE) ",
            "EXPLAIN EXPLAIN ANALYZE ",
            "EXPLAIN ANALYZE EXPLAIN ANALYZE ",
        ] {
            let sql = format!("{explain}{write}");
            let statement = async {
                let info = client.execute(sql.clone(), None).await?;
                let ticket = info.endpoint[0].ticket.clone().unwrap();
                client.do_get(ticket).await?.try_collect::<Vec<_>>().await.map(drop)
            }
            .await;
            let prepared = client.prepare(sql.clone(), None).await.map(drop);
            for (channel, result, message) in [
                ("statement", statement, "Flight SQL statement query does not support DML or COPY statements"),
                ("prepared", prepared, "Flight SQL prepared DML and COPY statements are not supported"),
            ] {
                match result.map_err(unwrap_flight_status) {
                    Err(status) if status.message() == message => {
                        assert_error_metadata(&status, "unsupported_operator", "unsupported", "permanent");
                    },
                    other => problems.push(format!("{channel}, {sql}: {other:?}")),
                }
            }
            if copied.exists() || std::fs::read_dir(&sink).unwrap().count() != 1 {
                problems.push(format!("{sql}: a file was written by this or an earlier statement"));
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    server.abort();
}

/// The code, the kind, the gRPC code and a part of the message that a client
/// gets for a failed operation.
type ClientFailure = (&'static str, &'static str, Code, &'static str);

/// cuDF gives a zero divisor and a zero base with a negative exponent one
/// code, so they share a sentence.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_checked_operations_name_their_cause_on_the_gpu() {
    const FAILURE: ClientFailure = (
        "rapids_invalid_input",
        "invalid_input",
        Code::InvalidArgument,
        "the query divides by zero or raises zero to a negative power in a row whose operands are not null",
    );
    assert_failed_checked_operations("native_required", FAILURE, FAILURE).await;
}

/// DataFusion has a typed error for the zero divisor alone, so its message for
/// the zero base stays masked.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_failed_division_names_its_cause_on_datafusion() {
    assert_failed_checked_operations(
        "functions_only",
        (
            "invalid_request",
            "invalid_input",
            Code::InvalidArgument,
            "the query divides by zero in a row whose operands are not null",
        ),
        ("internal", "internal", Code::Internal, "internal server error"),
    )
    .await;
}

async fn assert_failed_checked_operations(mode: &str, division: ClientFailure, power: ClientFailure) {
    let (listener, addr) = free_local_addr();
    let env = std::collections::BTreeMap::from([("ALGEON_SERVER_NATIVE_EXECUTION_MODE", mode.to_string())]);
    let mut config = test_server_config_with_env(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    let dir = tempfile::tempdir().unwrap();
    write_update_edges_parquet(&dir.path().join("edges.parquet"));
    config.data_root = Some(dir.path().to_path_buf());
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    // A bound value stays out of the error, and the cause does not.
    for (sql, parameter, (code, kind, grpc_code, message), cause) in [
        ("SELECT 10 / src AS v FROM edges", None, division, "by zero"),
        ("SELECT $1 / src AS v FROM edges", Some(8675309), division, "by zero"),
        ("SELECT src FROM edges WHERE 10 % src = 1", None, division, "by zero"),
        ("SELECT CAST(10 AS DECIMAL(5, 2)) / CAST(src AS DECIMAL(5, 2)) AS v FROM edges", None, division, "by zero"),
        ("SELECT POWER(src, -1) AS v FROM edges", None, power, "zero raised to a negative power"),
    ] {
        let info = match parameter {
            None => client.execute(sql.to_string(), None).await.unwrap(),
            Some(value) => {
                let mut prepared = client.prepare(sql.to_string(), None).await.unwrap();
                let value = Arc::new(Int64Array::from(vec![value])) as ArrayRef;
                prepared.set_parameters(RecordBatch::try_from_iter([("p0", value)]).unwrap()).unwrap();
                prepared.execute().await.unwrap()
            },
        };
        let status = match client.do_get(info.endpoint[0].ticket.clone().unwrap()).await {
            Ok(stream) => unwrap_flight_status(stream.try_collect::<Vec<_>>().await.unwrap_err()),
            Err(error) => unwrap_flight_status(error),
        };
        assert_eq!(status.code(), grpc_code, "{sql}: {status:?}");
        assert_error_metadata(&status, code, kind, "permanent");
        assert!(status.message().contains(message), "{sql}: {}", status.message());
        assert!(!format!("{status:?}").contains("8675309"), "{sql}: {status:?}");
        if parameter.is_none() {
            let stats = get_query_stats_raw(&mut client, &query_id_from_status(&status)).await;
            assert!(stats.contains(cause), "{sql}: {stats}");
        }
    }
    server.abort();
}

/// A default gRPC client drops the whole status of a response whose metadata
/// exceeds its limit, so a caller's name of any length has to leave the code,
/// the reason and the facts of the rejection in it.
#[cfg(feature = "cugraph")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_very_long_name_leaves_the_rejection_within_the_metadata_limit_of_a_grpc_client() {
    use tonic::metadata::KeyAndValueRef;

    /// The soft limit of gRPC's C core, which counts 32 bytes more for each entry.
    const GRPC_METADATA_SOFT_LIMIT: usize = 8 * 1024;
    let (listener, addr) = free_local_addr();
    let env = std::collections::BTreeMap::from([("ALGEON_SERVER_CUGRAPH_ENABLED", "true".to_string())]);
    let mut config = test_server_config_with_env(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    const EDGES: &str = "(SELECT * FROM (VALUES (1, 2)) AS t(src, dst))";
    for name in ["n".repeat(70_000), "訂".repeat(3_000)] {
        for (sql, reason, cut) in [
            (
                format!("SELECT * FROM cugraph_pagerank(edges => {EDGES}, \"{name}\" => 1)"),
                Some("unknown_argument"),
                "argument",
            ),
            (format!("SELECT * FROM \"cugraph_{name}\"(edges => {EDGES})"), Some("unknown_gpu_function"), "message"),
            (
                format!(
                    "SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst, 1.0 AS \"{name}\" FROM {EDGES} AS e))"
                ),
                Some("unrecognized_relation_column"),
                "message",
            ),
            (
                format!("SELECT \"{name}\" FROM cugraph_pagerank(edges => {EDGES}) AS p"),
                Some("column_not_found"),
                "column",
            ),
        ] {
            let status = unwrap_flight_status(client.execute(sql, None).await.unwrap_err());
            let metadata = |key| status.metadata().get(key).map(|value| value.to_str().unwrap());
            assert!(metadata("x-algeon-error-code").is_some(), "{status:?}");
            assert!(metadata("x-algeon-query-id").is_some(), "{status:?}");
            assert_eq!(metadata("x-algeon-reason"), reason, "{status:?}");
            let omitted = metadata("x-algeon-omitted-facts").unwrap_or_default();
            assert!(omitted.split(',').any(|fact| fact == cut), "{cut}: {status:?}");
            assert!(status.message().contains("..."), "{status:?}");

            // Percent encoding gives a byte at most three.
            let entries = status.metadata().iter().map(|entry| match entry {
                KeyAndValueRef::Ascii(key, value) => key.as_str().len() + value.len() + 32,
                KeyAndValueRef::Binary(key, value) => key.as_str().len() + value.as_encoded_bytes().len() + 32,
            });
            let escaped = |byte: u8| if byte.is_ascii_graphic() { 1 } else { 3 };
            let message: usize = status.message().bytes().map(escaped).sum();
            assert!(entries.sum::<usize>() + message < GRPC_METADATA_SOFT_LIMIT, "{message}: {status:?}");
        }
    }
    server.abort();
}

/// Every rejection says in the log what is wrong by its code, its operation and
/// its log-safe facts. The names and the values that the caller wrote are in the
/// status and the query statistics.
#[cfg(all(feature = "cugraph", feature = "cuvs", feature = "cuml"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_rejection_writes_a_name_of_its_statement_to_the_log() {
    const NAME: &str = "zq_marker";
    const EDGES: &str = "(SELECT * FROM (VALUES (1, 2), (2, 3)) AS t(src, dst))";
    const VECTORS: &str = "(SELECT * FROM (VALUES (1, 0.5, 1.5), (2, 2.5, 3.5)) AS t(id, d0, d1))";
    let logs = CapturedLogs::default();
    let writer = logs.clone();
    // The most detailed filter that the error page gives. DataFusion logs whole
    // plans at `debug`.
    tracing_subscriber::fmt()
        .with_env_filter("info,algeon=debug")
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .init();
    let (listener, addr) = free_local_addr();
    let env = std::collections::BTreeMap::from(
        [("ALGEON_SERVER_NATIVE_EXECUTION_MODE", "native_required"), ("ALGEON_SERVER_CUGRAPH_ENABLED", "true")]
            .map(|(key, value)| (key, value.to_string())),
    );
    let mut config = test_server_config_with_env(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    let mut client = connect_with_retry(addr).await;

    let queries = [
        // DataFusion's parser and planner.
        format!("SELEC {NAME}"),
        format!("SELECT * FROM {NAME}"),
        format!("SELECT {NAME} FROM {EDGES} AS e"),
        format!("SELECT {NAME}(src) FROM {EDGES} AS e"),
        format!("SELECT a.src AS {NAME}, a.dst AS {NAME} FROM {EDGES} AS a"),
        format!("SELECT * FROM {EDGES} AS {NAME}, {EDGES} AS {NAME}"),
        format!("SELECT src + '{NAME}' FROM {EDGES} AS e"),
        // Names of a call.
        format!("SELECT * FROM cugraph_{NAME}(edges => {EDGES})"),
        format!("SELECT * FROM cuvs_{NAME}(input => {VECTORS})"),
        format!("SELECT * FROM cugraph_pagerank(edges => {EDGES}, {NAME} => 1)"),
        format!("SELECT * FROM cugraph_pagerank(edges => {EDGES}, {NAME} => {EDGES})"),
        format!("SELECT * FROM cuvs_kmeans(input => {VECTORS}, n_clusters => 1, metric => 'sqeuclidean', {NAME} => 1)"),
        format!("SELECT * FROM cuml_tsvd(input => {VECTORS}, n_components => 1, {NAME} => 1)"),
        // Values of a call.
        format!("SELECT * FROM cugraph_pagerank(edges => {EDGES}, construction_policy => '{NAME}')"),
        format!("SELECT * FROM cugraph_pagerank(edges => {EDGES}, alpha => '{NAME}')"),
        format!("SELECT * FROM cugraph_bfs(edges => {EDGES}, source_vertex => '{NAME}')"),
        format!("SELECT * FROM cuvs_kmeans(input => {VECTORS}, n_clusters => 1, metric => '{NAME}')"),
        format!("SELECT * FROM cuml_tsvd(input => {VECTORS}, n_components => '{NAME}')"),
        format!("SELECT * FROM cuml_forest_predict(input => {VECTORS}, model => '{NAME}', model_format => 'xgboost_json')"),
        // Columns of a relation.
        format!("SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst AS {NAME} FROM {EDGES} AS e))"),
        format!("SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst, 1.0 AS {NAME} FROM {EDGES} AS e))"),
        format!("SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst, '{NAME}' AS weight FROM {EDGES} AS e))"),
        format!(
            "SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst FROM {EDGES} AS e ORDER BY src + dst), \
             duplicate_edges => '{NAME}')"
        ),
        format!(
            "SELECT * FROM cuvs_kmeans(input => (SELECT id, CAST(d0 AS REAL) AS d0, d1 AS {NAME} FROM {VECTORS} AS v), \
             n_clusters => 1, metric => 'sqeuclidean')"
        ),
        format!(
            "SELECT * FROM cuvs_kmeans(input => (SELECT id, d0, '{NAME}' AS {NAME} FROM {VECTORS} AS v), \
             n_clusters => 1, metric => 'sqeuclidean')"
        ),
        format!(
            "SELECT * FROM cuvs_kmeans(input => (SELECT id, d0, make_array(d1) AS {NAME} FROM {VECTORS} AS v), \
             n_clusters => 1, metric => 'sqeuclidean')"
        ),
        format!(
            "SELECT * FROM cuvs_kmeans(input => (SELECT id, d0 FROM {VECTORS} AS v), n_clusters => 1, \
             metric => 'sqeuclidean', passthrough_columns => ['{NAME}'])"
        ),
        format!(
            "SELECT * FROM cuml_tsvd(input => (SELECT id, d0, '{NAME}' AS {NAME} FROM {VECTORS} AS v), n_components => 1)"
        ),
        // Values that fail while the call runs.
        "SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst, -1.0 AS weight FROM (VALUES (1, 2)) AS zq_marker(src, \
         dst)))"
            .to_string(),
        // Plans that need DataFusion.
        format!("SELECT {NAME}, median({NAME}) FROM (SELECT src AS {NAME} FROM {EDGES} AS e) AS e GROUP BY ROLLUP({NAME})"),
        format!("SELECT DATE '2024-01-01' + src * INTERVAL '1 day' AS {NAME} FROM {EDGES} AS {NAME}"),
        format!("SELECT CAST(CAST(src AS DOUBLE) AS VARCHAR) || '{NAME}' AS {NAME} FROM {EDGES} AS {NAME}"),
        // Metadata functions.
        format!("SELECT * FROM gpu_describe_function('{NAME}')"),
        format!("SELECT {NAME} FROM gpu_list_functions()"),
    ];
    let mut defects = Vec::new();
    for sql in &queries {
        for sql in [sql.clone(), format!("EXPLAIN GPU {sql}"), format!("EXPLAIN GPU VERBOSE {sql}")] {
            logs.take();
            let rejected = match client.execute(sql.clone(), None).await {
                Err(_) => true,
                Ok(info) => match client.do_get(info.endpoint[0].ticket.clone().unwrap()).await {
                    Err(_) => true,
                    Ok(stream) => stream.try_collect::<Vec<_>>().await.is_err(),
                },
            };
            let logs = logs.take();
            if !rejected && !sql.starts_with("EXPLAIN GPU") {
                defects.push(format!("not rejected: {sql}"));
            }
            if rejected && !logs.contains("converted adapter error to Flight SQL status") {
                defects.push(format!("not logged: {sql}: {logs}"));
            }
            defects.extend(logs.lines().filter(|line| line.contains(NAME)).map(|line| format!("{sql}: {line}")));
        }
    }
    assert!(defects.is_empty(), "{defects:#?}");
    server.abort();
}

#[derive(Clone, Default)]
struct CapturedLogs(Arc<std::sync::Mutex<Vec<u8>>>);

impl CapturedLogs {
    fn take(&self) -> String {
        String::from_utf8(std::mem::take(&mut *self.0.lock().unwrap())).unwrap()
    }
}

impl std::io::Write for CapturedLogs {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
