#[cfg(feature = "cuvs")]
use arrow::{array::ListArray, datatypes::Float32Type};

use super::*;

fn row(values: Vec<ArrayRef>) -> RecordBatch {
    RecordBatch::try_from_iter(values.into_iter().enumerate().map(|(index, value)| (format!("p{index}"), value)))
        .unwrap()
}

fn int(value: i64) -> ArrayRef {
    Arc::new(Int64Array::from(vec![value]))
}

fn text(value: &str) -> ArrayRef {
    Arc::new(StringArray::from(vec![value]))
}

async fn fetch_ints(client: &mut FlightSqlServiceClient<Channel>, info: FlightInfo) -> Vec<i64> {
    let (_schema, batches) = execute_flight_info_with_stream_schema(client, info).await;
    let column = |batch: &RecordBatch| batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().to_vec();
    batches.iter().flat_map(column).collect()
}

/// Serves `edges` with the rows (src, dst) = (0, 1), (1, 2) in the strict GPU
/// mode, which fails a query that does not run on the GPU.
async fn strict_edges_server() -> (tempfile::TempDir, JoinHandle<ServerResult<()>>, FlightSqlServiceClient<Channel>) {
    let (listener, addr) = free_local_addr();
    let env =
        std::collections::BTreeMap::from([("ALGEON_SERVER_NATIVE_EXECUTION_MODE", "native_required".to_string())]);
    let mut config = test_server_config_with_env(env);
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    let dir = tempfile::tempdir().unwrap();
    write_update_edges_parquet(&dir.path().join("edges.parquet"));
    config.data_root = Some(dir.path().to_path_buf());
    let server = tokio::spawn(async move { serve_with_listener(config, listener).await });
    (dir, server, connect_with_retry(addr).await)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_bound_query_runs_on_the_gpu_and_can_be_bound_again() {
    let (_dir, server, mut client) = strict_edges_server().await;

    let mut prepared = client.prepare("SELECT dst FROM edges WHERE src = $1".to_string(), None).await.unwrap();
    let parameters = prepared.parameter_schema().unwrap();
    assert_eq!(parameters.fields().len(), 1);
    assert_eq!(parameters.field(0).data_type(), &DataType::Int64);
    assert_eq!(prepared.dataset_schema().unwrap().field(0).data_type(), &DataType::Int64);

    prepared.set_parameters(row(vec![int(0)])).unwrap();
    for _ in 0..2 {
        let info = prepared.execute().await.unwrap();
        let query_id = query_id_from_statement_flight_info(&info);
        assert_eq!(fetch_ints(&mut client, info).await, [1]);
        assert_single_sealed_attempt_report(&get_query_stats_raw(&mut client, &query_id).await);
    }
    // The client may send another integer width than the column has.
    prepared.set_parameters(row(vec![Arc::new(Int32Array::from(vec![1]))])).unwrap();
    let info = prepared.execute().await.unwrap();
    assert_eq!(fetch_ints(&mut client, info).await, [2]);

    // `?` counts in text order, although the syntax tree puts LIMIT first.
    let mut page =
        client.prepare("SELECT dst FROM edges ORDER BY src OFFSET ? LIMIT ?".to_string(), None).await.unwrap();
    assert_eq!(page.parameter_schema().unwrap().fields().len(), 2);
    page.set_parameters(row(vec![int(1), int(5)])).unwrap();
    let info = page.execute().await.unwrap();
    assert_eq!(fetch_ints(&mut client, info).await, [2]);

    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_ticket_keeps_the_binding_it_was_issued_with() {
    let (_dir, server, mut client) = strict_edges_server().await;
    let mut prepared = client.prepare("SELECT dst FROM edges WHERE src = ?".to_string(), None).await.unwrap();

    prepared.set_parameters(row(vec![int(0)])).unwrap();
    let first = prepared.execute().await.unwrap();
    prepared.set_parameters(row(vec![int(1)])).unwrap();
    let second = prepared.execute().await.unwrap();

    assert_eq!(fetch_ints(&mut client, first).await, [1]);
    assert_eq!(fetch_ints(&mut client, second).await, [2]);
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unusable_bindings_fail_without_repeating_the_value() {
    let (_dir, server, mut client) = strict_edges_server().await;
    let mut prepared = client.prepare("SELECT dst FROM edges WHERE src = $1".to_string(), None).await.unwrap();

    let missing = unwrap_flight_status(prepared.execute().await.unwrap_err());
    assert!(missing.message().contains("bind its parameters with DoPut"), "{missing:?}");
    assert_error_metadata(&missing, "invalid_request", "invalid_input", "permanent");

    let two_rows = RecordBatch::try_from_iter([("p0", Arc::new(Int64Array::from(vec![0, 1])) as ArrayRef)]).unwrap();
    let cases = [
        (row(vec![int(0), int(1)]), "takes 1 parameters, got 2"),
        (two_rows, "exactly one parameter row, got 2"),
        (row(vec![text("secret-value")]), "parameter $1 has type Utf8 and does not convert to Int64"),
        (row(vec![Arc::new(Float64Array::from(vec![8675309.5]))]), "has type Float64 and does not convert to Int64"),
        (row(vec![text(&"x".repeat(2 * 1024 * 1024))]), "larger than 1048576 bytes"),
    ];
    for (binding, expected) in cases {
        prepared.set_parameters(binding).unwrap();
        let status = unwrap_flight_status(prepared.execute().await.expect_err(expected));
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert_error_metadata(&status, "invalid_request", "invalid_input", "permanent");
        assert!(status.message().contains(expected), "{status:?}");
        let stats = get_query_stats_raw(&mut client, &query_id_from_status(&status)).await;
        for output in [status.message(), &stats] {
            assert!(!output.contains("secret-value") && !output.contains("8675309"), "{output}");
        }
    }

    // A rejected row leaves the handle usable.
    prepared.set_parameters(row(vec![int(1)])).unwrap();
    let info = prepared.execute().await.unwrap();
    assert_eq!(fetch_ints(&mut client, info).await, [2]);

    // A DDL statement has no parameters, whichever call carries them.
    let mut view = client.prepare("CREATE VIEW v AS SELECT src FROM edges".to_string(), None).await.unwrap();
    view.set_parameters(row(vec![int(1)])).unwrap();
    let status = unwrap_flight_status(view.execute_update().await.unwrap_err());
    assert!(status.message().contains("takes 0 parameters, got 1"), "{status:?}");
    server.abort();
}

/// The outcome of one bound execution and the query stats it leaves.
async fn run_bound(
    client: &mut FlightSqlServiceClient<Channel>,
    sql: &str,
    value: ArrayRef,
) -> (std::result::Result<(), tonic::Status>, String) {
    let mut prepared = client.prepare(sql.to_string(), None).await.unwrap();
    prepared.set_parameters(row(vec![value])).unwrap();
    let (outcome, query_id) = match prepared.execute().await {
        Ok(info) => {
            let query_id = query_id_from_statement_flight_info(&info);
            let ticket = info.endpoint[0].ticket.clone().unwrap();
            let outcome = match client.do_get(ticket).await {
                Ok(stream) => stream.try_collect::<Vec<_>>().await.map(drop),
                Err(error) => Err(error),
            };
            (outcome.map_err(unwrap_flight_status), query_id)
        },
        Err(error) => {
            let status = unwrap_flight_status(error);
            let query_id = query_id_from_status(&status);
            (Err(status), query_id)
        },
    };
    // The diagnostics and the native metrics are retained once the report seals.
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let stats = get_query_stats_raw(client, &query_id).await;
        if stats.contains("# sealed=true\n") {
            return (outcome, stats);
        }
        assert!(Instant::now() < deadline, "stats never sealed:\n{stats}");
        sleep(Duration::from_millis(20)).await;
    }
}

/// A bound value is a literal of the plan, so the texts that render or quote
/// a literal must leave it out: rejected expressions, DataFusion and Arrow
/// messages, and the plan in the query stats.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn planned_and_failed_queries_do_not_show_bound_values() {
    const OMITTED: &str = "the underlying message is omitted because it can quote a bound parameter value";
    let (_dir, server, mut client) = strict_edges_server().await;
    let failures = [
        ("SELECT make_array(src, $1) AS a FROM edges", int(8675309), "make_array in `make_array(src, ?)`", ""),
        ("SELECT src FROM edges WHERE CAST(dst AS VARCHAR) ~ $1", text("secret-value("), OMITTED, OMITTED),
        ("SELECT src FROM edges LIMIT $1", int(-8675309), OMITTED, OMITTED),
        // Constant folding casts a value derived from the bound one.
        ("SELECT src FROM edges WHERE src = CAST(upper($1) AS BIGINT)", text("secret-value"), "GetQueryStats", OMITTED),
        // DataFusion names the column of a computed join key after its expression.
        (
            "SELECT a.src FROM edges a JOIN edges b ON make_array(a.src, $1) = make_array(b.dst, $1)",
            int(8675309),
            "`left join key 1` of type List",
            "",
        ),
    ];
    for (sql, value, message, diagnostic) in failures {
        let (outcome, stats) = run_bound(&mut client, sql, value).await;
        let status = outcome.expect_err(sql);
        assert!(status.message().contains(message), "{sql}: {status:?}");
        assert!(stats.contains(diagnostic), "{sql}: {stats}");
        for output in [status.message(), &stats].map(str::to_lowercase) {
            assert!(!output.contains("secret-value") && !output.contains("8675309"), "{sql}: {output}");
        }
    }

    for sql in [
        "SELECT dst FROM edges WHERE src < $1",
        "SELECT dst + $1 AS n FROM edges LIMIT 1",
        "SELECT a.src FROM edges a JOIN edges b ON a.src + $1 = b.dst + $1",
    ] {
        let (outcome, stats) = run_bound(&mut client, sql, int(8675309)).await;
        outcome.expect(sql);
        assert!(stats.contains("\n[physical_plan]\nNativeAdmissionExec\n  AlgeonNativeExec\n"), "{stats}");
        assert!(!stats.contains("8675309"), "{sql}: {stats}");
    }

    // The literals of a statement without parameters stay.
    let sql = "SELECT make_array(src, 8675309) AS a FROM edges";
    let info = client.execute(sql.to_string(), None).await.unwrap();
    let status = unwrap_flight_status(client.do_get(info.endpoint[0].ticket.clone().unwrap()).await.unwrap_err());
    assert!(status.message().contains("`make_array(src, 8675309)`"), "{status:?}");
    server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn placeholders_outside_prepared_queries_are_rejected() {
    let (_dir, server, mut client) = strict_edges_server().await;
    let mut rejected = Vec::new();
    for sql in ["SELECT dst FROM edges WHERE src = $1", "SELECT dst FROM edges WHERE src = ?", "EXPLAIN GPU SELECT $1"]
    {
        let error = client.execute(sql.to_string(), None).await.expect_err(sql);
        rejected.push((error, "accepted only in prepared queries"));
    }
    let ddl = "CREATE VIEW v AS SELECT dst FROM edges WHERE src = $1";
    rejected.push((client.execute_update(ddl.to_string(), None).await.unwrap_err(), "DDL does not accept"));
    for (sql, expected) in [
        (ddl, "DDL does not accept placeholders"),
        ("SELECT dst FROM edges WHERE src = $1 OR src = ?", "write every placeholder as `?`"),
        ("SELECT dst FROM edges WHERE src = $source", "write every placeholder as `?`"),
        ("SELECT dst FROM edges WHERE src = $2", "numbered from `$1` without gaps"),
    ] {
        rejected.push((client.prepare(sql.to_string(), None).await.map(drop).expect_err(sql), expected));
    }
    for (error, expected) in rejected {
        let status = unwrap_flight_status(error);
        assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
        assert_error_metadata(&status, "invalid_request", "invalid_input", "permanent");
        assert!(status.message().contains(expected), "{expected}: {status:?}");
    }
    server.abort();
}

/// Metadata statements plan in another session than data statements.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metadata_queries_and_unknown_types_accept_parameters() {
    let (_dir, server, mut client) = strict_edges_server().await;

    let sql = "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = $1";
    let mut tables = client.prepare(sql.to_string(), None).await.unwrap();
    tables.set_parameters(row(vec![text("edges")])).unwrap();
    let info = tables.execute().await.unwrap();
    assert_eq!(fetch_ints(&mut client, info).await, [1]);

    let mut untyped = client.prepare("SELECT $1 AS v".to_string(), None).await.unwrap();
    assert_eq!(untyped.parameter_schema().unwrap().field(0).data_type(), &DataType::Null);
    untyped.set_parameters(row(vec![int(7)])).unwrap();
    let info = untyped.execute().await.unwrap();
    assert_eq!(info.clone().try_decode_schema().unwrap().field(0).data_type(), &DataType::Int64);
    assert_eq!(fetch_ints(&mut client, info).await, [7]);
    server.abort();
}

/// Each case prepares once and executes with two bindings, so a value that was
/// read at `prepare` or kept from the first execution gives a wrong result.
#[cfg(all(feature = "cugraph", feature = "cuml", feature = "cuvs"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gpu_function_options_accept_parameters() {
    let (_dir, server, mut client) = strict_edges_server().await;

    let mut bfs = client
        .prepare(
            "SELECT vertex FROM cugraph_bfs(edges => (SELECT src, dst FROM edges), source_vertex => $1) \
             WHERE distance >= 0 ORDER BY vertex"
                .to_string(),
            None,
        )
        .await
        .unwrap();
    assert_eq!(bfs.parameter_schema().unwrap().field(0).data_type(), &DataType::Int64);
    for (source, reached) in [(0, vec![0, 1, 2]), (1, vec![1, 2])] {
        bfs.set_parameters(row(vec![int(source)])).unwrap();
        let info = bfs.execute().await.unwrap();
        assert_eq!(fetch_ints(&mut client, info).await, reached);
    }

    let mut tsvd = client
        .prepare(
            "SELECT COUNT(*) FROM cuml_tsvd(\
                 input => (SELECT src AS id, CAST(src AS FLOAT) AS x, CAST(dst AS FLOAT) AS y FROM edges), \
                 n_components => 1, tolerance => $1)"
                .to_string(),
            None,
        )
        .await
        .unwrap();
    assert_eq!(tsvd.parameter_schema().unwrap().field(0).data_type(), &DataType::Float64);
    tsvd.set_parameters(row(vec![Arc::new(Float64Array::from(vec![1e-5]))])).unwrap();
    let info = tsvd.execute().await.unwrap();
    assert_eq!(fetch_ints(&mut client, info).await, [2]);
    tsvd.set_parameters(row(vec![Arc::new(Float64Array::from(vec![-1.0]))])).unwrap();
    let status = unwrap_flight_status(tsvd.execute().await.unwrap_err());
    assert!(status.message().contains("'tolerance'"), "{status:?}");

    let error = client
        .prepare(
            "SELECT * FROM cuvs_pca(\
                 input => (SELECT src AS id, CAST(src AS FLOAT) AS x, CAST(dst AS FLOAT) AS y FROM edges), \
                 n_components => $1)"
                .to_string(),
            None,
        )
        .await
        .map(drop)
        .unwrap_err();
    let status = unwrap_flight_status(error);
    assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
    assert!(status.message().contains("'n_components'"), "{status:?}");
    server.abort();
}

/// Runs a statement without parameters to its end.
#[cfg(all(feature = "cugraph", feature = "cuml", feature = "cuvs"))]
async fn run(client: &mut FlightSqlServiceClient<Channel>, sql: &str) -> std::result::Result<Vec<i64>, tonic::Status> {
    let info = client.execute(sql.to_string(), None).await.map_err(unwrap_flight_status)?;
    let stream = client.do_get(info.endpoint[0].ticket.clone().unwrap()).await.map_err(unwrap_flight_status)?;
    let batches = stream.try_collect::<Vec<_>>().await.map_err(unwrap_flight_status)?;
    let column = |batch: &RecordBatch| batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().to_vec();
    Ok(batches.iter().flat_map(column).collect())
}

/// The metadata keys of the solver options of a non-convergence error.
#[cfg(all(feature = "cugraph", feature = "cuml", feature = "cuvs"))]
const SOLVER_METADATA: [&str; 3] = ["x-algeon-iterations", "x-algeon-max-iterations", "x-algeon-tolerance"];

#[cfg(all(feature = "cugraph", feature = "cuml", feature = "cuvs"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn options_that_prevent_silent_wrong_results_apply_over_flight_sql() {
    let (_dir, server, mut client) = strict_edges_server().await;

    // The edge (0, 1) occurs twice, with the weights 5 and 1.
    let sssp = |option: &str| {
        format!(
            "SELECT CAST(distance AS BIGINT) AS distance FROM cugraph_sssp(\
                 edges => (SELECT src, dst, CAST(5 AS DOUBLE) AS weight FROM edges \
                           UNION ALL SELECT src, dst, CAST(1 AS DOUBLE) AS weight FROM edges WHERE src = 0), \
                 source_vertex => 0{option}) ORDER BY distance"
        )
    };
    assert_eq!(run(&mut client, &sssp(", duplicate_edges => 'sum'")).await.unwrap(), [0, 6, 11]);
    let status = run(&mut client, &sssp("")).await.unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
    assert!(status.message().contains("duplicate_edges"), "{status:?}");

    let pagerank = "SELECT vertex FROM cugraph_pagerank(edges => (SELECT src, dst FROM edges), max_iterations => 1";
    let logistic = "SELECT id FROM cuml_logistic_regression(\
                        training => (SELECT src AS id, CAST(dst AS FLOAT) AS x, CAST(src AS INT) AS label FROM edges), \
                        predict => (SELECT src AS id, CAST(dst AS FLOAT) AS x FROM edges), max_iterations => 1";
    for (call, rows) in [(pagerank, vec![0, 1, 2]), (logistic, vec![0, 1])] {
        let status = run(&mut client, &format!("{call})")).await.unwrap_err();
        assert_eq!(status.code(), Code::FailedPrecondition, "{status:?}");
        assert_error_metadata(&status, "algorithm_did_not_converge", "dependency_failure", "permanent");
        assert_eq!(status.metadata().get(SOLVER_METADATA[1]).unwrap(), "1", "{status:?}");
        assert!(status.message().contains("max_iterations=1"), "{status:?}");
        let accepted = format!("{call}, fail_on_nonconvergence => false) ORDER BY 1");
        assert_eq!(run(&mut client, &accepted).await.unwrap(), rows, "{accepted}");
    }
    server.abort();
}

/// The value of an option can be bound, so a message names the option and what
/// it accepts, and the facts of a solver leave its options out.
#[cfg(all(feature = "cugraph", feature = "cuml", feature = "cuvs"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn gpu_function_errors_do_not_show_bound_values() {
    let (_dir, server, mut client) = strict_edges_server().await;
    let narrow = "edges => (SELECT CAST(src AS INT) AS src, CAST(dst AS INT) AS dst FROM edges)";
    let points = "(SELECT src AS id, CAST(src AS FLOAT) AS x, CAST(dst AS FLOAT) AS y FROM edges)";
    let float = |value: f64| -> ArrayRef { Arc::new(Float64Array::from(vec![value])) };
    let failures = [
        (
            format!("SELECT vertex FROM cugraph_bfs({narrow}, source_vertices => make_array(CAST($1 AS BIGINT)))"),
            int(8675309000),
            "option 'source_vertices'",
        ),
        (
            format!("SELECT vertex FROM cugraph_bfs({narrow}, source_vertex => 0, duplicate_edges => $1)"),
            text("secret-value"),
            "'duplicate_edges'",
        ),
        (
            "SELECT vertex FROM cugraph_sssp(edges => (SELECT src, dst, CAST(1 AS DOUBLE) AS weight FROM edges), \
             source_vertex => $1)"
                .to_string(),
            int(-8675309),
            "source",
        ),
        (
            format!(
                "SELECT * FROM cuvs_ivf_flat(dataset => {points}, queries => {points}, k => 1, n_lists => 1, metric => $1)"
            ),
            text("secret-value"),
            "'metric'",
        ),
        (
            format!(
                "SELECT * FROM cuvs_ivf_flat(dataset => {points}, queries => {points}, k => 1, \
                 metric => 'sqeuclidean', n_lists => $1, n_probes => 1)"
            ),
            int(8675309),
            "n_lists",
        ),
        // Only the query stats show why cuVS rejected the build.
        (
            format!(
                "SELECT * FROM cuvs_ivf_pq(dataset => {points}, queries => {points}, k => 1, \
                 metric => 'sqeuclidean', n_lists => 1, pq_bits => 4, kmeans_trainset_fraction => $1)"
            ),
            float(0.8675309),
            "failed to build",
        ),
        (
            format!("SELECT * FROM cuvs_kmeans(input => {points}, metric => 'sqeuclidean', n_clusters => $1)"),
            int(8675309),
            "n_clusters",
        ),
        (format!("SELECT * FROM cuml_hdbscan(input => {points}, min_samples => $1)"), int(8675309), "min_samples"),
    ];
    for (sql, value, message) in failures {
        let (outcome, stats) = run_bound(&mut client, &sql, value).await;
        let status = outcome.expect_err(&sql);
        assert!(status.message().contains(message), "{sql}: {status:?}");
        for output in [format!("{status:?}"), stats] {
            assert!(!output.contains("secret-value") && !output.contains("8675309"), "{sql}: {output}");
        }
    }

    // The limit is written in the SQL, but the statement runs with a bound
    // value, so no solver option shows.
    let sql = "SELECT vertex FROM cugraph_pagerank(edges => (SELECT src, dst FROM edges), max_iterations => 1, \
               tolerance => $1)";
    let (outcome, stats) = run_bound(&mut client, sql, float(8.675309e-9)).await;
    let status = outcome.unwrap_err();
    assert_eq!(status.code(), Code::FailedPrecondition, "{status:?}");
    assert!(status.message().contains("pagerank did not converge;"), "{status:?}");
    assert!(SOLVER_METADATA.iter().all(|key| status.metadata().get(*key).is_none()), "{status:?}");
    for output in [format!("{status:?}"), stats] {
        assert!(!output.contains("8.675309") && !output.contains("max_iterations="), "{output}");
    }

    // A run that succeeds records its options in no caller-visible report.
    let sql = "SELECT vertex FROM cugraph_bfs(edges => (SELECT src, dst FROM edges), source_vertex => 0, \
               depth_limit => $1)";
    let (outcome, stats) = run_bound(&mut client, sql, int(8675309)).await;
    outcome.unwrap();
    assert!(!stats.contains("8675309"), "{stats}");
    server.abort();
}

#[cfg(feature = "cuvs")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_query_vector_is_a_parameter() {
    let (_dir, server, mut client) = strict_edges_server().await;
    let vector = |values: [f32; 2]| -> ArrayRef {
        Arc::new(ListArray::from_iter_primitive::<Float32Type, _, _>([Some(values.map(Some))]))
    };

    // The edges are the points (0, 1) and (1, 2).
    let mut knn = client
        .prepare(
            "SELECT neighbor_id FROM cuvs_brute_force_knn(\
                 dataset => (SELECT src AS id, CAST(src AS FLOAT) AS x, CAST(dst AS FLOAT) AS y FROM edges), \
                 queries => (SELECT 1 AS id, CAST($1 AS FLOAT[]) AS vector), \
                 k => $2, metric => $3) ORDER BY rank"
                .to_string(),
            None,
        )
        .await
        .unwrap();
    let parameters = knn.parameter_schema().unwrap();
    assert_eq!(parameters.field(1).data_type(), &DataType::Int64);
    assert_eq!(parameters.field(2).data_type(), &DataType::Utf8);
    for (query, k, metric, neighbors) in
        [([0.0, 1.0], 1, "sqeuclidean", vec![0]), ([1.0, 2.0], 5, "euclidean", vec![1, 0])]
    {
        knn.set_parameters(row(vec![vector(query), int(k), text(metric)])).unwrap();
        let info = knn.execute().await.unwrap();
        assert_eq!(fetch_ints(&mut client, info).await, neighbors);
    }
    // The option check runs on the bound value and does not repeat it.
    knn.set_parameters(row(vec![vector([0.0, 1.0]), int(1), text("secret-metric")])).unwrap();
    let status = unwrap_flight_status(knn.execute().await.unwrap_err());
    assert_eq!(status.code(), Code::InvalidArgument, "{status:?}");
    assert!(status.message().contains("'sqeuclidean'"), "{status:?}");
    assert!(!status.message().contains("secret-metric"), "{status:?}");
    server.abort();
}
