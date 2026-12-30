// Service admission semantics on the Flight SQL path: queue bounds,
// cancellation, client disconnect, and the queue-wait deadline.
//
// Every case occupies the single GPU slot with a suspended holder attempt, so
// queue depth is a coordinated state that the test controls. The outcome does
// not depend on how long real device work takes.

use std::net::SocketAddr;

use datafusion::catalog::SchemaProvider;

use super::*;

/// A remote catalog that never answers a table lookup.
#[derive(Debug)]
struct StalledSchemaProvider;

#[async_trait::async_trait]
impl SchemaProvider for StalledSchemaProvider {
    fn table_names(&self) -> Vec<String> {
        Vec::new()
    }

    async fn table(&self, _name: &str) -> DataFusionResult<Option<Arc<dyn TableProvider>>> {
        std::future::pending().await
    }

    fn table_exist(&self, _name: &str) -> bool {
        false
    }
}

/// Occupies the backend's one active slot until the returned holder is
/// dropped.
///
/// The stream is polled exactly once: the first poll admits, and leaving it
/// suspended keeps the grant live without ever reaching EOF.
async fn hold_the_only_gpu_slot(
    backend: &GpuBackend,
    ctx: &Arc<SessionContext>,
    sql: &str,
) -> (QueryAttempt, AttemptStream) {
    let attempt = backend.begin_attempt(AttemptOptions::default()).expect("holder attempt should begin");
    let mut stream = attempt.execute_sql(ctx, sql).await.expect("holder should plan");
    stream.try_next().await.expect("holder admits on first poll").expect("holder batch");
    assert_eq!(backend.diagnostics().unwrap().admission.active_queries, 1, "holder occupies the only active slot");
    (attempt, stream)
}

type AdmissionTestServer = (
    GpuBackend,
    Arc<SessionContext>,
    FlightSqlServiceClient<Channel>,
    CancellationToken,
    JoinHandle<ServerResult<()>>,
    tempfile::TempDir,
);

async fn admission_test_server(
    max_queued_attempts: usize,
    max_queue_wait: Duration,
    query_timeout: Option<Duration>,
) -> AdmissionTestServer {
    admission_test_server_at(free_local_addr(), max_queued_attempts, max_queue_wait, query_timeout).await
}

async fn admission_test_server_at(
    (listener, addr): (TcpListener, SocketAddr),
    max_queued_attempts: usize,
    max_queue_wait: Duration,
    query_timeout: Option<Duration>,
) -> AdmissionTestServer {
    let mut config = test_server_config();
    declare_test_gpu_ownership(&mut config);
    config.bind_addr = addr;
    config.gpu_device_profiles[0] = config.gpu_device_profiles[0].clone().with_max_active_attempts(1);
    config.queue_policy =
        config.queue_policy.clone().with_max_queued_attempts(max_queued_attempts).with_max_queue_wait(max_queue_wait);
    config.query_timeout = query_timeout;
    let backend = build_injected_test_backend(&mut config);

    let dir = AdmissionTempfileBuilder::new().prefix("algeon-datafusion-admission-").tempdir().unwrap();
    let parquet_path = dir.path().join("edges.parquet");
    write_update_edges_parquet(&parquet_path);

    let shutdown = CancellationToken::new();
    let server = FlightSqlServer::builder()
        .config(config)
        .backend(backend.clone())
        .listener(listener)
        .shutdown(ServerShutdown::Token(shutdown.clone()))
        .build()
        .await
        .unwrap();
    let ctx = Arc::clone(server.session_context());
    ctx.register_parquet("admission_edges", parquet_path.to_str().unwrap(), ParquetReadOptions::default())
        .await
        .unwrap();
    let server = tokio::spawn(async move { server.serve().await });
    let client = connect_with_retry(addr).await;
    (backend, ctx, client, shutdown, server, dir)
}

const ADMISSION_SQL: &str = "select src from admission_edges order by src limit 1";

async fn shutdown_admission_test_server(shutdown: CancellationToken, server: JoinHandle<ServerResult<()>>) {
    shutdown.cancel();
    timeout(Duration::from_secs(10), server)
        .await
        .expect("token shutdown should drain promptly")
        .expect("server task should not panic")
        .expect("token shutdown should stop the server cleanly");
}

/// Starts a `DoGet` whose admission will queue, and returns its ticket task.
async fn start_queued_do_get(
    client: &mut FlightSqlServiceClient<Channel>,
) -> (FlightInfo, JoinHandle<std::result::Result<Vec<RecordBatch>, FlightError>>) {
    let flight_info = client.execute(ADMISSION_SQL.to_string(), None).await.unwrap();
    let ticket = flight_info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
    let mut do_get_client = client.clone();
    let task = tokio::spawn(async move { do_get_client.do_get(ticket).await?.try_collect::<Vec<_>>().await });
    (flight_info, task)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn flight_do_get_rejects_a_full_admission_queue_as_resource_exhausted() {
    let (backend, ctx, mut client, shutdown, server, _dir) =
        admission_test_server(1, Duration::from_secs(60), None).await;
    let holder = hold_the_only_gpu_slot(&backend, &ctx, ADMISSION_SQL).await;

    let (_first_info, first) = start_queued_do_get(&mut client).await;
    wait_for_shared_ledger_queue(&backend, 1).await;

    // The queue bound is one waiter, so the second DoGet has nowhere to wait.
    let (_second_info, second) = start_queued_do_get(&mut client).await;
    let status = unwrap_flight_status(second.await.unwrap().expect_err("a full queue must reject the second DoGet"));
    assert_eq!(status.code(), Code::ResourceExhausted);
    assert_error_metadata(&status, "service_overloaded", "resource_exhausted", "temporary");

    drop(holder);
    let batches = timeout(Duration::from_secs(60), first)
        .await
        .expect("the queued DoGet should finish once the holder releases")
        .expect("queued DoGet task should not panic")
        .expect("queued DoGet should succeed");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);

    shutdown_admission_test_server(shutdown, server).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn queued_flight_query_holds_no_gpu_grant_and_cancels_without_admission() {
    let (backend, ctx, mut client, shutdown, server, _dir) =
        admission_test_server(4, Duration::from_secs(60), None).await;
    let holder = hold_the_only_gpu_slot(&backend, &ctx, ADMISSION_SQL).await;

    let (flight_info, queued) = start_queued_do_get(&mut client).await;
    wait_for_shared_ledger_queue(&backend, 1).await;

    // A queued request must not materialize GPU state: the only live grant is
    // the holder's.
    let reports = backend.diagnostics().unwrap().ledgers;
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].grants.len(), 1, "a queued request must not hold a grant: {:?}", reports[0].grants);
    assert_eq!(reports[0].active_attempts, 1);

    let cancel = cancel_query_raw(&mut client, &flight_info).await;
    assert_eq!(cancel.result, CANCEL_RESULT_CANCELLING);

    let status = unwrap_flight_status(queued.await.unwrap().expect_err("a cancelled queued query must not succeed"));
    assert_eq!(status.code(), Code::Cancelled);

    // Removing the waiter frees the queue slot without ever issuing a grant.
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let snapshot = backend.diagnostics().unwrap().admission;
        if snapshot.queued_queries == 0 {
            break;
        }
        assert!(Instant::now() < deadline, "cancelled waiter was not removed: {snapshot:?}");
        sleep(Duration::from_millis(25)).await;
    }
    assert_eq!(backend.diagnostics().unwrap().ledgers[0].grants.len(), 1);

    drop(holder);
    wait_for_empty_gpu_ledger(&backend).await;
    shutdown_admission_test_server(shutdown, server).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disconnecting_a_queued_flight_client_releases_the_waiter_for_the_next_query() {
    let (backend, ctx, mut client, shutdown, server, _dir) =
        admission_test_server(4, Duration::from_secs(60), None).await;
    let holder = hold_the_only_gpu_slot(&backend, &ctx, ADMISSION_SQL).await;

    let (_flight_info, queued) = start_queued_do_get(&mut client).await;
    wait_for_shared_ledger_queue(&backend, 1).await;

    // Client disconnect is the same lifecycle as an explicit cancel: aborting
    // the DoGet task drops the transport stream.
    queued.abort();
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let snapshot = backend.diagnostics().unwrap().admission;
        if snapshot.queued_queries == 0 {
            break;
        }
        assert!(Instant::now() < deadline, "disconnected waiter was not removed: {snapshot:?}");
        sleep(Duration::from_millis(25)).await;
    }

    drop(holder);
    let batches = timeout(Duration::from_secs(60), execute_batches(&mut client, ADMISSION_SQL))
        .await
        .expect("the freed slot should admit the next query");
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);

    wait_for_empty_gpu_ledger(&backend).await;
    shutdown_admission_test_server(shutdown, server).await;
}

/// The timeout ends every statement path while it waits in the admission
/// queue. The clock starts at `DoGet` or `DoPut`: a ticket that waited longer
/// than the timeout still gets all of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn query_timeout_stops_queued_statements_with_deadline_exceeded() {
    const QUERY_TIMEOUT: Duration = Duration::from_millis(800);
    let (backend, ctx, mut client, shutdown, server, _dir) =
        admission_test_server(4, Duration::from_secs(60), Some(QUERY_TIMEOUT)).await;
    let holder = hold_the_only_gpu_slot(&backend, &ctx, ADMISSION_SQL).await;

    let statement = client.execute(ADMISSION_SQL.to_string(), None).await.unwrap();
    let mut prepared = client.prepare(ADMISSION_SQL.to_string(), None).await.unwrap();
    let prepared = prepared.execute().await.unwrap();
    sleep(QUERY_TIMEOUT + Duration::from_millis(200)).await;
    for flight_info in [statement, prepared] {
        let ticket = flight_info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
        let redeemed = Instant::now();
        let mut do_get_client = client.clone();
        let result = async move { do_get_client.do_get(ticket).await?.try_collect::<Vec<_>>().await };
        let status = timeout(Duration::from_secs(30), result).await.expect("the timeout ends the wait");
        let status = unwrap_flight_status(status.expect_err("a queued query cannot outlive its timeout"));
        assert!(redeemed.elapsed() >= QUERY_TIMEOUT, "ticket wait was charged: {:?}", redeemed.elapsed());
        assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
        assert_error_metadata(&status, "query_timeout", "cancelled", "permanent");
        assert!(status.message().contains("admission.query_timeout_ms"), "{status:?}");

        let stats = get_query_stats_raw(&mut client, &query_id_from_statement_flight_info(&flight_info)).await;
        assert!(stats.contains("# attempt_outcome=cancelled"), "{stats}");
        assert!(stats.contains("code=query_timeout"), "{stats}");
    }

    ctx.catalog("datafusion").unwrap().register_schema("stalled", Arc::new(StalledSchemaProvider)).unwrap();
    let update = client.execute_update("CREATE VIEW timed_out AS SELECT * FROM stalled.remote".to_string(), None);
    let error = timeout(Duration::from_secs(30), update).await.expect("the timeout ends the update").unwrap_err();
    let status = unwrap_flight_status(error);
    assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
    assert_error_metadata(&status, "query_timeout", "cancelled", "permanent");
    assert!(!ctx.table_exist("timed_out").unwrap(), "a stopped update registers nothing");

    drop(holder);
    wait_for_empty_gpu_ledger(&backend).await;
    let batches = execute_batches(&mut client, ADMISSION_SQL).await;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1, "the slot serves the next query");
    shutdown_admission_test_server(shutdown, server).await;
}

/// A metadata statement computes on the CPU and takes no admission slot. One
/// runtime worker serves the whole server here, so a plan that runs on it
/// keeps the timeout, the cancel and the second client waiting.
#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_heavy_metadata_statement_obeys_the_timeout_and_leaves_the_server_free() {
    const QUERY_TIMEOUT: Duration = Duration::from_secs(2);
    const HEAVY: &str = "SELECT sum(levenshtein(a.summary, b.signature) + levenshtein(c.summary, b.summary)) \
                         FROM gpu_list_functions() a, gpu_list_functions() b, gpu_list_functions() c";
    let (listener, addr) = free_local_addr();
    let (_backend, _ctx, client, shutdown, server, _dir) =
        admission_test_server_at((listener, addr), 4, Duration::from_secs(60), Some(QUERY_TIMEOUT)).await;
    let run = |flight_info: &FlightInfo| {
        let ticket = flight_info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
        let mut client = client.clone();
        async move { client.do_get(ticket).await?.try_collect::<Vec<_>>().await }
    };

    for sql in [HEAVY.to_string(), format!("{HEAVY} UNION ALL {HEAVY}")] {
        let heavy = client.clone().execute(sql.clone(), None).await.unwrap();
        let redeemed = Instant::now();
        let running = tokio::spawn(run(&heavy));
        sleep(Duration::from_millis(500)).await;
        let mut second = connect_with_retry(addr).await;
        let listed = execute_batches(&mut second, "SELECT count(*) FROM gpu_list_functions()").await;
        assert_eq!(listed.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
        assert!(redeemed.elapsed() < QUERY_TIMEOUT, "{sql}: served after {:?}", redeemed.elapsed());

        let status = unwrap_flight_status(running.await.unwrap().expect_err("the statement outlives its timeout"));
        assert!(redeemed.elapsed() < QUERY_TIMEOUT + Duration::from_secs(1), "{sql}: {:?}", redeemed.elapsed());
        assert_error_metadata(&status, "query_timeout", "cancelled", "permanent");
    }

    let cancelled = client.clone().execute(HEAVY.to_string(), None).await.unwrap();
    let redeemed = Instant::now();
    let running = tokio::spawn(run(&cancelled));
    sleep(Duration::from_millis(500)).await;
    cancel_query_raw(&mut client.clone(), &cancelled).await;
    let status = unwrap_flight_status(running.await.unwrap().expect_err("the client cancelled the statement"));
    assert!(redeemed.elapsed() < QUERY_TIMEOUT, "{:?}", redeemed.elapsed());
    assert_eq!(status.code(), Code::Cancelled, "{status:?}");
    shutdown_admission_test_server(shutdown, server).await;
}

/// A client that stops reading leaves the HTTP/2 window full, and tonic stops
/// polling the response. The timeout still releases the GPU slot.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn query_timeout_releases_the_grant_of_a_client_that_stops_reading() {
    const ROWS: i64 = 4_000_000;
    let (backend, ctx, mut client, shutdown, server, dir) =
        admission_test_server(4, Duration::from_secs(60), Some(Duration::from_secs(8))).await;
    let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
    let path = dir.path().join("wide_result.parquet");
    let mut writer = ArrowWriter::try_new(File::create(&path).unwrap(), Arc::clone(&schema), None).unwrap();
    writer
        .write(&RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from_iter_values(0..ROWS))]).unwrap())
        .unwrap();
    writer.close().unwrap();
    ctx.register_parquet("wide_result", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();

    let flight_info = client.execute("SELECT value + 1 AS value FROM wide_result".to_string(), None).await.unwrap();
    let ticket = flight_info.endpoint.first().and_then(|endpoint| endpoint.ticket.clone()).unwrap();
    let mut results = client.do_get(ticket).await.unwrap();
    let mut rows = results.try_next().await.unwrap().expect("first batch").num_rows();
    sleep(Duration::from_secs(1)).await;
    assert_eq!(backend.diagnostics().unwrap().admission.active_queries, 1, "the unread stream keeps its grant");
    wait_for_empty_gpu_ledger(&backend).await;

    let error = loop {
        match results.try_next().await {
            Ok(Some(batch)) => rows += batch.num_rows(),
            Ok(None) => panic!("the stopped stream must end in an error after {rows} rows"),
            Err(error) => break error,
        }
    };
    let status = unwrap_flight_status(error);
    assert_eq!(status.code(), Code::DeadlineExceeded, "{status:?}");
    assert_error_metadata(&status, "query_timeout", "cancelled", "permanent");
    assert!(rows < usize::try_from(ROWS).unwrap());
    shutdown_admission_test_server(shutdown, server).await;
}
