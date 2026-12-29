use std::{
    fmt,
    fs::{self, File},
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use arrow::{
    array::{ArrayRef, Int64Array},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use bytes::Bytes;
use datafusion::{
    execution::{SessionStateBuilder, TaskContext, object_store::ObjectStoreUrl, runtime_env::RuntimeEnv},
    object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as ObjectStoreResult, memory::InMemory,
        path::Path as ObjectStorePath,
    },
    parquet::{arrow::ArrowWriter, file::properties::WriterProperties},
    physical_plan::ExecutionPlan,
    prelude::{SessionConfig, SessionContext},
};
use futures::{StreamExt, stream::BoxStream};
use query_planning::{
    admission::AttemptCapabilityEvidence,
    expr::{BinaryOp, Expr, LiteralValue},
    optimizer::local_parquet_source,
    plan::{NodeId, QueryPlan, QueryPlanBuilder},
    policy::PlanningPolicy,
    source::{GpuResidentSource, LocalParquetFile, LocalParquetSource, SourceNode},
};
use query_runtime::runtime::S3SourceStorageProfile;
use tokio::{task::yield_now, time::timeout};

use super::prune_native_query_plan;
use crate::{
    attempt::{QueryAttempt, attempt_ticket_for_test},
    backend::{GpuDeviceMemoryLimit, GpuDeviceProfile, GpuQueuePolicy, InstalledTestGpuBackend},
    error::DataFusionErrorExt,
    native::S3_STORAGE_PROFILE_ID,
    native_exec::{AlgeonNativeExec, NativeExecutionConfig, SourceChunking},
    s3_storage::install_s3_storage,
};

#[derive(Debug)]
struct TrackingObjectStore {
    inner: InMemory,
    get_calls: Arc<AtomicUsize>,
}

impl TrackingObjectStore {
    fn new() -> (Self, Arc<AtomicUsize>) {
        let get_calls = Arc::new(AtomicUsize::new(0));
        (Self { inner: InMemory::new(), get_calls: Arc::clone(&get_calls) }, get_calls)
    }
}

impl fmt::Display for TrackingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TrackingObjectStore")
    }
}

#[async_trait::async_trait]
impl ObjectStore for TrackingObjectStore {
    async fn put_opts(
        &self,
        location: &ObjectStorePath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectStorePath,
        opts: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &ObjectStorePath, options: GetOptions) -> ObjectStoreResult<GetResult> {
        self.get_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &ObjectStorePath, ranges: &[Range<u64>]) -> ObjectStoreResult<Vec<Bytes>> {
        self.get_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.get_ranges(location, ranges).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectStorePath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectStorePath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjectStorePath>) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjectStorePath>) -> ObjectStoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectStorePath,
        to: &ObjectStorePath,
        options: CopyOptions,
    ) -> ObjectStoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

struct TestS3Server {
    endpoint: String,
    request_count: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
}

impl TestS3Server {
    fn start(payload: Vec<u8>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("test S3 listener should bind");
        listener.set_nonblocking(true).expect("test S3 listener should become nonblocking");
        let address = listener.local_addr().expect("test S3 listener should have an address");
        let request_count = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let worker_requests = Arc::clone(&request_count);
        let worker_stop = Arc::clone(&stop);
        let worker = thread::spawn(move || {
            while !worker_stop.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        worker_requests.fetch_add(1, Ordering::Relaxed);
                        serve_s3_request(&mut stream, &payload);
                    },
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    },
                    Err(_) => break,
                }
            }
        });
        Self { endpoint: format!("http://{address}"), request_count, stop, worker: Some(worker) }
    }
}

impl Drop for TestS3Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker.join().expect("test S3 worker should stop cleanly");
        }
    }
}

fn serve_s3_request(stream: &mut TcpStream, payload: &[u8]) {
    stream.set_read_timeout(Some(Duration::from_secs(2))).expect("test S3 read timeout should be configurable");
    let mut request = Vec::new();
    let mut buffer = [0_u8; 4096];
    while !request.windows(4).any(|window| window == b"\r\n\r\n") {
        let count = stream.read(&mut buffer).expect("test S3 request should be readable");
        if count == 0 {
            break;
        }
        request.extend_from_slice(&buffer[..count]);
    }
    let request = String::from_utf8_lossy(&request);
    let method = request.split_whitespace().next().unwrap_or_default();
    let range = request.lines().find_map(|line| {
        let value = line.strip_prefix("Range: bytes=").or_else(|| line.strip_prefix("range: bytes="))?;
        let (start, end) = value.trim().split_once('-')?;
        Some((start.parse::<usize>().ok()?, end.parse::<usize>().ok()?))
    });
    let (status, body, content_range) = match (method, range) {
        _ if payload.is_empty() => ("404 Not Found", &[][..], None),
        ("HEAD", _) => ("200 OK", &[][..], None),
        ("GET", Some((start, end))) if start < payload.len() => {
            let end = end.min(payload.len() - 1);
            ("206 Partial Content", &payload[start..=end], Some((start, end)))
        },
        ("GET", Some(_)) => ("416 Range Not Satisfiable", &[][..], None),
        ("GET", None) => ("200 OK", payload, None),
        _ => ("405 Method Not Allowed", &[][..], None),
    };
    let mut response = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nLast-Modified: Wed, 01 Jan 2025 00:00:00 GMT\r\nETag: \"test-etag\"\r\nAccept-Ranges: bytes\r\nx-amz-request-id: test-request\r\nConnection: close\r\n",
        if method == "HEAD" { payload.len() } else { body.len() }
    );
    if let Some((start, end)) = content_range {
        response.push_str(&format!("Content-Range: bytes {start}-{end}/{}\r\n", payload.len()));
    }
    response.push_str("\r\n");
    stream.write_all(response.as_bytes()).expect("test S3 response headers should be writable");
    if method != "HEAD" {
        stream.write_all(body).expect("test S3 response body should be writable");
    }
}

fn prunable_object_store_source(
    uri: &str,
    file_size_bytes: usize,
    storage_profile_id: Option<&str>,
) -> LocalParquetSource {
    let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
    let mut file = LocalParquetFile::object_store_uri(uri)
        .expect("test object-store URI should parse")
        .with_file_size_bytes(file_size_bytes as u64);
    if let Some(profile_id) = storage_profile_id {
        let resolved_source = file.resolved_source.clone().with_storage_profile_id(profile_id.to_string());
        file = file
            .with_resolved_parquet_source(resolved_source)
            .expect("test storage profile should preserve the source location");
    }
    LocalParquetSource::from_files(vec![file], schema, vec!["value".to_string()]).with_reader_predicate(Expr::binary(
        Expr::column("value"),
        BinaryOp::Eq,
        Expr::literal(LiteralValue::Int64(9)),
    ))
}

// Chunk reads fail with a non-retryable status while footer metadata is served
// by the registered object store, keeping the failure at the native read boundary.
fn failing_s3_storage(endpoint: &str) -> S3SourceStorageProfile {
    S3SourceStorageProfile::default_chain()
        .with_region("us-east-1")
        .with_endpoint(endpoint)
        .with_path_style_access(true)
        .with_unsigned_requests()
}

fn hermetic_backend(endpoint: &str) -> InstalledTestGpuBackend {
    InstalledTestGpuBackend::with_config(
        NativeExecutionConfig::new(SourceChunking::try_new(64 * 1024 * 1024, 2, 3, 1).expect("valid source chunking"))
            .with_s3_storage(failing_s3_storage(endpoint)),
        GpuDeviceProfile::new(0).with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 256 * 1024 * 1024 }),
        GpuQueuePolicy::default(),
    )
}

fn prunable_query_plan(uri: &str, file_size_bytes: usize, gpu_resident_sink: bool) -> (QueryPlan, NodeId) {
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::LocalParquet(prunable_object_store_source(
        uri,
        file_size_bytes,
        Some(S3_STORAGE_PROFILE_ID),
    )));
    let plan = if gpu_resident_sink {
        builder.finish_gpu_resident(source).unwrap()
    } else {
        builder.finish_with_host_sink(source).unwrap()
    };
    (plan, source)
}

/// Keeps an attempt alive while composed-root evidence extends its ticket.
fn composed_admission_execution_config(backend: &InstalledTestGpuBackend) -> (QueryAttempt, NativeExecutionConfig) {
    let source = backend
        .optimizer_config()
        .native_execution_config()
        .query_admission_source()
        .expect("installed backend must provide admission authority");
    let (attempt, ticket) = attempt_ticket_for_test(source.clone(), None);
    let config = NativeExecutionConfig::new(SourceChunking::try_new(512, 1, 3, 1).expect("valid source chunking"))
        .with_query_admission_source(source)
        .with_existing_query_admission_ticket(ticket)
        .with_lakehouse_footer_pruning(true);
    (attempt, config)
}

fn task_context_with_runtime(runtime_env: Arc<RuntimeEnv>) -> Arc<TaskContext> {
    SessionContext::new_with_config_rt(SessionConfig::new(), runtime_env).task_ctx()
}

async fn register_tracking_parquet_store(
    runtime_env: &Arc<RuntimeEnv>,
    store_url: &str,
    bytes: &[u8],
) -> Arc<AtomicUsize> {
    let (store, get_calls) = TrackingObjectStore::new();
    store
        .put(&ObjectStorePath::from("table/data.parquet"), Bytes::copy_from_slice(bytes).into())
        .await
        .expect("test object-store payload should be writable");
    let store_url = ObjectStoreUrl::parse(store_url).expect("test object-store URL should parse");
    runtime_env.register_object_store(store_url.as_ref(), Arc::new(store));
    get_calls
}

#[tokio::test]
async fn product_pruning_uses_runtime_object_store_and_noops_when_store_is_missing() {
    let (dir, bytes) = prunable_parquet_fixture("lakehouse-object-store-pruning");
    let object_path = ObjectStorePath::from("table/data.parquet");
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    store.put(&object_path, bytes.clone().into()).await.expect("test object-store payload should be writable");
    let runtime_env = Arc::new(RuntimeEnv::default());
    let store_url = ObjectStoreUrl::parse("s3://lakehouse").expect("test object-store URL should parse");
    runtime_env.register_object_store(store_url.as_ref(), Arc::clone(&store));

    let source = prunable_object_store_source("s3://lakehouse/table/data.parquet", bytes.len(), None);
    let mut builder = QueryPlanBuilder::new();
    let source_node_id = builder.add_source(SourceNode::LocalParquet(source));
    let plan = builder.finish_with_host_sink(source_node_id).unwrap();

    let pruned = prune_native_query_plan(plan.clone(), &runtime_env, PlanningPolicy::default()).await.unwrap();
    let pruned_source = local_parquet_source(&pruned, source_node_id).expect("pruned source should remain present");
    assert_eq!(pruned_source.files[0].row_groups.as_deref(), Some(&[1][..]));

    let unchanged =
        prune_native_query_plan(plan, &Arc::new(RuntimeEnv::default()), PlanningPolicy::default()).await.unwrap();
    let unchanged_source =
        local_parquet_source(&unchanged, source_node_id).expect("unpruned source should remain present");
    assert_eq!(unchanged_source.files[0].row_groups, None);
    remove_fixture(dir);
}

/// Source predicate placement leaves a scan's predicate in a filter above the
/// source. Footer pruning reads it there and narrows the source's row groups
/// without handing the predicate to the reader.
#[tokio::test]
async fn product_pruning_reads_a_placed_predicate_from_the_filter_above_its_source() {
    let (dir, bytes) = prunable_parquet_fixture("lakehouse-placed-predicate-pruning");
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    store
        .put(&ObjectStorePath::from("table/data.parquet"), bytes.clone().into())
        .await
        .expect("test object-store payload should be writable");
    let runtime_env = Arc::new(RuntimeEnv::default());
    let store_url = ObjectStoreUrl::parse("s3://lakehouse").expect("test object-store URL should parse");
    runtime_env.register_object_store(store_url.as_ref(), store);

    let mut source = prunable_object_store_source("s3://lakehouse/table/data.parquet", bytes.len(), None);
    let predicate = source.reader_predicate.take().expect("the fixture source has a predicate");
    source.refresh_diagnostics();
    // The first row of the limited source is in row group 0, which the filter
    // rejects. Without that row group the limit would keep a row the filter
    // admits.
    for (scan_limit, row_groups) in [(None, Some(&[1][..])), (Some(1), None)] {
        let mut builder = QueryPlanBuilder::new();
        let source = source.clone().with_scan_limit(scan_limit);
        let source_node_id = builder.add_source(SourceNode::LocalParquet(source));
        let filter = builder.add_filter(source_node_id, predicate.clone()).unwrap();
        let plan = builder.finish_with_host_sink(filter).unwrap();

        let pruned = prune_native_query_plan(plan, &runtime_env, PlanningPolicy::default()).await.unwrap();
        let pruned_source = local_parquet_source(&pruned, source_node_id).expect("pruned source should remain present");
        assert_eq!(pruned_source.files[0].row_groups.as_deref(), row_groups, "scan limit {scan_limit:?}");
        assert_eq!(pruned_source.reader_predicate, None);
    }
    remove_fixture(dir);
}

#[tokio::test]
async fn product_pruning_prefers_a_registered_store_over_the_s3_storage() {
    let (dir, bytes) = prunable_parquet_fixture("lakehouse-runtime-store-precedence");
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    store
        .put(&ObjectStorePath::from("table/data.parquet"), bytes.clone().into())
        .await
        .expect("test object-store payload should be writable");
    let server = TestS3Server::start(Vec::new());
    let state = install_s3_storage(SessionStateBuilder::new(), &failing_s3_storage(&server.endpoint))
        .expect("the S3 storage registry should install")
        .build();
    let runtime_env = Arc::clone(state.runtime_env());
    let store_url = ObjectStoreUrl::parse("s3://lakehouse").expect("test object-store URL should parse");
    runtime_env.register_object_store(store_url.as_ref(), store);

    let source =
        prunable_object_store_source("s3://lakehouse/table/data.parquet", bytes.len(), Some(S3_STORAGE_PROFILE_ID));
    let mut builder = QueryPlanBuilder::new();
    let source_node_id = builder.add_source(SourceNode::LocalParquet(source));
    let plan = builder.finish_with_host_sink(source_node_id).unwrap();

    let pruned = prune_native_query_plan(plan, &runtime_env, PlanningPolicy::default()).await.unwrap();
    let pruned_source = local_parquet_source(&pruned, source_node_id).expect("pruned source should remain present");
    assert_eq!(pruned_source.files[0].row_groups.as_deref(), Some(&[1][..]));
    remove_fixture(dir);
}

#[tokio::test]
async fn product_pruning_reads_footers_through_the_installed_s3_storage() {
    let (dir, bytes) = prunable_parquet_fixture("lakehouse-s3-storage-footers");
    let server = TestS3Server::start(bytes.clone());
    let storage = S3SourceStorageProfile::default_chain()
        .with_region("us-east-1")
        .with_endpoint(server.endpoint.clone())
        .with_path_style_access(true)
        .with_unsigned_requests();
    let state = install_s3_storage(SessionStateBuilder::new(), &storage)
        .expect("the S3 storage registry should install")
        .build();
    let source =
        prunable_object_store_source("s3://lakehouse/table/data.parquet", bytes.len(), Some(S3_STORAGE_PROFILE_ID));
    let mut builder = QueryPlanBuilder::new();
    let source_node_id = builder.add_source(SourceNode::LocalParquet(source));
    let plan = builder.finish_with_host_sink(source_node_id).unwrap();

    let pruned = prune_native_query_plan(plan, state.runtime_env(), PlanningPolicy::default()).await.unwrap();
    let pruned_source = local_parquet_source(&pruned, source_node_id).expect("pruned source should remain present");
    assert_eq!(pruned_source.files[0].row_groups.as_deref(), Some(&[1][..]));
    assert!(server.request_count.load(Ordering::Relaxed) > 0, "footer reads should reach the configured endpoint");
    remove_fixture(dir);
}

#[tokio::test]
async fn native_host_refines_its_fragment_without_dropping_combined_ticket_evidence() {
    // The tracking store serves the fixture bytes, so footer metadata resolves and
    // execution reaches the native read; a 404 endpoint would stop at the footer.
    let backend = hermetic_backend("http://127.0.0.1:9");
    let (dir, bytes) = prunable_parquet_fixture("lakehouse-host-combined-ticket");
    let runtime_env = Arc::new(RuntimeEnv::default());
    let get_calls = register_tracking_parquet_store(&runtime_env, "s3://host-combined", &bytes).await;
    let (plan, _) = prunable_query_plan("s3://host-combined/table/data.parquet", bytes.len(), false);
    let (other_plan, _) = prunable_query_plan("s3://other-combined/table/data.parquet", bytes.len(), true);
    let combined_evidence = AttemptCapabilityEvidence::aggregate([
        AttemptCapabilityEvidence::for_query_plan(&plan),
        AttemptCapabilityEvidence::for_query_plan(&other_plan),
    ])
    .expect("test evidence has one manifest");
    let expected_combined_evidence = combined_evidence.clone();
    let source = backend
        .optimizer_config()
        .native_execution_config()
        .query_admission_source()
        .expect("installed backend must provide admission authority");
    let (ticket_attempt, ticket) = attempt_ticket_for_test(source.clone(), Some(combined_evidence));
    let config = NativeExecutionConfig::new(SourceChunking::try_new(512, 1, 3, 1).expect("valid source chunking"))
        .with_query_admission_source(source)
        .with_existing_query_admission_ticket(Arc::clone(&ticket))
        .with_lakehouse_footer_pruning(true);
    let exec = AlgeonNativeExec::try_new_host_for_test(plan, config).expect("test native host execution should build");

    let mut stream = exec
        .execute(0, task_context_with_runtime(Arc::clone(&runtime_env)))
        .expect("native host execution should return a lazy stream");
    let result = stream.next().await.expect("native host stream should resolve once");

    let error = result.expect_err("the fixture reaches the intentionally unsupported native read");
    let native = error.find_algeon_error().expect("native execution failure remains structured");
    assert_eq!(native.operation(), "algeon_datafusion.native_exec.execute");
    assert_eq!(native.fact_value("native_operation"), Some("query_engine.local_parquet_chunk.read"));
    assert!(get_calls.load(Ordering::Relaxed) > 0, "footer metadata must resolve before ticket validation");
    let refined = ticket.attempt_capability_evidence_for_rebind().expect("combined evidence remains bound");
    assert!(
        expected_combined_evidence
            .execution_scopes()
            .iter()
            .all(|expected| { refined.execution_scopes().iter().any(|actual| actual == expected) })
    );
    drop(stream);
    drop(exec);
    drop(ticket);
    // The grant belongs to the attempt, which releases it when it ends.
    drop(ticket_attempt);
    timeout(Duration::from_secs(5), async {
        while backend.backend().diagnostics().unwrap().admission.active_queries != 0 {
            yield_now().await;
        }
    })
    .await
    .expect("ending the attempt must release its grant");
    assert_eq!(backend.backend().diagnostics().unwrap().admission.active_queries, 0);
    remove_fixture(dir);
}

/// Two host fragments of one attempt: the first claims the attempt's
/// admission, and footer pruning refines the second after that claim. The
/// refined plan is not the planned one, so it joins the claim's grant and
/// then reaches the fixture's intentionally unsupported native read.
#[tokio::test]
async fn native_host_refined_after_the_claim_joins_its_grant() {
    let server = TestS3Server::start(Vec::new());
    let backend = hermetic_backend(&server.endpoint);
    let (dir, bytes) = prunable_parquet_fixture("lakehouse-host-after-claim");
    let runtime_env = Arc::new(RuntimeEnv::default());
    let first_gets = register_tracking_parquet_store(&runtime_env, "s3://host-claim-first", &bytes).await;
    let second_gets = register_tracking_parquet_store(&runtime_env, "s3://host-claim-second", &bytes).await;
    let (first_plan, _) = prunable_query_plan("s3://host-claim-first/table/data.parquet", bytes.len(), false);
    let (second_plan, _) = prunable_query_plan("s3://host-claim-second/table/data.parquet", bytes.len(), false);
    let planned_evidence = AttemptCapabilityEvidence::aggregate([
        AttemptCapabilityEvidence::for_query_plan(&first_plan),
        AttemptCapabilityEvidence::for_query_plan(&second_plan),
    ])
    .expect("test evidence has one manifest");
    let source = backend
        .optimizer_config()
        .native_execution_config()
        .query_admission_source()
        .expect("installed backend must provide admission authority");
    let (_attempt, ticket) = attempt_ticket_for_test(source.clone(), Some(planned_evidence));

    for plan in [first_plan, second_plan] {
        let config = NativeExecutionConfig::new(SourceChunking::try_new(512, 1, 3, 1).expect("valid source chunking"))
            .with_query_admission_source(source.clone())
            .with_existing_query_admission_ticket(Arc::clone(&ticket))
            .with_lakehouse_footer_pruning(true);
        let exec =
            AlgeonNativeExec::try_new_host_for_test(plan, config).expect("test native host execution should build");
        let mut stream = exec
            .execute(0, task_context_with_runtime(Arc::clone(&runtime_env)))
            .expect("native host execution should return a lazy stream");
        let error = stream
            .next()
            .await
            .expect("native host stream should resolve once")
            .expect_err("the fixture reaches the intentionally unsupported native read");
        let native = error.find_algeon_error().expect("native execution failure remains structured");
        assert_eq!(native.operation(), "algeon_datafusion.native_exec.execute", "{native:?}");
    }
    assert!(first_gets.load(Ordering::Relaxed) > 0 && second_gets.load(Ordering::Relaxed) > 0);
    assert_eq!(backend.backend().diagnostics().unwrap().admission.active_queries, 1, "both fragments share one grant");
    remove_fixture(dir);
}

#[tokio::test]
async fn native_host_rejects_an_unrelated_admission_ticket_before_grant() {
    let server = TestS3Server::start(Vec::new());
    let backend = hermetic_backend(&server.endpoint);
    let (dir, bytes) = prunable_parquet_fixture("lakehouse-host-unrelated-ticket");
    let runtime_env = Arc::new(RuntimeEnv::default());
    let get_calls = register_tracking_parquet_store(&runtime_env, "s3://host-unrelated", &bytes).await;
    let (plan, _) = prunable_query_plan("s3://host-unrelated/table/data.parquet", bytes.len(), false);
    let (other_plan, _) = prunable_query_plan("s3://other-unrelated/table/data.parquet", bytes.len(), true);
    let unrelated_evidence = AttemptCapabilityEvidence::for_query_plan(&other_plan);
    let expected_unrelated_evidence = unrelated_evidence.clone();
    let source = backend
        .optimizer_config()
        .native_execution_config()
        .query_admission_source()
        .expect("installed backend must provide admission authority");
    let (_ticket_attempt, ticket) = attempt_ticket_for_test(source.clone(), Some(unrelated_evidence));
    let config = NativeExecutionConfig::new(SourceChunking::try_new(512, 1, 3, 1).expect("valid source chunking"))
        .with_query_admission_source(source)
        .with_existing_query_admission_ticket(Arc::clone(&ticket))
        .with_lakehouse_footer_pruning(true);
    let exec = AlgeonNativeExec::try_new_host_for_test(plan, config).expect("test native host execution should build");

    let mut stream = exec
        .execute(0, task_context_with_runtime(Arc::clone(&runtime_env)))
        .expect("native host execution should return a lazy stream");
    let result = stream.next().await.expect("native host stream should resolve once");

    let error = result.expect_err("an unrelated ticket cannot acquire this host fragment");
    let native = error.find_algeon_error().expect("ticket mismatch remains structured");
    assert_eq!(native.operation(), "algeon_datafusion.native_exec.admission_evidence");
    assert_eq!(native.fact_value("reason"), Some("native_host_admission_evidence_scope_mismatch"));
    assert_eq!(native.fact_value("ticket_evidence_scope"), Some("different_native_plan"));
    assert!(get_calls.load(Ordering::Relaxed) > 0, "footer metadata must resolve before ticket validation");
    assert_eq!(backend.backend().diagnostics().unwrap().admission.active_queries, 0);
    assert_eq!(ticket.attempt_capability_evidence_for_rebind(), Some(expected_unrelated_evidence));
    remove_fixture(dir);
}

#[tokio::test]
async fn native_composed_resolves_consumer_and_producer_metadata_before_admission_context() {
    // The tracking store serves the fixture bytes, so footer metadata resolves and
    // execution reaches the native read; a 404 endpoint would stop at the footer.
    let backend = hermetic_backend("http://127.0.0.1:9");
    let (dir, bytes) = prunable_parquet_fixture("lakehouse-composed-before-admission");
    let runtime_env = Arc::new(RuntimeEnv::default());
    let consumer_gets = register_tracking_parquet_store(&runtime_env, "s3://consumer-source", &bytes).await;
    let producer_gets = register_tracking_parquet_store(&runtime_env, "s3://producer-source", &bytes).await;

    let (producer_plan, _) = prunable_query_plan("s3://producer-source/table/data.parquet", bytes.len(), true);
    let producer =
        AlgeonNativeExec::try_new_producer_with_capture_for_test("producer", producer_plan, None, None, true)
            .expect("test native producer should build");

    let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
    let mut builder = QueryPlanBuilder::new();
    let consumer_source = builder.add_source(SourceNode::LocalParquet(prunable_object_store_source(
        "s3://consumer-source/table/data.parquet",
        bytes.len(),
        Some(S3_STORAGE_PROFILE_ID),
    )));
    let producer_source =
        builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("producer", Arc::clone(&schema))));
    let union = builder.add_union(vec![consumer_source, producer_source], Arc::clone(&schema)).unwrap();
    let consumer_plan = builder.finish_with_host_sink(union).unwrap();
    let (_attempt, config) = composed_admission_execution_config(&backend);
    let exec = AlgeonNativeExec::try_new_composed_for_test(consumer_plan, vec![Arc::new(producer)], config)
        .expect("test native composed execution should build");

    let mut stream = exec
        .execute(0, task_context_with_runtime(runtime_env))
        .expect("native composed execution should return a lazy stream");
    let result = stream.next().await.expect("native composed stream should resolve once");

    let error = result.expect_err("the object-store fixture reaches native execution after admission");
    let native = error.find_algeon_error().expect("native execution failure remains structured");
    assert_eq!(
        native.operation(),
        "algeon_datafusion.native_gpu_producer.execute_gpu",
        "consumer and producer metadata must resolve before their real admission contexts reach the intentionally unsupported read"
    );
    assert_eq!(native.fact_value("native_operation"), Some("query_engine.local_parquet_chunk.read"));
    assert!(consumer_gets.load(Ordering::Relaxed) > 0, "consumer footer metadata must resolve before admission");
    assert!(producer_gets.load(Ordering::Relaxed) > 0, "producer footer metadata must resolve before admission");
    remove_fixture(dir);
}

fn prunable_parquet_fixture(prefix: &str) -> (PathBuf, Vec<u8>) {
    let dir = unique_test_dir(prefix);
    fs::create_dir_all(&dir).expect("temporary lakehouse pruning directory should be created");
    let path = dir.join("data.parquet");
    write_prunable_i64_parquet(&path);
    let bytes = fs::read(path).expect("test parquet payload should be readable");
    (dir, bytes)
}

fn write_prunable_i64_parquet(path: &Path) {
    let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
    let values = Arc::new(Int64Array::from(vec![1, 9])) as ArrayRef;
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![values]).expect("test batch should be valid");
    let file = File::create(path).expect("test parquet file should be creatable");
    let props = WriterProperties::builder().set_max_row_group_row_count(Some(1)).build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).expect("test parquet writer should be valid");
    writer.write(&batch).expect("test parquet batch should be writable");
    writer.close().expect("test parquet writer should close");
}

fn unique_test_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).expect("system time should be valid").as_nanos();
    std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()))
}

fn remove_fixture(dir: PathBuf) {
    fs::remove_dir_all(dir).expect("temporary lakehouse pruning directory should be removable");
}

#[tokio::test]
async fn product_dimension_pruning_reuses_cached_footers_without_heads_and_prunes_remote_row_groups() {
    use std::sync::Mutex;

    use arrow::array::StringArray;
    use datafusion::parquet::file::reader::{FileReader, SerializedFileReader};
    use query_planning::{
        expr::ColumnRef,
        plan::{JoinKey, JoinOutputColumn, JoinSide, JoinSpec, JoinType},
    };

    use crate::native::cache_remote_parquet_footer;

    #[derive(Debug)]
    struct PathCountingStore {
        inner: InMemory,
        head_calls: Arc<AtomicUsize>,
        get_paths: Arc<Mutex<Vec<String>>>,
    }
    impl fmt::Display for PathCountingStore {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("PathCountingStore")
        }
    }
    #[async_trait::async_trait]
    impl ObjectStore for PathCountingStore {
        async fn put_opts(
            &self,
            location: &ObjectStorePath,
            payload: PutPayload,
            opts: PutOptions,
        ) -> ObjectStoreResult<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &ObjectStorePath,
            opts: PutMultipartOptions,
        ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(&self, location: &ObjectStorePath, options: GetOptions) -> ObjectStoreResult<GetResult> {
            if options.head {
                self.head_calls.fetch_add(1, Ordering::Relaxed);
            } else {
                self.get_paths.lock().unwrap().push(location.to_string());
            }
            self.inner.get_opts(location, options).await
        }
        async fn get_ranges(&self, location: &ObjectStorePath, ranges: &[Range<u64>]) -> ObjectStoreResult<Vec<Bytes>> {
            self.get_paths.lock().unwrap().push(location.to_string());
            self.inner.get_ranges(location, ranges).await
        }
        fn delete_stream(
            &self,
            locations: BoxStream<'static, ObjectStoreResult<ObjectStorePath>>,
        ) -> BoxStream<'static, ObjectStoreResult<ObjectStorePath>> {
            self.inner.delete_stream(locations)
        }
        fn list(&self, prefix: Option<&ObjectStorePath>) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
            self.inner.list(prefix)
        }
        async fn list_with_delimiter(&self, prefix: Option<&ObjectStorePath>) -> ObjectStoreResult<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        async fn copy_opts(
            &self,
            from: &ObjectStorePath,
            to: &ObjectStorePath,
            options: CopyOptions,
        ) -> ObjectStoreResult<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    let dir = unique_test_dir("lakehouse-dim-pruning-cached-footers");
    fs::create_dir_all(&dir).unwrap();

    // Dimension file: 4 rows; only EUROPE -> key 200.
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("d_key", DataType::Int64, false),
        Field::new("d_name", DataType::Utf8, false),
    ]));
    let dim_path = dir.join("dim.parquet");
    {
        let batch = RecordBatch::try_new(
            Arc::clone(&dim_schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 100, 200, 300])) as ArrayRef,
                Arc::new(StringArray::from(vec!["AFRICA", "ASIA", "EUROPE", "AMERICA"])) as ArrayRef,
            ],
        )
        .unwrap();
        let file = File::create(&dim_path).unwrap();
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&dim_schema), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
    let dim_bytes = fs::read(&dim_path).unwrap();

    // Fact file: 4 row groups with disjoint f_key ranges [10..11], [100..101], [200..201], [300..301].
    let fact_schema = Arc::new(Schema::new(vec![
        Field::new("f_key", DataType::Int64, false),
        Field::new("f_val", DataType::Int64, false),
    ]));
    let fact_path = dir.join("fact.parquet");
    {
        let file = File::create(&fact_path).unwrap();
        let props = WriterProperties::builder().set_max_row_group_row_count(Some(2)).build();
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&fact_schema), Some(props)).unwrap();
        for base in [10_i64, 100, 200, 300] {
            let batch = RecordBatch::try_new(
                Arc::clone(&fact_schema),
                vec![
                    Arc::new(Int64Array::from(vec![base, base + 1])) as ArrayRef,
                    Arc::new(Int64Array::from(vec![1, 2])) as ArrayRef,
                ],
            )
            .unwrap();
            writer.write(&batch).unwrap();
        }
        writer.close().unwrap();
    }
    let fact_bytes = fs::read(&fact_path).unwrap();

    let head_calls = Arc::new(AtomicUsize::new(0));
    let get_paths = Arc::new(Mutex::new(Vec::new()));
    let store = Arc::new(PathCountingStore {
        inner: InMemory::new(),
        head_calls: Arc::clone(&head_calls),
        get_paths: Arc::clone(&get_paths),
    });
    let dim_obj = ObjectStorePath::from("warehouse/dim.parquet");
    let fact_obj = ObjectStorePath::from("warehouse/fact.parquet");
    store.put(&dim_obj, Bytes::copy_from_slice(&dim_bytes).into()).await.unwrap();
    store.put(&fact_obj, Bytes::copy_from_slice(&fact_bytes).into()).await.unwrap();

    let runtime_env = Arc::new(RuntimeEnv::default());
    let store_url = ObjectStoreUrl::parse("s3://lakehouse").unwrap();
    runtime_env.register_object_store(store_url.as_ref(), store);

    // Populate FileMetadataCache as the Iceberg provider does.
    let cache = runtime_env.cache_manager.get_file_metadata_cache();
    for (obj, local_path, len) in [(&dim_obj, &dim_path, dim_bytes.len()), (&fact_obj, &fact_path, fact_bytes.len())] {
        let reader = SerializedFileReader::try_from(local_path.as_path()).unwrap();
        let md = Arc::new(reader.metadata().clone());
        let meta = ObjectMeta {
            location: obj.clone(),
            last_modified: Default::default(),
            size: len as u64,
            e_tag: None,
            version: None,
        };
        cache_remote_parquet_footer(cache.as_ref(), &store_url, meta, md);
    }

    let dim_source = LocalParquetSource::from_files(
        vec![
            LocalParquetFile::object_store_uri("s3://lakehouse/warehouse/dim.parquet")
                .unwrap()
                .with_file_size_bytes(dim_bytes.len() as u64),
        ],
        Arc::clone(&dim_schema),
        vec!["d_key".into(), "d_name".into()],
    )
    .with_reader_predicate(Expr::binary(
        Expr::column("d_name"),
        BinaryOp::Eq,
        Expr::Literal(LiteralValue::Utf8("EUROPE".to_string())),
    ));
    let fact_source = LocalParquetSource::from_files(
        vec![
            LocalParquetFile::object_store_uri("s3://lakehouse/warehouse/fact.parquet")
                .unwrap()
                .with_file_size_bytes(fact_bytes.len() as u64),
        ],
        Arc::clone(&fact_schema),
        vec!["f_key".into(), "f_val".into()],
    );

    let mut builder = QueryPlanBuilder::new();
    let dim_node = builder.add_source(SourceNode::LocalParquet(dim_source));
    let fact_node = builder.add_source(SourceNode::LocalParquet(fact_source));
    let join_schema = Arc::new(Schema::new(vec![Field::new("f_val", DataType::Int64, false)]));
    let join_node = builder
        .add_join(
            dim_node,
            fact_node,
            JoinSpec::new(
                JoinType::Inner,
                vec![JoinKey::new(ColumnRef::input(0, "d_key", "d_key"), ColumnRef::input(1, "f_key", "f_key"))],
            )
            .with_build_side(JoinSide::Left)
            .with_output_projection(vec![JoinOutputColumn::new(
                JoinSide::Right,
                ColumnRef::input(1, "f_val", "f_val"),
                "f_val",
            )]),
            join_schema,
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(join_node).unwrap();

    let pruned = prune_native_query_plan(plan, &runtime_env, PlanningPolicy::default()).await.unwrap();
    let pruned_fact = local_parquet_source(&pruned, fact_node).expect("fact source present");
    assert_eq!(
        pruned_fact.files[0].row_groups.as_deref(),
        Some(&[2][..]),
        "dimension key 200 must prune the remote fact file down to row group 2"
    );
    assert_eq!(head_calls.load(Ordering::Relaxed), 0, "known sizes + cached footers must send zero HEADs");
    {
        let gets = get_paths.lock().unwrap();
        assert!(
            gets.iter().all(|path| path == "warehouse/dim.parquet"),
            "fact file must use cached footer with zero remote GETs, saw {gets:?}"
        );
    }

    // Oversized dimension source (row_group_rows > max_dimension_rows) skips with zero GETs.
    get_paths.lock().unwrap().clear();
    let oversized_dim = LocalParquetSource::from_files(
        vec![
            LocalParquetFile::object_store_uri("s3://lakehouse/warehouse/dim.parquet")
                .unwrap()
                .with_file_size_bytes(dim_bytes.len() as u64)
                .with_row_group_rows(vec![2_000_000]),
        ],
        Arc::clone(&dim_schema),
        vec!["d_key".into(), "d_name".into()],
    )
    .with_reader_predicate(Expr::binary(
        Expr::column("d_name"),
        BinaryOp::Eq,
        Expr::Literal(LiteralValue::Utf8("EUROPE".to_string())),
    ));
    let fact_source = LocalParquetSource::from_files(
        vec![
            LocalParquetFile::object_store_uri("s3://lakehouse/warehouse/fact.parquet")
                .unwrap()
                .with_file_size_bytes(fact_bytes.len() as u64),
        ],
        Arc::clone(&fact_schema),
        vec!["f_key".into(), "f_val".into()],
    );
    let mut builder = QueryPlanBuilder::new();
    let dim_node = builder.add_source(SourceNode::LocalParquet(oversized_dim));
    let fact_node = builder.add_source(SourceNode::LocalParquet(fact_source));
    let join_schema = Arc::new(Schema::new(vec![Field::new("f_val", DataType::Int64, false)]));
    let join_node = builder
        .add_join(
            dim_node,
            fact_node,
            JoinSpec::new(
                JoinType::Inner,
                vec![JoinKey::new(ColumnRef::input(0, "d_key", "d_key"), ColumnRef::input(1, "f_key", "f_key"))],
            )
            .with_build_side(JoinSide::Left)
            .with_output_projection(vec![JoinOutputColumn::new(
                JoinSide::Right,
                ColumnRef::input(1, "f_val", "f_val"),
                "f_val",
            )]),
            join_schema,
        )
        .unwrap();
    let oversized_plan = builder.finish_with_host_sink(join_node).unwrap();
    let unpruned = prune_native_query_plan(oversized_plan, &runtime_env, PlanningPolicy::default()).await.unwrap();
    assert_eq!(local_parquet_source(&unpruned, fact_node).unwrap().files[0].row_groups, None);
    assert!(get_paths.lock().unwrap().is_empty(), "oversized dimension must skip before any remote GET");
    assert_eq!(head_calls.load(Ordering::Relaxed), 0);

    remove_fixture(dir);
}
