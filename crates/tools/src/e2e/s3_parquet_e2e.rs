//! Explicit E2E for `s3://` Parquet scans through one S3 configuration.
//!
//! The runner needs real S3 or an S3-compatible service and an existing
//! bucket, so it stays out of Cargo test targets. It uploads generated Parquet
//! objects through the session's `s3://` object store, then runs one aggregate
//! over four layouts: one object, a prefix of three objects, one object whose
//! row group holds a column chunk larger than KvikIO's bounce buffer, and one
//! object that DataFusion splits into byte ranges. Each layout runs in a
//! native-required and a functions-only session from a library backend built
//! with the S3 storage, and in a native-required session built from server
//! configuration. Every check plans and executes through an attempt, because
//! only an attempt's planning invocation carries the remote footers native
//! lowering reads. Each final plan must be the disposition its mode requires
//! and each result must equal the generated data.
//!
//! Another check searches a vector object through `cuvs_cagra`: the second
//! search reuses the index of the first, and an object rewritten with the same
//! size gets a new index.
//!
//! The last scenario writes query results back with `COPY` through the Flight
//! SQL server, once in a single request and once as a multipart upload, and
//! checks that neither form replaces an object. The store that `COPY` writes
//! through is also checked alone, because the server refuses an existing
//! target before it sends the conditional requests.

use std::{
    env,
    error::Error,
    fmt::Write as _,
    fs,
    net::TcpListener,
    ops::Range,
    path::Path,
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use algeon::{
    attempt::{AttemptOptions, QueryAttempt},
    backend::{GpuBackend, GpuDeviceConfig, GpuDeviceProfile, GpuMemoryOwnership},
    native_exec::{NativeExecutionConfig, S3SourceStorageProfile},
    planner::{FinalPlanDisposition, GpuExecutionMode, NativeOptimizerConfig, classify_final_plan},
    server::{
        ALGEON_SERVER_CONFIG_FILE_ENV, FlightSqlServer, ServerConfig, ServerShutdown, backend_from_server_config,
        build_session_context_with_backend,
    },
};
use arrow_flight::{error::FlightError, sql::client::FlightSqlServiceClient};
use datafusion::{
    arrow::{
        array::{Array, ArrayRef, Float32Array, Int64Array, UInt64Array},
        datatypes::{DataType, Field, Schema},
        record_batch::RecordBatch,
    },
    datasource::{physical_plan::ParquetSource, source::DataSourceExec},
    execution::{SessionStateBuilder, object_store::ObjectStoreUrl},
    object_store::{Error as ObjectStoreError, ObjectStore, ObjectStoreExt, PutPayload, path::Path as ObjectStorePath},
    parquet::{arrow::ArrowWriter, file::properties::WriterProperties},
    physical_plan::ExecutionPlan,
    prelude::{ParquetReadOptions, SessionContext},
};
use futures::TryStreamExt;
use query_runtime::runtime::SourceStorageProfile;
use tokio_util::sync::CancellationToken;
use tonic::transport::Channel;

use crate::connection_retry::{ConnectionRetryConfig, connect_with_retry};

type E2eResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

const ENDPOINT_ENV: &str = "ALGEON_S3_PARQUET_E2E_ENDPOINT";
const BUCKET_ENV: &str = "ALGEON_S3_PARQUET_E2E_BUCKET";
const REGION_ENV: &str = "ALGEON_S3_PARQUET_E2E_REGION";
const DEFAULT_REGION: &str = "us-east-1";
const GROUPS: i64 = 7;
const SMALL_OBJECT_ROWS: i64 = 10_000;
const MULTI_OBJECT_COUNT: i64 = 3;
/// Large enough that one object spans many row groups and a few megabytes, so
/// a byte-range split lands inside it.
const RANGED_OBJECT_ROWS: i64 = 400_000;
const ROW_GROUP_ROWS: usize = 25_000;
/// One row group of this many rows stores `val` as a plain column chunk of
/// about 24 MiB. KvikIO's reactor backend refuses a device read sent as one
/// task above its 16 MiB bounce buffer, so the native reader has to split the
/// read into tasks.
const LARGE_CHUNK_OBJECT_ROWS: i64 = 3_000_000;
const RANGE_TARGET_PARTITIONS: usize = 4;
const QUERY: &str = "SELECT grp, COUNT(*) AS n, SUM(val) AS total FROM t GROUP BY grp ORDER BY grp";
const CREATE_ONLY_PUT: &str = "create-only-put";
const CREATE_ONLY_MULTIPART: &str = "create-only-multipart";
const CLOSE_TIMEOUT: Duration = Duration::from_secs(60);
const CONNECT_BUDGET: Duration = Duration::from_secs(20);
const CONNECT_BACKOFF: Duration = Duration::from_millis(50);
/// `(name, projection, rows)` of each `COPY`, over the case with a large
/// column chunk. DataFusion sends an output below 10 MiB in one request, so the
/// second projection has values that do not compress.
const COPIES: [(&str, &str, i64); 2] = [
    ("one-request", "id, grp, val FROM source WHERE id < 10000", 10_000),
    (
        "multipart",
        "id, grp, (id * 2654435761) % 4294967291 AS val, (id * 2246822519) % 4294967279 AS more FROM source",
        LARGE_CHUNK_OBJECT_ROWS,
    ),
];
/// One process installs device memory options once, so every backend of the
/// run has the cache share that index reuse needs.
const CACHE_SHARE_BYTES: u64 = 1024 * 1024 * 1024;
const VECTOR_ROWS: i64 = 2_048;
const VECTOR_DIMS: i64 = 8;

struct Settings {
    endpoint: Option<String>,
    bucket: String,
    region: String,
    storage: S3SourceStorageProfile,
}

struct Object {
    key: String,
    ids: Range<i64>,
}

struct Case {
    name: &'static str,
    location: String,
    objects: Vec<Object>,
    ranges: Ranges,
    row_group_rows: usize,
}

/// Byte ranges a case expects in its scanned plan.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ranges {
    /// Every object scans whole.
    Whole,
    /// The case makes DataFusion split its one object into byte ranges.
    Split,
    /// The object is above DataFusion's default split size, so a CPU plan
    /// divides it and a native plan reads it whole. The count is not checked.
    BySize,
}

pub async fn run(args: Vec<String>) -> E2eResult<()> {
    if let Some(arg) = args.first() {
        if arg == "-h" || arg == "--help" {
            print_usage();
            return Ok(());
        }
        return Err(format!("unknown s3-parquet-e2e argument: {arg}").into());
    }
    let settings = Settings::from_env()?;
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let run_id = format!("{}-{nanos}", std::process::id());
    let cases = cases(&settings.bucket, &run_id);

    let backend = library_backend(&settings.storage, GpuExecutionMode::NativeRequired)?;
    let ctx = library_session(&backend)?;
    let store = ctx.runtime_env().object_store(ObjectStoreUrl::parse(format!("s3://{}", settings.bucket))?)?;
    close(ctx, backend)?;

    let mut uploaded = Vec::new();
    let copy_prefix = format!("algeon-s3-parquet-e2e/{run_id}/copy");
    let result = async {
        upload(store.as_ref(), &cases, &mut uploaded).await?;
        run_scenarios(&settings, &cases, &run_id).await?;
        check_index_reuse(&settings, store.as_ref(), &run_id, &mut uploaded).await?;
        uploaded.extend(COPIES.map(|(name, ..)| ObjectStorePath::from(format!("{copy_prefix}/{name}.parquet"))));
        uploaded.extend(
            [CREATE_ONLY_PUT, CREATE_ONLY_MULTIPART].map(|name| ObjectStorePath::from(format!("{copy_prefix}/{name}"))),
        );
        check_create_only_writes(&settings, &copy_prefix).await?;
        run_copies(&settings, &cases, &copy_prefix, &run_id).await
    }
    .await;
    let cleanup = delete(store.as_ref(), &uploaded).await;
    result?;
    cleanup?;
    println!("s3_parquet_e2e ok");
    Ok(())
}

async fn run_scenarios(settings: &Settings, cases: &[Case], run_id: &str) -> E2eResult<()> {
    for (label, mode, disposition) in [
        ("library native_required", GpuExecutionMode::NativeRequired, FinalPlanDisposition::Native),
        ("library functions_only", GpuExecutionMode::FunctionsOnly, FinalPlanDisposition::DataFusion),
    ] {
        let backend = library_backend(&settings.storage, mode)?;
        let ctx = library_session(&backend)?;
        check_cases(label, &backend, &ctx, cases, disposition).await?;
        close(ctx, backend)?;
        println!("{label} ok");
    }

    let config_dir = env::temp_dir().join(format!("algeon-s3-parquet-e2e-{run_id}"));
    let result = async {
        let config = server_config(&config_dir, settings, &[])?;
        let backend = backend_from_server_config(&config)?;
        let ctx = build_session_context_with_backend(&config, &backend).await?;
        check_cases("server native_required", &backend, &ctx, cases, FinalPlanDisposition::Native).await?;
        close(ctx, backend)
    }
    .await;
    fs::remove_dir_all(&config_dir)?;
    result?;
    println!("server native_required ok");
    Ok(())
}

/// Writes one key in each form of request that `COPY` uses. The service must
/// refuse the second write of each form.
async fn check_create_only_writes(settings: &Settings, copy_prefix: &str) -> E2eResult<()> {
    let store = SourceStorageProfile::s3("copy", settings.storage.clone())
        .build_s3_create_only_store(&settings.bucket, &settings.region)?;
    let put_key = ObjectStorePath::from(format!("{copy_prefix}/{CREATE_ONLY_PUT}"));
    store.put(&put_key, PutPayload::from_static(b"first")).await?;
    expect_exists("PutObject", store.put(&put_key, PutPayload::from_static(b"second")).await)?;

    let multipart_key = ObjectStorePath::from(format!("{copy_prefix}/{CREATE_ONLY_MULTIPART}"));
    // Both uploads are open before the object exists.
    let mut first = store.put_multipart(&multipart_key).await?;
    let mut second = store.put_multipart(&multipart_key).await?;
    first.put_part(PutPayload::from_static(b"first")).await?;
    second.put_part(PutPayload::from_static(b"second")).await?;
    first.complete().await?;
    expect_exists("CompleteMultipartUpload", second.complete().await)?;
    second.abort().await?;
    println!("create-only writes ok");
    Ok(())
}

fn expect_exists<T>(request: &str, result: Result<T, ObjectStoreError>) -> E2eResult<()> {
    match result {
        Err(ObjectStoreError::AlreadyExists { .. }) => Ok(()),
        Err(error) => Err(format!("{request} over an existing object: {error}").into()),
        Ok(_) => Err(format!("{request} ignored `If-None-Match: *` and replaced an object").into()),
    }
}

/// Serves the bucket over Flight SQL with `copy_prefix` as the only `COPY`
/// target and writes each of [`COPIES`] there.
async fn run_copies(settings: &Settings, cases: &[Case], copy_prefix: &str, run_id: &str) -> E2eResult<()> {
    let source = &cases.iter().max_by_key(|case| case.row_group_rows).ok_or("no source case")?.location;
    let allowed = format!("s3://{}/{copy_prefix}", settings.bucket);
    let config_dir = env::temp_dir().join(format!("algeon-s3-parquet-e2e-copy-{run_id}"));
    let result = async {
        let config = server_config(&config_dir, settings, &[&allowed])?;
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}", listener.local_addr()?);
        let shutdown = CancellationToken::new();
        let server = FlightSqlServer::builder()
            .config(config)
            .listener(listener)
            .shutdown(ServerShutdown::Token(shutdown.clone()))
            .build()
            .await?;
        let serving = tokio::spawn(server.serve());
        let checks = check_copies(&url, source, &allowed).await;
        shutdown.cancel();
        serving.await??;
        checks
    }
    .await;
    fs::remove_dir_all(&config_dir)?;
    result
}

async fn check_copies(url: &str, source: &str, allowed: &str) -> E2eResult<()> {
    let mut client = connect_with_retry(
        url,
        ConnectionRetryConfig::time_budget(CONNECT_BUDGET, CONNECT_BACKOFF),
        FlightSqlServiceClient::new,
        |error| format!("no Flight SQL server accepted connections at {url}: {error}"),
    )
    .await?;
    let table = |name: &str, location: &str| {
        format!("CREATE OR REPLACE EXTERNAL TABLE {name} STORED AS PARQUET LOCATION '{location}'")
    };
    execute(&mut client, &table("source", source)).await?;

    let outside = format!("COPY (SELECT id FROM source) TO '{allowed}-other/x.parquet' STORED AS PARQUET");
    expect_failure(execute(&mut client, &outside).await, "copy.allowed_targets")?;

    for (name, projection, rows) in COPIES {
        let query = format!("SELECT {projection}");
        let target = format!("{allowed}/{name}.parquet");
        let copy = format!("COPY ({query}) TO '{target}' STORED AS PARQUET");
        let batches = execute(&mut client, &copy).await?;
        let written = batches
            .first()
            .and_then(|batch| batch.column(0).as_any().downcast_ref::<UInt64Array>())
            .map(|count| count.value(0));
        if written != Some(rows.cast_unsigned()) {
            return Err(format!("{name}: COPY returned {written:?}, expected {rows} rows").into());
        }

        execute(&mut client, &table("written", &target)).await?;
        let totals = |rows: &str| {
            format!("SELECT grp, COUNT(*) AS n, SUM(val) + SUM(id) AS total FROM ({rows}) GROUP BY grp ORDER BY grp")
        };
        let expected = totals(&query);
        let read_back = totals("SELECT id, grp, val FROM written");
        let expected = result_rows(&execute(&mut client, &expected).await?)?;
        let observed = result_rows(&execute(&mut client, &read_back).await?)?;
        if observed != expected {
            return Err(format!("{name}: the object holds {observed:?}, expected {expected:?}").into());
        }

        expect_failure(execute(&mut client, &copy).await, "already exists")?;
        let kept = result_rows(&execute(&mut client, &read_back).await?)?;
        if kept != expected {
            return Err(format!("{name}: a refused COPY changed the object to {kept:?}").into());
        }
        println!("server COPY, {name}: {rows} rows written, existing object kept");
    }
    Ok(())
}

async fn execute(client: &mut FlightSqlServiceClient<Channel>, sql: &str) -> Result<Vec<RecordBatch>, FlightError> {
    let info = client.execute(sql.to_owned(), None).await?;
    let mut batches = Vec::new();
    for ticket in info.endpoint.into_iter().filter_map(|endpoint| endpoint.ticket) {
        batches.extend(client.do_get(ticket).await?.try_collect::<Vec<_>>().await?);
    }
    Ok(batches)
}

fn expect_failure(result: Result<Vec<RecordBatch>, FlightError>, message: &str) -> E2eResult<()> {
    match result {
        Err(error) if error.to_string().contains(message) => Ok(()),
        Err(error) => Err(format!("expected a failure with `{message}`, got: {error}").into()),
        Ok(_) => Err(format!("expected a failure with `{message}`, but the statement succeeded").into()),
    }
}

impl Settings {
    fn from_env() -> E2eResult<Self> {
        let bucket = required_env(BUCKET_ENV)?;
        let endpoint = optional_env(ENDPOINT_ENV);
        let region = optional_env(REGION_ENV)
            .or_else(|| optional_env("AWS_REGION"))
            .unwrap_or_else(|| DEFAULT_REGION.to_owned());
        let mut storage = S3SourceStorageProfile::default_chain().with_region(region.clone());
        // A custom endpoint is addressed path-style. Real S3 keeps the
        // default virtual-hosted addressing.
        if let Some(endpoint) = &endpoint {
            storage = storage.with_endpoint(endpoint.clone()).with_path_style_access(true);
        }
        Ok(Self { endpoint, bucket, region, storage })
    }
}

fn print_usage() {
    println!(
        "Usage: s3-parquet-e2e\n\n\
         Uploads generated Parquet objects under a unique key prefix, checks one object, a prefix of three\n\
         objects, one object with a 24 MiB column chunk and one object split into byte ranges in library\n\
         and server-configured sessions, checks vector index reuse over an object that it rewrites, writes\n\
         results back with COPY, and deletes the objects. {BUCKET_ENV} names an existing bucket. {ENDPOINT_ENV} selects an\n\
         S3-compatible service addressed path-style; without it the run uses real S3 with virtual-hosted\n\
         addressing. {REGION_ENV} defaults to AWS_REGION, then {DEFAULT_REGION}. Credentials come from the\n\
         default AWS chain.\n\n\
         Local RustFS (compose file: crates/tools/fixtures/s3-local/compose.yaml):\n\
           docker compose -f crates/tools/fixtures/s3-local/compose.yaml up -d --wait\n\
           ALGEON_S3_PARQUET_E2E_ENDPOINT=http://127.0.0.1:9000 ALGEON_S3_PARQUET_E2E_BUCKET=algeon-e2e \\\n\
           AWS_ACCESS_KEY_ID=algeon-e2e AWS_SECRET_ACCESS_KEY=algeon-e2e-secret \\\n\
             flock /tmp/cudf-gpu.lock cargo run -p tools --features s3-parquet-e2e -- s3-parquet-e2e\n\
           docker compose -f crates/tools/fixtures/s3-local/compose.yaml down -v\n\n\
         Real S3 (credentials from the default chain):\n\
           ALGEON_S3_PARQUET_E2E_BUCKET=<bucket> ALGEON_S3_PARQUET_E2E_REGION=<region> \\\n\
             flock /tmp/cudf-gpu.lock cargo run -p tools --features s3-parquet-e2e -- s3-parquet-e2e"
    );
}

fn required_env(name: &str) -> E2eResult<String> {
    optional_env(name).ok_or_else(|| format!("{name} must be set").into())
}

fn optional_env(name: &str) -> Option<String> {
    env::var(name).ok().filter(|value| !value.is_empty())
}

fn device() -> GpuDeviceConfig {
    let profile = GpuDeviceProfile::new(0).with_cache_cap_bytes(CACHE_SHARE_BYTES);
    GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive)
}

fn library_backend(storage: &S3SourceStorageProfile, mode: GpuExecutionMode) -> E2eResult<GpuBackend> {
    let optimizer_config = NativeOptimizerConfig::default()
        .with_execution_mode(mode)
        .with_native_execution_config(NativeExecutionConfig::default().with_s3_storage(storage.clone()));
    Ok(GpuBackend::builder()
        .with_execution_mode(optimizer_config.execution_mode())
        .with_native_execution_config(optimizer_config.native_execution_config().clone())
        .with_native_optimizer_options(optimizer_config.native_optimizer_options().clone())
        .with_devices([device()])
        .build()?)
}

fn library_session(backend: &GpuBackend) -> E2eResult<SessionContext> {
    let state = backend.install_on(SessionStateBuilder::new_with_default_features())?.build();
    Ok(SessionContext::new_with_state(state))
}

fn server_config(dir: &Path, settings: &Settings, copy_targets: &[&str]) -> E2eResult<ServerConfig> {
    fs::create_dir_all(dir)?;
    let path = dir.join("server.toml");
    let mut toml = String::from("[native]\nexecution_mode = \"native_required\"\n\n[s3]\n");
    writeln!(toml, "region = \"{}\"", settings.region)?;
    if let Some(endpoint) = &settings.endpoint {
        writeln!(toml, "endpoint = \"{endpoint}\"\npath_style = true")?;
    }
    writeln!(toml, "\n[copy]\nallowed_targets = {copy_targets:?}")?;
    writeln!(toml, "\n[[admission.device_profiles]]\ndevice_ordinal = 0\ncache_cap_bytes = {CACHE_SHARE_BYTES}")?;
    fs::write(&path, toml)?;
    let config = ServerConfig::from_vars([(ALGEON_SERVER_CONFIG_FILE_ENV, path.to_string_lossy().into_owned())])?;
    Ok(config.with_gpu_memory_ownership([(0, GpuMemoryOwnership::WholeDeviceExclusive)]))
}

fn close(ctx: SessionContext, backend: GpuBackend) -> E2eResult<()> {
    // The next backend in this process needs the owner lease this one holds.
    drop(ctx);
    backend.close_and_wait(CLOSE_TIMEOUT)?;
    Ok(())
}

fn cases(bucket: &str, run_id: &str) -> Vec<Case> {
    let prefix = format!("algeon-s3-parquet-e2e/{run_id}");
    let single_key = format!("{prefix}/single/data.parquet");
    let ranged_key = format!("{prefix}/ranged/data.parquet");
    let large_chunk_key = format!("{prefix}/large-chunk/data.parquet");
    let multi_objects = (0..MULTI_OBJECT_COUNT)
        .map(|index| Object {
            key: format!("{prefix}/multi/part-{index}.parquet"),
            ids: index * SMALL_OBJECT_ROWS..(index + 1) * SMALL_OBJECT_ROWS,
        })
        .collect();
    vec![
        Case {
            name: "one object",
            location: format!("s3://{bucket}/{single_key}"),
            objects: vec![Object { key: single_key, ids: 0..SMALL_OBJECT_ROWS }],
            ranges: Ranges::Whole,
            row_group_rows: ROW_GROUP_ROWS,
        },
        Case {
            name: "prefix of three objects",
            location: format!("s3://{bucket}/{prefix}/multi/"),
            objects: multi_objects,
            ranges: Ranges::Whole,
            row_group_rows: ROW_GROUP_ROWS,
        },
        Case {
            name: "one object with a column chunk above the KvikIO bounce buffer",
            location: format!("s3://{bucket}/{large_chunk_key}"),
            objects: vec![Object { key: large_chunk_key, ids: 0..LARGE_CHUNK_OBJECT_ROWS }],
            ranges: Ranges::BySize,
            row_group_rows: usize::try_from(LARGE_CHUNK_OBJECT_ROWS).expect("row count fits usize"),
        },
        Case {
            name: "one object in byte ranges",
            location: format!("s3://{bucket}/{ranged_key}"),
            objects: vec![Object { key: ranged_key, ids: 0..RANGED_OBJECT_ROWS }],
            ranges: Ranges::Split,
            row_group_rows: ROW_GROUP_ROWS,
        },
    ]
}

fn object_batch(ids: &Range<i64>) -> E2eResult<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("grp", DataType::Int64, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let ids = ids.clone().collect::<Vec<_>>();
    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ids.clone())),
            Arc::new(Int64Array::from(ids.iter().map(|id| id % GROUPS).collect::<Vec<_>>())),
            Arc::new(Int64Array::from(ids.iter().map(|id| id * 2).collect::<Vec<_>>())),
        ],
    )?)
}

/// Writes the generated objects through the object store the installed S3
/// storage resolves for the bucket. Keys are recorded before each write so a
/// failed run still deletes what reached the bucket.
async fn upload(store: &dyn ObjectStore, cases: &[Case], uploaded: &mut Vec<ObjectStorePath>) -> E2eResult<()> {
    for case in cases {
        let properties = WriterProperties::builder().set_max_row_group_row_count(Some(case.row_group_rows)).build();
        for object in &case.objects {
            let batch = object_batch(&object.ids)?;
            let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(properties.clone()))?;
            writer.write(&batch)?;
            let bytes = writer.into_inner()?;
            let path = ObjectStorePath::from(object.key.as_str());
            uploaded.push(path.clone());
            store.put(&path, bytes.into()).await?;
        }
    }
    Ok(())
}

async fn delete(store: &dyn ObjectStore, uploaded: &[ObjectStorePath]) -> E2eResult<()> {
    for path in uploaded {
        store.delete(path).await?;
    }
    Ok(())
}

async fn check_cases(
    label: &str,
    backend: &GpuBackend,
    ctx: &SessionContext,
    cases: &[Case],
    disposition: FinalPlanDisposition,
) -> E2eResult<()> {
    for case in cases {
        if case.ranges == Ranges::Split {
            split_scans_into_ranges(ctx);
        }
        let ranged_files = check(backend, ctx, case, disposition)
            .await
            .map_err(|error| -> Box<dyn Error + Send + Sync> { format!("{label}, {}: {error}", case.name).into() })?;
        println!("{label}, {}: {disposition} plan, {ranged_files} ranged files, result ok", case.name);
    }
    Ok(())
}

/// Searches one vector object twice, rewrites it with the same size, and
/// searches twice again in the same session. The rewrite gives each vector to another ID, so an
/// index kept from the first version returns the wrong neighbor.
async fn check_index_reuse(
    settings: &Settings,
    store: &dyn ObjectStore,
    run_id: &str,
    uploaded: &mut Vec<ObjectStorePath>,
) -> E2eResult<()> {
    let path = ObjectStorePath::from(format!("algeon-s3-parquet-e2e/{run_id}/vectors/data.parquet"));
    let location = format!("s3://{}/{path}", settings.bucket);
    let backend = library_backend(&settings.storage, GpuExecutionMode::NativePreferred)?;
    // The rewrite must be visible to a session that already read the table.
    let ctx = backend.session_builder().with_cuvs_sql().build()?;
    uploaded.push(path.clone());
    let mut sizes = Vec::new();
    for (version, reversed, neighbor) in [("first", false, 7), ("rewritten", true, VECTOR_ROWS - 1 - 7)] {
        let bytes = vector_object(reversed)?;
        sizes.push(bytes.len());
        store.put(&path, bytes.into()).await?;
        if sizes.len() == 1 {
            ctx.register_parquet("vectors", &location, ParquetReadOptions::default()).await?;
        }
        for outcome in ["built", "hit"] {
            let observed = nearest_to_row_seven(&backend, &ctx).await?;
            if observed != (vec![neighbor], vec![outcome.to_owned()]) {
                return Err(
                    format!("{version} object: search returned {observed:?}, expected {neighbor} {outcome}").into()
                );
            }
            println!("vector index over the {version} object: {outcome}, neighbor {neighbor} ok");
        }
    }
    if sizes[0] != sizes[1] {
        return Err(format!("the rewrite changed the object size: {sizes:?}").into());
    }
    backend.close_and_wait(CLOSE_TIMEOUT)?;
    Ok(())
}

fn vector_component(row: i64, dim: i64) -> f32 {
    ((row * (dim + 3) * 7_919 + row * row * (dim + 1)) % 10_007) as f32 / 10_007.0
}

fn vector_object(reversed: bool) -> E2eResult<Vec<u8>> {
    let fields = std::iter::once(Field::new("id", DataType::Int64, false))
        .chain((0..VECTOR_DIMS).map(|dim| Field::new(format!("d{dim}"), DataType::Float32, false)))
        .collect::<Vec<_>>();
    let ids = (0..VECTOR_ROWS).map(|row| if reversed { VECTOR_ROWS - 1 - row } else { row });
    let mut columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from_iter_values(ids))];
    columns.extend((0..VECTOR_DIMS).map(|dim| {
        let values = (0..VECTOR_ROWS).map(|row| vector_component(row, dim));
        Arc::new(Float32Array::from_iter_values(values)) as ArrayRef
    }));
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?;
    // Without compression or dictionaries, the order of IDs keeps the size.
    let properties = WriterProperties::builder().set_dictionary_enabled(false).build();
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), Some(properties))?;
    writer.write(&batch)?;
    Ok(writer.into_inner()?)
}

/// Returns the nearest neighbor of the vector in row 7 and the index cache
/// outcomes of the attempt.
async fn nearest_to_row_seven(backend: &GpuBackend, ctx: &SessionContext) -> E2eResult<(Vec<i64>, Vec<String>)> {
    let point = (0..VECTOR_DIMS)
        .map(|dim| format!("CAST({:?} AS REAL) AS d{dim}", vector_component(7, dim)))
        .collect::<Vec<_>>()
        .join(", ");
    let query = format!(
        "SELECT neighbor_id FROM cuvs_cagra(dataset => (SELECT * FROM vectors), queries => (SELECT 0 AS id, {point}), \
         k => 1, metric => 'sqeuclidean', graph_degree => 32, intermediate_graph_degree => 64, itopk_size => 128)"
    );
    let attempt = backend.begin_attempt(AttemptOptions::default())?;
    let plan = attempt.plan_sql(ctx, &query).await?;
    let batches = attempt.execute_physical_plan(plan, ctx)?.try_collect::<Vec<_>>().await?;
    attempt.completion().await;
    let execution = attempt.sealed_native_execution_snapshot().ok_or("the vector search has no execution snapshot")?;
    let mut neighbors = Vec::new();
    for batch in &batches {
        let ids = batch.column(0).as_any().downcast_ref::<Int64Array>().ok_or("neighbor_id is not Int64")?;
        neighbors.extend(ids.values());
    }
    Ok((
        neighbors,
        execution
            .metrics
            .vector_index_cache_rows
            .iter()
            .map(|row| row.bypass_reason.clone().unwrap_or_else(|| row.outcome.clone()))
            .collect(),
    ))
}

/// Lets DataFusion split the one object of the ranged case across several
/// file groups. The setting stays on the session for the cases after it.
fn split_scans_into_ranges(ctx: &SessionContext) {
    let state = ctx.state_ref();
    let mut state = state.write();
    let options = state.config_mut().options_mut();
    options.optimizer.repartition_file_min_size = 1;
    options.execution.target_partitions = RANGE_TARGET_PARTITIONS;
}

/// Plans and runs the aggregate over the case's objects as one attempt and
/// returns the number of byte-ranged files in the scanned plan.
async fn check(
    backend: &GpuBackend,
    ctx: &SessionContext,
    case: &Case,
    disposition: FinalPlanDisposition,
) -> E2eResult<usize> {
    ctx.register_parquet("t", &case.location, ParquetReadOptions::default()).await?;
    let attempt = backend.begin_attempt(AttemptOptions::default())?;
    let plan = attempt.plan_sql(ctx, QUERY).await?;
    let observed = classify_final_plan(plan.as_ref());
    if observed != disposition {
        return Err(format!("final plan is {observed}, expected {disposition}").into());
    }
    let ranged_files = ranged_file_count(&attempt, plan.as_ref(), disposition);
    let expected = match case.ranges {
        Ranges::Whole => Some(false),
        Ranges::Split => Some(true),
        Ranges::BySize => None,
    };
    if let Some(split) = expected
        && split != (ranged_files > 1)
    {
        return Err(format!(
            "plan has {ranged_files} ranged files, but the case expects {}",
            if split { "several" } else { "none" }
        )
        .into());
    }
    let batches = attempt.execute_physical_plan(plan, ctx)?.try_collect::<Vec<_>>().await?;
    let rows = result_rows(&batches)?;
    let expected = expected_rows(case);
    if rows != expected {
        return Err(format!("query returned {rows:?}, expected {expected:?}").into());
    }
    ctx.deregister_table("t")?;
    Ok(ranged_files)
}

/// A native plan no longer holds the file scan, so its ranged files come from
/// the attempt's source diagnostics. A DataFusion plan still holds them.
fn ranged_file_count(attempt: &QueryAttempt, plan: &dyn ExecutionPlan, disposition: FinalPlanDisposition) -> usize {
    match disposition {
        FinalPlanDisposition::Native => attempt.planning_diagnostics().map_or(0, |diagnostics| {
            diagnostics.source_diagnostics.iter().map(|source| source.ranged_file_count).sum()
        }),
        _ => datafusion_ranged_files(plan),
    }
}

fn datafusion_ranged_files(plan: &dyn ExecutionPlan) -> usize {
    let own = plan
        .downcast_ref::<DataSourceExec>()
        .and_then(|scan| scan.downcast_to_file_source::<ParquetSource>())
        .map_or(0, |(file_scan, _)| {
            file_scan.file_groups.iter().flat_map(|group| group.files()).filter(|file| file.range.is_some()).count()
        });
    own + plan.children().into_iter().map(|child| datafusion_ranged_files(child.as_ref())).sum::<usize>()
}

fn result_rows(batches: &[RecordBatch]) -> E2eResult<Vec<(i64, i64, i64)>> {
    let mut rows = Vec::new();
    for batch in batches {
        let column = |index: usize| -> E2eResult<&Int64Array> {
            Ok(batch.column(index).as_any().downcast_ref::<Int64Array>().ok_or("result column is not Int64")?)
        };
        let (grp, count, total) = (column(0)?, column(1)?, column(2)?);
        for row in 0..batch.num_rows() {
            rows.push((grp.value(row), count.value(row), total.value(row)));
        }
    }
    Ok(rows)
}

fn expected_rows(case: &Case) -> Vec<(i64, i64, i64)> {
    (0..GROUPS)
        .map(|grp| {
            let ids = case.objects.iter().flat_map(|object| object.ids.clone()).filter(|id| id % GROUPS == grp);
            let count = i64::try_from(ids.clone().count()).unwrap_or(i64::MAX);
            (grp, count, ids.map(|id| id * 2).sum::<i64>())
        })
        .collect()
}
