//! `COPY` over Flight SQL: which targets the server writes, what it refuses,
//! and that a refused statement leaves nothing behind.

use std::{path::PathBuf, sync::atomic::AtomicUsize};

use arrow::{array::UInt64Array, compute::concat_batches};
use datafusion::{
    catalog::streaming::StreamingTable,
    execution::TaskContext,
    physical_plan::{SendableRecordBatchStream, stream::RecordBatchStreamAdapter, streaming::PartitionStream},
};
use futures::{StreamExt, stream};
use parquet::{arrow::arrow_reader::ParquetRecordBatchReaderBuilder, basic::Compression};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener as TokioTcpListener, TcpStream},
    sync::{Notify, Semaphore},
};

use super::*;

/// A strict server over `edges(src, dst)` with rows `(0, 1)` and `(1, 2)`.
struct CopyServer {
    dir: tempfile::TempDir,
    ctx: Arc<SessionContext>,
    client: FlightSqlServiceClient<Channel>,
    server: JoinHandle<ServerResult<()>>,
    shutdown: CancellationToken,
}

impl CopyServer {
    /// `copy` is the `[copy]` table. `{out}` in it names the directory `out`.
    async fn start(copy: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("data");
        for directory in [&data, &dir.path().join("out/sub"), &dir.path().join("out-secret")] {
            std::fs::create_dir_all(directory).unwrap();
        }
        std::os::unix::fs::symlink(dir.path().join("out-secret"), dir.path().join("out/escape")).unwrap();
        write_update_edges_parquet(&data.join("edges.parquet"));
        let config_path = dir.path().join("server.toml");
        let toml = format!(
            "[[admission.device_profiles]]\ndevice_ordinal = 0\n\n[data]\nroot = {data:?}\n\n{}",
            copy.replace("{out}", dir.path().join("out").to_str().unwrap())
        );
        std::fs::write(&config_path, toml).unwrap();
        let mut config =
            ServerConfig::from_vars([(ALGEON_SERVER_CONFIG_FILE_ENV, config_path.to_str().unwrap())]).unwrap();
        declare_test_gpu_ownership(&mut config);
        let (listener, addr) = free_local_addr();
        config.bind_addr = addr;
        let shutdown = CancellationToken::new();
        let server = FlightSqlServer::builder()
            .config(config)
            .listener(listener)
            .shutdown(ServerShutdown::Token(shutdown.clone()))
            .build()
            .await
            .unwrap();
        let ctx = Arc::clone(server.session_context());
        let server = tokio::spawn(server.serve());
        Self { client: connect_with_retry(addr).await, dir, ctx, server, shutdown }
    }

    /// Stops the server and waits for the drain, which releases the one GPU backend a process can
    /// own. A test that starts another server needs that; an aborted server releases it later.
    async fn stop(self) {
        self.shutdown.cancel();
        timeout(Duration::from_secs(30), self.server).await.expect("the drain ends").unwrap().unwrap();
    }

    fn path(&self, relative: &str) -> PathBuf {
        self.dir.path().join(relative)
    }

    /// Every file below the allowed directory and its sibling, with its size.
    fn files(&self) -> Vec<(PathBuf, u64)> {
        let mut pending = vec![self.path("out"), self.path("out-secret")];
        let mut files = Vec::new();
        while let Some(directory) = pending.pop() {
            for entry in std::fs::read_dir(directory).unwrap() {
                let path = entry.unwrap().path();
                // A temporary file can disappear during the walk.
                match path.symlink_metadata() {
                    Ok(metadata) if metadata.is_dir() => pending.push(path),
                    Ok(metadata) if metadata.is_file() => files.push((path, metadata.len())),
                    _ => {},
                }
            }
        }
        files.sort();
        files
    }

    /// Waits until the writer has put a file on disk, or until none is left.
    async fn wait_for_files(&self, present: bool) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while self.files().is_empty() == present {
            assert!(Instant::now() < deadline, "expected files={present}, found {:?}", self.files());
            sleep(Duration::from_millis(20)).await;
        }
    }

    async fn run(&mut self, sql: &str) -> Result<Vec<RecordBatch>, tonic::Status> {
        let result = async {
            let info = self.client.execute(sql.to_string(), None).await?;
            let ticket = info.endpoint[0].ticket.clone().unwrap();
            self.client.do_get(ticket).await?.try_collect::<Vec<_>>().await
        };
        result.await.map_err(unwrap_flight_status)
    }

    async fn refused(&mut self, sql: &str, code: &str, message: &str) {
        let before = self.files();
        let status = self.run(sql).await.expect_err(sql);
        let metadata = status.metadata().get(ERROR_CODE_METADATA_KEY).map(|value| value.to_str().unwrap().to_string());
        assert_eq!(metadata.as_deref(), Some(code), "{sql}: {status:?}");
        assert!(status.message().contains(message), "{sql}: {status:?}");
        assert_query_id_metadata(&status);
        assert_eq!(self.files(), before, "{sql} wrote a file");
    }
}

fn row_count(batches: &[RecordBatch]) -> u64 {
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    let batch = batches.iter().find(|batch| batch.num_rows() == 1).unwrap();
    assert_eq!(batch.schema().field(0).name(), "count");
    batch.column(0).as_any().downcast_ref::<UInt64Array>().unwrap().value(0)
}

fn read_parquet(path: &Path) -> Vec<RecordBatch> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap()).unwrap().build().unwrap();
    reader.map(Result::unwrap).collect()
}

const ALLOW_OUT: &str = "[copy]\nallowed_targets = [\"{out}\"]\n";

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copy_is_refused_on_every_channel_by_default() {
    let mut server = CopyServer::start("").await;
    let copy =
        format!("COPY (SELECT src FROM edges) TO '{}' STORED AS PARQUET", server.path("out/x.parquet").display());
    let statement = "Flight SQL statement query does not support DML or COPY statements";
    server.refused(&copy, "unsupported_operator", statement).await;

    for (error, message) in [
        (
            server.client.prepare(copy.clone(), None).await.map(drop).unwrap_err(),
            "Flight SQL prepared DML and COPY statements are not supported",
        ),
        (
            server.client.execute_update(copy, None).await.map(drop).unwrap_err(),
            "Flight SQL update DoPut does not yet support DML or COPY statements",
        ),
    ] {
        let status = unwrap_flight_status(error);
        assert_error_metadata(&status, "unsupported_operator", "unsupported", "permanent");
        assert!(status.message().contains(message), "{status:?}");
    }
    assert!(server.files().is_empty());
    server.server.abort();
}

/// An allowed target admits a `COPY` that is the whole statement. Inside
/// `EXPLAIN` the target is not checked, so the `COPY` stays refused.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_allowed_target_does_not_admit_a_write_inside_explain() {
    const STATEMENT: &str = "Flight SQL statement query does not support DML or COPY statements";
    const PREPARED: &str = "Flight SQL prepared DML and COPY statements are not supported";
    const COPY: &str = "COPY is not supported inside EXPLAIN; use EXPLAIN GPU with the query that COPY writes";
    const DML: &str = "DML statements are not supported over Flight SQL";
    let select = "SELECT src FROM edges";
    for (config, copy_messages, insert_messages) in
        [("", [STATEMENT, PREPARED], [STATEMENT, PREPARED]), (ALLOW_OUT, [COPY, COPY], [DML, DML])]
    {
        let mut server =
            CopyServer::start(&format!("[native]\nexecution_mode = \"native_preferred\"\n\n{config}")).await;
        write_update_edges_parquet(&server.path("out-secret/part-0.parquet"));
        let sink =
            format!("CREATE EXTERNAL TABLE sink STORED AS PARQUET LOCATION '{}/'", server.path("out-secret").display());
        server.run(&sink).await.unwrap();
        let copy = format!("COPY ({select}) TO '{}' STORED AS PARQUET", server.path("out/x.parquet").display());
        let insert = "INSERT INTO sink SELECT src, dst FROM edges".to_string();
        for (write, [statement, prepared]) in [(copy, copy_messages), (insert, insert_messages)] {
            for explain in ["EXPLAIN", "EXPLAIN ANALYZE", "EXPLAIN ANALYZE VERBOSE", "EXPLAIN EXPLAIN ANALYZE"] {
                let sql = format!("{explain} {write}");
                server.refused(&sql, "unsupported_operator", statement).await;
                let status = unwrap_flight_status(server.client.prepare(sql, None).await.map(drop).unwrap_err());
                assert_error_metadata(&status, "unsupported_operator", "unsupported", "permanent");
                assert!(status.message().contains(prepared), "{status:?}");
            }
        }
        // The refusal of a wrapped `COPY` recommends this statement.
        let coverage = server.run(&format!("EXPLAIN GPU {select}")).await.unwrap();
        let schema = coverage[0].schema();
        assert_eq!(coverage_string(&coverage[0], &schema, "row_kind", 0), "summary");
        assert_eq!(coverage_string(&coverage[0], &schema, "gpu_path", 0), "native");
        server.stop().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copy_writes_the_gpu_result_and_returns_its_row_count() {
    let mut server = CopyServer::start(ALLOW_OUT).await;
    let select = "SELECT src, dst + 1 AS next, CAST(dst AS VARCHAR) AS label FROM edges WHERE dst > 0 ORDER BY src";
    let expected = server.run(select).await.unwrap();
    let expected_schema = expected[0].schema();
    let expected = concat_batches(&expected_schema, &expected).unwrap();

    // The last two targets are inside once `..` and the missing directory are resolved.
    for target in ["out/x.parquet", "out/sub/../y.parquet", "out/new/deeper/z.parquet"] {
        let path = server.path(target);
        let sql = format!("COPY ({select}) TO '{}' STORED AS PARQUET", path.display());
        let info = server.client.execute(sql, None).await.unwrap();
        assert_eq!(info.clone().try_decode_schema().unwrap().field(0).name(), "count");
        let query_id = query_id_from_statement_flight_info(&info);
        let (_schema, batches) = execute_flight_info_with_stream_schema(&mut server.client, info).await;
        assert_eq!(row_count(&batches), 2);

        let written = read_parquet(&path);
        let written = concat_batches(&written[0].schema(), &written).unwrap();
        assert_eq!(written.columns(), expected.columns(), "{target}");
        assert_eq!(written.schema().fields(), expected_schema.fields(), "{target}");
        let stats = get_query_stats_raw(&mut server.client, &query_id).await;
        assert_single_sealed_attempt_report(&stats);
        assert!(stats.contains("# attempt_outcome=succeeded"), "{stats}");
    }

    // An empty result is a file with a schema. The URL form and the inferred
    // format name the same kind of target.
    let empty = server.path("out/empty.parquet");
    let sql = format!("COPY (SELECT src FROM edges WHERE src > 9) TO 'file://{}'", empty.display());
    assert_eq!(row_count(&server.run(&sql).await.unwrap()), 0);
    let empty = ParquetRecordBatchReaderBuilder::try_new(File::open(empty).unwrap()).unwrap();
    assert_eq!(empty.schema().field(0).name(), "src");
    assert_eq!(empty.metadata().file_metadata().num_rows(), 0);
    assert_eq!(server.files().len(), 4, "no temporary file remains: {:?}", server.files());

    let prepared_path = server.path("out/prepared.parquet");
    let sql = format!("COPY (SELECT dst FROM edges WHERE src = ?) TO '{}' STORED AS PARQUET", prepared_path.display());
    let mut prepared = server.client.prepare(sql, None).await.unwrap();
    assert_eq!(prepared.dataset_schema().unwrap().field(0).name(), "count");
    let schema = Arc::new(Schema::new(vec![Field::new("$1", DataType::Int64, true)]));
    prepared.set_parameters(RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![1]))]).unwrap()).unwrap();
    let info = prepared.execute().await.unwrap();
    let (_schema, batches) = execute_flight_info_with_stream_schema(&mut server.client, info).await;
    assert_eq!(row_count(&batches), 1);
    assert_eq!(int_value(read_parquet(&prepared_path)[0].column(0)), Some(2));
    server.server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copy_refuses_targets_outside_the_allowed_directory() {
    let mut server = CopyServer::start(ALLOW_OUT).await;
    let root = server.dir.path().display().to_string();
    for target in [
        format!("{root}/x.parquet"),
        format!("{root}/out/../x.parquet"),
        format!("{root}/out/new/../../x.parquet"),
        format!("{root}/out-secret/x.parquet"),
        format!("{root}/out/escape/x.parquet"),
        format!("file://{root}/out/%2e%2e/x.parquet"),
        "s3://bucket/x.parquet".to_string(),
    ] {
        let sql = format!("COPY (SELECT src FROM edges) TO '{target}' STORED AS PARQUET");
        server.refused(&sql, "statement_not_permitted", "copy.allowed_targets").await;
        assert!(!server.path("x.parquet").exists(), "{target}");
    }
    for (target, reason) in [
        ("out/x.parquet".to_string(), "must be an absolute path"),
        (format!("http://127.0.0.1{root}/out/x.parquet"), "must be an absolute path"),
        (format!("{root}/out/"), "must name one file"),
        (format!("{root}/out/x.parquet/"), "must name one file"),
        (format!("{root}/out/x"), "must name one file"),
        (format!("{root}/out/.parquet"), "must name one file"),
        (format!("file://{root}/out/x.parquet?a=b"), "query or fragment"),
    ] {
        let sql = format!("COPY (SELECT src FROM edges) TO '{target}' STORED AS PARQUET");
        server.refused(&sql, "invalid_request", reason).await;
    }
    server.server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copy_refuses_other_formats_layouts_and_statements() {
    let mut server = CopyServer::start(ALLOW_OUT).await;
    let target = server.path("out/x.parquet").display().to_string();
    let select = "COPY (SELECT src, dst FROM edges) TO";
    for (sql, code, message) in [
        (format!("{select} '{target}' STORED AS CSV"), "unsupported_operator", "Parquet only"),
        (format!("{select} '{}'", target.replace("x.parquet", "x.csv")), "unsupported_operator", "Parquet only"),
        (
            format!("{select} '{target}' STORED AS PARQUET PARTITIONED BY (src)"),
            "unsupported_operator",
            "PARTITIONED BY",
        ),
        (
            format!("COPY (SELECT a.src, b.src FROM edges a JOIN edges b ON a.src = b.src) TO '{target}'"),
            "invalid_request",
            "unique column names",
        ),
        ("DELETE FROM edges WHERE src = 0".to_string(), "unsupported_operator", "DML"),
    ] {
        server.refused(&sql, code, message).await;
    }
    let sql = format!("{select} '{target}' STORED AS PARQUET");
    let status = unwrap_flight_status(server.client.execute_update(sql, None).await.unwrap_err());
    assert_error_metadata(&status, "unsupported_operator", "unsupported", "permanent");
    assert!(status.message().contains("statement query endpoint"), "{status:?}");
    assert!(server.files().is_empty());
    server.server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copy_never_replaces_a_file() {
    let mut server = CopyServer::start(ALLOW_OUT).await;
    let target = server.path("out/x.parquet");
    let sql = format!("COPY (SELECT src FROM edges) TO '{}' STORED AS PARQUET", target.display());
    // Both statements pass the check at `GetFlightInfo`.
    let first = server.client.execute(sql.clone(), None).await.unwrap();
    let second = server.client.execute(sql.clone(), None).await.unwrap();
    let (_schema, batches) = execute_flight_info_with_stream_schema(&mut server.client, first).await;
    assert_eq!(row_count(&batches), 2);
    let written = std::fs::read(&target).unwrap();

    let ticket = second.endpoint[0].ticket.clone().unwrap();
    let late = match server.client.do_get(ticket).await {
        Ok(stream) => stream.try_collect::<Vec<_>>().await.unwrap_err(),
        Err(error) => error,
    };
    let status = unwrap_flight_status(late);
    assert_error_metadata(&status, "invalid_request", "invalid_input", "permanent");
    server.refused(&sql, "invalid_request", "already exists").await;

    // A dangling link has no file behind it, and its name is still taken.
    let link = server.path("out/link.parquet");
    std::os::unix::fs::symlink(server.path("out-secret/new.parquet"), &link).unwrap();
    let sql = format!("COPY (SELECT src FROM edges) TO '{}' STORED AS PARQUET", link.display());
    server.refused(&sql, "invalid_request", "already exists").await;
    assert_eq!(std::fs::read(&target).unwrap(), written);
    server.server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn copy_accepts_only_two_writer_options() {
    let toml = format!("[native]\nexecution_mode = \"native_preferred\"\n\n{ALLOW_OUT}");
    let mut server = CopyServer::start(&toml).await;
    let target = server.path("out/x.parquet");
    let copy = |options: &str| {
        format!("COPY (SELECT src FROM edges) TO '{}' STORED AS PARQUET OPTIONS ({options})", target.display())
    };
    let accepted = "COPY accepts only the options compression and max_row_group_size";
    let rows = "max_row_group_size must be from 1 to 1048576";
    for (options, message) in [
        ("max_row_group_size 0", rows),
        ("max_row_group_size 1048577", rows),
        ("max_row_group_size 'many'", rows),
        ("compression 'zstd(23)'", "compression must be"),
        ("compression 'zip'", "compression must be"),
        // The writer panics on each of these zeros.
        ("write_batch_size 0", accepted),
        ("maximum_parallel_row_group_writers 0", accepted),
        ("maximum_buffered_record_batches_per_stream 0", accepted),
        ("bloom_filter_ndv 100000000000", accepted),
        ("'compression::src' 'snappy'", accepted),
        ("'metadata::owner' 'me'", accepted),
        ("'format.crypto.factory_id' 'keys'", accepted),
        ("'execution.batch_size' 1", accepted),
        ("no_such_option 1", accepted),
    ] {
        server.refused(&copy(options), "invalid_request", message).await;
    }

    let many = format!(
        "COPY (SELECT value FROM generate_series(1, 32768)) TO '{}' STORED AS PARQUET OPTIONS (max_row_group_size 1)",
        target.display()
    );
    server.refused(&many, "invalid_request", "more than 32767 row groups").await;

    let sql = copy("COMPRESSION 'zstd(3)', max_row_group_size 1");
    assert_eq!(row_count(&server.run(&sql).await.unwrap()), 2);
    let written = ParquetRecordBatchReaderBuilder::try_new(File::open(&target).unwrap()).unwrap();
    let row_groups = written.metadata().row_groups();
    assert_eq!(row_groups.len(), 2);
    assert!(matches!(row_groups[0].column(0).compression(), Compression::ZSTD(_)), "{row_groups:?}");
    server.server.abort();
}

/// What [`ScriptedSource`] does after its batches.
#[derive(Debug, Clone)]
enum End {
    Success,
    Error,
    Never,
    When(Arc<Notify>),
}

/// More rows than the Parquet writer buffers, so a file is on disk before the
/// source ends.
#[derive(Debug)]
struct ScriptedSource {
    schema: SchemaRef,
    end: End,
}

impl ScriptedSource {
    fn table(end: End) -> Arc<dyn TableProvider> {
        let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
        let source = Self { schema: Arc::clone(&schema), end };
        Arc::new(StreamingTable::try_new(schema, vec![Arc::new(source)]).unwrap())
    }
}

impl PartitionStream for ScriptedSource {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, _ctx: Arc<TaskContext>) -> SendableRecordBatchStream {
        const BATCH_ROWS: u64 = 1 << 20;
        let schema = Arc::clone(&self.schema);
        // A multiplicative hash, because the writer compresses a sequence.
        let batches = stream::iter(0..4_u64).map(move |batch| {
            let values = (batch * BATCH_ROWS..(batch + 1) * BATCH_ROWS)
                .map(|value| value.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29).cast_signed());
            Ok(RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from_iter_values(values))])?)
        });
        let end = match self.end.clone() {
            End::Success => stream::empty().boxed(),
            End::Error => stream::iter([Err(DataFusionError::Execution("the source broke".to_string()))]).boxed(),
            End::Never => stream::pending().boxed(),
            End::When(signal) => {
                stream::once(async move { signal.notified().await }).filter_map(|()| async { None }).boxed()
            },
        };
        Box::pin(RecordBatchStreamAdapter::new(Arc::clone(&self.schema), batches.chain(end)))
    }
}

/// The three ways a statement stops after the writer has put rows on disk.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_that_stops_early_leaves_no_file() {
    let toml = format!("[native]\nexecution_mode = \"native_preferred\"\n\n{ALLOW_OUT}");
    let mut server = CopyServer::start(&toml).await;
    server.ctx.register_table("broken", ScriptedSource::table(End::Error)).unwrap();
    server.ctx.register_table("stalled", ScriptedSource::table(End::Never)).unwrap();
    let copy = |server: &CopyServer, table: &str| {
        let target = server.path("out/x.parquet");
        format!("COPY (SELECT value FROM {table}) TO '{}' STORED AS PARQUET", target.display())
    };

    let status = server.run(&copy(&server, "broken")).await.expect_err("the source fails");
    let select = server.run("SELECT value FROM broken").await.expect_err("the source fails");
    assert_eq!(status.metadata().get(ERROR_CODE_METADATA_KEY), select.metadata().get(ERROR_CODE_METADATA_KEY));
    assert_eq!(status.code(), select.code(), "{status:?}");
    server.wait_for_files(false).await;

    for disconnect in [false, true] {
        let info = server.client.execute(copy(&server, "stalled"), None).await.unwrap();
        let ticket = info.endpoint[0].ticket.clone().unwrap();
        let mut client = server.client.clone();
        let write = tokio::spawn(async move { client.do_get(ticket).await?.try_collect::<Vec<_>>().await });
        server.wait_for_files(true).await;
        assert!(!server.path("out/x.parquet").exists(), "the target is visible before the result is complete");
        if disconnect {
            write.abort();
        } else {
            cancel_query_raw(&mut server.client, &info).await;
            unwrap_flight_status(write.await.unwrap().expect_err("a cancelled COPY fails"));
        }
        server.wait_for_files(false).await;
    }
    server.server.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_query_timeout_stops_a_copy() {
    let toml = format!(
        "[admission]\nquery_timeout_ms = 1500\n\n[native]\nexecution_mode = \"native_preferred\"\n\n{ALLOW_OUT}"
    );
    let mut server = CopyServer::start(&toml).await;
    server.ctx.register_table("stalled", ScriptedSource::table(End::Never)).unwrap();
    let target = server.path("out/x.parquet");
    let sql = format!("COPY (SELECT value FROM stalled) TO '{}' STORED AS PARQUET", target.display());
    let status = timeout(Duration::from_secs(30), server.run(&sql)).await.expect("the timeout ends the write");
    let status = status.expect_err("a stalled COPY cannot outlive its timeout");
    assert_error_metadata(&status, "query_timeout", "cancelled", "permanent");
    server.wait_for_files(false).await;
    server.server.abort();
}

/// Another writer takes the name after every check has passed. Only the step
/// that publishes the file can notice.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_target_created_during_the_write_is_kept() {
    let toml = format!("[native]\nexecution_mode = \"native_preferred\"\n\n{ALLOW_OUT}");
    let mut server = CopyServer::start(&toml).await;
    let finish = Arc::new(Notify::new());
    server.ctx.register_table("slow", ScriptedSource::table(End::When(Arc::clone(&finish)))).unwrap();
    let target = server.path("out/x.parquet");
    let sql = format!("COPY (SELECT value FROM slow) TO '{}' STORED AS PARQUET", target.display());
    let info = server.client.execute(sql, None).await.unwrap();
    let ticket = info.endpoint[0].ticket.clone().unwrap();
    let mut client = server.client.clone();
    let write = tokio::spawn(async move { client.do_get(ticket).await?.try_collect::<Vec<_>>().await });
    server.wait_for_files(true).await;
    std::fs::write(&target, b"theirs").unwrap();
    finish.notify_one();

    let status = unwrap_flight_status(write.await.unwrap().expect_err("the name is taken"));
    assert_error_metadata(&status, "invalid_request", "invalid_input", "permanent");
    assert!(status.message().contains("already exists"), "{status:?}");
    assert_eq!(server.files(), [(target, 6)], "the other file is kept and no temporary file remains");
    server.server.abort();
}

/// An S3 endpoint that stores nothing and answers `404` to `HeadObject`.
#[derive(Clone)]
struct FakeS3 {
    /// The status of `CompleteMultipartUpload`.
    completion: u16,
    uploads: Arc<AtomicUsize>,
    aborts: Arc<AtomicUsize>,
    completions: Arc<AtomicUsize>,
    /// Each `CompleteMultipartUpload` and `AbortMultipartUpload` takes one
    /// permit before its response.
    permits: Arc<Semaphore>,
}

impl FakeS3 {
    /// Returns the endpoint and the server configuration that writes to it.
    async fn start(completion: u16, permits: usize) -> (Self, String) {
        let listener = TokioTcpListener::bind("127.0.0.1:0").await.unwrap();
        let toml = format!(
            "[native]\nexecution_mode = \"native_preferred\"\n\n[copy]\nallowed_targets = [\"s3://bucket/out\"]\n\n[s3]\nendpoint = \"http://{}\"\nregion = \"us-east-1\"\nunsigned = true\n",
            listener.local_addr().unwrap(),
        );
        let endpoint = Self {
            completion,
            uploads: Arc::default(),
            aborts: Arc::default(),
            completions: Arc::default(),
            permits: Arc::new(Semaphore::new(permits)),
        };
        let serving = endpoint.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let endpoint = serving.clone();
                tokio::spawn(async move { endpoint.respond(stream).await });
            }
        });
        (endpoint, toml)
    }

    async fn respond(&self, stream: TcpStream) {
        let mut stream = BufReader::new(stream);
        let mut request = String::new();
        stream.read_line(&mut request).await.unwrap();
        let mut length = 0;
        loop {
            let mut header = String::new();
            stream.read_line(&mut header).await.unwrap();
            let Some((name, value)) = header.trim_end().split_once(": ") else { break };
            if name.eq_ignore_ascii_case("content-length") {
                length = value.parse().unwrap();
            }
        }
        stream.read_exact(&mut vec![0; length]).await.unwrap();

        let hold = async |counter: &AtomicUsize| {
            counter.fetch_add(1, Ordering::SeqCst);
            self.permits.acquire().await.unwrap().forget();
        };
        let (status, body) = match request.split_whitespace().next().unwrap() {
            "HEAD" => (404, ""),
            "PUT" => (200, ""),
            "DELETE" => {
                hold(&self.aborts).await;
                (204, "")
            },
            "POST" if request.contains("uploadId=") => {
                hold(&self.completions).await;
                (self.completion, "<CompleteMultipartUploadResult><ETag>tag</ETag></CompleteMultipartUploadResult>")
            },
            "POST" => {
                self.uploads.fetch_add(1, Ordering::SeqCst);
                (200, "<InitiateMultipartUploadResult><UploadId>upload</UploadId></InitiateMultipartUploadResult>")
            },
            _ => (405, ""),
        };
        let response = format!(
            "HTTP/1.1 {status} Status\r\nContent-Length: {}\r\nETag: \"tag\"\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        // The client of a cancelled statement is gone.
        let _ = stream.get_mut().write_all(response.as_bytes()).await;
    }
}

async fn wait_for(counter: &AtomicUsize, expected: usize) {
    let reached = async {
        while counter.load(Ordering::SeqCst) != expected {
            sleep(Duration::from_millis(5)).await;
        }
    };
    timeout(Duration::from_secs(30), reached).await.expect("the request arrives");
}

const COPY_TO_S3: &str = "COPY (SELECT value FROM scripted) TO 's3://bucket/out/x.parquet' STORED AS PARQUET";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_copy_that_fails_aborts_its_s3_upload() {
    // S3 answers 409 when a delete of the key finishes during the write. The
    // key is free here, so the statement can succeed later.
    for (end, completion, code) in [
        (End::Error, 200, "internal"),
        (End::Success, 412, "invalid_request"),
        (End::Success, 409, "source_temporary_failure"),
    ] {
        let (s3, toml) = FakeS3::start(completion, 2).await;
        let mut server = CopyServer::start(&toml).await;
        server.ctx.register_table("scripted", ScriptedSource::table(end)).unwrap();
        server.refused(COPY_TO_S3, code, "").await;
        wait_for(&s3.uploads, 1).await;
        wait_for(&s3.aborts, 1).await;
        server.stop().await;
    }
}

/// Both requests that end an upload run after the shutdown has cancelled the
/// statement.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shutdown_waits_until_the_s3_upload_is_completed_or_aborted() {
    for end in [End::Success, End::Never] {
        let (s3, toml) = FakeS3::start(200, 0).await;
        let mut server = CopyServer::start(&toml).await;
        server.ctx.register_table("scripted", ScriptedSource::table(end.clone())).unwrap();
        let info = server.client.execute(COPY_TO_S3.to_string(), None).await.unwrap();
        let ticket = info.endpoint[0].ticket.clone().unwrap();
        let mut client = server.client;
        let write = tokio::spawn(async move { client.do_get(ticket).await?.try_collect::<Vec<_>>().await });
        let (last_request, other) = match end {
            End::Success => (&s3.completions, &s3.aborts),
            _ => (&s3.aborts, &s3.completions),
        };
        if matches!(end, End::Success) {
            wait_for(&s3.completions, 1).await;
        } else {
            wait_for(&s3.uploads, 1).await;
        }
        server.shutdown.cancel();
        unwrap_flight_status(write.await.unwrap().expect_err("the shutdown cancels the statement"));
        wait_for(last_request, 1).await;
        assert!(
            timeout(Duration::from_millis(500), &mut server.server).await.is_err(),
            "the server stopped before the last S3 request finished"
        );
        s3.permits.add_permits(1);
        timeout(Duration::from_secs(30), &mut server.server).await.expect("the drain ends").unwrap().unwrap();
        assert_eq!(other.load(Ordering::SeqCst), 0);
    }
}
