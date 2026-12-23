// Forced exit of a standalone server, for a query that never leaves native
// work or a GPU backend that cannot recover.
//
// `_exit` ends the whole process, so each case runs this test binary again as
// a child, which serves with a shutdown source that owns the process.

use std::{
    env,
    io::{BufRead, BufReader, Write, stdin},
    net::SocketAddr,
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{Receiver, RecvTimeoutError, channel},
    thread,
};

use cudf::{
    DeviceId,
    runtime::{DeviceFaultKind, report_device_fault},
};
use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
#[cfg(feature = "cuvs")]
use query_engine::exec::set_vector_after_index_build_hook_for_tests;
use tokio::runtime::Builder;
use tonic::Streaming;
use tonic_health::pb::{
    HealthCheckRequest, HealthCheckResponse, health_check_response::ServingStatus, health_client::HealthClient,
};

use super::*;
#[cfg(feature = "cuvs")]
use super::{
    metrics_export::{Collector, sums},
    support::{INDEX_BUILD_HELD_MARKER, hold_second_index_build, split_points_by_row_group, write_points_parquet},
};

const CHILD_GRACE_ENV: &str = "TEST_FORCED_EXIT_CHILD_GRACE_SECS";
const STUCK_MARKER: &str = "forced-exit-child: query is stuck";
/// Config file of a child that runs a vector search.
#[cfg(feature = "cuvs")]
const CHILD_CONFIG_ENV: &str = "TEST_FORCED_EXIT_CHILD_CONFIG";
/// Parquet file of the points that the child's vector search reads.
#[cfg(feature = "cuvs")]
const CHILD_POINTS_ENV: &str = "TEST_FORCED_EXIT_CHILD_POINTS";
const ADDR_MARKER: &str = "forced-exit-child: listening on ";
/// Covers server startup, the stuck query and the forced exit.
const CHILD_TIMEOUT: Duration = Duration::from_secs(60);

extern "C" fn block_in_atexit() {
    std::thread::sleep(Duration::MAX);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RunningQuery {
    /// Delivers results to a client of the parent process.
    Streaming,
    /// Blocks a thread of the child for good.
    Stuck,
    /// Holds a GPU function call in the index build of its second shard until
    /// it is cancelled.
    #[cfg(feature = "cuvs")]
    IndexBuild,
}

/// Serves until the process is forced to exit. A stuck query blocks its CPU
/// thread for good, and an `atexit` hook blocks as well, as the engine's hook
/// does while a CUDA worker is stuck. A line on stdin reports a device fault,
/// as a fatal CUDA status from a native call does.
fn run_child_server(grace: Duration, shutdown: ServerShutdown, query: RunningQuery) -> ! {
    // The child handles SIGTERM, so it would outlive a parent that is killed
    // and keep the GPU lock it inherited.
    // SAFETY: the call takes no pointers.
    assert_eq!(unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) }, 0);
    // SAFETY: the callback has the required C ABI and never unwinds.
    assert_eq!(unsafe { libc::atexit(block_in_atexit) }, 0);
    tracing_subscriber::fmt().with_ansi(false).with_writer(std::io::stdout).init();
    let runtime = Builder::new_multi_thread().worker_threads(4).enable_all().build().unwrap();
    let result = runtime.block_on(async {
        let (listener, addr) = free_local_addr();
        let mut config = test_server_config();
        #[cfg(feature = "cuvs")]
        if let Ok(path) = env::var(CHILD_CONFIG_ENV) {
            config = ServerConfig::from_vars([(ALGEON_SERVER_CONFIG_FILE_ENV, path)]).unwrap();
        }
        declare_test_gpu_ownership(&mut config);
        config.bind_addr = addr;
        config.observability.shutdown_grace = grace;
        config.native_optimizer_config =
            config.native_optimizer_config.clone().with_execution_mode(GpuExecutionMode::NativePreferred);
        let server =
            FlightSqlServer::builder().config(config).listener(listener).shutdown(shutdown).build().await.unwrap();
        server.session_context().register_udf(create_udf(
            "block_forever",
            vec![DataType::Int64],
            DataType::Int64,
            Volatility::Volatile,
            Arc::new(|_: &[ColumnarValue]| {
                println!("{STUCK_MARKER}");
                loop {
                    std::thread::park();
                }
            }),
        ));
        println!("{ADDR_MARKER}{addr}");
        thread::spawn(|| {
            if stdin().lines().next().is_some() {
                report_device_fault(
                    DeviceId::new(0).unwrap(),
                    DeviceFaultKind::FatalDeviceOperation,
                    "injected_device_fault",
                    None,
                );
            }
        });
        #[cfg(feature = "cuvs")]
        if query == RunningQuery::IndexBuild {
            let points = env::var(CHILD_POINTS_ENV).unwrap();
            split_points_by_row_group();
            server.session_context().register_parquet("points", &points, ParquetReadOptions::default()).await.unwrap();
            set_vector_after_index_build_hook_for_tests(Some(hold_second_index_build));
            tokio::spawn(async move {
                let mut client = connect_with_retry(addr).await;
                let sql = "SELECT neighbor_id FROM cuvs_cagra(dataset => (SELECT * FROM points), \
                           queries => (SELECT * FROM points WHERE id = 7), k => 2, metric => 'sqeuclidean')";
                let info = client.execute(sql.to_string(), None).await.unwrap();
                // The result is read so that the client does not cancel; the
                // server can exit before the error arrives.
                if let Ok(stream) = client.do_get(info.endpoint[0].ticket.clone().unwrap()).await {
                    let _ = stream.try_collect::<Vec<_>>().await;
                }
            });
        }
        if query == RunningQuery::Stuck {
            tokio::spawn(async move {
                let mut client = connect_with_retry(addr).await;
                // The native aggregate holds its device grant while the CPU
                // projection above it is stuck.
                let sql = "SELECT block_forever(value) FROM (SELECT DISTINCT value FROM (VALUES (1), (2)) AS t(value))";
                execute_batches(&mut client, sql).await
            });
        }
        server.serve().await
    });
    // A panic would end in the `atexit` hook above and never exit.
    eprintln!("the child server must not return: {result:?}");
    // SAFETY: `_exit` has no preconditions and does not return.
    unsafe { libc::_exit(1) }
}

/// The child server. Dropping it kills and reaps the process, so a timeout or
/// a failed assertion leaves none behind.
struct ChildServer {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    deadline: Instant,
    output: String,
}

impl ChildServer {
    fn spawn(test_name: &str, grace: Duration) -> Self {
        Self::spawn_with_env(test_name, grace, &[])
    }

    fn spawn_with_env(test_name: &str, grace: Duration, vars: &[(&str, &str)]) -> Self {
        let mut child = Command::new(env::current_exe().unwrap())
            .args([&format!("{}::{test_name}", module_path!().split_once("::").unwrap().1), "--exact", "--nocapture"])
            .env(CHILD_GRACE_ENV, grace.as_secs().to_string())
            .envs(vars.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let (sender, lines) = channel();
        thread::spawn(move || stdout.lines().map_while(Result::ok).try_for_each(|line| sender.send(line)));
        Self { child, stdin, lines, deadline: Instant::now() + CHILD_TIMEOUT, output: String::new() }
    }

    /// Reads the next line, or `None` once the child has closed its output.
    fn next_line(&mut self) -> Option<String> {
        match self.lines.recv_timeout(self.deadline.saturating_duration_since(Instant::now())) {
            Ok(line) => {
                self.output.push_str(&line);
                self.output.push('\n');
                Some(line)
            },
            Err(RecvTimeoutError::Disconnected) => None,
            Err(RecvTimeoutError::Timeout) => {
                panic!("child is still running after {CHILD_TIMEOUT:?}:\n{}", self.output)
            },
        }
    }

    /// Reads up to the line that contains `marker` and returns the text after it.
    fn read_until(&mut self, marker: &str) -> String {
        while let Some(line) = self.next_line() {
            if let Some((_, rest)) = line.split_once(marker) {
                return rest.to_string();
            }
        }
        panic!("child ended before `{marker}`:\n{}", self.output);
    }

    /// Reads the rest of the output, then returns the exit code and all of it.
    fn wait(mut self) -> (Option<i32>, String) {
        while self.next_line().is_some() {}
        (self.child.wait().unwrap().code(), std::mem::take(&mut self.output))
    }
}

impl Drop for ChildServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Sends SIGTERM to `server`.
fn terminate(server: &ChildServer) {
    let status = Command::new("kill").args(["-TERM", &server.child.id().to_string()]).status().unwrap();
    assert!(status.success());
}

/// Opens a health `Watch` on `server` and reads its first status.
async fn watch_serving(addr: SocketAddr) -> Streaming<HealthCheckResponse> {
    let channel = Endpoint::from_shared(format!("http://{addr}")).unwrap().connect().await.unwrap();
    let request = HealthCheckRequest { service: String::new() };
    let mut health = HealthClient::new(channel).watch(request).await.unwrap().into_inner();
    assert_eq!(health.message().await.unwrap().unwrap().status(), ServingStatus::Serving);
    health
}

/// Reports a device fault to `server` and waits until its health shows it.
async fn inject_fault(server: &mut ChildServer, health: &mut Streaming<HealthCheckResponse>) {
    writeln!(server.stdin, "fault").unwrap();
    let changed = timeout(Duration::from_secs(10), health.message()).await.expect("the fault changes the status");
    assert_eq!(changed.unwrap().unwrap().status(), ServingStatus::NotServing);
}

/// Runs the named test as a child, signals it `signals` times once its query
/// is stuck, and returns its exit code and output.
fn stuck_server_exit(test_name: &str, grace: Duration, signals: usize) -> (Option<i32>, String) {
    let mut server = ChildServer::spawn(test_name, grace);
    server.read_until(STUCK_MARKER);
    for sent in 0..signals {
        if sent > 0 {
            server.read_until("received shutdown signal; draining");
        }
        terminate(&server);
    }
    server.wait()
}

/// Runs the named test as a child, reports a device fault to it while `query`
/// runs, and returns the child once its clients have seen the fault.
fn faulted_child_server(test_name: &str, grace: Duration, query: RunningQuery, vars: &[(&str, &str)]) -> ChildServer {
    let mut server = ChildServer::spawn_with_env(test_name, grace, vars);
    let addr = server.read_until(ADDR_MARKER).parse().unwrap();
    let runtime = Builder::new_current_thread().enable_all().build().unwrap();
    runtime.block_on(async {
        let mut health = watch_serving(addr).await;
        let mut results = None;
        match query {
            RunningQuery::Streaming => {
                let mut client = connect_with_retry(addr).await;
                let sql = "SELECT value FROM generate_series(1, 1000000000000)";
                let info = client.execute(sql.to_string(), None).await.unwrap();
                let mut stream = client.do_get(info.endpoint[0].ticket.clone().unwrap()).await.unwrap();
                stream.try_next().await.unwrap().expect("the query delivers before the fault");
                results = Some(stream);
            },
            RunningQuery::Stuck => {
                server.read_until(STUCK_MARKER);
            },
            #[cfg(feature = "cuvs")]
            RunningQuery::IndexBuild => {
                server.read_until(INDEX_BUILD_HELD_MARKER);
            },
        }
        inject_fault(&mut server, &mut health).await;
        if let Some(mut results) = results {
            let error = loop {
                match results.try_next().await {
                    Ok(batch) => assert!(batch.is_some(), "the fault must not look like the end of the result"),
                    Err(error) => break unwrap_flight_status(error),
                }
            };
            assert_eq!(error.metadata().get(ERROR_CODE_METADATA_KEY).unwrap(), "device_fault", "{error:?}");
        }
    });
    server
}

fn child_grace() -> Option<Duration> {
    env::var(CHILD_GRACE_ENV).ok().map(|secs| Duration::from_secs(secs.parse().unwrap()))
}

#[test]
fn expired_shutdown_grace_names_the_stuck_query_and_exits_with_124() {
    if let Some(grace) = child_grace() {
        run_child_server(grace, ServerShutdown::OsSignals, RunningQuery::Stuck);
    }
    let (code, output) =
        stuck_server_exit("expired_shutdown_grace_names_the_stuck_query_and_exits_with_124", Duration::from_secs(1), 1);
    assert_eq!(code, Some(124), "{output}");
    let stuck = output.lines().find(|line| line.contains("query still running at forced exit")).expect(&output);
    assert!(stuck.contains("query_id=") && stuck.contains("phase=\"executing\""), "{stuck}");
    assert!(output.contains("reason=\"shutdown_grace_expired\""), "{output}");
}

#[test]
fn second_shutdown_signal_names_the_stuck_query_and_exits_with_130() {
    if let Some(grace) = child_grace() {
        run_child_server(grace, ServerShutdown::OsSignals, RunningQuery::Stuck);
    }
    let (code, output) = stuck_server_exit(
        "second_shutdown_signal_names_the_stuck_query_and_exits_with_130",
        Duration::from_secs(600),
        2,
    );
    assert_eq!(code, Some(130), "{output}");
    assert!(output.contains("query still running at forced exit"), "{output}");
    assert!(output.contains("reason=\"second_signal\""), "{output}");
}

/// The grace is longer than the test, so the exit cannot come from the
/// watchdog.
#[test]
fn a_gpu_fault_turns_health_off_fails_the_running_query_and_exits_with_69() {
    if let Some(grace) = child_grace() {
        run_child_server(grace, ServerShutdown::OsSignalsOrGpuFault, RunningQuery::Streaming);
    }
    let server = faulted_child_server(
        "a_gpu_fault_turns_health_off_fails_the_running_query_and_exits_with_69",
        Duration::from_secs(600),
        RunningQuery::Streaming,
        &[],
    );
    let (code, output) = server.wait();
    assert_eq!(code, Some(69), "{output}");
    assert!(output.contains("injected_device_fault"), "the log names the first fault: {output}");
    assert!(output.contains("reason=\"gpu_fault\"") && output.contains("unfinished_queries=0"), "{output}");
}

#[test]
fn a_gpu_fault_with_a_stuck_query_exits_with_69_when_the_grace_runs_out() {
    if let Some(grace) = child_grace() {
        run_child_server(grace, ServerShutdown::OsSignalsOrGpuFault, RunningQuery::Stuck);
    }
    let server = faulted_child_server(
        "a_gpu_fault_with_a_stuck_query_exits_with_69_when_the_grace_runs_out",
        Duration::from_secs(1),
        RunningQuery::Stuck,
        &[],
    );
    let (code, output) = server.wait();
    assert_eq!(code, Some(69), "{output}");
    let stuck = output.lines().find(|line| line.contains("query still running at forced exit")).expect(&output);
    assert!(stuck.contains("stopped_at=\"gpu_fault\""), "{stuck}");
    assert!(output.contains("reason=\"gpu_fault\""), "{output}");
}

/// The drain cancels the running statement. The function call that it cuts
/// off counts once, as a failure with the code that its client sees, and the
/// shard that it did search keeps its lookup. The final export carries both.
#[cfg(feature = "cuvs")]
#[test]
fn a_gpu_function_call_cut_off_by_a_gpu_fault_counts_as_device_fault() {
    const TEST: &str = "a_gpu_function_call_cut_off_by_a_gpu_fault_counts_as_device_fault";
    if let Some(grace) = child_grace() {
        run_child_server(grace, ServerShutdown::OsSignalsOrGpuFault, RunningQuery::IndexBuild);
    }
    let dir = tempfile::tempdir().unwrap();
    let points = dir.path().join("points.parquet");
    write_points_parquet(&points, 60_000);
    // Multi-threaded, so that the collector answers while this thread waits.
    let collector_runtime = Builder::new_multi_thread().worker_threads(1).enable_all().build().unwrap();
    let collector = Collector::default();
    let endpoint = collector_runtime.block_on(collector.serve());
    // Only the first tick and the final export fall inside the test.
    let config = dir.path().join("server.toml");
    let toml = format!(
        "[[admission.device_profiles]]\ndevice_ordinal = 0\ncache_cap_bytes = 1073741824\n\
         [observability.otlp]\nendpoint = \"{endpoint}\"\nexport_interval_secs = 3600\n"
    );
    std::fs::write(&config, toml).unwrap();
    let vars = [(CHILD_CONFIG_ENV, config.to_str().unwrap()), (CHILD_POINTS_ENV, points.to_str().unwrap())];

    let server = faulted_child_server(TEST, Duration::from_secs(600), RunningQuery::IndexBuild, &vars);
    let (code, output) = server.wait();

    assert_eq!(code, Some(69), "{output}");
    let calls = [("cancelled none", 0), ("error device_fault", 1), ("ok none", 0)]
        .map(|(series, count)| (format!("cuvs_cagra {series}"), count));
    let metrics = collector.last_metrics();
    assert_eq!(sums(&metrics, "algeon.gpu.function.calls"), calls.into_iter().collect(), "{output}");
    let lookups = [("built", 1), ("bypass", 0), ("hit", 0), ("loaded", 0)]
        .map(|(outcome, count)| (format!("cuvs_cagra vector_index {outcome}"), count));
    assert_eq!(sums(&metrics, "algeon.gpu.cache.lookups"), lookups.into_iter().collect(), "{output}");
    // The query vector and both shards were read.
    assert_eq!(sums(&metrics, "algeon.gpu.function.rows")["cuvs_cagra input"], 1 + 60_000, "{output}");
}

/// `exit_on_gpu_fault = false` keeps the process up. Its next SIGTERM still
/// must not reach the `atexit` hook, which would never return here.
#[test]
fn a_signal_after_a_gpu_fault_that_did_not_stop_the_server_exits_with_69() {
    if let Some(grace) = child_grace() {
        run_child_server(grace, ServerShutdown::OsSignals, RunningQuery::Streaming);
    }
    let mut server = ChildServer::spawn(
        "a_signal_after_a_gpu_fault_that_did_not_stop_the_server_exits_with_69",
        Duration::from_secs(600),
    );
    let addr = server.read_until(ADDR_MARKER).parse().unwrap();
    Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
        let mut health = watch_serving(addr).await;
        inject_fault(&mut server, &mut health).await;
        let mut client = connect_with_retry(addr).await;
        let sql = "SELECT value FROM (VALUES (1)) AS t(value)".to_string();
        let info = client.execute(sql, None).await.unwrap();
        let status = match client.do_get(info.endpoint[0].ticket.clone().unwrap()).await {
            Ok(stream) => unwrap_flight_status(stream.try_collect::<Vec<_>>().await.unwrap_err()),
            Err(error) => unwrap_flight_status(error),
        };
        assert_eq!(status.metadata().get(ERROR_CODE_METADATA_KEY).unwrap(), "device_fault", "{status:?}");
    });
    terminate(&server);
    let (code, output) = server.wait();
    assert_eq!(code, Some(69), "{output}");
    assert!(output.contains("received shutdown signal; draining"), "{output}");
    assert!(output.contains("reason=\"gpu_fault\"") && output.contains("injected_device_fault"), "{output}");
}

/// The fault arrives while the drain waits for the stuck query.
#[test]
fn a_gpu_fault_during_a_signal_drain_exits_with_69() {
    if let Some(grace) = child_grace() {
        run_child_server(grace, ServerShutdown::OsSignalsOrGpuFault, RunningQuery::Stuck);
    }
    let mut server = ChildServer::spawn("a_gpu_fault_during_a_signal_drain_exits_with_69", Duration::from_secs(3));
    server.read_until(STUCK_MARKER);
    terminate(&server);
    server.read_until("received shutdown signal; draining");
    writeln!(server.stdin, "fault").unwrap();
    let (code, output) = server.wait();
    assert_eq!(code, Some(69), "{output}");
    assert!(output.contains("reason=\"gpu_fault\"") && output.contains("injected_device_fault"), "{output}");
}
