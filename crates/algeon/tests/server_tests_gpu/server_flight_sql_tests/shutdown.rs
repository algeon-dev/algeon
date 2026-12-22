// Forced exit of a standalone server whose query never leaves native work.
//
// `_exit` ends the whole process, so each case runs this test binary again as
// a child, which serves with `ServerShutdown::OsSignals`.

use std::{
    env,
    io::{BufRead, BufReader},
    process::{Child, Command, Stdio},
    sync::mpsc::{Receiver, RecvTimeoutError, channel},
    thread,
};

use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
use tokio::runtime::Builder;

use super::*;

const CHILD_GRACE_ENV: &str = "TEST_FORCED_EXIT_CHILD_GRACE_SECS";
const STUCK_MARKER: &str = "forced-exit-child: query is stuck";
/// Covers server startup, the stuck query and the forced exit.
const CHILD_TIMEOUT: Duration = Duration::from_secs(60);

extern "C" fn block_in_atexit() {
    std::thread::sleep(Duration::MAX);
}

/// Serves one query that blocks its CPU thread for good, and an `atexit` hook that
/// blocks as well, as the engine's hook does while a CUDA worker is stuck.
fn run_stuck_server(grace: Duration) -> ! {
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
        declare_test_gpu_ownership(&mut config);
        config.bind_addr = addr;
        config.observability.shutdown_grace = grace;
        config.native_optimizer_config =
            config.native_optimizer_config.clone().with_execution_mode(GpuExecutionMode::NativePreferred);
        let server = FlightSqlServer::builder()
            .config(config)
            .listener(listener)
            .shutdown(ServerShutdown::OsSignals)
            .build()
            .await
            .unwrap();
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
        tokio::spawn(async move {
            let mut client = connect_with_retry(addr).await;
            execute_batches(&mut client, "SELECT block_forever(value) FROM (VALUES (1), (2)) AS t(value)").await
        });
        server.serve().await
    });
    // A panic would end in the `atexit` hook above and never exit.
    eprintln!("a stuck server must not return: {result:?}");
    // SAFETY: `_exit` has no preconditions and does not return.
    unsafe { libc::_exit(1) }
}

/// The child server. Dropping it kills and reaps the process, so a timeout or
/// a failed assertion leaves none behind.
struct StuckServer {
    child: Child,
    lines: Receiver<String>,
    deadline: Instant,
    output: String,
}

impl StuckServer {
    fn spawn(test_name: &str, grace: Duration) -> Self {
        let mut child = Command::new(env::current_exe().unwrap())
            .args([&format!("{}::{test_name}", module_path!().split_once("::").unwrap().1), "--exact", "--nocapture"])
            .env(CHILD_GRACE_ENV, grace.as_secs().to_string())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let (sender, lines) = channel();
        thread::spawn(move || stdout.lines().map_while(Result::ok).try_for_each(|line| sender.send(line)));
        Self { child, lines, deadline: Instant::now() + CHILD_TIMEOUT, output: String::new() }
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

    fn read_until(&mut self, marker: &str) {
        while let Some(line) = self.next_line() {
            if line.contains(marker) {
                return;
            }
        }
        panic!("child ended before `{marker}`:\n{}", self.output);
    }
}

impl Drop for StuckServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Runs the named test as a child, signals it `signals` times once its query
/// is stuck, and returns its exit code and output.
fn stuck_server_exit(test_name: &str, grace: Duration, signals: usize) -> (Option<i32>, String) {
    let mut server = StuckServer::spawn(test_name, grace);
    server.read_until(STUCK_MARKER);
    for sent in 0..signals {
        if sent > 0 {
            server.read_until("received shutdown signal; draining");
        }
        let status = Command::new("kill").args(["-TERM", &server.child.id().to_string()]).status().unwrap();
        assert!(status.success());
    }
    while server.next_line().is_some() {}
    (server.child.wait().unwrap().code(), std::mem::take(&mut server.output))
}

fn child_grace() -> Option<Duration> {
    env::var(CHILD_GRACE_ENV).ok().map(|secs| Duration::from_secs(secs.parse().unwrap()))
}

#[test]
fn expired_shutdown_grace_names_the_stuck_query_and_exits_with_124() {
    if let Some(grace) = child_grace() {
        run_stuck_server(grace);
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
        run_stuck_server(grace);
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
