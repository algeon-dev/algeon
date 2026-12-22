//! Bounded process exit for a server that stops on OS signals.

use std::{
    io::{Write, stderr, stdout},
    sync::Arc,
    thread::{Builder as ThreadBuilder, JoinHandle},
    time::Instant,
};

use tokio::{runtime::Builder as RuntimeBuilder, time::sleep_until};
use tokio_util::sync::CancellationToken;

use super::{ServerError, coordinator::QueryCoordinator, shutdown_signal};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ForcedExit {
    /// `observability.shutdown_grace_secs` ran out after the first signal.
    GraceExpired,
    /// A second signal arrived during the drain.
    SecondSignal,
}

impl ForcedExit {
    /// Documented under "Shut down" in `website/docs/integration/server-deployment.mdx`.
    const fn code(self) -> i32 {
        match self {
            Self::GraceExpired => 124,
            Self::SecondSignal => 130,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::GraceExpired => "shutdown_grace_expired",
            Self::SecondSignal => "second_signal",
        }
    }
}

/// Ends the process when a drain that an OS signal started cannot finish.
///
/// A libcudf call cannot be interrupted. A thread inside one blocks the drain,
/// the drop of the Tokio runtime and the `atexit` hook that joins CUDA
/// workers. The watchdog therefore runs on its own thread and ends the
/// process with `_exit`, which runs no `atexit` hook.
pub(super) struct ExitWatchdog {
    deadline: Instant,
    disarmed: CancellationToken,
    thread: JoinHandle<()>,
}

impl ExitWatchdog {
    /// Forces the exit at `deadline`, or at the next signal if that is earlier.
    pub(super) fn arm(coordinator: Arc<QueryCoordinator>, deadline: Instant) -> std::io::Result<Self> {
        let runtime = RuntimeBuilder::new_current_thread().enable_all().build()?;
        let second_signal = {
            let _context = runtime.enter();
            shutdown_signal()
        };
        let disarmed = CancellationToken::new();
        let thread_disarmed = disarmed.clone();
        let thread = ThreadBuilder::new().name("algeon-exit-watchdog".to_string()).spawn(move || {
            let cause = runtime.block_on(async {
                tokio::select! {
                    biased;
                    () = thread_disarmed.cancelled() => None,
                    () = second_signal => Some(ForcedExit::SecondSignal),
                    () = sleep_until(deadline.into()) => Some(ForcedExit::GraceExpired),
                }
            });
            if let Some(cause) = cause {
                force_exit(&coordinator, cause);
            }
        })?;
        Ok(Self { deadline, disarmed, thread })
    }

    /// Lets the process continue after a complete drain.
    pub(super) fn disarm(self) {
        self.disarmed.cancel();
    }

    /// Settles an incomplete drain. Past the deadline this call does not
    /// return, so the exit code does not depend on how fast the caller ends
    /// the process. Before the deadline the watchdog stays armed.
    pub(super) fn settle_incomplete_drain(self, error: &ServerError) {
        if Instant::now() >= self.deadline {
            tracing::error!(%error, "Algeon Flight SQL server did not drain within the shutdown grace");
            let _ = self.thread.join();
        }
    }
}

fn force_exit(coordinator: &QueryCoordinator, cause: ForcedExit) -> ! {
    let unfinished = coordinator.unfinished_queries();
    for query in &unfinished {
        tracing::error!(
            query_id = %query.query_id,
            correlation_id = query.correlation_id.as_deref(),
            phase = query.phase.as_str(),
            stopped_at = query.stopped_at,
            age_ms = u64::try_from(query.registered_at.elapsed().as_millis()).unwrap_or(u64::MAX),
            "query still running at forced exit"
        );
    }
    tracing::error!(
        reason = cause.as_str(),
        exit_code = cause.code(),
        unfinished_queries = unfinished.len(),
        "Algeon Flight SQL server did not drain; forcing process exit"
    );
    let _ = stdout().flush();
    let _ = stderr().flush();
    // SAFETY: `_exit` has no preconditions and does not return.
    unsafe { libc::_exit(cause.code()) }
}
