//! Process exit for a server that owns its process.

use std::{
    io::{Write, stderr, stdout},
    sync::Arc,
    thread::{Builder as ThreadBuilder, JoinHandle},
    time::Instant,
};

use tokio::{runtime::Builder as RuntimeBuilder, time::sleep_until};
use tokio_util::sync::CancellationToken;

use super::{Result, coordinator::QueryCoordinator, shutdown_signal};
use crate::backend::GpuBackend;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ForcedExit {
    /// `observability.shutdown_grace_secs` ran out after the first signal.
    GraceExpired,
    /// A second signal arrived during the drain.
    SecondSignal,
    /// The GPU backend cannot recover. The code is the same whatever started
    /// the drain and whether or not it finished, so that a supervisor sees
    /// the fault.
    GpuFault,
}

impl ForcedExit {
    /// Documented under "Shut down" in `website/docs/integration/server-deployment.mdx`.
    const fn code(self) -> i32 {
        match self {
            Self::GraceExpired => 124,
            Self::SecondSignal => 130,
            // `EX_UNAVAILABLE` of sysexits.h.
            Self::GpuFault => 69,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::GraceExpired => "shutdown_grace_expired",
            Self::SecondSignal => "second_signal",
            Self::GpuFault => "gpu_fault",
        }
    }
}

/// Ends the process when the drain cannot finish, and always when the GPU
/// backend cannot recover.
///
/// A libcudf call cannot be interrupted. A thread inside one blocks the drain,
/// the drop of the Tokio runtime and the `atexit` hook that joins CUDA
/// workers. The watchdog therefore runs on its own thread and ends the
/// process with `_exit`, which runs no `atexit` hook.
pub(super) struct ExitWatchdog {
    coordinator: Arc<QueryCoordinator>,
    backend: GpuBackend,
    deadline: Instant,
    disarmed: CancellationToken,
    thread: JoinHandle<()>,
}

impl ExitWatchdog {
    /// Forces the exit at `deadline`, or at the next signal if that is earlier.
    pub(super) fn arm(
        coordinator: Arc<QueryCoordinator>,
        backend: GpuBackend,
        deadline: Instant,
    ) -> std::io::Result<Self> {
        let runtime = RuntimeBuilder::new_current_thread().enable_all().build()?;
        let second_signal = {
            let _context = runtime.enter();
            shutdown_signal()
        };
        let disarmed = CancellationToken::new();
        let thread_disarmed = disarmed.clone();
        let thread_coordinator = Arc::clone(&coordinator);
        let thread_backend = backend.clone();
        let thread = ThreadBuilder::new().name("algeon-exit-watchdog".to_string()).spawn(move || {
            let forced = runtime.block_on(async {
                tokio::select! {
                    biased;
                    () = thread_disarmed.cancelled() => None,
                    () = second_signal => Some(ForcedExit::SecondSignal),
                    () = sleep_until(deadline.into()) => Some(ForcedExit::GraceExpired),
                }
            });
            if let Some(forced) = forced {
                force_exit(&thread_coordinator, &thread_backend, forced);
            }
        })?;
        Ok(Self { coordinator, backend, deadline, disarmed, thread })
    }

    /// Settles the drain once it has ended.
    ///
    /// A complete drain lets the process continue. Past the deadline an
    /// incomplete one does not return, so the exit code does not depend on how
    /// fast the caller ends the process; before the deadline the watchdog
    /// stays armed.
    ///
    /// This call never returns when the GPU backend cannot recover, also if a
    /// signal started the drain and the fault came earlier or during it:
    /// `atexit` hooks and destructors would call CUDA on a context that cannot
    /// recover, and nothing would bound them.
    pub(super) fn settle(self, drained: &Result<()>) {
        if self.backend.unrecoverable_fault().is_some() {
            if let Err(error) = drained {
                tracing::error!(%error, "Algeon Flight SQL server did not drain cleanly after the GPU fault");
            }
            exit_after_gpu_fault(&self.coordinator, &self.backend);
        }
        match drained {
            Ok(()) => {
                self.disarmed.cancel();
                // The thread holds a backend handle. Joining it keeps the
                // backend's last owner on the caller's side.
                let _ = self.thread.join();
            },
            Err(error) if Instant::now() >= self.deadline => {
                tracing::error!(%error, "Algeon Flight SQL server did not drain within the shutdown grace");
                let _ = self.thread.join();
            },
            Err(_) => {},
        }
    }
}

/// Ends the process after a GPU fault, without waiting for a drain.
pub(super) fn exit_after_gpu_fault(coordinator: &QueryCoordinator, backend: &GpuBackend) -> ! {
    force_exit(coordinator, backend, ForcedExit::GpuFault)
}

/// Exits for `forced`, or for the GPU fault if the backend cannot recover.
fn force_exit(coordinator: &QueryCoordinator, backend: &GpuBackend, forced: ForcedExit) -> ! {
    let fault = backend.unrecoverable_fault();
    let cause = if fault.is_some() { ForcedExit::GpuFault } else { forced };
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
        fault = fault.as_ref().map(ToString::to_string),
        "forcing Algeon Flight SQL server process exit"
    );
    let _ = stdout().flush();
    let _ = stderr().flush();
    // SAFETY: `_exit` has no preconditions and does not return.
    unsafe { libc::_exit(cause.code()) }
}
