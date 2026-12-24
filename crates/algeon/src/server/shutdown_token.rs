//! The stop signal shared by every statement of one server.

use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use tokio_util::sync::{CancellationToken, WaitForCancellationFuture};

use super::adapter_error::{Error, ErrorCode};

/// What started the drain of a server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ShutdownCause {
    /// A signal, the embedder's token, or a transport that ended on its own.
    Requested,
    /// No GPU of the backend can recover.
    GpuFault,
}

impl ShutdownCause {
    /// Code of a statement that the drain stopped. A dead GPU backend is the
    /// statement's own failure, so it keeps the `device_fault` code that the
    /// native error of the faulting query carries.
    pub(crate) const fn error_code(self) -> ErrorCode {
        match self {
            Self::Requested => ErrorCode::Cancelled,
            Self::GpuFault => ErrorCode::DeviceFault,
        }
    }

    pub(crate) const fn error_message(self) -> &'static str {
        match self {
            Self::Requested => "server shutting down; statement aborted",
            Self::GpuFault => "the GPU backend cannot recover and the server is shutting down; statement aborted",
        }
    }

    /// The error that a stopped statement records and returns to its client.
    pub(crate) fn statement_error(self) -> Error {
        Error::new(self.error_code(), "algeon_datafusion.server.flight.shutdown", self.error_message())
    }
}

/// Parent of every per-statement token. It also keeps what stopped the
/// server, because a statement stopped by a dead GPU backend must not report
/// an ordinary cancellation to its client.
#[derive(Debug, Clone, Default)]
pub(crate) struct ServerShutdownToken {
    token: CancellationToken,
    gpu_fault: Arc<AtomicBool>,
}

impl ServerShutdownToken {
    pub(crate) fn cancel(&self) {
        self.token.cancel();
    }

    /// Stops every statement because the GPU backend cannot recover.
    pub(crate) fn cancel_for_gpu_fault(&self) {
        // Stored first: a statement that wakes on the token reads the cause.
        self.gpu_fault.store(true, Ordering::Release);
        self.token.cancel();
    }

    /// The cause of the drain. Before one starts, the cause it would have
    /// without a GPU fault.
    pub(crate) fn cause(&self) -> ShutdownCause {
        if self.gpu_fault.load(Ordering::Acquire) { ShutdownCause::GpuFault } else { ShutdownCause::Requested }
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    pub(crate) fn cancelled(&self) -> WaitForCancellationFuture<'_> {
        self.token.cancelled()
    }

    pub(crate) fn child_token(&self) -> CancellationToken {
        self.token.child_token()
    }
}
