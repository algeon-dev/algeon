//! What ends a statement before it finishes on its own: a client cancel,
//! server shutdown, or the configured query timeout.

use std::time::Instant;

use futures::future::OptionFuture;
use query_planning::error::QueryErrorCode;
use tokio::time::{Sleep, sleep_until};

use super::{CancellationToken, Error, ErrorCode, ServerShutdownToken, cancellation_error};

/// Races every wait of one statement against its cancellation and deadline.
///
/// The native engine checks both only between native calls. This timer runs in
/// the Flight task, so the client gets its error while a libcudf call that
/// cannot be interrupted still runs.
#[derive(Debug, Clone)]
pub(super) struct StatementStop {
    /// Fires on a client cancel and, as a child of `shutdown_token`, on
    /// server shutdown.
    token: CancellationToken,
    shutdown_token: ServerShutdownToken,
    deadline: Option<Instant>,
}

impl StatementStop {
    pub(super) fn new(
        token: CancellationToken,
        shutdown_token: ServerShutdownToken,
        deadline: Option<Instant>,
    ) -> Self {
        Self { token, shutdown_token, deadline }
    }

    /// Resolves at the deadline; `None` without one.
    pub(super) fn expired(&self) -> Option<Sleep> {
        self.deadline.map(|deadline| sleep_until(deadline.into()))
    }

    /// Resolves with the client error once the statement must stop.
    /// Cancellation and shutdown win over a deadline that elapsed with them.
    pub(super) async fn stopped(self) -> Error {
        let expired = OptionFuture::from(self.expired());
        tokio::select! {
            biased;
            () = self.token.cancelled() => cancellation_error(&self.shutdown_token),
            Some(()) = expired => query_timeout_error(),
        }
    }
}

/// The server's `admission.query_timeout_ms` elapsed.
pub(super) fn query_timeout_error() -> Error {
    Error::new(
        ErrorCode::QueryTimeout,
        "algeon_datafusion.server.flight.query_timeout",
        "the statement ran longer than the server's admission.query_timeout_ms and was stopped",
    )
}

/// Whether native execution stopped at the attempt's deadline. The server
/// arms attempt deadlines only from `admission.query_timeout_ms`.
pub(super) fn is_expired_deadline(error: &Error) -> bool {
    error.native_error().is_some_and(|native| {
        native.code() == QueryErrorCode::Cancelled && native.fact_value("reason") == Some("deadline_expired")
    })
}
