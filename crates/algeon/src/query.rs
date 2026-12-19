//! Collect or stream a query and inspect its final report.
//!
//! Use [`Query::collect`] if the result fits in host memory. Otherwise,
//! consume [`Query::stream`] and await [`QueryStream::finish`]. For control
//! over planning or cancellation before execution, use
//! [`GpuBackend::begin_attempt`].

use std::{
    fmt,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, ready},
    time::Instant,
};

use arrow::{datatypes::SchemaRef, record_batch::RecordBatch};
use datafusion::{
    common::DataFusionError,
    execution::SessionState,
    logical_expr::LogicalPlan,
    physical_plan::RecordBatchStream,
    prelude::{DataFrame, SessionContext},
};
use futures::{Stream, StreamExt, TryStreamExt};

use crate::{
    attempt::{
        AttemptCancellation, AttemptCompletion, AttemptOptions, AttemptStream, QueryAttemptReport,
        RuntimeObservationConfig,
    },
    backend::GpuBackend,
    error::{Error, ErrorCode, QueryFailure, QueryResult},
};

impl GpuBackend {
    /// Creates a pending SQL query for a session bound to this backend.
    /// Planning starts when you await [`Query::collect`] or [`Query::stream`].
    pub fn sql<'a>(&'a self, context: &'a SessionContext, sql: &'a str) -> Query<'a> {
        Query::new(self, Input::Sql(context, sql))
    }

    /// Creates a pending query from a DataFrame built with this backend.
    /// The attempt covers physical planning and execution. Work done to
    /// construct the frame falls outside the attempt.
    pub fn dataframe(&self, frame: DataFrame) -> Query<'_> {
        Query::new(self, Input::Frame(Box::new(frame.into_parts())))
    }
}

enum Input<'a> {
    Sql(&'a SessionContext, &'a str),
    Frame(Box<(SessionState, LogicalPlan)>),
}

/// One pending query. Dropping it before execution creates no attempt.
#[must_use = "call collect() or stream() to run the query"]
pub struct Query<'a> {
    backend: &'a GpuBackend,
    input: Input<'a>,
    options: AttemptOptions,
}

impl<'a> Query<'a> {
    fn new(backend: &'a GpuBackend, input: Input<'a>) -> Self {
        Self { backend, input, options: AttemptOptions::default() }
    }

    /// Sets a non-blank query identifier of at most 256 UTF-8 bytes. The
    /// runtime validates it before starting and copies it into the report.
    pub fn with_query_id(mut self, id: impl Into<String>) -> Self {
        self.options = self.options.with_query_id(id);
        self
    }

    /// Sets opaque, non-blank trace context, up to 1024 UTF-8 bytes.
    /// The runtime copies it into the attempt report.
    pub fn with_trace_context(mut self, trace_context: impl Into<String>) -> Self {
        self.options = self.options.with_trace_context(trace_context);
        self
    }

    /// Sets an absolute deadline on the host's monotonic clock. Report
    /// publication can outlast the deadline while cleanup completes.
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.options = self.options.with_deadline(deadline);
        self
    }

    /// Sets the attempt's runtime observation retention policy.
    pub fn with_observation(mut self, observation: RuntimeObservationConfig) -> Self {
        self.options = self.options.with_observation(observation);
        self
    }

    /// Requests an exact GPU memory cap in bytes. Admission must grant the
    /// full amount or reject the request.
    pub fn with_query_cap_bytes(mut self, bytes: u64) -> Self {
        self.options = self.options.with_query_cap_bytes(bytes);
        self
    }

    /// Buffers all batches in host memory and returns them with the final report.
    /// On error, discards partial results. Check [`QueryFailure::report`] for
    /// the report if the attempt started.
    pub async fn collect(self) -> QueryResult<QueryOutput> {
        let mut stream = self.stream().await?;
        let batches = stream.by_ref().try_collect().await?;
        Ok(QueryOutput { batches, report: stream.finish().await })
    }

    /// Starts an attempt, plans the query and returns a stream of batches.
    ///
    /// An unbound session or rejected start returns an error without a report.
    /// After startup, planning and stream errors include the final report.
    /// On success, await [`QueryStream::finish`] after reading the last batch.
    pub async fn stream(self) -> QueryResult<QueryStream> {
        let bound = match &self.input {
            Input::Sql(context, _) => self.backend.is_session_state_bound(&context.state_ref().read()),
            Input::Frame(frame) => self.backend.is_session_state_bound(&frame.0),
        };
        if !bound {
            return Err(Error::new(
                ErrorCode::InvalidConfiguration,
                "algeon_datafusion.query.session",
                "the session is not bound to this backend; create it with backend.session() or backend.install_on()",
            )
            .into());
        }
        let attempt = self.backend.begin_attempt(self.options)?;
        let completion = attempt.completion();
        let result = match self.input {
            Input::Sql(context, sql) => attempt.execute_sql(context, sql).await,
            Input::Frame(frame) => attempt.execute_logical(frame.0, frame.1).await,
        };
        match result {
            Ok(inner) => Ok(QueryStream { inner, completion, cancellation: attempt.cancellation(), failure: None }),
            Err(error) => Err(QueryFailure::with_report(error, completion.await)),
        }
    }
}

/// All result batches and the final report for one query.
#[derive(Debug)]
pub struct QueryOutput {
    /// All result batches in stream order, possibly empty.
    pub batches: Vec<RecordBatch>,
    /// The immutable report for this invocation.
    pub report: Arc<QueryAttemptReport>,
}

/// Incremental query results. The first error is terminal and carries the
/// sealed report. Call [`Self::finish`] after EOF or when stopping early.
/// Dropping the stream without finishing can abandon the report.
pub struct QueryStream {
    inner: AttemptStream,
    completion: AttemptCompletion,
    cancellation: AttemptCancellation,
    failure: Option<DataFusionError>,
}

impl fmt::Debug for QueryStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("QueryStream").field("inner", &self.inner).finish_non_exhaustive()
    }
}

impl QueryStream {
    /// Output schema, including for streams that produce no batches.
    pub fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }

    /// Returns a handle that can request cancellation from another task.
    pub fn cancellation(&self) -> AttemptCancellation {
        self.cancellation.clone()
    }

    /// Releases the stream and returns a future for the final report.
    ///
    /// Read to EOF for the complete result. Calling `finish().await` early
    /// discards unread output and requests cancellation if still running.
    pub fn finish(self) -> AttemptCompletion {
        self.completion
    }
}

impl Stream for QueryStream {
    type Item = QueryResult<RecordBatch>;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let stream = self.get_mut();
        if stream.failure.is_none() {
            match ready!(Pin::new(&mut stream.inner).poll_next(context)) {
                Some(Ok(batch)) => return Poll::Ready(Some(Ok(batch))),
                None => return Poll::Ready(None),
                Some(Err(error)) => stream.failure = Some(error),
            }
        }
        let report = ready!(Pin::new(&mut stream.completion).poll(context));
        Poll::Ready(stream.failure.take().map(|error| Err(QueryFailure::with_report(error, report))))
    }
}
