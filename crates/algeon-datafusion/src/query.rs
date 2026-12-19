//! Run a query with one attempt and retain its sealed report on both paths.
//!
//! Use [`Query::collect`] for bounded results and [`Query::stream`] for
//! incremental consumption. For separate planning, pre-planning cancellation
//! or execution of a physical plan, use [`AlgeonGpuBackend::begin_attempt`].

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
    attempt::{AttemptCancellation, AttemptCompletion, AttemptOptions, AttemptStream, QueryAttemptReport},
    backend::AlgeonGpuBackend,
    error::{Error, ErrorCode, QueryFailure, QueryResult},
};

impl AlgeonGpuBackend {
    /// Prepares SQL for execution in a session installed by this backend.
    /// No attempt starts until collection or streaming begins.
    pub fn sql<'a>(&'a self, context: &'a SessionContext, sql: &'a str) -> Query<'a> {
        Query::new(self, Input::Sql(context, sql))
    }

    /// Executes a frame from a session installed by this backend. The frame's
    /// logical plan is physically planned inside the new attempt. Work done
    /// while constructing the frame is outside this attempt.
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
    backend: &'a AlgeonGpuBackend,
    input: Input<'a>,
    options: AttemptOptions,
    cap_bytes: Option<u64>,
}

impl<'a> Query<'a> {
    fn new(backend: &'a AlgeonGpuBackend, input: Input<'a>) -> Self {
        Self { backend, input, options: AttemptOptions::default(), cap_bytes: None }
    }

    /// Replaces correlation, deadline and observation settings together.
    pub fn with_options(mut self, options: AttemptOptions) -> Self {
        self.options = options;
        self
    }

    /// Sets a non-blank query identifier of at most 256 UTF-8 bytes. The
    /// runtime validates it before starting and copies it into the report.
    pub fn with_query_id(mut self, id: impl Into<String>) -> Self {
        self.options.query_id = Some(id.into());
        self
    }

    /// Sets an absolute deadline on the host's monotonic clock. Report
    /// publication can outlast the deadline while cleanup completes.
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.options.deadline = Some(deadline);
        self
    }

    /// Requests an immutable GPU memory cap in bytes. Admission cannot
    /// silently reduce this amount to fit an available device.
    pub fn with_query_cap_bytes(mut self, bytes: u64) -> Self {
        self.cap_bytes = Some(bytes);
        self
    }

    /// Buffers all batches in host memory and waits for the sealed report.
    /// On failure, drops partial results and returns the same failure as
    /// [`Self::stream`] or its first failing item.
    pub async fn collect(self) -> QueryResult<QueryOutput> {
        let mut stream = self.stream().await?;
        let batches = stream.by_ref().try_collect().await?;
        Ok(QueryOutput { batches, report: stream.finish().await })
    }

    /// Begins an attempt, then plans and starts the stream. An unbound
    /// session or a rejected start returns a failure without a report.
    /// Once started, failures include the sealed report, even during planning.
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
        let attempt = self.backend.begin_attempt_with_cap(self.options, self.cap_bytes)?;
        let completion = attempt.completion();
        let result = match self.input {
            Input::Sql(context, sql) => attempt.sql(context, sql).await,
            Input::Frame(frame) => attempt.execute_logical(frame.0, frame.1).await,
        };
        match result {
            Ok(inner) => Ok(QueryStream { inner, completion, cancellation: attempt.cancellation(), failure: None }),
            Err(error) => Err(QueryFailure::with_report(error, completion.await)),
        }
    }
}

/// A fully collected query and its terminal execution evidence.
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

    /// Releases the stream before waiting for its report. Stopping before
    /// EOF drops remaining output rather than draining it to success.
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
