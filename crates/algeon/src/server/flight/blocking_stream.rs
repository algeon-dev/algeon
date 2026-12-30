//! Runs the DataFusion plan of a metadata statement off the server runtime.

use std::{
    fmt,
    panic::resume_unwind,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use arrow::{datatypes::SchemaRef, record_batch::RecordBatch};
use datafusion::{
    common::{Result as DataFusionResult, tree_node::TreeNodeRecursion},
    execution::TaskContext,
    physical_expr::PhysicalExpr,
    physical_plan::{
        ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, RecordBatchStream,
        ReplaceChildrenOptions, SendableRecordBatchStream, execute_stream, stream::RecordBatchStreamAdapter,
    },
};
use futures::{Stream, StreamExt, stream::unfold};
use tokio::{
    runtime::{Handle, RuntimeFlavor},
    task::{block_in_place, spawn_blocking},
};
use tokio_util::sync::CancellationToken;
use tracing::Span;

use super::{DataFusionError, Instrument, ServerShutdownToken, cancellation_error};

/// Executes `plan` on the blocking pool, one batch per dispatch.
///
/// One poll of a DataFusion stream can compute for as long as the whole
/// statement takes. On the task that serves the response, it would hold a
/// runtime worker and keep the timer of the query timeout from running. A
/// client that reads no further batch holds no thread.
///
/// The plan stops at its next batch once `stop` is cancelled or the returned
/// stream is dropped.
pub(super) fn execute_blocking(
    plan: Arc<dyn ExecutionPlan>,
    context: Arc<TaskContext>,
    stop: &CancellationToken,
    shutdown_token: &ServerShutdownToken,
) -> DataFusionResult<SendableRecordBatchStream> {
    let stop = PlanStop { token: stop.child_token(), shutdown_token: shutdown_token.clone() };
    let stream = execute_stream(stoppable(plan, &stop)?, context)?;
    let schema = stream.schema();
    let dropped = stop.token.clone().drop_guard();
    let batches = unfold((Some(stream), dropped), move |(stream, dropped)| {
        let stop = stop.clone();
        async move {
            let mut stream = stream?;
            let runtime = Handle::current();
            let span = Span::current();
            let next = spawn_blocking(move || {
                let next = async {
                    tokio::select! {
                        biased;
                        () = stop.token.cancelled() => Some(Err(stop.error())),
                        next = stream.next() => next,
                    }
                };
                let next = runtime.block_on(next.instrument(span));
                (next, stream)
            });
            let (next, stream) = next.await.unwrap_or_else(|error| match error.try_into_panic() {
                Ok(panic) => resume_unwind(panic),
                Err(error) => unreachable!("the runtime that awaits a batch is running: {error}"),
            });
            let next = next?;
            // An error is the last item.
            let stream = next.is_ok().then_some(stream);
            Some((next, (stream, dropped)))
        }
    });
    Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches)))
}

#[derive(Debug, Clone)]
struct PlanStop {
    token: CancellationToken,
    shutdown_token: ServerShutdownToken,
}

impl PlanStop {
    fn error(&self) -> DataFusionError {
        DataFusionError::from(cancellation_error(&self.shutdown_token))
    }
}

/// `plan` with a [`StoppableExec`] above every operator. An aggregate, a sort
/// or a join reads its whole input within one poll, so a check above the root
/// alone would run after all of the work.
fn stoppable(plan: Arc<dyn ExecutionPlan>, stop: &PlanStop) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    let children = plan
        .children()
        .into_iter()
        .map(|child| stoppable(Arc::clone(child), stop))
        .collect::<DataFusionResult<Vec<_>>>()?;
    let input = if children.is_empty() {
        plan
    } else {
        plan.replace_children(children, ReplaceChildrenOptions::new(ChildrenPropertiesMode::Keep))?
    };
    Ok(Arc::new(StoppableExec { input, stop: stop.clone() }))
}

/// Ends the stream of `input` with an error once the statement has stopped.
#[derive(Debug)]
struct StoppableExec {
    input: Arc<dyn ExecutionPlan>,
    stop: PlanStop,
}

impl DisplayAs for StoppableExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StoppableExec")
    }
}

impl ExecutionPlan for StoppableExec {
    fn name(&self) -> &str {
        "StoppableExec"
    }

    /// Operators that look for the type of their input find it.
    fn downcast_delegate(&self) -> Option<&dyn ExecutionPlan> {
        Some(self.input.as_ref())
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let [input] = children.try_into().map_err(|children: Vec<Arc<dyn ExecutionPlan>>| {
            DataFusionError::Internal(format!("StoppableExec expected one child, got {}", children.len()))
        })?;
        Ok(Arc::new(Self { input, stop: self.stop.clone() }))
    }

    fn execute(&self, partition: usize, context: Arc<TaskContext>) -> DataFusionResult<SendableRecordBatchStream> {
        let inner = self.input.execute(partition, context)?;
        Ok(Box::pin(StoppableStream { inner, stop: self.stop.clone() }))
    }
}

struct StoppableStream {
    inner: SendableRecordBatchStream,
    stop: PlanStop,
}

impl Stream for StoppableStream {
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.stop.token.is_cancelled() {
            return Poll::Ready(Some(Err(this.stop.error())));
        }
        let mut poll = || this.inner.as_mut().poll_next(context);
        // DataFusion spawns the branches of a `UNION ALL` as tasks of the
        // server runtime. Their worker hands its other tasks over first; on a
        // thread of the blocking pool this is a plain call.
        match Handle::current().runtime_flavor() {
            RuntimeFlavor::MultiThread => block_in_place(poll),
            _ => poll(),
        }
    }
}

impl RecordBatchStream for StoppableStream {
    fn schema(&self) -> SchemaRef {
        self.inner.schema()
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::Weak, time::Duration};

    use datafusion::prelude::{SessionConfig, SessionContext};
    use futures::TryStreamExt;
    use tokio::time::{sleep, timeout};

    use super::*;
    use crate::server::adapter_error::{DataFusionErrorExt, ErrorCode};

    /// Starts `sql` with two partitions, so that a `UNION ALL` spawns its branches.
    async fn start(sql: &str, stop: &CancellationToken) -> (SendableRecordBatchStream, Weak<TaskContext>) {
        let ctx = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(2));
        let frame = ctx.sql(sql).await.unwrap();
        let context = Arc::new(frame.task_ctx());
        let running = Arc::downgrade(&context);
        let plan = frame.create_physical_plan().await.unwrap();
        let stream = execute_blocking(plan, context, stop, &ServerShutdownToken::default()).unwrap();
        (stream, running)
    }

    async fn assert_ends(running: &Weak<TaskContext>, sql: &str) {
        let ended = async {
            while running.strong_count() > 0 {
                sleep(Duration::from_millis(5)).await;
            }
        };
        timeout(Duration::from_secs(30), ended).await.unwrap_or_else(|_| panic!("the plan still runs: {sql}"));
    }

    /// The one worker of this runtime also serves the timers, so each wait
    /// below times out if a plan holds it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_plan_that_never_yields_stops_on_a_cancel_and_on_a_dropped_stream() {
        const ENDLESS: &str = "SELECT count(*) AS n FROM generate_series(1, 1000000000000000) WHERE value % 7 = 3";
        for sql in [ENDLESS.to_string(), format!("{ENDLESS} UNION ALL {ENDLESS}")] {
            let stop = CancellationToken::new();
            let (mut stream, running) = start(&sql, &stop).await;
            assert!(timeout(Duration::from_millis(200), stream.next()).await.is_err(), "{sql}");
            drop(stream);
            assert!(!stop.is_cancelled(), "a dropped result leaves the statement's token alone");
            assert_ends(&running, &sql).await;

            let (mut stream, running) = start(&sql, &stop).await;
            let first = tokio::spawn(async move { stream.next().await });
            sleep(Duration::from_millis(200)).await;
            stop.cancel();
            let error = timeout(Duration::from_secs(30), first).await.expect(&sql).unwrap().unwrap().unwrap_err();
            assert_eq!(error.find_algeon_error().unwrap().code(), ErrorCode::Cancelled, "{error}");
            assert_ends(&running, &sql).await;
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_plan_that_finishes_returns_every_row() {
        let sql =
            "SELECT value FROM generate_series(1, 20000) UNION ALL SELECT (SELECT count(*) FROM generate_series(1, 5))";
        let (stream, _) = start(sql, &CancellationToken::new()).await;
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 20001);
    }
}
