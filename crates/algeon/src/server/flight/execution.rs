use std::{
    error::Error as StdError,
    pin::Pin,
    str::from_utf8,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll},
    thread,
    time::Instant,
};

use arrow::record_batch::RecordBatch;
use arrow_flight::sql::Any;
use datafusion::common::Result as DataFusionResult;
use futures::{
    future::BoxFuture,
    stream::{BoxStream, empty, once, poll_fn},
};
use query_runtime::attempt::AttemptCancellation;
use tokio_util::task::AbortOnDropHandle;

use super::{
    CapturedError, CommandPreparedStatementQuery, CoordinatorExecutionTerminal, CoordinatorReportHandoffTerminal,
    CoordinatorTicketPayload, DataFusionError, DataFusionErrorExt, DatafusionAlgeonFlightSqlService, Error, ErrorCode,
    FailedStatement, FlightError, FlightInfo, FlightService, Instrument, LogicalPlan, Message, NameComputedJoinKeys,
    Owner, QueryCoordinatorErrorKind, QueryExecutionGuard, Response, Schema, SendableRecordBatchStream,
    StatementExecutionDomain, StatementStop, StatementTicketKind, Status, Stream, StreamExt, TicketStatementQuery,
    TryStreamExt, adapter_error_status, adapter_error_to_status_and_capture, arrow_flight_error_to_status_and_capture,
    arrow_flight_error_to_status_for_operation, bind_parameters, blocking_stream::execute_blocking, cancellation_error,
    coverage_batch, coverage_schema, datafusion_attempt_refusal, datafusion_error_to_flight_error,
    datafusion_error_to_status_and_capture, encode_flight_data_stream, flight_result_schema, forest_model_digests,
    log_native_planning_report_for_tables, log_statement_status, query_error_to_status_and_capture,
    query_timeout_error, referenced_table_names, status_with_query_id_and_correlation_id, tracing_correlation_id,
    validate_query, verify_ddl_targets, verify_forest_model_identity,
};
use crate::{gpu_functions::plan_statement, server::attempt::QueryAttempt};

/// Keeps a Flight-owned cancellation path ahead of the attempt stream's drop
/// implementation. A client disconnect may discard this wrapper at any poll
/// boundary; its `Drop` cancels the attempt before Rust
/// drops the inner [`crate::server::attempt::AttemptStream`], so terminalization observes
/// `Cancelled` before any client-drop outcome can be recorded. A statement
/// that must stop ends the stream with that error as its last item.
struct FlightExecutionBody {
    inner: SharedExecutionStream,
    stopped: BoxFuture<'static, Error>,
    attempt_cancellation: Option<AttemptCancellation>,
    delivery_started: Arc<AtomicBool>,
    terminal: Arc<CoordinatorExecutionTerminal>,
    native_execution_span: tracing::Span,
    /// Set once the body has yielded its last item.
    finished: bool,
    /// Aborted with the body.
    _expiry: Option<AbortOnDropHandle<()>>,
}

/// Shared with the expiry task, which releases the stream at the query timeout.
type SharedExecutionStream = Arc<Mutex<Option<SendableRecordBatchStream>>>;

/// Takes the execution stream out of its slot. Dropping the returned stream
/// terminalizes the attempt, so callers let it go outside the lock.
fn take_execution_stream(inner: &Mutex<Option<SendableRecordBatchStream>>) -> Option<SendableRecordBatchStream> {
    inner.lock().unwrap_or_else(PoisonError::into_inner).take()
}

impl FlightExecutionBody {
    fn new(
        inner: SendableRecordBatchStream,
        stop: StatementStop,
        attempt_cancellation: Option<AttemptCancellation>,
        delivery_started: Arc<AtomicBool>,
        terminal: Arc<CoordinatorExecutionTerminal>,
        native_execution_span: tracing::Span,
    ) -> Self {
        let inner = Arc::new(Mutex::new(Some(inner)));
        // Tonic does not poll the body while the client leaves the HTTP/2
        // window full, so the body's own timer cannot end a stalled result.
        let expiry = stop.expired().map(|expired| {
            let inner = Arc::clone(&inner);
            AbortOnDropHandle::new(tokio::spawn(async move {
                expired.await;
                let _released = take_execution_stream(&inner);
            }))
        });
        Self {
            inner,
            stopped: Box::pin(stop.stopped()),
            attempt_cancellation,
            delivery_started,
            terminal,
            native_execution_span,
            finished: false,
            _expiry: expiry,
        }
    }
}

impl Stream for FlightExecutionBody {
    type Item = DataFusionResult<RecordBatch>;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let _native_enter = this.native_execution_span.enter();
        if this.finished {
            return Poll::Ready(None);
        }
        if let Poll::Ready(error) = this.stopped.as_mut().poll(context) {
            this.finished = true;
            // An elapsed deadline already stops native work, and cancelling
            // on top of it would replace that reason in the attempt report.
            if let Some(attempt_cancellation) = &this.attempt_cancellation
                && !attempt_cancellation.is_expired()
            {
                attempt_cancellation.cancel();
            }
            // Release the stream before the error reaches the client, so
            // AttemptStream terminalizes and the report handoff completes
            // before the response can release the coordinator execution lease.
            let _released = take_execution_stream(&this.inner);
            return Poll::Ready(Some(Err(DataFusionError::from(error))));
        }
        let poll = match this.inner.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
            Some(stream) => {
                this.delivery_started.store(true, Ordering::Release);
                stream.as_mut().poll_next(context)
            },
            // The expiry task released the stream after the check above.
            None => {
                this.finished = true;
                return Poll::Ready(Some(Err(DataFusionError::from(query_timeout_error()))));
            },
        };
        // The statement can be stopped while the poll above runs, and its
        // attempt then reports a cancellation without the reason.
        if let Poll::Ready(Some(Err(error))) = &poll
            && error.find_algeon_error().is_some_and(|error| error.code() == ErrorCode::Cancelled)
            && let Poll::Ready(stopped) = this.stopped.as_mut().poll(context)
        {
            this.finished = true;
            let _released = take_execution_stream(&this.inner);
            return Poll::Ready(Some(Err(DataFusionError::from(stopped))));
        }
        if matches!(&poll, Poll::Ready(None)) {
            // Reaching EOF is the execution-resource boundary. Do not retain
            // the exhausted DataFusion stream (and its admission ticket)
            // until tonic later drops the response wrapper. This is also the
            // only reliable Flight success boundary: the end of the encoded
            // response may not be polled, which would otherwise drop the
            // coordinator lease as `Dropped`.
            this.finished = true;
            let _released = take_execution_stream(&this.inner);
            this.terminal.finish_success("stream");
        }
        poll
    }
}

impl Drop for FlightExecutionBody {
    fn drop(&mut self) {
        let inner = take_execution_stream(&self.inner);
        if inner.is_some()
            && let Some(attempt_cancellation) = &self.attempt_cancellation
        {
            attempt_cancellation.cancel();
        }
    }
}

/// Owns the diagnostic-only half of an `EXPLAIN GPU` Flight response.
///
/// Unlike an ordinary statement, coverage validation produces a synthetic
/// batch and never transfers the attempt owner into a physical result stream.
/// Keeping that owner beside the Flight body preserves the same terminal
/// contract: EOF succeeds, cancellation cancels, and a client drop commits
/// before its coordinator lease can be released.
struct ExplainGpuExecutionBody {
    batch: Option<RecordBatch>,
    attempt: Option<QueryAttempt>,
    guard: QueryExecutionGuard,
    finished: bool,
}

impl ExplainGpuExecutionBody {
    fn new(batch: RecordBatch, attempt: Option<QueryAttempt>, guard: QueryExecutionGuard) -> Self {
        Self { batch: Some(batch), attempt, guard, finished: false }
    }

    fn cancel_attempt(&mut self) {
        if let Some(attempt) = self.attempt.take() {
            attempt.cancel_before_stream();
        }
    }

    fn cancelled_status(&self) -> (Status, CapturedError) {
        let (status, captured) = adapter_error_to_status_and_capture(cancellation_error(&self.guard.shutdown_token));
        (
            status_with_query_id_and_correlation_id(status, &self.guard.query_id, self.guard.correlation_id.as_deref()),
            captured,
        )
    }
}

impl Stream for ExplainGpuExecutionBody {
    type Item = Result<RecordBatch, FlightError>;

    fn poll_next(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.finished {
            return Poll::Ready(None);
        }
        if this.guard.flight_token.is_cancelled() {
            this.cancel_attempt();
            this.batch = None;
            this.finished = true;
            let (status, captured) = this.cancelled_status();
            this.guard.terminal.finish_captured("stream", &status, captured);
            return Poll::Ready(Some(Err(FlightError::from(status))));
        }
        if let Some(batch) = this.batch.take() {
            this.guard.delivery_started.store(true, Ordering::Release);
            return Poll::Ready(Some(Ok(batch)));
        }
        if let Some(attempt) = this.attempt.take() {
            attempt.complete_without_result_stream();
        }
        this.finished = true;
        this.guard.terminal.finish_success("stream");
        Poll::Ready(None)
    }
}

impl Drop for ExplainGpuExecutionBody {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if thread::panicking() {
            // The attempt owner observes the active panic while it is dropped
            // and records the matching panicked terminal report.
            drop(self.attempt.take());
            self.guard.terminal.finish_panicked("stream");
            return;
        }
        // Match the ordinary Flight stream: a client drop is cooperative
        // cancellation. Dropping the attempt before the guard preserves the
        // sealed-attempt handoff, while the guard owns the one delivery
        // classification policy: before the first batch it is dropped; after
        // delivery starts it is a captured cancellation failure.
        self.cancel_attempt();
    }
}

impl DatafusionAlgeonFlightSqlService {
    fn empty_ddl_response(
        &self,
        query_id: &str,
        correlation_id: Option<&str>,
    ) -> Response<<Self as FlightService>::DoGetStream> {
        let query_id_for_encode = query_id.to_string();
        let correlation_id_for_encode = correlation_id.map(str::to_string);
        let stream = encode_flight_data_stream(Arc::new(Schema::empty()), empty::<Result<RecordBatch, FlightError>>())
            .map_err(move |error| {
                status_with_query_id_and_correlation_id(
                    arrow_flight_error_to_status_for_operation(
                        error,
                        "algeon_datafusion.server.flight.execute_ticket.empty_ddl_encode",
                        "failed to encode empty Flight SQL DDL result stream",
                    ),
                    &query_id_for_encode,
                    correlation_id_for_encode.as_deref(),
                )
            });
        Response::new(Box::pin(stream) as <Self as FlightService>::DoGetStream)
    }

    pub(super) fn expire_stale_tickets(&self, now: Instant) {
        self.coordinator.maintenance_at(now);
        // Ownership outlives neither the query record nor the prepared
        // statement it guards, so it is swept against both on the pass that
        // just evicted them.
        self.ownership.retain_live(|id| self.coordinator.knows_query(id) || self.prepared_statements.get(id).is_some());
    }

    /// DoGet response headers carry no query metadata. The ticket already
    /// names the query, and a failed stream repeats the query and correlation
    /// ids in its trailing status. The ADBC Flight SQL driver merges headers
    /// and trailers into one error-detail list, so header copies would list
    /// each id twice.
    pub(super) async fn execute_ticket(
        &self,
        query_id: String,
        request_correlation_id: Option<String>,
    ) -> Result<Response<<Self as FlightService>::DoGetStream>, Status> {
        self.expire_stale_tickets(Instant::now());
        let (mut execution_lease, ticket) =
            self.coordinator.consume_ticket(&query_id, Instant::now()).map_err(|error| {
                const OPERATION: &str = "algeon_datafusion.server.flight.execute_ticket.resolve";
                let error = match error.kind() {
                    QueryCoordinatorErrorKind::Shutdown(_) => error.adapter_error(OPERATION),
                    kind => Error::new(
                        ErrorCode::InvalidRequest,
                        OPERATION,
                        "unknown, expired, or already consumed statement ticket",
                    )
                    .with_log_safe_fact("query_coordinator_error", kind.as_str()),
                };
                let status = status_with_query_id_and_correlation_id(
                    adapter_error_status(error),
                    &query_id,
                    request_correlation_id.as_deref(),
                );
                log_statement_status(&query_id, "ticket", Instant::now(), &status);
                status
            })?;

        // Derive from `shutdown_token` so cancellation cascades to statements
        // that race in between ticket consumption and cancellation registry insert.
        let token = self.shutdown_token.child_token();
        let CoordinatorTicketPayload {
            sql,
            correlation_id,
            prepared_handle,
            kind,
            execution_domain,
            mut attempt,
            started_at,
            forest_model_digests: planned_forest_model_digests,
            parameters,
            ..
        } = ticket;
        let sql: Arc<str> = sql.into();
        let has_bound_values = parameters.is_some();
        let ticket_kind = match StatementTicketKind::from_code(kind) {
            Ok(ticket_kind) => ticket_kind,
            Err(status) => {
                let status =
                    status_with_query_id_and_correlation_id(status, &query_id, request_correlation_id.as_deref());
                let captured = CapturedError::from_status(&status);
                execution_lease.finish_captured("ticket", &status, captured);
                return Err(status);
            },
        };
        let correlation_id = correlation_id.or(request_correlation_id);
        self.coordinator.record_correlation_id(&query_id, correlation_id.as_deref());
        let query_span = Self::query_span(&query_id, correlation_id.as_deref(), "do_get_statement");
        {
            let _query_enter = query_span.enter();
            tracing::info!(
                query_id,
                correlation_id = tracing_correlation_id(correlation_id.as_deref()),
                "executing Flight SQL statement ticket"
            );
        }
        // Planning and setup failures convert between awaits, so the span
        // instruments the whole body rather than each awaited stage.
        async {
            let output_counters = execution_lease.hot_counters();
            let attempt_cancellation = attempt.as_ref().map(QueryAttempt::cancellation);
            // The clock starts when the client redeems the ticket: the time a
            // ticket waited for `DoGet` is the client's, not the query's.
            let deadline = self.query_deadline();
            if let (Some(attempt_cancellation), Some(deadline)) = (&attempt_cancellation, deadline) {
                attempt_cancellation.arm_deadline(deadline);
            }
            let stop = StatementStop::new(token.clone(), self.shutdown_token.clone(), deadline);
            self.cancellations.insert(query_id.clone(), token.clone(), attempt_cancellation.clone());
            let attempt_cancellation_for_stream = attempt_cancellation.clone();
            let coordinator_terminal = CoordinatorExecutionTerminal::new_with_attempt_report(
                execution_lease,
                query_id.clone(),
                started_at,
                attempt.is_some(),
            );
            if let Some(attempt) = attempt.as_ref() {
                self.register_attempt_report_handoff(
                    attempt,
                    CoordinatorReportHandoffTerminal::execution(Arc::clone(&coordinator_terminal)),
                );
            }
            // Construct the guard before any post-ticket branch so cancellation
            // registration and observability cleanup stay tied together after the
            // ticket leaves the coordinator's ticketed state.
            let guard = QueryExecutionGuard {
                query_id: query_id.clone(),
                correlation_id: correlation_id.clone(),
                cancellations: Arc::clone(&self.cancellations),
                flight_token: token.clone(),
                attempt_cancellation,
                shutdown_token: self.shutdown_token.clone(),
                delivery_started: Arc::new(AtomicBool::new(false)),
                terminal: Arc::clone(&coordinator_terminal),
                span: query_span.clone(),
            };
            if token.is_cancelled() {
                if let Some(attempt) = attempt.as_ref() {
                    attempt.cancel_before_stream();
                }
                let (status, captured) = adapter_error_to_status_and_capture(cancellation_error(&self.shutdown_token));
                let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                coordinator_terminal.finish_captured("planning", &status, captured);
                return Err(status);
            }

            if let Some(output_mode) = ticket_kind.explain_gpu_output_mode() {
                // `EXPLAIN GPU` is a plan-time diagnostic. It uses the same
                // per-query context, coordinator lease, and cancellation wiring as
                // ordinary statements, but deliberately never executes a physical
                // plan or acquires GPU admission.
                let query_ctx = match self
                    .data_query_context(attempt.as_ref(), self.attempt_invocation_execution(correlation_id.as_deref()))
                {
                    Ok(context) => context,
                    Err(error) => {
                        let (status, captured) = datafusion_error_to_status_and_capture(
                            error,
                            ticket_kind.sql_operation(),
                            FailedStatement::Other,
                        );
                        let status =
                            status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                        coordinator_terminal.finish_captured("planning", &status, captured);
                        return Err(status);
                    },
                };
                let coverage = tokio::select! {
                    result = validate_query(&query_ctx, &sql)
                        .instrument(Self::query_stage_span(&query_span, "planning")) => match result {
                        Ok(coverage) => coverage,
                        Err(error) => {
                            if let Some(attempt) = attempt.as_ref() {
                                attempt.planning_failed_adapter(&error);
                            }
                            let (status, captured) = adapter_error_to_status_and_capture(error);
                            let status = status_with_query_id_and_correlation_id(
                                status,
                                &query_id,
                                correlation_id.as_deref(),
                            );
                            coordinator_terminal.finish_captured("planning", &status, captured);
                            return Err(status);
                        },
                    },
                    error = stop.clone().stopped() => {
                        if let Some(attempt) = attempt.as_ref() {
                            attempt.cancel_before_stream();
                        }
                        let (status, captured) = adapter_error_to_status_and_capture(error);
                        let status = status_with_query_id_and_correlation_id(
                            status,
                            &query_id,
                            correlation_id.as_deref(),
                        );
                        coordinator_terminal.finish_captured("planning", &status, captured);
                        return Err(status);
                    },
                };
                let batch = match coverage_batch(&coverage, output_mode, Some(&query_id)) {
                    Ok(batch) => batch,
                    Err(error) => {
                        if let Some(attempt) = attempt.as_ref() {
                            attempt.planning_failed(&error);
                        }
                        let (status, captured) = datafusion_error_to_status_and_capture(
                            error,
                            "algeon_datafusion.server.flight.do_get_statement.explain_gpu.project",
                            FailedStatement::Other,
                        );
                        let status =
                            status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                        coordinator_terminal.finish_captured("planning", &status, captured);
                        return Err(status);
                    },
                };
                let output_counters_for_body = Arc::clone(&output_counters);
                let stream = ExplainGpuExecutionBody::new(batch, attempt.take(), guard).map(move |result| {
                    result.inspect(|batch| {
                        output_counters_for_body.record_output(batch.num_rows(), batch.get_array_memory_size());
                    })
                });
                let terminal_for_encode = Arc::clone(&coordinator_terminal);
                let query_id_for_encode = query_id.clone();
                let correlation_id_for_encode = correlation_id.clone();
                let stream = encode_flight_data_stream(coverage_schema(), stream).map_err(move |error| {
                    let (status, captured) = arrow_flight_error_to_status_and_capture(
                        error,
                        "algeon_datafusion.server.flight.do_get_statement.explain_gpu.encode",
                        "failed to encode EXPLAIN GPU result stream",
                        false,
                    );
                    let status = status_with_query_id_and_correlation_id(
                        status,
                        &query_id_for_encode,
                        correlation_id_for_encode.as_deref(),
                    );
                    terminal_for_encode.finish_captured("flight_encode", &status, captured);
                    status
                });
                return Ok(Response::new(Box::pin(stream) as <Self as FlightService>::DoGetStream));
            }

            // DataGrip-class clients re-run held prepared-statement handles. A
            // no-result-set DDL handle that already executed once is a no-op on
            // re-execution. Returning an empty result lets the client's `execute()`
            // succeed. Without that result, the duplicate run would surface
            // DataFusion's "already exists" / "not found" catalog error.
            if let Some(handle) = &prepared_handle
                && self.prepared_statements.get(handle).is_some_and(|entry| entry.ddl_already_executed())
            {
                tracing::info!(
                    query_id,
                    prepared_statement_handle = handle.as_str(),
                    "deduplicated repeated prepared DDL execution on the query channel; returning an empty result"
                );
                if let Some(attempt) = attempt.as_ref() {
                    attempt.complete_without_result_stream();
                }
                coordinator_terminal.finish_success("stream");
                return Ok(self.empty_ddl_response(&query_id, correlation_id.as_deref()));
            }

            let query_ctx = match (execution_domain, attempt.as_ref()) {
                (StatementExecutionDomain::Metadata, _) => self.metadata_query_context(),
                (StatementExecutionDomain::Data, attempt) => match self
                    .data_query_context(attempt, self.attempt_invocation_execution(correlation_id.as_deref()))
                {
                    Ok(context) => context,
                    Err(error) => {
                        let (status, captured) = datafusion_error_to_status_and_capture(
                            error,
                            ticket_kind.sql_operation(),
                            FailedStatement::Other,
                        );
                        let status =
                            status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                        coordinator_terminal.finish_captured("planning", &status, captured);
                        return Err(status);
                    },
                },
            };
            if has_bound_values {
                query_ctx.add_optimizer_rule(Arc::new(NameComputedJoinKeys));
            }
            let query_state = query_ctx.state();
            let parsed_statement = match ticket_kind {
                StatementTicketKind::PreparedStatement => self
                    .parse_prepared_statement(&sql, ticket_kind.sql_operation())
                    .map(|(statement, _parameter_count)| statement),
                _ => self.parse_flight_statement(&sql),
            };
            let logical_plan = tokio::select! {
                result = async {
                    let statement = parsed_statement?;
                    let plan = plan_statement(&query_state, statement).await?;
                    bind_parameters(plan, parameters.as_deref(), ticket_kind.sql_operation())
                }
                    .instrument(Self::query_stage_span(&query_span, "planning")) => match result {
                    Ok(plan) => plan,
                    Err(error) => {
                        if let Some(attempt) = attempt.as_ref() {
                            attempt.planning_failed(&error);
                        }
                        let (status, captured) = query_error_to_status_and_capture(
                            error,
                            ticket_kind.sql_operation(),
                            FailedStatement::Other,
                            has_bound_values,
                        );
                        let status =
                            status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                        coordinator_terminal.finish_captured("planning", &status, captured);
                        return Err(status);
                    },
                },
                error = stop.clone().stopped() => {
                    if let Some(attempt) = attempt.as_ref() {
                        attempt.cancel_before_stream();
                    }
                    let (status, captured) = adapter_error_to_status_and_capture(error);
                    let status = status_with_query_id_and_correlation_id(
                        status,
                        &query_id,
                        correlation_id.as_deref(),
                    );
                    coordinator_terminal.finish_captured("planning", &status, captured);
                    return Err(status);
                },
            };
            if execution_domain == StatementExecutionDomain::Metadata
                && let Err(error) = self
                    .verify_metadata_logical_plan(&logical_plan, ticket_kind.execute_metadata_logical_proof_operation())
            {
                let (status, captured) = adapter_error_to_status_and_capture(error);
                let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                coordinator_terminal.finish_captured("planning", &status, captured);
                return Err(status);
            }
            let targets = async {
                let operation = ticket_kind.sql_operation();
                verify_ddl_targets(&query_ctx, &logical_plan, operation).await?;
                self.plan_copy(&logical_plan, &query_state, operation).await
            };
            let targets = tokio::select! {
                result = targets => result,
                error = stop.clone().stopped() => Err(error),
            };
            let copy = match targets {
                Ok(copy) => copy,
                Err(error) => {
                    if let Some(attempt) = attempt.as_ref() {
                        attempt.planning_failed_adapter(&error);
                    }
                    let (status, captured) = adapter_error_to_status_and_capture(error);
                    let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                    coordinator_terminal.finish_captured("planning", &status, captured);
                    return Err(status);
                },
            };
            // The query of a `COPY` plans and runs like the same query on its
            // own. Its result stream goes to the file, not to the client.
            let logical_plan = match logical_plan {
                LogicalPlan::Copy(copy) => Arc::unwrap_or_clone(copy.input),
                plan => plan,
            };
            if let Err(error) = verify_forest_model_identity(
                &planned_forest_model_digests,
                &forest_model_digests(&logical_plan),
                ticket_kind.sql_operation(),
            ) {
                if let Some(attempt) = attempt.as_ref() {
                    attempt.planning_failed_adapter(&error);
                }
                let (status, captured) = adapter_error_to_status_and_capture(error);
                let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                coordinator_terminal.finish_captured("planning", &status, captured);
                return Err(status);
            }
            let completes_eagerly_without_result_stream = matches!(&logical_plan, LogicalPlan::Ddl(_));
            let failed_statement = FailedStatement::of(&logical_plan);
            let df = tokio::select! {
                result = query_ctx.execute_logical_plan(logical_plan)
                    .instrument(Self::query_stage_span(&query_span, "planning")) => match result {
                    Ok(df) => df,
                    Err(error) => {
                        if let Some(attempt) = attempt.as_ref() {
                            attempt.planning_failed(&error);
                        }
                        let (status, captured) = query_error_to_status_and_capture(
                            error,
                            ticket_kind.sql_operation(),
                            failed_statement,
                            has_bound_values,
                        );
                        let status =
                            status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                        coordinator_terminal.finish_captured("planning", &status, captured);
                        return Err(status);
                    },
                },
                error = stop.clone().stopped() => {
                    if let Some(attempt) = attempt.as_ref() {
                        attempt.cancel_before_stream();
                    }
                    let (status, captured) = adapter_error_to_status_and_capture(error);
                    let status = status_with_query_id_and_correlation_id(
                        status,
                        &query_id,
                        correlation_id.as_deref(),
                    );
                    coordinator_terminal.finish_captured("planning", &status, captured);
                    return Err(status);
                },
            };
            // `execute_logical_plan` has run any DDL side effect by now, so record
            // the success. A re-run of this prepared handle short-circuits to an
            // empty result (`mark_executed` self-guards on `no_result_ddl`, so
            // query/DML handles are unaffected).
            if let Some(handle) = &prepared_handle
                && let Some(entry) = self.prepared_statements.get(handle)
            {
                entry.mark_executed();
            }
            if completes_eagerly_without_result_stream {
                // DataFusion executes DDL from `execute_logical_plan`; a CTAS
                // input has already run under this statement's attempt. The
                // returned DataFrame is the statement's empty result, so the
                // attempt commits here without planning or executing that DataFrame.
                if let Some(attempt) = attempt.as_ref() {
                    attempt.complete_without_result_stream();
                }
                coordinator_terminal.finish_success("stream");
                coordinator_terminal.wait_finished().await;
                // Deregister cancellation at completion, as a streamed result does when its stream ends.
                drop(guard);
                return Ok(self.empty_ddl_response(&query_id, correlation_id.as_deref()));
            }
            let logical_plan_tables = referenced_table_names(df.logical_plan());
            // Physical planning records the native diagnostics on the attempt's
            // invocation. Capture the post-optimizer plan and those diagnostics
            // before execution so query_stats can report both native rewrites and
            // retained DataFusion baselines.
            let (schema, plan) = tokio::select! {
                result = async {
                    let schema = match &copy {
                        Some(copy) => copy.result_schema().as_ref().clone(),
                        None => flight_result_schema(&query_state, df.logical_plan())?,
                    };
                    Ok::<_, DataFusionError>((schema, df.create_physical_plan().await?))
                }
                    .instrument(Self::query_stage_span(&query_span, "planning")) => match result {
                    Ok(planned) => planned,
                    Err(error) => {
                        if let Some(attempt) = attempt.as_ref() {
                            attempt.planning_failed(&error);
                        }
                        let diagnostics = attempt.as_ref().and_then(QueryAttempt::planning_diagnostics);
                        if execution_domain == StatementExecutionDomain::Data {
                            log_native_planning_report_for_tables(
                                &query_id,
                                diagnostics.as_ref().map(|diagnostics| &diagnostics.report),
                                &logical_plan_tables,
                            );
                        }
                        let message = (!has_bound_values).then(|| error.to_string());
                        let (status, captured) = query_error_to_status_and_capture(
                            error,
                            ticket_kind.execute_stream_operation(),
                            FailedStatement::Other,
                            has_bound_values,
                        );
                        self.coordinator.capture_planning_failure(
                            &query_id,
                            "physical_planning",
                            "physical_planning_failed",
                            message.unwrap_or_else(|| captured.diagnostic.clone()),
                        );
                        let status =
                            status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                        coordinator_terminal.finish_captured("execute_stream", &status, captured);
                        return Err(status);
                    },
                },
                error = stop.clone().stopped() => {
                    if let Some(attempt) = attempt.as_ref() {
                        attempt.cancel_before_stream();
                    }
                    let (status, captured) = adapter_error_to_status_and_capture(error);
                    let status = status_with_query_id_and_correlation_id(
                        status,
                        &query_id,
                        correlation_id.as_deref(),
                    );
                    coordinator_terminal.finish_captured("execute_stream", &status, captured);
                    return Err(status);
                },
            };
            let diagnostics = attempt.as_ref().and_then(QueryAttempt::planning_diagnostics);
            if let Some(attempt) = attempt.as_ref() {
                attempt.physical_planning_finished(plan.as_ref());
            }
            if execution_domain == StatementExecutionDomain::Data {
                log_native_planning_report_for_tables(
                    &query_id,
                    diagnostics.as_ref().map(|diagnostics| &diagnostics.report),
                    &logical_plan_tables,
                );
            }
            self.coordinator.capture_planning(&query_id, diagnostics, Arc::clone(&plan), has_bound_values);
            let execution_stage = match execution_domain {
                StatementExecutionDomain::Metadata => "metadata_execution",
                StatementExecutionDomain::Data => "native_execution",
            };
            let execution_span = Self::query_stage_span(&query_span, execution_stage);
            let stream_result: DataFusionResult<SendableRecordBatchStream> = match attempt.as_ref() {
                Some(attempt) => attempt
                    .execute_physical_plan(Arc::clone(&plan), &query_ctx)
                    .map(|stream| Box::pin(stream) as SendableRecordBatchStream),
                None => execute_blocking(Arc::clone(&plan), Arc::new(df.task_ctx()), &token, &self.shutdown_token),
            };
            let stream_result = match copy {
                Some(copy) => stream_result.and_then(|stream| {
                    let work = self
                        .coordinator
                        .lease_background_work(coordinator_terminal.key())
                        .map_err(|error| error.adapter_error(ticket_kind.execute_stream_operation()))?;
                    copy.write(stream, &query_state, work)
                }),
                None => stream_result,
            };
            let stream = match stream_result {
                Ok(stream) => stream,
                Err(error) => {
                    let (status, captured) = query_error_to_status_and_capture(
                        datafusion_attempt_refusal(error, &self.shutdown_token),
                        ticket_kind.execute_stream_operation(),
                        FailedStatement::Other,
                        has_bound_values,
                    );
                    let status = status_with_query_id_and_correlation_id(status, &query_id, correlation_id.as_deref());
                    coordinator_terminal.finish_captured("execute_stream", &status, captured);
                    return Err(status);
                },
            };
            let stream = FlightExecutionBody::new(
                stream,
                stop,
                attempt_cancellation_for_stream.clone(),
                Arc::clone(&guard.delivery_started),
                Arc::clone(&coordinator_terminal),
                execution_span,
            );
            let terminal_for_body = Arc::clone(&coordinator_terminal);
            let query_id_for_body = query_id.clone();
            let correlation_id_for_body = correlation_id.clone();
            let output_counters_for_output = Arc::clone(&output_counters);
            let streaming_span = Self::query_stage_span(&query_span, "result_streaming");
            let streaming_span_for_output = streaming_span.clone();
            let streaming_span_for_error = streaming_span.clone();
            let stream_operation = ticket_kind.stream_operation();
            let body: BoxStream<'static, Result<RecordBatch, FlightError>> = Box::pin(
                stream
                    .map_ok(move |batch| {
                        let _stream_enter = streaming_span_for_output.enter();
                        output_counters_for_output.record_output(batch.num_rows(), batch.get_array_memory_size());
                        batch
                    })
                    .map_err(move |error| {
                        let _stream_enter = streaming_span_for_error.enter();
                        datafusion_error_to_flight_error(
                            error,
                            &query_id_for_body,
                            correlation_id_for_body.as_deref(),
                            &terminal_for_body,
                            stream_operation,
                            has_bound_values,
                        )
                    }),
            );
            let terminal_for_end = Arc::clone(&coordinator_terminal);
            let end = once(async move {
                terminal_for_end.wait_finished().await;
                None::<Result<RecordBatch, FlightError>>
            })
            .filter_map(|opt| async move { opt });
            let stream = body.chain(end).map(move |batch| {
                let _guard = &guard;
                batch
            });
            let mut stream: BoxStream<'static, Result<RecordBatch, FlightError>> = Box::pin(stream);
            let result_streaming_span_for_poll = streaming_span;
            let stream = poll_fn(move |context| {
                let _stream_enter = result_streaming_span_for_poll.enter();
                stream.as_mut().poll_next(context)
            });
            let terminal_for_encode = Arc::clone(&coordinator_terminal);
            let query_id_for_encode = query_id.clone();
            let correlation_id_for_encode = correlation_id.clone();
            let stream = encode_flight_data_stream(Arc::new(schema), stream).map_err(move |error| {
                let (status, captured) = arrow_flight_error_to_status_and_capture(
                    error,
                    "algeon_datafusion.server.flight.execute_ticket.result_encode",
                    "failed to encode Flight SQL result stream",
                    has_bound_values,
                );
                let status = status_with_query_id_and_correlation_id(
                    status,
                    &query_id_for_encode,
                    correlation_id_for_encode.as_deref(),
                );
                terminal_for_encode.finish_captured("flight_encode", &status, captured);
                status
            });

            Ok(Response::new(Box::pin(stream) as <Self as FlightService>::DoGetStream))
        }
        .instrument(query_span.clone())
        .await
    }

    pub(super) fn cancel_from_flight_info(&self, raw_info: &[u8], caller: &Owner) -> Result<bool, Status> {
        let info = FlightInfo::decode(raw_info).map_err(|error| {
            cancel_invalid_argument_status(
                "Flight SQL cancel action contained malformed FlightInfo bytes",
                "flight_info_decode",
                error,
            )
        })?;
        let Some(endpoint) = info.endpoint.first() else {
            return Ok(false);
        };
        let Some(ticket) = endpoint.ticket.as_ref() else {
            return Ok(false);
        };
        let any = Any::decode(&*ticket.ticket).map_err(|error| {
            cancel_invalid_argument_status(
                "Flight SQL cancel action contained a malformed ticket envelope",
                "ticket_any_decode",
                error,
            )
        })?;
        // The ticket may be either a `TicketStatementQuery` (issued by
        // `get_flight_info_statement`) or a `CommandPreparedStatementQuery`
        // (issued by `get_flight_info_prepared_statement`). Both encode the
        // per-execution `query_id` UTF-8 bytes in their handle field; once
        // extracted, the cancellation path is identical.
        let query_id_bytes = if let Some(statement_ticket) = any.unpack::<TicketStatementQuery>().map_err(|error| {
            cancel_invalid_argument_status(
                "Flight SQL cancel action could not unpack statement ticket",
                "statement_ticket_unpack",
                error,
            )
        })? {
            statement_ticket.statement_handle
        } else if let Some(prepared_ticket) = any.unpack::<CommandPreparedStatementQuery>().map_err(|error| {
            cancel_invalid_argument_status(
                "Flight SQL cancel action could not unpack prepared-statement ticket",
                "prepared_ticket_unpack",
                error,
            )
        })? {
            prepared_ticket.prepared_statement_handle
        } else {
            return Ok(false);
        };
        let query_id = from_utf8(&query_id_bytes).map_err(|error| {
            cancel_invalid_argument_status(
                "Flight SQL cancel action contained a non-UTF-8 query id",
                "query_id_utf8",
                error,
            )
        })?;
        self.ownership.authorize(query_id, caller)?;
        let error = cancellation_error(&self.shutdown_token);
        if self.coordinator.cancel_ticket(query_id, CapturedError::from_adapter_error(&error)) {
            tracing::info!(query_id, outcome = "cancelled", stage = "ticket", "cancelled Flight SQL statement ticket");
            return Ok(true);
        }
        let cancelled = self.cancellations.cancel(query_id);
        Ok(cancelled)
    }
}

pub(super) fn cancel_invalid_argument_status(
    message: &'static str,
    stage: &'static str,
    source: impl StdError + Send + Sync + 'static,
) -> Status {
    adapter_error_status(
        Error::new(ErrorCode::InvalidRequest, "algeon_datafusion.server.flight.cancel_query.decode", message)
            .with_fact("cancel_decode_stage", stage)
            .with_source(source),
    )
}
