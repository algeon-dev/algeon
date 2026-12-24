use std::time::Instant;

use arrow::{error::ArrowError, ipc::writer};
use arrow_flight::error::FlightError;
use datafusion::{common::Result as DataFusionResult, execution::SessionState};
use prost::bytes::Bytes;

use super::{
    CORRELATION_ID_METADATA_KEY, CapturedError, Code, CoordinatorExecutionTerminal, DataFusionError,
    DataFusionErrorExt, DdlStatement, Error, ErrorCode, FailedStatement, IpcMessage, LogicalPlan, MetadataValue,
    QUERY_ID_METADATA_KEY, Schema, SchemaAsIpc, ServerShutdownToken, Statement, StatementTicketKind, Status,
    adapter_error_to_status, datafusion_error_to_captured_error, datafusion_error_to_status_for_operation,
    is_expired_deadline, query_timeout_error,
};
use crate::{
    error::Result,
    server::error::{ERROR_CODE_METADATA_KEY, REASON_METADATA_KEY, statement_status_log_level},
};

/// Shared by both checks of a prepared statement.
pub(super) const PREPARED_DATA_WRITE_UNSUPPORTED: &str =
    "Flight SQL prepared DML and COPY statements are not supported";

pub(super) fn datafusion_error_to_flight_error(
    error: DataFusionError,
    query_id: &str,
    correlation_id: Option<&str>,
    terminal: &CoordinatorExecutionTerminal,
    operation: &'static str,
    has_bound_values: bool,
) -> FlightError {
    let (status, captured) =
        query_error_to_status_and_capture(error, operation, FailedStatement::Other, has_bound_values);
    let status = status_with_query_id_and_correlation_id(status, query_id, correlation_id);
    terminal.finish_captured("stream", &status, captured);
    FlightError::from(status)
}

pub(super) fn datafusion_error_to_status_and_capture(
    error: DataFusionError,
    operation: &'static str,
    statement: FailedStatement,
) -> (Status, CapturedError) {
    if error.find_algeon_error().is_some_and(is_expired_deadline) {
        return adapter_error_to_status_and_capture(query_timeout_error().with_source(error));
    }
    let captured = datafusion_error_to_captured_error(&error, operation, statement);
    let status = datafusion_error_to_status_for_operation(error, operation, statement);
    (status, captured)
}

/// [`datafusion_error_to_status_and_capture`] for a query that can run with
/// bound parameter values. The status, the query stats and the log line then
/// carry no text that can quote one.
pub(super) fn query_error_to_status_and_capture(
    error: DataFusionError,
    operation: &'static str,
    statement: FailedStatement,
    has_bound_values: bool,
) -> (Status, CapturedError) {
    if !has_bound_values {
        return datafusion_error_to_status_and_capture(error, operation, statement);
    }
    let error = match error.find_algeon_error() {
        Some(adapter) if is_expired_deadline(adapter) => {
            query_timeout_error().with_source(error).without_bound_values()
        },
        Some(adapter) => adapter.without_bound_values(),
        None => Error::from_datafusion_error(error, operation, statement).without_bound_values(),
    };
    adapter_error_to_status_and_capture(error)
}

pub(super) fn adapter_error_to_status_and_capture(error: Error) -> (Status, CapturedError) {
    let captured = CapturedError::from_adapter_error(&error);
    let status = adapter_error_status(error);
    (status, captured)
}

pub(super) fn arrow_error_to_status_and_capture(
    error: ArrowError,
    operation: &'static str,
    message: &'static str,
) -> (Status, CapturedError) {
    adapter_error_to_status_and_capture(Error::new(ErrorCode::Internal, operation, message).with_source(error))
}

pub(super) fn arrow_flight_error_to_status_and_capture(
    error: FlightError,
    operation: &'static str,
    message: &'static str,
    has_bound_values: bool,
) -> (Status, CapturedError) {
    match error {
        FlightError::Tonic(status) => {
            let status = *status;
            let captured = CapturedError::from_status(&status);
            (status, captured)
        },
        error => {
            let error = Error::new(ErrorCode::Internal, operation, message).with_source(error);
            adapter_error_to_status_and_capture(if has_bound_values { error.without_bound_values() } else { error })
        },
    }
}

/// The statement that the gates below judge: `plan` without the `EXPLAIN` and
/// `EXPLAIN ANALYZE` around it. `EXPLAIN ANALYZE` runs its statement, and
/// DataFusion accepts one inside another `EXPLAIN`.
pub(super) fn explained_statement(mut plan: &LogicalPlan) -> &LogicalPlan {
    loop {
        plan = match plan {
            LogicalPlan::Explain(explain) => &explain.plan,
            LogicalPlan::Analyze(analyze) => &analyze.input,
            _ => return plan,
        };
    }
}

/// Refuses a statement that writes data. `COPY` passes when the server allows
/// a target, and [`crate::server::copy`] then checks which one.
///
/// A `COPY` inside `EXPLAIN` is refused whatever the configuration, because the
/// target check covers only a `COPY` that is the whole statement.
pub(super) fn verify_no_data_write(
    plan: &LogicalPlan,
    copy_enabled: bool,
    operation: &'static str,
    unsupported: &'static str,
) -> Result<()> {
    let message = match explained_statement(plan) {
        LogicalPlan::Copy(_) if copy_enabled => {
            if matches!(plan, LogicalPlan::Copy(_)) {
                return Ok(());
            }
            "COPY is not supported inside EXPLAIN; use EXPLAIN GPU with the query that COPY writes"
        },
        LogicalPlan::Dml(_) if copy_enabled => {
            "DML statements are not supported over Flight SQL; COPY writes a query result to a location in copy.allowed_targets"
        },
        LogicalPlan::Dml(_) | LogicalPlan::Copy(_) => unsupported,
        _ => return Ok(()),
    };
    Err(Error::new(ErrorCode::UnsupportedOperator, operation, message))
}

pub(super) fn verify_flight_info_plan(
    plan: &LogicalPlan,
    ticket_kind: StatementTicketKind,
    copy_enabled: bool,
) -> Result<()> {
    match ticket_kind {
        StatementTicketKind::Statement => verify_statement_query_plan(plan, copy_enabled),
        StatementTicketKind::PreparedStatement => verify_prepared_query_plan(plan, copy_enabled),
        StatementTicketKind::ExplainGpuRows | StatementTicketKind::ExplainGpuJson => Err(Error::new(
            ErrorCode::Internal,
            "algeon_datafusion.server.flight.get_flight_info_statement.explain_gpu",
            "EXPLAIN GPU must bypass ordinary Flight SQL logical-plan verification",
        )),
    }
}

/// Result-set schema declared by FlightInfo and prepared-statement metadata,
/// and applied by the DoGet encoder to every batch. SQL planning leaves some
/// output types provisional until the analyzer's `TypeCoercion` pass (a
/// `UNION` keeps its first branch's types), so the schema comes from the
/// analyzed plan; the encoder casts batches to whatever schema it receives.
pub(super) fn flight_result_schema(state: &SessionState, plan: &LogicalPlan) -> DataFusionResult<Schema> {
    match plan {
        LogicalPlan::Ddl(_) => Ok(Schema::empty()),
        _ => {
            let analyzed = state.analyzer().execute_and_check(plan.clone(), state.config_options(), |_, _| {})?;
            Ok(analyzed.schema().as_arrow().clone())
        },
    }
}

pub(super) fn verify_statement_query_plan(plan: &LogicalPlan, copy_enabled: bool) -> Result<()> {
    verify_no_data_write(
        plan,
        copy_enabled,
        "algeon_datafusion.server.flight.get_flight_info_statement.verify_plan",
        "Flight SQL statement query does not support DML or COPY statements",
    )?;
    match explained_statement(plan) {
        LogicalPlan::Ddl(DdlStatement::CreateExternalCatalog(_) | DdlStatement::DropCatalog(_)) => {
            Err(catalog_ddl_unsupported_error("algeon_datafusion.server.flight.get_flight_info_statement.verify_plan"))
        },
        LogicalPlan::Statement(statement) => verify_sql_statement_namespace(
            statement,
            "algeon_datafusion.server.flight.get_flight_info_statement.verify_plan",
        ),
        _ => Ok(()),
    }
}

pub(super) fn verify_prepared_query_plan(plan: &LogicalPlan, copy_enabled: bool) -> Result<()> {
    verify_no_data_write(
        plan,
        copy_enabled,
        "algeon_datafusion.server.flight.get_flight_info_prepared_statement.verify_plan",
        PREPARED_DATA_WRITE_UNSUPPORTED,
    )?;
    match explained_statement(plan) {
        // DDL carries no result set, but DataFusion executes it eagerly in
        // `execute_logical_plan` and yields an empty stream. The shared do_get
        // path (`execute_ticket`) runs that identically for statement and
        // prepared tickets, so prepared DDL flows through the query channel
        // like a non-prepared statement (see `verify_statement_query_plan`).
        // JDBC clients such as DataGrip always wrap statements in a server-side
        // prepared statement and call `execute()`, never `execute_update()`, so
        // rejecting DDL here would make `CREATE EXTERNAL TABLE` / `DROP`
        // unrunnable from those clients. This path still rejects query-producing
        // DDL (CTAS / CREATE INDEX) to match `verify_prepared_statement_plan`.
        LogicalPlan::Ddl(ddl) => {
            verify_update_ddl(ddl, "algeon_datafusion.server.flight.get_flight_info_prepared_statement.verify_plan")
        },
        LogicalPlan::Statement(statement) => verify_sql_statement_namespace(
            statement,
            "algeon_datafusion.server.flight.get_flight_info_prepared_statement.verify_plan",
        ),
        _ => Ok(()),
    }
}

pub(super) fn verify_update_plan(plan: &LogicalPlan, copy_enabled: bool) -> Result<()> {
    match plan {
        LogicalPlan::Copy(_) if copy_enabled => Err(Error::new(
            ErrorCode::UnsupportedOperator,
            "algeon_datafusion.server.flight.do_put_update.verify_plan",
            "COPY returns its row count as a query result; use the statement query endpoint",
        )),
        LogicalPlan::Ddl(ddl) => verify_update_ddl(ddl, "algeon_datafusion.server.flight.do_put_update.verify_plan"),
        LogicalPlan::Dml(_) | LogicalPlan::Copy(_) => Err(Error::new(
            ErrorCode::UnsupportedOperator,
            "algeon_datafusion.server.flight.do_put_update.verify_plan",
            "Flight SQL update DoPut does not yet support DML or COPY statements",
        )),
        LogicalPlan::Statement(statement) => {
            verify_sql_statement_namespace(statement, "algeon_datafusion.server.flight.do_put_update.verify_plan")
        },
        _ => Err(Error::new(
            ErrorCode::InvalidRequest,
            "algeon_datafusion.server.flight.do_put_update.verify_plan",
            "Flight SQL update DoPut only supports DDL statements; use the statement query endpoint for SELECT",
        )),
    }
}

pub(super) fn verify_sql_statement_namespace(statement: &Statement, operation: &'static str) -> Result<()> {
    match statement {
        Statement::SetVariable(_) | Statement::ResetVariable(_) => Err(session_statement_unsupported_error(operation)),
        Statement::TransactionStart(_) | Statement::TransactionEnd(_) => {
            Err(Error::new(ErrorCode::UnsupportedOperator, operation, "Flight SQL transactions are not supported"))
        },
        Statement::Prepare(_) | Statement::Execute(_) | Statement::Deallocate(_) => Err(Error::new(
            ErrorCode::InvalidRequest,
            operation,
            "SQL PREPARE, EXECUTE, and DEALLOCATE are not supported through Flight SQL",
        )),
    }
}

/// Every Flight query plans in a copy of the shared server session, so a
/// session statement could only change a discarded copy. Rejecting it on
/// every endpoint keeps the client from seeing a success that has no effect.
pub(super) fn session_statement_unsupported_error(operation: &'static str) -> Error {
    Error::new(
        ErrorCode::UnsupportedOperator,
        operation,
        "SET and RESET are not supported over Flight SQL; configure DataFusion session options with DATAFUSION_* environment variables before starting the server",
    )
}

/// Catalogs come from the server configuration. The statement endpoint, which
/// otherwise runs any DDL, refuses these as well, because a client
/// `DROP CATALOG` could remove a catalog the operator configured.
fn catalog_ddl_unsupported_error(operation: &'static str) -> Error {
    Error::new(
        ErrorCode::UnsupportedOperator,
        operation,
        "CREATE EXTERNAL CATALOG and DROP CATALOG are not supported; configure catalogs with [[iceberg.catalogs]] in the server configuration",
    )
}

/// Admits the DDL a Flight SQL client or `init_sql` may run. Every variant is
/// listed so that a DDL statement added by a DataFusion upgrade needs an
/// explicit decision here before the server compiles.
pub(in crate::server) fn verify_update_ddl(ddl: &DdlStatement, operation: &'static str) -> Result<()> {
    match ddl {
        DdlStatement::CreateMemoryTable(_) | DdlStatement::CreateIndex(_) => Err(Error::new(
            ErrorCode::UnsupportedOperator,
            operation,
            "query-producing DDL such as CREATE TABLE AS SELECT is not supported; register data with CREATE EXTERNAL TABLE or CREATE VIEW",
        )),
        DdlStatement::CreateExternalCatalog(_) | DdlStatement::DropCatalog(_) => {
            Err(catalog_ddl_unsupported_error(operation))
        },
        DdlStatement::CreateExternalTable(_)
        | DdlStatement::CreateView(_)
        | DdlStatement::CreateCatalogSchema(_)
        | DdlStatement::CreateCatalog(_)
        | DdlStatement::DropTable(_)
        | DdlStatement::DropView(_)
        | DdlStatement::DropCatalogSchema(_)
        | DdlStatement::CreateFunction(_)
        | DdlStatement::DropFunction(_) => Ok(()),
    }
}

pub(super) fn arrow_error_to_status_for_operation(
    error: ArrowError,
    operation: &'static str,
    message: &'static str,
) -> Status {
    adapter_error_to_status(&Error::new(ErrorCode::Internal, operation, message).with_source(error))
}

/// Serialize an Arrow `Schema` into the IPC-encapsulated form that Flight SQL
/// uses for `ActionCreatePreparedStatementResult.dataset_schema` and
/// `parameter_schema`. Returns the `prost::bytes::Bytes` payload ready to drop
/// into the proto message.
pub(super) fn schema_to_ipc_bytes(schema: &Schema) -> std::result::Result<Bytes, ArrowError> {
    let options = writer::IpcWriteOptions::default();
    let IpcMessage(bytes) = IpcMessage::try_from(SchemaAsIpc::new(schema, &options))?;
    Ok(bytes)
}

pub(super) fn arrow_flight_error_to_status_for_operation(
    error: FlightError,
    operation: &'static str,
    message: &'static str,
) -> Status {
    match error {
        FlightError::Tonic(status) => *status,
        error => adapter_error_to_status(&Error::new(ErrorCode::Internal, operation, message).with_source(error)),
    }
}

pub(super) fn adapter_error_status(error: Error) -> Status {
    let operation = error.operation();
    datafusion_error_to_status_for_operation(error.into(), operation, FailedStatement::Other)
}

pub(super) fn flight_sql_transactions_unsupported_error() -> Error {
    Error::new(
        ErrorCode::UnsupportedOperator,
        "algeon_datafusion.server.flight.transaction",
        "Flight SQL transactions are not supported",
    )
}

/// `error` from an attempt that refused to begin, plan or start. A drain
/// closes the backend, and the attempt then reports `cancelled` without the
/// cause of the drain.
pub(super) fn attempt_refusal(error: Error, shutdown_token: &ServerShutdownToken) -> Error {
    if shutdown_token.is_cancelled() && error.code() == ErrorCode::Cancelled {
        shutdown_token.cause().statement_error()
    } else {
        error
    }
}

/// [`attempt_refusal`] for an error that DataFusion carries.
pub(super) fn datafusion_attempt_refusal(
    error: DataFusionError,
    shutdown_token: &ServerShutdownToken,
) -> DataFusionError {
    if shutdown_token.is_cancelled()
        && error.find_algeon_error().is_some_and(|error| error.code() == ErrorCode::Cancelled)
    {
        shutdown_token.cause().statement_error().into()
    } else {
        error
    }
}

/// Disambiguate per-statement cancellation: if the parent shutdown token has
/// been cancelled the whole server is going away; otherwise it was an
/// `ActionCancelQuery` or dropped DoGet stream from the client.
pub(super) fn cancellation_error(shutdown_token: &ServerShutdownToken) -> Error {
    if shutdown_token.is_cancelled() {
        shutdown_token.cause().statement_error()
    } else {
        Error::new(ErrorCode::Cancelled, "algeon_datafusion.server.flight.cancel_query", "statement was cancelled")
    }
}

pub(super) fn status_with_query_id(status: Status, query_id: &str) -> Status {
    status_with_query_id_and_correlation_id(status, query_id, None)
}

/// `insert` replaces any earlier value, so a status that passes through this
/// on several error paths still carries one value per key.
pub(super) fn status_with_query_id_and_correlation_id(
    mut status: Status,
    query_id: &str,
    correlation_id: Option<&str>,
) -> Status {
    if let Ok(value) = MetadataValue::try_from(query_id) {
        status.metadata_mut().insert(QUERY_ID_METADATA_KEY, value);
    }
    if let Some(correlation_id) = correlation_id
        && let Ok(value) = MetadataValue::try_from(correlation_id)
    {
        status.metadata_mut().insert(CORRELATION_ID_METADATA_KEY, value);
    }
    status
}

pub(super) fn status_outcome(code: Code) -> &'static str {
    if code == Code::Cancelled { "cancelled" } else { "failed" }
}

/// Logs the terminal line of a failed or cancelled statement. The line names
/// the query but carries no statement text, which can hold caller literals
/// and identifiers; `GetQueryStats` retains the text for the query id.
pub(super) fn log_statement_status(query_id: &str, stage: &'static str, started_at: Instant, status: &Status) {
    let outcome = status_outcome(status.code());
    // The status message can name the caller's columns, types, and values;
    // the operational log keeps only the bounded code and reason metadata.
    let metadata = |key| status.metadata().get(key).and_then(|value| value.to_str().ok());
    let error_code = metadata(ERROR_CODE_METADATA_KEY);
    let reason = metadata(REASON_METADATA_KEY);
    macro_rules! log_statement {
        ($level:expr) => {
            tracing::event!(
                $level,
                query_id,
                outcome,
                stage,
                grpc_code = ?status.code(),
                error_code,
                reason,
                elapsed_ms = started_at.elapsed().as_millis(),
                "failed Flight SQL statement"
            )
        };
    }
    match statement_status_log_level(error_code) {
        tracing::Level::INFO => log_statement!(tracing::Level::INFO),
        tracing::Level::ERROR => log_statement!(tracing::Level::ERROR),
        _ => log_statement!(tracing::Level::WARN),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::error::ERROR_CODE_METADATA_KEY;

    #[test]
    fn arrow_flight_tonic_status_is_passed_through() {
        let mut status = Status::permission_denied("source credentials rejected");
        status.metadata_mut().insert(
            ERROR_CODE_METADATA_KEY,
            MetadataValue::try_from("source_access_denied").expect("metadata value should be valid"),
        );

        let projected = arrow_flight_error_to_status_for_operation(
            FlightError::from(status.clone()),
            "algeon_datafusion.server.flight.test.encode",
            "encode failed",
        );

        assert_eq!(projected.code(), status.code());
        assert_eq!(projected.message(), status.message());
        assert_eq!(
            projected.metadata().get(ERROR_CODE_METADATA_KEY).and_then(|value| value.to_str().ok()),
            Some("source_access_denied")
        );
    }
}
