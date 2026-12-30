use std::{error::Error as StdError, fmt, net::SocketAddr, sync::Arc};

use datafusion::common::DataFusionError;
use query_planning::error::{QueryError, quote, redact_uri_tokens};
use tonic::{
    Status,
    metadata::{MetadataMap, MetadataValue},
    transport::Error as TonicTransportError,
};

use crate::{
    error::{
        DataFusionErrorExt, Error, ErrorCode, ErrorKind, ErrorLogDiagnostics, ErrorSourceDiagnostics, ErrorStatus,
        Facts, FailedStatement, breaks_line, classify,
        client::{
            client_actionable_kind, client_datafusion_error_message, client_message, datafusion_error_variant,
            datafusion_failure,
        },
        message_can_quote_statement,
    },
    report::Blocking,
    server::observability::CapturedError,
};

/// Flight SQL response metadata keys
pub const ERROR_CODE_METADATA_KEY: &str = "x-algeon-error-code";
/// Flight status metadata key for the error category derived from the canonical code.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const ERROR_KIND_METADATA_KEY: &str = "x-algeon-error-kind";
/// Flight status metadata key for the error stability classification derived from the canonical code.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const ERROR_STATUS_METADATA_KEY: &str = "x-algeon-error-status";
/// Flight status metadata key for the dotted operation identifier at the failure boundary.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const ERROR_OPERATION_METADATA_KEY: &str = "x-algeon-error-operation";
/// Flight status metadata key for the caller column named by an unsupported-type rejection.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const UNSUPPORTED_COLUMN_METADATA_KEY: &str = "x-algeon-unsupported-column";
/// Flight status metadata key for the Arrow type of the rejected caller column.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const UNSUPPORTED_COLUMN_TYPE_METADATA_KEY: &str = "x-algeon-unsupported-column-type";
/// Flight status metadata key for the semantic role of the rejected caller column.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const UNSUPPORTED_COLUMN_ROLE_METADATA_KEY: &str = "x-algeon-unsupported-column-role";
/// Flight status metadata key for the kind of plan element preventing required GPU coverage.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const BLOCKING_KIND_METADATA_KEY: &str = "x-algeon-blocking-kind";
/// Flight status metadata key for the client-visible description of the blocking plan element.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const BLOCKING_SUBJECT_METADATA_KEY: &str = "x-algeon-blocking-subject";
/// Flight status metadata key for the graph predicate role associated with a capability rejection.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const PREDICATE_ROLE_METADATA_KEY: &str = "x-algeon-predicate-role";
/// Flight status metadata key for the stable detailed reason code when the failure supplies one.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const REASON_METADATA_KEY: &str = "x-algeon-reason";
/// Flight status metadata key for the planner check that refused a plan, beside the capability reason.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const RULE_METADATA_KEY: &str = "x-algeon-rule";
/// ASCII metadata key for the SQL name of the GPU function whose relation or
/// call was rejected.
///
/// Example value: `cugraph_personalized_pagerank`.
pub const FUNCTION_NAME_METADATA_KEY: &str = "x-algeon-function-name";
/// ASCII metadata key for the relation argument that has the rejected field.
///
/// Example value: `edges`.
pub const RELATION_ROLE_METADATA_KEY: &str = "x-algeon-relation-role";
/// ASCII metadata key for the argument of a GPU function call that was
/// rejected, required or not declared.
///
/// Example value: `metric`.
pub const ARGUMENT_METADATA_KEY: &str = "x-algeon-argument";
/// ASCII metadata key for the name of the rejected field.
///
/// Example value: `weight`.
pub const FIELD_METADATA_KEY: &str = "x-algeon-field";
/// ASCII metadata key for the Arrow type of the rejected field.
///
/// Example value: `Int64`.
pub const ACTUAL_TYPE_METADATA_KEY: &str = "x-algeon-actual-type";
/// ASCII metadata key for the Arrow types to cast the rejected field to, as a
/// JSON array of strings.
///
/// Example value: `["Float32","Float64"]`.
pub const EXPECTED_TYPES_METADATA_KEY: &str = "x-algeon-expected-types";
/// ASCII metadata key for the accepted shapes of the rejected field in words,
/// from a function that has no list of types to cast to.
///
/// Example value: `Int32, Int64, Utf8, LargeUtf8, or Utf8View`.
pub const EXPECTED_TYPE_METADATA_KEY: &str = "x-algeon-expected-type";
/// ASCII metadata key for a column name that the statement uses and no relation
/// or more than one relation has, quoted where SQL needs quotes to keep it.
///
/// Example value: `edges."Src"`.
pub const COLUMN_METADATA_KEY: &str = "x-algeon-column";
/// ASCII metadata key that tells whether a cast to at least one expected type
/// can change a value. `false` means that every expected type keeps every
/// value. Absent when no type is accepted or the column is not numeric.
///
/// Example value: `true`.
pub const PRECISION_LOSS_POSSIBLE_METADATA_KEY: &str = "x-algeon-precision-loss-possible";
/// ASCII metadata key for the code of the change that lets the query plan.
/// Absent when no fixed sentence is right for every query with this rejection.
///
/// Example value: `cast_to_double`.
pub const REMEDY_CODE_METADATA_KEY: &str = "x-algeon-remedy-code";
/// ASCII metadata key for the kind of that change.
///
/// Example value: `user_action`.
pub const REMEDY_KIND_METADATA_KEY: &str = "x-algeon-remedy-kind";
/// ASCII metadata key for the fixed sentence of that change.
///
/// Example value: `Cast the input column to DOUBLE if precision loss is acceptable.`
pub const REMEDY_METADATA_KEY: &str = "x-algeon-remedy";
/// Flight status metadata key for the SQL option needed to satisfy the failed capability contract.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const REQUIRED_OPTION_METADATA_KEY: &str = "x-algeon-required-option";
/// Flight status metadata key for the client-actionable native detail permitted by the disclosure policy.
///
/// Included only when the corresponding client-safe error projection provides it.
pub const NATIVE_MESSAGE_METADATA_KEY: &str = "x-algeon-native-message";
pub const ALGORITHM_METADATA_KEY: &str = "x-algeon-algorithm";
pub const ITERATIONS_METADATA_KEY: &str = "x-algeon-iterations";
pub const MAX_ITERATIONS_METADATA_KEY: &str = "x-algeon-max-iterations";
pub const TOLERANCE_METADATA_KEY: &str = "x-algeon-tolerance";
pub const NATIVE_OPERATION_METADATA_KEY: &str = "x-algeon-native-operation";
pub const BUDGET_OPERATION_METADATA_KEY: &str = "x-algeon-budget-operation";
pub const REQUESTED_ALLOCATION_BYTES_METADATA_KEY: &str = "x-algeon-requested-allocation-bytes";
pub const BUDGET_BYTES_METADATA_KEY: &str = "x-algeon-budget-bytes";
pub const BUDGET_CURRENT_BYTES_METADATA_KEY: &str = "x-algeon-budget-current-bytes";
pub const BUDGET_PEAK_BYTES_METADATA_KEY: &str = "x-algeon-budget-peak-bytes";
/// Lists the fact keys, joined by commas, whose metadata is not the full value:
/// a value that is not transmittable ASCII or that exceeds the bound of the
/// whole status is absent, and a longer value than the size limit is cut. The
/// key `message` stands for a cut status message.
pub const OMITTED_FACTS_METADATA_KEY: &str = "x-algeon-omitted-facts";

/// Maximum bytes for one client-detail metadata value. Longer ASCII values
/// are truncated with a `...` marker and listed under
/// [`OMITTED_FACTS_METADATA_KEY`]. A fixed remedy sentence fits.
const MAX_CLIENT_FACT_METADATA_VALUE_BYTES: usize = 256;

/// Maximum bytes of a status message on the wire. gRPC sends the message as a
/// percent-encoded header, so a space has three bytes and a Chinese character
/// has nine.
const MAX_CLIENT_STATUS_MESSAGE_BYTES: usize = 4_096;

/// Maximum bytes of the status message and all error metadata, counted like an
/// HTTP/2 header list. A gRPC client drops the whole status of a response with
/// more than 8 KB of metadata by default. The remaining 1 KB is for the query
/// and correlation ids, the list of omitted facts and gRPC's own headers.
const MAX_CLIENT_STATUS_BYTES: usize = 7 * 1_024;

/// Bytes that HTTP/2 adds to the name and the value of a header when it counts
/// a header list.
const HEADER_LIST_ENTRY_BYTES: usize = 32;

/// Server lifecycle result type carrying [`ServerError`].
pub type Result<T> = std::result::Result<T, ServerError>;

#[derive(Debug)]
/// Server lifecycle failure using the adapter's canonical error taxonomy.
///
/// Typed session causes retain their identity; raw facts and source chains are
/// trusted diagnostics. Protocol disclosure uses the server's client-safe projections.
pub struct ServerError {
    inner: Error,
}

impl ServerError {
    /// Creates `invalid_configuration` with a named field and a `config_field` fact.
    pub fn invalid_config(field: &'static str, reason: impl Into<String>) -> Self {
        Self::new(
            ErrorCode::InvalidConfiguration,
            "algeon_datafusion.server.config",
            format!("invalid server configuration: {field} {}", reason.into()),
        )
        .with_fact("config_field", field)
    }

    /// Creates a named-field configuration error while retaining the underlying cause.
    pub fn invalid_config_with_source(
        field: &'static str,
        reason: impl Into<String>,
        source: impl StdError + Send + Sync + 'static,
    ) -> Self {
        Self::invalid_config(field, reason).with_source(source)
    }

    /// Creates `invalid_configuration` for a configuration-wide validation failure.
    pub fn configuration(message: impl Into<String>) -> Self {
        Self::new(
            ErrorCode::InvalidConfiguration,
            "algeon_datafusion.server.config",
            format!("invalid server configuration: {}", message.into()),
        )
    }

    /// Creates a configuration-wide validation error while retaining the underlying cause.
    pub fn configuration_with_source(
        message: impl Into<String>,
        source: impl StdError + Send + Sync + 'static,
    ) -> Self {
        Self::new(
            ErrorCode::InvalidConfiguration,
            "algeon_datafusion.server.config",
            format!("invalid server configuration: {}", message.into()),
        )
        .with_source(source)
    }

    /// Creates an internal startup failure at `algeon_datafusion.server.startup`.
    pub fn startup(message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Internal, "algeon_datafusion.server.startup", message)
    }

    pub(crate) fn shutdown(reason: &'static str, message: impl Into<String>) -> Self {
        Self::new(ErrorCode::Internal, "algeon_datafusion.server.shutdown", message).with_fact("reason", reason)
    }

    pub(crate) fn shutdown_with_source(
        reason: &'static str,
        message: impl Into<String>,
        source: impl StdError + Send + Sync + 'static,
    ) -> Self {
        Self::shutdown(reason, message).with_source(source)
    }

    pub(crate) fn shutdown_from_shared_adapter_error(
        reason: &'static str,
        message: impl Into<String>,
        source: Arc<Error>,
    ) -> Self {
        Self {
            inner: Error::new(source.code(), "algeon_datafusion.server.shutdown", message)
                .with_fact("reason", reason)
                .with_source(source),
        }
    }

    pub(crate) fn builder_validation(reason: &'static str, message: impl Into<String>) -> Self {
        Self::new(ErrorCode::InvalidConfiguration, "algeon_datafusion.server.builder", message)
            .with_fact("reason", reason)
    }

    pub(crate) fn builder_conflict(
        reason: &'static str,
        field: &'static str,
        config_value: impl ToString,
        backend_value: impl ToString,
    ) -> Self {
        Self::builder_validation(
            reason,
            format!(
                "server config field `{field}` conflicts with injected backend: config={} backend={}",
                config_value.to_string(),
                backend_value.to_string()
            ),
        )
        .with_fact("config_field", field)
        .with_fact("config_value", config_value)
        .with_fact("backend_value", backend_value)
    }

    /// Wraps a session-construction failure while preserving typed adapter or native identity.
    ///
    /// DataFusion causes retain embedded Algeon identity when present; other sources
    /// produce an internal server-session error with the original cause attached.
    pub fn session(message: impl Into<String>, source: impl StdError + Send + Sync + 'static) -> Self {
        let message = message.into();
        let source: Box<dyn StdError + Send + Sync> = Box::new(source);
        let source = match source.downcast::<Error>() {
            Ok(adapter_error) => return Self { inner: adapter_error_with_message(message, *adapter_error) },
            Err(source) => source,
        };
        let source = match source.downcast::<QueryError>() {
            Ok(native_error) => {
                return Self { inner: Error::from_native("algeon_datafusion.server.session", message, *native_error) };
            },
            Err(source) => source,
        };
        let source = match source.downcast::<DataFusionError>() {
            Ok(datafusion_error) => {
                return Self { inner: server_error_from_datafusion_error(message, *datafusion_error) };
            },
            Err(source) => source,
        };
        Self {
            inner: Error::new(ErrorCode::Internal, "algeon_datafusion.server.session", message)
                .with_source(ServerSource(source)),
        }
    }

    /// Wraps a tonic transport failure as `server_transport_failure` with its original cause.
    pub fn transport(source: TonicTransportError) -> Self {
        Self::new(
            ErrorCode::ServerTransportFailure,
            "algeon_datafusion.server.transport",
            "Flight SQL transport failed",
        )
        .with_source(source)
    }

    pub(crate) fn transport_at_addr(addr: SocketAddr, source: TonicTransportError) -> Self {
        Self::new(
            ErrorCode::ServerTransportFailure,
            "algeon_datafusion.server.transport",
            format!("Flight SQL transport failed while serving {addr}"),
        )
        .with_fact("bind_addr", addr)
        .with_source(source)
    }

    /// The message carries the cause, because the exporter's log line is the
    /// only place the failure appears.
    pub(crate) fn metrics_export(message: &str, source: impl StdError + Send + Sync + 'static) -> Self {
        Self::new(
            ErrorCode::ServerTransportFailure,
            "algeon_datafusion.server.metrics_export",
            format!("{message}: {source}"),
        )
        .with_source(source)
    }

    fn new(code: ErrorCode, operation: &'static str, message: impl Into<String>) -> Self {
        Self { inner: Error::new(code, operation, message) }
    }

    #[must_use]
    pub(crate) fn with_fact(mut self, key: &'static str, value: impl ToString) -> Self {
        self.inner = self.inner.with_fact(key, value);
        self
    }

    #[must_use]
    fn with_source<E>(mut self, source: E) -> Self
    where E: StdError + Send + Sync + 'static {
        self.inner = self.inner.with_source(source);
        self
    }

    /// Returns the canonical adapter error code preserved or assigned at this boundary.
    pub fn code(&self) -> ErrorCode {
        self.inner.code()
    }

    /// Returns the error category derived from the canonical code.
    pub fn kind(&self) -> ErrorKind {
        self.inner.kind()
    }

    /// Returns the stability classification derived from the canonical code.
    ///
    /// Attempt retry policy requires the terminal report's recovery evidence.
    pub fn status(&self) -> ErrorStatus {
        self.inner.status()
    }

    /// Returns the dotted operation identifier attached to this failure.
    pub fn operation(&self) -> &'static str {
        self.inner.operation()
    }

    /// Borrows the trusted diagnostic message; protocol clients receive a separate safe projection.
    pub fn message(&self) -> &str {
        self.inner.message()
    }

    /// Borrows raw diagnostic facts, which may contain identifiers or other trusted context.
    pub fn facts(&self) -> &Facts {
        self.inner.facts()
    }

    /// Borrows a raw fact value by key, or returns `None` when the fact is absent.
    pub fn fact_value(&self, key: &str) -> Option<&str> {
        self.inner.fact_value(key)
    }

    /// Borrows the canonical adapter error underlying this server failure.
    pub fn as_adapter_error(&self) -> &Error {
        &self.inner
    }
}

fn adapter_error_with_message(message: String, source: Error) -> Error {
    with_message(&source, &message).with_source(source)
}

fn server_error_from_datafusion_error(message: String, source: DataFusionError) -> Error {
    if let Some(error) = source.find_algeon_error().map(|adapter_source| with_message(adapter_source, &message)) {
        return error.with_source(source);
    }
    let code = classify(&source, FailedStatement::Other);
    let datafusion_error = datafusion_error_variant(&source);
    Error::new(code, "algeon_datafusion.server.session", message)
        .with_log_safe_fact("datafusion_error", datafusion_error)
        .with_source(source)
}

/// `source`'s classification, facts, client detail and typed memory diagnostics
/// under a server message.
fn with_message(source: &Error, message: &str) -> Error {
    source.clone_with_message(message)
}

#[derive(Debug)]
struct ServerSource(Box<dyn StdError + Send + Sync>);

impl fmt::Display for ServerSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl StdError for ServerSource {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(self.0.as_ref())
    }
}

#[derive(Debug)]
struct StatusSourceDiagnostics {
    source_chain: Option<String>,
    root_cause: Option<String>,
}

impl fmt::Display for StatusSourceDiagnostics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.source_chain.as_deref().or(self.root_cause.as_deref()) {
            Some(message) => f.write_str(message),
            None => f.write_str("no source diagnostics"),
        }
    }
}

impl StdError for StatusSourceDiagnostics {}

impl fmt::Display for ServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "code={} kind={} status={} operation={} message={}",
            self.code(),
            self.kind(),
            self.status(),
            self.operation(),
            quote(self.message()),
        )?;
        let projection = self.facts().log_safe_projection();
        write!(f, " facts={{{}}}", projection.rendered().unwrap_or_default())?;
        if projection.truncated() {
            f.write_str(" error_facts_truncated=true")?;
        }
        Ok(())
    }
}

impl StdError for ServerError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.inner.source_error()
    }
}

pub fn datafusion_error_to_status_for_operation(
    error: DataFusionError,
    operation: &'static str,
    statement: FailedStatement,
) -> Status {
    if let Some(adapter_error) = error.find_algeon_error() {
        return adapter_error_to_status(adapter_error);
    }
    adapter_error_to_status(&Error::from_datafusion_error(error, operation, statement))
}

pub(super) fn datafusion_error_to_captured_error(
    error: &DataFusionError,
    operation: &'static str,
    statement: FailedStatement,
) -> CapturedError {
    if let Some(adapter_error) = error.find_algeon_error() {
        return CapturedError::from_adapter_error(adapter_error);
    }
    let message = client_datafusion_error_message(error);
    CapturedError::from_datafusion_error(error, &datafusion_failure(error, operation, statement), message)
}

pub(crate) fn adapter_error_to_status(error: &Error) -> Status {
    // Caller schema identifiers reach the wire status only: the logged client
    // message is the text without them, like `error_message`.
    let client = client_message(error);
    let (message, message_cut) = bounded_status_message(client.status_message());
    let diagnostics = ErrorLogDiagnostics::of_statement(error);
    // The message of a rejection can name what the caller wrote. Its code, its
    // operation and its log-safe facts identify it in the log, and
    // `GetQueryStats` has the text.
    let messages =
        (!message_can_quote_statement(error)).then(|| [error.message(), client.logged.as_str()].map(redact_uri_tokens));
    let log_messages = adapter_status_log_messages(messages.as_ref(), &diagnostics);
    // The logged `error_message` is owner-authored adapter text: foreign
    // DataFusion text enters it only through the bounded
    // `client_datafusion_error_message` constructor, and foreign source chains
    // only through the bounded `cause`/`source_path` diagnostics above.
    // Arbitrary foreign `Display` implementations can still spend memory
    // producing their own message; that cost cannot be bounded from outside.
    let log_facts = adapter_status_log_facts(error);
    macro_rules! log_status_conversion {
        ($level:expr) => {
            tracing::event!(
                $level,
                error_code = error.code().as_str(),
                error_kind = error.kind().as_str(),
                error_status = error.status().as_str(),
                error_operation = error.operation(),
                error_message = log_messages.error_message,
                error_cause = log_messages.cause,
                error_source_path = diagnostics.source_path(),
                error_diagnostics_truncated = log_messages.diagnostics_truncated,
                client_message = log_messages.client_message,
                error_facts = log_facts.rendered.as_deref(),
                error_facts_truncated = log_facts.truncated,
                "converted adapter error to Flight SQL status"
            )
        };
    }
    match adapter_status_log_level(error.code()) {
        AdapterStatusLogLevel::Info => log_status_conversion!(tracing::Level::INFO),
        AdapterStatusLogLevel::Warn => log_status_conversion!(tracing::Level::WARN),
        AdapterStatusLogLevel::Error => log_status_conversion!(tracing::Level::ERROR),
    }
    let status = match error.code() {
        ErrorCode::AlgorithmDidNotConverge => Status::failed_precondition(message),
        ErrorCode::QueryTimeout => Status::deadline_exceeded(message),
        ErrorCode::SourceChanged => Status::aborted(message),
        _ => match error.kind() {
            ErrorKind::Cancelled => Status::cancelled(message),
            ErrorKind::NotFound => Status::not_found(message),
            ErrorKind::PermissionDenied => Status::permission_denied(message),
            ErrorKind::Unauthenticated => Status::unauthenticated(message),
            ErrorKind::InvalidInput | ErrorKind::Planning => Status::invalid_argument(message),
            ErrorKind::Unsupported => Status::unimplemented(message),
            ErrorKind::ResourceExhausted => Status::resource_exhausted(message),
            ErrorKind::Execution
            | ErrorKind::DependencyFailure
            | ErrorKind::InvariantViolation
            | ErrorKind::Internal => Status::internal(message),
        },
    };
    status_with_error_metadata(status, error, message_cut)
}

/// `message` and whether it was cut to [`MAX_CLIENT_STATUS_MESSAGE_BYTES`]. The
/// middle goes: a long caller name stands between the sentence that says what
/// is wrong and the one that says what to do.
fn bounded_status_message(message: String) -> (String, bool) {
    const MARKER: &str = "...";
    if status_message_wire_bytes(&message) <= MAX_CLIENT_STATUS_MESSAGE_BYTES {
        return (message, false);
    }
    let half = (MAX_CLIENT_STATUS_MESSAGE_BYTES - MARKER.len()) / 2;
    let mut left = half;
    let start: String = message.chars().take_while(|character| fits(&mut left, *character)).collect();
    let mut left = half;
    let end: String = message.chars().rev().take_while(|character| fits(&mut left, *character)).collect();
    (format!("{start}{MARKER}{}", end.chars().rev().collect::<String>()), true)
}

/// Takes the wire bytes of `character` from `left`, or returns false.
fn fits(left: &mut usize, character: char) -> bool {
    let remaining = left.checked_sub(status_character_wire_bytes(character));
    *left = remaining.unwrap_or(*left);
    remaining.is_some()
}

fn status_message_wire_bytes(message: &str) -> usize {
    message.chars().map(status_character_wire_bytes).sum()
}

/// Bytes of `character` in the `grpc-message` header, whose encoder escapes
/// these characters and every byte outside printable ASCII.
fn status_character_wire_bytes(character: char) -> usize {
    match character {
        '"' | '#' | '%' | '<' | '>' | '`' | '?' | '{' | '}' => 3,
        '!'..='~' => 1,
        _ => 3 * character.len_utf8(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdapterStatusLogLevel {
    Info,
    Warn,
    Error,
}

/// Level of the statement terminal line for a status, read from its
/// `x-algeon-error-code` so the line matches the conversion event of the same
/// error. A status without a known code logs at WARN.
pub(super) fn statement_status_log_level(error_code: Option<&str>) -> tracing::Level {
    let code = error_code.and_then(|code| ErrorCode::ALL.iter().copied().find(|candidate| candidate.as_str() == code));
    match code.map(adapter_status_log_level) {
        Some(AdapterStatusLogLevel::Info) => tracing::Level::INFO,
        Some(AdapterStatusLogLevel::Error) => tracing::Level::ERROR,
        Some(AdapterStatusLogLevel::Warn) | None => tracing::Level::WARN,
    }
}

/// Level of a failure's log events. A persistent failure is an escalation
/// signal (`ErrorStatus::Persistent`: stop retrying and escalate), so it logs
/// at ERROR whatever its kind; otherwise the kind decides.
fn adapter_status_log_level(code: ErrorCode) -> AdapterStatusLogLevel {
    if code.status() == ErrorStatus::Persistent {
        return AdapterStatusLogLevel::Error;
    }
    match code.kind() {
        ErrorKind::Cancelled
        | ErrorKind::NotFound
        | ErrorKind::PermissionDenied
        | ErrorKind::Unauthenticated
        | ErrorKind::Planning
        | ErrorKind::InvalidInput
        | ErrorKind::Unsupported => AdapterStatusLogLevel::Info,
        ErrorKind::ResourceExhausted | ErrorKind::DependencyFailure => AdapterStatusLogLevel::Warn,
        ErrorKind::Execution | ErrorKind::InvariantViolation | ErrorKind::Internal => AdapterStatusLogLevel::Error,
    }
}

#[derive(Debug, PartialEq, Eq)]
struct AdapterStatusLogMessages<'a> {
    error_message: Option<&'a str>,
    cause: Option<&'a str>,
    diagnostics_truncated: Option<bool>,
    client_message: Option<&'a str>,
}

#[derive(Debug, PartialEq, Eq)]
struct AdapterStatusLogFacts {
    rendered: Option<String>,
    truncated: Option<bool>,
}

fn adapter_status_log_facts(error: &Error) -> AdapterStatusLogFacts {
    let projection = error.facts().log_safe_projection();
    AdapterStatusLogFacts { rendered: projection.rendered(), truncated: projection.truncated().then_some(true) }
}

fn adapter_status_log_messages<'a>(
    messages: Option<&'a [String; 2]>,
    diagnostics: &'a ErrorLogDiagnostics,
) -> AdapterStatusLogMessages<'a> {
    let error_message = messages.map(|[error, _]| error.as_str());
    AdapterStatusLogMessages {
        error_message,
        cause: diagnostics.cause().filter(|cause| error_message != Some(*cause)),
        diagnostics_truncated: diagnostics.truncated().then_some(true),
        client_message: messages.map(|[_, client]| client.as_str()).filter(|client| error_message != Some(*client)),
    }
}

pub(super) fn status_source_diagnostics(status: &Status) -> (Option<String>, Option<String>) {
    let Some(source) = StdError::source(status) else {
        return (None, None);
    };
    if let Some(diagnostics) = source.downcast_ref::<StatusSourceDiagnostics>() {
        return (diagnostics.source_chain.clone(), diagnostics.root_cause.clone());
    }
    let diagnostics = ErrorSourceDiagnostics::from_error(source);
    (diagnostics.chain().map(str::to_string), diagnostics.root_cause().map(str::to_string))
}

/// Client wire contract for Flight error metadata.
///
/// Stable identity (`error-code`, `error-kind`, `error-status`,
/// `error-operation`) is always present and never truncated. Client-detail
/// facts use an explicit per-key allowlist below: values must be transmittable
/// ASCII metadata and are capped at
/// [`MAX_CLIENT_FACT_METADATA_VALUE_BYTES`] with a `...` marker. Values that
/// cannot cross the wire (non-ASCII schema details and control characters) and
/// values past [`MAX_CLIENT_STATUS_BYTES`] are omitted.
/// [`OMITTED_FACTS_METADATA_KEY`] lists the keys of all of them. The detail, the
/// subject and the remedy are absent for an error of a masked kind.
fn status_with_error_metadata(mut status: Status, error: &Error, message_cut: bool) -> Status {
    let message_bytes = status_message_wire_bytes(status.message());
    let mut wire = ClientMetadata {
        metadata: status.metadata_mut(),
        remaining: MAX_CLIENT_STATUS_BYTES.saturating_sub(message_bytes),
        omitted: Vec::new(),
    };
    for (metadata_key, fact_key, value) in [
        (ERROR_CODE_METADATA_KEY, "error_code", error.code().as_str()),
        (ERROR_KIND_METADATA_KEY, "error_kind", error.kind().as_str()),
        (ERROR_STATUS_METADATA_KEY, "error_status", error.status().as_str()),
        (ERROR_OPERATION_METADATA_KEY, "error_operation", error.operation()),
    ] {
        wire.insert(metadata_key, fact_key, Some(value));
    }
    // The facts that decide what the caller does next come first, so a status
    // near its bound keeps them.
    for (metadata_key, key) in [
        (REASON_METADATA_KEY, "reason"),
        (FUNCTION_NAME_METADATA_KEY, "function_name"),
        (RELATION_ROLE_METADATA_KEY, "relation_role"),
        (ARGUMENT_METADATA_KEY, "argument"),
    ] {
        wire.insert(metadata_key, key, error.rejection_fact(key).as_deref());
    }
    let actionable = client_actionable_kind(error);
    if actionable {
        for (metadata_key, key) in [
            (REMEDY_CODE_METADATA_KEY, "remedy_code"),
            (REMEDY_KIND_METADATA_KEY, "remedy_kind"),
            (REMEDY_METADATA_KEY, "remedy"),
        ] {
            wire.insert(metadata_key, key, error.remedy_fact(key));
        }
    }
    let detail = error.visible_client_detail();
    for (metadata_key, detail_key) in [
        (UNSUPPORTED_COLUMN_METADATA_KEY, "unsupported_column"),
        (UNSUPPORTED_COLUMN_TYPE_METADATA_KEY, "unsupported_column_type"),
        (UNSUPPORTED_COLUMN_ROLE_METADATA_KEY, "unsupported_column_role"),
        (FIELD_METADATA_KEY, "field"),
        (ACTUAL_TYPE_METADATA_KEY, "actual_type"),
        (EXPECTED_TYPES_METADATA_KEY, "expected_types"),
        (PRECISION_LOSS_POSSIBLE_METADATA_KEY, "precision_loss_possible"),
        (COLUMN_METADATA_KEY, "column"),
    ] {
        wire.insert(metadata_key, detail_key, detail.and_then(|detail| detail.value(detail_key)).as_deref());
    }
    if actionable {
        if detail.is_some() {
            wire.insert_fact(EXPECTED_TYPE_METADATA_KEY, error, "expected_type");
        }
        wire.insert_fact(BLOCKING_KIND_METADATA_KEY, error, "blocking_kind");
        let blocking = error.blocking();
        wire.insert(BLOCKING_SUBJECT_METADATA_KEY, "blocking_subject", blocking.as_ref().map(Blocking::text));
    }
    for (metadata_key, key) in [
        (PREDICATE_ROLE_METADATA_KEY, "predicate_role"),
        (RULE_METADATA_KEY, "rule"),
        (REQUIRED_OPTION_METADATA_KEY, "required_option"),
    ] {
        wire.insert_fact(metadata_key, error, key);
    }
    if actionable {
        wire.insert_fact(NATIVE_MESSAGE_METADATA_KEY, error, "native_message");
    }
    for (metadata_key, key) in [
        (ALGORITHM_METADATA_KEY, "algorithm"),
        (ITERATIONS_METADATA_KEY, "iterations"),
        (MAX_ITERATIONS_METADATA_KEY, "max_iterations"),
        (TOLERANCE_METADATA_KEY, "tolerance"),
    ] {
        wire.insert_fact(metadata_key, error, key);
    }
    if error.kind() == ErrorKind::ResourceExhausted {
        wire.insert_fact(NATIVE_OPERATION_METADATA_KEY, error, "native_operation");
        wire.insert_fact(BUDGET_OPERATION_METADATA_KEY, error, "budget_operation");
        // Byte counts come directly from typed `MemoryDiagnostics`, so native
        // numbers are formatted once at the wire boundary and never re-parsed.
        if let Some(memory) = error.memory_diagnostics() {
            for (metadata_key, fact_key, value) in [
                (
                    REQUESTED_ALLOCATION_BYTES_METADATA_KEY,
                    "requested_allocation_bytes",
                    memory.requested_allocation_bytes,
                ),
                (BUDGET_BYTES_METADATA_KEY, "budget_bytes", memory.budget_bytes),
                (BUDGET_CURRENT_BYTES_METADATA_KEY, "budget_current_bytes", memory.budget_current_bytes),
                (BUDGET_PEAK_BYTES_METADATA_KEY, "budget_peak_bytes", memory.budget_peak_bytes),
            ] {
                wire.insert(metadata_key, fact_key, value.map(|bytes| bytes.to_string()).as_deref());
            }
        }
    }
    let mut omitted = wire.omitted;
    if message_cut {
        omitted.push("message");
    }
    if !omitted.is_empty()
        && let Ok(marker) = MetadataValue::try_from(omitted.join(","))
    {
        status.metadata_mut().insert(OMITTED_FACTS_METADATA_KEY, marker);
    }
    let diagnostics = ErrorSourceDiagnostics::from_source(error.source_error());
    if diagnostics.chain().is_some() || diagnostics.root_cause().is_some() {
        status.set_source(Arc::new(StatusSourceDiagnostics {
            source_chain: diagnostics.chain().map(str::to_string),
            root_cause: diagnostics.root_cause().map(str::to_string),
        }));
    }
    status
}

/// The error metadata of one status, up to [`MAX_CLIENT_STATUS_BYTES`].
struct ClientMetadata<'a> {
    metadata: &'a mut MetadataMap,
    remaining: usize,
    omitted: Vec<&'static str>,
}

impl ClientMetadata<'_> {
    fn insert_fact(&mut self, metadata_key: &'static str, error: &Error, fact_key: &'static str) {
        self.insert(metadata_key, fact_key, error.fact_value(fact_key));
    }

    fn insert(&mut self, metadata_key: &'static str, fact_key: &'static str, value: Option<&str>) {
        let Some(value) = value else {
            return;
        };
        if !value.is_ascii() || value.contains(breaks_line) {
            self.omitted.push(fact_key);
            return;
        }
        let (value, cut) = truncate_metadata_value(value, MAX_CLIENT_FACT_METADATA_VALUE_BYTES);
        let entry_bytes = metadata_key.len() + value.len() + HEADER_LIST_ENTRY_BYTES;
        let wire_value = MetadataValue::try_from(value.as_str()).ok().zip(self.remaining.checked_sub(entry_bytes));
        if cut || wire_value.is_none() {
            self.omitted.push(fact_key);
        }
        if let Some((value, remaining)) = wire_value {
            self.metadata.insert(metadata_key, value);
            self.remaining = remaining;
        }
    }
}

fn truncate_metadata_value(value: &str, max_bytes: usize) -> (String, bool) {
    if value.len() <= max_bytes {
        return (value.to_string(), false);
    }
    const MARKER: &str = "...";
    if max_bytes <= MARKER.len() {
        return (MARKER[..max_bytes].to_string(), true);
    }
    let mut end = max_bytes - MARKER.len();
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    (format!("{}{MARKER}", &value[..end]), true)
}

#[cfg(test)]
mod tests;
