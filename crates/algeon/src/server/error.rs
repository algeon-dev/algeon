use std::{error::Error as StdError, fmt, net::SocketAddr, sync::Arc};

use datafusion::common::DataFusionError;
use query_planning::error::{QueryError, quote, redact_uri_tokens};
use tonic::{
    Status,
    metadata::{MetadataMap, MetadataValue},
    transport::Error as TonicTransportError,
};

use crate::{
    report::Blocking,
    server::{
        adapter_error::{
            DataFusionErrorExt, Error, ErrorCode, ErrorKind, ErrorLogDiagnostics, ErrorSourceDiagnostics, ErrorStatus,
            Facts, FailedStatement, breaks_line, classify,
            client::{
                client_actionable_kind, client_datafusion_error_message, client_message, datafusion_error_variant,
                datafusion_failure,
            },
            message_can_quote_statement,
        },
        observability::CapturedError,
    },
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
mod tests {
    use std::{
        collections::BTreeMap,
        error::Error as StdError,
        fmt,
        io::Write,
        sync::{Arc, Mutex},
    };

    use arrow::{
        datatypes::{DataType, Field, Schema},
        error::ArrowError,
        record_batch::RecordBatch,
    };
    use cudf::testing::error::new_with_for_test;
    use datafusion::{
        common::{Column, DFSchema, Diagnostic, SchemaError},
        datasource::{memory::MemorySourceConfig, source::DataSourceExec},
        object_store::Error as ObjectStoreError,
        physical_expr::{
            PhysicalExpr,
            expressions::{CastExpr, col},
        },
        physical_plan::{ExecutionPlan, empty::EmptyExec, projection::ProjectionExec},
        prelude::SessionContext,
        sql::sqlparser::parser::ParserError,
    };
    use query_planning::error::{MemoryFailure, MemoryUsage, QueryErrorCode};
    use query_runtime::native_error::cudf_query_error;
    use tonic::{Code, metadata::KeyAndValueRef};
    use tracing::subscriber::with_default;

    use super::*;
    use crate::{
        capability::CapabilityReason,
        error::{
            ClientDetail, QueryFailure,
            client::{MASKED_INTERNAL_ERROR_MESSAGE, MAX_CLIENT_DATAFUSION_MESSAGE_BYTES, client_failure},
        },
        gpu_coverage::{CAST_TO_DOUBLE, rejection_remedies},
        gpu_functions::{GpuCallProblem, dense_relation_errors::DenseRelationErrorContext},
        native::{ParquetReadStrategyConfig, lower_physical_plan_to_native},
        planner::{FinalPlanDisposition, native},
        report::{GpuCandidate, NotSupportedDetail, PlanningReport, UnsupportedColumnDetail},
    };

    const TEST_OPERATION: &str = "algeon_datafusion.server.flight.test.create_logical_plan";

    #[derive(Clone, Default)]
    struct LogBuffer(Arc<Mutex<Vec<u8>>>);

    impl Write for LogBuffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().expect("log buffer lock").extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn with_captured_logs<T>(run: impl FnOnce() -> T) -> (T, String) {
        let buffer = LogBuffer::default();
        let writer = buffer.clone();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_target(false)
            .with_writer(move || writer.clone())
            .finish();
        let value = with_default(subscriber, run);
        let output = String::from_utf8(buffer.0.lock().expect("log buffer lock").clone()).expect("UTF-8 logs");
        (value, output)
    }

    #[derive(Debug)]
    struct TestSourceError {
        message: &'static str,
        source: Option<Box<dyn StdError + Send + Sync>>,
    }

    impl TestSourceError {
        fn leaf(message: &'static str) -> Self {
            Self { message, source: None }
        }

        fn with_source(message: &'static str, source: impl StdError + Send + Sync + 'static) -> Self {
            Self { message, source: Some(Box::new(source)) }
        }
    }

    impl fmt::Display for TestSourceError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.message)
        }
    }

    impl StdError for TestSourceError {
        fn source(&self) -> Option<&(dyn StdError + 'static)> {
            self.source.as_deref().map(|source| source as &(dyn StdError + 'static))
        }
    }

    #[test]
    fn sql_parser_message_uses_display_context_and_deduplicated_source_diagnostics() {
        let parser = ParserError::ParserError("Expected: an SQL statement, found: quit at Line: 1, Column: 1".into());
        let parser_display = parser.to_string();
        let datafusion_error = DataFusionError::SQL(Box::new(parser), None);

        let adapter = Error::from_datafusion_error(datafusion_error, TEST_OPERATION, FailedStatement::Other);

        assert_eq!(adapter.message(), "the statement is not valid SQL");
        let client = client_message(&adapter).status_message();
        assert_eq!(client, format!("invalid SQL statement: {parser_display}"));
        assert!(!client.contains("ParserError("), "{client}");
        assert!(matches!(
            adapter.source_error().and_then(|source| source.downcast_ref::<DataFusionError>()),
            Some(DataFusionError::SQL(_, _))
        ));

        let diagnostics = ErrorSourceDiagnostics::from_source(adapter.source_error());
        assert_eq!(diagnostics.chain(), Some(parser_display.as_str()));
        assert_eq!(diagnostics.root_cause(), Some(parser_display.as_str()));
        assert_eq!(diagnostics.root_cause_when_distinct(), None);
        assert_eq!(diagnostics.chain().unwrap().matches(&parser_display).count(), 1);
        assert!(!diagnostics.chain().unwrap().contains("ParserError("));

        let log_diagnostics = ErrorLogDiagnostics::from_error(&adapter);
        let messages = [adapter.message(), adapter.message()].map(str::to_string);
        let log_messages = adapter_status_log_messages(Some(&messages), &log_diagnostics);
        assert_eq!(log_messages.cause, None, "parser text echoes SQL tokens and stays out of the log");
        assert_eq!(log_messages.diagnostics_truncated, None);
        assert_eq!(log_messages.client_message, None);

        let status = adapter_error_to_status(&adapter);
        assert_eq!(status.code(), Code::InvalidArgument);
        assert_eq!(status.message(), format!("invalid SQL statement: {parser_display}"));
        assert!(!status.message().contains("ParserError("));
        assert_error_metadata(&status, "sql_parse", "invalid_input", "permanent");
        assert_eq!(status_source_diagnostics(&status), (Some(parser_display.clone()), Some(parser_display)));
    }

    #[test]
    fn boundary_log_omits_source_and_client_messages_equal_to_error_message() {
        let error = Error::new(ErrorCode::InvalidRequest, TEST_OPERATION, "same human message")
            .with_source(TestSourceError::leaf("same human message"));
        let diagnostics = ErrorLogDiagnostics::from_error(&error);

        let messages = [error.message(), error.message()].map(str::to_string);
        assert_eq!(
            adapter_status_log_messages(Some(&messages), &diagnostics),
            AdapterStatusLogMessages {
                error_message: Some(error.message()),
                cause: None,
                diagnostics_truncated: None,
                client_message: None,
            }
        );
    }

    #[test]
    fn boundary_log_uses_safe_fact_projection_and_truncation_marker() {
        let error = Error::new(ErrorCode::Internal, TEST_OPERATION, "fact projection")
            .with_log_safe_fact("classification", "native\nhttps://user:secret@example.test/private")
            .with_log_safe_fact("long", "x".repeat(300))
            .with_fact("literal", "customer-secret")
            .with_fact("path", "/private/customer.parquet");

        let log_facts = adapter_status_log_facts(&error);
        let rendered = log_facts.rendered.expect("safe facts should be logged");
        assert!(rendered.contains("classification=native <redacted-uri>"), "{rendered}");
        assert!(rendered.contains("long="), "{rendered}");
        assert!(!rendered.contains("customer-secret"), "{rendered}");
        assert!(!rendered.contains("/private/customer.parquet"), "{rendered}");
        assert_eq!(log_facts.truncated, Some(true));
    }

    #[test]
    fn retained_adapter_facts_use_the_same_safe_projection() {
        let error = Error::new(ErrorCode::Internal, TEST_OPERATION, "retained fact projection")
            .with_log_safe_fact("classification", "runtime\nerror")
            .with_log_safe_fact("long", "x".repeat(300))
            .with_fact("literal", "customer-secret")
            .with_fact("value", "private-value")
            .with_fact("path", "/private/customer.parquet")
            .with_fact("config_value", "private-config")
            .with_fact("native_message", "private-native-message")
            .with_fact("cudf_message", "private-cudf-message");

        let captured = CapturedError::from_adapter_error(&error);

        assert!(captured.facts.contains(&("classification".to_string(), "runtime error".to_string())));
        assert!(captured.facts.contains(&("error_facts_truncated".to_string(), "true".to_string())));
        for hidden_key in ["literal", "value", "path", "config_value", "native_message", "cudf_message"] {
            assert!(captured.facts.iter().all(|(key, _)| key != hidden_key), "retained unsafe fact {hidden_key}");
        }
    }

    #[test]
    fn server_error_display_uses_the_same_safe_fact_projection() {
        let error = ServerError {
            inner: Error::new(ErrorCode::Internal, TEST_OPERATION, "server display projection")
                .with_log_safe_fact("classification", "runtime\nhttps://user:secret@example.test/private")
                .with_log_safe_fact("long", "x".repeat(300))
                .with_fact("literal", "customer-secret")
                .with_fact("config_value", "private-config"),
        };

        let rendered = error.to_string();
        assert!(rendered.contains("classification=runtime <redacted-uri>"), "{rendered}");
        assert!(rendered.contains("error_facts_truncated=true"), "{rendered}");
        assert!(!rendered.contains("customer-secret"), "{rendered}");
        assert!(!rendered.contains("private-config"), "{rendered}");
        assert!(!rendered.contains("user:secret"), "{rendered}");
    }

    #[test]
    fn credential_key_variants_are_redacted_across_all_projection_sinks() {
        let make_error = || {
            Error::new(ErrorCode::Internal, TEST_OPERATION, "credential projection")
                .with_log_safe_fact("client", "CLIENT-SECRET=client-value-secret")
                .with_log_safe_fact("refresh", "Refresh.Token:refresh-value-secret")
                .with_log_safe_fact("aws", "AWS_SECRET_ACCESS_KEY=aws-value-secret")
        };

        let facts_debug = format!("{:?}", make_error().facts());
        let boundary = adapter_status_log_facts(&make_error()).rendered.expect("safe facts should render");
        let retained = format!("{:?}", CapturedError::from_adapter_error(&make_error()).facts);
        let display = ServerError { inner: make_error() }.to_string();
        for sink in [&facts_debug, &boundary, &retained, &display] {
            assert_eq!(sink.matches("<redacted-credential>").count(), 3, "{sink}");
            for secret in ["client-value-secret", "refresh-value-secret", "aws-value-secret"] {
                assert!(!sink.contains(secret), "{sink}");
            }
        }
    }

    #[test]
    fn server_error_debug_omits_native_and_cudf_source_payloads_but_keeps_typed_access() {
        let native = QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.test.server_debug_source",
            "server-native-source-message-secret",
        )
        .with_fact("literal", "server-native-source-fact-secret");
        let native_error = ServerError {
            inner: Error::from_native("algeon_datafusion.test.server_debug_source", "native server wrapper", native),
        };
        let native_source = native_error
            .source()
            .and_then(|source| source.downcast_ref::<QueryError>())
            .expect("native source must remain typed");
        assert_eq!(native_source.fact_value("literal"), Some("server-native-source-fact-secret"));
        let native_debug = format!("{native_error:?}");
        assert!(native_debug.contains("<source omitted>"), "{native_debug}");
        assert!(!native_debug.contains("server-native-source-message-secret"), "{native_debug}");
        assert!(!native_debug.contains("server-native-source-fact-secret"), "{native_debug}");

        let cudf = new_with_for_test(
            cudf::ErrorCode::ForeignInvalidArgument,
            "cudf.test.server_debug_source",
            "server-cudf-source-detail-secret refresh_token=cudf-refresh-secret",
        );
        let cudf_error = ServerError {
            inner: Error::from_cudf("algeon_datafusion.test.server_debug_source", "cudf server wrapper", cudf),
        };
        let cudf_source = cudf_error
            .source()
            .and_then(|source| source.downcast_ref::<cudf::Error>())
            .expect("cuDF source must remain typed");
        assert_eq!(cudf_source.message(), "server-cudf-source-detail-secret refresh_token=cudf-refresh-secret");
        let cudf_debug = format!("{cudf_error:?}");
        assert!(cudf_debug.contains("<source omitted>"), "{cudf_debug}");
        assert!(!cudf_debug.contains("server-cudf-source-detail-secret"), "{cudf_debug}");
        assert!(!cudf_debug.contains("cudf-refresh-secret"), "{cudf_debug}");
    }

    #[test]
    fn log_safe_facts_do_not_widen_flight_metadata() {
        let status = adapter_error_to_status(
            &Error::new(ErrorCode::InvalidRequest, TEST_OPERATION, "invalid request")
                .with_log_safe_fact("log_classification", "request_shape")
                .with_client_detail(ClientDetail::UnsupportedColumn {
                    name: "countDetail".to_string(),
                    data_type: "Int64".to_string(),
                    role: "projected",
                }),
        );

        assert_metadata_value(&status, UNSUPPORTED_COLUMN_METADATA_KEY, "countDetail");
        assert!(status.metadata().get("x-algeon-log-classification").is_none());
        assert!(status.metadata().get("log_classification").is_none());
    }

    #[test]
    fn adapter_kind_to_flight_code_contract_matches_consumer_documentation() {
        // This match is an independent statement of the mapping contract, not
        // a call into `adapter_error_to_status`: it must keep failing the same
        // way production code would if the two ever diverge. Because the
        // server now shares the adapter crate, this match is exhaustive and a
        // new kind fails compilation until its Flight mapping is declared.
        fn expected_flight_code(code: ErrorCode) -> Code {
            match code {
                ErrorCode::AlgorithmDidNotConverge => return Code::FailedPrecondition,
                ErrorCode::QueryTimeout => return Code::DeadlineExceeded,
                ErrorCode::SourceChanged => return Code::Aborted,
                _ => {},
            }
            match code.kind() {
                ErrorKind::Cancelled => Code::Cancelled,
                ErrorKind::NotFound => Code::NotFound,
                ErrorKind::PermissionDenied => Code::PermissionDenied,
                ErrorKind::Unauthenticated => Code::Unauthenticated,
                ErrorKind::InvalidInput | ErrorKind::Planning => Code::InvalidArgument,
                ErrorKind::Unsupported => Code::Unimplemented,
                ErrorKind::ResourceExhausted => Code::ResourceExhausted,
                ErrorKind::Execution
                | ErrorKind::DependencyFailure
                | ErrorKind::InvariantViolation
                | ErrorKind::Internal => Code::Internal,
            }
        }

        for &error_code in ErrorCode::ALL {
            let error = Error::new(error_code, TEST_OPERATION, "Flight mapping contract");
            let status = adapter_error_to_status(&error);

            assert_eq!(
                status.code(),
                expected_flight_code(error_code),
                "unexpected Flight status code for {error_code}"
            );

            let metadata = status.metadata();
            let get = |key: &'static str| {
                metadata
                    .get(key)
                    .unwrap_or_else(|| panic!("{error_code}: {key} trailer metadata must be present"))
                    .to_str()
                    .unwrap_or_else(|_| panic!("{error_code}: {key} trailer metadata must be ASCII"))
            };
            assert_eq!(
                get(ERROR_CODE_METADATA_KEY),
                error_code.as_str(),
                "unexpected {ERROR_CODE_METADATA_KEY} for {error_code}"
            );
            assert_eq!(
                get(ERROR_KIND_METADATA_KEY),
                error_code.kind().as_str(),
                "unexpected {ERROR_KIND_METADATA_KEY} for {error_code}"
            );
            assert_eq!(
                get(ERROR_STATUS_METADATA_KEY),
                error_code.status().as_str(),
                "unexpected {ERROR_STATUS_METADATA_KEY} for {error_code}"
            );
            assert!(
                !get(ERROR_OPERATION_METADATA_KEY).is_empty(),
                "{error_code}: {ERROR_OPERATION_METADATA_KEY} trailer metadata must be non-empty"
            );
        }
    }

    #[test]
    fn algorithm_nonconvergence_is_actionable_and_projects_allowlisted_metadata() {
        let error = Error::new(
            ErrorCode::AlgorithmDidNotConverge,
            "algeon_datafusion.cugraph.eigenvector_centrality",
            "native graph algorithm failed",
        )
        .with_fact("algorithm", "eigenvector_centrality")
        .with_fact("iterations", "200")
        .with_fact("max_iterations", "200")
        .with_fact("tolerance", "0.00000001")
        .with_fact("native_secret", "must-not-cross-flight-boundary");

        let status = adapter_error_to_status(&error);

        assert_eq!(status.code(), Code::FailedPrecondition);
        assert_eq!(
            status.message(),
            "eigenvector_centrality did not converge after 200 iterations (max_iterations=200, tolerance=0.00000001); change the convergence parameters"
        );
        assert_metadata_value(&status, ALGORITHM_METADATA_KEY, "eigenvector_centrality");
        assert_metadata_value(&status, ITERATIONS_METADATA_KEY, "200");
        assert_metadata_value(&status, MAX_ITERATIONS_METADATA_KEY, "200");
        assert_metadata_value(&status, TOLERANCE_METADATA_KEY, "0.00000001");
        assert!(status.metadata().get("x-algeon-native-secret").is_none());
    }

    #[test]
    fn algorithm_nonconvergence_names_the_native_remedy() {
        for (algorithm, remedy) in [
            (
                "katz_centrality",
                "lower alpha below 1/lambda_max, the reciprocal of the largest eigenvalue of the adjacency matrix, or raise max_iterations",
            ),
            ("hits", "raise max_iterations or tolerance"),
        ] {
            let error = Error::new(
                ErrorCode::AlgorithmDidNotConverge,
                "algeon_datafusion.cugraph_sql.execute_gpu",
                "native cuGraph SQL GPU-resident query execution failed",
            )
            .with_fact("algorithm", algorithm)
            .with_fact("iterations", "100")
            .with_fact("max_iterations", "100")
            .with_fact("tolerance", "0.00001")
            .with_fact("remedy", remedy);

            let status = adapter_error_to_status(&error);

            assert_eq!(status.code(), Code::FailedPrecondition, "{algorithm}");
            assert_eq!(
                status.message(),
                format!(
                    "{algorithm} did not converge after 100 iterations (max_iterations=100, tolerance=0.00001); {remedy}"
                )
            );
            assert_metadata_value(&status, ALGORITHM_METADATA_KEY, algorithm);
            assert_metadata_value(&status, MAX_ITERATIONS_METADATA_KEY, "100");
        }
    }

    #[test]
    fn field_not_found_becomes_invalid_input_with_client_message() {
        let error = DataFusionError::SchemaError(
            Box::new(SchemaError::FieldNotFound {
                field: Box::new(Column::from_name("missing")),
                valid_fields: vec![Column::from_name("present")],
            }),
            Box::new(None),
        );

        let status = datafusion_error_to_status_for_operation(error, TEST_OPERATION, FailedStatement::Other);

        assert_eq!(status.code(), Code::InvalidArgument);
        assert_error_metadata(&status, "field_not_found", "invalid_input", "permanent");
        assert!(status.message().contains("No field named missing"));
        assert!(status.message().contains("Valid fields are present"));
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn ambiguous_schema_reference_remains_planning() {
        let error = DataFusionError::SchemaError(
            Box::new(SchemaError::AmbiguousReference { field: Box::new(Column::from_name("id")) }),
            Box::new(None),
        );

        let status = datafusion_error_to_status_for_operation(error, TEST_OPERATION, FailedStatement::Other);

        assert_eq!(status.code(), Code::InvalidArgument);
        assert_error_metadata(&status, "datafusion_planning", "planning", "permanent");
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn datafusion_plan_classification_is_variant_based_not_message_based() {
        for message in [
            "optimizer rule was not found in registry",
            "table 'does_not_exist' not found",
            "table function 'cugraph_bfs' not found",
        ] {
            let status = datafusion_error_to_status_for_operation(
                DataFusionError::Plan(message.to_string()),
                TEST_OPERATION,
                FailedStatement::Other,
            );

            assert_eq!(status.code(), Code::InvalidArgument, "{message}");
            assert_error_metadata(&status, "datafusion_planning", "planning", "permanent");
            assert_eq!(status.message(), message);
            assert!(!status.message().contains("ALGEON_SERVER_CUGRAPH_ENABLED"));
        }
    }

    #[test]
    fn diagnostic_wrapped_plan_errors_remain_generic_planning_without_message_parsing() {
        for message in [
            "table p39_missing_table was not found",
            "function p39_missing_function does not exist",
            "column p39_value must appear in GROUP BY",
        ] {
            let error = DataFusionError::Diagnostic(
                Box::new(Diagnostic::new_error("synthetic planning diagnostic", None)),
                Box::new(DataFusionError::Plan(message.to_string())),
            );
            let status = datafusion_error_to_status_for_operation(error, TEST_OPERATION, FailedStatement::Other);

            assert_eq!(status.code(), Code::InvalidArgument, "{message}");
            assert_error_metadata(&status, "datafusion_planning", "planning", "permanent");
        }
    }

    #[tokio::test]
    async fn session_context_missing_table_remains_generic_planning_without_a_typed_relation_error() {
        let context = SessionContext::new();
        let error = context
            .sql("SELECT * FROM p39_missing_table")
            .await
            .expect_err("an unregistered relation must fail planning");

        let status = datafusion_error_to_status_for_operation(error, TEST_OPERATION, FailedStatement::Other);

        assert_eq!(status.code(), Code::InvalidArgument);
        assert_error_metadata(&status, "datafusion_planning", "planning", "permanent");
    }

    #[test]
    fn datafusion_execution_classification_is_variant_based_not_message_based() {
        for message in [
            "Table 'does_not_exist' doesn't exist.",
            "Parquet error reading /var/lib/algeon/secret/customers.parquet: invalid magic bytes",
        ] {
            let status = datafusion_error_to_status_for_operation(
                DataFusionError::Execution(message.to_string()),
                TEST_OPERATION,
                FailedStatement::Other,
            );

            assert_eq!(status.code(), Code::Internal, "{message}");
            assert_error_metadata(&status, "internal", "internal", "permanent");
            assert_eq!(status.message(), MASKED_INTERNAL_ERROR_MESSAGE);
            assert!(!status.message().contains("/var/lib/algeon"));
        }
    }

    #[test]
    fn wrapped_datafusion_error_uses_inner_client_message() {
        let error = DataFusionError::Context(
            "server wrapper context".to_string(),
            Box::new(DataFusionError::SchemaError(
                Box::new(SchemaError::FieldNotFound {
                    field: Box::new(Column::from_name("missing")),
                    valid_fields: vec![Column::from_name("present")],
                }),
                Box::new(None),
            )),
        );

        let status = datafusion_error_to_status_for_operation(error, TEST_OPERATION, FailedStatement::Other);

        assert_eq!(status.code(), Code::InvalidArgument);
        assert_error_metadata(&status, "field_not_found", "invalid_input", "permanent");
        assert!(status.message().contains("No field named missing"));
        assert!(!status.message().contains("server wrapper context"));
        assert!(!status.message().contains("caused by"));
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn adapter_service_overloaded_projects_resource_exhausted_status() {
        let status = datafusion_error_to_status_for_operation(
            Error::new(
                ErrorCode::ServiceOverloaded,
                "algeon_datafusion.native.query_service.admit",
                "native query service queue is full",
            )
            .into(),
            TEST_OPERATION,
            FailedStatement::Other,
        );

        assert_eq!(status.code(), Code::ResourceExhausted);
        assert_error_metadata(&status, "service_overloaded", "resource_exhausted", "temporary");
        assert_eq!(status.message(), "service overloaded; retry later");
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn permanent_host_materialization_limit_projects_flight_resource_exhausted_without_retryability() {
        let status = datafusion_error_to_status_for_operation(
            Error::new(
                ErrorCode::HostMaterializationLimitExceeded,
                "algeon_datafusion.native_exec.host_batch_cursor",
                "one Arrow row exceeds the configured host materialization ceiling",
            )
            .into(),
            TEST_OPERATION,
            FailedStatement::Other,
        );

        assert_eq!(status.code(), Code::ResourceExhausted);
        assert_error_metadata(&status, "host_materialization_limit_exceeded", "resource_exhausted", "permanent");
        assert!(status.message().contains("host materialization limit"), "{}", status.message());
        assert!(
            !status.message().to_ascii_lowercase().contains("retry later"),
            "permanent limit must not suggest an unchanged retry: {}",
            status.message()
        );
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn resource_failures_name_a_change_and_never_promise_an_unchanged_retry() {
        let cases = [
            (ErrorCode::QueryMemoryLimitExceeded, "query memory cap exceeded"),
            (ErrorCode::QueryBudgetUnavailable, "query budget cannot fit"),
            (ErrorCode::SizeOverflow, "overflowed the platform range"),
            (ErrorCode::HostStagingLimitExceeded, "host staging exceeded"),
            (ErrorCode::FlightFrameTooLarge, "Flight message limit"),
            (ErrorCode::DeviceOutOfMemory, "sealed attempt report"),
            (ErrorCode::DeviceAllocationFailed, "sealed attempt report"),
            (ErrorCode::MemoryReservationFailed, "sealed attempt report"),
        ];

        for (code, expected) in cases {
            let status = datafusion_error_to_status_for_operation(
                Error::new(code, TEST_OPERATION, "synthetic resource failure").into(),
                TEST_OPERATION,
                FailedStatement::Other,
            );

            assert_eq!(status.code(), Code::ResourceExhausted, "unexpected Flight code for {code}");
            assert!(status.message().contains(expected), "{code} must name its remediation, got: {}", status.message());
            assert!(
                !status.message().to_ascii_lowercase().contains("retry later"),
                "{code} must not suggest an unchanged retry, got: {}",
                status.message()
            );
            assert_no_diagnostic_fields(status.message());
        }
    }

    const GIB: u64 = 1 << 30;

    /// A native memory failure as the engine reports it: the typed budget
    /// scope plus the allocator's typed requested size, wrapped at the adapter
    /// boundary the way `native_query_runtime_error` does.
    fn native_memory_failure(code: QueryErrorCode) -> Error {
        let native = QueryError::new(
            code,
            "query_engine.exec.sort",
            "secret native text naming s3://bucket/private/customers.parquet",
        )
        .with_failed_allocation_bytes(4 * GIB)
        .with_fact("literal", "customer-secret")
        .with_memory_failure(MemoryFailure {
            boundary: "sort_stage".into(),
            operation: "dataframe::sort".into(),
            usage: Some(MemoryUsage {
                limit_bytes: 4 * GIB,
                peak_bytes: 3 * GIB,
                peak_aligned_bytes: 3 * GIB,
                current_bytes: 2 * GIB,
                current_aligned_bytes: 2 * GIB,
                failed_allocation_count: 1,
                largest_failed_allocation_bytes: 4 * GIB,
            }),
        });
        Error::from_native("algeon_datafusion.native_exec.execute", "Algeon native query execution failed", native)
    }

    #[test]
    fn query_memory_cap_message_names_the_operation_request_peak_and_grant() {
        let error = native_memory_failure(QueryErrorCode::QueryMemoryLimitExceeded);
        let status = adapter_error_to_status(&error);
        let captured = CapturedError::from_adapter_error(&error);
        assert!(captured.facts.contains(&("budget_operation".to_string(), "dataframe::sort".to_string())));

        assert_eq!(status.code(), Code::ResourceExhausted);
        assert_eq!(
            status.message(),
            "query memory cap exceeded in query_engine.exec.sort: it requested 4294967296 bytes (4.00 GiB), the allocation peak was 3221225472 bytes (3.00 GiB), and the query grant is 4294967296 bytes (4.00 GiB). Reduce what the failing operation holds (filter or project earlier, split the query) or raise `admission.device_profiles.default_query_limit_bytes` for the device; resubmitting the request unchanged fails again"
        );
        assert_error_metadata(&status, "query_memory_limit_exceeded", "resource_exhausted", "permanent");
        assert_metadata_value(&status, NATIVE_OPERATION_METADATA_KEY, "query_engine.exec.sort");
        assert_metadata_value(&status, BUDGET_OPERATION_METADATA_KEY, "dataframe::sort");
        assert_metadata_value(&status, REQUESTED_ALLOCATION_BYTES_METADATA_KEY, "4294967296");
        assert_metadata_value(&status, BUDGET_BYTES_METADATA_KEY, "4294967296");
        assert_metadata_value(&status, BUDGET_CURRENT_BYTES_METADATA_KEY, "2147483648");
        assert_metadata_value(&status, BUDGET_PEAK_BYTES_METADATA_KEY, "3221225472");
        // Everything else the native error carries stays masked.
        for hidden in ["secret native text", "customer-secret", "s3://", "sort_stage"] {
            assert!(!status.message().contains(hidden), "{}", status.message());
        }
        assert!(status.metadata().get(NATIVE_MESSAGE_METADATA_KEY).is_none());
        for (key, value) in status.metadata().iter().filter_map(|entry| match entry {
            KeyAndValueRef::Ascii(key, value) => Some((key, value)),
            KeyAndValueRef::Binary(..) => None,
        }) {
            let value = value.to_str().expect("ASCII metadata");
            for hidden in ["customer-secret", "secret native text", "sort_stage"] {
                assert!(!value.contains(hidden), "{key}={value}");
            }
        }
    }

    /// A native size overflow that names the per-column element limit, wrapped
    /// at the adapter boundary like `native_memory_failure`.
    fn native_element_limit_failure(limit_facts: &[(&'static str, u64)]) -> Error {
        let native = limit_facts.iter().fold(
            QueryError::new(
                QueryErrorCode::SizeOverflow,
                "query_engine.local_parquet_chunk.read",
                "secret native text naming s3://bucket/private/fingerprints.parquet",
            )
            .with_fact("column", "fp")
            .with_fact("element_count", 5_934_733_312_u64)
            .with_fact("element_limit", 2_147_483_647_u64),
            |native, (key, value)| native.with_fact(key, value),
        );
        Error::from_native("algeon_datafusion.native_exec.execute", "Algeon native query execution failed", native)
    }

    #[test]
    fn element_limit_overflow_names_the_column_limit_and_row_cap_on_the_wire_only() {
        let error = native_element_limit_failure(&[("row_cap", 1_048_575)]);
        let status = adapter_error_to_status(&error);

        assert_eq!(status.code(), Code::ResourceExhausted);
        assert_eq!(
            status.message(),
            "column `fp` would hold 5934733312 elements in one relation or intermediate result, above the limit of 2147483647 elements per column; at its width at most 1048575 rows fit. Filter the input, or split the relation (for example a UNION ALL of calls over row ranges) so each part holds at most 1048575 rows; retrying the same request unchanged cannot succeed"
        );
        assert_error_metadata(&status, "size_overflow", "resource_exhausted", "permanent");
        let logged = client_message(&error).logged;
        assert!(logged.starts_with("one column would hold 5934733312 elements"), "{logged}");
        assert!(!logged.contains("`fp`"), "{logged}");
        for hidden in ["secret native text", "s3://"] {
            assert!(!status.message().contains(hidden), "{}", status.message());
        }
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn join_concat_overflow_names_the_plan_node_build_side_and_chunk_count() {
        let native = QueryError::new(
            QueryErrorCode::SizeOverflow,
            "query_engine.bounded.join.build_input_concat",
            "secret native text naming s3://bucket/private/lineitem.parquet",
        )
        .with_fact("column", "l_orderkey")
        .with_fact("element_count", 3_789_000_000_u64)
        .with_fact("element_limit", 2_147_483_647_u64)
        .with_fact("row_cap", 2_147_483_647_u64)
        .with_fact("node_id", "n12")
        .with_fact("build_side", "right")
        .with_fact("chunk_count", 41_u64);
        let error =
            Error::from_native("algeon_datafusion.native_exec.execute", "Algeon native query execution failed", native);

        let status = adapter_error_to_status(&error);

        assert_eq!(
            status.message(),
            "column `l_orderkey` would hold 3789000000 elements in one relation or intermediate result (plan node n12, build side right, 41 chunks concatenated), above the limit of 2147483647 elements per column; at its width at most 2147483647 rows fit. Filter the input, or split the relation (for example a UNION ALL of calls over row ranges) so each part holds at most 2147483647 rows; retrying the same request unchanged cannot succeed"
        );
        assert!(client_message(&error).logged.contains("(plan node n12, build side right, 41 chunks concatenated)"));
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn oversized_row_group_overflow_names_the_row_group_size_that_fits() {
        let status = adapter_error_to_status(&native_element_limit_failure(&[
            ("row_group_rows", 2_897_819),
            ("max_row_group_rows", 1_048_575),
        ]));

        assert_eq!(
            status.message(),
            "one Parquet row group of column `fp` decodes to 5934733312 elements, above the limit of 2147483647 elements per column. Rewrite the file with row groups of at most 1048575 rows; retrying the same request unchanged cannot succeed"
        );
    }

    #[test]
    fn device_allocation_failures_name_the_same_facts_and_keep_the_sealed_report_pointer() {
        for code in [QueryErrorCode::DeviceOutOfMemory, QueryErrorCode::DeviceAllocationFailed] {
            let status = adapter_error_to_status(&native_memory_failure(code));

            assert_eq!(status.code(), Code::ResourceExhausted);
            assert_eq!(
                status.message(),
                "device memory exhausted in query_engine.exec.sort: it requested 4294967296 bytes (4.00 GiB), the allocation peak was 3221225472 bytes (3.00 GiB), and the query grant is 4294967296 bytes (4.00 GiB). Reduce what the failing operation holds (filter or project earlier, split the query) and consult the sealed attempt report for retry guidance; resubmitting the request unchanged may fail again",
                "{code:?}"
            );
            assert_metadata_value(&status, REQUESTED_ALLOCATION_BYTES_METADATA_KEY, "4294967296");
        }
    }

    #[test]
    fn memory_failure_message_omits_figures_it_does_not_have() {
        let operation_only = Error::new(ErrorCode::QueryMemoryLimitExceeded, TEST_OPERATION, "synthetic")
            .with_fact("native_operation", "query_engine.exec.join");
        assert!(
            adapter_error_to_status(&operation_only)
                .message()
                .starts_with("query memory cap exceeded in query_engine.exec.join. Reduce what"),
            "{}",
            adapter_error_to_status(&operation_only).message()
        );

        let request_only = Error::new(ErrorCode::QueryMemoryLimitExceeded, TEST_OPERATION, "synthetic")
            .with_fact("requested_allocation_bytes", 1_u64 << 20);
        assert!(
            adapter_error_to_status(&request_only)
                .message()
                .starts_with("query memory cap exceeded: it requested 1048576 bytes (0.00 GiB). Reduce what"),
            "{}",
            adapter_error_to_status(&request_only).message()
        );

        let bare = Error::new(ErrorCode::QueryMemoryLimitExceeded, TEST_OPERATION, "synthetic resource failure");
        assert!(
            adapter_error_to_status(&bare)
                .message()
                .starts_with("query memory cap exceeded: synthetic resource failure."),
            "{}",
            adapter_error_to_status(&bare).message()
        );
    }

    #[test]
    fn memory_metadata_projects_only_resource_failures_and_only_numbers() {
        let resource = Error::new(ErrorCode::QueryMemoryLimitExceeded, TEST_OPERATION, "synthetic")
            .with_fact("requested_allocation_bytes", "12 secret-text")
            .with_fact("budget_bytes", "4096");
        let status = adapter_error_to_status(&resource);
        assert!(status.metadata().get(REQUESTED_ALLOCATION_BYTES_METADATA_KEY).is_none());
        assert_metadata_value(&status, BUDGET_BYTES_METADATA_KEY, "4096");
        assert!(!status.message().contains("secret-text"), "{}", status.message());

        let internal = Error::new(ErrorCode::Internal, TEST_OPERATION, "synthetic")
            .with_fact("requested_allocation_bytes", "4096")
            .with_fact("native_operation", "query_engine.exec.sort");
        let status = adapter_error_to_status(&internal);
        for key in [REQUESTED_ALLOCATION_BYTES_METADATA_KEY, NATIVE_OPERATION_METADATA_KEY] {
            assert!(
                status.metadata().get(key).is_none(),
                "{key} must not cross the Flight boundary for internal errors"
            );
        }

        // Even a native Internal error carrying typed FailureContext must not
        // emit resource-exhausted Flight metadata.
        let typed_internal = native_memory_failure(QueryErrorCode::Internal);
        let status = adapter_error_to_status(&typed_internal);
        assert_eq!(status.code(), Code::Internal);
        for key in [
            REQUESTED_ALLOCATION_BYTES_METADATA_KEY,
            BUDGET_BYTES_METADATA_KEY,
            BUDGET_PEAK_BYTES_METADATA_KEY,
            BUDGET_CURRENT_BYTES_METADATA_KEY,
            NATIVE_OPERATION_METADATA_KEY,
            BUDGET_OPERATION_METADATA_KEY,
        ] {
            assert!(
                status.metadata().get(key).is_none(),
                "{key} must not cross the Flight boundary for native internal errors"
            );
        }

        // Direct `with_fact` collisions follow first-write semantics: an
        // invalid first value stays omitted even if a numeric duplicate follows,
        // and a valid first value is not replaced by a later duplicate.
        let invalid_then_valid = Error::new(ErrorCode::QueryMemoryLimitExceeded, TEST_OPERATION, "synthetic")
            .with_fact("requested_allocation_bytes", "12 secret-text")
            .with_fact("requested_allocation_bytes", "4096");
        let status = adapter_error_to_status(&invalid_then_valid);
        assert!(status.metadata().get(REQUESTED_ALLOCATION_BYTES_METADATA_KEY).is_none());
        assert_eq!(invalid_then_valid.fact_value("fact_collision_keys"), Some("requested_allocation_bytes"));

        let valid_then_duplicate = Error::new(ErrorCode::QueryMemoryLimitExceeded, TEST_OPERATION, "synthetic")
            .with_fact("budget_bytes", "4096")
            .with_fact("budget_bytes", "8192");
        let status = adapter_error_to_status(&valid_then_duplicate);
        assert_metadata_value(&status, BUDGET_BYTES_METADATA_KEY, "4096");
        assert_eq!(valid_then_duplicate.fact_value("fact_collision_keys"), Some("budget_bytes"));
    }

    #[test]
    fn from_cudf_preserves_typed_ffi_and_budget_memory_diagnostics_without_query_error() {
        use cudf::testing::error as cudf_test;

        let cudf = cudf_test::with_budget_exhaustion_for_test(
            cudf_test::with_ffi_detail_for_test(
                cudf_test::new_with_for_test(cudf::ErrorCode::OutOfMemory, "cudf.io.read", "oom"),
                cudf::CudfErrorDetail {
                    status: 0,
                    failure_source: cudf::CudfErrorFailureSource::ReservationLimit,
                    domain_id: 1,
                    member_id: 2,
                    generation: 3,
                    requested_bytes: 4 * GIB,
                    alignment: 256,
                    cuda_error: -1,
                    message: "oom".to_string(),
                },
            ),
            cudf_test::budget_exhaustion_detail_for_test(
                4 * GIB,
                3 * GIB,
                3 * GIB,
                2 * GIB,
                2 * GIB,
                4 * GIB,
                1,
                "io_stage",
                "cudf::io::read_parquet",
            ),
        );
        let adapter = Error::from_cudf("algeon_datafusion.server.io", "cuDF I/O failed", cudf);
        assert!(adapter.native_error().is_none());

        let status = adapter_error_to_status(&adapter);
        assert_eq!(status.code(), Code::ResourceExhausted);
        assert_eq!(
            status.message(),
            "query memory cap exceeded in cudf::io::read_parquet: it requested 4294967296 bytes (4.00 GiB), the allocation peak was 3221225472 bytes (3.00 GiB), and the query grant is 4294967296 bytes (4.00 GiB). Reduce what the failing operation holds (filter or project earlier, split the query) or raise `admission.device_profiles.default_query_limit_bytes` for the device; resubmitting the request unchanged fails again"
        );
        assert_metadata_value(&status, BUDGET_OPERATION_METADATA_KEY, "cudf::io::read_parquet");
        assert_metadata_value(&status, REQUESTED_ALLOCATION_BYTES_METADATA_KEY, "4294967296");
        assert_metadata_value(&status, BUDGET_BYTES_METADATA_KEY, "4294967296");
        assert_metadata_value(&status, BUDGET_PEAK_BYTES_METADATA_KEY, "3221225472");
        assert_metadata_value(&status, BUDGET_CURRENT_BYTES_METADATA_KEY, "2147483648");

        let captured = CapturedError::from_adapter_error(&adapter);
        let facts = captured.facts.iter().cloned().collect::<BTreeMap<_, _>>();
        for (key, value) in [
            ("requested_allocation_bytes", "4294967296"),
            ("budget_bytes", "4294967296"),
            ("budget_peak_bytes", "3221225472"),
            ("budget_current_bytes", "2147483648"),
        ] {
            assert_eq!(facts.get(key).map(String::as_str), Some(value), "{key} in {facts:?}");
        }
    }

    #[test]
    fn from_cudf_and_from_native_distinguish_absent_default_zero_explicit_zero_and_known_request_bytes() {
        use cudf::testing::error as cudf_test;

        let cudf_with_detail = |code: cudf::ErrorCode,
                                failure_source: cudf::CudfErrorFailureSource,
                                requested_bytes: u64,
                                alignment: u64| {
            cudf_test::with_ffi_detail_for_test(
                cudf_test::new_with_for_test(code, "cudf.io.read", "synthetic"),
                cudf::CudfErrorDetail {
                    status: 0,
                    failure_source,
                    domain_id: 0,
                    member_id: 0,
                    generation: 0,
                    requested_bytes,
                    alignment,
                    cuda_error: -1,
                    message: "synthetic".to_string(),
                },
            )
        };

        // 1. No FFI detail: request size omitted, no MemoryDiagnostics allocated.
        let absent = Error::from_cudf(
            "algeon_datafusion.server.io",
            "cuDF I/O failed",
            cudf_test::new_with_for_test(cudf::ErrorCode::OutOfMemory, "cudf.io.read", "oom"),
        );
        assert!(absent.memory_diagnostics().is_none());
        assert_eq!(absent.fact_value("requested_allocation_bytes"), None);
        let status = adapter_error_to_status(&absent);
        assert!(status.metadata().get(REQUESTED_ALLOCATION_BYTES_METADATA_KEY).is_none());
        assert!(!status.message().contains("it requested"), "{}", status.message());

        // 2a. Validation error with zero-initialized FFI detail: omitted, classification preserved.
        let validation = Error::from_cudf(
            "algeon_datafusion.server.io",
            "cuDF I/O failed",
            cudf_with_detail(cudf::ErrorCode::ForeignInvalidArgument, cudf::CudfErrorFailureSource::Unknown, 0, 0),
        );
        assert_eq!(validation.code(), ErrorCode::RapidsInvalidInput);
        assert!(validation.memory_diagnostics().is_none());
        assert_eq!(validation.fact_value("requested_allocation_bytes"), None);

        // 2b. Generic OOM with zero-initialized FFI detail: omitted on both direct cuDF and native paths.
        let generic_cudf = Error::from_cudf(
            "algeon_datafusion.server.io",
            "cuDF I/O failed",
            cudf_with_detail(cudf::ErrorCode::OutOfMemory, cudf::CudfErrorFailureSource::Unknown, 0, 0),
        );
        assert_eq!(generic_cudf.code(), ErrorCode::DeviceAllocationFailed);
        assert!(generic_cudf.memory_diagnostics().is_none());
        assert_eq!(generic_cudf.fact_value("requested_allocation_bytes"), None);
        let status = adapter_error_to_status(&generic_cudf);
        assert!(status.metadata().get(REQUESTED_ALLOCATION_BYTES_METADATA_KEY).is_none());
        assert!(!status.message().contains("it requested"), "{}", status.message());

        let generic_native = Error::from_native(
            "algeon_datafusion.native_exec.execute",
            "Algeon native query execution failed",
            cudf_query_error(
                "query_engine.exec.sort",
                "wrapped cudf failure",
                cudf_with_detail(cudf::ErrorCode::OutOfMemory, cudf::CudfErrorFailureSource::Unknown, 0, 0),
            ),
        );
        assert_eq!(generic_native.code(), ErrorCode::DeviceAllocationFailed);
        assert!(generic_native.memory_diagnostics().is_none());
        assert_eq!(generic_native.fact_value("requested_allocation_bytes"), None);
        let status = adapter_error_to_status(&generic_native);
        assert!(status.metadata().get(REQUESTED_ALLOCATION_BYTES_METADATA_KEY).is_none());
        assert_metadata_value(&status, NATIVE_OPERATION_METADATA_KEY, "query_engine.exec.sort");
        assert!(status.message().contains(" in query_engine.exec.sort"), "{}", status.message());
        assert!(!status.message().contains("it requested"), "{}", status.message());

        // 3. Attributed allocation source explicitly reporting 0 bytes: preserved as Some(0).
        let explicit_zero = Error::from_cudf(
            "algeon_datafusion.server.io",
            "cuDF I/O failed",
            cudf_with_detail(cudf::ErrorCode::OutOfMemory, cudf::CudfErrorFailureSource::ReservationLimit, 0, 256),
        );
        assert_eq!(explicit_zero.code(), ErrorCode::QueryMemoryLimitExceeded);
        assert_eq!(explicit_zero.memory_diagnostics().and_then(|memory| memory.requested_allocation_bytes), Some(0));
        let status = adapter_error_to_status(&explicit_zero);
        assert_metadata_value(&status, REQUESTED_ALLOCATION_BYTES_METADATA_KEY, "0");
        assert!(status.message().contains("it requested 0 bytes (0.00 GiB)"), "{}", status.message());

        // 4. Attributed allocation source reporting 4096 bytes: preserved and not overwritten by later decoration.
        let known = Error::from_cudf(
            "algeon_datafusion.server.io",
            "cuDF I/O failed",
            cudf_with_detail(cudf::ErrorCode::OutOfMemory, cudf::CudfErrorFailureSource::ReservationLimit, 4_096, 256),
        )
        .with_fact("requested_allocation_bytes", "8192");
        assert_eq!(known.memory_diagnostics().and_then(|memory| memory.requested_allocation_bytes), Some(4_096));
        assert_eq!(known.fact_value("fact_collision_keys"), Some("requested_allocation_bytes"));
        let status = adapter_error_to_status(&known);
        assert_metadata_value(&status, REQUESTED_ALLOCATION_BYTES_METADATA_KEY, "4096");
        assert!(status.message().contains("it requested 4096 bytes (0.00 GiB)"), "{}", status.message());
    }

    #[test]
    fn non_memory_native_error_skips_memory_diagnostics_allocation() {
        let native =
            QueryError::new(QueryErrorCode::UnsupportedOperator, "query_engine.plan.lower", "unsupported operator");
        let adapter = Error::from_native("algeon_datafusion.plan", "planning failed", native);
        assert!(adapter.memory_diagnostics().is_none());
        assert_eq!(adapter.fact_value("native_operation"), Some("query_engine.plan.lower"));
    }

    #[test]
    fn adapter_keeps_first_shared_requested_bytes_consistent_with_source_specific_cuml_fact() {
        for (shared_bytes, expected_str) in [(2_048_u64, "2048"), (0_u64, "0")] {
            let native = QueryError::new(
                QueryErrorCode::QueryMemoryLimitExceeded,
                "query_engine.cuml.fit",
                "allocation exceeded query cap",
            )
            .with_failed_allocation_bytes(shared_bytes)
            .with_fact("requested_allocation_bytes", shared_bytes)
            .with_fact("cuml_requested_bytes", 4_096_u64);

            let adapter = Error::from_native(
                "algeon_datafusion.native_exec.execute",
                "Algeon native query execution failed",
                native,
            );
            assert_eq!(
                adapter.memory_diagnostics().and_then(|memory| memory.requested_allocation_bytes),
                Some(shared_bytes)
            );
            assert_eq!(adapter.fact_value("requested_allocation_bytes"), Some(expected_str));
            assert_eq!(adapter.fact_value("cuml_requested_bytes"), Some("4096"));

            let status = adapter_error_to_status(&adapter);
            assert_metadata_value(&status, REQUESTED_ALLOCATION_BYTES_METADATA_KEY, expected_str);
            assert!(status.message().contains(&format!("it requested {expected_str} bytes")), "{}", status.message());

            let captured = CapturedError::from_adapter_error(&adapter);
            let facts = captured.facts.iter().cloned().collect::<BTreeMap<_, _>>();
            assert_eq!(facts.get("requested_allocation_bytes").map(String::as_str), Some(expected_str));
            assert!(!facts.contains_key("cuml_requested_bytes"), "{facts:?}");
        }
    }

    #[test]
    fn query_stats_retain_the_byte_counts_of_a_native_memory_failure_and_nothing_else() {
        let captured =
            CapturedError::from_adapter_error(&native_memory_failure(QueryErrorCode::QueryMemoryLimitExceeded));
        let facts = captured.facts.iter().cloned().collect::<BTreeMap<_, _>>();

        for (key, value) in [
            ("requested_allocation_bytes", "4294967296"),
            ("budget_bytes", "4294967296"),
            ("budget_peak_bytes", "3221225472"),
            ("budget_current_bytes", "2147483648"),
        ] {
            assert_eq!(facts.get(key).map(String::as_str), Some(value), "{key} in {facts:?}");
        }
        assert!(!facts.contains_key("literal"), "{facts:?}");
        assert!(!facts.contains_key("budget_boundary"), "{facts:?}");

        let not_a_count = QueryError::new(QueryErrorCode::QueryMemoryLimitExceeded, "query_engine.exec.sort", "native")
            .with_fact("requested_allocation_bytes", "12 secret-text");
        let captured = CapturedError::from_adapter_error(&Error::from_native(
            "algeon_datafusion.native_exec.execute",
            "Algeon native query execution failed",
            not_a_count,
        ));
        assert!(captured.facts.iter().all(|(key, _)| key != "requested_allocation_bytes"), "{:?}", captured.facts);
    }

    #[test]
    fn masked_failure_kinds_point_at_get_query_stats_without_raw_facts() {
        assert!(MASKED_INTERNAL_ERROR_MESSAGE.contains("GetQueryStats"), "{MASKED_INTERNAL_ERROR_MESSAGE}");
        assert!(MASKED_INTERNAL_ERROR_MESSAGE.contains("x-algeon-query-id"), "{MASKED_INTERNAL_ERROR_MESSAGE}");
        for code in [
            ErrorCode::Internal,
            ErrorCode::InvalidChildCount,
            ErrorCode::SourceDependencyFailure,
            ErrorCode::RapidsDependencyFailure,
            ErrorCode::RapidsPersistentFailure,
            ErrorCode::RapidsTemporaryFailure,
            ErrorCode::RapidsInvariantViolation,
            ErrorCode::InternalInvariantViolation,
            ErrorCode::DeviceFault,
            ErrorCode::CleanupFailed,
            ErrorCode::ServerTransportFailure,
        ] {
            assert!(
                matches!(
                    code.kind(),
                    ErrorKind::Execution
                        | ErrorKind::DependencyFailure
                        | ErrorKind::InvariantViolation
                        | ErrorKind::Internal
                ),
                "{code}"
            );
            let status = adapter_error_to_status(
                &Error::new(code, TEST_OPERATION, "raw text")
                    .with_fact("literal", "customer-secret")
                    .with_fact("native_message", "raw native text"),
            );
            assert_eq!(status.message(), MASKED_INTERNAL_ERROR_MESSAGE, "{code}");
        }
    }

    #[test]
    fn configuration_errors_use_the_configuration_code_at_every_server_layer() {
        let field =
            ServerError::invalid_config("admission.device_profiles.memory_limit_bytes", "must be greater than zero");
        let configuration = ServerError::configuration("auth user `username` must be non-empty");
        let builder = ServerError::builder_validation("server_config_required", "server config is required");
        for error in [&field, &configuration, &builder] {
            assert_eq!(error.code(), ErrorCode::InvalidConfiguration);
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
            assert_eq!(error.status(), ErrorStatus::Permanent);
        }

        let status = adapter_error_to_status(field.as_adapter_error());
        assert_eq!(status.code(), Code::InvalidArgument);
        assert_error_metadata(&status, "invalid_configuration", "invalid_input", "permanent");
        assert_eq!(
            status.message(),
            "invalid server configuration: admission.device_profiles.memory_limit_bytes must be greater than zero"
        );
    }

    #[test]
    fn captured_adapter_error_keeps_structured_fields_separate_from_source_chain() {
        let error =
            Error::new(ErrorCode::RapidsDependencyFailure, "algeon_datafusion.server.test", "adapter wrapper failed")
                .with_source(TestSourceError::with_source(
                    "dependency wrapper",
                    TestSourceError::leaf("root credential expired"),
                ));

        let captured = CapturedError::from_adapter_error(&error);

        assert_eq!(captured.message, "adapter wrapper failed");
        assert_eq!(captured.diagnostic, "dependency wrapper: root credential expired");
        assert_eq!(captured.source_chain.as_deref(), Some("dependency wrapper: root credential expired"));
        assert_eq!(captured.root_cause.as_deref(), Some("root credential expired"));
        assert!(!captured.diagnostic.contains("code="), "{}", captured.diagnostic);
        assert!(!captured.diagnostic.contains("facts="), "{}", captured.diagnostic);
    }

    #[test]
    fn borrowed_datafusion_error_capture_walks_source_chain_without_owned_adapter_wrapper() {
        let error = DataFusionError::Context(
            "server wrapper".to_string(),
            Box::new(DataFusionError::External(Box::new(TestSourceError::with_source(
                "dependency wrapper",
                TestSourceError::leaf("root credential expired"),
            )))),
        );

        let captured = datafusion_error_to_captured_error(&error, TEST_OPERATION, FailedStatement::Other);

        assert_eq!(captured.operation, TEST_OPERATION);
        assert_eq!(
            captured.source_chain.as_deref(),
            Some("server wrapper: dependency wrapper: root credential expired")
        );
        assert_eq!(captured.root_cause.as_deref(), Some("root credential expired"));
        assert!(captured.facts.iter().any(|(key, _)| key == "datafusion_error"));
        assert_eq!(captured.facts, vec![("datafusion_error".to_string(), "context".to_string())]);
        assert!(!captured.diagnostic.contains("code="), "{}", captured.diagnostic);
        assert!(!captured.diagnostic.contains("facts="), "{}", captured.diagnostic);
    }

    #[test]
    fn server_error_session_preserves_native_query_error_classification() {
        let native = QueryError::new(
            QueryErrorCode::ServiceOverloaded,
            "query_engine.query_service.admit",
            "native query service queue is full",
        )
        .with_fact("reason", "queue_full");

        let error = ServerError::session("query service admission failed", native);

        assert_eq!(error.code(), ErrorCode::ServiceOverloaded);
        assert_eq!(error.fact_value("native_code"), Some("service_overloaded"));
        assert_eq!(error.fact_value("native_operation"), Some("query_engine.query_service.admit"));
        assert_eq!(error.fact_value("reason"), Some("queue_full"));

        let status = adapter_error_to_status(error.as_adapter_error());
        assert_eq!(status.code(), Code::ResourceExhausted);
        assert_error_metadata(&status, "service_overloaded", "resource_exhausted", "temporary");
    }

    #[test]
    fn adapter_unsupported_column_facts_are_client_visible() {
        let status = datafusion_error_to_status_for_operation(
            Error::new(
                ErrorCode::FinalPlanRequirementUnsatisfied,
                "algeon_datafusion.planner.final_plan_requirement",
                "GPU execution does not support a projected column with an unsupported Arrow type",
            )
            .with_fact("reason", "unsupported_type")
            .with_client_detail(ClientDetail::UnsupportedColumn {
                name: "countDetail".to_string(),
                data_type: "List(Decimal128(10, 2))".to_string(),
                role: "projected",
            })
            .into(),
            TEST_OPERATION,
            FailedStatement::Other,
        );

        assert_eq!(status.code(), Code::InvalidArgument);
        assert_error_metadata(&status, "final_plan_requirement_unsatisfied", "planning", "permanent");
        assert_eq!(
            status.message(),
            "native_required mode rejected a plan that needs DataFusion CPU: GPU execution does not support projected column `countDetail` with Arrow type `List(Decimal128(10, 2))`"
        );
        assert_metadata_value(&status, UNSUPPORTED_COLUMN_METADATA_KEY, "countDetail");
        assert_metadata_value(&status, UNSUPPORTED_COLUMN_TYPE_METADATA_KEY, "List(Decimal128(10, 2))");
        assert_metadata_value(&status, UNSUPPORTED_COLUMN_ROLE_METADATA_KEY, "projected");
        assert_metadata_value(&status, REASON_METADATA_KEY, "unsupported_type");
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn adapter_graph_predicate_reason_facts_are_client_visible() {
        let status = datafusion_error_to_status_for_operation(
            Error::new(
                ErrorCode::InvalidExecutionPlan,
                "algeon_datafusion.cugraph_sql.execute",
                "native cuGraph SQL query execution failed",
            )
            .with_fact("reason", "partial_source_vertices_absent")
            .with_fact("predicate_role", "source_vertices")
            .into(),
            TEST_OPERATION,
            FailedStatement::Other,
        );

        assert_eq!(status.code(), Code::InvalidArgument);
        assert_error_metadata(&status, "invalid_execution_plan", "planning", "permanent");
        assert_metadata_value(&status, REASON_METADATA_KEY, "partial_source_vertices_absent");
        assert_metadata_value(&status, PREDICATE_ROLE_METADATA_KEY, "source_vertices");
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn adapter_graph_unsupported_validation_facts_are_client_visible() {
        let status = datafusion_error_to_status_for_operation(
            Error::new(
                ErrorCode::UnsupportedType,
                "algeon_datafusion.cugraph_sql.execute_gpu",
                "native cuGraph SQL GPU-resident query execution failed",
            )
            .with_fact("native_message", "BFS predicate id column dtype must match the graph vertex dtype")
            .with_fact("reason", "predicate_dtype_mismatch")
            .with_fact("predicate_role", "target_vertices")
            .into(),
            TEST_OPERATION,
            FailedStatement::Other,
        );

        assert_eq!(status.code(), Code::Unimplemented);
        assert_error_metadata(&status, "unsupported_type", "unsupported", "permanent");
        assert_metadata_value(
            &status,
            NATIVE_MESSAGE_METADATA_KEY,
            "BFS predicate id column dtype must match the graph vertex dtype",
        );
        assert_metadata_value(&status, REASON_METADATA_KEY, "predicate_dtype_mismatch");
        assert_metadata_value(&status, PREDICATE_ROLE_METADATA_KEY, "target_vertices");
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn adapter_graph_planning_rejection_surfaces_native_message_and_facts() {
        // Mirrors the `Error` shape produced by `Error::from_native` for a
        // cuGraph betweenness vertex-threshold rejection: a generic adapter
        // message overriding the specific native message, with the native
        // message and structured facts preserved as facts.
        let status = datafusion_error_to_status_for_operation(
            Error::new(
                ErrorCode::InvalidExecutionPlan,
                "algeon_datafusion.cugraph_sql.execute_gpu",
                "native cuGraph SQL GPU-resident query execution failed",
            )
            .with_fact(
                "native_message",
                "exact betweenness requires explicit seeds or k above the configured vertex threshold",
            )
            .with_fact("reason", "exact_betweenness_vertex_threshold_exceeded")
            .with_fact("required_option", "seeds_or_k")
            .into(),
            TEST_OPERATION,
            FailedStatement::Other,
        );

        assert_eq!(status.code(), Code::InvalidArgument);
        assert_error_metadata(&status, "invalid_execution_plan", "planning", "permanent");
        assert_eq!(
            status.message(),
            "native cuGraph SQL GPU-resident query execution failed: exact betweenness requires explicit seeds or k above the configured vertex threshold"
        );
        assert_metadata_value(
            &status,
            NATIVE_MESSAGE_METADATA_KEY,
            "exact betweenness requires explicit seeds or k above the configured vertex threshold",
        );
        assert_metadata_value(&status, REASON_METADATA_KEY, "exact_betweenness_vertex_threshold_exceeded");
        assert_metadata_value(&status, REQUIRED_OPTION_METADATA_KEY, "seeds_or_k");
        assert_no_diagnostic_fields(status.message());
    }

    #[test]
    fn client_actionable_status_text_carries_the_native_message_once() {
        let native = "SSSP source vertex is not in the graph";
        let invalid_input = || QueryError::new(QueryErrorCode::RapidsInvalidInput, "query_engine.test.sssp", native);
        let adapter = Error::from_native(TEST_OPERATION, "Algeon native query execution failed", invalid_input());
        let status = adapter_error_to_status(&adapter);
        assert_eq!(status.code(), Code::InvalidArgument);
        assert_eq!(status.message(), format!("Algeon native query execution failed: {native}"));
        assert_metadata_value(&status, NATIVE_MESSAGE_METADATA_KEY, native);
        assert_eq!(client_message(&adapter).logged, "Algeon native query execution failed");

        let composed = Error::from_native_with_blocking_diagnostics(
            TEST_OPERATION,
            "native cuGraph SQL query execution failed",
            invalid_input(),
        );
        let message = adapter_error_to_status(&composed).message().to_string();
        assert_eq!(message.matches(native).count(), 1, "{message}");

        let source = Error::from_native(
            TEST_OPERATION,
            "Algeon native query execution failed",
            QueryError::new(QueryErrorCode::SourceObjectNotFound, "query_engine.test.footer", "footer object missing"),
        );
        assert_eq!(
            adapter_error_to_status(&source).message(),
            "object storage object was not found while processing the request"
        );
    }

    fn strict_rejection_error(column: &str, column_type: &str) -> Error {
        Error::new(
            ErrorCode::FinalPlanRequirementUnsatisfied,
            "algeon_datafusion.planner.final_plan_requirement",
            "GPU execution does not support a projected column with an unsupported Arrow type",
        )
        .with_log_safe_fact("reason", "unsupported_type")
        .with_client_detail(ClientDetail::UnsupportedColumn {
            name: column.to_string(),
            data_type: column_type.to_string(),
            role: "projected",
        })
    }

    #[test]
    fn strict_unsupported_column_projections_distinguish_message_metadata_logs_and_stats() {
        // ASCII short detail: every client projection carries it, logs do not.
        let ascii = strict_rejection_error("countDetail", "List(Decimal128(10, 2))");
        let status = adapter_error_to_status(&ascii);
        assert!(status.message().contains("countDetail"), "{}", status.message());
        assert_metadata_value(&status, UNSUPPORTED_COLUMN_METADATA_KEY, "countDetail");
        assert!(status.metadata().get(OMITTED_FACTS_METADATA_KEY).is_none());
        let logs = adapter_status_log_facts(&ascii).rendered.as_deref().unwrap_or_default().to_string();
        assert!(!logs.contains("countDetail"), "{logs}");
        let captured = CapturedError::from_adapter_error(&ascii);
        assert!(captured.facts.contains(&("unsupported_column".to_string(), "countDetail".to_string())));

        // Non-ASCII detail: the message and query-stats capture keep it, the
        // ASCII-only metadata omits it and says so.
        let unicode = strict_rejection_error("訂單明細", "List(Int64)");
        let status = adapter_error_to_status(&unicode);
        assert!(status.message().contains("訂單明細"), "{}", status.message());
        assert!(status.metadata().get(UNSUPPORTED_COLUMN_METADATA_KEY).is_none());
        assert_metadata_value(&status, OMITTED_FACTS_METADATA_KEY, "unsupported_column");
        let logs = adapter_status_log_facts(&unicode).rendered.as_deref().unwrap_or_default().to_string();
        assert!(!logs.contains("訂單明細"), "{logs}");
        let captured = CapturedError::from_adapter_error(&unicode);
        assert!(captured.facts.contains(&("unsupported_column".to_string(), "訂單明細".to_string())));

        // Over-long ASCII detail: the message keeps it whole, metadata and
        // capture truncate it with a marker.
        let long_column = "x".repeat(300);
        let long = strict_rejection_error(&long_column, "List(Int64)");
        let status = adapter_error_to_status(&long);
        assert!(status.message().contains(&long_column), "{}", status.message().len());
        let wire = status
            .metadata()
            .get(UNSUPPORTED_COLUMN_METADATA_KEY)
            .expect("long ASCII detail stays on the wire truncated")
            .to_str()
            .expect("wire values stay ASCII")
            .to_string();
        assert_eq!(wire.len(), MAX_CLIENT_FACT_METADATA_VALUE_BYTES, "{wire}");
        assert!(wire.ends_with("..."), "{wire}");
        let captured = CapturedError::from_adapter_error(&long);
        let retained = captured
            .facts
            .iter()
            .find(|(key, _)| key == "unsupported_column")
            .expect("capture keeps the truncated detail")
            .1
            .clone();
        assert!(retained.len() <= MAX_CLIENT_FACT_METADATA_VALUE_BYTES, "{retained}");
        assert!(retained.ends_with("..."), "{retained}");
        assert!(retained.starts_with(&"x".repeat(200)), "{retained}");
        assert!(captured.facts.contains(&("error_facts_truncated".to_string(), "true".to_string())));

        // Only the caller reads the capture, so it has a URI as the metadata
        // does.
        let uri = strict_rejection_error("s3://bucket/secret/key", "Utf8");
        let status = adapter_error_to_status(&uri);
        assert_metadata_value(&status, UNSUPPORTED_COLUMN_METADATA_KEY, "s3://bucket/secret/key");
        let captured = CapturedError::from_adapter_error(&uri);
        assert!(captured.facts.contains(&("unsupported_column".to_string(), "s3://bucket/secret/key".to_string())));
    }

    #[test]
    fn deep_wrapper_classification_terminates_at_traversal_budget() {
        let mut error =
            DataFusionError::SQL(Box::new(ParserError::ParserError("Expected: an SQL statement".into())), None);
        for depth in 0..40 {
            error = DataFusionError::Context(format!("wrapper layer {depth}"), Box::new(error));
        }

        assert_eq!(classify(&error, FailedStatement::Other), ErrorCode::Internal);

        let mut shallow =
            DataFusionError::SQL(Box::new(ParserError::ParserError("Expected: an SQL statement".into())), None);
        for depth in 0..3 {
            shallow = DataFusionError::Context(format!("wrapper layer {depth}"), Box::new(shallow));
        }
        assert_eq!(classify(&shallow, FailedStatement::Other), ErrorCode::SqlParse);
    }

    #[test]
    fn classify_maps_object_store_not_found_to_source_object_not_found() {
        let not_found =
            || ObjectStoreError::NotFound { path: "bucket/missing.parquet".to_string(), source: "absent".into() };
        let direct = DataFusionError::ObjectStore(Box::new(not_found()));
        let wrapped = DataFusionError::Context(
            "scan".to_string(),
            Box::new(DataFusionError::Shared(Arc::new(DataFusionError::External(Box::new(not_found()))))),
        );
        let through_arrow =
            DataFusionError::ArrowError(Box::new(ArrowError::ExternalError(Box::new(not_found()))), None);

        for error in [direct, wrapped, through_arrow] {
            assert_eq!(classify(&error, FailedStatement::Other), ErrorCode::SourceObjectNotFound, "{error:?}");
        }

        let status = datafusion_error_to_status_for_operation(
            DataFusionError::ObjectStore(Box::new(not_found())),
            TEST_OPERATION,
            FailedStatement::Other,
        );
        assert_eq!(status.code(), Code::NotFound);
        assert_error_metadata(&status, "source_object_not_found", "not_found", "permanent");

        let denied = ObjectStoreError::PermissionDenied { path: "bucket/key".to_string(), source: "denied".into() };
        assert_eq!(
            classify(&DataFusionError::ObjectStore(Box::new(denied)), FailedStatement::Other),
            ErrorCode::SourceAccessDenied
        );
        let unauthenticated =
            ObjectStoreError::Unauthenticated { path: "bucket/key".to_string(), source: "no credentials".into() };
        assert_eq!(
            classify(&DataFusionError::ObjectStore(Box::new(unauthenticated)), FailedStatement::Other),
            ErrorCode::SourceUnauthenticated
        );
    }

    #[test]
    fn classify_maps_resources_exhausted_to_host_memory() {
        let exhausted = || DataFusionError::ResourcesExhausted("Failed to allocate 1024 bytes".to_string());
        let wrapped = DataFusionError::Context("collect".to_string(), Box::new(exhausted()));
        let through_arrow =
            DataFusionError::ArrowError(Box::new(ArrowError::ExternalError(Box::new(exhausted()))), None);

        for error in [exhausted(), wrapped, through_arrow] {
            assert_eq!(classify(&error, FailedStatement::Other), ErrorCode::HostMemoryExhausted, "{error:?}");
        }

        let status = datafusion_error_to_status_for_operation(exhausted(), TEST_OPERATION, FailedStatement::Other);
        assert_eq!(status.code(), Code::ResourceExhausted);
        assert_error_metadata(&status, "host_memory_exhausted", "resource_exhausted", "temporary");
        assert!(status.message().starts_with("host memory pool exhausted"), "{}", status.message());
        assert!(!status.message().contains("device memory"), "{}", status.message());
    }

    #[tokio::test]
    async fn classify_maps_cancelled_execution_join_to_cancelled() {
        let task = tokio::spawn(std::future::pending::<()>());
        task.abort();
        let cancelled = DataFusionError::ExecutionJoin(Box::new(task.await.unwrap_err()));

        assert_eq!(classify(&cancelled, FailedStatement::Other), ErrorCode::Cancelled);
    }

    #[test]
    fn native_required_error_message_omits_column_identifiers() {
        const COLUMN: &str = "sentinel_customer_column";
        const COLUMN_TYPE: &str = "List(Int64)";
        let mut report = PlanningReport::new();
        report.push_not_supported_with_detail(
            GpuCandidate::new("ParquetExec", 1),
            CapabilityReason::UnsupportedType,
            NotSupportedDetail {
                column: Some(UnsupportedColumnDetail::new(COLUMN, COLUMN_TYPE, "projected")),
                ..NotSupportedDetail::default()
            },
        );
        let plan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::new(Schema::empty())));
        let error =
            native::final_plan_requirement_error(plan.as_ref(), FinalPlanDisposition::DataFusion, Some(&report));

        assert!(!error.message().contains(COLUMN), "{}", error.message());
        assert_eq!(
            error.client_detail().and_then(|detail| detail.value("unsupported_column")).as_deref(),
            Some(COLUMN)
        );
        assert!(!error.facts().log_safe_projection().rendered().unwrap_or_default().contains(COLUMN));

        let (status, logs) = with_captured_logs(|| adapter_error_to_status(&error));

        assert!(logs.contains("converted adapter error to Flight SQL status"), "{logs}");
        assert!(!logs.contains(COLUMN), "{logs}");
        assert!(!logs.contains(COLUMN_TYPE), "{logs}");
        assert_eq!(
            status.message(),
            format!(
                "native_required mode rejected a plan that needs DataFusion CPU: GPU execution does not support projected column `{COLUMN}` with Arrow type `{COLUMN_TYPE}`"
            )
        );
    }

    /// A RAPIDS dependency failure logs at WARN with the library's root cause
    /// and log-safe facts; an internal failure logs at ERROR with its cause.
    /// Raw native text stays out of both lines.
    #[test]
    fn dependency_and_internal_failures_log_root_cause_without_raw_native_text() {
        let cudf = new_with_for_test(
            cudf::ErrorCode::IoFailure,
            "cudf.test.dependency",
            "CUDA error: an illegal memory access was encountered",
        );
        let native = cudf_query_error("query_engine.test.dependency", "native-raw-wrapper-text", cudf);
        let dependency =
            Error::from_native("algeon_datafusion.native_exec.execute", "Algeon native query execution failed", native);
        assert_eq!(dependency.code(), ErrorCode::RapidsDependencyFailure);

        let (_, logs) = with_captured_logs(|| adapter_error_to_status(&dependency));
        assert!(logs.trim_start().starts_with("WARN"), "{logs}");
        assert!(logs.contains("error_cause=\"CUDA error: an illegal memory access was encountered\""), "{logs}");
        assert!(logs.contains("rapids_library=cudf"), "{logs}");
        assert!(!logs.contains("native-raw-wrapper-text"), "{logs}");

        let internal = Error::new(ErrorCode::Internal, TEST_OPERATION, "adapter invariant failed")
            .with_source(TestSourceError::leaf("root cause of the internal failure"));
        let (_, logs) = with_captured_logs(|| adapter_error_to_status(&internal));
        assert!(logs.trim_start().starts_with("ERROR"), "{logs}");
        assert!(logs.contains("error_cause=\"root cause of the internal failure\""), "{logs}");
    }

    #[test]
    fn logged_messages_redact_object_store_uris_the_status_keeps() {
        const URI: &str = "s3://customer-bucket/private/key.parquet";
        let error =
            |code| Error::new(code, "algeon_datafusion.server.test.uri", format!("the location {URI} is not a table"));

        let (_, logs) = with_captured_logs(|| adapter_error_to_status(&error(ErrorCode::Internal)));
        assert!(logs.contains("<redacted-uri>"), "{logs}");
        assert!(!logs.contains("s3://"), "{logs}");

        // The caller wrote the location, so the log has nothing of the message.
        let (status, logs) = with_captured_logs(|| adapter_error_to_status(&error(ErrorCode::InvalidRequest)));
        assert!(!logs.contains("the location"), "{logs}");
        assert!(status.message().contains(URI), "{status:?}");
    }

    /// A bounded projection marks its cut on the failure event, so an operator
    /// knows the full facts are in `GetQueryStats`.
    #[test]
    fn failure_event_marks_truncated_facts() {
        const KEYS: [&str; 20] = [
            "k00", "k01", "k02", "k03", "k04", "k05", "k06", "k07", "k08", "k09", "k10", "k11", "k12", "k13", "k14",
            "k15", "k16", "k17", "k18", "k19",
        ];
        let error =
            KEYS.iter().fold(Error::new(ErrorCode::InvalidRequest, TEST_OPERATION, "many facts"), |error, key| {
                error.with_log_safe_fact(key, "value")
            });

        let (_, logs) = with_captured_logs(|| adapter_error_to_status(&error));

        assert!(logs.contains("error_facts_truncated=true"), "{logs}");
    }

    /// DataFusion's text names caller fields and echoes SQL tokens, so the log
    /// line carries the fixed sentence while the status keeps the text.
    #[test]
    fn datafusion_text_reaches_the_status_but_not_the_log() {
        let schema =
            DFSchema::try_from(Schema::new(vec![Field::new("present_column", DataType::Int64, false)])).unwrap();
        let missing = DataFusionError::SchemaError(
            Box::new(SchemaError::FieldNotFound {
                field: Box::new(Column::from_name("missing_column")),
                valid_fields: schema.columns(),
            }),
            Box::new(None),
        );
        let field = Error::from_datafusion_error(missing, TEST_OPERATION, FailedStatement::Other);
        let (status, logs) = with_captured_logs(|| adapter_error_to_status(&field));
        assert!(status.message().contains("missing_column"), "{status:?}");
        for name in ["missing_column", "present_column", "Did you mean"] {
            assert!(!logs.contains(name), "{name}: {logs}");
        }

        let parser = DataFusionError::SQL(
            Box::new(ParserError::ParserError("Expected: an SQL statement, found: SELEC".into())),
            None,
        );
        let parse = Error::from_datafusion_error(parser, TEST_OPERATION, FailedStatement::Other);
        let (status, logs) = with_captured_logs(|| adapter_error_to_status(&parse));
        assert!(status.message().contains("SELEC"), "{status:?}");
        assert!(logs.contains("error_message=\"the statement is not valid SQL\""), "{logs}");
        assert!(!logs.contains("SELEC"), "{logs}");
    }

    /// The final-plan requirement error of a query that casts a Float64 column
    /// to text, which has no native conversion, lowered through the production
    /// path.
    fn unsupported_cast_requirement_error(column: &str) -> Error {
        let schema = Arc::new(Schema::new(vec![Field::new(column, DataType::Float64, false)]));
        let batch = RecordBatch::new_empty(Arc::clone(&schema));
        let source = MemorySourceConfig::try_new(&[vec![batch]], Arc::clone(&schema), None).unwrap();
        let scan: Arc<dyn ExecutionPlan> = DataSourceExec::from_data_source(source);
        let cast: Arc<dyn PhysicalExpr> = Arc::new(CastExpr::new(col(column, &schema).unwrap(), DataType::Utf8, None));
        let plan: Arc<dyn ExecutionPlan> =
            Arc::new(ProjectionExec::try_new(vec![(cast, "label".to_string())], scan).unwrap());
        let lowering = lower_physical_plan_to_native(Arc::clone(&plan), &ParquetReadStrategyConfig::default()).unwrap();
        native::final_plan_requirement_error(plan.as_ref(), FinalPlanDisposition::DataFusion, Some(&lowering.report))
    }

    #[test]
    fn blocking_subject_projections_distinguish_message_metadata_logs_and_stats() {
        let ascii = unsupported_cast_requirement_error("buys");
        let subject = "cast from Float64 to Utf8 in `CAST(buys AS Utf8)`";
        assert!(!ascii.message().contains("buys"), "{}", ascii.message());
        assert_eq!(ascii.fact_value("blocking_kind"), Some("cast"));
        let logs = ascii.facts().log_safe_projection().rendered().unwrap_or_default();
        assert!(logs.contains("blocking_kind=cast"), "{logs}");
        assert!(logs.contains("reason=unsupported_type"), "{logs}");
        assert!(!logs.contains("buys"), "{logs}");

        let (status, status_logs) = with_captured_logs(|| adapter_error_to_status(&ascii));
        assert_eq!(status.code(), Code::InvalidArgument);
        assert_eq!(
            status.message(),
            format!(
                "native_required mode rejected a plan that needs DataFusion CPU: GPU execution does not support {subject}; EXPLAIN GPU lists every blocking candidate"
            )
        );
        assert_metadata_value(&status, BLOCKING_KIND_METADATA_KEY, "cast");
        assert_metadata_value(&status, BLOCKING_SUBJECT_METADATA_KEY, subject);
        assert_metadata_value(&status, REASON_METADATA_KEY, "unsupported_type");
        assert!(status.metadata().get(UNSUPPORTED_COLUMN_METADATA_KEY).is_none());
        assert!(!status_logs.contains("buys"), "{status_logs}");
        let captured = CapturedError::from_adapter_error(&ascii);
        assert!(captured.facts.contains(&("blocking_kind".to_string(), "cast".to_string())));
        assert!(captured.facts.contains(&("blocking_subject".to_string(), subject.to_string())));

        // A non-ASCII identifier stays in the status message and query stats.
        // The ASCII-only metadata omits the subject, keeps the kind, and says so.
        let unicode = unsupported_cast_requirement_error("訂單金額");
        let status = adapter_error_to_status(&unicode);
        assert!(status.message().contains("CAST(訂單金額 AS Utf8)"), "{}", status.message());
        assert_metadata_value(&status, BLOCKING_KIND_METADATA_KEY, "cast");
        assert!(status.metadata().get(BLOCKING_SUBJECT_METADATA_KEY).is_none());
        assert_metadata_value(&status, OMITTED_FACTS_METADATA_KEY, "blocking_subject");
        let captured = CapturedError::from_adapter_error(&unicode);
        assert!(
            captured
                .facts
                .iter()
                .any(|(key, value)| key == "blocking_subject" && value.contains("CAST(訂單金額 AS Utf8)")),
            "{:?}",
            captured.facts
        );
        let logs = unicode.facts().log_safe_projection().rendered().unwrap_or_default();
        assert!(!logs.contains("訂單金額"), "{logs}");
    }

    /// The relation field of a rejected call follows the same rules as the
    /// blocking subject: bounded ASCII in the metadata, all of it in the
    /// statistics, and nothing of the caller's schema in the logs.
    #[test]
    fn relation_field_projections_are_bounded_and_keep_identifiers_out_of_logs() {
        let rejection = |field: &str| {
            Error::new(ErrorCode::UnsupportedType, TEST_OPERATION, "a relation column has an unsupported type")
                .with_log_safe_fact("reason", "unsupported_weight_dtype")
                .with_client_detail(ClientDetail::RelationField {
                    function_name: "cugraph_pagerank",
                    relation_role: "edges",
                    field: field.to_string(),
                    actual_type: Some(DataType::Int64),
                    expected_types: vec![DataType::Float32, DataType::Float64],
                    precision_loss_possible: Some(true),
                })
                .with_remedy(CAST_TO_DOUBLE)
        };
        // The second long name fits, and the subject around it does not.
        let long = "w".repeat(2 * MAX_CLIENT_FACT_METADATA_VALUE_BYTES);
        let nearly_long = "w".repeat(230);
        for (field, omitted) in [
            ("weight", None),
            ("訂單金額", Some("field,blocking_subject")),
            (&long, Some("field,blocking_subject")),
            (&nearly_long, Some("blocking_subject")),
        ] {
            let error = rejection(field);
            let (status, logs) = with_captured_logs(|| adapter_error_to_status(&error));
            for (key, expected) in [
                (BLOCKING_KIND_METADATA_KEY, "relation_field"),
                (FUNCTION_NAME_METADATA_KEY, "cugraph_pagerank"),
                (RELATION_ROLE_METADATA_KEY, "edges"),
                (ACTUAL_TYPE_METADATA_KEY, "Int64"),
                (EXPECTED_TYPES_METADATA_KEY, r#"["Float32","Float64"]"#),
                (PRECISION_LOSS_POSSIBLE_METADATA_KEY, "true"),
                (REMEDY_CODE_METADATA_KEY, "cast_to_double"),
                (REMEDY_KIND_METADATA_KEY, "user_action"),
                (REMEDY_METADATA_KEY, CAST_TO_DOUBLE.guidance),
            ] {
                assert_metadata_value(&status, key, expected);
            }
            let metadata = |key| status.metadata().get(key).map(|value| value.to_str().unwrap());
            assert_eq!(metadata(OMITTED_FACTS_METADATA_KEY), omitted);
            assert_eq!(metadata(FIELD_METADATA_KEY).is_none(), !field.is_ascii());
            if field.len() > MAX_CLIENT_FACT_METADATA_VALUE_BYTES {
                let value = metadata(FIELD_METADATA_KEY).unwrap();
                assert_eq!(value.len(), MAX_CLIENT_FACT_METADATA_VALUE_BYTES);
                assert!(value.ends_with("..."), "{value}");
            }
            // The caller has the remedy as a sentence of its own, so the status
            // text is the rejection alone.
            assert!(!status.message().contains(CAST_TO_DOUBLE.guidance), "{}", status.message());

            let captured = CapturedError::from_adapter_error(&error);
            let retained = |key: &str| captured.facts.iter().find(|(fact, _)| fact == key).map(|(_, value)| value);
            let cut = field.is_ascii().then_some(omitted).flatten().map(|_| "true");
            assert_eq!(retained("error_facts_truncated").map(String::as_str), cut, "{:?}", captured.facts);
            assert!(field.starts_with(retained("field").unwrap().trim_end_matches("...")), "{:?}", captured.facts);
            assert_eq!(retained("remedy").map(String::as_str), Some(CAST_TO_DOUBLE.guidance));
            assert!(logs.contains("cast_to_double"), "{logs}");
            // `weight` is also a part of the reason code.
            assert!(field == "weight" || !logs.contains(field), "{logs}");
        }
    }

    /// The engine rejects the values of a call while the call runs. The caller
    /// gets the facts that a planning rejection has, and the logs do not get
    /// the name of the column.
    #[test]
    fn a_native_rejection_of_the_values_of_a_call_states_its_facts() {
        const SENTENCE: &str = "change the values";
        let native = |code, reason: &'static str| {
            QueryError::new(code, "query_engine.graph.edge_weights", "cugraph_sssp: the edges relation has a value")
                .with_fact("cugraph_operation", "cugraph_sssp")
                .with_fact("function_name", "cugraph_sssp")
                .with_fact("reason", reason)
                .with_fact("remedy", SENTENCE)
        };
        let of_column =
            |code, reason| native(code, reason).with_fact("relation_role", "edges").with_fact("field", "kilometers");
        let input = QueryErrorCode::GraphInputInvalid;
        let subject = "field `edges.kilometers` of cugraph_sssp";
        for (native, reason, column, remedy) in [
            (
                of_column(input, "weight_sum_overflow").with_fact("remedy_code", "cast_to_double"),
                "weight_sum_overflow",
                true,
                Some("cast_to_double"),
            ),
            (
                of_column(input, "weight_sum_overflow").with_fact("remedy_code", "scale_down_values"),
                "weight_sum_overflow",
                true,
                Some("scale_down_values"),
            ),
            (of_column(input, "weight_out_of_range"), "weight_out_of_range", true, Some("filter_invalid_values")),
            // The right change depends on the weights.
            (of_column(input, "weight_sum_overflow"), "weight_sum_overflow", true, None),
            (of_column(input, "distance_step_too_small"), "distance_step_too_small", true, None),
            (native(input, "positions_not_finite"), "positions_not_finite", false, Some("reduce_layout_values")),
            // A code that the catalog does not have.
            (
                of_column(input, "weight_out_of_range").with_fact("remedy_code", "remove_edges"),
                "weight_out_of_range",
                true,
                None,
            ),
        ] {
            let remedy = remedy.map(|code| *rejection_remedies().iter().find(|remedy| remedy.code == code).unwrap());
            let error = Error::from_native_with_blocking_diagnostics(TEST_OPERATION, "the call failed", native);
            let (status, logs) = with_captured_logs(|| adapter_error_to_status(&error));
            let captured = CapturedError::from_adapter_error(&error);
            let log_safe =
                error.facts().log_safe_projection().retained_entries().into_iter().collect::<BTreeMap<_, _>>();
            let role = column.then_some("edges");
            let failure = client_failure(&DataFusionError::from(error), FailedStatement::Other);
            for (metadata_key, key, expected) in [
                (REASON_METADATA_KEY, "reason", Some(reason)),
                (BLOCKING_KIND_METADATA_KEY, "blocking_kind", column.then_some("relation_field")),
                (BLOCKING_SUBJECT_METADATA_KEY, "blocking_subject", column.then_some(subject)),
                (FUNCTION_NAME_METADATA_KEY, "function_name", Some("cugraph_sssp")),
                (RELATION_ROLE_METADATA_KEY, "relation_role", role),
                (FIELD_METADATA_KEY, "field", column.then_some("kilometers")),
                (REMEDY_CODE_METADATA_KEY, "remedy_code", remedy.map(|remedy| remedy.code)),
                (REMEDY_KIND_METADATA_KEY, "remedy_kind", remedy.map(|remedy| remedy.kind.as_str())),
                (REMEDY_METADATA_KEY, "remedy", remedy.map(|remedy| remedy.guidance)),
            ] {
                let metadata = status.metadata().get(metadata_key).map(|value| value.to_str().unwrap());
                let retained = captured.facts.iter().find(|(fact, _)| fact == key).map(|(_, value)| value.as_str());
                assert_eq!((metadata, retained), (expected, expected), "{reason}: {key}: {captured:?}");
                if ["reason", "function_name", "relation_role"].contains(&key) {
                    assert_eq!(failure.facts.get(key).map(String::as_str), expected, "{reason}: {key}");
                }
            }
            assert_eq!(failure.blocking.as_ref().map(|blocking| blocking.text()), column.then_some(subject));
            assert_eq!(failure.remedy, remedy, "{reason}");
            // The message states what the engine advises for these values.
            assert!(status.message().contains(SENTENCE), "{}", status.message());
            for fact in [("reason", Some(reason)), ("function_name", Some("cugraph_sssp")), ("relation_role", role)] {
                assert_eq!((fact.0, log_safe.get(fact.0).map(String::as_str)), fact, "{reason}: {log_safe:?}");
            }
            assert!(!logs.contains("kilometers"), "{logs}");
        }

        let masked =
            of_column(QueryErrorCode::Internal, "weight_out_of_range").with_fact("remedy_code", "cast_to_double");
        let error = Error::from_native_with_blocking_diagnostics(TEST_OPERATION, "the call failed", masked);
        let status = adapter_error_to_status(&error);
        for key in
            [BLOCKING_SUBJECT_METADATA_KEY, FUNCTION_NAME_METADATA_KEY, FIELD_METADATA_KEY, REMEDY_CODE_METADATA_KEY]
        {
            assert!(status.metadata().get(key).is_none(), "{key}");
        }
    }

    /// An error whose text stays on the server names no part of the query on
    /// any surface, whatever its producer attached.
    #[test]
    fn a_masked_error_carries_no_subject_or_remedy() {
        let details = [
            ClientDetail::RelationField {
                function_name: "cugraph_pagerank",
                relation_role: "edges",
                field: "sentinel".to_string(),
                actual_type: Some(DataType::Int64),
                expected_types: vec![DataType::Float64],
                precision_loss_possible: Some(true),
            },
            ClientDetail::RelationFieldName {
                function_name: "cuml_dbscan".into(),
                relation_role: "input".into(),
                field: "sentinel".to_string(),
            },
        ];
        for detail in details {
            let error = |code| {
                Error::new(code, TEST_OPERATION, "a relation column is wrong")
                    .with_client_detail(detail.clone())
                    .with_remedy(CAST_TO_DOUBLE)
            };
            assert!(error(ErrorCode::InvalidRequest).blocking().is_some());
            for code in [ErrorCode::Internal, ErrorCode::SourceDependencyFailure, ErrorCode::HostMemoryExhausted] {
                let error = error(code);
                assert_eq!((error.blocking(), error.remedy(), error.rejection_reason()), (None, None, None));
                assert!(error.visible_client_detail().is_none());

                let status = adapter_error_to_status(&error);
                for key in [
                    REASON_METADATA_KEY,
                    BLOCKING_KIND_METADATA_KEY,
                    BLOCKING_SUBJECT_METADATA_KEY,
                    FUNCTION_NAME_METADATA_KEY,
                    RELATION_ROLE_METADATA_KEY,
                    FIELD_METADATA_KEY,
                    ACTUAL_TYPE_METADATA_KEY,
                    EXPECTED_TYPES_METADATA_KEY,
                    PRECISION_LOSS_POSSIBLE_METADATA_KEY,
                    REMEDY_CODE_METADATA_KEY,
                    REMEDY_KIND_METADATA_KEY,
                    REMEDY_METADATA_KEY,
                ] {
                    assert!(status.metadata().get(key).is_none(), "{code:?}: {key}");
                }
                let captured = CapturedError::from_adapter_error(&error);
                let error = DataFusionError::from(error);
                let problem = GpuCallProblem::from_error(&error, "invalid_call");
                let failure = QueryFailure::from(error);
                for output in
                    [format!("{status:?}"), format!("{captured:?}"), format!("{problem:?}"), failure.client_message()]
                {
                    assert!(!output.contains("sentinel"), "{output}");
                    assert!(!output.contains(CAST_TO_DOUBLE.guidance), "{output}");
                    assert!(!output.contains("cast_to_double"), "{output}");
                }
            }
        }
    }

    #[test]
    fn caller_identifier_rejections_keep_identifiers_out_of_message_and_logs() {
        const FIELD: &str = "sentinel_feature_column";
        let context = DenseRelationErrorContext {
            family: "cuML",
            operation_fact: "cuml_operation",
            validate_operation: "algeon_datafusion.cuml_sql.validate",
            validate_schema_operation: "algeon_datafusion.cuml_sql.validate_schema",
            execute_operation: "algeon_datafusion.cuml_sql.execute",
            required_feature: "cuml",
            feature_disabled_message: "cuML algorithm execution requires the cuml Cargo feature",
        };
        let native = QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.vector_algorithm.validate",
            "vector feature column is not produced by its input relation",
        )
        .with_fact("reason", "missing_feature_column")
        .with_fact("column", FIELD);
        let actual_type =
            DataType::new_list(DataType::Struct(vec![Field::new("sentinel_item", DataType::Int64, true)].into()), true);
        let cases = [
            (context.unsupported_type("cuml_tsvd", "input", FIELD, &actual_type, "Float32"), Code::Unimplemented),
            (
                context.relation_field("cuml_tsvd", "input", &DFSchema::empty(), FIELD).unwrap_err(),
                Code::InvalidArgument,
            ),
            (context.input_ordering_key_not_projected("cuml_tsvd", "input", FIELD.to_string()), Code::InvalidArgument),
            (
                Error::from_native_with_blocking_diagnostics(
                    "algeon_datafusion.cuml_sql.execute",
                    "native cuML query execution failed",
                    native,
                ),
                Code::InvalidArgument,
            ),
        ];
        for (adapter, code) in cases {
            assert!(!adapter.message().contains(FIELD), "{}", adapter.message());
            assert!(!format!("{adapter:?}").contains(FIELD), "{adapter:?}");
            let detail = adapter.client_detail().expect("caller identifier travels as client detail");
            assert!(detail.entries().iter().any(|(_, value)| *value == FIELD), "{detail:?}");

            let (status, logs) = with_captured_logs(|| {
                datafusion_error_to_status_for_operation(adapter.into(), TEST_OPERATION, FailedStatement::Other)
            });

            assert!(logs.contains("converted adapter error to Flight SQL status"), "{logs}");
            assert!(!logs.contains(FIELD), "{logs}");
            assert!(!logs.contains("sentinel_item"), "{logs}");
            assert_eq!(status.code(), code, "{}", status.message());
            assert!(status.message().contains(FIELD), "{}", status.message());
        }
    }

    #[test]
    fn extreme_foreign_message_is_bounded_on_the_wire_but_kept_in_process() {
        let error = DataFusionError::SQL(Box::new(ParserError::ParserError("y".repeat(100_000))), None);
        assert!(error.to_string().len() > 100_000);

        let captured = datafusion_error_to_captured_error(&error, TEST_OPERATION, FailedStatement::Other);
        assert!(captured.message.len() <= MAX_CLIENT_DATAFUSION_MESSAGE_BYTES, "{}", captured.message.len());
        assert!(captured.message.ends_with("..."), "{}", &captured.message[captured.message.len() - 10..]);

        let status = datafusion_error_to_status_for_operation(error, TEST_OPERATION, FailedStatement::Other);
        assert_eq!(status.code(), Code::InvalidArgument);
        assert!(status.message().len() <= MAX_CLIENT_DATAFUSION_MESSAGE_BYTES, "{}", status.message().len());
        assert!(status.message().ends_with("..."));
    }

    #[test]
    fn internal_native_message_is_withheld_from_flight_metadata_but_actionable_kinds_keep_it() {
        let internal = datafusion_error_to_status_for_operation(
            Error::new(ErrorCode::Internal, TEST_OPERATION, "native execution failed")
                .with_fact("native_message", "internal scheduler state corruption marker")
                .into(),
            TEST_OPERATION,
            FailedStatement::Other,
        );

        assert_eq!(internal.message(), MASKED_INTERNAL_ERROR_MESSAGE);
        assert!(internal.metadata().get(NATIVE_MESSAGE_METADATA_KEY).is_none());

        let actionable = datafusion_error_to_status_for_operation(
            Error::new(ErrorCode::UnsupportedType, TEST_OPERATION, "native validation failed")
                .with_fact("native_message", "BFS predicate id column dtype must match the graph vertex dtype")
                .into(),
            TEST_OPERATION,
            FailedStatement::Other,
        );

        assert_metadata_value(
            &actionable,
            NATIVE_MESSAGE_METADATA_KEY,
            "BFS predicate id column dtype must match the graph vertex dtype",
        );
    }

    #[tokio::test]
    async fn plain_datafusion_and_adapter_errors_both_classify_for_flight_while_preserving_identity_and_ddl_context() {
        let context = SessionContext::new();

        // Plain DataFusion planning failure: classified for Flight and QueryFailure,
        // without inventing an Algeon adapter identity in the original error chain.
        let plain_for_flight = context
            .sql("SELECT * FROM missing_classification_probe")
            .await
            .expect_err("unregistered relation must fail planning");
        assert!(plain_for_flight.find_algeon_error().is_none());
        let plain_status =
            datafusion_error_to_status_for_operation(plain_for_flight, TEST_OPERATION, FailedStatement::Other);
        assert_eq!(plain_status.code(), Code::InvalidArgument);
        assert_error_metadata(&plain_status, "datafusion_planning", "planning", "permanent");

        let plain_for_embedded = context
            .sql("SELECT * FROM missing_classification_probe")
            .await
            .expect_err("unregistered relation must fail planning");
        let plain_failure = QueryFailure::from(plain_for_embedded);
        assert!(plain_failure.algeon_error().is_none());
        assert_eq!(plain_failure.code(), ErrorCode::DataFusionPlanning);

        // Real adapter error wrapped in DataFusionError: classified for Flight and
        // retains its adapter identity and native facts in the original chain.
        let make_adapter_oom = || {
            Error::from_native(
                "algeon_datafusion.test.memory",
                "native query execution ran out of device memory",
                QueryError::new(
                    QueryErrorCode::DeviceOutOfMemory,
                    "query_engine.test.memory",
                    "physical device memory exhausted",
                ),
            )
        };
        let adapter_df: DataFusionError = make_adapter_oom().into();
        let recovered = adapter_df.find_algeon_error().expect("adapter error must remain recoverable");
        assert_eq!(recovered.code(), ErrorCode::DeviceOutOfMemory);
        assert_eq!(recovered.fact_value("native_code"), Some("device_out_of_memory"));
        let adapter_status =
            datafusion_error_to_status_for_operation(adapter_df, TEST_OPERATION, FailedStatement::Other);
        assert_eq!(adapter_status.code(), Code::ResourceExhausted);
        assert_error_metadata(&adapter_status, "device_out_of_memory", "resource_exhausted", "temporary");

        let adapter_failure = QueryFailure::from(make_adapter_oom());
        assert_eq!(adapter_failure.algeon_error().map(Error::code), Some(ErrorCode::DeviceOutOfMemory));
        assert_eq!(adapter_failure.code(), ErrorCode::DeviceOutOfMemory);

        // Flight-specific DDL context: DROP TABLE / DROP VIEW Execution errors map
        // to ObjectNotFound on Flight, while QueryFailure without DDL context keeps
        // Internal and neither invents an adapter identity.
        for sql in ["DROP TABLE missing_ddl_table", "DROP VIEW missing_ddl_view"] {
            let plan = context.state().create_logical_plan(sql).await.expect("DROP DDL parses to a logical plan");
            let statement = FailedStatement::of(&plan);
            assert_eq!(statement, FailedStatement::DropTableOrView, "{sql}");

            let ddl_error = DataFusionError::Execution("Table 'missing_ddl_table' doesn't exist.".into());
            assert!(ddl_error.find_algeon_error().is_none());
            let ddl_status = datafusion_error_to_status_for_operation(ddl_error, TEST_OPERATION, statement);
            assert_eq!(ddl_status.code(), Code::NotFound, "{sql}");
            assert_error_metadata(&ddl_status, "object_not_found", "not_found", "permanent");
        }

        let non_ddl_failure =
            QueryFailure::from(DataFusionError::Execution("Table 'missing_ddl_table' doesn't exist.".into()));
        assert!(non_ddl_failure.algeon_error().is_none());
        assert_eq!(non_ddl_failure.code(), ErrorCode::Internal);

        // An explicit adapter error still takes precedence under DropTableOrView context.
        let adapter_under_ddl: DataFusionError = Error::new(
            ErrorCode::SourceAccessDenied,
            "algeon_datafusion.server.flight.ddl",
            "catalog denied drop permission",
        )
        .into();
        assert!(adapter_under_ddl.find_algeon_error().is_some());
        let denied_status = datafusion_error_to_status_for_operation(
            adapter_under_ddl,
            TEST_OPERATION,
            FailedStatement::DropTableOrView,
        );
        assert_eq!(denied_status.code(), Code::PermissionDenied);
        assert_error_metadata(&denied_status, "source_access_denied", "permission_denied", "permanent");
    }

    fn assert_error_metadata(status: &Status, code: &str, kind: &str, error_status: &str) {
        assert_metadata_value(status, ERROR_CODE_METADATA_KEY, code);
        assert_metadata_value(status, ERROR_KIND_METADATA_KEY, kind);
        assert_metadata_value(status, ERROR_STATUS_METADATA_KEY, error_status);
    }

    fn assert_metadata_value(status: &Status, key: &'static str, expected: &str) {
        let actual = status.metadata().get(key).unwrap_or_else(|| panic!("{key} metadata must be present"));
        assert_eq!(actual.to_str().unwrap_or_else(|_| panic!("{key} metadata must be ASCII")), expected);
    }

    fn assert_no_diagnostic_fields(message: &str) {
        for needle in ["code=", "kind=", "status=", "operation=", "facts=", "source="] {
            assert!(!message.contains(needle), "client message leaked diagnostic field {needle}: {message}");
        }
    }
}
