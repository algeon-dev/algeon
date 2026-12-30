//! Client-visible projection of adapter errors.
//!
//! The Flight SQL status boundary and the rejected `EXPLAIN GPU` summary show
//! a query caller the same code and text for one failed statement, so both read
//! them from here. The status message of a blocking plan element adds a pointer
//! to `EXPLAIN GPU`, which the summary omits. Text of the failure kinds whose
//! raw message stays on the server is replaced by a static message, and caller
//! schema identifiers and native diagnostic text join only the caller text,
//! never the logged one. Embedded callers receive no Flight-specific pointers.

use std::{borrow::Cow, collections::BTreeMap, ops::ControlFlow};

use cudf::ErrorCode as CudfErrorCode;
use datafusion::{
    common::{Column, DataFusionError, SchemaError, TableReference, utils::quote_identifier},
    sql::sqlparser::{
        ast::{Expr as SqlExpr, visit_expressions},
        dialect::GenericDialect,
        parser::Parser,
    },
};
use query_planning::error::bytes_with_gib;

use super::{
    AMBIGUOUS_COLUMN, COLUMN_NOT_FOUND, ClientDetail, DataFusionErrorExt, Error, ErrorCode, ErrorKind, FailedStatement,
    classify, datafusion_error_human_message, rejection::FUNCTION_ALIAS_REQUIRED, truncate_with_marker,
};
use crate::{
    gpu_coverage::{ALIAS_EACH_CALL, CAST_PARAMETER, QueryGpuRemedy},
    report::Blocking,
};

/// Operation of the temporary error that projects a foreign DataFusion error
/// without an Algeon identity.
const FOREIGN_FAILURE_OPERATION: &str = "algeon_datafusion.error.client_failure";
/// Operation of the rejection of a relation that calls a GPU function twice.
const REPEATED_CALL_OPERATION: &str = "algeon_datafusion.gpu_functions.repeated_call";

/// Status message of the failure kinds whose raw text stays server-side. The
/// query id travels in the `x-algeon-query-id` metadata of the same status.
pub(crate) const MASKED_INTERNAL_ERROR_MESSAGE: &str = "internal server error while processing the request; the full diagnostic is available through the GetQueryStats action for the query id in the x-algeon-query-id metadata";

/// Maximum bytes for a client status message derived from foreign
/// DataFusion text. Bounds what one extreme upstream `Display` can emit onto
/// the wire; the in-process error is never rewritten.
pub(crate) const MAX_CLIENT_DATAFUSION_MESSAGE_BYTES: usize = 2_048;

/// Maximum depth for DataFusion message traversal. Mirrors the
/// adapter chain budget used by `classify`: extraction always terminates,
/// returning the deepest node reached when the budget is exhausted.
const MAX_SERVER_DATAFUSION_TRAVERSAL_DEPTH: usize = 32;

/// Closing clause of the status message that names a blocking plan element. It
/// sends a caller who only has the status to the report, so the report omits it.
const BLOCKING_SUBJECT_POINTER: &str = "EXPLAIN GPU lists every blocking candidate";

/// Client text of a checked operation that cuDF rejected with its
/// `DivisionByZero` code, which covers these two causes.
const NATIVE_DIVISION_BY_ZERO: &str =
    "the query divides by zero or raises zero to a negative power in a row whose operands are not null";
/// Client text of Arrow's `DivideByZero`, which DataFusion returns for an
/// integer or decimal division or remainder.
const DATAFUSION_DIVISION_BY_ZERO: &str = "the query divides by zero in a row whose operands are not null";

/// What a query caller sees when a statement fails.
pub(crate) struct ClientFailure {
    pub(crate) code: ErrorCode,
    /// The Flight status message without its pointer to `EXPLAIN GPU`.
    pub(crate) text: String,
    /// The part of the query that planning rejected.
    pub(crate) blocking: Option<Blocking>,
    /// The one change that is right for every query rejected for this reason.
    pub(crate) remedy: Option<QueryGpuRemedy>,
    /// The reason and the parts of a function call that the status states.
    pub(crate) facts: BTreeMap<&'static str, String>,
}

/// The texts a query caller sees for one failure.
pub(crate) struct ClientMessage {
    /// The text without caller schema identifiers, which the boundary log may record.
    #[cfg_attr(
        all(not(feature = "server"), not(test)),
        expect(dead_code, reason = "only the Flight boundary logs the message")
    )]
    pub(crate) logged: String,
    /// The failure text a caller receives: `logged` plus the native
    /// diagnostic of a client-actionable failure and the caller schema detail
    /// the error names, without the closing pointer to `EXPLAIN GPU`.
    pub(crate) text: String,
    #[cfg_attr(not(feature = "server"), expect(dead_code, reason = "only the Flight boundary appends the pointer"))]
    pointer: Option<&'static str>,
}

impl ClientMessage {
    /// The message of the Flight status: `text` and, for a blocking plan
    /// element, the pointer to `EXPLAIN GPU`.
    #[cfg_attr(not(feature = "server"), expect(dead_code, reason = "only the Flight boundary builds a status"))]
    pub(crate) fn status_message(&self) -> String {
        match self.pointer {
            Some(pointer) => format!("{}; {pointer}", self.text),
            None => self.text.clone(),
        }
    }
}

/// Opening clause of every client text of a `final_plan_requirement_unsatisfied`
/// rejection. It names the server mode the caller configured, so the text
/// reads in the caller's terms rather than the planner's requirement name.
const NATIVE_REQUIRED_REJECTION: &str = "native_required mode rejected a plan that needs DataFusion CPU: ";

/// The texts the status boundary shows a query caller for `error`.
#[cfg(any(feature = "server", test))]
pub(crate) fn client_message(error: &Error) -> ClientMessage {
    render_message(error, MASKED_INTERNAL_ERROR_MESSAGE)
}

pub(super) fn embedded_message(error: &DataFusionError) -> String {
    render_failure(error, FailedStatement::Other, "internal error while processing the query").text
}

fn render_message(error: &Error, internal_message: &str) -> ClientMessage {
    let mut logged = client_status_message(error, internal_message);
    // The code of the rejecting library is typed and the sentence is fixed, so
    // both the caller and the log can have it.
    if error.fact_value("cudf_code") == Some(CudfErrorCode::DivisionByZero.to_string().as_str())
        && client_actionable_kind(error)
    {
        logged.push_str(&format!(": {NATIVE_DIVISION_BY_ZERO}"));
    }
    let status =
        client_native_message(error, &logged).map_or_else(|| logged.clone(), |native| format!("{logged}: {native}"));
    let detail = error.visible_client_detail();
    let mut text =
        detail.map_or_else(|| status.clone(), |detail| client_schema_detail_message(detail, error.remedy(), &status));
    if error.code() == ErrorCode::SizeOverflow
        && let Some(column) = error.fact_value("column")
    {
        text = size_overflow_message(error, Some(column));
    }
    if error.code() == ErrorCode::FinalPlanRequirementUnsatisfied {
        logged.insert_str(0, NATIVE_REQUIRED_REJECTION);
        text.insert_str(0, NATIVE_REQUIRED_REJECTION);
    }
    // `remedy` is static Algeon text naming the change that makes the call
    // succeed, set by the layer that knows the failing operation: the native
    // algorithm for a convergence failure, the cuGraph vertex mapping for a
    // memory cap failure. The client text renders it once, after the failure.
    let remedy = match (error.fact_value("remedy"), error.code()) {
        (Some(remedy), ErrorCode::AlgorithmDidNotConverge | ErrorCode::QueryMemoryLimitExceeded) => Some(remedy),
        (None, ErrorCode::AlgorithmDidNotConverge) => Some("change the convergence parameters"),
        (remedy, _) => remedy.filter(|_| client_actionable_kind(error)),
    };
    if let Some(remedy) = remedy {
        logged.push_str(&format!("; {remedy}"));
        text.push_str(&format!("; {remedy}"));
    }
    let pointer = matches!(detail, Some(ClientDetail::BlockingSubject { .. })).then_some(BLOCKING_SUBJECT_POINTER);
    ClientMessage { logged, text, pointer }
}

/// The native diagnostic the client text of `error` adds after `status`.
///
/// It is the `native_message` fact the Flight metadata projects under the same
/// [`client_actionable_kind`] gate, so the text discloses nothing the metadata
/// does not, and it stays out of the logged text because the fact is raw. It
/// joins only a status that passes the error's own message through, so a
/// fixed sentence such as a source failure's stays fixed. A message that
/// already quotes it, as [`Error::from_native_with_blocking_diagnostics`]
/// composes one, shows it once.
fn client_native_message<'a>(error: &'a Error, status: &str) -> Option<&'a str> {
    error
        .fact_value("native_message")
        .filter(|native| client_actionable_kind(error) && status == error.message() && !status.contains(native))
}

/// What a query caller sees when `error` fails a statement.
pub(crate) fn client_failure(error: &DataFusionError, statement: FailedStatement) -> ClientFailure {
    render_failure(error, statement, MASKED_INTERNAL_ERROR_MESSAGE)
}

fn render_failure(error: &DataFusionError, statement: FailedStatement, internal_message: &str) -> ClientFailure {
    let foreign;
    let adapter = match error.find_algeon_error() {
        Some(adapter) => adapter,
        None => {
            foreign = datafusion_failure(error, FOREIGN_FAILURE_OPERATION, statement);
            &foreign
        },
    };
    ClientFailure {
        code: adapter.code(),
        text: render_message(adapter, internal_message).text,
        blocking: adapter.blocking(),
        remedy: adapter.remedy(),
        facts: adapter.summary_facts(),
    }
}

impl Error {
    /// Gives a DataFusion error without an Algeon identity the server code
    /// [`classify`] assigns.
    ///
    /// The message is a fixed sentence for the code. DataFusion's own text can
    /// echo SQL tokens and list caller fields, so it travels as
    /// [`ClientDetail::DataFusionText`] to the status of the codes whose
    /// caller text it is, and the DataFusion error stays the source.
    #[cfg_attr(not(feature = "server"), expect(dead_code, reason = "only the Flight boundary builds a status"))]
    pub(crate) fn from_datafusion_error(
        error: DataFusionError,
        operation: &'static str,
        statement: FailedStatement,
    ) -> Self {
        datafusion_failure(&error, operation, statement).with_source(error)
    }
}

/// [`Error::from_datafusion_error`] without the source.
pub(crate) fn datafusion_failure(
    error: &DataFusionError,
    operation: &'static str,
    statement: FailedStatement,
) -> Error {
    let code = classify(error, statement);
    let adapter = Error::new(code, operation, datafusion_failure_sentence(code))
        .with_log_safe_fact("datafusion_error", datafusion_error_variant(error));
    if !datafusion_text_is_client_text(code) {
        return adapter;
    }
    let text = client_datafusion_error_message(error);
    let DataFusionError::SchemaError(schema, _) = effective_datafusion_error(error) else {
        return adapter.with_client_detail(ClientDetail::DataFusionText { text });
    };
    match schema.as_ref() {
        SchemaError::FieldNotFound { field, .. } => adapter
            .with_log_safe_fact("reason", COLUMN_NOT_FOUND)
            .with_client_detail(ClientDetail::ColumnReference { column: sql_name(field), text }),
        SchemaError::AmbiguousReference { field } => adapter
            .with_log_safe_fact("reason", AMBIGUOUS_COLUMN)
            .with_client_detail(ClientDetail::ColumnReference { column: sql_name(field), text }),
        _ => adapter.with_client_detail(ClientDetail::DataFusionText { text }),
    }
}

/// `column` as SQL that names it, with its qualifier.
fn sql_name(column: &Column) -> String {
    let qualifier = column.relation.iter().flat_map(|table| [table.catalog(), table.schema(), Some(table.table())]);
    let parts = qualifier.flatten().chain([column.name.as_str()]);
    parts
        .map(|part| if names_itself(part) { Cow::from(part) } else { quoted(part).into() })
        .collect::<Vec<_>>()
        .join(".")
}

fn quoted(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

/// Whether SQL reads `name` without quotes as this name. DataFusion folds an
/// unquoted name to lowercase, and the parser decides about the words of its
/// own: `null` is a value, `current_date` a call, `from` ends the list, and
/// `cube` starts a grouping set.
fn names_itself(name: &str) -> bool {
    if name.is_empty() || matches!(quote_identifier(name), Cow::Owned(_)) {
        return false;
    }
    let sql = format!("SELECT {name}, {name} FROM t WHERE {name} IS NULL GROUP BY {name} ORDER BY {name}");
    let mut read = 0;
    let _ = visit_expressions(&Parser::parse_sql(&GenericDialect {}, &sql).unwrap_or_default(), |expression| {
        read += usize::from(matches!(expression, SqlExpr::Identifier(identifier) if identifier.value == name));
        ControlFlow::<()>::Continue(())
    });
    read == 5
}

/// The failure of a statement in which one relation calls `function_name` more
/// than once without an alias. The caller established that from the parsed
/// statement; `error` only names the qualifier that two relations share.
pub(crate) fn repeated_call_failure(error: DataFusionError, function_name: &str) -> Error {
    let code = classify(&error, FailedStatement::Other);
    let text = format!(
        "{}. The statement calls {function_name} more than once without an alias; give each call its own alias, such \
         as {function_name}(...) AS a",
        client_datafusion_error_message(&error)
    );
    Error::new(code, REPEATED_CALL_OPERATION, datafusion_failure_sentence(code))
        .with_log_safe_fact("datafusion_error", datafusion_error_variant(&error))
        .with_log_safe_fact("reason", FUNCTION_ALIAS_REQUIRED)
        .with_client_detail(ClientDetail::RepeatedFunctionCall { function_name: function_name.to_string(), text })
        .with_remedy(ALIAS_EACH_CALL)
        .with_source(error)
}

/// The qualifier that two relations of one join share, when that is why
/// `error` found a duplicate column.
pub(crate) fn repeated_qualifier(error: &DataFusionError) -> Option<&TableReference> {
    match effective_datafusion_error(error) {
        DataFusionError::SchemaError(schema, _) => match schema.as_ref() {
            SchemaError::DuplicateQualifiedField { qualifier, .. } => Some(qualifier),
            _ => None,
        },
        _ => None,
    }
}

/// Codes whose status text is DataFusion's message for the statement.
fn datafusion_text_is_client_text(code: ErrorCode) -> bool {
    matches!(
        code,
        ErrorCode::SqlParse
            | ErrorCode::FieldNotFound
            | ErrorCode::ObjectNotFound
            | ErrorCode::DataFusionPlanning
            | ErrorCode::UnsupportedOperator
            | ErrorCode::Cancelled
    )
}

pub(super) fn datafusion_failure_sentence(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::SqlParse => "the statement is not valid SQL",
        ErrorCode::FieldNotFound => "a referenced field is not in its relation",
        ErrorCode::ObjectNotFound => "the statement names an object that does not exist",
        ErrorCode::DataFusionPlanning => "DataFusion rejected the statement during planning",
        ErrorCode::UnsupportedOperator => "DataFusion does not implement a feature the statement uses",
        ErrorCode::Cancelled => "the statement was cancelled",
        // The only DataFusion failure that `classify` gives this code.
        ErrorCode::InvalidRequest => DATAFUSION_DIVISION_BY_ZERO,
        ErrorCode::HostMemoryExhausted => "DataFusion's host memory pool rejected a reservation",
        ErrorCode::SourceAccessDenied => "object storage denied access",
        ErrorCode::SourceUnauthenticated => "object storage rejected the credentials",
        ErrorCode::SourceObjectNotFound => "a source object does not exist",
        ErrorCode::SourceTemporaryFailure => "object storage failed temporarily",
        ErrorCode::SourceDependencyFailure => "object storage failed",
        _ => "DataFusion failed while processing the statement",
    }
}

/// Variant of the outermost DataFusion error, a log-safe classification.
pub(crate) fn datafusion_error_variant(error: &DataFusionError) -> &'static str {
    match error {
        DataFusionError::ArrowError(_, _) => "arrow",
        DataFusionError::IoError(_) => "io",
        DataFusionError::SQL(_, _) => "sql",
        DataFusionError::NotImplemented(_) => "not_implemented",
        DataFusionError::Internal(_) => "internal",
        DataFusionError::Plan(_) => "plan",
        DataFusionError::Configuration(_) => "configuration",
        DataFusionError::SchemaError(_, _) => "schema",
        DataFusionError::Execution(_) => "execution",
        DataFusionError::ExecutionJoin(_) => "execution_join",
        DataFusionError::ResourcesExhausted(_) => "resources_exhausted",
        DataFusionError::External(_) => "external",
        DataFusionError::Context(_, _) => "context",
        DataFusionError::Diagnostic(_, _) => "diagnostic",
        DataFusionError::Collection(_) => "collection",
        DataFusionError::Shared(_) => "shared",
        DataFusionError::Ffi(_) => "ffi",
        _ => "other",
    }
}

fn client_status_message(error: &Error, internal_message: &str) -> String {
    match error.code() {
        // The native layer supplies `remedy` with the parameters to change for the algorithm.
        // Only a solver with one tolerance reports it. An error of a statement with bound values
        // has none of these counts and options.
        ErrorCode::AlgorithmDidNotConverge => {
            let mut message =
                format!("{} did not converge", error.fact_value("algorithm").unwrap_or("the native algorithm"));
            if let Some(iterations) = error.fact_value("iterations") {
                message.push_str(&format!(" after {iterations} iterations"));
            }
            let options = ["max_iterations", "tolerance"]
                .into_iter()
                .filter_map(|option| error.fact_value(option).map(|value| format!("{option}={value}")))
                .collect::<Vec<_>>();
            if !options.is_empty() {
                message.push_str(&format!(" ({})", options.join(", ")));
            }
            message
        },
        ErrorCode::SqlParse
        | ErrorCode::FieldNotFound
        | ErrorCode::ObjectNotFound
        | ErrorCode::DataFusionPlanning
        | ErrorCode::SourceChanged => error.message().to_string(),
        ErrorCode::SourceAccessDenied => "object storage access denied while processing the request".to_string(),
        ErrorCode::SourceUnauthenticated => {
            "object storage credentials are missing or invalid while processing the request".to_string()
        },
        ErrorCode::SourceObjectNotFound => {
            "object storage object was not found while processing the request".to_string()
        },
        ErrorCode::SourceTemporaryFailure => {
            "temporary object storage failure while processing the request; retry later".to_string()
        },
        ErrorCode::ServiceOverloaded => "service overloaded; retry later".to_string(),
        // Resource messages never promise that an unchanged retry will
        // succeed: only confirmed admission overload (above) describes queue
        // pressure. Cap, shape, and physical failures name the change the
        // caller must make. Execution failures point at the sealed attempt
        // report and grant no retry permission from the `Temporary` status or
        // the gRPC `RESOURCE_EXHAUSTED` code.
        ErrorCode::QueryMemoryLimitExceeded => format!(
            "query memory cap exceeded{}. Reduce what the failing operation holds (filter or project earlier, split the query) or raise `admission.device_profiles.default_query_limit_bytes` for the device; resubmitting the request unchanged fails again",
            memory_failure_detail(error).unwrap_or_else(|| format!(": {}", error.message()))
        ),
        ErrorCode::QueryBudgetUnavailable => format!(
            "query budget cannot fit on any eligible device: {}. Request a smaller query cap or wait for device capacity to free; do not retry the same request unchanged",
            error.message()
        ),
        ErrorCode::SizeOverflow => size_overflow_message(error, None),
        ErrorCode::HostMaterializationLimitExceeded => format!(
            "one result row exceeds the configured host materialization limit: {}. Narrow the request or raise the limit; retrying the same request unchanged cannot succeed",
            error.message()
        ),
        ErrorCode::HostStagingLimitExceeded => format!(
            "host staging exceeded its configured byte ceiling: {}. Narrow the request or raise the ceiling; retrying the same request unchanged cannot succeed",
            error.message()
        ),
        ErrorCode::FlightFrameTooLarge => format!(
            "one row exceeds the Flight message limit: {}. Project a smaller value; retrying the same request unchanged cannot succeed",
            error.message()
        ),
        ErrorCode::HostMemoryExhausted => format!(
            "host memory pool exhausted while processing the request: {}. Reduce query resource usage; retrying the same request unchanged may fail again",
            error.message()
        ),
        ErrorCode::DeviceOutOfMemory | ErrorCode::DeviceAllocationFailed => format!(
            "device memory exhausted{}. Reduce what the failing operation holds (filter or project earlier, split the query) and consult the sealed attempt report for retry guidance; resubmitting the request unchanged may fail again",
            memory_failure_detail(error)
                .unwrap_or_else(|| format!(" while processing the request: {}", error.message()))
        ),
        ErrorCode::MemoryReservationFailed => format!(
            "device memory exhausted while processing the request: {}. Reduce query resource usage and consult the sealed attempt report for retry guidance; retrying the same request unchanged may fail again",
            error.message()
        ),
        _ if error.kind() == ErrorKind::ResourceExhausted => format!(
            "resource exhausted while processing the request: {}. Change the request to use fewer resources; do not retry the same request unchanged",
            error.message()
        ),
        _ if matches!(
            error.kind(),
            ErrorKind::Execution | ErrorKind::DependencyFailure | ErrorKind::InvariantViolation | ErrorKind::Internal
        ) =>
        {
            internal_message.to_string()
        },
        _ => error.message().to_string(),
    }
}

/// Names the native operation and the allocator facts of a memory failure:
/// the requested bytes, the allocation peak, and the query grant. The peak
/// stands in for the bytes held when the allocation failed. A current-usage
/// sample is taken after the failing operation released its working set, so
/// it would not add up with the request against the grant. The native layers
/// copy these numbers and operation identifiers onto the error; no foreign
/// text enters the message. Returns `None` when the error carries none of
/// them.
fn memory_failure_detail(error: &Error) -> Option<String> {
    let memory = error.memory_diagnostics();
    let clauses = memory
        .map(|memory| {
            [
                memory.requested_allocation_bytes.map(|value| format!("it requested {}", bytes_with_gib(value))),
                memory.budget_peak_bytes.map(|value| format!("the allocation peak was {}", bytes_with_gib(value))),
                memory.budget_bytes.map(|value| format!("the query grant is {}", bytes_with_gib(value))),
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let location = error
        .fact_value("native_operation")
        .or_else(|| error.fact_value("budget_operation"))
        .map(|operation| format!(" in {operation}"));
    if clauses.is_empty() && location.is_none() {
        return None;
    }
    let figures = match clauses.as_slice() {
        [] => String::new(),
        [only] => format!(": {only}"),
        [first, second] => format!(": {first} and {second}"),
        [init @ .., last] => format!(": {}, and {last}", init.join(", ")),
    };
    Some(format!("{}{figures}", location.unwrap_or_default()))
}

/// Client text of a size overflow. When the native layers recorded the
/// per-column element limit a read or an intermediate result exceeded, the
/// text names the element count, the limit and the change that fits under it:
/// smaller Parquet row groups when one row group alone exceeds the limit,
/// otherwise a filter or a split at the row cap. A join concatenation names its
/// node, chunk count and build side. `column` is the caller's column name,
/// which joins only the wire text. Counts, node ids and sides are parsed, so no
/// foreign text enters the message.
fn size_overflow_message(error: &Error, column: Option<&str>) -> String {
    const NO_RETRY: &str = "retrying the same request unchanged cannot succeed";
    let count = |key: &str| error.fact_value(key).and_then(|value| value.parse::<u64>().ok());
    let (Some(elements), Some(limit)) = (count("element_count"), count("element_limit")) else {
        return format!(
            "result size computation overflowed the platform range: {}. Change the request shape to produce a smaller result; {NO_RETRY}",
            error.message()
        );
    };
    let subject = column.map_or_else(|| "one column".to_string(), |column| format!("column `{column}`"));
    let site = size_overflow_site(error);
    if let Some(rows) = count("max_row_group_rows") {
        return format!(
            "one Parquet row group of {subject} decodes to {elements} elements, above the limit of {limit} elements per column. Rewrite the file with row groups of at most {rows} rows; {NO_RETRY}"
        );
    }
    match count("row_cap") {
        Some(row_cap) => format!(
            "{subject} would hold {elements} elements in one relation or intermediate result{site}, above the limit of {limit} elements per column; at its width at most {row_cap} rows fit. Filter the input, or split the relation (for example a UNION ALL of calls over row ranges) so each part holds at most {row_cap} rows; {NO_RETRY}"
        ),
        None => format!(
            "{subject} would hold {elements} elements in one relation or intermediate result{site}, above the limit of {limit} elements per column. Filter the input, or split the relation (for example a UNION ALL of calls over row ranges); {NO_RETRY}"
        ),
    }
}

/// The plan node and chunk count of the concatenation that overflowed, as a
/// parenthesized clause, or an empty string when the error carries none. The
/// node id is `n` and its index, the side is `left` or `right`, and the chunk
/// count is a number; any other value is left out.
fn size_overflow_site(error: &Error) -> String {
    let node = error
        .fact_value("node_id")
        .filter(|node| node.strip_prefix('n').is_some_and(|index| index.parse::<u64>().is_ok()));
    let Some(node) = node else {
        return String::new();
    };
    let mut parts = vec![format!("plan node {node}")];
    if let Some(side) = error.fact_value("build_side").filter(|side| matches!(*side, "left" | "right")) {
        parts.push(format!("build side {side}"));
    }
    if let Some(chunks) = error.fact_value("chunk_count").and_then(|chunks| chunks.parse::<u64>().ok()) {
        parts.push(format!("{chunks} chunks concatenated"));
    }
    format!(" ({})", parts.join(", "))
}

/// Client text for rejections that name the caller's own schema identifiers.
///
/// Owners keep column and field names and their Arrow types out of
/// `Error::message()`, which the boundary log records verbatim, and attach
/// them as a [`ClientDetail`]. The text is composed here, so the identifiers
/// reach the query caller and never the log. Kinds whose client text is
/// generic keep it generic.
fn client_schema_detail_message(detail: &ClientDetail, remedy: Option<QueryGpuRemedy>, client_message: &str) -> String {
    match detail {
        ClientDetail::UnsupportedColumn { name, data_type, role } => {
            format!("GPU execution does not support {role} column `{name}` with Arrow type `{data_type}`")
        },
        ClientDetail::RelationField { field, actual_type: Some(actual_type), .. } => {
            format!("{client_message} (field '{field}' has Arrow type `{actual_type}`)")
        },
        ClientDetail::RelationField { field, actual_type: None, .. } => {
            // A cast does not answer every rejection of such a parameter.
            let advice = if remedy == Some(CAST_PARAMETER) { "; cast the parameter in the SQL" } else { "" };
            format!("{client_message} (field '{field}' is a statement parameter without a type{advice})")
        },
        // A function names a column it requires in its message, which is not
        // caller text.
        ClientDetail::RelationFieldName { field, .. } if client_message.contains(&format!("'{field}'")) => {
            client_message.to_string()
        },
        ClientDetail::RelationFieldName { field: name, .. } | ClientDetail::Field { name } => {
            format!("{client_message} (field '{name}')")
        },
        ClientDetail::Column { name } => format!("{client_message} (column '{name}')"),
        ClientDetail::FeatureNames { missing, extra } => {
            let missing = (!missing.is_empty()).then(|| format!("missing from the input: {missing}"));
            let extra = (!extra.is_empty()).then(|| format!("not in the model: {extra}"));
            format!("{client_message} ({})", [missing, extra].into_iter().flatten().collect::<Vec<_>>().join("; "))
        },
        ClientDetail::ResultColumns { first, second } => {
            format!("{client_message} (first column: {first}; second column: {second})")
        },
        ClientDetail::OrderingKey { name } => format!("{client_message} (ORDER BY key '{name}')"),
        ClientDetail::BlockingSubject { text } => format!("GPU execution does not support {text}"),
        ClientDetail::DataFusionText { text }
        | ClientDetail::ColumnReference { text, .. }
        | ClientDetail::RepeatedFunctionCall { text, .. } => text.clone(),
    }
}

/// Whether the error's kind is a client-actionable validation kind, whose
/// caller detail and raw native diagnostic text (the `native_message`
/// trailer) may cross the Flight boundary.
///
/// `native_message` remains trusted in-process diagnosis, but its key being
/// allowlisted must not by itself publish raw text: internal, execution,
/// dependency, invariant, and resource failures stay generic on the wire.
pub(crate) fn client_actionable_kind(error: &Error) -> bool {
    matches!(
        error.kind(),
        ErrorKind::Cancelled
            | ErrorKind::NotFound
            | ErrorKind::PermissionDenied
            | ErrorKind::Unauthenticated
            | ErrorKind::Planning
            | ErrorKind::InvalidInput
            | ErrorKind::Unsupported
    )
}

pub(crate) fn client_datafusion_error_message(error: &DataFusionError) -> String {
    let effective = effective_datafusion_error(error);
    let human_message = datafusion_error_human_message(effective);
    let message = match effective {
        DataFusionError::SQL(_, _) => format!("invalid SQL statement: {human_message}"),
        _ => human_message,
    };
    // Foreign upstream text enters the client message here; cap what one
    // extreme `Display` can emit onto the wire. The in-process error keeps its
    // full text for trusted diagnosis.
    truncate_with_marker(message.as_str(), MAX_CLIENT_DATAFUSION_MESSAGE_BYTES).0
}

/// Resolves the effective DataFusion error following the same wrapper
/// precedence as [`classify`]: `Context`/`Diagnostic` unwrap, `Collection`
/// follows the first branch, `Shared` unwraps.
///
/// Traversal is iterative with an explicit depth budget so an extreme but
/// supported wrapper tree always terminates with a defined error. When the
/// budget is exhausted the deepest node reached is returned; callers must not
/// treat the result as proof that deeper layers hold no other variant.
fn effective_datafusion_error(error: &DataFusionError) -> &DataFusionError {
    let mut current = error;
    for _ in 0..MAX_SERVER_DATAFUSION_TRAVERSAL_DEPTH {
        match current {
            DataFusionError::Context(_, source) | DataFusionError::Diagnostic(_, source) => current = source.as_ref(),
            DataFusionError::Collection(errors) => match errors.first() {
                Some(first) => current = first,
                None => break,
            },
            DataFusionError::Shared(source) => current = source.as_ref(),
            _ => break,
        }
    }
    current
}
