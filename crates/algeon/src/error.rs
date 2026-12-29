//! One error taxonomy for the DataFusion adapter boundary.
//!
//! Adapter errors classify failures from DataFusion planning/execution,
//! native execution, cuDF calls made directly by the adapter, and native
//! engine errors wrapped at the adapter boundary. The stable
//! machine-readable [`ErrorCode`] is the contract; the human message is
//! diagnostic only. Native errors keep their original classification in
//! `native_*` facts while this layer maps them into adapter-level
//! [`ErrorCode`] values suitable for DataFusion.
//!
//! The boundary rules this module enforces are owned by
//! `website/docs/design/error-ownership.mdx`:
//!
//! - An [`Error`] crosses into DataFusion once, as `DataFusionError::External`,
//!   through `From`. There is no conversion back; `find_algeon_error` walks
//!   whatever DataFusion wrapped around it.
//! - A native `QueryError` is converted when it reaches the adapter, through
//!   `from_native`. `kind` and `status` are derived from `code`, never chosen
//!   per site.
//! - A candidate decline is a report outcome, never an error from here.
//! - Facts are raw unless a producer opts them into the log-safe projection.
//!   Caller schema names travel as [`ClientDetail`], outside `message()`,
//!   logs and `Debug`, because the Flight server logs the message verbatim.
//! - Ordinary DataFusion errors keep their identity; `classify` assigns them a
//!   server code without making them Algeon errors.
//! - [`Error::trusted_diagnostic`] is the adapter's trusted in-process
//!   projection. It renders raw facts, client detail and the source chain, so
//!   it is neither a client response nor log text.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    error::Error as StdError,
    fmt,
    sync::Arc,
};

use arrow::{datatypes::DataType, error::ArrowError};
use datafusion::{
    common::{DataFusionError, SchemaError},
    logical_expr::{DdlStatement, LogicalPlan},
    object_store::Error as ObjectStoreError,
    sql::sqlparser::parser::ParserError,
};
use query_planning::error::{QueryError, RAPIDS_LIBRARY_FACT, quote};
use query_runtime::{
    native_error::{cudf_message_fact, cudf_reported_requested_bytes, query_error_code_for_cudf_error},
    object_store_error::query_error_code_for_object_store_error,
};

#[cfg(feature = "server")]
mod bound_values;
pub(crate) mod client;
mod code;
mod failure;
mod rejection;

pub use code::{ErrorCode, ErrorKind, ErrorStatus};
use code::{code_for_native_error, kind_from_native};
pub use failure::{QueryFailure, QueryResult};
/// Native-engine error types, so a caller can downcast
/// [`Error::source_error`] to the `QueryError` this adapter linked without
/// depending on `algeon-query-planning` itself. A direct dependency on a
/// different version yields a distinct type that never matches the downcast.
pub use query_planning::error as native;
pub(crate) use rejection::{AMBIGUOUS_COLUMN, COLUMN_NOT_FOUND, REJECTION_SUMMARY_FACTS, type_names};

use crate::{gpu_coverage::QueryGpuRemedy, report::Blocking};

type BoxedSourceError = Box<dyn StdError + Send + Sync + 'static>;

const NATIVE_FACT_COLLISION_KEYS: &str = "native_fact_collision_keys";
/// Byte counts of a native memory failure. Numeric values contain no caller
/// text and are included in retained query diagnostics.
const NATIVE_MEMORY_FACT_KEYS: [&str; 4] =
    ["requested_allocation_bytes", "budget_bytes", "budget_peak_bytes", "budget_current_bytes"];
/// Native facts whose values come from a closed owner-written vocabulary and
/// are copied into the log-safe projection as they are.
const NATIVE_LOG_SAFE_FACT_KEYS: [&str; 1] = [RAPIDS_LIBRARY_FACT];
/// Facts of a native error that names the GPU function whose call it rejects.
/// The engine takes their values from a closed vocabulary. The `field` is a name
/// of the caller and stays out of the logs.
const NATIVE_CALL_FACT_KEYS: [&str; 4] = ["cugraph_operation", "function_name", "reason", "relation_role"];
const FACT_COLLISION_KEYS: &str = "fact_collision_keys";
const EMPTY_FACT_KEY: &str = "<empty>";
const FALLBACK_OPERATION: &str = "algeon_datafusion.error.unspecified_operation";
const FALLBACK_MESSAGE: &str = "Algeon DataFusion adapter error without a message";

/// Adapter result type used before conversion to `DataFusionError`.
pub type Result<T> = std::result::Result<T, Error>;

const MAX_SOURCE_CHAIN_DEPTH: usize = 32;
const MAX_SOURCE_CHAIN_MESSAGE_BYTES: usize = 512;
const MAX_SOURCE_CHAIN_BYTES: usize = 2_048;
const MAX_LOG_CAUSE_BYTES: usize = 512;
const MAX_LOG_SOURCE_PATH_BYTES: usize = 1_024;
const MAX_ALGEON_ERROR_TRAVERSAL_DEPTH: usize = 64;
const MAX_ALGEON_ERROR_TRAVERSAL_NODES: usize = 256;
const MAX_LOG_SAFE_FACT_COUNT: usize = 16;
pub(crate) const MAX_LOG_SAFE_FACT_VALUE_BYTES: usize = 256;
const MAX_LOG_SAFE_FACTS_RENDERED_BYTES: usize = 2_048;
pub(crate) const ERROR_FACTS_TRUNCATED_KEY: &str = "error_facts_truncated";
/// Lists the caller values that a capture leaves out or cuts.
const OMITTED_FACTS_KEY: &str = "omitted_facts";

/// Caller schema detail an error names.
///
/// Because these values contain caller column identifiers and schema types
/// (nested types print field names), they are excluded from operational logs,
/// [`fmt::Debug`], and [`Error::message`]. The Flight status text, the Flight
/// metadata allowlist, and query-stats capture read them from here.
#[derive(Clone, PartialEq, Eq)]
pub enum ClientDetail {
    /// A column whose Arrow type the configured GPU execution requirement
    /// cannot execute.
    UnsupportedColumn {
        /// Caller column identifier rejected by the execution requirement.
        name: String,
        /// Display form of the column's Arrow type, including nested field names.
        data_type: String,
        /// Semantic input role used in client-visible diagnostic facts.
        role: &'static str,
    },
    /// A relation field whose Arrow type a GPU function rejects.
    RelationField {
        /// SQL name of the GPU function.
        function_name: &'static str,
        /// Relation argument that supplies the field.
        relation_role: &'static str,
        /// Caller relation-field identifier rejected by a GPU function.
        field: String,
        /// Arrow type of the field in the caller's relation. `None` for a
        /// statement parameter without a cast, whose type is not known.
        actual_type: Option<DataType>,
        /// Arrow types to cast the field to, so that the function accepts it in
        /// this call. Empty when no type fits or when the accepted shapes are
        /// not a list of types; the message describes them.
        expected_types: Vec<DataType>,
        /// Whether a cast to at least one expected type can change a value.
        /// `None` when no type is accepted or the question has no answer, such
        /// as for a column that is not numeric.
        precision_loss_possible: Option<bool>,
    },
    /// A relation field that a GPU function requires and the relation lacks,
    /// that the relation has and the function does not declare, or whose values
    /// the function rejects while it runs. The `reason` fact tells which.
    RelationFieldName {
        /// SQL name of the GPU function.
        function_name: Cow<'static, str>,
        /// Relation argument that lacks or supplies the field.
        relation_role: Cow<'static, str>,
        /// Name of the field.
        field: String,
    },
    /// A field that native validation names.
    Field {
        /// Caller field identifier named by the rejection.
        name: String,
    },
    /// A column native validation or execution names.
    Column {
        /// Caller column identifier named by native validation or execution.
        name: String,
    },
    /// The difference between a relation's columns and the feature names a
    /// model stores. Each list is quoted, comma-separated, and shortened.
    FeatureNames {
        /// Model features the relation has no column for; empty when none.
        missing: String,
        /// Relation columns the model has no feature for; empty when none.
        extra: String,
    },
    /// Two columns that would have the same name in a function result.
    ResultColumns {
        /// The column that comes first in the result.
        first: String,
        /// The later column with the same name.
        second: String,
    },
    /// An input ORDER BY key that is not an output column of its input.
    OrderingKey {
        /// ORDER BY expression that could not bind to the input's output columns.
        name: String,
    },
    /// The plan element that keeps the configured GPU execution requirement
    /// from holding, as one line that can quote the caller's SQL and
    /// identifiers.
    BlockingSubject {
        /// Client-visible plan-element description, which may include SQL literals and identifiers.
        text: String,
    },
    /// DataFusion's own message for a statement it rejected. It can echo SQL
    /// tokens and list the fields of a relation, so it is the caller's status
    /// text while the adapter message stays a fixed sentence.
    DataFusionText {
        /// DataFusion's message, bounded like other foreign status text.
        text: String,
    },
    /// A column name that DataFusion could not resolve. The `reason` fact
    /// tells whether no relation or more than one has it.
    ColumnReference {
        /// The name with its qualifier, quoted where SQL needs quotes to keep
        /// it. DataFusion has already folded an unquoted name to lowercase.
        column: String,
        /// DataFusion's message, as in [`Self::DataFusionText`].
        text: String,
    },
    /// A GPU function that one relation calls more than once without an
    /// alias, so that the result columns have equal names.
    RepeatedFunctionCall {
        /// SQL name of the GPU function.
        function_name: String,
        /// DataFusion's message, as in [`Self::DataFusionText`].
        text: String,
    },
}

impl ClientDetail {
    /// Names each list in full up to ten entries and counts the rest.
    pub(crate) fn feature_names(missing: &[String], extra: &[String]) -> Self {
        const LISTED: usize = 10;
        let list = |names: &[String]| {
            let mut text = names.iter().take(LISTED).map(|name| format!("'{name}'")).collect::<Vec<_>>().join(", ");
            if names.len() > LISTED {
                text.push_str(&format!(" and {} more", names.len() - LISTED));
            }
            text
        };
        Self::FeatureNames { missing: list(missing), extra: list(extra) }
    }

    /// The detail as wire facts, under the keys query stats and Flight
    /// metadata carry.
    pub fn entries(&self) -> Vec<(&'static str, Cow<'_, str>)> {
        match self {
            Self::UnsupportedColumn { name, data_type, role } => vec![
                ("unsupported_column", name.into()),
                ("unsupported_column_type", data_type.into()),
                ("unsupported_column_role", (*role).into()),
            ],
            Self::RelationField {
                function_name,
                relation_role,
                field,
                actual_type,
                expected_types,
                precision_loss_possible,
            } => {
                let mut entries = vec![
                    ("function_name", (*function_name).into()),
                    ("relation_role", (*relation_role).into()),
                    ("field", field.into()),
                ];
                entries.extend(actual_type.as_ref().map(|data_type| ("actual_type", data_type.to_string().into())));
                if !expected_types.is_empty() {
                    entries.push(("expected_types", type_names(expected_types).to_string().into()));
                }
                entries
                    .extend(precision_loss_possible.map(|lossy| ("precision_loss_possible", lossy.to_string().into())));
                entries
            },
            Self::RelationFieldName { function_name, relation_role, field } => vec![
                ("function_name", function_name.as_ref().into()),
                ("relation_role", relation_role.as_ref().into()),
                ("field", field.into()),
            ],
            Self::Field { name } => vec![("field", name.into())],
            Self::Column { name } => vec![("column", name.into())],
            Self::FeatureNames { missing, extra } => [("missing_features", missing), ("extra_features", extra)]
                .into_iter()
                .filter(|(_, names)| !names.is_empty())
                .map(|(key, names)| (key, names.into()))
                .collect(),
            Self::ResultColumns { first, second } => {
                vec![("first_column", first.into()), ("second_column", second.into())]
            },
            Self::OrderingKey { name } => vec![("key", name.into())],
            Self::BlockingSubject { text } => vec![("blocking_subject", text.into())],
            // The status message is the only wire surface of this text.
            Self::DataFusionText { .. } => Vec::new(),
            Self::ColumnReference { column, .. } => vec![("column", column.into())],
            Self::RepeatedFunctionCall { function_name, .. } => vec![("function_name", function_name.into())],
        }
    }

    /// The wire fact `key` of this detail.
    pub fn value(&self, key: &str) -> Option<Cow<'_, str>> {
        self.entries().into_iter().find_map(|(entry, value)| (entry == key).then_some(value))
    }
}

impl fmt::Debug for ClientDetail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedColumn { role, .. } => {
                f.debug_struct("UnsupportedColumn").field("role", role).finish_non_exhaustive()
            },
            Self::RelationField { function_name, relation_role, .. } => f
                .debug_struct("RelationField")
                .field("function_name", function_name)
                .field("relation_role", relation_role)
                .finish_non_exhaustive(),
            Self::RelationFieldName { function_name, relation_role, .. } => f
                .debug_struct("RelationFieldName")
                .field("function_name", function_name)
                .field("relation_role", relation_role)
                .finish_non_exhaustive(),
            Self::Field { .. } => f.debug_struct("Field").finish_non_exhaustive(),
            Self::Column { .. } => f.debug_struct("Column").finish_non_exhaustive(),
            Self::FeatureNames { .. } => f.debug_struct("FeatureNames").finish_non_exhaustive(),
            Self::ResultColumns { .. } => f.debug_struct("ResultColumns").finish_non_exhaustive(),
            Self::OrderingKey { .. } => f.debug_struct("OrderingKey").finish_non_exhaustive(),
            Self::BlockingSubject { .. } => f.debug_struct("BlockingSubject").finish_non_exhaustive(),
            Self::DataFusionText { .. } => f.debug_struct("DataFusionText").finish_non_exhaustive(),
            Self::ColumnReference { .. } => f.debug_struct("ColumnReference").finish_non_exhaustive(),
            Self::RepeatedFunctionCall { .. } => f.debug_struct("RepeatedFunctionCall").finish_non_exhaustive(),
        }
    }
}

/// DataFusion error inspection helpers provided by algeon.
pub trait DataFusionErrorExt {
    /// Finds the first Algeon [`Error`] in this DataFusion error tree.
    ///
    /// Traversal is deterministic depth-first pre-order. Generic
    /// [`std::error::Error::source`] links are followed, while every
    /// [`DataFusionError::Collection`] branch is visited in collection order.
    /// The first match in that order is returned. Traversal is bounded
    /// defensively by both depth and total node count. A `None` result only
    /// means no Algeon error was found within that budget; it does not prove
    /// that branches beyond the budget contain no Algeon identity.
    fn find_algeon_error(&self) -> Option<&Error>;
}

impl DataFusionErrorExt for DataFusionError {
    fn find_algeon_error(&self) -> Option<&Error> {
        Error::find(self)
    }
}

fn find_algeon_error_in<'a>(
    error: &'a (dyn StdError + 'static),
    depth: usize,
    visited_nodes: &mut usize,
) -> Option<&'a Error> {
    if *visited_nodes >= MAX_ALGEON_ERROR_TRAVERSAL_NODES {
        return None;
    }
    *visited_nodes += 1;

    if let Some(error) = error.downcast_ref::<Error>() {
        return Some(error);
    }
    if depth >= MAX_ALGEON_ERROR_TRAVERSAL_DEPTH {
        return None;
    }

    if let Some(DataFusionError::Collection(errors)) = error.downcast_ref::<DataFusionError>() {
        return errors.iter().find_map(|error| find_algeon_error_in(error, depth + 1, visited_nodes));
    }

    error.source().and_then(|source| find_algeon_error_in(source, depth + 1, visited_nodes))
}

/// The statement whose DataFusion error [`classify`] maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FailedStatement {
    /// `DROP TABLE` or `DROP VIEW`. Neither reads table data, and DataFusion
    /// 56 reports every failure of both, including a catalog that cannot
    /// deregister the object, as its missing-object `Execution` error.
    DropTableOrView,
    /// Any other statement, or a failure before a statement was planned.
    Other,
}

impl FailedStatement {
    #[cfg_attr(
        not(feature = "server"),
        expect(dead_code, reason = "only the Flight statement boundary names a DDL statement")
    )]
    pub(crate) fn of(plan: &LogicalPlan) -> Self {
        match plan {
            LogicalPlan::Ddl(DdlStatement::DropTable(_) | DdlStatement::DropView(_)) => Self::DropTableOrView,
            _ => Self::Other,
        }
    }
}

/// Classifies a DataFusion error into the adapter code the Flight server reports.
///
/// An Algeon error anywhere in the tree takes precedence. Otherwise a typed
/// object-store error in the source chain maps to its source code, and the
/// deepest DataFusion error reached decides classification alongside the failing
/// statement. Traversal visits at most `MAX_SOURCE_CHAIN_DEPTH + 1` layers,
/// ensuring deep wrapper trees yield a defined code.
pub(crate) fn classify(error: &DataFusionError, statement: FailedStatement) -> ErrorCode {
    if let Some(adapter) = error.find_algeon_error() {
        return adapter.code();
    }
    let mut deepest = error;
    let mut object_store = None;
    let mut layer: Option<&(dyn StdError + 'static)> = Some(error);
    for _ in 0..=MAX_SOURCE_CHAIN_DEPTH {
        let Some(current) = layer else { break };
        if let Some(datafusion) = current.downcast_ref::<DataFusionError>() {
            deepest = datafusion;
        } else if let Some(shared) = current.downcast_ref::<Arc<DataFusionError>>() {
            deepest = shared.as_ref();
        } else if object_store.is_none() {
            object_store = current.downcast_ref::<ObjectStoreError>();
        }
        layer = current.source();
    }
    if let Some(object_store) = object_store {
        return code_for_native_error(query_error_code_for_object_store_error(object_store));
    }
    match deepest {
        DataFusionError::SQL(_, _) => ErrorCode::SqlParse,
        DataFusionError::Plan(_) | DataFusionError::Configuration(_) => ErrorCode::DataFusionPlanning,
        DataFusionError::SchemaError(schema, _) => match schema.as_ref() {
            SchemaError::FieldNotFound { .. } => ErrorCode::FieldNotFound,
            SchemaError::AmbiguousReference { .. }
            | SchemaError::DuplicateQualifiedField { .. }
            | SchemaError::DuplicateUnqualifiedField { .. } => ErrorCode::DataFusionPlanning,
        },
        DataFusionError::NotImplemented(_) => ErrorCode::UnsupportedOperator,
        DataFusionError::ResourcesExhausted(_) => ErrorCode::HostMemoryExhausted,
        DataFusionError::ExecutionJoin(join) if join.is_cancelled() => ErrorCode::Cancelled,
        DataFusionError::Execution(_) if statement == FailedStatement::DropTableOrView => ErrorCode::ObjectNotFound,
        DataFusionError::ArrowError(arrow, _) if matches!(arrow.as_ref(), ArrowError::DivideByZero) => {
            ErrorCode::InvalidRequest
        },
        // Other execution errors may include reader internals, so they stay
        // behind the generic `Internal` client surface.
        _ => ErrorCode::Internal,
    }
}

/// Machine-readable facts attached to an [`Error`].
///
/// Fact keys are static strings so they can be treated as a documented contract
/// by tests, reports, and callers. Values are stringified with [`ToString`].
/// Iteration is sorted by key because facts are stored in a [`BTreeMap`].
/// Raw lookup and iteration preserve every value. [`fmt::Debug`]
/// exposes only facts explicitly approved through [`Error::with_log_safe_fact`],
/// using the same sanitized and bounded projection as server observability.
///
/// Empty keys are ignored and duplicate inserts preserve the first value and
/// disclosure choice. Rejected keys are reported deterministically under
/// `fact_collision_keys`. The adapter reserves `cudf_*` for cuDF
/// classification and `native_*` for wrapped `query-engine` errors;
/// colliding native facts are reported under `native_fact_collision_keys`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Facts {
    values: BTreeMap<&'static str, FactValue>,
    collision_keys: BTreeSet<&'static str>,
}

#[derive(Clone, PartialEq, Eq)]
struct FactValue {
    value: String,
    log_safe: bool,
}

/// Sanitized, bounded facts approved for logs and retained diagnostics.
pub struct LogSafeFactProjection {
    entries: Vec<(&'static str, String)>,
    truncated: bool,
}

impl Facts {
    /// Creates an empty fact set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the string value for `key` when present.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(|fact| fact.value.as_str())
    }

    /// Iterates facts in sorted key order.
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, &str)> {
        self.values.iter().map(|(key, fact)| (*key, fact.value.as_str()))
    }

    fn remove(&mut self, key: &str) {
        self.values.remove(key);
    }

    fn insert(&mut self, key: &'static str, value: String) -> bool {
        self.insert_with_log_safety(key, value, false)
    }

    /// Inserts a fact approved by the caller for log disclosure.
    ///
    /// Empty or duplicate keys follow [`Facts`] collision rules. The reserved
    /// truncation marker is retained as raw data and cannot mark itself log-safe.
    pub fn insert_log_safe(&mut self, key: &'static str, value: String) {
        let _ = self.insert_log_safe_checked(key, value);
    }

    fn insert_log_safe_checked(&mut self, key: &'static str, value: String) -> bool {
        // The truncation marker is owned by the projection. A caller value under
        // this key is stored raw and never marked log-safe. Such a value cannot
        // spoof the synthetic retained marker.
        self.insert_with_log_safety(key, value, key != ERROR_FACTS_TRUNCATED_KEY)
    }

    fn insert_with_log_safety(&mut self, key: &'static str, value: String, log_safe: bool) -> bool {
        if key.is_empty() {
            self.record_collision(EMPTY_FACT_KEY);
            return false;
        }
        if key == FACT_COLLISION_KEYS || self.values.contains_key(key) {
            self.record_collision(key);
            return false;
        }
        self.values.insert(key, FactValue { value, log_safe });
        true
    }

    fn record_collision(&mut self, key: &'static str) {
        self.collision_keys.insert(key);
        let value = self.collision_keys.iter().copied().collect::<Vec<_>>().join(",");
        self.values.insert(FACT_COLLISION_KEYS, FactValue { value, log_safe: true });
    }

    /// Returns only disclosure-approved facts after sanitizing and applying count and byte bounds.
    ///
    /// The projection records truncation without modifying the stored raw facts.
    pub fn log_safe_projection(&self) -> LogSafeFactProjection {
        let safe_facts = self
            .values
            .iter()
            .filter(|(key, fact)| **key != ERROR_FACTS_TRUNCATED_KEY && fact.log_safe)
            .map(|(key, fact)| (*key, fact.value.as_str()))
            .collect::<Vec<_>>();
        let mut truncated = safe_facts.len() > MAX_LOG_SAFE_FACT_COUNT;
        let mut entries = Vec::with_capacity(safe_facts.len().min(MAX_LOG_SAFE_FACT_COUNT));
        let mut rendered_bytes = 0usize;

        for (key, raw_value) in safe_facts.into_iter().take(MAX_LOG_SAFE_FACT_COUNT) {
            let sanitized = sanitize_log_text(raw_value);
            let (mut value, value_truncated) = truncate_with_marker(&sanitized, MAX_LOG_SAFE_FACT_VALUE_BYTES);
            truncated |= value_truncated;

            let separator_bytes = usize::from(!entries.is_empty()) * 2;
            let fixed_bytes = separator_bytes.saturating_add(key.len()).saturating_add(1);
            let Some(value_budget) = MAX_LOG_SAFE_FACTS_RENDERED_BYTES
                .checked_sub(rendered_bytes)
                .and_then(|remaining| remaining.checked_sub(fixed_bytes))
            else {
                truncated = true;
                break;
            };
            let (total_capped_value, total_truncated) = truncate_with_marker(&value, value_budget);
            value = total_capped_value;
            truncated |= total_truncated;
            rendered_bytes = rendered_bytes.saturating_add(fixed_bytes).saturating_add(value.len());
            entries.push((key, value));
            if total_truncated {
                break;
            }
        }

        LogSafeFactProjection { entries, truncated }
    }

    /// Retained entries for query-caller-visible capture (query stats).
    ///
    /// Combines the log-safe operational projection with the error's
    /// [`ClientDetail`]. Detail values are raw caller schema identifiers: they
    /// are redacted and bounded like log-safe values, and keep their white space.
    /// A value with a control character is left out. The presence of the others
    /// discloses them to the query caller and does not claim log safety.
    /// `omitted_facts` lists the ones that are cut or left out, and a single
    /// `error_facts_truncated` marker covers either projection. Operational logs
    /// and [`fmt::Debug`] keep using [`Self::log_safe_projection`] without the
    /// detail.
    pub fn retained_capture_entries(&self, client_detail: Option<&ClientDetail>) -> Vec<(String, String)> {
        let details = client_detail.map(ClientDetail::entries).unwrap_or_default();
        self.capture_with(details.iter().map(|(key, value)| (*key, value.as_ref())))
    }

    /// The log-safe projection and the `caller_values` it does not have.
    fn capture_with<'a>(&self, caller_values: impl Iterator<Item = (&'static str, &'a str)>) -> Vec<(String, String)> {
        let safe = self.log_safe_projection();
        let mut entries =
            safe.entries.iter().map(|(key, value)| ((*key).to_string(), value.clone())).collect::<Vec<_>>();
        let mut omitted = Vec::new();
        for (key, raw) in caller_values {
            // A producer can approve a caller value for logs as well.
            if entries.iter().any(|(entry, _)| entry == key) {
                continue;
            }
            let (value, whole) = caller_value(raw);
            if !whole {
                omitted.push(key);
            }
            entries.extend(value.map(|value| (key.to_string(), value)));
        }
        if safe.truncated || !omitted.is_empty() {
            entries.push((ERROR_FACTS_TRUNCATED_KEY.to_string(), "true".to_string()));
        }
        if !omitted.is_empty() {
            entries.push((OMITTED_FACTS_KEY.to_string(), omitted.join(",")));
        }
        entries.sort_by(|left, right| left.0.cmp(&right.0));
        entries
    }
}

impl fmt::Debug for Facts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let projection = self.log_safe_projection();
        f.debug_struct("Facts")
            .field("values", &projection.entries)
            .field(ERROR_FACTS_TRUNCATED_KEY, &projection.truncated)
            .finish()
    }
}

impl LogSafeFactProjection {
    /// Copies sanitized entries for retained diagnostics, adding
    /// `error_facts_truncated=true` when any bound shortened the projection.
    pub fn retained_entries(&self) -> Vec<(String, String)> {
        let mut entries =
            self.entries.iter().map(|(key, value)| ((*key).to_string(), value.clone())).collect::<Vec<_>>();
        if self.truncated {
            entries.push((ERROR_FACTS_TRUNCATED_KEY.to_string(), "true".to_string()));
            entries.sort_by(|left, right| left.0.cmp(&right.0));
        }
        entries
    }

    /// Formats the sanitized entries as comma-separated `key=value` pairs.
    ///
    /// Returns `None` when no approved entries remain.
    pub fn rendered(&self) -> Option<String> {
        (!self.entries.is_empty())
            .then(|| self.entries.iter().map(|(key, value)| format!("{key}={value}")).collect::<Vec<_>>().join(", "))
    }

    /// Returns whether sanitization bounds omitted or shortened any approved fact.
    pub fn truncated(&self) -> bool {
        self.truncated
    }
}

/// A value for the query caller, which is not logged, and whether it is whole.
///
/// Statistics have one line for a fact, so a value with a line break or another
/// control character is `None`. Replacing the character would name another
/// column. Credentials and URIs are redacted as in logs.
fn caller_value(raw: &str) -> (Option<String>, bool) {
    if raw.contains(breaks_line) {
        return (None, false);
    }
    let sanitized = sanitize_log_text(raw);
    let collapsed = raw.split_whitespace().eq(sanitized.split_whitespace());
    let (value, cut) = truncate_with_marker(if collapsed { raw } else { &sanitized }, MAX_LOG_SAFE_FACT_VALUE_BYTES);
    (Some(value), !cut)
}

/// Whether `ch` cannot be part of a value that fills one line.
pub(crate) fn breaks_line(ch: char) -> bool {
    ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}')
}

fn sanitize_log_text(value: &str) -> String {
    let normalized = value.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.split_whitespace().any(is_credential_token) {
        return "<redacted-credential>".to_string();
    }
    normalized
        .split_whitespace()
        .map(|token| if token.contains("://") { "<redacted-uri>" } else { token })
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_credential_token(token: &str) -> bool {
    let token = token
        .trim_matches(|ch: char| matches!(ch, '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | '"' | '\''))
        .to_ascii_lowercase();
    let key = token.split_once(['=', ':']).map_or(token.as_str(), |(key, _)| key);
    let normalized_key = key.chars().filter(|ch| !matches!(ch, '-' | '_' | '.')).collect::<String>();
    matches!(
        normalized_key.as_str(),
        "authorization"
            | "proxyauthorization"
            | "cookie"
            | "setcookie"
            | "password"
            | "passwd"
            | "apikey"
            | "accesskey"
            | "secret"
            | "token"
            | "clientsecret"
            | "refreshtoken"
            | "awssecretaccesskey"
            | "secretaccesskey"
    )
}

fn truncate_with_marker(value: &str, max_bytes: usize) -> (String, bool) {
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

/// Byte counts available for a memory failure at the adapter boundary.
///
/// Native and cuDF snapshots can supply different subsets of these counts.
/// For string values added through [`Error::with_fact`], [`Facts`] keeps the
/// first value for each key. If it fails to parse as a `u64`, the count stays
/// absent even when a later duplicate is numeric. Operation identifiers stay
/// in [`Facts`] so they alone require no [`ErrorDetails`] allocation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct MemoryDiagnostics {
    pub(crate) requested_allocation_bytes: Option<u64>,
    pub(crate) budget_bytes: Option<u64>,
    pub(crate) budget_peak_bytes: Option<u64>,
    pub(crate) budget_current_bytes: Option<u64>,
}

impl MemoryDiagnostics {
    fn from_native(source: &QueryError) -> Self {
        let context = source.context();
        let usage = context.memory.as_ref().and_then(|memory| memory.usage);
        let mut memory = Self {
            requested_allocation_bytes: context.failed_allocation_bytes,
            budget_bytes: usage.map(|usage| usage.limit_bytes),
            budget_peak_bytes: usage.map(|usage| usage.peak_bytes),
            budget_current_bytes: usage.map(|usage| usage.current_bytes),
        };
        // Only raw string facts absent from typed `FailureContext` (such as
        // `QueryError::with_fact("budget_bytes", ...)` outside a budget scope)
        // are validated once at this boundary.
        for key in NATIVE_MEMORY_FACT_KEYS {
            if memory.byte_value(key).is_none()
                && let Some(raw) = source.fact_value(key)
            {
                memory.record_fact(key, raw);
            }
        }
        memory
    }

    fn from_cudf(source: &cudf::Error) -> Option<Self> {
        let mut memory = Self::default();
        if let Some(detail) = source.ffi_detail() {
            memory.requested_allocation_bytes = cudf_reported_requested_bytes(detail);
        }
        if let Some(usage) = source.budget_exhaustion().and_then(cudf::BudgetExhaustionDetail::query_usage) {
            memory.budget_bytes = Some(usage.allocation_limit_bytes);
            memory.budget_peak_bytes = Some(usage.peak_bytes);
            memory.budget_current_bytes = Some(usage.current_bytes);
        }
        (!memory.is_empty()).then_some(memory)
    }

    fn from_facts(facts: &Facts) -> Option<Self> {
        let mut memory = Self::default();
        for (key, value) in facts.iter() {
            if NATIVE_MEMORY_FACT_KEYS.contains(&key) {
                memory.record_fact(key, value);
            }
        }
        (!memory.is_empty()).then_some(memory)
    }

    fn is_empty(&self) -> bool {
        self.requested_allocation_bytes.is_none()
            && self.budget_bytes.is_none()
            && self.budget_peak_bytes.is_none()
            && self.budget_current_bytes.is_none()
    }

    fn byte_value(&self, key: &str) -> Option<u64> {
        match key {
            "requested_allocation_bytes" => self.requested_allocation_bytes,
            "budget_bytes" => self.budget_bytes,
            "budget_peak_bytes" => self.budget_peak_bytes,
            "budget_current_bytes" => self.budget_current_bytes,
            _ => None,
        }
    }

    fn byte_entries(&self) -> impl Iterator<Item = (&'static str, u64)> {
        [
            ("requested_allocation_bytes", self.requested_allocation_bytes),
            ("budget_bytes", self.budget_bytes),
            ("budget_peak_bytes", self.budget_peak_bytes),
            ("budget_current_bytes", self.budget_current_bytes),
        ]
        .into_iter()
        .filter_map(|(key, value)| value.map(|bytes| (key, bytes)))
    }

    fn record_fact(&mut self, key: &'static str, value: &str) {
        let parse_into = |slot: &mut Option<u64>| {
            if slot.is_none() {
                *slot = value.parse::<u64>().ok();
            }
        };
        match key {
            "requested_allocation_bytes" => parse_into(&mut self.requested_allocation_bytes),
            "budget_bytes" => parse_into(&mut self.budget_bytes),
            "budget_peak_bytes" => parse_into(&mut self.budget_peak_bytes),
            "budget_current_bytes" => parse_into(&mut self.budget_current_bytes),
            _ => {},
        }
    }
}

#[derive(Clone, Default)]
struct ErrorDetails {
    client_detail: Option<ClientDetail>,
    /// The plan element that keeps the final plan from running on the GPU.
    plan_blocking: Option<Blocking>,
    /// `plan_blocking` with its literals masked, for a statement whose
    /// parameter values became literals.
    masked_plan_blocking: Option<Blocking>,
    remedy: Option<QueryGpuRemedy>,
    memory_diagnostics: Option<MemoryDiagnostics>,
}

impl ErrorDetails {
    const fn is_empty(&self) -> bool {
        self.client_detail.is_none()
            && self.plan_blocking.is_none()
            && self.masked_plan_blocking.is_none()
            && self.remedy.is_none()
            && self.memory_diagnostics.is_none()
    }
}

fn record_memory_fact(slot: &mut Option<Box<ErrorDetails>>, key: &'static str, value: &str) {
    let mut memory = slot.as_mut().and_then(|details| details.memory_diagnostics.take()).unwrap_or_default();
    memory.record_fact(key, value);
    let updated = (!memory.is_empty()).then_some(memory);
    set_memory_diagnostics(slot, updated);
}

fn set_memory_diagnostics(slot: &mut Option<Box<ErrorDetails>>, memory: Option<MemoryDiagnostics>) {
    match (slot.as_mut(), memory) {
        (Some(details), Some(memory)) => details.memory_diagnostics = Some(memory),
        (None, Some(memory)) => {
            *slot = Some(Box::new(ErrorDetails { memory_diagnostics: Some(memory), ..ErrorDetails::default() }));
        },
        (Some(details), None) => {
            details.memory_diagnostics = None;
            if details.is_empty() {
                *slot = None;
            }
        },
        (None, None) => {},
    }
}

/// Structured adapter error with stable classification and facts.
///
/// [`fmt::Display`] renders only the human-facing [`Self::message`].
/// Machine policy must use the typed accessors (`code`, `kind`, `status`,
/// `operation`, fact lookups, `find_algeon_error`), never parsed text.
/// [`fmt::Debug`] renders diagnostic text containing only log-safe facts and
/// omits the underlying causal chain.
pub struct Error {
    code: ErrorCode,
    operation: &'static str,
    message: String,
    facts: Facts,
    /// Boxed so `Error` stays under clippy's `result_large_err` threshold and
    /// errors without detail or memory diagnostics perform no extra allocation.
    details: Option<Box<ErrorDetails>>,
    /// Set at most once; later `with_source` calls keep the first cause.
    source: Option<BoxedSourceError>,
}

/// Human diagnostics derived from an error source chain.
///
/// Retained query diagnostics should keep machine-readable fields (`code`,
/// `kind`, `status`, `operation`, facts) separate from human root-cause text.
/// This formatter walks `std::error::Error::source()` and renders each project
/// error by its human message. Structured `Display` output is not used. Each
/// layer's text is capped at `MAX_SOURCE_CHAIN_MESSAGE_BYTES` and the joined
/// chain at `MAX_SOURCE_CHAIN_BYTES`, both with `...` markers; the in-process
/// error is never rewritten. Server-side logs should use [`ErrorLogDiagnostics`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorSourceDiagnostics {
    chain: Option<String>,
    root_cause: Option<String>,
}

/// Bounded source diagnostics for privileged server-side logs.
///
/// This projection keeps only the deepest cause. Consumers that log the
/// boundary error's message separately may omit an identical cause. Full
/// source chains remain available through [`ErrorSourceDiagnostics`] for
/// retained diagnostics.
/// Local source paths are preserved for incident response; URI-shaped paths
/// and credential-bearing messages remain redacted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorLogDiagnostics {
    cause: Option<String>,
    source_path: Option<String>,
    truncated: bool,
}

impl ErrorLogDiagnostics {
    /// Builds log diagnostics from `error` and all of its sources.
    ///
    /// Each layer's text is truncated to the log cause budget before retention,
    /// bounding rendered message sizes across arbitrary foreign `Display`
    /// implementations. A foreign implementation can still spend memory
    /// producing its own message; that cost cannot be bounded externally.
    pub fn from_error(error: &(dyn StdError + 'static)) -> Self {
        Self::from_layers(error, |_| true)
    }

    /// [`Self::from_error`] for a failed statement: a layer whose message can
    /// quote the statement gives no cause.
    #[cfg_attr(not(feature = "server"), expect(dead_code, reason = "only the Flight boundary logs a statement"))]
    pub(crate) fn of_statement(error: &(dyn StdError + 'static)) -> Self {
        Self::from_layers(error, |layer| {
            let quotes = if let Some(error) = layer.downcast_ref::<Error>() {
                message_can_quote_statement(error)
            } else if let Some(error) = layer.downcast_ref::<QueryError>() {
                quotes_statement(kind_from_native(error.kind()))
            } else {
                false
            };
            !quotes
        })
    }

    fn from_layers(error: &(dyn StdError + 'static), states_cause: impl Fn(&(dyn StdError + 'static)) -> bool) -> Self {
        let mut current = Some(error);
        let mut cause = None;
        let mut diagnostics = Self { cause: None, source_path: None, truncated: false };
        for _ in 0..MAX_SOURCE_CHAIN_DEPTH {
            let Some(error) = current else {
                break;
            };
            if diagnostics.source_path.is_none() {
                diagnostics.set_source_path(diagnostic_source_path(error));
            }
            let (message, message_truncated) =
                truncate_with_marker(&log_diagnostic_error_message(error), MAX_LOG_CAUSE_BYTES);
            diagnostics.truncated |= message_truncated;
            if !message.is_empty() && states_cause(error) {
                cause = Some(message);
            }
            current = error.source();
        }
        let depth_truncated = current.is_some();
        let (cause, message_truncated) = match cause {
            Some(cause) => {
                let (cause, truncated) = truncate_with_marker(&cause, MAX_LOG_CAUSE_BYTES);
                (Some(cause), truncated)
            },
            None => (None, false),
        };
        diagnostics.cause = cause;
        diagnostics.truncated |= depth_truncated || message_truncated;
        diagnostics
    }

    /// Deepest bounded and redacted cause message.
    pub fn cause(&self) -> Option<&str> {
        self.cause.as_deref()
    }

    /// Input path associated with the failure, when present.
    pub fn source_path(&self) -> Option<&str> {
        self.source_path.as_deref()
    }

    /// Whether traversal or any projected diagnostic exceeded its log budget.
    pub fn truncated(&self) -> bool {
        self.truncated
    }

    fn set_source_path(&mut self, path: Option<&str>) {
        let Some(path) = path.map(str::trim).filter(|path| !path.is_empty()) else {
            return;
        };
        let path = if path.contains("://") { "<redacted-uri>" } else { path };
        let (path, truncated) = truncate_with_marker(path, MAX_LOG_SOURCE_PATH_BYTES);
        self.source_path = Some(path);
        self.truncated |= truncated;
    }
}

impl ErrorSourceDiagnostics {
    /// Builds diagnostics from `error` and all of its sources.
    pub fn from_error(error: &(dyn StdError + 'static)) -> Self {
        Self::from_iter(Some(error))
    }

    /// Builds diagnostics from an optional source, excluding the wrapper that
    /// already has explicit machine fields at the current boundary.
    pub fn from_source(source: Option<&(dyn StdError + 'static)>) -> Self {
        Self::from_iter(source)
    }

    /// Full source chain text, with adjacent duplicate messages removed.
    pub fn chain(&self) -> Option<&str> {
        self.chain.as_deref()
    }

    /// Deepest source message.
    pub fn root_cause(&self) -> Option<&str> {
        self.root_cause.as_deref()
    }

    /// Deepest source message when it adds information beyond the full chain.
    pub fn root_cause_when_distinct(&self) -> Option<&str> {
        match (self.chain(), self.root_cause()) {
            (Some(chain), Some(root_cause)) if chain != root_cause => Some(root_cause),
            _ => None,
        }
    }

    fn from_iter(mut current: Option<&(dyn StdError + 'static)>) -> Self {
        let mut messages = Vec::new();
        let mut chain_bytes = 0usize;
        let mut chain_dropped = false;
        for _ in 0..MAX_SOURCE_CHAIN_DEPTH {
            let Some(error) = current else {
                break;
            };
            // Truncate each layer's own text before retaining it: an extreme
            // but supported foreign `Display` must not make every projection
            // unbounded. Markers keep the cut observable; the in-process error
            // itself is never rewritten.
            let (message, _) = truncate_with_marker(&diagnostic_error_message(error), MAX_SOURCE_CHAIN_MESSAGE_BYTES);
            if !message.is_empty() && messages.last() != Some(&message) {
                chain_bytes = chain_bytes.saturating_add(message.len());
                if chain_bytes > MAX_SOURCE_CHAIN_BYTES {
                    chain_dropped = true;
                    break;
                }
                messages.push(message);
            }
            current = error.source();
        }
        let root_cause = messages.last().cloned();
        let chain = (!messages.is_empty()).then(|| {
            let joined = messages.join(": ");
            let (mut capped, truncated) = truncate_with_marker(&joined, MAX_SOURCE_CHAIN_BYTES);
            if chain_dropped && !truncated {
                capped = truncate_with_marker(&format!("{capped} ..."), MAX_SOURCE_CHAIN_BYTES).0;
            }
            capped
        });
        Self { chain, root_cause }
    }
}

impl Error {
    /// Finds the first adapter error, including through application wrappers
    /// and DataFusion collections. The same depth and node limits as
    /// [`DataFusionErrorExt::find_algeon_error`] apply. `None` means the
    /// search found no adapter identity within those limits.
    pub fn find<'a>(error: &'a (dyn StdError + 'static)) -> Option<&'a Self> {
        let mut visited_nodes = 0;
        find_algeon_error_in(error, 0, &mut visited_nodes)
    }

    /// Creates an adapter error with a stable operation id and message.
    ///
    /// `operation` should be a stable dotted identifier such as
    /// `algeon_datafusion.native_exec.execute`. `message` is human-facing
    /// diagnostic text. Add machine-readable context with [`Self::with_fact`].
    pub fn new(code: ErrorCode, operation: &'static str, message: impl Into<String>) -> Self {
        let message = message.into();
        let operation = if operation.is_empty() { FALLBACK_OPERATION } else { operation };
        let message = if message.is_empty() { FALLBACK_MESSAGE.to_string() } else { message };
        Self { code, operation, message, facts: Facts::new(), details: None, source: None }
    }

    /// Adds one machine-readable fact.
    ///
    /// `key` must be a non-empty static string and should be treated as part of
    /// the diagnostic contract once exposed. `value` is stringified with
    /// [`ToString`]. Empty keys are ignored. Duplicate keys preserve the first
    /// value and are recorded under `fact_collision_keys`. Facts added here
    /// remain raw and are hidden from logs, retained diagnostics, and
    /// [`Facts`]'s [`fmt::Debug`] output unless the caller instead makes the explicit
    /// [`Self::with_log_safe_fact`] disclosure choice.
    #[must_use]
    pub fn with_fact(mut self, key: &'static str, value: impl ToString) -> Self {
        if self.facts.insert(key, value.to_string())
            && NATIVE_MEMORY_FACT_KEYS.contains(&key)
            && let Some(stored) = self.facts.get(key)
        {
            record_memory_fact(&mut self.details, key, stored);
        }
        self
    }

    /// Adds a fact that may be projected into logs and retained diagnostics.
    ///
    /// Opts a fact into log and diagnostic projection under the disclosure policy.
    /// This method differs from [`Self::with_fact`] by permitting external visibility,
    /// and callers must restrict usage to bounded operational classifications that omit
    /// credentials, identifiers, paths, query literals, and sensitive payloads.
    /// Projections apply defensive redaction for URI and credential-like tokens
    /// alongside size limits, but sanitization does not replace careful classification.
    /// External or arbitrary facts must use [`Self::with_fact`] to remain hidden by default.
    ///
    /// Caller schema details (for example strict-rejection column names) are
    /// a [`ClientDetail`], never log-safe facts. The reserved
    /// `error_facts_truncated` key remains available through raw typed lookup,
    /// but cannot be opted into the projection; only the projection itself may
    /// emit that retained marker.
    /// Empty and duplicate keys follow [`Self::with_fact`]'s first-write
    /// collision policy.
    #[must_use]
    pub fn with_log_safe_fact(mut self, key: &'static str, value: impl ToString) -> Self {
        if self.facts.insert_log_safe_checked(key, value.to_string())
            && NATIVE_MEMORY_FACT_KEYS.contains(&key)
            && let Some(stored) = self.facts.get(key)
        {
            record_memory_fact(&mut self.details, key, stored);
        }
        self
    }

    /// Attaches the caller schema detail this error names, when none is
    /// attached yet.
    #[must_use]
    pub fn with_client_detail(mut self, detail: ClientDetail) -> Self {
        let details = self.details.get_or_insert_with(Box::default);
        if details.client_detail.is_none() {
            let kind = detail.blocking_kind();
            details.client_detail = Some(detail);
            if let Some(kind) = kind {
                return self.with_log_safe_fact("blocking_kind", kind);
            }
        }
        self
    }

    /// Replaces this error's fact set with an existing set, preserving its disclosure flags and collision evidence.
    pub fn with_preserved_facts(mut self, facts: Facts) -> Self {
        set_memory_diagnostics(&mut self.details, MemoryDiagnostics::from_facts(&facts));
        self.facts = facts;
        self
    }

    /// Copies classification, facts, client detail and typed memory diagnostics
    /// under a new boundary message without re-parsing facts.
    pub(crate) fn clone_with_message(&self, message: impl Into<String>) -> Self {
        let mut error = Self::new(self.code, self.operation, message);
        error.facts = self.facts.clone();
        error.details = self.details.clone();
        error
    }

    /// Attaches the source error when no source is already present.
    ///
    /// A second source is discarded so error decoration cannot replace the
    /// original causal chain.
    #[must_use]
    pub fn with_source<E>(mut self, source: E) -> Self
    where E: StdError + Send + Sync + 'static {
        if self.source.is_none() {
            self.source = Some(Box::new(source));
        }
        self
    }

    /// Attaches an already boxed source error when no source is already present.
    ///
    /// A second source is discarded so error decoration cannot replace the
    /// original causal chain.
    #[must_use]
    pub fn with_boxed_source(mut self, source: Box<dyn StdError + Send + Sync + 'static>) -> Self {
        if self.source.is_none() {
            self.source = Some(source);
        }
        self
    }

    /// Wraps a `cudf::Error` at the adapter boundary.
    ///
    /// `operation` should be the stable dotted id for the adapter operation that
    /// called cuDF, and `message` should describe the failure for humans. cuDF
    /// classification and a URI-redacted message are preserved as `cudf_*`
    /// facts.
    pub fn from_cudf(operation: &'static str, message: impl Into<String>, source: cudf::Error) -> Self {
        // Server I/O lifecycle wraps cuDF errors without a native QueryError. The
        // adapter derives the code from the runtime's single cuDF classification,
        // so only one mapping table exists, and retains typed FFI/budget byte
        // counts directly without round-tripping through string parsing.
        let code = code_for_native_error(query_error_code_for_cudf_error(&source));
        let memory = MemoryDiagnostics::from_cudf(&source);
        let mut error = Self::new(code, operation, message);
        error.facts.insert_log_safe(RAPIDS_LIBRARY_FACT, "cudf".to_string());
        error.facts.insert_log_safe("cudf_code", source.code().to_string());
        error.facts.insert_log_safe("cudf_kind", source.kind().to_string());
        error.facts.insert_log_safe("cudf_status", source.status().to_string());
        error.facts.insert_log_safe("cudf_operation", source.operation().to_string());
        if let Some(detail) = source.ffi_detail() {
            error.facts.insert_log_safe("failure_source", detail.failure_source.to_string());
            error.facts.insert_log_safe("allocation_alignment", detail.alignment.to_string());
            error.facts.insert_log_safe("cuda_status", detail.cuda_error.to_string());
        }
        if let Some(detail) = source.budget_exhaustion() {
            error.facts.insert("budget_operation", detail.operation().to_string());
        }
        if let Some(memory) = &memory {
            for (key, bytes) in memory.byte_entries() {
                error.facts.insert_log_safe(key, bytes.to_string());
            }
        }
        set_memory_diagnostics(&mut error.details, memory);
        match cudf_message_fact(&source) {
            Some(cudf_message) => error.with_fact("cudf_message", cudf_message),
            None => error,
        }
        .with_source(source)
    }

    /// Wraps an object-store failure the adapter met itself, with the source
    /// code the native classification assigns to it.
    #[cfg_attr(
        not(feature = "server"),
        expect(dead_code, reason = "only the server's DDL boundary reads object stores")
    )]
    pub(crate) fn from_object_store_error(
        operation: &'static str,
        message: impl Into<String>,
        source: ObjectStoreError,
    ) -> Self {
        let code = code_for_native_error(query_error_code_for_object_store_error(&source));
        Self::new(code, operation, message).with_source(source)
    }

    /// Wraps a native-engine error at the DataFusion adapter boundary.
    ///
    /// The adapter maps the native code into the closest [`ErrorCode`] and
    /// preserves the native classification under reserved facts: `native_code`,
    /// `native_kind`, `native_status`, `native_operation`, and the native
    /// diagnostic text under `native_message`. Native facts are copied
    /// unprefixed when they do not collide with adapter facts. If a native fact
    /// would overwrite an adapter/native classification fact, the adapter
    /// preserves the existing fact, skips the colliding native fact, and records
    /// the skipped keys in `native_fact_collision_keys`.
    ///
    /// `operation` should be the stable dotted id for the adapter operation, and
    /// `message` should be human-facing adapter context.
    pub(crate) fn from_native(operation: &'static str, message: impl Into<String>, source: QueryError) -> Self {
        let code = code_for_native_error(source.code());
        let typed_requested_bytes = source.context().failed_allocation_bytes;
        let memory = MemoryDiagnostics::from_native(&source);
        let mut error = Self::new(code, operation, message);
        error.facts.insert_log_safe("native_code", source.code().to_string());
        error.facts.insert_log_safe("native_kind", source.kind().to_string());
        error.facts.insert_log_safe("native_status", source.status().to_string());
        error.facts.insert_log_safe("native_operation", source.operation().to_string());
        error.facts.insert("native_message", source.message().to_string());
        let mut collision_keys = Vec::new();
        let rejects_a_call = source.wire_fact("function_name").is_some();
        for (key, value) in source.wire_facts() {
            if key == NATIVE_FACT_COLLISION_KEYS || error.facts.get(key).is_some() {
                collision_keys.push(key);
                continue;
            }
            if key == "requested_allocation_bytes" && typed_requested_bytes.is_some() {
                // Inserted once below from `FailureContext::failed_allocation_bytes`
                // so a raw fact cannot leak non-numeric text or format twice.
                continue;
            }
            if NATIVE_LOG_SAFE_FACT_KEYS.contains(&key)
                || (rejects_a_call && NATIVE_CALL_FACT_KEYS.contains(&key))
                || memory.byte_value(key).is_some()
            {
                error.facts.insert_log_safe(key, value.into_owned());
            } else {
                error.facts.insert(key, value.into_owned());
            }
        }
        if !collision_keys.is_empty() {
            error.facts.insert_log_safe(NATIVE_FACT_COLLISION_KEYS, collision_keys.join(","));
        }
        if let Some(bytes) = typed_requested_bytes {
            error.facts.insert_log_safe("requested_allocation_bytes", bytes.to_string());
        }
        set_memory_diagnostics(&mut error.details, (!memory.is_empty()).then_some(memory));
        error.with_rejected_values(&source).with_source(source)
    }

    /// [`Self::from_native`] whose adapter message also carries the native
    /// message and the allowlisted facts below.
    ///
    /// Used at boundaries whose consumers print only the outermost message
    /// (backend construction, device probing, composed admission), preserving
    /// the cause and actionable capacity numbers. Schema identifiers such as
    /// column and field names are isolated into [`ClientDetail`].
    pub(crate) fn from_native_with_blocking_diagnostics(
        operation: &'static str,
        message: impl Into<String>,
        source: QueryError,
    ) -> Self {
        // `field` and `column` name the caller's schema, so they travel as
        // client detail and stay out of the logged message.
        const CLIENT_FACTS: &[&str] = &[
            "device_ordinal",
            "stage",
            "phase",
            "allocation_limit_bytes",
            "physical_total_bytes",
            "configured_limit_bytes",
            "owned_capacity_bytes",
            "usable_capacity_bytes",
            "managed_capacity_bytes",
            "backend_reserve_bytes",
            "limit_bytes",
            "fallback_bytes",
            "schedule_reason",
            "sort_rejection_reason",
            "reason",
            "validation_reason",
            "relation_role",
            "training_rows",
            "non_finite_count",
            "infinite_count",
            "null_count",
            "occurrence_id",
            "node_id",
            "input_node_id",
            "left_rows",
            "right_rows",
            "output_rows",
            "input_row_multiplicity",
            "producer_row_count_upper_bound",
            "consumer_row_count_upper_bound",
            "max_compatible_managed_capacity_bytes",
            "minimum_compatible_required_floor_bytes",
            "minimum_compatible_dominant_owner",
            "minimum_compatible_dominant_owner_role",
            "minimum_compatible_dominant_owner_bytes",
            "minimum_compatible_dominant_owner_occurrence",
        ];
        let mut message = message.into();
        message.push_str(": ");
        message.push_str(source.message());
        let wire = source.wire_facts().collect::<BTreeMap<_, _>>();
        let facts = CLIENT_FACTS
            .iter()
            .filter_map(|key| wire.get(key).map(|value| format!("{key}={value}")))
            .collect::<Vec<_>>();
        if !facts.is_empty() {
            message.push_str(" [");
            message.push_str(&facts.join(", "));
            message.push(']');
        }
        let detail = match (wire.get("column"), wire.get("field")) {
            (Some(column), _) => Some(ClientDetail::Column { name: column.to_string() }),
            (None, Some(field)) => Some(ClientDetail::Field { name: field.to_string() }),
            (None, None) => None,
        };
        let error = Self::from_native(operation, message, source);
        match detail {
            Some(detail) => error.with_client_detail(detail),
            None => error,
        }
    }

    /// Returns the stable machine-readable adapter error code.
    pub fn code(&self) -> ErrorCode {
        self.code
    }

    /// Returns the coarse category derived from [`Self::code`].
    pub fn kind(&self) -> ErrorKind {
        self.code.kind()
    }

    /// Returns the retry/remediation status derived from [`Self::code`].
    pub fn status(&self) -> ErrorStatus {
        self.code.status()
    }

    /// Returns the stable dotted operation id that produced the error.
    pub fn operation(&self) -> &'static str {
        self.operation
    }

    /// Returns the human-facing diagnostic message.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Returns the sorted machine-readable fact set.
    pub fn facts(&self) -> &Facts {
        &self.facts
    }

    /// Returns one fact value by key.
    pub fn fact_value(&self, key: &str) -> Option<&str> {
        self.facts.get(key)
    }

    /// Caller schema detail this error names.
    pub fn client_detail(&self) -> Option<&ClientDetail> {
        self.details.as_deref().and_then(|details| details.client_detail.as_ref())
    }

    /// Typed memory-failure diagnostics preserved across adapter output
    /// boundaries (client messages, Flight metadata, logs and query stats).
    pub(crate) fn memory_diagnostics(&self) -> Option<&MemoryDiagnostics> {
        self.details.as_deref().and_then(|details| details.memory_diagnostics.as_ref())
    }

    /// Returns the underlying source error when one was attached.
    pub fn source_error(&self) -> Option<&(dyn StdError + 'static)> {
        self.source.as_deref().map(|source| source as &(dyn StdError + 'static))
    }

    /// Native cause of a failure converted at the engine boundary, or `None`
    /// for errors without an immediate native cause. Its context and raw facts
    /// are for trusted in-process inspection only.
    pub fn native_error(&self) -> Option<&QueryError> {
        self.source_error()?.downcast_ref()
    }

    /// Renders every diagnostic field of this error on one line.
    ///
    /// The line reads `code=… kind=… status=… operation=… message=…`, then
    /// `client_detail={…}` when [`Self::client_detail`] is present,
    /// `facts={…}` with every raw fact in key order, and `source=…` with the
    /// immediate source's `Display` when a source is attached. A native
    /// `QueryError` or `cudf::Error` source renders its own sources, so the
    /// line carries that chain once. Values that are not bare identifiers or
    /// paths are quoted as escaped string literals.
    ///
    /// This is a trusted in-process diagnostic. It contains raw facts, caller
    /// schema names and foreign source text, so it is not a client response
    /// and must not be written to operational logs, which use
    /// [`fmt::Debug`] and the log-safe projection.
    pub fn trusted_diagnostic(&self) -> String {
        let mut line = format!(
            "code={} kind={} status={} operation={} message={}",
            self.code.as_str(),
            self.kind().as_str(),
            self.status().as_str(),
            self.operation,
            quote(&self.message),
        );
        if let Some(detail) = self.client_detail() {
            line.push_str(" client_detail={");
            push_quoted_entries(&mut line, detail.entries());
            line.push('}');
        }
        line.push_str(" facts={");
        push_quoted_entries(&mut line, self.facts.iter());
        line.push('}');
        if let Some(source) = self.source_error() {
            line.push_str(" source=");
            line.push_str(&quote(&source.to_string()));
        }
        line
    }
}

fn push_quoted_entries<'k>(line: &mut String, entries: impl IntoIterator<Item = (&'k str, impl AsRef<str>)>) {
    for (index, (key, value)) in entries.into_iter().enumerate() {
        if index > 0 {
            line.push_str(", ");
        }
        line.push_str(key);
        line.push('=');
        line.push_str(&quote(value.as_ref()));
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let source = self.source.as_ref().map(|_| "<source omitted>");
        f.debug_struct("Error")
            .field("code", &self.code)
            .field("kind", &self.kind())
            .field("status", &self.status())
            .field("operation", &self.operation)
            .field("message", &self.message)
            .field("facts", &self.facts)
            .field("source", &source)
            .finish()
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source_error()
    }
}

// Adapter errors cross the DataFusion boundary as `External` so callers can
// downcast the boxed source back to `algeon::Error` and inspect code,
// kind, status, operation, facts, and source.
impl From<Error> for DataFusionError {
    fn from(error: Error) -> Self {
        Self::External(Box::new(error))
    }
}

fn diagnostic_error_message(error: &(dyn StdError + 'static)) -> String {
    if let Some(error) = error.downcast_ref::<Error>() {
        return normalize_diagnostic_message(error.message());
    }
    if let Some(error) = error.downcast_ref::<QueryError>() {
        return normalize_diagnostic_message(error.message());
    }
    if let Some(error) = error.downcast_ref::<DataFusionError>() {
        return datafusion_error_human_message(error);
    }
    normalize_diagnostic_message(&error.to_string())
}

fn log_diagnostic_error_message(error: &(dyn StdError + 'static)) -> String {
    // DataFusion's text, and the schema, parser and Arrow errors under it,
    // can echo SQL tokens, caller schema names and data values; it is
    // caller-visible only, so those layers contribute no log cause.
    if error.is::<DataFusionError>()
        || error.is::<Arc<DataFusionError>>()
        || error.is::<SchemaError>()
        || error.is::<ParserError>()
        || error.is::<ArrowError>()
    {
        return String::new();
    }
    let message = match rapids_error_message(error) {
        Some(message) => normalize_diagnostic_message(message),
        None => diagnostic_error_message(error),
    };
    sanitize_log_text(&message)
}

/// A RAPIDS library error's own message. Its `Display` also renders kind,
/// status, operation and context, which the wrapping error's facts carry.
fn rapids_error_message<'a>(error: &'a (dyn StdError + 'static)) -> Option<&'a str> {
    if let Some(error) = error.downcast_ref::<cudf::Error>() {
        return Some(error.message());
    }
    #[cfg(feature = "cugraph")]
    if let Some(error) = error.downcast_ref::<cugraph::Error>() {
        return Some(error.message());
    }
    #[cfg(feature = "cuvs")]
    if let Some(error) = error.downcast_ref::<cuvs::Error>() {
        return Some(error.message());
    }
    #[cfg(feature = "cuml")]
    if let Some(error) = error.downcast_ref::<cuml::Error>() {
        return Some(error.message());
    }
    None
}

fn diagnostic_source_path<'a>(error: &'a (dyn StdError + 'static)) -> Option<&'a str> {
    if let Some(error) = error.downcast_ref::<Error>() {
        return error.fact_value("path");
    }
    error.downcast_ref::<QueryError>().and_then(|error| error.fact_value("path"))
}

/// Returns human-facing text for the current DataFusion error layer.
///
/// DataFusion renders SQL parser errors with `Debug` in
/// [`DataFusionError::message`]. This extractor uses the parser's `Display`
/// representation so Rust enum syntax does not leak into diagnostics.
pub fn datafusion_error_human_message(error: &DataFusionError) -> String {
    match error {
        DataFusionError::Context(message, _) => normalize_diagnostic_message(message),
        DataFusionError::Diagnostic(diagnostic, _) => normalize_diagnostic_message(&diagnostic.message),
        DataFusionError::External(source) => diagnostic_error_message(source.as_ref()),
        DataFusionError::SQL(parser, _) => normalize_diagnostic_message(&parser.to_string()),
        DataFusionError::Collection(errors) => match errors.first() {
            Some(first) => {
                let first = datafusion_error_human_message(first);
                normalize_diagnostic_message(&format!("DataFusion error collection ({} errors): {first}", errors.len()))
            },
            None => "DataFusion error collection (0 errors)".to_string(),
        },
        DataFusionError::Shared(source) => datafusion_error_human_message(source.as_ref()),
        _ => normalize_diagnostic_message(&error.message()),
    }
}

/// Whether the message of `error` can contain names or values of the statement,
/// so that the log must not have it. The sentence of a DataFusion failure is
/// fixed, and its text is a client detail.
pub(crate) fn message_can_quote_statement(error: &Error) -> bool {
    quotes_statement(error.kind()) && error.message() != client::datafusion_failure_sentence(error.code())
}

/// Kinds of the rejections that say what is wrong with a statement.
fn quotes_statement(kind: ErrorKind) -> bool {
    matches!(kind, ErrorKind::NotFound | ErrorKind::Planning | ErrorKind::InvalidInput | ErrorKind::Unsupported)
}

fn normalize_diagnostic_message(message: &str) -> String {
    message.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests;
