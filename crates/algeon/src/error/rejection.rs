//! What a planning rejection names, and the change that lets the query plan.
//!
//! The rejected `EXPLAIN GPU` summary, `gpu_validate_call`, the Flight status
//! metadata and the query statistics all read these facts from the error, so
//! the producer of an error states them once and no surface parses a message.

use arrow::datatypes::DataType;
use serde_json::{Value, json};

use super::{ClientDetail, Error, client::client_actionable_kind};
#[cfg(feature = "server")]
use super::{ERROR_FACTS_TRUNCATED_KEY, MAX_LOG_SAFE_FACT_VALUE_BYTES, sanitize_log_text, truncate_with_marker};
use crate::{gpu_coverage::QueryGpuRemedy, report::Blocking};

/// `reason` of a column that its relation does not have.
pub(crate) const COLUMN_NOT_FOUND: &str = "column_not_found";
/// `reason` of a column name that more than one relation has.
pub(crate) const AMBIGUOUS_COLUMN: &str = "ambiguous_column";
/// `reason` of a GPU function that one relation calls twice without an alias.
pub(super) const FUNCTION_ALIAS_REQUIRED: &str = "function_alias_required";

const RELATION_FIELD: &str = "relation_field";
const COLUMN_REFERENCE: &str = "column_reference";
const REPEATED_FUNCTION_CALL: &str = "repeated_function_call";

/// Log-safe facts that describe the subject or the remedy of a rejection.
#[cfg(feature = "server")]
const REJECTION_FACTS: [&str; 3] = ["blocking_kind", "remedy_code", "remedy_kind"];

impl ClientDetail {
    /// The kind of [`Error::blocking`] for a detail that names a part of the
    /// query. The final-plan rejection states the kind of its plan element
    /// itself.
    pub(super) const fn blocking_kind(&self) -> Option<&'static str> {
        match self {
            Self::RelationField { .. } | Self::RelationFieldName { .. } => Some(RELATION_FIELD),
            Self::ColumnReference { .. } => Some(COLUMN_REFERENCE),
            Self::RepeatedFunctionCall { .. } => Some(REPEATED_FUNCTION_CALL),
            _ => None,
        }
    }
}

impl Error {
    /// Attaches the plan element that blocks GPU execution, as it is and with
    /// its literals masked. The text reaches the caller unless the error names
    /// a column, which has its own text.
    #[must_use]
    pub(crate) fn with_plan_blocking(mut self, blocking: Blocking, masked: Option<Blocking>) -> Self {
        let text = blocking.text().to_string();
        let kind = blocking.kind();
        let details = self.details.get_or_insert_with(Box::default);
        details.plan_blocking = Some(blocking);
        details.masked_plan_blocking = masked;
        self.with_client_detail(ClientDetail::BlockingSubject { text }).with_log_safe_fact("blocking_kind", kind)
    }

    /// Attaches the one change that is right for every query rejected for this
    /// reason. Its code and kind come from a fixed vocabulary and may be logged.
    #[must_use]
    pub(crate) fn with_remedy(mut self, remedy: QueryGpuRemedy) -> Self {
        self.details.get_or_insert_with(Box::default).remedy = Some(remedy);
        self.with_log_safe_fact("remedy_code", remedy.code).with_log_safe_fact("remedy_kind", remedy.kind.as_str())
    }

    /// The caller detail that a client surface may show: none for an error
    /// whose kind keeps its text on the server ([`client_actionable_kind`]).
    /// Every surface reads the detail, [`Self::blocking`] and [`Self::remedy`]
    /// through this check.
    pub(crate) fn visible_client_detail(&self) -> Option<&ClientDetail> {
        self.client_detail().filter(|_| client_actionable_kind(self))
    }

    /// The remedy, or `None` for an error of a masked kind.
    pub(crate) fn remedy(&self) -> Option<QueryGpuRemedy> {
        self.details.as_deref().and_then(|details| details.remedy).filter(|_| client_actionable_kind(self))
    }

    /// The `reason` every surface states: the fact of that name or, for a
    /// rejection that names a part of the query without one, the error code.
    pub(crate) fn rejection_reason(&self) -> Option<&str> {
        self.fact_value("reason").or_else(|| {
            self.visible_client_detail().and_then(ClientDetail::blocking_kind).map(|_| self.code().as_str())
        })
    }

    /// The facts that the query statistics keep for the query caller:
    /// [`Facts::retained_capture_entries`](super::Facts::retained_capture_entries),
    /// the reason, the text of [`Self::blocking`] and the sentence of the
    /// remedy.
    #[cfg(feature = "server")]
    pub(crate) fn retained_capture_entries(&self) -> Vec<(String, String)> {
        let mut entries = self.facts().retained_capture_entries(self.visible_client_detail());
        if !client_actionable_kind(self) {
            entries.retain(|(key, _)| !REJECTION_FACTS.contains(&key.as_str()));
        }
        let reason = self.rejection_reason().map(str::to_string);
        let subject = self.blocking().map(|blocking| blocking.text().to_string());
        let guidance = self.remedy().map(|remedy| remedy.guidance.to_string());
        let mut any_cut = false;
        for (key, value) in [("reason", reason), ("blocking_subject", subject), ("remedy", guidance)] {
            if let Some(value) = value.filter(|_| entries.iter().all(|(entry, _)| entry != key)) {
                let (value, cut) = truncate_with_marker(&sanitize_log_text(&value), MAX_LOG_SAFE_FACT_VALUE_BYTES);
                any_cut |= cut;
                entries.push((key.to_string(), value));
            }
        }
        if any_cut && entries.iter().all(|(key, _)| key != ERROR_FACTS_TRUNCATED_KEY) {
            entries.push((ERROR_FACTS_TRUNCATED_KEY.to_string(), "true".to_string()));
        }
        entries
    }

    /// The part of the query that planning rejected, or `None` when the error
    /// has no typed subject or is of a masked kind.
    pub(crate) fn blocking(&self) -> Option<Blocking> {
        if !client_actionable_kind(self) {
            return None;
        }
        if let Some(blocking) = self.details.as_deref().and_then(|details| details.plan_blocking.clone()) {
            return Some(blocking);
        }
        let detail = self.client_detail()?;
        let kind = detail.blocking_kind()?;
        let mut fields = vec![("reason", json!(self.rejection_reason()))];
        let text = match detail {
            ClientDetail::RelationField {
                function_name,
                relation_role,
                field,
                actual_type,
                expected_types,
                precision_loss_possible,
            } => {
                fields.extend([
                    ("function_name", json!(function_name)),
                    ("relation_role", json!(relation_role)),
                    ("field", json!(field)),
                    ("actual_type", json!(actual_type.to_string())),
                ]);
                if expected_types.is_empty() {
                    // A function that describes the accepted shapes in words.
                    fields.extend(self.fact_value("expected_type").map(|expected| ("expected_type", json!(expected))));
                } else {
                    fields.push(("expected_types", type_names(expected_types)));
                }
                fields.extend(precision_loss_possible.map(|lossy| ("precision_loss_possible", json!(lossy))));
                format!("field `{relation_role}.{field}` of {function_name} with Arrow type `{actual_type}`")
            },
            ClientDetail::RelationFieldName { function_name, relation_role, field } => {
                fields.extend([
                    ("function_name", json!(function_name)),
                    ("relation_role", json!(relation_role)),
                    ("field", json!(field)),
                ]);
                format!("field `{relation_role}.{field}` of {function_name}")
            },
            ClientDetail::ColumnReference { column, .. } => {
                fields.push(("column", json!(column)));
                format!("column `{column}`")
            },
            ClientDetail::RepeatedFunctionCall { function_name, .. } => {
                fields.push(("function_name", json!(function_name)));
                format!("repeated call of {function_name} without an alias")
            },
            _ => return None,
        };
        Some(Blocking::with_values(kind, text, fields))
    }
}

/// The types as an array of their Arrow names.
pub(crate) fn type_names(types: &[DataType]) -> Value {
    types.iter().map(ToString::to_string).collect()
}
