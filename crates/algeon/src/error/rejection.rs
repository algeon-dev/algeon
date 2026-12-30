//! What a planning rejection names, and the change that lets the query plan.
//!
//! The rejected `EXPLAIN GPU` summary, `gpu_validate_call`, the Flight status
//! metadata and the query statistics all read these facts from the error, so
//! the producer of an error states them once and no surface parses a message.

use std::{borrow::Cow, collections::BTreeMap};

use arrow::datatypes::DataType;
use query_planning::error::QueryError;
use serde_json::{Value, json};

use super::{ClientDetail, Error, client::client_actionable_kind};
use crate::{
    gpu_coverage::{CAST_PARAMETER, QueryGpuRemedy, remedy_of_rejected_values},
    report::Blocking,
};

/// `reason` of a column that its relation does not have.
pub(crate) const COLUMN_NOT_FOUND: &str = "column_not_found";
/// `reason` of a column name that more than one relation has.
pub(crate) const AMBIGUOUS_COLUMN: &str = "ambiguous_column";
/// `reason` of a GPU function that one relation calls twice without an alias.
pub(super) const FUNCTION_ALIAS_REQUIRED: &str = "function_alias_required";

/// `reason` of a relation field that is rejected only because it is a statement
/// parameter without a cast.
const PARAMETER_WITHOUT_TYPE: &str = "parameter_without_type";

/// The facts a rejected `EXPLAIN GPU` summary states beside its subject, by the
/// names the query statistics use.
pub(crate) const REJECTION_SUMMARY_FACTS: [&str; 6] =
    ["argument", "field", "function_name", "reason", "relation_role", "required_option"];

/// The facts in which each function family logs the SQL name of the function.
const FUNCTION_NAME_FACTS: [&str; 4] = ["function_name", "cugraph_operation", "cuvs_operation", "cuml_operation"];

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

    /// The fact `key` of the rejected statement or function call, as every
    /// surface states it: from the typed subject, or as the rejecting site
    /// attached it. `None` for an error of a masked kind, except for the reason.
    pub(crate) fn rejection_fact(&self, key: &str) -> Option<Cow<'_, str>> {
        if key == "reason" {
            return self.rejection_reason().map(Cow::from);
        }
        if !client_actionable_kind(self) {
            return None;
        }
        if let Some(value) = self.client_detail().and_then(|detail| detail.value(key)) {
            return Some(value);
        }
        let fact = if key == "function_name" {
            FUNCTION_NAME_FACTS.iter().find_map(|key| self.fact_value(key))
        } else {
            self.fact_value(key)
        };
        fact.map(Cow::from)
    }

    /// The [`REJECTION_SUMMARY_FACTS`] that this error states.
    pub(crate) fn summary_facts(&self) -> BTreeMap<&'static str, String> {
        let fact = |key| self.rejection_fact(key).map(|value| (key, value.into_owned()));
        REJECTION_SUMMARY_FACTS.into_iter().filter_map(fact).collect()
    }

    /// The code, the kind or the sentence of the remedy, by the name of its
    /// fact. The `remedy` fact of a native error is a part of the message, and
    /// not a remedy that every query rejected for this reason has.
    #[cfg(feature = "server")]
    pub(crate) fn remedy_fact(&self, key: &str) -> Option<&'static str> {
        self.remedy().map(|remedy| match key {
            "remedy_code" => remedy.code,
            "remedy_kind" => remedy.kind.as_str(),
            _ => remedy.guidance,
        })
    }

    /// States what `source` rejects about a GPU function call as a planning
    /// rejection does. `source` names the function when it found the values of
    /// the call wrong while the call ran.
    pub(super) fn with_rejected_values(mut self, source: &QueryError) -> Self {
        let fact = |key| source.wire_fact(key).map(Cow::into_owned);
        let (Some(function_name), Some(reason)) = (fact("function_name"), fact("reason")) else {
            return self;
        };
        let code = fact("remedy_code");
        let remedy = remedy_of_rejected_values(&reason, code.as_deref());
        self.facts.remove("remedy_code");
        match remedy {
            Some(remedy) if code.is_some() => self = self.with_remedy(remedy),
            // The reason alone gives this remedy, so the facts, which are what
            // the engine stated, have no code.
            remedy => self.details.get_or_insert_with(Box::default).remedy = remedy,
        }
        match (fact("relation_role"), fact("field")) {
            (Some(relation_role), Some(field)) => self.with_client_detail(ClientDetail::RelationFieldName {
                function_name: function_name.into(),
                relation_role: relation_role.into(),
                field,
            }),
            _ => self,
        }
    }

    /// The facts that the query statistics keep for the query caller: the
    /// log-safe facts and what the Flight status states about the rejection.
    #[cfg(feature = "server")]
    pub(crate) fn retained_capture_entries(&self) -> Vec<(String, String)> {
        let detail = self.visible_client_detail().map(ClientDetail::entries).unwrap_or_default();
        let facts = REJECTION_SUMMARY_FACTS.map(|key| (key, self.rejection_fact(key)));
        let subject = self.blocking().map(|blocking| Cow::from(blocking.text().to_string()));
        let remedy = ["remedy_code", "remedy_kind", "remedy"].map(|key| (key, self.remedy_fact(key).map(Cow::from)));
        let stated = facts.into_iter().chain([("blocking_subject", subject)]).chain(remedy);
        let values =
            detail.into_iter().chain(stated.filter_map(|(key, value)| Some((key, value?)))).collect::<Vec<_>>();
        let mut entries = self.facts().capture_with(values.iter().map(|(key, value)| (*key, value.as_ref())));
        if !client_actionable_kind(self) {
            entries.retain(|(key, _)| !REJECTION_FACTS.contains(&key.as_str()));
        }
        entries
    }

    /// This rejection of a relation field by its type, for a field that is a
    /// statement parameter without a cast. DataFusion gives such a parameter the
    /// type `Null`, which is not the type of its value, so the rejection states
    /// no type for the field.
    ///
    /// The missing type caused the rejection only if the function accepts the
    /// field with some type. The reason and the remedy then ask for a cast. A
    /// rejection that holds for every type keeps its own.
    pub(crate) fn of_untyped_parameter(&self) -> Self {
        let mut error = self.clone_with_message(self.message());
        // A family that accepts shapes it cannot list as types describes them.
        let mut accepts_a_type = self.fact_value("expected_type").is_some();
        if let Some(ClientDetail::RelationField { actual_type, expected_types, precision_loss_possible, .. }) =
            error.details.as_mut().and_then(|details| details.client_detail.as_mut())
        {
            accepts_a_type |= !expected_types.is_empty();
            *actual_type = None;
            *precision_loss_possible = None;
        }
        if !accepts_a_type {
            return error;
        }
        for key in ["reason", "remedy_code", "remedy_kind"] {
            error.facts.remove(key);
        }
        error.with_log_safe_fact("reason", PARAMETER_WITHOUT_TYPE).with_remedy(CAST_PARAMETER)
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
                ]);
                fields.extend(actual_type.as_ref().map(|data_type| ("actual_type", json!(data_type.to_string()))));
                if expected_types.is_empty() {
                    // A function that describes the accepted shapes in words.
                    fields.extend(self.fact_value("expected_type").map(|expected| ("expected_type", json!(expected))));
                } else {
                    fields.push(("expected_types", type_names(expected_types)));
                }
                fields.extend(precision_loss_possible.map(|lossy| ("precision_loss_possible", json!(lossy))));
                match actual_type {
                    Some(actual_type) => {
                        format!("field `{relation_role}.{field}` of {function_name} with Arrow type `{actual_type}`")
                    },
                    None => format!(
                        "field `{relation_role}.{field}` of {function_name}, a statement parameter without a type"
                    ),
                }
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
