//! Common `gpu_validate_call` request and result models.

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
};

use datafusion::{
    common::{DataFusionError, Result as DataFusionResult, TableReference},
    sql::sqlparser::{dialect::GenericDialect, parser::Parser, tokenizer::Token},
};
use serde_json::{Map, Value, json};

use crate::error::{ClientDetail, DataFusionErrorExt, Error, datafusion_error_human_message, type_names};

/// A named table or view reference supplied for a descriptor-defined role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GpuRelationReference {
    /// One-, two-, or three-part DataFusion table reference.
    pub(crate) table: String,
    pub(crate) reference: TableReference,
}

/// Parsed common `gpu_validate_call` request envelope.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GpuCallRequest {
    /// Descriptor-role keyed relation references.
    pub(crate) relations: BTreeMap<String, GpuRelationReference>,
    /// Family-owned options object.
    pub(crate) options: Value,
}

/// Structured invalid request-envelope result used before family validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GpuCallRequestError {
    /// Stable invalid-row reason code.
    pub(crate) code: &'static str,
    /// Human-readable diagnostic.
    pub(crate) message: String,
    /// Role whose relation reference is malformed.
    pub(crate) relation_role: Option<String>,
}

impl GpuCallRequestError {
    /// The row of a request that no family has read.
    pub(crate) fn into_invalid(self, function_name: impl Into<String>) -> GpuCallValidation {
        GpuCallValidation {
            details: Value::Object(self.relation_role.as_deref().map(relation_locator).unwrap_or_default()),
            ..GpuCallValidation::invalid(self.code, self.message, function_name, Value::Object(Map::new()))
        }
    }
}

impl GpuCallRequest {
    /// Parse and validate the common envelope.
    pub(crate) fn parse(call_json: &str) -> Result<Self, GpuCallRequestError> {
        let value: Value = serde_json::from_str(call_json).map_err(|error| GpuCallRequestError {
            code: "invalid_call_json",
            message: format!("call_json must be valid JSON: {error}"),
            relation_role: None,
        })?;
        let Value::Object(object) = value else {
            return Err(invalid("call_json must be a JSON object"));
        };
        reject_unknown_keys(&object, &["relations", "options"])?;

        let relations = object
            .get("relations")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("call_json.relations must be an object"))?
            .iter()
            .map(|(role, relation)| match parse_relation(role, relation) {
                Ok(relation) => Ok((role.clone(), relation)),
                Err(error) => Err(GpuCallRequestError { relation_role: Some(role.clone()), ..error }),
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let options = object
            .get("options")
            .filter(|options| options.is_object())
            .cloned()
            .ok_or_else(|| invalid("call_json.options must be an object"))?;

        Ok(Self { relations, options })
    }

    /// Canonical JSON representation of this common envelope.
    pub(crate) fn normalized_json(&self) -> Value {
        let relations = self
            .relations
            .iter()
            .map(|(role, relation)| (role.clone(), json!({ "table": relation.table })))
            .collect::<Map<_, _>>();
        json!({
            "relations": relations,
            "options": self.options,
        })
    }
}

/// Common result model projected by `gpu_validate_call`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GpuCallValidation {
    /// Whether all static validation succeeded.
    pub(crate) valid: bool,
    /// Stable reason code for an invalid call.
    pub(crate) error_code: Option<String>,
    /// Human-readable validation result.
    pub(crate) message: String,
    /// Canonical name or the unresolved requested name.
    pub(crate) function_name: String,
    /// Whether all required relations resolved.
    pub(crate) relations_resolved: bool,
    /// Canonical request after family defaults/canonicalization.
    pub(crate) normalized_call: Value,
    /// Concrete output schema when derivable, or an empty JSON object.
    pub(crate) output_schema: Value,
    /// Whether the selected call would target GPU after static planning.
    pub(crate) would_execute_gpu: bool,
    /// Per-relation and family-specific facts.
    pub(crate) details: Value,
}

impl GpuCallValidation {
    /// Construct a common invalid row without invoking a family adapter.
    pub(crate) fn invalid(
        code: impl Into<String>,
        message: impl Into<String>,
        function_name: impl Into<String>,
        normalized_call: Value,
    ) -> Self {
        Self {
            valid: false,
            error_code: Some(code.into()),
            message: message.into(),
            function_name: function_name.into(),
            relations_resolved: false,
            normalized_call,
            output_schema: Value::Object(Map::new()),
            would_execute_gpu: false,
            details: Value::Object(Map::new()),
        }
    }
}

/// One problem a family found in a `gpu_validate_call` request.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GpuCallProblem {
    /// Stable reason code.
    pub(crate) code: String,
    /// Algeon error message, without a DataFusion wrapper prefix.
    pub(crate) message: String,
    /// Where this problem is, its typed facts and its remedy.
    pub(crate) details: Map<String, Value>,
}

impl GpuCallProblem {
    /// A problem with the relation of `role` as a whole.
    pub(crate) fn of_relation(code: impl Into<String>, message: impl Into<String>, role: &str) -> Self {
        Self { code: code.into(), message: message.into(), details: relation_locator(role) }
    }

    /// Projects a typed rejection. `code` names its reason in the vocabulary of
    /// the family. An error without an adapter cause has `fallback_code` and
    /// DataFusion's message.
    pub(crate) fn from_error(
        error: &DataFusionError,
        code: impl Fn(&Error) -> Option<&str>,
        fallback_code: &'static str,
    ) -> Self {
        let Some(adapter) = error.find_algeon_error() else {
            return Self {
                code: fallback_code.to_string(),
                message: datafusion_error_human_message(error),
                details: Map::from_iter([("path".to_string(), json!("options"))]),
            };
        };
        Self {
            code: code(adapter).unwrap_or(fallback_code).to_string(),
            message: adapter.message().to_string(),
            details: error_locator(adapter),
        }
    }

    fn into_json(self) -> Value {
        let mut object = self.details;
        object.insert("error_code".to_string(), Value::String(self.code));
        object.insert("message".to_string(), Value::String(self.message));
        Value::Object(object)
    }
}

fn relation_locator(role: &str) -> Map<String, Value> {
    Map::from_iter([
        ("path".to_string(), Value::String(format!("relations.{role}"))),
        ("relation_role".to_string(), Value::String(role.to_string())),
    ])
}

/// The option or relation column that `error` names, with its typed facts. The
/// validation result goes to the caller, so it carries the caller's field
/// detail along with the facts.
fn error_locator(error: &Error) -> Map<String, Value> {
    let detail = |key| {
        // The relation and the argument are names of the function. The field
        // and its type are the caller's, which a masked error keeps out.
        let fact = error
            .fact_value(key)
            .filter(|_| !matches!(key, "field" | "actual_type") || error.visible_client_detail().is_some());
        fact.map(Cow::from).or_else(|| error.visible_client_detail().and_then(|detail| detail.value(key)))
    };
    let path = match (detail("argument"), detail("relation_role"), detail("field")) {
        (Some(argument), _, _) => format!("options.{argument}"),
        (None, Some(role), Some(field)) => format!("relations.{role}.fields.{field}"),
        (None, Some(role), None) => format!("relations.{role}"),
        (None, None, _) => "options".to_string(),
    };
    let mut details = Map::from_iter([("path".to_string(), Value::String(path))]);
    for key in ["argument", "relation_role", "field", "actual_type", "expected_type", "required_option"] {
        if let Some(value) = detail(key) {
            details.insert(key.to_string(), json!(value));
        }
    }
    if let Some(ClientDetail::RelationField { expected_types, precision_loss_possible, .. }) =
        error.visible_client_detail()
    {
        // No type is accepted, or a family describes the accepted shapes in
        // words, as `expected_type`.
        if !expected_types.is_empty() {
            details.insert("expected_types".to_string(), type_names(expected_types));
        }
        details.extend(precision_loss_possible.map(|lossy| ("precision_loss_possible".to_string(), json!(lossy))));
    }
    if let Some(remedy) = error.remedy() {
        details.insert("remedy_code".to_string(), json!(remedy.code));
        details.insert("remedy_kind".to_string(), json!(remedy.kind.as_str()));
        details.insert("remedy".to_string(), json!(remedy.guidance));
    }
    details
}

/// Collected `gpu_validate_call` problems in detection order.
///
/// The single result row carries the first problem's code and details. Its
/// message joins every problem's message with `; `, and `other_problems` in its
/// details lists the code, message and details of the problems after the first.
#[derive(Debug, Default)]
pub(crate) struct GpuCallProblems {
    problems: Vec<GpuCallProblem>,
    /// Options removed after a reported error, so a later error that only
    /// restates their absence is not reported again.
    removed_options: BTreeSet<String>,
}

impl GpuCallProblems {
    pub(crate) fn push(&mut self, problem: GpuCallProblem) {
        self.problems.push(problem);
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.problems.is_empty()
    }

    /// Collects independent option errors by retrying validation after removing each
    /// rejected option.
    ///
    /// Validation stops at the first error that cannot be attributed to a remaining
    /// option. Errors about an already removed option are omitted to avoid reporting
    /// its removal as another problem.
    pub(crate) fn check_options<T>(
        &mut self,
        options: &mut Map<String, Value>,
        mut check: impl FnMut(&Map<String, Value>) -> DataFusionResult<T>,
        failing_option: impl Fn(&DataFusionError, &Map<String, Value>) -> Option<String>,
        project: impl Fn(&DataFusionError) -> GpuCallProblem,
    ) -> Option<T> {
        loop {
            let error = match check(options) {
                Ok(value) => return Some(value),
                Err(error) => error,
            };
            match failing_option(&error, options) {
                Some(option) if options.contains_key(&option) => {
                    self.push(project(&error));
                    options.remove(&option);
                    self.removed_options.insert(option);
                },
                Some(option) if self.removed_options.contains(&option) => return None,
                _ => {
                    self.push(project(&error));
                    return None;
                },
            }
        }
    }

    /// The invalid row of these problems, or `None` without one. `details` has
    /// the facts of the call that do not depend on a problem.
    pub(crate) fn into_invalid(
        self,
        mut details: Map<String, Value>,
        function_name: impl Into<String>,
        relations_resolved: bool,
        normalized_call: Value,
    ) -> Option<GpuCallValidation> {
        let message = self.problems.iter().map(|problem| problem.message.as_str()).collect::<Vec<_>>().join("; ");
        let mut problems = self.problems.into_iter();
        let first = problems.next()?;
        details.extend(first.details);
        let others = problems.map(GpuCallProblem::into_json).collect::<Vec<_>>();
        if !others.is_empty() {
            details.insert("other_problems".to_string(), Value::Array(others));
        }
        Some(GpuCallValidation {
            details: Value::Object(details),
            relations_resolved,
            ..GpuCallValidation::invalid(first.code, message, function_name, normalized_call)
        })
    }
}

pub(crate) fn argument_of(error: &DataFusionError) -> Option<String> {
    error.find_algeon_error().and_then(|error| error.fact_value("argument")).map(str::to_string)
}

fn parse_relation(role: &str, relation: &Value) -> Result<GpuRelationReference, GpuCallRequestError> {
    let Value::Object(relation) = relation else {
        return Err(invalid(format!("call_json.relations.{role} must be an object")));
    };
    reject_unknown_keys(relation, &["table"])?;
    let raw = relation.get("table").and_then(Value::as_str).ok_or_else(|| {
        invalid(format!("call_json.relations.{role}.table must be a one-, two-, or three-part table reference"))
    })?;
    let reference = parse_table_reference(raw).ok_or_else(|| GpuCallRequestError {
        code: "invalid_table_reference",
        message: format!("call_json.relations.{role}.table must be a valid one-, two-, or three-part SQL identifier"),
        relation_role: None,
    })?;
    Ok(GpuRelationReference { table: reference.to_quoted_string(), reference })
}

pub(crate) fn parse_table_reference(raw: &str) -> Option<TableReference> {
    let dialect = GenericDialect;
    let mut parser = Parser::new(&dialect).try_with_sql(raw).ok()?;
    let identifiers = parser.parse_multipart_identifier().ok()?;
    if parser.peek_token().token != Token::EOF || !(1..=3).contains(&identifiers.len()) {
        return None;
    }
    let parts =
        identifiers
            .into_iter()
            .map(|identifier| {
                if identifier.quote_style.is_some() { identifier.value } else { identifier.value.to_ascii_lowercase() }
            })
            .collect::<Vec<_>>();
    match parts.as_slice() {
        [table] => Some(TableReference::bare(table.as_str())),
        [schema, table] => Some(TableReference::partial(schema.as_str(), table.as_str())),
        [catalog, schema, table] => Some(TableReference::full(catalog.as_str(), schema.as_str(), table.as_str())),
        _ => None,
    }
}

fn reject_unknown_keys(object: &Map<String, Value>, allowed: &[&str]) -> Result<(), GpuCallRequestError> {
    if let Some(key) = object.keys().find(|key| !allowed.contains(&key.as_str())) {
        return Err(GpuCallRequestError {
            code: "invalid_call_json",
            message: format!("call_json contains unknown key '{key}'"),
            relation_role: None,
        });
    }
    Ok(())
}

fn invalid(message: impl Into<String>) -> GpuCallRequestError {
    GpuCallRequestError { code: "invalid_call_json", message: message.into(), relation_role: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_canonicalizes_envelope() {
        let request =
            GpuCallRequest::parse(r#"{"relations":{"input":{"table":"catalog.schema.input"}},"options":{"k":3}}"#)
                .unwrap();
        assert_eq!(request.relations["input"].table, "catalog.schema.input");
        assert_eq!(request.normalized_json()["relations"]["input"]["table"], "catalog.schema.input");
    }

    #[test]
    fn parses_quoted_uuid_references_and_rejects_trailing_sql() {
        let request = GpuCallRequest::parse(
            r#"{"relations":{"input":{"table":"datafusion.\"3f1c2b8e-6d4a-4e0b-9a7c-5b2d8e1f4a60\".input"}},"options":{}}"#,
        )
        .unwrap();
        assert_eq!(
            request.relations["input"].reference,
            TableReference::full("datafusion", "3f1c2b8e-6d4a-4e0b-9a7c-5b2d8e1f4a60", "input")
        );
        assert_eq!(request.relations["input"].table, r#"datafusion."3f1c2b8e-6d4a-4e0b-9a7c-5b2d8e1f4a60".input"#);

        let error =
            GpuCallRequest::parse(r#"{"relations":{"input":{"table":"input; DROP TABLE target"}},"options":{}}"#)
                .unwrap_err();
        assert_eq!(error.code, "invalid_table_reference");
    }

    #[test]
    fn rejects_unknown_keys() {
        let unknown = GpuCallRequest::parse(r#"{"relations":{},"options":{},"extra":true}"#).unwrap_err();
        assert_eq!(unknown.code, "invalid_call_json");
    }
}
