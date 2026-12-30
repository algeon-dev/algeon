//! Structured validation errors shared by dense-relation SQL families.

use arrow::datatypes::{DataType, FieldRef};
use datafusion::common::{DFSchema, DataFusionError, SchemaError};

use super::REQUIRED_FEATURE_DISABLED;
use crate::error::{AMBIGUOUS_COLUMN, COLUMN_NOT_FOUND, ClientDetail, Error, ErrorCode, Result};

pub(crate) struct DenseRelationErrorContext {
    pub(crate) family: &'static str,
    pub(crate) operation_fact: &'static str,
    pub(crate) validate_operation: &'static str,
    pub(crate) validate_schema_operation: &'static str,
    pub(crate) execute_operation: &'static str,
    pub(crate) required_feature: &'static str,
    pub(crate) feature_disabled_message: &'static str,
}

impl DenseRelationErrorContext {
    pub(crate) fn invalid_option(
        &self,
        operation: &'static str,
        reason: &'static str,
        argument: Option<&'static str>,
        message: impl Into<String>,
    ) -> Error {
        let error = self.invalid_call(operation, reason, message);
        match argument {
            Some(argument) => error.with_log_safe_fact("argument", argument),
            None => error,
        }
    }

    /// Rejection of the relation `relation_role`, and of its one `column` when
    /// no other column of the relation has the defect.
    pub(crate) fn invalid_relation(
        &self,
        operation: &'static str,
        relation_role: &'static str,
        column: Option<&str>,
        reason: &'static str,
        message: impl Into<String>,
    ) -> Error {
        let error = Error::new(ErrorCode::InvalidRequest, self.validate_operation, message);
        match column {
            Some(column) => self.rejected_field(error, operation, relation_role, column, reason),
            None => error
                .with_log_safe_fact(self.operation_fact, operation)
                .with_log_safe_fact("reason", reason)
                .with_log_safe_fact("relation_role", relation_role),
        }
    }

    pub(crate) fn invalid_call(
        &self,
        operation: &'static str,
        reason: &'static str,
        message: impl Into<String>,
    ) -> Error {
        Error::new(ErrorCode::InvalidRequest, self.validate_operation, message)
            .with_log_safe_fact(self.operation_fact, operation)
            .with_log_safe_fact("reason", reason)
    }

    pub(crate) fn input_ordering_key_not_projected(
        &self,
        operation: &'static str,
        relation_role: &'static str,
        key: String,
    ) -> Error {
        self.invalid_call(
            operation,
            "input_ordering_key_not_projected",
            format!(
                "{} {relation_role} ORDER BY key is not an output column of the input; project the key in the input or drop the ORDER BY",
                self.family
            ),
        )
        .with_log_safe_fact("relation_role", relation_role)
        .with_client_detail(ClientDetail::OrderingKey { name: key })
    }

    /// The column `field` of a relation's `schema`, which has to be there once.
    ///
    /// The rejection has no remedy: the name can come from an option, so either
    /// the relation or the option can be the one to change.
    pub(crate) fn relation_field<'a>(
        &self,
        operation: &'static str,
        relation_role: &'static str,
        schema: &'a DFSchema,
        field: &str,
    ) -> Result<&'a FieldRef> {
        schema.field_with_unqualified_name(field).map_err(|error| {
            let (code, reason, problem) = if is_ambiguous_reference(&error) {
                // The code of an ambiguous column name in the statement itself.
                (ErrorCode::DataFusionPlanning, AMBIGUOUS_COLUMN, "more than one field")
            } else {
                (ErrorCode::FieldNotFound, COLUMN_NOT_FOUND, "no field")
            };
            let message = format!("{} {relation_role} relation has {problem} with the requested name", self.family);
            self.rejected_field(
                Error::new(code, self.validate_schema_operation, message),
                operation,
                relation_role,
                field,
                reason,
            )
        })
    }

    /// Rejection of a training relation without its `label` column.
    pub(crate) fn missing_label(&self, operation: &'static str, relation_role: &'static str) -> Error {
        let error = Error::new(
            ErrorCode::InvalidRequest,
            self.validate_operation,
            format!("{} {relation_role} relation requires a 'label' column", self.family),
        );
        self.rejected_field(error, operation, relation_role, "label", "missing_label")
    }

    fn rejected_field(
        &self,
        error: Error,
        operation: &'static str,
        relation_role: &'static str,
        field: &str,
        reason: &'static str,
    ) -> Error {
        error
            .with_log_safe_fact(self.operation_fact, operation)
            .with_log_safe_fact("reason", reason)
            .with_log_safe_fact("relation_role", relation_role)
            .with_client_detail(ClientDetail::RelationFieldName {
                function_name: operation.into(),
                relation_role: relation_role.into(),
                field: field.to_string(),
            })
    }

    pub(crate) fn unsupported_type(
        &self,
        operation: &'static str,
        relation_role: &'static str,
        field: &str,
        actual: &DataType,
        expected: impl ToString,
    ) -> Error {
        let expected = expected.to_string();
        // The field and its type name the caller's own schema (nested Arrow
        // types print field names), so they travel as client detail and stay
        // out of the logged message and facts.
        Error::new(
            ErrorCode::UnsupportedType,
            self.validate_schema_operation,
            format!("{} {relation_role} field has an unsupported type; supported types: {expected}", self.family),
        )
        .with_log_safe_fact(self.operation_fact, operation)
        .with_log_safe_fact("relation_role", relation_role)
        .with_client_detail(ClientDetail::RelationField {
            function_name: operation,
            relation_role,
            field: field.to_string(),
            actual_type: Some(actual.clone()),
            expected_types: Vec::new(),
            precision_loss_possible: None,
        })
        .with_log_safe_fact("expected_type", expected)
    }

    pub(crate) fn feature_disabled(&self, operation: &'static str) -> Error {
        Error::new(ErrorCode::UnsupportedOperator, self.execute_operation, self.feature_disabled_message)
            .with_log_safe_fact(self.operation_fact, operation)
            .with_log_safe_fact("reason", REQUIRED_FEATURE_DISABLED)
            .with_log_safe_fact("required_feature", self.required_feature)
            .with_log_safe_fact("host_fallback", "disabled")
    }
}

/// Whether a column lookup by name failed because several relations have it.
pub(crate) fn is_ambiguous_reference(error: &DataFusionError) -> bool {
    matches!(
        error,
        DataFusionError::SchemaError(schema, _) if matches!(schema.as_ref(), SchemaError::AmbiguousReference { .. })
    )
}
