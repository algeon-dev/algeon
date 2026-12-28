use arrow::datatypes::DataType;

use super::{CUGRAPH_EDGE_WEIGHT_COLUMN, CugraphAlgorithm, CugraphRelationRole, input_types::cast_can_change_values};
#[cfg(not(feature = "cugraph"))]
use crate::gpu_functions::REQUIRED_FEATURE_DISABLED;
use crate::{
    error::{COLUMN_NOT_FOUND, ClientDetail, Error, ErrorCode},
    gpu_coverage::{CAST_TO_DOUBLE, MATCH_VERTEX_TYPES, PROVIDE_RELATION_COLUMN},
};

/// Stable feature-off execution rejection for a cuGraph SQL operation.
///
/// The frontend deliberately remains available without native cuGraph support.
/// This boundary must be reached before a graph source is scanned, staged, or
/// passed to a native executor.
#[cfg(not(feature = "cugraph"))]
pub(super) fn feature_disabled(algorithm: CugraphAlgorithm) -> Error {
    Error::new(
        ErrorCode::UnsupportedOperator,
        "algeon_datafusion.cugraph_sql.execute",
        "cuGraph SQL execution requires the cugraph Cargo feature",
    )
    .with_log_safe_fact("cugraph_operation", algorithm.function_name())
    .with_log_safe_fact("reason", REQUIRED_FEATURE_DISABLED)
    .with_log_safe_fact("required_feature", "cugraph")
    .with_log_safe_fact("host_fallback", "disabled")
}

/// Operation of an error about the shape or the invariants of a plan.
pub(super) const PLAN_OPERATION: &str = "algeon_datafusion.cugraph_sql.plan";

/// A plan whose shape or invariants do not hold. User-supplied option names and
/// values are rejected through [`invalid_option`] and [`unknown_option`].
pub(super) fn plan(message: impl Into<String>) -> Error {
    Error::new(ErrorCode::InvalidExecutionPlan, PLAN_OPERATION, message)
}

/// Rejection of an option value of the wrong type, outside its declared range,
/// or conflicting with another option. Callers that know the offending argument
/// attach it as the `argument` fact.
///
/// The `reason` is the code the cuVS and cuML families project from
/// `GpuOptionValidationError`, so `gpu_validate_call` reports one vocabulary.
pub(super) fn invalid_option(message: impl Into<String>) -> Error {
    option_error("missing_or_invalid_option", message)
}

/// Rejection of one supplied option of `algorithm`.
pub(super) fn invalid_argument(
    algorithm: CugraphAlgorithm,
    argument: &'static str,
    reason: &'static str,
    message: impl Into<String>,
) -> Error {
    option_error(reason, message)
        .with_log_safe_fact("argument", argument)
        .with_log_safe_fact("cugraph_operation", algorithm.function_name())
}

/// Rejection of an option name the function does not declare.
pub(super) fn unknown_option(message: impl Into<String>) -> Error {
    option_error("unknown_option", message)
}

fn option_error(reason: &'static str, message: impl Into<String>) -> Error {
    Error::new(ErrorCode::InvalidRequest, "algeon_datafusion.cugraph_sql.option", message)
        .with_log_safe_fact("reason", reason)
}

/// Builds a structured rejection for a syntactically valid option that this
/// SQL surface deliberately does not implement. Metadata validation projects
/// this code directly; it must not recover the classification from prose.
pub(super) fn unsupported_option(message: impl Into<String>) -> Error {
    Error::new(ErrorCode::UnsupportedOperator, "algeon_datafusion.cugraph_sql.option", message)
        .with_fact("reason", "unsupported_option")
}

/// `reason` of a vertex column whose type cuGraph reads, but which does not
/// match the other vertices of the call.
pub(super) const VERTEX_DTYPE_MISMATCH: &str = "vertex_dtype_mismatch";

/// Rejection of a relation that lacks a column the call requires.
pub(super) fn missing_column(
    code: ErrorCode,
    operation: &'static str,
    algorithm: CugraphAlgorithm,
    relation_role: &'static str,
    field: &'static str,
    message: impl Into<String>,
) -> Error {
    relation_column(Error::new(code, operation, message), algorithm, relation_role, field, COLUMN_NOT_FOUND)
        .with_remedy(PROVIDE_RELATION_COLUMN)
}

/// Names the relation column that `error` rejects by its name.
pub(super) fn relation_column(
    error: Error,
    algorithm: CugraphAlgorithm,
    relation_role: &'static str,
    field: &str,
    reason: &'static str,
) -> Error {
    let function_name = algorithm.function_name();
    error
        .with_log_safe_fact("cugraph_operation", function_name)
        .with_log_safe_fact("reason", reason)
        .with_log_safe_fact("relation_role", relation_role)
        .with_client_detail(ClientDetail::RelationFieldName { function_name, relation_role, field: field.to_string() })
}

/// Rejection of a relation column by its Arrow type. `expected_types` are the
/// types to cast the column to; when it is empty, the call cannot read the
/// column with any type.
///
/// `requirement` completes the sentence that names the accepted types, for a
/// type the rest of the call decides. The type of the caller's column travels
/// as client detail, so the message and the logs do not contain it.
pub(super) fn unsupported_column_type(
    algorithm: CugraphAlgorithm,
    relation_role: &'static str,
    field: &str,
    actual_type: &DataType,
    expected_types: &[DataType],
    reason: &'static str,
    requirement: &str,
) -> Error {
    let code =
        if expected_types.is_empty() { ErrorCode::RequiredGpuOperationUnsupported } else { ErrorCode::UnsupportedType };
    let function_name = algorithm.function_name();
    let precision_loss_possible = cast_can_change_values(actual_type, expected_types);
    let mut message = if expected_types.is_empty() {
        format!("{function_name} does not accept {relation_role} column '{field}'{requirement}")
    } else {
        let expected = type_alternatives(expected_types);
        format!("{function_name} {relation_role} column '{field}' must have type {expected}{requirement}")
    };
    if precision_loss_possible == Some(true) {
        message.push_str("; a cast to an accepted type can change its values");
    }
    let error = Error::new(code, "algeon_datafusion.cugraph_sql.relation_column_type", message)
        .with_log_safe_fact("cugraph_operation", function_name)
        .with_log_safe_fact("reason", reason)
        .with_log_safe_fact("relation_role", relation_role)
        .with_client_detail(ClientDetail::RelationField {
            function_name,
            relation_role,
            field: field.to_string(),
            actual_type: actual_type.clone(),
            expected_types: expected_types.to_vec(),
            precision_loss_possible,
        });
    if reason == VERTEX_DTYPE_MISMATCH {
        error.with_remedy(MATCH_VERTEX_TYPES)
    } else if actual_type.is_numeric() && expected_types.contains(&DataType::Float64) {
        error.with_remedy(CAST_TO_DOUBLE)
    } else {
        error
    }
}

/// Rejection of edge weights that are all negative or NaN literals. The
/// execution engine rejects a weight column with such a value under the same
/// code and `reason`.
pub(super) fn weight_out_of_range(algorithm: CugraphAlgorithm) -> Error {
    let function_name = algorithm.function_name();
    let message = format!(
        "{function_name}: the edges relation has a negative or NaN weight, and the function accepts only weights of \
         zero or greater"
    );
    Error::new(ErrorCode::GraphInputInvalid, "algeon_datafusion.cugraph_sql.edge_weights", message)
        .with_log_safe_fact("cugraph_operation", function_name)
        .with_log_safe_fact("reason", "weight_out_of_range")
        .with_log_safe_fact("relation_role", CugraphRelationRole::Edges.as_str())
        .with_client_detail(ClientDetail::Field { name: CUGRAPH_EDGE_WEIGHT_COLUMN.to_string() })
}

fn type_alternatives(types: &[DataType]) -> String {
    match types {
        [init @ .., last] if !init.is_empty() => {
            format!("{} or {last}", init.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "))
        },
        types => types.iter().map(ToString::to_string).collect(),
    }
}
