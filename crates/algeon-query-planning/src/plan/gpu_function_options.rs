//! Shared dense-relation bindings and GPU UDTF option metadata.

use std::collections::BTreeSet;

use arrow::datatypes::DataType;
use serde_json::{Value, json};

/// Scalar ID types accepted by dense relational operations.
///
/// This is deliberately narrower than the set of Arrow integer types. Native
/// cuVS output/gather paths are only defined for these five stable SQL types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RelationIdType {
    /// Signed 32-bit integer identifiers.
    Int32,
    /// Signed 64-bit integer identifiers.
    Int64,
    /// UTF-8 string identifiers with 32-bit offsets.
    Utf8,
    /// UTF-8 string identifiers with 64-bit offsets.
    LargeUtf8,
    /// UTF-8 identifiers stored as Arrow string views.
    Utf8View,
}

impl RelationIdType {
    /// Returns the supported binding type, or `None` for other Arrow types.
    pub fn from_data_type(data_type: &DataType) -> Option<Self> {
        match data_type {
            DataType::Int32 => Some(Self::Int32),
            DataType::Int64 => Some(Self::Int64),
            DataType::Utf8 => Some(Self::Utf8),
            DataType::LargeUtf8 => Some(Self::LargeUtf8),
            DataType::Utf8View => Some(Self::Utf8View),
            _ => None,
        }
    }
}

/// Stable order used in generated descriptions and validation diagnostics.
pub const RELATION_ID_TYPES: &[RelationIdType] = &[
    RelationIdType::Int32,
    RelationIdType::Int64,
    RelationIdType::Utf8,
    RelationIdType::LargeUtf8,
    RelationIdType::Utf8View,
];

/// Vector element types for dense relation descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorElementType {
    /// Single-precision floating-point vector elements.
    Float32,
    /// Double-precision floating-point vector elements.
    Float64,
    /// Signed 8-bit vector elements.
    Int8,
    /// Signed 16-bit vector elements.
    Int16,
    /// Signed 32-bit vector elements.
    Int32,
    /// Signed 64-bit vector elements.
    Int64,
    /// Unsigned 8-bit vector elements.
    UInt8,
    /// Unsigned 16-bit vector elements.
    UInt16,
    /// Unsigned 32-bit vector elements.
    UInt32,
    /// Unsigned 64-bit vector elements.
    UInt64,
}

impl VectorElementType {
    /// Returns the supported binding type, or `None` for other Arrow types.
    pub fn from_data_type(data_type: &DataType) -> Option<Self> {
        match data_type {
            DataType::Float32 => Some(Self::Float32),
            DataType::Float64 => Some(Self::Float64),
            DataType::Int8 => Some(Self::Int8),
            DataType::Int16 => Some(Self::Int16),
            DataType::Int32 => Some(Self::Int32),
            DataType::Int64 => Some(Self::Int64),
            DataType::UInt8 => Some(Self::UInt8),
            DataType::UInt16 => Some(Self::UInt16),
            DataType::UInt32 => Some(Self::UInt32),
            DataType::UInt64 => Some(Self::UInt64),
            _ => None,
        }
    }

    /// Arrow-compatible type label used in option schemas and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float32 => "Float32",
            Self::Float64 => "Float64",
            Self::Int8 => "Int8",
            Self::Int16 => "Int16",
            Self::Int32 => "Int32",
            Self::Int64 => "Int64",
            Self::UInt8 => "UInt8",
            Self::UInt16 => "UInt16",
            Self::UInt32 => "UInt32",
            Self::UInt64 => "UInt64",
        }
    }
}

/// Canonical scalar option metadata used by JSON schema generation and value
/// validation in the DataFusion adapter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GpuOptionKind {
    /// Object that names an ID column and a supported dense-vector binding.
    RelationBinding,
    /// Unsigned integer constrained by inclusive bounds.
    Integer {
        /// Inclusive lower bound.
        minimum: u64,
        /// Inclusive upper bound.
        maximum: u64,
        /// Value inserted when an optional key is absent; `None` leaves it absent.
        default: Option<u64>,
    },
    /// Finite floating-point value greater than or equal to zero.
    NonnegativeNumber {
        /// Value inserted when an optional key is absent.
        default: f64,
    },
    /// Finite floating-point value strictly greater than zero.
    PositiveNumber {
        /// Value inserted when an optional key is absent.
        default: f64,
    },
    /// Finite floating-point value in the inclusive interval `[0, 1]`.
    UnitInterval {
        /// Value inserted when an optional key is absent.
        default: f64,
    },
    /// Finite floating-point value in the interval `(0, 1]`.
    Fraction {
        /// Value inserted when an optional key is absent.
        default: f64,
    },
    /// JSON boolean with an optional default.
    Boolean {
        /// Value inserted when an optional key is absent; `None` leaves it absent.
        default: Option<bool>,
    },
    /// String selected from the declared values.
    Enum {
        /// Accepted strings, matched case-sensitively.
        values: &'static [&'static str],
        /// Value inserted when an optional key is absent; `None` leaves it absent.
        default: Option<&'static str>,
    },
    /// Non-empty string of at most `max_chars` Unicode scalar values, the unit
    /// JSON Schema `maxLength` counts.
    Text {
        /// Maximum Unicode scalar values in the string.
        max_chars: usize,
    },
    /// Non-empty array of distinct column names of one relation argument. The
    /// result repeats these columns, so a call states them as a literal.
    PassthroughColumns {
        /// Role of the relation argument that has the columns.
        relation: &'static str,
        /// Result column that numbers the relation row of each result row.
        ordinal: &'static str,
    },
}

impl GpuOptionKind {
    pub(crate) const fn default_u64(self) -> Option<u64> {
        match self {
            Self::Integer { default, .. } => default,
            _ => None,
        }
    }

    pub(crate) const fn default_f64(self) -> Option<f64> {
        match self {
            Self::NonnegativeNumber { default }
            | Self::PositiveNumber { default }
            | Self::UnitInterval { default }
            | Self::Fraction { default } => Some(default),
            _ => None,
        }
    }

    pub(crate) const fn default_bool(self) -> Option<bool> {
        match self {
            Self::Boolean { default } => default,
            _ => None,
        }
    }

    pub(crate) const fn default_str(self) -> Option<&'static str> {
        match self {
            Self::Enum { default, .. } => default,
            _ => None,
        }
    }

    /// States the accepted values in a form that completes "option 'x' must be ...".
    pub fn accepted_values(self) -> String {
        match self {
            Self::RelationBinding => "a relation binding object".to_string(),
            Self::Integer { minimum, maximum, .. } => format!("an integer from {minimum} to {maximum}"),
            Self::NonnegativeNumber { .. } => "a finite number of at least 0".to_string(),
            Self::PositiveNumber { .. } => "a finite number above 0".to_string(),
            Self::UnitInterval { .. } => "a number from 0 to 1".to_string(),
            Self::Fraction { .. } => "a number above 0 and at most 1".to_string(),
            Self::Boolean { .. } => "true or false".to_string(),
            Self::Enum { values, .. } => quoted_alternatives(values),
            Self::Text { max_chars } => format!("a non-empty string of at most {max_chars} characters"),
            Self::PassthroughColumns { relation, .. } => {
                format!("a non-empty array of distinct column names of '{relation}', such as ['a', 'b']")
            },
        }
    }
}

/// Lists the accepted words of an enumerated option as `'a'`, `'a' or 'b'`, or
/// `one of 'a', 'b', 'c'`.
pub fn quoted_alternatives(values: &[&str]) -> String {
    let quoted = values.iter().map(|value| format!("'{value}'")).collect::<Vec<_>>();
    match quoted.as_slice() {
        [first, second] => format!("{first} or {second}"),
        [only] => only.clone(),
        _ => format!("one of {}", quoted.join(", ")),
    }
}

/// One declared option of a GPU table function: its JSON key, whether a call
/// may omit it, and the value contract that validation and schema generation
/// share.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuOptionDefinition {
    /// Case-sensitive key accepted in the option object.
    pub name: &'static str,
    /// A missing required option is an error; a missing optional one takes
    /// the kind's default when it has one and is otherwise left absent.
    pub required: bool,
    /// Value constraints used by both validation and JSON schema generation.
    pub kind: GpuOptionKind,
    /// User-facing semantics projected through the unified GPU descriptor.
    pub description: &'static str,
}

impl GpuOptionDefinition {
    /// Checks a supplied value against the declared kind and bounds. The error
    /// states the accepted values and leaves out the supplied one.
    ///
    /// A relation binding only has to be an object here, because its shape
    /// depends on the function family.
    pub fn validate_value(&self, family: &str, value: &Value) -> Result<(), GpuOptionValidationError> {
        let number_where =
            |accepts: fn(f64) -> bool| value.as_f64().is_some_and(|value| value.is_finite() && accepts(value));
        let accepted = match self.kind {
            GpuOptionKind::RelationBinding => value.is_object(),
            GpuOptionKind::Integer { minimum, maximum, .. } => {
                value.as_u64().is_some_and(|value| (minimum..=maximum).contains(&value))
            },
            GpuOptionKind::NonnegativeNumber { .. } => number_where(|value| value >= 0.0),
            GpuOptionKind::PositiveNumber { .. } => number_where(|value| value > 0.0),
            GpuOptionKind::UnitInterval { .. } => number_where(|value| (0.0..=1.0).contains(&value)),
            GpuOptionKind::Fraction { .. } => number_where(|value| value > 0.0 && value <= 1.0),
            GpuOptionKind::Boolean { .. } => value.is_boolean(),
            GpuOptionKind::Enum { values, .. } => value.as_str().is_some_and(|value| values.contains(&value)),
            GpuOptionKind::Text { max_chars } => {
                value.as_str().is_some_and(|value| !value.is_empty() && value.chars().count() <= max_chars)
            },
            GpuOptionKind::PassthroughColumns { .. } => value.as_array().is_some_and(|columns| {
                let mut names = BTreeSet::new();
                !columns.is_empty()
                    && columns
                        .iter()
                        .all(|column| column.as_str().is_some_and(|name| !name.is_empty() && names.insert(name)))
            }),
        };
        if accepted {
            return Ok(());
        }
        Err(GpuOptionValidationError::new(
            "missing_or_invalid_option",
            format!("{family} option '{}' must be {}", self.name, self.kind.accepted_values()),
        )
        .for_argument(self.name))
    }
}

/// One documented output field in a GPU relational result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuOutputFieldDefinition {
    /// Output field name or repeated-field template used to construct the result schema.
    pub name: &'static str,
    /// SQL type label for the generated reference and descriptor.
    pub data_type: &'static str,
    /// Whether the result field permits nulls.
    pub nullable: bool,
    /// Literal option that determines how many physical output fields exist.
    pub repeats: Option<&'static str>,
    /// Meaning of the output field in the generated descriptor.
    pub description: &'static str,
}

/// Rejection of a GPU function's option object. `code` is a stable error
/// identifier read by the adapter's error mapping; `message` names the
/// function family and is for people.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuOptionValidationError {
    code: &'static str,
    message: String,
    argument: Option<&'static str>,
}

impl GpuOptionValidationError {
    /// Stable error code for adapter classification.
    pub fn code(&self) -> &'static str {
        self.code
    }

    /// The declared option this error concerns, when it is attributable to one.
    pub fn argument(&self) -> Option<&'static str> {
        self.argument
    }

    pub(crate) fn for_argument(mut self, argument: &'static str) -> Self {
        self.argument = Some(argument);
        self
    }

    /// Human-readable explanation of the invalid option.
    pub fn message(&self) -> &str {
        &self.message
    }

    pub(crate) fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self { code, message: message.into(), argument: None }
    }
}

/// `missing_features` states that a null feature value is a missing value
/// rather than an input error.
pub(crate) fn dense_relation_binding_schema(elements: &[VectorElementType], missing_features: bool) -> Value {
    let (column_nulls, list_nulls) = if missing_features {
        ("; a null is a missing value", " without null rows; a null element is a missing value")
    } else {
        (" without null values", " without null rows or null elements")
    };
    let elements_label = elements.iter().map(|element| element.as_str()).collect::<Vec<_>>().join(", ");
    let list_types = elements
        .iter()
        .map(|element| {
            format!(
                "FixedSizeList<{}, D>, List<{}>, or LargeList<{}>",
                element.as_str(),
                element.as_str(),
                element.as_str()
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    json!({
        "type": "object", "additionalProperties": false, "required": ["id", "vector"],
        "properties": {
            "id": {"type": "string", "minLength": 1,
                "description": "Logical row ID column; a null ID fails the query. IDs may repeat; result ordinals disambiguate physical rows."},
            "vector": {"description": "Choose exactly one dense-vector binding shape.", "oneOf": [
                {"type": "object", "additionalProperties": false, "required": ["columns"], "properties": {
                    "columns": {"type": "array", "minItems": 1, "uniqueItems": true,
                        "description": format!("Ordered, unique {elements_label} feature columns{column_nulls}; order defines vector dimensions."),
                        "items": {"type": "string", "minLength": 1}}}},
                {"type": "object", "additionalProperties": false, "required": ["column"], "properties": {
                    "column": {"type": "string", "minLength": 1, "description": format!("One {list_types} column{list_nulls}.")}}}
            ]}
        }
    })
}

pub(crate) fn validate_dense_relation_binding_value(
    family: &str,
    option: &GpuOptionDefinition,
    value: &Value,
    allow_label: bool,
) -> Result<(), GpuOptionValidationError> {
    let invalid = || {
        GpuOptionValidationError::new("missing_or_invalid_option", format!("invalid {family} option '{}'", option.name))
    };
    let binding = value.as_object().ok_or_else(invalid)?;
    if let Some(unknown) =
        binding.keys().find(|key| !matches!(key.as_str(), "id" | "vector") && !(allow_label && key.as_str() == "label"))
    {
        return Err(GpuOptionValidationError::new(
            "unknown_option",
            format!("unknown {family} option '{unknown}' in {}", option.name),
        ));
    }
    if binding.get("id").and_then(Value::as_str).filter(|value| !value.is_empty()).is_none() {
        return Err(GpuOptionValidationError::new(
            "missing_or_invalid_option",
            format!("{family} option '{}.id' must be a non-empty string", option.name),
        ));
    }
    if allow_label && binding.get("label").and_then(Value::as_str) != Some("label") {
        return Err(GpuOptionValidationError::new(
            "missing_or_invalid_option",
            format!("{family} option '{}.label' must be 'label'", option.name),
        ));
    }
    let vector = binding.get("vector").and_then(Value::as_object).ok_or_else(|| {
        GpuOptionValidationError::new(
            "missing_or_invalid_option",
            format!("{family} option '{}.vector' must be an object", option.name),
        )
    })?;
    if let Some(unknown) = vector.keys().find(|key| !matches!(key.as_str(), "columns" | "column")) {
        return Err(GpuOptionValidationError::new(
            "unknown_option",
            format!("unknown {family} option '{unknown}' in {}.vector", option.name),
        ));
    }
    match (vector.get("columns"), vector.get("column")) {
        (Some(columns), None) => {
            let columns = columns.as_array().filter(|columns| !columns.is_empty()).ok_or_else(|| {
                GpuOptionValidationError::new(
                    "invalid_vector_binding",
                    format!("{family} option '{}.vector.columns' must be a non-empty string array", option.name),
                )
            })?;
            let mut unique = BTreeSet::new();
            for column in columns {
                let column = column.as_str().filter(|column| !column.is_empty()).ok_or_else(|| {
                    GpuOptionValidationError::new(
                        "invalid_vector_binding",
                        format!("{family} option '{}.vector.columns' entries must be non-empty strings", option.name),
                    )
                })?;
                if !unique.insert(column) {
                    return Err(GpuOptionValidationError::new(
                        "duplicate_vector_column",
                        format!("{family} option '{}.vector.columns' contains duplicate field '{column}'", option.name),
                    ));
                }
            }
        },
        (None, Some(column)) => {
            if column.as_str().filter(|column| !column.is_empty()).is_none() {
                return Err(GpuOptionValidationError::new(
                    "invalid_vector_binding",
                    format!("{family} option '{}.vector.column' must be a non-empty string", option.name),
                ));
            }
        },
        _ => {
            return Err(GpuOptionValidationError::new(
                "invalid_vector_binding",
                format!("{family} option '{}.vector' must contain exactly one of columns or column", option.name),
            ));
        },
    }
    Ok(())
}

pub(crate) fn option_schema(kind: GpuOptionKind, relation_schema: &Value) -> Value {
    match kind {
        GpuOptionKind::RelationBinding => relation_schema.clone(),
        GpuOptionKind::Integer { minimum, maximum, default } => {
            let mut value = json!({"type": "integer", "minimum": minimum, "maximum": maximum});
            if let Some(default) = default {
                value["default"] = json!(default);
            }
            value
        },
        GpuOptionKind::NonnegativeNumber { default } => json!({"type": "number", "minimum": 0.0, "default": default}),
        GpuOptionKind::PositiveNumber { default } => {
            json!({"type": "number", "exclusiveMinimum": 0, "default": default})
        },
        GpuOptionKind::UnitInterval { default } => {
            json!({"type": "number", "minimum": 0, "maximum": 1, "default": default})
        },
        GpuOptionKind::Fraction { default } => {
            json!({"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": default})
        },
        GpuOptionKind::Boolean { default } => {
            let mut value = json!({"type": "boolean"});
            if let Some(default) = default {
                value["default"] = json!(default);
            }
            value
        },
        GpuOptionKind::Enum { values, default } => {
            let mut value = json!({"type": "string", "enum": values});
            if let Some(default) = default {
                value["default"] = json!(default);
            }
            value
        },
        GpuOptionKind::Text { max_chars } => json!({"type": "string", "minLength": 1, "maxLength": max_chars}),
        GpuOptionKind::PassthroughColumns { .. } => {
            json!({"type": "array", "minItems": 1, "uniqueItems": true, "items": {"type": "string", "minLength": 1}})
        },
    }
}

/// Parses a function's raw JSON options into the canonical object the plan
/// carries: unknown keys rejected, every optional key with a default filled
/// in, every present value validated. Filling defaults here makes two calls
/// that differ only in spelled-out defaults build equal nodes, which the
/// builder then interns. Each error names the offending option when one is
/// attributable.
pub(crate) fn canonicalize_options(
    options: &[GpuOptionDefinition],
    raw: &str,
    family: &str,
    validate_relation: impl Fn(&GpuOptionDefinition, &Value) -> Result<(), GpuOptionValidationError>,
) -> Result<serde_json::Map<String, Value>, GpuOptionValidationError> {
    let parsed: Value = serde_json::from_str(raw).map_err(|_| {
        GpuOptionValidationError::new("invalid_options_json", format!("{family} options must be valid JSON"))
    })?;
    let mut object = parsed.as_object().cloned().ok_or_else(|| {
        GpuOptionValidationError::new("options_not_object", format!("{family} options must be a JSON object"))
    })?;
    if let Some(unknown) = object.keys().find(|key| !options.iter().any(|option| option.name == key.as_str())) {
        return Err(GpuOptionValidationError::new("unknown_option", format!("unknown {family} option '{unknown}'")));
    }
    for option in options {
        let Some(value) = object.get_mut(option.name) else {
            if option.required {
                return Err(GpuOptionValidationError::new(
                    // The reason of a SQL call without the argument.
                    "missing_argument",
                    format!(
                        "{family} option '{}' is required and must be {}",
                        option.name,
                        option.kind.accepted_values()
                    ),
                )
                .for_argument(option.name));
            }
            let default = match option.kind {
                GpuOptionKind::Integer { default: Some(value), .. } => json!(value),
                GpuOptionKind::NonnegativeNumber { default }
                | GpuOptionKind::PositiveNumber { default }
                | GpuOptionKind::UnitInterval { default }
                | GpuOptionKind::Fraction { default } => json!(default),
                GpuOptionKind::Boolean { default: Some(value) } => json!(value),
                GpuOptionKind::Enum { default: Some(value), .. } => json!(value),
                _ => continue,
            };
            object.insert(option.name.to_string(), default);
            continue;
        };
        if matches!(option.kind, GpuOptionKind::RelationBinding) {
            validate_relation(option, value).map_err(|error| error.for_argument(option.name))?;
        } else {
            option.validate_value(family, value)?;
        }
    }
    Ok(object)
}

/// Binding from one native relation to a dense vector matrix.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DenseVectorBinding {
    /// Separate columns of one supported element type packed in the listed order.
    Columns(Vec<String>),
    /// One fixed-size or variable-size list column of a supported element type.
    VectorColumn(String),
}

impl DenseVectorBinding {
    pub(crate) fn columns(columns: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::Columns(columns.into_iter().map(Into::into).collect())
    }

    pub(crate) fn vector_column(column: impl Into<String>) -> Self {
        Self::VectorColumn(column.into())
    }

    pub(crate) fn display_label(&self) -> String {
        match self {
            Self::Columns(columns) => columns.join("|"),
            Self::VectorColumn(column) => format!("[{column}]"),
        }
    }
}
