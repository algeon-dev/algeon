use std::sync::Arc;

use arrow::datatypes::{DataType, Field, SchemaRef};
use cudf::interop::arrow_host::is_supported_arrow_type;
use datafusion::{
    common::ScalarValue,
    logical_expr::{Operator, binary::BinaryTypeCoercer},
    physical_expr::{
        PhysicalExpr, ScalarFunctionExpr,
        expressions::{
            BinaryExpr, CaseExpr, CastExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNotNullExpr, IsNullExpr,
            LikeExpr, Literal, NegativeExpr, NotExpr, TryCastExpr,
        },
        utils::collect_columns,
    },
};
use query_planning::{
    datatypes::{cast_can_fail_at_runtime, is_timestamp_with_timezone, temporal_arithmetic_can_fail_at_runtime},
    expr::{BinaryOp as NativeBinaryOp, DatePart as NativeDatePart, UnaryMathOp, power_can_fail},
    regex_pattern::libcudf_regex_pattern,
    validation::{is_integral_type, is_string_type, substring_stop_position},
};

use super::{
    ExpressionCapability, ExpressionRejection, ExpressionRejectionSubject, RegexMatchOperator, ScalarFunctionKind,
    SupportedBinaryOperator, cast_capability, compatible_types, is_list_carry_type, is_narrow_decimal_carry,
    is_numeric_or_decimal_type, is_supported_native_cast, is_supported_to_timestamp_seconds_cast,
    is_supported_try_cast_pair,
};
use crate::native::literal::{
    NativeLiteralContext, is_interval_literal_expr, literal_i32, literal_string, native_literal_value,
    validate_native_literal,
};

const fn unsupported_expression() -> ExpressionRejection {
    ExpressionRejection::unsupported_expression(ExpressionCapability::PhysicalExpression)
}

const fn unsupported_type() -> ExpressionRejection {
    ExpressionRejection::unsupported_type(ExpressionCapability::PhysicalExpression)
}

const fn scalar_function_arguments() -> ExpressionRejection {
    ExpressionRejection::unsupported_expression(ExpressionCapability::ScalarFunctionArguments)
}

/// A column identity resolved against the schema used by expression
/// validation. Lowering reuses this identity so admission and execution cannot
/// select different fields when a projected column carries a stale index.
#[derive(Debug, Clone, Copy)]
pub(in crate::native) struct ResolvedColumn<'a> {
    index: usize,
    field: &'a Field,
}

impl<'a> ResolvedColumn<'a> {
    pub(in crate::native) fn index(self) -> usize {
        self.index
    }

    pub(in crate::native) fn field(self) -> &'a Field {
        self.field
    }
}

pub(in crate::native) fn resolve_column<'a>(
    column: &Column,
    input_schema: &'a SchemaRef,
) -> Result<ResolvedColumn<'a>, ExpressionRejection> {
    if let Some(field) = input_schema.fields().get(column.index()).filter(|field| field.name() == column.name()) {
        return Ok(ResolvedColumn { index: column.index(), field });
    }

    let mut matching_fields =
        input_schema.fields().iter().enumerate().filter(|(_, field)| field.name() == column.name());
    if let Some((index, field)) = matching_fields.next()
        && matching_fields.next().is_none()
    {
        return Ok(ResolvedColumn { index, field });
    }

    input_schema
        .fields()
        .get(column.index())
        .map(|field| ResolvedColumn { index: column.index(), field })
        .ok_or(unsupported_expression())
}

/// Proof that a physical expression and all of its children satisfy the
/// shared native expression contract for `input_schema`.
#[derive(Debug, Clone)]
pub(in crate::native) struct ValidatedPhysicalExpr {
    expr: Arc<dyn PhysicalExpr>,
    input_schema: SchemaRef,
}

impl ValidatedPhysicalExpr {
    pub(in crate::native) fn expr(&self) -> &Arc<dyn PhysicalExpr> {
        &self.expr
    }

    pub(in crate::native) fn input_schema(&self) -> &SchemaRef {
        &self.input_schema
    }

    /// Derives a proof token for a child of an already validated expression.
    /// Only lowering uses this constructor, after the parent contract has
    /// recursively validated every child.
    pub(in crate::native) fn trusted_descendant(&self, expr: &Arc<dyn PhysicalExpr>) -> Self {
        Self { expr: Arc::clone(expr), input_schema: Arc::clone(&self.input_schema) }
    }
}

pub(in crate::native) fn validate_physical_expr_contract(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<ValidatedPhysicalExpr, ExpressionRejection> {
    validate_physical_expr(expr, input_schema)?;
    Ok(ValidatedPhysicalExpr { expr: Arc::clone(expr), input_schema: Arc::clone(input_schema) })
}

fn validate_physical_expr(expr: &Arc<dyn PhysicalExpr>, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    validate_physical_expr_shape(expr, input_schema)
        .map_err(|rejection| rejection.at_expression_over(expr, input_schema))
}

fn validate_physical_expr_shape(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    if let Some(column) = expr.downcast_ref::<Column>() {
        return validate_column_type(column, input_schema);
    }
    if let Some(literal) = expr.downcast_ref::<Literal>() {
        return validate_literal(literal.value());
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        return validate_binary_expr(binary, input_schema);
    }
    if let Some(not) = expr.downcast_ref::<NotExpr>() {
        return validate_physical_expr(not.arg(), input_schema);
    }
    if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
        return validate_null_predicate_arg(is_null.arg(), input_schema, "IS NULL");
    }
    if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
        return validate_null_predicate_arg(is_not_null.arg(), input_schema, "IS NOT NULL");
    }
    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        if let Some(null) = cast_of_untyped_null(cast) {
            return validate_literal(&null);
        }
        let source_type = physical_expr_data_type(cast.expr(), input_schema)?;
        cast_capability(cast.expr(), &source_type, cast.cast_type())?;
        return validate_physical_expr(cast.expr(), input_schema);
    }
    if let Some(like) = expr.downcast_ref::<LikeExpr>() {
        return validate_like_expr(like, input_schema);
    }
    if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
        return validate_in_list_expr(in_list, input_schema);
    }
    if let Some(case) = expr.downcast_ref::<CaseExpr>() {
        return validate_case_expr(case, input_schema);
    }
    if let Some(dynamic_filter) = expr.downcast_ref::<DynamicFilterPhysicalExpr>() {
        let current = dynamic_filter.current().map_err(|error| {
            ExpressionRejection::unsupported_expression(ExpressionCapability::DynamicFilter)
                .with_subject(ExpressionRejectionSubject::DynamicFilterError(error.to_string()))
        })?;
        return validate_physical_expr(&current, input_schema);
    }
    if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() {
        return validate_scalar_function_expr(function, input_schema);
    }
    if let Some(try_cast) = expr.downcast_ref::<TryCastExpr>() {
        return validate_try_cast_expr(try_cast, input_schema);
    }
    if let Some(negative) = expr.downcast_ref::<NegativeExpr>() {
        let data_type = physical_expr_data_type(negative.arg(), input_schema)?;
        if !matches!(
            data_type,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::Float32
                | DataType::Float64
        ) {
            return Err(ExpressionRejection::unsupported_type(ExpressionCapability::NegativeExpression)
                .with_subject(negation_subject(data_type)));
        }
        // DataFusion checks integer scalars but wraps arrays. Only literal
        // scalars have a checked result available during validation.
        if matches!(data_type, DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64)
            && collect_columns(negative.arg()).is_empty()
        {
            let Some(literal) = negative.arg().downcast_ref::<Literal>() else {
                return Err(ExpressionRejection::unsupported_expression(ExpressionCapability::NegativeExpression)
                    .with_subject(negation_subject(data_type)));
            };
            if literal.value().arithmetic_negate().is_err() {
                return Err(ExpressionRejection::unsupported_expression(ExpressionCapability::NegativeExpression)
                    .with_subject(negation_subject(data_type)));
            }
        }
        return validate_physical_expr(negative.arg(), input_schema);
    }
    Err(unsupported_expression())
}

fn negation_subject(operand: DataType) -> ExpressionRejectionSubject {
    ExpressionRejectionSubject::UnaryOperator { operator: "-", operand }
}

fn validate_try_cast_expr(try_cast: &TryCastExpr, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    let source_type = physical_expr_data_type(try_cast.expr(), input_schema)?;
    if !is_supported_try_cast_pair(&source_type, try_cast.cast_type()) {
        // Unsupported type pairs stay on the UnsupportedExpression path so the
        // planner's child-rewrite short-circuit treats TRY_CAST the same way for
        // every pair that native admission does not accept.
        return Err(ExpressionRejection::unsupported_expression(ExpressionCapability::TryCastPair).with_subject(
            ExpressionRejectionSubject::Cast { source: source_type, target: try_cast.cast_type().clone() },
        ));
    }
    validate_physical_expr(try_cast.expr(), input_schema)
}

fn validate_null_predicate_arg(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
    operator: &'static str,
) -> Result<(), ExpressionRejection> {
    validate_physical_expr(expr, input_schema)?;
    let data_type = physical_expr_data_type(expr, input_schema)?;
    if is_list_carry_type(&data_type) || is_narrow_decimal_carry(&data_type) {
        Err(unsupported_type().with_subject(ExpressionRejectionSubject::UnaryOperator { operator, operand: data_type }))
    } else {
        Ok(())
    }
}

fn validate_like_expr(like: &LikeExpr, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    validate_literal_string(like.pattern())
        .map_err(|_| ExpressionRejection::unsupported_expression(ExpressionCapability::LikePattern))?;
    if like.case_insensitive() {
        validate_regex_pattern(&ilike_regex_pattern(&literal_string_argument(like.pattern())?))?;
    }
    validate_physical_expr(like.expr(), input_schema)?;
    validate_string_expr(like.expr(), input_schema)
}

/// The regular expression that matches the strings `ILIKE pattern` does: `%`
/// is any text, `_` any character, and `\\` makes the next character literal.
/// Arrow evaluates `ILIKE` through the same expression, so its case folding is
/// the one of a case-insensitive regular expression.
pub(in crate::native) fn ilike_regex_pattern(pattern: &str) -> String {
    let push_literal = |regex: &mut String, character: char| {
        if r"\.+*?()|[]{}^$#&-~".contains(character) {
            regex.push('\\');
        }
        regex.push(character);
    };
    // Any text next to an open end of the search matches without being named.
    let unanchored_start = pattern.trim_start_matches('%');
    let mut regex = String::from(if unanchored_start.len() == pattern.len() { r"(?is)\A" } else { "(?is)" });
    let mut pending_any_text = false;
    let mut characters = unanchored_start.chars();
    while let Some(character) = characters.next() {
        if character == '%' {
            pending_any_text = true;
            continue;
        }
        if std::mem::take(&mut pending_any_text) {
            regex.push_str(".*");
        }
        match character {
            '_' => regex.push('.'),
            '\\' => push_literal(&mut regex, characters.next().unwrap_or('\\')),
            _ => push_literal(&mut regex, character),
        }
    }
    if !pending_any_text && !(unanchored_start.is_empty() && !pattern.is_empty()) {
        regex.push_str(r"\z");
    }
    regex
}

/// The regular expression that `string ~ pattern` searches for.
pub(in crate::native) fn regex_match_pattern(
    operator: RegexMatchOperator,
    pattern: &Arc<dyn PhysicalExpr>,
) -> Result<String, ExpressionRejection> {
    let pattern = literal_string_argument(pattern)
        .map_err(|_| ExpressionRejection::unsupported_expression(ExpressionCapability::RegexPattern))?;
    Ok(if operator.case_insensitive { format!("(?i){pattern}") } else { pattern })
}

fn validate_regex_pattern(pattern: &str) -> Result<(), ExpressionRejection> {
    libcudf_regex_pattern(pattern)
        .map(|_| ())
        .map_err(|_| ExpressionRejection::unsupported_expression(ExpressionCapability::RegexPattern))
}

/// The typed NULL that `cast` gives for an untyped one. DataFusion leaves such
/// a cast for a column of a join input it removed.
pub(in crate::native) fn cast_of_untyped_null(cast: &CastExpr) -> Option<ScalarValue> {
    let literal = cast.expr().downcast_ref::<Literal>()?;
    if *literal.value() != ScalarValue::Null {
        return None;
    }
    ScalarValue::try_from(cast.cast_type()).ok()
}

/// Whether `expr` is a literal NULL.
pub(in crate::native) fn is_null_literal(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<Literal>().is_some_and(|literal| literal.value().is_null())
}

fn validate_in_list_expr(in_list: &InListExpr, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    let unsupported_list = || ExpressionRejection::unsupported_expression(ExpressionCapability::InList);
    if in_list.is_empty() {
        return Err(unsupported_list());
    }
    validate_physical_expr(in_list.expr(), input_schema)?;
    let expr_type = physical_expr_data_type(in_list.expr(), input_schema)?;
    // Lowering turns a NULL entry into an `OR` or `AND` with the test of the others.
    if in_list.list().iter().all(is_null_literal) {
        return Err(unsupported_list());
    }
    for expr in in_list.list() {
        if expr.downcast_ref::<Literal>().is_none() {
            return Err(unsupported_list());
        }
        if is_null_literal(expr) {
            continue;
        }
        validate_physical_expr(expr, input_schema)?;
        let literal_type = physical_expr_data_type(expr, input_schema)?;
        validate_compatible_expr_types(&expr_type, &literal_type)?;
    }
    Ok(())
}

fn validate_case_expr(case: &CaseExpr, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    if case.when_then_expr().is_empty() {
        return Err(unsupported_expression());
    }
    let base_type = case
        .expr()
        .map(|expr| {
            validate_physical_expr(expr, input_schema)?;
            physical_expr_data_type(expr, input_schema)
        })
        .transpose()?;
    let output_type = case
        .else_expr()
        .map(|expr| {
            validate_physical_expr(expr, input_schema)?;
            physical_expr_data_type(expr, input_schema)
        })
        .transpose()?
        .unwrap_or(case_expr_data_type(case, input_schema)?);

    for (when, then) in case.when_then_expr() {
        validate_physical_expr(when, input_schema)?;
        let when_type = physical_expr_data_type(when, input_schema)?;
        if let Some(base_type) = &base_type {
            validate_compatible_expr_types(base_type, &when_type)?;
        } else {
            validate_boolean_type(&when_type)?;
        }
        validate_physical_expr(then, input_schema)?;
        let then_type = physical_expr_data_type(then, input_schema)?;
        validate_compatible_expr_types(&output_type, &then_type)?;
    }
    Ok(())
}

/// The operand that native evaluation of `expr` checks for failing values, or
/// `None` when `expr` cannot fail on valid input.
///
/// That is the divisor of an integer `/` or `%` whose divisor is not a literal
/// other than 0 and -1, the divisor of a decimal `/`, the right operand of a
/// timestamp `+` or `-`, the text `to_date` or `to_timestamp` reads, the base
/// of a `power` for which [`power_can_fail`] holds, and the input of a cast for
/// which `cast_can_fail_at_runtime` holds. A decimal `/` can fail on any
/// divisor, because the quotient at the result scale can overflow. The
/// checks skip rows where the operand is NULL, so a lowering that must keep a
/// row from failing nulls the operand on that row.
pub(in crate::native) fn fallible_operand<'a>(
    expr: &'a Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Option<&'a Arc<dyn PhysicalExpr>> {
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        let integral_division = matches!(binary.op(), Operator::Divide | Operator::Modulo)
            && physical_expr_data_type(binary.left(), input_schema).is_ok_and(|data_type| is_integral_type(&data_type))
            && !is_infallible_integral_divisor(binary.right());
        return (integral_division
            || is_decimal_division(binary, input_schema)
            || is_checked_temporal_arithmetic(binary, input_schema))
        .then(|| binary.right());
    }
    if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() {
        return string_to_temporal_input(function, input_schema).or_else(|| checked_power_base(function));
    }
    let cast = expr.downcast_ref::<CastExpr>()?;
    physical_expr_data_type(cast.expr(), input_schema)
        .is_ok_and(|source_type| cast_can_fail_at_runtime(&source_type, cast.cast_type()))
        .then(|| cast.expr())
}

/// The text that `to_date` or `to_timestamp` reads without a format. Both then
/// read it as a cast to their result type does.
pub(in crate::native) fn string_to_temporal_input<'a>(
    function: &'a ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Option<&'a Arc<dyn PhysicalExpr>> {
    let kind = ScalarFunctionKind::from_scalar_function(function).ok()?;
    let [input] = function.args() else {
        return None;
    };
    (matches!(kind, ScalarFunctionKind::ToDate | ScalarFunctionKind::ToTimestamp)
        && physical_expr_data_type(input, input_schema).is_ok_and(|data_type| is_string_type(&data_type)))
    .then_some(input)
}

/// The base and exponent of a call of `power` or `pow`.
pub(in crate::native) fn power_operands(function: &ScalarFunctionExpr) -> Option<[&Arc<dyn PhysicalExpr>; 2]> {
    match (ScalarFunctionKind::from_scalar_function(function).ok()?, function.args()) {
        (ScalarFunctionKind::Power, [base, exponent]) => Some([base, exponent]),
        _ => None,
    }
}

/// The largest literal exponent of a `power` that a join residual evaluates as a
/// product of its base. Up to it, the product is within 2 units in the last
/// place, the documented error of the CUDA `pow`, and exact where `Float64`
/// represents the result.
const MAX_PRODUCT_EXPONENT: u8 = 4;

/// The exponent of a `power` that a join residual evaluates as a product of its
/// base, which the cuDF join AST can compute and its `pow` can not exactly.
///
/// The product repeats the base, so a base that holds another `power` has none:
/// nested products would grow with each level.
pub(in crate::native) fn product_power_exponent(function: &ScalarFunctionExpr) -> Option<u8> {
    let [base, exponent] = power_operands(function)?;
    let ScalarValue::Float64(Some(value)) = exponent.downcast_ref::<Literal>()?.value() else {
        return None;
    };
    (1..=MAX_PRODUCT_EXPONENT).find(|exponent| f64::from(*exponent) == *value).filter(|_| !contains_power(base))
}

fn contains_power(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<ScalarFunctionExpr>().is_some_and(|function| power_operands(function).is_some())
        || expr.children().into_iter().any(contains_power)
}

/// The base of a `power` whose operands do not rule out zero raised to a
/// negative exponent.
fn checked_power_base(function: &ScalarFunctionExpr) -> Option<&Arc<dyn PhysicalExpr>> {
    let [base, exponent] = power_operands(function)?;
    let literal = |operand: &Arc<dyn PhysicalExpr>| match operand.downcast_ref::<Literal>()?.value() {
        ScalarValue::Float64(value) => *value,
        _ => None,
    };
    power_can_fail(literal(base), literal(exponent)).then_some(base)
}

/// Whether `binary` is a timestamp `+` or `-` whose result native evaluation
/// checks for `Int64` overflow, as Arrow does.
fn is_checked_temporal_arithmetic(binary: &BinaryExpr, input_schema: &SchemaRef) -> bool {
    let op = match binary.op() {
        Operator::Plus => NativeBinaryOp::Add,
        Operator::Minus => NativeBinaryOp::Subtract,
        _ => return false,
    };
    match (physical_expr_data_type(binary.left(), input_schema), physical_expr_data_type(binary.right(), input_schema))
    {
        (Ok(left), Ok(right)) => temporal_arithmetic_can_fail_at_runtime(op, &left, &right),
        _ => false,
    }
}

/// Whether `binary` is a `/` that native evaluation runs as a decimal division
/// with a declared output type.
fn is_decimal_division(binary: &BinaryExpr, input_schema: &SchemaRef) -> bool {
    matches!(binary.op(), Operator::Divide)
        && declared_decimal_divide_output_type(binary, input_schema).is_ok_and(|declared| declared.is_some())
}

/// Whether `expr` or any expression below it has a [`fallible_operand`].
pub(crate) fn contains_fallible_operation(expr: &Arc<dyn PhysicalExpr>, input_schema: &SchemaRef) -> bool {
    if fallible_operand(expr, input_schema).is_some() {
        return true;
    }
    if let Some(dynamic_filter) = expr.downcast_ref::<DynamicFilterPhysicalExpr>() {
        return dynamic_filter.current().is_ok_and(|current| contains_fallible_operation(&current, input_schema));
    }
    expr.children().into_iter().any(|child| contains_fallible_operation(child, input_schema))
}

/// Most nodes the row activations of one lowered expression may add.
///
/// An activation embeds the guarded conditions before it, so each `WHEN`
/// condition that divides or casts doubles the activations that follow it. A
/// chain of 12 such conditions lowers to 32760 nodes, and the growth is
/// exponential in the chain length. A chain that exceeds the bound stays on
/// DataFusion.
pub(in crate::native) const MAX_ACTIVATION_NODES: usize = 4096;

/// The rejection for the fallible operation `expr` whose activation would
/// exceed [`MAX_ACTIVATION_NODES`].
pub(in crate::native) fn oversized_activation_rejection(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> ExpressionRejection {
    let rejection = ExpressionRejection::unsupported_expression(ExpressionCapability::CaseActivationSize);
    let rejection = if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        rejection.named_by_operator(binary_operator_subject(binary, input_schema))
    } else if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        physical_expr_data_type(cast.expr(), input_schema).map_or(rejection.clone(), |source| {
            rejection.with_subject(ExpressionRejectionSubject::Cast { source, target: cast.cast_type().clone() })
        })
    } else if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() {
        rejection.with_subject(ExpressionRejectionSubject::ScalarFunction(function.name().to_string()))
    } else {
        rejection
    };
    rejection.at_expression(expr)
}

pub(in crate::native) fn binary_operator_subject(
    binary: &BinaryExpr,
    input_schema: &SchemaRef,
) -> Option<ExpressionRejectionSubject> {
    Some(ExpressionRejectionSubject::BinaryOperator {
        operator: *binary.op(),
        left: physical_expr_data_type(binary.left(), input_schema).ok()?,
        right: physical_expr_data_type(binary.right(), input_schema).ok()?,
    })
}

fn is_infallible_integral_divisor(divisor: &Arc<dyn PhysicalExpr>) -> bool {
    let Some(literal) = divisor.downcast_ref::<Literal>() else {
        return false;
    };
    let value = match literal.value() {
        ScalarValue::Int8(Some(value)) => i128::from(*value),
        ScalarValue::Int16(Some(value)) => i128::from(*value),
        ScalarValue::Int32(Some(value)) => i128::from(*value),
        ScalarValue::Int64(Some(value)) => i128::from(*value),
        ScalarValue::UInt8(Some(value)) => i128::from(*value),
        ScalarValue::UInt16(Some(value)) => i128::from(*value),
        ScalarValue::UInt32(Some(value)) => i128::from(*value),
        ScalarValue::UInt64(Some(value)) => i128::from(*value),
        _ => return false,
    };
    value != 0 && value != -1
}

fn validate_scalar_function_expr(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let kind = ScalarFunctionKind::from_scalar_function(function)?;
    validate_scalar_function_kind(kind, function, input_schema)
        .map_err(|rejection| rejection.for_scalar_function(function.name()))
}

fn validate_scalar_function_kind(
    kind: ScalarFunctionKind,
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    match kind {
        ScalarFunctionKind::Substring => validate_substring_function(function, input_schema),
        ScalarFunctionKind::Extract => validate_extract_function(function, input_schema),
        ScalarFunctionKind::DateTrunc => validate_date_trunc_function(function, input_schema),
        ScalarFunctionKind::ToTimestampSeconds => validate_to_timestamp_seconds_function(function, input_schema),
        ScalarFunctionKind::ToDate | ScalarFunctionKind::ToTimestamp => {
            validate_string_to_temporal_function(function, input_schema)
        },
        ScalarFunctionKind::Lower | ScalarFunctionKind::Upper => validate_string_case_function(function, input_schema),
        ScalarFunctionKind::Trim | ScalarFunctionKind::LeftTrim | ScalarFunctionKind::RightTrim => {
            validate_trim_function(function, input_schema)
        },
        ScalarFunctionKind::Contains | ScalarFunctionKind::StartsWith | ScalarFunctionKind::EndsWith => {
            validate_string_predicate_function(function, input_schema)
        },
        ScalarFunctionKind::StringLength | ScalarFunctionKind::OctetLength => {
            validate_string_length_function(function, input_schema)
        },
        ScalarFunctionKind::RegexpReplace => validate_regexp_replace_function(function, input_schema),
        ScalarFunctionKind::Concat => validate_concat_function(function, input_schema),
        ScalarFunctionKind::Replace
        | ScalarFunctionKind::SplitPart
        | ScalarFunctionKind::Position
        | ScalarFunctionKind::Left
        | ScalarFunctionKind::Right => validate_string_function(kind, function, input_schema),
        ScalarFunctionKind::ListElement | ScalarFunctionKind::ListLength => {
            validate_list_function(kind, function, input_schema)
        },
        ScalarFunctionKind::Extremum(_) => validate_extremum_function(function, input_schema),
        ScalarFunctionKind::Abs => validate_abs_function(function, input_schema),
        ScalarFunctionKind::UnaryMath(UnaryMathOp::Floor | UnaryMathOp::Ceil) => {
            validate_floor_ceil_function(function, input_schema)
        },
        ScalarFunctionKind::UnaryMath(_) => validate_unary_math_function(function, input_schema),
        ScalarFunctionKind::Power => validate_power_function(function, input_schema),
        ScalarFunctionKind::Round => validate_round_function(function, input_schema),
        ScalarFunctionKind::NullIf => validate_nullif_function(function, input_schema),
    }
}

fn validate_substring_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let args = function.args();
    validate_substring_arguments_contract(function)?;
    validate_physical_expr(&args[0], input_schema)?;
    validate_string_expr(&args[0], input_schema)
}

fn validate_extract_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let unsupported_field = || ExpressionRejection::unsupported_expression(ExpressionCapability::ExtractField);
    let [field, expr] = function.args() else {
        return Err(scalar_function_arguments());
    };
    let field = NativeDatePart::from_sql_name(&literal_string(field).map_err(|_| unsupported_field())?)
        .filter(|field| NativeDatePart::EXTRACT_FIELDS.contains(field))
        .ok_or_else(unsupported_field)?;
    validate_physical_expr(expr, input_schema)?;
    if NativeDatePart::EXTRACT_TIME_FIELDS.contains(&field) {
        validate_timestamp_expr(expr, input_schema)
    } else {
        validate_date_or_timestamp_expr(expr, input_schema)
    }
}

fn validate_date_trunc_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let [field, expr] = function.args() else {
        return Err(scalar_function_arguments());
    };
    // DataFusion's date_trunc has no nanosecond granularity and fails such a
    // call at execution, so lowering it would answer a query DataFusion rejects.
    NativeDatePart::from_sql_name(&literal_string_argument(field)?)
        .filter(|field| *field != NativeDatePart::Nanosecond && NativeDatePart::DATE_TRUNC_FIELDS.contains(field))
        .ok_or_else(scalar_function_arguments)?;
    validate_physical_expr(expr, input_schema)?;
    let input_type = physical_expr_data_type(expr, input_schema)?;
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if matches!(
        (&input_type, &output_type),
        (DataType::Timestamp(input_unit, None), DataType::Timestamp(output_unit, None)) if input_unit == output_unit
    ) {
        Ok(())
    } else {
        Err(unsupported_type())
    }
}

fn validate_to_timestamp_seconds_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let [expr] = function.args() else {
        return Err(scalar_function_arguments());
    };
    validate_physical_expr(expr, input_schema)?;
    let source_type = physical_expr_data_type(expr, input_schema)?;
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if is_supported_to_timestamp_seconds_cast(&source_type, &output_type) { Ok(()) } else { Err(unsupported_type()) }
}

fn validate_string_to_temporal_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let input = string_to_temporal_input(function, input_schema).ok_or_else(scalar_function_arguments)?;
    validate_physical_expr(input, input_schema)?;
    let source_type = physical_expr_data_type(input, input_schema)?;
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if is_supported_native_cast(&source_type, &output_type) { Ok(()) } else { Err(unsupported_type()) }
}

/// Validates a function of one string expression whose other arguments are
/// literals, and that those literals have a libcudf form with the SQL result.
fn validate_string_function(
    kind: ScalarFunctionKind,
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let arguments_are_supported = match (kind, function.args()) {
        (ScalarFunctionKind::Replace, [_, target, replacement]) => {
            literal_string_argument(replacement)?;
            !literal_string_argument(target)?.is_empty()
        },
        (ScalarFunctionKind::SplitPart, [_, delimiter, position]) => {
            !literal_string_argument(delimiter)?.is_empty() && literal_i32_argument(position)? > 0
        },
        (ScalarFunctionKind::Position, [_, substring]) => literal_string_argument(substring).is_ok(),
        (ScalarFunctionKind::Left | ScalarFunctionKind::Right, [_, count]) => literal_i32_argument(count)? != i32::MIN,
        _ => false,
    };
    if !arguments_are_supported {
        return Err(scalar_function_arguments());
    }
    let input = &function.args()[0];
    validate_physical_expr(input, input_schema)?;
    validate_string_expr(input, input_schema)
}

/// Validates a function of one carried list whose other argument is a constant.
///
/// `array_length` may name a dimension, and only the first one counts the
/// elements of a list of scalars. A fixed-size list is not a list these
/// functions read, and the cast DataFusion plans over one has no native form.
fn validate_list_function(
    kind: ScalarFunctionKind,
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let list = match (kind, function.args()) {
        (ScalarFunctionKind::ListElement, [list, index]) => {
            literal_i32_argument(index)?;
            list
        },
        (ScalarFunctionKind::ListLength, [list]) => list,
        (ScalarFunctionKind::ListLength, [list, dimension]) if literal_i32_argument(dimension)? == 1 => list,
        _ => return Err(scalar_function_arguments()),
    };
    validate_physical_expr(list, input_schema)?;
    let list_type = physical_expr_data_type(list, input_schema)?;
    if matches!(list_type, DataType::List(_) | DataType::LargeList(_)) && is_list_carry_type(&list_type) {
        Ok(())
    } else {
        Err(unsupported_type())
    }
}

/// DataFusion coerces every argument of `greatest` and `least` to one type.
fn validate_extremum_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    let has_native_order = is_numeric_or_decimal_type(&output_type)
        || is_string_type(&output_type)
        || matches!(output_type, DataType::Boolean | DataType::Date32 | DataType::Timestamp(_, _));
    if !has_native_order || !is_supported_arrow_type(&output_type) {
        return Err(unsupported_type());
    }
    for argument in function.args() {
        validate_physical_expr(argument, input_schema)?;
        if physical_expr_data_type(argument, input_schema)? != output_type {
            return Err(unsupported_type());
        }
    }
    Ok(())
}

fn validate_string_case_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let [expr] = function.args() else {
        return Err(scalar_function_arguments());
    };
    validate_physical_expr(expr, input_schema)?;
    validate_string_expr(expr, input_schema)
}

fn validate_trim_function(function: &ScalarFunctionExpr, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    let args = function.args();
    if !(1..=2).contains(&args.len()) {
        return Err(scalar_function_arguments());
    }
    validate_physical_expr(&args[0], input_schema)?;
    validate_string_expr(&args[0], input_schema)?;
    if args.len() == 2 {
        validate_literal_string(&args[1])?;
    }
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if is_supported_arrow_type(&output_type) && is_string_type(&output_type) { Ok(()) } else { Err(unsupported_type()) }
}

fn validate_string_predicate_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let [expr, pattern] = function.args() else {
        return Err(scalar_function_arguments());
    };
    validate_physical_expr(expr, input_schema)?;
    validate_string_expr(expr, input_schema)?;
    validate_literal_string(pattern)?;
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if matches!(output_type, DataType::Boolean) { Ok(()) } else { Err(unsupported_type()) }
}

fn validate_string_length_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let [expr] = function.args() else {
        return Err(scalar_function_arguments());
    };
    validate_physical_expr(expr, input_schema)?;
    validate_string_expr(expr, input_schema)?;
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if is_supported_arrow_type(&output_type) && is_integral_type(&output_type) {
        Ok(())
    } else {
        Err(unsupported_type())
    }
}

fn validate_regexp_replace_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let (expr, pattern, replacement) = match function.args() {
        [expr, pattern, replacement] => (expr, pattern, replacement),
        [expr, pattern, replacement, flags] if literal_string_argument(flags).as_deref() == Ok("g") => {
            (expr, pattern, replacement)
        },
        _ => return Err(scalar_function_arguments()),
    };
    validate_physical_expr(expr, input_schema)?;
    validate_string_expr(expr, input_schema)?;
    validate_literal_string(pattern)?;
    validate_literal_string(replacement)?;
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if is_supported_arrow_type(&output_type) && is_string_type(&output_type) { Ok(()) } else { Err(unsupported_type()) }
}

fn validate_concat_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    if function.args().is_empty() {
        return Err(scalar_function_arguments());
    }
    for expr in function.args() {
        validate_physical_expr(expr, input_schema)?;
        validate_string_expr(expr, input_schema)?;
    }
    Ok(())
}

fn validate_abs_function(function: &ScalarFunctionExpr, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    let [expr] = function.args() else {
        return Err(scalar_function_arguments());
    };
    validate_physical_expr(expr, input_schema)?;
    validate_numeric_or_decimal_expr(expr, input_schema)?;
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if is_supported_arrow_type(&output_type) && is_numeric_or_decimal_type(&output_type) {
        Ok(())
    } else {
        Err(unsupported_type())
    }
}

fn validate_unary_math_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let [expr] = function.args() else {
        return Err(scalar_function_arguments());
    };
    validate_physical_expr(expr, input_schema)?;
    validate_numeric_or_decimal_expr(expr, input_schema)?;
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if is_supported_arrow_type(&output_type) && is_numeric_or_decimal_type(&output_type) {
        Ok(())
    } else {
        Err(unsupported_type())
    }
}

fn validate_floor_ceil_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let [expr] = function.args() else {
        return Err(scalar_function_arguments());
    };
    validate_physical_expr(expr, input_schema)?;
    let input_type = physical_expr_data_type(expr, input_schema)?;
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if matches!(input_type, DataType::Float32 | DataType::Float64) && output_type == input_type {
        Ok(())
    } else {
        Err(unsupported_type())
    }
}

/// DataFusion casts both arguments of `power` to `Float64`.
fn validate_power_function(function: &ScalarFunctionExpr, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    for operand in power_operands(function).ok_or_else(scalar_function_arguments)? {
        validate_physical_expr(operand, input_schema)?;
        if physical_expr_data_type(operand, input_schema)? != DataType::Float64 {
            return Err(unsupported_type());
        }
    }
    Ok(())
}

fn validate_round_function(function: &ScalarFunctionExpr, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    let args = function.args();
    if !(1..=2).contains(&args.len()) {
        return Err(scalar_function_arguments());
    }
    validate_physical_expr(&args[0], input_schema)?;
    validate_numeric_or_decimal_expr(&args[0], input_schema)?;
    if args.len() == 2 {
        literal_i32_argument(&args[1])?;
    }
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if is_supported_arrow_type(&output_type) && is_numeric_or_decimal_type(&output_type) {
        Ok(())
    } else {
        Err(unsupported_type())
    }
}

fn validate_nullif_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let [left, right] = function.args() else {
        return Err(scalar_function_arguments());
    };
    validate_physical_expr(left, input_schema)?;
    validate_physical_expr(right, input_schema)?;
    let left_type = physical_expr_data_type(left, input_schema)?;
    let right_type = physical_expr_data_type(right, input_schema)?;
    validate_compatible_expr_types(&left_type, &right_type)?;
    let output_type = function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression())?;
    if !is_supported_arrow_type(&output_type) {
        return Err(unsupported_type());
    }
    validate_compatible_expr_types(&left_type, &output_type)
}

fn validate_column_type(column: &Column, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    let data_type = resolved_column_data_type(column, input_schema)?;
    if is_supported_arrow_type(data_type) { Ok(()) } else { Err(unsupported_type()) }
}

fn resolved_column_data_type<'a>(
    column: &Column,
    input_schema: &'a SchemaRef,
) -> Result<&'a DataType, ExpressionRejection> {
    resolve_column(column, input_schema).map(|resolved| resolved.field().data_type())
}

fn validate_literal(value: &ScalarValue) -> Result<(), ExpressionRejection> {
    if matches!(value, ScalarValue::IntervalMonthDayNano(Some(_))) {
        return Err(unsupported_expression());
    }
    validate_native_literal(value, NativeLiteralContext::Expression).map_err(|_| {
        ExpressionRejection::unsupported_expression(ExpressionCapability::Literal)
            .with_subject(ExpressionRejectionSubject::LiteralType(value.data_type()))
    })
}

fn literal_string_argument(expr: &Arc<dyn PhysicalExpr>) -> Result<String, ExpressionRejection> {
    literal_string(expr)
        .map_err(|_| ExpressionRejection::unsupported_expression(ExpressionCapability::ScalarFunctionArguments))
}

fn literal_i32_argument(expr: &Arc<dyn PhysicalExpr>) -> Result<i32, ExpressionRejection> {
    literal_i32(expr)
        .map_err(|_| ExpressionRejection::unsupported_expression(ExpressionCapability::ScalarFunctionArguments))
}

fn validate_binary_expr(binary: &BinaryExpr, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    let left_interval = is_interval_literal_expr(binary.left());
    let right_interval = is_interval_literal_expr(binary.right());
    if left_interval || right_interval {
        return validate_interval_binary_expr(binary, input_schema, left_interval, right_interval)
            .map_err(|rejection| rejection.named_by_operator(binary_operator_subject(binary, input_schema)));
    }

    validate_physical_expr(binary.left(), input_schema)?;
    validate_physical_expr(binary.right(), input_schema)?;
    validate_binary_operator_contract(binary, input_schema)
        .map_err(|rejection| rejection.named_by_operator(binary_operator_subject(binary, input_schema)))
}

fn validate_binary_operator_contract(binary: &BinaryExpr, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    let operator = SupportedBinaryOperator::from_datafusion(binary.op())?;
    let left_type = physical_expr_data_type(binary.left(), input_schema)?;
    let right_type = physical_expr_data_type(binary.right(), input_schema)?;
    // Two timestamps with a timezone compare as instants. Arithmetic on one, and
    // a comparison with wall clock time, would need the zone.
    let left_is_zoned = is_timestamp_with_timezone(&left_type);
    let right_is_zoned = is_timestamp_with_timezone(&right_type);
    if (operator.is_arithmetic() && (left_is_zoned || right_is_zoned))
        || (operator.is_comparison() && left_is_zoned != right_is_zoned)
    {
        return Err(unsupported_type());
    }
    if (operator.is_arithmetic() || operator.is_comparison())
        && (is_list_carry_type(&left_type)
            || is_list_carry_type(&right_type)
            || is_narrow_decimal_carry(&left_type)
            || is_narrow_decimal_carry(&right_type))
    {
        return Err(unsupported_type());
    }
    if matches!((binary.op(), &left_type, &right_type), (Operator::Minus, DataType::Date32, DataType::Date32)) {
        return Err(unsupported_type());
    }
    if let SupportedBinaryOperator::RegexMatch(regex) = operator {
        validate_string_expr(binary.left(), input_schema)?;
        validate_regex_pattern(&regex_match_pattern(regex, binary.right())?)?;
    }
    if matches!(binary.op(), Operator::StringConcat) {
        validate_string_expr(binary.left(), input_schema)?;
        validate_string_expr(binary.right(), input_schema)?;
    }
    if matches!(binary.op(), Operator::Modulo) {
        validate_remainder_operand_type(binary.left(), input_schema)?;
        validate_remainder_operand_type(binary.right(), input_schema)?;
    }
    if matches!(binary.op(), Operator::Divide) {
        declared_decimal_divide_output_type(binary, input_schema)?;
    }
    if matches!(
        binary.op(),
        Operator::BitwiseAnd
            | Operator::BitwiseOr
            | Operator::BitwiseXor
            | Operator::BitwiseShiftLeft
            | Operator::BitwiseShiftRight
    ) {
        validate_integral_operand_type(binary.left(), input_schema)?;
        validate_integral_operand_type(binary.right(), input_schema)?;
    }
    Ok(())
}

fn validate_interval_binary_expr(
    binary: &BinaryExpr,
    input_schema: &SchemaRef,
    left_interval: bool,
    right_interval: bool,
) -> Result<(), ExpressionRejection> {
    let unsupported_interval = || ExpressionRejection::unsupported_expression(ExpressionCapability::IntervalArithmetic);
    if left_interval == right_interval {
        return Err(unsupported_interval());
    }
    match (binary.op(), left_interval, right_interval) {
        (Operator::Plus, true, false) => {
            validate_datetime_interval_operand(binary.right(), binary.left(), input_schema)
        },
        (Operator::Plus | Operator::Minus, false, true) => {
            validate_datetime_interval_operand(binary.left(), binary.right(), input_schema)
        },
        _ => Err(unsupported_interval()),
    }
}

fn validate_datetime_interval_operand(
    expr: &Arc<dyn PhysicalExpr>,
    interval: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    validate_physical_expr(expr, input_schema)?;
    let data_type = physical_expr_data_type(expr, input_schema)?;
    let fits_resolution = interval
        .downcast_ref::<Literal>()
        .and_then(|literal| native_literal_value(literal.value(), NativeLiteralContext::Expression).ok())
        .is_some_and(|interval| interval.interval_fits_datetime_resolution(&data_type));
    if matches!(data_type, DataType::Date32 | DataType::Timestamp(_, None)) && fits_resolution {
        Ok(())
    } else {
        Err(ExpressionRejection::unsupported_expression(ExpressionCapability::IntervalArithmetic))
    }
}

fn validate_remainder_operand_type(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let data_type = physical_expr_data_type(expr, input_schema)?;
    if matches!(data_type, DataType::Float32 | DataType::Float64) {
        Ok(())
    } else {
        validate_integral_operand_type(expr, input_schema)
    }
}

fn validate_integral_operand_type(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let data_type = physical_expr_data_type(expr, input_schema)?;
    if matches!(
        data_type,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
    ) {
        Ok(())
    } else {
        Err(unsupported_type())
    }
}

pub(super) fn validate_literal_string(expr: &Arc<dyn PhysicalExpr>) -> Result<(), ExpressionRejection> {
    literal_string_argument(expr).map(|_| ())
}

pub(super) fn validate_substring_arguments_contract(function: &ScalarFunctionExpr) -> Result<(), ExpressionRejection> {
    let unsupported_arguments =
        || ExpressionRejection::unsupported_expression(ExpressionCapability::SubstringArguments);
    let args = function.args();
    if !(2..=3).contains(&args.len()) {
        return Err(unsupported_arguments());
    }
    let start = literal_i32(&args[1]).map_err(|_| unsupported_arguments())?;
    if start < 1 {
        return Err(unsupported_arguments());
    }
    if args.len() == 3 {
        let length = literal_i32(&args[2]).map_err(|_| unsupported_arguments())?;
        if length < 0 || substring_stop_position(start, length).is_none() {
            return Err(unsupported_arguments());
        }
    }
    Ok(())
}

fn validate_string_expr(expr: &Arc<dyn PhysicalExpr>, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    let data_type = physical_expr_data_type(expr, input_schema)?;
    if is_string_type(&data_type) { Ok(()) } else { Err(unsupported_type()) }
}

fn validate_date_or_timestamp_expr(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let data_type = physical_expr_data_type(expr, input_schema)?;
    if matches!(data_type, DataType::Date32 | DataType::Timestamp(_, None)) { Ok(()) } else { Err(unsupported_type()) }
}

fn validate_timestamp_expr(expr: &Arc<dyn PhysicalExpr>, input_schema: &SchemaRef) -> Result<(), ExpressionRejection> {
    let data_type = physical_expr_data_type(expr, input_schema)?;
    if matches!(data_type, DataType::Timestamp(_, None)) { Ok(()) } else { Err(unsupported_type()) }
}

fn validate_numeric_or_decimal_expr(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    let data_type = physical_expr_data_type(expr, input_schema)?;
    if is_numeric_or_decimal_type(&data_type) { Ok(()) } else { Err(unsupported_type()) }
}

fn validate_boolean_type(data_type: &DataType) -> Result<(), ExpressionRejection> {
    if matches!(data_type, DataType::Boolean) { Ok(()) } else { Err(unsupported_type()) }
}

fn validate_compatible_expr_types(left: &DataType, right: &DataType) -> Result<(), ExpressionRejection> {
    if compatible_types(left, right) {
        Ok(())
    } else {
        Err(ExpressionRejection::unsupported_type(ExpressionCapability::CompatibleTypes))
    }
}

pub(in crate::native) fn physical_expr_data_type(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<DataType, ExpressionRejection> {
    if let Some(column) = expr.downcast_ref::<Column>() {
        return resolved_column_data_type(column, input_schema).cloned();
    }
    if let Some(literal) = expr.downcast_ref::<Literal>() {
        return Ok(literal.value().data_type());
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        let left_type = physical_expr_data_type(binary.left(), input_schema)?;
        let right_type = physical_expr_data_type(binary.right(), input_schema)?;
        return BinaryTypeCoercer::new(&left_type, binary.op(), &right_type).get_result_type().map_err(|_error| {
            ExpressionRejection::unsupported_expression(ExpressionCapability::DataFusionTypeResolution)
        });
    }
    if let Some(negative) = expr.downcast_ref::<NegativeExpr>() {
        return physical_expr_data_type(negative.arg(), input_schema);
    }
    if expr.downcast_ref::<NotExpr>().is_some()
        || expr.downcast_ref::<IsNullExpr>().is_some()
        || expr.downcast_ref::<IsNotNullExpr>().is_some()
        || expr.downcast_ref::<LikeExpr>().is_some()
        || expr.downcast_ref::<InListExpr>().is_some()
    {
        return Ok(DataType::Boolean);
    }
    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        return Ok(cast.cast_type().clone());
    }
    if let Some(try_cast) = expr.downcast_ref::<TryCastExpr>() {
        return Ok(try_cast.cast_type().clone());
    }
    if let Some(case) = expr.downcast_ref::<CaseExpr>() {
        return case_expr_data_type(case, input_schema);
    }
    if let Some(dynamic_filter) = expr.downcast_ref::<DynamicFilterPhysicalExpr>() {
        let current = dynamic_filter.current().map_err(|_error| unsupported_expression())?;
        return physical_expr_data_type(&current, input_schema);
    }
    if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() {
        return function.data_type(input_schema.as_ref()).map_err(|_error| unsupported_expression());
    }
    Err(unsupported_expression())
}

pub(in crate::native) fn case_expr_data_type(
    case: &CaseExpr,
    input_schema: &SchemaRef,
) -> Result<DataType, ExpressionRejection> {
    for (_when, then) in case.when_then_expr() {
        let data_type = physical_expr_data_type(then, input_schema)?;
        if data_type != DataType::Null {
            return Ok(data_type);
        }
    }
    case.else_expr().map_or(Ok(DataType::Null), |expr| physical_expr_data_type(expr, input_schema))
}

pub(in crate::native) fn declared_decimal_divide_output_type(
    binary: &BinaryExpr,
    input_schema: &SchemaRef,
) -> Result<Option<DataType>, ExpressionRejection> {
    let left_type = physical_expr_data_type(binary.left(), input_schema)?;
    let right_type = physical_expr_data_type(binary.right(), input_schema)?;
    if !matches!(left_type, DataType::Decimal128(_, _)) && !matches!(right_type, DataType::Decimal128(_, _)) {
        return Ok(None);
    }
    let declared_type =
        BinaryTypeCoercer::new(&left_type, binary.op(), &right_type).get_result_type().map_err(|_error| {
            ExpressionRejection::unsupported_expression(ExpressionCapability::DataFusionTypeResolution)
        })?;
    if !matches!(declared_type, DataType::Decimal128(_, _)) {
        return Ok(None);
    }
    if !is_supported_arrow_type(&declared_type) {
        return Err(ExpressionRejection::unsupported_type(ExpressionCapability::BinaryOperandTypes));
    }
    Ok(Some(declared_type))
}
