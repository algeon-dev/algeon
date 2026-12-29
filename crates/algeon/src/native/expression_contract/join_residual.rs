use std::{borrow::Cow, sync::Arc};

use arrow::{
    array::{RecordBatch, RecordBatchOptions},
    datatypes::{DataType, Schema, SchemaRef},
};
use datafusion::{
    common::{
        JoinSide as DataFusionJoinSide, ScalarValue,
        tree_node::{Transformed, TreeNode},
    },
    logical_expr::Operator,
    physical_expr::{
        PhysicalExpr, ScalarFunctionExpr,
        expressions::{
            BinaryExpr, CaseExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, Literal, NotExpr,
        },
        split_conjunction,
        utils::collect_columns,
    },
    physical_expr_common::physical_expr::is_volatile,
    physical_plan::joins::utils::JoinFilter,
};
use query_engine::rapids_backend::rapids_backend;
use query_planning::{
    capability::keyed_join_filters_matched_pairs,
    datatypes::{is_ast_arithmetic_type, is_ast_null_aware_comparison_type, is_supported_ast_cast},
    plan::{JoinSide as NativeJoinSide, JoinType as NativeJoinType},
    validation::is_integral_type,
};

use super::{
    ExpressionCapability, ExpressionRejection, ExpressionRejectionSubject, ValidatedPhysicalExpr,
    binary_operator_subject, contains_fallible_operation, fallible_operand, is_null_literal, physical_expr_data_type,
    product_power_exponent, validate_physical_expr_contract,
};
use crate::native::literal::{NativeLiteralContext, is_interval_literal_expr, native_literal_value};

/// Proof that a join filter satisfies both the general physical-expression
/// contract and the native join residual contract.
///
/// The residual keeps the operators the cuDF join AST evaluates. Each other
/// subexpression that reads one input and cannot fail is a
/// [`JoinResidualMaterializationSite`]: lowering evaluates it on every row of
/// that input before the join and the residual reads the result as a column.
/// A checked operation stays in the residual, whether it reads one input or
/// both, and so does arithmetic over both inputs that the AST does not
/// evaluate. The residual then runs as the filter over key-matched pairs
/// ([`Self::evaluates_after_matching`]).
#[derive(Debug)]
pub(in crate::native) struct ValidatedJoinResidual<'a> {
    filter: Cow<'a, JoinFilter>,
    expression: ValidatedPhysicalExpr,
    left_schema: SchemaRef,
    right_schema: SchemaRef,
    materializations: Vec<JoinResidualMaterializationSite>,
    has_keys: bool,
    filters_matched_pairs: bool,
    after_matching: bool,
}

/// A residual subexpression that lowering evaluates on one join input before
/// the join. Sites are distinct `Arc`s in residual pre-order, and lowering
/// substitutes each by pointer identity.
#[derive(Debug)]
pub(in crate::native) struct JoinResidualMaterializationSite {
    pub(in crate::native) expr: Arc<dyn PhysicalExpr>,
    pub(in crate::native) side: DataFusionJoinSide,
}

impl ValidatedJoinResidual<'_> {
    /// The filter to lower. Casts that validation moved into the branches of a
    /// `CASE` make it differ from the join's own.
    pub(in crate::native) fn filter(&self) -> &JoinFilter {
        &self.filter
    }

    pub(in crate::native) fn expression(&self) -> &ValidatedPhysicalExpr {
        &self.expression
    }

    pub(in crate::native) fn left_schema(&self) -> &SchemaRef {
        &self.left_schema
    }

    pub(in crate::native) fn right_schema(&self) -> &SchemaRef {
        &self.right_schema
    }

    /// Whether the join has equality keys.
    pub(in crate::native) fn has_keys(&self) -> bool {
        self.has_keys
    }

    /// Whether the join can filter its key-matched pairs
    /// ([`keyed_join_filters_matched_pairs`]). The residual of any other join
    /// runs only in the cuDF join AST, for which lowering rewrites `CASE`.
    pub(in crate::native) fn filters_matched_pairs(&self) -> bool {
        self.filters_matched_pairs
    }

    /// Whether lowering emits the residual for the filter over key-matched
    /// pairs instead of the cuDF join AST. It does exactly when the join filters
    /// its matched pairs ([`keyed_join_filters_matched_pairs`]) and the
    /// residual keeps a checked operation ([`fallible_operand`]) or another
    /// operation over both inputs that the AST does not evaluate. Query planning
    /// classifies such a residual `KeyedEquiPostFilter`, because the AST refuses
    /// it.
    pub(in crate::native) fn evaluates_after_matching(&self) -> bool {
        self.after_matching
    }

    pub(in crate::native) fn materializations(&self) -> &[JoinResidualMaterializationSite] {
        &self.materializations
    }
}

/// Validates `filter`, the residual of a join whose native type and build side
/// are `keyed_join` when it has equality keys and `None` when it has none.
///
/// A kept checked operation, over one input or both, runs only in the checked
/// filter over key-matched pairs, which query planning gives a keyed inner
/// join and a semi join that builds its right side
/// ([`keyed_join_filters_matched_pairs`]). For any other join the residual is
/// rejected with the reason of the first such operation, which names it.
/// Any other expression over both inputs that the AST does not evaluate, such
/// as a decimal `+` or a `LIKE`, is admitted only in that filter. A
/// floating-point null-aware comparison over both inputs is admitted
/// only for a join that has the filter, because the AST compares `NaN` as
/// distinct from itself. A `power` over both inputs is admitted for any join
/// when it is a product ([`product_power_exponent`]).
///
/// An operation above a `CASE` over both inputs that the AST does not evaluate
/// first moves into the branches ([`push_operations_into_case`]).
pub(in crate::native) fn validate_join_residual<'a>(
    filter: &'a JoinFilter,
    left_schema: &SchemaRef,
    right_schema: &SchemaRef,
    keyed_join: Option<(&NativeJoinType, NativeJoinSide)>,
) -> Result<ValidatedJoinResidual<'a>, ExpressionRejection> {
    validate_residual(filter, left_schema, right_schema, keyed_join).map_err(ExpressionRejection::of_join_condition)
}

fn validate_residual<'a>(
    filter: &'a JoinFilter,
    left_schema: &SchemaRef,
    right_schema: &SchemaRef,
    keyed_join: Option<(&NativeJoinType, NativeJoinSide)>,
) -> Result<ValidatedJoinResidual<'a>, ExpressionRejection> {
    let filter = push_operations_into_case(filter);
    let expression = validate_physical_expr_contract(filter.expression(), filter.schema())?;
    let residual = filter.expression();
    let mut shape = ResidualShape {
        filter: &filter,
        materializations: Vec::new(),
        first_post_join_operation: None,
        first_float_null_aware_comparison: None,
    };
    // Lowering takes the conjuncts apart too, so a condition that spans two of
    // them is no site of its own.
    split_conjunction(residual).into_iter().try_for_each(|conjunct| shape.visit(conjunct))?;
    // No materialization site can fail, so every checked operation stays in
    // the residual.
    let checked_operation = first_fallible_operation(residual, filter.schema());
    let filters_matched_pairs =
        keyed_join.is_some_and(|(join_type, build_side)| keyed_join_filters_matched_pairs(join_type, build_side));
    if !filters_matched_pairs && let Some(rejection) = shape.first_float_null_aware_comparison {
        return Err(rejection);
    }
    if !filters_matched_pairs {
        if let Some(operation) = checked_operation {
            return Err(checked_operation_rejection(operation, filter.schema()));
        }
        if let Some(rejection) = shape.first_post_join_operation {
            return Err(rejection);
        }
    }
    let after_matching =
        filters_matched_pairs && (checked_operation.is_some() || shape.first_post_join_operation.is_some());
    validate_join_residual_side_indices(residual, &filter, left_schema, right_schema)
        .map_err(|rejection| rejection.at_expression(residual))?;

    let (reads_left, reads_right) =
        join_filter_expr_sides(residual, &filter).map_err(|rejection| rejection.at_expression(residual))?;
    if !reads_left || !reads_right {
        return Err(ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualSides)
            .at_expression(residual));
    }

    let materializations = shape.materializations;
    Ok(ValidatedJoinResidual {
        filter,
        expression,
        left_schema: Arc::clone(left_schema),
        right_schema: Arc::clone(right_schema),
        materializations,
        has_keys: keyed_join.is_some(),
        filters_matched_pairs,
        after_matching,
    })
}

/// `filter` with each operation above a `CASE` of both inputs moved into the
/// branches, unless the operation can fail or the AST evaluates it. A cast that
/// coerces the `CASE` to another type is one, and so are an interval offset and
/// a string function. On the result of a branch, such an operation often reads
/// one input and can run before the join, where it cannot on the whole `CASE`.
fn push_operations_into_case(filter: &JoinFilter) -> Cow<'_, JoinFilter> {
    let schema = filter.schema();
    let pushed = Arc::clone(filter.expression()).transform_up(|expr| {
        let stays = is_inline_operator(&expr, schema) && !is_interval_arithmetic(&expr);
        let pushed = if stays { None } else { case_of_results(&expr, filter) };
        Ok(match pushed {
            Some(case) if !Arc::ptr_eq(&case, &expr) => Transformed::yes(case),
            _ => Transformed::no(expr),
        })
    });
    match pushed {
        Ok(Transformed { data, transformed: true, .. }) => {
            Cow::Owned(JoinFilter::new(data, filter.column_indices().to_vec(), Arc::clone(schema)))
        },
        _ => Cow::Borrowed(filter),
    }
}

/// `expr` as a `CASE` over both inputs: `expr` itself, or the `CASE` its only
/// operand that reads a column is, with `expr` applied to each result. `None`
/// for any other expression and for an operation that can fail.
fn case_of_results(expr: &Arc<dyn PhysicalExpr>, filter: &JoinFilter) -> Option<Arc<dyn PhysicalExpr>> {
    if !matches!(join_filter_expr_sides(expr, filter), Ok((true, true))) {
        return None;
    }
    if expr.downcast_ref::<CaseExpr>().is_some() {
        return Some(Arc::clone(expr));
    }
    if fallible_operand(expr, filter.schema()).is_some() {
        return None;
    }
    let operands = expr.children().into_iter().cloned().collect::<Vec<_>>();
    let mut reads_columns = (0..operands.len()).filter(|index| !collect_columns(&operands[*index]).is_empty());
    let (index, None) = (reads_columns.next()?, reads_columns.next()) else {
        return None;
    };
    let on_result = |result: &Arc<dyn PhysicalExpr>| {
        let mut operands = operands.clone();
        operands[index] = Arc::clone(result);
        Arc::clone(expr).with_new_children(operands).ok()
    };
    apply_to_case_results(&case_of_results(&operands[index], filter)?, &on_result, filter)
}

/// `case`, a `CASE` over both inputs, with `operation` applied to each result.
fn apply_to_case_results(
    case: &Arc<dyn PhysicalExpr>,
    operation: &impl Fn(&Arc<dyn PhysicalExpr>) -> Option<Arc<dyn PhysicalExpr>>,
    filter: &JoinFilter,
) -> Option<Arc<dyn PhysicalExpr>> {
    let case_type = physical_expr_data_type(case, filter.schema()).ok()?;
    let case = case.downcast_ref::<CaseExpr>()?;
    let apply = |result: &Arc<dyn PhysicalExpr>| match join_filter_expr_sides(result, filter).ok()? {
        (false, false) => constant_value(&operation(result)?),
        (true, true) if result.downcast_ref::<CaseExpr>().is_some() => apply_to_case_results(result, operation, filter),
        _ => operation(result),
    };
    let branches = case
        .when_then_expr()
        .iter()
        .map(|(when, then)| Some((Arc::clone(when), apply(then)?)))
        .collect::<Option<Vec<_>>>()?;
    // The operation can have a value for a NULL operand, as `greatest` does.
    let no_match: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(ScalarValue::try_from(&case_type).ok()?));
    let else_expr = apply(case.else_expr().unwrap_or(&no_match))?;
    Some(Arc::new(CaseExpr::try_new(case.expr().cloned(), branches, Some(else_expr)).ok()?))
}

/// The literal `expr`, which reads no column, evaluates to. `None` for a call
/// such as `random()`, which has another value on each row.
fn constant_value(expr: &Arc<dyn PhysicalExpr>) -> Option<Arc<dyn PhysicalExpr>> {
    if is_volatile(expr) {
        return None;
    }
    let one_row = RecordBatchOptions::new().with_row_count(Some(1));
    let row = RecordBatch::try_new_with_options(Arc::new(Schema::empty()), Vec::new(), &one_row).ok()?;
    let value = expr.evaluate(&row).ok()?.into_array(1).ok()?;
    Some(Arc::new(Literal::new(ScalarValue::try_from_array(&value, 0).ok()?)))
}

/// Most expression nodes the form of one join condition without `CASE` may
/// have. Each `CASE` operand of an operator multiplies the branches of the
/// others, so the size is exponential in the number of such operands, and the
/// AST evaluates all of it for every candidate pair.
pub(crate) const MAX_CASE_REWRITE_NODES: usize = 4096;

/// The rejection for `condition`, a residual or one of its `AND` operands,
/// whose form without `CASE` is too large for the AST.
pub(in crate::native) fn oversized_case_rejection(condition: &Arc<dyn PhysicalExpr>) -> ExpressionRejection {
    ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualCaseSize)
        .at_expression(condition)
        .of_join_condition()
}

/// Walk of a residual that admits its shape and records its materialization
/// sites.
struct ResidualShape<'f> {
    filter: &'f JoinFilter,
    materializations: Vec<JoinResidualMaterializationSite>,
    /// The rejection of the first operation over both inputs that cannot fail
    /// but that the AST does not evaluate. The filter over matched pairs
    /// evaluates it, so it is admitted when the join has that filter.
    first_post_join_operation: Option<ExpressionRejection>,
    /// The rejection of the first null-aware comparison over both inputs that
    /// the AST does not evaluate as DataFusion does
    /// ([`is_ast_null_aware_comparison_type`]). Query planning runs a residual
    /// that has one as the filter over matched pairs, so it is admitted when
    /// the join has that filter.
    first_float_null_aware_comparison: Option<ExpressionRejection>,
}

impl ResidualShape<'_> {
    fn visit(&mut self, expr: &Arc<dyn PhysicalExpr>) -> Result<(), ExpressionRejection> {
        self.visit_shape(expr).map_err(|rejection| rejection.at_expression(expr))
    }

    fn visit_children(&mut self, expr: &Arc<dyn PhysicalExpr>) -> Result<(), ExpressionRejection> {
        expr.children().into_iter().try_for_each(|child| self.visit(child))
    }

    fn visit_shape(&mut self, expr: &Arc<dyn PhysicalExpr>) -> Result<(), ExpressionRejection> {
        if expr.downcast_ref::<Column>().is_some() || expr.downcast_ref::<Literal>().is_some() {
            return Ok(());
        }
        let schema = self.filter.schema();
        if is_interval_arithmetic(expr)
            && !contains_fallible_operation(expr, schema)
            && let Some(side) = join_filter_expr_single_side(expr, self.filter)
        {
            self.materialize(expr, side);
            return Ok(());
        }
        // An `IN` list with NULL is `x = a OR NULL`, and a negated one is
        // `x <> a AND NULL`. The AST has no NULL literal, so such an operator
        // over one input is computed before the join.
        if keeps_null_literal(expr, schema)
            && !contains_fallible_operation(expr, schema)
            && let Some(side) = join_filter_expr_single_side(expr, self.filter)
        {
            self.materialize(expr, side);
            return Ok(());
        }
        if let Some(binary) = expr.downcast_ref::<BinaryExpr>()
            && matches!(
                binary.op(),
                Operator::Eq | Operator::NotEq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            )
        {
            return self.visit_comparison(binary);
        }
        if is_inline_operator(expr, schema) {
            return self.visit_children(expr);
        }
        let Some(side) = join_filter_expr_single_side(expr, self.filter) else {
            return self.visit_cross_input(expr);
        };
        // A pre-join value is computed for every row of its input, including
        // rows that match no key and that DataFusion never filters. Only an
        // expression that cannot fail moves before the join.
        if !contains_fallible_operation(expr, schema) {
            self.materialize(expr, side);
            return Ok(());
        }
        self.visit_children(expr)
    }

    fn materialize(&mut self, expr: &Arc<dyn PhysicalExpr>, side: DataFusionJoinSide) {
        if !self.materializations.iter().any(|site| Arc::ptr_eq(&site.expr, expr)) {
            self.materializations.push(JoinResidualMaterializationSite { expr: Arc::clone(expr), side });
        }
    }

    /// The AST evaluates interval arithmetic only as one operand of a
    /// comparison of two dates. The other date must then be neither interval
    /// arithmetic nor a `CASE`, whose branches lowering moves the comparison
    /// into. Any other interval arithmetic that cannot fail is computed before
    /// the join.
    fn visit_comparison(&mut self, binary: &BinaryExpr) -> Result<(), ExpressionRejection> {
        for (operand, other) in [(binary.left(), binary.right()), (binary.right(), binary.left())] {
            if is_ast_date_offset(operand, self.filter.schema())
                && !is_interval_arithmetic(other)
                && !contains_case(other)
            {
                self.visit_children(operand)?;
            } else {
                self.visit(operand)?;
            }
        }
        Ok(())
    }

    /// Admits an expression over both inputs that is no AST operator. The filter
    /// over matched pairs evaluates it as any other filter does. A join
    /// without that filter runs three of them: lowering rewrites a `CASE` and a
    /// `power` that is a product, and the AST evaluates a null-aware comparison
    /// unless its operands are floating-point. The others are recorded as
    /// [`Self::first_post_join_operation`].
    fn visit_cross_input(&mut self, expr: &Arc<dyn PhysicalExpr>) -> Result<(), ExpressionRejection> {
        let schema = self.filter.schema();
        if fallible_operand(expr, schema).is_some() {
            return self.visit_children(expr);
        }
        if let Some(binary) = expr.downcast_ref::<BinaryExpr>()
            && matches!(binary.op(), Operator::IsDistinctFrom | Operator::IsNotDistinctFrom)
        {
            return self.visit_null_aware_comparison(expr, binary);
        }
        let is_rewritten = expr.downcast_ref::<CaseExpr>().is_some()
            || expr
                .downcast_ref::<ScalarFunctionExpr>()
                .is_some_and(|function| product_power_exponent(function).is_some());
        if !is_rewritten && self.first_post_join_operation.is_none() {
            self.first_post_join_operation = Some(cross_input_rejection(expr, schema).at_expression(expr));
        }
        self.visit_children(expr)
    }

    fn visit_null_aware_comparison(
        &mut self,
        expr: &Arc<dyn PhysicalExpr>,
        binary: &BinaryExpr,
    ) -> Result<(), ExpressionRejection> {
        let schema = self.filter.schema();
        for operand in [binary.left(), binary.right()] {
            if self.first_float_null_aware_comparison.is_none()
                && !is_ast_null_aware_comparison_type(&physical_expr_data_type(operand, schema)?)
            {
                self.first_float_null_aware_comparison = Some(
                    ExpressionRejection::unsupported_type(ExpressionCapability::JoinResidualShape)
                        .named_by_operator(binary_operator_subject(binary, schema))
                        .at_expression(expr),
                );
            }
            // This computes interval arithmetic before the join: the AST
            // compares it as a difference of both operands, which loses which
            // of them is NULL.
            self.visit(operand)?;
        }
        Ok(())
    }
}

fn contains_case(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<CaseExpr>().is_some() || expr.children().into_iter().any(contains_case)
}

/// Whether `expr` adds an interval literal to a date or timestamp or subtracts
/// one.
fn is_interval_arithmetic(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<BinaryExpr>()
        .is_some_and(|binary| is_interval_literal_expr(binary.left()) || is_interval_literal_expr(binary.right()))
}

/// Whether `expr` offsets a date by an interval of whole days, the interval
/// arithmetic the AST compares with another date.
fn is_ast_date_offset(expr: &Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> bool {
    let has_fixed_days = |operand: &Arc<dyn PhysicalExpr>| {
        operand
            .downcast_ref::<Literal>()
            .and_then(|literal| native_literal_value(literal.value(), NativeLiteralContext::Expression).ok())
            .is_some_and(|literal| literal.fixed_interval_days().is_some())
    };
    matches!(physical_expr_data_type(expr, schema), Ok(DataType::Date32))
        && expr
            .downcast_ref::<BinaryExpr>()
            .is_some_and(|binary| has_fixed_days(binary.left()) || has_fixed_days(binary.right()))
}

/// Whether the residual keeps `expr` as an operator over its operands, because
/// the cuDF join AST evaluates it. The AST has no concatenation, bit shift or
/// regular expression.
/// A null-aware comparison depends on its operand types
/// ([`ResidualShape::visit_null_aware_comparison`]).
fn is_inline_operator(expr: &Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> bool {
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        return !matches!(
            binary.op(),
            Operator::StringConcat
                | Operator::IsDistinctFrom
                | Operator::IsNotDistinctFrom
                | Operator::BitwiseShiftLeft
                | Operator::BitwiseShiftRight
                | Operator::RegexMatch
                | Operator::RegexIMatch
                | Operator::RegexNotMatch
                | Operator::RegexNotIMatch
        ) && !is_refused_ast_arithmetic(expr, schema);
    }
    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        return physical_expr_data_type(cast.expr(), schema)
            .is_ok_and(|source| is_supported_ast_cast(&source, cast.cast_type(), rapids_backend()));
    }
    expr.downcast_ref::<NotExpr>().is_some()
        || expr.downcast_ref::<IsNullExpr>().is_some()
        || expr.downcast_ref::<IsNotNullExpr>().is_some()
        || expr.downcast_ref::<InListExpr>().is_some_and(|in_list| !in_list.list().iter().any(is_null_literal))
}

/// Whether `expr` is a NULL literal, or an operator the residual keeps
/// ([`is_inline_operator`]) with one among its operands, at any depth.
fn keeps_null_literal(expr: &Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> bool {
    is_null_literal(expr)
        || is_inline_operator(expr, schema)
            && expr.children().into_iter().any(|child| keeps_null_literal(child, schema))
}

/// Whether `expr` is arithmetic the cuDF AST does not evaluate with
/// DataFusion's result. The AST evaluates arithmetic over some types only
/// ([`is_ast_arithmetic_type`]). It has no zero-divisor or overflow checks for
/// an integer division, no verified floating-point remainder, and it wraps
/// timestamp arithmetic that Arrow checks. The filter over matched pairs
/// evaluates all of these.
fn is_refused_ast_arithmetic(expr: &Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> bool {
    let Some(binary) = expr.downcast_ref::<BinaryExpr>() else {
        return false;
    };
    let left_type = || physical_expr_data_type(binary.left(), schema);
    match binary.op() {
        Operator::Modulo => true,
        Operator::Divide => {
            left_type().map_or(true, |data_type| is_integral_type(&data_type) || !is_ast_arithmetic_type(&data_type))
        },
        Operator::Plus
        | Operator::Minus
        | Operator::Multiply
        | Operator::BitwiseAnd
        | Operator::BitwiseOr
        | Operator::BitwiseXor => {
            !is_interval_arithmetic(expr) && left_type().map_or(true, |data_type| !is_ast_arithmetic_type(&data_type))
        },
        _ => false,
    }
}

/// The rejection for `expr`, an expression over both inputs that the residual
/// does not evaluate where it runs.
fn cross_input_rejection(expr: &Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> ExpressionRejection {
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        return ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualShape)
            .named_by_operator(binary_operator_subject(binary, schema));
    }
    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        return cast_rejection(cast, schema);
    }
    if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() {
        return scalar_function_rejection(function);
    }
    ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualShape)
}

/// The rejection that names `operation`, a checked operation the residual
/// keeps in a join that does not filter its matched pairs.
fn checked_operation_rejection(operation: &Arc<dyn PhysicalExpr>, schema: &SchemaRef) -> ExpressionRejection {
    let rejection = if let Some(binary) = operation.downcast_ref::<BinaryExpr>() {
        ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualShape)
            .named_by_operator(binary_operator_subject(binary, schema))
    } else if let Some(cast) = operation.downcast_ref::<CastExpr>() {
        cast_rejection(cast, schema)
    } else if let Some(function) = operation.downcast_ref::<ScalarFunctionExpr>() {
        scalar_function_rejection(function)
    } else {
        ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualShape)
    };
    rejection.at_expression(operation)
}

fn scalar_function_rejection(function: &ScalarFunctionExpr) -> ExpressionRejection {
    ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualScalarFunction)
        .with_subject(ExpressionRejectionSubject::ScalarFunction(function.name().to_string()))
}

fn first_fallible_operation<'e>(
    expr: &'e Arc<dyn PhysicalExpr>,
    schema: &SchemaRef,
) -> Option<&'e Arc<dyn PhysicalExpr>> {
    if fallible_operand(expr, schema).is_some() {
        return Some(expr);
    }
    expr.children().into_iter().find_map(|child| first_fallible_operation(child, schema))
}

/// A cast the residual cannot evaluate. A cast to an AST target type reports
/// its type pair; the AST has no other cast target.
fn cast_rejection(cast: &CastExpr, schema: &SchemaRef) -> ExpressionRejection {
    let rejection = if matches!(cast.cast_type(), DataType::Int64 | DataType::UInt64 | DataType::Float64) {
        ExpressionRejection::unsupported_type(ExpressionCapability::CastPair)
    } else {
        ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualCastTarget)
    };
    match physical_expr_data_type(cast.expr(), schema) {
        Ok(source) => {
            rejection.with_subject(ExpressionRejectionSubject::Cast { source, target: cast.cast_type().clone() })
        },
        Err(type_rejection) => type_rejection,
    }
}

fn validate_join_residual_side_indices(
    expr: &Arc<dyn PhysicalExpr>,
    filter: &JoinFilter,
    left_schema: &SchemaRef,
    right_schema: &SchemaRef,
) -> Result<(), ExpressionRejection> {
    if let Some(column) = expr.downcast_ref::<Column>() {
        let filter_field =
            filter.schema().fields().get(column.index()).ok_or_else(|| {
                ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualSideSchema)
            })?;
        let column_index = filter
            .column_indices()
            .get(column.index())
            .ok_or_else(|| ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualSideSchema))?;
        let side_schema = match column_index.side {
            DataFusionJoinSide::Left => left_schema,
            DataFusionJoinSide::Right => right_schema,
            DataFusionJoinSide::None => {
                return Err(ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualSideSchema));
            },
        };
        let Some(side_field) = side_schema.fields().get(column_index.index) else {
            return Err(ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualSideSchema));
        };
        if side_field.data_type() != filter_field.data_type() {
            return Err(ExpressionRejection::unsupported_type(ExpressionCapability::JoinResidualSideSchema));
        }
        return Ok(());
    }
    for child in expr.children() {
        validate_join_residual_side_indices(child, filter, left_schema, right_schema)?;
    }
    Ok(())
}

/// Which join inputs `expr` reads, as `(left, right)`.
fn join_filter_expr_sides(
    expr: &Arc<dyn PhysicalExpr>,
    filter: &JoinFilter,
) -> Result<(bool, bool), ExpressionRejection> {
    if let Some(column) = expr.downcast_ref::<Column>() {
        return match filter.column_indices().get(column.index()).map(|column_index| column_index.side) {
            Some(DataFusionJoinSide::Left) => Ok((true, false)),
            Some(DataFusionJoinSide::Right) => Ok((false, true)),
            Some(DataFusionJoinSide::None) | None => {
                Err(ExpressionRejection::unsupported_expression(ExpressionCapability::JoinResidualShape))
            },
        };
    }
    expr.children().into_iter().try_fold((false, false), |(left, right), child| {
        let (child_left, child_right) = join_filter_expr_sides(child, filter)?;
        Ok((left || child_left, right || child_right))
    })
}

/// The one input `expr` reads, or `None` when it reads both or neither.
fn join_filter_expr_single_side(expr: &Arc<dyn PhysicalExpr>, filter: &JoinFilter) -> Option<DataFusionJoinSide> {
    match join_filter_expr_sides(expr, filter) {
        Ok((true, false)) => Some(DataFusionJoinSide::Left),
        Ok((false, true)) => Some(DataFusionJoinSide::Right),
        _ => None,
    }
}
