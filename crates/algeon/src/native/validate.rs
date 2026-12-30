//! Operator-level admission checks shared by normalization and lowering.
//!
//! The checks decide whether a DataFusion aggregate, sort ordering, or
//! expression tree has a native counterpart, and return a `LoweringRejection`
//! that names the function and defect when it does not. They read plan
//! structure and Arrow types; expression semantics are proven by
//! `expression_contract`.

use std::{collections::BTreeSet, sync::Arc};

use arrow::datatypes::{DataType, SchemaRef};
use cudf::interop::arrow_host::is_supported_arrow_type;
use datafusion::{
    common::ScalarValue,
    physical_expr::{
        LexOrdering, PhysicalExpr, PhysicalSortExpr, ScalarFunctionExpr,
        aggregate::AggregateFunctionExpr,
        expressions::{
            BinaryExpr, CaseExpr, CastExpr, Column, DynamicFilterPhysicalExpr, InListExpr, IsNotNullExpr, IsNullExpr,
            LikeExpr, Literal, NegativeExpr, NotExpr, TryCastExpr,
        },
    },
    physical_plan::{
        ExecutionPlan,
        aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy},
        filter::FilterExec,
        projection::ProjectionExec,
    },
};
use query_planning::{
    capability::is_whole_group_input_type,
    expr::{AggregateFunction as NativeAggregateFunction, LiteralValue},
    validation::{AggregateArgumentUse, is_validity_count_input_type},
};

use super::{
    LoweringRejection,
    expression_contract::{
        is_list_carry_type, is_narrow_decimal_carry, native_aggregate_function_kind, resolve_column,
        validate_physical_expr_contract,
    },
};
use crate::{
    capability::CapabilityReason,
    native::ExpressionRejection,
    report::{AggregateDefect, PlanBlocker},
};

/// A rejection of `reason` that names the aggregate function `function` and
/// what is unsupported about its use.
pub(super) fn aggregate_blocked(
    reason: CapabilityReason,
    function: &str,
    defect: AggregateDefect,
) -> LoweringRejection {
    LoweringRejection::blocked_by(reason, PlanBlocker::Aggregate { function: function.to_string(), defect })
}

pub(super) fn validate_schema(schema: SchemaRef) -> Result<(), CapabilityReason> {
    for field in schema.fields() {
        if !is_supported_arrow_type(field.data_type()) {
            return Err(CapabilityReason::UnsupportedType);
        }
    }
    Ok(())
}

pub(super) fn validate_aggregate(aggregate: &AggregateExec, allow_partial: bool) -> Result<(), LoweringRejection> {
    if !(matches!(aggregate.mode(), AggregateMode::Single | AggregateMode::SinglePartitioned)
        || allow_partial && matches!(aggregate.mode(), AggregateMode::Partial))
    {
        return Err(CapabilityReason::UnsupportedOperator.into());
    }
    let group_by = aggregate.group_expr();
    if group_by.has_grouping_set() {
        validate_grouping_sets(group_by)?;
    } else if !group_by.expr().is_empty()
        && (group_by.groups().len() != 1 || group_by.groups()[0].iter().any(|is_null| *is_null))
    {
        return Err(CapabilityReason::UnsupportedOperator.into());
    }
    if let Some(whole_group) = whole_group_with_floating_statistical(aggregate) {
        return Err(aggregate_blocked(
            CapabilityReason::UnsupportedOperator,
            written_function_name(whole_group),
            AggregateDefect::WholeGroupWithStatistical,
        ));
    }
    for (index, aggregate_expr) in aggregate.aggr_expr().iter().enumerate() {
        let call = resolve_aggregate_call(aggregate, index)?;
        // Normalization proves a distributed pair equal to one aggregate over
        // the whole groups only for a first or last value.
        if matches!(aggregate.mode(), AggregateMode::Partial)
            && call.function.reads_whole_group()
            && !call.function.selects_row()
        {
            return Err(aggregate_blocked(
                CapabilityReason::UnsupportedOperator,
                written_function_name(aggregate_expr),
                AggregateDefect::PartialStage,
            ));
        }
        let arg = &call.argument;
        let validity_only = AggregateArgumentUse {
            function: call.function,
            distinct: aggregate_expr.is_distinct(),
            filtered: aggregate.filter_expr().get(index).is_some_and(Option::is_some),
            grouped: !group_by.expr().is_empty(),
            column_argument: arg.downcast_ref::<Column>().is_some(),
        }
        .reads_only_top_level_validity();
        if validity_only {
            validate_validity_count_argument_expr(arg, &aggregate.input().schema())?;
        } else {
            validate_physical_expr_contract(arg, &aggregate.input().schema())?;
            // The value of a selected row is copied, so carry types pass.
            if !call.function.selects_row() {
                validate_operator_value_expr(arg, &aggregate.input().schema())?;
            }
        }
        validate_whole_group_input_type(call.function, arg, &aggregate.input().schema())?;
    }
    aggregate_input_ordering(aggregate)?;
    validate_aggregate_filters(aggregate)?;
    for (group_expr, _alias) in group_by.expr() {
        validate_operator_key_expr(group_expr, &aggregate.input().schema())?;
    }
    Ok(())
}

/// The parts of a DataFusion aggregate call that a native aggregate takes.
pub(super) struct NativeAggregateCall {
    pub(super) function: NativeAggregateFunction,
    /// The aggregated value.
    pub(super) argument: Arc<dyn PhysicalExpr>,
    /// Constant second argument, as `AggregateExpr::parameter` defines it.
    pub(super) parameter: Option<LiteralValue>,
    /// Whether a first or last value has an `IGNORE NULLS` clause.
    pub(super) ignore_nulls: bool,
}

/// The function and the `ORDER BY` clause that the query wrote for `expr`.
///
/// DataFusion can reverse a call to read an input that is sorted the other
/// way. It then reverses the clause and, for a first or last value, also
/// swaps the function, so both are read back together.
pub(super) fn written_aggregate(
    expr: &AggregateFunctionExpr,
) -> (Option<NativeAggregateFunction>, Vec<PhysicalSortExpr>) {
    let function = native_aggregate_function_kind(expr.fun());
    if expr.is_reversed() {
        (function.map(opposite_end), reversed(expr.order_bys()))
    } else {
        (function, expr.order_bys().to_vec())
    }
}

fn reversed(ordering: &[PhysicalSortExpr]) -> Vec<PhysicalSortExpr> {
    ordering.iter().map(PhysicalSortExpr::reverse).collect()
}

/// The name of the function that the query wrote for `expr`.
pub(super) fn written_function_name(expr: &AggregateFunctionExpr) -> &str {
    match written_aggregate(expr) {
        (Some(function), _) if function.selects_row() => function.as_str(),
        _ => expr.fun().name(),
    }
}

/// The function that returns the same value over rows in the reverse order.
/// Only a first or last value has another one.
const fn opposite_end(function: NativeAggregateFunction) -> NativeAggregateFunction {
    match function {
        NativeAggregateFunction::FirstValue => NativeAggregateFunction::LastValue,
        NativeAggregateFunction::LastValue => NativeAggregateFunction::FirstValue,
        function => function,
    }
}

/// What names a `DISTINCT` call without a native form. DataFusion turns
/// `DISTINCT` into a grouping below the aggregate only for a call without the
/// other two clauses.
pub(super) fn distinct_defect(expr: &AggregateFunctionExpr, has_filter: bool) -> AggregateDefect {
    if has_filter {
        AggregateDefect::DistinctWithFilter
    } else if !expr.order_bys().is_empty() {
        AggregateDefect::DistinctWithOrderBy
    } else {
        AggregateDefect::Distinct
    }
}

/// Whether `argument` is a group key of the first aggregation below `input`.
/// DataFusion plans `f(DISTINCT x)` that way. A query that groups by the
/// argument in a subquery has the same plan.
fn is_group_key_of(argument: &Arc<dyn PhysicalExpr>, input: &Arc<dyn ExecutionPlan>) -> bool {
    let Some(column) = argument.downcast_ref::<Column>() else {
        return false;
    };
    if let Some(aggregate) = input.downcast_ref::<AggregateExec>() {
        return column.index() < aggregate.group_expr().expr().len();
    }
    matches!(input.children().as_slice(), [child] if child.schema() == input.schema() && is_group_key_of(argument, child))
}

/// Splits an aggregate call into its native parts, or names what has no
/// native form. The argument's expression and type are checked separately.
pub(super) fn resolve_aggregate_call(
    aggregate: &AggregateExec,
    index: usize,
) -> Result<NativeAggregateCall, LoweringRejection> {
    let expr = &aggregate.aggr_expr()[index];
    let blocked = |reason, defect| aggregate_blocked(reason, written_function_name(expr), defect);
    let (kind, _) = written_aggregate(expr);
    if expr.is_distinct() && kind != Some(NativeAggregateFunction::Count) {
        let has_filter = aggregate.filter_expr().get(index).is_some_and(Option::is_some);
        return Err(blocked(CapabilityReason::UnsupportedOperator, distinct_defect(expr, has_filter)));
    }
    let expressions = expr.expressions();
    // `WITHIN GROUP (ORDER BY x)` names the value a percentile sorts, which is
    // also the first argument. DataFusion reads only the direction from it,
    // and null placement has no effect because a percentile skips nulls.
    let descending = match (kind, expr.order_bys()) {
        (_, []) => false,
        (Some(NativeAggregateFunction::Percentile), [sort]) => sort.options.descending,
        // `aggregate_input_ordering` sorts the input for these.
        (Some(function), _) if function.is_order_sensitive() => false,
        _ => return Err(blocked(CapabilityReason::UnsupportedExpression, AggregateDefect::OrderBy)),
    };
    let Some(function) = kind else {
        return Err(blocked(CapabilityReason::UnsupportedOperator, AggregateDefect::UnsupportedFunction));
    };
    if function == NativeAggregateFunction::ArrayAgg && expr.ignore_nulls() {
        let over_group_key = expressions.first().is_some_and(|argument| is_group_key_of(argument, aggregate.input()));
        return Err(blocked(CapabilityReason::UnsupportedExpression, AggregateDefect::IgnoreNulls { over_group_key }));
    }
    let parameter = match (function, expressions.as_slice()) {
        (NativeAggregateFunction::Percentile, [_, percentile]) => percentile_parameter(percentile, descending),
        // The third argument sizes DataFusion's estimate. The native value is
        // exact, so any size DataFusion accepts gives the same result.
        (NativeAggregateFunction::Percentile, [_, percentile, centroids]) if is_positive_integer(centroids) => {
            percentile_parameter(percentile, descending)
        },
        (NativeAggregateFunction::Percentile, [_, _, _]) => None,
        (NativeAggregateFunction::StringAgg, [_, delimiter]) => delimiter_parameter(delimiter),
        (NativeAggregateFunction::Percentile | NativeAggregateFunction::StringAgg, _) | (_, [] | [_, _, ..]) => {
            return Err(blocked(
                CapabilityReason::UnsupportedExpression,
                AggregateDefect::ArgumentCount(expressions.len()),
            ));
        },
        (_, [argument]) => {
            return Ok(NativeAggregateCall {
                function,
                argument: Arc::clone(argument),
                parameter: None,
                ignore_nulls: function.selects_row() && expr.ignore_nulls(),
            });
        },
    };
    if parameter.is_none() {
        return Err(blocked(CapabilityReason::UnsupportedExpression, AggregateDefect::Arguments));
    }
    Ok(NativeAggregateCall { function, argument: Arc::clone(&expressions[0]), parameter, ignore_nulls: false })
}

/// The orders in which the calls of an aggregate read its input.
#[derive(Debug)]
pub(super) struct AggregateInputOrdering {
    /// The order that serves every call with an `ORDER BY` clause, if any.
    ordering: Option<LexOrdering>,
    /// The order the aggregate sorts by when it does not take the rows as they
    /// arrive.
    sort: Option<LexOrdering>,
    planned: PlannedOrderUse,
}

/// What an aggregate does with the row order DataFusion planned for its input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlannedOrderUse {
    /// No call reads it. Every order-sensitive call reads the rows as sorted.
    Unread,
    /// Every order-sensitive call reads the rows as they arrive.
    Kept,
    /// As `Kept`, and the clauses need that order. DataFusion reports it for
    /// the input, which does not prove that the native input has it.
    Relied,
    /// The rows are sorted for the clauses, and the first or last values
    /// without one select by the position a row had before that sort.
    Numbered,
}

impl AggregateInputOrdering {
    /// The order to sort the input by before the aggregate reads it.
    pub(super) fn sort(&self) -> Option<&LexOrdering> {
        self.sort.as_ref().filter(|_| !self.relies_on_planned_order())
    }

    /// Whether the clauses are served only if the rows arrive in the order
    /// DataFusion reports.
    pub(super) fn relies_on_planned_order(&self) -> bool {
        self.planned == PlannedOrderUse::Relied
    }

    /// The same calls over rows the aggregate sorts for the clauses. The calls
    /// without a clause read the sorted rows too, as they do in DataFusion's
    /// plan.
    pub(super) fn sorted(self) -> Self {
        Self { planned: PlannedOrderUse::Unread, ..self }
    }

    /// Whether the rows must arrive in the order DataFusion planned.
    pub(super) fn reads_planned_order(&self) -> bool {
        self.planned != PlannedOrderUse::Unread
    }

    /// Whether the rows are numbered before the sort.
    pub(super) fn numbers_rows(&self) -> bool {
        self.planned == PlannedOrderUse::Numbered
    }

    /// Whether the call `expr` of `function` selects its row by that number.
    pub(super) fn selects_by_number(&self, expr: &AggregateFunctionExpr, function: NativeAggregateFunction) -> bool {
        self.numbers_rows() && function.selects_row() && expr.order_bys().is_empty()
    }

    /// Whether `key`, a key of [`Self::sort`], places the rows that the call
    /// `expr` reads. It does when the `ORDER BY` clause of the call names it, or
    /// when the call has no clause and reads the rows as sorted.
    pub(super) fn reads_sort_key(&self, expr: &AggregateFunctionExpr, key: &PhysicalSortExpr) -> bool {
        let (function, ordering) = written_aggregate(expr);
        function.is_some_and(NativeAggregateFunction::is_order_sensitive)
            && if ordering.is_empty() {
                !self.numbers_rows()
            } else {
                ordering.iter().any(|sort| sort.expr.eq(&key.expr))
            }
    }

    /// The function that computes the call `expr` over the ordered rows, where
    /// `written` is the function of the query. It is the opposite end when the
    /// rows are in the reverse of the order the call names.
    pub(super) fn input_function(
        &self,
        expr: &AggregateFunctionExpr,
        written: NativeAggregateFunction,
    ) -> NativeAggregateFunction {
        let (_, ordering) = written_aggregate(expr);
        match &self.ordering {
            Some(input) if !input.starts_with(&ordering) => opposite_end(written),
            _ => written,
        }
    }
}

/// Finds the orders in which the calls of `aggregate` read its input.
///
/// One sort serves every call with an `ORDER BY` clause, so each clause must
/// be a prefix of the longest one. A first or last value also reads its row
/// from the other end of the reverse order, see
/// [`AggregateInputOrdering::input_function`].
///
/// A call without a clause reads the rows in the order DataFusion planned.
/// DataFusion plans a sort for the clause of a collected list or string, but
/// not for the clause of a first or last value.
pub(super) fn aggregate_input_ordering(aggregate: &AggregateExec) -> Result<AggregateInputOrdering, LoweringRejection> {
    let calls = aggregate
        .aggr_expr()
        .iter()
        .filter_map(|expr| match written_aggregate(expr) {
            (Some(function), ordering) if function.is_order_sensitive() => Some((expr, function, ordering)),
            _ => None,
        })
        .collect::<Vec<_>>();
    let without_clause = || calls.iter().filter(|(_, _, ordering)| ordering.is_empty());
    let longest = calls.iter().map(|(_, _, ordering)| ordering).max_by_key(|ordering| ordering.len());
    let Some(longest) = longest.cloned().and_then(LexOrdering::new) else {
        let planned = if calls.is_empty() { PlannedOrderUse::Unread } else { PlannedOrderUse::Kept };
        return Ok(AggregateInputOrdering { ordering: None, sort: None, planned });
    };
    let unserved = |input: &LexOrdering| {
        calls
            .iter()
            .find(|(_, function, ordering)| {
                !input.starts_with(ordering) && !(function.selects_row() && input.starts_with(&reversed(ordering)))
            })
            .map(|(expr, _, _)| expr)
    };
    let ordering = match unserved(&longest) {
        None => longest,
        // A collected list has one direction, which the longest clause of a
        // first or last value can follow.
        Some(expr) => {
            LexOrdering::new(reversed(&longest)).filter(|reverse| unserved(reverse).is_none()).ok_or_else(|| {
                aggregate_blocked(
                    CapabilityReason::UnsupportedExpression,
                    written_function_name(expr),
                    AggregateDefect::OrderBy,
                )
            })?
        },
    };
    validate_sort_ordering(&ordering, &aggregate.input().schema())?;
    // The group keys are constant within a group, so they order nothing.
    let keys = aggregate.group_expr().input_exprs();
    let within_group = LexOrdering::new(ordering.iter().filter(|sort| !keys.contains(&sort.expr)).cloned());
    let (planned, sort) = match within_group {
        _ if without_clause().next().is_none() => (PlannedOrderUse::Unread, Some(ordering.clone())),
        None => (PlannedOrderUse::Kept, None),
        Some(within_group) if reports_input_order(aggregate, &within_group)? => {
            (PlannedOrderUse::Relied, Some(within_group))
        },
        Some(_) => {
            // A list is collected in the order of the rows, so it cannot read
            // another order than the calls beside it.
            if let Some((expr, _, _)) = without_clause().find(|(_, function, _)| !function.selects_row()) {
                return Err(aggregate_blocked(
                    CapabilityReason::UnsupportedExpression,
                    written_function_name(expr),
                    AggregateDefect::MissingOrderBy,
                ));
            }
            (PlannedOrderUse::Numbered, Some(ordering.clone()))
        },
    };
    Ok(AggregateInputOrdering { ordering: Some(ordering), sort, planned })
}

/// Whether DataFusion reports that the input of `aggregate` arrives in
/// `ordering`.
fn reports_input_order(aggregate: &AggregateExec, ordering: &LexOrdering) -> Result<bool, CapabilityReason> {
    let input = aggregate.input().properties();
    Ok(input.output_partitioning().partition_count() == 1
        && input
            .equivalence_properties()
            .ordering_satisfy(ordering.iter().cloned())
            .map_err(|_error| CapabilityReason::UnsupportedExpression)?)
}

/// The fraction counted from the smallest value for a literal percentile in
/// `[0, 1]`. DataFusion counts a descending percentile as `1 - p` too.
fn percentile_parameter(percentile: &Arc<dyn PhysicalExpr>, descending: bool) -> Option<LiteralValue> {
    let percentile = match percentile.downcast_ref::<Literal>()?.value() {
        ScalarValue::Float64(Some(value)) => *value,
        ScalarValue::Float32(Some(value)) => f64::from(*value),
        _ => return None,
    };
    (0.0..=1.0).contains(&percentile).then_some(LiteralValue::Float64(if descending {
        1.0 - percentile
    } else {
        percentile
    }))
}

/// The delimiter of a `string_agg`. DataFusion joins with an empty delimiter
/// when it is NULL.
fn delimiter_parameter(delimiter: &Arc<dyn PhysicalExpr>) -> Option<LiteralValue> {
    match delimiter.downcast_ref::<Literal>()?.value() {
        ScalarValue::Null => Some(LiteralValue::Utf8(String::new())),
        value => value.try_as_str().map(|text| LiteralValue::Utf8(text.unwrap_or_default().to_string())),
    }
}

fn is_positive_integer(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.downcast_ref::<Literal>().is_some_and(|literal| {
        literal.value().data_type().is_integer()
            && matches!(literal.value().cast_to(&DataType::UInt64), Ok(ScalarValue::UInt64(Some(1..))))
    })
}

/// The first whole-group aggregate of `aggregate` when it also holds a
/// floating-point statistical aggregate.
fn whole_group_with_floating_statistical(aggregate: &AggregateExec) -> Option<&Arc<AggregateFunctionExpr>> {
    let whole_group = aggregate.aggr_expr().iter().find(|expr| {
        native_aggregate_function_kind(expr.fun()).is_some_and(NativeAggregateFunction::reads_whole_group)
    })?;
    aggregate_has_floating_statistical(aggregate).then_some(whole_group)
}

fn first_floating_statistical(aggregate: &AggregateExec) -> Option<&Arc<AggregateFunctionExpr>> {
    aggregate.aggr_expr().iter().find(|expr| {
        matches!(
            native_aggregate_function_kind(expr.fun()),
            Some(
                NativeAggregateFunction::StddevSamp
                    | NativeAggregateFunction::StddevPop
                    | NativeAggregateFunction::VarSamp
                    | NativeAggregateFunction::VarPop
            )
        )
    })
}

fn aggregate_has_floating_statistical(aggregate: &AggregateExec) -> bool {
    first_floating_statistical(aggregate).is_some()
}

/// The first floating statistical aggregate in `plan` whose input DataFusion
/// reads through more than one partition. DataFusion's own result then
/// depends on the order partitions deliver rows, which no native evaluation
/// order reproduces.
pub(crate) fn floating_statistical_aggregate_input_is_partitioned(plan: &dyn ExecutionPlan) -> Option<PlanBlocker> {
    if let Some(aggregate) = plan.downcast_ref::<AggregateExec>()
        && let Some(statistical) = first_floating_statistical(aggregate)
        && subtree_has_multiple_partitions(aggregate.input().as_ref())
    {
        return Some(PlanBlocker::Aggregate {
            function: statistical.fun().name().to_string(),
            defect: AggregateDefect::PartitionedInput,
        });
    }
    plan.children().into_iter().find_map(|child| floating_statistical_aggregate_input_is_partitioned(child.as_ref()))
}

fn subtree_has_multiple_partitions(plan: &dyn ExecutionPlan) -> bool {
    plan.properties().output_partitioning().partition_count() > 1
        || plan.children().into_iter().any(|child| subtree_has_multiple_partitions(child.as_ref()))
}

pub(super) fn validate_aggregate_for_native_lowering(
    aggregate: &AggregateExec,
    allow_partial: bool,
) -> Result<(), LoweringRejection> {
    if aggregate.group_expr().has_grouping_set() {
        validate_grouping_set_aggregate(aggregate, allow_partial)
    } else {
        validate_aggregate(aggregate, allow_partial)
    }
}

fn validate_grouping_set_aggregate(aggregate: &AggregateExec, allow_partial: bool) -> Result<(), LoweringRejection> {
    if !(matches!(aggregate.mode(), AggregateMode::Single | AggregateMode::SinglePartitioned)
        || allow_partial && matches!(aggregate.mode(), AggregateMode::Partial))
    {
        return Err(CapabilityReason::UnsupportedOperator.into());
    }
    let group_by = aggregate.group_expr();
    if !group_by.has_grouping_set()
        || group_by.expr().is_empty()
        || group_by.null_expr().len() != group_by.expr().len()
        || group_by.groups().is_empty()
        || group_by.groups().iter().any(|group| group.len() != group_by.expr().len())
    {
        return Err(CapabilityReason::UnsupportedOperator.into());
    }
    for (index, aggregate_expr) in aggregate.aggr_expr().iter().enumerate() {
        let function = written_function_name(aggregate_expr);
        if aggregate_expr.is_distinct() {
            return Err(aggregate_blocked(
                CapabilityReason::UnsupportedExpression,
                function,
                AggregateDefect::Distinct,
            ));
        }
        let call = resolve_aggregate_call(aggregate, index)?;
        if call.function.reads_whole_group() {
            return Err(aggregate_blocked(
                CapabilityReason::UnsupportedOperator,
                function,
                AggregateDefect::GroupingSets,
            ));
        }
        let arg = &call.argument;
        validate_physical_expr_contract(arg, &aggregate.input().schema())?;
        validate_operator_value_expr(arg, &aggregate.input().schema())?;
    }
    validate_aggregate_filters(aggregate)?;
    for (group_expr, _alias) in group_by.expr() {
        validate_operator_key_expr(group_expr, &aggregate.input().schema())?;
    }
    for (null_expr, _alias) in group_by.null_expr() {
        validate_physical_expr_contract(null_expr, &aggregate.input().schema())?;
    }
    Ok(())
}

fn validate_aggregate_filters(aggregate: &AggregateExec) -> Result<(), LoweringRejection> {
    for filter in aggregate.filter_expr().iter().flatten() {
        validate_physical_expr_contract(filter, &aggregate.input().schema())?;
        let data_type = filter
            .data_type(aggregate.input().schema().as_ref())
            .map_err(|_error| CapabilityReason::UnsupportedExpression)?;
        if !matches!(data_type, DataType::Boolean) {
            return Err(ExpressionRejection::unsupported_value_type(filter, data_type).into());
        }
    }
    Ok(())
}

fn validate_grouping_sets(group_by: &PhysicalGroupBy) -> Result<(), CapabilityReason> {
    let group_expr_count = group_by.expr().len();
    if group_expr_count == 0 || group_expr_count > 64 {
        return Err(CapabilityReason::UnsupportedOperator);
    }
    if group_by.null_expr().len() != group_expr_count {
        return Err(CapabilityReason::UnsupportedOperator);
    }
    if group_by.groups().is_empty() || group_by.groups().iter().any(|group| group.len() != group_expr_count) {
        return Err(CapabilityReason::UnsupportedOperator);
    }
    Ok(())
}

pub(super) fn validate_sort_ordering(
    ordering: &LexOrdering,
    input_schema: &SchemaRef,
) -> Result<(), LoweringRejection> {
    if ordering.is_empty() {
        return Err(CapabilityReason::UnsupportedExpression.into());
    }
    for sort_expr in ordering {
        validate_operator_key_expr(&sort_expr.expr, input_schema)?;
    }
    Ok(())
}

fn validate_operator_key_expr(expr: &Arc<dyn PhysicalExpr>, input_schema: &SchemaRef) -> Result<(), LoweringRejection> {
    validate_physical_expr_contract(expr, input_schema)?;
    validate_operator_value_expr(expr, input_schema)
}

fn validate_operator_value_expr(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<(), LoweringRejection> {
    let data_type = expr.data_type(input_schema.as_ref()).map_err(|_error| CapabilityReason::UnsupportedExpression)?;
    if is_list_carry_type(&data_type) || is_narrow_decimal_carry(&data_type) {
        Err(ExpressionRejection::unsupported_value_type(expr, data_type).into())
    } else {
        Ok(())
    }
}

/// A validity-only `COUNT` still proves the argument expression against the
/// native expression contract, but reads no values, so list carry types pass.
fn validate_validity_count_argument_expr(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<(), LoweringRejection> {
    validate_physical_expr_contract(expr, input_schema)?;
    let data_type = expr.data_type(input_schema.as_ref()).map_err(|_error| CapabilityReason::UnsupportedExpression)?;
    if is_validity_count_input_type(&data_type) {
        Ok(())
    } else {
        Err(ExpressionRejection::unsupported_value_type(expr, data_type).into())
    }
}

fn validate_whole_group_input_type(
    function: NativeAggregateFunction,
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Result<(), LoweringRejection> {
    let data_type = expr.data_type(input_schema.as_ref()).map_err(|_error| CapabilityReason::UnsupportedExpression)?;
    if is_whole_group_input_type(function, &data_type) {
        Ok(())
    } else {
        Err(ExpressionRejection::unsupported_value_type(expr, data_type).into())
    }
}

pub(super) fn native_zero_column_count_source_is_safe(
    filter: Option<&FilterExec>,
    pre_aggregate_projection: Option<&ProjectionExec>,
    aggregate: &AggregateExec,
) -> bool {
    filter.is_none() && pre_aggregate_projection.is_none() && aggregate_is_count_star_only(aggregate)
}

pub(super) fn aggregate_is_count_star_only(aggregate: &AggregateExec) -> bool {
    if !aggregate.group_expr().expr().is_empty()
        || !aggregate.filter_expr().iter().all(Option::is_none)
        || aggregate.aggr_expr().len() != 1
    {
        return false;
    }
    let expr = &aggregate.aggr_expr()[0];
    if !matches!(native_aggregate_function_kind(expr.fun()), Some(NativeAggregateFunction::Count))
        || expr.is_distinct()
        || !expr.order_bys().is_empty()
    {
        return false;
    }
    let expressions = expr.expressions();
    let [arg] = expressions.as_slice() else {
        return false;
    };
    if arg.downcast_ref::<Literal>().is_none_or(|literal| literal.value().is_null()) {
        return false;
    }
    let mut required_columns = BTreeSet::new();
    collect_required_columns(arg, &aggregate.input().schema(), &mut required_columns).is_ok()
        && required_columns.is_empty()
}

pub(super) fn collect_required_columns(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
    required: &mut BTreeSet<String>,
) -> Result<(), CapabilityReason> {
    if let Some(column) = expr.downcast_ref::<Column>() {
        let column = resolve_column(column, input_schema).map_err(|rejection| rejection.capability_reason())?;
        required.insert(column.field().name().to_string());
        return Ok(());
    }
    if expr.downcast_ref::<Literal>().is_some() {
        return Ok(());
    }
    if let Some(binary) = expr.downcast_ref::<BinaryExpr>() {
        collect_required_columns(binary.left(), input_schema, required)?;
        collect_required_columns(binary.right(), input_schema, required)?;
        return Ok(());
    }
    if let Some(not) = expr.downcast_ref::<NotExpr>() {
        collect_required_columns(not.arg(), input_schema, required)?;
        return Ok(());
    }
    if let Some(negative) = expr.downcast_ref::<NegativeExpr>() {
        return collect_required_columns(negative.arg(), input_schema, required);
    }
    if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
        collect_required_columns(is_null.arg(), input_schema, required)?;
        return Ok(());
    }
    if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
        collect_required_columns(is_not_null.arg(), input_schema, required)?;
        return Ok(());
    }
    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        collect_required_columns(cast.expr(), input_schema, required)?;
        return Ok(());
    }
    if let Some(like) = expr.downcast_ref::<LikeExpr>() {
        collect_required_columns(like.expr(), input_schema, required)?;
        return Ok(());
    }
    // IN-list admission belongs to the expression contract, which rejects
    // the list during lowering with its own capability.
    if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
        collect_required_columns(in_list.expr(), input_schema, required)?;
        for expr in in_list.list() {
            collect_required_columns(expr, input_schema, required)?;
        }
        return Ok(());
    }
    if let Some(case) = expr.downcast_ref::<CaseExpr>() {
        if let Some(expr) = case.expr() {
            collect_required_columns(expr, input_schema, required)?;
        }
        for (when, then) in case.when_then_expr() {
            collect_required_columns(when, input_schema, required)?;
            collect_required_columns(then, input_schema, required)?;
        }
        if let Some(else_expr) = case.else_expr() {
            collect_required_columns(else_expr, input_schema, required)?;
        }
        return Ok(());
    }
    if let Some(dynamic_filter) = expr.downcast_ref::<DynamicFilterPhysicalExpr>() {
        let current = dynamic_filter.current().map_err(|_error| CapabilityReason::UnsupportedExpression)?;
        return collect_required_columns(&current, input_schema, required);
    }
    if let Some(function) = expr.downcast_ref::<ScalarFunctionExpr>() {
        collect_required_columns_for_scalar_function(function, input_schema, required)?;
        return Ok(());
    }
    if let Some(try_cast) = expr.downcast_ref::<TryCastExpr>() {
        collect_required_columns(try_cast.expr(), input_schema, required)?;
        return Ok(());
    }
    Err(CapabilityReason::UnsupportedExpression)
}

fn collect_required_columns_for_scalar_function(
    function: &ScalarFunctionExpr,
    input_schema: &SchemaRef,
    required: &mut BTreeSet<String>,
) -> Result<(), CapabilityReason> {
    for arg in function.args() {
        collect_required_columns(arg, input_schema, required)?;
    }
    Ok(())
}
