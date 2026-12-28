use std::{
    collections::{BTreeSet, HashMap},
    sync::Arc,
};

use arrow::datatypes::{Field, Schema, SchemaRef};
use datafusion::{
    logical_expr::AggregateUDF,
    physical_expr::{LexOrdering, PhysicalExpr, PhysicalSortExpr, expressions::Column},
    physical_plan::{ExecutionPlan, aggregates::AggregateExec, projection::ProjectionExec},
};
use query_planning::{
    expr::{
        AggregateExpr as NativeAggregateExpr, AggregateFunction as NativeAggregateFunction,
        AggregateSpec as NativeAggregateSpec, BinaryOp as NativeBinaryOp, Expr as NativeExpr,
        GroupingSetsSpec as NativeGroupingSetsSpec,
    },
    plan::{
        NodeId as NativeNodeId, QueryPlanBuilder as NativeQueryPlanBuilder, WindowFunction as NativeWindowFunction,
        WindowSpec as NativeWindowSpec,
    },
    source::ZERO_COLUMN_COUNT_COLUMN as NATIVE_ZERO_COLUMN_COUNT_COLUMN,
};

use super::{
    Demand, FieldBinding, LoweredNativeInput, RequiredFields, executable_schema_and_bindings,
    expr::{
        alias_if_needed, collect_required_field_indices, lower_physical_expr_on_rows,
        lower_physical_expr_with_bindings, physical_expr_field,
    },
    input_keeps_row_order, lower_native_input,
    naming::{sanitize_field_name, unique_name_with_suffix},
    projection_outputs,
    sort::lower_sort_ordering_unprojected_with_input,
    unary::add_projection_node_with_input,
};
use crate::{
    capability::CapabilityReason,
    native::{
        LoweringFailure, ParquetReadStrategyConfig,
        expression_contract::{native_aggregate_function_kind, validate_physical_expr_contract},
        normalize::{NormalizedNativeAggregate, NormalizedNativeInput},
        validate::{
            AggregateInputOrdering, aggregate_blocked, aggregate_input_ordering, aggregate_is_count_star_only,
            resolve_aggregate_call, validate_aggregate_for_native_lowering, validate_schema,
        },
    },
    report::AggregateDefect,
};

pub(super) fn required_aggregate_input_fields(
    aggregate: &AggregateExec,
    pre_aggregate_projection: Option<&ProjectionExec>,
    sort: Option<&LexOrdering>,
) -> Result<RequiredFields, LoweringFailure> {
    let mut required = BTreeSet::new();
    let mut predicate_required = BTreeSet::new();
    if let Some(projection) = pre_aggregate_projection {
        for projection_expr in projection.expr() {
            collect_required_field_indices(&projection_expr.expr, &projection.input().schema(), &mut required)?;
        }
        let mut filter_projection_indices = BTreeSet::new();
        for filter in aggregate.filter_expr().iter().flatten() {
            collect_required_field_indices(filter, &aggregate.input().schema(), &mut filter_projection_indices)?;
        }
        for index in filter_projection_indices {
            let projection_expr = projection.expr().get(index).ok_or(CapabilityReason::UnsupportedExpression)?;
            collect_required_field_indices(
                &projection_expr.expr,
                &projection.input().schema(),
                &mut predicate_required,
            )?;
        }
    } else {
        for aggregate_expr in aggregate.aggr_expr() {
            let call = resolve_aggregate_call(aggregate_expr)?;
            collect_required_field_indices(&call.argument, &aggregate.input().schema(), &mut required)?;
        }
        for filter in aggregate.filter_expr().iter().flatten() {
            collect_required_field_indices(filter, &aggregate.input().schema(), &mut required)?;
            collect_required_field_indices(filter, &aggregate.input().schema(), &mut predicate_required)?;
        }
        for (group_expr, _alias) in aggregate.group_expr().expr() {
            collect_required_field_indices(group_expr, &aggregate.input().schema(), &mut required)?;
        }
        for sort in sort.into_iter().flatten() {
            collect_required_field_indices(&sort.expr, &aggregate.input().schema(), &mut required)?;
        }
    }
    Ok(RequiredFields::only_with_predicates(required, predicate_required))
}

/// The orders in which the calls of `aggregate` read its native input.
///
/// DataFusion can report an order that the native input does not have: it plans
/// a sort below the probe side of a join, or carries a declared order through
/// `DISTINCT`, and the native operator emits other rows first. The aggregate
/// sorts above such an operator.
///
/// It also replaces a sort directly below it, which serves its clauses. Only
/// the aggregate knows the rows their filters drop.
fn native_input_ordering(aggregate: &NormalizedNativeAggregate<'_>) -> Result<AggregateInputOrdering, LoweringFailure> {
    let ordering = aggregate_input_ordering(aggregate.aggregate)?;
    let replaces_sort = matches!(aggregate.input.as_ref(), NormalizedNativeInput::Sort(sort) if sort.fetch.is_none());
    if ordering.relies_on_planned_order() && (replaces_sort || !input_keeps_row_order(&aggregate.input)) {
        return Ok(ordering.sorted());
    }
    Ok(ordering)
}

/// What an aggregate reads from its input: the fields its group keys,
/// arguments and filters use, or only the row count for a `COUNT(*)` without
/// a projection below it. The aggregate selects those fields itself. It reads
/// the input's order when a collected list or string or a first or last value
/// has no `ORDER BY` clause, unless the aggregate sorts the rows for that call
/// too.
pub(in crate::native) fn aggregate_input_demand(
    aggregate: &NormalizedNativeAggregate<'_>,
) -> Result<Demand, LoweringFailure> {
    let ordering = native_input_ordering(aggregate)?;
    Ok(Demand {
        fields: required_aggregate_input_fields(
            aggregate.aggregate,
            aggregate.pre_aggregate_projection,
            ordering.sort(),
        )?,
        row_count_only: aggregate.pre_aggregate_projection.is_none()
            && aggregate_is_count_star_only(aggregate.aggregate),
        row_limit: None,
        extra_fields_allowed: true,
        ordered: ordering.reads_planned_order(),
    })
}

/// Lowers an aggregate with its input and the projection below it.
pub(super) fn lower_aggregate_input(
    aggregate: &NormalizedNativeAggregate<'_>,
    builder: &mut NativeQueryPlanBuilder,
    required_output_fields: &RequiredFields,
    source_reads: &ParquetReadStrategyConfig,
) -> Result<LoweredNativeInput, LoweringFailure> {
    if let Some(projection) = aggregate.pre_aggregate_projection {
        validate_schema(projection.schema())?;
        validate_projection_scalar_expressions(projection)?;
    }
    if !aggregate.aggregate_allows_partial {
        validate_schema(aggregate.aggregate.schema())?;
    }
    validate_schema(Arc::clone(&aggregate.aggregate_output_schema))?;
    validate_aggregate_for_native_lowering(aggregate.aggregate, aggregate.aggregate_allows_partial)?;
    validate_aggregate_scalar_expressions(aggregate.aggregate)?;
    let input = lower_native_input(&aggregate.input, builder, &aggregate_input_demand(aggregate)?, source_reads)?;
    let zero_column_count = input.row_count_weights;
    let (output_schema, output_bindings) =
        executable_schema_and_bindings(&aggregate.aggregate_output_schema, &RequiredFields::all())?;
    let input = match aggregate.pre_aggregate_projection {
        Some(projection) => add_projection_node_with_input(builder, input, projection)?,
        None => input,
    };
    let (input_node, spec) = if zero_column_count {
        (input.node, lower_zero_column_count_aggregate_spec(aggregate.aggregate)?)
    } else {
        let input_ordering = native_input_ordering(aggregate)?;
        let (input, row_position) = if input_ordering.numbers_rows() {
            let (input, row_position) = number_input_rows(builder, input)?;
            (input, Some(row_position))
        } else {
            (input, None)
        };
        let input = match input_ordering.sort() {
            Some(ordering) => {
                let schema = aggregate.aggregate.input().schema();
                let key_rows = ordering
                    .iter()
                    .map(|key| sort_key_rows(aggregate.aggregate, &input_ordering, key, &input))
                    .collect::<Result<Vec<_>, _>>()?;
                lower_sort_ordering_unprojected_with_input(builder, ordering, &schema, input, &key_rows)?.input
            },
            None => input,
        };
        let prepared = prepare_aggregate_input(builder, input, aggregate.aggregate, row_position)?;
        let spec = lower_aggregate_spec(aggregate.aggregate, &prepared)?;
        (prepared.input.node, spec)
    };
    let spec = rename_aggregate_spec_outputs(spec, &output_bindings)?;
    let node = builder.add_aggregate(input_node, spec, Arc::clone(&output_schema))?;
    project_required_output_columns(builder, node, output_schema, output_bindings, required_output_fields)
}

/// A predicate that is TRUE on the rows whose place `key`, a key of the sort of
/// `input_ordering`, decides for some call, or `None` when that is every row.
///
/// A call drops the rows where its filter is not TRUE, so their keys decide
/// nothing, and DataFusion does not evaluate the clause of a first or last value
/// on them. One sort serves every call, so its key is evaluated on the rows any
/// call that names it keeps. A call without a clause that reads the sorted rows
/// needs every key on the rows it keeps.
fn sort_key_rows(
    aggregate: &AggregateExec,
    input_ordering: &AggregateInputOrdering,
    key: &PhysicalSortExpr,
    input: &LoweredNativeInput,
) -> Result<Option<NativeExpr>, LoweringFailure> {
    let mut filters = Vec::new();
    for (expr, filter) in aggregate.aggr_expr().iter().zip(aggregate.filter_expr()) {
        if !input_ordering.reads_sort_key(expr, key) {
            continue;
        }
        let Some(filter) = filter else {
            return Ok(None);
        };
        if !filters.contains(&filter) {
            filters.push(filter);
        }
    }
    let schema = aggregate.input().schema();
    let filters = filters
        .into_iter()
        .map(|filter| lower_physical_expr_with_bindings(filter, &schema, Some(&input.bindings)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(filters.into_iter().reduce(|left, right| NativeExpr::binary(left, NativeBinaryOp::Or, right)))
}

/// Adds a column that numbers the rows of `input` in their order, and returns
/// its name.
fn number_input_rows(
    builder: &mut NativeQueryPlanBuilder,
    input: LoweredNativeInput,
) -> Result<(LoweredNativeInput, String), LoweringFailure> {
    let name = unique_name_with_suffix("__algeon_native_aggregate_row_position", |name| {
        input.schema.field_with_name(name).is_err()
    });
    let row_number = NativeWindowFunction::row_number_i32(name.as_str());
    let mut fields = input.schema.fields().iter().map(|field| field.as_ref().clone()).collect::<Vec<_>>();
    fields.push(row_number.output().clone());
    let node = builder.add_window(input.node, NativeWindowSpec::new(Vec::new(), Vec::new(), vec![row_number]))?;
    Ok((LoweredNativeInput::with_bindings(node, Arc::new(Schema::new(fields)), input.bindings), name))
}

fn validate_aggregate_scalar_expressions(aggregate: &AggregateExec) -> Result<(), LoweringFailure> {
    for aggregate_expr in aggregate.aggr_expr() {
        let call = resolve_aggregate_call(aggregate_expr)?;
        validate_physical_expr_contract(&call.argument, &aggregate.input().schema())?;
    }
    for filter in aggregate.filter_expr().iter().flatten() {
        validate_physical_expr_contract(filter, &aggregate.input().schema())?;
    }
    for (group_expr, _alias) in aggregate.group_expr().expr() {
        validate_physical_expr_contract(group_expr, &aggregate.input().schema())?;
    }
    Ok(())
}

fn validate_projection_scalar_expressions(projection: &ProjectionExec) -> Result<(), LoweringFailure> {
    for projection_expr in projection.expr() {
        validate_physical_expr_contract(&projection_expr.expr, &projection.input().schema())?;
    }
    Ok(())
}

pub(super) fn project_required_output_columns(
    builder: &mut NativeQueryPlanBuilder,
    input_node: NativeNodeId,
    input_schema: SchemaRef,
    input_bindings: Vec<super::FieldBinding>,
    required_output_fields: &RequiredFields,
) -> Result<LoweredNativeInput, LoweringFailure> {
    if required_output_fields.is_all() {
        return Ok(LoweredNativeInput::with_bindings(input_node, input_schema, input_bindings));
    }
    let mut expressions = Vec::new();
    let mut fields = Vec::new();
    let mut bindings = Vec::new();
    for binding in &input_bindings {
        if required_output_fields.contains(binding.frontend_index) {
            expressions.push(NativeExpr::column(binding.native_name.as_str()));
            let field = input_schema
                .field_with_name(binding.native_name.as_str())
                .map_err(|_error| CapabilityReason::UnsupportedExpression)?;
            fields.push(field.clone());
            bindings.push(binding.clone());
        }
    }
    if fields.len() == input_schema.fields().len() {
        return Ok(LoweredNativeInput::with_bindings(input_node, input_schema, input_bindings));
    }
    let schema = Arc::new(Schema::new(fields));
    let node = builder.add_projection(input_node, projection_outputs(expressions, &schema)?)?;
    Ok(LoweredNativeInput::with_bindings(node, schema, bindings))
}

pub(super) fn lower_aggregate_spec(
    aggregate: &AggregateExec,
    prepared: &PreparedAggregateInput,
) -> Result<NativeAggregateSpec, LoweringFailure> {
    let frontend_schema = aggregate.input().schema();
    let group_exprs = aggregate
        .group_expr()
        .expr()
        .iter()
        .enumerate()
        .map(|(index, (expr, alias))| {
            let native_expr = prepared.group_aliases.get(index).and_then(Option::as_ref).map_or_else(
                || {
                    lower_physical_expr_with_bindings(expr, &frontend_schema, Some(&prepared.input.bindings))
                        .map_err(LoweringFailure::from)
                },
                |alias| Ok::<NativeExpr, LoweringFailure>(NativeExpr::column(alias)),
            )?;
            Ok::<NativeExpr, LoweringFailure>(alias_if_needed(native_expr, alias))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let input_ordering = aggregate_input_ordering(aggregate)?;
    let aggr_exprs = aggregate
        .aggr_expr()
        .iter()
        .enumerate()
        .map(|(index, expr)| {
            let call = resolve_aggregate_call(expr)?;
            let arg = &call.argument;
            let lowered_arg = prepared.arg_aliases.get(index).and_then(Option::as_ref).map_or_else(
                || lower_physical_expr_with_bindings(arg, &frontend_schema, Some(&prepared.input.bindings)),
                |alias| Ok(NativeExpr::column(alias)),
            )?;
            let lowered_filter =
                aggregate.filter_expr().get(index).and_then(Option::as_ref).map_or(Ok(None), |filter| {
                    prepared
                        .filter_aliases
                        .get(index)
                        .and_then(Option::as_ref)
                        .map_or_else(
                            || {
                                lower_physical_expr_with_bindings(
                                    filter,
                                    &frontend_schema,
                                    Some(&prepared.input.bindings),
                                )
                            },
                            |alias| Ok(NativeExpr::column(alias)),
                        )
                        .map(Some)
                })?;
            let function = if expr.is_distinct() {
                NativeAggregateFunction::NUnique
            } else {
                input_ordering.input_function(expr, call.function)
            };
            let row_position = prepared
                .row_position
                .as_ref()
                .filter(|_| input_ordering.selects_by_number(expr, call.function))
                .map(|position| NativeExpr::column(position.as_str()));
            Ok::<NativeAggregateExpr, LoweringFailure>(
                NativeAggregateExpr::new(function, lowered_arg, expr.name())
                    .with_parameter(call.parameter)
                    .with_ignore_nulls(call.ignore_nulls)
                    .with_row_position(row_position)
                    .with_filter(lowered_filter),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut spec = NativeAggregateSpec::new(group_exprs, aggr_exprs);
    if aggregate.group_expr().has_grouping_set() {
        spec = spec
            .with_grouping_sets(NativeGroupingSetsSpec::new(aggregate.group_expr().groups().to_vec(), "__grouping_id"));
    }
    Ok(spec)
}

pub(super) fn rename_aggregate_spec_outputs(
    mut spec: NativeAggregateSpec,
    output_bindings: &[FieldBinding],
) -> Result<NativeAggregateSpec, LoweringFailure> {
    let grouping_id_offset = spec.group_exprs.len();
    let grouping_id_count = usize::from(spec.grouping_sets.is_some());
    let expected_outputs = spec.group_exprs.len() + grouping_id_count + spec.aggr_exprs.len();
    if output_bindings.len() != expected_outputs {
        return Err(CapabilityReason::UnsupportedExpression.into());
    }
    for (expr, binding) in spec.group_exprs.iter_mut().zip(output_bindings.iter()) {
        if binding.native_name != binding.frontend_name {
            *expr = with_output_alias(expr.clone(), binding.native_name.as_str());
        }
    }
    if let Some(grouping_sets) = &mut spec.grouping_sets {
        let binding = &output_bindings[grouping_id_offset];
        grouping_sets.grouping_id_alias = binding.native_name.clone();
    }
    for (expr, binding) in
        spec.aggr_exprs.iter_mut().zip(output_bindings.iter().skip(spec.group_exprs.len() + grouping_id_count))
    {
        expr.alias = binding.native_name.clone();
    }
    Ok(spec)
}

fn with_output_alias(expr: NativeExpr, alias: &str) -> NativeExpr {
    match expr {
        NativeExpr::Alias { expr, .. } => (*expr).alias(alias),
        expr => expr.alias(alias),
    }
}

pub(super) fn lower_zero_column_count_aggregate_spec(
    aggregate: &AggregateExec,
) -> Result<NativeAggregateSpec, LoweringFailure> {
    if !aggregate_is_count_star_only(aggregate) {
        return Err(CapabilityReason::UnsupportedOperator.into());
    }
    let expr = &aggregate.aggr_expr()[0];
    Ok(NativeAggregateSpec::new(
        Vec::new(),
        vec![NativeAggregateExpr::new(
            NativeAggregateFunction::Sum,
            NativeExpr::column(NATIVE_ZERO_COLUMN_COUNT_COLUMN),
            expr.name(),
        )],
    ))
}

/// The native function of an aggregate that a window evaluates. A window call
/// has no parameter and no list output, so functions that need one have no
/// native window form.
pub(super) fn lower_native_aggregate_function(fun: &AggregateUDF) -> Result<NativeAggregateFunction, LoweringFailure> {
    native_aggregate_function_kind(fun)
        .filter(|function| *function == NativeAggregateFunction::Median || !function.reads_whole_group())
        .ok_or_else(|| {
            aggregate_blocked(CapabilityReason::UnsupportedOperator, fun.name(), AggregateDefect::UnsupportedFunction)
                .into()
        })
}

/// An aggregate's input with every group key, argument and filter resolved
/// to a column. `None` reads the input column through the input bindings;
/// `Some` names a column the preparing projection computed.
pub(super) struct PreparedAggregateInput {
    pub(super) input: LoweredNativeInput,
    group_aliases: Vec<Option<String>>,
    arg_aliases: Vec<Option<String>>,
    filter_aliases: Vec<Option<String>>,
    /// The column [`number_input_rows`] added.
    row_position: Option<String>,
}

/// Projects the columns an aggregate reads when it must compute a group key,
/// argument or filter, because the native aggregate reads columns: the
/// projection keeps the input columns the aggregate reads under their own
/// names and adds the computed ones. When every key, argument and filter is
/// an input column, the aggregate reads its input directly, so aggregates
/// over the same input read the same columns.
pub(super) fn prepare_aggregate_input(
    builder: &mut NativeQueryPlanBuilder,
    input: LoweredNativeInput,
    aggregate: &AggregateExec,
    row_position: Option<String>,
) -> Result<PreparedAggregateInput, LoweringFailure> {
    let frontend_schema = aggregate.input().schema();
    let args = aggregate
        .aggr_expr()
        .iter()
        .map(|aggregate_expr| resolve_aggregate_call(aggregate_expr).map(|call| call.argument))
        .collect::<Result<Vec<_>, _>>()?;
    let input_columns = aggregate
        .group_expr()
        .expr()
        .iter()
        .map(|(group_expr, _alias)| group_expr)
        .chain(args.iter())
        .map(|expr| input_column(&input, expr))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .map(|binding| binding.native_name.clone())
        .collect::<BTreeSet<_>>();

    let mut projection = AggregateInputProjection::default();
    let mut group_aliases = Vec::with_capacity(aggregate.group_expr().expr().len());
    for (index, (group_expr, alias)) in aggregate.group_expr().expr().iter().enumerate() {
        if let Some(binding) = input_column(&input, group_expr)? {
            projection.keep(&input, binding)?;
            group_aliases.push(None);
        } else {
            let alias = unique_synthetic_aggregate_group_alias(index, alias, &input_columns, &projection.fields);
            let lowered = lower_physical_expr_with_bindings(group_expr, &frontend_schema, Some(&input.bindings))?;
            projection.compute(lowered, group_expr, &frontend_schema, alias.as_str())?;
            group_aliases.push(Some(alias));
        }
    }
    let mut arg_aliases = Vec::with_capacity(args.len());
    let mut filter_aliases = vec![None; args.len()];
    let mut filters_by_expression = HashMap::<String, String>::new();
    for (index, arg) in args.iter().enumerate() {
        let filter = aggregate.filter_expr().get(index).and_then(Option::as_ref);
        let lowered_filter = filter
            .map(|filter| lower_physical_expr_with_bindings(filter, &frontend_schema, Some(&input.bindings)))
            .transpose()?;
        if let Some(binding) = input_column(&input, arg)? {
            projection.keep(&input, binding)?;
            arg_aliases.push(None);
        } else {
            // cuDF aggregate lowering consumes columns, so SQL aggregate
            // arguments such as SUM(m00 + m01) are first materialized as
            // synthetic projection columns. The aggregate drops every row
            // where its filter is not TRUE, so the argument is checked only
            // on the rows the filter keeps, which are the rows DataFusion
            // evaluates it on without GROUP BY.
            let alias = unique_synthetic_aggregate_arg_alias(index, &input.schema, &projection.fields);
            let lowered_arg =
                lower_physical_expr_on_rows(arg, &frontend_schema, Some(&input.bindings), lowered_filter.as_ref())?;
            projection.compute(lowered_arg, arg, &frontend_schema, alias.as_str())?;
            arg_aliases.push(Some(alias));
        }
        if let (Some(filter), Some(lowered_filter)) = (filter, lowered_filter) {
            let key = filter.to_string();
            let alias = match filters_by_expression.get(&key) {
                Some(alias) => alias.clone(),
                None => {
                    let alias = unique_synthetic_aggregate_filter_alias(
                        filters_by_expression.len(),
                        &input.schema,
                        &projection.fields,
                    );
                    projection.compute(lowered_filter, filter, &frontend_schema, alias.as_str())?;
                    filters_by_expression.insert(key, alias.clone());
                    alias
                },
            };
            filter_aliases[index] = Some(alias);
        }
    }

    let input = if projection.computes_nothing() {
        input
    } else {
        if let Some(row_position) = &row_position {
            let field =
                input.schema.field_with_name(row_position).map_err(|_error| CapabilityReason::UnsupportedExpression)?;
            projection.expressions.push(NativeExpr::column(row_position.as_str()));
            projection.fields.push(field.clone());
        }
        let schema = Arc::new(Schema::new(projection.fields));
        let node = builder.add_projection(input.node, projection_outputs(projection.expressions, &schema)?)?;
        LoweredNativeInput::with_bindings(node, schema, projection.bindings)
    };
    Ok(PreparedAggregateInput { input, group_aliases, arg_aliases, filter_aliases, row_position })
}

fn input_column<'i>(
    input: &'i LoweredNativeInput,
    expr: &Arc<dyn PhysicalExpr>,
) -> Result<Option<&'i FieldBinding>, LoweringFailure> {
    Ok(expr.downcast_ref::<Column>().map(|column| input.binding_for_column(column)).transpose()?)
}

#[derive(Default)]
struct AggregateInputProjection {
    expressions: Vec<NativeExpr>,
    fields: Vec<Field>,
    bindings: Vec<FieldBinding>,
}

impl AggregateInputProjection {
    fn keep(&mut self, input: &LoweredNativeInput, binding: &FieldBinding) -> Result<(), LoweringFailure> {
        if self.bindings.iter().any(|kept| kept.native_name == binding.native_name) {
            return Ok(());
        }
        let field = input
            .schema
            .field_with_name(binding.native_name.as_str())
            .map_err(|_error| CapabilityReason::UnsupportedExpression)?;
        self.expressions.push(NativeExpr::column(binding.native_name.as_str()));
        self.fields.push(field.clone());
        self.bindings.push(binding.clone());
        Ok(())
    }

    /// Adds `lowered`, the lowering of `expr`, as the column `alias`.
    fn compute(
        &mut self,
        lowered: NativeExpr,
        expr: &Arc<dyn PhysicalExpr>,
        frontend_schema: &SchemaRef,
        alias: &str,
    ) -> Result<(), LoweringFailure> {
        self.expressions.push(alias_if_needed(lowered, alias));
        self.fields.push(physical_expr_field(expr, frontend_schema, alias)?);
        Ok(())
    }

    /// Every projected column is an input column, which the aggregate reads
    /// by name without a projection.
    fn computes_nothing(&self) -> bool {
        self.expressions.len() == self.bindings.len()
    }
}

/// A computed group key keeps its output name unless an input column the
/// aggregate reads, or an earlier projected column, already has it.
fn unique_synthetic_aggregate_group_alias(
    index: usize,
    alias: &str,
    input_columns: &BTreeSet<String>,
    fields: &[Field],
) -> String {
    let available =
        |candidate: &str| !input_columns.contains(candidate) && fields.iter().all(|field| field.name() != candidate);
    if available(alias) {
        return alias.to_string();
    }
    let sanitized = sanitize_field_name(alias);
    let base = format!("__algeon_native_group_expr_{index}_{sanitized}");
    unique_name_with_suffix(base.as_str(), available)
}

fn unique_synthetic_aggregate_arg_alias(index: usize, input_schema: &SchemaRef, fields: &[Field]) -> String {
    let base = format!("__algeon_native_aggregate_arg_{index}");
    unique_name_with_suffix(base.as_str(), |alias| synthetic_alias_is_available(alias, input_schema, fields))
}

fn unique_synthetic_aggregate_filter_alias(index: usize, input_schema: &SchemaRef, fields: &[Field]) -> String {
    let base = format!("__algeon_native_aggregate_filter_{index}");
    unique_name_with_suffix(base.as_str(), |alias| synthetic_alias_is_available(alias, input_schema, fields))
}

fn synthetic_alias_is_available(alias: &str, input_schema: &SchemaRef, fields: &[Field]) -> bool {
    input_schema.index_of(alias).is_err() && fields.iter().all(|field| field.name() != alias)
}
