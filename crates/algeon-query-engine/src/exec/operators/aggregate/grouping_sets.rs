//! GROUPING SETS, ROLLUP and CUBE aggregates.
//!
//! Each grouping set is a mask over the group keys, where `true` marks a key that is NULLed in
//! that set. The grouping id (`grouping_id_value`) packs the mask into an integer with the first
//! key as the most significant bit, and `lower_aggregate_spec_keys` appends it to the lowered key
//! list, so the final merge keeps sets apart. A set is computed by its own groupby over the
//! input; the keys it omits are then filled with typed NULLs and the sets are concatenated in
//! plan order. A complete prefix ROLLUP takes a shortcut: only the finest level reads the input,
//! and each coarser level re-aggregates the next finer level's output.
//!
//! The concatenation requires equal column types, and cuDF's groupby result types differ from
//! the declared ones: COUNT is INT32, an integer SUM is INT64 and a FLOAT32 SUM stays FLOAT32.
//! Each completed set or level, and the grand-total identity row, therefore carries every
//! aggregate column in the type `grouping_set_aggregate_types` declares for it.
//!
//! cuDF behaviors handled here. A groupby over zero rows returns zero groups, but SQL keeps the
//! grand-total set, so the single-stage path synthesizes its identity row (COUNT 0, other
//! aggregates NULL). The partial stage does not, so an empty chunk stays empty and still
//! concatenates with other partials. A set with no active key does not run a keyless groupby;
//! it groups by the constant grouping id, which gives one group for non-empty input. Its key
//! columns keep their input values, since aggregate arguments read the same columns.

use std::time::Instant;

use arrow::datatypes::SchemaRef as ArrowSchemaRef;
use cudf::interop::arrow_host::arrow_type_from_cudf_dtype;
use query_planning::prepared::{AVG_COUNT_STATE_TYPE, avg_sum_state_type};

use super::{
    AggregateFunction, AggregateSpec, ArrowDataType, AvgStateAliases, CudfAggSpec, DataFrame, ExecutionBudgetToken,
    ExecutionContext, ExecutionMetrics, GpuDataFrame, GroupByAgg, LoweredAggregate, QueryError, QueryErrorCode, Result,
    aggregate_spec_has_avg, aggregate_spec_has_floating_statistical_aggregate, budgeted_value, col,
    cudf_dtype_from_arrow_type, cudf_query_error, cudf_unsupported_type_error, execute_groupby_aggregate,
    execute_groupby_aggregate_with_budget_observed, finalize_avg_output_columns,
    finalize_avg_output_columns_with_budget, lit, lit_null, lower_column_expr, lower_partial_aggregate_spec,
    validate_avg_output_fields,
};

/// Single-stage grouping-sets aggregate; `token` selects the bounded form.
///
/// Aggregations are lowered as partial state, so AVG runs as a (sum, count) pair that
/// `finalize_avg_output_columns` divides after the sets are concatenated. Every other aggregate
/// column already carries its output type. An empty input still yields the grand-total set's
/// identity row. Floating statistical aggregates fail with `UnsupportedOperator`, which
/// backs up the planning rejection `grouping_sets_floating_statistical_aggregate_not_supported`.
pub(super) fn execute_grouping_sets_aggregate(
    context: &ExecutionContext,
    spec: &AggregateSpec,
    input: GpuDataFrame,
    output_schema: &ArrowSchemaRef,
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
) -> Result<GpuDataFrame> {
    if aggregate_spec_has_floating_statistical_aggregate(spec) {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedOperator,
            "query_engine.aggregate.grouping_sets",
            "grouping sets do not currently support floating statistical aggregates",
        ));
    }
    let aggregate = lower_partial_aggregate_spec(spec)?;
    if aggregate_spec_has_avg(spec) {
        validate_avg_output_fields(spec, output_schema)?;
    }
    let expected_output_names = output_schema.fields().iter().map(|field| field.name().clone()).collect::<Vec<_>>();

    let timer = Instant::now();
    let frame = input.into_frame();
    let mut output = execute_grouping_sets_groupby(
        context,
        spec,
        output_schema,
        frame,
        &aggregate,
        token,
        metrics,
        /* synthesize_empty_grand_total */ true,
        "query_engine.aggregate.grouping_sets",
    )?;
    output = match token {
        Some(token) => finalize_avg_output_columns_with_budget(context, output, spec, output_schema, token, metrics)?,
        None => finalize_avg_output_columns(context, output, spec, output_schema)?,
    };
    output = output.select(expected_output_names.iter().map(String::as_str).collect::<Vec<_>>()).map_err(|error| {
        cudf_query_error(
            "query_engine.aggregate.grouping_sets_select",
            "failed to select native grouping-sets aggregate output columns",
            error,
        )
    })?;
    metrics.add_operator_time(timer.elapsed());
    Ok(GpuDataFrame::new(output))
}

/// Partial-stage grouping sets for one chunk, under `token`.
///
/// Runs the same per-set groupby as the single stage but leaves AVG as state and synthesizes no
/// grand-total row, so a chunk without rows returns no rows. The grouping id is a key column of
/// the returned state; the final merge groups by it and keeps the sets apart.
pub(super) fn execute_grouping_sets_partial_aggregate_with_budget(
    context: &ExecutionContext,
    spec: &AggregateSpec,
    aggregate_output_schema: &ArrowSchemaRef,
    input: GpuDataFrame,
    token: &ExecutionBudgetToken,
    metrics: &ExecutionMetrics,
) -> Result<GpuDataFrame> {
    if aggregate_spec_has_floating_statistical_aggregate(spec) {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedOperator,
            "query_engine.aggregate.grouping_sets_partial",
            "grouping sets do not currently support floating statistical aggregates",
        ));
    }
    let aggregate = lower_partial_aggregate_spec(spec)?;
    let expected_output_names = aggregate.output_names.clone();
    let timer = Instant::now();
    let frame = input.into_frame();
    // Partial chunks must stay empty when the chunk has no rows. Grand-total
    // identity rows are only synthesized on the final/single-stage path (or by
    // final-merge over an empty input frame), so empty partials remain type-
    // compatible for later concat/merge.
    let mut output = execute_grouping_sets_groupby(
        context,
        spec,
        aggregate_output_schema,
        frame,
        &aggregate,
        Some(token),
        metrics,
        /* synthesize_empty_grand_total */ false,
        "query_engine.aggregate.grouping_sets_partial",
    )?;
    output = output.select(expected_output_names.iter().map(String::as_str).collect::<Vec<_>>()).map_err(|error| {
        cudf_query_error(
            "query_engine.aggregate.grouping_sets_select_partial",
            "failed to select native partial grouping-sets aggregate output columns",
            error,
        )
    })?;
    metrics.add_operator_time(timer.elapsed());
    Ok(GpuDataFrame::new(output))
}

/// Computes every grouping set of `spec` and concatenates them in plan order. Uses the prefix
/// ROLLUP shortcut when the masks form a complete ROLLUP and every aggregate can be
/// re-aggregated, and one independent groupby per set otherwise.
#[expect(
    clippy::too_many_arguments,
    reason = "aggregate occurrence inputs (spec, schemas, token, evidence) are distinct domain values"
)]
fn execute_grouping_sets_groupby(
    context: &ExecutionContext,
    spec: &AggregateSpec,
    output_schema: &ArrowSchemaRef,
    frame: DataFrame,
    aggregate: &LoweredAggregate,
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    synthesize_empty_grand_total: bool,
    operation: &'static str,
) -> Result<DataFrame> {
    let grouping_sets = spec.grouping_sets.as_ref().ok_or_else(|| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            operation,
            "grouping-sets execution requires a grouping-sets aggregate spec",
        )
    })?;
    let aggregate_types = grouping_set_aggregate_types(spec, output_schema, &frame, operation)?;
    if rollup_prefix_fast_path_supported(spec)
        && let Some(levels) = prefix_rollup_levels(&grouping_sets.groups, spec.group_exprs.len())
    {
        return execute_prefix_rollup_grouping_sets_groupby(
            context,
            output_schema,
            &aggregate_types,
            frame,
            aggregate,
            grouping_sets.grouping_id_alias.as_str(),
            &levels,
            token,
            metrics,
            synthesize_empty_grand_total,
            operation,
        );
    }
    let expected_output_names = aggregate.output_names.clone();
    let mut outputs = Vec::with_capacity(grouping_sets.groups.len());
    for group in &grouping_sets.groups {
        if group.len() != spec.group_exprs.len() {
            return Err(QueryError::new(
                QueryErrorCode::InvalidPlan,
                operation,
                "grouping-set mask length must match group expression count",
            )
            .with_fact("mask_len", group.len())
            .with_fact("group_expr_count", spec.group_exprs.len()));
        }
        let output = execute_single_grouping_set_groupby(
            context,
            output_schema,
            &aggregate_types,
            frame.clone(),
            aggregate,
            grouping_sets.grouping_id_alias.as_str(),
            group,
            token,
            metrics,
            synthesize_empty_grand_total,
            operation,
        )?
        .select(expected_output_names.iter().map(String::as_str).collect::<Vec<_>>())
        .map_err(|error| {
            cudf_query_error(operation, "failed to select native grouping-set aggregate output columns", error)
        })?;
        outputs.push(output);
    }
    concat_grouping_set_outputs(context, outputs, token, operation)
}

/// Prefix ROLLUP over `levels` (the count of leading keys each plan-order set keeps).
///
/// Only the full-key level reads `frame`. Each coarser level groups the next finer level's
/// output again, with the aggregates in their final-merge form (SUM for SUM and COUNT, MIN, MAX),
/// so coarser levels read finer-level output and never touch the input again. Every level is
/// completed in `aggregate_types`, so a coarser level sums counts that already carry their output
/// type, and its own SUM result is cast back where cuDF widens it. Outputs are returned in plan
/// order. If the finest level is empty, the grand-total level is synthesized as an
/// identity row when `synthesize_empty_grand_total` is set.
#[expect(
    clippy::too_many_arguments,
    reason = "aggregate occurrence inputs (spec, schemas, token, evidence) are distinct domain values"
)]
fn execute_prefix_rollup_grouping_sets_groupby(
    context: &ExecutionContext,
    output_schema: &ArrowSchemaRef,
    aggregate_types: &[(String, ArrowDataType)],
    frame: DataFrame,
    aggregate: &LoweredAggregate,
    grouping_id_alias: &str,
    levels: &[usize],
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    synthesize_empty_grand_total: bool,
    operation: &'static str,
) -> Result<DataFrame> {
    let key_count = levels.len().saturating_sub(1);
    let expected_output_names = aggregate.output_names.clone();
    let mut outputs_by_level = (0..=key_count).map(|_| None).collect::<Vec<Option<DataFrame>>>();

    let full_group = prefix_rollup_group(key_count, key_count);
    let full_output = execute_single_grouping_set_groupby(
        context,
        output_schema,
        aggregate_types,
        frame,
        aggregate,
        grouping_id_alias,
        &full_group,
        token,
        metrics,
        synthesize_empty_grand_total,
        operation,
    )?
    .select(expected_output_names.iter().map(String::as_str).collect::<Vec<_>>())
    .map_err(|error| {
        cudf_query_error(operation, "failed to select native prefix-rollup detail output columns", error)
    })?;
    outputs_by_level[key_count] = Some(full_output);

    let final_aggregate = lower_final_aggregate_spec_for_prefix_rollup(aggregate)?;
    for level in (0..key_count).rev() {
        let source = outputs_by_level[level + 1]
            .as_ref()
            .expect("finer rollup level must be produced before coarser level")
            .clone();
        let group = prefix_rollup_group(key_count, level);
        // Grand-total ROLLUP level over empty input must still emit the identity row
        // (NULL keys + empty aggregate values). cuDF groupby drops zero-row inputs.
        // Only the final/single-stage path synthesizes; empty partials stay empty.
        if synthesize_empty_grand_total && level == 0 && source.num_rows() == 0 {
            let output = empty_grand_total_grouping_set_frame(
                context,
                output_schema,
                aggregate_types,
                aggregate,
                grouping_id_alias,
                &group,
                token,
                metrics,
                operation,
            )?
            .select(expected_output_names.iter().map(String::as_str).collect::<Vec<_>>())
            .map_err(|error| {
                cudf_query_error(
                    operation,
                    "failed to select native empty prefix-rollup grand-total output columns",
                    error,
                )
            })?;
            outputs_by_level[level] = Some(output);
            continue;
        }
        // The grand-total level has no key left, so it groups by the constant grouping-id column.
        let source = if level == 0 {
            with_grouping_id_column(
                context,
                output_schema,
                source,
                grouping_id_alias,
                grouping_id_value(&group),
                token,
                metrics,
                operation,
            )?
        } else {
            source
        };
        let rollup_aggregate = aggregate_for_prefix_rollup_level(&final_aggregate, level, grouping_id_alias);
        let grouped = match token {
            Some(token) => {
                let overrides = token.exec();
                execute_groupby_aggregate_with_budget_observed(
                    Some(context),
                    overrides,
                    source,
                    &rollup_aggregate,
                    token,
                    metrics,
                    operation,
                    "failed to execute bounded native prefix-rollup aggregate",
                )?
            },
            None => {
                let exec_runtime = context.runtime()?;
                let overrides = exec_runtime.exec();
                execute_groupby_aggregate(overrides, source, &rollup_aggregate, operation)?
            },
        };
        let output = complete_grouping_set_output(
            context,
            output_schema,
            aggregate_types,
            grouped,
            aggregate,
            grouping_id_alias,
            &group,
            token,
            metrics,
            operation,
        )?
        .select(expected_output_names.iter().map(String::as_str).collect::<Vec<_>>())
        .map_err(|error| {
            cudf_query_error(operation, "failed to select native prefix-rollup aggregate output columns", error)
        })?;
        outputs_by_level[level] = Some(output);
    }

    let mut outputs = Vec::with_capacity(levels.len());
    for level in levels {
        outputs.push(outputs_by_level[*level].take().expect("all requested prefix rollup levels must be produced"));
    }
    concat_grouping_set_outputs(context, outputs, token, operation)
}

/// Aggregates `frame` for one grouping set `group`, where `true` marks a NULLed key.
///
/// The groupby runs on the keys the set keeps, and `complete_grouping_set_output` adds the
/// omitted keys as NULLs and the grouping id afterward. The grand-total set keeps no key, so it
/// groups by the constant grouping id added to `frame`. Key columns keep their input values in
/// every set, because an aggregate argument can read a grouping key: the grand total of
/// `SUM(a) ... ROLLUP(a)` sums every `a`, although its output `a` is NULL. Aggregate columns are
/// returned in `aggregate_types`.
#[expect(
    clippy::too_many_arguments,
    reason = "aggregate occurrence inputs (spec, schemas, token, evidence) are distinct domain values"
)]
fn execute_single_grouping_set_groupby(
    context: &ExecutionContext,
    output_schema: &ArrowSchemaRef,
    aggregate_types: &[(String, ArrowDataType)],
    frame: DataFrame,
    aggregate: &LoweredAggregate,
    grouping_id_alias: &str,
    group: &[bool],
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    synthesize_empty_grand_total: bool,
    operation: &'static str,
) -> Result<DataFrame> {
    // SQL ROLLUP/CUBE/GROUPING SETS keep the grand-total set even when the
    // filtered input is empty. cuDF groupby emits zero groups for empty frames,
    // so the final/single-stage path synthesizes the identity row here.
    if synthesize_empty_grand_total && is_grand_total_grouping_set(group) && frame.num_rows() == 0 {
        return empty_grand_total_grouping_set_frame(
            context,
            output_schema,
            aggregate_types,
            aggregate,
            grouping_id_alias,
            group,
            token,
            metrics,
            operation,
        );
    }

    let grouping_set_aggregate = aggregate_for_grouping_set(aggregate, group, grouping_id_alias);
    let frame = if grouping_set_keeps_no_key(group) {
        with_grouping_id_column(
            context,
            output_schema,
            frame,
            grouping_id_alias,
            grouping_id_value(group),
            token,
            metrics,
            operation,
        )?
    } else {
        frame
    };
    let grouped = match token {
        Some(token) => {
            let overrides = token.exec();
            execute_groupby_aggregate_with_budget_observed(
                Some(context),
                overrides,
                frame,
                &grouping_set_aggregate,
                token,
                metrics,
                operation,
                "failed to execute bounded native grouping-set aggregate",
            )?
        },
        None => {
            let exec_runtime = context.runtime()?;
            let overrides = exec_runtime.exec();
            execute_groupby_aggregate(overrides, frame, &grouping_set_aggregate, operation)?
        },
    };
    complete_grouping_set_output(
        context,
        output_schema,
        aggregate_types,
        grouped,
        aggregate,
        grouping_id_alias,
        group,
        token,
        metrics,
        operation,
    )
}

/// True for a set that NULLs every key.
fn is_grand_total_grouping_set(group: &[bool]) -> bool {
    !group.is_empty() && grouping_set_keeps_no_key(group)
}

/// True when `group` keeps no key, so its groupby needs the grouping id as a key.
fn grouping_set_keeps_no_key(group: &[bool]) -> bool {
    group.iter().all(|is_null| *is_null)
}

/// One-row identity result of the grand-total set over empty input: NULL keys, the grouping id,
/// 0 for COUNT, distinct-count and AVG count-state columns, and NULL for every other aggregate
/// column, each aggregate column in its `aggregate_types` type.
#[expect(
    clippy::too_many_arguments,
    reason = "aggregate occurrence inputs (spec, schemas, token, evidence) are distinct domain values"
)]
fn empty_grand_total_grouping_set_frame(
    context: &ExecutionContext,
    output_schema: &ArrowSchemaRef,
    aggregate_types: &[(String, ArrowDataType)],
    aggregate: &LoweredAggregate,
    grouping_id_alias: &str,
    group: &[bool],
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    operation: &'static str,
) -> Result<DataFrame> {
    let mut columns = Vec::with_capacity(aggregate.output_names.len());

    for (index, is_null) in group.iter().enumerate() {
        let key_column = &aggregate.output_key_names[index];
        if *is_null {
            columns.push((
                key_column.clone(),
                empty_grouping_set_null_series(context, output_schema, key_column, token, metrics, operation)?,
            ));
        } else {
            return Err(QueryError::new(
                QueryErrorCode::InvalidPlan,
                operation,
                "empty grand-total grouping-set synthesis requires an all-null group mask",
            )
            .with_fact("active_key", key_column.as_str()));
        }
    }

    let grouping_id_field = output_schema.field_with_name(grouping_id_alias).map_err(|error| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            operation,
            "grouping-id column is missing from grouping-sets output schema",
        )
        .with_fact("grouping_id_alias", grouping_id_alias)
        .with_fact("arrow_error", error.to_string())
    })?;
    let grouping_id = grouping_id_value(group);
    columns.push((
        grouping_id_alias.to_string(),
        empty_grouping_set_literal_series(
            context,
            grouping_id_field.data_type(),
            grouping_id,
            token,
            metrics,
            operation,
        )?,
    ));

    for aggregation in &aggregate.aggregations {
        let output_name = aggregation.resolved_output_name();
        let data_type = declared_aggregate_type(aggregate_types, output_name.as_str(), operation)?;
        let series = match aggregation.agg() {
            GroupByAgg::Count { .. } | GroupByAgg::NUnique => {
                empty_grouping_set_zero_series(context, data_type, output_name.as_str(), token, metrics, operation)?
            },
            GroupByAgg::Sum
            | GroupByAgg::Min
            | GroupByAgg::Max
            | GroupByAgg::Mean
            | GroupByAgg::Median
            | GroupByAgg::Quantile { .. }
            | GroupByAgg::CollectList { .. }
            | GroupByAgg::Std { .. }
            | GroupByAgg::Variance { .. } => empty_grouping_set_null_series_with_type(
                context,
                data_type,
                output_name.as_str(),
                token,
                metrics,
                operation,
            )?,
        };
        columns.push((output_name, series));
    }

    DataFrame::from_series(columns.iter().map(|(name, series)| (name.as_str(), series.clone()))).map_err(|error| {
        cudf_query_error(operation, "failed to construct native empty grand-total grouping-set output frame", error)
    })
}

fn empty_grouping_set_null_series(
    context: &ExecutionContext,
    output_schema: &ArrowSchemaRef,
    column: &str,
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    operation: &'static str,
) -> Result<cudf::Series> {
    let field = output_schema.field_with_name(column).map_err(|error| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            operation,
            "grouping-set output column is missing from aggregate output schema",
        )
        .with_fact("column", column)
        .with_fact("arrow_error", error.to_string())
    })?;
    empty_grouping_set_null_series_with_type(context, field.data_type(), column, token, metrics, operation)
}

fn empty_grouping_set_null_series_with_type(
    context: &ExecutionContext,
    data_type: &ArrowDataType,
    column: &str,
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    operation: &'static str,
) -> Result<cudf::Series> {
    let dtype = cudf_dtype_from_arrow_type(data_type).map_err(|error| {
        cudf_unsupported_type_error(
            operation,
            "grouping-set empty identity column type is not supported by native execution",
            error,
        )
        .with_fact("column", column)
        .with_fact("data_type", format!("{data_type:?}"))
    })?;
    let runtime = context.runtime()?;
    match token {
        Some(token) => token
            .run("runtime::nulls", |exec| runtime.on(exec)?.nulls(dtype, 1))
            .map_err(|error| {
                cudf_query_error(operation, "failed to construct bounded empty grand-total null column", error)
                    .with_fact("column", column)
            })
            .map(|outcome| budgeted_value(outcome, metrics, operation)),
        None => runtime.nulls(dtype, 1).map_err(|error| {
            cudf_query_error(operation, "failed to construct empty grand-total null column", error)
                .with_fact("column", column)
        }),
    }
}

fn empty_grouping_set_zero_series(
    context: &ExecutionContext,
    data_type: &ArrowDataType,
    column: &str,
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    operation: &'static str,
) -> Result<cudf::Series> {
    match data_type {
        ArrowDataType::Int8 => empty_grouping_set_typed_zero_series(context, 0i8, column, token, metrics, operation),
        ArrowDataType::Int16 => empty_grouping_set_typed_zero_series(context, 0i16, column, token, metrics, operation),
        ArrowDataType::Int32 => empty_grouping_set_typed_zero_series(context, 0i32, column, token, metrics, operation),
        ArrowDataType::Int64 => empty_grouping_set_typed_zero_series(context, 0i64, column, token, metrics, operation),
        ArrowDataType::UInt8 => empty_grouping_set_typed_zero_series(context, 0u8, column, token, metrics, operation),
        ArrowDataType::UInt16 => empty_grouping_set_typed_zero_series(context, 0u16, column, token, metrics, operation),
        ArrowDataType::UInt32 => empty_grouping_set_typed_zero_series(context, 0u32, column, token, metrics, operation),
        ArrowDataType::UInt64 => empty_grouping_set_typed_zero_series(context, 0u64, column, token, metrics, operation),
        _ => Err(QueryError::new(
            QueryErrorCode::UnsupportedType,
            operation,
            "grouping-set empty count identity type is not supported by native execution",
        )
        .with_fact("column", column)
        .with_fact("data_type", format!("{data_type:?}"))),
    }
}

fn empty_grouping_set_typed_zero_series<T>(
    context: &ExecutionContext,
    value: T,
    column: &str,
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    operation: &'static str,
) -> Result<cudf::Series>
where
    T: ::cudf::CudfType + Copy,
{
    let runtime = context.runtime()?;
    match token {
        Some(token) => token
            .run("runtime::series_from_value", |exec| runtime.on(exec)?.series_from_value(value, 1))
            .map_err(|error| {
                cudf_query_error(operation, "failed to construct bounded empty grand-total zero column", error)
                    .with_fact("column", column)
            })
            .map(|outcome| budgeted_value(outcome, metrics, operation)),
        None => {
            let scalar = runtime.scalar(value).map_err(|error| {
                cudf_query_error(operation, "failed to construct empty grand-total zero scalar", error)
                    .with_fact("column", column)
            })?;
            runtime.series_from_scalar(&scalar, 1).map_err(|error| {
                cudf_query_error(operation, "failed to construct empty grand-total zero column", error)
                    .with_fact("column", column)
            })
        },
    }
}

fn empty_grouping_set_literal_series(
    context: &ExecutionContext,
    data_type: &ArrowDataType,
    value: u64,
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    operation: &'static str,
) -> Result<cudf::Series> {
    match data_type {
        ArrowDataType::UInt8 => {
            let value = u8::try_from(value).map_err(|_error| {
                QueryError::new(QueryErrorCode::InvalidPlan, operation, "grouping id does not fit UInt8")
                    .with_fact("grouping_id", value)
            })?;
            empty_grouping_set_typed_zero_series(context, value, "grouping_id", token, metrics, operation)
        },
        ArrowDataType::UInt16 => {
            let value = u16::try_from(value).map_err(|_error| {
                QueryError::new(QueryErrorCode::InvalidPlan, operation, "grouping id does not fit UInt16")
                    .with_fact("grouping_id", value)
            })?;
            empty_grouping_set_typed_zero_series(context, value, "grouping_id", token, metrics, operation)
        },
        ArrowDataType::UInt32 => {
            let value = u32::try_from(value).map_err(|_error| {
                QueryError::new(QueryErrorCode::InvalidPlan, operation, "grouping id does not fit UInt32")
                    .with_fact("grouping_id", value)
            })?;
            empty_grouping_set_typed_zero_series(context, value, "grouping_id", token, metrics, operation)
        },
        ArrowDataType::UInt64 => {
            empty_grouping_set_typed_zero_series(context, value, "grouping_id", token, metrics, operation)
        },
        _ => Err(QueryError::new(
            QueryErrorCode::UnsupportedType,
            operation,
            "grouping-id output type is not supported by native execution",
        )
        .with_fact("data_type", format!("{data_type:?}"))),
    }
}

/// Restricts `aggregate` to the keys `group` keeps. The grouping id key, the last lowered key, is
/// dropped because `complete_grouping_set_output` adds it as a literal, except for a set that
/// keeps no key: cuDF has no keyless groupby, so that set groups by the grouping id alone.
fn aggregate_for_grouping_set(
    aggregate: &LoweredAggregate,
    group: &[bool],
    grouping_id_alias: &str,
) -> LoweredAggregate {
    let mut key_columns = Vec::with_capacity(group.len());
    let mut output_key_names = Vec::with_capacity(group.len());
    for (index, is_null) in group.iter().enumerate() {
        if !*is_null {
            key_columns.push(aggregate.key_columns[index].clone());
            output_key_names.push(aggregate.output_key_names[index].clone());
        }
    }
    if grouping_set_keeps_no_key(group) {
        key_columns.push(grouping_id_alias.to_string());
        output_key_names.push(grouping_id_alias.to_string());
    }
    let aggregate_output_names =
        aggregate.output_names.iter().skip(aggregate.output_key_names.len()).cloned().collect::<Vec<_>>();
    let output_names = output_key_names.iter().cloned().chain(aggregate_output_names).collect();
    LoweredAggregate { key_columns, output_key_names, aggregations: aggregate.aggregations.clone(), output_names }
}

/// Adds the columns a one-set groupby does not produce, a typed NULL for each omitted key and
/// the grouping id unless the groupby already grouped by it (the grand-total set does), and casts
/// each aggregate column whose cuDF result type differs from its `aggregate_types` type.
#[expect(
    clippy::too_many_arguments,
    reason = "aggregate occurrence inputs (spec, schemas, token, evidence) are distinct domain values"
)]
fn complete_grouping_set_output(
    context: &ExecutionContext,
    output_schema: &ArrowSchemaRef,
    aggregate_types: &[(String, ArrowDataType)],
    output: DataFrame,
    aggregate: &LoweredAggregate,
    grouping_id_alias: &str,
    group: &[bool],
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    operation: &'static str,
) -> Result<DataFrame> {
    let mut expressions = Vec::<(String, cudf::Expr)>::new();
    for (index, is_null) in group.iter().enumerate() {
        if *is_null {
            let key_column = &aggregate.output_key_names[index];
            let field = output_schema.field_with_name(key_column.as_str()).map_err(|error| {
                QueryError::new(
                    QueryErrorCode::InvalidPlan,
                    operation,
                    "grouping-set output key column is missing from aggregate output schema",
                )
                .with_fact("column", key_column.as_str())
                .with_fact("arrow_error", error.to_string())
            })?;
            let dtype = cudf_dtype_from_arrow_type(field.data_type()).map_err(|error| {
                cudf_unsupported_type_error(
                    operation,
                    "grouping-set null output key column type is not supported by native execution",
                    error,
                )
                .with_fact("column", key_column.as_str())
                .with_fact("data_type", format!("{:?}", field.data_type()))
            })?;
            expressions.push((key_column.clone(), lit_null(dtype)));
        }
    }

    if !output.contains(grouping_id_alias) {
        let grouping_id_field = output_schema.field_with_name(grouping_id_alias).map_err(|error| {
            QueryError::new(
                QueryErrorCode::InvalidPlan,
                operation,
                "grouping-id column is missing from grouping-sets output schema",
            )
            .with_fact("grouping_id_alias", grouping_id_alias)
            .with_fact("arrow_error", error.to_string())
        })?;
        let grouping_id = grouping_id_value(group);
        expressions.push((
            grouping_id_alias.to_string(),
            grouping_id_literal_expr(grouping_id_field.data_type(), grouping_id, operation)?,
        ));
    }

    for (column, data_type) in aggregate_types {
        let target = declared_aggregate_dtype(column, data_type, operation)?;
        let actual = output.series(column.as_str()).and_then(|series| series.dtype()).map_err(|error| {
            cudf_query_error(operation, "failed to inspect native grouping-set aggregate output column type", error)
                .with_fact("column", column.as_str())
        })?;
        if actual != target {
            expressions.push((column.clone(), col(column.as_str()).cast(target)));
        }
    }

    match token {
        Some(token) => token
            .run("dataframe::with_columns", |exec| output.on(exec).with_columns(expressions))
            .map_err(|error| {
                cudf_query_error(operation, "failed to complete bounded grouping-set aggregate output columns", error)
            })
            .map(|outcome| budgeted_value(outcome, metrics, operation)),
        None => {
            let exec_runtime = context.runtime()?;
            let overrides = exec_runtime.exec();
            output.on(overrides).with_columns(expressions).map_err(|error| {
                cudf_query_error(operation, "failed to complete grouping-set aggregate output columns", error)
            })
        },
    }
}

/// Declared type of each aggregate column of a grouping-set output, in lowered aggregation order:
/// the `output_schema` field of a named aggregate, and for an AVG the sum and count state types
/// that `AvgStateAliases` carries, the sum state derived from the argument column in `frame`.
fn grouping_set_aggregate_types(
    spec: &AggregateSpec,
    output_schema: &ArrowSchemaRef,
    frame: &DataFrame,
    operation: &'static str,
) -> Result<Vec<(String, ArrowDataType)>> {
    let mut types = Vec::with_capacity(spec.aggr_exprs.len());
    for (index, expr) in spec.aggr_exprs.iter().enumerate() {
        let output_field = output_schema.field_with_name(expr.alias.as_str()).map_err(|error| {
            QueryError::new(
                QueryErrorCode::InvalidPlan,
                operation,
                "grouping-set aggregate output field is missing from aggregate output schema",
            )
            .with_fact("alias", expr.alias.as_str())
            .with_fact("arrow_error", error.to_string())
        })?;
        if expr.function != AggregateFunction::Avg {
            types.push((expr.alias.clone(), output_field.data_type().clone()));
            continue;
        }
        let input_column = lower_column_expr(&expr.expr, operation)?;
        let input_dtype = frame.series(input_column.as_str()).and_then(|series| series.dtype()).map_err(|error| {
            cudf_query_error(operation, "failed to inspect native grouping-set AVG argument column type", error)
                .with_fact("column", input_column.as_str())
        })?;
        let input_type = arrow_type_from_cudf_dtype(input_dtype).map_err(|error| {
            cudf_unsupported_type_error(operation, "grouping-set AVG argument type has no Arrow type", error)
                .with_fact("column", input_column.as_str())
        })?;
        let state = AvgStateAliases::for_aggregate_index(index);
        types.push((state.sum().to_string(), avg_sum_state_type(&input_type, output_field.data_type())?));
        types.push((state.count().to_string(), AVG_COUNT_STATE_TYPE));
    }
    Ok(types)
}

fn declared_aggregate_type<'a>(
    aggregate_types: &'a [(String, ArrowDataType)],
    column: &str,
    operation: &'static str,
) -> Result<&'a ArrowDataType> {
    aggregate_types.iter().find(|(name, _)| name == column).map(|(_, data_type)| data_type).ok_or_else(|| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            operation,
            "grouping-set aggregate column has no declared output type",
        )
        .with_fact("column", column)
    })
}

fn declared_aggregate_dtype(
    column: &str,
    data_type: &ArrowDataType,
    operation: &'static str,
) -> Result<cudf::DataType> {
    cudf_dtype_from_arrow_type(data_type).map_err(|error| {
        cudf_unsupported_type_error(
            operation,
            "grouping-set aggregate output type is not supported by native execution",
            error,
        )
        .with_fact("column", column)
        .with_fact("data_type", format!("{data_type:?}"))
    })
}

/// Sets the constant grouping-id column of a set that keeps no key, which then serves as that
/// set's only groupby key.
#[expect(
    clippy::too_many_arguments,
    reason = "aggregate occurrence inputs (spec, schemas, token, evidence) are distinct domain values"
)]
fn with_grouping_id_column(
    context: &ExecutionContext,
    output_schema: &ArrowSchemaRef,
    frame: DataFrame,
    grouping_id_alias: &str,
    grouping_id: u64,
    token: Option<&ExecutionBudgetToken>,
    metrics: &ExecutionMetrics,
    operation: &'static str,
) -> Result<DataFrame> {
    let grouping_id_field = output_schema.field_with_name(grouping_id_alias).map_err(|error| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            operation,
            "grouping-id column is missing from grouping-sets output schema",
        )
        .with_fact("grouping_id_alias", grouping_id_alias)
        .with_fact("arrow_error", error.to_string())
    })?;
    let expressions = vec![(
        grouping_id_alias.to_string(),
        grouping_id_literal_expr(grouping_id_field.data_type(), grouping_id, operation)?,
    )];
    match token {
        Some(token) => token
            .run("dataframe::with_columns", |exec| frame.on(exec).with_columns(expressions))
            .map_err(|error| {
                cudf_query_error(operation, "failed to set bounded prefix-rollup grouping-id column", error)
            })
            .map(|outcome| budgeted_value(outcome, metrics, operation)),
        None => {
            let exec_runtime = context.runtime()?;
            let overrides = exec_runtime.exec();
            frame
                .on(overrides)
                .with_columns(expressions)
                .map_err(|error| cudf_query_error(operation, "failed to set prefix-rollup grouping-id column", error))
        },
    }
}

/// The prefix shortcut re-aggregates finer levels. Without DISTINCT or FILTER, SUM, MIN and MAX
/// of a finer level's results equal the aggregate over its rows, and SUM of its counts equals
/// its COUNT. Any other aggregate, such as AVG, takes one groupby per set.
fn rollup_prefix_fast_path_supported(spec: &AggregateSpec) -> bool {
    spec.aggr_exprs.iter().all(|expr| {
        !expr.distinct
            && expr.filter.is_none()
            && matches!(
                expr.function,
                AggregateFunction::Sum | AggregateFunction::Count | AggregateFunction::Min | AggregateFunction::Max
            )
    })
}

/// Returns, for each mask in `groups`, the number of leading keys it keeps, when `groups` is a
/// complete ROLLUP: `key_count + 1` masks that each keep a leading run of keys and NULL the
/// rest, with every level present once. `None` for CUBE, explicit GROUPING SETS lists and any
/// other shape.
fn prefix_rollup_levels(groups: &[Vec<bool>], key_count: usize) -> Option<Vec<usize>> {
    if groups.len() != key_count + 1 {
        return None;
    }
    let mut seen = vec![false; key_count + 1];
    let mut levels = Vec::with_capacity(groups.len());
    for group in groups {
        if group.len() != key_count {
            return None;
        }
        let level = group.iter().take_while(|is_null| !**is_null).count();
        if group.iter().skip(level).any(|is_null| !*is_null) || seen[level] {
            return None;
        }
        seen[level] = true;
        levels.push(level);
    }
    seen.into_iter().all(|present| present).then_some(levels)
}

fn prefix_rollup_group(key_count: usize, level: usize) -> Vec<bool> {
    (0..key_count).map(|index| index >= level).collect()
}

/// Final-merge form of `aggregate` for re-aggregating a finer rollup level: SUM and COUNT merge
/// by SUM, MIN and MAX by themselves, each reading and writing its own output column. Other
/// functions fail with `UnsupportedOperator`.
fn lower_final_aggregate_spec_for_prefix_rollup(aggregate: &LoweredAggregate) -> Result<LoweredAggregate> {
    let aggregations = aggregate
        .aggregations
        .iter()
        .map(|aggregation| {
            let output_name = aggregation.resolved_output_name();
            let function = match aggregation.agg() {
                GroupByAgg::Sum | GroupByAgg::Count { .. } => GroupByAgg::Sum,
                GroupByAgg::Min => GroupByAgg::Min,
                GroupByAgg::Max => GroupByAgg::Max,
                other => {
                    return Err(QueryError::new(
                        QueryErrorCode::UnsupportedOperator,
                        "query_engine.aggregate.prefix_rollup",
                        "prefix rollup does not support this aggregate function",
                    )
                    .with_fact("function", format!("{other:?}")));
                },
            };
            Ok(CudfAggSpec::new(output_name.as_str(), function).with_alias(output_name.as_str()))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(LoweredAggregate {
        key_columns: aggregate.key_columns.clone(),
        output_key_names: aggregate.output_key_names.clone(),
        aggregations,
        output_names: aggregate.output_names.clone(),
    })
}

/// Restricts `aggregate` to the first `level` keys. Level 0 uses the grouping id as its only key.
fn aggregate_for_prefix_rollup_level(
    aggregate: &LoweredAggregate,
    level: usize,
    grouping_id_alias: &str,
) -> LoweredAggregate {
    let mut key_columns = aggregate.key_columns.iter().take(level).cloned().collect::<Vec<_>>();
    let mut output_key_names = aggregate.output_key_names.iter().take(level).cloned().collect::<Vec<_>>();
    if level == 0 {
        key_columns.push(grouping_id_alias.to_string());
        output_key_names.push(grouping_id_alias.to_string());
    }
    let aggregate_output_names =
        aggregate.output_names.iter().skip(aggregate.output_key_names.len()).cloned().collect::<Vec<_>>();
    let output_names = output_key_names.iter().cloned().chain(aggregate_output_names).collect();
    LoweredAggregate { key_columns, output_key_names, aggregations: aggregate.aggregations.clone(), output_names }
}

/// Packs a mask into the grouping id: key `i` of `n` sets bit `n - 1 - i` when it is NULLed.
fn grouping_id_value(group: &[bool]) -> u64 {
    group.iter().fold(0u64, |acc, is_null| (acc << 1) | u64::from(*is_null))
}

fn grouping_id_literal_expr(data_type: &ArrowDataType, value: u64, operation: &'static str) -> Result<cudf::Expr> {
    match data_type {
        ArrowDataType::UInt8 => Ok(lit(u8::try_from(value).map_err(|_error| {
            QueryError::new(QueryErrorCode::InvalidPlan, operation, "grouping id does not fit UInt8")
                .with_fact("grouping_id", value)
        })?)),
        ArrowDataType::UInt16 => Ok(lit(u16::try_from(value).map_err(|_error| {
            QueryError::new(QueryErrorCode::InvalidPlan, operation, "grouping id does not fit UInt16")
                .with_fact("grouping_id", value)
        })?)),
        ArrowDataType::UInt32 => Ok(lit(u32::try_from(value).map_err(|_error| {
            QueryError::new(QueryErrorCode::InvalidPlan, operation, "grouping id does not fit UInt32")
                .with_fact("grouping_id", value)
        })?)),
        ArrowDataType::UInt64 => Ok(lit(value)),
        _ => Err(QueryError::new(
            QueryErrorCode::UnsupportedType,
            operation,
            "grouping-id output type is not supported by native execution",
        )
        .with_fact("data_type", format!("{data_type:?}"))),
    }
}

/// Concatenates the per-set outputs in the order given. A single output is returned as is, and
/// an empty list fails with `InvalidPlan`.
fn concat_grouping_set_outputs(
    context: &ExecutionContext,
    mut outputs: Vec<DataFrame>,
    token: Option<&ExecutionBudgetToken>,
    operation: &'static str,
) -> Result<DataFrame> {
    if outputs.is_empty() {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            operation,
            "grouping-sets aggregate requires at least one grouping set",
        ));
    }
    if outputs.len() == 1 {
        return Ok(outputs.remove(0));
    }
    let first = outputs.remove(0);
    let other_refs = outputs.iter().collect::<Vec<_>>();
    match token {
        Some(token) => first.on(token.exec()).concat_many(&other_refs),
        None => {
            let exec_runtime = context.runtime()?;
            let overrides = exec_runtime.exec();
            first.on(overrides).concat_many(&other_refs)
        },
    }
    .map_err(|error| cudf_query_error(operation, "failed to concatenate grouping-set aggregate outputs", error))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_rollup_levels_accepts_complete_rollup_masks_in_plan_order() {
        let groups =
            vec![vec![true, true, true], vec![false, true, true], vec![false, false, true], vec![false, false, false]];

        assert_eq!(prefix_rollup_levels(&groups, 3), Some(vec![0, 1, 2, 3]));
    }

    #[test]
    fn prefix_rollup_levels_rejects_non_prefix_or_incomplete_masks() {
        assert_eq!(prefix_rollup_levels(&[vec![false, true, false], vec![false, false, false]], 3), None);
        assert_eq!(prefix_rollup_levels(&[vec![true, true], vec![false, true]], 2), None);
    }

    #[test]
    fn prefix_rollup_level_aggregate_uses_active_prefix_keys_and_preserves_aggregate_outputs() {
        let aggregate = LoweredAggregate {
            key_columns: vec!["k0".into(), "k1".into(), "k2".into(), "__grouping_id".into()],
            output_key_names: vec!["k0".into(), "k1".into(), "k2".into(), "__grouping_id".into()],
            aggregations: vec![CudfAggSpec::new("sales", GroupByAgg::Sum).with_alias("sum_sales")],
            output_names: vec!["k0".into(), "k1".into(), "k2".into(), "__grouping_id".into(), "sum_sales".into()],
        };

        let level_two = aggregate_for_prefix_rollup_level(&aggregate, 2, "__grouping_id");
        assert_eq!(level_two.key_columns, vec!["k0", "k1"]);
        assert_eq!(level_two.output_names, vec!["k0", "k1", "sum_sales"]);

        let grand_total = aggregate_for_prefix_rollup_level(&aggregate, 0, "__grouping_id");
        assert_eq!(grand_total.key_columns, vec!["__grouping_id"]);
        assert_eq!(grand_total.output_names, vec!["__grouping_id", "sum_sales"]);
    }
}
