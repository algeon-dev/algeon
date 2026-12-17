//! Kernels that turn partial states into merged states and merged states into output rows.
//!
//! A merge concatenates states of one partition and aggregates them again on the state keys:
//! COUNT partials sum, AVG keeps its sum and count, and a global SUM, MIN or MAX keeps its valid
//! count. The result has one row per group. `accumulation/states.rs` decides what merges when.
//!
//! A merged state that merges again goes through the same aggregate. Finalizing it divides AVG
//! state and drops the state columns that the output schema does not name.

use std::{sync::Arc, time::Instant};

use arrow::datatypes::SchemaRef as ArrowSchemaRef;
use cudf::{DataFrame, TypeId};

use super::{
    AggregateFunction, AggregateNode, AggregateSpec, BoundedExecutionAttempt, GpuDataFrame, ResidentGpuFrame, Result,
    accumulation::AggregateTarget, aggregate_spec_has_avg, cast_count_output_columns_with_budget, cudf_query_error,
    execute_global_aggregate_with_budget, execute_groupby_aggregate_with_budget_observed,
    execution_budget_token_for_boundary, final_global_aggregate_spec, final_global_aggregate_state_output_schema,
    final_merge_policy::BoundedFinalMergePolicy, finalize_avg_output_columns_with_budget,
    hash_partition::concatenate_rows, lower_final_aggregate_spec, observe_device_memory_bytes,
    validate_aggregate_output_names,
};
use crate::exec::bounded::{ExecutionBudgetToken, ExecutionMetrics};

/// Merges states of one partition into one merged state. All of them are partial states or all of
/// them are merged states, because COUNT and AVG differ in column shape between the two.
///
/// `states` stay with the caller, so a rejected merge can run again over fewer of them.
pub(super) fn merge_partial_states(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    partition: usize,
    states: &[GpuDataFrame],
) -> Result<GpuDataFrame> {
    let timer = Instant::now();
    let merged = (|| {
        let states = concatenate_rows(execution, target.node_id, "final_aggregate_merge", states)?;
        let token = merge_token(execution)?;
        aggregate_states(execution, target, states.frame, &token)
    })();
    execution.metrics().add_final_merge_time(timer.elapsed());
    merged.map_err(|error| {
        error
            .with_fact_if_absent("node_id", target.node_id)
            .with_fact_if_absent("partition", partition)
            .with_fact_if_absent("partial_aggregate_count", states.len())
    })
}

/// The merged state of one partial whose keys are unique. The merge aggregate runs only when it
/// would change a row (`merge_keeps_rows`).
pub(super) fn merged_state_of_key_distinct_partial(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    partition: usize,
    partial: &GpuDataFrame,
) -> Result<GpuDataFrame> {
    if !merge_keeps_rows(&target.aggregate.spec, partial)? {
        return merge_partial_states(execution, target, partition, std::slice::from_ref(partial));
    }
    let token = merge_token(execution)?;
    let output_names = schema_names(&target.output_schema);
    select_state_columns(
        partial.frame().clone(),
        &target.aggregate,
        &target.output_schema,
        &output_names,
        &token,
        execution.metrics(),
    )
    .map(GpuDataFrame::new)
}

/// The output rows of a merged state. The state already has one row per group, so only its columns
/// change.
pub(super) fn finalize_merged_state(
    execution: &mut BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    state: GpuDataFrame,
) -> Result<ResidentGpuFrame> {
    let token = execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        "final_aggregate_projection",
        "query_engine.bounded.aggregate.final_projection.budget_token",
        "failed to create final aggregate projection budget token",
    )?;
    let spec = &target.aggregate.spec;
    let mut output = state.into_frame();
    if aggregate_spec_has_avg(spec) {
        output = finalize_avg_output_columns_with_budget(
            execution.context(),
            output,
            spec,
            &target.output_schema,
            &token,
            execution.metrics(),
        )?;
    }
    let output_names = schema_names(&target.output_schema);
    let output = output.select(output_names.iter().map(String::as_str).collect::<Vec<_>>()).map_err(|error| {
        cudf_query_error(
            "query_engine.bounded.aggregate.final_projection",
            "failed to select final aggregate output columns",
            error,
        )
        .with_fact("node_id", target.node_id)
    })?;
    let output = GpuDataFrame::new(output);
    let bytes = observe_device_memory_bytes(&output, execution.metrics())?;
    Ok(ResidentGpuFrame::with_device_bytes(output, bytes))
}

/// The smaller fan-in to retry with after a retryable resource error, or `None` once the policy
/// minimum is reached.
pub(in crate::exec::bounded) fn reduce_merge_fan_in(merge_fan_in: usize) -> Option<usize> {
    BoundedFinalMergePolicy::default().reduce_merge_fan_in(merge_fan_in)
}

fn merge_token(execution: &BoundedExecutionAttempt<'_>) -> Result<ExecutionBudgetToken> {
    execution_budget_token_for_boundary(
        execution.context(),
        execution.device_budget_bytes(),
        "final_aggregate_merge",
        "query_engine.bounded.aggregate.final_merge.budget_token",
        "failed to create final aggregate merge budget token",
    )
}

fn schema_names(schema: &ArrowSchemaRef) -> Vec<String> {
    schema.fields().iter().map(|field| field.name().clone()).collect()
}

/// Aggregates concatenated states. A global aggregate with state columns keeps the state schema; a
/// grouped aggregate restores COUNT output types and selects its names.
fn aggregate_states(
    execution: &BoundedExecutionAttempt<'_>,
    target: &AggregateTarget,
    states: GpuDataFrame,
    token: &ExecutionBudgetToken,
) -> Result<GpuDataFrame> {
    let (context, metrics) = (execution.context(), execution.metrics());
    let AggregateTarget { aggregate, input_schema, output_schema, .. } = target;
    let spec = &aggregate.spec;
    if spec.group_exprs.is_empty() {
        let state_schema = if global_aggregate_has_state_columns(spec) {
            final_global_aggregate_state_output_schema(spec, input_schema, output_schema)?
        } else {
            Arc::clone(output_schema)
        };
        let final_spec = final_global_aggregate_spec(spec);
        return execute_global_aggregate_with_budget(context, &final_spec, states, &state_schema, token, metrics);
    }

    let lowered = lower_final_aggregate_spec(spec)?;
    let state_names = if aggregate_spec_has_avg(spec) {
        lowered.output_names.clone()
    } else {
        validate_aggregate_output_names(
            &lowered.output_names,
            output_schema,
            "query_engine.final_merge.validate",
            "final aggregate output names must match output schema fields",
        )?;
        schema_names(output_schema)
    };
    let runtime = context.runtime()?;
    let grouped = execute_groupby_aggregate_with_budget_observed(
        Some(context),
        runtime.exec(),
        states.into_frame(),
        &lowered,
        token,
        metrics,
        "query_engine.final_merge.aggregate",
        "failed to execute bounded native final aggregate merge",
    )?;
    select_state_columns(grouped, aggregate, output_schema, &state_names, token, metrics).map(GpuDataFrame::new)
}

/// Whether a global aggregate's merged state has columns its output lacks: AVG sum and count, or
/// the valid count of SUM, MIN and MAX.
fn global_aggregate_has_state_columns(spec: &AggregateSpec) -> bool {
    spec.aggr_exprs.iter().any(|expr| {
        matches!(
            expr.function,
            AggregateFunction::Avg | AggregateFunction::Sum | AggregateFunction::Min | AggregateFunction::Max
        )
    })
}

/// Casts COUNT columns to their output types and selects `names`, in that order.
fn select_state_columns(
    frame: DataFrame,
    aggregate: &AggregateNode,
    output_schema: &ArrowSchemaRef,
    names: &[String],
    token: &ExecutionBudgetToken,
    metrics: &ExecutionMetrics,
) -> Result<DataFrame> {
    let frame = cast_count_output_columns_with_budget(frame, &aggregate.spec, output_schema, token, metrics)?;
    frame.select(names.iter().map(String::as_str).collect::<Vec<_>>()).map_err(|error| {
        cudf_query_error(
            "query_engine.final_merge.select",
            "failed to select bounded native final aggregate output columns",
            error,
        )
    })
}

/// Whether the merge aggregate would return `partial`'s rows unchanged, given that its group keys
/// are unique.
///
/// Unique keys make every group one row, and each aggregate then reduces one value. libcudf keeps
/// that value and its type for MIN and MAX of any type. COUNT merges by SUM and is cast to its
/// output type either way, so any integer state gives the same column. SUM keeps the type where
/// libcudf's SUM target type is the input type: int64, decimal and duration. Other integers widen
/// to int64. A floating-point SUM keeps the groupby too, because the groupby adds the value to a
/// zero accumulator and turns -0.0 into 0.0. AVG, the other functions, grouping sets and global
/// aggregates keep the groupby.
pub(super) fn merge_keeps_rows(spec: &AggregateSpec, partial: &GpuDataFrame) -> Result<bool> {
    if spec.group_exprs.is_empty() || spec.grouping_sets.is_some() {
        return Ok(false);
    }
    for expr in &spec.aggr_exprs {
        if expr.distinct {
            return Ok(false);
        }
        let state_type = || {
            partial
                .frame()
                .series(expr.alias.as_str())
                .and_then(|series| series.dtype())
                .map(|dtype| dtype.id())
                .map_err(|error| {
                    cudf_query_error(
                        "query_engine.final_merge.key_distinct_state_type",
                        "failed to inspect a key-distinct aggregate partial state column type",
                        error,
                    )
                    .with_fact("alias", expr.alias.as_str())
                })
        };
        let unchanged = match expr.function {
            AggregateFunction::Min | AggregateFunction::Max => true,
            AggregateFunction::Count => {
                let id = state_type()?;
                id.is_signed_int() || id.is_unsigned_int()
            },
            AggregateFunction::Sum => {
                let id = state_type()?;
                id == TypeId::Int64 || id.is_decimal() || id.is_duration()
            },
            _ => false,
        };
        if !unchanged {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests;
