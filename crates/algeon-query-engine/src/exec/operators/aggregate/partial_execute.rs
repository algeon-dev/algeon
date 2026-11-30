//! Execution of the encoded-key partial strategy that `partial_strategy.rs` can select over
//! the default libcudf groupby. Selection happens before this runs. It executes the strategy
//! under the `ExecutionBudgetToken`, finishes the output as the default path does, and records
//! the strategy decision row with its timings.

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use arrow::datatypes::SchemaRef as ArrowSchemaRef;
use cudf::frame::factorization::Codebook;
use query_planning::{capability::AggregateStrategyCapabilityDecision, naming::unique_alias_with_suffix};

use super::{
    AggregateExecutionStage, AggregateSpec, ArrowDataType, DataFrame, ExecutionBudgetToken, ExecutionContext,
    ExecutionMetrics, GpuDataFrame, LoweredAggregate, NodeId, PartialAggregateInputEvidence, QueryError,
    QueryErrorCode, Result, attach_budget_token_failure_facts, cast_count_output_columns_with_budget, cudf_query_error,
    execute_groupby_aggregate_with_budget_observed, record_grouped_aggregate_strategy_decision,
};

/// Partial aggregate that groups on integer codes in place of string keys.
///
/// For each Utf8, LargeUtf8 or Utf8View key it builds a codebook over this chunk, adds a code
/// column, runs the groupby on the codes and decodes the output key columns with the same
/// codebook. The codebook belongs to this call, so codes are never compared across chunks, and
/// the returned keys are the original strings, which leaves the final merge unchanged.
#[expect(
    clippy::too_many_arguments,
    reason = "aggregate occurrence inputs (spec, schemas, token, evidence) are distinct domain values"
)]
pub(in crate::exec::operators::aggregate) fn execute_encoded_key_partial_aggregate_with_budget(
    context: &ExecutionContext,
    node_id: Option<NodeId>,
    mut frame: DataFrame,
    spec: AggregateSpec,
    prepared_input_schema: ArrowSchemaRef,
    aggregate_output_schema: &ArrowSchemaRef,
    mut aggregate: LoweredAggregate,
    expected_output_names: Vec<String>,
    decision: AggregateStrategyCapabilityDecision,
    selection_elapsed: Duration,
    input_evidence: Option<PartialAggregateInputEvidence>,
    token: &ExecutionBudgetToken,
    metrics: &ExecutionMetrics,
) -> Result<GpuDataFrame> {
    let input_rows = frame.num_rows() as u64;
    let overrides = token.exec();
    let total_timer = Instant::now();
    let mut encode_elapsed = Duration::ZERO;
    let mut decode_elapsed = Duration::ZERO;
    let mut encoded_key_decoders = HashMap::<String, Codebook>::new();

    for index in 0..aggregate.key_columns.len() {
        let key_column = aggregate.key_columns[index].clone();
        let field = prepared_input_schema.field_with_name(key_column.as_str()).map_err(|error| {
            QueryError::new(
                QueryErrorCode::InvalidPlan,
                "query_engine.aggregate.encoded_key_partial",
                "encoded-key partial aggregate references a missing group key column",
            )
            .with_fact("group_key", key_column.as_str())
            .with_fact("arrow_error", error.to_string())
        })?;
        if !encoded_partial_key_dtype_requires_encoding(field.data_type()) {
            continue;
        }
        let encoded_key_column = unique_encoded_group_key_name(&frame, &aggregate, index);
        let encode_timer = Instant::now();
        let codebook = frame
            .series(key_column.as_str())
            .map_err(|error| {
                cudf_query_error(
                    "query_engine.aggregate.encoded_key_partial.codebook_input",
                    "failed to access encoded-key partial aggregate key column",
                    error,
                )
            })?
            .on(overrides)
            .codebook()
            .map_err(|error| {
                attach_budget_token_failure_facts(
                    cudf_query_error(
                        "query_engine.aggregate.encoded_key_partial.codebook",
                        "failed to build encoded-key partial aggregate codebook",
                        error,
                    ),
                    token,
                )
            })?;
        frame = frame
            .on(overrides)
            .with_encoded_column(encoded_key_column.as_str(), key_column.as_str(), &codebook)
            .map_err(|error| {
                attach_budget_token_failure_facts(
                    cudf_query_error(
                        "query_engine.aggregate.encoded_key_partial.encode",
                        "failed to encode grouped aggregate key column",
                        error,
                    ),
                    token,
                )
            })?;
        encode_elapsed += encode_timer.elapsed();
        let output_key_name = aggregate.output_key_names[index].clone();
        aggregate.key_columns[index] = encoded_key_column;
        encoded_key_decoders.insert(output_key_name, codebook);
    }

    let groupby_timer = Instant::now();
    let mut output = execute_groupby_aggregate_with_budget_observed(
        Some(context),
        overrides,
        frame,
        &aggregate,
        token,
        metrics,
        "query_engine.aggregate.execute_partial.encoded_key",
        "failed to execute bounded native encoded-key partial cudf aggregate",
    )?;
    let groupby_elapsed = groupby_timer.elapsed();

    for output_key_name in &aggregate.output_key_names {
        let Some(codebook) = encoded_key_decoders.get(output_key_name) else {
            continue;
        };
        let decode_timer = Instant::now();
        output = output
            .on(overrides)
            .with_decoded_column(output_key_name.as_str(), output_key_name.as_str(), codebook)
            .map_err(|error| {
                attach_budget_token_failure_facts(
                    cudf_query_error(
                        "query_engine.aggregate.encoded_key_partial.decode",
                        "failed to decode grouped aggregate key output column",
                        error,
                    ),
                    token,
                )
            })?;
        decode_elapsed += decode_timer.elapsed();
    }

    output = cast_count_output_columns_with_budget(output, &spec, aggregate_output_schema, token, metrics)?;
    output = output.select(expected_output_names.iter().map(String::as_str).collect::<Vec<_>>()).map_err(|error| {
        cudf_query_error(
            "query_engine.aggregate.select_partial",
            "failed to select native encoded-key partial aggregate output columns",
            error,
        )
    })?;
    let elapsed = total_timer.elapsed();
    let output_rows = output.num_rows() as u64;
    metrics.add_operator_time(elapsed);
    record_grouped_aggregate_strategy_decision(
        metrics,
        node_id.map(|id| id.to_string()),
        AggregateExecutionStage::Partial,
        context.aggregate_strategy_execution_options(),
        &spec,
        &prepared_input_schema,
        input_rows,
        output_rows,
        decision,
        selection_elapsed,
        encode_elapsed,
        groupby_elapsed,
        decode_elapsed,
        elapsed,
        input_evidence,
    );
    Ok(GpuDataFrame::new(output))
}

fn encoded_partial_key_dtype_requires_encoding(data_type: &ArrowDataType) -> bool {
    matches!(data_type, ArrowDataType::Utf8 | ArrowDataType::LargeUtf8 | ArrowDataType::Utf8View)
}

fn unique_encoded_group_key_name(frame: &DataFrame, aggregate: &LoweredAggregate, key_index: usize) -> String {
    let base = format!("__algeon_native_encoded_group_key_{key_index}");
    unique_alias_with_suffix(base.as_str(), |candidate| {
        frame.contains(candidate) || aggregate.output_names.iter().any(|name| name == candidate)
    })
}
