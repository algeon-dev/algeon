//! Grouped aggregate strategy decision rows.
//!
//! Capability validation in query-planning (`aggregate_strategy_capability_decision`)
//! decides the strategy of a grouped aggregate stage: partitioned merge for a
//! final merge that admits it, otherwise the libcudf groupby. This module adds
//! the runtime facts of one execution to that decision and records it.
//!
//! The recorded fact keys feed the aggregate strategy TSV family and are a
//! public contract.

use std::{collections::BTreeMap, time::Duration};

use super::{
    AggregateExecutionStage, AggregateStrategyCapabilityDecision, ExecutionMetrics, PartialAggregateInputEvidence,
};

pub(super) fn add_partial_aggregate_input_evidence_facts(
    facts: &mut BTreeMap<&'static str, String>,
    input_evidence: Option<PartialAggregateInputEvidence>,
) {
    let Some(input_evidence) = input_evidence else {
        facts.insert("source_adjacent_partial", "unknown".to_string());
        facts.insert("source_chunk_row_group_count", "unknown".to_string());
        facts.insert("source_chunk_reads_all_row_groups", "unknown".to_string());
        facts.insert("source_chunk_known_row_count", "unknown".to_string());
        facts.insert("source_chunk_estimated_source_read_bytes", "unknown".to_string());
        facts.insert("source_chunk_size_estimate_based", "unknown".to_string());
        facts.insert("source_adjacent_partition_strategy", "unknown".to_string());
        facts.insert("source_adjacent_partition_count", "unknown".to_string());
        facts.insert("source_adjacent_non_empty_partition_count", "unknown".to_string());
        facts.insert("source_adjacent_partition_key_count", "unknown".to_string());
        facts.insert("source_adjacent_max_partition_fan_in", "unknown".to_string());
        return;
    };
    facts.insert("source_adjacent_partial", input_evidence.source_adjacent_partial.to_string());
    facts.insert("source_chunk_row_group_count", input_evidence.source_chunk_row_group_count.to_string());
    facts.insert("source_chunk_reads_all_row_groups", input_evidence.source_chunk_reads_all_row_groups.to_string());
    facts.insert(
        "source_chunk_known_row_count",
        optional_strategy_fact_u64(input_evidence.source_chunk_known_row_count),
    );
    facts.insert(
        "source_chunk_estimated_source_read_bytes",
        optional_strategy_fact_u64(input_evidence.source_chunk_estimated_source_read_bytes),
    );
    facts.insert("source_chunk_size_estimate_based", input_evidence.source_chunk_size_estimate_based.to_string());
    facts.insert("source_adjacent_partition_strategy", input_evidence.source_adjacent_partition_strategy.to_string());
    facts.insert(
        "source_adjacent_partition_count",
        optional_strategy_fact_u64(input_evidence.source_adjacent_partition_count),
    );
    facts.insert(
        "source_adjacent_non_empty_partition_count",
        optional_strategy_fact_u64(input_evidence.source_adjacent_non_empty_partition_count),
    );
    facts.insert(
        "source_adjacent_partition_key_count",
        optional_strategy_fact_u64(input_evidence.source_adjacent_partition_key_count),
    );
    facts.insert(
        "source_adjacent_max_partition_fan_in",
        optional_strategy_fact_u64(input_evidence.source_adjacent_max_partition_fan_in),
    );
}

fn optional_strategy_fact_u64(value: Option<u64>) -> String {
    value.map_or_else(|| "unknown".to_string(), |value| value.to_string())
}

/// Publishes one grouped aggregate's strategy decision with its runtime facts.
///
/// `chunk_row_count` is the partial's input rows and zero for the other stages.
#[expect(
    clippy::too_many_arguments,
    reason = "strategy-decision facts are reported individually; grouping them would be a projection DTO"
)]
pub(in crate::exec) fn record_grouped_aggregate_strategy_decision(
    metrics: &ExecutionMetrics,
    node_id: Option<String>,
    stage: AggregateExecutionStage,
    input_rows: u64,
    output_rows: u64,
    decision: AggregateStrategyCapabilityDecision,
    selection_elapsed: Duration,
    encode_elapsed: Duration,
    groupby_elapsed: Duration,
    decode_elapsed: Duration,
    strategy_elapsed: Duration,
    input_evidence: Option<PartialAggregateInputEvidence>,
) {
    let mut facts = decision.facts;
    add_partial_aggregate_input_evidence_facts(&mut facts, input_evidence);
    facts.insert("input_rows", input_rows.to_string());
    facts.insert("chunk_row_count", if stage == AggregateExecutionStage::Partial { input_rows } else { 0 }.to_string());
    let progress = metrics.progress();
    facts.insert("chunk_count", progress.source_chunks_planned.to_string());
    facts.insert("partial_aggregate_count", progress.partial_aggregate_count.to_string());
    facts.insert("output_group_count", output_rows.to_string());
    facts.insert("reduction_ratio_ppm", reduction_ratio_ppm(input_rows, output_rows).to_string());
    facts.insert("selection_elapsed_ns", duration_ns(selection_elapsed).to_string());
    facts.insert("encode_elapsed_ns", duration_ns(encode_elapsed).to_string());
    facts.insert("groupby_elapsed_ns", duration_ns(groupby_elapsed).to_string());
    facts.insert("decode_elapsed_ns", duration_ns(decode_elapsed).to_string());
    facts.insert("strategy_operator_elapsed_ns", duration_ns(strategy_elapsed).to_string());
    metrics
        .record_aggregate_strategy_decision(node_id.unwrap_or_else(|| format!("aggregate.{}", stage.as_str())), &facts);
}

/// Output groups per million input rows; zero for an empty input.
pub(super) fn reduction_ratio_ppm(input_rows: u64, output_rows: u64) -> u64 {
    if input_rows == 0 {
        return 0;
    }
    output_rows.saturating_mul(1_000_000).saturating_div(input_rows)
}

fn duration_ns(duration: Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}
