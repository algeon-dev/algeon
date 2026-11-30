use super::*;

#[test]
fn multi_key_single_sum_without_prior_uses_libcudf_when_large() {
    let decision = partial_strategy_for_multi_key_sum(5_000_000);

    assert_eq!(decision.selected_strategy, AggregateExecutionStrategy::LibcudfGroupby);
    assert_eq!(
        decision.facts.get("encoded_key_partial_selection_reason").map(String::as_str),
        Some("completed_cardinality_evidence_required_for_large_variable_width")
    );
}

#[test]
fn multi_key_single_sum_without_prior_keeps_libcudf_groupby_when_small() {
    let decision = partial_strategy_for_multi_key_sum(10_000);

    assert_eq!(decision.selected_strategy, AggregateExecutionStrategy::LibcudfGroupby);
    assert_eq!(
        decision.facts.get("encoded_key_partial_rejected_reason").map(String::as_str),
        Some("encoded_key_partial_cost_model_small_input")
    );
}

#[test]
fn source_adjacent_prior_with_matching_input_evidence_selects_encoded_key_partial() {
    let (schema, spec) = simple_string_sum_spec();
    let node_id = NodeId::from_index_for_test(10);
    let evidence = PartialAggregateInputEvidence {
        source_chunk_fingerprint: Some(0xfeed_cafe),
        source_adjacent_partial: true,
        source_chunk_row_group_count: 16,
        source_chunk_reads_all_row_groups: false,
        source_chunk_known_row_count: Some(5_000_000),
        source_chunk_estimated_source_read_bytes: Some(512 * 1024 * 1024),
        source_chunk_size_estimate_based: false,
        source_adjacent_partition_strategy: "row_balanced",
        source_adjacent_partition_count: Some(16),
        source_adjacent_non_empty_partition_count: Some(16),
        source_adjacent_partition_key_count: None,
        source_adjacent_max_partition_fan_in: Some(1),
    };
    let metrics = metrics_with_prior_partial_decision(
        node_id,
        &spec,
        &schema,
        Some(evidence),
        5_000_000,
        1_000,
        "libcudf_groupby",
    );
    let decision = aggregate_strategy_capability_decision(&spec, &schema, AggregateExecutionStage::Partial);
    let decision = select_partial_aggregate_strategy_decision(
        decision,
        Some(node_id),
        &spec,
        &schema,
        5_000_000,
        Some(evidence),
        &metrics,
    );

    // Source-adjacent identity is part of the structural key, so the prior
    // recorded with the same input evidence is reused.
    assert_eq!(decision.selected_strategy, AggregateExecutionStrategy::EncodedKeyPartial);
    assert_eq!(
        decision.facts.get("encoded_key_partial_cost_model_status").map(String::as_str),
        Some("selected_low_cardinality")
    );
}
