//! Optimizer contracts that need only the public planning API: option threshold validation,
//! diagnostics rows and merging, and dynamic filter payload selection for integer keysets.

use query_planning::{
    dynamic_filter::{DynamicFilter, DynamicFilterKind},
    error::QueryErrorCode,
    optimizer::{
        AGGREGATE_JOIN_PUSHDOWN_RULE_NAME, AggregateJoinPushdownDiagnostics, COUNT_NON_NULL_COLUMN_PRUNING_RULE_NAME,
        CountNonNullColumnPruningDiagnostics, DIMENSION_DERIVED_ROW_GROUP_PRUNING_RULE_NAME,
        DYNAMIC_FILTER_ROUTE_DISCOVERY_RULE_NAME, DimensionDerivedRowGroupPruningDiagnostics,
        DynamicFilterRouteDiscoveryDiagnostics, JOIN_BUILD_SIDE_SELECTION_RULE_NAME,
        JOIN_FILTER_REASSOCIATION_RULE_NAME, JoinBuildSideSelectionDiagnostics, JoinFilterReassociationDiagnostics,
        LOCAL_PARQUET_SOURCE_REUSE_RULE_NAME, LocalParquetSourceReuseDiagnostics, NativeOptimizerDiagnostics,
        NativeOptimizerOptions, OUTER_JOIN_NULL_REJECTION_RULE_NAME, OuterJoinNullRejectionDiagnostics,
        PROJECTION_SIMPLIFICATION_RULE_NAME, ProjectionSimplificationDiagnostics, SEMIJOIN_REDUCTION_RULE_NAME,
        SHARED_RESIDENT_EXTRACTION_RULE_NAME, SHARED_SUBPLAN_MATERIALIZATION_RULE_NAME,
        SINGLE_DISTINCT_AGGREGATE_SPLIT_RULE_NAME, STREAM_FANOUT_REPLAY_RULE_NAME, SemijoinReductionDiagnostics,
        SharedResidentExtractionDiagnostics, SharedSubplanMaterializationDiagnostics,
        SingleDistinctAggregateSplitDiagnostics, StreamFanoutReplayDiagnostics,
    },
};

#[test]
fn native_optimizer_options_validate_expert_optimizer_thresholds() {
    NativeOptimizerOptions::default().validate().unwrap();
    NativeOptimizerOptions::disabled().validate().unwrap();

    type InvalidateOption = fn(&mut NativeOptimizerOptions);
    let cases: &[(&str, InvalidateOption)] = &[
        ("cost_threshold_multiplier", |options| options.semijoin_reduction.cost_threshold_multiplier = 0),
        ("small_build_side_bytes", |options| options.join_build_side_selection.small_build_side_bytes = 0),
        ("small_build_side_rows", |options| options.join_build_side_selection.small_build_side_rows = 0),
        ("max_dimension_rows", |options| options.dimension_derived_row_group_pruning.max_dimension_rows = 0),
        ("max_variant_selected_bytes", |options| options.local_parquet_source_reuse.max_variant_selected_bytes = 0),
    ];
    for &(field, invalidate) in cases {
        let mut options = NativeOptimizerOptions::default();
        invalidate(&mut options);
        let error = options.validate().unwrap_err();
        assert_eq!(error.code(), QueryErrorCode::InvalidConfiguration, "field={field}");
        assert_eq!(error.fact_value("field"), Some(field));
        assert_eq!(error.fact_value("reason"), Some("zero"));
    }
}

#[test]
fn native_optimizer_stable_rule_rows_cover_every_diagnostic_field() {
    let diagnostics = NativeOptimizerDiagnostics {
        aggregate_join_pushdown: AggregateJoinPushdownDiagnostics { considered_count: 1, ..Default::default() },
        count_non_null_column_pruning: CountNonNullColumnPruningDiagnostics {
            considered_count: 1,
            ..Default::default()
        },
        single_distinct_aggregate_split: SingleDistinctAggregateSplitDiagnostics {
            considered_count: 1,
            ..Default::default()
        },
        projection_simplification: ProjectionSimplificationDiagnostics { considered_count: 1, ..Default::default() },
        semijoin_reduction: SemijoinReductionDiagnostics { considered_count: 1, ..Default::default() },
        outer_join_null_rejection: OuterJoinNullRejectionDiagnostics { considered_count: 1, ..Default::default() },
        join_filter_reassociation: JoinFilterReassociationDiagnostics { considered_count: 1, ..Default::default() },
        dimension_derived_row_group_pruning: DimensionDerivedRowGroupPruningDiagnostics {
            considered_count: 1,
            ..Default::default()
        },
        join_build_side_selection: JoinBuildSideSelectionDiagnostics { considered_count: 1, ..Default::default() },
        stream_fanout_replay: StreamFanoutReplayDiagnostics { considered_count: 1, ..Default::default() },
        local_parquet_source_reuse: LocalParquetSourceReuseDiagnostics { considered_count: 1, ..Default::default() },
        shared_subplan_materialization: SharedSubplanMaterializationDiagnostics {
            considered_count: 1,
            ..Default::default()
        },
        shared_resident_extraction: SharedResidentExtractionDiagnostics { considered_count: 1, ..Default::default() },
        dynamic_filter_route_discovery: DynamicFilterRouteDiscoveryDiagnostics {
            considered_count: 1,
            ..Default::default()
        },
    };

    let rows = diagnostics.stable_rule_rows();
    assert_eq!(rows.len(), 14);
    let rendered = rows.join(";");
    for rule_name in [
        PROJECTION_SIMPLIFICATION_RULE_NAME,
        SEMIJOIN_REDUCTION_RULE_NAME,
        JOIN_BUILD_SIDE_SELECTION_RULE_NAME,
        COUNT_NON_NULL_COLUMN_PRUNING_RULE_NAME,
        SINGLE_DISTINCT_AGGREGATE_SPLIT_RULE_NAME,
        OUTER_JOIN_NULL_REJECTION_RULE_NAME,
        JOIN_FILTER_REASSOCIATION_RULE_NAME,
        DIMENSION_DERIVED_ROW_GROUP_PRUNING_RULE_NAME,
        STREAM_FANOUT_REPLAY_RULE_NAME,
        LOCAL_PARQUET_SOURCE_REUSE_RULE_NAME,
        SHARED_SUBPLAN_MATERIALIZATION_RULE_NAME,
        SHARED_RESIDENT_EXTRACTION_RULE_NAME,
        DYNAMIC_FILTER_ROUTE_DISCOVERY_RULE_NAME,
        AGGREGATE_JOIN_PUSHDOWN_RULE_NAME,
    ] {
        assert!(
            rendered.contains(&format!("rule={rule_name},")),
            "missing stable optimizer diagnostic row for {rule_name}: {rendered}"
        );
    }
}

#[test]
fn native_optimizer_diagnostics_preserve_shared_resident_stage_evidence() {
    let mut diagnostics = NativeOptimizerDiagnostics::default();
    diagnostics.merge(NativeOptimizerDiagnostics {
        shared_resident_extraction: SharedResidentExtractionDiagnostics {
            considered_count: 2,
            extracted_count: 1,
            ..Default::default()
        },
        ..Default::default()
    });

    assert!(!diagnostics.is_empty());
    assert_eq!(diagnostics.shared_resident_extraction.considered_count, 2);
    assert_eq!(diagnostics.shared_resident_extraction.extracted_count, 1);
}

#[test]
fn dynamic_filter_keeps_large_integer_keysets_as_hash_set_contains_payloads() {
    let filter = DynamicFilter::from_i64_values([Some(5), Some(1), None, Some(5), Some(3)], 2);

    assert_eq!(filter, DynamicFilter::HashSetContainsI64 { values: vec![1, 3, 5], min: 1, max: 5 });
    assert_eq!(filter.kind(), DynamicFilterKind::HashSetContains);
    assert_eq!(filter.value_count(), Some(3));
    assert_eq!(filter.i64_range(), Some((1, 5)));
}

#[test]
fn dynamic_filter_compacts_dense_integer_keysets_to_range_payloads() {
    let filter = DynamicFilter::from_i64_values([Some(3), Some(1), Some(2), Some(2), None], 2);

    assert_eq!(filter, DynamicFilter::RangeI64 { min: 1, max: 3 });
    assert_eq!(filter.kind(), DynamicFilterKind::Range);
    assert_eq!(filter.value_count(), None);
    assert_eq!(filter.i64_range(), Some((1, 3)));
}
