use cudf::testing::run_named_cases;
use query_planning::{optimizer::extract_shared_resident_fragments, source::ExcludedRows};

use super::*;

/// The materialization rule's output as the pass table leaves it, before
/// source predicate placement moves widened reader predicates into filters.
fn options_before_placement() -> NativeOptimizerOptions {
    NativeOptimizerOptions {
        source_predicate_placement: SourcePredicatePlacementOptions::disabled(),
        ..NativeOptimizerOptions::default()
    }
}

#[test]
fn native_optimizer_discovers_repeated_grouped_aggregate_materialization_family() {
    let plan = repeated_grouped_aggregate_materialization_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &options_before_placement(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Changed);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 3);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    let candidate = &diagnostics.candidates[0];
    assert_eq!(candidate.reuse_count, 3);
    assert_eq!(candidate.aggregate_node_ids.len(), 3);
    assert_eq!(candidate.group_exprs, vec!["county".to_string(), "quarter".to_string(), "year".to_string()]);
    assert_eq!(candidate.exact_source_variant_count, 3);
    assert_eq!(candidate.repeated_selected_source_bytes, Some(3 * 512 * 1024 * 1024));
    assert_eq!(candidate.duplicate_selected_source_bytes, Some(2 * 512 * 1024 * 1024));
    assert!(candidate.applied);
    assert_eq!(candidate.rejected_reason, None);
    assert_eq!(plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Aggregate(_))).count(), 3);
    assert_eq!(result.plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Aggregate(_))).count(), 1);
    assert_eq!(result.plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Filter(_))).count(), 3);
    let source_predicates = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Source(source) => match source.as_ref() {
                SourceNode::LocalParquet(source) => source.reader_predicate.as_ref().map(ToString::to_string),
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(source_predicates.len(), 1);
    assert!(source_predicates[0].contains(" OR "));
    assert!(source_predicates[0].contains("quarter = 1"));
    assert!(source_predicates[0].contains("quarter = 2"));
    assert!(source_predicates[0].contains("quarter = 3"));
}

#[test]
fn native_optimizer_rejects_grouped_materialization_when_sources_cannot_read_the_widened_predicate() {
    // A scan limit keeps the first rows each quarter's reader predicate
    // admits, so one scan under `quarter = 1 OR quarter = 2` would not.
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema = schema(&["county", "quarter", "year", "store_sales"]);
    let mut aggregates = Vec::new();
    for quarter in 1..=2 {
        let SourceNode::LocalParquet(source) =
            estimated_sales_source_with_quarter_predicate(quarter, 512 * 1024 * 1024)
        else {
            unreachable!("the sales source is a local Parquet scan");
        };
        let source = builder.add_source(SourceNode::LocalParquet(source.with_scan_limit(Some(100))));
        aggregates.push(
            builder
                .add_aggregate(
                    source,
                    AggregateSpec::new(
                        vec![Expr::column("county"), Expr::column("quarter"), Expr::column("year")],
                        vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
                    ),
                    Arc::clone(&aggregate_schema),
                )
                .unwrap(),
        );
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    let plan = builder.finish_gpu_resident(union).unwrap();

    let result = optimize_query_plan(
        plan,
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    let [candidate] = result.diagnostics.shared_subplan_materialization.candidates.as_slice() else {
        panic!("one grouped family");
    };
    assert!(!candidate.applied);
    assert_eq!(
        candidate.rejected_reason,
        Some(SharedSubplanMaterializationRejectedReason::WidenedReaderPredicateUnsupported)
    );
    assert_eq!(result.plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Aggregate(_))).count(), 2);
}

#[test]
fn native_optimizer_reports_shared_subplan_families_in_plan_order() {
    // Each family key hashes the family's source location. Swapping which
    // file the plan reads first must swap the report order, whatever the keys.
    for (first, second) in [("county_sales_a", "county_sales_b"), ("county_sales_b", "county_sales_a")] {
        let result = optimize_query_plan(
            two_grouped_aggregate_families_plan([first, second]),
            &NativeOptimizerOptions::default(),
            rapids_analysis_context(PlanningPolicy::default()),
            local_dimension_pruning_resolver(),
        )
        .unwrap();

        let candidates = &result.diagnostics.shared_subplan_materialization.candidates;
        assert_eq!(candidates.len(), 2, "{first} then {second}");
        let first_aggregates = candidates.iter().map(|candidate| candidate.aggregate_node_ids[0]).collect::<Vec<_>>();
        assert!(first_aggregates[0] < first_aggregates[1], "{first} then {second}: {first_aggregates:?}");
    }
}

#[test]
fn native_optimizer_materializes_aliased_grouped_aggregates_when_branch_replay_is_unneeded() {
    let plan = repeated_aliased_grouped_aggregate_materialization_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Changed);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    assert_eq!(diagnostics.candidates[0].reuse_count, 2);
}

#[test]
fn native_optimizer_materializes_grouped_aggregates_with_equivalent_projected_argument_aliases() {
    let plan = repeated_grouped_aggregate_materialization_with_projected_argument_aliases_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &options_before_placement(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Changed);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    let candidate = &diagnostics.candidates[0];
    assert_eq!(candidate.reuse_count, 2);
    assert!(candidate.applied);
    assert_eq!(candidate.rejected_reason, None);
    assert!(
        candidate.aggregate_exprs.iter().any(|expr| expr.contains("arg=CAST(sales AS Float64)")),
        "aggregate argument signature should resolve generated projection aliases: {:?}",
        candidate.aggregate_exprs
    );
    assert!(
        candidate.aggregate_exprs.iter().all(|expr| !expr.contains("__common_expr_")),
        "generated projection aliases must not split equivalent aggregate families: {:?}",
        candidate.aggregate_exprs
    );
    assert_eq!(plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Aggregate(_))).count(), 2);
    assert_eq!(result.plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Aggregate(_))).count(), 1);
    let widened_predicate = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Source(source) => match source.as_ref() {
                SourceNode::LocalParquet(source) => source.reader_predicate.as_ref().map(ToString::to_string),
                _ => None,
            },
            _ => None,
        })
        .next()
        .expect("rewritten plan should retain a widened reader predicate");
    assert!(widened_predicate.contains("sales > 0"), "{widened_predicate}");
    assert!(widened_predicate.contains(" OR "), "{widened_predicate}");
}

#[test]
fn native_optimizer_does_not_materialize_projected_aliases_across_different_local_filters() {
    let plan = repeated_grouped_projected_alias_materialization_with_local_filters_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 0);
    assert_eq!(diagnostics.applied_count, 0);
}

#[test]
fn native_optimizer_combines_repeated_scalar_count_branches_with_filtered_aggregate() {
    let plan = repeated_scalar_count_materialization_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &options_before_placement(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Changed);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    let candidate = &diagnostics.candidates[0];
    assert_eq!(candidate.reuse_count, 2);
    assert!(candidate.group_exprs.is_empty());
    assert!(candidate.applied);
    assert_eq!(candidate.rejected_reason, None);

    let aggregates = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Aggregate(aggregate) => Some(aggregate),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(aggregates.len(), 1);
    assert_eq!(aggregates[0].spec.aggr_exprs.len(), 2);
    assert!(aggregates[0].spec.aggr_exprs.iter().all(|expr| expr.filter.is_some()));
    assert!(
        aggregates[0]
            .spec
            .aggr_exprs
            .iter()
            .filter_map(|expr| expr.filter.as_ref())
            .any(|filter| { expr_contains_int32_equality(filter, "t_hour", 8) })
    );
    assert!(
        aggregates[0]
            .spec
            .aggr_exprs
            .iter()
            .filter_map(|expr| expr.filter.as_ref())
            .any(|filter| { expr_contains_int32_equality(filter, "t_hour", 9) })
    );
    let source_predicates = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Source(source) => match source.as_ref() {
                SourceNode::LocalParquet(source) => source.reader_predicate.as_ref().map(ToString::to_string),
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(source_predicates.iter().any(|predicate| predicate.contains(" OR ")));
    assert!(plan_has_output_name_prefix(&result.plan, "__algeon_native_shared_scalar_"));
}

#[test]
fn native_optimizer_keeps_shared_subplan_materialization_contract_isolated() {
    let plan = repeated_scalar_count_materialization_with_mismatched_source_contracts_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    assert_eq!(result.diagnostics.shared_subplan_materialization.applied_count, 0);
}

#[test]
fn native_optimizer_keeps_shared_subplan_materialization_decimal_contract_isolated() {
    let plan = repeated_scalar_count_materialization_with_mismatched_decimal_contracts_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    assert_eq!(result.diagnostics.shared_subplan_materialization.applied_count, 0);
}

#[test]
fn native_optimizer_ignores_identity_projection_depth_for_scalar_count_materialization() {
    let plan = repeated_scalar_count_materialization_with_redundant_projection_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    assert_eq!(diagnostics.candidates[0].reuse_count, 2);
}

#[test]
fn native_optimizer_lifts_reader_predicate_filters_for_scalar_count_materialization() {
    let plan = repeated_scalar_count_materialization_with_reader_predicate_filters_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &options_before_placement(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    assert_eq!(diagnostics.candidates[0].reuse_count, 2);

    let aggregates = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Aggregate(aggregate) => Some(aggregate),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(aggregates.len(), 1);
    assert_eq!(aggregates[0].spec.aggr_exprs.len(), 2);
    assert!(aggregates[0].spec.aggr_exprs.iter().all(|expr| expr.filter.is_some()));
    assert_eq!(
        result.plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Filter(_))).count(),
        0,
        "source-adjacent filters represented by reader predicates should move into aggregate filters"
    );
    let source_predicates = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Source(source) => match source.as_ref() {
                SourceNode::LocalParquet(source) => source.reader_predicate.as_ref().map(ToString::to_string),
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(source_predicates.iter().any(|predicate| predicate.contains(" OR ")));
}

#[test]
fn native_optimizer_splits_repeated_scalar_mixed_distinct_branches_into_streaming_aggregates() {
    let result = optimize_query_plan(
        repeated_scalar_mixed_aggregate_materialization_plan(),
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    let split = &result.diagnostics.single_distinct_aggregate_split;
    assert_eq!(split.applied_count, 3, "{split:?}");
    let aggregates = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Aggregate(aggregate) => Some(aggregate),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(aggregates.len(), 6);
    assert!(
        aggregates.iter().flat_map(|aggregate| &aggregate.spec.aggr_exprs).all(|expr| !expr.distinct),
        "each bucket's AVG, COUNT and COUNT(DISTINCT) must merge chunk state: {}",
        result.plan
    );
}

/// With the single-distinct split disabled, each bucket keeps a whole-input
/// distinct count, which shared materialization cannot turn into filtered
/// streaming state.
#[test]
fn native_optimizer_rejects_repeated_scalar_mixed_distinct_branches_without_streaming_support() {
    let plan = repeated_scalar_mixed_aggregate_materialization_plan();
    let options = NativeOptimizerOptions {
        single_distinct_aggregate_split: SingleDistinctAggregateSplitOptions::disabled(),
        ..NativeOptimizerOptions::default()
    };

    let result = optimize_query_plan(
        plan,
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 3);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 0);
    let candidate = &diagnostics.candidates[0];
    assert_eq!(candidate.reuse_count, 3);
    assert!(candidate.group_exprs.is_empty());
    assert!(candidate.aggregate_exprs.iter().any(|expr| expr.contains("fn=avg")));
    assert!(candidate.aggregate_exprs.iter().any(|expr| expr.contains("distinct=true")));
    assert!(!candidate.applied);
    assert_eq!(candidate.filtered_aggregate_count, 9);
    assert_eq!(candidate.filtered_aggregate_memory_shape, "streaming_filtered_state_not_applied");
    assert_eq!(candidate.filtered_aggregate_estimation_input_rows, Some(10_000_000));
    assert!(candidate.filtered_aggregate_estimated_materialization_bytes.unwrap_or(0) > 0);
    assert_eq!(
        candidate.rejected_reason,
        Some(SharedSubplanMaterializationRejectedReason::UnsupportedScalarAggregateShape)
    );
    // Merging the bucket scans would drop their reader predicates and read
    // 512 MiB, above the source-reuse cap, so each bucket keeps its own scan.
    let local_source_reuse = &result.diagnostics.local_parquet_source_reuse;
    assert_eq!(local_source_reuse.considered_count, 1);
    assert_eq!(local_source_reuse.applied_count, 0);
    let source_reuse_candidate = &local_source_reuse.candidates[0];
    assert!(!source_reuse_candidate.applied);
    assert_eq!(
        source_reuse_candidate.rejected_reason,
        Some(LocalParquetSourceReuseRejectedReason::WidenedReadTooLarge)
    );
    assert_eq!(local_parquet_source_count_for_stable_id(&result.plan, "store_sales"), 3);

    let aggregates = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Aggregate(aggregate) => Some(aggregate),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(aggregates.len(), 3);
    assert!(!plan_has_output_name_prefix(&result.plan, "__algeon_native_shared_scalar_"));
}

#[test]
fn native_optimizer_combines_q09_like_scalar_branches_with_different_read_columns() {
    let plan = repeated_q09_like_scalar_materialization_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Changed);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    let candidate = &diagnostics.candidates[0];
    assert_eq!(candidate.reuse_count, 6);
    assert!(candidate.applied);
    assert_eq!(candidate.rejected_reason, None);

    let sources = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Source(source) => match source.as_ref() {
                SourceNode::LocalParquet(source) => Some(source),
                _ => None,
            },
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(sources.len(), 1);
    assert_eq!(
        sources[0].read_columns,
        vec!["ss_quantity".to_string(), "ss_ext_discount_amt".to_string(), "ss_net_paid".to_string(),]
    );

    let aggregates = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Aggregate(aggregate) => Some(aggregate),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(aggregates.len(), 1);
    assert_eq!(aggregates[0].spec.aggr_exprs.len(), 6);
    assert!(aggregates[0].spec.aggr_exprs.iter().all(|expr| expr.filter.is_some()));
    assert_eq!(aggregates[0].spec.aggr_exprs.iter().filter(|expr| expr.function == AggregateFunction::Avg).count(), 4);
}

#[test]
fn native_optimizer_combines_full_q09_like_scalar_branch_shape() {
    let plan = repeated_q09_like_scalar_materialization_plan_with_order_and_bucket_count(
        &[Q09ScalarBranch::Count, Q09ScalarBranch::AvgDiscount, Q09ScalarBranch::AvgNetPaid],
        5,
    );

    let result = optimize_query_plan(
        plan.clone(),
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Changed);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    let candidate = &diagnostics.candidates[0];
    assert_eq!(candidate.reuse_count, 15);
    assert_eq!(candidate.filtered_aggregate_count, 15);
    assert_eq!(candidate.filtered_aggregate_memory_shape, "runtime_budgeted_segmented_state_available");
    assert!(candidate.applied);
    assert_eq!(candidate.rejected_reason, None);

    let aggregate_nodes =
        result.plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Aggregate(_))).collect::<Vec<_>>();
    assert_eq!(aggregate_nodes.len(), 1);
    let PlanNode::Aggregate(aggregate) = &aggregate_nodes[0].kind else {
        unreachable!("aggregate node filter should only keep aggregate nodes");
    };
    assert_eq!(aggregate.spec.aggr_exprs.len(), 15);
    assert_eq!(aggregate.spec.aggr_exprs.iter().filter(|expr| expr.function == AggregateFunction::Count).count(), 5);
    assert_eq!(aggregate.spec.aggr_exprs.iter().filter(|expr| expr.function == AggregateFunction::Avg).count(), 10);
    assert!(aggregate.spec.aggr_exprs.iter().all(|expr| expr.filter.is_some()));
    let aggregate_output_fields = aggregate_nodes[0].output_schema().fields();
    assert_eq!(aggregate_output_fields.len(), aggregate.spec.aggr_exprs.len());
    let avg_output_types = aggregate
        .spec
        .aggr_exprs
        .iter()
        .zip(aggregate_output_fields.iter())
        .filter_map(|(expr, field)| (expr.function == AggregateFunction::Avg).then_some(field.data_type()))
        .collect::<Vec<_>>();
    assert_eq!(avg_output_types.len(), 10);
    assert!(
        avg_output_types.iter().all(|data_type| matches!(data_type, DataType::Decimal128(11, 6))),
        "q09-like AVG outputs should preserve Decimal128 output types:\n{}",
        result.plan
    );
    let mut filters = aggregate
        .spec
        .aggr_exprs
        .iter()
        .filter_map(|expr| expr.filter.as_ref().map(ToString::to_string))
        .collect::<Vec<_>>();
    filters.sort();
    filters.dedup();
    assert_eq!(filters.len(), 5);
}

#[test]
fn native_optimizer_combines_q09_like_scalar_branches_when_projected_count_is_not_representative() {
    let plan = repeated_q09_like_scalar_materialization_plan_with_order(&[
        Q09ScalarBranch::AvgDiscount,
        Q09ScalarBranch::Count,
        Q09ScalarBranch::AvgNetPaid,
    ]);

    let result = optimize_query_plan(
        plan.clone(),
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Changed);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    assert_eq!(diagnostics.candidates[0].reuse_count, 6);

    let aggregates = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Aggregate(aggregate) => Some(aggregate),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(aggregates.len(), 1);
    assert_eq!(aggregates[0].spec.aggr_exprs.len(), 6);
    assert!(
        aggregates[0]
            .spec
            .aggr_exprs
            .iter()
            .filter(|expr| expr.function == AggregateFunction::Count)
            .all(|expr| matches!(&expr.expr, Expr::Literal(value) if !matches!(value, LiteralValue::Null(_)))),
        "projected literal count-star branches should be canonicalized to COUNT(non-null-literal):\n{}",
        result.plan
    );
}

#[test]
fn native_optimizer_combines_projected_literal_count_star_scalar_branches() {
    let plan = repeated_projected_literal_count_star_scalar_materialization_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Changed);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    let candidate = &diagnostics.candidates[0];
    assert_eq!(candidate.reuse_count, 2);
    assert!(candidate.applied);
    assert_eq!(candidate.rejected_reason, None);
    assert_eq!(candidate.filtered_aggregate_count, 2);
    assert_eq!(candidate.filtered_aggregate_memory_shape, "runtime_budgeted_segmented_state_available");
    assert_eq!(candidate.filtered_aggregate_estimation_input_rows, Some(10_000_000));
    assert!(candidate.filtered_aggregate_estimated_materialization_bytes.unwrap_or(0) > 0);
    assert_eq!(candidate.filtered_aggregate_memory_budget_bytes, None);
    assert_eq!(candidate.filtered_aggregate_memory_threshold_bytes, None);

    let aggregates = result
        .plan
        .nodes()
        .iter()
        .filter_map(|node| match &node.kind {
            PlanNode::Aggregate(aggregate) => Some(aggregate),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(aggregates.len(), 1);
    assert_eq!(aggregates[0].spec.aggr_exprs.len(), 2);
    assert!(aggregates[0].spec.aggr_exprs.iter().all(|expr| expr.filter.is_some()));
    assert!(plan_has_output_name_prefix(&result.plan, "__algeon_native_shared_scalar_"));
}

fn native_optimizer_does_not_combine_scalar_branches_with_different_projection_local_filter_semantics() {
    let plan = repeated_scalar_count_with_different_projected_filter_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 0);
    assert_eq!(diagnostics.applied_count, 0);
}

#[test]
fn t_shared_subplan_rejects_cases() {
    run_named_cases(&[
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_does_not_combine_scalar_branches_with_different_projection_local_filter_semantics",
            native_optimizer_does_not_combine_scalar_branches_with_different_projection_local_filter_semantics,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_does_not_combine_scalar_branches_with_different_local_filters",
            native_optimizer_does_not_combine_scalar_branches_with_different_local_filters,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_does_not_combine_grouped_branches_with_different_local_filters",
            native_optimizer_does_not_combine_grouped_branches_with_different_local_filters,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_does_not_combine_grouped_branches_over_differently_ordered_limits",
            native_optimizer_does_not_combine_grouped_branches_over_differently_ordered_limits,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_does_not_combine_grouped_order_sensitive_branches_over_different_sorts",
            native_optimizer_does_not_combine_grouped_order_sensitive_branches_over_different_sorts,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_does_not_combine_grouped_branches_reading_different_join_sides",
            native_optimizer_does_not_combine_grouped_branches_reading_different_join_sides,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_rejects_grouped_materialization_when_source_predicate_collides_with_aggregate_alias",
            native_optimizer_rejects_grouped_materialization_when_source_predicate_collides_with_aggregate_alias,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_rejects_grouped_materialization_when_predicate_column_has_different_group_lineage",
            native_optimizer_rejects_grouped_materialization_when_predicate_column_has_different_group_lineage,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_rejects_grouped_materialization_when_predicate_column_is_null_supplied_by_outer_join",
            native_optimizer_rejects_grouped_materialization_when_predicate_column_is_null_supplied_by_outer_join,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_rejects_grouped_materialization_when_predicate_is_read_below_a_limit",
            native_optimizer_rejects_grouped_materialization_when_predicate_is_read_below_a_limit,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_rejects_grouped_materialization_with_duplicate_source_occurrences",
            native_optimizer_rejects_grouped_materialization_with_duplicate_source_occurrences,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_rejects_grouped_materialization_with_reused_source_node_occurrences",
            native_optimizer_rejects_grouped_materialization_with_reused_source_node_occurrences,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_rejects_scalar_materialization_with_conflicting_source_refs",
            native_optimizer_rejects_scalar_materialization_with_conflicting_source_refs,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_does_not_combine_scalar_branches_with_limit_below_aggregate",
            native_optimizer_does_not_combine_scalar_branches_with_limit_below_aggregate,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_rejects_scalar_materialization_with_duplicate_join_input_column_names",
            native_optimizer_rejects_scalar_materialization_with_duplicate_join_input_column_names,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_does_not_combine_scalar_branches_with_duplicate_rowset_join_inputs",
            native_optimizer_does_not_combine_scalar_branches_with_duplicate_rowset_join_inputs,
        ),
        (
            "optimizer_contracts::shared_subplan_materialization::native_optimizer_rejects_scalar_materialization_with_reused_source_node_join_inputs",
            native_optimizer_rejects_scalar_materialization_with_reused_source_node_join_inputs,
        ),
    ]);
}

fn native_optimizer_does_not_combine_scalar_branches_with_different_local_filters() {
    let plan = repeated_scalar_count_with_different_local_filter_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 0);
    assert_eq!(diagnostics.applied_count, 0);
}

/// One branch filters the shared source above the reader and the other does
/// not; one aggregate image cannot answer both.
fn native_optimizer_does_not_combine_grouped_branches_with_different_local_filters() {
    let plan = repeated_grouped_count_with_and_without_local_filter_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 0);
    assert_eq!(diagnostics.applied_count, 0);
}

/// `ORDER BY a LIMIT 10` and `ORDER BY a DESC LIMIT 10` keep different rows,
/// so the sort below a limit is part of what the aggregate groups.
fn native_optimizer_does_not_combine_grouped_branches_over_differently_ordered_limits() {
    assert_grouped_branches_stay_apart(repeated_grouped_count_over_ordered_limits_plan());
}

/// Both branches emit a join column named `x`, one from the left input and one
/// from the right; grouping by `x` groups different values.
fn native_optimizer_does_not_combine_grouped_branches_reading_different_join_sides() {
    assert_grouped_branches_stay_apart(repeated_grouped_count_over_join_sides_plan());
}

/// A sort directly below an aggregate decides the result of a function that
/// reads the row order.
fn native_optimizer_does_not_combine_grouped_order_sensitive_branches_over_different_sorts() {
    for function in [AggregateFunction::FirstValue, AggregateFunction::ArrayAgg] {
        assert_grouped_branches_stay_apart(repeated_grouped_aggregate_over_sorts_plan(function));
    }
}

fn assert_grouped_branches_stay_apart(plan: QueryPlan) {
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.candidate_count, 0);
    assert_eq!(diagnostics.applied_count, 0);
}

/// Branches that join the same sources on the same keys but prune columns at
/// different points and order the join output from different sides group the
/// same rows, as TPC-DS q27's rollup branches do.
#[test]
fn native_optimizer_combines_grouped_join_branches_that_differ_only_in_column_pruning() {
    let plan = repeated_grouped_join_aggregate_with_different_column_pruning_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan,
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    assert_eq!(result.plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Aggregate(_))).count(), 1);
}

/// DataFusion inlines a CTE once per reference and numbers each copy's common
/// subexpressions on its own, so the two seed copies of MerRec's audience
/// funnel name one `event_type` comparison `__common_expr_3` and
/// `__common_expr_5`. The names stay inside each copy, so the copies become one
/// aggregate over a clone of their join. Nothing outside that aggregate reads
/// the clone, so it becomes one resident producer while the original join
/// still feeds the viewer aggregate, and a seed copy in a vector-input unit
/// reads the same producer.
#[test]
fn native_optimizer_combines_grouped_join_branches_that_differ_only_in_intermediate_projection_names() {
    let (plan, seeds) = funnel_seed_copies_plan(["__common_expr_3", "__common_expr_5"]);
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan,
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    assert_eq!(diagnostics.candidates[0].aggregate_node_ids, seeds);
    let [producer] = result.shared_resident_producers.as_slice() else {
        panic!("the combined seed aggregate is one producer: {:?}", result.diagnostics.shared_resident_extraction)
    };
    assert!(matches!(producer.plan.root_node().kind, PlanNode::Aggregate(_)));
    assert_eq!(
        result.plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Aggregate(_))).count(),
        1,
        "the viewer aggregate stays in the consumer over the original join:\n{}",
        result.plan
    );

    let mut unit = QueryPlanBuilder::new();
    let join = funnel_events_join(&mut unit);
    let seed = funnel_seed_copy(&mut unit, join, "__common_expr_6");
    let unit = unit.finish_gpu_resident(seed).unwrap();
    let shared = extract_shared_resident_fragments(vec![result.plan, producer.plan.clone(), unit]).unwrap();
    let [producer] = shared.producers.as_slice() else {
        panic!("one producer across the units: {:?}", shared.diagnostics)
    };
    assert_eq!(producer.consumer_fragments, [1, 2]);
}

fn native_optimizer_rejects_grouped_materialization_when_source_predicate_collides_with_aggregate_alias() {
    let plan = repeated_grouped_aggregate_predicate_alias_collision_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 0);
    assert_eq!(
        diagnostics.candidates[0].rejected_reason,
        Some(SharedSubplanMaterializationRejectedReason::PredicateNotPostAggregateFilterable)
    );
}

fn native_optimizer_rejects_grouped_materialization_when_predicate_column_has_different_group_lineage() {
    let plan = repeated_grouped_aggregate_predicate_group_name_lineage_collision_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 0);
    assert_eq!(
        diagnostics.candidates[0].rejected_reason,
        Some(SharedSubplanMaterializationRejectedReason::PredicateNotPostAggregateFilterable)
    );
}

/// A reader predicate on the null-supplying input of an outer join also
/// decides which preserved rows are padded with nulls, so re-applying it to
/// the shared aggregate would drop the NULL group that each branch keeps.
fn native_optimizer_rejects_grouped_materialization_when_predicate_column_is_null_supplied_by_outer_join() {
    for (join_type, predicate_side) in [(JoinType::Left, JoinSide::Right), (JoinType::Full, JoinSide::Left)] {
        let case = format!("{join_type} join, predicate on {predicate_side}");
        let plan = repeated_grouped_sum_over_join_with_side_predicate_plan(join_type, predicate_side);
        let options = NativeOptimizerOptions {
            shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
            ..NativeOptimizerOptions::disabled()
        };

        let result = optimize_query_plan(
            plan.clone(),
            &options,
            rapids_analysis_context(PlanningPolicy::default()),
            local_dimension_pruning_resolver(),
        )
        .unwrap();

        assert_eq!(result.plan, plan, "{case}");
        let diagnostics = &result.diagnostics.shared_subplan_materialization;
        assert_eq!(diagnostics.candidate_count, 1, "{case}");
        assert_eq!(diagnostics.applied_count, 0, "{case}");
        assert_eq!(
            diagnostics.candidates[0].rejected_reason,
            Some(SharedSubplanMaterializationRejectedReason::PredicateNotPostAggregateFilterable),
            "{case}"
        );
    }
}

/// `LIMIT 10` over rows with `g = 1` keeps ten such rows; a limit over the
/// widened `g = 1 OR g = 2` rows filtered to `g = 1` afterwards may keep fewer.
fn native_optimizer_rejects_grouped_materialization_when_predicate_is_read_below_a_limit() {
    let plan = repeated_grouped_count_over_limited_predicate_sources_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 0);
    assert_eq!(
        diagnostics.candidates[0].rejected_reason,
        Some(SharedSubplanMaterializationRejectedReason::PredicateNotPostAggregateFilterable)
    );
}

/// The same branches combine when the predicate input's rows reach the join
/// output unchanged: either input of an inner join, or the preserved input of
/// a left join.
#[test]
fn native_optimizer_combines_grouped_join_branches_with_predicate_on_preserved_input() {
    for (join_type, predicate_side) in [(JoinType::Inner, JoinSide::Right), (JoinType::Left, JoinSide::Left)] {
        let case = format!("{join_type} join, predicate on {predicate_side}");
        let plan = repeated_grouped_sum_over_join_with_side_predicate_plan(join_type, predicate_side);
        let options = NativeOptimizerOptions {
            shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
            ..NativeOptimizerOptions::disabled()
        };

        let result = optimize_query_plan(
            plan,
            &options,
            rapids_analysis_context(PlanningPolicy::default()),
            local_dimension_pruning_resolver(),
        )
        .unwrap();

        let diagnostics = &result.diagnostics.shared_subplan_materialization;
        assert_eq!(diagnostics.applied_count, 1, "{case}");
        assert_eq!(
            result.plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Aggregate(_))).count(),
            1,
            "{case}"
        );
    }
}

#[test]
fn native_optimizer_rejects_grouped_materialization_whose_widened_sources_pair_rows_that_can_fail() {
    // Members read `wa[ak = 1] JOIN wb[bk = 1]` and `wa[ak = 2] JOIN wb[bk = 2]`.
    // The shared aggregate reads `wa[ak IN (1, 2)] JOIN wb[bk IN (1, 2)]`, which
    // also pairs `ak = 1` with `bk = 2`, rows on which `x / y` is evaluated by
    // no member.
    let materialize = |measure: BinaryOp, widened_right: bool| {
        let plan = repeated_grouped_measure_over_filtered_join_plan(measure, widened_right);
        let options = NativeOptimizerOptions {
            shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
            ..NativeOptimizerOptions::disabled()
        };
        let result = optimize_query_plan(
            plan,
            &options,
            rapids_analysis_context(PlanningPolicy::default()),
            local_dimension_pruning_resolver(),
        )
        .unwrap();
        let aggregates = result.plan.nodes().iter().filter(|node| matches!(node.kind, PlanNode::Aggregate(_))).count();
        let [candidate] = result.diagnostics.shared_subplan_materialization.candidates.as_slice() else {
            panic!("one grouped family: {:?}", result.diagnostics.shared_subplan_materialization);
        };
        (candidate.applied, candidate.rejected_reason, aggregates)
    };

    assert_eq!(
        materialize(BinaryOp::Divide, true),
        (false, Some(SharedSubplanMaterializationRejectedReason::WidenedRowsCanFail), 2)
    );
    assert_eq!(materialize(BinaryOp::Multiply, true), (true, None, 1), "a product cannot fail on the added pairs");
    assert_eq!(
        materialize(BinaryOp::Divide, false),
        (true, None, 1),
        "with one widened source every pair the shared aggregate reads is one some member reads"
    );
}

#[test]
fn native_optimizer_rejects_scalar_materialization_whose_subplan_can_fail() {
    // The shared scalar aggregate evaluates the representative's subplan on
    // the union of the members' selections. With two widened sources the
    // filter's `x / y` runs on pairs no member reads, such as bucket 1 sales
    // at hour 9. The scalar family key does not compare every member's
    // projections, so a subplan that can fail is refused with one widened
    // source as well.
    let materialize = |measure: BinaryOp, widened_sales: bool| {
        let result = optimize_query_plan(
            repeated_scalar_measure_over_filtered_join_plan(measure, widened_sales),
            &NativeOptimizerOptions::default(),
            rapids_analysis_context(PlanningPolicy::default()),
            local_dimension_pruning_resolver(),
        )
        .unwrap();
        let [candidate] = result.diagnostics.shared_subplan_materialization.candidates.as_slice() else {
            panic!("one scalar family: {:?}", result.diagnostics.shared_subplan_materialization);
        };
        (candidate.applied, candidate.rejected_reason)
    };

    assert_eq!(
        materialize(BinaryOp::Divide, true),
        (false, Some(SharedSubplanMaterializationRejectedReason::WidenedRowsCanFail))
    );
    assert_eq!(materialize(BinaryOp::Multiply, true), (true, None), "a product cannot fail on the added pairs");
    assert_eq!(
        materialize(BinaryOp::Divide, false),
        (false, Some(SharedSubplanMaterializationRejectedReason::WidenedRowsCanFail))
    );
}

fn native_optimizer_rejects_grouped_materialization_with_duplicate_source_occurrences() {
    let plan = repeated_grouped_aggregate_self_join_duplicate_source_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 0);
    assert_eq!(
        diagnostics.candidates[0].rejected_reason,
        Some(SharedSubplanMaterializationRejectedReason::PredicateColumnPropagationUnsupported)
    );
}

fn native_optimizer_rejects_grouped_materialization_with_reused_source_node_occurrences() {
    let plan = repeated_grouped_aggregate_reused_source_node_self_join_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 0);
    assert_eq!(
        diagnostics.candidates[0].rejected_reason,
        Some(SharedSubplanMaterializationRejectedReason::PredicateColumnPropagationUnsupported)
    );
}

fn native_optimizer_rejects_scalar_materialization_with_conflicting_source_refs() {
    let plan = repeated_scalar_avg_with_conflicting_source_refs_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 0);
    let candidate = &diagnostics.candidates[0];
    assert_eq!(
        candidate.rejected_reason,
        Some(SharedSubplanMaterializationRejectedReason::PredicateColumnPropagationUnsupported)
    );
}

fn native_optimizer_does_not_combine_scalar_branches_with_limit_below_aggregate() {
    let plan = repeated_scalar_count_with_limit_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    assert_eq!(result.diagnostics.shared_subplan_materialization.considered_count, 0);
}

fn native_optimizer_rejects_scalar_materialization_with_duplicate_join_input_column_names() {
    let plan = repeated_scalar_join_count_with_duplicate_input_names_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 0);
    assert_eq!(
        diagnostics.candidates[0].rejected_reason,
        Some(SharedSubplanMaterializationRejectedReason::PredicateColumnPropagationUnsupported)
    );
}

fn native_optimizer_does_not_combine_scalar_branches_with_duplicate_rowset_join_inputs() {
    let plan = repeated_scalar_self_join_count_with_duplicate_rowset_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 0);
    assert_eq!(diagnostics.applied_count, 0);
}

fn native_optimizer_rejects_scalar_materialization_with_reused_source_node_join_inputs() {
    let plan = repeated_scalar_self_join_count_with_reused_source_node_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::default(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 0);
    assert_eq!(
        diagnostics.candidates[0].rejected_reason,
        Some(SharedSubplanMaterializationRejectedReason::PredicateColumnPropagationUnsupported)
    );
}

#[test]
fn native_optimizer_derives_scalar_sum_from_grouped_sum_with_permuted_source_files() {
    let plan = grouped_and_scalar_sum_over_permuted_source_files_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_ne!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Changed);
    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    // Scalar derivation considers the family once, and the later family pass
    // considers the grouped aggregate that remains.
    assert_eq!(diagnostics.considered_count, 2);
    assert_eq!(diagnostics.candidate_count, 1);
    assert_eq!(diagnostics.applied_count, 1);
    let candidate = &diagnostics.candidates[0];
    assert_eq!(candidate.reuse_count, 2);
    assert_eq!(candidate.aggregate_node_ids.len(), 2);
    assert!(candidate.applied);

    let scalar_aggregate_node = result
        .plan
        .nodes()
        .iter()
        .find(|node| matches!(&node.kind, PlanNode::Aggregate(aggregate) if aggregate.spec.group_exprs.is_empty()))
        .expect("optimized plan should retain a scalar aggregate");
    let PlanNode::Aggregate(scalar_aggregate) = &scalar_aggregate_node.kind else {
        unreachable!("matched above");
    };
    let grouped_aggregate_node = result.plan.node(scalar_aggregate.input).expect("scalar aggregate input should exist");
    assert!(
        matches!(&grouped_aggregate_node.kind, PlanNode::Aggregate(aggregate) if !aggregate.spec.group_exprs.is_empty()),
        "scalar aggregate should derive from grouped aggregate output:\n{}",
        result.plan
    );
}

/// Two scans of one file whose tables delete the same number of different
/// rows have different sums, so neither aggregate answers from the other.
/// Scans that delete the same rows still share.
#[test]
fn shared_aggregates_tell_scans_apart_by_their_deleted_rows() {
    let deleted = |rows: std::ops::Range<u64>| Some(ExcludedRows::from_ranges([rows]).unwrap());
    for (grouped, scalar, shares) in [(deleted(2..3), deleted(7..8), false), (deleted(2..3), deleted(2..3), true)] {
        let plan = grouped_and_scalar_sum_plan(
            two_file_source_with(["a", "b"], &grouped),
            two_file_source_with(["a", "b"], &scalar),
        );
        let result = optimize_query_plan(
            plan.clone(),
            &NativeOptimizerOptions::default(),
            rapids_analysis_context(PlanningPolicy::default()),
            local_dimension_pruning_resolver(),
        )
        .unwrap();
        let diagnostics = &result.diagnostics.shared_subplan_materialization;
        assert_eq!(diagnostics.applied_count, usize::from(shares), "{}", result.plan);
        assert_eq!(result.plan != plan, shares, "{}", result.plan);
    }
}

/// A count read from row-group metadata subtracts each group's deleted rows
/// from its footer row count. Two such counts of one file with different
/// deletes are different rowsets and form no shared family.
#[test]
fn shared_scalar_counts_tell_metadata_counts_apart_by_their_row_counts() {
    let mut builder = QueryPlanBuilder::new();
    let count_schema = schema(&["count"]);
    let counts = [10, 9]
        .map(|rows| {
            let source = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::zero_column_count(vec![
                LocalParquetFile::new("/tmp/deleted.parquet")
                    .with_stable_id("deleted")
                    .with_file_size_bytes(1024)
                    .with_row_groups(vec![0])
                    .with_row_group_rows(vec![rows]),
            ])));
            builder
                .add_aggregate(
                    source,
                    AggregateSpec::new(
                        Vec::new(),
                        vec![AggregateExpr::new(
                            AggregateFunction::Count,
                            Expr::literal(LiteralValue::Int64(1)),
                            "count",
                        )],
                    ),
                    Arc::clone(&count_schema),
                )
                .unwrap()
        })
        .to_vec();
    let union = builder.add_union(counts, count_schema).unwrap();
    let plan = builder.finish_gpu_resident(union).unwrap();

    let result = optimize_query_plan(
        plan,
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.candidate_count, 0, "{diagnostics:#?}");
}

#[test]
fn disabled_shared_subplan_materialization_does_not_derive_scalar_sum_from_grouped_sum() {
    let plan = grouped_and_scalar_sum_over_permuted_source_files_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::disabled(),
        ..NativeOptimizerOptions::disabled()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    assert!(result.diagnostics.shared_subplan_materialization.is_empty());
}

#[test]
fn disabled_shared_subplan_materialization_emits_no_diagnostics() {
    let plan = repeated_grouped_aggregate_materialization_plan();
    let options = NativeOptimizerOptions {
        shared_subplan_materialization: SharedSubplanMaterializationOptions::disabled(),
        ..options_before_placement()
    };

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    assert!(result.diagnostics.shared_subplan_materialization.is_empty());
}

fn repeated_grouped_aggregate_materialization_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema = schema(&["county", "quarter", "year", "store_sales"]);
    let mut aggregates = Vec::new();
    for quarter in 1..=3 {
        let source = builder.add_source(estimated_sales_source_with_quarter_predicate(quarter, 512 * 1024 * 1024));
        let aggregate = builder
            .add_aggregate(
                source,
                AggregateSpec::new(
                    vec![Expr::column("county"), Expr::column("quarter"), Expr::column("year")],
                    vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
                ),
                Arc::clone(&aggregate_schema),
            )
            .unwrap();
        aggregates.push(aggregate);
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

/// Two shared grouped-aggregate families, one per file, read in `files` order.
fn two_grouped_aggregate_families_plan(files: [&str; 2]) -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema = schema(&["county", "store_sales"]);
    let mut aggregates = Vec::new();
    for file in files {
        for quarter in 1..=2 {
            let source = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
                file,
                file,
                &["county", "quarter", "sales"],
                512 * 1024 * 1024,
                10_000_000,
                Expr::binary(Expr::column("quarter"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(quarter))),
            ));
            aggregates.push(
                builder
                    .add_aggregate(
                        source,
                        AggregateSpec::new(
                            vec![Expr::column("county")],
                            vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
                        ),
                        Arc::clone(&aggregate_schema),
                    )
                    .unwrap(),
            );
        }
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_aliased_grouped_aggregate_materialization_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema = schema(&["county_name", "store_sales"]);
    let source = builder.add_source(estimated_local_source_with_stable_id(
        "store_sales_alias",
        "store_sales_alias",
        &["county", "sales"],
        512 * 1024 * 1024,
        10_000_000,
    ));
    let aggregate = builder
        .add_aggregate(
            source,
            AggregateSpec::new(
                vec![Expr::column("county").alias("county_name")],
                vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
            ),
            Arc::clone(&aggregate_schema),
        )
        .unwrap();
    let sorted =
        builder.add_sort(source, SortSpec::new(vec![SortExpr::new(Expr::column("county"), false, false)])).unwrap();
    let sorted_aggregate = builder
        .add_aggregate(
            sorted,
            AggregateSpec::new(
                vec![Expr::column("county").alias("county_name")],
                vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
            ),
            Arc::clone(&aggregate_schema),
        )
        .unwrap();
    let aggregates = vec![aggregate, sorted_aggregate];
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_grouped_aggregate_materialization_with_projected_argument_aliases_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema = Arc::new(Schema::new(vec![
        Field::new("county", DataType::Int32, false),
        Field::new("quarter", DataType::Int32, false),
        Field::new("year", DataType::Int32, false),
        Field::new("store_sales", DataType::Float64, true),
    ]));
    let mut aggregates = Vec::new();
    for quarter in 1..=2 {
        let source = builder
            .add_source(estimated_sales_source_with_common_sales_and_quarter_predicate(quarter, 512 * 1024 * 1024));
        let projected_sales = format!("__common_expr_{quarter}");
        let projection = builder
            .add_projection(
                source,
                vec![
                    ProjectionOutput::new(Expr::column("county"), Field::new("county", DataType::Int32, false)),
                    ProjectionOutput::new(Expr::column("quarter"), Field::new("quarter", DataType::Int32, false)),
                    ProjectionOutput::new(Expr::column("year"), Field::new("year", DataType::Int32, false)),
                    ProjectionOutput::new(
                        Expr::Cast { expr: Box::new(Expr::column("sales")), target_type: DataType::Float64 }
                            .alias(projected_sales.clone()),
                        Field::new(projected_sales.as_str(), DataType::Float64, true),
                    ),
                ],
            )
            .unwrap();
        let aggregate = builder
            .add_aggregate(
                projection,
                AggregateSpec::new(
                    vec![Expr::column("county"), Expr::column("quarter"), Expr::column("year")],
                    vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column(projected_sales), "store_sales")],
                ),
                Arc::clone(&aggregate_schema),
            )
            .unwrap();
        aggregates.push(aggregate);
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_grouped_projected_alias_materialization_with_local_filters_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema = Arc::new(Schema::new(vec![
        Field::new("county", DataType::Int32, false),
        Field::new("quarter", DataType::Int32, false),
        Field::new("year", DataType::Int32, false),
        Field::new("store_sales", DataType::Float64, true),
    ]));
    let mut aggregates = Vec::new();
    for quarter in 1..=2 {
        let source = builder.add_source(estimated_sales_source_without_reader_predicate(512 * 1024 * 1024));
        let filtered = builder
            .add_filter(
                source,
                Expr::binary(Expr::column("quarter"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(quarter))),
            )
            .unwrap();
        let projected_sales = format!("__common_expr_{quarter}");
        let projection = builder
            .add_projection(
                filtered,
                vec![
                    ProjectionOutput::new(Expr::column("county"), Field::new("county", DataType::Int32, false)),
                    ProjectionOutput::new(Expr::column("quarter"), Field::new("quarter", DataType::Int32, false)),
                    ProjectionOutput::new(Expr::column("year"), Field::new("year", DataType::Int32, false)),
                    ProjectionOutput::new(
                        Expr::Cast { expr: Box::new(Expr::column("sales")), target_type: DataType::Float64 }
                            .alias(projected_sales.clone()),
                        Field::new(projected_sales.as_str(), DataType::Float64, true),
                    ),
                ],
            )
            .unwrap();
        let aggregate = builder
            .add_aggregate(
                projection,
                AggregateSpec::new(
                    vec![Expr::column("county"), Expr::column("quarter"), Expr::column("year")],
                    vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column(projected_sales), "store_sales")],
                ),
                Arc::clone(&aggregate_schema),
            )
            .unwrap();
        aggregates.push(aggregate);
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn estimated_sales_source_with_common_sales_and_quarter_predicate(quarter: i32, bytes: u64) -> SourceNode {
    let source_schema = schema(&["county", "quarter", "year", "sales"]);
    let file = LocalParquetFile::new("/tmp/store_sales.parquet")
        .with_stable_id("store_sales")
        .with_projected_row_group_bytes(vec![bytes], vec![bytes])
        .with_row_group_rows(vec![10_000_000]);
    let common = Expr::binary(Expr::column("sales"), BinaryOp::Gt, Expr::literal(LiteralValue::Int32(0)));
    let varying = Expr::binary(Expr::column("quarter"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(quarter)));
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(
            vec![file],
            source_schema,
            vec!["county".to_string(), "quarter".to_string(), "year".to_string(), "sales".to_string()],
        )
        .with_reader_predicate(Expr::binary(common, BinaryOp::And, varying)),
    )
}

fn estimated_sales_source_without_reader_predicate(bytes: u64) -> SourceNode {
    let source_schema = schema(&["county", "quarter", "year", "sales"]);
    let file = LocalParquetFile::new("/tmp/store_sales.parquet")
        .with_stable_id("store_sales")
        .with_projected_row_group_bytes(vec![bytes], vec![bytes])
        .with_row_group_rows(vec![10_000_000]);
    SourceNode::LocalParquet(LocalParquetSource::from_files(
        vec![file],
        source_schema,
        vec!["county".to_string(), "quarter".to_string(), "year".to_string(), "sales".to_string()],
    ))
}

fn repeated_grouped_count_with_and_without_local_filter_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema =
        Arc::new(Schema::new(vec![Field::new("g", DataType::Int32, false), Field::new("n", DataType::Int64, true)]));
    let mut aggregates = Vec::new();
    for filtered in [true, false] {
        let source = builder.add_source(estimated_local_source_with_stable_id(
            "labels",
            "labels",
            &["g", "label"],
            512 * 1024 * 1024,
            10_000_000,
        ));
        let input = if filtered {
            builder.add_filter(source, Expr::is_not_null(Expr::column("label"))).unwrap()
        } else {
            source
        };
        let aggregate = builder
            .add_aggregate(
                input,
                AggregateSpec::new(
                    vec![Expr::column("g")],
                    vec![AggregateExpr::new(AggregateFunction::Count, Expr::literal(LiteralValue::Int64(1)), "n")],
                ),
                Arc::clone(&aggregate_schema),
            )
            .unwrap();
        aggregates.push(aggregate);
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_grouped_aggregate_over_sorts_plan(function: AggregateFunction) -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let output_type = match function {
        AggregateFunction::ArrayAgg => DataType::new_list(DataType::Int32, true),
        _ => DataType::Int32,
    };
    let aggregate_schema =
        Arc::new(Schema::new(vec![Field::new("g", DataType::Int32, false), Field::new("picked", output_type, true)]));
    let mut aggregates = Vec::new();
    for descending in [false, true] {
        let source = builder.add_source(estimated_local_source_with_stable_id(
            "ranked",
            "ranked",
            &["g", "a"],
            512 * 1024 * 1024,
            10_000_000,
        ));
        let sorted =
            builder.add_sort(source, SortSpec::new(vec![SortExpr::new(Expr::column("a"), descending, false)])).unwrap();
        let spec = AggregateSpec::new(
            vec![Expr::column("g")],
            vec![AggregateExpr::new(function, Expr::column("a"), "picked")],
        );
        aggregates.push(builder.add_aggregate(sorted, spec, Arc::clone(&aggregate_schema)).unwrap());
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_grouped_count_over_ordered_limits_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema = schema(&["g", "n"]);
    let mut aggregates = Vec::new();
    for descending in [false, true] {
        let source = builder.add_source(estimated_local_source_with_stable_id(
            "ranked",
            "ranked",
            &["g", "a"],
            512 * 1024 * 1024,
            10_000_000,
        ));
        let sorted =
            builder.add_sort(source, SortSpec::new(vec![SortExpr::new(Expr::column("a"), descending, false)])).unwrap();
        let limited = builder.add_limit(sorted, LimitSpec::fetch(10)).unwrap();
        aggregates.push(
            builder
                .add_aggregate(
                    limited,
                    AggregateSpec::new(
                        vec![Expr::column("g")],
                        vec![AggregateExpr::new(AggregateFunction::Count, Expr::literal(LiteralValue::Int64(1)), "n")],
                    ),
                    Arc::clone(&aggregate_schema),
                )
                .unwrap(),
        );
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_grouped_count_over_join_sides_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema = schema(&["x", "n"]);
    let mut aggregates = Vec::new();
    for side in [JoinSide::Left, JoinSide::Right] {
        let left = builder.add_source(estimated_local_source_with_stable_id(
            "join_left",
            "join_left",
            &["k", "x"],
            512 * 1024 * 1024,
            10_000_000,
        ));
        let right = builder.add_source(estimated_local_source_with_stable_id(
            "join_right",
            "join_right",
            &["k", "x"],
            512 * 1024 * 1024,
            10_000_000,
        ));
        let index = usize::from(side == JoinSide::Right);
        let joined = builder
            .add_join(
                left,
                right,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(ColumnRef::input(0, "k", "k"), ColumnRef::input(1, "k", "k"))],
                )
                .with_output_projection(vec![JoinOutputColumn::new(
                    side,
                    ColumnRef::input(index, "x", "x"),
                    "x",
                )]),
                schema(&["x"]),
            )
            .unwrap();
        aggregates.push(
            builder
                .add_aggregate(
                    joined,
                    AggregateSpec::new(
                        vec![Expr::column("x")],
                        vec![AggregateExpr::new(AggregateFunction::Count, Expr::literal(LiteralValue::Int64(1)), "n")],
                    ),
                    Arc::clone(&aggregate_schema),
                )
                .unwrap(),
        );
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_grouped_join_aggregate_with_different_column_pruning_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema = schema(&["customer_id", "store_sales"]);
    let mut aggregates = Vec::new();
    for prune_after_join in [true, false] {
        let fact = builder.add_source(estimated_local_source_with_stable_id(
            "customer_sales",
            "customer_sales",
            &["customer_id", "dim_key", "sales"],
            512 * 1024 * 1024,
            10_000_000,
        ));
        let dimension = builder.add_source(estimated_local_source_with_stable_id(
            "customer_dim",
            "customer_dim",
            &["dim_key"],
            1024 * 1024,
            10_000,
        ));
        let mut output_projection = vec![
            JoinOutputColumn::left(ColumnRef::input(0, "customer_id", "customer_id"), "customer_id"),
            JoinOutputColumn::left(ColumnRef::input(0, "sales", "sales"), "sales"),
        ];
        let mut order_side = JoinSide::Right;
        if prune_after_join {
            output_projection.push(JoinOutputColumn::left(ColumnRef::input(0, "dim_key", "dim_key"), "dim_key"));
            order_side = JoinSide::Left;
        }
        let join_schema =
            schema(&output_projection.iter().map(|output| output.output_name.as_str()).collect::<Vec<_>>());
        let joined = builder
            .add_join(
                fact,
                dimension,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(
                        ColumnRef::input(0, "dim_key", "dim_key"),
                        ColumnRef::input(1, "dim_key", "dim_key"),
                    )],
                )
                .with_output_projection(output_projection)
                .with_datafusion_order_preserved_side(order_side),
                join_schema,
            )
            .unwrap();
        let input = if prune_after_join {
            builder
                .add_projection(
                    joined,
                    ["customer_id", "sales"]
                        .into_iter()
                        .map(|name| {
                            ProjectionOutput::new(
                                Expr::column(name).alias(name),
                                Field::new(name, DataType::Int32, false),
                            )
                        })
                        .collect(),
                )
                .unwrap()
        } else {
            joined
        };
        aggregates.push(
            builder
                .add_aggregate(
                    input,
                    AggregateSpec::new(
                        vec![Expr::column("customer_id")],
                        vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
                    ),
                    Arc::clone(&aggregate_schema),
                )
                .unwrap(),
        );
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

/// `items` filtered to one brand, joined with `events` on `item_id`, as the
/// MerRec audience funnel's `pokemon` CTE reads them.
fn funnel_events_join(builder: &mut QueryPlanBuilder) -> NodeId {
    let items = builder.add_source(estimated_local_source_with_stable_id(
        "funnel_items",
        "funnel_items",
        &["item_id", "brand_id"],
        1024 * 1024,
        10_000,
    ));
    let brand = builder
        .add_filter(items, Expr::binary(Expr::column("brand_id"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(7))))
        .unwrap();
    let item_ids = builder
        .add_projection(
            brand,
            vec![ProjectionOutput::new(Expr::column("item_id"), Field::new("item_id", DataType::Int32, false))],
        )
        .unwrap();
    let events = builder.add_source(estimated_local_source_with_stable_id(
        "funnel_events",
        "funnel_events",
        &["event_time", "user_id", "item_id", "event_type"],
        512 * 1024 * 1024,
        10_000_000,
    ));
    builder
        .add_join(
            item_ids,
            events,
            JoinSpec::new(
                JoinType::Inner,
                vec![JoinKey::new(
                    ColumnRef::input(0, "item_id", "item_id"),
                    ColumnRef::input(1, "item_id", "item_id"),
                )],
            )
            .with_build_side(JoinSide::Left)
            .with_output_projection(
                ["event_type", "event_time", "user_id"]
                    .into_iter()
                    .map(|name| JoinOutputColumn::right(ColumnRef::input(1, name, name), name))
                    .collect(),
            ),
            schema(&["event_type", "event_time", "user_id"]),
        )
        .unwrap()
}

/// `MAX(CASE WHEN event_type = 4 AND event_time >= 10 AND event_time < 20
/// THEN 1 ELSE 0 END) AS seed GROUP BY user_id` over `join`, with the
/// `event_type` comparison computed by a first projection under the name
/// `common` that a second projection reads, as DataFusion plans the funnel's
/// seed column.
fn funnel_seed_copy(builder: &mut QueryPlanBuilder, join: NodeId, common: &str) -> NodeId {
    let named = builder
        .add_projection(
            join,
            vec![
                ProjectionOutput::new(
                    Expr::binary(Expr::column("event_type"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(4)))
                        .alias(common),
                    Field::new(common, DataType::Boolean, false),
                ),
                ProjectionOutput::new(Expr::column("event_time"), Field::new("event_time", DataType::Int32, false)),
                ProjectionOutput::new(Expr::column("user_id"), Field::new("user_id", DataType::Int32, false)),
            ],
        )
        .unwrap();
    let in_window = Expr::binary(
        Expr::binary(
            Expr::column(common),
            BinaryOp::And,
            Expr::binary(Expr::column("event_time"), BinaryOp::GtEq, Expr::literal(LiteralValue::Int32(10))),
        ),
        BinaryOp::And,
        Expr::binary(Expr::column("event_time"), BinaryOp::Lt, Expr::literal(LiteralValue::Int32(20))),
    );
    let argument = builder
        .add_projection(
            named,
            vec![
                ProjectionOutput::new(Expr::column("user_id"), Field::new("user_id", DataType::Int32, false)),
                ProjectionOutput::new(
                    Expr::case(
                        vec![CaseWhen { when: in_window, then: Expr::literal(LiteralValue::Int32(1)) }],
                        Expr::literal(LiteralValue::Int32(0)),
                    )
                    .alias("__algeon_native_aggregate_arg_0"),
                    Field::new("__algeon_native_aggregate_arg_0", DataType::Int32, false),
                ),
            ],
        )
        .unwrap();
    builder
        .add_aggregate(
            argument,
            AggregateSpec::new(
                vec![Expr::column("user_id")],
                vec![AggregateExpr::new(
                    AggregateFunction::Max,
                    Expr::column("__algeon_native_aggregate_arg_0"),
                    "seed",
                )],
            ),
            schema(&["user_id", "seed"]),
        )
        .unwrap()
}

/// The funnel's root-unit use of its `pokemon` CTE: two seed copies, whose
/// comparisons are named `commons`, and a viewer aggregate over the same join,
/// joined with a resident result as the root unit joins its GPU function
/// outputs. Returns the plan and the seed aggregates.
fn funnel_seed_copies_plan(commons: [&str; 2]) -> (QueryPlan, Vec<NodeId>) {
    let mut builder = QueryPlanBuilder::new();
    let join = funnel_events_join(&mut builder);
    let seeds = commons.map(|common| funnel_seed_copy(&mut builder, join, common));
    let viewer_argument = builder
        .add_projection(
            join,
            vec![
                ProjectionOutput::new(Expr::column("user_id"), Field::new("user_id", DataType::Int32, false)),
                ProjectionOutput::new(
                    Expr::case(
                        vec![CaseWhen {
                            when: Expr::binary(
                                Expr::column("event_type"),
                                BinaryOp::Eq,
                                Expr::literal(LiteralValue::Int32(2)),
                            ),
                            then: Expr::literal(LiteralValue::Int32(1)),
                        }],
                        Expr::literal(LiteralValue::Int32(0)),
                    )
                    .alias("__algeon_native_aggregate_arg_0"),
                    Field::new("__algeon_native_aggregate_arg_0", DataType::Int32, false),
                ),
            ],
        )
        .unwrap();
    let viewer = builder
        .add_aggregate(
            viewer_argument,
            AggregateSpec::new(
                vec![Expr::column("user_id")],
                vec![AggregateExpr::new(
                    AggregateFunction::Max,
                    Expr::column("__algeon_native_aggregate_arg_0"),
                    "viewer",
                )],
            ),
            schema(&["user_id", "viewer"]),
        )
        .unwrap();
    let user_key =
        || JoinKey::new(ColumnRef::input(0, "user_id", "user_id"), ColumnRef::input(1, "user_id", "user_id"));
    let seeded = builder
        .add_join(
            seeds[0],
            seeds[1],
            JoinSpec::new(JoinType::LeftSemi, vec![user_key()]).with_output_projection(vec![JoinOutputColumn::left(
                ColumnRef::input(0, "user_id", "user_id"),
                "user_id",
            )]),
            schema(&["user_id"]),
        )
        .unwrap();
    let viewers = builder
        .add_join(
            seeded,
            viewer,
            JoinSpec::new(JoinType::Left, vec![user_key()]).with_output_projection(vec![
                JoinOutputColumn::left(ColumnRef::input(0, "user_id", "user_id"), "user_id"),
                JoinOutputColumn::right(ColumnRef::input(1, "viewer", "viewer"), "viewer"),
            ]),
            schema(&["user_id", "viewer"]),
        )
        .unwrap();
    let scores = builder.add_source(SourceNode::GpuResident(
        GpuResidentSource::new("funnel_scores", schema(&["user_id", "score"])).with_row_count_upper_bound(10_000),
    ));
    let root = builder
        .add_join(
            viewers,
            scores,
            JoinSpec::new(JoinType::Left, vec![user_key()]).with_output_projection(vec![
                JoinOutputColumn::left(ColumnRef::input(0, "user_id", "user_id"), "user_id"),
                JoinOutputColumn::left(ColumnRef::input(0, "viewer", "viewer"), "viewer"),
                JoinOutputColumn::right(ColumnRef::input(1, "score", "score"), "score"),
            ]),
            schema(&["user_id", "viewer", "score"]),
        )
        .unwrap();
    (builder.finish_gpu_resident(root).unwrap(), seeds.to_vec())
}

fn repeated_grouped_aggregate_predicate_alias_collision_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema = schema(&["county", "quarter", "year", "store_sales"]);
    let mut aggregates = Vec::new();
    for value in 1..=2 {
        let source = builder.add_source(estimated_sales_source_with_store_sales_predicate(value));
        let aggregate = builder
            .add_aggregate(
                source,
                AggregateSpec::new(
                    vec![Expr::column("county"), Expr::column("quarter"), Expr::column("year")],
                    vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
                ),
                Arc::clone(&aggregate_schema),
            )
            .unwrap();
        aggregates.push(aggregate);
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_grouped_aggregate_predicate_group_name_lineage_collision_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let join_schema = schema(&["customer_id", "sales"]);
    let aggregate_schema = schema(&["customer_id", "store_sales"]);
    let mut aggregates = Vec::new();
    for customer_id in 1..=2 {
        let fact = builder.add_source(estimated_local_source_with_stable_id(
            "fact_sales",
            "fact_sales",
            &["customer_id", "dim_key", "sales"],
            512 * 1024 * 1024,
            10_000_000,
        ));
        let dim = builder.add_source(estimated_customer_dimension_source_with_customer_predicate(customer_id));
        let joined = builder
            .add_join(
                fact,
                dim,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(
                        ColumnRef::input(0, "dim_key", "dim_key"),
                        ColumnRef::input(1, "dim_key", "dim_key"),
                    )],
                )
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "customer_id", "customer_id"), "customer_id"),
                    JoinOutputColumn::left(ColumnRef::input(0, "sales", "sales"), "sales"),
                ]),
                Arc::clone(&join_schema),
            )
            .unwrap();
        let aggregate = builder
            .add_aggregate(
                joined,
                AggregateSpec::new(
                    vec![Expr::column("customer_id")],
                    vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
                ),
                Arc::clone(&aggregate_schema),
            )
            .unwrap();
        aggregates.push(aggregate);
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

/// Two `SELECT g, SUM(amount) ... GROUP BY g` branches over one join whose
/// `predicate_side` input reads `g` with the reader predicate `g = 1` or
/// `g = 2`; the other input supplies `amount`.
fn repeated_grouped_sum_over_join_with_side_predicate_plan(join_type: JoinType, predicate_side: JoinSide) -> QueryPlan {
    let nullable_outputs = match join_type {
        JoinType::Left => [predicate_side == JoinSide::Right, predicate_side == JoinSide::Left],
        JoinType::Full => [true, true],
        _ => [false, false],
    };
    let join_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int32, nullable_outputs[0]),
        Field::new("amount", DataType::Int32, nullable_outputs[1]),
    ]));
    let aggregate_schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int32, nullable_outputs[0]),
        Field::new("total", DataType::Int64, true),
    ]));
    let mut aggregates = Vec::new();
    let mut builder = QueryPlanBuilder::new();
    for value in 1..=2 {
        let filtered = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
            "join_group_input",
            "join_group_input",
            &["k", "g"],
            512 * 1024 * 1024,
            10_000_000,
            Expr::binary(Expr::column("g"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(value))),
        ));
        let other = builder.add_source(estimated_local_source_with_stable_id(
            "join_amount_input",
            "join_amount_input",
            &["k", "amount"],
            512 * 1024 * 1024,
            10_000_000,
        ));
        let (left, right) = match predicate_side {
            JoinSide::Left => (filtered, other),
            JoinSide::Right => (other, filtered),
        };
        let predicate_index = usize::from(predicate_side == JoinSide::Right);
        let other_side = match predicate_side {
            JoinSide::Left => JoinSide::Right,
            JoinSide::Right => JoinSide::Left,
        };
        let joined = builder
            .add_join(
                left,
                right,
                JoinSpec::new(
                    join_type.clone(),
                    vec![JoinKey::new(ColumnRef::input(0, "k", "k"), ColumnRef::input(1, "k", "k"))],
                )
                .with_output_projection(vec![
                    JoinOutputColumn::new(predicate_side, ColumnRef::input(predicate_index, "g", "g"), "g"),
                    JoinOutputColumn::new(
                        other_side,
                        ColumnRef::input(1 - predicate_index, "amount", "amount"),
                        "amount",
                    ),
                ]),
                Arc::clone(&join_schema),
            )
            .unwrap();
        aggregates.push(
            builder
                .add_aggregate(
                    joined,
                    AggregateSpec::new(
                        vec![Expr::column("g")],
                        vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("amount"), "total")],
                    ),
                    Arc::clone(&aggregate_schema),
                )
                .unwrap(),
        );
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

/// Two members `SELECT ak, bk, SUM(x <measure> y) FROM wa JOIN wb ON j GROUP BY
/// ak, bk`, with reader predicates `ak = value` on `wa` and, when
/// `widened_right`, `bk = value` on `wb`; otherwise both read `bk = 1`.
fn repeated_grouped_measure_over_filtered_join_plan(measure: BinaryOp, widened_right: bool) -> QueryPlan {
    let join_schema = schema(&["ak", "bk", "x", "y"]);
    let aggregate_schema = Arc::new(Schema::new(vec![
        Field::new("ak", DataType::Int32, false),
        Field::new("bk", DataType::Int32, false),
        Field::new("v", DataType::Int64, true),
    ]));
    let equals = |column: &str, value| {
        Expr::binary(Expr::column(column), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(value)))
    };
    let mut builder = QueryPlanBuilder::new();
    let mut aggregates = Vec::new();
    for value in 1..=2 {
        let left = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
            "join_wa_input",
            "join_wa_input",
            &["j", "ak", "x"],
            512 * 1024 * 1024,
            10_000_000,
            equals("ak", value),
        ));
        let right = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
            "join_wb_input",
            "join_wb_input",
            &["j", "bk", "y"],
            512 * 1024 * 1024,
            10_000_000,
            equals("bk", if widened_right { value } else { 1 }),
        ));
        let joined = builder
            .add_join(
                left,
                right,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(ColumnRef::input(0, "j", "j"), ColumnRef::input(1, "j", "j"))],
                )
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "ak", "ak"), "ak"),
                    JoinOutputColumn::right(ColumnRef::input(1, "bk", "bk"), "bk"),
                    JoinOutputColumn::left(ColumnRef::input(0, "x", "x"), "x"),
                    JoinOutputColumn::right(ColumnRef::input(1, "y", "y"), "y"),
                ]),
                Arc::clone(&join_schema),
            )
            .unwrap();
        aggregates.push(
            builder
                .add_aggregate(
                    joined,
                    AggregateSpec::new(
                        vec![Expr::column("ak"), Expr::column("bk")],
                        vec![AggregateExpr::new(
                            AggregateFunction::Sum,
                            Expr::binary(Expr::column("x"), measure, Expr::column("y")),
                            "v",
                        )],
                    ),
                    Arc::clone(&aggregate_schema),
                )
                .unwrap(),
        );
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

/// Two members `SELECT COUNT(*) FROM store_sales JOIN time_dim ... WHERE x
/// <measure> y > 0`, one per hour of the day, with the sales scan reading
/// bucket 1 and 2 when `widened_sales` and bucket 1 in both members otherwise.
fn repeated_scalar_measure_over_filtered_join_plan(measure: BinaryOp, widened_sales: bool) -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let joined_schema = schema(&["x", "y"]);
    let count_schema = Arc::new(Schema::new(vec![Field::new("count", DataType::Int64, false)]));
    let mut counts = Vec::new();
    for (bucket, hour) in [(1, 8), (2, 9)] {
        let bucket = if widened_sales { bucket } else { 1 };
        let fact = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
            "store_sales",
            "store_sales",
            &["ss_sold_time_sk", "bucket", "x", "y"],
            512 * 1024 * 1024,
            10_000_000,
            Expr::binary(Expr::column("bucket"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(bucket))),
        ));
        let time = builder.add_source(estimated_time_source_with_hour_predicate(hour));
        let time_key = builder
            .add_projection(
                time,
                vec![ProjectionOutput::new(Expr::column("t_time_sk"), Field::new("t_time_sk", DataType::Int32, false))],
            )
            .unwrap();
        let joined = builder
            .add_join(
                fact,
                time_key,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(
                        ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                        ColumnRef::input(1, "t_time_sk", "t_time_sk"),
                    )],
                )
                .with_output_projection(vec![
                    JoinOutputColumn::left(ColumnRef::input(0, "x", "x"), "x"),
                    JoinOutputColumn::left(ColumnRef::input(0, "y", "y"), "y"),
                ])
                .with_build_side(JoinSide::Right),
                Arc::clone(&joined_schema),
            )
            .unwrap();
        let measured = builder
            .add_filter(
                joined,
                Expr::binary(
                    Expr::binary(Expr::column("x"), measure, Expr::column("y")),
                    BinaryOp::Gt,
                    Expr::literal(LiteralValue::Int32(0)),
                ),
            )
            .unwrap();
        let count = builder
            .add_aggregate(
                measured,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(AggregateFunction::Count, Expr::literal(LiteralValue::Int64(1)), "count")],
                ),
                Arc::clone(&count_schema),
            )
            .unwrap();
        counts.push(count);
    }
    let union = builder.add_union(counts, count_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_grouped_count_over_limited_predicate_sources_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let aggregate_schema =
        Arc::new(Schema::new(vec![Field::new("g", DataType::Int32, false), Field::new("n", DataType::Int64, true)]));
    let mut aggregates = Vec::new();
    for value in 1..=2 {
        let source = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
            "limited",
            "limited",
            &["g", "a"],
            512 * 1024 * 1024,
            10_000_000,
            Expr::binary(Expr::column("g"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(value))),
        ));
        let limited = builder.add_limit(source, LimitSpec::fetch(10)).unwrap();
        aggregates.push(
            builder
                .add_aggregate(
                    limited,
                    AggregateSpec::new(
                        vec![Expr::column("g")],
                        vec![AggregateExpr::new(AggregateFunction::Count, Expr::literal(LiteralValue::Int64(1)), "n")],
                    ),
                    Arc::clone(&aggregate_schema),
                )
                .unwrap(),
        );
    }
    let union = builder.add_union(aggregates, aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_grouped_aggregate_self_join_duplicate_source_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let join_schema = schema(&["customer_id", "sales"]);
    let aggregate_schema = schema(&["customer_id", "store_sales"]);
    let left = builder.add_source(estimated_customer_fact_source_with_customer_predicate(1));
    let right = builder.add_source(estimated_customer_fact_source_with_customer_predicate(2));
    let joined = builder
        .add_join(
            left,
            right,
            JoinSpec::new(
                JoinType::Inner,
                vec![JoinKey::new(
                    ColumnRef::input(0, "dim_key", "dim_key"),
                    ColumnRef::input(1, "dim_key", "dim_key"),
                )],
            )
            .with_output_projection(vec![
                JoinOutputColumn::left(ColumnRef::input(0, "customer_id", "customer_id"), "customer_id"),
                JoinOutputColumn::left(ColumnRef::input(0, "sales", "sales"), "sales"),
            ]),
            Arc::clone(&join_schema),
        )
        .unwrap();
    let aggregate = builder
        .add_aggregate(
            joined,
            AggregateSpec::new(
                vec![Expr::column("customer_id")],
                vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
            ),
            Arc::clone(&aggregate_schema),
        )
        .unwrap();
    let sorted = builder
        .add_sort(joined, SortSpec::new(vec![SortExpr::new(Expr::column("customer_id"), false, false)]))
        .unwrap();
    let sorted_aggregate = builder
        .add_aggregate(
            sorted,
            AggregateSpec::new(
                vec![Expr::column("customer_id")],
                vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
            ),
            Arc::clone(&aggregate_schema),
        )
        .unwrap();
    let union = builder.add_union(vec![aggregate, sorted_aggregate], aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_grouped_aggregate_reused_source_node_self_join_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let join_schema = schema(&["customer_id", "sales"]);
    let aggregate_schema = schema(&["customer_id", "store_sales"]);
    let source = builder.add_source(estimated_customer_fact_source_with_customer_predicate(1));
    let joined = builder
        .add_join(
            source,
            source,
            JoinSpec::new(
                JoinType::Inner,
                vec![JoinKey::new(
                    ColumnRef::input(0, "dim_key", "dim_key"),
                    ColumnRef::input(1, "dim_key", "dim_key"),
                )],
            )
            .with_output_projection(vec![
                JoinOutputColumn::left(ColumnRef::input(0, "customer_id", "customer_id"), "customer_id"),
                JoinOutputColumn::left(ColumnRef::input(0, "sales", "sales"), "sales"),
            ]),
            Arc::clone(&join_schema),
        )
        .unwrap();
    let aggregate = builder
        .add_aggregate(
            joined,
            AggregateSpec::new(
                vec![Expr::column("customer_id")],
                vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
            ),
            Arc::clone(&aggregate_schema),
        )
        .unwrap();
    let sorted = builder
        .add_sort(joined, SortSpec::new(vec![SortExpr::new(Expr::column("customer_id"), false, false)]))
        .unwrap();
    let sorted_aggregate = builder
        .add_aggregate(
            sorted,
            AggregateSpec::new(
                vec![Expr::column("customer_id")],
                vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("sales"), "store_sales")],
            ),
            Arc::clone(&aggregate_schema),
        )
        .unwrap();
    let union = builder.add_union(vec![aggregate, sorted_aggregate], aggregate_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_scalar_count_materialization_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let fact_schema = schema(&["ss_sold_time_sk"]);
    let count_schema = schema(&["count"]);
    let mut counts = Vec::new();
    for hour in [8, 9] {
        let fact =
            builder.add_source(estimated_local_source("store_sales", "ss_sold_time_sk", 512 * 1024 * 1024, 10_000_000));
        let time = builder.add_source(estimated_time_source_with_hour_predicate(hour));
        let time_key = builder
            .add_projection(
                time,
                vec![ProjectionOutput::new(Expr::column("t_time_sk"), Field::new("t_time_sk", DataType::Int32, false))],
            )
            .unwrap();
        let joined = builder
            .add_join(
                fact,
                time_key,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(
                        ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                        ColumnRef::input(1, "t_time_sk", "t_time_sk"),
                    )],
                )
                .with_output_projection(vec![JoinOutputColumn::left(
                    ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                    "ss_sold_time_sk",
                )])
                .with_build_side(JoinSide::Right),
                Arc::clone(&fact_schema),
            )
            .unwrap();
        let count = builder
            .add_aggregate(
                joined,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(AggregateFunction::Count, Expr::literal(LiteralValue::Int64(1)), "count")],
                ),
                Arc::clone(&count_schema),
            )
            .unwrap();
        counts.push(count);
    }
    let union = builder.add_union(counts, count_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_scalar_count_materialization_with_mismatched_source_contracts_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let fact_schema = schema(&["ss_sold_time_sk"]);
    let count_schema = schema(&["count"]);
    let mut counts = Vec::new();
    for (hour, fact_contract) in
        [8, 9].into_iter().zip([remote_direct_customer_address_contract(), cache_policy_customer_address_contract()])
    {
        let fact = builder.add_source(estimated_source_with_resolved_contract(
            fact_contract,
            "store_sales",
            &["ss_sold_time_sk"],
            512 * 1024 * 1024,
            10_000_000,
        ));
        let time = builder.add_source(estimated_time_source_with_hour_predicate(hour));
        let time_key = builder
            .add_projection(
                time,
                vec![ProjectionOutput::new(Expr::column("t_time_sk"), Field::new("t_time_sk", DataType::Int32, false))],
            )
            .unwrap();
        let joined = builder
            .add_join(
                fact,
                time_key,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(
                        ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                        ColumnRef::input(1, "t_time_sk", "t_time_sk"),
                    )],
                )
                .with_output_projection(vec![JoinOutputColumn::left(
                    ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                    "ss_sold_time_sk",
                )])
                .with_build_side(JoinSide::Right),
                Arc::clone(&fact_schema),
            )
            .unwrap();
        let count = builder
            .add_aggregate(
                joined,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(AggregateFunction::Count, Expr::literal(LiteralValue::Int64(1)), "count")],
                ),
                Arc::clone(&count_schema),
            )
            .unwrap();
        counts.push(count);
    }
    let union = builder.add_union(counts, count_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_scalar_count_materialization_with_mismatched_decimal_contracts_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let fact_schema = schema(&["ss_sold_time_sk"]);
    let count_schema = schema(&["count"]);
    let mut counts = Vec::new();
    for (hour, decimal_contract) in [8, 9].into_iter().zip([false, true]) {
        let mut fact_source = estimated_source_with_resolved_contract(
            remote_direct_customer_address_contract(),
            "store_sales",
            &["ss_sold_time_sk"],
            512 * 1024 * 1024,
            10_000_000,
        );
        if decimal_contract {
            let SourceNode::LocalParquet(source) = &mut fact_source else {
                unreachable!("estimated source helper always builds local Parquet")
            };
            source.files[0].reader_decimal_types =
                vec![ParquetReaderDecimalType::new("ss_sold_time_sk", ParquetReaderDecimalTypeId::Decimal64, -2)];
            source.refresh_diagnostics();
        }
        let fact = builder.add_source(fact_source);
        let time = builder.add_source(estimated_time_source_with_hour_predicate(hour));
        let time_key = builder
            .add_projection(
                time,
                vec![ProjectionOutput::new(Expr::column("t_time_sk"), Field::new("t_time_sk", DataType::Int32, false))],
            )
            .unwrap();
        let joined = builder
            .add_join(
                fact,
                time_key,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(
                        ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                        ColumnRef::input(1, "t_time_sk", "t_time_sk"),
                    )],
                )
                .with_output_projection(vec![JoinOutputColumn::left(
                    ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                    "ss_sold_time_sk",
                )])
                .with_build_side(JoinSide::Right),
                Arc::clone(&fact_schema),
            )
            .unwrap();
        let count = builder
            .add_aggregate(
                joined,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(AggregateFunction::Count, Expr::literal(LiteralValue::Int64(1)), "count")],
                ),
                Arc::clone(&count_schema),
            )
            .unwrap();
        counts.push(count);
    }
    let union = builder.add_union(counts, count_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_scalar_count_materialization_with_redundant_projection_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let fact_schema = schema(&["ss_sold_time_sk"]);
    let count_schema = schema(&["count"]);
    let mut counts = Vec::new();
    for (hour, projection_depth) in [(8, 1), (9, 3)] {
        let fact =
            builder.add_source(estimated_local_source("store_sales", "ss_sold_time_sk", 512 * 1024 * 1024, 10_000_000));
        let time = builder.add_source(estimated_time_source_with_hour_predicate(hour));
        let time_key = builder
            .add_projection(
                time,
                vec![ProjectionOutput::new(Expr::column("t_time_sk"), Field::new("t_time_sk", DataType::Int32, false))],
            )
            .unwrap();
        let mut input = builder
            .add_join(
                fact,
                time_key,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(
                        ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                        ColumnRef::input(1, "t_time_sk", "t_time_sk"),
                    )],
                )
                .with_output_projection(vec![JoinOutputColumn::left(
                    ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                    "ss_sold_time_sk",
                )])
                .with_build_side(JoinSide::Right),
                Arc::clone(&fact_schema),
            )
            .unwrap();
        for _ in 0..projection_depth {
            input = builder
                .add_projection(
                    input,
                    vec![ProjectionOutput::new(
                        Expr::column("ss_sold_time_sk"),
                        Field::new("ss_sold_time_sk", DataType::Int32, false),
                    )],
                )
                .unwrap();
        }
        let count = builder
            .add_aggregate(
                input,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(AggregateFunction::Count, Expr::literal(LiteralValue::Int64(1)), "count")],
                ),
                Arc::clone(&count_schema),
            )
            .unwrap();
        counts.push(count);
    }
    let union = builder.add_union(counts, count_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_scalar_count_materialization_with_reader_predicate_filters_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let fact_schema = schema(&["ss_sold_time_sk"]);
    let count_schema = schema(&["count"]);
    let mut counts = Vec::new();
    for hour in [8, 9] {
        let fact =
            builder.add_source(estimated_local_source("store_sales", "ss_sold_time_sk", 512 * 1024 * 1024, 10_000_000));
        let time = builder.add_source(estimated_time_source_with_hour_predicate(hour));
        let predicate = Expr::binary(Expr::column("t_hour"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(hour)));
        let filtered_time = builder.add_filter(time, predicate).unwrap();
        let time_key = builder
            .add_projection(
                filtered_time,
                vec![ProjectionOutput::new(Expr::column("t_time_sk"), Field::new("t_time_sk", DataType::Int32, false))],
            )
            .unwrap();
        let joined = builder
            .add_join(
                fact,
                time_key,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(
                        ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                        ColumnRef::input(1, "t_time_sk", "t_time_sk"),
                    )],
                )
                .with_output_projection(vec![JoinOutputColumn::left(
                    ColumnRef::input(0, "ss_sold_time_sk", "ss_sold_time_sk"),
                    "ss_sold_time_sk",
                )])
                .with_build_side(JoinSide::Right),
                Arc::clone(&fact_schema),
            )
            .unwrap();
        let count = builder
            .add_aggregate(
                joined,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(AggregateFunction::Count, Expr::literal(LiteralValue::Int64(1)), "count")],
                ),
                Arc::clone(&count_schema),
            )
            .unwrap();
        counts.push(count);
    }
    let union = builder.add_union(counts, count_schema).unwrap();
    builder.finish_gpu_resident(union).unwrap()
}

fn repeated_scalar_mixed_aggregate_materialization_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let mut branches = Vec::new();
    let mut branch_schemas = Vec::new();
    for bucket in 0..3 {
        let source = builder.add_source(q28_like_store_sales_source(bucket));
        let output_schema = Arc::new(Schema::new(vec![
            Field::new(format!("B{bucket}_LP"), DataType::Float64, true),
            Field::new(format!("B{bucket}_CNT"), DataType::Int64, false),
            Field::new(format!("B{bucket}_CNTD"), DataType::Int64, false),
        ]));
        let aggregate = builder
            .add_aggregate(
                source,
                AggregateSpec::new(
                    Vec::new(),
                    vec![
                        AggregateExpr::new(
                            AggregateFunction::Avg,
                            Expr::column("ss_list_price"),
                            format!("B{bucket}_LP"),
                        ),
                        AggregateExpr::new(
                            AggregateFunction::Count,
                            Expr::column("ss_list_price"),
                            format!("B{bucket}_CNT"),
                        ),
                        AggregateExpr::new(
                            AggregateFunction::Count,
                            Expr::column("ss_list_price"),
                            format!("B{bucket}_CNTD"),
                        )
                        .with_distinct(true),
                    ],
                ),
                Arc::clone(&output_schema),
            )
            .unwrap();
        branches.push(aggregate);
        branch_schemas.push(output_schema);
    }
    let root = cross_join_scalar_branches(&mut builder, &branches, &branch_schemas);
    let root = builder.add_limit(root, LimitSpec::fetch(100)).unwrap();
    builder.finish_gpu_resident(root).unwrap()
}

#[derive(Debug, Clone, Copy)]
enum Q09ScalarBranch {
    Count,
    AvgDiscount,
    AvgNetPaid,
}

fn repeated_q09_like_scalar_materialization_plan() -> QueryPlan {
    repeated_q09_like_scalar_materialization_plan_with_order(&[
        Q09ScalarBranch::Count,
        Q09ScalarBranch::AvgDiscount,
        Q09ScalarBranch::AvgNetPaid,
    ])
}

fn repeated_q09_like_scalar_materialization_plan_with_order(branch_order: &[Q09ScalarBranch]) -> QueryPlan {
    repeated_q09_like_scalar_materialization_plan_with_order_and_bucket_count(branch_order, 2)
}

fn repeated_q09_like_scalar_materialization_plan_with_order_and_bucket_count(
    branch_order: &[Q09ScalarBranch],
    bucket_count: i32,
) -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let mut branches = Vec::new();
    let mut branch_schemas = Vec::new();
    for bucket in 0..bucket_count {
        for &branch in branch_order {
            let (aggregate_input, aggregate_expr, field_name, data_type) = match branch {
                Q09ScalarBranch::Count => {
                    let source = builder.add_source(q09_filter_only_count_source(bucket));
                    let count_arg = builder
                        .add_projection(
                            source,
                            vec![
                                ProjectionOutput::new(
                                    Expr::literal(LiteralValue::Int64(1)),
                                    Field::new("__algeon_native_aggregate_arg_0", DataType::Int64, false),
                                ),
                                ProjectionOutput::new(
                                    Expr::column("ss_quantity"),
                                    Field::new("ss_quantity", DataType::Int32, false),
                                ),
                            ],
                        )
                        .unwrap();
                    (
                        count_arg,
                        AggregateExpr::new(
                            AggregateFunction::Count,
                            Expr::column("__algeon_native_aggregate_arg_0"),
                            format!("B{bucket}_CNT"),
                        ),
                        format!("B{bucket}_CNT"),
                        DataType::Int64,
                    )
                },
                Q09ScalarBranch::AvgDiscount => {
                    let source = builder.add_source(q09_like_store_sales_source(bucket, branch));
                    (
                        source,
                        AggregateExpr::new(
                            AggregateFunction::Avg,
                            Expr::column("ss_ext_discount_amt"),
                            format!("B{bucket}_AVG_DISCOUNT"),
                        ),
                        format!("B{bucket}_AVG_DISCOUNT"),
                        DataType::Decimal128(11, 6),
                    )
                },
                Q09ScalarBranch::AvgNetPaid => {
                    let source = builder.add_source(q09_like_store_sales_source(bucket, branch));
                    (
                        source,
                        AggregateExpr::new(
                            AggregateFunction::Avg,
                            Expr::column("ss_net_paid"),
                            format!("B{bucket}_AVG_NET"),
                        ),
                        format!("B{bucket}_AVG_NET"),
                        DataType::Decimal128(11, 6),
                    )
                },
            };
            let output_schema = Arc::new(Schema::new(vec![Field::new(field_name, data_type, true)]));
            let aggregate = builder
                .add_aggregate(
                    aggregate_input,
                    AggregateSpec::new(Vec::new(), vec![aggregate_expr]),
                    Arc::clone(&output_schema),
                )
                .unwrap();
            branches.push(aggregate);
            branch_schemas.push(output_schema);
        }
    }
    let root = cross_join_scalar_branches(&mut builder, &branches, &branch_schemas);
    builder.finish_gpu_resident(root).unwrap()
}

fn repeated_projected_literal_count_star_scalar_materialization_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let mut branches = Vec::new();
    let mut branch_schemas = Vec::new();
    for bucket in 0..2 {
        let source = builder.add_source(q09_filter_only_count_source(bucket));
        let empty = builder.add_projection(source, Vec::new()).unwrap();
        let count_arg = builder
            .add_projection(
                empty,
                vec![ProjectionOutput::new(
                    Expr::literal(LiteralValue::Int64(1)),
                    Field::new("__algeon_native_aggregate_arg_0", DataType::Int64, false),
                )],
            )
            .unwrap();
        let output_schema = Arc::new(Schema::new(vec![Field::new(format!("B{bucket}_CNT"), DataType::Int64, true)]));
        let aggregate = builder
            .add_aggregate(
                count_arg,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(
                        AggregateFunction::Count,
                        Expr::column("__algeon_native_aggregate_arg_0"),
                        format!("B{bucket}_CNT"),
                    )],
                ),
                Arc::clone(&output_schema),
            )
            .unwrap();
        branches.push(aggregate);
        branch_schemas.push(output_schema);
    }
    let root = cross_join_scalar_branches(&mut builder, &branches, &branch_schemas);
    builder.finish_gpu_resident(root).unwrap()
}

fn repeated_scalar_count_with_different_projected_filter_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let mut branches = Vec::new();
    let mut branch_schemas = Vec::new();
    for projected_column in ["a", "b"] {
        let source = builder.add_source(two_value_projection_filter_source());
        let projected = builder
            .add_projection(
                source,
                vec![ProjectionOutput::new(Expr::column(projected_column), Field::new("p", DataType::Int32, false))],
            )
            .unwrap();
        let filtered = builder
            .add_filter(projected, Expr::binary(Expr::column("p"), BinaryOp::Gt, Expr::literal(LiteralValue::Int32(0))))
            .unwrap();
        let output_schema =
            Arc::new(Schema::new(vec![Field::new(format!("CNT_{projected_column}"), DataType::Int64, true)]));
        let aggregate = builder
            .add_aggregate(
                filtered,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(
                        AggregateFunction::Count,
                        Expr::literal(LiteralValue::Int64(1)),
                        format!("CNT_{projected_column}"),
                    )],
                ),
                Arc::clone(&output_schema),
            )
            .unwrap();
        branches.push(aggregate);
        branch_schemas.push(output_schema);
    }
    let root = cross_join_scalar_branches(&mut builder, &branches, &branch_schemas);
    builder.finish_gpu_resident(root).unwrap()
}

fn repeated_scalar_count_with_different_local_filter_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let mut branches = Vec::new();
    let mut branch_schemas = Vec::new();
    for bucket in 0..2 {
        let source = builder.add_source(q09_like_store_sales_source(bucket, Q09ScalarBranch::Count));
        let filtered = builder
            .add_filter(
                source,
                Expr::binary(
                    Expr::column("ss_quantity"),
                    BinaryOp::GtEq,
                    Expr::literal(LiteralValue::Int32(bucket * 20 + 10)),
                ),
            )
            .unwrap();
        let output_schema = Arc::new(Schema::new(vec![Field::new(format!("B{bucket}_CNT"), DataType::Int64, true)]));
        let aggregate = builder
            .add_aggregate(
                filtered,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(
                        AggregateFunction::Count,
                        Expr::literal(LiteralValue::Int64(1)),
                        format!("B{bucket}_CNT"),
                    )],
                ),
                Arc::clone(&output_schema),
            )
            .unwrap();
        branches.push(aggregate);
        branch_schemas.push(output_schema);
    }
    let root = cross_join_scalar_branches(&mut builder, &branches, &branch_schemas);
    builder.finish_gpu_resident(root).unwrap()
}

fn repeated_scalar_avg_with_conflicting_source_refs_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let mut branches = Vec::new();
    let mut branch_schemas = Vec::new();
    for file_index in [0, 1] {
        let source = builder.add_source(conflicting_ref_value_source(file_index));
        let output_schema =
            Arc::new(Schema::new(vec![Field::new(format!("AVG_V_{file_index}"), DataType::Float64, true)]));
        let aggregate = builder
            .add_aggregate(
                source,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(AggregateFunction::Avg, Expr::column("v"), format!("AVG_V_{file_index}"))],
                ),
                Arc::clone(&output_schema),
            )
            .unwrap();
        branches.push(aggregate);
        branch_schemas.push(output_schema);
    }
    let root = cross_join_scalar_branches(&mut builder, &branches, &branch_schemas);
    builder.finish_gpu_resident(root).unwrap()
}

fn repeated_scalar_count_with_limit_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let mut branches = Vec::new();
    let mut branch_schemas = Vec::new();
    for bucket in 0..2 {
        let source = builder.add_source(q09_like_store_sales_source(bucket, Q09ScalarBranch::Count));
        let limited = builder.add_limit(source, LimitSpec::fetch(10)).unwrap();
        let output_schema = Arc::new(Schema::new(vec![Field::new(format!("B{bucket}_CNT"), DataType::Int64, true)]));
        let aggregate = builder
            .add_aggregate(
                limited,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(
                        AggregateFunction::Count,
                        Expr::literal(LiteralValue::Int64(1)),
                        format!("B{bucket}_CNT"),
                    )],
                ),
                Arc::clone(&output_schema),
            )
            .unwrap();
        branches.push(aggregate);
        branch_schemas.push(output_schema);
    }
    let root = cross_join_scalar_branches(&mut builder, &branches, &branch_schemas);
    builder.finish_gpu_resident(root).unwrap()
}

fn repeated_scalar_join_count_with_duplicate_input_names_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let mut branches = Vec::new();
    let mut branch_schemas = Vec::new();
    for bucket in 0..2 {
        let left = builder.add_source(duplicate_named_source("left", bucket));
        let right = builder.add_source(duplicate_named_source("right", 0));
        let join_schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)]));
        let joined = builder
            .add_join(
                left,
                right,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(ColumnRef::input(0, "v", "v"), ColumnRef::input(1, "v", "v"))],
                )
                .with_output_projection(vec![JoinOutputColumn::left(ColumnRef::input(0, "v", "v"), "v")]),
                join_schema,
            )
            .unwrap();
        let output_schema = Arc::new(Schema::new(vec![Field::new(format!("B{bucket}_CNT"), DataType::Int64, true)]));
        let aggregate = builder
            .add_aggregate(
                joined,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(
                        AggregateFunction::Count,
                        Expr::literal(LiteralValue::Int64(1)),
                        format!("B{bucket}_CNT"),
                    )],
                ),
                Arc::clone(&output_schema),
            )
            .unwrap();
        branches.push(aggregate);
        branch_schemas.push(output_schema);
    }
    let root = cross_join_scalar_branches(&mut builder, &branches, &branch_schemas);
    builder.finish_gpu_resident(root).unwrap()
}

fn repeated_scalar_self_join_count_with_duplicate_rowset_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let mut branches = Vec::new();
    let mut branch_schemas = Vec::new();
    for bucket in 0..2 {
        let left = builder.add_source(duplicate_named_source("same-rowset", bucket));
        let right = builder.add_source(duplicate_named_source("same-rowset", 0));
        let join_schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)]));
        let joined = builder
            .add_join(
                left,
                right,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(ColumnRef::input(0, "v", "v"), ColumnRef::input(1, "v", "v"))],
                )
                .with_output_projection(vec![JoinOutputColumn::left(ColumnRef::input(0, "v", "v"), "v")]),
                join_schema,
            )
            .unwrap();
        let output_schema = Arc::new(Schema::new(vec![Field::new(format!("B{bucket}_CNT"), DataType::Int64, true)]));
        let aggregate = builder
            .add_aggregate(
                joined,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(
                        AggregateFunction::Count,
                        Expr::literal(LiteralValue::Int64(1)),
                        format!("B{bucket}_CNT"),
                    )],
                ),
                Arc::clone(&output_schema),
            )
            .unwrap();
        branches.push(aggregate);
        branch_schemas.push(output_schema);
    }
    let root = cross_join_scalar_branches(&mut builder, &branches, &branch_schemas);
    builder.finish_gpu_resident(root).unwrap()
}

fn repeated_scalar_self_join_count_with_reused_source_node_plan() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let mut branches = Vec::new();
    let mut branch_schemas = Vec::new();
    for bucket in 0..2 {
        let source = builder.add_source(duplicate_named_source("same-reused-rowset", bucket));
        let join_schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)]));
        let joined = builder
            .add_join(
                source,
                source,
                JoinSpec::new(
                    JoinType::Inner,
                    vec![JoinKey::new(ColumnRef::input(0, "v", "v"), ColumnRef::input(1, "v", "v"))],
                )
                .with_output_projection(vec![JoinOutputColumn::left(ColumnRef::input(0, "v", "v"), "v")]),
                join_schema,
            )
            .unwrap();
        let output_schema = Arc::new(Schema::new(vec![Field::new(format!("B{bucket}_CNT"), DataType::Int64, true)]));
        let aggregate = builder
            .add_aggregate(
                joined,
                AggregateSpec::new(
                    Vec::new(),
                    vec![AggregateExpr::new(
                        AggregateFunction::Count,
                        Expr::literal(LiteralValue::Int64(1)),
                        format!("B{bucket}_CNT"),
                    )],
                ),
                Arc::clone(&output_schema),
            )
            .unwrap();
        branches.push(aggregate);
        branch_schemas.push(output_schema);
    }
    let root = cross_join_scalar_branches(&mut builder, &branches, &branch_schemas);
    builder.finish_gpu_resident(root).unwrap()
}

fn grouped_and_scalar_sum_over_permuted_source_files_plan() -> QueryPlan {
    grouped_and_scalar_sum_plan(two_file_source(["a", "b"]), two_file_source(["b", "a"]))
}

fn grouped_and_scalar_sum_plan(grouped_source: SourceNode, scalar_source: SourceNode) -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let grouped_input = builder.add_source(grouped_source);
    let scalar_input = builder.add_source(scalar_source);
    let grouped = builder
        .add_aggregate(
            grouped_input,
            AggregateSpec::new(
                vec![Expr::column("k")],
                vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("v"), "sum_v")],
            ),
            schema(&["k", "sum_v"]),
        )
        .unwrap();
    let scalar = builder
        .add_aggregate(
            scalar_input,
            AggregateSpec::new(
                Vec::new(),
                vec![AggregateExpr::new(AggregateFunction::Sum, Expr::column("v"), "total_v")],
            ),
            schema(&["total_v"]),
        )
        .unwrap();
    let root = builder
        .add_join(
            grouped,
            scalar,
            JoinSpec::new(JoinType::Inner, Vec::new()).with_output_projection(vec![
                JoinOutputColumn::left(ColumnRef::input(0, "k", "k"), "k"),
                JoinOutputColumn::left(ColumnRef::input(0, "sum_v", "sum_v"), "sum_v"),
                JoinOutputColumn::right(ColumnRef::input(1, "total_v", "total_v"), "total_v"),
            ]),
            schema(&["k", "sum_v", "total_v"]),
        )
        .unwrap();
    builder.finish_gpu_resident(root).unwrap()
}

fn two_file_source(order: [&str; 2]) -> SourceNode {
    two_file_source_with(order, &None)
}

/// Each file of the source deletes `excluded`.
fn two_file_source_with(order: [&str; 2], excluded: &Option<ExcludedRows>) -> SourceNode {
    let source_schema = schema(&["k", "v"]);
    let files = order
        .into_iter()
        .map(|name| {
            let file = LocalParquetFile::new(format!("/tmp/{name}.parquet"))
                .with_stable_id(name)
                .with_projected_row_group_bytes(vec![1024], vec![1024])
                .with_row_group_rows(vec![10]);
            match excluded {
                Some(excluded) => file.with_excluded_rows(excluded.clone()),
                None => file,
            }
        })
        .collect::<Vec<_>>();
    SourceNode::LocalParquet(LocalParquetSource::from_files(
        files,
        source_schema,
        vec!["k".to_string(), "v".to_string()],
    ))
}

pub(super) fn estimated_sales_source_with_quarter_predicate(quarter: i32, bytes: u64) -> SourceNode {
    let source_schema = schema(&["county", "quarter", "year", "sales"]);
    let file = LocalParquetFile::new("/tmp/store_sales.parquet")
        .with_stable_id("store_sales")
        .with_projected_row_group_bytes(vec![bytes], vec![bytes])
        .with_row_group_rows(vec![10_000_000]);
    let predicate = Expr::binary(Expr::column("quarter"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(quarter)));
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(
            vec![file],
            source_schema,
            vec!["county".to_string(), "quarter".to_string(), "year".to_string(), "sales".to_string()],
        )
        .with_reader_predicate(predicate),
    )
}

fn estimated_sales_source_with_store_sales_predicate(value: i32) -> SourceNode {
    let source_schema = schema(&["county", "quarter", "year", "sales", "store_sales"]);
    let file = LocalParquetFile::new("/tmp/store_sales.parquet")
        .with_stable_id("store_sales")
        .with_projected_row_group_bytes(vec![512 * 1024 * 1024], vec![512 * 1024 * 1024])
        .with_row_group_rows(vec![10_000_000]);
    let predicate = Expr::binary(Expr::column("store_sales"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(value)));
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(
            vec![file],
            source_schema,
            vec![
                "county".to_string(),
                "quarter".to_string(),
                "year".to_string(),
                "sales".to_string(),
                "store_sales".to_string(),
            ],
        )
        .with_reader_predicate(predicate),
    )
}

fn estimated_customer_dimension_source_with_customer_predicate(customer_id: i32) -> SourceNode {
    let source_schema = schema(&["dim_key", "customer_id"]);
    let file = LocalParquetFile::new("/tmp/customer_dim.parquet")
        .with_stable_id("customer_dim")
        .with_projected_row_group_bytes(vec![1024 * 1024], vec![1024 * 1024])
        .with_row_group_rows(vec![100_000]);
    let predicate =
        Expr::binary(Expr::column("customer_id"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(customer_id)));
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(
            vec![file],
            source_schema,
            vec!["dim_key".to_string(), "customer_id".to_string()],
        )
        .with_reader_predicate(predicate),
    )
}

fn estimated_customer_fact_source_with_customer_predicate(customer_id: i32) -> SourceNode {
    let source_schema = schema(&["dim_key", "customer_id", "sales"]);
    let file = LocalParquetFile::new("/tmp/customer_fact.parquet")
        .with_stable_id("customer_fact")
        .with_projected_row_group_bytes(vec![512 * 1024 * 1024], vec![512 * 1024 * 1024])
        .with_row_group_rows(vec![10_000_000]);
    let predicate =
        Expr::binary(Expr::column("customer_id"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(customer_id)));
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(
            vec![file],
            source_schema,
            vec!["dim_key".to_string(), "customer_id".to_string(), "sales".to_string()],
        )
        .with_reader_predicate(predicate),
    )
}

fn estimated_time_source_with_hour_predicate(hour: i32) -> SourceNode {
    let source_schema = Arc::new(Schema::new(vec![
        Field::new("t_time_sk", DataType::Int32, false),
        Field::new("t_hour", DataType::Int32, false),
    ]));
    let file = LocalParquetFile::new("/tmp/time_dim.parquet")
        .with_stable_id("time_dim")
        .with_projected_row_group_bytes(vec![1024 * 1024], vec![1024 * 1024])
        .with_row_group_rows(vec![86_400]);
    let predicate = Expr::binary(Expr::column("t_hour"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(hour)));
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(vec![file], source_schema, vec!["t_time_sk".to_string(), "t_hour".to_string()])
            .with_column_roles(vec!["t_time_sk".to_string()], vec!["t_hour".to_string()])
            .with_reader_predicate(predicate),
    )
}

fn q28_like_store_sales_source(bucket: i32) -> SourceNode {
    let source_schema = Arc::new(Schema::new(vec![
        Field::new("ss_quantity", DataType::Int32, false),
        Field::new("ss_list_price", DataType::Int32, true),
        Field::new("ss_coupon_amt", DataType::Int32, true),
        Field::new("ss_wholesale_cost", DataType::Int32, true),
    ]));
    let file = LocalParquetFile::new("/tmp/store_sales.parquet")
        .with_stable_id("store_sales")
        .with_projected_row_group_bytes(vec![512 * 1024 * 1024], vec![512 * 1024 * 1024])
        .with_row_group_rows(vec![10_000_000]);
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(
            vec![file],
            source_schema,
            vec![
                "ss_quantity".to_string(),
                "ss_list_price".to_string(),
                "ss_coupon_amt".to_string(),
                "ss_wholesale_cost".to_string(),
            ],
        )
        .with_reader_predicate(q28_like_bucket_predicate(bucket)),
    )
}

fn q09_like_store_sales_source(bucket: i32, branch: Q09ScalarBranch) -> SourceNode {
    let all_fields = [
        Field::new("ss_quantity", DataType::Int32, false),
        Field::new("ss_ext_discount_amt", DataType::Decimal128(7, 2), true),
        Field::new("ss_net_paid", DataType::Decimal128(7, 2), true),
    ];
    let read_columns = match branch {
        Q09ScalarBranch::Count => vec!["ss_quantity".to_string()],
        Q09ScalarBranch::AvgDiscount => vec!["ss_quantity".to_string(), "ss_ext_discount_amt".to_string()],
        Q09ScalarBranch::AvgNetPaid => vec!["ss_quantity".to_string(), "ss_net_paid".to_string()],
    };
    let fields = read_columns
        .iter()
        .map(|column| {
            all_fields.iter().find(|field| field.name() == column).expect("read column should have a field").clone()
        })
        .collect::<Vec<_>>();
    let source_schema = Arc::new(Schema::new(fields));
    let file = LocalParquetFile::new("/tmp/store_sales.parquet")
        .with_stable_id("store_sales")
        .with_projected_row_group_bytes(vec![512 * 1024 * 1024], vec![512 * 1024 * 1024])
        .with_row_group_rows(vec![10_000_000]);
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(vec![file], source_schema, read_columns).with_reader_predicate(between_i32(
            "ss_quantity",
            bucket * 20 + 1,
            bucket * 20 + 20,
        )),
    )
}

fn q09_filter_only_count_source(bucket: i32) -> SourceNode {
    let source_schema = Arc::new(Schema::new(vec![Field::new("ss_quantity", DataType::Int32, false)]));
    let file = LocalParquetFile::new("/tmp/store_sales.parquet")
        .with_stable_id("store_sales")
        .with_projected_row_group_bytes(vec![512 * 1024 * 1024], vec![512 * 1024 * 1024])
        .with_row_group_rows(vec![10_000_000]);
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(vec![file], source_schema, vec!["ss_quantity".to_string()])
            .with_column_roles(Vec::new(), vec!["ss_quantity".to_string()])
            .with_reader_predicate(between_i32("ss_quantity", bucket * 20 + 1, bucket * 20 + 20)),
    )
}

fn two_value_projection_filter_source() -> SourceNode {
    let source_schema =
        Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false), Field::new("b", DataType::Int32, false)]));
    let file = LocalParquetFile::new("/tmp/two-value-projection-filter.parquet")
        .with_stable_id("two-value-projection-filter")
        .with_projected_row_group_bytes(vec![512 * 1024 * 1024], vec![512 * 1024 * 1024])
        .with_row_group_rows(vec![10_000_000]);
    SourceNode::LocalParquet(LocalParquetSource::from_files(
        vec![file],
        source_schema,
        vec!["a".to_string(), "b".to_string()],
    ))
}

fn conflicting_ref_value_source(file_index: usize) -> SourceNode {
    let source_schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Float64, true)]));
    let file = LocalParquetFile::new("/tmp/conflicting-value-source.parquet")
        .with_stable_id("conflicting-value-source")
        .with_projected_row_group_bytes(vec![512 * 1024 * 1024], vec![512 * 1024 * 1024])
        .with_row_group_rows(vec![10_000_000]);
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(vec![file], source_schema, vec!["v".to_string()])
            .with_column_file_indices(vec![file_index], vec![file_index], Vec::new())
            .with_reader_predicate(Expr::binary(
                Expr::column("v"),
                BinaryOp::GtEq,
                Expr::literal(LiteralValue::Float64(0.0)),
            )),
    )
}

fn duplicate_named_source(name: &str, bucket: i32) -> SourceNode {
    let source_schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)]));
    let file = LocalParquetFile::new(format!("/tmp/{name}-duplicate-v.parquet"))
        .with_stable_id(name)
        .with_projected_row_group_bytes(vec![512 * 1024 * 1024], vec![512 * 1024 * 1024])
        .with_row_group_rows(vec![10_000_000]);
    SourceNode::LocalParquet(
        LocalParquetSource::from_files(vec![file], source_schema, vec!["v".to_string()]).with_reader_predicate(
            Expr::binary(Expr::column("v"), BinaryOp::GtEq, Expr::literal(LiteralValue::Int32(bucket))),
        ),
    )
}

fn q28_like_bucket_predicate(bucket: i32) -> Expr {
    let quantity_min = bucket * 5;
    let quantity_max = quantity_min + 5;
    let list_min = 10 + bucket * 20;
    let coupon_min = 1000 + bucket * 100;
    let cost_min = 30 + bucket * 10;
    Expr::binary(
        between_i32("ss_quantity", quantity_min, quantity_max),
        BinaryOp::And,
        Expr::binary(
            between_i32("ss_list_price", list_min, list_min + 10),
            BinaryOp::Or,
            Expr::binary(
                between_i32("ss_coupon_amt", coupon_min, coupon_min + 1000),
                BinaryOp::Or,
                between_i32("ss_wholesale_cost", cost_min, cost_min + 20),
            ),
        ),
    )
}

fn cross_join_scalar_branches(
    builder: &mut QueryPlanBuilder,
    branches: &[NodeId],
    branch_schemas: &[Arc<Schema>],
) -> NodeId {
    let mut current = branches[0];
    let mut current_fields = branch_schemas[0].fields().iter().map(|field| field.as_ref().clone()).collect::<Vec<_>>();
    for (branch, schema) in branches.iter().copied().zip(branch_schemas).skip(1) {
        let mut output_projection = Vec::new();
        for field in &current_fields {
            output_projection.push(JoinOutputColumn::left(
                ColumnRef::input(0, field.name().clone(), field.name().clone()),
                field.name().clone(),
            ));
        }
        for field in schema.fields() {
            output_projection.push(JoinOutputColumn::right(
                ColumnRef::input(1, field.name().clone(), field.name().clone()),
                field.name().clone(),
            ));
            current_fields.push(field.as_ref().clone());
        }
        let output_schema = Arc::new(Schema::new(current_fields.clone()));
        current = builder
            .add_join(
                current,
                branch,
                JoinSpec::new(JoinType::Inner, Vec::new()).with_output_projection(output_projection),
                output_schema,
            )
            .unwrap();
    }
    current
}

pub(super) fn nested_reader_predicate_with_declared_boolean_output_types() -> Expr {
    let date_lower = Expr::binary_with_output_type(
        Expr::column("inv_date_sk"),
        BinaryOp::GtEq,
        Expr::literal(LiteralValue::Int32(2_452_001)),
        DataType::Boolean,
    );
    let date_upper = Expr::binary_with_output_type(
        Expr::column("inv_date_sk"),
        BinaryOp::Lt,
        Expr::literal(LiteralValue::Int32(2_452_010)),
        DataType::Boolean,
    );
    let date_range = Expr::binary_with_output_type(date_lower, BinaryOp::And, date_upper, DataType::Boolean);
    let item_range = Expr::binary_with_output_type(
        Expr::column("inv_item_sk"),
        BinaryOp::GtEq,
        Expr::literal(LiteralValue::Int32(10)),
        DataType::Boolean,
    );
    Expr::binary_with_output_type(date_range, BinaryOp::Or, item_range, DataType::Boolean)
}

pub(super) fn assert_no_non_decimal_binary_output_types(expr: &Expr, message: &str) {
    match expr {
        Expr::Binary { left, op, right, output_type } => {
            assert!(
                output_type.is_none()
                    || (*op == BinaryOp::Divide
                        && output_type
                            .as_ref()
                            .is_some_and(|data_type| matches!(data_type, DataType::Decimal128(_, _)))),
                "{message}: {expr}"
            );
            assert_no_non_decimal_binary_output_types(left, message);
            assert_no_non_decimal_binary_output_types(right, message);
        },
        Expr::Not(inner)
        | Expr::IsNull(inner)
        | Expr::IsNotNull(inner)
        | Expr::Cast { expr: inner, .. }
        | Expr::TryCast { expr: inner, .. }
        | Expr::Like { expr: inner, .. }
        | Expr::Substring { expr: inner, .. }
        | Expr::Trim { expr: inner, .. }
        | Expr::LTrim { expr: inner, .. }
        | Expr::RTrim { expr: inner, .. }
        | Expr::StringContains { expr: inner, .. }
        | Expr::StartsWith { expr: inner, .. }
        | Expr::EndsWith { expr: inner, .. }
        | Expr::Lower(inner)
        | Expr::Upper(inner)
        | Expr::StringLength { expr: inner, .. }
        | Expr::RegexpReplace { expr: inner, .. }
        | Expr::StringFunction { expr: inner, .. }
        | Expr::ListFunction { expr: inner, .. }
        | Expr::Abs(inner)
        | Expr::UnaryMath { expr: inner, .. }
        | Expr::Round { expr: inner, .. }
        | Expr::Extract { expr: inner, .. }
        | Expr::DateTrunc { expr: inner, .. }
        | Expr::Alias { expr: inner, .. } => assert_no_non_decimal_binary_output_types(inner, message),
        Expr::Concat(exprs) | Expr::Extremum { exprs, .. } => {
            for expr in exprs {
                assert_no_non_decimal_binary_output_types(expr, message);
            }
        },
        Expr::InList { expr, list, .. } => {
            assert_no_non_decimal_binary_output_types(expr, message);
            for expr in list {
                assert_no_non_decimal_binary_output_types(expr, message);
            }
        },
        Expr::IsDistinctFrom { left, right } | Expr::IsNotDistinctFrom { left, right } => {
            assert_no_non_decimal_binary_output_types(left, message);
            assert_no_non_decimal_binary_output_types(right, message);
        },
        Expr::Case { branches, else_expr } => {
            for branch in branches {
                assert_no_non_decimal_binary_output_types(&branch.when, message);
                assert_no_non_decimal_binary_output_types(&branch.then, message);
            }
            assert_no_non_decimal_binary_output_types(else_expr, message);
        },
        Expr::Column(_) | Expr::Literal(_) => {},
    }
}

#[test]
fn native_optimizer_keeps_scalar_count_members_apart_when_their_projections_differ() {
    // Each member counts rows where `r > 0`, and `r` is `x + y` in one member
    // and `x * y` in the other. The filters read the same name, so only the
    // projections below them tell the members apart.
    let mut builder = QueryPlanBuilder::new();
    let count_schema = Arc::new(Schema::new(vec![Field::new("count", DataType::Int64, false)]));
    let mut counts = Vec::new();
    for (bucket, op) in [(1, BinaryOp::Add), (2, BinaryOp::Multiply)] {
        let fact = builder.add_source(estimated_local_source_with_stable_id_and_predicate(
            "store_sales",
            "store_sales",
            &["bucket", "x", "y"],
            512 * 1024 * 1024,
            10_000_000,
            Expr::binary(Expr::column("bucket"), BinaryOp::Eq, Expr::literal(LiteralValue::Int32(bucket))),
        ));
        let projected = builder
            .add_projection(
                fact,
                vec![
                    ProjectionOutput::new(
                        Expr::binary(Expr::column("x"), op, Expr::column("y")),
                        Field::new("r", DataType::Int32, true),
                    ),
                    ProjectionOutput::new(
                        Expr::literal(LiteralValue::Int64(1)),
                        Field::new("one", DataType::Int64, false),
                    ),
                ],
            )
            .unwrap();
        let filtered = builder
            .add_filter(projected, Expr::binary(Expr::column("r"), BinaryOp::Gt, Expr::literal(LiteralValue::Int32(0))))
            .unwrap();
        counts.push(
            builder
                .add_aggregate(
                    filtered,
                    AggregateSpec::new(
                        Vec::new(),
                        vec![AggregateExpr::new(AggregateFunction::Count, Expr::column("one"), "count")],
                    ),
                    Arc::clone(&count_schema),
                )
                .unwrap(),
        );
    }
    let union = builder.add_union(counts, count_schema).unwrap();
    let plan = builder.finish_gpu_resident(union).unwrap();

    let result = optimize_query_plan(
        plan,
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    let diagnostics = &result.diagnostics.shared_subplan_materialization;
    assert_eq!(diagnostics.applied_count, 0, "{diagnostics:?}");
}
