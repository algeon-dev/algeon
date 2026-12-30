use super::*;

#[test]
fn native_optimizer_entry_point_reports_skipped_shared_resident_candidate() {
    let plan = single_source_plan();

    let result = optimize_query_plan(
        plan.clone(),
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    assert!(!result.changed());
    assert_eq!(result.diagnostics.shared_resident_extraction.considered_count, 1);
    assert_eq!(result.diagnostics.shared_resident_extraction.extracted_count, 0);
    assert_eq!(result.diagnostics.shared_resident_extraction.candidates.len(), 1);
    assert_eq!(
        result.diagnostics.shared_resident_extraction.candidates[0].decision,
        SharedResidentExtractionDecision::Skipped
    );
    assert_eq!(
        result.diagnostics.shared_resident_extraction.candidates[0].reason,
        SharedResidentExtractionReason::NotRepeated
    );
    assert_eq!(result.diagnostics.semijoin_reduction.considered_count, 0);
    assert_eq!(result.diagnostics.semijoin_reduction.applied_count, 0);
    assert!(result.diagnostics.semijoin_reduction.candidates.is_empty());
}

#[test]
fn native_optimizer_options_can_disable_semijoin_reduction_pass() {
    let plan = single_source_plan();
    let options = NativeOptimizerOptions::disabled();

    let result = optimize_query_plan(
        plan.clone(),
        &options,
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap();

    assert!(!options.projection_simplification.enabled);
    assert!(!options.semijoin_reduction.enabled);
    assert!(!options.count_non_null_column_pruning.enabled);
    assert_eq!(result.plan, plan);
    assert_eq!(result.change, NativeOptimizerChange::Unchanged);
    assert_eq!(result.diagnostics.shared_resident_extraction.considered_count, 1);
    assert_eq!(result.diagnostics.shared_resident_extraction.extracted_count, 0);
}
