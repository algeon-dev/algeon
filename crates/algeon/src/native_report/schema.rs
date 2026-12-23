//! TSV column-order constants for native planning, execution, and fallback reports.

/// Fallback-pressure TSV header.
pub const NATIVE_FALLBACK_PRESSURE_TSV_HEADER: &str = "query_id\tphysical_root\tphysical_shape\tnative_candidate_shape\tnative_candidate_shape_family\toutcome\treason_code\tunsupported_category\tjoin_diagnostics\tsource_diagnostics\trejected_before_execution";

/// Planning-report TSV header. Nested row columns use stable key/value escaping.
pub const NATIVE_DATAFUSION_PLANNING_TSV_HEADER: &str = "query_id\tphysical_root\tphysical_shape\tnative_candidate_shape\tnative_candidate_shape_family\toutcome\treason_code\tunsupported_category\tcapability_decision_rows\tcapability_compiled_graphs\tnative_optimizer\tedge_normalize_inserted\tjoin_diagnostics\tsource_diagnostics\tpost_native_plan_root\tpost_native_execution_path\tnative_plan_fragment_count\thost_datafusion_boundary_count\trejected_before_execution";

/// Execution-report TSV header. Byte columns are bytes unless a name says otherwise.
pub const NATIVE_DATAFUSION_EXECUTION_TSV_HEADER: &str = concat!(
    "query_id\tphysical_root\tphysical_shape\tnative_candidate_shape\tnative_candidate_shape_family\t",
    "planning_outcome\treason_code\tunsupported_category\tcapability_decision_rows\t",
    "capability_compiled_graphs\tpost_native_plan_root\tpost_native_execution_path\t",
    "native_plan_fragment_count\thost_datafusion_boundary_count\trejected_before_execution\t",
    "admission_sequence\tadmission_wait_ms\tdevice_ordinal\tquery_grant_bytes\t",
    "native_runtime_started\truntime_outcome\truntime_failure\toutput_batches\toutput_rows\toutput_bytes\t",
    "gpu_resident_input_handoffs\thost_to_device_uploads\thost_to_device_uploaded_rows\t",
    "host_to_device_uploaded_bytes\tdevice_to_host_materializations\tdevice_to_host_materialized_rows\t",
    "device_to_host_materialized_bytes\tdevice_to_device_copies\tdevice_to_device_copied_bytes\t",
    "parquet_files\tparquet_bytes_known\trow_groups_selected\tread_columns\tresident_dataframe_peak_bytes\t",
    "allocator_high_water_bytes\tmax_task_observed_peak_bytes\tmax_task_retained_bytes\tgraph_runtime_rows\t",
    "vector_index_cache_rows\tgpu_function_rows\t",
    "task_operator_rows\ttask_runtime_rows\tdynamic_filter_produced_count\tdynamic_filter_skipped_count\t",
    "dynamic_filter_applied_count\tdynamic_filter_row_groups_pruned\tdynamic_filter_source_bytes_pruned\t",
    "dynamic_filter_reader_predicate_rows_before\tdynamic_filter_reader_predicate_rows_after\t",
    "dynamic_filter_reader_predicate_rows_filtered\tdynamic_filter_post_decode_rows_before\t",
    "dynamic_filter_post_decode_rows_after\tdynamic_filter_post_decode_rows_filtered\t",
    "dynamic_filter_source_post_decode_rows_filtered\tdynamic_filter_filter_post_decode_rows_filtered\t",
    "dynamic_filter_join_probe_post_decode_rows_filtered\tdynamic_filter_post_decode_reduction_stage\t",
    "dynamic_filter_measured_reduction_status\tdynamic_filter_work_avoidance_status\tdynamic_filter_runtime_rows\t",
    "source_chunks_planned\tsource_chunks_attempted\tsource_chunks_committed\tsource_chunks_retried\t",
    "source_read_prefetches_started\tsource_read_prefetches_completed\tsource_read_prefetches_skipped\t",
    "source_read_prefetches_abandoned\trow_groups_planned\trow_groups_committed\t",
    "partial_aggregate_count\tpartial_aggregate_input_rows\tpartial_aggregate_rows\t",
    "partial_aggregate_retained_bytes\tfinal_merge_attempts\tfinal_merge_levels\tfinal_merge_max_fan_in\t",
    "retry_count\tretry_resource_exhausted_count\thost_spilled_batches\thost_spilled_bytes\t",
    "host_restored_bytes\thost_spill_ms\thost_restore_ms\thost_pin_ms\thash_join_build_count\t",
    "filtered_join_build_count\tone_shot_join_count\t",
    "hash_join_hash_table_bytes\tfiltered_join_hash_table_bytes\tfiltered_join_probe_state_bytes\t",
    "mixed_join_size_data_bytes\tone_shot_join_index_bytes\tone_shot_join_materialization_bytes\t",
    "one_shot_join_output_bytes\tjoin_gather_map_bytes\taggregate_strategy_rows\tjoin_strategy_rows\t",
    "source_diagnostics\tlakehouse_cache_fill_event_snapshot_rows\tplan_task_mapping_rows",
);

/// Shape-family sentinel used when no supported native plan family was found.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_UNSUPPORTED_NATIVE_PHYSICAL_PLAN: &str = "unsupported_native_physical_plan";
/// Shape family for sort over a local Parquet aggregate.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_SORT_LOCAL_PARQUET_AGGREGATE: &str = "sort_local_parquet_aggregate";
/// Shape family for sort/fetch over a local Parquet aggregate.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_SORT_FETCH_LOCAL_PARQUET_AGGREGATE: &str = "sort_fetch_local_parquet_aggregate";
/// Shape family for sort-preserving merge/fetch over distributed local Parquet aggregates.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_SORT_PRESERVING_MERGE_FETCH_LOCAL_PARQUET_DISTRIBUTED_AGGREGATE: &str =
    "sort_preserving_merge_fetch_local_parquet_distributed_aggregate";
/// Shape family for projected global aggregate over local Parquet input.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_PROJECTED_GLOBAL_LOCAL_PARQUET_AGGREGATE: &str =
    "projected_global_local_parquet_aggregate";
/// Shape family for projected global aggregate over distributed local Parquet input.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_PROJECTED_GLOBAL_LOCAL_PARQUET_DISTRIBUTED_AGGREGATE: &str =
    "projected_global_local_parquet_distributed_aggregate";
/// Shape family for sort/fetch over hash-join aggregate input.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_SORT_FETCH_HASH_JOIN_AGGREGATE: &str = "sort_fetch_hash_join_aggregate";
/// Shape family for sort over hash-join aggregate input.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_SORT_HASH_JOIN_AGGREGATE: &str = "sort_hash_join_aggregate";
/// Shape family for projected global aggregate over hash-join input.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_PROJECTED_GLOBAL_HASH_JOIN_AGGREGATE: &str =
    "projected_global_hash_join_aggregate";
/// Shape family for sort over mixed hash/nested-loop join aggregate input.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_SORT_MIXED_HASH_NESTED_LOOP_JOIN_AGGREGATE: &str =
    "sort_mixed_hash_nested_loop_join_aggregate";
/// Shape family for sort/fetch over hash-join input without aggregate.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_SORT_FETCH_HASH_JOIN_INPUT: &str = "sort_fetch_hash_join_input";
/// Shape family for sort over hash-join input without aggregate.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_SORT_HASH_JOIN_INPUT: &str = "sort_hash_join_input";
/// Shape family for sort over mixed hash/nested-loop join input without aggregate.
pub const NATIVE_CANDIDATE_SHAPE_FAMILY_SORT_MIXED_HASH_NESTED_LOOP_JOIN_INPUT: &str =
    "sort_mixed_hash_nested_loop_join_input";
