//! Ordered native-to-DataFusion metric contract.

// This is the single ordered source for public names, recorder field identifiers,
// DataFusion registration type/category, and native-to-DataFusion recording ids.
// Keep entries in public contract order; consumers parse that order verbatim.
macro_rules! for_each_native_algeon_metric {
    ($macro:ident) => {
        $macro! {
            input_batches: rows,
            input_rows: rows,
            gpu_resident_input_handoffs: rows(boundary),
            host_to_device_uploads: rows(boundary),
            host_to_device_uploaded_rows: rows(boundary),
            host_to_device_uploaded_bytes: bytes(boundary),
            device_to_host_materializations: rows(boundary),
            device_to_host_materialized_rows: rows(boundary),
            device_to_host_materialized_bytes: bytes(boundary),
            device_to_device_copies: rows(boundary),
            device_to_device_copied_bytes: bytes(boundary),
            admission_sequence: rows(admission),
            admission_sequence_observed: rows(observed),
            admission_wait_time: timer(admission),
            admission_wait_time_observed: rows(observed),
            device_ordinal: rows(admission),
            device_ordinal_observed: rows(observed),
            query_grant_bytes: bytes(admission),
            query_grant_bytes_observed: rows(observed),
            max_task_observed_peak_bytes: bytes(optional max_task_observed_peak_bytes_observed),
            max_task_observed_peak_bytes_observed: rows(observed),
            max_task_retained_bytes: bytes(optional max_task_retained_bytes_observed),
            max_task_retained_bytes_observed: rows(observed),
            native_graph_claim_calibration_rows: rows(len graph_claim_calibration_rows),
            native_graph_runtime_rows: rows(labelled record_graph_runtime_rows),
            native_vector_index_cache_rows: rows(labelled record_vector_index_cache_rows),
            native_gpu_function_rows: rows(call),
            native_task_operator_rows: rows(labelled record_task_operator_rows),
            native_task_runtime_rows: rows(labelled record_task_runtime_rows),
            native_dynamic_filter_runtime_rows: rows(labelled record_dynamic_filter_runtime_rows),
            native_source_read_runtime_rows: rows(labelled record_source_read_runtime_rows),
            native_lakehouse_cache_fill_event_snapshot_rows: rows(labelled record_lakehouse_cache_fill_event_rows),
            peak_device_memory_bytes: bytes(optional),
            resident_dataframe_peak_bytes: bytes(optional resident_dataframe_peak_bytes_observed),
            resident_dataframe_peak_bytes_observed: rows(observed),
            allocator_high_water_bytes: bytes(optional allocator_high_water_bytes_observed),
            allocator_high_water_bytes_observed: rows(observed),
            source_chunks_planned: rows,
            source_chunks_attempted: rows,
            source_chunks_committed: rows,
            source_chunks_retried: rows,
            source_read_prefetches_started: rows,
            source_read_prefetches_completed: rows,
            source_read_prefetches_skipped: rows,
            source_read_prefetches_abandoned: rows,
            row_groups_planned: rows,
            row_groups_committed: rows,
            partial_aggregate_count: rows,
            partial_aggregate_input_rows: rows,
            partial_aggregate_rows: rows,
            partial_aggregate_retained_bytes: bytes,
            final_merge_attempts: rows,
            final_merge_levels: rows,
            final_merge_max_fan_in: rows,
            compiled_pipeline_attempts: rows,
            compiled_pipeline_tasks_executed: rows,
            compiled_pipeline_host_arrow_sinks: rows,
            parquet_files: rows,
            parquet_bytes_known: bytes,
            row_groups_selected: rows,
            read_columns: rows,
            retry_count: rows,
            retry_resource_exhausted_count: rows,
            host_spilled_batches: rows,
            host_spilled_bytes: bytes,
            host_restored_bytes: bytes,
            dynamic_filter_produced_count: rows,
            dynamic_filter_skipped_count: rows,
            dynamic_filter_applied_count: rows,
            dynamic_filter_row_groups_pruned: rows,
            dynamic_filter_source_bytes_pruned: bytes,
            dynamic_filter_reader_predicate_rows_before: rows,
            dynamic_filter_reader_predicate_rows_after: rows,
            dynamic_filter_reader_predicate_rows_filtered: rows,
            dynamic_filter_post_decode_rows_before: rows,
            dynamic_filter_post_decode_rows_after: rows,
            dynamic_filter_post_decode_rows_filtered: rows,
            dynamic_filter_source_post_decode_rows_filtered: rows,
            dynamic_filter_filter_post_decode_rows_filtered: rows,
            dynamic_filter_join_probe_post_decode_rows_filtered: rows,
            hash_join_build_count: rows,
            filtered_join_build_count: rows,
            one_shot_join_count: rows,
            hash_join_hash_table_bytes: bytes,
            filtered_join_hash_table_bytes: bytes,
            filtered_join_probe_state_bytes: bytes,
            mixed_join_size_data_bytes: bytes,
            one_shot_join_index_bytes: bytes,
            one_shot_join_materialization_bytes: bytes,
            one_shot_join_output_bytes: bytes,
            join_gather_map_bytes: bytes,
            native_aggregate_strategy_rows: rows(labelled record_aggregate_strategy_rows),
            native_join_strategy_rows: rows(labelled record_join_strategy_rows),
            source_metadata_load_time: timer,
            source_read_queue_wait_time: timer,
            parquet_read_time: timer,
            source_read_time: timer,
            operator_time: timer,
            chunk_operator_time: timer,
            final_merge_time: timer,
            final_sort_time: timer,
            materialization_time: timer,
            host_spill_time: timer,
            host_restore_time: timer,
            host_pin_time: timer,
            native_plan_task_mapping_rows: rows(labelled record_plan_task_mapping_rows),
            attempt_report_rows: rows(attempt),
        }
    };
}

pub(super) use for_each_native_algeon_metric;

macro_rules! define_contract {
    ($( $field:ident: $kind:ident $(($($source:ident)+))?, )*) => {
        /// Stable public DataFusion metric-name contract exposed by native cuDF execution plans.
        ///
        /// Every name is registered as a DataFusion `MetricType::Summary` metric. Timer names
        /// use DataFusion `Time` storage in nanoseconds; all other entries use `Count` storage.
        pub const NATIVE_ALGEON_DATAFUSION_METRIC_NAMES: &[&str] = &[$(stringify!($field)),*];

        /// Generated recording identifiers for labelled summary rows.
        ///
        /// Recorders call these accessors and do not repeat public metric-name literals.
        /// The ordered macro emits one accessor per public metric; only the labelled-row
        /// recorders read them.
        #[expect(dead_code, reason = "macro emits one accessor per contract entry; subset is referenced")]
        pub(super) mod metric_name {
            $(
                pub(in crate::native_exec::metrics) const fn $field() -> &'static str {
                    stringify!($field)
                }
            )*
        }
    };
}

for_each_native_algeon_metric!(define_contract);

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use query_runtime::metrics::QueryMetrics;

    use super::NATIVE_ALGEON_DATAFUSION_METRIC_NAMES;

    #[test]
    fn public_contract_names_exactly_match_engine_native_metric_descriptors() {
        let mut names = QueryMetrics::descriptors().iter().map(|descriptor| descriptor.name).collect::<BTreeSet<_>>();
        for projection in [
            "admission_sequence",
            "admission_sequence_observed",
            "admission_wait_time",
            "admission_wait_time_observed",
            "device_ordinal",
            "device_ordinal_observed",
            "query_grant_bytes",
            "query_grant_bytes_observed",
            "native_lakehouse_cache_fill_event_snapshot_rows",
            "native_gpu_function_rows",
            "attempt_report_rows",
        ] {
            assert!(names.insert(projection), "duplicate adapter projection: {projection}");
        }
        assert_eq!(names, NATIVE_ALGEON_DATAFUSION_METRIC_NAMES.iter().copied().collect());
    }
}
