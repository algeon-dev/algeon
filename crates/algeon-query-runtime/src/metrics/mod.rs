//! Query execution metrics and stable diagnostic event rows.
//!
//! Byte counters are device bytes unless the field name explicitly says host,
//! Arrow, or Parquet compressed bytes.

use std::{collections::BTreeMap, time::Duration};

use crate::observability::graph_observation::GraphMeasuredPeakRow;

mod aggregate;
mod backend_descriptor;
mod boundary;
mod correlation;
mod descriptor;
mod dynamic_filter;
mod graph;
mod join;
mod json;
mod memory;
mod operator;
mod source_read;
mod task;
mod vector_index;

use correlation::inherited_query_id;
pub(crate) use query_planning::correlation::CompiledTaskId;
use query_planning::correlation::{QueryId, TraceId};

pub(crate) use self::{
    aggregate::AggregateStrategyDecisionMetrics,
    correlation::PlanTaskMapping,
    dynamic_filter::DynamicFilterRuntimeMetrics,
    task::{TaskOperatorMetrics, TaskRuntimeMetrics},
};
pub use self::{
    backend_descriptor::{
        BACKEND_ATTEMPT_DURATION_BUCKETS_NS, BACKEND_FUNCTION_DURATION_BUCKETS_NS, BACKEND_METRIC_DESCRIPTORS,
        BackendDurationProjectionError, BackendMetric, BackendMetricDescriptor, BackendMetricKind, BackendMetricLabel,
        BackendMetricUnit, BackendMetricUpdatePoint, backend_metric_descriptors, project_backend_duration_histogram,
    },
    boundary::BoundaryMetrics,
    descriptor::{MetricAggregation, MetricDescriptor, MetricDirection, MetricUnit},
    dynamic_filter::DynamicFilterSourceSnapshot,
    graph::GraphAlgorithmRuntimeMetrics,
    join::{JoinOperatorMetrics, JoinStrategyDecisionMetrics},
    json::QUERY_METRICS_JSON_SCHEMA,
    operator::OperatorMetrics,
    source_read::{SourceReadParquetEvidenceMetrics, SourceReadRuntimeMetrics},
    task::BudgetedExecutionEvent,
    vector_index::{
        VectorExactSearch, VectorIndexCacheOutcome, VectorIndexCacheRow, VectorRowFilterCounts, VectorShardPosition,
    },
};
use crate::observability::{LakehouseCacheFillEventSnapshot, MetricsCaptureMode, MetricsCompleteness};

/// Query-scoped metrics accumulated during native execution.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueryMetrics {
    /// Query-wide diagnostic correlation id.
    pub query_id: QueryId,
    /// Optional parent trace id.
    pub trace_id: Option<TraceId>,
    /// Data-boundary transfer counters.
    pub boundary: BoundaryMetrics,
    /// Operator-level metric rows in observation order.
    pub operators: Vec<OperatorMetrics>,
    /// Graph algorithm runtime rows in observation order.
    pub graph_algorithm_runtime_rows: Vec<GraphAlgorithmRuntimeMetrics>,
    /// Fixed-shape measured graph-execution peak rows in observation order.
    /// These are diagnostic projections and never form admission evidence.
    pub graph_claim_calibration_rows: Vec<GraphMeasuredPeakRow>,
    /// Resident index cache outcomes of vector searches in observation order.
    pub vector_index_cache_rows: Vec<VectorIndexCacheRow>,
    /// Join-strategy diagnostics captured during planning/execution.
    pub join_strategy_decisions: Vec<JoinStrategyDecisionMetrics>,
    /// Aggregate-strategy diagnostics captured during planning/execution.
    pub aggregate_strategy_decisions: Vec<AggregateStrategyDecisionMetrics>,
    /// Dynamic-filter runtime event rows in observation order.
    pub dynamic_filter_runtime_rows: Vec<DynamicFilterRuntimeMetrics>,
    /// Source-read runtime event rows in observation order.
    pub source_read_runtime_rows: Vec<SourceReadRuntimeMetrics>,
    /// Background lakehouse cache-fill completions this plan execution
    /// carries: those its owner retained since the previous plan froze.
    pub lakehouse_cache_fill_events: Vec<LakehouseCacheFillEventSnapshot>,
    /// Number of input batches observed by native execution.
    pub input_batches: u64,
    /// Number of input rows observed by native execution.
    pub input_rows: u64,
    /// Backward-compatible alias for `resident_dataframe_peak_bytes`.
    ///
    /// This is not an allocator high-water mark.
    pub peak_device_memory_bytes: Option<u64>,
    /// Peak bytes retained by resident cudf DataFrames.
    pub resident_dataframe_peak_bytes: Option<u64>,
    /// Allocation high-water bytes of the attempt's allocation domain when the
    /// plan execution ended. Absent without an admitted attempt.
    pub allocator_high_water_bytes: Option<u64>,
    /// Largest lower-level budgeted cuDF peak reported by a task-like operation.
    pub max_task_observed_peak_bytes: Option<u64>,
    /// Largest retained byte count reported by a task-like lower-level cuDF operation.
    pub max_task_retained_bytes: Option<u64>,
    #[doc(hidden)]
    pub task_kind_by_compiled_task_id: BTreeMap<String, String>,
    /// Metrics aggregated by task operator kind.
    pub task_operator_metrics: BTreeMap<String, TaskOperatorMetrics>,
    /// Metrics keyed by compiled pipeline task id.
    pub task_runtime_metrics: BTreeMap<String, TaskRuntimeMetrics>,
    /// Query-local mapping rows between native plan nodes and compiled tasks.
    pub plan_task_mapping_rows: Vec<PlanTaskMapping>,
    /// Optional frontend physical-plan shape used to annotate plan/task mapping rows.
    pub plan_task_mapping_datafusion_shape: Option<String>,
    /// Successful lower-level cuDF calls that returned an execution-budget report.
    ///
    /// Token-routed operations without a report-returning cuDF API may still attach budget failure
    /// facts on errors, but they do not synthesize success events here.
    pub budgeted_execution_events: Vec<BudgetedExecutionEvent>,
    /// Source chunks produced by native source planning.
    pub source_chunks_planned: u64,
    /// Includes both first attempts and retries.
    pub source_chunks_attempted: u64,
    /// Source chunks whose native read committed successfully.
    pub source_chunks_committed: u64,
    /// Additional source chunk attempts after recoverable resource failures.
    pub source_chunks_retried: u64,
    /// Source prefetch jobs submitted to workers.
    pub source_read_prefetches_started: u64,
    /// Source prefetch jobs that returned completed read results.
    pub source_read_prefetches_completed: u64,
    /// Source prefetch opportunities skipped before a job was started.
    pub source_read_prefetches_skipped: u64,
    /// Started source prefetches abandoned before their result was consumed.
    pub source_read_prefetches_abandoned: u64,
    /// Row groups planned across source chunks.
    pub row_groups_planned: u64,
    /// Row groups committed across source chunks.
    pub row_groups_committed: u64,
    /// Number of partial aggregate tasks.
    pub partial_aggregate_count: u64,
    /// Input rows consumed by partial aggregates.
    pub partial_aggregate_input_rows: u64,
    /// Rows produced by partial aggregates.
    pub partial_aggregate_rows: u64,
    /// Peak retained bytes from partial aggregate outputs.
    pub partial_aggregate_retained_bytes: u64,
    /// Native final aggregate merge attempts, including bounded retries.
    pub final_merge_attempts: u64,
    /// Aggregate merge levels executed over retained partial results.
    pub final_merge_levels: u64,
    /// Largest fan-in observed across final-merge levels.
    pub final_merge_max_fan_in: u64,
    /// Failed units of work that bounded operators replaced with smaller units
    /// and retried.
    pub retry_count: u64,
    /// Query-cap rejections that reached a bounded retry boundary, whether or
    /// not the boundary could retry. A rejection that an inner boundary could
    /// not recover from counts again at each enclosing boundary.
    pub retry_resource_exhausted_count: u64,
    /// Batches moved from device memory to pinned host memory.
    pub host_spilled_batches: u64,
    /// Bytes copied from device memory to pinned host memory by those moves.
    pub host_spilled_bytes: u64,
    /// Bytes copied from pinned host memory back to device memory.
    pub host_restored_bytes: u64,
    /// Number of cuDF hash-join tables built during this query: one per
    /// reusable hash join, and one per partition table a partitioned hash join
    /// builds, whether it keeps the table or drops it after one probe piece.
    pub hash_join_build_count: u64,
    /// Number of reusable cuDF filtered-join artifacts built during this query.
    pub filtered_join_build_count: u64,
    /// Number of one-shot keyed equality joins executed during this query.
    pub one_shot_join_count: u64,
    /// Unique device bytes retained by reusable cuDF hash-join build artifacts
    /// and by the partition tables partitioned hash joins keep across probe
    /// pieces.
    ///
    /// The value is recorded when an artifact is constructed. Reusing an artifact
    /// does not record it again, and a partition table dropped after one probe
    /// piece records nothing.
    pub hash_join_hash_table_bytes: u64,
    /// Unique device bytes retained by reusable cuDF filtered-join build artifacts.
    ///
    /// The value is recorded when an artifact is constructed. Reusing an artifact
    /// does not record it again.
    pub filtered_join_hash_table_bytes: u64,
    /// Unique device bytes retained by filtered-join probe states.
    pub filtered_join_probe_state_bytes: u64,
    /// Unique device bytes retained by mixed inner/left join size-data states.
    pub mixed_join_size_data_bytes: u64,
    /// Device bytes retained by one-shot join index maps while materializing output.
    pub one_shot_join_index_bytes: u64,
    /// Upper bounds of the bytes one-shot joins materialize, summed over the
    /// joins that have a bound. A join with a residual predicate counts its
    /// candidate pairs. A join that materializes a list of strings has no
    /// bound and is not in the sum. No bytes are reserved.
    pub one_shot_join_materialization_bytes: u64,
    /// Observed device bytes of one-shot join output frames.
    pub one_shot_join_output_bytes: u64,
    /// Number of Parquet files observed by source reads.
    pub parquet_files: u64,
    /// Sum of known Parquet file bytes.
    pub parquet_bytes_known: u64,
    /// Row groups selected by source reads.
    pub row_groups_selected: u64,
    /// Physical read columns selected by source reads.
    pub read_columns: u64,
    /// Time spent loading source metadata.
    pub source_metadata_load_time: Duration,
    /// Time spent waiting in the source-read queue.
    pub source_read_queue_wait_time: Duration,
    /// Time spent inside Parquet read calls.
    pub parquet_read_time: Duration,
    /// Time spent in source-read orchestration.
    pub source_read_time: Duration,
    /// Time spent in non-source operators.
    pub operator_time: Duration,
    /// Time spent in per-chunk operators.
    pub chunk_operator_time: Duration,
    /// Time spent in final merge operators.
    pub final_merge_time: Duration,
    /// Time spent in final sort operators.
    pub final_sort_time: Duration,
    /// Time spent materializing final outputs.
    pub materialization_time: Duration,
    /// Time spent copying batches to pinned host memory, from the first copy
    /// until the device buffers could be released. Excludes
    /// [`Self::host_pin_time`].
    pub host_spill_time: Duration,
    /// Time spent copying batches from pinned host memory back to device memory.
    pub host_restore_time: Duration,
    /// Time spent pinning new host memory for moved batches.
    pub host_pin_time: Duration,
    /// Bounded queries whose capability-admitted graph was accepted by the
    /// compiled-pipeline executor before execution started.
    pub compiled_pipeline_attempts: u64,
    /// Compiled-pipeline tasks completed by the scheduler.
    pub compiled_pipeline_tasks_executed: u64,
    /// Host Arrow sink boundaries materialized by the compiled-pipeline executor.
    pub compiled_pipeline_host_arrow_sinks: u64,
    /// Dynamic-filter payloads successfully produced.
    pub dynamic_filter_produced_count: u64,
    /// Dynamic-filter routes whose producers completed without a usable payload.
    pub dynamic_filter_skipped_count: u64,
    /// Dynamic-filter payloads applied to a runtime consumer.
    pub dynamic_filter_applied_count: u64,
    /// Row groups removed from source reads by dynamic filters.
    pub dynamic_filter_row_groups_pruned: u64,
    /// Estimated source-read bytes removed by dynamic filters.
    pub dynamic_filter_source_bytes_pruned: u64,
    /// Source rows selected before dynamic reader predicates were applied.
    ///
    /// Counted once per source chunk even when several dynamic-filter routes
    /// merge into one reader predicate; query-level totals do not double count.
    pub dynamic_filter_reader_predicate_rows_before: u64,
    /// Source rows materialized after dynamic reader predicates were applied.
    ///
    /// Counted once per source chunk, matching
    /// [`Self::dynamic_filter_reader_predicate_rows_before`].
    pub dynamic_filter_reader_predicate_rows_after: u64,
    /// Source rows removed by dynamic reader predicates.
    ///
    /// Counted once per source chunk and only when both before/after row counts
    /// are known.
    pub dynamic_filter_reader_predicate_rows_filtered: u64,
    /// Materialized rows before post-decode dynamic filters were applied.
    ///
    /// Counted once per post-decode filter application or stream chunk.
    pub dynamic_filter_post_decode_rows_before: u64,
    /// Materialized rows after post-decode dynamic filters were applied.
    ///
    /// Counted once per post-decode filter application or stream chunk.
    pub dynamic_filter_post_decode_rows_after: u64,
    /// Materialized rows removed by post-decode dynamic filters.
    ///
    /// Counted once per post-decode filter application or stream chunk and
    /// only when both before/after row counts are known.
    pub dynamic_filter_post_decode_rows_filtered: u64,
    /// Materialized rows removed by source-adjacent post-decode dynamic filters.
    pub dynamic_filter_source_post_decode_rows_filtered: u64,
    /// Materialized rows removed by filter-operator post-decode dynamic filters.
    pub dynamic_filter_filter_post_decode_rows_filtered: u64,
    /// Materialized rows removed by hash-join-probe post-decode dynamic filters.
    pub dynamic_filter_join_probe_post_decode_rows_filtered: u64,
    /// Where this value's owner-projected metrics came from and what they can
    /// claim. `None` means no observation owner has projected into it.
    pub projection: Option<MetricsProjection>,
    /// Join gather-map bytes across every recorded operator. Kept as a total
    /// because operator rows are retained under a bound and may be incomplete.
    pub join_gather_map_bytes: u64,
}

/// Provenance and completeness of metrics projected from an observation owner.
///
/// A `QueryMetrics` is a detached value: editing it never writes back to the
/// runtime. This records which checkpoint it was projected from, so a consumer
/// can tell a complete report from a truncated or uncaptured one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetricsProjection {
    /// Revision of the one checkpoint this value was projected from, or `None`
    /// once projections from several checkpoints were merged into it.
    pub(crate) revision: Option<u64>,
    /// Whether that checkpoint's owner had already sealed.
    pub(crate) sealed: bool,
    /// Capture and retention completeness inherited from the source checkpoint.
    pub completeness: MetricsCompleteness,
}

impl MetricsProjection {
    /// Combines two projections so the result never claims more than either:
    /// detail is disabled if either side was, and losses and saturation add up.
    fn merged(self, other: Self) -> Self {
        let capture_mode = match (self.completeness.capture_mode, other.completeness.capture_mode) {
            (MetricsCaptureMode::Bounded, MetricsCaptureMode::Bounded) => MetricsCaptureMode::Bounded,
            _ => MetricsCaptureMode::Disabled,
        };
        let detail_rows_dropped =
            self.completeness.detail_rows_dropped.saturating_add(other.completeness.detail_rows_dropped);
        Self {
            revision: None,
            sealed: self.sealed && other.sealed,
            completeness: MetricsCompleteness {
                capture_mode,
                detail_rows_dropped,
                truncated: self.completeness.truncated || other.completeness.truncated,
                totals_saturated: self.completeness.totals_saturated || other.completeness.totals_saturated,
            },
        }
    }
}

impl QueryMetrics {
    /// Creates empty metrics for a query id minted or supplied by the caller.
    pub fn new(query_id: impl Into<QueryId>) -> Self {
        Self { query_id: query_id.into(), ..Default::default() }
    }

    /// Returns the query-wide diagnostic correlation id.
    pub fn query_id(&self) -> &QueryId {
        &self.query_id
    }

    /// Assigns a query id to this metrics value and any already-collected runtime rows.
    pub fn set_query_id(&mut self, query_id: impl Into<QueryId>) {
        self.query_id = query_id.into();
        self.stamp_existing_rows_with_query_id();
    }

    /// Consumes this metrics value, assigns the query id as `set_query_id` does, and returns it.
    #[must_use]
    pub fn with_query_id(mut self, query_id: impl Into<QueryId>) -> Self {
        self.set_query_id(query_id);
        self
    }

    /// Sets the frontend shape on this value and on each plan/task mapping row that has
    /// none. An empty shape is ignored.
    #[must_use]
    pub fn with_plan_task_mapping_datafusion_shape(mut self, shape: impl Into<String>) -> Self {
        let shape = shape.into();
        if !shape.is_empty() {
            self.plan_task_mapping_datafusion_shape = Some(shape.clone());
            for row in &mut self.plan_task_mapping_rows {
                if row.datafusion_shape.is_none() {
                    row.datafusion_shape = Some(shape.clone());
                }
            }
        }
        self
    }

    pub(super) fn inherited_query_id(&self) -> Option<QueryId> {
        inherited_query_id(&self.query_id)
    }

    pub(crate) fn stamp_existing_rows_with_query_id(&mut self) {
        let Some(query_id) = self.inherited_query_id() else {
            return;
        };
        for row in &mut self.budgeted_execution_events {
            row.query_id = Some(query_id.clone());
        }
        for row in &mut self.dynamic_filter_runtime_rows {
            row.query_id = Some(query_id.clone());
        }
        for row in &mut self.source_read_runtime_rows {
            row.query_id = Some(query_id.clone());
        }
        for row in &mut self.join_strategy_decisions {
            row.query_id = Some(query_id.clone());
        }
        for row in &mut self.aggregate_strategy_decisions {
            row.query_id = Some(query_id.clone());
        }
        for row in self.task_operator_metrics.values_mut() {
            row.query_id = Some(query_id.clone());
        }
        for row in self.task_runtime_metrics.values_mut() {
            row.query_id = Some(query_id.clone());
        }
        for row in &mut self.plan_task_mapping_rows {
            row.query_id = query_id.clone();
        }
        for row in &mut self.operators {
            row.query_id = Some(query_id.clone());
            if let Some(join) = &mut row.join {
                join.query_id = Some(query_id.clone());
            }
        }
        for row in &mut self.graph_algorithm_runtime_rows {
            row.query_id = Some(query_id.clone());
        }
        for row in &mut self.graph_claim_calibration_rows {
            row.query_id = Some(query_id.clone());
        }
    }

    /// Merges another query metrics value into this one.
    pub fn merge_from(&mut self, mut other: QueryMetrics) {
        if !self.query_id.is_assigned() && other.query_id.is_assigned() {
            self.query_id = other.query_id.clone();
            self.stamp_existing_rows_with_query_id();
        }
        if self.query_id.is_assigned() && !other.query_id.is_assigned() {
            other.set_query_id(self.query_id.clone());
        }
        if self.trace_id.is_none() {
            self.trace_id = other.trace_id.clone();
        }
        self.boundary.merge_from(other.boundary);
        self.operators.extend(other.operators);
        self.graph_algorithm_runtime_rows.extend(other.graph_algorithm_runtime_rows);
        self.graph_claim_calibration_rows.extend(other.graph_claim_calibration_rows);
        self.vector_index_cache_rows.extend(other.vector_index_cache_rows);
        self.join_strategy_decisions.extend(other.join_strategy_decisions);
        self.aggregate_strategy_decisions.extend(other.aggregate_strategy_decisions);
        self.dynamic_filter_runtime_rows.extend(other.dynamic_filter_runtime_rows);
        self.source_read_runtime_rows.extend(other.source_read_runtime_rows);
        self.lakehouse_cache_fill_events.extend(other.lakehouse_cache_fill_events);
        self.input_batches = self.input_batches.saturating_add(other.input_batches);
        self.input_rows = self.input_rows.saturating_add(other.input_rows);
        self.peak_device_memory_bytes = self.peak_device_memory_bytes.max(other.peak_device_memory_bytes);
        self.resident_dataframe_peak_bytes =
            self.resident_dataframe_peak_bytes.max(other.resident_dataframe_peak_bytes);
        self.allocator_high_water_bytes = self.allocator_high_water_bytes.max(other.allocator_high_water_bytes);
        self.max_task_observed_peak_bytes = self.max_task_observed_peak_bytes.max(other.max_task_observed_peak_bytes);
        self.max_task_retained_bytes = self.max_task_retained_bytes.max(other.max_task_retained_bytes);
        self.task_kind_by_compiled_task_id.extend(other.task_kind_by_compiled_task_id);
        self.plan_task_mapping_rows.extend(other.plan_task_mapping_rows);
        if self.plan_task_mapping_datafusion_shape.is_none() {
            self.plan_task_mapping_datafusion_shape = other.plan_task_mapping_datafusion_shape;
        }
        for (operator_kind, metrics) in other.task_operator_metrics {
            self.task_operator_metrics
                .entry(operator_kind.clone())
                .or_insert_with(|| TaskOperatorMetrics { operator_kind, ..Default::default() })
                .merge_from(metrics);
        }
        for (compiled_task_id, metrics) in other.task_runtime_metrics {
            self.task_runtime_metrics
                .entry(compiled_task_id.clone())
                .or_insert_with(|| TaskRuntimeMetrics { compiled_task_id, ..Default::default() })
                .merge_from(metrics);
        }
        self.budgeted_execution_events.extend(other.budgeted_execution_events);
        self.source_chunks_planned = self.source_chunks_planned.saturating_add(other.source_chunks_planned);
        self.source_chunks_attempted = self.source_chunks_attempted.saturating_add(other.source_chunks_attempted);
        self.source_chunks_committed = self.source_chunks_committed.saturating_add(other.source_chunks_committed);
        self.source_chunks_retried = self.source_chunks_retried.saturating_add(other.source_chunks_retried);
        self.source_read_prefetches_started =
            self.source_read_prefetches_started.saturating_add(other.source_read_prefetches_started);
        self.source_read_prefetches_completed =
            self.source_read_prefetches_completed.saturating_add(other.source_read_prefetches_completed);
        self.source_read_prefetches_skipped =
            self.source_read_prefetches_skipped.saturating_add(other.source_read_prefetches_skipped);
        self.source_read_prefetches_abandoned =
            self.source_read_prefetches_abandoned.saturating_add(other.source_read_prefetches_abandoned);
        self.row_groups_planned = self.row_groups_planned.saturating_add(other.row_groups_planned);
        self.row_groups_committed = self.row_groups_committed.saturating_add(other.row_groups_committed);
        self.partial_aggregate_count = self.partial_aggregate_count.saturating_add(other.partial_aggregate_count);
        self.partial_aggregate_input_rows =
            self.partial_aggregate_input_rows.saturating_add(other.partial_aggregate_input_rows);
        self.partial_aggregate_rows = self.partial_aggregate_rows.saturating_add(other.partial_aggregate_rows);
        self.partial_aggregate_retained_bytes =
            self.partial_aggregate_retained_bytes.max(other.partial_aggregate_retained_bytes);
        self.final_merge_attempts = self.final_merge_attempts.saturating_add(other.final_merge_attempts);
        self.final_merge_levels = self.final_merge_levels.saturating_add(other.final_merge_levels);
        self.final_merge_max_fan_in = self.final_merge_max_fan_in.max(other.final_merge_max_fan_in);
        self.retry_count = self.retry_count.saturating_add(other.retry_count);
        self.retry_resource_exhausted_count =
            self.retry_resource_exhausted_count.saturating_add(other.retry_resource_exhausted_count);
        self.host_spilled_batches = self.host_spilled_batches.saturating_add(other.host_spilled_batches);
        self.host_spilled_bytes = self.host_spilled_bytes.saturating_add(other.host_spilled_bytes);
        self.host_restored_bytes = self.host_restored_bytes.saturating_add(other.host_restored_bytes);
        self.hash_join_build_count = self.hash_join_build_count.saturating_add(other.hash_join_build_count);
        self.filtered_join_build_count = self.filtered_join_build_count.saturating_add(other.filtered_join_build_count);
        self.one_shot_join_count = self.one_shot_join_count.saturating_add(other.one_shot_join_count);
        self.hash_join_hash_table_bytes =
            self.hash_join_hash_table_bytes.saturating_add(other.hash_join_hash_table_bytes);
        self.filtered_join_hash_table_bytes =
            self.filtered_join_hash_table_bytes.saturating_add(other.filtered_join_hash_table_bytes);
        self.filtered_join_probe_state_bytes =
            self.filtered_join_probe_state_bytes.saturating_add(other.filtered_join_probe_state_bytes);
        self.mixed_join_size_data_bytes =
            self.mixed_join_size_data_bytes.saturating_add(other.mixed_join_size_data_bytes);
        self.one_shot_join_index_bytes = self.one_shot_join_index_bytes.saturating_add(other.one_shot_join_index_bytes);
        self.one_shot_join_materialization_bytes =
            self.one_shot_join_materialization_bytes.saturating_add(other.one_shot_join_materialization_bytes);
        self.one_shot_join_output_bytes =
            self.one_shot_join_output_bytes.saturating_add(other.one_shot_join_output_bytes);
        self.parquet_files = self.parquet_files.saturating_add(other.parquet_files);
        self.parquet_bytes_known = self.parquet_bytes_known.saturating_add(other.parquet_bytes_known);
        self.row_groups_selected = self.row_groups_selected.saturating_add(other.row_groups_selected);
        self.read_columns = self.read_columns.saturating_add(other.read_columns);
        self.source_metadata_load_time += other.source_metadata_load_time;
        self.source_read_queue_wait_time += other.source_read_queue_wait_time;
        self.parquet_read_time += other.parquet_read_time;
        self.source_read_time += other.source_read_time;
        self.operator_time += other.operator_time;
        self.chunk_operator_time += other.chunk_operator_time;
        self.final_merge_time += other.final_merge_time;
        self.final_sort_time += other.final_sort_time;
        self.materialization_time += other.materialization_time;
        self.host_spill_time = self.host_spill_time.saturating_add(other.host_spill_time);
        self.host_restore_time = self.host_restore_time.saturating_add(other.host_restore_time);
        self.host_pin_time = self.host_pin_time.saturating_add(other.host_pin_time);
        self.compiled_pipeline_attempts =
            self.compiled_pipeline_attempts.saturating_add(other.compiled_pipeline_attempts);
        self.compiled_pipeline_tasks_executed =
            self.compiled_pipeline_tasks_executed.saturating_add(other.compiled_pipeline_tasks_executed);
        self.compiled_pipeline_host_arrow_sinks =
            self.compiled_pipeline_host_arrow_sinks.saturating_add(other.compiled_pipeline_host_arrow_sinks);
        self.dynamic_filter_produced_count =
            self.dynamic_filter_produced_count.saturating_add(other.dynamic_filter_produced_count);
        self.dynamic_filter_skipped_count =
            self.dynamic_filter_skipped_count.saturating_add(other.dynamic_filter_skipped_count);
        self.dynamic_filter_applied_count =
            self.dynamic_filter_applied_count.saturating_add(other.dynamic_filter_applied_count);
        self.dynamic_filter_row_groups_pruned =
            self.dynamic_filter_row_groups_pruned.saturating_add(other.dynamic_filter_row_groups_pruned);
        self.dynamic_filter_source_bytes_pruned =
            self.dynamic_filter_source_bytes_pruned.saturating_add(other.dynamic_filter_source_bytes_pruned);
        self.dynamic_filter_reader_predicate_rows_before = self
            .dynamic_filter_reader_predicate_rows_before
            .saturating_add(other.dynamic_filter_reader_predicate_rows_before);
        self.dynamic_filter_reader_predicate_rows_after = self
            .dynamic_filter_reader_predicate_rows_after
            .saturating_add(other.dynamic_filter_reader_predicate_rows_after);
        self.dynamic_filter_reader_predicate_rows_filtered = self
            .dynamic_filter_reader_predicate_rows_filtered
            .saturating_add(other.dynamic_filter_reader_predicate_rows_filtered);
        self.dynamic_filter_post_decode_rows_before =
            self.dynamic_filter_post_decode_rows_before.saturating_add(other.dynamic_filter_post_decode_rows_before);
        self.dynamic_filter_post_decode_rows_after =
            self.dynamic_filter_post_decode_rows_after.saturating_add(other.dynamic_filter_post_decode_rows_after);
        self.dynamic_filter_post_decode_rows_filtered = self
            .dynamic_filter_post_decode_rows_filtered
            .saturating_add(other.dynamic_filter_post_decode_rows_filtered);
        self.dynamic_filter_source_post_decode_rows_filtered = self
            .dynamic_filter_source_post_decode_rows_filtered
            .saturating_add(other.dynamic_filter_source_post_decode_rows_filtered);
        self.dynamic_filter_filter_post_decode_rows_filtered = self
            .dynamic_filter_filter_post_decode_rows_filtered
            .saturating_add(other.dynamic_filter_filter_post_decode_rows_filtered);
        self.dynamic_filter_join_probe_post_decode_rows_filtered = self
            .dynamic_filter_join_probe_post_decode_rows_filtered
            .saturating_add(other.dynamic_filter_join_probe_post_decode_rows_filtered);
        self.join_gather_map_bytes = self.join_gather_map_bytes.saturating_add(other.join_gather_map_bytes);
        // A side with no projection contributed no owner-projected metrics, so
        // it is the identity here. An absent projection does not erase the other.
        self.projection = match (self.projection, other.projection) {
            (Some(left), Some(right)) => Some(left.merged(right)),
            (left, right) => left.or(right),
        };
        self.stamp_existing_rows_with_query_id();
    }
}
fn optional_str(value: Option<&str>) -> &str {
    value.unwrap_or("none")
}

fn optional_u64(value: Option<u64>) -> String {
    value.map_or_else(|| "none".to_string(), |value| value.to_string())
}

fn optional_i64(value: Option<i64>) -> String {
    value.map_or_else(|| "none".to_string(), |value| value.to_string())
}
