use std::{path::Path, sync::Arc};

use algeon_datafusion::{
    backend::AlgeonGpuBackend,
    native_exec::{AlgeonNativeExecutionConfig, SourceChunking, below_native_admission},
    native_report::{
        NativeDataFusionExecutionWorkloadInput, NativeDataFusionExecutionWorkloadItem,
        NativeDataFusionPlanningWorkloadItem, NativeDataFusionRuntime, NativeFallbackPressureWorkloadItem,
    },
    planner::{AlgeonGpuExecutionMode, AlgeonNativeOptimizerConfig, plan_with_native_diagnostics},
    session::AlgeonSessionStateBuilderExt,
};
use arrow::record_batch::RecordBatch;
use datafusion::{
    common::utils::memory::get_record_batch_memory_size,
    error::DataFusionError,
    execution::{SessionStateBuilder, context::TaskContext},
    physical_plan::{ExecutionPlan, collect},
    prelude::{SessionConfig, SessionContext},
};
use query_planning::execution_contracts::SourceChunkPlanningMode;
use query_runtime::runtime::GpuDeviceMemoryLimit;
use workloads::clickbench::{
    CLICKBENCH_QUERIES, ClickbenchLayout, ClickbenchQuery, WorkloadResult, discover_clickbench_layout,
    register_clickbench_table,
};

use super::{datafusion_planning_workload_item, fallback_pressure_workload_item};
use crate::gpu_backend::{DEFAULT_NATIVE_DEVICE_BUDGET_BYTES, build_report_gpu_backend, close_report_gpu_backend};

/// Device-byte budget for bounded native ClickBench execution.
///
/// When set, it is the explicit memory limit of the backend that native
/// ClickBench reports and benchmarks execute on. When unset, that backend
/// uses CUDA/cudf inventory total memory minus 500 MiB, with a 256 MiB
/// fallback if GPU memory cannot be detected, and the selected profile's
/// budget is recorded but not applied. Invalid values panic during profile
/// construction.
pub const ALGEON_CLICKBENCH_NATIVE_DEVICE_BUDGET_BYTES_ENV: &str = "ALGEON_CLICKBENCH_NATIVE_DEVICE_BUDGET_BYTES";
/// Device profile `host_spill_limit_bytes` of the ClickBench report and
/// benchmark backend; unset keeps 0.
pub const ALGEON_CLICKBENCH_NATIVE_HOST_SPILL_LIMIT_BYTES_ENV: &str = "ALGEON_CLICKBENCH_NATIVE_HOST_SPILL_LIMIT_BYTES";
/// Named native memory/source profile used by ClickBench benchmark/report
/// surfaces. Accepts `conservative` (default) or `clickbench_gpu_throughput`;
/// individual `ALGEON_CLICKBENCH_NATIVE_*` settings may still override the profile.
pub const ALGEON_CLICKBENCH_NATIVE_PROFILE_ENV: &str = "ALGEON_CLICKBENCH_NATIVE_PROFILE";
/// Planning target, in bytes, for native Parquet source chunks.
pub const ALGEON_CLICKBENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES_ENV: &str = "ALGEON_CLICKBENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES";
/// Planning target for row groups per native Parquet source chunk.
pub const ALGEON_CLICKBENCH_NATIVE_MAX_ROW_GROUPS_PER_CHUNK_ENV: &str =
    "ALGEON_CLICKBENCH_NATIVE_MAX_ROW_GROUPS_PER_CHUNK";
/// Maximum bounded retry attempts after resource or reservation pressure.
pub const ALGEON_CLICKBENCH_NATIVE_MAX_RETRY_ATTEMPTS_ENV: &str = "ALGEON_CLICKBENCH_NATIVE_MAX_RETRY_ATTEMPTS";
/// Minimum row-group granularity used when retrying with smaller chunks.
pub const ALGEON_CLICKBENCH_NATIVE_MIN_RETRY_CHUNK_ROW_GROUPS_ENV: &str =
    "ALGEON_CLICKBENCH_NATIVE_MIN_RETRY_CHUNK_ROW_GROUPS";
/// Source chunk planning mode used by bounded native ClickBench execution.
/// Accepts `conservative` or `parquet_throughput`; defaults to the
/// selected profile.
pub const ALGEON_CLICKBENCH_NATIVE_SOURCE_CHUNK_PLANNING_MODE_ENV: &str =
    "ALGEON_CLICKBENCH_NATIVE_SOURCE_CHUNK_PLANNING_MODE";

/// The conservative bounded profile uses production-safe ClickBench defaults.
pub const CLICKBENCH_NATIVE_PROFILE_CONSERVATIVE: &str = "conservative";
/// GPU throughput profile for local ClickBench Parquet on high-memory cards.
pub const CLICKBENCH_NATIVE_PROFILE_GPU_THROUGHPUT: &str = "clickbench_gpu_throughput";
/// Profile name used when explicit settings do not match a named profile.
pub const CLICKBENCH_NATIVE_PROFILE_CUSTOM: &str = "custom";
/// Throughput profile device budget, matching the TPC SF100 95 GiB probe.
pub const CLICKBENCH_GPU_THROUGHPUT_DEVICE_BUDGET_BYTES: u64 = 102_005_473_280;
/// Throughput profile source byte target of 32 GiB of decoded read columns.
pub const CLICKBENCH_GPU_THROUGHPUT_MAX_SOURCE_CHUNK_BYTES: u64 = 34_359_738_368;
/// Throughput profile row-group batch target.
pub const CLICKBENCH_GPU_THROUGHPUT_MAX_ROW_GROUPS_PER_CHUNK: usize = 1024;

/// Resolved bounded native ClickBench memory/source profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClickbenchNativeProfileSettings {
    pub profile_name: &'static str,
    pub profile_source: &'static str,
    pub device_budget_bytes: u64,
    pub host_spill_limit_bytes: u64,
    pub max_source_chunk_bytes: u64,
    pub max_row_groups_per_chunk: usize,
    pub max_retry_attempts: usize,
    pub min_retry_chunk_row_groups: usize,
    pub source_chunk_planning_mode: SourceChunkPlanningMode,
}

impl ClickbenchNativeProfileSettings {
    fn from_base(base: NativeProfileBase) -> Self {
        Self {
            profile_name: base.name,
            profile_source: base.source,
            device_budget_bytes: base.device_budget_bytes,
            host_spill_limit_bytes: base.host_spill_limit_bytes,
            max_source_chunk_bytes: base.max_source_chunk_bytes,
            max_row_groups_per_chunk: base.max_row_groups_per_chunk,
            max_retry_attempts: base.max_retry_attempts,
            min_retry_chunk_row_groups: base.min_retry_chunk_row_groups,
            source_chunk_planning_mode: base.source_chunk_planning_mode,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct NativeProfileBase {
    name: &'static str,
    source: &'static str,
    device_budget_bytes: u64,
    host_spill_limit_bytes: u64,
    max_source_chunk_bytes: u64,
    max_row_groups_per_chunk: usize,
    max_retry_attempts: usize,
    min_retry_chunk_row_groups: usize,
    source_chunk_planning_mode: SourceChunkPlanningMode,
}

/// Decision-grade session config for ClickBench reports.
///
/// Uses one target partition, disables file/aggregate/join/sort repartitioning,
/// dynamic filter pushdown and row-level Parquet filter pushdown, and sets
/// `binary_as_string=true` for upstream `BYTE_ARRAY` string columns.
pub fn clickbench_report_session_config() -> SessionConfig {
    let mut config = SessionConfig::new()
        .with_repartition_file_scans(false)
        .with_repartition_aggregations(false)
        .with_repartition_joins(false)
        .with_repartition_sorts(false)
        .with_target_partitions(1);
    config.options_mut().optimizer.enable_topk_dynamic_filter_pushdown = false;
    config.options_mut().optimizer.enable_aggregate_dynamic_filter_pushdown = false;
    config.options_mut().optimizer.enable_dynamic_filter_pushdown = false;
    // Off, as DataFusion defaults it. The cuDF reader that decodes filter
    // columns first and prunes payload pages with the result
    // (`hybrid_scan_reader`) is experimental and has no binding here.
    config.options_mut().execution.parquet.pushdown_filters = false;
    config.options_mut().execution.parquet.binary_as_string = true;
    config
}

/// Tuned CPU session config for ClickBench parity baselines.
///
/// Uses available CPU parallelism, batch size 8192, repartitioning enabled for
/// scans/aggregates/joins/sorts, dynamic filters enabled, Parquet pushdown
/// filters disabled, and `binary_as_string=true`.
pub fn clickbench_tuned_cpu_session_config() -> SessionConfig {
    let target_partitions = std::thread::available_parallelism().map(usize::from).unwrap_or(1);
    let mut config = SessionConfig::new()
        .with_target_partitions(target_partitions)
        .with_batch_size(8192)
        .with_repartition_file_scans(true)
        .with_repartition_aggregations(true)
        .with_repartition_joins(true)
        .with_repartition_sorts(true);
    config.options_mut().optimizer.enable_topk_dynamic_filter_pushdown = true;
    config.options_mut().optimizer.enable_aggregate_dynamic_filter_pushdown = true;
    config.options_mut().optimizer.enable_join_dynamic_filter_pushdown = true;
    config.options_mut().optimizer.enable_dynamic_filter_pushdown = true;
    config.options_mut().execution.parquet.pushdown_filters = false;
    config.options_mut().execution.parquet.binary_as_string = true;
    config
}

/// Native optimizer config used by ClickBench report and benchmark surfaces.
///
/// Resolves [`ALGEON_CLICKBENCH_NATIVE_PROFILE_ENV`] plus optional
/// `ALGEON_CLICKBENCH_NATIVE_*` overrides. Defaults remain conservative (no
/// source-byte ceiling, 1 row group) and the mode is `NativePreferred`;
/// callers select normal or strict native execution when they install the
/// resulting rule.
pub fn clickbench_native_optimizer_config() -> AlgeonNativeOptimizerConfig {
    clickbench_native_optimizer_config_with_profile_settings(&clickbench_native_profile_settings_from_env())
}

/// Native optimizer config using an already-resolved ClickBench native profile.
pub fn clickbench_native_optimizer_config_with_profile_settings(
    profile: &ClickbenchNativeProfileSettings,
) -> AlgeonNativeOptimizerConfig {
    AlgeonNativeOptimizerConfig::default()
        .with_native_execution_config(
            AlgeonNativeExecutionConfig::new(
                SourceChunking::try_new(
                    profile.max_source_chunk_bytes,
                    profile.max_row_groups_per_chunk,
                    profile.max_retry_attempts,
                    profile.min_retry_chunk_row_groups,
                )
                .expect("validated ClickBench native profile has nonzero source chunking"),
            )
            .with_source_chunk_planning_mode(profile.source_chunk_planning_mode),
        )
        .with_execution_mode(AlgeonGpuExecutionMode::NativePreferred)
}

/// Resolves the ClickBench native bounded memory/source profile from env.
///
/// `ALGEON_CLICKBENCH_NATIVE_PROFILE` chooses a named base profile:
/// `conservative` keeps the existing bounded defaults, while
/// `clickbench_gpu_throughput` applies the TPC SF100-like local Parquet
/// throughput settings. Individual `ALGEON_CLICKBENCH_NATIVE_*` settings override
/// either base. If those final values match a named profile, the
/// resolved `profile_name` is that profile; otherwise it is `custom`.
pub fn clickbench_native_profile_settings_from_env() -> ClickbenchNativeProfileSettings {
    clickbench_native_profile_settings_and_device_memory_limit_from_env().0
}

/// Resolves ClickBench native profile settings using an injected env reader.
pub fn clickbench_native_profile_settings_with_env(
    get: impl FnMut(&'static str) -> Option<String>,
) -> ClickbenchNativeProfileSettings {
    clickbench_native_profile_settings_and_device_memory_limit_with_env(get).0
}

/// Resolves the ClickBench native profile together with the memory limit of
/// the backend it executes on. The limit is explicit only when
/// [`ALGEON_CLICKBENCH_NATIVE_DEVICE_BUDGET_BYTES_ENV`] is set.
pub fn clickbench_native_profile_settings_and_device_memory_limit_from_env()
-> (ClickbenchNativeProfileSettings, GpuDeviceMemoryLimit) {
    clickbench_native_profile_settings_and_device_memory_limit_with_env(|name| std::env::var(name).ok())
}

fn clickbench_native_profile_settings_and_device_memory_limit_with_env(
    mut get: impl FnMut(&'static str) -> Option<String>,
) -> (ClickbenchNativeProfileSettings, GpuDeviceMemoryLimit) {
    let requested_profile = get(ALGEON_CLICKBENCH_NATIVE_PROFILE_ENV).map(|value| value.trim().to_ascii_lowercase());
    let base = native_profile_base(requested_profile.as_deref());
    let mut resolved = ClickbenchNativeProfileSettings::from_base(base);
    let device_budget_bytes = get(ALGEON_CLICKBENCH_NATIVE_DEVICE_BUDGET_BYTES_ENV);
    let host_spill_limit_bytes = get(ALGEON_CLICKBENCH_NATIVE_HOST_SPILL_LIMIT_BYTES_ENV);
    let max_source_chunk_bytes = get(ALGEON_CLICKBENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES_ENV);
    let max_row_groups_per_chunk = get(ALGEON_CLICKBENCH_NATIVE_MAX_ROW_GROUPS_PER_CHUNK_ENV);
    let max_retry_attempts = get(ALGEON_CLICKBENCH_NATIVE_MAX_RETRY_ATTEMPTS_ENV);
    let min_retry_chunk_row_groups = get(ALGEON_CLICKBENCH_NATIVE_MIN_RETRY_CHUNK_ROW_GROUPS_ENV);
    let source_chunk_planning_mode = get(ALGEON_CLICKBENCH_NATIVE_SOURCE_CHUNK_PLANNING_MODE_ENV);
    let device_budget_overridden = device_budget_bytes.is_some();
    let had_override = device_budget_overridden
        || host_spill_limit_bytes.is_some()
        || max_source_chunk_bytes.is_some()
        || max_row_groups_per_chunk.is_some()
        || max_retry_attempts.is_some()
        || min_retry_chunk_row_groups.is_some()
        || source_chunk_planning_mode.is_some();

    if let Some(value) = device_budget_bytes {
        resolved.device_budget_bytes = parse_env_u64(ALGEON_CLICKBENCH_NATIVE_DEVICE_BUDGET_BYTES_ENV, value);
    }
    if let Some(value) = host_spill_limit_bytes {
        resolved.host_spill_limit_bytes = parse_env_u64(ALGEON_CLICKBENCH_NATIVE_HOST_SPILL_LIMIT_BYTES_ENV, value);
    }
    if let Some(value) = max_source_chunk_bytes {
        resolved.max_source_chunk_bytes = parse_env_u64(ALGEON_CLICKBENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES_ENV, value);
    }
    if let Some(value) = max_row_groups_per_chunk {
        resolved.max_row_groups_per_chunk =
            parse_env_usize(ALGEON_CLICKBENCH_NATIVE_MAX_ROW_GROUPS_PER_CHUNK_ENV, value);
    }
    if let Some(value) = max_retry_attempts {
        resolved.max_retry_attempts = parse_env_usize(ALGEON_CLICKBENCH_NATIVE_MAX_RETRY_ATTEMPTS_ENV, value);
    }
    if let Some(value) = min_retry_chunk_row_groups {
        resolved.min_retry_chunk_row_groups =
            parse_env_usize(ALGEON_CLICKBENCH_NATIVE_MIN_RETRY_CHUNK_ROW_GROUPS_ENV, value);
    }
    if let Some(value) = source_chunk_planning_mode {
        resolved.source_chunk_planning_mode = parse_env_source_chunk_planning_mode(value);
    }
    validate_clickbench_native_profile_settings(&resolved);

    let conservative = native_profile_base(Some(CLICKBENCH_NATIVE_PROFILE_CONSERVATIVE));
    let throughput = native_profile_base(Some(CLICKBENCH_NATIVE_PROFILE_GPU_THROUGHPUT));
    let requested_without_override = requested_profile.is_some() && !had_override;
    if same_profile_values(&resolved, conservative) {
        resolved.profile_name = CLICKBENCH_NATIVE_PROFILE_CONSERVATIVE;
        resolved.profile_source = if requested_without_override {
            "env_profile"
        } else if had_override {
            "resolved_values"
        } else {
            "default"
        };
    } else if same_profile_values(&resolved, throughput) {
        resolved.profile_name = CLICKBENCH_NATIVE_PROFILE_GPU_THROUGHPUT;
        resolved.profile_source = if requested_without_override {
            "env_profile"
        } else if had_override {
            "resolved_values"
        } else {
            "default"
        };
    } else if had_override {
        resolved.profile_name = CLICKBENCH_NATIVE_PROFILE_CUSTOM;
        resolved.profile_source = "custom_overrides";
    }
    let device_memory_limit = if device_budget_overridden {
        GpuDeviceMemoryLimit::Explicit { limit_bytes: resolved.device_budget_bytes }
    } else {
        GpuDeviceMemoryLimit::default()
    };
    (resolved, device_memory_limit)
}

fn validate_clickbench_native_profile_settings(profile: &ClickbenchNativeProfileSettings) {
    validate_positive(ALGEON_CLICKBENCH_NATIVE_DEVICE_BUDGET_BYTES_ENV, profile.device_budget_bytes);
    validate_positive(ALGEON_CLICKBENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES_ENV, profile.max_source_chunk_bytes);
    validate_positive(ALGEON_CLICKBENCH_NATIVE_MAX_ROW_GROUPS_PER_CHUNK_ENV, profile.max_row_groups_per_chunk);
    validate_positive(ALGEON_CLICKBENCH_NATIVE_MAX_RETRY_ATTEMPTS_ENV, profile.max_retry_attempts);
    validate_positive(ALGEON_CLICKBENCH_NATIVE_MIN_RETRY_CHUNK_ROW_GROUPS_ENV, profile.min_retry_chunk_row_groups);
}

fn validate_positive<T>(name: &'static str, value: T)
where T: PartialEq + From<u8> {
    assert!(value != T::from(0), "unsupported {name}=0; expected positive unsigned integer");
}

fn native_profile_base(profile: Option<&str>) -> NativeProfileBase {
    let profile = profile.unwrap_or(CLICKBENCH_NATIVE_PROFILE_CONSERVATIVE);
    match profile {
        CLICKBENCH_NATIVE_PROFILE_CONSERVATIVE => NativeProfileBase {
            name: CLICKBENCH_NATIVE_PROFILE_CONSERVATIVE,
            source: "default",
            device_budget_bytes: DEFAULT_NATIVE_DEVICE_BUDGET_BYTES,
            host_spill_limit_bytes: 0,
            max_source_chunk_bytes: SourceChunking::DEFAULT_MAX_SOURCE_CHUNK_BYTES.get(),
            max_row_groups_per_chunk: SourceChunking::DEFAULT_MAX_ROW_GROUPS_PER_CHUNK.get(),
            max_retry_attempts: SourceChunking::DEFAULT_MAX_RETRY_ATTEMPTS.get(),
            min_retry_chunk_row_groups: SourceChunking::DEFAULT_MIN_RETRY_CHUNK_ROW_GROUPS.get(),
            source_chunk_planning_mode: SourceChunkPlanningMode::Conservative,
        },
        CLICKBENCH_NATIVE_PROFILE_GPU_THROUGHPUT => NativeProfileBase {
            name: CLICKBENCH_NATIVE_PROFILE_GPU_THROUGHPUT,
            source: "env_profile",
            device_budget_bytes: CLICKBENCH_GPU_THROUGHPUT_DEVICE_BUDGET_BYTES,
            host_spill_limit_bytes: 0,
            max_source_chunk_bytes: CLICKBENCH_GPU_THROUGHPUT_MAX_SOURCE_CHUNK_BYTES,
            max_row_groups_per_chunk: CLICKBENCH_GPU_THROUGHPUT_MAX_ROW_GROUPS_PER_CHUNK,
            max_retry_attempts: SourceChunking::DEFAULT_MAX_RETRY_ATTEMPTS.get(),
            min_retry_chunk_row_groups: SourceChunking::DEFAULT_MIN_RETRY_CHUNK_ROW_GROUPS.get(),
            source_chunk_planning_mode: SourceChunkPlanningMode::ParquetThroughput,
        },
        other => panic!(
            "unsupported {ALGEON_CLICKBENCH_NATIVE_PROFILE_ENV}={other}; expected {CLICKBENCH_NATIVE_PROFILE_CONSERVATIVE} or {CLICKBENCH_NATIVE_PROFILE_GPU_THROUGHPUT}"
        ),
    }
}

fn same_profile_values(profile: &ClickbenchNativeProfileSettings, base: NativeProfileBase) -> bool {
    profile.device_budget_bytes == base.device_budget_bytes
        && profile.host_spill_limit_bytes == base.host_spill_limit_bytes
        && profile.max_source_chunk_bytes == base.max_source_chunk_bytes
        && profile.max_row_groups_per_chunk == base.max_row_groups_per_chunk
        && profile.max_retry_attempts == base.max_retry_attempts
        && profile.min_retry_chunk_row_groups == base.min_retry_chunk_row_groups
        && profile.source_chunk_planning_mode == base.source_chunk_planning_mode
}

fn parse_env_u64(name: &'static str, value: String) -> u64 {
    value
        .parse::<u64>()
        .unwrap_or_else(|error| panic!("unsupported {name}={value}; expected unsigned integer: {error}"))
}

fn parse_env_usize(name: &'static str, value: String) -> usize {
    value
        .parse::<usize>()
        .unwrap_or_else(|error| panic!("unsupported {name}={value}; expected unsigned integer: {error}"))
}

fn parse_env_source_chunk_planning_mode(value: String) -> SourceChunkPlanningMode {
    match value.trim().to_ascii_lowercase().as_str() {
        "conservative" => SourceChunkPlanningMode::Conservative,
        "parquet_throughput" => SourceChunkPlanningMode::ParquetThroughput,
        other => panic!(
            "unsupported {ALGEON_CLICKBENCH_NATIVE_SOURCE_CHUNK_PLANNING_MODE_ENV}={other}; expected conservative or parquet_throughput"
        ),
    }
}

/// Builds fallback-pressure planning items for all ClickBench queries.
///
/// SQL and physical-planning failures are encoded as per-query rows so report
/// consumers can distinguish planning failures from native shape rejection.
/// Output follows canonical ClickBench query order.
pub async fn clickbench_fallback_pressure_workload_items(
    root: &Path,
    config: SessionConfig,
) -> WorkloadResult<Vec<NativeFallbackPressureWorkloadItem>> {
    let ctx = SessionContext::new_with_config(config);
    let layout = discover_clickbench_layout(root)?;
    register_clickbench_table(&ctx, &layout).await?;

    let mut items = Vec::with_capacity(CLICKBENCH_QUERIES.len());
    for query in CLICKBENCH_QUERIES {
        items.push(fallback_pressure_workload_item(&ctx, query.id, query.sql).await);
    }
    Ok(items)
}

/// Builds native-planning report items using the default ClickBench native config.
///
/// Output follows canonical ClickBench query order.
pub async fn clickbench_datafusion_planning_workload_items(
    root: &Path,
    session_config: SessionConfig,
) -> WorkloadResult<Vec<NativeDataFusionPlanningWorkloadItem>> {
    clickbench_datafusion_planning_workload_items_with_optimizer_config(
        root,
        session_config,
        clickbench_native_optimizer_config(),
    )
    .await
}

/// Builds native-planning report items using an explicit optimizer config.
///
/// Each query is planned with `plan_with_native_diagnostics`; a planning error
/// is captured as a per-query planning failure. Output follows canonical
/// ClickBench query order.
pub async fn clickbench_datafusion_planning_workload_items_with_optimizer_config(
    root: &Path,
    session_config: SessionConfig,
    optimizer_config: AlgeonNativeOptimizerConfig,
) -> WorkloadResult<Vec<NativeDataFusionPlanningWorkloadItem>> {
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(session_config)
        .with_algeon_native(optimizer_config)
        .build();
    let ctx = SessionContext::new_with_state(state);
    let layout = discover_clickbench_layout(root)?;
    register_clickbench_table(&ctx, &layout).await?;

    let mut items = Vec::with_capacity(CLICKBENCH_QUERIES.len());
    for query in CLICKBENCH_QUERIES {
        items.push(datafusion_planning_workload_item(&ctx, query.id, query.sql).await);
    }
    Ok(items)
}

/// Builds native execution report items using the default ClickBench native config.
///
/// Native runtime starts only for queries where the optimizer produced at
/// least one native rewrite; other rows keep `NotStarted` runtime status.
pub async fn clickbench_datafusion_execution_workload_items(
    root: &Path,
    session_config: SessionConfig,
) -> WorkloadResult<Vec<NativeDataFusionExecutionWorkloadItem>> {
    let (profile, device_memory_limit) = clickbench_native_profile_settings_and_device_memory_limit_from_env();
    clickbench_datafusion_execution_workload_items_filtered(
        root,
        session_config,
        clickbench_native_optimizer_config_with_profile_settings(&profile),
        device_memory_limit,
        profile.host_spill_limit_bytes,
        None,
        None,
    )
    .await
}

/// Builds native execution report items using an explicit optimizer config.
///
/// This may touch CUDA because accepted native plans are executed.
pub async fn clickbench_datafusion_execution_workload_items_with_optimizer_config(
    root: &Path,
    session_config: SessionConfig,
    optimizer_config: AlgeonNativeOptimizerConfig,
) -> WorkloadResult<Vec<NativeDataFusionExecutionWorkloadItem>> {
    clickbench_datafusion_execution_workload_items_filtered(
        root,
        session_config,
        optimizer_config,
        GpuDeviceMemoryLimit::default(),
        0,
        None,
        None,
    )
    .await
}

/// Per-query lifecycle events emitted by the filtered ClickBench execution
/// loop. `query_index` is 1-based and counts only the queries selected for
/// this run.
pub enum ClickbenchExecutionProgressEvent<'a> {
    /// A selected query is about to be planned and possibly executed.
    QueryStarted {
        /// One-based index among selected queries.
        query_index: usize,
        /// Total selected query count.
        total: usize,
        /// Stable ClickBench query id.
        query_id: &'a str,
    },
    /// A selected query finished. `elapsed_ms` covers SQL planning, physical
    /// planning, and any native execution.
    QueryFinished {
        /// One-based index among selected queries.
        query_index: usize,
        /// Total selected query count.
        total: usize,
        /// Stable ClickBench query id.
        query_id: &'a str,
        /// Elapsed wall-clock milliseconds for planning and execution.
        elapsed_ms: u128,
        /// Stable runtime outcome label.
        runtime_outcome: &'a str,
    },
}

/// Builds execution report items for an optional exact query-id subset.
///
/// Unknown query ids are ignored. Progress callbacks are emitted in
/// selected-query order. Each selected query gets one start event followed by
/// one finish event. Duplicate requested ids do not duplicate output. Runtime
/// outcome strings are `planning_failure`, `not_started`, `succeeded`,
/// `failed`, `cancelled`, `dropped`, or `panicked`. Queries execute on a
/// report backend limited to `device_memory_limit` with device profile
/// `host_spill_limit_bytes`, which is closed before this returns.
pub async fn clickbench_datafusion_execution_workload_items_filtered(
    root: &Path,
    session_config: SessionConfig,
    optimizer_config: AlgeonNativeOptimizerConfig,
    device_memory_limit: GpuDeviceMemoryLimit,
    host_spill_limit_bytes: u64,
    query_ids: Option<&[&str]>,
    progress: Option<&mut dyn FnMut(ClickbenchExecutionProgressEvent<'_>)>,
) -> WorkloadResult<Vec<NativeDataFusionExecutionWorkloadItem>> {
    let backend = build_report_gpu_backend(optimizer_config, device_memory_limit, host_spill_limit_bytes)?;
    let items = clickbench_execution_workload_items_on(&backend, root, session_config, query_ids, progress).await;
    match items {
        Ok(items) => {
            close_report_gpu_backend(backend)?;
            Ok(items)
        },
        Err(error) => {
            let _ = close_report_gpu_backend(backend);
            Err(error)
        },
    }
}

/// Registers the ClickBench table in a session that plans and executes
/// natively through `backend`.
pub(crate) async fn clickbench_native_session_context(
    backend: &AlgeonGpuBackend,
    session_config: SessionConfig,
    layout: &ClickbenchLayout,
) -> WorkloadResult<SessionContext> {
    let builder = SessionStateBuilder::new_with_default_features().with_config(session_config);
    let builder = backend.install_on(builder).map_err(|error| DataFusionError::External(Box::new(error)))?;
    let ctx = SessionContext::new_with_state(builder.build());
    register_clickbench_table(&ctx, layout).await?;
    Ok(ctx)
}

async fn clickbench_execution_workload_items_on(
    backend: &AlgeonGpuBackend,
    root: &Path,
    session_config: SessionConfig,
    query_ids: Option<&[&str]>,
    mut progress: Option<&mut dyn FnMut(ClickbenchExecutionProgressEvent<'_>)>,
) -> WorkloadResult<Vec<NativeDataFusionExecutionWorkloadItem>> {
    let layout = discover_clickbench_layout(root)?;
    let ctx = clickbench_native_session_context(backend, session_config, &layout).await?;

    let selected: Vec<&ClickbenchQuery> = match query_ids {
        Some(ids) => CLICKBENCH_QUERIES.iter().filter(|q| ids.iter().any(|id| id == &q.id)).collect(),
        None => CLICKBENCH_QUERIES.iter().collect(),
    };
    let total = selected.len();
    let mut items = Vec::with_capacity(total);
    for (index, query) in selected.into_iter().enumerate() {
        let query_index = index + 1;
        if let Some(cb) = progress.as_deref_mut() {
            cb(ClickbenchExecutionProgressEvent::QueryStarted { query_index, total, query_id: query.id });
        }
        let started = std::time::Instant::now();
        let item = match ctx.sql(query.sql).await {
            Ok(df) => {
                let (state, logical) = df.into_parts();
                match plan_with_native_diagnostics(&state, &logical).await {
                    Ok((plan, diagnostics)) => {
                        let runtime = if diagnostics.report.selected_count() > 0 {
                            execute_clickbench_native_plan(Arc::clone(&plan)).await
                        } else {
                            NativeDataFusionRuntime::NotStarted
                        };
                        NativeDataFusionExecutionWorkloadItem::new(query.id, plan, diagnostics, runtime)
                    },
                    Err(error) => NativeDataFusionExecutionWorkloadItem::planning_failure(
                        query.id,
                        "physical_planning",
                        "physical_planning_failed",
                        error.to_string(),
                    ),
                }
            },
            Err(error) => NativeDataFusionExecutionWorkloadItem::planning_failure(
                query.id,
                "sql_to_logical_plan",
                "sql_planning_failed",
                error.to_string(),
            ),
        };
        if let Some(cb) = progress.as_deref_mut() {
            let runtime_outcome = match &item.input {
                NativeDataFusionExecutionWorkloadInput::PlanningFailure(_) => "planning_failure",
                NativeDataFusionExecutionWorkloadInput::Planned { runtime, .. } => match runtime {
                    NativeDataFusionRuntime::NotStarted => "not_started",
                    NativeDataFusionRuntime::Succeeded { .. } => "succeeded",
                    NativeDataFusionRuntime::Failed { .. } => "failed",
                    NativeDataFusionRuntime::Interrupted { outcome, .. } => outcome.as_str(),
                },
            };
            cb(ClickbenchExecutionProgressEvent::QueryFinished {
                query_index,
                total,
                query_id: query.id,
                elapsed_ms: started.elapsed().as_millis(),
                runtime_outcome,
            });
        }
        items.push(item);
    }
    Ok(items)
}

async fn execute_clickbench_native_plan(plan: Arc<dyn ExecutionPlan>) -> NativeDataFusionRuntime {
    match collect(Arc::clone(&plan), Arc::new(TaskContext::default())).await {
        Ok(batches) => {
            let output_batches = batches.len();
            let output_rows = batches.iter().map(RecordBatch::num_rows).sum();
            let output_bytes = batches.iter().map(get_record_batch_memory_size).sum();
            let metrics = below_native_admission(&plan).metrics().unwrap_or_default();
            NativeDataFusionRuntime::Succeeded { output_batches, output_rows, output_bytes, metrics }
        },
        Err(error) => NativeDataFusionRuntime::Failed {
            message: error.to_string(),
            metrics: below_native_admission(&plan).metrics(),
        },
    }
}
