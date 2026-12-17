use std::{
    fs,
    io::{self, Write as _},
    time::{SystemTime, UNIX_EPOCH},
};

use algeon_datafusion::native_report::NativeDataFusionExecutionReport;
use bench::{
    report_metadata::ReportDatasetMetadataExt,
    report_workload::{
        RelationalExecutionSelection,
        tpcds::{
            TpcdsExecutionProgressEvent, tpcds_datafusion_execution_workload_items_filtered_with_device_memory_limit,
            tpcds_native_analytics_optimizer_config_with_profile_settings,
            tpcds_native_profile_settings_and_device_memory_limit_from_env, tpcds_report_session_config,
        },
    },
};
use workloads::tpcds::{TpcdsDatasetMetadata, WorkloadResult, prepare_tpcds_report_dataset};

const ALGEON_TPCDS_EXECUTION_QUERY_IDS_ENV: &str = "ALGEON_TPCDS_EXECUTION_QUERY_IDS";
const ALGEON_TPCDS_EXECUTION_PROGRESS_ENV: &str = "ALGEON_TPCDS_EXECUTION_PROGRESS";

#[tokio::main]
async fn main() {
    let dir = unique_temp_dir("algeon-datafusion-native-tpcds-execution");
    let TpcdsExecutionReport { report, metadata } = tpcds_report(&dir).await.unwrap();
    print!("{}", report.with_workload_dataset_metadata(metadata.to_workload_dataset_metadata()).to_tsv());
    fs::remove_dir_all(dir).unwrap();
}

async fn tpcds_report(dir: &std::path::Path) -> WorkloadResult<TpcdsExecutionReport> {
    let relational_execution = RelationalExecutionSelection::strict_native();
    eprintln!(
        "[native_tpcds_execution_report] stage=run_config relational_execution={}",
        relational_execution.as_str(),
    );
    let (root, metadata) = prepare_tpcds_report_dataset(dir)?;
    let (profile, device_memory_limit) = tpcds_native_profile_settings_and_device_memory_limit_from_env();
    let optimizer_config = relational_execution
        .configure_native_optimizer(tpcds_native_analytics_optimizer_config_with_profile_settings(&profile))
        .expect("native execution report installs the native rule");
    let statistical_aggregate_execution_mode = optimizer_config.statistical_aggregate_execution_mode();
    let query_filter = query_filter_from_env();
    let progress_enabled = progress_enabled_from_env();
    let mut progress_callback = |event: TpcdsExecutionProgressEvent<'_>| {
        let mut stderr = io::stderr().lock();
        match event {
            TpcdsExecutionProgressEvent::QueryStarted { query_index, total, query_id } => {
                let _ = writeln!(stderr, "[tpcds-exec] start  {query_index}/{total} {query_id}");
            },
            TpcdsExecutionProgressEvent::QueryFinished {
                query_index,
                total,
                query_id,
                elapsed_ms,
                runtime_outcome,
            } => {
                let _ = writeln!(
                    stderr,
                    "[tpcds-exec] finish {query_index}/{total} {query_id} elapsed_ms={elapsed_ms} outcome={runtime_outcome}"
                );
            },
        }
    };
    let progress = if progress_enabled {
        Some(&mut progress_callback as &mut dyn FnMut(TpcdsExecutionProgressEvent<'_>))
    } else {
        None
    };
    let query_ids: Option<Vec<&str>> = query_filter.as_ref().map(|ids| ids.iter().map(String::as_str).collect());
    let items = tpcds_datafusion_execution_workload_items_filtered_with_device_memory_limit(
        &root,
        tpcds_report_session_config(),
        optimizer_config,
        device_memory_limit,
        profile.host_spill_limit_bytes,
        query_ids.as_deref(),
        progress,
    )
    .await?;
    let report = NativeDataFusionExecutionReport::collect(items)
        .with_statistical_aggregate_execution_mode(statistical_aggregate_execution_mode);
    Ok(TpcdsExecutionReport { report, metadata })
}

struct TpcdsExecutionReport {
    report: NativeDataFusionExecutionReport,
    metadata: TpcdsDatasetMetadata,
}

fn unique_temp_dir(prefix: &str) -> std::path::PathBuf {
    let id = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("{prefix}-{id}"));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn query_filter_from_env() -> Option<Vec<String>> {
    let raw = std::env::var(ALGEON_TPCDS_EXECUTION_QUERY_IDS_ENV).ok()?;
    let filtered: Vec<String> = raw.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    if filtered.is_empty() { None } else { Some(filtered) }
}

fn progress_enabled_from_env() -> bool {
    match std::env::var(ALGEON_TPCDS_EXECUTION_PROGRESS_ENV) {
        Ok(value) => matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => false,
    }
}
