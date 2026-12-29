use std::{
    fs::File,
    net::TcpListener,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

#[cfg(not(feature = "cugraph"))]
use algeon::server::ERROR_OPERATION_METADATA_KEY;
use algeon::{
    attempt::{AttemptOptions, AttemptStream, QueryAttempt},
    backend::{GpuBackend, GpuDeviceMemoryLimit, GpuMemoryOwnership},
    error::ErrorCode,
    native_exec::NativeExecutionConfig,
    planner::{GpuExecutionMode, NativeOptimizerConfig},
    server::{
        ACTUAL_TYPE_METADATA_KEY, ALGEON_SERVER_CONFIG_FILE_ENV, ARGUMENT_METADATA_KEY, BLOCKING_KIND_METADATA_KEY,
        BLOCKING_SUBJECT_METADATA_KEY, COLUMN_METADATA_KEY, ERROR_CODE_METADATA_KEY, ERROR_KIND_METADATA_KEY,
        ERROR_STATUS_METADATA_KEY, EXPECTED_TYPE_METADATA_KEY, EXPECTED_TYPES_METADATA_KEY, FIELD_METADATA_KEY,
        FUNCTION_NAME_METADATA_KEY, FlightSqlServer, OMITTED_FACTS_METADATA_KEY, PRECISION_LOSS_POSSIBLE_METADATA_KEY,
        REASON_METADATA_KEY, RELATION_ROLE_METADATA_KEY, REMEDY_CODE_METADATA_KEY, REMEDY_KIND_METADATA_KEY,
        REMEDY_METADATA_KEY, Result as ServerResult, ServerConfig, ServerShutdown, UNSUPPORTED_COLUMN_METADATA_KEY,
        UNSUPPORTED_COLUMN_ROLE_METADATA_KEY, UNSUPPORTED_COLUMN_TYPE_METADATA_KEY, backend_from_server_config,
        build_session_context_with_backend, init_cuda_device, serve_with_listener,
    },
};
use arrow::{
    array::{
        Array, ArrayRef, BinaryArray, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array,
        ListArray, StringArray, StringViewArray, TimestampMicrosecondArray, UInt8Array, UInt32Array, UnionArray,
    },
    buffer::{NullBuffer, OffsetBuffer, ScalarBuffer},
    datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit},
    ipc::convert,
    record_batch::RecordBatch,
    util::display::array_value_to_string,
};
use arrow_flight::{
    FlightInfo,
    error::FlightError,
    sql::{
        ActionCancelQueryRequest, ActionCancelQueryResult, ActionCreatePreparedStatementRequest,
        ActionCreatePreparedStatementResult, Any, CommandGetCrossReference, CommandGetDbSchemas,
        CommandGetExportedKeys, CommandGetImportedKeys, CommandGetPrimaryKeys, CommandGetTables,
        CommandPreparedStatementQuery, ProstMessageExt, SqlInfo, TicketStatementQuery, client::FlightSqlServiceClient,
    },
};
use datafusion::{
    catalog::Session,
    common::Result as DataFusionResult,
    datasource::{TableProvider, TableType, empty::EmptyTable},
    error::DataFusionError,
    execution::SessionStateBuilder,
    logical_expr::{
        Expr, LogicalPlan,
        planner::{PlannedRelation, RelationPlanner, RelationPlannerContext, RelationPlanning},
    },
    physical_plan::ExecutionPlan,
    prelude::{ParquetReadOptions, SessionConfig, SessionContext},
    sql::sqlparser::ast::TableFactor,
};
use explain_gpu::{coverage_candidate_row, coverage_string};
use futures::TryStreamExt;
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};
use prost::{Message as _, bytes::Bytes};
use query_planning::error::bytes_with_gib;
use support::{
    ControlledPlanReplacement, ScanFailingTableProvider, assert_error_metadata, assert_no_diagnostic_fields,
    assert_query_id_metadata, assert_single_sealed_attempt_report, cancel_query_raw, close_prepared_raw,
    collect_metadata_batches, collect_metadata_schema_and_batches, collect_name_and_type, collect_string_column,
    connect_with_retry, create_prepared_raw, execute_batches, execute_flight_info_with_stream_schema, free_local_addr,
    get_query_stats_raw, int_value, query_id_from_statement_flight_info, query_id_from_status,
    query_stats_tsv_single_row, sql_info_string, tsv_value, unwrap_flight_status, wait_for_empty_gpu_ledger,
    wait_for_shared_ledger_queue, write_basic_list_parquet, write_int64_pairs_parquet,
    write_unsupported_decimal_list_parquet, write_update_edges_parquet,
};
use tempfile::{Builder as FlightSqlTempfileBuilder, Builder as AdmissionTempfileBuilder};
use tokio::{
    task::{JoinHandle, spawn_blocking, yield_now},
    time::{sleep, timeout},
};
use tokio_util::sync::CancellationToken;
use tonic::{
    Code,
    transport::{Channel, Endpoint},
};

mod admission;
mod copy;
mod ddl;
mod errors;
mod explain_gpu;
#[cfg(all(feature = "cugraph", feature = "cuml", feature = "cuvs"))]
mod function_metrics;
mod metadata;
mod metrics_export;
mod parameters;
mod prepared;
mod query_stats;
mod shutdown;
mod smoke;
mod support;
mod tickets;

fn declare_test_gpu_ownership(config: &mut ServerConfig) {
    config.gpu_memory_ownership =
        config.gpu_devices().into_iter().map(|ordinal| (ordinal, GpuMemoryOwnership::WholeDeviceExclusive)).collect();
}

fn test_server_config() -> ServerConfig {
    test_server_config_with_env(std::collections::BTreeMap::new())
}

fn test_server_config_with_env(mut env: std::collections::BTreeMap<&'static str, String>) -> ServerConfig {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("server.toml");
    std::fs::write(&path, "[[admission.device_profiles]]\ndevice_ordinal = 0\n").expect("write server config");
    let path = path.to_string_lossy().into_owned();
    env.insert(ALGEON_SERVER_CONFIG_FILE_ENV, path);
    ServerConfig::from_vars(env).expect("explicit test device profile")
}

// These cases inject an already-built backend, so their server configuration
// must describe the same concrete controller. The automatic planning
// placeholder used by ordinary server construction does not apply here. Keep
// this local to injected-backend coverage. Production construction continues
// to size each selected device from its own immutable profile.
const INJECTED_BACKEND_TEST_DEVICE_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

fn build_injected_test_backend(config: &mut ServerConfig) -> GpuBackend {
    config.gpu_device_profiles = config
        .gpu_device_profiles
        .iter()
        .cloned()
        .map(|profile| {
            profile
                .with_memory_limit(GpuDeviceMemoryLimit::Explicit {
                    limit_bytes: INJECTED_BACKEND_TEST_DEVICE_BUDGET_BYTES,
                })
                .with_default_query_limit_bytes(INJECTED_BACKEND_TEST_DEVICE_BUDGET_BYTES)
        })
        .collect();
    config.native_optimizer_config =
        config.native_optimizer_config.clone().with_native_execution_config(NativeExecutionConfig::default());
    backend_from_server_config(config).expect("injected backend test profile must build")
}

const QUERY_ID_METADATA_KEY: &str = "x-algeon-query-id";
const CANCEL_RESULT_CANCELLING: i32 = 2;
