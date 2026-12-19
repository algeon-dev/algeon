//! Unified developer/operator tool entrypoint.
//!
//! E2E runners are dispatched as explicit subcommands. The test harness only
//! includes pure parser/CLI unit tests; external-service runners remain behind
//! `not(test)` and are executed explicitly with `cargo run`.

#![allow(clippy::allow_attributes)] // reason = "tool binary contains extensive multi-feature conditional compilation"

#[cfg(not(test))]
use std::env;
#[cfg(any(not(test), feature = "single-node-multi-gpu-validate"))]
use std::error::Error;

#[cfg(all(feature = "cugraph-oracle", not(test)))]
use algeon_datafusion::cugraph_sql::bench_support::run_pagerank_filter_sort_limit_acceptance;
#[cfg(all(feature = "cugraph-oracle", not(test)))]
use cudf::testing::arrow::{
    arrow_host_export_call_count_for_test, arrow_host_import_call_count_for_test,
    reset_arrow_host_interop_observation_for_test,
};
#[cfg(all(feature = "cugraph-oracle", not(test)))]
use e2e::cugraph_bfs_predicate_fixture;
#[cfg(all(feature = "embedded-backend-e2e", not(test)))]
use e2e::embedded_backend_e2e;
#[cfg(not(test))]
use e2e::flight_sql_cugraph_smoke;
#[cfg(all(feature = "iceberg-local-e2e", not(test)))]
use e2e::iceberg_local_e2e;
#[cfg(all(feature = "s3-parquet-e2e", not(test)))]
use e2e::s3_parquet_e2e;
#[cfg(all(feature = "server-runtime-observability-e2e", not(test)))]
use e2e::server_runtime_observability;

mod e2e;

#[cfg(any(not(test), feature = "single-node-multi-gpu-validate"))]
type ToolResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

/// Schema identifier for the single-node multi-GPU validator run artifact.
/// `flight-sql-stress` consumes this artifact as an in-process baseline while
/// building without the validator feature flag.
const SINGLE_NODE_RUN_ARTIFACT_SCHEMA: &str = "algeon_tools.single_node_multi_gpu.run_artifact";

#[cfg(all(feature = "clickbench-stage-probe", not(test)))]
mod gpu_backend;

#[cfg(any(feature = "clickbench-stage-probe", feature = "shadow-estimate-report"))]
#[cfg_attr(test, allow(dead_code))]
mod native_plan_peel;

#[cfg(all(feature = "clickbench-stage-probe", not(test)))]
mod clickbench_stage_probe;

// Shadow-estimate-report carries its own pure-logic unit tests (coverage
// counting, delta classification, join-mismatch handling), so the module
// itself compiles under `test` like `single_node_multi_gpu_validate`; only
// its GPU-touching `run` dispatch stays behind `not(test)`.
#[cfg(feature = "shadow-estimate-report")]
#[cfg_attr(test, allow(dead_code))]
mod shadow_estimate_report;

// Under `test` only the runtime-observability runner, whose unit tests compile with it,
// needs the retry policy.
#[cfg(any(not(test), feature = "server-runtime-observability-e2e"))]
#[cfg_attr(test, allow(dead_code))]
mod connection_retry;
#[cfg(all(feature = "datafusion-baseline-contract-validate", not(test)))]
mod datafusion_baseline_contract_validate;
// Shared by flight-sql-stress admission sampling and the runtime-observability runner.
mod diagnostics_tsv;
#[cfg(not(test))]
mod flight_sql_query;
// The stress driver carries pure parser/reduction unit tests, so it compiles
// under `test` like single_node_multi_gpu_validate; only its network runner
// stays behind `not(test)` inside the module.
#[cfg_attr(test, allow(dead_code))]
mod flight_sql_stress;
#[cfg(feature = "single-node-multi-gpu-validate")]
#[cfg_attr(test, allow(dead_code))]
mod single_node_multi_gpu_validate;
mod split_mix64;
#[cfg(feature = "validate-query")]
#[cfg_attr(test, allow(dead_code))]
mod validate_query;

#[cfg(not(test))]
#[tokio::main(flavor = "current_thread")]
async fn main() -> ToolResult<()> {
    let mut args = env::args().skip(1);
    let command = args.next();
    match command.as_deref() {
        Some("flight-sql-cugraph-smoke") => flight_sql_cugraph_smoke::run(args.next()).await,
        Some("flight-sql-query") => flight_sql_query::run(args.collect()).await,
        Some("flight-sql-stress") => flight_sql_stress::run(args.collect()).await,
        #[cfg(feature = "server-runtime-observability-e2e")]
        Some("server-runtime-observability-e2e") => server_runtime_observability::run(args.collect()).await,
        #[cfg(not(feature = "server-runtime-observability-e2e"))]
        Some("server-runtime-observability-e2e") => Err("server-runtime-observability-e2e requires --features server-runtime-observability-e2e and normal cargo run execution".into()),
        #[cfg(feature = "embedded-backend-e2e")]
        Some("embedded-backend-e2e") => embedded_backend_e2e::run(args.collect()).await,
        #[cfg(not(feature = "embedded-backend-e2e"))]
        Some("embedded-backend-e2e") => Err("embedded-backend-e2e requires --features embedded-backend-e2e and normal cargo run execution".into()),
        #[cfg(feature = "s3-parquet-e2e")]
        Some("s3-parquet-e2e") => s3_parquet_e2e::run(args.collect()).await,
        #[cfg(not(feature = "s3-parquet-e2e"))]
        Some("s3-parquet-e2e") => Err("s3-parquet-e2e requires --features s3-parquet-e2e and normal cargo run execution".into()),
        #[cfg(feature = "iceberg-local-e2e")]
        Some("iceberg-local-e2e") => iceberg_local_e2e::run(args.collect()).await,
        #[cfg(not(feature = "iceberg-local-e2e"))]
        Some("iceberg-local-e2e") => Err("iceberg-local-e2e requires --features iceberg-local-e2e and normal cargo run execution".into()),
        #[cfg(feature = "cugraph-oracle")]
        Some("cugraph-fixture-e2e") => run_cugraph_fixture_e2e(args.next()).await,
        #[cfg(not(feature = "cugraph-oracle"))]
        Some("cugraph-fixture-e2e") => Err("cugraph-fixture-e2e requires --features cugraph-oracle and normal cargo run execution".into()),
        #[cfg(feature = "validate-query")]
        Some("validate-query") => validate_query::run(args.collect()).await,
        #[cfg(not(feature = "validate-query"))]
        Some("validate-query") => Err("validate-query requires --features validate-query".into()),
        #[cfg(feature = "clickbench-stage-probe")]
        Some("clickbench-stage-probe") => clickbench_stage_probe::run(args.collect()).await,
        #[cfg(not(feature = "clickbench-stage-probe"))]
        Some("clickbench-stage-probe") => Err("clickbench-stage-probe requires --features clickbench-stage-probe and normal cargo run execution".into()),
        #[cfg(feature = "shadow-estimate-report")]
        Some("shadow-estimate-report") => shadow_estimate_report::run(args.collect()).await,
        #[cfg(not(feature = "shadow-estimate-report"))]
        Some("shadow-estimate-report") => Err("shadow-estimate-report requires --features shadow-estimate-report and normal cargo run execution".into()),
        #[cfg(feature = "datafusion-baseline-contract-validate")]
        Some("datafusion-baseline-contract-validate") => datafusion_baseline_contract_validate::run(args.collect()).await,
        #[cfg(not(feature = "datafusion-baseline-contract-validate"))]
        Some("datafusion-baseline-contract-validate") => Err("datafusion-baseline-contract-validate requires --features datafusion-baseline-contract-validate and normal cargo run execution".into()),
        #[cfg(feature = "single-node-multi-gpu-validate")]
        Some("single-node-multi-gpu-validate") => single_node_multi_gpu_validate::run(args.collect()),
        #[cfg(not(feature = "single-node-multi-gpu-validate"))]
        Some("single-node-multi-gpu-validate") => Err("single-node-multi-gpu-validate requires --features single-node-multi-gpu-validate and normal cargo run execution".into()),
        Some("-h" | "--help") | None => {
            print_usage();
            if command.is_none() { Err("missing tool command".into()) } else { Ok(()) }
        },
        Some(other) => {
            print_usage();
            Err(format!("unknown tools command: {other}").into())
        },
    }
}

#[cfg(not(test))]
fn print_usage() {
    eprintln!(
        "algeon_tools\n\
         \n\
         USAGE:\n\
           cargo run -p tools --features validate-query -- validate-query --sql <SQL> [--format json|human] [--parquet TABLE=PATH]...\n\
           flock /tmp/cudf-gpu.lock cargo run -p tools --features clickbench-stage-probe -- clickbench-stage-probe [OPTIONS]\n\
           flock /tmp/cudf-gpu.lock cargo run -p tools --features shadow-estimate-report -- shadow-estimate-report --workload tpch|tpcds [OPTIONS]\n\
           cargo run -p tools -- flight-sql-cugraph-smoke [URL]\n\
           cargo run -p tools -- flight-sql-query [--connect-timeout-secs N] [URL] [SQL]\n\
           cargo run -p tools [--features flight-sql-stress-check] -- flight-sql-stress --config flight-stress-profile.json --out-dir DIR\n\
           flock /tmp/cudf-gpu.lock cargo run -p tools --features server-runtime-observability-e2e -- server-runtime-observability-e2e [OPTIONS]\n\
           flock /tmp/cudf-gpu.lock cargo run -p tools --features embedded-backend-e2e -- embedded-backend-e2e [--citation-data DIR]\n\
           flock /tmp/cudf-gpu.lock cargo run -p tools --features s3-parquet-e2e -- s3-parquet-e2e\n\
           flock /tmp/cudf-gpu.lock cargo run -p tools --features iceberg-local-e2e -- iceberg-local-e2e\n\
           flock /tmp/cudf-gpu.lock cargo run -p tools --features cugraph-oracle -- cugraph-fixture-e2e <pagerank|bfs-include-edges|bfs-utf8-include-edges|bfs-utf8-path|bfs-utf8-predicates>\n\
           flock /tmp/cudf-gpu.lock cargo run -p tools --features datafusion-baseline-contract-validate -- datafusion-baseline-contract-validate [--out-dir DIR]\n\
           cargo run -p tools --features single-node-multi-gpu-validate -- single-node-multi-gpu-validate --config run-profile.json --out-dir run-artifacts --dry-run\n           cargo run -p tools --features single-node-multi-gpu-validate -- single-node-multi-gpu-validate --config run-profile.json --out-dir run-artifacts --fixture-preflight\n           flock /tmp/cudf-gpu.lock cargo run --release -p tools --features single-node-multi-gpu-validate-run -- single-node-multi-gpu-validate --config run-profile.json --out-dir run-artifacts --measured-run [--nsight-trace PATH]"
    );
}

#[cfg(all(feature = "cugraph-oracle", not(test)))]
async fn run_cugraph_fixture_e2e(case: Option<String>) -> ToolResult<()> {
    match case.as_deref() {
        Some("pagerank") => {
            run_pagerank_filter_sort_limit_acceptance(reset_arrow_host_interop_observation_for_test, || {
                assert_eq!(arrow_host_import_call_count_for_test(), 0);
                assert_eq!(arrow_host_export_call_count_for_test(), 1);
            })
            .await;
        },
        Some("bfs-include-edges") => cugraph_bfs_predicate_fixture::run_numeric_include_edges_acceptance().await,
        Some("bfs-utf8-include-edges") => cugraph_bfs_predicate_fixture::run_utf8_include_edges_acceptance().await,
        Some("bfs-utf8-path") => cugraph_bfs_predicate_fixture::run_utf8_path_acceptance().await,
        Some("bfs-utf8-predicates") => cugraph_bfs_predicate_fixture::run_utf8_vertex_predicates_acceptance().await,
        Some(other) => return Err(format!("unknown cugraph fixture acceptance case: {other}").into()),
        None => return Err("cugraph-fixture-e2e requires an acceptance case".into()),
    }
    Ok(())
}
