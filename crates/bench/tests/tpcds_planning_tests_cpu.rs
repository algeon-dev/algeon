//! TPC-DS planning under the GPU execution requirement of the SF100 benchmark.
//!
//! `tpcds_gpu_cpu_bench` accepts the `sf100_gpu_throughput` profile planned here, the
//! tolerant statistical aggregate mode and `native_no_datafusion_cpu`, which
//! fails planning when the completed plan keeps a DataFusion CPU operator.
//! These cases plan the same configuration over the tiny TPC-DS dataset, which
//! has the TPC-DS column types, without a device.

use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use algeon::{
    planner::{NativePlanningDiagnostics, plan_with_native_diagnostics},
    session::AlgeonSessionStateBuilderExt,
};
use bench::report_workload::{
    RelationalExecutionSelection,
    tpcds::{
        ALGEON_TPCDS_NATIVE_PROFILE_ENV, TPCDS_NATIVE_PROFILE_SF100_GPU_THROUGHPUT,
        register_tpcds_tables_with_native_metadata, tpcds_native_analytics_optimizer_config_with_profile_settings,
        tpcds_native_profile_settings_with_env, tpcds_native_report_session_config,
    },
};
use datafusion::{execution::SessionStateBuilder, physical_plan::displayable, prelude::SessionContext};
use query_planning::optimizer::DimensionDerivedRowGroupPruningRejectedReason;
use workloads::tpcds::{TPCDS_QUERIES, write_tiny_tpcds_parquet_dataset};

/// q06 and q65 compare a column with a scalar subquery that DataFusion
/// decorrelates into a semi join, and q58 compares the revenues of three
/// inner-joined aggregates. Each join residual casts a `Float64` product such
/// as `1.2 * avg(...)` to `Decimal128(30, 15)`, a cast that fails on values
/// outside that precision, so it runs on the key-matched pairs only.
#[tokio::test]
async fn tpcds_join_residuals_with_checked_decimal_casts_plan_without_datafusion_cpu() {
    let dataset = TinyTpcds::new("algeon-bench-tpcds-required-planning");
    let ctx = dataset.context(false).await;

    let mut failures = Vec::new();
    for query_id in ["q06", "q58", "q65"] {
        let query = TPCDS_QUERIES.iter().find(|query| query.id == query_id).unwrap();
        let (state, logical) = ctx.sql(query.sql).await.unwrap().into_parts();
        if let Err(error) = plan_with_native_diagnostics(&state, &logical).await {
            failures.push(format!("{query_id}: {error}"));
        }
    }
    assert!(failures.is_empty(), "queries kept DataFusion CPU operators: {failures:#?}");
}

/// DataFusion keeps a `FilterExec` above each filtered scan with
/// `datafusion.execution.parquet.pushdown_filters` off, its default, and drops
/// it when the option is on. Lowering attaches the scan's predicate to the
/// native source either way, so a query plans the same native plan, or fails
/// planning the same way, under both settings.
///
/// Two queries are left out because DataFusion's own plans differ in more than
/// the `FilterExec`. In q13 the filter changes the statistics DataFusion orders
/// joins by. In q41 DataFusion computes a common subexpression of the filter in
/// the scan's projection, which the filter then reads.
#[tokio::test]
async fn tpcds_native_plans_do_not_depend_on_parquet_filter_pushdown() {
    let dataset = TinyTpcds::new("algeon-bench-tpcds-pushdown-planning");
    let off = dataset.context(false).await;
    let on = dataset.context(true).await;
    let mut differences = Vec::new();
    for query in TPCDS_QUERIES.iter().filter(|query| !["q13", "q41"].contains(&query.id)) {
        let off_plan = native_plan_text(&off, query.sql).await;
        let on_plan = native_plan_text(&on, query.sql).await;
        if off_plan != on_plan {
            differences.push(format!("{}\n--- off\n{off_plan:?}\n--- on\n{on_plan:?}", query.id));
        }
    }
    assert!(differences.is_empty(), "native plans differ with filter pushdown: {}", differences.join("\n"));
}

/// The verbose physical plan, in which each native wrapper prints its native
/// plan.
async fn native_plan_text(ctx: &SessionContext, sql: &str) -> Result<String, String> {
    let (state, logical) = ctx.sql(sql).await.unwrap().into_parts();
    plan_with_native_diagnostics(&state, &logical)
        .await
        .map(|(plan, _)| displayable(plan.as_ref()).indent(true).to_string())
        .map_err(|error| error.to_string())
}

/// The shared scalar family of q88 and the dimension-derived pruning of q03
/// read the predicates of their scans from the native sources, which carry
/// them with `pushdown_filters` at its default.
#[tokio::test]
async fn tpcds_scalar_family_and_dimension_pruning_form_with_default_filter_pushdown() {
    let dataset = TinyTpcds::new("algeon-bench-tpcds-default-pushdown-rules");
    let ctx = dataset.context(false).await;

    let diagnostics = native_diagnostics(&ctx, "q88").await;
    let family = &diagnostics.native_optimizer.shared_subplan_materialization;
    assert!(family.applied_count > 0, "q88 forms no shared scalar family: {family:#?}");

    let diagnostics = native_diagnostics(&ctx, "q03").await;
    let pruning = &diagnostics.native_optimizer.dimension_derived_row_group_pruning;
    let date_dimension = pruning
        .candidates
        .iter()
        .find(|candidate| candidate.dimension_key_column.as_deref() == Some("d_date_sk"))
        .unwrap_or_else(|| panic!("q03 considers no pruning from date_dim: {pruning:#?}"));
    assert_ne!(
        date_dimension.rejected_reason,
        Some(DimensionDerivedRowGroupPruningRejectedReason::DimensionPredicateAbsent),
        "q03 finds no date_dim predicate: {pruning:#?}"
    );
}

async fn native_diagnostics(ctx: &SessionContext, query_id: &str) -> NativePlanningDiagnostics {
    let query = TPCDS_QUERIES.iter().find(|query| query.id == query_id).unwrap();
    let (state, logical) = ctx.sql(query.sql).await.unwrap().into_parts();
    plan_with_native_diagnostics(&state, &logical).await.unwrap().1
}

/// The tiny TPC-DS dataset, planned with the `sf100_gpu_throughput` profile of `tpcds_gpu_cpu_bench`.
struct TinyTpcds {
    dir: PathBuf,
}

impl TinyTpcds {
    fn new(prefix: &str) -> Self {
        let id = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("{prefix}-{id}"));
        fs::create_dir_all(&dir).unwrap();
        write_tiny_tpcds_parquet_dataset(&dir).unwrap();
        Self { dir }
    }

    async fn context(&self, pushdown_filters: bool) -> SessionContext {
        let profile = tpcds_native_profile_settings_with_env(|name| {
            (name == ALGEON_TPCDS_NATIVE_PROFILE_ENV).then(|| TPCDS_NATIVE_PROFILE_SF100_GPU_THROUGHPUT.to_string())
        });
        let optimizer_config = RelationalExecutionSelection::strict_native()
            .configure_native_optimizer(tpcds_native_analytics_optimizer_config_with_profile_settings(&profile))
            .unwrap();
        let mut config = tpcds_native_report_session_config();
        config.options_mut().execution.parquet.pushdown_filters = pushdown_filters;
        let state = SessionStateBuilder::new_with_default_features()
            .with_config(config)
            .with_algeon_native(optimizer_config)
            .build();
        let ctx = SessionContext::new_with_state(state);
        register_tpcds_tables_with_native_metadata(&ctx, &self.dir).await.unwrap();
        ctx
    }
}

impl Drop for TinyTpcds {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}
