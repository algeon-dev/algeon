//! Snapshot consistency across execution modes and native results for local Iceberg tables.

#[path = "support/evolution.rs"]
mod evolution_fixture;
#[path = "support/warehouse.rs"]
mod support;

use std::{collections::HashMap, sync::Arc, time::Duration};

use algeon::{
    AttemptOptions,
    backend::{GpuBackend, GpuDeviceConfig, GpuDeviceProfile, GpuMemoryOwnership},
    error::{ErrorCode, QueryFailure},
    native_exec::{NativeExecutionConfig, SourceChunking, below_native_admission},
    planner::GpuExecutionMode,
};
use datafusion::{
    arrow::{
        array::{Int64Array, RecordBatch},
        compute::concat_batches,
        datatypes::DataType,
        util::pretty::pretty_format_batches,
    },
    datasource::{
        file_format::parquet::ParquetFormat,
        listing::{ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl},
    },
    execution::SessionStateBuilder,
    physical_plan::displayable,
    prelude::{SessionConfig, SessionContext},
};
use futures::TryStreamExt;
use iceberg::spec::{NestedField, PrimitiveType, Type};
use query_runtime::observability::{
    AttemptCapacityDisposition, AttemptCleanupDisposition, AttemptDisposition, AttemptOutcome,
};

use crate::support::{Warehouse, delete_cases, people_schema, write_people};

const SQL: &str = "SELECT name, year, SUM(id) AS total FROM {table} WHERE id > 1 GROUP BY name, year ORDER BY name";

fn sorted_text(batches: &[RecordBatch]) -> String {
    pretty_format_batches(batches).unwrap().to_string()
}

async fn collect_native(backend: &GpuBackend, ctx: &SessionContext, sql: &str) -> Vec<RecordBatch> {
    let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let plan = attempt.plan_sql(ctx, sql).await.unwrap_or_else(|error| panic!("{sql}: {error:?}"));
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    let operators = rendered.lines().map(|line| line.trim().split(':').next().unwrap()).collect::<Vec<_>>();
    assert_eq!(operators, ["NativeAdmissionExec", "AlgeonNativeExec"], "{rendered}");
    let native = attempt.execute_physical_plan(plan, ctx).unwrap().try_collect::<Vec<_>>().await.unwrap();
    assert_eq!(attempt.completion().await.cleanup_disposition, AttemptCleanupDisposition::Completed);
    native
}

fn session(mode: GpuExecutionMode) -> (GpuBackend, SessionContext) {
    session_with_chunking(mode, SourceChunking::default())
}

fn session_with_chunking(mode: GpuExecutionMode, chunking: SourceChunking) -> (GpuBackend, SessionContext) {
    let device = GpuDeviceConfig::new(GpuDeviceProfile::new(0), GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder()
        .with_devices([device])
        .with_native_execution_config(NativeExecutionConfig::new(chunking))
        .with_execution_mode(mode)
        .build()
        .expect("the Iceberg GPU test requires CUDA device 0");
    let state = backend
        .install_on(
            SessionStateBuilder::new_with_default_features()
                .with_config(SessionConfig::new().with_target_partitions(4).with_repartition_file_min_size(1)),
        )
        .unwrap()
        .build();
    (backend, SessionContext::new_with_state(state))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn both_scans_use_the_snapshot_resolved_before_an_external_append() {
    let sql = "SELECT id FROM iceberg.ns.people WHERE id < 100
               UNION ALL SELECT id FROM iceberg.ns.people WHERE id >= 100 ORDER BY id";
    for (mode, expected) in [
        (GpuExecutionMode::NativeRequired, AttemptDisposition::Native),
        (GpuExecutionMode::NativePreferred, AttemptDisposition::Native),
        (GpuExecutionMode::FunctionsOnly, AttemptDisposition::CpuFallback),
    ] {
        let warehouse = Warehouse::new().await;
        let table = warehouse.create_table("people", people_schema(), None, HashMap::new()).await;
        let table = warehouse.append(&table, write_people(&table, &[1, 101]).await).await;
        let (backend, ctx) = session(mode);
        warehouse.register(&ctx).await;

        let resolved = ctx.sql(sql).await.unwrap();
        // Each branch would gain a row if it reloaded the table during physical planning.
        let updated = warehouse.append(&table, write_people(&table, &[2, 102]).await).await;
        assert_ne!(table.metadata().current_snapshot_id(), updated.metadata().current_snapshot_id());
        assert_eq!(table.metadata().current_schema_id(), updated.metadata().current_schema_id());

        for (frame, ids) in [(resolved, vec![1, 101]), (ctx.sql(sql).await.unwrap(), vec![1, 2, 101, 102])] {
            let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
            let batches = attempt.execute_dataframe(frame).await.unwrap().try_collect::<Vec<_>>().await.unwrap();
            assert_eq!(attempt.completion().await.disposition, expected, "{mode}");
            let rows = concat_batches(&batches[0].schema(), &batches).unwrap();
            let actual = rows.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            assert_eq!(actual, &Int64Array::from(ids), "{mode}: {sql}");
        }
        backend.close_and_wait(Duration::from_secs(10)).unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_local_warehouse_table_executes_natively_with_listing_table_results() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("people", people_schema(), None, HashMap::new()).await;
    let mut files = write_people(&table, &[1, 2, 3, 250]).await;
    files.extend(write_people(&table, &[101, 102, 103]).await);
    let data_dir = files[0].file_path().rsplit_once('/').unwrap().0.to_string();
    let table = warehouse.append(&table, files).await;

    let (backend, ctx) = session(GpuExecutionMode::NativeRequired);
    warehouse.register(&ctx).await;

    let native = collect_native(&backend, &ctx, &SQL.replace("{table}", "iceberg.ns.people")).await;

    let cpu = SessionContext::new();
    let options = ListingOptions::new(Arc::new(ParquetFormat::default())).with_file_extension(".parquet");
    let config = ListingTableConfig::new(ListingTableUrl::parse(format!("{data_dir}/")).unwrap())
        .with_listing_options(options)
        .infer_schema(&cpu.state())
        .await
        .unwrap();
    cpu.register_table("listing", Arc::new(ListingTable::try_new(config).unwrap())).unwrap();
    let expected = cpu.sql(&SQL.replace("{table}", "listing")).await.unwrap().collect().await.unwrap();

    assert_eq!(native.iter().map(RecordBatch::num_rows).sum::<usize>(), 6);
    assert_eq!(sorted_text(&native), sorted_text(&expected));

    let bonus = NestedField::optional(4, "bonus", Type::Primitive(PrimitiveType::Long));
    warehouse.commit_schema(&table, people_schema().into_builder().with_fields([bonus.into()]).build().unwrap()).await;
    let sql = "SELECT id, bonus FROM iceberg.ns.people WHERE bonus IS NULL ORDER BY id";
    let native = collect_native(&backend, &ctx, sql).await;
    let rows = concat_batches(&native[0].schema(), &native).unwrap();
    let schema = rows.schema();
    let field = schema.field_with_name("bonus").unwrap();
    assert_eq!(field.data_type(), &DataType::Int64);
    assert!(field.is_nullable());
    let ids = rows.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(ids, &Int64Array::from(vec![1, 2, 3, 101, 102, 103, 250]));
    assert_eq!(rows.column(1).null_count(), 7);
    for (name, reverse) in [("forward", false), ("backward", true)] {
        warehouse.mixed_layouts(name, reverse).await;
        let table = format!("iceberg.ns.{name}");
        let native = collect_native(&backend, &ctx, &format!("SELECT * FROM {table} ORDER BY id")).await;
        let rows = concat_batches(&native[0].schema(), &native).unwrap();
        for (name, values) in [
            ("id", vec![Some(101), Some(102), Some(103), Some(104)]),
            ("value_now", vec![Some(1), Some(2), Some(1), None]),
            ("amount", vec![None, None, Some(50), None]),
        ] {
            let column = rows.column_by_name(name).unwrap().as_any().downcast_ref::<Int64Array>().unwrap();
            assert_eq!(column, &Int64Array::from(values));
            assert_eq!(rows.schema().field_with_name(name).unwrap().is_nullable(), name != "id");
        }
        for (sql, expected) in [
            ("SELECT id FROM @ WHERE value_now = 1 ORDER BY id", vec![101, 103]),
            ("SELECT id FROM @ WHERE amount IS NULL ORDER BY id", vec![101, 102, 104]),
            ("SELECT id FROM @ ORDER BY value_now DESC NULLS LAST, id LIMIT 2", vec![102, 101]),
            (
                "SELECT a.id FROM @ a JOIN @ b ON a.value_now = b.value_now WHERE b.amount = 50 ORDER BY a.id",
                vec![101, 103],
            ),
            ("SELECT SUM(amount) FROM @", vec![50]),
            ("SELECT COUNT(amount) FROM @", vec![1]),
            ("SELECT COUNT(*) FROM @", vec![4]),
        ] {
            let native = collect_native(&backend, &ctx, &sql.replace('@', &table)).await;
            let rows = concat_batches(&native[0].schema(), &native).unwrap();
            let actual = rows.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            assert_eq!(actual, &Int64Array::from(expected), "{sql}");
        }
    }
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn native_reads_preserve_evolution_and_position_deletes() {
    let warehouse = Warehouse::new().await;
    evolution_fixture::prepare(&warehouse).await;
    warehouse.deleted_people().await;
    let (backend, ctx) = session(GpuExecutionMode::NativeRequired);
    warehouse.register(&ctx).await;
    evolution_fixture::check_values(&collect_native(&backend, &ctx, evolution_fixture::VALUES).await);
    evolution_fixture::check_totals(&collect_native(&backend, &ctx, evolution_fixture::TOTALS).await);
    for (sql, expected) in evolution_fixture::cases().into_iter().chain(delete_cases()) {
        let batches = collect_native(&backend, &ctx, sql).await;
        let mut actual = batches
            .iter()
            .flat_map(|batch| {
                let column = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                column.iter().map(Option::unwrap)
            })
            .collect::<Vec<_>>();
        actual.sort_unstable();
        assert_eq!(actual, expected, "{sql}");
    }
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn position_deletes_keep_file_offsets_across_chunks_and_scan_limits() {
    let warehouse = Warehouse::new().await;
    warehouse.retry_deletes().await;
    let chunking = SourceChunking::try_new(32 * 1024, 1, 4, 1).unwrap();
    let (backend, ctx) = session_with_chunking(GpuExecutionMode::NativeRequired, chunking);
    warehouse.register(&ctx).await;
    ctx.sql("SET datafusion.execution.parquet.pushdown_filters = true").await.unwrap().collect().await.unwrap();
    for cancel in [false, true] {
        let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
        let mut stream = attempt.execute_sql(&ctx, "SELECT id FROM iceberg.ns.retry_deleted").await.unwrap();
        // Poll through admission before abandoning the stream.
        assert!(stream.try_next().await.unwrap().is_some());
        if cancel {
            attempt.cancellation().cancel();
        }
        drop(stream);
        let report = attempt.completion().await;
        assert_eq!(report.cleanup_disposition, AttemptCleanupDisposition::Completed);
        assert_eq!(report.capacity_disposition, AttemptCapacityDisposition::Released);
        assert!(matches!(
            (cancel, &report.outcome),
            (true, AttemptOutcome::Cancelled) | (false, AttemptOutcome::Dropped)
        ));
    }
    for (suffix, first, take) in [("", 0, 32752), ("WHERE id >= 8192", 8192, 24564), ("LIMIT 4096", 0, 4096)] {
        let sql = format!("SELECT id FROM iceberg.ns.retry_deleted {suffix}");
        let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
        let plan = attempt.plan_sql(&ctx, &sql).await.unwrap();
        let batches =
            attempt.execute_physical_plan(Arc::clone(&plan), &ctx).unwrap().try_collect::<Vec<_>>().await.unwrap();
        let report = attempt.completion().await;
        assert_eq!(report.disposition, AttemptDisposition::Native);
        assert_eq!(report.cleanup_disposition, AttemptCleanupDisposition::Completed);
        let metrics = below_native_admission(&plan).metrics().unwrap();
        let committed = metrics.sum_by_name("source_chunks_committed").unwrap().as_usize();
        assert!(committed > 1, "{sql}: {committed}");
        if first == 8192 {
            assert_eq!(metrics.sum_by_name("row_groups_committed").unwrap().as_usize(), 6, "{sql}");
        }
        let ids = batches.iter().flat_map(|batch| {
            batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().iter().map(Option::unwrap)
        });
        let expected = (first..32768_i64).filter(|id| !matches!(id % 4096, 0 | 4095)).take(take);
        assert!(ids.eq(expected), "{sql}");
    }
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn position_delete_retry_under_cap() {
    let warehouse = Warehouse::new().await;
    warehouse.retry_deletes().await;
    let chunking = SourceChunking::try_new(64 * 1024 * 1024, 8, 8, 1).unwrap();
    let (backend, ctx) = session_with_chunking(GpuExecutionMode::NativeRequired, chunking);
    warehouse.register(&ctx).await;
    let sql = "SELECT id FROM iceberg.ns.retry_deleted";

    // The tiny pages require more decoder scratch than a single group can
    // obtain under this cap. A later attempt must still be able to run.
    let failed = backend.begin_attempt(AttemptOptions::default().with_query_cap_bytes(512 * 1024)).unwrap();
    let error = failed.execute_sql(&ctx, sql).await.unwrap().try_collect::<Vec<_>>().await.unwrap_err();
    assert_eq!(QueryFailure::from(error).code(), ErrorCode::QueryMemoryLimitExceeded);
    let report = failed.completion().await;
    assert_eq!(report.cleanup_disposition, AttemptCleanupDisposition::Completed);
    assert_eq!(report.capacity_disposition, AttemptCapacityDisposition::Released);

    // The output fits in 4 MiB, but decoding all eight groups at once does not.
    let attempt = backend.begin_attempt(AttemptOptions::default().with_query_cap_bytes(4 * 1024 * 1024)).unwrap();
    let plan = attempt.plan_sql(&ctx, sql).await.unwrap();
    let batches =
        attempt.execute_physical_plan(Arc::clone(&plan), &ctx).unwrap().try_collect::<Vec<_>>().await.unwrap();
    let report = attempt.completion().await;
    assert_eq!(report.disposition, AttemptDisposition::Native);
    assert_eq!(report.cleanup_disposition, AttemptCleanupDisposition::Completed);
    assert_eq!(report.capacity_disposition, AttemptCapacityDisposition::Released);
    let metrics = below_native_admission(&plan).metrics().unwrap();
    let metric = |name| metrics.sum_by_name(name).unwrap().as_usize();
    assert_eq!(metric("source_chunks_planned"), 1);
    assert!(metric("source_chunks_retried") > 0);
    assert!(metric("source_chunks_committed") > 1);
    assert_eq!(metric("row_groups_committed"), 8);
    let ids = batches
        .iter()
        .flat_map(|batch| batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().iter().map(Option::unwrap));
    assert!(ids.eq((0..32768_i64).filter(|id| !matches!(id % 4096, 0 | 4095))));
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}
