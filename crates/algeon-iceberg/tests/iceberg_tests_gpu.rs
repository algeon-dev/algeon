//! Snapshot consistency across execution modes and native results for local Iceberg tables.

#[path = "support/evolution.rs"]
mod evolution_fixture;
#[path = "support/warehouse.rs"]
mod support;

use std::{collections::HashMap, sync::Arc, time::Duration};

use algeon::{
    AttemptOptions, QueryAttemptReport,
    backend::{GpuBackend, GpuDeviceConfig, GpuDeviceProfile, GpuMemoryOwnership},
    error::{ErrorCode, QueryFailure},
    native_exec::{NativeExecutionConfig, SourceChunking, below_native_admission},
    native_report::NativeDataFusionExecutionMetrics,
    planner::GpuExecutionMode,
};
use datafusion::{
    arrow::{
        array::{ArrayRef, Float32Array, Int64Array, RecordBatch},
        compute::concat_batches,
        datatypes::{DataType, Schema as ArrowSchema},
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
use iceberg::spec::{NestedField, PrimitiveType, Schema, Type};
use query_engine::exec::set_vector_shard_element_limit_for_tests;
use query_runtime::observability::{
    AttemptCapacityDisposition, AttemptCleanupDisposition, AttemptDisposition, AttemptOutcome,
};

use crate::support::{
    STREAMED_GROUPS, STREAMED_ROWS_PER_GROUP, Warehouse, data_file, delete_cases, field_with_id, people_schema,
    streamed_row_is_deleted, write_parquet, write_people,
};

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
    warehouse.equality_deletes().await;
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

/// Native scans with position deletes answer as the CPU plan does across
/// several files, limits and offsets above and below aggregates, and a
/// self-join of two delete formats. `NativeRequired` plans one partition;
/// `NativePreferred` keeps four, so a limit DataFusion pushes into the delete
/// filter sits below a merge of byte-range partitions. An unordered limit may
/// return any rows the table keeps.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn delete_scans_match_the_cpu_plan_across_partitions_and_limits() {
    let warehouse = Warehouse::new().await;
    warehouse.deleted_people().await;
    warehouse.retry_deletes().await;
    let cpu = SessionContext::new_with_config(
        SessionConfig::new().with_target_partitions(4).with_repartition_file_min_size(1),
    );
    warehouse.register(&cpu).await;
    let exact = [
        "SELECT id FROM iceberg.ns.deleted ORDER BY id LIMIT 4 OFFSET 3",
        "SELECT id FROM iceberg.ns.dv_deleted ORDER BY id DESC LIMIT 5 OFFSET 2",
        "SELECT id % 3 AS r, COUNT(*) AS n, SUM(id) AS s FROM iceberg.ns.dv_deleted GROUP BY id % 3 ORDER BY r",
        "SELECT COUNT(*) FROM (SELECT id FROM iceberg.ns.deleted LIMIT 5 OFFSET 4)",
        "SELECT COUNT(*), SUM(id) FROM iceberg.ns.retry_deleted WHERE id % 7 = 0",
        "SELECT id FROM iceberg.ns.retry_dv_deleted ORDER BY id LIMIT 3 OFFSET 4090",
        "SELECT COUNT(*) FROM (SELECT id FROM iceberg.ns.retry_deleted WHERE id > 10 LIMIT 100)",
        "SELECT COUNT(*), SUM(a.id) FROM iceberg.ns.retry_deleted a JOIN iceberg.ns.retry_dv_deleted b ON a.id = b.id",
    ];
    // (limited query, the same query without its limit, limit)
    let unordered = [
        ("SELECT id FROM iceberg.ns.deleted LIMIT 4", "SELECT id FROM iceberg.ns.deleted", 4),
        (
            "SELECT id FROM iceberg.ns.deleted WHERE id % 2 = 0 LIMIT 4",
            "SELECT id FROM iceberg.ns.deleted WHERE id % 2 = 0",
            4,
        ),
        (
            "SELECT id FROM iceberg.ns.retry_deleted WHERE id % 3 = 0 LIMIT 5 OFFSET 2",
            "SELECT id FROM iceberg.ns.retry_deleted WHERE id % 3 = 0",
            5,
        ),
    ];
    let ids = |batches: &[RecordBatch]| {
        batches
            .iter()
            .flat_map(|batch| batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().to_vec())
            .collect::<Vec<_>>()
    };
    for mode in [GpuExecutionMode::NativeRequired, GpuExecutionMode::NativePreferred] {
        let (backend, ctx) = session(mode);
        warehouse.register(&ctx).await;
        for sql in exact {
            let expected = sorted_text(&cpu.sql(sql).await.unwrap().collect().await.unwrap());
            assert_eq!(sorted_text(&collect_native(&backend, &ctx, sql).await), expected, "{mode}: {sql}");
        }
        for (sql, unlimited, limit) in unordered {
            let kept = ids(&cpu.sql(unlimited).await.unwrap().collect().await.unwrap());
            let actual = ids(&collect_native(&backend, &ctx, sql).await);
            assert_eq!(actual.len(), limit, "{mode}: {sql}");
            assert!(actual.iter().all(|id| kept.contains(id)), "{mode}: {sql} returned {actual:?}");
        }
        backend.close_and_wait(Duration::from_secs(10)).unwrap();
    }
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
    let cases = [("", 0, 32752), ("WHERE id >= 8192", 8192, 24564), ("LIMIT 4096", 0, 4096)];
    for (table, (suffix, first, take)) in
        ["retry_deleted", "retry_dv_deleted"].into_iter().flat_map(|table| cases.map(|case| (table, case)))
    {
        let sql = format!("SELECT id FROM iceberg.ns.{table} {suffix}");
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
    // The Parquet deletes and the deletion vector name the same rows.
    for table in ["retry_deleted", "retry_dv_deleted"] {
        let sql = format!("SELECT id FROM iceberg.ns.{table}");
        let sql = sql.as_str();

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
        let ids = batches.iter().flat_map(|batch| {
            batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().iter().map(Option::unwrap)
        });
        assert!(ids.eq((0..32768_i64).filter(|id| !matches!(id % 4096, 0 | 4095))), "{sql}");
    }
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}

/// An equality delete whose keys exceed the grant fails during execution
/// with the memory limit and releases its capacity, so the next attempt
/// answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn equality_delete_failures_release_capacity_for_the_next_attempt() {
    let warehouse = Warehouse::new().await;
    warehouse.large_key_deletes().await;
    let (backend, ctx) = session(GpuExecutionMode::NativeRequired);
    warehouse.register(&ctx).await;
    let sql = "SELECT SUM(id), COUNT(*) FROM iceberg.ns.keys_deleted";
    let finished = |report: &QueryAttemptReport| {
        assert_eq!(report.cleanup_disposition, AttemptCleanupDisposition::Completed);
        assert_eq!(report.capacity_disposition, AttemptCapacityDisposition::Released);
    };

    let capped = backend.begin_attempt(AttemptOptions::default().with_query_cap_bytes(4 * 1024 * 1024)).unwrap();
    let error = capped.execute_sql(&ctx, sql).await.unwrap().try_collect::<Vec<_>>().await.unwrap_err();
    assert_eq!(QueryFailure::from(error).code(), ErrorCode::QueryMemoryLimitExceeded);
    finished(&*capped.completion().await);

    let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let batches = attempt.execute_sql(&ctx, sql).await.unwrap().try_collect::<Vec<_>>().await.unwrap();
    let report = attempt.completion().await;
    assert_eq!(report.disposition, AttemptDisposition::Native);
    finished(&report);
    let sum = batches[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
    let count = batches[0].column(1).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
    assert_eq!((sum, count), ((1_i64 << 20) * (1 << 20), 1 << 20));
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}

/// Removing deleted rows from each decoded chunk lets a streaming aggregate
/// read a file whose decoded rows exceed the grant. Mapping deletes through a
/// per-file `ROW_NUMBER` window needed the whole 16 MiB file decoded at once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn position_deletes_stream_a_file_larger_than_the_grant() {
    let warehouse = Warehouse::new().await;
    warehouse.streamed_deletes().await;
    let chunking = SourceChunking::try_new(1024 * 1024, 1, 4, 1).unwrap();
    let (backend, ctx) = session_with_chunking(GpuExecutionMode::NativeRequired, chunking);
    warehouse.register(&ctx).await;
    let rows = 0..STREAMED_GROUPS * STREAMED_ROWS_PER_GROUP;
    let survivors = || rows.clone().filter(|&id| !streamed_row_is_deleted(id));
    let upper = 21 * STREAMED_ROWS_PER_GROUP;
    // The fully deleted group 20 is never read. Footer statistics keep
    // groups 10, 30 and 31 for the last query, so group 10's first and
    // last rows sit at output positions 0 and 65,535 of its chunk.
    let (middle, tail) = (10 * STREAMED_ROWS_PER_GROUP, 30 * STREAMED_ROWS_PER_GROUP);
    let in_middle_or_tail = |id: i64| (middle..middle + STREAMED_ROWS_PER_GROUP).contains(&id) || id >= tail;
    // Each chunk uploads the part of the file bitmap its row groups cover.
    // Groups 0 to 3 each fill one 8 KiB bitmap container; group 10 is one
    // run. A chunk adds at most 64 bytes of headers.
    let deleted_outside_group_20 =
        rows.clone().filter(|&id| streamed_row_is_deleted(id) && id / STREAMED_ROWS_PER_GROUP != 20).count();
    let deleted_in_group_10 = STREAMED_ROWS_PER_GROUP as usize - 2;
    let cases = [
        ("SELECT SUM(id) FROM @".to_string(), survivors().sum::<i64>(), 31, (deleted_outside_group_20, 4)),
        (
            "SELECT COUNT(*) FROM @ WHERE id > 7".to_string(),
            survivors().filter(|&id| id > 7).count() as i64,
            31,
            (deleted_outside_group_20, 4),
        ),
        (
            format!("SELECT SUM(id) FROM @ WHERE id < {upper}"),
            survivors().filter(|&id| id < upper).sum(),
            20,
            (deleted_outside_group_20, 4),
        ),
        (
            format!(
                "SELECT SUM(id) FROM @ WHERE id BETWEEN {middle} AND {} OR id >= {tail}",
                middle + STREAMED_ROWS_PER_GROUP - 1
            ),
            survivors().filter(|&id| in_middle_or_tail(id)).sum(),
            3,
            (deleted_in_group_10, 0),
        ),
    ];
    // The Parquet deletes and the dense deletion vector name the same rows.
    let tables = ["iceberg.ns.streamed_deleted", "iceberg.ns.streamed_dv_deleted"];
    for (table, (sql, expected, row_groups, (uploaded_rows, dense_containers))) in
        tables.into_iter().flat_map(|table| cases.clone().map(|case| (table, case)))
    {
        let sql = sql.replace('@', table);
        let attempt = backend.begin_attempt(AttemptOptions::default().with_query_cap_bytes(8 * 1024 * 1024)).unwrap();
        let plan = attempt.plan_sql(&ctx, &sql).await.unwrap();
        let batches =
            attempt.execute_physical_plan(Arc::clone(&plan), &ctx).unwrap().try_collect::<Vec<_>>().await.unwrap();
        let report = attempt.completion().await;
        assert_eq!(report.disposition, AttemptDisposition::Native, "{sql}");
        assert_eq!(report.capacity_disposition, AttemptCapacityDisposition::Released, "{sql}");
        let metrics = below_native_admission(&plan).metrics().unwrap();
        let metric = |name| metrics.sum_by_name(name).unwrap().as_usize();
        assert_eq!(metric("row_groups_committed"), row_groups, "{sql}");
        assert!(metric("source_chunks_committed") > 1, "{sql}");
        // Only the one-row aggregate result leaves the device.
        assert_eq!(metric("device_to_host_materialized_rows"), 1, "{sql}");
        assert_eq!(metric("host_to_device_uploaded_rows"), uploaded_rows, "{sql}");
        let uploaded_bytes = metric("host_to_device_uploaded_bytes");
        let chunks = metric("source_chunks_committed");
        let containers = dense_containers * 8192;
        assert!((containers..=containers + 64 * chunks).contains(&uploaded_bytes), "{sql}: {uploaded_bytes}");
        let rows = concat_batches(&batches[0].schema(), &batches).unwrap();
        let actual = rows.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(actual, &Int64Array::from(vec![expected]), "{sql}");
    }
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}

/// The resident source cache keeps decoded physical rows; each scan removes
/// its own snapshot's deletes on a hit as on a miss.
/// Files from writers that name the Parquet root group differently read in
/// separate batches, and files that share a batch keep their own sequence
/// numbers, so an equality delete spares the rows committed with it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn batched_reads_keep_writer_schemas_and_sequence_numbers_apart() {
    let warehouse = Warehouse::new().await;
    warehouse.mixed_writer_roots().await;
    let (backend, ctx) = session(GpuExecutionMode::NativeRequired);
    warehouse.register(&ctx).await;
    // `roots_eq` reads the two Arrow files at sequences 1 and 2 in one batch,
    // the `table` file alone, and the delete file.
    for (table, expected, reads) in [("roots_mixed", (19_900, 200), (2, 2)), ("roots_eq", (44_845, 299), (3, 4))] {
        let sql = format!("SELECT SUM(id), COUNT(*) FROM iceberg.ns.{table}");
        let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
        let plan = attempt.plan_sql(&ctx, &sql).await.unwrap();
        let batches = attempt
            .execute_physical_plan(Arc::clone(&plan), &ctx)
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error:?}"));
        assert_eq!(attempt.completion().await.disposition, AttemptDisposition::Native);
        let metrics = below_native_admission(&plan).metrics().unwrap();
        let count = |name: &str| metrics.sum_by_name(name).map_or(0, |value| value.as_usize());
        assert_eq!((count("input_batches"), count("source_chunks_committed")), reads, "{sql}");
        let sum = batches[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
        let rows = batches[0].column(1).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
        assert_eq!((sum, rows), expected, "{sql}");
    }
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}

/// The reader looks `id` up in the Bloom filters of a table without position
/// deletes. Position deletes count physical rows, so that scan filters after
/// them. Either way the deleted id is gone and its neighbor is not.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bloom_filter_lookups_keep_deletes() {
    let warehouse = Warehouse::new().await;
    warehouse.bloom_filters().await;
    let (backend, ctx) = session(GpuExecutionMode::NativeRequired);
    warehouse.register(&ctx).await;
    for (table, id, rows, after_bloom_filter) in [
        ("bloom", 42, 1, Some(1)),
        ("bloom", 5000, 0, None),
        ("bloom_position", 42, 0, None),
        ("bloom_position", 46, 1, None),
        ("bloom_equality", 42, 0, Some(1)),
        ("bloom_equality", 46, 1, Some(1)),
    ] {
        let sql = format!("SELECT id, name FROM iceberg.ns.{table} WHERE id = {id}");
        let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
        let plan = attempt.plan_sql(&ctx, &sql).await.unwrap();
        let batches =
            attempt.execute_physical_plan(Arc::clone(&plan), &ctx).unwrap().try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(attempt.completion().await.disposition, AttemptDisposition::Native, "{sql}");
        let ids = batches.iter().flat_map(|batch| {
            batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap().iter().map(Option::unwrap)
        });
        assert_eq!(ids.collect::<Vec<_>>(), vec![id; rows], "{sql}");
        let metrics = below_native_admission(&plan).metrics().unwrap();
        let reads = NativeDataFusionExecutionMetrics::from_metrics(&metrics).source_read_runtime_rows;
        let after = reads.iter().find_map(|read| read.parquet_row_groups_after_bloom_filter);
        assert_eq!(after, after_bloom_filter, "{sql}: {reads:?}");
    }
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn source_cache_hits_apply_the_current_snapshot_deletes() {
    let warehouse = Warehouse::new().await;
    warehouse.retry_deletes().await;
    let profile = GpuDeviceProfile::new(0).with_cache_cap_bytes(256 * 1024 * 1024);
    let device = GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder()
        .with_devices([device])
        .with_execution_mode(GpuExecutionMode::NativeRequired)
        .build()
        .expect("the Iceberg GPU test requires CUDA device 0");
    let state = backend.install_on(SessionStateBuilder::new_with_default_features()).unwrap().build();
    let ctx = SessionContext::new_with_state(state);
    warehouse.register(&ctx).await;
    let deleted = |id: &i64| matches!(id % 4096, 0 | 4095);
    let more_deleted = |id: &i64| matches!(id % 4096, 0 | 2048 | 4095);
    for (index, (table, is_deleted)) in [
        ("retry_deleted", &deleted as &dyn Fn(&i64) -> bool),
        ("retry_more_deleted", &more_deleted),
        ("retry_deleted", &deleted),
    ]
    .into_iter()
    .enumerate()
    {
        let sql = format!("SELECT SUM(id), COUNT(*) FROM iceberg.ns.{table}");
        let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
        let plan = attempt.plan_sql(&ctx, &sql).await.unwrap();
        let batches =
            attempt.execute_physical_plan(Arc::clone(&plan), &ctx).unwrap().try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(attempt.completion().await.disposition, AttemptDisposition::Native);
        let read_time = below_native_admission(&plan).metrics().unwrap().sum_by_name("parquet_read_time").unwrap();
        // Only the first scan decodes the file. A cache hit records no
        // decode time beyond the metric's 1 ns floor.
        assert_eq!(read_time.as_usize() > 1_000, index == 0, "{sql}: {read_time:?}");
        let survivors = (0..32768_i64).filter(|id| !is_deleted(id));
        let expected = (survivors.clone().sum::<i64>(), survivors.count() as i64);
        let sum = batches[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
        let count = batches[0].column(1).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
        assert_eq!((sum, count), expected, "{sql}");
    }
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn vector_index_reuse_follows_the_snapshot_files_and_deletes() {
    let float = Type::Primitive(PrimitiveType::Float);
    let schema = Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::required(2, "d0", float.clone()).into(),
            NestedField::required(3, "d1", float).into(),
            NestedField::required(4, "label", Type::Primitive(PrimitiveType::Long)).into(),
        ])
        .build()
        .unwrap();
    let warehouse = Warehouse::new().await;
    let write = |name: &str, ids: Vec<i64>, d0: Vec<f32>| {
        let fields = vec![
            field_with_id("id", DataType::Int64, false, 1),
            field_with_id("d0", DataType::Float32, false, 2),
            field_with_id("d1", DataType::Float32, false, 3),
            field_with_id("label", DataType::Int64, false, 4),
        ];
        let rows = ids.len();
        let labels = Int64Array::from_iter_values(ids.iter().map(|id| 5_000_000 + id));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Float32Array::from(d0)),
            Arc::new(Float32Array::from(vec![0.0; rows])),
            Arc::new(labels),
        ];
        let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).unwrap();
        let path = warehouse.local_path(name);
        let size = write_parquet(path.as_ref(), &batch);
        data_file(&format!("file://{path}"), size, rows as u64).build().unwrap()
    };
    let table = warehouse.create_table("vectors", schema, None, HashMap::new()).await;
    let grid = write("grid.parquet", (0..32_768).collect(), (0..32_768_u16).map(f32::from).collect());
    let grid_path = grid.file_path().to_string();
    let table = warehouse.append(&table, vec![grid]).await;

    let profile = GpuDeviceProfile::new(0).with_cache_cap_bytes(512 * 1024 * 1024);
    let device = GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder()
        .with_devices([device])
        .with_execution_mode(GpuExecutionMode::NativePreferred)
        .build()
        .expect("the Iceberg GPU test requires CUDA device 0");
    let ctx = backend.session_builder().with_cuvs_sql().build().unwrap();
    warehouse.register(&ctx).await;
    // One list searched whole makes the nearest neighbor exact.
    let nearest = async |table: &str| {
        let sql = format!(
            "SELECT neighbor_id, label FROM cuvs_ivf_flat(dataset => (SELECT id, d0, d1, label FROM iceberg.ns.{table}), \
                 queries => (SELECT 0 AS id, CAST(10.25 AS REAL) AS d0, CAST(0 AS REAL) AS d1), \
                 dataset_columns => ['label'], k => 1, metric => 'sqeuclidean', n_lists => 1, n_probes => 1)"
        );
        let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
        let plan = attempt.plan_sql(&ctx, &sql).await.unwrap();
        let batches = attempt.execute_physical_plan(plan, &ctx).unwrap().try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(attempt.completion().await.cleanup_disposition, AttemptCleanupDisposition::Completed);
        let value = |column: usize| batches[0].column(column).as_any().downcast_ref::<Int64Array>().unwrap().value(0);
        let neighbor = value(0);
        // Deleted rows shift the row numbers of the index and of the label column alike.
        assert_eq!(value(1), 5_000_000 + neighbor, "{table}");
        let metrics = attempt.sealed_native_execution_snapshot().unwrap().metrics;
        let outcomes = metrics
            .vector_index_cache_rows
            .iter()
            .map(|row| row.bypass_reason.clone().unwrap_or_else(|| row.outcome.clone()))
            .collect::<Vec<_>>();
        (neighbor, outcomes.join(","))
    };

    assert_eq!(nearest("vectors").await, (10, "built".to_string()));
    assert_eq!(nearest("vectors").await, (10, "hit".to_string()));
    let closer = write("closer.parquet", vec![1_000_000], vec![10.25]);
    let closer_path = closer.file_path().to_string();
    let table = warehouse.append(&table, vec![closer]).await;
    assert_eq!(nearest("vectors").await, (1_000_000, "built".to_string()), "an append adds a data file");
    let deletes = warehouse.write_position_deletes("closer-deletes.parquet", &[(&closer_path, 0)]);
    warehouse.commit_deletes(&table, "vectors_deleted", vec![deletes]).await;
    assert_eq!(nearest("vectors_deleted").await, (10, "built".to_string()), "a delete keeps the data files");
    assert_eq!(nearest("vectors_deleted").await, (10, "hit".to_string()));
    assert_eq!(nearest("vectors").await, (1_000_000, "hit".to_string()));
    // Each data file is one shard. A search fails when a shard does not have
    // the rows that its footer and deletes leave.
    let deletes = warehouse.write_position_deletes("grid-deletes.parquet", &[(&grid_path, 10), (&grid_path, 4_000)]);
    warehouse.commit_deletes(&table, "vectors_split", vec![deletes]).await;
    set_vector_shard_element_limit_for_tests(Some(32_768 * 2));
    assert_eq!(nearest("vectors_split").await, (1_000_000, "built,small_shard".to_string()));
    assert_eq!(nearest("vectors_split WHERE id < 1000000").await, (11, "small_shard,hit".to_string()));
    set_vector_shard_element_limit_for_tests(None);
    // The predicate is evaluated over the undeleted rows of the same snapshot.
    assert_eq!(nearest("vectors WHERE id < 1000000").await, (10, "hit".to_string()));
    assert_eq!(nearest("vectors_deleted WHERE id <> 10").await, (11, "hit".to_string()));
    backend.close_and_wait(Duration::from_secs(10)).unwrap();
}
