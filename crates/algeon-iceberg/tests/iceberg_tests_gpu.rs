//! Snapshot consistency across execution modes and native results for local Iceberg tables.

#[path = "support/warehouse.rs"]
mod support;

use std::{collections::HashMap, sync::Arc, time::Duration};

use algeon_datafusion::{
    AttemptOptions,
    backend::{AlgeonGpuBackend, AlgeonGpuDeviceConfig, AlgeonGpuDeviceProfile, GpuMemoryOwnership},
    planner::AlgeonGpuExecutionMode,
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
use query_runtime::observability::AttemptDisposition;

use crate::support::{Warehouse, people_schema, write_people};

const SQL: &str = "SELECT name, year, SUM(id) AS total FROM {table} WHERE id > 1 GROUP BY name, year ORDER BY name";

fn sorted_text(batches: &[RecordBatch]) -> String {
    pretty_format_batches(batches).unwrap().to_string()
}

async fn collect_native(backend: &AlgeonGpuBackend, ctx: &SessionContext, sql: &str) -> Vec<RecordBatch> {
    let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
    let plan = attempt.plan_sql(ctx, sql).await.unwrap_or_else(|error| panic!("{sql}: {error:?}"));
    let rendered = displayable(plan.as_ref()).indent(false).to_string();
    let operators = rendered.lines().map(|line| line.trim().split(':').next().unwrap()).collect::<Vec<_>>();
    assert_eq!(operators, ["NativeAdmissionExec", "AlgeonNativeExec"], "{rendered}");
    let native = attempt.execute_physical_plan(plan, ctx).unwrap().try_collect::<Vec<_>>().await.unwrap();
    attempt.completion().await;
    native
}

fn session(mode: AlgeonGpuExecutionMode) -> (AlgeonGpuBackend, SessionContext) {
    let device = AlgeonGpuDeviceConfig::new(AlgeonGpuDeviceProfile::new(0), GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = AlgeonGpuBackend::builder()
        .devices([device])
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
        (AlgeonGpuExecutionMode::NativeRequired, AttemptDisposition::Native),
        (AlgeonGpuExecutionMode::NativePreferred, AttemptDisposition::Native),
        (AlgeonGpuExecutionMode::FunctionsOnly, AttemptDisposition::CpuFallback),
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

    let (backend, ctx) = session(AlgeonGpuExecutionMode::NativeRequired);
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
