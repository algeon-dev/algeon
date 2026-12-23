use std::{fs::File, sync::Arc, time::Duration};

use algeon::{
    GpuExecutionMode, QueryResult,
    attempt::AttemptOptions,
    backend::{GpuBackend, GpuDeviceConfig, GpuDeviceProfile, GpuMemoryOwnership},
    cugraph_sql::CugraphSqlConfig,
    cuml_sql::{CumlModelStoreConfig, CumlSqlConfig},
};
use arrow::{
    array::{ArrayRef, Int64Array},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use datafusion::{
    execution::SessionStateBuilder,
    prelude::{ParquetReadOptions, SessionContext},
};
use futures::TryStreamExt;
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};

#[tokio::test]
async fn session_builder_registers_requested_families_and_preserves_setup_failures() -> QueryResult<()> {
    let _serial = super::root_gpu_fixture::lock();
    let backend =
        GpuBackend::builder().add_exclusive_device(0).with_execution_mode(GpuExecutionMode::FunctionsOnly).build()?;
    let missing = tempfile::tempdir().unwrap().path().join("missing");
    let Err(failure) = backend
        .session_builder()
        .with_cuml_sql(CumlSqlConfig { model_store: Some(CumlModelStoreConfig::new(missing)) })
        .with_cuvs_sql()
        .build()
    else {
        panic!("later options cannot clear an invalid model store");
    };
    assert_eq!(failure.algeon_error().unwrap().fact_value("reason"), Some("invalid_model_store"));
    assert!(failure.report().is_none());

    let ctx = backend
        .session_builder()
        .with_cugraph_sql(CugraphSqlConfig::default())
        .with_cuvs_sql()
        .with_cuml_sql(CumlSqlConfig::default())
        .build()?;
    let providers = backend.sql(&ctx, "SELECT DISTINCT provider FROM gpu_list_functions()").collect().await?;
    assert_eq!(providers.batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
    backend.close_and_wait_async(Duration::from_secs(10)).await?;
    Ok(())
}

#[test]
fn backend_session_does_not_register_session_config_extension() {
    let _serial = super::root_gpu_fixture::lock();
    let device = GpuDeviceConfig::new(GpuDeviceProfile::new(0), GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder().with_devices([device]).build().unwrap();
    let state = backend.install_on(SessionStateBuilder::new()).unwrap().build();

    assert!(!state.config_options().entries().iter().any(|entry| entry.key.starts_with("algeon_datafusion.")));
}

/// A default backend requires native plans. Over a table of several files,
/// DataFusion plans several partitions as a limit per partition and as partial
/// and final `MEDIAN` stages, which native lowering rejects, so the installed
/// session must plan one partition for these queries to run.
#[tokio::test]
async fn default_backend_session_runs_multi_file_limits_and_medians_natively() {
    let _serial = super::root_gpu_fixture::lock();
    let dir = tempfile::tempdir().unwrap();
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false), Field::new("a", DataType::Int64, false)]));
    for part in 0..3_i64 {
        let values = (part * 100..(part + 1) * 100).collect::<Vec<_>>();
        let keys = values.iter().map(|value| value % 7).collect::<Vec<_>>();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int64Array::from(keys)), Arc::new(Int64Array::from(values))],
        )
        .unwrap();
        let file = File::create(dir.path().join(format!("part{part}.parquet"))).unwrap();
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
    let device = GpuDeviceConfig::new(GpuDeviceProfile::new(0), GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder().with_devices([device]).build().unwrap();
    let ctx = SessionContext::new_with_state(
        backend.install_on(SessionStateBuilder::new_with_default_features()).unwrap().build(),
    );
    ctx.register_parquet("t", dir.path().to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();

    for (sql, expected_rows) in
        [("SELECT k, COUNT(*) AS c FROM t GROUP BY k LIMIT 2", 2), ("SELECT k, MEDIAN(a) AS m FROM t GROUP BY k", 7)]
    {
        let attempt = backend.begin_attempt(AttemptOptions::default()).unwrap();
        let batches = attempt
            .execute_sql(&ctx, sql)
            .await
            .unwrap_or_else(|error| panic!("{sql}: {error}"))
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), expected_rows, "{sql}");
    }
    backend.close_and_wait_async(Duration::from_secs(10)).await.unwrap();
}

/// `cp -p` can replace a file without a change of its size and modification
/// time. The row groups of the next scan must follow the statistics of the new
/// file, not those that the session kept for the old one.
#[tokio::test]
async fn a_scan_of_a_replaced_file_prunes_by_its_own_footer() {
    let _serial = super::root_gpu_fixture::lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("values.parquet");
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false), Field::new("a", DataType::Int64, false)]));
    let write = |keys: Vec<i64>, factor: i64| {
        let values = keys.iter().map(|key| key * factor).collect::<Vec<_>>();
        let columns: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(keys)), Arc::new(Int64Array::from(values))];
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
        let properties =
            WriterProperties::builder().set_dictionary_enabled(false).set_max_row_group_row_count(Some(100)).build();
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), Arc::clone(&schema), Some(properties)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let metadata = path.metadata().unwrap();
        (metadata.len(), metadata.modified().unwrap())
    };
    let old = write((0..1_000).collect(), 1);
    let device = GpuDeviceConfig::new(GpuDeviceProfile::new(0), GpuMemoryOwnership::WholeDeviceExclusive);
    let backend = GpuBackend::builder().with_devices([device]).build().unwrap();
    let ctx = SessionContext::new_with_state(
        backend.install_on(SessionStateBuilder::new_with_default_features()).unwrap().build(),
    );
    ctx.register_parquet("t", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
    let sum = async || {
        let batches = backend.sql(&ctx, "SELECT SUM(a) AS s FROM t WHERE k >= 900").collect().await.unwrap().batches;
        batches[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().iter().next().unwrap()
    };
    assert_eq!(sum().await, Some((900..1_000).sum()));

    let (size, _) = write((0..1_000).rev().collect(), 2);
    File::options().write(true).open(&path).unwrap().set_modified(old.1).unwrap();
    assert_eq!((size, path.metadata().unwrap().modified().unwrap()), old);
    assert_eq!(sum().await, Some((900..1_000).sum::<i64>() * 2));
    backend.close_and_wait_async(Duration::from_secs(10)).await.unwrap();
}
