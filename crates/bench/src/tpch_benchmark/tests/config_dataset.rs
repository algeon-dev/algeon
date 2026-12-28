use std::{fs, path::PathBuf};

use algeon::planner::GpuExecutionMode;
use query_planning::execution_contracts::SourceChunkPlanningMode;
use query_runtime::runtime::GpuDeviceMemoryLimit;
use workloads::tpch::TpchScaleFactor;

use super::*;
use crate::tpch_benchmark::config::{
    ALGEON_TPCH_BENCH_ICEBERG_CONFIG_ENV, ALGEON_TPCH_BENCH_ICEBERG_SCHEMA_ENV,
    ALGEON_TPCH_BENCH_NATIVE_DEVICE_BUDGET_BYTES_ENV, ALGEON_TPCH_BENCH_NATIVE_HOST_SPILL_LIMIT_BYTES_ENV,
    ALGEON_TPCH_BENCH_NATIVE_MAX_RETRY_ATTEMPTS_ENV, ALGEON_TPCH_BENCH_NATIVE_MAX_ROW_GROUPS_PER_CHUNK_ENV,
    ALGEON_TPCH_BENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES_ENV, ALGEON_TPCH_BENCH_NATIVE_MIN_RETRY_CHUNK_ROW_GROUPS_ENV,
    ALGEON_TPCH_BENCH_NATIVE_PROFILE_ENV, ALGEON_TPCH_BENCH_NATIVE_SOURCE_CHUNK_PLANNING_MODE_ENV,
    ALGEON_TPCH_BENCH_REFERENCE_PARQUET_DIR_ENV, DEFAULT_NATIVE_MAX_RETRY_ATTEMPTS,
    DEFAULT_NATIVE_MIN_RETRY_CHUNK_ROW_GROUPS, NativeTpchDataSource, NativeTpchIcebergSource,
    TPCH_NATIVE_PROFILE_CUSTOM, TPCH_NATIVE_PROFILE_SF100_GPU_THROUGHPUT,
    TPCH_SF100_GPU_THROUGHPUT_MAX_ROW_GROUPS_PER_CHUNK, TPCH_SF100_GPU_THROUGHPUT_MAX_SOURCE_CHUNK_BYTES,
};

#[test]
fn native_planning_uses_the_strict_final_plan_policy_frozen_in_benchmark_config() {
    let config = NativeTpchBenchmarkConfig::default();
    let resources = NativeTpchRuntimeResources::unavailable();

    let optimizer = execution::native_optimizer_config(&config, &resources);

    assert_eq!(optimizer.execution_mode(), GpuExecutionMode::NativeRequired);
}

#[test]
fn native_profile_source_chunk_planning_reaches_execution_config() {
    let profile =
        tpch_native_profile_settings_from([(ALGEON_TPCH_BENCH_NATIVE_PROFILE_ENV, "sf100_gpu_throughput")]).unwrap();
    let config = NativeTpchBenchmarkConfig {
        native_memory_policy: NativeTpchMemoryPolicy::bounded_from_profile_settings(profile),
        ..NativeTpchBenchmarkConfig::default()
    };
    let resources = NativeTpchRuntimeResources::unavailable();

    let execution = config.native_execution_config_with_resources(&resources);

    assert_eq!(execution.source_chunk_planning_mode(), SourceChunkPlanningMode::ParquetThroughput);
}

/// `TPCH_ENV` in `scripts/dev/relational_benchmarks_driver.py` sets these two
/// variables for the published runs and leaves the other chunk settings unset.
#[test]
fn published_run_settings_resolve_to_the_product_chunk_defaults() {
    let profile = tpch_native_profile_settings_from([
        (ALGEON_TPCH_BENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES_ENV, "18446744073709551615"),
        (ALGEON_TPCH_BENCH_NATIVE_SOURCE_CHUNK_PLANNING_MODE_ENV, "parquet_throughput"),
    ])
    .unwrap();
    let config = NativeTpchBenchmarkConfig {
        native_memory_policy: NativeTpchMemoryPolicy::bounded_from_profile_settings(profile),
        ..NativeTpchBenchmarkConfig::default()
    };

    let execution = config.native_execution_config_with_resources(&NativeTpchRuntimeResources::unavailable());

    let product = NativeExecutionConfig::default();
    assert_eq!(execution.source_chunking(), product.source_chunking());
    assert_eq!(execution.source_chunk_planning_mode(), product.source_chunk_planning_mode());
    assert_eq!(execution.max_source_reads_in_flight(), product.max_source_reads_in_flight());
}

#[test]
fn native_profile_exact_overrides_resolve_to_named_profile() {
    let profile = tpch_native_profile_settings_from([
        (ALGEON_TPCH_BENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES_ENV, "34359738368"),
        (ALGEON_TPCH_BENCH_NATIVE_MAX_ROW_GROUPS_PER_CHUNK_ENV, "1024"),
        (ALGEON_TPCH_BENCH_NATIVE_MAX_RETRY_ATTEMPTS_ENV, "3"),
        (ALGEON_TPCH_BENCH_NATIVE_MIN_RETRY_CHUNK_ROW_GROUPS_ENV, "1"),
        (ALGEON_TPCH_BENCH_NATIVE_SOURCE_CHUNK_PLANNING_MODE_ENV, "parquet_throughput"),
    ])
    .unwrap();

    assert_eq!(profile.profile_name, TPCH_NATIVE_PROFILE_SF100_GPU_THROUGHPUT);
    assert_eq!(profile.profile_source, "resolved_values");
}

#[test]
fn explicit_device_budget_override_is_custom_and_explicit() {
    let profile = tpch_native_profile_settings_from([
        (ALGEON_TPCH_BENCH_NATIVE_PROFILE_ENV, "sf100_gpu_throughput"),
        (ALGEON_TPCH_BENCH_NATIVE_DEVICE_BUDGET_BYTES_ENV, "15032385536"),
    ])
    .unwrap();

    assert_eq!(profile.profile_name, TPCH_NATIVE_PROFILE_CUSTOM);
    assert_eq!(profile.profile_source, "custom_overrides");
    assert_eq!(profile.device_budget, NativeTpchDeviceBudget::Explicit { bytes: 15_032_385_536 });
    assert_eq!(profile.device_budget.memory_limit(), GpuDeviceMemoryLimit::Explicit { limit_bytes: 15_032_385_536 });
    assert_eq!(profile.max_source_chunk_bytes, TPCH_SF100_GPU_THROUGHPUT_MAX_SOURCE_CHUNK_BYTES);
    assert_eq!(profile.max_row_groups_per_chunk, TPCH_SF100_GPU_THROUGHPUT_MAX_ROW_GROUPS_PER_CHUNK);
    assert_eq!(profile.max_retry_attempts, DEFAULT_NATIVE_MAX_RETRY_ATTEMPTS);
    assert_eq!(profile.min_retry_chunk_row_groups, DEFAULT_NATIVE_MIN_RETRY_CHUNK_ROW_GROUPS);
    assert_eq!(profile.source_chunk_planning_mode, SourceChunkPlanningMode::ParquetThroughput);

    assert_eq!(NativeTpchDeviceBudget::Automatic.memory_limit(), GpuDeviceMemoryLimit::default());
}

#[test]
fn host_spill_limit_override_is_custom_and_reported_beside_the_device_budget() {
    let profile =
        tpch_native_profile_settings_from([(ALGEON_TPCH_BENCH_NATIVE_HOST_SPILL_LIMIT_BYTES_ENV, "8388608")]).unwrap();
    assert_eq!(profile.profile_name, TPCH_NATIVE_PROFILE_CUSTOM);
    assert_eq!(profile.profile_source, "custom_overrides");
    assert_eq!(profile.host_spill_limit_bytes, 8_388_608);
    assert_eq!(profile.device_budget, NativeTpchDeviceBudget::Automatic);

    let report = NativeTpchBenchmarkReport {
        metadata: benchmark_metadata().into(),
        config: NativeTpchBenchmarkConfig {
            native_memory_policy: NativeTpchMemoryPolicy::bounded_from_profile_settings(profile),
            ..NativeTpchBenchmarkConfig::default()
        },
        devices: Vec::new(),
        rows: Vec::new(),
    };

    assert!(report.to_tsv().contains(
        "# tpch_benchmark_native_device_budget_bytes=automatic\n# tpch_benchmark_native_host_spill_limit_bytes=8388608\n"
    ));
}

#[test]
fn native_profile_overrides_become_custom() {
    let profile = tpch_native_profile_settings_from([
        (ALGEON_TPCH_BENCH_NATIVE_PROFILE_ENV, "sf100_gpu_throughput"),
        (ALGEON_TPCH_BENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES_ENV, "123456"),
        (ALGEON_TPCH_BENCH_NATIVE_SOURCE_CHUNK_PLANNING_MODE_ENV, "conservative"),
    ])
    .unwrap();

    assert_eq!(profile.profile_name, TPCH_NATIVE_PROFILE_CUSTOM);
    assert_eq!(profile.profile_source, "custom_overrides");
    assert_eq!(profile.max_source_chunk_bytes, 123_456);
    assert_eq!(profile.source_chunk_planning_mode, SourceChunkPlanningMode::Conservative);
}

#[test]
fn native_profile_rejects_zero_values() {
    for name in [
        ALGEON_TPCH_BENCH_NATIVE_DEVICE_BUDGET_BYTES_ENV,
        ALGEON_TPCH_BENCH_NATIVE_MAX_SOURCE_CHUNK_BYTES_ENV,
        ALGEON_TPCH_BENCH_NATIVE_MAX_ROW_GROUPS_PER_CHUNK_ENV,
        ALGEON_TPCH_BENCH_NATIVE_MAX_RETRY_ATTEMPTS_ENV,
        ALGEON_TPCH_BENCH_NATIVE_MIN_RETRY_CHUNK_ROW_GROUPS_ENV,
    ] {
        let error = tpch_native_profile_settings_from([(name, "0")])
            .expect_err("zero TPC-H native profile values must be rejected");
        assert!(error.to_string().contains("must be greater than zero"));
    }
}

#[test]
fn native_profile_rejects_invalid_profile_and_source_mode() {
    let error = tpch_native_profile_settings_from([(ALGEON_TPCH_BENCH_NATIVE_PROFILE_ENV, "fast")])
        .expect_err("unknown TPC-H native profiles must be rejected");
    assert!(error.to_string().contains("expected conservative or sf100_gpu_throughput"));

    let error = tpch_native_profile_settings_from([(ALGEON_TPCH_BENCH_NATIVE_SOURCE_CHUNK_PLANNING_MODE_ENV, "wide")])
        .expect_err("unknown source chunk planning modes must be rejected");
    assert!(error.to_string().contains("expected conservative or parquet_throughput"));
}

#[test]
fn sf1_external_dataset_mode_rejects_tiny_or_unknown_metadata() {
    dataset::validate_sf1_external_metadata(&benchmark_metadata()).unwrap();
    dataset::validate_sf10_external_metadata(&benchmark_sf10_metadata()).unwrap();

    let tiny = TpchDatasetMetadata {
        scale_factor: "tiny".to_string(),
        provenance: "generated_tiny".to_string(),
        ..benchmark_metadata()
    };
    let error =
        dataset::validate_sf1_external_metadata(&tiny).expect_err("SF1 benchmark mode must not accept tiny metadata");
    assert!(error.to_string().contains("requires ALGEON_TPCH_SCALE_FACTOR=sf1"));

    let unknown = TpchDatasetMetadata {
        scale_factor: "unknown".to_string(),
        provenance: "external_parquet_root".to_string(),
        ..benchmark_metadata()
    };
    let error = dataset::validate_sf1_external_metadata(&unknown)
        .expect_err("SF1 benchmark mode must not accept an unknown scale factor");
    assert!(error.to_string().contains("observed unknown"));

    let without_content_fingerprint = TpchDatasetMetadata { content_fingerprint: None, ..benchmark_metadata() };
    let error = dataset::validate_sf1_external_metadata(&without_content_fingerprint)
        .expect_err("SF1 benchmark mode must preserve a content fingerprint");
    assert!(error.to_string().contains("requires a content fingerprint"));

    let unknown_generation =
        TpchDatasetMetadata { generation_command: "unknown_external".to_string(), ..benchmark_metadata() };
    let error = dataset::validate_sf1_external_metadata(&unknown_generation)
        .expect_err("SF1 benchmark mode must preserve reproducible generation metadata");
    assert!(error.to_string().contains("requires a reproducible ALGEON_TPCH_GENERATION_COMMAND"));

    let mut mislabeled_tiny = benchmark_metadata();
    mislabeled_tiny.tables.iter_mut().find(|table| table.table == "lineitem").unwrap().row_count = 3;
    let error = dataset::validate_sf1_external_metadata(&mislabeled_tiny)
        .expect_err("SF1 benchmark mode must reject mislabeled tiny data");
    assert!(error.to_string().contains("requires SF1 row count lineitem=6001215"));

    let error = dataset::validate_sf1_external_metadata(&benchmark_sf10_metadata())
        .expect_err("SF1 benchmark mode must reject SF10 metadata");
    assert!(error.to_string().contains("requires ALGEON_TPCH_SCALE_FACTOR=sf1"));

    let error = dataset::validate_sf10_external_metadata(&benchmark_metadata())
        .expect_err("SF10 benchmark mode must reject SF1 metadata");
    assert!(error.to_string().contains("requires ALGEON_TPCH_SCALE_FACTOR=sf10"));
}

#[test]
fn scales_without_a_default_root_require_an_explicit_parquet_dir() {
    for scale_factor in [NativeTpchScaleFactor::Sf300, NativeTpchScaleFactor::Sf500, NativeTpchScaleFactor::Sf1000] {
        let mode =
            NativeTpchDatasetMode::parse("ALGEON_TPCH_BENCH_DATASET_MODE", Some(scale_factor.dataset_mode_str()))
                .unwrap();
        assert_eq!(mode, NativeTpchDatasetMode::External(scale_factor));

        let root = PathBuf::from("/data/tpch/parquet");
        assert_eq!(
            dataset::resolve_external_dataset_root(scale_factor, Some(root.clone())).unwrap(),
            dataset::ExternalDatasetRoot::Explicit(root)
        );
        let error = dataset::resolve_external_dataset_root(scale_factor, None)
            .expect_err("a scale without a default fixture root must not fall back to another scale's root");
        assert!(error.to_string().contains("has no default fixture root; set ALGEON_PARQUET_DIR"), "{error}");
    }
    assert!(matches!(
        dataset::resolve_external_dataset_root(NativeTpchScaleFactor::Sf100, None).unwrap(),
        dataset::ExternalDatasetRoot::Default(_)
    ));
}

#[test]
fn expected_row_counts_cover_every_scale_and_agree_with_its_supplier_rows() {
    for scale_factor in NativeTpchScaleFactor::ALL {
        let counts = dataset::expected_table_row_counts(scale_factor).unwrap();
        assert_eq!(counts.keys().map(String::as_str).collect::<Vec<_>>(), TPCH_TABLES, "{}", scale_factor.as_str());
        assert_eq!(
            Some(TpchScaleFactor::from_supplier_rows(counts["supplier"]).unwrap()),
            TpchScaleFactor::from_label(scale_factor.as_str()).unwrap(),
            "{}",
            scale_factor.as_str()
        );
    }
}

#[test]
fn sf500_external_dataset_mode_accepts_sf500_metadata_only() {
    let counts = dataset::expected_table_row_counts(NativeTpchScaleFactor::Sf500).unwrap();
    let tables = benchmark_tables(&counts.iter().map(|(table, rows)| (table.as_str(), *rows)).collect::<Vec<_>>());
    let sf500 = benchmark_metadata_for_scale("sf500", counts.values().sum(), tables);
    dataset::validate_external_metadata(&sf500, NativeTpchScaleFactor::Sf500).unwrap();

    let sf100_as_sf500 = TpchDatasetMetadata { scale_factor: "sf500".to_string(), ..benchmark_sf100_metadata() };
    let error = dataset::validate_external_metadata(&sf100_as_sf500, NativeTpchScaleFactor::Sf500)
        .expect_err("SF500 benchmark mode must reject SF100 row counts");
    assert!(error.to_string().contains("requires SF500 row count customer=75000000"), "{error}");
}

#[test]
fn sf1_external_dataset_mode_rejects_inconsistent_row_group_metadata_lengths() {
    let mut rows_len_mismatch = benchmark_metadata();
    let table = rows_len_mismatch.tables.iter_mut().find(|table| table.table == "lineitem").unwrap();
    table.row_group_count = 2;
    table.row_group_rows = vec![3_000_000];
    table.row_group_bytes = vec![1, 1];
    let error = dataset::validate_sf1_external_metadata(&rows_len_mismatch)
        .expect_err("SF1 benchmark metadata must reject row group row length mismatches");
    assert!(error.to_string().contains("inconsistent row_group_rows length for table lineitem"));

    let mut bytes_len_mismatch = benchmark_metadata();
    let table = bytes_len_mismatch.tables.iter_mut().find(|table| table.table == "lineitem").unwrap();
    table.row_group_count = 2;
    table.row_group_rows = vec![3_000_000, 3_001_215];
    table.row_group_bytes = vec![1];
    let error = dataset::validate_sf1_external_metadata(&bytes_len_mismatch)
        .expect_err("SF1 benchmark metadata must reject row group byte length mismatches");
    assert!(error.to_string().contains("inconsistent row_group_bytes length for table lineitem"));

    let mut zero_row_group_bytes = benchmark_metadata();
    zero_row_group_bytes.tables.iter_mut().find(|table| table.table == "lineitem").unwrap().row_group_bytes = vec![0];
    let error = dataset::validate_sf1_external_metadata(&zero_row_group_bytes)
        .expect_err("SF1 benchmark metadata must reject zero-byte row groups");
    assert!(error.to_string().contains("zero-byte row groups for table lineitem"));

    let mut oversized_row_group_bytes = benchmark_metadata();
    let table = oversized_row_group_bytes.tables.iter_mut().find(|table| table.table == "lineitem").unwrap();
    table.byte_size = 1;
    table.row_group_bytes = vec![2];
    let error = dataset::validate_sf1_external_metadata(&oversized_row_group_bytes)
        .expect_err("SF1 benchmark metadata must reject row-group byte totals larger than table bytes");
    assert!(error.to_string().contains("row-group bytes greater than table bytes for table lineitem"));
}

#[test]
fn query_id_filter_preserves_configured_order_and_rejects_duplicates() {
    let config = NativeTpchBenchmarkConfig {
        query_ids: vec!["q03".to_string(), "q01".to_string()],
        ..NativeTpchBenchmarkConfig::default()
    };

    let selected = config.selected_queries().into_iter().map(|query| query.id).collect::<Vec<_>>();

    assert_eq!(selected, vec!["q03", "q01"]);

    let duplicate = NativeTpchBenchmarkConfig {
        query_ids: vec!["q01".to_string(), "q01".to_string()],
        ..NativeTpchBenchmarkConfig::default()
    };
    let error = duplicate.validate().expect_err("duplicate query ids must not silently collapse rows");
    assert!(error.to_string().contains("duplicate TPC-H query id q01"));
}

#[test]
fn direct_config_rejects_empty_query_list() {
    let empty = NativeTpchBenchmarkConfig { query_ids: Vec::new(), ..NativeTpchBenchmarkConfig::default() };
    let error = empty.validate().expect_err("empty direct query lists must not produce empty benchmark reports");
    assert!(error.to_string().contains("must name at least one query id"));
}

#[tokio::test]
async fn benchmark_runner_validates_direct_config_before_selecting_queries() {
    let config =
        NativeTpchBenchmarkConfig { query_ids: vec!["q99".to_string()], ..NativeTpchBenchmarkConfig::default() };
    let dir = unique_temp_dir("algeon-datafusion-native-tpch-invalid-config");
    let error = run_native_tpch_benchmark(&config, &dir).await.expect_err("invalid direct configs must not panic");

    assert!(error.to_string().contains("unknown TPC-H query id q99"));
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn iceberg_data_source_reads_both_variables_and_excludes_local_parquet() {
    let from = |vars: &[(&str, &str)]| {
        NativeTpchDataSource::from_vars(|name| {
            vars.iter().find(|(key, _)| *key == name).map(|(_, value)| (*value).to_string())
        })
    };
    let config = (ALGEON_TPCH_BENCH_ICEBERG_CONFIG_ENV, "/etc/algeon/server.toml");
    let schema = (ALGEON_TPCH_BENCH_ICEBERG_SCHEMA_ENV, "rest.tpch.sf1");
    let reference = (ALGEON_TPCH_BENCH_REFERENCE_PARQUET_DIR_ENV, "/data/tpch/sf1");

    assert_eq!(from(&[]).unwrap(), NativeTpchDataSource::Parquet);
    // The catalog name ends at the first dot; the rest names the namespace.
    assert_eq!(
        from(&[config, schema, reference]).unwrap(),
        NativeTpchDataSource::Iceberg(NativeTpchIcebergSource {
            config_file: PathBuf::from("/etc/algeon/server.toml"),
            catalog: "rest".to_string(),
            namespace: "tpch.sf1".to_string(),
            reference_parquet_dir: Some(PathBuf::from("/data/tpch/sf1")),
        })
    );
    for (vars, message) in [
        (&[config][..], "set both"),
        (&[schema][..], "set both"),
        (&[reference][..], "checks an Iceberg data source"),
        (&[config, schema, (ALGEON_PARQUET_DIR_ENV, "/data/tpch/sf1")][..], "select two data sources"),
        (&[config, (ALGEON_TPCH_BENCH_ICEBERG_SCHEMA_ENV, "tpch_sf1")][..], "expected <catalog name>.<namespace>"),
        (&[config, (ALGEON_TPCH_BENCH_ICEBERG_SCHEMA_ENV, "rest.")][..], "expected <catalog name>.<namespace>"),
    ] {
        let error = from(vars).expect_err("an incomplete or conflicting data source must fail");
        assert!(error.to_string().contains(message), "{vars:?}: {error}");
    }
}

#[test]
fn iceberg_data_source_needs_a_declared_scale() {
    let source = NativeTpchDataSource::Iceberg(NativeTpchIcebergSource {
        config_file: PathBuf::from("/etc/algeon/server.toml"),
        catalog: "rest".to_string(),
        namespace: "tpch_sf1".to_string(),
        reference_parquet_dir: None,
    });
    let config = |dataset_mode| NativeTpchBenchmarkConfig {
        dataset_mode,
        data_source: source.clone(),
        ..NativeTpchBenchmarkConfig::default()
    };

    config(NativeTpchDatasetMode::External(NativeTpchScaleFactor::Sf1)).validate().unwrap();
    let error = config(NativeTpchDatasetMode::AllowTiny).validate().expect_err("a tiny Iceberg run has no scale");
    assert!(error.to_string().contains("ALGEON_TPCH_BENCH_DATASET_MODE=sf<N>_external"), "{error}");
}
