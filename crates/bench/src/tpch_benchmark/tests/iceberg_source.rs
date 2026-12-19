use super::*;
use crate::tpch_benchmark::{
    config::{NativeTpchDataSource, NativeTpchIcebergSource},
    dataset::BenchmarkDatasetMetadata,
    iceberg_source::{IcebergDatasetMetadata, IcebergTableMetadata, validate_iceberg_metadata},
};

#[test]
fn iceberg_header_reports_catalog_facts_and_omits_parquet_only_lines() {
    let report = NativeTpchBenchmarkReport {
        metadata: BenchmarkDatasetMetadata::Iceberg(sf1_catalog()),
        config: NativeTpchBenchmarkConfig {
            data_source: NativeTpchDataSource::Iceberg(NativeTpchIcebergSource {
                config_file: PathBuf::from("/etc/algeon/server.toml"),
                catalog: "rest".to_string(),
                namespace: "tpch_sf1".to_string(),
                reference_parquet_dir: Some(PathBuf::from("/data/tpch/sf1")),
            }),
            ..NativeTpchBenchmarkConfig::default()
        },
        devices: Vec::new(),
        rows: Vec::new(),
    };
    let text = report.to_tsv();

    assert!(text.starts_with(concat!(
        "# tpch_dataset_root=rest.tpch_sf1\n",
        "# tpch_dataset_scale_factor=sf1\n",
        "# tpch_dataset_provenance=iceberg_catalog\n",
        "# tpch_dataset_table_count=8\n",
        "# tpch_dataset_file_count=9\n",
        "# tpch_dataset_total_rows=8661245\n",
        "# tpch_dataset_total_bytes=320\n",
        "# tpch_dataset_table_file_counts=customer=1,lineitem=2,nation=1,orders=1,part=1,partsupp=1,region=1,supplier=1\n",
        "# tpch_dataset_table_row_counts=customer=150000,lineitem=6001215,nation=25,orders=1500000,part=200000,partsupp=800000,region=5,supplier=10000\n",
        "# tpch_dataset_table_byte_sizes=customer=40,lineitem=40,nation=40,orders=40,part=40,partsupp=40,region=40,supplier=40\n",
        "# tpch_dataset_table_snapshot_ids=customer=11,lineitem=12,nation=13,orders=14,part=15,partsupp=16,region=17,supplier=18\n",
    )), "{text}");
    assert!(text.contains("\n# tpch_benchmark_reference_parquet_root=/data/tpch/sf1\n"));
    for omitted in ["generation_command", "fingerprint", "row_group_counts"] {
        assert!(
            !text.contains(&format!("# tpch_dataset_{omitted}")) && !text.contains(&format!("_{omitted}=")),
            "{omitted}"
        );
    }
}

#[test]
fn iceberg_validation_requires_a_snapshot_and_the_declared_row_counts() {
    validate_iceberg_metadata(&sf1_catalog(), NativeTpchScaleFactor::Sf1).unwrap();

    let mut no_snapshot = sf1_catalog();
    no_snapshot.tables[3].snapshot_id = None;
    let error = validate_iceberg_metadata(&no_snapshot, NativeTpchScaleFactor::Sf1).unwrap_err();
    assert!(error.to_string().contains("rest.tpch_sf1.orders has no current snapshot"), "{error}");

    let error = validate_iceberg_metadata(&sf1_catalog(), NativeTpchScaleFactor::Sf10).unwrap_err();
    assert!(error.to_string().contains("SF10 row count customer=1500000"), "{error}");
}

/// SF1 row counts in eight tables of 40 bytes, `lineitem` in two files.
fn sf1_catalog() -> IcebergDatasetMetadata {
    let tables = benchmark_sf1_tables()
        .into_iter()
        .zip(11..)
        .map(|(table, snapshot_id)| IcebergTableMetadata {
            snapshot_id: Some(snapshot_id),
            columns: benchmark_table_columns(&table.table).iter().map(|column| (*column).to_string()).collect(),
            file_count: if table.table == "lineitem" { 2 } else { 1 },
            row_count: table.row_count,
            byte_size: 40,
            table: table.table,
        })
        .collect();
    IcebergDatasetMetadata {
        catalog: "rest".to_string(),
        namespace: "tpch_sf1".to_string(),
        scale_factor: NativeTpchScaleFactor::Sf1,
        tables,
    }
}
