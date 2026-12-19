use cudf::testing;
use tokio::runtime::Builder as TestRuntimeBuilder;

use super::*;
use crate::native::ParquetReadStrategyConfig;

async fn default_sql_pushed_predicate_prunes_native_row_groups_from_metadata() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-sql-row-group-pruning");
    let path = dir.join("input.parquet");
    write_row_group_pruning_parquet_file(&path);
    let total_row_groups = parquet_row_group_count(&path);
    let plan = sql_benchmark_plan(&path, SessionConfig::new()).await;

    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(total_row_groups, 4);
    assert_eq!(result.selected_count(), 1);
    assert_eq!(result.not_selected_count(), 0);
    assert_eq!(result.source_diagnostics.len(), 1);
    assert_eq!(result.source_diagnostics[0].predicate_disposition.as_str(), "pruning_only");
    assert_eq!(result.source_diagnostics[0].selected_row_groups, Some(2));
    assert!(result.source_diagnostics[0].selected_row_groups.unwrap() < total_row_groups);

    let source = native_local_parquet_source(result.selected_plan());
    assert!(source.reader_predicate.is_some());
    assert_eq!(source.files[0].row_groups.as_deref(), Some(&[2, 3][..]));
    assert_eq!(source.diagnostics.selected_row_groups, Some(2));
    assert_eq!(source.selected_row_group_count(), 2);

    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn one_footer_scope_parses_each_file_once_across_lowerings() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-footer-scope");
    let path = dir.join("input.parquet");
    write_row_group_pruning_parquet_file(&path);
    assert!(parquet_row_group_count(&path) > 1);
    let plan = sql_benchmark_plan(&path, SessionConfig::new()).await;

    let footers = FooterScope::enter();
    let whole_plan = lower_physical_plan_to_native(Arc::clone(&plan), &ParquetReadStrategyConfig::default()).unwrap();
    let mixed_leaf_plan = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(whole_plan.selected_count(), 1);
    assert_eq!(mixed_leaf_plan.selected_count(), 1);
    assert_eq!(
        footers.parses(),
        1,
        "schema mapping, byte metadata, and row-group pruning of both lowerings must share one footer parse"
    );

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn pruning_tc_prune_cases_1() {
    testing::run_named_cases(&[
        ("direct_friendly_sql_filter_without_scan_predicate_prunes_native_row_groups_from_metadata", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(direct_friendly_sql_filter_without_scan_predicate_prunes_native_row_groups_from_metadata())
        }),
        ("direct_friendly_sql_widening_cast_prunes_native_row_groups_from_metadata", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(direct_friendly_sql_widening_cast_prunes_native_row_groups_from_metadata())
        }),
        ("direct_friendly_sql_filter_matching_no_row_group_selects_none_from_metadata", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(direct_friendly_sql_filter_matching_no_row_group_selects_none_from_metadata())
        }),
        ("direct_friendly_sql_in_list_prunes_native_row_groups_from_metadata", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(direct_friendly_sql_in_list_prunes_native_row_groups_from_metadata())
        }),
        ("default_sql_pushed_predicate_prunes_native_row_groups_from_metadata", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(default_sql_pushed_predicate_prunes_native_row_groups_from_metadata())
        }),
        ("direct_friendly_sql_nested_prefix_pruning_uses_parquet_leaf_stats", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(direct_friendly_sql_nested_prefix_pruning_uses_parquet_leaf_stats())
        }),
        ("direct_friendly_sql_date_conjunction_prunes_native_row_groups_from_metadata", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(direct_friendly_sql_date_conjunction_prunes_native_row_groups_from_metadata())
        }),
        ("direct_friendly_sql_is_null_prunes_native_row_groups_from_metadata", || {
            TestRuntimeBuilder::new_current_thread()
                .enable_all()
                .build()
                .expect("case runtime")
                .block_on(direct_friendly_sql_is_null_prunes_native_row_groups_from_metadata())
        }),
    ]);
}

async fn direct_friendly_sql_filter_without_scan_predicate_prunes_native_row_groups_from_metadata() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-filter-row-group-pruning");
    let path = dir.join("input.parquet");
    write_row_group_pruning_parquet_file(&path);
    let total_row_groups = parquet_row_group_count(&path);
    let plan = sql_benchmark_plan(&path, direct_friendly_sql_session_config()).await;
    let plan = sql_plan_without_scan_predicate(plan);

    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(total_row_groups, 4);
    assert_eq!(result.selected_count(), 1);
    assert_eq!(result.not_selected_count(), 0);
    assert_eq!(result.source_diagnostics.len(), 1);
    assert_eq!(result.source_diagnostics[0].predicate_disposition.as_str(), "native_post_scan_only");
    assert_eq!(result.source_diagnostics[0].selected_row_groups, Some(2));
    assert!(result.source_diagnostics[0].selected_row_groups.unwrap() < total_row_groups);

    let source = native_local_parquet_source(result.selected_plan());
    assert_eq!(source.files[0].row_groups.as_deref(), Some(&[2, 3][..]));
    assert_eq!(source.diagnostics.selected_row_groups, Some(2));
    assert_eq!(source.selected_row_group_count(), 2);

    fs::remove_dir_all(dir).unwrap();
}

async fn direct_friendly_sql_date_conjunction_prunes_native_row_groups_from_metadata() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-date-row-group-pruning");
    let path = dir.join("lineitem.parquet");
    write_discounted_revenue_lineitem_parquet_file(&path);
    let total_row_groups = parquet_row_group_count(&path);
    let plan = sql_plan(&path, direct_friendly_sql_session_config(), SQL_Q6_SHAPED_QUERY).await;

    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(total_row_groups, 4);
    assert_eq!(result.selected_count(), 1, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.not_selected_count(), 0, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.source_diagnostics[0].predicate_disposition.as_str(), "pruning_only");
    assert_eq!(result.source_diagnostics[0].selected_row_groups, Some(3));
    let source = native_local_parquet_source(result.selected_plan());
    assert!(source.reader_predicate.is_some());
    assert_eq!(source.files[0].row_groups.as_deref(), Some(&[0, 1, 2][..]));
    assert_eq!(source.selected_row_group_count(), 3);
    assert!(native_filter_exprs(result.selected_plan()).is_empty(), "the reader predicate covers the filter");

    fs::remove_dir_all(dir).unwrap();
}

async fn direct_friendly_sql_widening_cast_prunes_native_row_groups_from_metadata() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-cast-row-group-pruning");
    let path = dir.join("input.parquet");
    write_row_group_pruning_parquet_file(&path);
    let plan = sql_plan(
        &path,
        direct_friendly_sql_session_config(),
        "
        SELECT key, SUM(m00) AS sum_m00
        FROM bench
        WHERE CAST(payload AS BIGINT) >= 10
        GROUP BY key
        ORDER BY key ASC
        LIMIT 10
        ",
    )
    .await;

    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(result.selected_count(), 1, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.not_selected_count(), 0, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.source_diagnostics[0].selected_row_groups, Some(2));
    let source = native_local_parquet_source(result.selected_plan());
    assert_eq!(source.files[0].row_groups.as_deref(), Some(&[2, 3][..]));

    fs::remove_dir_all(dir).unwrap();
}

async fn direct_friendly_sql_filter_matching_no_row_group_selects_none_from_metadata() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-empty-row-group-pruning");
    let path = dir.join("input.parquet");
    write_row_group_pruning_parquet_file(&path);
    let plan = sql_plan(
        &path,
        direct_friendly_sql_session_config(),
        "
        SELECT key, SUM(m00) AS sum_m00
        FROM bench
        WHERE payload >= 100
        GROUP BY key
        ORDER BY key ASC
        LIMIT 10
        ",
    )
    .await;

    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(result.selected_count(), 1, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.not_selected_count(), 0, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.source_diagnostics[0].selected_row_groups, Some(0));
    let source = native_local_parquet_source(result.selected_plan());
    assert_eq!(source.files[0].row_groups.as_deref(), Some(&[][..]));
    assert_eq!(source.selected_row_group_count(), 0);

    fs::remove_dir_all(dir).unwrap();
}

async fn direct_friendly_sql_in_list_prunes_native_row_groups_from_metadata() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-in-list-row-group-pruning");
    let path = dir.join("input.parquet");
    write_nullable_row_group_pruning_parquet_file(&path);
    let plan = sql_plan(
        &path,
        direct_friendly_sql_session_config(),
        "
        SELECT orderkey, SUM(m00) AS sum_m00
        FROM bench
        WHERE orderkey IN (1, 2)
        GROUP BY orderkey
        ORDER BY orderkey ASC
        LIMIT 10
        ",
    )
    .await;

    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(result.selected_count(), 1, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.not_selected_count(), 0, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.source_diagnostics[0].selected_row_groups, Some(1));
    let source = native_local_parquet_source(result.selected_plan());
    assert_eq!(source.files[0].row_groups.as_deref(), Some(&[0][..]));

    fs::remove_dir_all(dir).unwrap();
}

async fn direct_friendly_sql_is_null_prunes_native_row_groups_from_metadata() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-is-null-row-group-pruning");
    let path = dir.join("input.parquet");
    write_nullable_row_group_pruning_parquet_file(&path);
    let plan = sql_plan(
        &path,
        direct_friendly_sql_session_config(),
        "
        SELECT COUNT(*) AS row_count
        FROM bench
        WHERE orderkey IS NULL
        ",
    )
    .await;

    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(result.selected_count(), 1, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.not_selected_count(), 0, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.source_diagnostics[0].selected_row_groups, Some(2));
    let source = native_local_parquet_source(result.selected_plan());
    assert_eq!(source.files[0].row_groups.as_deref(), Some(&[1, 2][..]));

    fs::remove_dir_all(dir).unwrap();
}

async fn direct_friendly_sql_nested_prefix_pruning_uses_parquet_leaf_stats() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-nested-row-group-pruning");
    let path = dir.join("input.parquet");
    write_nested_prefix_row_group_pruning_parquet_file(&path);
    let total_row_groups = parquet_row_group_count(&path);
    let plan = sql_plan(
        &path,
        direct_friendly_sql_session_config(),
        "
        SELECT key, SUM(m00) AS sum_m00
        FROM bench
        WHERE key = 200
        GROUP BY key
        ORDER BY key ASC
        LIMIT 10
        ",
    )
    .await;

    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(total_row_groups, 2);
    assert_eq!(result.selected_count(), 1, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.not_selected_count(), 0, "outcomes={:?}", result.report.outcomes());
    assert_eq!(result.source_diagnostics[0].selected_row_groups, Some(1));
    let source = native_local_parquet_source(result.selected_plan());
    assert_eq!(source.files[0].row_groups.as_deref(), Some(&[1][..]));

    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn row_group_pruning_reads_statistics_of_the_named_file_column_when_the_table_reorders_columns() {
    use arrow::{array::Int64Array, record_batch::RecordBatch};
    use datafusion::parquet::{arrow::ArrowWriter, file::properties::WriterProperties};

    let dir = unique_temp_dir("algeon-datafusion-native-lowering-reordered-pruning");
    let path = dir.join("input.parquet");
    // The file stores `a` before `b`; the table declares `b` first.
    let schema =
        Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false), Field::new("b", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from(vec![0, 1, 10, 11])), Arc::new(Int64Array::from(vec![100, 101, 0, 1]))],
    )
    .unwrap();
    let props = WriterProperties::builder().set_max_row_group_row_count(Some(2)).build();
    let mut writer = ArrowWriter::try_new(fs::File::create(&path).unwrap(), schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let ctx = SessionContext::new_with_config(direct_friendly_sql_session_config());
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE t (b BIGINT NOT NULL, a BIGINT NOT NULL) STORED AS PARQUET LOCATION '{}'",
        path.display()
    ))
    .await
    .unwrap();
    let plan = ctx.sql("SELECT SUM(a) FROM t WHERE b <= 1").await.unwrap().create_physical_plan().await.unwrap();

    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(result.selected_count(), 1, "outcomes={:?}", result.report.outcomes());
    let source = native_local_parquet_source(result.selected_plan());
    assert_eq!(
        source.files[0].row_groups.as_deref(),
        Some(&[1][..]),
        "only the second row group holds `b <= 1`; the first holds `a <= 1`"
    );

    fs::remove_dir_all(dir).unwrap();
}
