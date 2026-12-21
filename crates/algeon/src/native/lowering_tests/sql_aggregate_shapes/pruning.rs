use arrow::array::{
    ArrayRef, BooleanArray, Decimal128Array, Int64Array, StringArray, TimestampMicrosecondArray, UInt32Array,
    UInt64Array,
};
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

/// Row groups the native source reads from each file of `path`, in file order.
async fn selected_row_groups(path: &std::path::Path, predicate: &str) -> Vec<Option<Vec<usize>>> {
    let sql = format!("SELECT SUM(v) FROM bench WHERE {predicate}");
    let plan = sql_plan(path, direct_friendly_sql_session_config(), &sql).await;
    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();
    assert_eq!(result.selected_count(), 1, "{predicate}: outcomes={:?}", result.report.outcomes());
    native_local_parquet_source(result.selected_plan()).files.iter().map(|file| file.row_groups.clone()).collect()
}

async fn assert_selected_row_groups(path: &std::path::Path, cases: &[(&str, Option<&[usize]>)]) {
    for (predicate, expected) in cases {
        assert_eq!(selected_row_groups(path, predicate).await, [expected.map(<[usize]>::to_vec)], "{predicate}");
    }
}

#[tokio::test]
async fn a_row_group_without_statistics_is_kept_while_the_rest_of_the_scan_prunes() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-partial-statistics");
    let ids = |range| Arc::new(Int64Array::from_iter_values(range)) as ArrayRef;
    write_column_row_groups(&dir.join("a.parquet"), "id", &[ids(1..=100), ids(101..=200)]);
    write_column_row_groups(&dir.join("b.parquet"), "id", &[ids(101..=200), ids(301..=400)]);
    clear_column_chunk_statistics(&dir.join("b.parquet"), 0, 0);

    for (predicate, expected) in [
        ("id = 150", [vec![1], vec![0]]),
        ("id IN (150, 151)", [vec![1], vec![0]]),
        ("id = 150 OR id IS NULL", [vec![1], vec![0]]),
        ("id > 400", [vec![], vec![0]]),
        ("id = 150 AND v < 0", [vec![], vec![]]),
    ] {
        assert_eq!(selected_row_groups(&dir, predicate).await, expected.map(Some), "{predicate}");
    }

    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn row_groups_of_nulls_match_only_is_null() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-all-null");
    let path = dir.join("input.parquet");
    let groups = [vec![None, None], vec![Some(150), None], vec![Some(1), Some(2)]];
    write_column_row_groups(&path, "id", &groups.map(|ids| Arc::new(Int64Array::from(ids)) as ArrayRef));

    assert_selected_row_groups(
        &path,
        &[
            ("id = 150", Some(&[1])),
            ("id <> 150", Some(&[1, 2])),
            ("id IN (1, 150)", Some(&[1, 2])),
            ("id IS NOT NULL", Some(&[1, 2])),
            ("id IS NULL", Some(&[0, 1])),
            ("id = 150 OR id IS NULL", Some(&[0, 1])),
            ("id = 1 OR id IS NULL", None),
            ("id = 150 AND id IS NULL", Some(&[1])),
        ],
    )
    .await;
    // Without statistics the group may hold values.
    clear_column_chunk_statistics(&path, 0, 0);
    assert_selected_row_groups(&path, &[("id = 150", Some(&[0, 1])), ("id IS NOT NULL", None)]).await;

    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn boolean_predicates_prune_row_groups_of_the_other_value() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-boolean-pruning");
    let path = dir.join("input.parquet");
    let groups = [
        vec![Some(true), Some(true)],
        vec![Some(false), Some(false)],
        vec![Some(true), Some(false)],
        vec![Some(true), None],
        vec![None, None],
    ];
    write_column_row_groups(&path, "paid", &groups.map(|paid| Arc::new(BooleanArray::from(paid)) as ArrayRef));

    assert_selected_row_groups(
        &path,
        &[
            ("paid", Some(&[0, 2, 3])),
            ("NOT paid", Some(&[1, 2])),
            ("paid = true", Some(&[0, 2, 3])),
            ("paid = false", Some(&[1, 2])),
            ("paid AND v > 1", Some(&[])),
            ("paid OR v = 0", None),
        ],
    )
    .await;

    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn unsigned_predicates_prune_beyond_the_signed_range() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-unsigned-pruning");
    let path = dir.join("u64.parquet");
    let signed_max = i64::MAX as u64;
    let groups = [[1, 100], [2_999_999_999, 3_000_000_001], [signed_max, signed_max + 1], [u64::MAX - 1, u64::MAX]];
    write_column_row_groups(&path, "uid", &groups.map(|ids| Arc::new(UInt64Array::from(ids.to_vec())) as ArrayRef));
    assert_selected_row_groups(
        &path,
        &[
            ("uid = arrow_cast(3000000000, 'UInt64')", Some(&[1])),
            ("uid = arrow_cast('9223372036854775808', 'UInt64')", Some(&[2])),
            ("uid > arrow_cast('9223372036854775807', 'UInt64')", Some(&[2, 3])),
            ("arrow_cast('9223372036854775807', 'UInt64') >= uid", Some(&[0, 1, 2])),
            ("uid = arrow_cast('18446744073709551615', 'UInt64')", Some(&[3])),
            ("uid = 18446744073709551615", Some(&[3])),
            ("uid = 3000000000", Some(&[1])),
        ],
    )
    .await;

    let path = dir.join("u32.parquet");
    let groups = [[1, 100], [2_999_999_999, 3_000_000_001], [u32::MAX - 1, u32::MAX]];
    write_column_row_groups(&path, "uid", &groups.map(|ids| Arc::new(UInt32Array::from(ids.to_vec())) as ArrayRef));
    assert_selected_row_groups(
        &path,
        &[
            ("uid = arrow_cast(3000000000, 'UInt32')", Some(&[1])),
            ("uid = 3000000000", Some(&[1])),
            ("CAST(uid AS BIGINT) >= 4294967295", Some(&[2])),
            ("uid > 5000000000", Some(&[])),
        ],
    )
    .await;

    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn decimal_predicates_prune_with_exact_bounds() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-decimal-pruning");
    // The writer stores these as INT32, INT64 and FIXED_LEN_BYTE_ARRAY.
    for precision in [9, 18, 38] {
        let path = dir.join(format!("p{precision}.parquet"));
        let groups = [[-500, -1], [0, 0], [9_999, 10_000], [10_001, 25_000]].map(|raw| {
            let amounts = Decimal128Array::from(raw.to_vec()).with_precision_and_scale(precision, 2).unwrap();
            Arc::new(amounts) as ArrayRef
        });
        write_column_row_groups(&path, "amount", &groups);
        assert_selected_row_groups(
            &path,
            &[
                ("amount > 100.00", Some(&[3])),
                ("amount >= 100.00", Some(&[2, 3])),
                ("amount < 0", Some(&[0])),
                ("amount = CAST(0 AS DECIMAL(9, 4))", Some(&[1])),
                ("amount <= CAST(-5.000 AS DECIMAL(9, 3))", Some(&[0])),
                ("amount > CAST(250 AS DECIMAL(9, 0))", Some(&[])),
                ("amount >= -5.00", None),
                // No scale-2 value equals the bound, so no group is ruled out.
                ("amount > CAST(100.005 AS DECIMAL(9, 3))", None),
            ],
        )
        .await;
    }

    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn prefix_patterns_prune_row_groups_by_string_bounds() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-prefix-pruning");
    let path = dir.join("input.parquet");
    let groups = [
        vec![Some("TV9"), Some("TVzz")],
        // The maximum equals the lower bound of `TW%`.
        vec![Some("SZ"), Some("TW")],
        // Multi-byte characters follow the prefix.
        vec![Some("TW台北"), Some("TW高雄")],
        // The minimum equals the exclusive upper bound `TX`.
        vec![Some("TX"), Some("TY")],
        vec![None, None],
        vec![None, Some("TWa")],
    ];
    write_column_row_groups(&path, "code", &groups.map(|code| Arc::new(StringArray::from(code)) as ArrayRef));

    assert_selected_row_groups(
        &path,
        &[
            ("code LIKE 'TW%'", Some(&[1, 2, 5])),
            ("starts_with(code, 'TW')", Some(&[1, 2, 5])),
            ("code LIKE 'ZZ%'", Some(&[])),
            ("code LIKE 'T%'", Some(&[0, 1, 2, 3, 5])),
            // These patterns keep every group.
            ("code NOT LIKE 'TW%'", None),
            ("code LIKE 'T%W%'", None),
            ("code LIKE 'T_%'", None),
            ("code LIKE 'TW\\_%'", None),
            ("code LIKE '台%'", None),
        ],
    )
    .await;

    fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn a_timestamp_literal_in_the_table_unit_does_not_prune_a_file_in_another_unit() {
    let dir = unique_temp_dir("algeon-datafusion-native-lowering-timestamp-unit");
    let path = dir.join("input.parquet");
    // 1 s and 2 s after the epoch, stored in microseconds.
    let groups = [1_000_000, 2_000_000].map(|ts| Arc::new(TimestampMicrosecondArray::from(vec![ts])) as ArrayRef);
    write_column_row_groups(&path, "ts", &groups);
    let ctx = SessionContext::new_with_config(direct_friendly_sql_session_config());
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE t (ts TIMESTAMP, v BIGINT NOT NULL) STORED AS PARQUET LOCATION '{}'",
        path.display()
    ))
    .await
    .unwrap();
    let sql = "SELECT SUM(v) FROM t WHERE ts >= TIMESTAMP '1970-01-01 00:00:02'";
    let plan = ctx.sql(sql).await.unwrap().create_physical_plan().await.unwrap();

    let result = lower_physical_plan_to_native(plan, &ParquetReadStrategyConfig::default()).unwrap();

    assert_eq!(result.selected_count(), 1, "outcomes={:?}", result.report.outcomes());
    assert_eq!(native_local_parquet_source(result.selected_plan()).files[0].row_groups, None);

    fs::remove_dir_all(dir).unwrap();
}
