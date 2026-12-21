//! Planning-time row-group pruning from footer statistics. Each fixture writes
//! one row group per `flush()`, and each case states the rows both engines
//! return, the row groups left after planning (`None` when nothing is pruned)
//! and the row groups the native reader reads.

use std::{io::Write, path::Path};

use arrow::array::{BooleanArray, Int64Array, StringArray, UInt64Array};
use bytes::Bytes;
use datafusion::parquet::{
    arrow::ArrowWriter,
    file::{
        metadata::{ParquetMetaDataReader, ParquetMetaDataWriter},
        properties::{EnabledStatistics, WriterProperties},
        writer::TrackedWrite,
    },
};
use tokio::runtime::Builder as TestRuntimeBuilder;

use super::*;

struct Case {
    sql: &'static str,
    rows: &'static [&'static [&'static str]],
    selected_row_groups: Option<usize>,
}

fn table_schema(key: Field) -> Arc<Schema> {
    Arc::new(Schema::new(vec![key, Field::new("v", DataType::Int64, false)]))
}

fn row_group(schema: &Arc<Schema>, key: ArrayRef, values: &[i64]) -> RecordBatch {
    RecordBatch::try_new(Arc::clone(schema), vec![key, Arc::new(Int64Array::from(values.to_vec()))]).unwrap()
}

fn ids(values: &[i64]) -> ArrayRef {
    Arc::new(Int64Array::from(values.to_vec()))
}

fn nullable_ids(values: &[Option<i64>]) -> ArrayRef {
    Arc::new(Int64Array::from(values.to_vec()))
}

fn decimals(values: &[i128]) -> ArrayRef {
    Arc::new(Decimal128Array::from_iter_values(values.iter().copied()).with_precision_and_scale(12, 2).unwrap())
}

/// One row group per batch. Chunk statistics keep the footer as the only
/// pruning input, with no column index beside it.
fn parquet_bytes(batches: &[RecordBatch]) -> Vec<u8> {
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(None)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, batches[0].schema(), Some(props)).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    bytes
}

fn write_table(dir: &Path, file: &str, batches: &[RecordBatch]) {
    fs::write(dir.join(file), parquet_bytes(batches)).unwrap();
}

/// Rewrites the footer without the statistics of one column chunk. The data
/// pages stay where they are, so every offset in the footer remains valid.
fn clear_statistics(file: &[u8], row_group: usize, column: usize) -> Vec<u8> {
    let metadata = ParquetMetaDataReader::new().parse_and_finish(&Bytes::copy_from_slice(file)).unwrap();
    let footer_len = u32::from_le_bytes(file[file.len() - 8..file.len() - 4].try_into().unwrap()) as usize;
    let data_len = file.len() - 8 - footer_len;

    let mut metadata = metadata.into_builder();
    let mut row_groups = metadata.take_row_groups();
    let mut group = row_groups[row_group].clone().into_builder();
    let mut columns = group.take_columns();
    columns[column] = columns[column].clone().into_builder().clear_statistics().build().unwrap();
    row_groups[row_group] = group.set_column_metadata(columns).build().unwrap();
    let metadata = metadata.set_row_groups(row_groups).build();

    let mut rewritten = Vec::with_capacity(file.len());
    let mut sink = TrackedWrite::new(&mut rewritten);
    sink.write_all(&file[..data_len]).unwrap();
    ParquetMetaDataWriter::new_with_tracked(sink, &metadata).finish().unwrap();
    rewritten
}

async fn assert_cases(dir: &Path, total_row_groups: usize, cases: &[Case]) {
    for case in cases {
        let sql = case.sql;
        let expected = case
            .rows
            .iter()
            .map(|row| row.iter().map(|value| value.to_string()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let cpu_batches = cpu_sql_output(dir, sql).await;
        assert_eq!(batch_rows(&cpu_batches), expected, "{sql}: DataFusion rows");

        let optimization = optimize_with_pruning_template(sql_plan(dir, SessionConfig::new(), sql).await);
        assert_eq!(optimization.report.selected_count(), 1, "{sql}: outcomes={:?}", optimization.report.outcomes());
        assert_eq!(optimization.report.not_selected_count(), 0, "{sql}: outcomes={:?}", optimization.report.outcomes());
        assert_algeon_native_exec(&optimization.plan, sql);
        assert_eq!(
            optimization.source_diagnostics[0].selected_row_groups, case.selected_row_groups,
            "{sql}: row groups after planning"
        );

        let native_batches = collect(Arc::clone(&optimization.plan), Arc::new(TaskContext::default())).await.unwrap();
        let metrics = below_native_admission(&optimization.plan)
            .metrics()
            .expect("AlgeonNativeExec should expose DataFusion metrics");
        assert_eq!(
            metric_usize(&metrics, "row_groups_selected"),
            case.selected_row_groups.unwrap_or(total_row_groups),
            "{sql}: row groups read"
        );
        assert_eq!(batch_rows(&native_batches), expected, "{sql}: native rows");
        assert_batches_equal(&cpu_batches, &native_batches);
    }
}

/// `b0` holds an `id = 150` row but its footer has no statistics for `id`, so
/// it stays selected while `a0` and `b1` are still pruned.
async fn missing_statistics_keep_only_the_unprovable_group() {
    let dir = unique_temp_dir("algeon-native-runtime-row-group-statistics-missing");
    let schema = table_schema(Field::new("id", DataType::Int64, true));
    write_table(
        &dir,
        "a.parquet",
        &[row_group(&schema, ids(&[1, 50, 100]), &[1, 2, 3]), row_group(&schema, ids(&[101, 150, 200]), &[10, 20, 30])],
    );
    let b = parquet_bytes(&[
        row_group(&schema, ids(&[149, 150, 500]), &[100, 200, 300]),
        row_group(&schema, ids(&[301, 350, 400]), &[1_000, 2_000, 3_000]),
    ]);
    fs::write(dir.join("b.parquet"), clear_statistics(&b, 0, 0)).unwrap();

    assert_cases(
        &dir,
        4,
        &[
            Case {
                sql: "SELECT id, SUM(v) AS total FROM bench WHERE id = 150 GROUP BY id",
                rows: &[&["150", "220"]],
                selected_row_groups: Some(2),
            },
            Case {
                sql: "SELECT COUNT(*) AS n FROM bench WHERE id > 400",
                rows: &[&["1"]],
                selected_row_groups: Some(1),
            },
        ],
    )
    .await;

    fs::remove_dir_all(dir).unwrap();
}

/// Groups: no nulls, only nulls, values and a null, no nulls.
async fn all_null_group_is_skipped_only_when_no_null_row_can_match() {
    let dir = unique_temp_dir("algeon-native-runtime-row-group-statistics-nulls");
    let schema = table_schema(Field::new("id", DataType::Int64, true));
    write_table(
        &dir,
        "input.parquet",
        &[
            row_group(&schema, ids(&[10, 20, 30]), &[1, 2, 3]),
            row_group(&schema, nullable_ids(&[None, None]), &[4, 5]),
            row_group(&schema, nullable_ids(&[Some(140), None, Some(150)]), &[6, 7, 8]),
            row_group(&schema, ids(&[151, 152]), &[9, 10]),
        ],
    );

    assert_cases(
        &dir,
        4,
        &[
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE id = 150 OR id IS NULL",
                rows: &[&["4", "24"]],
                selected_row_groups: Some(2),
            },
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE id IN (150, 151)",
                rows: &[&["2", "17"]],
                selected_row_groups: Some(2),
            },
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE id <> 150",
                rows: &[&["6", "31"]],
                selected_row_groups: Some(3),
            },
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE id IS NOT NULL",
                rows: &[&["7", "39"]],
                selected_row_groups: Some(3),
            },
        ],
    )
    .await;

    fs::remove_dir_all(dir).unwrap();
}

/// Groups: all true, all false, true and false, true and null. A null is in
/// neither `paid` nor `NOT paid`.
async fn boolean_column_predicates_prune_by_bounds() {
    let dir = unique_temp_dir("algeon-native-runtime-row-group-statistics-boolean");
    let schema = table_schema(Field::new("paid", DataType::Boolean, true));
    let flags = |values: &[Option<bool>]| -> ArrayRef { Arc::new(BooleanArray::from(values.to_vec())) };
    write_table(
        &dir,
        "input.parquet",
        &[
            row_group(&schema, flags(&[Some(true), Some(true)]), &[1, 2]),
            row_group(&schema, flags(&[Some(false), Some(false)]), &[3, 4]),
            row_group(&schema, flags(&[Some(true), Some(false)]), &[5, 6]),
            row_group(&schema, flags(&[Some(true), None]), &[7, 8]),
        ],
    );

    assert_cases(
        &dir,
        4,
        &[
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE paid",
                rows: &[&["4", "15"]],
                selected_row_groups: Some(3),
            },
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE NOT paid",
                rows: &[&["3", "13"]],
                selected_row_groups: Some(2),
            },
        ],
    )
    .await;

    fs::remove_dir_all(dir).unwrap();
}

/// Groups hold `[1, 100]`, `[3e9, 3e9 + 1]`, `[i64::MAX, i64::MAX + 1]` and
/// `[u64::MAX - 1, u64::MAX]`, so the last two exceed the signed range.
async fn unsigned_bounds_above_i64_max_prune_exactly() {
    let dir = unique_temp_dir("algeon-native-runtime-row-group-statistics-unsigned");
    let schema = table_schema(Field::new("uid", DataType::UInt64, false));
    let uids = |values: &[u64]| -> ArrayRef { Arc::new(UInt64Array::from(values.to_vec())) };
    let i64_max = i64::MAX as u64;
    write_table(
        &dir,
        "input.parquet",
        &[
            row_group(&schema, uids(&[1, 100]), &[1, 2]),
            row_group(&schema, uids(&[3_000_000_000, 3_000_000_001]), &[3, 4]),
            row_group(&schema, uids(&[i64_max, i64_max + 1]), &[5, 6]),
            row_group(&schema, uids(&[u64::MAX - 1, u64::MAX]), &[7, 8]),
        ],
    );

    assert_cases(
        &dir,
        4,
        &[
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench \
                      WHERE uid = arrow_cast('18446744073709551615', 'UInt64')",
                rows: &[&["1", "8"]],
                selected_row_groups: Some(1),
            },
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench \
                      WHERE uid > arrow_cast('9223372036854775807', 'UInt64')",
                rows: &[&["3", "21"]],
                selected_row_groups: Some(2),
            },
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench \
                      WHERE arrow_cast('9223372036854775808', 'UInt64') >= uid",
                rows: &[&["6", "21"]],
                selected_row_groups: Some(3),
            },
        ],
    )
    .await;

    fs::remove_dir_all(dir).unwrap();
}

/// Groups hold `[-5.00, -0.01]`, `[0.00, 0.00]`, `[99.99, 100.00]` and
/// `[100.01, 250.00]`, so bounds at 100.00 separate neighbouring groups.
async fn decimal_bounds_prune_exactly() {
    let dir = unique_temp_dir("algeon-native-runtime-row-group-statistics-decimal");
    let schema = table_schema(Field::new("amount", DataType::Decimal128(12, 2), false));
    write_table(
        &dir,
        "input.parquet",
        &[
            row_group(&schema, decimals(&[-500, -1]), &[1, 2]),
            row_group(&schema, decimals(&[0, 0]), &[3, 4]),
            row_group(&schema, decimals(&[9_999, 10_000]), &[5, 6]),
            row_group(&schema, decimals(&[10_001, 25_000]), &[7, 8]),
        ],
    );

    assert_cases(
        &dir,
        4,
        &[
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE amount > 100.00",
                rows: &[&["2", "15"]],
                selected_row_groups: Some(1),
            },
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE amount >= 100.00",
                rows: &[&["3", "21"]],
                selected_row_groups: Some(2),
            },
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE amount < 0",
                rows: &[&["2", "3"]],
                selected_row_groups: Some(1),
            },
            Case {
                sql: "SELECT COUNT(*) AS n FROM bench WHERE amount > 1000.00",
                rows: &[&["0"]],
                selected_row_groups: Some(0),
            },
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE amount >= -5.00",
                rows: &[&["8", "36"]],
                selected_row_groups: None,
            },
        ],
    )
    .await;

    fs::remove_dir_all(dir).unwrap();
}

/// Groups: below `TW%`, a maximum equal to the lower bound, multi-byte
/// characters after the prefix, a minimum equal to the exclusive upper bound
/// `TX`, only nulls, and a null with `TWa`.
async fn prefix_patterns_prune_by_string_bounds() {
    let dir = unique_temp_dir("algeon-native-runtime-row-group-statistics-prefix");
    let schema = table_schema(Field::new("code", DataType::Utf8, true));
    let codes = |values: &[Option<&str>]| -> ArrayRef { Arc::new(StringArray::from(values.to_vec())) };
    write_table(
        &dir,
        "input.parquet",
        &[
            row_group(&schema, codes(&[Some("TV9"), Some("TVzz")]), &[1, 2]),
            row_group(&schema, codes(&[Some("SZ"), Some("TW")]), &[3, 4]),
            row_group(&schema, codes(&[Some("TW台北"), Some("TW高雄")]), &[5, 6]),
            row_group(&schema, codes(&[Some("TX"), Some("TY")]), &[7, 8]),
            row_group(&schema, codes(&[None, None]), &[9, 10]),
            row_group(&schema, codes(&[None, Some("TWa")]), &[11, 12]),
        ],
    );

    assert_cases(
        &dir,
        6,
        &[
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE code LIKE 'TW%'",
                rows: &[&["4", "27"]],
                selected_row_groups: Some(3),
            },
            Case {
                sql: "SELECT COUNT(*) AS n FROM bench WHERE code LIKE 'ZZ%'",
                rows: &[&["0"]],
                selected_row_groups: Some(0),
            },
            // The pattern is not a prefix range, so every group stays.
            Case {
                sql: "SELECT COUNT(*) AS n, SUM(v) AS s FROM bench WHERE code NOT LIKE 'TW%'",
                rows: &[&["5", "21"]],
                selected_row_groups: None,
            },
        ],
    )
    .await;

    fs::remove_dir_all(dir).unwrap();
}

fn block_on(case: impl std::future::Future<Output = ()>) {
    TestRuntimeBuilder::new_current_thread().enable_all().build().expect("case runtime").block_on(case)
}

#[test]
fn row_group_statistics_cases() {
    testing::run_named_cases(&[
        ("missing_statistics_keep_only_the_unprovable_group", || {
            block_on(missing_statistics_keep_only_the_unprovable_group())
        }),
        ("all_null_group_is_skipped_only_when_no_null_row_can_match", || {
            block_on(all_null_group_is_skipped_only_when_no_null_row_can_match())
        }),
        ("boolean_column_predicates_prune_by_bounds", || block_on(boolean_column_predicates_prune_by_bounds())),
        ("unsigned_bounds_above_i64_max_prune_exactly", || block_on(unsigned_bounds_above_i64_max_prune_exactly())),
        ("decimal_bounds_prune_exactly", || block_on(decimal_bounds_prune_exactly())),
        ("prefix_patterns_prune_by_string_bounds", || block_on(prefix_patterns_prune_by_string_bounds())),
    ]);
}
