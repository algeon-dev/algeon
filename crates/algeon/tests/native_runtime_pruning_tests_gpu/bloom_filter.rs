//! Equality lookups that the cuDF reader answers from Bloom filters. Row groups
//! interleave their keys, so every group's min/max holds every probed key and
//! only a Bloom filter can rule a group out.

use std::path::{Path, PathBuf};

use algeon::native_report::{NativeDataFusionExecutionMetrics, NativeSourceReadRuntimeMetricRow};
use arrow::array::{Int32Array, Int64Array, StringArray, UInt32Array, UInt64Array};
use datafusion::parquet::{
    arrow::ArrowWriter,
    file::properties::{WriterProperties, WriterPropertiesBuilder},
    schema::types::ColumnPath,
};
use tokio::runtime::Builder as TestRuntimeBuilder;

use super::*;

const ROW_GROUPS: usize = 4;
const ROWS_PER_GROUP: usize = 256;

/// Position of row `row` of group `group` among all keys of a file.
fn key_position(group: usize, row: usize) -> usize {
    group + ROW_GROUPS * row
}

fn bloom_on_key() -> WriterPropertiesBuilder {
    let key = ColumnPath::from("key");
    WriterProperties::builder()
        .set_column_bloom_filter_enabled(key.clone(), true)
        .set_column_bloom_filter_fpp(key.clone(), 0.0001)
        .set_column_bloom_filter_max_ndv(key, ROWS_PER_GROUP as u64)
}

/// Writes `ROW_GROUPS` groups. `keys` maps the positions of one group's rows to
/// its key column; `v` holds the positions and `text` makes the row wide enough
/// for a lookup to be worth its filters.
fn write_file(path: &Path, properties: WriterPropertiesBuilder, keys: &dyn Fn(&[usize]) -> ArrayRef) {
    let positions = |group| (0..ROWS_PER_GROUP).map(|row| key_position(group, row)).collect::<Vec<_>>();
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", keys(&[0]).data_type().clone(), true),
        Field::new("v", DataType::Int64, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let mut writer =
        ArrowWriter::try_new(fs::File::create(path).unwrap(), Arc::clone(&schema), Some(properties.build())).unwrap();
    for group in 0..ROW_GROUPS {
        let positions = positions(group);
        let v = Arc::new(Int64Array::from_iter_values(positions.iter().map(|position| *position as i64)));
        let text = Arc::new(StringArray::from_iter_values(positions.iter().map(|position| format!("{position:0400}"))));
        writer.write(&RecordBatch::try_new(Arc::clone(&schema), vec![keys(&positions), v, text]).unwrap()).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
}

fn int64_keys(positions: &[usize]) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values(positions.iter().map(|position| *position as i64)))
}

struct Outcome {
    predicate_disposition: &'static str,
    /// Row groups summed over the reads: offered, after statistics, after Bloom filters.
    row_groups: [Option<usize>; 3],
    reads: Vec<NativeSourceReadRuntimeMetricRow>,
}

/// Runs `sql` on both engines, checks that they return the same rows and that
/// `rows` is their number.
async fn run(path: &Path, sql: &str, rows: usize) -> Outcome {
    run_plan(sql_plan(path, SessionConfig::new(), sql).await, sql, rows).await
}

async fn run_plan(plan: Arc<dyn ExecutionPlan>, sql: &str, rows: usize) -> Outcome {
    let cpu = collect(Arc::clone(&plan), Arc::new(TaskContext::default())).await.unwrap();
    let optimization = optimize_with_pruning_template(plan);
    assert_eq!(optimization.report.selected_count(), 1, "{sql}: outcomes={:?}", optimization.report.outcomes());
    assert_algeon_native_exec(&optimization.plan, sql);
    let native = collect(Arc::clone(&optimization.plan), Arc::new(TaskContext::default())).await.unwrap();
    let mut cpu_rows = batch_rows(&cpu);
    let mut native_rows = batch_rows(&native);
    cpu_rows.sort();
    native_rows.sort();
    assert_eq!(native_rows, cpu_rows, "{sql}");
    assert_eq!(native_rows.len(), rows, "{sql}");

    let metrics = below_native_admission(&optimization.plan).metrics().expect("native metrics");
    let reads = NativeDataFusionExecutionMetrics::from_metrics(&metrics).source_read_runtime_rows;
    assert!(!reads.is_empty(), "{sql}");
    let sum = |count: fn(&NativeSourceReadRuntimeMetricRow) -> Option<usize>| {
        reads.iter().map(count).try_fold(0, |total, count| Some(total + count?))
    };
    Outcome {
        predicate_disposition: optimization.source_diagnostics[0].predicate_disposition.as_str(),
        row_groups: [
            sum(|read| read.parquet_pruning_input_row_groups),
            sum(|read| read.parquet_row_groups_after_stats_filter),
            sum(|read| read.parquet_row_groups_after_bloom_filter),
        ],
        reads,
    }
}

fn assert_reader_lookup(outcome: &Outcome, after_bloom: usize, context: &str) {
    assert_eq!(outcome.predicate_disposition, "reader_pushdown", "{context}");
    assert!(outcome.reads.iter().all(|read| read.reader_predicate), "{context}");
    assert_eq!(outcome.row_groups, [Some(ROW_GROUPS), Some(ROW_GROUPS), Some(after_bloom)], "{context}");
}

fn assert_native_filter(outcome: &Outcome, context: &str) {
    assert_eq!(outcome.predicate_disposition, "pruning_only", "{context}");
    assert!(outcome.reads.iter().all(|read| !read.reader_predicate), "{context}");
    assert_eq!(outcome.row_groups[1..], [None, None], "{context}");
}

fn fixture(name: &str) -> (PathBuf, PathBuf) {
    let dir = unique_temp_dir(&format!("algeon-native-runtime-bloom-{name}"));
    let path = dir.join("input.parquet");
    (dir, path)
}

/// Present and absent keys of every type that qualifies. The unsigned keys lie
/// above the signed range, where a sign error would lose the row.
async fn an_equality_reads_only_the_row_groups_its_bloom_filter_admits() {
    type Keys = fn(&[usize]) -> ArrayRef;
    let cases: [(&str, Keys, &str, &str); 5] = [
        (
            "int32",
            |positions| Arc::new(Int32Array::from_iter_values(positions.iter().map(|p| *p as i32 - 100))),
            "arrow_cast(-58, 'Int32')",
            "arrow_cast(-23, 'Int32')",
        ),
        ("int64", int64_keys, "42", "77"),
        (
            "uint32",
            |positions| Arc::new(UInt32Array::from_iter_values(positions.iter().map(|p| u32::MAX - *p as u32))),
            "arrow_cast(4294967253, 'UInt32')",
            "arrow_cast(4294967218, 'UInt32')",
        ),
        (
            "uint64",
            |positions| Arc::new(UInt64Array::from_iter_values(positions.iter().map(|p| u64::MAX - *p as u64))),
            "arrow_cast('18446744073709551573', 'UInt64')",
            "arrow_cast('18446744073709551538', 'UInt64')",
        ),
        (
            "utf8",
            |positions| Arc::new(StringArray::from_iter_values(positions.iter().map(|p| format!("鍵-{p:04}")))),
            "'鍵-0042'",
            "'鍵-0077'",
        ),
    ];
    for (name, keys, present, absent) in cases {
        let (dir, path) = fixture(name);
        // Position 77 is missing from the file, inside every group's bounds.
        let without_77 = move |positions: &[usize]| {
            keys(&positions.iter().map(|p| if *p == 77 { 73 } else { *p }).collect::<Vec<_>>())
        };
        write_file(&path, bloom_on_key(), &without_77);

        let sql = format!("SELECT key, v, text FROM bench WHERE key = {present}");
        assert_reader_lookup(&run(&path, &sql, 1).await, 1, &sql);
        let sql = format!("SELECT key, v, text FROM bench WHERE {absent} = key");
        assert_reader_lookup(&run(&path, &sql, 0).await, 0, &sql);
        fs::remove_dir_all(dir).unwrap();
    }
}

/// A projection and an aggregate that do not read the key.
async fn a_lookup_feeds_operators_that_do_not_read_the_key() {
    let (dir, path) = fixture("consumers");
    write_file(&path, bloom_on_key(), &int64_keys);
    for sql in [
        "SELECT text FROM bench WHERE key = 42",
        "SELECT MAX(text) AS t, SUM(v) AS s, COUNT(*) AS n FROM bench WHERE key = 42",
    ] {
        assert_reader_lookup(&run(&path, sql, 1).await, 1, sql);
    }
    fs::remove_dir_all(dir).unwrap();
}

async fn other_predicates_and_narrow_scans_stay_in_the_native_filter() {
    let (dir, path) = fixture("other-predicates");
    write_file(&path, bloom_on_key(), &int64_keys);
    for (sql, rows) in [
        ("SELECT key, v, text FROM bench WHERE key < 42", 42),
        ("SELECT key, v, text FROM bench WHERE key <> 42", ROW_GROUPS * ROWS_PER_GROUP - 1),
        ("SELECT key, v, text FROM bench WHERE key = v AND key < 9", 9),
        // The columns read are small next to the Bloom filters.
        ("SELECT key, v FROM bench WHERE key = 42", 1),
        ("SELECT key FROM bench WHERE key = 42", 1),
        ("SELECT COUNT(*) AS n FROM bench WHERE key = 42", 1),
        // `v` has no Bloom filter.
        ("SELECT key, v, text FROM bench WHERE v = 42", 1),
        ("SELECT key, v, text FROM bench WHERE key = 42 AND v > 0", 1),
    ] {
        assert_native_filter(&run(&path, sql, rows).await, sql);
    }
    fs::remove_dir_all(dir).unwrap();
}

/// Every row group holds the same two keys, and its filter is sized for them.
async fn a_repeated_key_stays_in_the_native_filter() {
    let (dir, path) = fixture("repeated-key");
    let properties = WriterProperties::builder()
        .set_column_bloom_filter_enabled(ColumnPath::from("key"), true)
        .set_column_bloom_filter_max_ndv(ColumnPath::from("key"), 2);
    write_file(&path, properties, &|positions| {
        Arc::new(Int64Array::from_iter_values(positions.iter().map(|position| (*position / ROW_GROUPS % 2) as i64)))
    });
    let sql = "SELECT key, v, text FROM bench WHERE key = 1";
    assert_native_filter(&run(&path, sql, ROW_GROUPS * ROWS_PER_GROUP / 2).await, sql);
    fs::remove_dir_all(dir).unwrap();
}

/// One file without Bloom filters sends the whole scan to the native filter.
async fn every_file_of_the_scan_needs_bloom_filters() {
    let dir = unique_temp_dir("algeon-native-runtime-bloom-mixed");
    write_file(&dir.join("a.parquet"), bloom_on_key(), &int64_keys);
    write_file(&dir.join("b.parquet"), WriterProperties::builder(), &int64_keys);
    let sql = "SELECT key, v, text FROM bench WHERE key = 42";
    assert_native_filter(&run(&dir, sql, 2).await, sql);
    fs::remove_dir_all(dir).unwrap();
}

/// The table declares `BIGINT` over a file that stores 32-bit keys: the filter
/// hashes 32-bit values, which a 64-bit literal cannot probe.
async fn a_table_type_that_differs_from_the_file_stays_in_the_native_filter() {
    let (dir, path) = fixture("declared-type");
    write_file(&path, bloom_on_key(), &|positions| {
        Arc::new(Int32Array::from_iter_values(positions.iter().map(|position| *position as i32)))
    });
    let ctx = SessionContext::new_with_config(direct_friendly_sql_session_config());
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE bench (\"key\" BIGINT, v BIGINT NOT NULL, text VARCHAR NOT NULL) STORED AS PARQUET LOCATION '{}'",
        path.display()
    ))
    .await
    .unwrap();
    let sql = "SELECT key, v, text FROM bench WHERE key = 42";
    let plan = ctx.sql(sql).await.unwrap().create_physical_plan().await.unwrap();
    assert_native_filter(&run_plan(plan, sql, 1).await, sql);
    fs::remove_dir_all(dir).unwrap();
}

fn block_on(case: impl std::future::Future<Output = ()>) {
    TestRuntimeBuilder::new_current_thread().enable_all().build().expect("case runtime").block_on(case)
}

#[test]
fn bloom_filter_lookup_cases() {
    testing::run_named_cases(&[
        ("an_equality_reads_only_the_row_groups_its_bloom_filter_admits", || {
            block_on(an_equality_reads_only_the_row_groups_its_bloom_filter_admits())
        }),
        ("a_lookup_feeds_operators_that_do_not_read_the_key", || {
            block_on(a_lookup_feeds_operators_that_do_not_read_the_key())
        }),
        ("other_predicates_and_narrow_scans_stay_in_the_native_filter", || {
            block_on(other_predicates_and_narrow_scans_stay_in_the_native_filter())
        }),
        ("a_repeated_key_stays_in_the_native_filter", || block_on(a_repeated_key_stays_in_the_native_filter())),
        ("every_file_of_the_scan_needs_bloom_filters", || block_on(every_file_of_the_scan_needs_bloom_filters())),
        ("a_table_type_that_differs_from_the_file_stays_in_the_native_filter", || {
            block_on(a_table_type_that_differs_from_the_file_stays_in_the_native_filter())
        }),
    ]);
}
