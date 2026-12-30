//! SQL that must run on the GPU and return what DataFusion returns on the CPU.
//!
//! Each case runs over `t`, which holds NULLs, NaN, ties and boundary values,
//! and over the empty table `e` with the same schema.

use std::{
    error::Error,
    fs::{File, create_dir},
    num::{NonZeroU64, NonZeroUsize},
    ops::Range,
    path::Path,
    sync::Arc,
    time::Duration,
};

use algeon::{
    GpuExecutionMode,
    backend::{
        GpuBackend, GpuBackendBuilder, GpuDeviceConfig, GpuDeviceMemoryLimit, GpuDeviceProfile, GpuMemoryOwnership,
    },
    native_exec::{NativeExecutionConfig, SourceChunking},
};
#[cfg(feature = "cugraph")]
use algeon::{cugraph_sql::CugraphSqlConfig, session::AlgeonSessionStateBuilderExt};
use arrow::{
    array::{
        Array, ArrayRef, BinaryArray, BooleanArray, BooleanBuilder, Date32Array, Decimal64Array, Decimal128Array,
        FixedSizeListArray, Float64Array, Float64Builder, Int8Array, Int32Array, Int32Builder, Int64Array,
        Int64Builder, LargeListBuilder, ListArray, ListBuilder, RecordBatch, StringArray, StringBuilder, StructArray,
        TimestampMicrosecondArray, UInt16Array,
    },
    datatypes::{DataType, Field, Fields, Float32Type, Int32Type, Int64Type, Schema, SchemaRef, TimeUnit},
    util::display::{ArrayFormatter, FormatOptions},
};
use async_trait::async_trait;
use datafusion::{
    catalog::{Session, TableProvider},
    common::{NullHandling, UnnestOptions},
    datasource::TableType,
    error::DataFusionError,
    execution::SessionStateBuilder,
    physical_expr::projection::ProjectionExprs,
    physical_plan::{ExecutionPlan, collect, displayable, projection::ProjectionExec},
    prelude::{Expr, ParquetReadOptions, SessionConfig, SessionContext, col},
};
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};
use query_planning::capability::KeyedHashJoinStrategyOptions;

const ROWS: usize = 240;
const ROW_GROUP_ROWS: usize = 8192;

/// One value in seven is NULL, at rows that differ per column.
fn nullable<T>(row: usize, column: usize, value: T) -> Option<T> {
    (!(row * 5 + column * 3).is_multiple_of(7)).then_some(value)
}

/// `k` partitions, `o` orders with ties, and the other columns carry values.
fn fixture() -> RecordBatch {
    const DAY_US: i64 = 86_400_000_000;
    let rows = 0..ROWS;
    let strings = [
        "banana",
        "aaa",
        "",
        "a,b,c",
        ",",
        "naïve café",
        "日本語, テキスト",
        "Apple Pie",
        "line\nbreak",
        "  pad  ",
        "100%",
        "a_b\\c",
    ];
    let floats = [1.5, -0.0, 0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -2.25, 1e300, 3.0, 0.1];
    let instants = [
        0,
        -1,
        951_782_400_000_000,
        1_709_210_096_123_456,
        -DAY_US * 400,
        1_735_689_599_999_999,
        DAY_US * 6,
        1_583_020_800_000_000,
        -2_208_988_800_000_001,
    ];
    let timestamps = rows
        .clone()
        .map(|row| nullable(row, 6, instants[row % instants.len()] + (row / 40) as i64 * DAY_US))
        .collect::<Vec<_>>();
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("id", Arc::new(Int64Array::from_iter_values(rows.clone().map(|row| (row * 77 % ROWS) as i64)))),
        ("k", Arc::new(rows.clone().map(|row| nullable(row, 1, (row % 5) as i32)).collect::<Int32Array>())),
        ("o", Arc::new(rows.clone().map(|row| nullable(row, 2, (row * 13 % 11) as i32 - 5)).collect::<Int32Array>())),
        ("v", Arc::new(rows.clone().map(|row| nullable(row, 3, (row * 37 % 101) as i64 - 50)).collect::<Int64Array>())),
        ("f", Arc::new(rows.clone().map(|row| nullable(row, 4, floats[row % floats.len()])).collect::<Float64Array>())),
        (
            "s",
            Arc::new(rows.clone().map(|row| nullable(row, 5, strings[row % strings.len()])).collect::<StringArray>()),
        ),
        ("ts", Arc::new(TimestampMicrosecondArray::from(timestamps.clone()))),
        ("tz", Arc::new(TimestampMicrosecondArray::from(timestamps).with_timezone("UTC"))),
        (
            "d",
            Arc::new(
                rows.clone().map(|row| nullable(row, 7, (row as i32 * 997) % 40_000 - 12_000)).collect::<Date32Array>(),
            ),
        ),
        ("b", Arc::new(rows.clone().map(|row| nullable(row, 8, row % 3 == 0)).collect::<BooleanArray>())),
        (
            "m",
            Arc::new(
                rows.clone()
                    .map(|row| nullable(row, 9, (row as i128 * 7919) % 100_000 - 50_000))
                    .collect::<Decimal128Array>()
                    .with_precision_and_scale(12, 2)
                    .unwrap(),
            ),
        ),
        // Sums and products of two narrow integers leave their type.
        (
            "i8",
            Arc::new(rows.clone().map(|row| nullable(row, 10, (row * 41 % 256) as u8 as i8)).collect::<Int8Array>()),
        ),
        ("u16", Arc::new(rows.map(|row| nullable(row, 11, (row * 7919) as u16)).collect::<UInt16Array>())),
    ];
    let schema = Schema::new(
        columns
            .iter()
            .map(|(name, column)| Field::new(*name, column.data_type().clone(), *name != "id"))
            .collect::<Vec<_>>(),
    );
    assert_eq!(schema.field(6).data_type(), &DataType::Timestamp(TimeUnit::Microsecond, None));
    RecordBatch::try_new(Arc::new(schema), columns.into_iter().map(|(_, column)| column).collect()).unwrap()
}

/// [`fixture`] with `floats` in turn in the column `f`.
fn fixture_with_floats(floats: &[f64]) -> RecordBatch {
    let batch = fixture();
    let floats = (0..ROWS).map(|row| nullable(row, 4, floats[row % floats.len()]));
    let mut columns = batch.columns().to_vec();
    columns[batch.schema().index_of("f").unwrap()] = Arc::new(floats.collect::<Float64Array>());
    RecordBatch::try_new(batch.schema(), columns).unwrap()
}

/// A table of an `INT` column `k` and a `DOUBLE` column `x`.
fn pair_table(rows: &[(i32, f64)]) -> RecordBatch {
    let columns: [(&str, ArrayRef); 2] = [
        ("k", Arc::new(rows.iter().map(|row| Some(row.0)).collect::<Int32Array>())),
        ("x", Arc::new(rows.iter().map(|row| Some(row.1)).collect::<Float64Array>())),
    ];
    RecordBatch::try_from_iter_with_nullable(columns.map(|(name, column)| (name, column, true))).unwrap()
}

/// Rows with list columns of every length from 0 to 6. One list in seven is
/// NULL, at rows that differ per column, and so is one element in seven.
fn list_fixture(rows: Range<usize>) -> RecordBatch {
    macro_rules! lists {
        ($list:ident, $values:expr, $column:expr, $value:expr) => {{
            let mut builder = $list::new($values);
            for row in rows.clone() {
                for element in 0..row * 3 % 7 {
                    builder.values().append_option(nullable(row + element, $column, $value(row * 7 + element)));
                }
                builder.append(nullable(row, $column + 1, ()).is_some());
            }
            Arc::new(builder.finish()) as ArrayRef
        }};
    }
    let strings = ["pear", "", "naïve café", "a,b", "日本語", "x"];
    let floats = [1.5, f64::NAN, -0.0, 7.25];
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("id", Arc::new(Int64Array::from_iter_values(rows.clone().map(|row| row as i64)))),
        ("k", Arc::new(rows.clone().map(|row| nullable(row, 1, (row % 5) as i32)).collect::<Int32Array>())),
        (
            "s",
            Arc::new(rows.clone().map(|row| nullable(row, 2, strings[row % strings.len()])).collect::<StringArray>()),
        ),
        ("li", lists!(ListBuilder, Int32Builder::new(), 3, |value| (value % 23) as i32 - 9)),
        ("lf", lists!(ListBuilder, Float64Builder::new(), 5, |value| floats[value % floats.len()])),
        ("ls", lists!(ListBuilder, StringBuilder::new(), 0, |value| strings[value % strings.len()])),
        ("lb", lists!(ListBuilder, BooleanBuilder::new(), 2, |value| value % 3 == 0)),
        ("ll", lists!(LargeListBuilder, Int64Builder::new(), 4, |value| value as i64 * 1_000_000_007)),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

/// `t` holds list columns in three files, one of them with two row groups, and
/// `e` is empty.
fn list_tables() -> [(&'static str, Vec<RecordBatch>); 2] {
    let end = ROW_GROUP_ROWS + 1200;
    [
        ("t", vec![list_fixture(0..end), list_fixture(end..end + 90), list_fixture(end + 90..end + 700)]),
        ("e", vec![list_fixture(0..0)]),
    ]
}

fn write(path: &Path, batch: &RecordBatch) {
    let properties = WriterProperties::builder().set_max_row_group_row_count(Some(ROW_GROUP_ROWS)).build();
    let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), Some(properties)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
}

struct Sessions {
    _directory: tempfile::TempDir,
    backend: GpuBackend,
    gpu: SessionContext,
    cpu: SessionContext,
}

impl Sessions {
    async fn new(mode: GpuExecutionMode) -> Self {
        let batch = fixture();
        let tables = [("t", vec![batch.clone()]), ("e", vec![batch.slice(0, 0)])];
        Self::over(GpuBackend::builder().with_execution_mode(mode), GpuDeviceProfile::new(0), &tables).await
    }

    /// Registers each table as a directory with one Parquet file per batch.
    async fn over(builder: GpuBackendBuilder, profile: GpuDeviceProfile, tables: &[(&str, Vec<RecordBatch>)]) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let device = GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive);
        let backend = builder.with_devices([device]).build().unwrap();
        let gpu = SessionContext::new_with_state(
            backend.install_on(SessionStateBuilder::new_with_default_features()).unwrap().build(),
        );
        let cpu = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
        for (table, files) in tables {
            let path = directory.path().join(table);
            create_dir(&path).unwrap();
            for (file, batch) in files.iter().enumerate() {
                write(&path.join(format!("{file}.parquet")), batch);
            }
            for context in [&gpu, &cpu] {
                context.register_parquet(*table, path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
            }
        }
        Self { _directory: directory, backend, gpu, cpu }
    }

    async fn on_gpu(&self, sql: &str) -> Result<Vec<String>, String> {
        let result = self.backend.sql(&self.gpu, sql).collect().await.map_err(|failure| {
            let rule = failure.algeon_error().and_then(|error| error.fact_value("rule")).unwrap_or_default();
            let blocking = failure
                .algeon_error()
                .and_then(|error| error.client_detail())
                .and_then(|detail| detail.value("blocking_subject"))
                .unwrap_or_default();
            let mut text = format!("{failure} {} {rule} {blocking}", failure.client_message());
            let mut source = failure.source();
            while let Some(error) = source {
                text = format!("{text}\n    {error}");
                source = error.source();
            }
            text
        })?;
        Ok(render(&result.batches))
    }

    async fn on_cpu(&self, sql: &str) -> Result<Vec<String>, DataFusionError> {
        Ok(render(&self.cpu.sql(sql).await?.collect().await?))
    }

    /// Runs every case and reports all the differences at once.
    async fn assert_parity(&self, cases: &[&str]) {
        self.assert_equivalent(&cases.iter().map(|case| (*case, *case)).collect::<Vec<_>>()).await;
    }

    /// Runs the first query of each pair on the GPU and compares it with the
    /// second one on the CPU, for functions DataFusion only estimates.
    async fn assert_equivalent(&self, cases: &[(&str, &str)]) {
        let mut failures = Vec::new();
        for (gpu_case, cpu_case) in cases {
            for table in ["t", "e"] {
                let sql = gpu_case.replace("{t}", table);
                let cpu_sql = cpu_case.replace("{t}", table);
                let expected =
                    self.on_cpu(&cpu_sql).await.unwrap_or_else(|error| panic!("CPU rejects `{cpu_sql}`: {error}"));
                match self.on_gpu(&sql).await {
                    Err(error) => failures.push(format!("{sql}\n  {error}")),
                    Ok(actual) if actual != expected => {
                        let row = actual.iter().zip(&expected).position(|(actual, expected)| actual != expected);
                        failures.push(match row {
                            Some(row) => format!("{sql}\n  row {row}: gpu {} cpu {}", actual[row], expected[row]),
                            None => format!("{sql}\n  gpu {} rows, cpu {} rows", actual.len(), expected.len()),
                        });
                    },
                    Ok(_) => {},
                }
            }
        }
        assert!(failures.is_empty(), "{} of {} runs differ:\n{}", failures.len(), cases.len() * 2, failures.join("\n"));
    }

    /// Runs `sql` on the GPU and returns the execution strategy of each join.
    async fn join_strategies(&self, sql: &str) -> Vec<String> {
        fn collect_strategies(plan: &dyn ExecutionPlan, strategies: &mut Vec<String>) {
            // The metric's total carries no label.
            for metric in plan.metrics().iter().flat_map(|metrics| metrics.iter()) {
                if metric.value().name() == "native_join_strategy_rows" {
                    let labels = metric.labels().iter().filter(|label| label.name() == "execution_strategy");
                    strategies.extend(labels.map(|label| label.value().to_string()));
                }
            }
            for child in plan.children() {
                collect_strategies(child.as_ref(), strategies);
            }
        }
        let plan = self.gpu.sql(sql).await.unwrap().create_physical_plan().await.unwrap();
        collect(Arc::clone(&plan), self.gpu.task_ctx()).await.unwrap();
        let mut strategies = Vec::new();
        collect_strategies(plan.as_ref(), &mut strategies);
        strategies
    }

    /// Whether DataFusion plans the null-aware comparisons of the one join of
    /// `sql` as equality keys, rather than as part of the join condition.
    async fn null_aware_comparison_is_key(&self, sql: &str) -> bool {
        let plan = self.cpu.sql(sql).await.unwrap().create_physical_plan().await.unwrap();
        let plan = displayable(plan.as_ref()).indent(false).to_string();
        let joins = plan.lines().filter(|line| line.contains("JoinExec")).collect::<Vec<_>>();
        assert_eq!(joins.len(), 1, "{sql}: {plan}");
        let is_key = joins[0].contains("NullsEqual: true");
        assert_ne!(is_key, joins[0].contains("DISTINCT FROM"), "{sql}: {plan}");
        is_key
    }

    async fn close(self) {
        self.backend.close_and_wait_async(Duration::from_secs(10)).await.unwrap();
    }
}

/// One line per row, led by the column types.
fn render(batches: &[RecordBatch]) -> Vec<String> {
    let types = batches.first().map(|batch| {
        batch.schema().fields().iter().map(|field| field.data_type().to_string()).collect::<Vec<_>>().join(" ")
    });
    let rows = batches.iter().flat_map(|batch| {
        (0..batch.num_rows()).map(|row| {
            batch
                .columns()
                .iter()
                .map(|column| {
                    if column.is_null(row) {
                        "NULL".to_string()
                    } else {
                        let options = FormatOptions::default().with_null("NULL");
                        format!("{:?}", ArrayFormatter::try_new(column, &options).unwrap().value(row).to_string())
                    }
                })
                .collect::<Vec<_>>()
                .join(" ")
        })
    });
    let rows = rows.collect::<Vec<_>>();
    if rows.is_empty() { rows } else { types.into_iter().chain(rows).collect() }
}

/// Each of these turns the neighbour of the right result into another answer.
/// The device `pow` gives 2047.9999999999998 for `POWER(2, 11)`,
/// 2.9999999999999996 for `POWER(81, 0.25)` and 361.00000000000006 for
/// `POWER(19, 2)`. The product of two rounded reciprocals gives
/// 0.010000000000000002 for `POWER(10, -2)`.
#[tokio::test]
async fn exact_powers_match_datafusion_where_the_query_compares_them() {
    let _serial = super::root_gpu_fixture::lock();
    let batch = RecordBatch::try_from_iter([("n", Arc::new(Int64Array::from_iter_values(0..=1000)) as ArrayRef)]);
    let batch = batch.unwrap();
    let tables = [("t", vec![batch.clone()]), ("e", vec![batch.slice(0, 0)])];
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;
    sessions
        .assert_parity(&[
            "SELECT n, CAST(POWER(2, n) AS BIGINT) AS p FROM {t} WHERE n < 63 ORDER BY n",
            "SELECT n, CAST(POWER(10, n) AS BIGINT) AS p FROM {t} WHERE n < 19 ORDER BY n",
            "SELECT n, CAST(POWER(n, 2) AS BIGINT) AS s, CAST(POWER(n, 3) AS BIGINT) AS c FROM {t} ORDER BY n",
            "SELECT n, FLOOR(POWER(n, 0.5)) AS r, FLOOR(POWER(n * n, 0.5)) AS s FROM {t} ORDER BY n",
            "SELECT n FROM {t} WHERE POWER(n, 2) = 361",
            "SELECT n FROM {t} WHERE POWER(n, 2) = POWER(19, 2)",
            "SELECT count(*) AS c FROM {t} WHERE POWER(n, 2) <> n * n OR POWER(n, 3) <> n * n * n",
            "SELECT CAST(POWER(n, 0.5) AS INT) AS r, count(*) AS c FROM {t} GROUP BY 1 ORDER BY 1",
            "SELECT a.n, b.n AS m FROM {t} a JOIN {t} b ON POWER(a.n, 2) = CAST(b.n AS DOUBLE) ORDER BY 1, 2",
            // The join evaluates these while it matches rows.
            "SELECT a.n, b.n AS m FROM {t} a LEFT JOIN {t} b ON POWER(b.n - a.n, 2) = 361 ORDER BY 1, 2",
            "SELECT a.n, b.n AS m FROM {t} a JOIN {t} b ON a.n % 7 = b.n % 7 AND POWER(b.n - a.n, 3) = 2744 \
             ORDER BY 1, 2",
            // These filter the matched rows.
            "SELECT a.n, b.n AS m FROM {t} a JOIN {t} b ON a.n % 5 = b.n % 5 AND POWER(a.n + b.n, 0.5) = 19 \
             ORDER BY 1, 2",
            "SELECT a.n FROM {t} a WHERE EXISTS (SELECT 1 FROM {t} b \
             WHERE a.n % 5 = b.n % 5 AND POWER(2, b.n - a.n) = 2097152 * 512) ORDER BY 1",
            // Negative exponents, whose results are no `Float64`.
            "SELECT n FROM {t} WHERE n BETWEEN 1 AND 22 AND POWER(10, -n) = 0.01",
            "SELECT n FROM {t} WHERE n > 0 AND POWER(n, -2) = 0.01",
            "SELECT n FROM {t} WHERE n > 0 AND POWER(n, -3) = 0.001",
            "SELECT CEIL(100 * POWER(n, -2)) AS c FROM {t} WHERE n = 10",
            "SELECT n, CEIL(1000 * POWER(10, -n)) AS c FROM {t} WHERE n BETWEEN 1 AND 4 ORDER BY n",
            "SELECT count(*) AS c FROM {t} WHERE n > 0 AND POWER(n, -2) <> 1.0 / (n * n)",
            // Quarters.
            "SELECT n, FLOOR(POWER(n * n * n * n, 0.25)) AS r FROM {t} ORDER BY n",
            "SELECT n FROM {t} WHERE POWER(n * n * n * n, 0.25) = 3",
            "SELECT count(*) AS c FROM {t} WHERE POWER(n * n * n * n, 0.25) = n",
            "SELECT CAST(POWER(n * n, 0.75) AS BIGINT) AS p FROM {t} WHERE n = 361",
        ])
        .await;
    // One operation on exact operands. DataFusion's own `pow` misses the correctly rounded value for some bases.
    for differs in [
        "POWER(n, -3) <> 1.0 / (n * n * n)",
        "POWER(n / 100.0, 2) <> (n / 100.0) * (n / 100.0)",
        "POWER(n / 100.0, 0.5) <> SQRT(n / 100.0)",
        "POWER(n / 100.0, -1) <> 1.0 / (n / 100.0)",
        "POWER(n, 1.5) <> SQRT(n * n * n)",
    ] {
        let sql = format!("SELECT count(*) AS c FROM {{t}} WHERE n > 0 AND {differs}");
        sessions.assert_equivalent(&[(sql.as_str(), "SELECT 0 AS c")]).await;
    }
    for condition in ["POWER(b.n - a.n, 5) = 32", "a.n = b.n AND POWER(2, a.n + b.n) = 64"] {
        let sql = format!("SELECT a.n FROM t a LEFT JOIN t b ON {condition}");
        let error = sessions.on_gpu(&sql).await.expect_err(&sql);
        assert!(error.contains("scalar function power"), "{sql}: {error}");
    }
    sessions.close().await;
}

/// The patterns cover first and global matching, longer and shorter matches,
/// and groups that are nested, repeated or absent from the match.
#[tokio::test]
async fn regexp_replace_matches_datafusion_in_every_native_position() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    let calls = [
        ("a", "x"),
        ("^a(.*)$", r"\1"),
        ("^(a|b)", "x"),
        ("^a|n", "x"),
        ("a*", r"<\0>"),
        ("(?:)", "x"),
        ("$", "x"),
        ("n?$", "x"),
        ("a.*?n", "x"),
        ("a.*n", "x"),
        ("(a|an)", r"<\1>"),
        ("(an|a)(n|)", r"<\2|\1>"),
        ("(a|(n))+", r"<\2|\1>5"),
        ("(p)?(l|e)", r"\2\1\9"),
        (r"(\w)(\W)", r"\\2\\1"),
        (r"\d+", "#"),
        (r"[^a-z\n]+", "_"),
        ("(?s)e.b", "x"),
        (r"\s", "-"),
        ("(?i)APPLE", "pear"),
        ("([日é])", r"\1\1"),
    ]
    .map(|(pattern, replacement)| format!("regexp_replace(s, '{pattern}', '{replacement}')"));
    let new_calls = [
        "regexp_replace(s, '^a', '')",
        "regexp_replace(s, 'a', '')",
        "regexp_replace(s, '(a)', '<$1>$$')",
        "regexp_replace(s, '(?<letter>a)', '$letter-${0}-$${1}')",
        r"regexp_replace(s, '(a)', '$\1')",
        r"regexp_replace(s, '(a)', '\${missing}1')",
        "regexp_replace(s, 'a', 'x', 'g')",
        "regexp_replace(s, 'a', '', 'g')",
        "regexp_replace(s, '([日é])', '${1}${1}$$', 'g')",
        "regexp_replace(s, 'b|a$', '', 'g')",
    ];
    let columns = calls
        .iter()
        .map(String::as_str)
        .chain(new_calls)
        .enumerate()
        .map(|(index, call)| format!("{call} AS r{index}"))
        .collect::<Vec<_>>();
    let mut cases = columns
        .chunks(7)
        .map(|columns| format!("SELECT id, {} FROM {{t}} ORDER BY id", columns.join(", ")))
        .collect::<Vec<_>>();
    cases.extend(calls.iter().step_by(4).map(String::as_str).chain(new_calls).flat_map(|call| {
        [
            format!("SELECT id FROM {{t}} WHERE {call} > 'b' ORDER BY id"),
            format!(
                "SELECT l.id, r.id AS other FROM {{t}} l JOIN {{t}} r \
                 ON l.id = r.id + 1 AND {} IS DISTINCT FROM r.s ORDER BY l.id",
                call.replace("(s,", "(l.s,")
            ),
        ]
    }));
    sessions.assert_parity(&cases.iter().map(String::as_str).collect::<Vec<_>>()).await;
    let sql = "SELECT DISTINCT s, regexp_replace(s, 'a', 'x') AS first_match, regexp_replace(s, 'a', 'x', 'g') AS all_matches, \
               lower(regexp_replace(upper(s), 'A', 'X', 'g')) AS nested \
               FROM t WHERE s IN ('banana', 'aaa') ORDER BY s";
    assert_eq!(
        sessions.on_gpu(sql).await.unwrap()[1..],
        [r#""aaa" "xaa" "xxx" "xxx""#, r#""banana" "bxnana" "bxnxnx" "bxnxnx""#,]
    );

    for (call, rule) in [
        ("regexp_replace(s, '', 'x')", "regexp_replace_pattern_must_not_be_empty"),
        ("regexp_replace(s, 'a*', 'x', 'g')", "regexp_replace_global_pattern_must_consume_text"),
        (r"regexp_replace(s, '\ba', 'x')", "regexp_pattern_must_not_use_line_or_word_boundaries"),
        (r"regexp_replace(s, '(a){2}', '\1')", "regexp_replace_pattern_must_not_capture_in_a_counted_repetition"),
    ] {
        let error = sessions.on_gpu(&format!("SELECT {call} AS r FROM t")).await.unwrap_err();
        assert!(error.contains(rule), "{call}: {error}");
    }
    assert!(sessions.on_gpu("SELECT regexp_replace(s, 'a', 'x', 'gi') AS r FROM t").await.is_err());
    sessions.close().await;
}

/// Every aggregate over the default `RANGE` frame, the `ROWS` frames and the
/// whole partition. `o` has ties and NULLs, so a `RANGE` frame ends past the
/// current row.
#[tokio::test]
async fn window_aggregates_match_datafusion_over_every_native_frame() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    let calls = "sum(v) OVER w AS a, count(v) OVER w AS b, count(*) OVER w AS c, avg(v) OVER w AS d, \
        min(v) OVER w AS e, max(v) OVER w AS f, sum(m) OVER w AS g, avg(m) OVER w AS h, max(m) OVER w AS i, \
        max(d) OVER w AS j, min(ts) OVER w AS k, max(b) OVER w AS l, sum(o) OVER w AS m, avg(o) OVER w AS n";
    let windows = [
        "PARTITION BY k ORDER BY o",
        "PARTITION BY k ORDER BY o DESC NULLS LAST, b",
        "ORDER BY s",
        "PARTITION BY k, b ORDER BY id",
        "PARTITION BY k ORDER BY o RANGE BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
        "PARTITION BY k ORDER BY id ROWS UNBOUNDED PRECEDING",
        "PARTITION BY k ORDER BY id ROWS 6 PRECEDING",
        "ORDER BY id DESC ROWS BETWEEN 2 PRECEDING AND 3 FOLLOWING",
        "PARTITION BY k ORDER BY id ROWS BETWEEN 5 PRECEDING AND 2 PRECEDING",
        "PARTITION BY k ORDER BY id ROWS BETWEEN 1 FOLLOWING AND 4 FOLLOWING",
        "PARTITION BY k ORDER BY id ROWS BETWEEN CURRENT ROW AND CURRENT ROW",
        "PARTITION BY k",
    ];
    let cases = windows.map(|window| format!("SELECT id, {calls} FROM {{t}} WINDOW w AS ({window}) ORDER BY id"));
    sessions.assert_parity(&cases.each_ref().map(String::as_str)).await;
    sessions
        .assert_parity(&[
            "SELECT id, min(s) OVER w AS a, max(s) OVER w AS b FROM {t} WINDOW w AS (PARTITION BY k ORDER BY o) ORDER BY id",
            "SELECT id, min(s) OVER w AS a, max(s) OVER w AS b FROM {t} WINDOW w AS (ORDER BY id ROWS UNBOUNDED PRECEDING) ORDER BY id",
        ])
        .await;
    sessions.close().await;
}

/// A frame without a kept row counts 0 and returns NULL otherwise, and a NULL
/// condition drops the row. The unfiltered `sum(v)` must keep its own argument.
#[tokio::test]
async fn window_aggregate_filters_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    let calls = "sum(v) OVER w AS a, sum(v) FILTER (WHERE b) OVER w AS b, count(*) FILTER (WHERE o > 2) OVER w AS c, \
        count(v) FILTER (WHERE b) OVER w AS d, avg(m) FILTER (WHERE v % 3 = 0) OVER w AS e, \
        min(d) FILTER (WHERE s LIKE 'a%') OVER w AS f, max(ts) FILTER (WHERE b OR o < 0) OVER w AS g, \
        max(b) FILTER (WHERE v > 0) OVER w AS h, sum(o) FILTER (WHERE false) OVER w AS i";
    let windows = [
        "PARTITION BY k",
        "PARTITION BY k ORDER BY o",
        "PARTITION BY k ORDER BY id ROWS UNBOUNDED PRECEDING",
        "ORDER BY id ROWS 6 PRECEDING",
        "PARTITION BY k ORDER BY id DESC ROWS BETWEEN 2 PRECEDING AND 3 FOLLOWING",
    ];
    let cases = windows.map(|window| format!("SELECT id, {calls} FROM {{t}} WINDOW w AS ({window}) ORDER BY id"));
    sessions.assert_parity(&cases.each_ref().map(String::as_str)).await;
    sessions
        .assert_parity(&["SELECT id, median(o) FILTER (WHERE b) OVER w AS a, max(s) FILTER (WHERE v > 0) OVER w AS b \
             FROM {t} WINDOW w AS (PARTITION BY k) ORDER BY id"])
        .await;
    sessions.close().await;
}

/// The cuDF join AST has no `CASE`, so lowering rewrites one that reads both
/// inputs. NULL conditions, NULL results and a missing `ELSE` all occur in the
/// data, and conditions of one `CASE` overlap.
#[tokio::test]
async fn case_in_join_conditions_matches_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    let many_branches = |count: usize| {
        let branch = |index| format!(" WHEN l.o + r.o > {} THEN l.v < r.v + {}", count - index, index % 3);
        format!("CASE{} ELSE l.b END", (0..count).map(branch).collect::<String>())
    };
    let many_constants =
        (0..30).map(|label| format!(" WHEN {label} THEN l.v < r.v + {}", label % 3)).collect::<String>();
    let conditions = [
        // Boolean results.
        "CASE l.k WHEN 0 THEN l.o < r.o WHEN 1 THEN l.o > r.o WHEN 2 THEN l.v < r.v WHEN 3 THEN r.b ELSE l.b END",
        "CASE l.k WHEN 0 THEN l.o < r.o WHEN 1 THEN l.o > r.o WHEN 2 THEN l.v < r.v WHEN 0 THEN r.b WHEN 1 THEN l.b END",
        "CASE WHEN l.o > r.o THEN l.b WHEN l.v < r.v THEN r.b WHEN l.k = r.k THEN l.id > r.id END",
        "CASE WHEN l.o > r.o THEN l.b WHEN l.v < r.v THEN NULL WHEN l.k = r.k THEN false ELSE r.b END",
        "CASE l.f + 0.0 WHEN 0.0 THEN l.o < r.o WHEN -0.0 THEN l.o > r.o WHEN 1.5 THEN r.b ELSE l.v < r.v END",
        "(l.b OR CASE WHEN l.o > r.o THEN CASE l.k WHEN 0 THEN r.b WHEN 1 THEN l.v < r.v WHEN 2 THEN l.v > r.v END \
         WHEN l.v < r.v THEN r.b WHEN l.k = r.k THEN l.id > r.id END) AND l.id > r.id",
        // A `NOT` or a null test tells NULL from false.
        "NOT CASE WHEN l.o > r.o THEN l.b WHEN l.v < r.v THEN r.b WHEN l.k = r.k THEN l.id > r.id ELSE l.o < 3 END",
        "NOT CASE l.k WHEN 0 THEN l.o < r.o WHEN 1 THEN l.o > r.o WHEN 2 THEN l.v < r.v ELSE r.b END",
        "NOT CASE WHEN l.o > r.o THEN l.b WHEN l.v < r.v THEN r.b END",
        "NOT (l.b AND NOT CASE WHEN l.o > r.o THEN NOT CASE WHEN l.v < r.v THEN r.b END WHEN l.v < r.v THEN r.b END)",
        "CASE WHEN l.o > r.o THEN l.b WHEN l.v < r.v THEN r.b END IS NULL",
        "CASE WHEN l.o > r.o THEN l.b WHEN l.v < r.v THEN r.b END IS NOT NULL",
        "(l.b AND CASE WHEN l.o > r.o THEN NULL WHEN l.v < r.v THEN r.b END) IS NULL",
        "l.b = (r.b OR CASE WHEN l.o > r.o THEN NULL WHEN l.v < r.v THEN r.b END)",
        "CASE WHEN l.v < r.v THEN l.b ELSE r.b END IS DISTINCT FROM CASE WHEN l.o > r.o THEN l.b END",
        "CASE WHEN CASE WHEN l.k > r.k THEN l.b ELSE r.b END THEN l.v < r.v ELSE l.o > r.o END",
        // Results of other types under an operator, in either order.
        "l.v < CASE WHEN l.k > r.k THEN r.v ELSE l.id END",
        "CASE WHEN l.k > r.k THEN r.v ELSE l.id END < l.v",
        "l.v > CASE WHEN l.o > r.o THEN r.v WHEN l.v < r.v THEN r.id END",
        "NOT (l.v > CASE WHEN l.o > r.o THEN r.v WHEN l.v < r.v THEN r.id END)",
        "(l.v > CASE WHEN l.o > r.o THEN r.v WHEN l.v < r.v THEN r.id END) IS NULL",
        "CASE WHEN l.o > r.o THEN l.v WHEN l.v < r.v THEN r.v END IS NULL",
        "l.v IS DISTINCT FROM CASE WHEN l.o > r.o THEN r.v END AND l.id > r.id",
        "l.v - CASE WHEN l.k > r.k THEN r.v ELSE 0 END > 5",
        "CASE WHEN l.k > r.k THEN l.v END NOT IN (1, 5, -7)",
        "CASE WHEN l.k > r.k THEN l.v WHEN l.o > r.o THEN r.v END \
         < CASE WHEN l.v > r.v THEN r.o WHEN l.id < r.id THEN l.o END",
        "CASE CASE WHEN l.k > r.k THEN 1 WHEN l.v > r.v THEN 2 END WHEN 1 THEN l.v < r.v WHEN 2 THEN r.b ELSE l.b END",
        "l.s = CASE WHEN l.k > r.k THEN r.s ELSE 'banana' END",
        "CAST(l.m AS DECIMAL(30, 2)) < CASE WHEN l.k > r.k THEN r.m ELSE 0 END",
        "l.f < CASE WHEN l.k > r.k THEN r.o ELSE l.o END",
        "l.d < CASE WHEN l.k > r.k THEN r.d + INTERVAL '1 day' ELSE l.d - INTERVAL '1 month' END",
        "l.d + INTERVAL '1 day' < CASE WHEN l.k > r.k THEN r.d ELSE l.d + INTERVAL '2 day' END",
        "l.tz IS NOT DISTINCT FROM CASE WHEN l.k > r.k THEN r.tz ELSE l.tz END AND l.id >= r.id",
        // Without `CASE`, these are constant or read one input.
        "CASE WHEN l.v > r.v THEN true ELSE true END",
        "CASE WHEN l.v > r.v THEN false END",
        "CASE WHEN l.v > r.v THEN 1 ELSE 2 END = 3",
        "l.v < CASE WHEN l.v > r.v THEN NULL END",
        "CASE WHEN l.b THEN true WHEN r.v > l.v THEN false END",
        "l.v < r.v AND CASE WHEN l.o > r.o THEN true ELSE true END",
        // A NULL label equals nothing.
        "CASE l.v WHEN NULL THEN r.b ELSE r.v > 0 END",
        "CASE l.k WHEN 1 THEN l.b WHEN NULL THEN r.b WHEN 2 THEN l.v > r.v ELSE r.v > 0 END",
        "CASE l.v WHEN NULL THEN r.b END",
        "CASE l.v WHEN NULL THEN r.b ELSE NULL END",
        "NOT CASE l.v WHEN NULL THEN r.b END",
        "l.v < r.v OR CASE l.v WHEN NULL THEN r.b END",
        "(l.v < CASE l.v WHEN NULL THEN r.v END) IS NULL AND l.o < r.o",
        // An operation the AST does not evaluate runs on each result, which
        // reads one input.
        "CASE WHEN l.k > r.k THEN l.d ELSE r.d END + INTERVAL '1 month' > r.d",
        "CASE WHEN l.k > r.k THEN l.ts ELSE r.ts END + INTERVAL '1 hour' > r.ts",
        "(CASE WHEN l.k > r.k THEN l.d WHEN l.v > r.v THEN r.d END + INTERVAL '1 month') IS NULL",
        "CASE WHEN l.k > r.k THEN l.ts ELSE r.ts END - INTERVAL '1 hour' IS DISTINCT FROM r.ts",
        "upper(CASE WHEN l.k > r.k THEN l.s WHEN l.v > r.v THEN r.s ELSE 'Apple' END) LIKE 'A%'",
        "greatest(CASE WHEN l.k > r.k THEN l.v WHEN l.o > 0 THEN r.v END, 5) > 5",
        "(CASE WHEN l.k > r.k THEN l.v ELSE r.v END + 1) % 7 = 3",
        "CASE WHEN l.k > r.k THEN l.m ELSE CASE WHEN l.v > r.v THEN r.m END END * 2 > r.m",
        "(CASE WHEN l.k > r.k THEN l.v ELSE r.v END IN (1, 5, 8, NULL)) IS NOT NULL",
        // The product repeats the `CASE` in the base.
        "POWER(CASE WHEN l.k > r.k THEN l.o ELSE r.o END + r.k, 4) > 10",
        "POWER(CASE WHEN l.k > r.k THEN l.o ELSE r.o END - CASE WHEN l.v > r.v THEN l.k ELSE r.o END, 3) > l.v",
        // Enough branches to exhaust the AST's intermediates when evaluated in
        // the written order.
        &many_branches(30),
        &format!("CASE l.v{many_constants} ELSE l.b END"),
    ];
    let (boolean, compared) = (conditions[0], conditions[16]);
    let mut joins = Vec::new();
    for condition in conditions {
        for (index, (sql, _)) in joins_on(condition).into_iter().enumerate() {
            // Every join shape for two conditions. For the others, a keyless
            // inner, FULL and anti join and a keyed inner, LEFT and anti join.
            if condition == boolean || condition == compared || [0, 3, 5, 6, 7, 11].contains(&index) {
                joins.push(sql);
            }
        }
    }
    sessions.assert_parity(&joins.iter().map(String::as_str).collect::<Vec<_>>()).await;
    for (sql, while_matching) in joins_on(boolean).into_iter().chain(joins_on(compared)) {
        let filters_pairs = sql.contains("ON l.k = r.k") && sql.contains("} l JOIN")
            || sql.contains("WHERE EXISTS") && sql.contains("WHERE l.k = r.k");
        let strategy = if filters_pairs { "bounded_one_shot_equi_join" } else { while_matching };
        let executed = sessions.join_strategies(&sql.replace("{t}", "t")).await;
        assert!(executed.len() == 1 && executed[0].starts_with(strategy), "{sql}: {executed:?}");
    }

    // The error names the expression the join cannot evaluate.
    let too_large = "a join condition that takes more than 4096 operations without `CASE`";
    let summand = |label| format!(" + CASE WHEN l.k > r.k + {label} THEN l.o ELSE r.o END");
    let summands = (0..9).map(summand).collect::<String>();
    for (condition, blocked) in [
        (many_branches(300).as_str(), "does not support expression in `CASE WHEN o + o > 300 THEN"),
        (many_branches(300).as_str(), too_large),
        (&format!("POWER(l.o{summands}, 4) > 10"), too_large),
        ("l.v % CASE WHEN l.k > r.k THEN 3 ELSE 5 END = 1", "`%` over Int64 and Int64"),
        // No single value stands for a call that has another one on each row.
        ("round(CASE WHEN l.k > r.k THEN random() ELSE 0.5e0 END) = 1", "random"),
    ] {
        for (sql, _) in joins_on(condition).into_iter().filter(|(sql, _)| sql.contains(" LEFT JOIN ")) {
            let error = sessions.on_gpu(&sql.replace("{t}", "t")).await.expect_err(condition);
            assert!(error.contains(blocked), "{sql}: {}", &error[..error.len().min(2000)]);
        }
    }
    sessions.close().await;
}

/// A `CASE` that selects the rows an operation can fail on keeps the operation
/// from running there. The AST evaluates every operand on every candidate
/// pair, so such a condition runs only in a join that filters matched pairs.
#[tokio::test]
async fn guarded_operations_in_join_conditions_stay_guarded() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    for (condition, blocked) in [
        ("CASE WHEN r.o <> 0 THEN l.v / r.o > 3 ELSE l.b END", "`/` over Int64 and Int64"),
        ("l.v > CASE WHEN r.o <> 0 THEN l.v / r.o ELSE r.v END", "`/` over Int64 and Int64"),
        ("CASE WHEN l.o <> 0 THEN POWER(l.o, r.k - 3) > 0.3 ELSE l.b END", "power"),
        ("NOT CASE WHEN l.o <> 0 THEN POWER(l.o, r.k - 3) > 0.3 END", "power"),
    ] {
        let joins = joins_on(condition).into_iter().map(|(sql, _)| sql).collect::<Vec<_>>();
        let filters = [&joins[6], &joins[10]];
        sessions.assert_parity(&filters.map(String::as_str)).await;
        for sql in &joins {
            let on_t = sql.replace("{t}", "t");
            if filters.contains(&sql) {
                assert_eq!(sessions.join_strategies(&on_t).await, ["bounded_one_shot_equi_join"], "{sql}");
                continue;
            }
            let error = sessions.on_gpu(&on_t).await.expect_err(sql);
            assert!(error.contains("GPU execution does not support") && error.contains(blocked), "{sql}: {error}");
        }
    }
    // Without the guard the operation fails, so the guard is what the join
    // evaluates first.
    let unguarded = "SELECT l.id FROM t l JOIN t r ON l.k = r.k AND POWER(l.o, r.k - 3) > 0.3";
    sessions.on_gpu(unguarded).await.expect_err(unguarded);
    sessions.close().await;
}

/// A `NOT IN` subquery joins on one column alone, and a subquery used as a value
/// joins on equalities alone. The rejection of any other names what blocks it.
#[tokio::test]
async fn subqueries_that_do_not_run_natively_name_what_blocks_them() {
    let _serial = super::root_gpu_fixture::lock();
    let cases = [
        (
            "l.v NOT IN (SELECT r.v FROM {t} r WHERE r.o < l.o)",
            "NOT IN subquery with the further join condition `o < o`",
        ),
        ("l.v NOT IN (SELECT r.v FROM {t} r WHERE r.k = l.k)", "NOT IN subquery joined on 2 columns"),
        ("(l.v, l.o) NOT IN (SELECT r.v, r.o FROM {t} r)", "NOT IN subquery joined on 2 columns"),
        ("l.b OR l.v NOT IN (SELECT r.v FROM {t} r)", "IN or NOT IN subquery used as a value"),
    ];
    let values = [
        ("l.v IN (SELECT r.v FROM {t} r)", "IN or NOT IN subquery used as a value"),
        ("l.v NOT IN (SELECT r.v FROM {t} r WHERE r.o < l.o)", "IN or NOT IN subquery used as a value"),
        (
            "EXISTS (SELECT 1 FROM {t} r WHERE r.o < 3 AND l.id < r.id)",
            "EXISTS or IN subquery used as a value, with the join condition `id < id`",
        ),
        (
            "EXISTS (SELECT 1 FROM {t} r WHERE r.k = l.k AND r.o < l.o)",
            "EXISTS or IN subquery used as a value, with the join condition `o < o`",
        ),
        (
            "EXISTS (SELECT 1 FROM {t} r WHERE r.o < 3)",
            "EXISTS subquery used as a value that reads no column of the outer query",
        ),
    ];
    let filters = cases.map(|(sql, blocked)| (format!("SELECT l.id FROM {{t}} l WHERE {sql} ORDER BY 1"), blocked));
    let values = values.map(|(sql, blocked)| (format!("SELECT l.id, {sql} AS m FROM {{t}} l ORDER BY 1"), blocked));
    let cases = filters.into_iter().chain(values).collect::<Vec<_>>();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    for (sql, blocked) in &cases {
        let error = sessions.on_gpu(&sql.replace("{t}", "t")).await.expect_err(sql);
        assert!(error.contains(blocked), "{sql}: {error}");
    }
    sessions.close().await;
    let sessions = Sessions::new(GpuExecutionMode::NativePreferred).await;
    sessions.assert_parity(&cases.iter().map(|(sql, _)| sql.as_str()).collect::<Vec<_>>()).await;
    sessions.close().await;
}

/// Join shapes for a condition over `l` and `r`, with the prefix of the
/// execution strategies that evaluate it while matching. The first group has
/// no equality key.
fn joins_on(condition: &str) -> Vec<(String, &'static str)> {
    let right = "(SELECT * FROM {t} WHERE id < 40) r";
    let mut joins = Vec::new();
    for (key, strategy) in [("", "bounded_keyless_conditional_"), ("l.k = r.k AND ", "bounded_mixed_")] {
        for kind in ["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"] {
            joins.push((
                format!("SELECT l.id, r.id AS rid FROM {{t}} l {kind} {right} ON {key}({condition}) ORDER BY 1, 2"),
                strategy,
            ));
        }
        for exists in ["EXISTS", "NOT EXISTS"] {
            joins.push((
                format!(
                    "SELECT l.id FROM {{t}} l WHERE {exists} (SELECT 1 FROM {right} WHERE {key}({condition})) ORDER BY 1"
                ),
                strategy,
            ));
        }
    }
    joins
}

/// Two equality keys of a join can read the same column of one input.
#[tokio::test]
async fn joins_with_a_repeated_key_column_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let mut joins = Vec::new();
    for keys in [
        "l.k = r.k AND l.o = r.k",
        "l.k = r.k AND l.k = r.o",
        "l.k = r.k AND l.o = r.k AND l.v = r.k",
        "l.k = r.k AND l.k = r.o AND l.k = r.v",
        "l.k = r.k AND l.o = r.k AND l.k = r.o",
    ] {
        for condition in [keys.to_string(), format!("{keys} AND (l.id < r.id OR l.b)")] {
            // Either input can be the smaller one, on which a join builds.
            for (left, right) in
                [("{t}", "(SELECT * FROM {t} WHERE id < 40)"), ("(SELECT * FROM {t} WHERE id < 40)", "{t}")]
            {
                for kind in ["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"] {
                    joins.push(format!(
                        "SELECT l.id, r.id AS rid FROM {left} l {kind} {right} r ON {condition} ORDER BY 1, 2"
                    ));
                }
                for (kept, other) in [("l", "r"), ("r", "l")] {
                    let (from, probed) = if kept == "l" { (left, right) } else { (right, left) };
                    for exists in ["EXISTS", "NOT EXISTS"] {
                        joins.push(format!(
                            "SELECT {kept}.id FROM {from} {kept} \
                             WHERE {exists} (SELECT 1 FROM {probed} {other} WHERE {condition}) ORDER BY 1"
                        ));
                    }
                }
            }
        }
    }
    let joins = joins.iter().map(String::as_str).collect::<Vec<_>>();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions.assert_parity(&joins).await;
    sessions.close().await;

    // The same rows as builds too large for one hash table. An aggregate reads
    // the join one piece of its probe input at a time, one file here.
    let sums = joins.iter().filter(|sql| sql.contains(" AS rid ")).map(|sql| {
        let (_, join) = sql.split_once(" FROM ").unwrap();
        format!("SELECT count(*), sum(l.id), sum(r.id) FROM {}", join.replace(" ORDER BY 1, 2", ""))
    });
    let sums = sums.collect::<Vec<_>>();
    let one_file_per_chunk = SourceChunking { max_row_groups_per_chunk: NonZeroUsize::MIN, ..Default::default() };
    let partitioned = NativeExecutionConfig::new(one_file_per_chunk).with_keyed_hash_join_strategy_options(
        KeyedHashJoinStrategyOptions::default()
            .with_small_reusable_hash_build_row_threshold(0)
            .with_small_reusable_hash_build_bytes_threshold(0)
            .with_large_keyed_hash_build_row_threshold(1),
    );
    let builder = GpuBackend::builder()
        .with_execution_mode(GpuExecutionMode::NativeRequired)
        .with_native_execution_config(partitioned);
    let batch = fixture();
    let files = (0..4).map(|file| batch.slice(file * ROWS / 4, ROWS / 4)).collect();
    let tables = [("t", files), ("e", vec![batch.slice(0, 0)])];
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;
    sessions.assert_parity(&joins.iter().copied().chain(sums.iter().map(String::as_str)).collect::<Vec<_>>()).await;
    for kind in ["JOIN", "LEFT JOIN", "FULL JOIN"] {
        let sql = format!("SELECT l.id, r.id AS rid FROM t l {kind} t r ON l.k = r.k AND l.o = r.k");
        let executed = sessions.join_strategies(&sql).await;
        assert_eq!(executed, ["bounded_partitioned_hash_equi_join"], "{sql}");
    }
    sessions.close().await;
}

/// A build above the default thresholds (one million rows and 64 MiB) is
/// partitioned, and a left join first measures whether its keys are distinct.
#[tokio::test]
async fn large_joins_with_a_repeated_key_column_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let table = |rows: i64| {
        let column = |value: fn(i64) -> i64| {
            Arc::new((0..rows).map(|row| (row % 9 != 0).then(|| value(row))).collect::<Int64Array>()) as ArrayRef
        };
        RecordBatch::try_from_iter([
            ("k", column(|row| row % 700_000)),
            ("k2", column(|row| if row % 5 == 0 { row % 13 } else { row % 700_000 })),
            ("a", column(|row| row)),
            ("b", column(|row| row * 7 % 1_009)),
            ("c", column(|row| -row)),
            ("d", column(|row| row * 31 % 65_537)),
            ("e", column(|row| row / 3)),
            ("f", column(|row| row ^ 0x5555)),
        ])
        .unwrap()
    };
    let tables = [("small", vec![table(1_200_000)]), ("large", vec![table(1_300_000)])];
    let chunking = SourceChunking { max_source_chunk_bytes: NonZeroU64::new(16 << 20).unwrap(), ..Default::default() };
    let builder = GpuBackend::builder()
        .with_execution_mode(GpuExecutionMode::NativeRequired)
        .with_native_execution_config(NativeExecutionConfig::new(chunking));
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;
    let sums = ["l", "r"]
        .map(|side| ["a", "b", "c", "d", "e", "f"].map(|column| format!("sum({side}.{column})")).join(", "))
        .join(", ");
    let mut cases = Vec::new();
    for keys in ["l.k = r.k AND l.k2 = r.k", "l.k = r.k AND l.k = r.k2"] {
        for kind in ["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"] {
            for (left, right) in [("large", "small"), ("small", "large")] {
                cases.push(format!("SELECT count(*), {sums} FROM {left} l {kind} {right} r ON {keys}"));
            }
        }
    }
    for sql in &cases {
        assert_eq!(sessions.on_gpu(sql).await.unwrap(), sessions.on_cpu(sql).await.unwrap(), "{sql}");
        let executed = sessions.join_strategies(sql).await;
        assert_eq!(executed, ["bounded_partitioned_hash_equi_join"], "{sql}");
    }
    sessions.close().await;
}

/// DataFusion replaces a join whose condition is never true. An outer join
/// becomes a projection, `l.id, NULL AS id` here, and an inner join an empty
/// relation. Both have two columns of one name.
#[tokio::test]
async fn joins_with_a_condition_that_is_never_true_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let mut joins = Vec::new();
    for (kind, removed) in [("LEFT", "r"), ("RIGHT", "l"), ("INNER", "l")] {
        for never in ["false", "NULL", &format!("{removed}.v NOT IN (1, NULL)")] {
            let join = format!("FROM {{t}} l {kind} JOIN {{t}} r ON l.k = r.k AND {never}");
            joins.extend([
                format!("SELECT l.id, r.id {join} ORDER BY l.id, r.id"),
                format!("SELECT l.id, r.id AS other {} ORDER BY 1, 2", join.replace("{t} r", "(SELECT * FROM {t}) r")),
                format!("SELECT r.v, l.v, l.id, r.id {join} WHERE coalesce(l.o, r.o) > 0 ORDER BY 3, 4"),
                format!("SELECT sum(l.id), sum(r.id) {join}"),
                format!("SELECT sum(l.id), count(*) {join}"),
                format!("SELECT count(r.v), count(*) {join}"),
                format!("SELECT l.k, r.k, count(*), max(l.v), max(r.v) {join} GROUP BY l.k, r.k ORDER BY 1, 2"),
            ]);
        }
    }
    let joins = joins.iter().map(String::as_str).collect::<Vec<_>>();
    for mode in [GpuExecutionMode::NativeRequired, GpuExecutionMode::NativePreferred] {
        let sessions = Sessions::new(mode).await;
        sessions.assert_parity(&joins).await;
        let result = sessions.backend.sql(&sessions.gpu, "SELECT l.id, r.id FROM t l LEFT JOIN t r ON false").collect();
        let batches = result.await.unwrap().batches;
        assert!(batches[0].schema().fields().iter().all(|field| field.name() == "id"), "{:?}", batches[0].schema());
        sessions.close().await;
    }
}

/// `IS [NOT] DISTINCT FROM` over both inputs runs in the cuDF join AST. The
/// operands are NULL on one side, both sides or neither.
#[tokio::test]
async fn null_aware_comparisons_in_join_conditions_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    // DataFusion turns a top-level `IS NOT DISTINCT FROM` of a keyless join
    // into a key, so each condition has a part that keeps it in the residual.
    let conditions = [
        "l.v IS DISTINCT FROM r.v",
        "l.o IS NOT DISTINCT FROM r.v OR l.id = r.id",
        "(l.s IS NOT DISTINCT FROM r.s OR l.v < r.v) AND l.b IS DISTINCT FROM r.b",
        "l.ts IS NOT DISTINCT FROM r.ts OR (l.tz IS DISTINCT FROM r.tz AND l.id < r.id)",
        "NOT (l.m IS DISTINCT FROM r.m) OR l.o = r.o",
        "l.d IS NOT DISTINCT FROM r.d + INTERVAL '1 day' OR l.d - INTERVAL '1 month' IS NOT DISTINCT FROM r.d",
        "(l.v IS DISTINCT FROM r.v) = l.b",
        "(l.v = r.v) IS UNKNOWN",
        "(l.v = r.v) IS NOT UNKNOWN AND l.o + r.o IS DISTINCT FROM NULL",
        "l.v IS DISTINCT FROM r.v AND l.d < r.d + INTERVAL '1 day'",
        "l.v IS DISTINCT FROM r.v AND l.d - INTERVAL '3 day' < r.d + INTERVAL '1 month'",
        "l.v IS DISTINCT FROM r.v AND l.ts < r.ts + INTERVAL '1 hour'",
        "l.m * 2 IS DISTINCT FROM r.m AND l.m + 1 > r.m",
        "l.i8 + l.i8 IS DISTINCT FROM r.i8 * r.i8 AND l.u16 & l.u16 > r.u16",
        "(l.o < r.o) IS NOT DISTINCT FROM (l.v < r.v)",
        "CASE WHEN l.b IS NOT DISTINCT FROM r.b THEN l.o < r.o ELSE l.s IS NOT DISTINCT FROM r.s END",
    ];
    let joins = conditions.into_iter().flat_map(joins_on).collect::<Vec<_>>();
    sessions.assert_parity(&joins.iter().map(|(sql, _)| sql.as_str()).collect::<Vec<_>>()).await;
    // A keyed join that can filter its matched pairs evaluates `CASE` there.
    for (sql, strategy) in joins.iter().filter(|(sql, _)| !sql.contains("CASE")) {
        let executed = sessions.join_strategies(&sql.replace("{t}", "t")).await;
        assert!(executed.len() == 1 && executed[0].starts_with(*strategy), "{sql}: {executed:?}");
    }

    // The two predicates split every pair between them, so neither is NULL.
    for value in ["v", "f"] {
        let distinct = format!("l.{value} IS DISTINCT FROM r.{value}");
        let equal = format!("l.{value} IS NOT DISTINCT FROM r.{value}");
        let mut kept = 0;
        for condition in [&distinct, &format!("({equal} OR l.id < 0)")] {
            let sql = format!("SELECT l.id, r.id AS rid FROM t l JOIN t r ON {condition}");
            kept += sessions.on_gpu(&sql).await.unwrap().len() - 1;
        }
        assert_eq!(kept, ROWS * ROWS, "{value}");
        let both = format!("SELECT l.id FROM t l JOIN t r ON ({distinct}) = ({equal})");
        assert!(sessions.on_gpu(&both).await.unwrap().is_empty(), "{value}");
    }
    sessions.close().await;
}

/// Every `NaN` is one value for `IS [NOT] DISTINCT FROM`, whether DataFusion
/// plans the comparison as an equality key or evaluates it as an expression.
/// DataFusion compares the bits of a `NaN`, and the data has one bit pattern.
#[tokio::test]
async fn null_aware_comparisons_over_nan_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let batch = fixture_with_floats(&[f64::NAN, -0.0, 2.5, 0.0, f64::NAN, -2.25, 3.0]);
    let one_nan = pair_table(&[(1, f64::NAN)]);
    let tables = [("t", vec![batch.clone()]), ("e", vec![batch.slice(0, 0)]), ("one", vec![one_nan])];
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;

    // A conjunct that is true for the pair does not change whether it matches.
    let pairs = |condition: &str| format!("SELECT l.k, r.k AS rk FROM one l JOIN one r ON {condition}");
    let key = pairs("l.x IS NOT DISTINCT FROM r.x");
    let condition = pairs("l.k = r.k AND l.x IS NOT DISTINCT FROM r.x");
    for (sql, is_key) in [(&key, true), (&condition, false)] {
        assert_eq!(sessions.null_aware_comparison_is_key(sql).await, is_key, "{sql}");
        assert_eq!(sessions.on_gpu(sql).await.unwrap(), ["Int32 Int32", r#""1" "1""#], "{sql}");
    }
    // `=` between the inputs is a key as well.
    let equality = pairs("l.x = r.x");
    assert_eq!(sessions.on_gpu(&equality).await.unwrap(), ["Int32 Int32", r#""1" "1""#]);

    // DataFusion makes a top-level `IS NOT DISTINCT FROM` a key of a join
    // without an `=` between its inputs. The others are always conditions.
    let real = ["CAST(l.f AS REAL)", "CAST(r.f AS REAL)"];
    let equalities = [
        "l.f IS NOT DISTINCT FROM r.f".to_string(),
        "l.f IS NOT DISTINCT FROM r.f AND l.v < r.v".to_string(),
        "l.f IS NOT DISTINCT FROM r.f AND l.o IS NOT DISTINCT FROM r.o".to_string(),
        format!("{} IS NOT DISTINCT FROM {}", real[0], real[1]),
        "l.v IS NOT DISTINCT FROM r.f".to_string(),
    ];
    let conditions = [
        "l.f IS DISTINCT FROM r.f".to_string(),
        "l.f IS NOT DISTINCT FROM r.f OR l.id = r.id".to_string(),
        format!("{} IS DISTINCT FROM {}", real[0], real[1]),
        format!("{} IS DISTINCT FROM r.f", real[0]),
        "l.f + r.f IS DISTINCT FROM r.f".to_string(),
        "l.f + r.f IS DISTINCT FROM CAST('NaN' AS DOUBLE)".to_string(),
        "CAST('NaN' AS DOUBLE) IS NOT DISTINCT FROM l.f + r.f".to_string(),
        "l.f + r.f IS DISTINCT FROM 2.5e0".to_string(),
        "2.5e0 IS NOT DISTINCT FROM l.f + r.f".to_string(),
        "(l.f IS DISTINCT FROM r.f) = l.b".to_string(),
        "l.f IS DISTINCT FROM CASE WHEN l.k > r.k THEN r.f ELSE l.f END".to_string(),
        "r.f IS NOT DISTINCT FROM CASE WHEN l.k > r.k THEN r.f ELSE l.f END".to_string(),
        "CASE WHEN l.f IS NOT DISTINCT FROM r.f THEN l.o < r.o ELSE l.v < r.v END".to_string(),
    ];
    let mut cases = vec![key, condition, equality];
    for (comparisons, become_keys) in [(&equalities[..], true), (&conditions[..], false)] {
        for (sql, strategy) in comparisons.iter().flat_map(|comparison| joins_on(comparison)) {
            let is_key = become_keys && strategy.starts_with("bounded_keyless_");
            let on_t = sql.replace("{t}", "t");
            assert_eq!(sessions.null_aware_comparison_is_key(&on_t).await, is_key, "{sql}");
            // A keyed join that can filter its matched pairs evaluates `CASE` there.
            if !is_key && !sql.contains("CASE") {
                let executed = sessions.join_strategies(&on_t).await;
                assert!(executed.len() == 1 && executed[0].starts_with(strategy), "{sql}: {executed:?}");
            }
            cases.push(sql);
        }
    }
    for shape in [
        "SELECT l.id, r.id AS rid FROM {t} l, {t} r WHERE r.id < 40 AND CONDITION ORDER BY 1, 2",
        "SELECT l.id FROM {t} l WHERE l.id < 9 OR EXISTS (SELECT 1 FROM {t} r WHERE r.id < 40 AND CONDITION) ORDER BY 1",
        "SELECT l.id, EXISTS (SELECT 1 FROM {t} r WHERE r.id < 40 AND CONDITION) AS m FROM {t} l ORDER BY 1",
        "SELECT count(*) FROM {t} l WHERE EXISTS (SELECT 1 FROM {t} r WHERE r.id < 40 AND CONDITION)",
        "SELECT count(*) FROM (SELECT DISTINCT l.f FROM {t} l JOIN {t} r ON CONDITION) s",
        "SELECT count(*) FROM {t} l LEFT ANTI JOIN {t} r ON CONDITION",
    ] {
        let sql = shape.replace("CONDITION", "l.f IS NOT DISTINCT FROM r.f");
        assert!(sessions.null_aware_comparison_is_key(&sql.replace("{t}", "t")).await, "{sql}");
        cases.push(sql);
    }
    // DataFusion computes some comparisons of one input before the join.
    let one_input = "l.f IS DISTINCT FROM CAST('NaN' AS DOUBLE) OR r.f IS NOT DISTINCT FROM l.f + r.f \
        OR r.f IS NOT DISTINCT FROM 2.5e0";
    cases.extend(joins_on(one_input).into_iter().map(|(sql, _)| sql));
    // Set operations compare rows by keys. A column whose type differs between
    // the two inputs is cast in one of them.
    cases.extend(
        [
            "SELECT f FROM {t} INTERSECT SELECT f FROM {t} WHERE id < 40",
            "SELECT f FROM {t} EXCEPT SELECT f FROM {t} WHERE id < 40",
            "SELECT f FROM {t} INTERSECT ALL SELECT f FROM {t} WHERE id < 40",
            "SELECT f FROM {t} EXCEPT ALL SELECT f FROM {t} WHERE id < 40",
            "SELECT f FROM {t} EXCEPT ALL SELECT CAST(f AS REAL) FROM {t} WHERE id < 40",
            "SELECT f FROM {t} INTERSECT ALL SELECT CAST(f AS REAL) FROM {t} WHERE id < 40",
            "SELECT o, f FROM {t} INTERSECT SELECT v, f FROM {t}",
            "SELECT o, f FROM {t} EXCEPT ALL SELECT v, f FROM {t}",
            "SELECT f, o FROM {t} EXCEPT SELECT f, 1 FROM {t}",
            "SELECT f, s FROM {t} INTERSECT SELECT f, 'aaa' FROM {t}",
        ]
        .map(|sql| format!("SELECT count(*) FROM ({sql}) s")),
    );
    let mut filters = Vec::new();
    for operands in [
        ["f", "CASE WHEN o > 2 THEN f ELSE 2.5e0 END"],
        ["f", "CAST('NaN' AS DOUBLE)"],
        ["CAST('NaN' AS DOUBLE)", "f"],
        ["f", "0.0e0"],
        ["f", "CAST(v AS DOUBLE)"],
        ["CAST(f AS REAL)", "CASE WHEN o > 2 THEN CAST(f AS REAL) ELSE CAST(2.5 AS REAL) END"],
        ["CAST(f AS REAL)", "CAST('NaN' AS REAL)"],
    ] {
        for operator in ["IS DISTINCT FROM", "IS NOT DISTINCT FROM"] {
            let comparison = operands.join(&format!(" {operator} "));
            cases.extend([
                format!("SELECT id, {comparison} AS a, NOT ({comparison}) OR b AS b FROM {{t}} ORDER BY id"),
                format!("SELECT id FROM {{t}} WHERE o > 1 AND ({comparison} OR v > 3) ORDER BY id"),
                format!("SELECT id, CASE WHEN {comparison} THEN o ELSE v END AS a FROM {{t}} ORDER BY id"),
                format!(
                    "SELECT k, count(*) FILTER (WHERE {comparison}) AS a, sum(v) FILTER (WHERE {comparison}) AS b \
                     FROM {{t}} GROUP BY k ORDER BY k"
                ),
                format!("SELECT count(*) FILTER (WHERE {comparison}) AS a FROM {{t}}"),
            ]);
            // Parquet statistics leave NaN out, and DataFusion skips a file for
            // `f IS NOT DISTINCT FROM 'NaN'` although it holds matching rows.
            // It cannot skip one for a `CASE`.
            filters.push((
                format!("SELECT id FROM {{t}} WHERE {comparison} ORDER BY id"),
                format!("SELECT id FROM {{t}} WHERE CASE WHEN {comparison} THEN true ELSE false END ORDER BY id"),
            ));
        }
    }

    sessions.assert_parity(&cases.iter().map(String::as_str).collect::<Vec<_>>()).await;
    sessions
        .assert_equivalent(&filters.iter().map(|(gpu, cpu)| (gpu.as_str(), cpu.as_str())).collect::<Vec<_>>())
        .await;
    sessions.close().await;
}

/// The bits of a `NaN` do not matter on the GPU. DataFusion compares them, in a
/// key as in any other position.
#[tokio::test]
async fn null_aware_comparisons_ignore_the_bits_of_nan_and_datafusion_does_not() {
    let _serial = super::root_gpu_fixture::lock();
    let other_nan = f64::from_bits(0xfff8_0100_0000_0000);
    let tables = [
        ("a", vec![pair_table(&[(1, f64::NAN), (2, f64::NAN)])]),
        ("b", vec![pair_table(&[(1, f64::NAN), (2, other_nan)])]),
    ];
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;
    let joined = |condition: &str| format!("SELECT l.k, r.k AS rk FROM a l JOIN b r ON {condition} ORDER BY 1, 2");
    for (sql, is_key, on_gpu, on_datafusion) in [
        (joined("l.x IS NOT DISTINCT FROM r.x"), true, &[(1, 1), (1, 2), (2, 1), (2, 2)][..], &[(1, 1), (2, 1)][..]),
        (joined("l.k = r.k AND l.x IS NOT DISTINCT FROM r.x"), false, &[(1, 1), (2, 2)], &[(1, 1)]),
        (joined("l.k = r.k AND l.x IS DISTINCT FROM r.x"), false, &[], &[(2, 2)]),
        (
            "SELECT l.k, coalesce(r.k, CAST(0 AS INT)) AS rk FROM a l \
             LEFT JOIN b r ON l.k = r.k AND l.x IS DISTINCT FROM r.x ORDER BY 1, 2"
                .to_string(),
            false,
            &[(1, 0), (2, 0)],
            &[(1, 0), (2, 2)],
        ),
    ] {
        let rows = |pairs: &[(i32, i32)]| {
            let types = (!pairs.is_empty()).then(|| "Int32 Int32".to_string());
            types.into_iter().chain(pairs.iter().map(|(l, r)| format!(r#""{l}" "{r}""#))).collect::<Vec<_>>()
        };
        assert_eq!(sessions.null_aware_comparison_is_key(&sql).await, is_key, "{sql}");
        assert_eq!(sessions.on_gpu(&sql).await.unwrap(), rows(on_gpu), "{sql}");
        assert_eq!(sessions.on_cpu(&sql).await.unwrap(), rows(on_datafusion), "{sql}");
    }
    // `NULLIF` compares with `=`, under which a native `NaN` equals nothing.
    let projected = "SELECT k, x IS NOT DISTINCT FROM CAST('NaN' AS DOUBLE) AS same, \
        NULLIF(x, CAST('NaN' AS DOUBLE)) IS NULL AS nullified FROM b ORDER BY k";
    assert_eq!(
        sessions.on_gpu(projected).await.unwrap(),
        ["Int32 Boolean Boolean", r#""1" "true" "false""#, r#""2" "true" "false""#]
    );
    assert_eq!(
        sessions.on_cpu(projected).await.unwrap(),
        ["Int32 Boolean Boolean", r#""1" "true" "true""#, r#""2" "false" "false""#]
    );
    sessions.close().await;
}

#[tokio::test]
async fn floating_point_null_aware_comparisons_in_joins_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let batch = fixture_with_floats(&[-0.0, 0.0, 2.5, f64::INFINITY, -2.25, 0.0, -0.0, 3.0]);
    let prices = |rows: &[(i32, Option<&str>, Option<f64>)]| {
        let columns: [(&str, ArrayRef); 3] = [
            ("sku", Arc::new(rows.iter().map(|row| Some(row.0)).collect::<Int32Array>())),
            ("region", Arc::new(rows.iter().map(|row| row.1).collect::<StringArray>())),
            ("price", Arc::new(rows.iter().map(|row| row.2).collect::<Float64Array>())),
        ];
        RecordBatch::try_from_iter_with_nullable(columns.map(|(name, column)| (name, column, true))).unwrap()
    };
    let new =
        prices(&[(1, None, Some(9.5)), (2, None, None), (3, None, Some(0.0)), (4, None, None), (5, None, Some(7.0))]);
    let old = prices(&[
        (1, Some("east"), Some(9.5)),
        (1, Some("north"), Some(9.0)),
        (1, Some("west"), None),
        (2, Some("east"), None),
        (2, Some("north"), Some(4.0)),
        (3, Some("east"), Some(-0.0)),
        (4, Some("east"), None),
    ]);
    let tables = [
        ("t", vec![batch.clone()]),
        ("e", vec![batch.slice(0, 0)]),
        ("price_list_new", vec![new.project(&[0, 2]).unwrap()]),
        ("price_list_old", vec![old]),
    ];
    let mut joins = [
        "l.f IS DISTINCT FROM r.f",
        "l.f IS NOT DISTINCT FROM r.f",
        "l.f IS NOT DISTINCT FROM r.f AND l.s IS DISTINCT FROM r.s",
        "l.v IS DISTINCT FROM r.v AND l.f IS DISTINCT FROM r.f AND l.f < r.f + 4",
        "CAST(l.f AS REAL) IS DISTINCT FROM CAST(r.f AS REAL) OR l.id = r.id",
        "CAST(l.f AS REAL) IS NOT DISTINCT FROM r.f",
        "l.o IS NOT DISTINCT FROM r.f OR l.f IS NOT DISTINCT FROM r.v",
        "(l.f IS DISTINCT FROM r.f) = l.b",
        "l.f IS DISTINCT FROM CASE WHEN l.k > r.k THEN r.f ELSE l.f END",
        // A division tells the two zeros apart and the comparison does not.
        "l.f IS NOT DISTINCT FROM r.f AND l.v <> 0 AND l.v / r.f > 0",
        "l.f IS DISTINCT FROM r.f AND l.v <> 0 AND l.v / r.f < 0",
    ]
    .into_iter()
    .flat_map(joins_on)
    .map(|(sql, _)| sql)
    .collect::<Vec<_>>();
    joins.push(
        "SELECT n.sku, n.price AS new_price, o.region AS changed_region, o.price AS old_price FROM price_list_new n \
         LEFT JOIN price_list_old o ON o.sku = n.sku AND o.price IS DISTINCT FROM n.price ORDER BY n.sku, o.region"
            .to_string(),
    );
    let joins = joins.iter().map(String::as_str).collect::<Vec<_>>();
    for mode in [GpuExecutionMode::NativeRequired, GpuExecutionMode::NativePreferred] {
        let builder = GpuBackend::builder().with_execution_mode(mode);
        let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;
        sessions.assert_parity(&joins).await;
        sessions.close().await;
    }
}

/// The cuDF join AST refuses one part of each condition, whatever stands beside
/// it. A keyed inner join, and a keyed `EXISTS` that builds its right side, then
/// filter the pairs their keys match. Any other join does not run on the GPU,
/// and is refused before it reads a row.
#[tokio::test]
async fn join_conditions_the_ast_refuses_filter_matched_pairs_or_fall_back() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    let mut on_either = Vec::new();
    for (condition, blocked) in [
        ("l.m + r.m > 0", "`+` over Decimal128(12, 2) and Decimal128(12, 2)"),
        ("l.v IS DISTINCT FROM r.v AND l.m + r.m > 0", "`+` over Decimal128(12, 2) and Decimal128(12, 2)"),
        ("l.m * r.m IS DISTINCT FROM r.m OR l.id < r.id", "`*` over Decimal128(12, 2) and Decimal128(12, 2)"),
        ("l.i8 + r.i8 IS NOT DISTINCT FROM r.i8 OR l.v < r.v", "`+` over Int8 and Int8"),
        ("l.i8 * r.i8 > r.i8", "`*` over Int8 and Int8"),
        ("l.v IS DISTINCT FROM r.v AND CAST(l.i8 + r.i8 AS BIGINT) > 100", "`+` over Int8 and Int8"),
        ("l.u16 - r.u16 IS DISTINCT FROM l.u16", "`-` over UInt16 and UInt16"),
        ("l.b = (l.v < r.v OR NULL)", "NULL"),
        ("l.v IS DISTINCT FROM r.v AND CAST(l.v AS DOUBLE) % (r.o + 10.5e0) < 1", "`%` over Float64 and Float64"),
        ("(l.v + r.v IN (1, 2, 3, 4, 5, NULL)) IS NULL", "expression in `v + v IN (1, 2, 3, 4, 5, NULL)`"),
        ("l.v + r.v NOT IN (1, 5, NULL) OR l.o > r.o", "`v + v NOT IN (1, 5, NULL)`"),
        ("l.s || r.s LIKE '%a%'", "expression in `s || s LIKE %a%`"),
        ("upper(l.s || r.s) > 'B'", "scalar function upper"),
        ("trim(l.s || r.s) <> l.s", "scalar function"),
        ("substr(l.s || r.s, 2, 3) > 'b'", "scalar function substr"),
        ("character_length(l.s || r.s) > 9", "scalar function character_length"),
        ("-(l.v + r.v) > 3", "expression in `(- v + v)`"),
        ("(l.v + r.v) >> 2 > 5", "`>>` over Int64 and Int64"),
        ("nullif(l.v, r.v) > 3", "scalar function nullif"),
        ("greatest(l.v, r.v) > 3", "scalar function greatest"),
        ("date_trunc('month', least(l.ts, r.ts)) < l.ts", "scalar function"),
        ("extract(hour FROM greatest(l.ts, r.ts)) > 3", "scalar function"),
        ("TRY_CAST(CAST(l.v + r.v AS VARCHAR) AS BIGINT) > 3", "expression in `TRY_CAST("),
    ] {
        let joins = joins_on(condition).into_iter().map(|(sql, _)| sql).collect::<Vec<_>>();
        let filters = [&joins[6], &joins[10]];
        sessions.assert_parity(&filters.map(String::as_str)).await;
        for sql in &joins {
            let on_t = sql.replace("{t}", "t");
            if filters.contains(&sql) {
                assert_eq!(sessions.join_strategies(&on_t).await, ["bounded_one_shot_equi_join"], "{sql}");
                continue;
            }
            let error = sessions.on_gpu(&on_t).await.expect_err(sql);
            assert!(error.contains("GPU execution does not support") && error.contains(blocked), "{sql}: {error}");
        }
        on_either.extend(joins);
    }

    // libcudf offsets a date by whole days only.
    let condition = "l.d + INTERVAL '36 hours' IS NOT DISTINCT FROM r.d";
    let on_pairs = |condition: &str| {
        format!("SELECT l.id, r.id AS rid FROM {{t}} l JOIN {{t}} r ON l.k = r.k AND {condition} ORDER BY 1, 2")
    };
    for (sql, blocked) in [
        (on_pairs(condition), "`+` over Date32 and Interval(MonthDayNano)"),
        ("SELECT id, d - INTERVAL '36 hours' AS x FROM {t} ORDER BY id".to_string(), "`-` over Date32"),
        // No filter evaluates these either.
        (on_pairs("l.d - r.d > r.d - l.d"), "`-` over Date32 and Date32 in `d - d`"),
        ("SELECT id, d - DATE '2001-02-03' AS x FROM {t} ORDER BY id".to_string(), "`-` over Date32 and Date32"),
    ] {
        let error = sessions.on_gpu(&sql.replace("{t}", "t")).await.expect_err(&sql);
        assert!(error.contains("GPU execution does not support") && error.contains(blocked), "{sql}: {error}");
        on_either.push(sql);
    }
    sessions.close().await;

    let sessions = Sessions::new(GpuExecutionMode::NativePreferred).await;
    sessions.assert_parity(&on_either.iter().map(String::as_str).collect::<Vec<_>>()).await;
    sessions.close().await;
}

/// cuDF evaluates the condition of a keyed semi or anti join on one row of each
/// set of right rows that compare equal, and `-0.0` compares equal to `0.0`. A
/// division tells them apart.
#[tokio::test]
async fn joins_that_divide_by_signed_zeros_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    // Every key has both zeros, in either order. NaN is left out, because it
    // does not compare as in DataFusion.
    let batch = fixture_with_floats(&[-0.0, 0.0, 2.5, f64::INFINITY, -2.25, 0.0, -0.0]);
    let tables = [("t", vec![batch.clone()]), ("e", vec![batch.slice(0, 0)])];
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;

    let mut joins = Vec::new();
    for condition in [
        "l.v / r.f > 0.5",
        "l.v / (r.f * 2) < 0",
        "l.v / (l.v / r.f) > -1 OR l.o > r.o + 6",
        "l.v / (l.id - r.f - l.id) > 0",
        "0.5 < CASE WHEN l.f > r.f + 100 THEN l.f ELSE l.v / r.f END",
        "NOT (l.v / r.f > 0.5 AND l.o < r.o)",
        "CAST(l.v AS REAL) / CAST(r.f AS REAL) > 0",
    ] {
        let condition = format!("l.v <> 0 AND ({condition})");
        joins.extend(joins_on(&condition).into_iter().map(|(sql, _)| sql));
        joins.push(format!(
            "SELECT r.id FROM {{t}} r WHERE NOT EXISTS (SELECT 1 FROM {{t}} l WHERE l.id < 30 AND l.k = r.k \
             AND {condition}) ORDER BY 1"
        ));
    }
    sessions.assert_parity(&joins.iter().map(String::as_str).collect::<Vec<_>>()).await;
    sessions.close().await;
}

/// The GPU memory that holds unfinished results bounds how deep a condition can
/// nest. Each one here needs `depth` results at once.
#[tokio::test]
async fn deeply_nested_join_conditions_run_or_are_rejected_at_planning() {
    let _serial = super::root_gpu_fixture::lock();
    let nested =
        |depth: usize| (1..depth).fold("l.v - r.v".to_string(), |inner, _| format!("l.v + r.v - ({inner})")) + " > 1";
    let (keyless, keyed) = (21, 24);
    // The last one overflows the stack of a debug build if a step of a join that
    // filters matched pairs recurses with large frames.
    let depths = [keyless, keyless + 1, keyed, keyed + 1, 120];
    let allow_nesting = |sessions: &Sessions| {
        let contexts = [sessions.gpu.clone(), sessions.cpu.clone()];
        async move {
            for context in contexts {
                context.sql("SET datafusion.sql_parser.recursion_limit = 500").await.unwrap().collect().await.unwrap();
            }
        }
    };

    // A null-aware comparison of floating-point operands needs one more result
    // than its operand, unless it compares with a literal other than NaN.
    let nested_floats = |depth: usize, other: &str| {
        let operand = (1..depth).fold("l.f - r.f".to_string(), |inner, _| format!("l.f + r.f - ({inner})"));
        format!("{operand} IS DISTINCT FROM {other}")
    };
    let mut conditions = depths.map(|depth| (nested(depth), depth)).to_vec();
    conditions.extend([keyless, keyless + 1, keyed, keyed + 1].map(|depth| (nested_floats(depth, "1.0e0"), depth)));
    conditions.extend([keyless - 1, keyless, keyed - 1, keyed].map(|depth| (nested_floats(depth, "r.f"), depth + 1)));

    let batch = fixture_with_floats(&[-0.0, 0.0, 2.5, -2.25, 1.0, 3.0]);
    let tables = [("t", vec![batch.clone()]), ("e", vec![batch.slice(0, 0)])];
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;
    allow_nesting(&sessions).await;
    for (condition, depth) in conditions {
        let (rejected, run) = joins_on(&condition).into_iter().enumerate().partition::<Vec<_>, _>(|(index, _)| {
            // A keyed inner or semi join then filters its matched pairs, and
            // cuDF has no such limit for a keyed FULL join.
            if *index < 6 { depth > keyless } else { depth > keyed && ![6, 9, 10].contains(index) }
        });
        sessions.assert_parity(&run.iter().map(|(_, (sql, _))| sql.as_str()).collect::<Vec<_>>()).await;
        for (_, (sql, _)) in rejected {
            let error = sessions.on_gpu(&sql.replace("{t}", "t")).await.expect_err(&sql);
            assert!(error.contains("join_residual_nesting_exceeds_kernel_memory"), "{sql}: {error}");
        }
    }
    sessions.close().await;

    let sessions = Sessions::new(GpuExecutionMode::NativePreferred).await;
    allow_nesting(&sessions).await;
    let joins = depths.map(|depth| joins_on(&nested(depth))).into_iter().flatten().collect::<Vec<_>>();
    sessions.assert_parity(&joins.iter().map(|(sql, _)| sql.as_str()).collect::<Vec<_>>()).await;
    sessions.close().await;
}

/// NaN is the largest float: `max` returns it and `min` skips it.
#[tokio::test]
async fn window_min_and_max_order_nan_last() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT id, min(f) OVER w AS a, max(f) OVER w AS b, count(f) OVER w AS c \
             FROM {t} WINDOW w AS (PARTITION BY k ORDER BY id) ORDER BY id",
            "SELECT id, min(f) OVER w AS a, max(f) OVER w AS b \
             FROM {t} WINDOW w AS (PARTITION BY k ORDER BY id ROWS 2 PRECEDING) ORDER BY id",
            "SELECT id, min(CAST(f AS REAL)) OVER w AS a, max(CAST(f AS REAL)) OVER w AS b \
             FROM {t} WINDOW w AS (ORDER BY id ROWS UNBOUNDED PRECEDING) ORDER BY id",
        ])
        .await;
    sessions.close().await;
}

#[tokio::test]
async fn window_functions_run_natively_together_and_reject_what_they_cannot_evaluate() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT id, dense_rank() OVER (PARTITION BY k ORDER BY o) AS r FROM {t} ORDER BY id",
            "SELECT id, dense_rank() OVER (ORDER BY s DESC, k) AS r FROM {t} ORDER BY id",
            "SELECT id, rank() OVER w AS a, dense_rank() OVER w AS b, sum(v) OVER w AS c, count(*) OVER w AS d \
             FROM {t} WINDOW w AS (PARTITION BY k ORDER BY o DESC) ORDER BY id",
            "SELECT id, dense_rank() OVER (PARTITION BY k ORDER BY sum(v)) AS r FROM {t} GROUP BY k, id ORDER BY id",
            "SELECT id, r FROM (SELECT id, dense_rank() OVER (PARTITION BY b ORDER BY o) AS r FROM {t}) \
             WHERE r <= 3 ORDER BY id",
        ])
        .await;
    for (call, blocked) in [
        ("lag(v) IGNORE NULLS OVER (ORDER BY id)", "window function lag with IGNORE NULLS"),
        ("sum(v) OVER (ORDER BY id RANGE 2 PRECEDING)", "over frame RANGE BETWEEN 2 PRECEDING AND CURRENT ROW"),
        ("sum(v) OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)", "over frame ROWS"),
        ("min(s) OVER (ORDER BY id ROWS 2 PRECEDING)", "window function min over frame ROWS"),
        ("percent_rank() OVER (ORDER BY id)", "window function percent_rank"),
    ] {
        let error = sessions.on_gpu(&format!("SELECT {call} AS r FROM t")).await.unwrap_err();
        assert!(error.contains(blocked), "{call}: {error}");
    }
    sessions.close().await;
}

/// DataFusion computes a window over rows sorted the other way when the input
/// already has that order: a table with a declared order, or the sort of
/// another window in the query. It reverses the clause, the frame and the
/// function together.
#[tokio::test]
async fn window_functions_match_datafusion_in_both_directions() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = sessions_with_ordered_tables().await;
    // Each window orders by `id` in the direction `{d}`.
    let shifts = ["lag(v)", "lead(v)", "lag(id, 3, -7)", "lead(id, 2)", "lag(o + 1, 0)"].map(str::to_string);
    let rankings = ["row_number()", "rank()", "dense_rank()"].map(str::to_string);
    let mut calls = shifts.iter().chain(&rankings).map(|call| (call.clone(), "")).collect::<Vec<_>>();
    for frame in
        [" ROWS 2 PRECEDING", " ROWS BETWEEN 1 PRECEDING AND 3 FOLLOWING", " ROWS BETWEEN CURRENT ROW AND 2 FOLLOWING"]
    {
        calls.extend(["sum", "min", "max", "count", "avg"].map(|function| (format!("{function}(v)"), frame)));
    }
    let mut queries = Vec::new();
    for (call, frame) in &calls {
        for table in ["{t}", "so"] {
            for partition in ["", "PARTITION BY k "] {
                let up = format!("{call} OVER ({partition}ORDER BY id{frame}) AS a");
                let down = format!("{call} OVER ({partition}ORDER BY id DESC{frame}) AS b");
                queries.push(format!("SELECT id, {down} FROM {table} ORDER BY id"));
                queries.push(format!("SELECT id, {up}, {down} FROM {table} ORDER BY id"));
                // Query planning does not take the declared order of a scan as
                // the order that a ranking function needs.
                if !(rankings.contains(call) && table == "so" && partition.is_empty()) {
                    queries.push(format!("SELECT id, {up} FROM {table} ORDER BY id"));
                }
            }
        }
    }
    // The other window reads its rows in no order.
    queries.push(
        "SELECT id, lag(o) OVER (PARTITION BY k ORDER BY id DESC) AS a, sum(o) OVER (PARTITION BY k) AS b \
         FROM so WHERE k = 0 ORDER BY id"
            .to_string(),
    );
    sessions.assert_parity(&queries.iter().map(String::as_str).collect::<Vec<_>>()).await;

    // A rejection names the function of the query, also when DataFusion
    // computes it as the opposite one. A reversed frame that no native window
    // evaluates is rejected too.
    let mut rejected = vec![(
        "sum(v) OVER (ORDER BY id DESC)".to_string(),
        "window function sum over frame RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING".to_string(),
    )];
    for call in ["first_value(v)", "last_value(v)", "nth_value(v, 2)", "ntile(4)", "percent_rank()", "cume_dist()"] {
        let function = format!("window function {}", &call[..call.find('(').unwrap()]);
        for direction in ["ASC", "DESC"] {
            rejected.push((format!("{call} OVER (ORDER BY id {direction})"), function.clone()));
        }
    }
    for (call, blocked) in rejected {
        let error = sessions.on_gpu(&format!("SELECT id, {call} AS a FROM so")).await.unwrap_err();
        assert!(error.contains(&blocked), "{call}: {error}");
    }
    sessions.close().await;
}

/// `CASE id % n WHEN 0 THEN 'first' ...`, a string column that holds each value.
fn cycle(values: &[&str]) -> String {
    let branches = values.iter().enumerate().map(|(index, value)| format!(" WHEN {index} THEN '{value}'"));
    format!("CASE id % {}{} END", values.len(), branches.collect::<String>())
}

#[tokio::test]
async fn string_functions_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT id, replace(s, 'a', 'xy') AS a, replace(s, 'aa', '') AS b, replace(s, '日本', 'é') AS c FROM {t} ORDER BY id",
            "SELECT id, split_part(s, ',', 1) AS a, split_part(s, ',', 2) AS b, split_part(s, 'an', 3) AS c, \
             split_part(s, ',', 9) AS d FROM {t} ORDER BY id",
            "SELECT id, strpos(s, 'a') AS a, strpos(s, '') AS b, strpos(s, 'テ') AS c, strpos(s, 'zz') AS d FROM {t} ORDER BY id",
            "SELECT id, left(s, 2) AS a, left(s, 0) AS b, left(s, -2) AS c, left(s, 100) AS d, left(s, -100) AS e FROM {t} ORDER BY id",
            "SELECT id, right(s, 2) AS a, right(s, 0) AS b, right(s, -2) AS c, right(s, 100) AS d, right(s, -100) AS e FROM {t} ORDER BY id",
            "SELECT split_part(s, ',', 1) AS a, count(*) AS n FROM {t} WHERE strpos(s, 'a') > 0 GROUP BY 1 ORDER BY 1",
        ])
        .await;
    for call in ["replace(s, '', 'x')", "split_part(s, ',', -1)", "split_part(s, '', 1)", "left(s, o)"] {
        sessions.on_gpu(&format!("SELECT {call} AS r FROM t")).await.expect_err(call);
    }
    sessions.close().await;
}

#[tokio::test]
async fn pattern_predicates_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    let regexes = [
        "a",
        "^a",
        "a$",
        "^$",
        "^a+$",
        "a.b",
        "e.b",
        "(?s)e.b",
        "e\\nb",
        "k$",
        "\\d",
        "\\D",
        "\\w+",
        "\\W",
        "\\s",
        "\\S\\s\\S",
        "[^a-z]",
        "[^a]$",
        "^[^,]*$",
        "[a-c]{3,}",
        "(an){2}",
        "(b|ap)(a|p)",
        "^(a|)b",
        "na*na",
        "é",
        "caf.$",
        "^.{5}$",
        "^..., ",
        "日|x",
        "[ぁ-ヶ]+$",
        "\\p{Han}{3}",
        "100%",
        "_b\\\\c",
        "(?i)APPLE",
        "a*",
        "(?i:P)ie",
        "[[:punct:]]",
        "x?$",
    ];
    let mut cases = Vec::new();
    for pattern in regexes {
        cases.push(format!(
            "SELECT id, s ~ '{pattern}' AS a, s !~ '{pattern}' AS b, s ~* '{pattern}' AS c, s !~* '{pattern}' AS d \
             FROM {{t}} ORDER BY id"
        ));
    }
    for pattern in [
        "",
        "%",
        "_",
        "%%",
        "A%",
        "%A",
        "%AN%",
        "aaa",
        "AAA",
        "a_a",
        "%É",
        "%_é%",
        "%B%K",
        "100\\%",
        "a\\_b\\\\C",
        "  PAD  ",
        "%p%",
        "日本%",
        "a.%",
        "%\\",
        "%,%,%",
        "_%_",
    ] {
        cases.push(format!("SELECT id, s ILIKE '{pattern}' AS a, s NOT ILIKE '{pattern}' AS b FROM {{t}} ORDER BY id"));
    }
    cases.push("SELECT count(*) AS n FROM {t} WHERE s ILIKE '%A%' AND s !~ '^b'".to_string());
    // libcudf cannot fold these the way the two engines do unless the parsed classes carry the folding.
    let folded = cycle(&["K", "\u{212a}", "k", "ſ", "S", "ß", "ẞ", "SS", "İ", "i", "Σ", "ς"]);
    for pattern in ["k", "s", "ß", "i", "σ", "ss"] {
        cases.push(format!(
            "SELECT id, {folded} ILIKE '{pattern}' AS a, {folded} ~* '^{pattern}$' AS b FROM {{t}} ORDER BY id"
        ));
    }
    sessions.assert_parity(&cases.iter().map(String::as_str).collect::<Vec<_>>()).await;
    for predicate in ["s ~ '\\bword'", "s ~ '(a*)*'", "s ILIKE lower(s)", "s ~ s"] {
        sessions.on_gpu(&format!("SELECT {predicate} AS r FROM t")).await.expect_err(predicate);
    }
    sessions.close().await;
}

#[tokio::test]
async fn date_functions_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT id, date_trunc('week', ts) AS a, date_trunc('month', ts) AS b, date_trunc('quarter', ts) AS c, \
             date_trunc('year', ts) AS d, date_trunc('day', ts) AS e FROM {t} ORDER BY id",
            "SELECT id, date_trunc('week', d) AS a, date_trunc('month', d) AS b, date_trunc('quarter', d) AS c, \
             date_trunc('year', d) AS d FROM {t} ORDER BY id",
            "SELECT id, extract(quarter FROM ts) AS a, extract(quarter FROM d) AS b, date_part('quarter', d) AS c FROM {t} ORDER BY id",
            "SELECT date_trunc('month', ts) AS a, count(*) AS n FROM {t} GROUP BY 1 ORDER BY 1",
            "SELECT id, CAST(d AS VARCHAR) AS a, CAST(ts AS VARCHAR) AS b, CAST(CAST(ts AS TIMESTAMP(0)) AS VARCHAR) AS c, \
             CAST(CAST(ts AS TIMESTAMP(3)) AS VARCHAR) AS d, CAST(arrow_cast(ts, 'Timestamp(Nanosecond, None)') AS VARCHAR) AS e \
             FROM {t} ORDER BY id",
            "SELECT id, CAST(CAST(d AS VARCHAR) AS DATE) AS a, CAST(CAST(ts AS VARCHAR) AS TIMESTAMP) AS b FROM {t} ORDER BY id",
        ])
        .await;
    let dates = cycle(&[
        "2024-02-29",
        "1969-12-31",
        "2024-2-9",
        "0001-01-01",
        "2024-02-29T10:00:00",
        "20240229",
        "-0005-03-04",
    ]);
    let instants = cycle(&[
        "2024-02-29",
        "2024-02-29T01:02:03",
        "2024-02-29 01:02:03.123456789",
        "1969-12-31 23:59:59.999999",
        "2024-02-29T01:02:03Z",
        "2024-02-29 01:02:03+05:30",
        "2024-02-29T01:02:03.5-0800",
        "2024-02-29 01:02",
    ]);
    let cases = [
        format!("SELECT id, CAST({dates} AS DATE) AS a, to_date({dates}) AS b FROM {{t}} ORDER BY id"),
        format!(
            "SELECT id, CAST({instants} AS TIMESTAMP) AS a, CAST({instants} AS TIMESTAMP(0)) AS b, \
             CAST({instants} AS TIMESTAMP(3)) AS c, CAST({instants} AS TIMESTAMP(6)) AS d, to_timestamp({instants}) AS e \
             FROM {{t}} ORDER BY id"
        ),
        // A guarded row that does not parse is never read.
        "SELECT id, CASE WHEN s = 'banana' THEN NULL WHEN s ~ '^[0-9]{4}-' THEN CAST(s AS DATE) END AS a FROM {t} ORDER BY id"
            .to_string(),
        "SELECT id, CASE WHEN s ~ '^[0-9]{4}-' THEN to_timestamp(s) END AS a FROM {t} ORDER BY id".to_string(),
    ];
    sessions.assert_parity(&cases.each_ref().map(String::as_str)).await;
    for expression in ["CAST(s AS DATE)", "CAST(s AS TIMESTAMP)", "to_date(s)", "to_timestamp(s)"] {
        let sql = format!("SELECT {expression} AS r FROM t");
        sessions.on_cpu(&sql).await.expect_err(expression);
        let error = sessions.on_gpu(&sql).await.unwrap_err();
        assert!(error.contains("not a date or timestamp"), "{expression}: {error}");
    }
    sessions.close().await;
}

/// A NULL in the list makes a value that matches no other entry NULL.
#[tokio::test]
async fn in_lists_with_null_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT id, v IN (1, 5, 8, NULL) AS a, v NOT IN (1, 5, 8, NULL) AS b, s IN ('banana', NULL) AS c, \
             v + o NOT IN (3, NULL) AS d, d IN (DATE '2001-02-03', NULL) AS e FROM {t} ORDER BY id",
            "SELECT id FROM {t} WHERE (v IN (1, 2, 3, 4, 5, NULL)) IS NULL ORDER BY id",
            "SELECT id FROM {t} WHERE v NOT IN (1, 2, 3, 4, 5, NULL) OR o > 2 ORDER BY id",
            "SELECT k, count(*) FILTER (WHERE (o NOT IN (1, 2, 3, 4, NULL)) IS NOT NULL) AS n FROM {t} GROUP BY k ORDER BY k",
        ])
        .await;
    // DataFusion turns a short list into `s = 'aaa' OR NULL`. The join AST has
    // no NULL literal, so the list is computed before the join.
    let conditions = [
        "l.v < r.v OR l.s IN ('aaa', NULL)",
        "l.v < r.v OR l.s IN ('aaa', '', 'banana', 'Apple Pie', NULL)",
        "l.v < r.v OR r.o NOT IN (1, NULL)",
        "l.v < r.v AND l.s NOT IN ('aaa', NULL)",
        "NOT (l.v < r.v AND l.s IN ('aaa', 'banana', NULL))",
        "NOT (l.v < r.v OR r.o NOT IN (1, NULL))",
        "CASE WHEN l.o > r.o THEN l.s IN ('aaa', NULL) ELSE r.o NOT IN (3, NULL) END",
        "(l.o IN (1, NULL)) IS NULL AND l.v < r.v",
        "l.b = (r.o IN (1, NULL))",
        "l.v IS DISTINCT FROM r.v AND (l.o > r.o OR NULL)",
        "((l.o > r.o OR NULL) IS NULL) OR NOT (l.v < r.v AND NULL)",
    ];
    let joins = conditions.into_iter().flat_map(joins_on).map(|(sql, _)| sql).collect::<Vec<_>>();
    sessions.assert_parity(&joins.iter().map(String::as_str).collect::<Vec<_>>()).await;
    sessions.close().await;
}

/// NULL is skipped and NaN is the largest value.
#[tokio::test]
async fn greatest_least_and_boolean_casts_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT id, greatest(v, o) AS a, least(v, o, 3) AS b, greatest(v, NULL) AS c, least(m, 12.5) AS d, greatest(v) AS e FROM {t} ORDER BY id",
            "SELECT id, greatest(f, 2.0) AS a, least(f, 2.0) AS b, greatest(f, CAST(o AS DOUBLE), CAST(v AS DOUBLE)) AS c, \
             least(f, CAST(o AS DOUBLE), CAST(v AS DOUBLE)) AS d, least(f, f) AS e, greatest(CAST(f AS REAL), CAST(o AS REAL)) AS g \
             FROM {t} WHERE f IS NULL OR f <> 0 ORDER BY id",
            "SELECT id, greatest(s, 'b') AS a, least(s, 'b') AS b, greatest(d, DATE '1990-01-01') AS c, least(ts, TIMESTAMP '2000-01-01') AS d, \
             greatest(b, false) AS e, least(b, true) AS g FROM {t} ORDER BY id",
            "SELECT id, CAST(b AS INT) AS a, CAST(b AS BIGINT) AS b, CAST(b AS TINYINT) AS c, CAST(b AS DOUBLE) AS d, \
             CAST(b AS REAL) AS e, CAST(b AS BIGINT UNSIGNED) AS f FROM {t} ORDER BY id",
            "SELECT k, sum(CAST(b AS INT)) AS a, max(greatest(v, o)) AS b FROM {t} GROUP BY k ORDER BY k",
            "SELECT count(*) AS n FROM {t} l JOIN {t} r ON l.id = r.id AND greatest(l.v, l.o) < r.v AND l.s ~ 'a' AND left(r.s, 1) = 'b'",
        ])
        .await;
    sessions.close().await;
}

/// `tz` holds instants. Each session time zone reads the literals differently.
#[tokio::test]
async fn timestamps_with_a_time_zone_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    for zone in ["+00:00", "+08:00", "America/New_York"] {
        for session in [&sessions.gpu, &sessions.cpu] {
            session.sql(&format!("SET datafusion.execution.time_zone = '{zone}'")).await.unwrap();
        }
        sessions
            .assert_parity(&[
                "SELECT id, tz FROM {t} WHERE tz >= TIMESTAMPTZ '2024-02-29T00:00:00Z' ORDER BY id",
                "SELECT id, tz FROM {t} WHERE tz < '1970-01-01T00:00:00+05:00' OR tz IS NULL ORDER BY id",
                "SELECT id FROM {t} WHERE tz BETWEEN '1969-12-31' AND '2000-03-10' ORDER BY id",
                "SELECT id FROM {t} WHERE tz IN (TIMESTAMPTZ '1970-01-01T00:00:00Z', TIMESTAMPTZ '2020-03-01T00:00:00Z') ORDER BY id",
                "SELECT id, tz IS DISTINCT FROM TIMESTAMPTZ '1970-01-01T00:00:00Z' AS a, \
                 CASE WHEN tz > TIMESTAMPTZ '2000-01-01T00:00:00Z' THEN tz END AS b, coalesce(tz, TIMESTAMPTZ '2001-01-01T00:00:00Z') AS c, \
                 greatest(tz, TIMESTAMPTZ '2000-01-01T00:00:00Z') AS d FROM {t} ORDER BY id",
                "SELECT tz, id FROM {t} ORDER BY tz DESC NULLS LAST, id",
                "SELECT tz, count(*) AS n, min(id) AS a FROM {t} GROUP BY tz ORDER BY tz",
                "SELECT k, min(tz) AS a, max(tz) AS b, count(tz) AS c, count(DISTINCT tz) AS d FROM {t} GROUP BY k ORDER BY k",
                "SELECT DISTINCT tz FROM {t} ORDER BY tz",
                "SELECT count(*) AS n FROM {t} l JOIN {t} r ON l.tz = r.tz",
                "SELECT count(*) AS n FROM {t} l JOIN {t} r ON l.k = r.k AND l.tz < r.tz",
                "SELECT id, lag(tz) OVER (PARTITION BY k ORDER BY tz, id) AS a, max(tz) OVER (PARTITION BY k) AS b, \
                 row_number() OVER (PARTITION BY tz ORDER BY id) AS c FROM {t} ORDER BY id",
                "SELECT id, arrow_cast(tz, 'Timestamp(Second, None)') AS a, arrow_cast(tz, 'Timestamp(Nanosecond, Some(\"+02:00\"))') AS b, \
                 date_trunc('month', arrow_cast(tz, 'Timestamp(Microsecond, None)')) AS c, \
                 arrow_cast(ts, 'Timestamp(Millisecond, Some(\"UTC\"))') AS d FROM {t} ORDER BY id",
            ])
            .await;
    }
    // Wall clock time in another zone needs that zone's offset.
    sessions
        .on_gpu("SELECT arrow_cast(ts, 'Timestamp(Microsecond, Some(\"America/New_York\"))') AS r FROM t")
        .await
        .expect_err("a zone other than UTC");
    sessions.close().await;
}

/// `bool_and` and `bool_or` skip NULL and are NULL without a value, and
/// `approx_distinct` is the exact distinct count.
#[tokio::test]
async fn boolean_and_distinct_aggregates_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT k, bool_and(b) AS a, bool_or(b) AS o FROM {t} GROUP BY k ORDER BY k",
            "SELECT bool_and(b) AS a, bool_or(b) AS o, sum(v) AS s, count(*) AS c FROM {t}",
            "SELECT bool_and(v > -60) AS a, bool_or(v > 60) AS o, bool_and(b) FILTER (WHERE v > 1000) AS n FROM {t}",
            "SELECT k, bool_and(b) FILTER (WHERE v > 45) AS a, bool_or(v > 0) FILTER (WHERE b) AS o, count(b) AS c \
             FROM {t} GROUP BY k ORDER BY k",
            "SELECT id, bool_or(b) AS o, bool_and(b) AS a FROM {t} GROUP BY id ORDER BY id",
            "SELECT k, count(*) AS c FROM {t} GROUP BY k HAVING bool_or(v = 50) ORDER BY k",
            "SELECT count(*) AS c FROM (SELECT o, bool_and(b) AS a FROM {t} GROUP BY o) WHERE a IS NOT NULL AND NOT a",
            "SELECT k, o, bool_and(b) AS a, bool_or(b) AS r FROM {t} GROUP BY ROLLUP (k, o) \
             ORDER BY k, o, grouping(k), grouping(o)",
            "SELECT id, k, bool_and(b) OVER (PARTITION BY k) AS a, bool_or(b) OVER (PARTITION BY k ORDER BY id ROWS UNBOUNDED PRECEDING) AS o \
             FROM {t} ORDER BY id",
            "SELECT k, stddev(v) AS s, bool_and(b) AS a FROM {t} GROUP BY k HAVING stddev(v) < 0 ORDER BY k",
        ])
        .await;
    let exact = |column: &str| format!("arrow_cast(count(DISTINCT {column}), 'UInt64')");
    let mut cases = Vec::new();
    for column in ["v", "s", "d", "m", "b", "ts"] {
        let count = exact(column);
        cases.push((
            format!("SELECT approx_distinct({column}) AS n FROM {{t}}"),
            format!("SELECT {count} AS n FROM {{t}}"),
        ));
        cases.push((
            format!("SELECT k, approx_distinct({column}) AS n FROM {{t}} GROUP BY k ORDER BY k"),
            format!("SELECT k, {count} AS n FROM {{t}} GROUP BY k ORDER BY k"),
        ));
    }
    cases.push((
        "SELECT k, o, approx_distinct(s) AS n FROM {t} GROUP BY ROLLUP (k, o) ORDER BY k, o, grouping(k), grouping(o)"
            .to_string(),
        "SELECT k, o, arrow_cast(count(DISTINCT s), 'UInt64') AS n FROM {t} GROUP BY ROLLUP (k, o) \
         ORDER BY k, o, grouping(k), grouping(o)"
            .to_string(),
    ));
    cases.push((
        "SELECT k, approx_distinct(s) FILTER (WHERE v > 0) AS n, sum(v) AS t, avg(v) AS a, count(DISTINCT s) AS c, \
         bool_or(b) AS o FROM {t} GROUP BY k HAVING approx_distinct(s) > 3 ORDER BY approx_distinct(s), k"
            .to_string(),
        "SELECT k, arrow_cast(count(DISTINCT s) FILTER (WHERE v > 0), 'UInt64') AS n, sum(v) AS t, avg(v) AS a, \
         count(DISTINCT s) AS c, bool_or(b) AS o FROM {t} GROUP BY k HAVING count(DISTINCT s) > 3 \
         ORDER BY count(DISTINCT s), k"
            .to_string(),
    ));
    let cases = cases.iter().map(|(gpu, cpu)| (gpu.as_str(), cpu.as_str())).collect::<Vec<_>>();
    sessions.assert_equivalent(&cases).await;
    sessions.close().await;
}

/// DataFusion plans partial and final stages over several files. They run as
/// one native aggregate, so no DataFusion aggregate is left in the plan. The
/// files also give the global aggregate several states to merge.
#[tokio::test]
async fn distributed_aggregates_run_as_one_native_aggregate() {
    let _serial = super::root_gpu_fixture::lock();
    let batch = fixture();
    let files = (0..3).map(|file| batch.slice(file * ROWS / 3, ROWS / 3)).collect::<Vec<_>>();
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativePreferred);
    let tables = [("t", files), ("e", vec![batch.slice(0, 0)])];
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;
    let cases = [
        (
            "SELECT k, bool_and(b) AS a, bool_or(b) AS o, approx_distinct(s) AS n FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, bool_and(b) AS a, bool_or(b) AS o, arrow_cast(count(DISTINCT s), 'UInt64') AS n FROM {t} \
             GROUP BY k ORDER BY k",
        ),
        (
            "SELECT bool_and(b) AS a, bool_or(b) AS o, approx_distinct(v) AS n FROM {t}",
            "SELECT bool_and(b) AS a, bool_or(b) AS o, arrow_cast(count(DISTINCT v), 'UInt64') AS n FROM {t}",
        ),
        (
            "SELECT DISTINCT ON (k) k, id, v, s FROM {t} ORDER BY k, ts DESC NULLS LAST, id",
            "SELECT DISTINCT ON (k) k, id, v, s FROM {t} ORDER BY k, ts DESC NULLS LAST, id",
        ),
        (
            "SELECT first_value(v ORDER BY o, id) AS a, last_value(s ORDER BY o, id) FILTER (WHERE b) AS b, \
             sum(v) AS c FROM {t}",
            "SELECT first_value(v ORDER BY o, id) AS a, last_value(s ORDER BY o, id) FILTER (WHERE b) AS b, \
             sum(v) AS c FROM {t}",
        ),
    ];
    for (gpu_sql, _) in cases {
        let plan = sessions.gpu.sql(&gpu_sql.replace("{t}", "t")).await.unwrap().create_physical_plan().await.unwrap();
        let plan = displayable(plan.as_ref()).indent(false).to_string();
        assert!(plan.contains("AlgeonNativeExec") && !plan.contains("AggregateExec"), "{plan}");
    }
    sessions.assert_equivalent(&cases).await;
    sessions.close().await;
}

/// Percentiles sort NaN last and interpolate with DataFusion's weight. The
/// approximate forms are exact natively, so they compare with the exact ones.
#[tokio::test]
async fn percentile_aggregates_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    // Adding 0.0 makes -0.0 and 0.0, which libcudf sorts as equal, the same value.
    let mut cases = [
        "SELECT median(f) + 0.0 AS a, median(v) AS b, percentile_cont(0.5) WITHIN GROUP (ORDER BY f) + 0.0 AS c FROM {t}",
        "SELECT k, median(f) + 0.0 AS a, median(v) AS b, sum(v) AS s, count(*) AS c, avg(v) AS d \
         FROM {t} GROUP BY k ORDER BY k",
        "SELECT o, k, percentile_cont(0.37) WITHIN GROUP (ORDER BY f) + 0.0 AS a, \
         percentile_cont(0.37) WITHIN GROUP (ORDER BY f DESC) + 0.0 AS b, \
         percentile_cont(v, 0.123456789) AS c FROM {t} GROUP BY o, k ORDER BY o, k",
        "SELECT percentile_cont(arrow_cast(v, 'Float32'), 0.777) AS a, quantile_cont(v, 0.31) FILTER (WHERE b) AS b, \
         percentile_cont(v, 0.5) FILTER (WHERE v > 1000) AS n, bool_or(b) AS o FROM {t}",
        "SELECT k, percentile_cont(v, 0.9) FILTER (WHERE v < 0) AS a FROM {t} GROUP BY k \
         HAVING percentile_cont(v, 0.25) < 0 ORDER BY percentile_cont(v, 0.75), k",
        "SELECT max(p) AS m, count(*) AS c FROM (SELECT o, percentile_cont(v * 2 + 1, 0.6) AS p FROM {t} GROUP BY o)",
        "SELECT a.k, a.p AS p, b.p AS q FROM (SELECT k, percentile_cont(v, 0.2) AS p FROM {t} GROUP BY k) a \
         JOIN (SELECT k, percentile_cont(v, 0.8) AS p FROM {t} GROUP BY k) b ON a.k = b.k ORDER BY a.k",
        "SELECT id, k, median(v) OVER (PARTITION BY k) AS m FROM {t} ORDER BY id",
        "SELECT percentile_cont(0.4) WITHIN GROUP (ORDER BY v + o DESC) AS a FROM {t}",
    ]
    .map(|sql| (sql.to_string(), sql.to_string()))
    .to_vec();
    // DataFusion answers percentiles 0 and 1 of a plain column from Parquet
    // statistics, which leave NaN out, so `f` is an expression here.
    for p in ["0", "0.05", "0.333333333", "0.5", "0.95", "1"] {
        for (order, exact) in [("v", "ORDER BY v"), ("v DESC", "ORDER BY v DESC"), ("f + 0.0", "ORDER BY f + 0.0")] {
            let query = |function: &str, order: &str, group: &str| {
                format!("SELECT {group}{function}({p}) WITHIN GROUP ({order}) + 0.0 AS p FROM {{t}}")
            };
            let approximate = format!("ORDER BY {order}");
            cases.push((query("approx_percentile_cont", &approximate, ""), query("percentile_cont", exact, "")));
            cases.push((
                query("approx_percentile_cont", &approximate, "k, ") + " GROUP BY k ORDER BY k",
                query("percentile_cont", exact, "k, ") + " GROUP BY k ORDER BY k",
            ));
        }
    }
    cases.push((
        "SELECT id, approx_median(v) OVER (PARTITION BY k) AS m FROM {t} ORDER BY id".into(),
        "SELECT id, median(v) OVER (PARTITION BY k) AS m FROM {t} ORDER BY id".into(),
    ));
    cases.push((
        "SELECT k, approx_median(v) AS m, approx_percentile_cont(v, 0.2, 50) AS p FROM {t} GROUP BY k ORDER BY k"
            .into(),
        "SELECT k, median(v) AS m, percentile_cont(v, 0.2) AS p FROM {t} GROUP BY k ORDER BY k".into(),
    ));
    let cases = cases.iter().map(|(gpu, cpu)| (gpu.as_str(), cpu.as_str())).collect::<Vec<_>>();
    sessions.assert_equivalent(&cases).await;
    sessions.close().await;
}

/// `array_agg` keeps NULL elements and `string_agg` skips them. Both follow the
/// input row order and are NULL for a group without a retained row.
#[tokio::test]
async fn collecting_aggregates_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT k, array_agg(v) AS v, array_agg(s) AS s, array_agg(b) AS b, array_agg(f) AS f, array_agg(o) AS o \
             FROM {t} GROUP BY k ORDER BY k",
            "SELECT array_agg(v) AS v, array_agg(s) AS s, sum(v) AS t, count(*) AS c, avg(v) AS a FROM {t}",
            "SELECT k, array_agg(s) FILTER (WHERE v > 48) AS a, array_agg(v) FILTER (WHERE b) AS b, \
             string_agg(s, '-') FILTER (WHERE v > 48) AS c, sum(v) FILTER (WHERE b) AS d \
             FROM {t} GROUP BY k ORDER BY k",
            "SELECT array_agg(v) FILTER (WHERE v > 1000) AS a, array_agg(v) FILTER (WHERE v > 45) AS b, \
             string_agg(s, ',') FILTER (WHERE v > 1000) AS c FROM {t}",
            "SELECT k, string_agg(s, ', ') AS a, string_agg(s, '') AS b, string_agg(upper(s), '日') AS c, \
             max(s) AS m, median(v) AS d FROM {t} GROUP BY k ORDER BY k",
            "SELECT string_agg(s, '|') AS a, string_agg(s, NULL) AS b, count(DISTINCT s) AS c FROM {t}",
            "SELECT id, array_agg(s) AS a, string_agg(s, '|') AS b FROM {t} GROUP BY id ORDER BY id",
            "SELECT k, array_agg(v + 1) AS a, count(*) AS c FROM {t} GROUP BY k HAVING string_agg(s, ',') IS NOT NULL \
             ORDER BY string_agg(s, ','), k",
            "SELECT o, length(a) AS n, a FROM (SELECT o, string_agg(s, ';') AS a FROM {t} WHERE v > 0 GROUP BY o) \
             ORDER BY o",
            "SELECT k, array_agg(arrow_cast(s, 'LargeUtf8')) AS a, array_agg(arrow_cast(v, 'Int16')) AS b \
             FROM {t} GROUP BY k ORDER BY k",
            "SELECT count(a) AS n, count(*) AS c FROM (SELECT array_agg(v) AS a FROM {t})",
        ])
        .await;
    sessions.close().await;
}

/// One sort by the longest `ORDER BY` list serves every call of an aggregate.
#[tokio::test]
async fn ordered_collecting_aggregates_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT k, array_agg(v ORDER BY id DESC) AS a, string_agg(s, ',' ORDER BY id DESC) AS b, sum(v) AS c \
             FROM {t} GROUP BY k ORDER BY k",
            "SELECT array_agg(id ORDER BY s NULLS FIRST, v DESC, id) AS a FROM {t}",
            "SELECT k, array_agg(id ORDER BY o, id) AS a, array_agg(o ORDER BY o) AS b, array_agg(id) AS c \
             FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, string_agg(s, '|' ORDER BY v % 7, id) FILTER (WHERE b) AS a FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, array_agg(id ORDER BY k, id DESC) AS a FROM {t} WHERE v > 0 GROUP BY k ORDER BY k",
            "SELECT l.k, array_agg(r.id ORDER BY r.id, l.id) AS a FROM {t} l JOIN {t} r ON l.id = r.id + 1 \
             GROUP BY l.k ORDER BY l.k",
            "SELECT k, array_agg(id ORDER BY id DESC) AS a FROM (SELECT * FROM {t} ORDER BY id LIMIT 20) \
             GROUP BY k ORDER BY k",
        ])
        .await;
    sessions.close().await;
}

/// `id` is unique, so it decides which of the rows that tie on `o` is first.
/// Every selected column holds NULLs, also at the selected row.
#[tokio::test]
async fn first_and_last_values_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT k, first_value(v ORDER BY o, id) AS a, last_value(v ORDER BY o, id) AS b, \
             first_value(s ORDER BY o, id) AS c FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, first_value(v ORDER BY o DESC NULLS LAST, id) AS a, \
             last_value(s ORDER BY o DESC NULLS LAST, id) AS b FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, first_value(v ORDER BY o NULLS FIRST, id DESC) AS a, \
             first_value(v ORDER BY o DESC NULLS LAST, id) AS b, last_value(f ORDER BY o NULLS FIRST, id DESC) IS NULL AS c \
             FROM {t} WHERE o IS NOT NULL OR id < 7 GROUP BY k ORDER BY k",
            "SELECT first_value(id ORDER BY id) AS a, last_value(id ORDER BY id) AS b, \
             first_value(k ORDER BY id) AS c, first_value(o ORDER BY id) AS d, first_value(v ORDER BY id) AS e, \
             first_value(f ORDER BY id) AS f, first_value(s ORDER BY id) AS g, last_value(ts ORDER BY id) AS h, \
             last_value(tz ORDER BY id) AS i, last_value(d ORDER BY id) AS j, last_value(b ORDER BY id) AS k, \
             last_value(m ORDER BY id) AS l FROM {t}",
            "SELECT k, first_value(ts ORDER BY id) AS a, first_value(tz ORDER BY id) AS b, \
             first_value(d ORDER BY id) AS c, first_value(b ORDER BY id) AS d, first_value(m ORDER BY id) AS e, \
             first_value(f ORDER BY id) AS f FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, first_value(v ORDER BY id) IGNORE NULLS AS a, first_value(s ORDER BY id) IGNORE NULLS AS b, \
             first_value(v ORDER BY id) AS c, last_value(m ORDER BY id) IGNORE NULLS AS d, \
             last_value(m ORDER BY id) AS e FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, first_value(v ORDER BY id) FILTER (WHERE b) AS a, \
             first_value(s ORDER BY id) FILTER (WHERE b) AS b, first_value(s ORDER BY id) AS c, \
             last_value(v ORDER BY id) FILTER (WHERE v > 1000) AS d, \
             first_value(v ORDER BY id) FILTER (WHERE o > 0) IGNORE NULLS AS e, \
             first_value(id ORDER BY id) FILTER (WHERE k = 1) AS f FROM {t} GROUP BY k ORDER BY k",
            "SELECT first_value(v ORDER BY o, id) FILTER (WHERE b) AS a, first_value(v ORDER BY o, id) AS b, \
             last_value(s ORDER BY o) FILTER (WHERE v > 1000) AS c, first_value(v ORDER BY o, id) IGNORE NULLS AS d, \
             sum(v) AS e, count(*) AS f, avg(m) AS g FROM {t}",
            "SELECT k, first_value(v ORDER BY id) AS a, sum(v) AS b, avg(m) AS c, count(DISTINCT o) AS d, \
             median(v) AS e, array_agg(id ORDER BY id) AS f, max(s) AS g FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, array_agg(id ORDER BY o, id) AS a, first_value(s ORDER BY o DESC, id DESC) AS b \
             FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, first_value(v * 2 + 1 ORDER BY abs(v), id) AS a, last_value(upper(s) ORDER BY abs(v), id) AS b \
             FROM {t} GROUP BY k ORDER BY k",
            "SELECT k % 2 AS p, first_value(v ORDER BY id) AS a, first_value(v ORDER BY id) AS b FROM {t} \
             GROUP BY k % 2 HAVING sum(v) IS NOT NULL ORDER BY a DESC, p LIMIT 2",
            "SELECT DISTINCT ON (k) k, id, v, s, ts FROM {t} ORDER BY k, ts DESC NULLS LAST, id",
            "SELECT DISTINCT ON (k) id, s FROM {t} ORDER BY k DESC NULLS LAST, o NULLS FIRST, id DESC",
            "SELECT DISTINCT ON (k) k, id, v FROM {t} WHERE v > 0 ORDER BY k, v DESC, id LIMIT 2 OFFSET 1",
            "SELECT DISTINCT ON (k, o) k, o, id, f, b, m FROM {t} ORDER BY k, o, id",
            "SELECT DISTINCT ON (v % 3) v % 3 AS p, id, s FROM {t} ORDER BY v % 3, id",
            "SELECT id, s FROM (SELECT DISTINCT ON (k) k, id, s, v FROM {t} ORDER BY k, v, id) \
             ORDER BY v DESC, id LIMIT 3 OFFSET 1",
        ])
        .await;
    // Without a tie-breaker any row of the group is correct, but every column has to come from it.
    let selected_rows = |select: &str| {
        format!(
            "SELECT count(*) AS n, count(DISTINCT t.id) AS i FROM ({select}) s JOIN {{t}} t ON s.id = t.id \
             WHERE s.k IS NOT DISTINCT FROM t.k AND s.v IS NOT DISTINCT FROM t.v AND s.s IS NOT DISTINCT FROM t.s"
        )
    };
    let groups = "SELECT count(*) AS n, count(*) AS i FROM (SELECT DISTINCT k FROM {t})";
    let ties = selected_rows("SELECT DISTINCT ON (k) k, id, v, s FROM {t} ORDER BY k, o");
    let unordered = selected_rows("SELECT DISTINCT ON (k) k, id, v, s FROM {t}");
    sessions.assert_equivalent(&[(ties.as_str(), groups), (unordered.as_str(), groups)]).await;
    sessions.close().await;
}

/// One row has `id = 0`, for which both keys fail. A key is evaluated on the
/// rows that some call ordered by it keeps, and the key of any other row does
/// not change what a call selects or the order it collects in.
#[tokio::test]
async fn aggregate_order_keys_are_not_evaluated_on_filtered_rows() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    // `{key}` is NULL for `id = 0` in the query DataFusion runs, which selects the same rows there.
    let filtered = [
        // One call.
        ("first_value(id ORDER BY {key}, id) FILTER (WHERE id > 0) AS a", true),
        ("last_value(s ORDER BY {key} DESC NULLS LAST, id) FILTER (WHERE id > 0) AS a", true),
        ("array_agg(id ORDER BY {key}, id DESC) FILTER (WHERE id > 0) AS a", false),
        ("string_agg(s, ',' ORDER BY {key}, id) FILTER (WHERE id <> 0 AND b) AS a", false),
        // Calls that keep different rows. The filter `b` is NULL on some rows the other call keeps.
        (
            "first_value(id ORDER BY {key}, id) FILTER (WHERE b AND id <> 0) AS a, \
             last_value(id ORDER BY {key}, id) FILTER (WHERE id > 100) AS b, \
             first_value(v ORDER BY {key} DESC, id DESC) FILTER (WHERE id < 200 AND id > 0) IGNORE NULLS AS c",
            true,
        ),
        (
            "array_agg(id ORDER BY {key}, id) FILTER (WHERE b AND id <> 0) AS a, \
             first_value(id ORDER BY {key}, id) FILTER (WHERE id > 0) AS b",
            false,
        ),
        // The other calls keep the failing row but do not order by the key.
        (
            "first_value(id ORDER BY o, id, {key}) FILTER (WHERE id > 0) AS a, first_value(id ORDER BY o, id) AS b, \
             sum(v) AS c",
            true,
        ),
        ("first_value(id ORDER BY {key}, id) FILTER (WHERE id > 0) AS a, last_value(id) AS b", true),
        // The calls without a clause read the rows in the order of the list, on the rows they keep.
        (
            "array_agg(id ORDER BY {key}, id) FILTER (WHERE id > 0) AS a, first_value(o) FILTER (WHERE id > 0) AS b, \
             last_value(id) FILTER (WHERE id > 100) AS c, count(*) AS d",
            false,
        ),
    ];
    let query = |calls: &str, grouped: bool| {
        if grouped {
            format!("SELECT k, {calls} FROM {{t}} GROUP BY k ORDER BY k")
        } else {
            format!("SELECT {calls} FROM {{t}}")
        }
    };
    for (key, guarded) in [("10 / id", "10 / NULLIF(id, 0)"), ("POWER(id, -1)", "POWER(NULLIF(id, 0), -1)")] {
        for (calls, datafusion_filters_first) in filtered {
            for grouped in [false, true] {
                let sql = query(&calls.replace("{key}", key), grouped);
                let expected = query(&calls.replace("{key}", guarded), grouped);
                sessions.assert_equivalent(&[(sql.as_str(), expected.as_str())]).await;
                // DataFusion sorts every row for a collected list, and fails on the row it drops.
                let on_cpu = sessions.on_cpu(&sql.replace("{t}", "t")).await;
                assert_eq!(on_cpu.is_ok(), datafusion_filters_first, "{sql}: {on_cpu:?}");
            }
        }
        // A call that keeps the failing row fails the query.
        for calls in [
            "first_value(id ORDER BY {key}, id) FILTER (WHERE id >= 0) AS a",
            "array_agg(id ORDER BY {key}, id) AS a",
            "first_value(id ORDER BY {key}, id) FILTER (WHERE id > 0) AS a, last_value(id ORDER BY {key}, id) AS b",
            "array_agg(id ORDER BY {key}, id) FILTER (WHERE id > 0) AS a, first_value(id) AS b",
        ] {
            for grouped in [false, true] {
                let sql = query(&calls.replace("{key}", key), grouped).replace("{t}", "t");
                sessions.on_cpu(&sql).await.expect_err(&sql);
                let error = sessions.on_gpu(&sql).await.expect_err(&sql);
                assert!(error.contains("DivisionByZero") || error.contains("zero"), "{sql}: {error}");
            }
        }
    }
    sessions.close().await;
}

/// DataFusion does not sort for the clause of a first or last value, so a call
/// without a clause reads the input order beside one.
#[tokio::test]
async fn first_and_last_values_without_a_clause_keep_the_input_order() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT k, first_value(id) AS a, first_value(id ORDER BY v DESC, id) AS b FROM {t} GROUP BY k ORDER BY k",
            "SELECT first_value(id) AS a, last_value(id) AS b, first_value(id ORDER BY v DESC, id) AS c FROM {t}",
            "SELECT k, last_value(id ORDER BY o, id) AS a, last_value(id) AS b, first_value(s) AS c, \
             last_value(ts) AS d, sum(v) AS e FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, first_value(id) FILTER (WHERE b) AS a, last_value(v) IGNORE NULLS AS b, \
             first_value(s) FILTER (WHERE o > 0) IGNORE NULLS AS c, last_value(id) FILTER (WHERE k = 1) AS d, \
             first_value(id ORDER BY o DESC, id) FILTER (WHERE b) AS e FROM {t} GROUP BY k ORDER BY k",
            "SELECT first_value(v) FILTER (WHERE b) IGNORE NULLS AS a, last_value(id) FILTER (WHERE id < 0) AS b, \
             first_value(id ORDER BY o, id) AS c, last_value(id ORDER BY o DESC, id DESC) AS d FROM {t}",
            "SELECT k % 2 AS p, first_value(id * 2 + 1) AS a, last_value(upper(s)) AS b, \
             first_value(id ORDER BY abs(v), id) AS c FROM {t} GROUP BY k % 2 ORDER BY p",
            "SELECT k, first_value(id) AS a, last_value(id) AS b, first_value(id ORDER BY v, id) AS c \
             FROM (SELECT * FROM {t} ORDER BY id DESC LIMIT 60) GROUP BY k ORDER BY k",
            // DataFusion sorts for the clause of the list, and the other calls read that order.
            "SELECT k, array_agg(id ORDER BY id) AS a, first_value(v) AS b, string_agg(s, ',') AS c, \
             last_value(id ORDER BY id) AS d FROM {t} GROUP BY k ORDER BY k",
            "SELECT array_agg(id ORDER BY id DESC) AS a, first_value(v) AS b, last_value(v) AS c FROM {t}",
        ])
        .await;
    // The branches differ only in the sort below the aggregate.
    let picked = |keys: &str, order: &str| {
        format!(
            "SELECT k, first_value(id ORDER BY c) AS p FROM (SELECT k, id, {order} AS c FROM {{t}} WHERE {keys}) \
             GROUP BY k"
        )
    };
    let branches = format!(
        "SELECT * FROM (SELECT 1 AS n, * FROM ({}) UNION ALL SELECT 2 AS n, * FROM ({})) ORDER BY n, k",
        picked("k < 3", "id"),
        picked("k < 4", "-id"),
    );
    sessions.assert_parity(&[branches.as_str()]).await;
    sessions.close().await;
}

/// The tables `s1` and `t` with one row per `id` in no useful order, the empty
/// table `e`, the small table `n` with some of the rows, and two tables
/// declared `WITH ORDER (id)`: `so`, whose first column is `id`, and `sz`,
/// whose last one is.
async fn sessions_with_ordered_tables() -> Sessions {
    const ROWS: i64 = 1500;
    let table = |id: fn(i64) -> i64| {
        let column = |value: fn(i64) -> Option<i64>| {
            Arc::new((0..ROWS).map(|row| value(id(row))).collect::<Int64Array>()) as ArrayRef
        };
        RecordBatch::try_from_iter_with_nullable([
            ("id", column(Some), false),
            ("k", column(|id| (id % 11 != 3).then_some(id % 7)), true),
            ("o", column(|id| Some(id * 13 % 17)), true),
            ("v", column(|id| (id % 13 != 5).then_some(id * 7919 % 211 - 100)), true),
        ])
        .unwrap()
    };
    let shuffled = table(|row| row * 877 % ROWS);
    let tables = [
        ("s1", vec![shuffled.clone()]),
        ("t", vec![shuffled.clone()]),
        ("e", vec![shuffled.slice(0, 0)]),
        ("n", vec![shuffled.slice(0, 160)]),
    ];
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;
    let ordered = table(|row| row);
    for (name, batch) in [("so", ordered.clone()), ("sz", ordered.project(&[2, 3, 0]).unwrap())] {
        let path = sessions._directory.path().join(format!("{name}.parquet"));
        write(&path, &batch);
        for context in [&sessions.gpu, &sessions.cpu] {
            let options =
                ParquetReadOptions { file_sort_order: vec![vec![col("id").sort(true, false)]], ..Default::default() };
            context.register_parquet(name, path.to_str().unwrap(), options).await.unwrap();
        }
    }
    sessions
}

/// DataFusion plans the sort of a collected list below the probe side of a join,
/// and carries a declared order through `DISTINCT`. The native join and
/// aggregate emit rows in another order, so a call with a clause needs a sort
/// above them, also beside a call without one.
#[tokio::test]
async fn ordered_calls_beside_unordered_ones_sort_above_joins_and_distinct() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = sessions_with_ordered_tables().await;
    let mut queries = vec![
        "SELECT k, array_agg(id ORDER BY v, id) AS a1, first_value(o) AS a2 FROM s1 \
         WHERE id IN (SELECT id * 2 FROM s1) GROUP BY k ORDER BY k"
            .to_string(),
        "SELECT first_value(c ORDER BY i), last_value(c ORDER BY i), first_value(c) \
         FROM (SELECT DISTINCT id AS i, id * 10 AS c FROM so)"
            .to_string(),
        "SELECT o, array_agg(i ORDER BY i) AS a, last_value(i) AS b, string_agg(CAST(i AS VARCHAR), ',') AS c \
         FROM (SELECT DISTINCT id AS i, o FROM so) GROUP BY o ORDER BY o"
            .to_string(),
    ];
    let inputs = [
        "(SELECT x.* FROM {t} x JOIN {t} y ON x.id = y.id)",
        "(SELECT x.* FROM {t} x JOIN {t} y ON x.id = y.id * 2 WHERE x.v > y.o)",
        "(SELECT x.* FROM {t} x LEFT JOIN {t} y ON x.id = y.id AND y.o > 3)",
        "(SELECT * FROM {t} WHERE id IN (SELECT id * 2 FROM {t}))",
        "(SELECT * FROM {t} WHERE id NOT IN (SELECT id * 2 FROM {t}))",
    ];
    for input in inputs {
        for (keys, group) in [("k, ", " GROUP BY k ORDER BY k"), ("", "")] {
            for calls in [
                "array_agg(id ORDER BY v, id) AS a, first_value(id) AS b, last_value(o) AS c",
                "first_value(o) FILTER (WHERE o > 2) AS a, array_agg(id ORDER BY v DESC, id) AS b, array_agg(v) AS c",
                "string_agg(CAST(id AS VARCHAR), ',' ORDER BY o, id DESC) AS a, first_value(v) IGNORE NULLS AS b, \
                 last_value(id ORDER BY o, id DESC) AS c",
            ] {
                queries.push(format!("SELECT {keys}{calls} FROM {input}{group}"));
            }
        }
    }
    sessions.assert_parity(&queries.iter().map(String::as_str).collect::<Vec<_>>()).await;
    sessions.close().await;
}

/// DataFusion plans no sort for an `ORDER BY` that the declared order of a
/// table already gives, also through its `DISTINCT` and the probe side of its
/// hash joins. The native operators do not keep that order, so a limit above
/// them, or the query result, needs a sort. The key may be missing from the
/// output of the limit, of the join, or of the scan.
#[tokio::test]
async fn limits_and_results_follow_an_order_datafusion_plans_without_a_sort() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = sessions_with_ordered_tables().await;
    let mut queries = Vec::new();
    for table in ["so", "s1"] {
        // Each input has one row per `id`.
        for input in [
            format!("(SELECT DISTINCT id, k, o FROM {table})"),
            format!("(SELECT id, max(k) AS k, sum(o) AS o FROM {table} GROUP BY id)"),
            format!("(SELECT id, max(k) AS k, sum(o) AS o FROM {table} GROUP BY id HAVING sum(o) > 3)"),
            format!("(SELECT x.id, y.k, x.o FROM {{t}} y JOIN {table} x ON y.id = x.o)"),
            format!("(SELECT x.id, y.k, x.o FROM {table} x LEFT JOIN {{t}} y ON y.id = x.o + 1495)"),
            format!("(SELECT x.id, y.k, x.o FROM {{t}} y RIGHT JOIN {table} x ON y.id = x.o + 1495)"),
            format!("(SELECT id, k, o FROM {table} WHERE id IN (SELECT id * 2 FROM {{t}}))"),
            format!("(SELECT id, k, o FROM {table} WHERE id NOT IN (SELECT id * 2 FROM {{t}}))"),
            format!("(SELECT id * 2 AS id, k, o FROM {table} UNION ALL SELECT id * 2 + 1, k, o FROM {{t}})"),
            "(SELECT id, k, row_number() OVER () AS o FROM (SELECT DISTINCT id, k FROM so) d)".to_string(),
        ] {
            for limit in ["LIMIT 20", "LIMIT 20 OFFSET 7", ""] {
                queries.push(format!("SELECT id, k, o FROM {input} q ORDER BY id {limit}"));
                queries.push(format!("SELECT o FROM {input} q ORDER BY id {limit}"));
                queries.push(format!(
                    "SELECT sum(o), sum(k), count(*) FROM (SELECT o, k FROM {input} q ORDER BY id {limit}) l"
                ));
            }
        }
    }
    queries.extend(
        [
            // The scan applies the limit itself. A filter by the keys of the
            // small table in the reader would let the limit keep other rows.
            "SELECT count(*), sum(y.o) FROM (SELECT id FROM so ORDER BY id LIMIT 300) q JOIN n y ON y.id = q.id",
            "SELECT count(*), sum(q.o) FROM (SELECT id, o FROM so ORDER BY id LIMIT 300) q WHERE id IN (SELECT id FROM n)",
            // The key is in no output below the limit.
            "SELECT o FROM sz WHERE id IN (SELECT id * 2 FROM {t}) ORDER BY id LIMIT 20",
            "SELECT o FROM sz WHERE id IN (SELECT id * 2 FROM {t}) ORDER BY id",
            "SELECT sum(o) FROM (SELECT o FROM sz WHERE id NOT IN (SELECT id * 2 FROM {t}) ORDER BY id LIMIT 20) q",
            "SELECT y.i, x.o FROM (SELECT id AS i FROM {t}) y JOIN sz x ON y.i = x.o ORDER BY x.id LIMIT 20",
            "SELECT y.id, x.o FROM (SELECT id FROM {t}) y JOIN sz x ON y.id = x.o ORDER BY x.id LIMIT 20",
            "SELECT y.i, x.o FROM (SELECT id AS i FROM {t}) y \
             JOIN (SELECT x.o, x.id FROM {t} z JOIN sz x ON z.id = x.o) x ON y.i = x.o ORDER BY x.id LIMIT 20",
            // Rows of one probe row follow the build side's order.
            "SELECT o1, o2 FROM (SELECT y.o AS o1, y.id AS i1, x.v AS o2, x.id AS i2 FROM sz y JOIN sz x ON y.o = x.v) q \
             ORDER BY i2, i1 LIMIT 300",
            // A limit above a limit.
            "SELECT id, k FROM (SELECT * FROM (SELECT DISTINCT id, k, o FROM so) d ORDER BY id LIMIT 150) q \
             WHERE o > 3 ORDER BY id LIMIT 20 OFFSET 7",
        ]
        .map(str::to_string),
    );
    sessions.assert_parity(&queries.iter().map(String::as_str).collect::<Vec<_>>()).await;
    sessions.close().await;
}

/// Registers one table per declared order over the same rows, which are in all
/// of these orders: `s3 (g, h, id)`, `sts (ts)`, `sx (x)` and `sb (b)`. `sd` has
/// them back to front and declares `(g DESC, id DESC)`.
async fn register_tables_in_several_orders(sessions: &Sessions) {
    let rows = |ids: Vec<i64>| {
        let column = |value: fn(&i64) -> i64| Arc::new(ids.iter().map(value).collect::<Int64Array>()) as ArrayRef;
        let hours = TimestampMicrosecondArray::from_iter_values(ids.iter().map(|id| id * 3_600_000_000));
        let eighths = Float64Array::from_iter_values(ids.iter().map(|id| *id as f64 / 8.0));
        let keys = BinaryArray::from_iter_values(ids.iter().map(|id| id.to_be_bytes()));
        let lists = ids.iter().map(|id| Some((0..id % 5).map(|element| Some(id + element)).collect::<Vec<_>>()));
        let lists = ListArray::from_iter_primitive::<Int64Type, _, _>(lists);
        RecordBatch::try_from_iter([
            ("g", column(|id| id / 500)),
            ("h", column(|id| id / 50)),
            ("id", column(|id| *id)),
            ("o", column(|id| id * 13 % 17)),
            ("ts", Arc::new(hours) as ArrayRef),
            ("x", Arc::new(eighths) as ArrayRef),
            ("b", Arc::new(keys) as ArrayRef),
            ("l", Arc::new(lists) as ArrayRef),
        ])
        .unwrap()
    };
    let up = rows((0..1500).collect());
    let down = rows((0..1500).rev().collect());
    let asc = |name: &str| col(name).sort(true, false);
    for (name, batch, order) in [
        ("s3", &up, vec![asc("g"), asc("h"), asc("id")]),
        ("sts", &up, vec![asc("ts")]),
        ("sx", &up, vec![asc("x")]),
        ("sb", &up, vec![asc("b")]),
        ("sd", &down, vec![col("g").sort(false, false), col("id").sort(false, false)]),
    ] {
        let path = sessions._directory.path().join(format!("{name}.parquet"));
        write(&path, batch);
        for context in [&sessions.gpu, &sessions.cpu] {
            let options = ParquetReadOptions { file_sort_order: vec![order.clone()], ..Default::default() };
            context.register_parquet(name, path.to_str().unwrap(), options).await.unwrap();
        }
    }
}

/// The order of a result has every key of its `ORDER BY`, with the direction
/// and the values DataFusion planned. A window in the plan sorts by other keys,
/// and the output can hold a coarser value of a key than the key itself.
#[tokio::test]
async fn results_have_every_key_of_an_order_datafusion_plans_without_a_sort() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = sessions_with_ordered_tables().await;
    register_tables_in_several_orders(&sessions).await;
    let mut queries = Vec::new();
    for limit in ["", " LIMIT 40 OFFSET 9"] {
        for query in [
            // The window reads its partitions in another order than the result.
            "SELECT g, id, row_number() OVER (PARTITION BY g ORDER BY id DESC NULLS LAST) r \
             FROM (SELECT DISTINCT g, id FROM sd) ORDER BY g DESC NULLS LAST, id DESC NULLS LAST",
            "SELECT q.g, q.id, sum(q.o) OVER (PARTITION BY q.g ORDER BY q.id DESC NULLS LAST) r \
             FROM (SELECT id * 2 AS i FROM {t}) y JOIN sd q ON y.i = q.id \
             ORDER BY q.g DESC NULLS LAST, q.id DESC NULLS LAST",
            // The window orders by fewer keys than the result.
            "SELECT g, h, id, rank() OVER (PARTITION BY g ORDER BY h) r \
             FROM (SELECT DISTINCT g, h, id FROM s3) ORDER BY g, h, id",
            // The output has a function of the key, which has more ties.
            "SELECT date_trunc('day', ts) AS d, id FROM (SELECT DISTINCT ts, id FROM sts) ORDER BY ts",
            "SELECT floor(x) AS f, id FROM (SELECT DISTINCT x, id FROM sx) ORDER BY x",
            "SELECT z.g, CAST(z.g AS INT) AS g1, z.h, z.o FROM (SELECT DISTINCT g, h, id, o FROM s3) z \
             ORDER BY z.g, z.h, z.id",
            // The mark column stands before the key that only the sort reads.
            "SELECT o, EXISTS (SELECT 1 FROM {t} WHERE {t}.id = q.o AND {t}.v > 0) AS m FROM s1 q ORDER BY id",
            "SELECT o, EXISTS (SELECT 1 FROM {t} WHERE {t}.id = q.o AND {t}.v > 0) AS m FROM s3 q ORDER BY g, h, id",
            "SELECT CASE WHEN o IN (SELECT id FROM {t}) THEN o ELSE -1 END AS m FROM s3 q ORDER BY g, h, id",
            "SELECT o FROM s3 q WHERE o IN (SELECT id FROM {t} WHERE v > 0) OR h = 3 ORDER BY g, h, id",
            // The window needs the leading keys of an order, not the last one.
            "SELECT q.id, rank() OVER (PARTITION BY q.g ORDER BY q.h) r \
             FROM (SELECT id * 2 AS i FROM {t}) y JOIN s3 q ON y.i = q.id ORDER BY q.g, q.h, q.id",
            // DataFusion states these orders by `y.i`, which equals `q.id`.
            "SELECT q.g, row_number() OVER (PARTITION BY q.g ORDER BY q.h, q.id) r \
             FROM (SELECT id * 2 AS i FROM {t}) y JOIN s3 q ON y.i = q.id ORDER BY q.g, q.h, q.id",
            "SELECT y.i, q.g, row_number() OVER (PARTITION BY q.g ORDER BY q.h, q.id) r \
             FROM (SELECT id * 2 AS i FROM {t}) y JOIN s3 q ON y.i = q.id ORDER BY q.g, q.h, q.id",
            "SELECT q.o, y.i + 1 AS n, rank() OVER (ORDER BY q.id) r \
             FROM (SELECT id * 2 AS i FROM {t}) y JOIN s1 q ON y.i = q.id ORDER BY q.id",
            "SELECT z.o, row_number() OVER (ORDER BY z.id) r \
             FROM (SELECT y.i, q.id, q.o FROM (SELECT id * 2 AS i FROM n) y JOIN so q ON y.i = q.id) z \
             WHERE z.o + z.i > 9 ORDER BY z.id",
            "SELECT z.n, row_number() OVER (ORDER BY z.id) r, rank() OVER (ORDER BY z.i) s \
             FROM (SELECT y.i, q.id, q.o + 1 AS n \
                   FROM (SELECT id * 2 AS i FROM n) y JOIN so q ON y.i = q.id) z \
             ORDER BY z.id",
        ] {
            queries.push(format!("{query}{limit}"));
        }
    }
    sessions.assert_parity(&queries.iter().map(String::as_str).collect::<Vec<_>>()).await;
    // Query planning does not take the declared order of a scan as the order a
    // window needs. The rejection names the window's input, not the join.
    let error = sessions
        .on_gpu(
            "SELECT w.r FROM (SELECT id, rank() OVER (PARTITION BY g ORDER BY h) r FROM s3) w JOIN n ON n.id = w.id",
        )
        .await
        .unwrap_err();
    assert!(error.contains("window input ordering") && !error.contains("HashJoinExec"), "{error}");
    sessions.close().await;
}

/// With filter pushdown on, a scan evaluates the conjuncts that DataFusion gives
/// it, and the filter above holds only the others.
#[tokio::test]
async fn a_scan_applies_its_own_predicate_below_another_filter() {
    let _serial = super::root_gpu_fixture::lock();
    for pushdown in [false, true] {
        let sessions = sessions_with_ordered_tables().await;
        // A table takes the option when it is registered.
        for context in [&sessions.gpu, &sessions.cpu] {
            let option = format!("SET datafusion.execution.parquet.pushdown_filters = {pushdown}");
            context.sql(&option).await.unwrap().collect().await.unwrap();
        }
        register_tables_in_several_orders(&sessions).await;
        let split = "SELECT count(*), sum(id) FROM s3 WHERE o > 11 AND cardinality(l) = 3";
        let plan = sessions.cpu.sql(split).await.unwrap().create_physical_plan().await.unwrap();
        let plan = displayable(plan.as_ref()).indent(false).to_string();
        let filter = plan.lines().find(|line| line.contains("FilterExec")).unwrap_or_default();
        assert_eq!(filter.contains("o@"), !pushdown, "{plan}");
        sessions
            .assert_parity(&[
                split,
                "SELECT id, o + 1 AS p FROM s3 WHERE o > 11 AND cardinality(l) = 3 ORDER BY id",
                "SELECT cardinality(l) AS c, count(*) FROM s3 WHERE id % 3 = 1 AND o > 3 AND l[1] > 700 \
                 GROUP BY cardinality(l) ORDER BY c",
                "SELECT count(*), max(id) FROM s3 WHERE cardinality(l) = 3",
                // The limit counts the rows that the predicate of the scan admits.
                "SELECT count(*), max(z.id) FROM (SELECT id, o FROM sts WHERE o > 11 ORDER BY ts LIMIT 50) z \
                 WHERE z.id > 60",
                "SELECT count(*), max(z.id) FROM (SELECT id, o FROM sts WHERE o > 11 ORDER BY ts LIMIT 50) z \
                 WHERE z.o > 11 AND z.id > 60",
                "SELECT z.id FROM (SELECT id, l FROM sts WHERE o > 11 ORDER BY ts LIMIT 50) z \
                 WHERE cardinality(z.l) = 3 ORDER BY z.id",
                "SELECT x.id, y.k FROM {t} y JOIN s3 x ON x.id = y.id WHERE x.o > 11 AND cardinality(x.l) = 3 \
                 ORDER BY x.id",
            ])
            .await;
        sessions.close().await;
    }
}

/// With this option DataFusion reads an ascending table back to front instead of
/// sorting it, also below a limit. The native reader reads forward.
#[tokio::test]
async fn descending_orders_over_a_reversed_scan_return_the_last_rows() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = sessions_with_ordered_tables().await;
    // A table takes the option when it is registered.
    for context in [&sessions.gpu, &sessions.cpu] {
        let option = "SET datafusion.execution.parquet.enable_exact_reverse_scan = true";
        context.sql(option).await.unwrap().collect().await.unwrap();
    }
    register_tables_in_several_orders(&sessions).await;
    let reversed = "SELECT id, o FROM sts ORDER BY ts DESC LIMIT 20";
    let plan = sessions.cpu.sql(reversed).await.unwrap().create_physical_plan().await.unwrap();
    let plan = displayable(plan.as_ref()).indent(false).to_string();
    assert!(plan.contains("reverse_rows=true") && !plan.contains("SortExec"), "{plan}");
    sessions
        .assert_parity(&[
            reversed,
            "SELECT ts, o FROM sts ORDER BY ts DESC",
            "SELECT o FROM sts ORDER BY ts DESC LIMIT 20 OFFSET 5",
            "SELECT sum(o), sum(id), count(*) FROM (SELECT o, id FROM sts ORDER BY ts DESC LIMIT 100) q",
            "SELECT o + 1 AS p, id FROM sx WHERE o > 3 ORDER BY x DESC LIMIT 20",
            "SELECT o, g FROM s3 ORDER BY g DESC, h DESC, id DESC LIMIT 20",
            "SELECT o FROM sd ORDER BY g NULLS FIRST, id NULLS FIRST LIMIT 20",
            "SELECT x.o, x.id FROM {t} y JOIN sts x ON y.id = x.id ORDER BY x.ts DESC LIMIT 20",
            "SELECT o, rank() OVER (ORDER BY ts DESC) AS r FROM sts ORDER BY ts DESC LIMIT 20",
        ])
        .await;
    sessions.close().await;
}

/// A literal can hold the text DataFusion prints for a reversed scan. The scan
/// has it in its predicate, in the predicate it prunes row groups with, and,
/// with the filter pushed into the scan, in a condition on a partition column.
#[tokio::test]
async fn literals_do_not_turn_a_scan_back_to_front() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = sessions_with_ordered_tables().await;
    let directory = sessions._directory.path().join("sp");
    let directory = directory.to_str().unwrap();
    let marker = ", reverse_rows=true";
    let rows = format!(
        "SELECT id, CASE WHEN id % 3 = 0 THEN '{marker}' ELSE 'b' END AS s, id % 2 AS p FROM so WHERE id < 300"
    );
    let copy = format!("COPY ({rows}) TO '{directory}/' STORED AS PARQUET PARTITIONED BY (p)");
    sessions.cpu.sql(&copy).await.unwrap().collect().await.unwrap();
    for pushdown in [false, true] {
        for context in [&sessions.gpu, &sessions.cpu] {
            for statement in [
                "DROP TABLE IF EXISTS sp".to_string(),
                format!("SET datafusion.execution.parquet.pushdown_filters = {pushdown}"),
                format!(
                    "CREATE EXTERNAL TABLE sp (id BIGINT, s VARCHAR, p VARCHAR) STORED AS PARQUET \
                     PARTITIONED BY (p) LOCATION '{directory}/'"
                ),
            ] {
                context.sql(&statement).await.unwrap().collect().await.unwrap();
            }
        }
        let pruned = format!("SELECT count(*), sum(id) FROM sp WHERE s = '{marker}'");
        let plan = sessions.cpu.sql(&pruned).await.unwrap().create_physical_plan().await.unwrap();
        let plan = displayable(plan.as_ref()).indent(false).to_string();
        assert!(plan.split_once("pruning_predicate=").is_some_and(|(_, text)| text.contains(marker)), "{plan}");
        sessions
            .assert_parity(&[
                &pruned,
                &format!("SELECT id, s FROM sp WHERE s = '{marker}' ORDER BY id DESC LIMIT 20"),
                &format!("SELECT count(*), sum(id) FROM sp WHERE s <> '{marker}' AND id > 20"),
                &format!("SELECT count(*), sum(id) FROM sp WHERE p <> '{marker}'"),
                &format!("SELECT count(*), sum(id) FROM sp WHERE p = '{marker}' OR id < 40"),
            ])
            .await;
    }
    sessions.close().await;
}

/// DataFusion also declares an order for a query without an `ORDER BY`. The GPU
/// plan does not restore it, so it has no sort, reads no key for one, and does
/// not need the key to have a type that the native sort supports.
#[tokio::test]
async fn results_without_an_order_by_are_not_sorted() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = sessions_with_ordered_tables().await;
    register_tables_in_several_orders(&sessions).await;
    let join = "SELECT q.o FROM (SELECT id * 2 AS i FROM s1) y JOIN sb q ON y.i = q.id";
    for (query, ordered) in [
        (join.to_string(), false),
        ("SELECT x.o FROM sz x WHERE x.o IN (SELECT id FROM n)".to_string(), false),
        ("SELECT x.o FROM sz x WHERE x.o IN (SELECT id FROM n) ORDER BY x.id".to_string(), true),
        ("SELECT DISTINCT id, k FROM so".to_string(), false),
        ("SELECT DISTINCT id, k FROM so ORDER BY id".to_string(), true),
    ] {
        // The attempt and the session alone plan the query the same way.
        let explain = format!("EXPLAIN {query}");
        let in_attempt = sessions.on_gpu(&explain).await.unwrap().join("\n");
        let in_session = render(&sessions.gpu.sql(&explain).await.unwrap().collect().await.unwrap()).join("\n");
        assert_eq!(in_attempt.contains("Sort: ["), ordered, "{query}\n{in_attempt}");
        assert_eq!(in_session.contains("Sort: ["), ordered, "{query}\n{in_session}");
        let plan = sessions.gpu.sql(&query).await.unwrap().create_physical_plan().await.unwrap();
        assert!(ordered || plan.properties().output_ordering().is_none(), "{query}");
        let mut actual = sessions.on_gpu(&query).await.unwrap();
        let mut expected = sessions.on_cpu(&query).await.unwrap();
        if !ordered {
            actual.sort();
            expected.sort();
        }
        assert_eq!(actual, expected, "{query}");
    }
    let error = sessions.on_gpu(&format!("{join} ORDER BY q.b")).await.unwrap_err();
    assert!(error.contains("sort_key column `b`"), "{error}");
    sessions.close().await;
}

/// A table that plans a query of its own session, whose sorts the plan of the
/// outer query does not show.
#[derive(Debug)]
struct PlannedByAnotherSession {
    schema: SchemaRef,
    plan: Arc<dyn ExecutionPlan>,
}

#[async_trait]
impl TableProvider for PlannedByAnotherSession {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&[usize]>,
        _filters: &[Expr],
        _limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>, DataFusionError> {
        let indices = projection.map_or_else(|| (0..self.schema.fields().len()).collect(), <[usize]>::to_vec);
        let projection = ProjectionExprs::from_indices(&indices, &self.schema);
        Ok(Arc::new(ProjectionExec::try_new(projection.iter().cloned(), Arc::clone(&self.plan))?))
    }
}

/// A limit returns any rows of a statement that sorts nothing. An `ORDER BY`
/// anywhere in the query, also one DataFusion removes, gives a limit its order.
#[tokio::test]
async fn limits_without_an_order_by_are_not_sorted() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = sessions_with_ordered_tables().await;
    let join = "SELECT q.o, d.v FROM n d JOIN so q ON d.id = q.o";
    for (query, rows) in [
        (format!("{join} LIMIT 10"), 10),
        (format!("{join} LIMIT 10 OFFSET 5"), 10),
        (format!("SELECT o + 1 AS p FROM ({join} LIMIT 10) l WHERE o >= 0"), 10),
        ("SELECT DISTINCT id, k FROM so LIMIT 20".to_string(), 20),
        ("SELECT id, k, sum(o) FROM so GROUP BY id, k LIMIT 20".to_string(), 20),
        (format!("({join} LIMIT 3) UNION ALL ({join} LIMIT 4)"), 7),
    ] {
        let plan = sessions.on_gpu(&format!("EXPLAIN {query}")).await.unwrap().join("\n");
        assert!(!plan.contains("Sort: ["), "{query}\n{plan}");
        // The first line has the column types.
        assert_eq!(sessions.on_gpu(&query).await.unwrap().len(), rows + 1, "{query}");
    }
    // Only the query with a sort reads its key, `q.id`.
    let ordered = format!("{join} ORDER BY q.id LIMIT 10");
    for (query, sorted) in
        [(format!("{join} LIMIT 10"), false), (format!("SELECT sum(o), sum(v) FROM ({ordered}) l"), true)]
    {
        let plan = sessions.on_gpu(&format!("EXPLAIN {query}")).await.unwrap().join("\n");
        assert_eq!(plan.contains("Sort: ["), sorted, "{query}\n{plan}");
        assert_eq!(plan.contains("read_columns=1"), !sorted, "{query}\n{plan}");
    }

    // The native `DISTINCT` does not keep the order of the scan.
    let distinct = "SELECT DISTINCT id, o, v FROM so";
    let first = format!("{distinct} ORDER BY id LIMIT 10");
    let foreign = sessions.cpu.sql(&first).await.unwrap().create_physical_plan().await.unwrap();
    assert!(!displayable(foreign.as_ref()).indent(false).to_string().contains("SortExec"));
    for context in [&sessions.gpu, &sessions.cpu] {
        let table = PlannedByAnotherSession { schema: foreign.schema(), plan: Arc::clone(&foreign) };
        context.register_table("foreign_rows", Arc::new(table)).unwrap();
        context.sql(&format!("CREATE VIEW first_rows AS {first}")).await.unwrap().collect().await.unwrap();
    }
    sessions
        .assert_parity(&[
            &format!("SELECT sum(o), sum(v), count(*) FROM ({first}) l"),
            &format!("SELECT count(*), sum(y.v) FROM ({first}) q JOIN {{t}} y ON y.id = q.o"),
            &format!(
                "SELECT count(*), sum(o) FROM (({first}) UNION ALL ({distinct} WHERE v > 0 ORDER BY id LIMIT 7)) l"
            ),
            &format!("SELECT count(*) FROM {{t}} WHERE id < (SELECT sum(o) FROM ({first}) l)"),
            &format!("SELECT count(*), sum(v) FROM {{t}} WHERE id IN (SELECT o FROM ({first}) l)"),
            &format!("WITH q AS ({distinct} ORDER BY id) SELECT sum(o), sum(v) FROM (SELECT * FROM q LIMIT 10) l"),
            "SELECT sum(o), sum(k) FROM (SELECT DISTINCT ON (id) id, o, k FROM so ORDER BY id LIMIT 10) l",
            "SELECT sum(o), sum(v), count(*) FROM first_rows",
            "SELECT sum(o), sum(v), count(*) FROM foreign_rows",
        ])
        .await;
    sessions.close().await;
}

/// A GPU table function returns rows in no order. Vertex `n` of a path is at
/// distance `n` from its start, so a table of the vertices gives the expected
/// rows.
#[cfg(feature = "cugraph")]
#[tokio::test]
async fn limits_follow_the_planned_order_over_a_gpu_table_function() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = sessions_with_ordered_tables().await;
    let state = SessionStateBuilder::new_from_existing(sessions.gpu.state());
    let state = state.try_with_cugraph_sql(CugraphSqlConfig::default()).unwrap().build();
    let sessions = Sessions { gpu: SessionContext::new_with_state(state), ..sessions };
    let mut cases = Vec::new();
    for table in ["so", "s1"] {
        let path = format!("(SELECT id AS src, id + 1 AS dst FROM {table} WHERE id < 1499)");
        let function = format!("cugraph_bfs(edges => {path}, source_vertex => 0)");
        for limit in ["LIMIT 20", "LIMIT 20 OFFSET 7"] {
            for query in [
                format!("SELECT vertex, distance FROM {{f}} f ORDER BY vertex {limit}"),
                format!("SELECT distance FROM {{f}} f ORDER BY vertex DESC {limit}"),
                format!("SELECT sum(distance), count(*) FROM (SELECT distance FROM {{f}} f ORDER BY vertex {limit}) q"),
                format!("SELECT f.distance, x.o FROM {{f}} f JOIN {table} x ON f.vertex = x.o ORDER BY x.id {limit}"),
                format!(
                    "SELECT sum(distance), sum(id) FROM (SELECT f.distance, x.id FROM {{f}} f \
                     JOIN {table} x ON f.vertex = x.o ORDER BY x.id {limit}) q"
                ),
            ] {
                let expected = query.replace("{f}", "(SELECT id AS vertex, id AS distance FROM s1)");
                cases.push((query.replace("{f}", &function), expected));
            }
        }
    }
    let cases = cases.iter().map(|(gpu, cpu)| (gpu.as_str(), cpu.as_str())).collect::<Vec<_>>();
    sessions.assert_equivalent(&cases).await;
    sessions.close().await;
}

/// A masked copy of each argument would take more than half of this limit, and
/// the state of a first or last value cannot be merged across row chunks. The
/// calls mask one row position instead, so they run in one pass.
#[tokio::test]
async fn filtered_first_and_last_values_run_in_one_pass_over_many_columns() {
    let _serial = super::root_gpu_fixture::lock();
    const ROWS: i64 = 1_200_000;
    const COLUMNS: usize = 10;
    let mut columns: Vec<(String, ArrayRef)> = vec![
        ("id".to_string(), Arc::new(Int64Array::from_iter_values(0..ROWS))),
        ("k".to_string(), Arc::new((0..ROWS).map(|row| Some((row % 7) as i32)).collect::<Int32Array>())),
        ("b".to_string(), Arc::new((0..ROWS).map(|row| Some(row % 1000 > 500)).collect::<BooleanArray>())),
    ];
    for column in 0..COLUMNS {
        let values = (0..ROWS).map(|row| Some(i128::from(row % 997) + column as i128)).collect::<Decimal128Array>();
        columns.push((format!("m{column}"), Arc::new(values.with_precision_and_scale(30, 2).unwrap())));
    }
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let empty = vec![batch.slice(0, 0)];
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let profile = GpuDeviceProfile::new(0).with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 1 << 30 });
    let sessions = Sessions::over(builder, profile, &[("t", vec![batch]), ("e", empty)]).await;
    let calls = (0..COLUMNS)
        .map(|column| {
            format!(
                "first_value(m{column} ORDER BY id) FILTER (WHERE b) AS a{column}, \
                 last_value(m{column} ORDER BY id) FILTER (WHERE b) AS b{column}"
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let global = format!("SELECT {calls} FROM {{t}}");
    let grouped = format!("SELECT k, {calls} FROM {{t}} GROUP BY k ORDER BY k");
    sessions.assert_parity(&[global.as_str(), grouped.as_str()]).await;
    sessions.close().await;
}

/// List columns and narrow decimals have no native kernel of their own, but the
/// selected row is copied with them.
#[tokio::test]
async fn first_and_last_values_copy_carried_columns() {
    let _serial = super::root_gpu_fixture::lock();
    let rows = 0..90_usize;
    let embeddings = rows.clone().map(|row| {
        nullable(
            row,
            2,
            (0..3).map(|element| nullable(row + element, 3, (row * 3 + element) as f32)).collect::<Vec<_>>(),
        )
    });
    let prices = rows.clone().map(|row| nullable(row, 4, row as i64 * 7919 - 50_000)).collect::<Decimal64Array>();
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("id", Arc::new(rows.clone().map(|row| Some((row * 77 % 90) as i64)).collect::<Int64Array>())),
        ("k", Arc::new(rows.map(|row| nullable(row, 1, (row % 5) as i32)).collect::<Int32Array>())),
        ("e", Arc::new(FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(embeddings, 3))),
        ("p", Arc::new(prices.with_precision_and_scale(12, 2).unwrap())),
    ];
    let batch =
        RecordBatch::try_from_iter_with_nullable(columns.into_iter().map(|(name, column)| (name, column, true)));
    let batch = batch.unwrap();
    let builder = || GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);

    let sessions = Sessions::over(builder(), GpuDeviceProfile::new(0), &list_tables()).await;
    sessions
        .assert_parity(&[
            "SELECT DISTINCT ON (k) k, id, s, li, lf, ls, lb, ll FROM {t} ORDER BY k, id DESC",
            "SELECT k, first_value(li ORDER BY id) AS a, last_value(ls ORDER BY id) FILTER (WHERE id % 3 = 0) AS b, \
             first_value(ls ORDER BY id) IGNORE NULLS AS c FROM {t} GROUP BY k ORDER BY k",
            "SELECT first_value(li ORDER BY id) AS a, last_value(ll ORDER BY id) AS b, \
             first_value(lb ORDER BY id) FILTER (WHERE id < 0) AS c FROM {t}",
        ])
        .await;
    sessions.close().await;

    let tables = [("t", vec![batch.clone()]), ("e", vec![batch.slice(0, 0)])];
    let sessions = Sessions::over(builder(), GpuDeviceProfile::new(0), &tables).await;
    sessions
        .assert_parity(&[
            "SELECT DISTINCT ON (k) k, id, e, p FROM {t} ORDER BY k, id",
            "SELECT first_value(e ORDER BY id) AS a, last_value(p ORDER BY id) AS b, \
             first_value(e ORDER BY id) IGNORE NULLS AS c, first_value(p ORDER BY id) IGNORE NULLS AS d FROM {t}",
        ])
        .await;
    sessions.close().await;
}

/// DataFusion plans a subquery predicate that is a value, and not a filter, as
/// a mark join. The mark can be the only column the parent reads.
#[tokio::test]
async fn projected_subquery_predicates_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            "SELECT id, EXISTS (SELECT 1 FROM {t} r WHERE r.o = l.id) AS m FROM {t} l ORDER BY id",
            "SELECT id, id IN (SELECT id * 3 FROM {t}) AS m FROM {t} ORDER BY id",
            "SELECT count(*) FILTER (WHERE m) AS n, count(*) AS c \
             FROM (SELECT id IN (SELECT id * 3 FROM {t}) AS m FROM {t})",
            "SELECT m, count(*) AS n FROM (SELECT EXISTS (SELECT 1 FROM {t} r WHERE r.o = l.id) AS m FROM {t} l) \
             GROUP BY m ORDER BY m",
        ])
        .await;
    sessions.close().await;
}

/// The decoded strings exceed one aggregate partition (128 MiB under this
/// limit), so the rows cross source chunks and hash partitions on the way.
#[tokio::test]
async fn whole_group_aggregates_keep_row_order_across_files_and_partitions() {
    let _serial = super::root_gpu_fixture::lock();
    const FILES: usize = 3;
    const FILE_ROWS: usize = 16_384;
    let texts = (0..8).map(|text| format!("{text}").repeat(4096)).collect::<Vec<_>>();
    let files = (0..FILES)
        .map(|file| {
            let rows = file * FILE_ROWS..(file + 1) * FILE_ROWS;
            RecordBatch::try_from_iter([
                ("id", Arc::new(Int64Array::from_iter_values(rows.clone().map(|row| row as i64))) as ArrayRef),
                (
                    "k",
                    Arc::new(rows.clone().map(|row| nullable(row, 1, (row * 31 % 97) as i32)).collect::<Int32Array>()),
                ),
                (
                    "f",
                    Arc::new(
                        rows.clone().map(|row| nullable(row, 4, (row * 37 % 1009) as f64)).collect::<Float64Array>(),
                    ),
                ),
                ("s", Arc::new(rows.clone().map(|row| nullable(row, 5, format!("s{row}"))).collect::<StringArray>())),
                ("wide", Arc::new(StringArray::from_iter_values(rows.map(|row| &texts[row % texts.len()])))),
            ])
            .unwrap()
        })
        .collect::<Vec<_>>();
    let empty = vec![files[0].slice(0, 0)];
    let limit = GpuDeviceMemoryLimit::Explicit { limit_bytes: 4 << 30 };
    let chunking = SourceChunking::try_new(256 << 20, 1, 3, 1).unwrap();
    let builder = GpuBackend::builder()
        .with_execution_mode(GpuExecutionMode::NativeRequired)
        .with_native_execution_config(NativeExecutionConfig::new(chunking));
    let profile = GpuDeviceProfile::new(0).with_memory_limit(limit);
    let sessions = Sessions::over(builder, profile, &[("t", files), ("e", empty)]).await;

    sessions
        .assert_parity(&[
            "SELECT k, array_agg(id) AS ids, string_agg(s, ',') AS texts, count(DISTINCT wide) AS wide,
                    percentile_cont(0.3) WITHIN GROUP (ORDER BY f) AS p FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, array_agg(id) FILTER (WHERE id % 3 = 0) AS ids, max(wide) AS wide FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, array_agg(id ORDER BY f DESC, id) AS ids, max(wide) AS wide FROM {t} GROUP BY k ORDER BY k",
            "SELECT array_agg(id) AS ids, string_agg(s, '') AS texts, median(f) AS m FROM {t}",
            // The elements of a group are equal, because a join does not fix the order of its rows.
            "SELECT l.k, array_agg(r.k) AS ks, max(l.wide) AS wide FROM {t} l LEFT JOIN {t} r ON r.id = l.id
             GROUP BY l.k ORDER BY l.k",
            "SELECT DISTINCT ON (k) k, id, f, s, wide FROM {t} ORDER BY k, f DESC NULLS LAST, id",
            "SELECT k, first_value(id ORDER BY f, id) AS a, last_value(s ORDER BY f, id) FILTER (WHERE id % 3 = 0) AS b,
                    first_value(s ORDER BY f DESC, id DESC) IGNORE NULLS AS c, first_value(id ORDER BY f, id) AS d,
                    sum(id) AS e, max(wide) AS wide FROM {t} GROUP BY k ORDER BY k",
            "SELECT k, first_value(id) AS a, last_value(s) AS b, last_value(id) FILTER (WHERE id % 3 = 0) AS c,
                    first_value(id ORDER BY f DESC, id) AS d, max(wide) AS wide FROM {t} GROUP BY k ORDER BY k",
            "SELECT first_value(id) AS a, last_value(s) IGNORE NULLS AS b, last_value(id ORDER BY f, id) AS c,
                    first_value(wide ORDER BY f, id) AS d FROM {t}",
            "SELECT l.k, first_value(r.s ORDER BY l.f, l.id) AS a, last_value(l.wide ORDER BY l.f, l.id) AS b,
                    max(l.wide) AS wide FROM {t} l JOIN {t} r ON r.id = l.id GROUP BY l.k ORDER BY l.k",
        ])
        .await;
    sessions.close().await;
}

/// Aggregates DataFusion evaluates that have no native form name the reason
/// before anything runs.
#[tokio::test]
async fn aggregates_without_a_native_form_are_rejected_at_planning() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    let mut accepted = Vec::new();
    for (aggregate, reason) in [
        ("approx_percentile_cont_with_weight(o, 0.5) WITHIN GROUP (ORDER BY v)", "approx_percentile_cont_with_weight"),
        ("percentile_cont(m, 0.5)", "Decimal128(12, 2)"),
        ("median(m)", "Decimal128(12, 2)"),
        ("percentile_cont(DISTINCT v, 0.5)", "with DISTINCT"),
        ("sum(o), count(o), array_agg(DISTINCT v)", "with DISTINCT"),
        ("string_agg(DISTINCT s, ',')", "with DISTINCT"),
        ("array_agg(v ORDER BY id), array_agg(v ORDER BY o, id)", "with ORDER BY"),
        ("array_agg(v ORDER BY id), array_agg(v ORDER BY id DESC)", "with ORDER BY"),
        ("array_agg(v) IGNORE NULLS", "with IGNORE NULLS"),
        ("array_agg(ts)", "Timestamp(Microsecond)"),
        ("array_agg(d)", "Date32"),
        ("array_agg(m)", "Decimal128(12, 2)"),
        ("first_value(DISTINCT v ORDER BY v)", "with DISTINCT"),
        ("first_value(v ORDER BY id), last_value(v ORDER BY o, id)", "with ORDER BY"),
        ("first_value(v ORDER BY id), array_agg(v)", "array_agg without ORDER BY beside a call with ORDER BY"),
        ("last_value(v ORDER BY id), string_agg(s, ',')", "string_agg without ORDER BY beside a call with ORDER BY"),
        ("bit_xor(v)", "aggregate function bit_xor"),
    ] {
        match sessions.on_gpu(&format!("SELECT {aggregate} AS r FROM t")).await {
            Err(error) if error.contains(reason) => {},
            Err(error) => accepted.push(format!("{aggregate}: expected `{reason}` in {error}")),
            Ok(_) => accepted.push(format!("{aggregate}: ran")),
        }
    }
    for sql in [
        "SELECT k, array_agg(v) AS a, stddev(v) AS s FROM t GROUP BY k",
        "SELECT k, o, array_agg(v) AS a FROM t GROUP BY ROLLUP (k, o)",
        "SELECT k, first_value(v ORDER BY id) AS a, stddev(v) AS s FROM t GROUP BY k",
        "SELECT k, o, first_value(v ORDER BY id) AS a FROM t GROUP BY ROLLUP (k, o)",
        "SELECT k, string_agg(s, ',') OVER (PARTITION BY k) AS a FROM t",
        "SELECT k, array_agg(s) OVER (PARTITION BY k) AS a FROM t",
        "SELECT array_agg(v) AS a FROM (SELECT v FROM t UNION ALL SELECT v FROM t)",
    ] {
        match sessions.on_gpu(sql).await {
            Err(error) if ["array_agg", "string_agg", "first_value"].iter().any(|name| error.contains(name)) => {},
            Err(error) => accepted.push(format!("{sql}: {error}")),
            Ok(_) => accepted.push(format!("{sql}: ran")),
        }
    }
    assert!(accepted.is_empty(), "{}", accepted.join("\n"));
    sessions.close().await;
}

/// Rows of `t` with a nested struct column whose NULLs sit at every level.
fn struct_fixture() -> RecordBatch {
    let rows = 0..ROWS;
    let nulls = |column: usize| rows.clone().map(|row| nullable(row, column, ()).is_some()).collect::<Vec<bool>>();
    let inner = StructArray::new(
        Fields::from(vec![
            Field::new("score", DataType::Float64, true),
            Field::new("at", DataType::Timestamp(TimeUnit::Microsecond, None), false),
        ]),
        vec![
            Arc::new(rows.clone().map(|row| nullable(row, 2, row as f64 / 4.0)).collect::<Float64Array>()),
            Arc::new(TimestampMicrosecondArray::from_iter_values(rows.clone().map(|row| row as i64 * 1_000_000_007))),
        ],
        Some(nulls(4).into()),
    );
    let tags =
        ListArray::from_iter_primitive::<Int32Type, _, _>(rows.clone().map(|row| nullable(row, 6, [Some(row as i32)])));
    let payload = StructArray::new(
        Fields::from(vec![
            Field::new("user", DataType::Int64, false),
            Field::new("country", DataType::Utf8, true),
            Field::new("inner", inner.data_type().clone(), true),
            Field::new("tags", tags.data_type().clone(), true),
        ]),
        vec![
            Arc::new(Int64Array::from_iter_values(rows.clone().map(|row| (row % 17) as i64))),
            Arc::new(
                rows.clone().map(|row| nullable(row, 3, ["TW", "JP", "", "naïve"][row % 4])).collect::<StringArray>(),
            ),
            Arc::new(inner),
            Arc::new(tags),
        ],
        Some(nulls(1).into()),
    );
    let country = StringArray::from_iter_values(rows.clone().map(|row| format!("c{row}")));
    RecordBatch::try_from_iter_with_nullable([
        ("id", Arc::new(Int64Array::from_iter_values(rows.clone().map(|row| row as i64))) as ArrayRef, false),
        ("payload", Arc::new(payload), true),
        ("country", Arc::new(country), false),
    ])
    .unwrap()
}

/// A field is null where any struct above it is null, and reads the same from
/// a projection, a filter, a join key or a group key.
#[tokio::test]
async fn struct_fields_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let batch = struct_fixture();
    let empty = vec![batch.slice(0, 0)];
    let files = vec![batch.slice(0, 100), batch.slice(100, ROWS - 100)];
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &[("t", files), ("e", empty)]).await;
    sessions
        .assert_parity(&[
            "SELECT id, payload.user, payload.country AS c, country, payload.inner.score, payload.inner.at FROM {t} \
             ORDER BY id",
            "SELECT id, country FROM {t} WHERE payload.country = 'TW' AND payload.inner.score > 3 ORDER BY id",
            "SELECT payload.inner.at FROM {t} WHERE payload.inner.score IS NULL AND id > 20 ORDER BY id",
            "SELECT payload.country AS c, count(*) AS n, sum(payload.user) AS s, max(payload.inner.score) AS m \
             FROM {t} GROUP BY payload.country ORDER BY c",
            "SELECT l.id, r.id AS r FROM {t} l JOIN {t} r ON l.payload.user = r.payload.user \
             WHERE r.payload.inner.at > '1970-01-02' ORDER BY l.id, r.id",
            "SELECT payload.user + id AS s FROM {t} WHERE id >= 200 ORDER BY id",
            "SELECT payload.user AS u FROM {t} ORDER BY payload.inner.score DESC NULLS LAST, id LIMIT 7",
            "SELECT count(payload.inner.score) AS n, count(payload.country) AS c FROM {t}",
            "SELECT count(*) AS n FROM {t} WHERE payload.user < 0",
        ])
        .await;
    for (sql, reason) in [
        ("SELECT payload FROM t", "Struct"),
        ("SELECT id FROM t WHERE payload IS NOT NULL", "Struct"),
        ("SELECT payload.inner FROM t", "get_field"),
        ("SELECT payload.tags FROM t", "get_field"),
    ] {
        let error = sessions.on_gpu(sql).await.expect_err(sql);
        assert!(error.contains(reason), "{sql}: expected `{reason}` in {error}");
    }
    sessions.close().await;
}

/// A partition column keeps its value and declared position behind the fields
/// the scan adds, and a field name that could mean two columns is not read.
#[tokio::test]
async fn struct_fields_of_a_partitioned_table_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let batch = struct_fixture();
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let clash = RecordBatch::try_from_iter_with_nullable([
        ("payload", Arc::clone(batch.column(1)), true),
        ("payload.user", Arc::clone(batch.column(0)), false),
    ])
    .unwrap();
    let tables = [("t", vec![batch.clone()]), ("clash", vec![clash])];
    let sessions = Sessions::over(builder, GpuDeviceProfile::new(0), &tables).await;
    let directory = tempfile::tempdir().unwrap();
    for (region, rows) in [(1, batch.slice(0, 90)), (2, batch.slice(90, 150))] {
        let path = directory.path().join(format!("region={region}"));
        create_dir(&path).unwrap();
        write(&path.join("0.parquet"), &rows);
    }
    for context in [&sessions.gpu, &sessions.cpu] {
        let options = ParquetReadOptions::default().table_partition_cols(vec![("region".into(), DataType::Int32)]);
        context.register_parquet("p", directory.path().to_str().unwrap(), options).await.unwrap();
    }
    for sql in [
        "SELECT region, payload.country AS c, sum(payload.user) AS s FROM p GROUP BY region, payload.country \
         ORDER BY region, c",
        "SELECT id, region, payload.inner.score FROM p WHERE region = 2 AND payload.user = 3 ORDER BY id",
    ] {
        assert_eq!(sessions.on_gpu(sql).await.unwrap(), sessions.on_cpu(sql).await.unwrap(), "{sql}");
    }
    let error = sessions.on_gpu("SELECT get_field(payload, 'user') AS u FROM clash").await.unwrap_err();
    assert!(error.contains("get_field"), "{error}");
    sessions.close().await;
}

/// The rows of `table` with `li` unnested, which SQL plans only with nulls
/// dropped.
async fn unnest_li(
    session: &SessionContext,
    table: &str,
    null_handling: NullHandling,
) -> Result<Vec<RecordBatch>, DataFusionError> {
    let options = UnnestOptions::new().with_null_handling(null_handling);
    session
        .table(table)
        .await?
        .select_columns(&["id", "li", "s"])?
        .unnest_columns_with_options(&["li"], options)?
        .sort(vec![col("id").sort(true, false), col("li").sort(true, false)])?
        .collect()
        .await
}

/// `unnest` gives the rows DataFusion gives, under every operator that reads
/// them, and one without a native form names what blocks it.
#[tokio::test]
async fn unnest_matches_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let native = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let sessions = Sessions::over(native, GpuDeviceProfile::new(0), &list_tables()).await;
    sessions
        .assert_parity(&[
            "SELECT id, unnest(li) AS x FROM {t} ORDER BY id, x",
            "SELECT id, s, k, unnest(ls) AS x FROM {t} ORDER BY id, x",
            "SELECT id, ls, unnest(ll) AS x FROM {t} ORDER BY id, x",
            "SELECT unnest(lf) AS x, id FROM {t} ORDER BY id, x",
            "SELECT id, li, unnest(li) AS x FROM {t} ORDER BY id, x",
            "SELECT id, unnest(li) AS x, unnest(li) AS y FROM {t} ORDER BY id, x",
            "SELECT id, li[1] AS a, cardinality(ls) AS n, unnest(li) + 1 AS x FROM {t} ORDER BY id, x",
            "SELECT unnest(li) AS x FROM {t} ORDER BY x DESC NULLS LAST LIMIT 15",
            "SELECT id, unnest(li) AS x FROM {t} ORDER BY id DESC, x LIMIT 11 OFFSET 3",
            "SELECT count(*) AS n FROM (SELECT unnest(li) AS x FROM {t})",
            "SELECT count(*) AS n FROM (SELECT unnest(li) AS x, id FROM {t} LIMIT 17)",
            "SELECT count(*) AS n, count(x) AS c, sum(x) AS a, min(id) AS b FROM (SELECT id, unnest(li) AS x FROM {t})",
            "SELECT x, count(*) AS n, count(DISTINCT id) AS ids, max(s) AS s \
             FROM (SELECT id, s, unnest(ls) AS x FROM {t}) GROUP BY x ORDER BY x",
            "SELECT k, array_agg(x) AS xs FROM (SELECT k, unnest(li) AS x FROM {t}) GROUP BY k ORDER BY k",
            "SELECT k, median(x) AS a, min(id) AS b \
             FROM (SELECT k, id, unnest(li) AS x FROM {t}) GROUP BY k ORDER BY k",
            "SELECT id, x FROM (SELECT id, k, unnest(li) AS x FROM {t}) WHERE k = 2 AND x > 4 ORDER BY id, x",
            "SELECT u.id, u.x, o.s FROM (SELECT id, unnest(li) AS x FROM {t}) u JOIN {t} o ON u.x = o.id \
             ORDER BY u.id, u.x",
            "SELECT o.id, count(u.x) AS n FROM {t} o LEFT JOIN (SELECT id, unnest(ls) AS x FROM {t}) u \
             ON o.id = u.id AND u.x <> 'pear' GROUP BY o.id ORDER BY o.id",
            "SELECT id FROM {t} WHERE id IN (SELECT unnest(ll) / 1000000007 FROM {t}) ORDER BY id",
            "SELECT id, x, row_number() OVER (PARTITION BY id ORDER BY x) AS r \
             FROM (SELECT id, unnest(lb) AS x FROM {t}) ORDER BY id, r",
            "SELECT unnest(li) AS x FROM {t} UNION ALL SELECT k FROM {t} ORDER BY x",
            "SELECT k, unnest(ids) AS id FROM (SELECT k, array_agg(id) AS ids FROM {t} GROUP BY k) ORDER BY k, id",
            "SELECT id, x, unnest(ls) AS y FROM (SELECT id, ls, unnest(li) AS x FROM {t} WHERE id < 400) \
             ORDER BY id, x, y",
            "SELECT unnest([3, NULL, 1]) AS x ORDER BY x",
        ])
        .await;

    for table in ["t", "e"] {
        let on_gpu = unnest_li(&sessions.gpu, table, NullHandling::PreserveAndExpandEmpty).await.unwrap();
        let on_cpu = unnest_li(&sessions.cpu, table, NullHandling::PreserveAndExpandEmpty).await.unwrap();
        assert_eq!(render(&on_gpu), render(&on_cpu), "{table}");
    }
    let error = format!("{:?}", unnest_li(&sessions.gpu, "t", NullHandling::Preserve).await.unwrap_err());
    assert!(error.contains(r#"("blocking_kind", "unnest")"#), "{error}");

    for (sql, subject) in [
        ("SELECT unnest(li), unnest(ls) FROM t", "unnest of 2 list columns"),
        ("SELECT unnest(unnest(ls)) FROM (SELECT array_agg(ls) AS ls FROM t)", "unnest of a nested list"),
        (
            "SELECT unnest(a) FROM (SELECT array_agg(to_timestamp_seconds(id)) AS a FROM t)",
            "unnest of a list with type",
        ),
        ("SELECT unnest([1, 2, 3]) FROM t", "literal"),
    ] {
        let error = sessions.on_gpu(sql).await.unwrap_err();
        assert!(error.contains(subject), "{sql}: {error}");
    }
    sessions.close().await;
}

/// An unnest whose output is several times the memory limit runs in slices of
/// its input rows.
#[tokio::test]
async fn unnest_output_larger_than_the_memory_limit_matches_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    const FILE_ROWS: usize = 768;
    let texts = (0..8).map(|text| format!("{text}").repeat(8192)).collect::<Vec<_>>();
    let files = (0..2)
        .map(|file| {
            let rows = file * FILE_ROWS..(file + 1) * FILE_ROWS;
            let mut lists = ListBuilder::new(Int32Builder::new());
            for row in rows.clone() {
                // One list in 97 is a hundred times longer than the others.
                let length = if row % 97 == 5 { 60_000 } else { row * 31 % 600 };
                (0..length).for_each(|element| lists.values().append_value((row + element) as i32));
                lists.append(true);
            }
            RecordBatch::try_from_iter([
                ("id", Arc::new(Int64Array::from_iter_values(rows.clone().map(|row| row as i64))) as ArrayRef),
                ("l", Arc::new(lists.finish()) as ArrayRef),
                ("wide", Arc::new(StringArray::from_iter_values(rows.map(|row| &texts[row % texts.len()])))),
            ])
            .unwrap()
        })
        .collect::<Vec<_>>();
    let empty = vec![files[0].slice(0, 0)];
    let limit = GpuDeviceMemoryLimit::Explicit { limit_bytes: 4 << 30 };
    let builder = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let profile = GpuDeviceProfile::new(0).with_memory_limit(limit);
    let sessions = Sessions::over(builder, profile, &[("t", files), ("e", empty)]).await;

    sessions
        .assert_parity(&[
            "SELECT x % 5 AS g, count(*) AS n, sum(id) AS ids, max(wide) AS wide \
             FROM (SELECT id, wide, unnest(l) AS x FROM {t}) GROUP BY x % 5 ORDER BY g",
            "SELECT id, x FROM (SELECT id, wide, unnest(l) AS x FROM {t}) \
             WHERE x % 1000 = 7 AND wide LIKE '%3' ORDER BY id, x",
        ])
        .await;
    sessions.close().await;
}

#[tokio::test]
async fn list_elements_and_lengths_match_datafusion() {
    let _serial = super::root_gpu_fixture::lock();
    let native = GpuBackend::builder().with_execution_mode(GpuExecutionMode::NativeRequired);
    let sessions = Sessions::over(native, GpuDeviceProfile::new(0), &list_tables()).await;
    sessions
        .assert_parity(&[
            "SELECT id, li[1] AS a, li[3] AS b, li[-1] AS c, li[-6] AS d, li[0] AS e, li[7] AS f, \
             li[-7] AS g FROM {t} ORDER BY id",
            "SELECT id, li[2147483647] AS a, li[-2147483647] AS b, li[-2147483648] AS c FROM {t} ORDER BY id",
            "SELECT id, lf[2] AS a, ls[1] AS b, ls[-2] AS c, lb[1] AS d, ll[-1] AS e FROM {t} ORDER BY id",
            "SELECT id, array_length(li) AS a, cardinality(ls) AS b, array_length(ll, 1) AS c, \
             list_length(lb) AS d FROM {t} ORDER BY id",
            "SELECT id, upper(ls[1]) || 'x' AS a, li[1] + li[2] AS b, li[1] IS NULL AS c, \
             CASE WHEN cardinality(li) > 2 THEN li[3] ELSE -1 END AS d FROM {t} ORDER BY id",
            "SELECT id, li FROM {t} WHERE li[1] > 3 AND ls[2] = 'pear' ORDER BY id",
            "SELECT id FROM {t} WHERE array_length(li) = 0 OR ls[1] IS NULL ORDER BY id",
            "SELECT ls[1] AS a, count(*) AS n, sum(li[1]) AS b, min(ll[2]) AS c FROM {t} GROUP BY ls[1] ORDER BY a",
            "SELECT id, row_number() OVER (PARTITION BY ls[1] ORDER BY li[2], id) AS r FROM {t} ORDER BY id",
            "SELECT id, ls[1] AS a FROM {t} ORDER BY ls[1] DESC NULLS LAST, id LIMIT 20",
            "SELECT count(*) AS n, sum(b.id) AS s FROM {t} a JOIN {t} b ON a.li[1] = b.k AND a.id = b.id",
            "SELECT a.id, b.id AS o FROM {t} a JOIN {t} b ON a.id = b.id AND a.li[1] < b.li[2] ORDER BY a.id",
            "SELECT a.id, b.li[2] AS o FROM {t} a LEFT JOIN {t} b ON a.id = b.id + 5 ORDER BY a.id",
            "SELECT k, a[1] AS a, a[-1] AS b, cardinality(a) AS c \
             FROM (SELECT k, array_agg(id ORDER BY id) AS a FROM {t} GROUP BY k) ORDER BY k",
            // List values in a row of literals, with no table to scan.
            "SELECT 7 AS id, make_array(1.5, NULL, 2.5) AS a, ['x', 'yz'] AS b, CAST([1, 2] AS FLOAT[]) AS c",
            "SELECT 1 AS id, [1, 2] AS a UNION ALL SELECT 2, [NULL] UNION ALL SELECT 3, NULL ORDER BY id",
            "SELECT count(*) AS n FROM (SELECT [1, 2] AS a, 3 AS b)",
        ])
        .await;

    for (call, subject) in [
        ("li[k]", "array_element"),
        ("li[4294967296]", "array_element"),
        ("array_length(li, 2)", "array_length"),
        ("make_array(id, id)[1]", "make_array"),
    ] {
        let error = sessions.on_gpu(&format!("SELECT id, {call} AS r FROM t")).await.unwrap_err();
        assert!(error.contains(subject), "{call}: {error}");
    }
    sessions.close().await;
}
