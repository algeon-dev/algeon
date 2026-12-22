//! SQL that must run on the GPU and return what DataFusion returns on the CPU.
//!
//! Each case runs over `t`, which holds NULLs, NaN, ties and boundary values,
//! and over the empty table `e` with the same schema.

use std::{
    fs::{File, create_dir},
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
use arrow::{
    array::{
        ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array, RecordBatch,
        StringArray, TimestampMicrosecondArray,
    },
    datatypes::{DataType, Field, Schema, TimeUnit},
    util::display::{ArrayFormatter, FormatOptions},
};
use datafusion::{
    error::DataFusionError,
    execution::SessionStateBuilder,
    physical_plan::displayable,
    prelude::{ParquetReadOptions, SessionConfig, SessionContext},
};
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties};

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
                rows.map(|row| nullable(row, 9, (row as i128 * 7919) % 100_000 - 50_000))
                    .collect::<Decimal128Array>()
                    .with_precision_and_scale(12, 2)
                    .unwrap(),
            ),
        ),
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
            format!("{} {rule}", failure.client_message())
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

/// SQL replaces the first match and libcudf every match, so only a pattern
/// that matches once runs natively.
#[tokio::test]
async fn regexp_replace_runs_natively_only_when_the_pattern_matches_once() {
    let _serial = super::root_gpu_fixture::lock();
    let sessions = Sessions::new(GpuExecutionMode::NativeRequired).await;
    sessions
        .assert_parity(&[
            r"SELECT id, regexp_replace(s, '^a(.*)$', '\1') AS r FROM {t} ORDER BY id",
            r"SELECT id, regexp_replace(s, '^(a|b)', 'x') AS r FROM {t} ORDER BY id",
        ])
        .await;
    for (call, rule) in [
        ("regexp_replace(s, 'a', 'x')", "regexp_replace_pattern_must_start_with_anchor"),
        ("regexp_replace(s, '^a|b', 'x')", "regexp_replace_pattern_must_not_alternate_at_top_level"),
        ("regexp_replace(s, '^(a)', '$1')", "regexp_replace_replacement_must_not_contain_dollar"),
    ] {
        let error = sessions.on_gpu(&format!("SELECT {call} AS r FROM t")).await.unwrap_err();
        assert!(error.contains(rule), "{call}: {error}");
    }
    sessions.close().await;

    let sessions = Sessions::new(GpuExecutionMode::NativePreferred).await;
    let sql = "SELECT DISTINCT s, regexp_replace(s, 'a', 'x') AS r FROM t WHERE s IN ('banana', 'aaa') ORDER BY s";
    assert_eq!(sessions.on_gpu(sql).await.unwrap()[1..], [r#""aaa" "xaa""#, r#""banana" "bxnana""#]);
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
async fn distributed_boolean_and_distinct_aggregates_run_as_one_native_aggregate() {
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
            "SELECT array_agg(id) AS ids, string_agg(s, '') AS texts, median(f) AS m FROM {t}",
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
        ("array_agg(v ORDER BY id)", "with ORDER BY"),
        ("string_agg(s, ',' ORDER BY id)", "with ORDER BY"),
        ("array_agg(v) IGNORE NULLS", "with IGNORE NULLS"),
        ("array_agg(ts)", "Timestamp(Microsecond)"),
        ("array_agg(d)", "Date32"),
        ("array_agg(m)", "Decimal128(12, 2)"),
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
        "SELECT k, string_agg(s, ',') OVER (PARTITION BY k) AS a FROM t",
        "SELECT k, array_agg(s) OVER (PARTITION BY k) AS a FROM t",
        "SELECT array_agg(v) AS a FROM (SELECT v FROM t UNION ALL SELECT v FROM t)",
    ] {
        match sessions.on_gpu(sql).await {
            Err(error) if error.contains("array_agg") || error.contains("string_agg") => {},
            Err(error) => accepted.push(format!("{sql}: {error}")),
            Ok(_) => accepted.push(format!("{sql}: ran")),
        }
    }
    assert!(accepted.is_empty(), "{}", accepted.join("\n"));
    sessions.close().await;
}
