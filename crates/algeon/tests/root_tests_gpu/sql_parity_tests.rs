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
        GpuBackend, GpuBackendBuilder, GpuDeviceConfig, GpuDeviceProfile, GpuMemoryOwnership,
    },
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
