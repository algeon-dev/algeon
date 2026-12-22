//! SQL that must run on the GPU and return what DataFusion returns on the CPU.
//!
//! Each case runs over `t`, which holds NULLs, NaN, ties and boundary values,
//! and over the empty table `e` with the same schema.

use std::{error::Error, fs::File, path::Path, sync::Arc, time::Duration};

use algeon::{
    GpuExecutionMode,
    backend::{GpuBackend, GpuDeviceConfig, GpuDeviceProfile, GpuMemoryOwnership},
};
use arrow::{
    array::{
        ArrayRef, BooleanArray, Date32Array, Decimal128Array, Float64Array, Int32Array, Int64Array, RecordBatch,
        StringArray, TimestampMicrosecondArray,
    },
    datatypes::{DataType, Field, Schema, TimeUnit},
    util::display::array_value_to_string,
};
use datafusion::{
    error::DataFusionError,
    execution::SessionStateBuilder,
    prelude::{ParquetReadOptions, SessionConfig, SessionContext},
};
use parquet::arrow::ArrowWriter;

const ROWS: usize = 240;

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
    let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), batch.schema(), None).unwrap();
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
        let directory = tempfile::tempdir().unwrap();
        let device = GpuDeviceConfig::new(GpuDeviceProfile::new(0), GpuMemoryOwnership::WholeDeviceExclusive);
        let backend = GpuBackend::builder().with_devices([device]).with_execution_mode(mode).build().unwrap();
        let gpu = SessionContext::new_with_state(
            backend.install_on(SessionStateBuilder::new_with_default_features()).unwrap().build(),
        );
        let cpu = SessionContext::new_with_config(SessionConfig::new().with_target_partitions(1));
        let batch = fixture();
        for (table, batch) in [("t", batch.clone()), ("e", batch.slice(0, 0))] {
            let path = directory.path().join(format!("{table}.parquet"));
            write(&path, &batch);
            for context in [&gpu, &cpu] {
                context.register_parquet(table, path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();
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
            let mut text = format!("{failure} {rule} {blocking}");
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
        let mut failures = Vec::new();
        for case in cases {
            for table in ["t", "e"] {
                let sql = case.replace("{t}", table);
                let expected = self.on_cpu(&sql).await.unwrap_or_else(|error| panic!("CPU rejects `{sql}`: {error}"));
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
                        format!("{:?}", array_value_to_string(column, row).unwrap())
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
        ("sum(v) FILTER (WHERE b) OVER (PARTITION BY k)", "window function sum with a FILTER clause"),
        ("sum(v) FILTER (WHERE b) OVER (ORDER BY id ROWS 2 PRECEDING)", "window function sum with a FILTER clause"),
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
