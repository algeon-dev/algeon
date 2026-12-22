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
