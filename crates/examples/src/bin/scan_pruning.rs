//! Follow one query from its plan to the Parquet reader: where the filter runs, and
//! how many row groups statistics and Bloom filters each excluded.

use std::{fs::File, sync::Arc, time::Duration};

use algeon::{
    GpuBackend, GpuExecutionMode,
    native_exec::below_native_admission,
    native_report::{NativeDataFusionExecutionMetrics, NativeSourceReadRuntimeMetricRow},
};
use anyhow::{Context, Result, ensure};
use arrow::{
    array::{ArrayRef, Int64Array, RecordBatch, StringArray},
    datatypes::{DataType, Field, Schema},
    util::display::array_value_to_string,
};
use datafusion::{
    physical_plan::{ExecutionPlan, collect},
    prelude::{ParquetReadOptions, SessionContext},
};
use parquet::{arrow::ArrowWriter, file::properties::WriterProperties, schema::types::ColumnPath};

const GROUP_ROWS: i64 = 1000;
/// Each query with the `pushdown_filters` setting it is planned under.
const QUERIES: [(&str, bool); 3] = [
    // Statistics cannot exclude the first four groups, so the Bloom filter on `id` decides.
    ("SELECT id, amount, note FROM events WHERE id = 42", false),
    // A Bloom filter cannot answer a range, so a GPU Filter above the source applies it.
    ("SELECT id, amount, note FROM events WHERE id < 100", false),
    // DataFusion now moves the range into the scan. Algeon runs the same native plan.
    ("SELECT id, amount, note FROM events WHERE id < 100", true),
];

#[tokio::main]
async fn main() -> Result<()> {
    let backend =
        GpuBackend::builder().add_exclusive_device(0).with_execution_mode(GpuExecutionMode::NativeRequired).build()?;

    // Keep shutdown on the error path, after the session and plans leave scope.
    let result = run(&backend).await;
    let shutdown = backend.close_and_wait_async(Duration::from_secs(30)).await;
    result?;
    shutdown?;
    Ok(())
}

async fn run(backend: &GpuBackend) -> Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("events.parquet");
    write_events(&path)?;

    let ctx = backend.session()?;
    ctx.register_parquet(
        "events",
        path.to_str().context("temporary path must be UTF-8")?,
        ParquetReadOptions::default(),
    )
    .await?;

    for (index, (sql, pushdown_filters)) in QUERIES.into_iter().enumerate() {
        ctx.sql(&format!("SET datafusion.execution.parquet.pushdown_filters = {pushdown_filters}"))
            .await?
            .collect()
            .await?;
        println!("== {sql} (pushdown_filters={pushdown_filters})");
        for line in explain(&ctx, sql).await? {
            println!("  {line}");
        }

        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        // Metrics are complete only after `collect` returns.
        let mut reads = Vec::new();
        source_reads(below_native_admission(&plan), &mut reads);
        ensure!(!reads.is_empty(), "the plan reported no source read");
        for read in &reads {
            println!(
                "read: reader predicate={} offered={} excluded by statistics={} \
                 excluded by Bloom filter={} output rows={}",
                if has_reader_predicate(read) { "yes" } else { "no" },
                count_text(read.parquet_pruning_input_row_groups),
                excluded(read, read.parquet_pruning_input_row_groups, read.parquet_row_groups_after_stats_filter),
                excluded(read, read.parquet_row_groups_after_stats_filter, read.parquet_row_groups_after_bloom_filter),
                read.output_rows,
            );
            println!("      Bloom status: {}", read.parquet_bloom_pruning_status);
        }
        if index == 0 {
            let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
            ensure!(rows == 1, "id = 42 must return one row, got {rows}");
        }
    }
    Ok(())
}

/// Writes five row groups: four with interleaved ids, then one far above them.
fn write_events(path: &std::path::Path) -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("amount", DataType::Int64, false),
        Field::new("note", DataType::Utf8, false),
    ]));
    // Sized for the ids of one row group, a filter is small next to the row group's columns.
    let id = ColumnPath::from("id");
    let properties = WriterProperties::builder()
        .set_column_bloom_filter_enabled(id.clone(), true)
        .set_column_bloom_filter_max_ndv(id, GROUP_ROWS as u64)
        .build();
    let mut writer = ArrowWriter::try_new(File::create(path)?, Arc::clone(&schema), Some(properties))?;
    // Group g (0..4) holds g, g + 4, g + 8, ... so their min/max ranges overlap.
    // Group 4 starts at 1,000,000, which statistics can exclude from the plan alone.
    for group in 0..5 {
        let ids: Vec<i64> = (0..GROUP_ROWS).map(|k| if group < 4 { group + 4 * k } else { 1_000_000 + k }).collect();
        let amounts: Vec<i64> = ids.iter().map(|id| id * 10).collect();
        let notes = StringArray::from_iter_values(ids.iter().map(|id| format!("{id:0100}")));
        let columns: Vec<ArrayRef> =
            vec![Arc::new(Int64Array::from(ids)), Arc::new(Int64Array::from(amounts)), Arc::new(notes)];
        writer.write(&RecordBatch::try_new(Arc::clone(&schema), columns)?)?;
        writer.flush()?; // one row group per flush
    }
    writer.close()?;
    Ok(())
}

/// The physical plan lines of `EXPLAIN`, without the logical plan.
async fn explain(ctx: &SessionContext, sql: &str) -> Result<Vec<String>> {
    let mut lines = Vec::new();
    for batch in ctx.sql(&format!("EXPLAIN {sql}")).await?.collect().await? {
        for row in 0..batch.num_rows() {
            if array_value_to_string(batch.column(0), row)? == "physical_plan" {
                lines.extend(array_value_to_string(batch.column(1), row)?.lines().map(str::to_owned));
            }
        }
    }
    Ok(lines)
}

/// Collects source-read rows from every node under the admission wrapper.
fn source_reads(plan: &Arc<dyn ExecutionPlan>, rows: &mut Vec<NativeSourceReadRuntimeMetricRow>) {
    if let Some(metrics) = plan.metrics() {
        rows.extend(NativeDataFusionExecutionMetrics::from_metrics(&metrics).source_read_runtime_rows);
    }
    for child in plan.children() {
        source_reads(child, rows);
    }
}

fn has_reader_predicate(read: &NativeSourceReadRuntimeMetricRow) -> bool {
    read.reader_predicate || read.reader_dynamic_filter_count > 0
}

fn count_text(count: Option<usize>) -> String {
    count.map_or_else(|| "not reported".to_owned(), |count| count.to_string())
}

/// Row groups removed between two adjacent stages. Three outcomes stay distinct:
/// the read had no reader predicate, a stage count was not reported, or a number
/// (0 means the stage ran and excluded nothing).
fn excluded(read: &NativeSourceReadRuntimeMetricRow, before: Option<usize>, after: Option<usize>) -> String {
    if !has_reader_predicate(read) {
        return "no reader predicate".to_owned();
    }
    match (before, after) {
        (Some(before), Some(after)) => before.saturating_sub(after).to_string(),
        _ => "not reported".to_owned(),
    }
}
