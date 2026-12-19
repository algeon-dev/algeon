//! Find the nearest catalog vectors with cuVS and return item names through SQL.

use std::time::Duration;

use algeon_datafusion::{AlgeonGpuBackend, AlgeonGpuExecutionMode};
use anyhow::{Result, ensure};
use arrow::util::pretty::print_batches;
use futures::TryStreamExt;

const SQL: &str = "
    SELECT n.rank, i.name, n.distance
    FROM cuvs_brute_force_knn(
        dataset => (SELECT id, x, y FROM items),
        queries => (SELECT 100::BIGINT AS id, 0::REAL AS x, 0::REAL AS y),
        k => 2, metric => 'l2_expanded'
    ) n
    JOIN items i ON i.id = n.neighbor_id
    ORDER BY n.rank
";

#[tokio::main]
async fn main() -> Result<()> {
    let backend = AlgeonGpuBackend::builder()
        .with_exclusive_device(0)
        .with_execution_mode(AlgeonGpuExecutionMode::FunctionsOnly)
        .build()?;

    let result = run(&backend).await;
    backend.close_and_wait_async(Duration::from_secs(30)).await?;
    result
}

async fn run(backend: &AlgeonGpuBackend) -> Result<()> {
    let ctx = backend.session_builder().with_cuvs_sql().build()?;
    // The UDTF input contains an Int64 id followed by equally typed vector dimensions.
    ctx.register_table(
        "items",
        ctx.sql(
            "SELECT * FROM (VALUES
        (1::BIGINT, 'Notebook', 0::REAL, 0::REAL),
        (2, 'Pencil', 1::REAL, 0::REAL), (3, 'Backpack', 3::REAL, 4::REAL)
    ) AS items(id, name, x, y)",
        )
        .await?
        .into_view(),
    )?;

    let mut stream = backend.sql(&ctx, SQL).stream().await?;
    while let Some(batch) = stream.try_next().await? {
        print_batches(&[batch])?;
    }
    let report = stream.finish().await;
    println!("execution={:?} outcome={:?}", report.disposition, report.outcome);
    ensure!(report.admission.is_some(), "vector search must acquire GPU admission");
    Ok(())
}
