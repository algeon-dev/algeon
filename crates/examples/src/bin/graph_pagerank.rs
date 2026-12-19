//! Rank four linked pages with cuGraph and join their scores to page titles in SQL.

use std::time::Duration;

use algeon_datafusion::{AlgeonGpuBackend, AlgeonGpuExecutionMode, QueryOutput, cugraph_sql::CugraphSqlConfig};
use anyhow::{Result, ensure};
use arrow::util::pretty::print_batches;

const SQL: &str = "
    SELECT p.title, r.value AS pagerank
    FROM cugraph_pagerank(edges => (SELECT src, dst FROM links)) r
    JOIN pages p ON p.id = r.vertex
    ORDER BY pagerank DESC, p.id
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
    let ctx = backend.session_builder().with_cugraph_sql(CugraphSqlConfig::default()).build()?;
    ctx.register_table(
        "pages",
        ctx.sql(
            "SELECT * FROM (VALUES
        (1::BIGINT, 'Home'), (2, 'Guide'), (3, 'API'), (4, 'FAQ')
    ) AS pages(id, title)",
        )
        .await?
        .into_view(),
    )?;
    ctx.register_table(
        "links",
        ctx.sql(
            "SELECT * FROM (VALUES
        (1::BIGINT, 2::BIGINT), (1, 3), (2, 3), (3, 1), (4, 3)
    ) AS links(src, dst)",
        )
        .await?
        .into_view(),
    )?;

    let QueryOutput { batches, report } = backend.sql(&ctx, SQL).collect().await?;
    println!("execution={:?} outcome={:?}", report.disposition, report.outcome);
    ensure!(report.admission.is_some(), "PageRank must acquire GPU admission");
    print_batches(&batches)?;
    Ok(())
}
