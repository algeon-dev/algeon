# Algeon for DataFusion

Use `algeon` to run [Apache DataFusion](https://datafusion.apache.org/)
queries on NVIDIA GPUs. cuDF handles supported relational operations.
With cuGraph, cuVS or cuML enabled, you can pass a subquery to a GPU
function and join its output in the same SQL statement.

The default mode, `NativeRequired`, rejects plans that still need DataFusion
CPU operators. Choose [an execution mode](https://algeon.dev/integration/execution-modes)
before building your backend. Algeon is experimental. APIs and query behavior
may change between releases.

## Dependencies

The workspace checkout is the unreleased `algeon` 0.2.0 with DataFusion 56.
See [the migration guide](https://algeon.dev/integration/datafusion-session#migrate-from-algeon-datafusion)
if your application uses `algeon-datafusion`.

```toml
[dependencies]
algeon = { path = "../algeon/crates/algeon" }
datafusion = "56.0"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

| Feature | Adds | Native libraries |
| --- | --- | --- |
| none | Relational execution on cuDF | cuDF, RMM |
| `cuvs` | Vector search and clustering table functions | cuVS |
| `cugraph` | Graph table functions | cuVS, cuGraph |
| `cuml` | Machine learning and forest inference table functions | cuVS, cuML |
| `server` | Embedded Arrow Flight SQL server | none |
| `nvml` | Live device diagnostics through NVML | none |
| `iceberg` | Set by `algeon-iceberg` so `algeon_version()` lists Iceberg support; enabling it directly adds nothing | none |

No features are enabled by default. You need [Linux, an NVIDIA GPU and a
CUDA toolkit](https://algeon.dev/build/prerequisites). The manifest assumes a
sibling Algeon checkout. [Build the native libraries](https://algeon.dev/build/from-source)
from that checkout before running Cargo. Set `ALGEON_NATIVE_DIR` and
`LD_LIBRARY_PATH` as shown in the [application example](https://algeon.dev/integration/datafusion-session#dependencies).

## Example

This example checks session setup and result collection. `NativePreferred`
allows the query to run entirely on the CPU. To verify GPU execution,
[run the Parquet example](https://algeon.dev/integration/datafusion-session#quickstart).

Use `with_exclusive_device` only if your process owns the entire device's allocator.

```rust,no_run
use std::time::Duration;
use algeon::{GpuBackend, GpuExecutionMode, QueryResult};

#[tokio::main]
async fn main() -> QueryResult<()> {
    let backend = GpuBackend::builder()
        .with_exclusive_device(0)
        .with_execution_mode(GpuExecutionMode::NativePreferred)
        .build()?;
    let result = run(&backend).await;
    let shutdown = backend.close_and_wait_async(Duration::from_secs(10)).await;
    result?;
    shutdown?;
    Ok(())
}

async fn run(backend: &GpuBackend) -> QueryResult<()> {
    let ctx = backend.session()?;
    let output = backend.sql(&ctx, "SELECT 1 AS value").collect().await?;
    println!("{} batches, outcome {:?}", output.batches.len(), output.report.outcome);
    Ok(())
}
```

`QueryResult` accepts setup and DataFusion errors via `?`. A failed query
returns a `QueryFailure` with the original source and, if the attempt began,
its sealed report. Inspect `failure.code()` and `failure.retry_advice()`
instead of parsing the message. For large results use `stream()` and call
`finish().await` for the report.

See [query reports](https://algeon.dev/integration/observability) for the
execution path, outcome and GPU grant for each workload.
