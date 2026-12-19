# Algeon for DataFusion

`algeon-datafusion` runs supported [Apache DataFusion](https://datafusion.apache.org/) plans
on NVIDIA GPUs through RAPIDS. A physical optimizer rule replaces whole relational plan
candidates with cuDF execution and leaves the rest of the plan on the DataFusion CPU path.
SQL table functions expose cuGraph, cuVS and cuML algorithms, so one query can select an
algorithm's input, run it and join the result. Setup, supported SQL, configuration and
design are documented at [algeon.dev](https://algeon.dev). Algeon is experimental; APIs
and query behavior may change between releases.

## Dependencies

```toml
[dependencies]
algeon-datafusion = { path = "../algeon/crates/algeon-datafusion" }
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

No feature is on by default. Algeon needs Linux, an NVIDIA GPU and a CUDA toolkit, and
Cargo does not build the RAPIDS libraries. The example uses a sibling Algeon
checkout. Build the libraries from that same checkout and
point `ALGEON_NATIVE_DIR` and `LD_LIBRARY_PATH` at the installed prefixes.
[Building for an application](https://algeon.dev/build/rust-dependency) gives the build
order per feature and the loader setup; [Prerequisites](https://algeon.dev/build/prerequisites)
covers the driver, toolkit and host compiler.

## Example

Use `with_exclusive_device` only if this process owns the whole device's
allocator. `NativePreferred` permits DataFusion to run a CPU-only query.

```rust,no_run
use std::time::Duration;
use algeon_datafusion::{AlgeonGpuBackend, AlgeonGpuExecutionMode, QueryResult};

#[tokio::main]
async fn main() -> QueryResult<()> {
    let backend = AlgeonGpuBackend::builder()
        .with_exclusive_device(0)
        .with_execution_mode(AlgeonGpuExecutionMode::NativePreferred)
        .build()?;
    let result = run(&backend).await;
    let shutdown = backend.close_and_wait_async(Duration::from_secs(10)).await;
    result?;
    shutdown?;
    Ok(())
}

async fn run(backend: &AlgeonGpuBackend) -> QueryResult<()> {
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

[Rust and DataFusion](https://algeon.dev/integration/datafusion-session) runs a
self-contained Parquet query and adds cuGraph SQL. Check the
[execution mode](https://algeon.dev/integration/execution-modes) and
[attempt report](https://algeon.dev/integration/observability) for each workload.
