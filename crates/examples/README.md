# Algeon examples

Four standalone programs demonstrate relational SQL, Parquet scan pruning, graph
analysis and vector search through `algeon`. Each creates a small dataset
locally, prints its result or per-read metrics, then closes the GPU backend. No
dataset downloads or running services are needed.

| Example | Question | API to read |
| --- | --- | --- |
| [query_parquet](src/bin/query_parquet.rs) | What is the paid revenue in each region? | Register Parquet, execute native SQL, read an attempt report |
| [scan_pruning](src/bin/scan_pruning.rs) | Where does the filter run, and how many row groups did statistics and Bloom filters exclude? | Read the physical plan, then per-read metrics after `collect` |
| [graph_pagerank](src/bin/graph_pagerank.rs) | Which linked pages have the highest PageRank? | Register cuGraph SQL, run PageRank, join scores to page titles |
| [vector_search](src/bin/vector_search.rs) | Which catalog vectors are nearest to a query vector? | Register cuVS SQL, run exact kNN, join neighbors to item names |

## Run

Use a checkout configured according to [Building from Source](../../website/docs/build/from-source.md).
All programs use CUDA device 0 and declare `WholeDeviceExclusive` GPU memory
ownership. The [prerequisites](../../website/docs/build/prerequisites.md) describe
the GPU, CPU and toolchain requirements. Build cuDF for `query_parquet`, add
cuVS for `vector_search`, and add cuGraph for `graph_pagerank`.

From the repository root:

```bash
cargo run -p examples --bin query_parquet
cargo run -p examples --bin scan_pruning
cargo run -p examples --features cugraph --bin graph_pagerank
cargo run -p examples --features cuvs --bin vector_search
```

A bare `cargo run -p examples` runs `query_parquet`. On a shared development
host, prefix each command with `flock /tmp/cudf-gpu.lock` to coordinate with the
repository's GPU tests. These tiny inputs illustrate the API; they do not
measure performance.

## 1. Query Parquet

`query_parquet` writes four orders to a temporary Parquet file. SQL filters out
the unpaid order, groups by region and sums the amounts. The directory is
removed when the program finishes.

```text
+--------+---------+
| region | revenue |
+--------+---------+
| North  | 150     |
| South  | 80      |
+--------+---------+
```

The backend uses `NativeRequired`, which rejects a completed plan containing
DataFusion CPU execution. A successful run prints `execution=Native`.
To query another file, replace the fixture-writing block and pass its path to
`register_parquet`.

## 2. Follow a filter into the reader

`scan_pruning` writes `events.parquet` with five row groups of 1000 rows and a
Bloom filter on `id`. Groups 0 to 3 hold interleaved ids (`g`, `g + 4`,
`g + 8`, ...), so their min/max ranges overlap. Group 4 holds ids from
1,000,000. For each query the program prints the physical plan from `EXPLAIN`,
runs the plan with `collect`, and then reads the source-read metrics of the
native node. Metrics are read only after `collect` returns.

- `id = 42` stays in the reader because every row group has a Bloom filter on
  `id` that is small next to the columns read. The source shows `predicate=reader_pushdown` and no `Filter`.
- `id < 100` is a range, which a Bloom filter cannot answer. The plan shows a
  GPU `Filter` above the source, and the source shows `predicate=pruning_only`:
  its bounds selected row groups at planning, and the filter tests the rows.
- `id < 100` runs again with DataFusion's `pushdown_filters` on. DataFusion then
  moves the predicate into the scan, and Algeon produces the same native plan
  as with the setting off.

Planning excludes group 4 by its statistics, so every source shows
`row_groups=4/5` and the reader is offered four groups.
[Scan predicates](../../website/docs/design/native-lowering.mdx#scan-predicates)
has the rule for where a filter runs.

Each read prints the row groups offered to the reader, the number excluded by
statistics, the number excluded by Bloom filters and the output rows. Each
excluded count is the difference between two adjacent stages, so it appears
only when both counts are reported. The excluded fields read three ways:

| Text | Meaning |
| --- | --- |
| `no reader predicate` | The read carried no reader predicate, so no stage ran. |
| `not reported` | A count the difference needs is missing, as when the file has no Bloom filter for the column. |
| a number | Both counts were reported. `0` means the stage ran and excluded nothing. |

This data comes from an embedded session. Flight SQL `GetQueryStats` exposes
only the aggregate `row_groups_selected`, and `EXPLAIN GPU` only plans. Neither
shows the per-stage counts.

```text
== SELECT id, amount, note FROM events WHERE id = 42 (pushdown_filters=false)
  NativeAdmissionExec
    AlgeonNativeExec: native_nodes=1, sink=deferred_host_arrow, native_pipeline_execution_mode=bounded, output_boundary=device_to_host, edge_normalize_inserted=false
      Sink: mode=deferred_host_arrow
        n0 LocalParquetSource: files=1, row_groups=4/5, read_columns=3, predicate=reader_pushdown
read: reader predicate=yes offered=4 excluded by statistics=0 excluded by Bloom filter=3 output rows=1
      Bloom status: bloom_pruned
== SELECT id, amount, note FROM events WHERE id < 100 (pushdown_filters=false)
  NativeAdmissionExec
    AlgeonNativeExec: native_nodes=2, sink=deferred_host_arrow, native_pipeline_execution_mode=bounded, output_boundary=device_to_host, edge_normalize_inserted=false
      Sink: mode=deferred_host_arrow
        n1 Filter: (id < 100)
          n0 LocalParquetSource: files=1, row_groups=4/5, read_columns=3, predicate=pruning_only
read: reader predicate=no offered=4 excluded by statistics=no reader predicate excluded by Bloom filter=no reader predicate output rows=4000
      Bloom status: no_reader_predicate
== SELECT id, amount, note FROM events WHERE id < 100 (pushdown_filters=true)
  NativeAdmissionExec
    AlgeonNativeExec: native_nodes=2, sink=deferred_host_arrow, native_pipeline_execution_mode=bounded, output_boundary=device_to_host, edge_normalize_inserted=false
      Sink: mode=deferred_host_arrow
        n1 Filter: (id < 100)
          n0 LocalParquetSource: files=1, row_groups=4/5, read_columns=3, predicate=pruning_only
read: reader predicate=no offered=4 excluded by statistics=no reader predicate excluded by Bloom filter=no reader predicate output rows=4000
      Bloom status: no_reader_predicate
```

## 3. Rank linked pages

`graph_pagerank` registers four pages and five directed links. The
`cugraph_pagerank` table function computes scores on the GPU; SQL joins each
vertex to its title and orders the result. The expected order is `API`, `Home`,
`Guide`, `FAQ`. Scores are floating-point values and sum to approximately 1.

The backend uses `FunctionsOnly`: relational SQL runs in DataFusion, and the
explicit cuGraph function runs on the GPU. The session opts into graph SQL with
`with_cugraph_sql`. A successful run prints `execution=PartialNative`.

## 4. Search vectors

`vector_search` searches three two-dimensional catalog vectors for the two
nearest to `(0, 0)`. The UDTF receives an `Int64` id followed by `Float32`
dimensions; names are joined back after the search. `l2_expanded` returns
squared Euclidean distance.

The result contains `Notebook` at distance `0` and `Pencil` at distance `1`, in
that order. The backend uses `FunctionsOnly` and the session registers vector
SQL with `with_cuvs_sql`. A successful run prints `execution=PartialNative`.

## Query lifetime

`query_parquet` and `graph_pagerank` collect batches and a sealed report
together. `vector_search` prints each batch as it arrives, then calls
`finish` for the report. If planning or execution fails, `QueryFailure`
carries the report. `query_parquet` prints the recovery advice on that path.
`scan_pruning` runs the physical plan through DataFusion `collect` and reads
node metrics, so it produces no attempt report. All four programs wait for
backend shutdown even if the query fails.

For application integration, see [DataFusion sessions](../../website/docs/integration/datafusion-session.mdx)
and [handling errors](../../website/docs/integration/handling-errors.mdx).
For remote clients, see [Flight SQL](../../website/docs/integration/flight-sql-server.mdx)
and [query statistics](../../website/docs/integration/observability.mdx#query-stats).
The previous REST/Flight acceptance fixture, lifecycle profiling probe and OTLP
adapter now live in [tools](../tools/README.md).
