<p align="center">
  <img src="website/static/img/algeon-logo.png" alt="Algeon" width="360">
  <br>
  <em>Graph algorithms, vector search and machine learning in SQL</em><br><br>
  <a href="https://algeon.dev">Website</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="https://algeon.dev/reference/algorithms">Supported Algorithms</a> ·
  <a href="https://algeon.dev/reference/benchmarks">Benchmarks</a> ·
  <a href="https://algeon.dev/build">Build</a>
</p>

---

Algeon (pronounced “AL-jee-on”) is an experimental GPU SQL engine built on
[Apache DataFusion](https://datafusion.apache.org/) for NVIDIA GPUs.
Run algorithms on [Parquet files or Iceberg tables](#parquet-and-iceberg-support)
and use the results in the same SQL query.

**Which papers rank highest in a network of
[45.6 million citations](https://algeon.dev/guides/datasets/citation-network)?**

```sql
SELECT vertex AS paper_id, value AS pagerank
FROM cugraph_pagerank(
  edges => (SELECT src, dst FROM citation_edges)
)
ORDER BY pagerank DESC
LIMIT 10;
```

The `edges` subquery defines the graph. Algeon builds it on the GPU at
query time, runs PageRank and returns the scores to SQL. Change the
subquery to rank a different set of papers.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="website/static/img/intro-flow-dark.png">
    <img src="website/static/img/intro-flow-light.png" width="100%" alt="One query plan: a SQL subquery selects the input rows, a GPU table function runs the algorithm, and SQL uses the result rows.">
  </picture>
</p>

## Quickstart

Run PageRank on four vertices with no dataset download. You'll need Linux,
Docker and a [supported NVIDIA GPU and driver](https://algeon.dev/build/docker#container-host-requirements).

**1. Start the Flight SQL server.** This command publishes the port only on
localhost, with authentication disabled.

```bash
docker run --rm --gpus all -p 127.0.0.1:50051:50051 \
  ghcr.io/algeon-dev/algeon-server:latest
```

**2. Run a query.** Once the server logs `starting Algeon Flight SQL server`,
open a second terminal and run the following in a Python environment.

```bash
python3 -m pip install adbc-driver-flightsql pyarrow
python3 - <<'PYTHON'
from adbc_driver_flightsql import dbapi

sql = """
SELECT * FROM cugraph_pagerank(
  edges => (SELECT * FROM (VALUES (1,2),(2,3),(3,1),(3,4)) AS t(src, dst))
)
"""
with dbapi.connect("grpc://127.0.0.1:50051", autocommit=True) as conn:
    with conn.cursor() as cur:
        cur.execute(sql)
        print(cur.fetch_arrow_table().to_pylist())
PYTHON
```

Expect four rows in any order, each with a `vertex` (1 through 4) and its
PageRank score in `value`. Follow the [Flight SQL quickstart](https://algeon.dev/integration/flight-sql-server#quickstart)
to collect execution statistics, or [embed Algeon in Rust](https://algeon.dev/integration/rust-and-datafusion#quickstart).

## Supported algorithms

Pass a SQL subquery to a table function. You can join, filter or aggregate
the rows it returns, or pass them to another function.

| Task | Examples | SQL functions |
| --- | --- | --- |
| [Graph analysis](https://algeon.dev/cugraph) | Rank vertices, find communities | `cugraph_pagerank`, `cugraph_leiden` |
| [Vector search](https://algeon.dev/cuvs) | Find exact or approximate nearest neighbors | `cuvs_brute_force_knn`, `cuvs_cagra` |
| [Machine learning](https://algeon.dev/cuml) | Fit logistic regression, score a pretrained forest | `cuml_logistic_regression`, `cuml_forest_predict` |

Browse [all supported algorithms](https://algeon.dev/reference/algorithms)
for inputs, outputs and SQL examples. Run
[`SELECT * FROM gpu_list_functions()`](https://algeon.dev/guides/gpu-udtf-discovery)
to check availability in your session.

## Parquet and Iceberg support

GPU scans are **read-only** and require Parquet data files.
For Iceberg, query `catalog.namespace.table`. Reading its files directly
bypasses snapshot selection and can return deleted rows.

### Parquet

To query local files, add `-v "$PWD:/data:ro"` before the image name in
the [Docker command](#quickstart). Each top-level Parquet file or directory
of Parquet files becomes a table. Query `events.parquet` as `events`.

| Feature | Support | Notes |
| --- | :---: | --- |
| [Local files and directories](https://algeon.dev/integration/data-sources#parquet) | ✅ | Single or multiple files |
| [S3 and compatible storage](https://algeon.dev/integration/data-sources#s3) | ✅ | Configure `[s3]`. Multi-file GPU scans need [cached footers](https://algeon.dev/design/data-path#object-storage-and-libcurl). |
| [Mixed file schemas](https://algeon.dev/design/native-lowering#parquet-source-schema) | 🟡 | Names, order and Arrow types must match. Nullable columns can be required in some files. |
| [Projection pushdown](https://algeon.dev/design/data-path#projection-and-scan-pruning) | ✅ | Skips columns unused by the query. |
| [Row-group pruning](https://algeon.dev/design/data-path#projection-and-scan-pruning) | ✅ | Uses min/max and null counts to skip groups that cannot match. |
| [Filter pushdown](https://algeon.dev/design/native-lowering#scan-predicates) | 🟡 | cuDF can filter before a scan limit or row count, or by Bloom filter. Most `WHERE` filters run after decoding. |
| [Bloom filters](https://algeon.dev/design/data-path#projection-and-scan-pruning) | 🟡 | Local files only. Equality on one mostly distinct integer or string column, such as `id = 42`, when every row group stores a Bloom filter that is small next to the columns read. |
| [Dynamic filters](https://algeon.dev/design/gpu-execution#runtime-dynamic-filters) | 🟡 | Eligible single-key joins can narrow a scan at runtime. |

<details>
<summary>Which filters can skip row groups?</summary>

The planner can compare statistics for signed and unsigned integers,
booleans, decimals, floats, strings, dates and timestamps without a time zone.
Prefix patterns such as `LIKE 'TW%'` use string bounds.
It keeps groups with unknown bounds and can still skip others. On S3,
planning requires cached footers for pruning.

Enabling DataFusion's `pushdown_filters` alone does not guarantee that cuDF
will evaluate a predicate in the reader. Bloom filters can rule out equality
matches before decompression. Range tests cannot use them. In the source read
metrics, `parquet_bloom_pruning_status=bloom_pruned` means the Bloom filter
skipped additional row groups after statistics pruning.

</details>

### Iceberg

The default Docker image includes the `iceberg` feature. Configure `[s3]` and
[connect a catalog](https://algeon.dev/integration/data-sources#connect-a-catalog)
on the Flight SQL server.

| Feature | Support | Notes |
| --- | :---: | --- |
| [Iceberg REST](https://algeon.dev/integration/data-sources#catalog-access-and-snapshots) | 🟡 | Anonymous, OAuth2 or bearer token. No SigV4, including Glue REST and S3 Tables REST. |
| [AWS Glue](https://algeon.dev/integration/data-sources#connect-a-catalog) | ✅ | Uses the AWS credential chain. |
| [Snapshot reads](https://algeon.dev/integration/data-sources#when-do-new-commits-appear) | ✅ | One current snapshot per table per query. The next catalog query sees new commits. |
| [Data and delete files](https://algeon.dev/integration/data-sources#iceberg-rejections) | 🟡 | Unencrypted files only. All S3 files in a scan must share one bucket after pruning. |
| Manifest and file pruning | ✅ | Top-level comparisons, `IN`, null checks, `LIKE 'prefix%'` and `starts_with` |
| [Schema evolution](https://algeon.dev/integration/data-sources#how-schema-changes-affect-old-files) | 🟡 | Top-level additions, renames, reordering and numeric widening. Requires field IDs or a default name mapping. |
| [Position deletes](https://algeon.dev/integration/data-sources#delete-files) | ✅ | Parquet delete files |
| Equality deletes | 🟡 | Top-level `boolean`, `int`, `long`, `date` or `string` keys |
| V3 deletion vectors | ✅ | Puffin files |
| Time travel, metadata tables and writes | ❌ | Current snapshot only |

## Spilling

`GROUP BY` queries can [spill to host memory](https://algeon.dev/design/memory-and-query-lifetime#host-spill)
when GPU memory runs short. Set
[`host_spill_limit_bytes`](https://algeon.dev/reference/server-configuration#admission)
to enable it. Joins, sorts and GPU table functions do not spill yet, and
nothing spills to disk.

## Performance

The [item–user PageRank query](https://algeon.dev/reference/benchmarks#item-user-pagerank)
scanned **1.27 billion MerRec events** and returned the top 20 items in
**20.77 seconds**. That time includes building the graph from scratch.

`GROUP BY` turned repeated views into weighted edges between shoppers and
items. cuGraph built the graph from those GPU columns, storing incoming
edges by destination in compressed sparse column (CSC) format, equivalent
to CSR of the transposed graph. PageRank ran 75 iterations over 87 million
vertices and 1.68 billion directed edges after normalization.

| MerRec query | Work included | Median time |
| --- | --- | ---: |
| [Item ranking](https://algeon.dev/reference/benchmarks#item-user-pagerank) | Aggregate views, build the graph and run `cugraph_pagerank` | 20.77 s |
| [Exact vector search](https://algeon.dev/reference/benchmarks#exact-knn-over-21-million-vectors) | Run `cuvs_brute_force_knn` for 100,000 query vectors against 2.08 million candidates (k = 10) | 1.99 s |
| [Purchase prediction](https://algeon.dev/guides/datasets/merrec#model) | Aggregate shopper features and score shoppers with `cuml_forest_predict` | 6.60 s |
| [Campaign targeting](https://algeon.dev/guides/datasets/merrec#audience-funnel) | Combine personalized PageRank, exact kNN and forest inference in one SQL query | 4.87 s |

Times cover the full Flight SQL query, including the Parquet scan and
result delivery. Each is the median of three runs after one warm-up on a
single NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB). Local NVMe
files were in the OS page cache. Algeon's GPU cache was disabled.
The 64-dimensional vectors and XGBoost model were prepared before timing.
See [GPU algorithm benchmarks](https://algeon.dev/reference/benchmarks#gpu-algorithms)
for SQL, measurement details and individual runs.

## Examples

### Rank papers in BERT's citation network

Which papers rank highest after excluding BERT and its direct references?
Personalized PageRank scores the full graph of
[45.6 million citations](https://algeon.dev/guides/datasets/citation-network).
Filtering the results lets BERT's references contribute to the scores of
papers they cite.

<details>
<summary>Show the SQL and top five papers</summary>

[Start the citation demo server](https://algeon.dev/guides/datasets/citation-network#start-the-citation-demo-server)
to register `papers` and `citation_edges`. Two records share the BERT title,
so the seed view selects the 2018 paper.

```sql
CREATE OR REPLACE VIEW bert_seed AS
SELECT paper_id AS vertex, CAST(1.0 AS DOUBLE) AS value
FROM papers
WHERE title = 'BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding'
  AND year = 2018;

SELECT p.year, p.title, ROUND(r.value, 6) AS ppr
FROM cugraph_personalized_pagerank(
  edges => (SELECT src, dst FROM citation_edges),
  personalization => (SELECT vertex, value FROM bert_seed)) r
JOIN papers p ON p.paper_id = r.vertex
WHERE NOT EXISTS (SELECT 1 FROM bert_seed s WHERE s.vertex = r.vertex)
  AND NOT EXISTS (SELECT 1 FROM citation_edges e JOIN bert_seed s ON s.vertex = e.src
                  WHERE e.dst = r.vertex)
ORDER BY r.value DESC
LIMIT 5;
```

| year | title | ppr |
|---:|---|---:|
| 1983 | A Maximum Likelihood Approach to Continuous Speech Recognition | 0.003127 |
| 2003 | A neural probabilistic language model | 0.002984 |
| 1997 | Long short-term memory | 0.002392 |
| 2014 | Adam: A Method for Stochastic Optimization | 0.002358 |
| 1990 | A statistical approach to machine translation | 0.002344 |

</details>

### Compare audiences for a Pokémon campaign

The [MerRec campaign query](https://algeon.dev/guides/datasets/merrec#audience-funnel)
uses personalized PageRank and nearest-neighbor search to find prospective
buyers, then scores them with a pretrained XGBoost model.

The top 5,000 shoppers in the combined audience
included <!-- capture:merrec-scale-audience-funnel.json:records.7.pokemon_buyers_sep_oct:int -->93
who bought a Pokémon item in September or October. When the same model
ranked all eligible shoppers, the top 5,000
included <!-- capture:merrec-scale-audience-funnel.json:records.5.pokemon_buyers_sep_oct:int -->30 such buyers.

## How it works

Connect over [Arrow Flight SQL](https://algeon.dev/integration/flight-sql-server)
or use a [DataFusion session](https://algeon.dev/integration/rust-and-datafusion)
in Rust. Algeon uses [cuDF](https://docs.rapids.ai/api/cudf/stable/) for
supported relational operations and cuGraph, cuVS and cuML for algorithms.
Within a GPU fragment, intermediate rows stay in device memory. Results
return as Arrow record batches.

Each query uses one GPU. Inputs, intermediate results and algorithm scratch
space share a fixed GPU memory budget. Vector indexes and models fitted in
a query last only for that query. See [scope and non-goals](https://algeon.dev/#scope).

The default [execution mode](https://algeon.dev/integration/execution-modes),
`native_required`, rejects plans that still contain DataFusion CPU operators.
If GPU execution fails, Algeon returns an error without retrying on the CPU.
In Flight SQL, prefix a query with [`EXPLAIN GPU`](https://algeon.dev/integration/gpu-coverage-validation#flight-sql)
to check its plan without running it.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="website/static/img/intro-architecture-dark.png">
    <img src="website/static/img/intro-architecture-light.png" width="620" alt="In native_required mode, Algeon translates the DataFusion plan for GPU execution, reads local or S3-compatible Parquet through KvikIO and returns Arrow batches to the caller.">
  </picture>
</p>

## Documentation

- [Demo datasets](https://algeon.dev/guides/datasets) include SQL and saved results
  for citations, marketplace activity, product reviews and malware classification.
- [Build and test](https://algeon.dev/build) covers [prerequisites](https://algeon.dev/build/prerequisites),
  [source builds](https://algeon.dev/build#run-as-a-flight-sql-server) and Docker.
- [Integration](https://algeon.dev/integration) covers DataFusion sessions, Flight SQL,
  configuration and error handling.
- [Design](https://algeon.dev/design) explains native lowering, memory admission
  and error ownership.

## Project status

> [!WARNING]
> Algeon is experimental. Changes to APIs and query behavior may break
> existing applications. Stability and correctness checks are incomplete.
> Compare results with a trusted reference. See the
> [roadmap](https://algeon.dev/reference/roadmap) for planned changes.

GitHub Actions runs only checks that need no GPU. We run GPU tests locally
and welcome [hardware sponsorships or dedicated GPU runners](.github/workflows/README.md).

## License

Algeon is licensed under the [Apache License 2.0](LICENSE). Third-party
content with other terms is listed in [NOTICE](NOTICE); the saved MerRec
results under `website/static/data/merrec-*.json` carry the dataset's
[CC BY-NC 4.0](website/static/data/LICENSE-MERREC.md) terms.
[SECURITY.md](SECURITY.md) explains how to report a vulnerability.
