<p align="center">
  <img src="website/static/img/algeon-logo.png" alt="Algeon" width="420">
  <br>
  <em>Graph algorithms, vector search and machine learning in SQL</em><br><br>
  <a href="https://algeon.dev">Website</a> |
  <a href="https://algeon.dev/build">Build</a> |
  <a href="https://docs.rs/algeon-datafusion">API Docs (0.1.x)</a>
</p>

---

Algeon (pronounced “AL-jee-on”) is a GPU SQL engine built on
[Apache DataFusion](https://datafusion.apache.org/) for NVIDIA GPUs.
It exposes
[cuGraph](https://docs.rapids.ai/api/cugraph/stable/),
[cuVS](https://docs.rapids.ai/api/cuvs/stable/) and
[cuML](https://docs.rapids.ai/api/cuml/stable/) algorithms as SQL table
functions and runs supported relational operations on
[cuDF](https://docs.rapids.ai/api/cudf/stable/).

Pass a subquery to a table function, then join, filter or aggregate the rows
it returns. You can also pass those rows to another function in the same
SQL statement.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="website/static/img/intro-flow-dark.png">
    <img src="website/static/img/intro-flow-light.png" width="100%" alt="One query plan: a SQL subquery selects the input rows, a GPU table function runs the algorithm, and SQL uses the result rows.">
  </picture>
</p>

## Where Algeon fits

- **Lakehouse queries.** Run algorithms on Parquet data without exporting it
  to a separate graph or vector database. Servers built with `iceberg` can
  also read [Iceberg tables](https://algeon.dev/integration/data-sources#iceberg-support)
  from supported REST and AWS Glue catalogs.
- **Exploratory analysis.** Analysts and AI agents can change seeds, filters
  and comparison groups in SQL. [Introducing Algeon](https://algeon.dev/blog/introducing-algeon)
  walks through a marketplace example.
- **Data services.** The
  [Flight SQL server](https://algeon.dev/integration/flight-sql-server)
  queues concurrent queries, lists available functions and returns structured errors.
- **Parquet joins and aggregations.** Compare cuDF and CPU execution in the
  [benchmarks](https://algeon.dev/reference/benchmarks).
- **Rust applications.** Use the `algeon` crate to add GPU execution and table
  functions to a [DataFusion session](https://algeon.dev/integration/datafusion-session).

**Limits:** Each query uses one GPU. Inputs, intermediate results and
algorithm scratch space share a fixed GPU memory budget. GPU scans are
read-only and limited to Parquet. Vector indexes and models fitted in a
query last only for that query. See [scope and non-goals](https://algeon.dev/#scope).

## Getting started

Algeon requires Linux and a supported NVIDIA GPU. Check the
[Docker host requirements](https://algeon.dev/build/docker#run-the-published-image),
then start the Flight SQL server from a directory containing Parquet files:

```bash
docker run --rm --gpus all -p 127.0.0.1:50051:50051 \
  -v "$PWD:/data:ro" ghcr.io/algeon-dev/algeon-server
```

The server registers each top-level Parquet file or directory of Parquet
files as a table. For example, `events.parquet` becomes `events`. The command
exposes the server only on `127.0.0.1:50051`, with authentication disabled.
Follow the [client quickstart](https://algeon.dev/integration/flight-sql-server#quickstart)
to run PageRank on four vertices without downloading a dataset.

To build from source, check the [prerequisites](https://algeon.dev/build/prerequisites),
then [build the server](https://algeon.dev/build#run-as-a-flight-sql-server)
or [embed Algeon in Rust](https://algeon.dev/integration/datafusion-session).
If you use `algeon-datafusion`, see [the Rust migration guide](https://algeon.dev/integration/datafusion-session#migrate-from-algeon-datafusion).

## An algorithm in SQL

**Which papers rank highest in BERT's citation network after excluding BERT
and its direct references?**

[Start the citation demo server](https://algeon.dev/guides/datasets/citation-network#start-the-citation-demo-server)
to register `papers` and `citation_edges`. The dataset has two BERT records
with the same title, so the seed view selects the 2018 paper by year.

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

Personalized PageRank scores the full graph of
[45.6 million citations](https://algeon.dev/guides/datasets/citation-network)
on the GPU. The two `NOT EXISTS` clauses filter the **results**, so BERT's
direct references still contribute to the scores of papers they cite.

## Comparing audiences in SQL

The [MerRec campaign query](https://algeon.dev/guides/datasets/merrec#audience-funnel)
compares ways to select 5,000 shoppers for a Pokemon campaign:

1. `cugraph_personalized_pagerank` ranks shoppers by their connection to the
   Pokemon brand in a graph of likes.
2. `cuvs_brute_force_knn` finds shoppers whose preference vectors are closest
   to those of previous buyers.
3. `cuml_forest_predict` scores eligible shoppers with a pretrained XGBoost
   model. SQL ranks them within each audience and counts later purchases.

The top 5,000 from the combined graph and vector audiences
included <!-- capture:merrec-scale-audience-funnel.json:records.7.pokemon_buyers_sep_oct:int -->93
shoppers who bought a Pokemon item in September or October. The same model's
top 5,000 across all eligible shoppers
included <!-- capture:merrec-scale-audience-funnel.json:records.5.pokemon_buyers_sep_oct:int -->30 such buyers.

In the [Barbie analysis](https://algeon.dev/guides/datasets/merrec#barbie),
both NYX and Taylor Swift gained affinity with Barbie fans. What share of
each brand's likes went to listings with “Barbie” in the name? From May–June
to July–August 2023, NYX's share rose from <!-- capture:merrec-barbie-listing-check.json:records.2.barbie_pct_may_june:fixed2 -->1.83%
to <!-- capture:merrec-barbie-listing-check.json:records.2.barbie_pct_july_august:fixed2 -->30.62%.
Taylor Swift's stayed below 0.1%. The analysis also repeats the graph query
with Hot Wheels and Nike as controls.

## In-process execution

SQL, DataFusion DataFrames and Arrow Flight SQL use the same GPU backend.
Algeon's physical optimizer replaces selected parts of the DataFusion plan
with GPU operations. Within a GPU fragment, intermediate rows stay in device
memory between SQL and algorithm stages. Results return as Arrow record batches.

The default [execution mode](https://algeon.dev/integration/execution-modes),
`native_required`, rejects plans that still contain DataFusion CPU operators.
If GPU execution fails, Algeon returns an error without retrying on the CPU.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="website/static/img/intro-architecture-dark.png">
    <img src="website/static/img/intro-architecture-light.png" width="620" alt="In native_required mode, Algeon translates the DataFusion plan for GPU execution, reads local or S3-compatible Parquet through KvikIO and returns Arrow batches to the caller.">
  </picture>
</p>

## Documentation

- [Demo datasets](https://algeon.dev/guides/datasets): SQL and saved results
  for citations, marketplace activity, product reviews and malware classification.
- [Graph](https://algeon.dev/cugraph), [vector](https://algeon.dev/cuvs) and
  [machine learning](https://algeon.dev/cuml): table function inputs, outputs and examples.
- [Build & Test](https://algeon.dev/build): dependencies, native builds, tests and Docker.
- [Integration](https://algeon.dev/integration): DataFusion sessions, Flight SQL,
  configuration and error handling.
- [Design](https://algeon.dev/design): module boundaries, native lowering,
  memory admission and error ownership.

## Status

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
