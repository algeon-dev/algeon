# Fixtures

Run fixture commands from the monorepo root. Native consumers resolve the
root-owned component sources and `target/native/*` prefixes; fixture data never
requires a separate Rust checkout.

Fixtures are organized by purpose. `demo/` holds the datasets Algeon's examples
and documentation query; everything else serves unit tests (`graph/cugraph/`,
`tests/`), or benchmarks (`tpc-h/`, `tpc-ds/`, `clickbench/`,
`graph/rmat_generate.py`). Generated and host-provisioned data is gitignored; the
small cuGraph parity corpus in `graph/cugraph/` is versioned.

```
fixture/
  fixture.sh                         # public fixture command
  tpc-h/
    generate.py                      # TPC-H generator
    expected_rows.json               # per-scale table row counts
    data/sf<N>/parquet/              # local, gitignored benchmark data
    models/                          # local, gitignored forest models
  tpc-ds/
    generate.py                      # TPC-DS generator
    data/sf<N>/parquet/              # local, gitignored benchmark data
  tpc/parquet_layout.py              # shared TPC layout/verification logic
  tpc/describe_layout.py             # measures a fixture directory's Parquet layout into layout.json
  tpc/iceberg_fixture.py             # TPC-H Iceberg output: jobs, checks, manifest
  tpc/iceberg_write.py               # Spark job that writes the Iceberg tables
  tpc/iceberg_inspect.py             # PyIceberg job that describes and counts them
  clickbench/data/                   # local, gitignored ClickBench layouts
  demo/                              # demo datasets; see demo/README.md
    citation_network/                # DBLP / AMiner V12 -> cuGraph edge and paper tables
    amazon_reviews_2023/             # Amazon Reviews 2023 -> products and reviews
    ember2024/                       # EMBER2024 -> forest-inference feature splits
    kuairand/                        # KuaiRand recommendation -> interactions, users, videos, stats
    merrec/                          # MerRec C2C recommendation -> events and items
  graph/
    cugraph/                         # cuGraph parity corpus and oracle JSON
    prepare.sh                       # cuGraph corpus preparation entrypoint
    rmat_generate.py                 # deterministic synthetic R-MAT generator
    synthetic/                       # local R-MAT Parquet fixtures
  tests/                             # Python tests for the fixture scripts
```

## TPC-H and TPC-DS

`tpc-h/generate.py` and `tpc-ds/generate.py` own generation, layout
optimization, and Parquet metadata verification. They use `~/code/tpchgen-rs`
by default, write Snappy Parquet, use the release `tpcgen-cli` build, and make
the optimized layout the default:

```bash
# Generate optimized SF1 and SF10 into the in-repo workload directories.
fixture/fixture.sh tpch generate --scale 1 --scale 10 --force
fixture/fixture.sh tpcds generate --scale 1 --scale 10 --force

# Generate raw and optimized layouts on any chosen fast local filesystem.
export ALGEON_FIXTURE_ROOT=/mnt/fast/algeon-fixtures
fixture/tpc-h/generate.py --scale 1 --scale 10 --variant both --out-root "$ALGEON_FIXTURE_ROOT/tpch" --force
fixture/tpc-ds/generate.py --scale 1 --scale 10 --variant both --out-root "$ALGEON_FIXTURE_ROOT/tpcds" --force
```

Both scripts drive `tpcgen-cli`, then rewrite the final files as one Parquet
file per table, sorted by workload-specific pruning keys with row-group
statistics and Snappy compression. DuckDB sorts in external memory. TPC-H
files are then written by Spark (below); TPC-DS files are written by DuckDB,
or by pyarrow's older in-memory path with `--optimize-engine pyarrow`.
Each DuckDB statement runs with half of the memory available when the table's
sort starts, so a sort next to other jobs spills to temp space instead of
being stopped by the OOM killer. A table whose estimated sort working set
exceeds a quarter of the available memory is sorted in value ranges of its
first sort key, so temp space stays bounded (one global sort of SF750 lineitem
needed more than 388 GiB). The DuckDB writer concatenates the sorted ranges
into the same file as one global sort, except that each range boundary can
leave one short row group.
Verification checks the expected tables, row counts for the scales in each
generator's expected-row table (for TPC-H, `tpc-h/expected_rows.json`, which
the TPC-H benchmark's dataset validation also reads), row groups, compression,
and monotonic row-group statistics, and rejects a file with more than 32,767 row groups
(the most the i16 row-group ordinal of the Parquet footer numbers). Use DuckDB
1.5.x: 1.2.0 writes string statistics that pyarrow
cannot read, and 2.0.0 writes every column as NOT NULL where the other scales
are nullable. The files deliberately omit
Parquet footer sorting-column metadata: physical ordering is for pruning
statistics, not an output-ordering promise to DataFusion.

Each optimized directory, and each verified raw TPC-H directory (below), holds
a `_generation.json` manifest with `layout`, `scale_factor` (a number),
`writer` (`spark`, `duckdb`, `pyarrow` or `tpchgen-rs`), `compression`, and
per table its `sort_keys` (empty when unsorted), field renames and casts. The
DuckDB and pyarrow writers add `row_group_bytes`; the Spark writer adds
`spark_version`, `parquet_java_version` (read from the written files'
`created_by`), `parquet_block_size`, `parquet_page_size` and
`parquet_page_row_count_limit`.
`fixture/tpc/describe_layout.py` measures a directory with a manifest and
rejects one whose footers disagree with it.

### TPC-H files as tpchgen writes them

`tpc-h/generate.py --variant raw` keeps the files `tpcgen-cli` writes with
parquet-rs: one file per table, rows in generation order, every column
REQUIRED as in the TPC-H DDL, and row groups sized by `--row-group-bytes`, an
approximate uncompressed size. The website's TPC-H benchmark uses this layout:

```bash
fixture/tpc-h/generate.py --scale 100 --variant raw --row-group-bytes 134217728 --out "$ALGEON_FIXTURE_ROOT/tpch/sf100/parquet" --force
```

For raw output, verification also requires a parquet-rs `created_by` and
REQUIRED columns, and the generator then writes the manifest with layout
`single_file_per_table_unsorted`, writer `tpchgen-rs`, `parquet_rs_version`
(read from the footers), the requested `row_group_bytes` and empty
`sort_keys`. `--no-verify` skips both, so raw output generated with it has no
manifest. `--parts` output is not one file per table and fails verification.

### TPC-DS files as tpcgen-cli writes them

`tpc-ds/generate.py --variant raw` keeps the `tpcgen-cli` files the same way
and writes the same manifest. TPC-DS declares only key columns NOT NULL, so
OPTIONAL columns are allowed. The website's TPC-DS benchmark uses this layout:

```bash
fixture/tpc-ds/generate.py --scale 100 --variant raw --row-group-bytes 134217728 --out "$ALGEON_FIXTURE_ROOT/tpcds/sf100/parquet" --force
```

### TPC-H Spark writer

TPC-H files are written by Spark 4.0.1 (parquet-java 1.15.2) in local mode.
Every setting is the Spark or parquet-java default except the single output
file per table:

| Setting | Value |
| --- | --- |
| `parquet.block.size` (row-group target) | 128 MiB |
| `parquet.page.size` | 1 MiB |
| `parquet.page.row.count.limit` | 20,000 rows |
| Dictionary encoding | on; a dictionary past 1 MiB falls back to plain |
| Compression | Snappy |
| Data page format | v1 |
| Decimal physical type | INT64 (`spark.sql.parquet.writeLegacyFormat=false`) |
| Output files per table | 1 (`coalesce(1)`) |

The block size is parquet-java's estimate of its write buffer, so a written
row group is larger uncompressed: the first SF1 lineitem row group holds 4.0
million rows and 230 MiB.

DuckDB sorts each raw table into one or more value-range files. One Spark task
reads them in range order and writes the table, and the generator renames
`part-00000-*.parquet` to `<table>.parquet` and deletes the Spark output
directory (`_SUCCESS`, `.crc` files) and the sorted files. Spark orders file
splits by size, largest first, so a single read over several files could
reorder rows; `tpc/spark_write.py` reads each file as exactly one split and
unions those reads in file order. Spark writes integer columns as plain
INT32 and INT64 without the `Int(bitWidth, signed)` annotation DuckDB adds;
both read back as the same Arrow types. Verification of Spark output also
requires a parquet-mr `created_by` and at most 20,000 rows in each data page,
read from the offset index.

| Table | Sort keys |
| --- | --- |
| `customer` | `c_nationkey`, `c_custkey` |
| `lineitem` | `l_shipdate`, `l_receiptdate`, `l_commitdate`, `l_orderkey`, `l_linenumber` |
| `nation` | `n_regionkey`, `n_nationkey` |
| `orders` | `o_orderdate`, `o_orderkey`, `o_custkey` |
| `part` | `p_brand`, `p_type`, `p_size`, `p_partkey` |
| `partsupp` | `ps_partkey`, `ps_suppkey` |
| `region` | `r_regionkey` |
| `supplier` | `s_nationkey`, `s_suppkey` |

Install PySpark from PyPI into its own environment and point the generator at
it. Spark needs Java 17 or 21 on `PATH` or in `JAVA_HOME`:

```bash
python3 -m venv ~/.venvs/pyspark
~/.venvs/pyspark/bin/pip install pyspark==4.0.1
export ALGEON_SPARK_PYTHON=~/.venvs/pyspark/bin/python
```

`--spark-python` overrides `ALGEON_SPARK_PYTHON`; without either, the
generator's own interpreter must have PySpark. The generator checks the
PySpark version and Java before it runs `tpcgen-cli`.
`--optimize-engine duckdb` writes TPC-H with DuckDB instead.

`--unsorted` skips the DuckDB sort; Spark writes tpchgen's rows in generation
order with the same settings. The manifest records the layout
`single_file_per_table_unsorted` and empty `sort_keys`, and verification skips
the monotonic statistics check:

```bash
fixture/tpc-h/generate.py --scale 100 --unsorted --out "$ALGEON_FIXTURE_ROOT/tpch/sf100-unsorted/parquet" --force
```

### TPC-H Iceberg tables

`--iceberg-catalog rest|glue` reads a verified raw directory (`--source-parquet`,
written by `--variant raw` with its `_generation.json`) and writes the eight
tables as Iceberg tables into one namespace, by default `tpch_sf<N>`. It does
not run `tpcgen-cli`. Spark 4.0.1 runs in `local[N]` (`--spark-cores`, default
all cores) with a driver of a quarter of the available memory, between 4 and 64
GiB. Spark resolves `iceberg-spark-runtime-4.0_2.13` and `iceberg-aws-bundle`
1.10.1 from Maven Central through `spark.jars.packages` into its Ivy cache;
neither is a Cargo dependency. Every setting is the Iceberg or Spark default,
set explicitly so catalog or site defaults cannot change it:

| Setting | Value |
| --- | --- |
| `format-version` | 2 |
| `write.parquet.compression-codec` | zstd |
| `write.target-file-size-bytes` | 512 MiB |
| `write.parquet.row-group-size-bytes` | 128 MiB |
| Partitioning, sort order | none |
| `spark.sql.files.maxPartitionBytes`, `openCostInBytes` | 128 MiB, 4 MiB |

An unpartitioned, unsorted table asks Spark for no shuffle, so each read split
that holds rows becomes one data file, and a file reaches the 512 MiB target
only when one split's rows compress that large. A split is at most 128 MiB of
source Parquet and, for small tables, the table size divided by the core
count, so small tables' file counts depend on `--spark-cores`. All columns are
optional, as Spark writes them, with the source names and types.

`--evolve-lineitem` writes the evolved variant into `tpch_sf<N>_evolved`. The
first append holds the lineitem rows with `l_orderkey <= (min + max) // 2`
(from the source footer statistics); then `ALTER TABLE ... ADD COLUMN` adds the
optional `l_receipt_lag int`, and the second append writes the other rows with
`l_receipt_lag = datediff(l_receiptdate, l_shipdate)`. The first append's files
lack the column. The other seven tables are written as usual.

The S3, Glue and catalog clients take credentials from the AWS default chain of
the calling shell. Job files, the manifest and logged command lines hold
endpoints and paths only. `--force` drops each of the eight tables with
`PURGE` before writing it; without it, an existing table fails the write.

Put the RustFS data of benchmark tables on local NVMe: start the compose stack
with `ALGEON_S3_LOCAL_DATA_DIR` naming a directory there that uid 10001 owns.
Without it the objects go to a Docker volume under Docker's data root, which
on a cloud instance is usually a network volume.

```bash
# Local REST catalog and RustFS (crates/tools/fixtures/iceberg-local/compose.yaml).
AWS_ACCESS_KEY_ID=algeon-e2e AWS_SECRET_ACCESS_KEY=algeon-e2e-secret AWS_REGION=us-east-1 \
  fixture/tpc-h/generate.py --iceberg-catalog rest --iceberg-uri http://127.0.0.1:8181 \
  --s3-endpoint http://127.0.0.1:9000 --source-parquet "$ALGEON_FIXTURE_ROOT/tpch/sf1/parquet" --force

# AWS Glue: the namespace becomes a Glue database, tables go to <warehouse>/<namespace>.db/<table>.
AWS_REGION=us-east-1 fixture/tpc-h/generate.py --iceberg-catalog glue \
  --iceberg-warehouse s3://my-bucket/iceberg --source-parquet "$ALGEON_FIXTURE_ROOT/tpch/sf500/parquet" --force
```

`--glue-endpoint` points the Glue client at another endpoint, such as the moto
service of the local compose file. `--s3-endpoint` addresses an S3-compatible
store path-style. The region comes from `AWS_REGION` or `AWS_DEFAULT_REGION`
and Glue needs one.

PyIceberg 0.12.0 then reads the tables through the catalog, independently of
Spark. Install it into its own environment and point the generator at it:

```bash
python3 -m venv ~/.venvs/pyiceberg
~/.venvs/pyiceberg/bin/pip install "pyiceberg[pyarrow,glue]==0.12.0"
export ALGEON_PYICEBERG_PYTHON=~/.venvs/pyiceberg/bin/python
```

Verification requires per table the snapshots Spark committed, no delete
files, footer row counts equal to the manifest record counts, a scan row count
equal to the source file and to `tpc-h/expected_rows.json` for the scale, and
one parquet-java version across the data files. For the evolved variant it
also requires that files without `l_receipt_lag` hold only keys at or below the
threshold, files with it only keys above, and that the scan returns NULL for
exactly the first append's rows.

The generator then writes a manifest, by default
`tpc-h/data/iceberg/<catalog>-<namespace>.json` (`--iceberg-manifest`). It
records the source directory with its `_generation.json` facts and per-table
bytes, rows and row groups; the catalog kind, URI or warehouse, region and
endpoints; the namespace; the Spark, Iceberg and parquet-java versions (the
last from the data files' `created_by`); `spark_master`; the table properties
set; the verifier and its versions; and per table the metadata location,
format version, properties as the catalog reports them, snapshot IDs, data
file count, data bytes, rows and row groups (from the footers). The evolved
variant adds the split rule, threshold, added column and field ID, and the
files and rows of each append. `--no-verify` skips PyIceberg and writes no
manifest.

The local REST catalog keeps its state in its container, and the RustFS data
lives in `ALGEON_S3_LOCAL_DATA_DIR` or a Docker volume. When the REST container
is recreated but the data survives, register the tables again from the
manifest's metadata locations:

```bash
"$ALGEON_PYICEBERG_PYTHON" - fixture/tpc-h/data/iceberg/rest-tpch_sf100.json <<'PY'
import json, sys
from pyiceberg.catalog import load_catalog

manifest = json.load(open(sys.argv[1]))
catalog = load_catalog("rest", type="rest", uri=manifest["catalog"]["uri"])
catalog.create_namespace_if_not_exists(manifest["namespace"])
for table in manifest["tables"]:
    catalog.register_table((manifest["namespace"], table["name"]), table["metadata_location"])
PY
```

`docker compose ... down -v` also deletes the volume; regenerate the tables
after it. A directory named by `ALGEON_S3_LOCAL_DATA_DIR` survives.

### Lineitem forest model

`forest_predict` and `scripts/dev/bench_forest_stage0.py` score
`tpc-h/models/lineitem_xgboost_500t_d8.json` (override with
`ALGEON_FOREST_LINEITEM_MODEL`). No versioned script trains it; the stage 0
model is an XGBoost regressor trained on all 59,986,052 rows of
`tpc-h/data/sf10/parquet/lineitem.parquet`, with features `l_orderkey`,
`l_partkey`, `l_suppkey`, `l_linenumber`, `l_quantity`, `l_discount`, and
`l_tax` (in that order, each cast to Float32) and target `l_extendedprice`:

```python
import numpy as np, pyarrow.parquet as pq, xgboost as xgb

features = ["l_orderkey", "l_partkey", "l_suppkey", "l_linenumber", "l_quantity", "l_discount", "l_tax"]
table = pq.read_table("fixture/tpc-h/data/sf10/parquet/lineitem.parquet", columns=features + ["l_extendedprice"])
x = np.column_stack([table.column(c).to_numpy().astype(np.float32) for c in features])
y = table.column("l_extendedprice").to_numpy().astype(np.float32)
model = xgb.XGBRegressor(n_estimators=500, max_depth=8, tree_method="hist", device="cuda")
model.fit(x, y)
model.save_model("fixture/tpc-h/models/lineitem_xgboost_500t_d8.json")
```

## ClickBench

Fetch the official layouts into its own fixture directory:

```bash
fixture/fixture.sh clickbench fetch --layout both --out ./fixture/clickbench/data
```

`--layout single` writes `hits.parquet`; `--layout partitioned` writes
`partitioned/hits_0.parquet` through `hits_99.parquet`.

## Demo datasets

`demo/README.md` lists the demo datasets, their converters, and the
Parquet conventions they share. Each converter reads upstream files from its
dataset's `raw/` directory and writes Snappy Parquet next to it:

```bash
fixture/fixture.sh graph dblp-ingest --overwrite              # demo/citation_network/v1/
fixture/fixture.sh amazon-reviews prepare --force             # demo/amazon_reviews_2023/parquet/
fixture/fixture.sh ember2024 prepare --split test --split challenge   # demo/ember2024/parquet/
fixture/fixture.sh kuairand prepare --force                   # demo/kuairand/parquet/
fixture/fixture.sh merrec prepare --force                     # demo/merrec/parquet/
```

For the Citation Network, follow the
[demo walkthrough](../website/docs/guides/datasets/citation-network.mdx) to start a local
server, register the generated Parquet files, and run the first graph query.

## Graph fixtures

To refresh the smaller cuGraph parity corpus and its optional Python oracle,
run `fixture/graph/prepare.sh --oracle`. It uses
`ALGEON_CUGRAPH_PYTHON` when set, otherwise the repository virtual environment
or `python3`.

`graph/rmat_generate.py` generates a deterministic synthetic R-MAT
(recursive matrix) edge-list fixture as Parquet, sized by `--scale` (vertex
count `2**scale`) and `--edge-factor` (edge count `edge_factor * 2**scale`):

```bash
fixture/fixture.sh graph rmat \
  --scale 22 --edge-factor 16 --skew skewed --seed 20260910 \
  --out-root fixture/graph/synthetic --force
```

`--skew skewed` uses the Graph500 R-MAT quadrant probabilities
(a=0.57, b=0.19, c=0.19, d=0.05); `--skew uniform` uses a flat 0.25/0.25/0.25/0.25
split (Erdos-Renyi-like, low degree skew) to isolate the effect of degree skew
in comparisons. Output goes to `<out-root>/rmat_s<scale>_e<edge_factor>_<skew>/`,
containing `edges.parquet` (`src` int64, `dst` int64, `weight` float64,
self-loops and duplicate edges retained) and a `_generation.json` manifest
recording the command line, sizes, a sha256 of the Parquet file, and degree
statistics. Generation is deterministic for identical arguments (including
`--chunk-edges`, which sets the RNG draw/row-group chunking): rerunning with
the same flags reproduces a byte-identical `edges.parquet`. `--force`
overwrites an existing output directory; without it, generation refuses to
replace one.

## Local data placement

Point each workload-local data directory at fast storage with a symlink, or
generate/download directly into it:

```bash
export ALGEON_FIXTURE_ROOT=/mnt/fast/algeon-fixtures
ln -s "$ALGEON_FIXTURE_ROOT/tpch"             fixture/tpc-h/data
ln -s "$ALGEON_FIXTURE_ROOT/tpcds"            fixture/tpc-ds/data
ln -s "$ALGEON_FIXTURE_ROOT/clickbench"       fixture/clickbench/data
ln -s "$ALGEON_FIXTURE_ROOT/citation_network" fixture/demo/citation_network/v1/parquet
ln -s "$ALGEON_FIXTURE_ROOT/amazon_reviews"   fixture/demo/amazon_reviews_2023/parquet
ln -s "$ALGEON_FIXTURE_ROOT/kuairand"         fixture/demo/kuairand/parquet
ln -s "$ALGEON_FIXTURE_ROOT/merrec"           fixture/demo/merrec/parquet
ln -s "$ALGEON_FIXTURE_ROOT/synthetic"        fixture/graph/synthetic
```

For an explicit external fixture, set `ALGEON_PARQUET_DIR` to its Parquet root.
It is intentionally workload-neutral because one process executes one
workload at a time; the workload validates the expected layout. The in-repo
directories above remain the implicit local defaults.
