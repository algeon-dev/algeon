# MerRec scale demo

The formal dataset uses all six source months: 1,268,092,738 events across
2,170 shards, totaling 166,075,974,430 compressed bytes. The October validation
dataset has 247,882,433 events. Acquisition and conversion commands live in the
[fixture README](../../README.md).

The saved browsing visualizations describe the original 494,357-event source shard.
Their graph has 1,711 market vertices; their feature table has 1,919 users.
Scale runs write separate observations and leave those captured results intact.
Stop the server before replacing a dataset and start a fresh server for each
dataset scope, so registered schemas and Parquet metadata match its files.

## Server and measurements

[`server.toml`](server.toml) configures a 94 GiB device ledger and
a 90 GiB query grant on the development host's 96 GB GPU, with one active
attempt and no resident cache. Smaller devices need smaller service limits.
Source batches use the query grant and decoded working-set observations by
default. An explicit `native.max_source_chunk_bytes` still limits batching.
The allocator enforces the grant; a larger limit permits larger working sets
without requiring every query to allocate the entire limit. Compressed file
size does not determine allocation demand.

Build a release server for performance measurements:

```bash
cargo build --workspace --all-features --release --bin algeon_server

# Hold the device lock on fd 9 so backgrounding targets the server process itself:
exec 9>/tmp/cudf-gpu.lock && flock -x 9
ALGEON_SERVER_CONFIG_FILE="$PWD/fixture/demo/merrec/scripts/scale/server.toml" \
ALGEON_SERVER_BIND=127.0.0.1:50064 \
target/release/algeon_server &
SERVER_PID=$!
```

The relational performance lane requires complete native execution. Run the
category join and user activity queries against the current dataset:

```bash
MERREC_ROOT=/mnt/algeon-nvme/algeon/fixture/demo/merrec
MERREC_REPORT="$PWD/target/merrec-scale/full/gpu"
MERREC_RESULTS="$MERREC_ROOT/scale-results/gpu"

python3 scripts/dev/merrec_run.py --uri grpc://127.0.0.1:50064 --register \
  --data-dir "$MERREC_ROOT/parquet" \
  --report-dir "$MERREC_REPORT" --results-dir "$MERREC_RESULTS" \
  --timeout 1800 --repeats 5 \
  fixture/demo/merrec/scripts/scale/01_category_engagement.sql \
  fixture/demo/merrec/scripts/scale/02_user_activity.sql
```

For the CPU SQL baseline, stop that server (`kill $SERVER_PID && wait $SERVER_PID 2>/dev/null`)
and restart it with `ALGEON_SERVER_NATIVE_EXECUTION_MODE=functions_only`. Run the identical SQL and input
files with separate `full/cpu` report and result directories. This mode keeps
ordinary relational SQL in DataFusion. Explicit cuGraph and cuVS functions
remain GPU functions, and are excluded from this CPU SQL comparison.

Every run retains Flight elapsed time, query statistics, an `EXPLAIN GPU`
coverage report, and complete results. The input manifest is copied from the
registered source directory after checking the table locations. Compare the
exact integer result rows between the two modes.
Report the first run separately from the median of subsequent runs, including
the CPU worker configuration and release binary checksum. These timings include
planning and complete result receipt; conversion and CSV export are excluded.
The first run may already read files cached by conversion. Each run record's
`source_cache_resident` gives the page-cache resident fraction of every source
file measured before that run; a cold read needs the files evicted first.

The validated six-month run used a release binary and cached source files.
The CPU baseline used 32 DataFusion target partitions. Native execution used
four source lanes and two source work items in flight. Both queries returned
identical CPU and GPU rows in all five runs. Medians below exclude the first run:

| Query | CPU | Native GPU |
|---|---:|---:|
| Category engagement join | 19.27 s | 5.16 s |
| User activity aggregation | 4.46 s | 2.15 s |

The former 64 MiB source target took 17.14 s for user activity. Grant-derived
batching and incremental integer-key aggregation reduced partial aggregations
from 11,072 to 256, and cumulative partial rows from 813,804,386 to 20,520,946.
Both measured queries used zero host boundaries and zero retries. Query
allocator peaks were 48.40 GiB for category engagement and 24.94 GiB for user
activity. Raw reports, binary checksums, and result comparisons for this run
are under `target/merrec-implementation/`.

## Item-user PageRank

[`04_item_pagerank.sql`](04_item_pagerank.sql) uses the existing item-user
experiment without changing its SQL. It filters `item_view` events, aggregates
repeated `(item_id, user_id)` interactions into edge weights, and maps users to
`-(user_id + 1)` to separate them from non-negative item IDs. The undirected
graph feeds PageRank; a result filter and Top-K return 20 item vertices.

```bash
python3 scripts/dev/merrec_run.py --uri grpc://127.0.0.1:50064 \
  --report-dir "$MERREC_REPORT" --results-dir "$MERREC_RESULTS" \
  --timeout 1800 --repeats 5 \
  fixture/demo/merrec/scripts/scale/04_item_pagerank.sql
```

Native negation support keeps the edge projection in the same GPU execution
as its filter and aggregation. `native_required` checks the complete statement,
including relational operations around cuGraph. The query computes its graph
input from the registered events and needs no saved graph snapshot.

Report source events, normalized graph edges, and graph vertices separately.
Flight latency includes relational preparation, graph construction, PageRank,
and result receipt. The graph runtime row measures graph construction and
algorithm execution. It excludes the preceding event aggregation and edge
normalization, and does not measure the complete exploration latency.

The complete six-month input produces 1,682,503,472 normalized directed edges
for the undirected graph and 87,055,073 vertices. All five runs of the unchanged
statement completed within the 90 GiB grant.
the median of the remaining four was 19.31 s. Each run had a query allocator
peak of 89.07 GiB, two native fragments, zero host boundaries, and zero retries.
PageRank converged after 75 iterations. No additional time or cohort filter
was needed.

The earlier allocation failures included redundant sort-key and edge-table
copies, an unused full-size native property buffer, and oversized weighted
sort workspace. Prepared-order deduplication now gathers the retained payload
once. Input owners retire after their last required read, and native weighted
construction uses the existing four-part sorting approach. PageRank also skips
the vertex-count probe used for betweenness seed policies; concatenating both
endpoint columns for that probe exceeded cuDF's row-count limit at this scale.

The runner saves the existing runtime artifact as `*.runtime.jsonl.gz`.
The footer's `data.attempt_report.final_domain_usage` records the query
allocator peak. GPU process samples from `nvidia-smi` include other allocation
overheads and are recorded separately when used. The two cuGraph host staging
limits remain finite; GPU-resident graph boundaries avoid host staging of the
complete edge and vertex tables.

## User vectors and batched search

`03_user_features.sql` joins all selected events to items and retains users with
at least 20 view events. Its 17 category-share features use the complete selected
time range. The original research's October 21 cutoff remains in
`prepare_tastes.sql` for the captured temporal experiment.

```bash
python3 scripts/dev/merrec_run.py --uri grpc://127.0.0.1:50064 --prepare-scale \
  --data-dir "$MERREC_ROOT/parquet" \
  --report-dir "$MERREC_REPORT" --results-dir "$MERREC_RESULTS" \
  --timeout 1800 --repeats 5 \
  fixture/demo/merrec/scripts/scale/06_batch_exact.sql \
  fixture/demo/merrec/scripts/scale/05_batch_cagra.sql
```

The CAGRA query builds an index over the complete feature table and searches the
first 10,000 users by ID in one batch, returning 10 neighbors each. Queries are
also members of the indexed dataset; self matches are allowed. Each SQL
invocation builds a fresh query-local index. Its elapsed time includes index
construction and search, and must be labeled accordingly.
`06_batch_exact.sql` searches the identical dataset and query batch with exact
brute-force kNN with no index-build phase. Compare its latency with CAGRA's
build-and-search latency before choosing an ANN method for these 17 features.
ANN comparisons need measured recall before publishing a
speedup. Category-share vectors can have equal distances, including identical
profiles; report ID overlap together with a check against each query's exact
kth-neighbor distance to distinguish ties from farther approximate neighbors.

The earlier vector measurement used a full feature table of 2,789,275 users.
The 10,000-query batch took
0.29 s for exact search and 14.23 s for CAGRA build and search (medians of the
last two of three runs). Use exact search as the vector demonstration for this
dataset. CAGRA's neighbor ID overlap with exact search was 94.165%; 98.603% of
its neighbors were within the exact kth-neighbor distance plus a squared-L2
tolerance of `1e-6`. Equal-distance profiles account for some ID differences.

## Full-scale exploration demos

Files `07` through `33` hold the full-scale examples published on the
algorithm pages and the MerRec investigation guide. Each SQL file is one statement over the registered source
tables, except the ANN files, which read the prepared `mr_taste64` table.

| File | Algorithms | Question |
|---|---|---|
| `07_brand_overlap.sql` | Overlap | Which brands draw most of their fans from lululemon's audience? |
| `08_brand_twins.sql` | Jaccard | Which brand entries share almost the same fans? |
| `09_shopping_worlds.sql` | Jaccard, Leiden | Which shopping worlds cut across official categories? |
| `10_barbie_tie_ins.sql` | Personalized PageRank, PageRank | Which brands moved closer to Barbie fans after July 2023? |
| `11_brand_map.sql` | Jaccard, Leiden, ForceAtlas2 | Brand map placed by shared fans and colored by world |
| `12_session_audit.sql` | Weakly connected components | Is `session_id` a per-user session key? |
| `13_pokemon_lookalikes.sql` | Brute-force kNN | Do lookalikes of Pokemon buyers buy Pokemon later? |
| `14_taste64.sql` | none | Prepares 64-wide taste vectors for `mr_taste64` |
| `15` to `21` | Brute-force kNN, CAGRA, IVF-Flat, IVF-PQ | All-shopper neighbor graph timing and recall |
| `28`, `29` | Brute-force kNN, CAGRA | The same search for 10,000 query shoppers |
| `22_shopper_personas.sql` | KMeans, Top-K | Persona size, buyer share, and GMV per shopper |
| `23_propensity_logreg.sql`, `24_propensity_forest.sql` | Logistic regression, random forest classifier | Next-month buyers ranked by classifier probability against a recent-purchase rule |
| `25_gmv_forecast.sql` | Random forest regressor | Share of next-month GMV held by the top-ranked shoppers |
| `26_propensity_training_features.sql` | none | Training features for the offline XGBoost model |
| `27_propensity_xgboost.sql` | Forest predict | Ranked audiences from XGBoost scores |
| `30_audience_funnel.sql` | Personalized PageRank, brute-force kNN, forest predict | Which 5,000 shoppers should a Pokemon campaign reach? Graph affinity, taste lookalikes and an XGBoost ranking, each scored against later purchases |
| `31_world_bridges.sql` | Jaccard, Leiden, betweenness centrality | Which brands connect the shopping worlds? |
| `32_barbie_control_hot_wheels.sql`, `33_barbie_control_nike.sql` | Personalized PageRank, PageRank | The Barbie statement with a control seed (Hot Wheels, Nike) |

The like-based brand graphs use distinct user-brand pairs from all
182,889,825 `item_like` events. User vertices are `-(user_id + 1)`, so they
never collide with brand IDs. The propensity cohorts use 92 days of
features before a cutoff (2023-08-01 for training, 2023-09-01 for
evaluation) and label a completed purchase in the following 30 days.

`--prepare-scale` builds both `03_user_features` and `14_taste64`, then
registers `mr_scale_tastes` and `mr_taste64`. Train the forest-predict model
after exporting its features; the server reads it from the `[models]` root
in [`server.toml`](server.toml):

```bash
MERREC_ROOT=/mnt/algeon-nvme/algeon/fixture/demo/merrec
MERREC_REPORT="$PWD/target/merrec-scale/full-demos/gpu"
MERREC_RESULTS="$MERREC_ROOT/scale-results/full-demos"
S=fixture/demo/merrec/scripts/scale

python3 scripts/dev/merrec_run.py --uri grpc://127.0.0.1:50064 --prepare-scale \
  --data-dir "$MERREC_ROOT/parquet" \
  --report-dir "$MERREC_REPORT" --results-dir "$MERREC_RESULTS" \
  --timeout 1800 $S/26_propensity_training_features.sql
python3 $S/train_propensity_model.py \
  "$MERREC_RESULTS/26_propensity_training_features.parquet" \
  fixture/demo/merrec/models/propensity_xgb.json

python3 scripts/dev/merrec_run.py --uri grpc://127.0.0.1:50064 \
  --report-dir "$MERREC_REPORT" --results-dir "$MERREC_RESULTS" \
  --timeout 1800 --repeats 3 \
  $S/07_brand_overlap.sql $S/08_brand_twins.sql $S/09_shopping_worlds.sql \
  $S/10_barbie_tie_ins.sql $S/11_brand_map.sql $S/12_session_audit.sql \
  $S/13_pokemon_lookalikes.sql $S/15_ann_exact.sql $S/16_ann_cagra.sql \
  $S/17_ann_ivf_flat.sql $S/18_ann_ivf_pq.sql $S/22_shopper_personas.sql \
  $S/23_propensity_logreg.sql $S/24_propensity_forest.sql \
  $S/25_gmv_forecast.sql $S/27_propensity_xgboost.sql \
  $S/28_ann_exact_10k.sql $S/29_ann_cagra_10k.sql
python3 scripts/dev/merrec_run.py --uri grpc://127.0.0.1:50064 \
  --report-dir "$MERREC_REPORT" --results-dir "$MERREC_RESULTS" --timeout 1800 \
  $S/19_ann_recall_cagra.sql $S/20_ann_recall_ivf_flat.sql $S/21_ann_recall_ivf_pq.sql
```

The training script needs `pyarrow` and `xgboost`. The algorithm pages
report the median Flight latency of the runs after the first, the native
fragment and host boundary counts, and the query allocator peak of each
statement.

Captures of `07` to `29` on 2026-10-07 used a release server built from commit `10586fb3d`
plus uncommitted engine fixes (whole-input `OVER ()` windows, temporal casts
and checked timestamp arithmetic, union inputs that read one producer twice,
and rejection and memory-failure diagnostics), the configuration above, and
cached source files. Single-run statements report that run's latency.

Statements `12` and `31` were recaptured on 2026-10-15 with a release server
built from commit `d4b48c569` and the configuration above. After `--register` and a `CREATE EXTERNAL TABLE` for
`mr_taste64` over the existing `14_taste64` output, one server ran `08`,
`09`, `10`, `12`, `13`, `27`, `30` and `31` with `--repeats 4`, in that
order. The table reports the median of runs 2 to 4. The guide capture for
`10` comes from the fresh server described next.

Statements `10`, `32` and `33` were recaptured the same day with the same
binary on a freshly started server. After `--register`, it ran each statement
four times back to back, starting with `10`. The first run of `10` was
therefore the first query on that server, and the Barbie page reports it
separately. Each
period's DISTINCT edge relation in `10`, `32` and `33` is computed once and
read by both graph calls, and the fragment count includes those two
producers. The result rows of `10`, `32` and `33` are identical to the
2026-10-07 captures.

Each run record of the 2026-10-15 and 2026-12-28 captures carries
`source_cache_resident`, the resident fraction of each source file measured
with `mincore` before the run; for each statement it did not change across
runs 2 to 4.

Statements `11`, `13`, `15` to `21`, `23`, `24`, `28` and `29` were
recaptured on 2026-12-22 with a release server built from commit `acae774e5`
plus the change that renamed the function options, the configuration above and
cached source files. They ran three times, except `19` to `21`, which ran
once. `mr_taste64` was created from `14_taste64.sql` on the same server.

Statements `08`, `09`, `27` and `30` were rewritten and recaptured on
2026-12-28 with a release server built from commit `a48c96c02` and the
configuration above. One server created `mr_taste64` from `14_taste64.sql`,
then ran each statement four times back to back. The result rows of `08` and
`27` are identical to the earlier captures, and `09` returned the same groups
under other numbers.

`22` was not recaptured. On that server it stops with
`query_memory_limit_exceeded` under the 90 GiB query limit, as does
`03_user_features.sql`. Its row is the 2026-10-07 run.

| File | Runs | Median after first (s) | Native fragments | Host boundaries | Allocator peak (GiB) |
|---|---:|---:|---:|---:|---:|
| `07_brand_overlap.sql` | 3 | 6.12 | 3 | 0 | 17.20 |
| `08_brand_twins.sql` | 4 | 2.13 | 6 | 0 | 37.83 |
| `09_shopping_worlds.sql` | 4 | 4.06 | 7 | 0 | 27.76 |
| `10_barbie_tie_ins.sql` | 4 | 3.05 | 11 | 0 | 29.70 |
| `11_brand_map.sql` | 3 | 5.27 | 12 | 0 | 44.53 |
| `12_session_audit.sql` | 4 | 1.58 | 2 | 0 | 33.83 |
| `13_pokemon_lookalikes.sql` | 3 | 9.07 | 9 | 0 | 50.80 |
| `15_ann_exact.sql` | 3 | 37.87 | 4 | 0 | 3.87 |
| `16_ann_cagra.sql` | 3 | 9.11 | 4 | 0 | 4.56 |
| `17_ann_ivf_flat.sql` | 3 | 8.34 | 4 | 0 | 3.91 |
| `18_ann_ivf_pq.sql` | 3 | 4.69 | 4 | 0 | 3.91 |
| `19_ann_recall_cagra.sql` | 1 | 46.13 | 7 | 0 | 5.34 |
| `20_ann_recall_ivf_flat.sql` | 1 | 46.45 | 7 | 0 | 4.69 |
| `21_ann_recall_ivf_pq.sql` | 1 | 42.19 | 7 | 0 | 4.69 |
| `22_shopper_personas.sql` | 3 | 49.39 | 7 | 0 | 29.14 |
| `23_propensity_logreg.sql` | 3 | 8.52 | 4 | 0 | 75.18 |
| `24_propensity_forest.sql` | 3 | 11.11 | 4 | 0 | 75.18 |
| `25_gmv_forecast.sql` | 3 | 30.06 | 4 | 0 | 21.79 |
| `27_propensity_xgboost.sql` | 4 | 2.54 | 3 | 0 | 26.32 |
| `28_ann_exact_10k.sql` | 3 | 0.30 | 4 | 0 | 1.56 |
| `29_ann_cagra_10k.sql` | 3 | 8.32 | 4 | 0 | 2.04 |
| `30_audience_funnel.sql` | 4 | 3.64 | 12 | 0 | 24.99 |
| `31_world_bridges.sql` | 4 | 8.15 | 15 | 0 | 54.46 |
| `32_barbie_control_hot_wheels.sql` | 4 | 3.03 | 11 | 0 | 29.70 |
| `33_barbie_control_nike.sql` | 4 | 3.02 | 11 | 0 | 29.68 |

Each website capture records the `binary_sha256` of the server that
produced it.

Results that vary between runs: ForceAtlas2 coordinates, Leiden community
numbers (the grouping itself repeated, in `31` as well), KMeans persona sizes, the lookalike
count (19,123 to 19,125 across the four `30` runs, from distance ties that also move the `13`
count by a few shoppers), logistic regression buyer counts (by up to 28), and ANN mean
distances. The other statements returned identical rows in every run.
