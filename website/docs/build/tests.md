---
sidebar_position: 4
sidebar_label: Tests
description: Focused development checks, the local pre-merge gate, failure reruns, and acceptance runs.
---

# Tests

Run [targeted checks](#targeted-edit-loops) during development. Reserve the
[full gate](#the-full-gate) for pre-merge validation or an explicit request.
Documentation-only changes need no Cargo or GPU checks.

| Goal | Command | Environment |
| --- | --- | --- |
| [One package](#targeted-edit-loops) | `cargo nt -E 'package(<package>)'` | Native libraries, GPU for GPU tests |
| [Broader CPU checks](#broader-cpu-checks) | `bash scripts/check_all.sh --fast` | Native libraries |
| [GitHub Actions checks](#native-free-checks) | `bash scripts/check_all.sh --native-free` | All four submodules, no GPU needed |
| [Pre-merge validation](#the-full-gate) | `bash scripts/check_all.sh` | Native libraries and GPU |

Install the [test tools](./prerequisites.md#rust-toolchain-and-test-runner).
Run `python3 scripts/dev/doctor.py` to inspect the current checkout's tools,
Cargo settings, native paths, test selectors and latest gate summary.
The report is read-only. A previous summary can describe a different revision.
For native tests, [configure the build shell](./from-source.md#2-configure-the-build-shell)
and build the native libraries first. GPU tests wait on `/tmp/cudf-gpu.lock`.
Stop competing benchmarks or servers before running them.

From the checkout root, set the loader paths for direct Cargo commands.
The gate sets them automatically.

```bash
export LD_LIBRARY_PATH="$PWD/target/native/cudf-install/lib:$PWD/target/native/cuvs-install/lib:$PWD/target/native/cugraph-install/lib:$PWD/target/native/cuml-install/lib:$PWD/target/native/cugraph-build"
```

For downstream applications, follow [Application Build](./application-build.md#4-build-and-run-the-application).
For new tests, see the [test layout](https://github.com/algeon-dev/algeon/blob/main/scripts/test-harness.md#test-layout).

## Development checks

### Targeted edit loops

`cargo ntl` lists tests and `cargo nt` runs them. Both build the workspace
with all features and require an up-to-date `Cargo.lock`. Use the same
`-E` filter for both commands. A run with no matching tests fails.

```bash
cargo ntl -E 'package(<package>)'                             # preview the selection
cargo nt -E 'package(<package>)'                              # what you changed
cargo nt -E 'rdeps(<package>)'                                # everything downstream
cargo nt -E 'binary_id(<package>::<target>) & test(=<full-name>)' # exact test path
cargo nt -E 'not group(gpu) & not group(gpu-exclusive)'       # CPU only
cargo nt -E 'package(bench)'                                  # the non-default bench package
cargo nt -E '<same filterset>' -R <run-id>                   # recorded run
```

Nextest isolates process-wide allocator and backend state. Reserve
`cargo test` for [doctests](#doctests).

Run `bash scripts/dev/fmt.sh` to format with the pinned nightly or add
`--check` to report differences. For lint and documentation checks, scope `DOCS_RS` to the
commands shown. Native test builds need linking enabled.

```bash
bash scripts/dev/fmt.sh --check
DOCS_RS=1 CARGO_TARGET_DIR=target/native-free cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
DOCS_RS=1 CARGO_TARGET_DIR=target/native-free RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --locked --no-deps --keep-going
DOCS_RS=1 CARGO_TARGET_DIR=target/check-all/public-api bash scripts/ci/check_public_api_surface.sh check --all-features
```

When a change affects code compiled only with features off, also run the
gate's second Clippy command.

```bash
DOCS_RS=1 CARGO_TARGET_DIR=target/native-free cargo clippy -p algeon-query-engine -p algeon --all-targets --no-default-features --locked -- -D warnings
```

Run the [public API](https://github.com/algeon-dev/algeon/blob/main/scripts/test-harness.md#api-documentation-boundary)
policy tests separately.

```bash
bash scripts/ci/tests/check_public_api_surface_tests.sh
```

### Broader CPU checks

This runs formatting, native source checks, policy tests and CPU nextest
cases. CPU tests still link native libraries. Both `--fast` and the full gate
reject a nonempty `ALGEON_TEST_CASES`. Set it only on the focused `cargo nt`
command that selects the table.

```bash
bash scripts/check_all.sh --fast
```

### Native-free checks

Use this on hosts without RAPIDS. It runs static checks and tests that
can build without native dependencies. Check out all four submodules first.

```bash
bash scripts/check_all.sh --native-free
```

The harness defines its workspace
checks and [coverage exceptions](https://github.com/algeon-dev/algeon/blob/main/scripts/test-harness.md#feature-coverage).

## The full gate

Run it from the checkout root. Do not wrap nextest or the full gate in `flock`.
The run-wrapper owns test locking. Non-test GPU commands, including benchmarks,
servers and tools, take the lock separately.

```bash
bash scripts/check_all.sh
```

Follow `summary.tsv` in the directory printed as `logs=...` at startup.
Concurrent runs can change `target/check-all/latest`. A failed phase
fails the gate. See [the harness](https://github.com/algeon-dev/algeon/blob/main/scripts/test-harness.md#harness-internals)
for scheduling and build reuse.

To test external applications against packaged archives, run the separate
[consumer check](https://github.com/algeon-dev/algeon/blob/main/scripts/test-harness.md#doctests-and-build-support)
with native installs and a GPU.

```bash
bash scripts/ci/check_registry_consumer.sh
```

### Investigate a slow run

Compare the start times and durations in `summary.tsv`. Phases overlap;
adding their durations overstates elapsed time. Check the longest sequence
before changing the test suite.

| Slow phase | Evidence |
| --- | --- |
| `test-build` or `doctests` | Inspect the phase log for build locks and native compilation. Check the printed toolchain and [architecture selection](./from-source.md#choosing-cuda-architectures). |
| `tests` | Use `gate/junit.xml` in that run directory for case times. Look for GPU lock waits in failure output. |
| `feature-isolation` | Compare `feature-isolation/shard-*.log` for the longest Cargo invocations. `union.txt` records the selected commands. |
| `policy-scripts` | Read the elapsed seconds after each script in `policy-scripts.log`. |

### Passing run

Find phase logs under `target/check-all/run.*/`. A successful full run ends
with this line.

```text
OK: full pre-merge gate passed.
```

`--fast` provides partial coverage only.

### On failure

Read the failed phase's log. Exit status 2 before any phase indicates
an argument, tool or environment error. For native library errors, check
prefixes and GPU architecture settings.

For a [recorded run](./prerequisites.md#rust-toolchain-and-test-runner),
use the ID printed at the start of nextest's output in the failed phase
log. Without a recording, repeat the original selection without `-R`.

| Failed phase | Rerun from that recording |
| --- | --- |
| `tests` | `cargo nt -P gate -R <run-id>` |
| `cpu-tests` | `cargo nt -E 'not group(gpu) & not group(gpu-exclusive)' -R <run-id>` |

Use `cargo nextest replay -R <run-id>` to view stored results without rerunning tests.
Repeat the full gate for final pre-merge validation.

## Doctests

Doctests need the absolute loader paths above and the GPU lock wrapper.

<details>
<summary>Doctest command</summary>

```bash
NEXTEST_TEST_GROUP=gpu scripts/ci/nextest_gpu_lock.sh /tmp/cudf-gpu.lock \
  cargo test --workspace --all-features --locked --doc --no-fail-fast
```

</details>

## Multi-GPU tests

Multi-GPU cases are ignored by default and require at least two visible
devices. On a host with that inventory, select them explicitly:

```bash
cargo nt --run-ignored only -E '
binary(/multi_gpu|multi_device/)
  | binary_id(algeon-query-engine::gpu_backend_shared_tests_gpu)
  | (binary_id(algeon-cudf::interop_contracts_gpu) & test(/::(device_event_export_rejects_readiness_from_another_device|helper_built_exports_reject_cross_device_inputs)$/))
  | (binary_id(algeon-cudf) & test(cross_device_secondary_is_rejected_with_public_classification))
  | (binary_id(algeon-query-runtime) & test(/^runtime::cache::local_parquet::tests::source_copy_rejects_a_cache_domain_on_another_device$/))
  | (binary_id(algeon-query-runtime) & test(/(multi_device_registry::|device_local_cleanup_fault_seals_retry_on_a_frozen_eligible_alternate|queued_placement_folds_a_native_fault_into_the_ledger_before_retargeting|query_admission_waiter_timeout_reports_the_selected_device_requirement)/))
'
```

These cases assert the device precondition when explicitly run. A single-GPU
invocation reports a precondition failure. The device identity test needs
four visible GPUs and has a separate command.

```bash
cargo nt --run-ignored only -E 'binary_id(algeon::p6_device_identity_tests_gpu_exclusive)'
```

## Feature flags

| Feature | Enables |
| --- | --- |
| `cugraph` | cuGraph graph algorithms callable from SQL |
| `cuvs` | cuVS UDTFs (exact kNN, KMeans, PCA) and their GPU execution |
| `cuml` | cuML UDTFs (truncated SVD, HDBSCAN, UMAP, logistic regression, random forests) and their GPU execution, which requires the native cuML install from `scripts/build/build_libcuml.sh` |
| `nvml` | Optional NVML device diagnostics; see [NVML diagnostics](./application-build.md#nvml-diagnostics) |

Add `nvml` explicitly to `bench` or `tools` for diagnostics. Select a
backend feature alongside it for `tools`.

```bash
cargo build -p bench --features nvml
cargo build -p tools --features single-node-multi-gpu-validate-run,nvml
```

To start the server with every feature, including NVML, run the following.

```bash
cargo run -p algeon-server --all-features --bin algeon_server
```

## Acceptance runs outside the gate

These checks need external data or services. Run each from the repository
root. The commands include GPU locking.

<details>
<summary>TPC-DS parity report</summary>

Provide the complete dataset. Set `ALGEON_TPCDS_CPU_TARGET_PARTITIONS` (default 16) and `ALGEON_TPCDS_CPU_BATCH_SIZE` (default 8192) for the CPU baseline. `ALGEON_TPCDS_CPU_MEMORY_LIMIT_BYTES` limits its memory; unset is unlimited. `ALGEON_TPCDS_QUERY_TIMEOUT_SECONDS` stops an execution on either path after that time; unset is unlimited. When the CPU path fails, `ALGEON_TPCDS_PARITY_DUCKDB_BIN` names a DuckDB binary that answers the query, and `duckdb_native_parity_status` compares that answer with the GPU result.

```bash
ALGEON_PARQUET_DIR=/path/to/complete/tpcds-sf1 flock /tmp/cudf-gpu.lock cargo run -p bench --all-features --bin native_tpcds_parity_report
```

</details>

<details>
<summary>TPC-H execution report</summary>

Provide a complete TPC-H dataset.

```bash
ALGEON_PARQUET_DIR=/path/to/complete/tpch-sf1 flock /tmp/cudf-gpu.lock cargo run -p bench --all-features --bin native_tpch_execution_report
```

</details>

<details>
<summary>TPC-H benchmark</summary>

Use scale 1, 10, 100, 300, 500 or 1000. For 300 and above, set `--parquet-dir` or `ALGEON_PARQUET_DIR`. `ALGEON_TPCH_CPU_TARGET_PARTITIONS` defaults to available parallelism. The absolute and relative tolerances `ALGEON_TPCH_BENCH_PARITY_FLOAT_ABS_TOLERANCE` and `ALGEON_TPCH_BENCH_PARITY_FLOAT_REL_TOLERANCE` each default to `1e-8`.

```bash
bash scripts/dev/bench_one.sh tpch all --scale 500 --parquet-dir /path/to/complete/tpch-sf500
```

</details>

<details>
<summary>TPC-H benchmark over Iceberg</summary>

Configure `[s3]` and `[[iceberg.catalogs]]` and supply all eight tables. The binary reads `ALGEON_TPCH_BENCH_ICEBERG_CONFIG` and `ALGEON_TPCH_BENCH_ICEBERG_SCHEMA`. Set `ALGEON_TPCH_BENCH_REFERENCE_PARQUET_DIR` for a local reference and `ALGEON_TPCH_BENCH_SKIP_CPU` to compare only against that reference.

```bash
bash scripts/dev/bench_one.sh tpch all --scale 1 --iceberg-config server.toml --iceberg-schema rest.tpch_sf1
```

</details>

<details>
<summary>Sustained-load goodput</summary>

Use the same GPU and dataset for calibration and measurement.

```bash
crates/bench/scripts/run_goodput_matrix.sh calibrate g1
```

</details>

<details>
<summary>Python-cuGraph comparison</summary>

Install Python cuGraph. Other cases include `pagerank`, `bfs-utf8-include-edges`, `bfs-utf8-path` and `bfs-utf8-predicates`.

```bash
flock /tmp/cudf-gpu.lock cargo run -p tools --all-features -- cugraph-fixture-e2e bfs-include-edges
```

</details>

<details>
<summary>S3 Parquet scans and COPY</summary>

Replace `<bucket>` and configure AWS credentials. The test writes and deletes objects, and checks that a rewritten object gets a new [vector index](../design/gpu-table-functions.mdx#vector-index-reuse). `ALGEON_S3_PARQUET_E2E_REGION` defaults to `AWS_REGION` or `us-east-1`. Set `ALGEON_S3_PARQUET_E2E_ENDPOINT` for a path-style service.

```bash
ALGEON_S3_PARQUET_E2E_BUCKET='<bucket>' flock /tmp/cudf-gpu.lock cargo run -p tools --features s3-parquet-e2e -- s3-parquet-e2e
```

</details>

<details>
<summary>Iceberg REST and Glue catalogs</summary>

Start `crates/tools/fixtures/iceberg-local/compose.yaml` first. It shares port 9000 with the standalone RustFS fixture below. `ALGEON_S3_LOCAL_PORT`, `ALGEON_ICEBERG_LOCAL_REST_PORT` and `ALGEON_ICEBERG_LOCAL_GLUE_PORT` move its ports for both compose and the test.

The test covers catalog listings, aggregates, schema changes, position deletes and vector index reuse across snapshots. It also serves both catalogs with a [local metadata mirror](../integration/data-sources.mdx#local-metadata-mirror) and counts the S3 and catalog requests of each query, for both `on_miss` values.

```bash
AWS_ACCESS_KEY_ID=algeon-e2e AWS_SECRET_ACCESS_KEY=algeon-e2e-secret flock /tmp/cudf-gpu.lock cargo run -p tools --features iceberg-local-e2e -- iceberg-local-e2e
```

</details>

To run the S3 checks locally with RustFS, use the fixture credentials below.

```bash
docker compose -f crates/tools/fixtures/s3-local/compose.yaml up -d --wait
ALGEON_S3_PARQUET_E2E_ENDPOINT=http://127.0.0.1:9000 ALGEON_S3_PARQUET_E2E_BUCKET=algeon-e2e \
AWS_ACCESS_KEY_ID=algeon-e2e AWS_SECRET_ACCESS_KEY=algeon-e2e-secret \
  flock /tmp/cudf-gpu.lock cargo run -p tools --features s3-parquet-e2e -- s3-parquet-e2e
docker compose -f crates/tools/fixtures/s3-local/compose.yaml down -v
```

For any performance claim, use `--release` builds, compare rows produced by
the same harness, and label warmup count, iteration count, source cache
policy, and source chunk profile. See the
[benchmark reference](../reference/benchmarks/).
