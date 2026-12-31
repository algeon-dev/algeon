# Repository scripts

`scripts/check_all.sh` is the single canonical pre-merge entry point. The
remaining tooling is grouped by responsibility so developers do not need to
search an undifferentiated script list.

Read [AGENTS.md](AGENTS.md) before maintaining build, CI, or packaging tooling;
it links to [harness maintenance](test-harness.md) and the build contracts.

| Directory | Responsibility |
| --- | --- |
| `build/` | Shared Cargo build-script support, build-policy checks, and CPU packaging policy |
| `ci/` | Validation policies, parsers, and the compatibility `test_all.sh` alias |
| `ci/tests/` | Isolated fault-injection and orchestration tests for CI tooling |
| `dev/` | Explicit, manually invoked developer and workload helpers |

`bash scripts/dev/fmt.sh` formats the workspace with the pinned nightly.
Add `--check` for the same read-only check the gate runs.

Developer maintenance helpers under `dev/` include
`bindings.sh` (the single checked-in cuDF/cuGraph/cuVS bindings entry) and
`clean_target_artifacts.sh` (report / mold-temp / `cargo clean`). Cleanup is
never an implicit side effect of a test command. `merrec_verify_common.py`
provides the shared saved-query metadata reader used by the community and
supervised verification scripts. Local policy checks keep native source
registry and workspace publication-policy failures separate in the full gate.

`dev/new_worktree.sh` creates a sibling worktree with its pinned submodules.
Source the generated `.envrc.sh` to select its root and Cargo target and
apply `dev/reset_native_environment.sh` as in the [repository build shell](../website/docs/build/from-source.md#2-configure-the-build-shell).
`ci/tests/check_new_worktree_tests.sh` exercises that setup in a temporary Git
repository.

`python3 scripts/dev/doctor.py` inspects the local validation environment.
It reports Cargo toolchains and overrides, nextest recording settings,
checkout-native prefix directories, loader paths, test selectors, GPU inventory,
and the latest recorded gate status. Run it before choosing a focused check.
Its focused suite is `python3 -B scripts/dev/tests/test_doctor.py`.

`dev/merrec_benchmark.py` generates nested graph windows and vector query
batches for `dev/merrec_run.py`, runs the exact FAISS baseline on frozen taste
features, and summarizes existing runtime spans. Reproduction commands and
timing boundaries live in the [MerRec scale benchmark guide](../fixture/demo/merrec/scripts/scale/benchmark.md).
Its focused checks are `python -m unittest discover -s scripts/dev/tests -p test_merrec_benchmark.py`
in the provisioned NumPy/PyArrow environment.

`dev/server_load_driver.py` runs the server load benchmark: a CPU reference
pass, the closed-loop streams matrix and the open-loop overload rates against
release binaries it stages under `--out-dir`. It needs the GPU and takes
`/tmp/cudf-gpu.lock` per server lifetime. Its module docstring lists the
prerequisites and the full-matrix commands. `dev/server_load_analyze.py`
summarizes the same run directory into `tables.md` and `results.json`.
`dev/page_cache.py` holds the page-cache residency, eviction and memory
counters that this driver and the relational driver share.

`dev/relational_benchmarks_driver.py` produces every number of the website's
relational benchmarks page from one build: TPC-H at SF100 and SF500,
TPC-DS at SF100 and SF1000, and the server load matrix. Its stages
(`build`, `tpch ID`, `tpch-memory ID`, `tpcds ID`, `tpcds-memory ID`, `server-load`, `check`, `website`, `run-all`)
write DONE or STOP into `target/relational-benchmarks/RUN`, and the `website`
stage runs the three generators under `website/scripts/` only when the release
gate in its module docstring passes. The driver does not take
`/tmp/cudf-gpu.lock`; `bench_one.sh` and `server_load_driver.py` take it for
each GPU process. Its focused check is
`python3 -m unittest discover -s scripts/dev/tests -p test_relational_benchmarks_driver.py`.

`ci/release_archives.py --output /tmp/algeon-release` packages the allowlist
owned by `ci/check_workspace_publication.py` with the adapter's release
features. It checks normalized dependency versions, docs.rs metadata and
native build inputs, then retains archives, extracted sources, the source
lockfile, `release.json`, `patches.toml` and logs outside the checkout.
`--require-clean` rejects dirty release sources; development checks permit
working-tree edits. Its fault-injection suite is
`python3 scripts/ci/tests/check_release_archives_tests.py`.

`ci/check_docsrs_native_free.sh` runs in the full gate's `docsrs-native-free`
phase. It prepares those archives, or reuses `--archives DIR`, and documents
every release crate with its own docs.rs features. It replaces native/CUDA
selectors with nonexistent paths, clears Cargo configuration and fetches
dependencies before building. Strict rustdoc then runs offline with
`DOCS_RS=1`; current Cargo build-script messages and outputs must contain no
sys-crate native linker directives. `native-free-evidence.json` records those
paths and outputs. This local check does not provide the hosted docs.rs
filesystem or network sandbox. `--target-dir DIR` reuses an external
compilation cache across archive preparations.

`ci/check_registry_consumer.sh` invokes `ci/registry_consumer.py` for the
separate release application gate. It builds the documented fixture from
archives, validates dependency resolution and loader identities, executes
feature-selected queries from another cwd, and checks native discovery
failures. Both fresh application resolution and the source lockfile lane
run by default. Its isolated suite is
`python3 scripts/ci/tests/check_registry_consumer_tests.py`.

`ci/check_nvml_opt_in.py` runs in the full gate's feature-isolation phase. It
resolves each workspace package selection on its own and fails when NVML
enters a selection that does not name `nvml`. Its isolated suite is
`python3 scripts/ci/tests/check_nvml_opt_in_tests.py`.

`ci/nextest_gpu_lock.sh` is the nextest run-wrapper that every test runs
through (configured in `.config/nextest.toml`): it takes `/tmp/cudf-gpu.lock`
shared for the `gpu` test group and exclusive for `gpu-exclusive`. CPU tests
run without the lock and with CUDA devices hidden. Its self-test is
`ci/tests/check_nextest_gpu_lock_tests.sh`.

`ci/check_third_party_data.py` runs in the policy phase. It confines the CC
BY-NC derived MerRec captures to `website/static/data`, requires their
`license` field, keeps `LICENSE-MERREC.md` and `NOTICE` in step with the
tracked files, and rejects Docker packaging scripts that reference the website
or fixture trees. The contract lives in
[Third-party data](test-harness.md#third-party-data); its fault-injection
suite is `python3 scripts/ci/tests/check_third_party_data_tests.py`.

`ci/check_test_layout.py` runs once. In `--fast` it checks layout during
`policy-scripts`. In the other modes `orphan-sources` checks layout and
source coverage together using the current clippy artifact streams. Missing
dep-info and uncovered tracked Rust files fail the check. Its isolated suite is
`python3 scripts/ci/tests/check_test_layout_tests.py`; the contract lives in
[Test layout](test-harness.md#test-layout).

Repository-owned policy data lives in `.config/policies/`; standard tool
configuration such as `.config/nextest.toml` (the only test-lane source)
remains at the location expected by that tool. When moving or adding a
script, update this map and all callers in the same change.

Use [deslopify](../.agents/skills/deslopify/SKILL.md) for code and test
reviews. It requires no external similarity service.
`ci/check_prose_slop.sh` checks wording and Markdown front matter under
`website/docs`, in agent instructions and skills, and in the
[domain writing guide](../.config/policies/algeon_domain_anti_slop.md).
Use `--staged` to read the index, `--changed` for tracked working-tree
changes against HEAD, or pass paths to include new documents. Its self-test
is `ci/tests/check_prose_slop_tests.sh`.

`check_all.sh` runs the full pre-merge gate without arguments, or accepts
`--fast` for a partial edit loop (policy checks, rustfmt, and CPU tests) or
`--native-free` for the partial subset that needs no GPU or native build, which
`.github/workflows/ci.yml` runs. `ci/native_free_packages.py` selects that
mode's test packages from Cargo metadata.
`ci/cargo_toolchain_environment.py` prints the effective Cargo toolchain
environment at gate startup. `ci/tests/check_check_all_tests.py` exercises
gate ordering, loader propagation and failure continuation with mocked Cargo.
`ci/tests/check_single_brand_tests.py` checks indexed blobs, dirty contents,
symlink targets and pending deletions against `ci/check_single_brand.sh`.
Pending deletions have no working-tree content; their indexed paths and blobs
remain subject to the branding check.

`ci/check_docker_scripts.sh` runs `bash -n` on `docker/*.sh` and `sh -n` on
each `RUN` body of `docker/Dockerfile`, naming the instruction's first line on
failure. It needs no staged payload or Docker daemon; a full `docker build`
is not part of the gate. Its self-test is
`ci/tests/check_docker_scripts_tests.sh`.
`ci/tests/check_cpu_packaging_tests.sh` drives
`build/cpu_packaging_policy.py` and `docker/build-image.sh` with fake
`cargo`, `nvcc`, `readelf`, `ldd` and `docker` commands. It covers the build
record and its `cargo metadata` capture, the manifest and `SHA256SUMS`, the
license directory staged by `docker/stage_licenses.py`, the image tag and
build arguments, and the loader-closure failures of
`docker/validate-loader-closure.sh`.
`ci/tests/check_publish_image_tests.sh` runs `docker/publish-image.sh` with
fake `docker` and `git` commands and covers each label check that refuses a
release, the dry run, the tag-and-push sequence, and moving `latest` only for
the highest release tag.

`ci/check_public_api_surface.sh` compares the API snapshots and invokes
`ci/check_public_api_docs.py` for the
[API documentation boundary](test-harness.md#api-documentation-boundary).
The documentation check uses complete workspace rustdoc JSON to inspect owner
types reached through the application API. Its real-rustdoc regression suite,
`ci/tests/check_public_api_docs_tests.py`, runs from the existing snapshot
policy self-test in `ci/tests/check_public_api_surface_tests.sh`.

Native build helpers also run from this root and default to the repo-local
prefixes `target/native/cudf-install`, `target/native/cuvs-install`, and
`target/native/cugraph-build`. Native source is resolved only through the root
submodules under `components/*`; component-local wrapper scripts are not a
second entry point.
