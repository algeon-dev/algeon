---
sidebar_position: 3
title: Build from Source
description: Clone Algeon and its submodules, configure the build shell and build cuDF/RMM, cuVS, cuGraph, cuML and the Rust workspace.
---

# Build from Source

If your Rust application uses published crates, follow
[Application Build](./application-build.md) instead. Build only the
native libraries you need from the matching tag, then build your application
in its own directory.

Before you start:

- [Prerequisites](./prerequisites.md) are installed: CUDA toolkit with `nvcc`,
  a RAPIDS-compatible host compiler, CMake, Ninja, `clang`, `mold`, `patchelf`
  (the native install scripts bind each library's RUNPATH with it), the
  [cuTile Python environment](./prerequisites.md#cutile-python-environment)
  for cuVS, and Rust. Step 5 also needs the
  [contributor gate tools](./prerequisites.md#rust-toolchain-and-test-runner).
- The build host has the GPU the artifacts will run on, or you have chosen an
  explicit architecture list ([Choosing CUDA architectures](#choosing-cuda-architectures)).

Run the steps in order: cuDF/RMM → cuVS → cuGraph → cuML → the Rust workspace. Each
native step prints where it installed and fails early if the previous layer
is missing or was built for a different CUDA target. When a step fails, the
message names the component and the rebuild command.

## 1. Clone and initialize the repository

Clone the root repository recursively into any working directory:

```bash
git clone --recurse-submodules https://github.com/algeon-dev/algeon.git
cd algeon
```

For an existing non-recursive clone, initialize it in place:

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

The root commit pins the exact native-source revisions as Git submodule
gitlinks:

```text
components/cudf/cudf/       # Algeon cuDF fork
components/cugraph/cugraph/ # Algeon cuGraph fork
components/cuvs/cuvs/       # Algeon cuVS fork
components/cuml/cuml/       # pinned cuML source
```

Verify that all four are initialized and match the root commit. Every line
must start with a space, not `-` (uninitialized) or `+` (wrong revision):

```bash
git submodule status --recursive
```

## 2. Configure the build shell

Run this block from the checkout root in every new shell used to build, test,
run, or package the project:

```bash
export ALGEON_ROOT="$(pwd -P)"
test -f "$ALGEON_ROOT/Cargo.toml"
test -f "$ALGEON_ROOT/.gitmodules"

# CUDA toolkit. nvcc must be on PATH for CMake language detection.
export CUDA_HOME=/usr/local/cuda
export CUDA_PATH="$CUDA_HOME"
export CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"

# Native host compiler. Substitute your RAPIDS-compatible compiler paths.
export CC=/usr/bin/gcc-14
export CXX=/usr/bin/g++-14
export CUDAHOSTCXX=/usr/bin/g++-14

# One CUDA target contract for cuDF, cuVS, cuGraph, and cuML. NATIVE is host-local.
export CMAKE_CUDA_ARCHITECTURES=NATIVE
unset CUDF_CMAKE_CUDA_ARCHITECTURES

# Interpreter of the cuda-tile environment that the cuVS build configures with.
export CUTILE_PYTHON=/absolute/path/to/cutile-venv/bin/python

# Native selectors default to this checkout's target/native/ prefixes. Clearing
# them keeps another checkout's libraries out and gives every shell the same
# build fingerprint. Repository binaries receive native rpath arguments from
# their package build scripts. External applications need their own loader
# environment as described in Application Build.
unset ALGEON_NATIVE_DIR CUDF_CPP_BUILD_DIR CUDF_INSTALL_DIR INSTALL_PREFIX \
  CUVS_CPP_BUILD_DIR CUVS_INSTALL_DIR CUVS_ROOT CUML_CPP_BUILD_DIR CUML_INSTALL_DIR \
  CUGRAPH_CMAKE_BUILD_DIR CUGRAPH_INSTALL_DIR CUGRAPH_NATIVE_INCLUDE_DIRS \
  CUGRAPH_NATIVE_LINK_DIRS CUGRAPH_RUNTIME_LIB_DIRS

# Repository binaries find their libraries through RUNPATH, which the loader
# searches after LD_LIBRARY_PATH. A value left from another checkout would
# shadow this checkout's libraries.
unset LD_LIBRARY_PATH
```

Edit the CUDA and compiler lines if your toolkit or compiler lives elsewhere.
Point `CUTILE_PYTHON` at the interpreter of the environment created in
[cuTile Python environment](./prerequisites.md#cutile-python-environment).

Also write the CUDA and compiler lines once into a Cargo `[env]` table outside
the checkout, as described in
[Native build environment](./prerequisites.md#native-build-environment), so a
plain shell that never ran this block still builds with the same toolchain.

Confirm that no selector escapes the checkout:

```bash
env | sort | grep -E '^(ALGEON_ROOT|CMAKE_CUDA_ARCHITECTURES)='
env | sort | grep -E '^(INSTALL_PREFIX|ALGEON_NATIVE_DIR|LD_LIBRARY_PATH|CUDF_[^=]*|CUVS_[^=]*|CUML_[^=]*|CUGRAPH_[^=]*)=' && echo "selector leaked" || echo "clean"
```

The first command must show `ALGEON_ROOT` at the checkout root and
`CMAKE_CUDA_ARCHITECTURES` at the chosen target list. The second must print
`clean`. If it prints `selector leaked`, rerun the block above from the
current repository root. What each selector means is listed under
[Build-shell selectors](#build-shell-selectors).

## 3. Build the native stack

Do not change `CMAKE_CUDA_ARCHITECTURES` between the four commands. Each
script records the value in the library it builds and refuses to build on top
of a prefix that carries a different one.

### Build cuDF and the shared RMM prefix

This is the longest step. `PARALLEL_LEVEL` defaults to `nproc`. Cap it on a
memory-constrained host.

```bash
bash scripts/build/build_libcudf.sh
```

The script drives `components/cudf/cudf`, keeps its CMake cache under
`target/native/cudf-build`, installs cuDF and shared RMM under
`target/native/cudf-install`, and completes the exported RMM dependency
closure (`rapids_logger`, `nvtx3`, `spdlog`) that cuVS and cuGraph
need. It then builds and installs the production Rust shim and its crate-version
marker into the same prefix. The cuDF and cuML crates also compare the installed
shim headers with their own and reject a prefix whose headers differ, so rebuild
cuML after the cuDF shim headers it was compiled with change. After the script
finishes, these paths exist:

```bash
ls "$ALGEON_ROOT"/target/native/cudf-install/lib/libcudf.so \
   "$ALGEON_ROOT"/target/native/cudf-install/lib/librmm.so
ls "$ALGEON_ROOT"/target/native/cudf-install/lib/libcudf_rust.so \
   "$ALGEON_ROOT"/target/native/cudf-install/share/cudf_rust/{cargo-link.txt,crate-version}
ls -d "$ALGEON_ROOT"/target/native/cudf-install/lib/cmake/{cudf,rmm,rapids_logger,nvtx3,spdlog}
```

### Build cuVS

```bash
bash scripts/build/build_libcuvs.sh
```

The script builds `components/cuvs/cuvs` against the RMM in
`target/native/cudf-install` and installs the C++ and C libraries into
`target/native/cuvs-install`. It configures cuVS with the interpreter named by
`CUTILE_PYTHON` and stops before configuring when the variable is unset or
that environment fails the checks listed in
[cuTile Python environment](./prerequisites.md#cutile-python-environment).
Check the install prefix with:

```bash
ls "$ALGEON_ROOT"/target/native/cuvs-install/lib/libcuvs.so \
   "$ALGEON_ROOT"/target/native/cuvs-install/lib/libcuvs_c.so \
   "$ALGEON_ROOT"/target/native/cuvs-install/lib/cmake/cuvs/cuvs-config.cmake
```

### Build cuGraph

```bash
bash scripts/build/build_libcugraph.sh
```

The script builds `components/cugraph/cugraph` into
`target/native/cugraph-build`, bound to the cuDF/RMM and cuVS prefixes
selected above, then installs the registry-consumer artifacts into
`target/native/cugraph-install`. It fails if CMake or the dynamic loader
resolves a private or different copy of either. A completed build populates
both the build tree and the install prefix:

```bash
ls "$ALGEON_ROOT"/target/native/cugraph-build/libcugraph.so \
   "$ALGEON_ROOT"/target/native/cugraph-build/libcugraph_c.so
ls "$ALGEON_ROOT"/target/native/cugraph-install/lib/libcugraph.so \
   "$ALGEON_ROOT"/target/native/cugraph-install/include/cugraph_c/algorithms.h \
   "$ALGEON_ROOT"/target/native/cugraph-install/share/algeon-cugraph/crate-version
```

### Build cuML

The `cuml` Cargo feature requires the cuML native installation. After cuDF
and cuVS are built, run:

```bash
bash scripts/build/build_libcuml.sh
```

The script installs `libcuml.so` and `libcuml_rust.so` under
`target/native/cuml-install/lib`, using the selected cuDF/RMM and cuVS
prefixes. Verify the installation before an all-feature Rust build:

```bash
ls "$ALGEON_ROOT"/target/native/cuml-install/lib/{libcuml.so,libcuml_rust.so}
```

### Use the native stack from registry crates

The build scripts install the artifacts consumed by registry crates. Continue
with [Application Build](./application-build.md#3-create-an-external-application)
to copy the complete example into an application outside the checkout, select
`ALGEON_NATIVE_DIR`, build, and directly execute its binary with the required
loader directories. The guide defines each feature's native install closure and
its compiler, header and CUDA requirements.

`CUDF_INSTALL_DIR`, `CUVS_ROOT`, `CUVS_INSTALL_DIR`, `CUML_INSTALL_DIR`, and the three
`CUGRAPH_NATIVE_*` variables remain lower-level developer selectors. Prefer
`ALGEON_NATIVE_DIR` when consuming release artifacts.

## 4. Build the Rust workspace

To run only the Flight SQL server, build its package with the GPU features
and continue with the
[Flight SQL server](../integration/server-deployment.mdx#build-and-start) page:

```bash
cargo build --release -p algeon-server --features cugraph,cuvs,cuml
```

Append `,nvml` for NVML device diagnostics
([NVML diagnostics](./application-build.md#nvml-diagnostics)).

For development, after all four native layers exist, build the unified
workspace with one feature selection:

```bash
cargo build --workspace --all-features
```

Cargo resolves every first-party Rust crate from this checkout's root
workspace and lockfile. For a smaller edit loop, select a package while
retaining the same feature contract:

```bash
cargo build -p algeon --all-features
cargo build -p algeon-query-engine --all-features
cargo build -p algeon-cudf --all-features
```

## 5. Validate the checkout

This step is for contributors. Running the server does not need it. The gate
needs the pinned nightly toolchain and the other tools listed under
[Rust toolchain and test runner](./prerequisites.md#rust-toolchain-and-test-runner).
Run the single full pre-merge gate bare, from the checkout root:

```bash
bash scripts/check_all.sh
```

Do not wrap it in `flock`. The script acquires `/tmp/cudf-gpu.lock` internally
for every GPU phase, and an outer hold deadlocks it. It covers policy checks,
nightly formatting, MSRV and feature-isolation compile checks, the CPU and GPU
nextest lanes, doctests, rustdoc, public API snapshots, and clippy. A passing
run ends with a phase table and:

```text
OK: full pre-merge gate passed.
```

A full run can outlast a terminal session.
[The full gate](./tests.md#the-full-gate) shows how to start it under `nohup`
and poll `target/check-all/latest/summary.tsv`. [Tests](./tests.md) also
explains the phases, the partial edit loops, and where the logs go when a
phase fails.

To package the standalone Flight SQL server after this source build, continue
with [Building with Docker](./docker.md).

## Reference

### Build-shell selectors

Every selector below is an optional override. Left unset, as the build shell
block leaves them, each defaults to this checkout's `target/native/` prefix.
Set one only to point a step at a prefix outside the checkout.

| Variable | Owner and purpose |
| --- | --- |
| `ALGEON_ROOT` | Root of the one recursive checkout. |
| `ALGEON_NATIVE_DIR` | Root containing the matching registry-consumer install prefixes required by the enabled features. Checkout builds default to `target/native`. Use an absolute path for an external application. |
| `CMAKE_CUDA_ARCHITECTURES` | One CUDA target list shared by cuDF, cuVS, cuGraph, and cuML. Defaults to `NATIVE`. |
| `CUDF_CPP_BUILD_DIR` | cuDF CMake cache. Defaults to `target/native/cudf-build`. |
| `CUDF_INSTALL_DIR` / `INSTALL_PREFIX` | cuDF install containing the stack's one shared `librmm.so`. Defaults to `target/native/cudf-install`. |
| `CUVS_CPP_BUILD_DIR` | cuVS CMake build tree. Defaults to `target/native/cuvs-build`. |
| `CUVS_INSTALL_DIR` | cuVS install prefix read by `scripts/build/build_libcuvs.sh`, `build_libcugraph.sh`, and Docker packaging. Defaults to `target/native/cuvs-install`. |
| `CUVS_ROOT` | cuVS prefix override read only by the `algeon-cuvs-sys` build script. Defaults to the same `target/native/cuvs-install` prefix. |
| `CUML_CPP_BUILD_DIR` / `CUML_INSTALL_DIR` | cuML build tree and native install. Defaults to `target/native/cuml-build` and `target/native/cuml-install`. |
| `CUGRAPH_CMAKE_BUILD_DIR` | cuGraph CMake build and runtime-library directory. Defaults to `target/native/cugraph-build`. |
| `CUGRAPH_INSTALL_DIR` | Installed cuGraph libraries, headers, and crate-version marker. Defaults to `target/native/cugraph-install`. |
| `LD_LIBRARY_PATH` | Runtime library directories for the selected feature closure and CUDA. The build shell clears it, because the loader searches it before the RUNPATH of repository binaries and a value naming another checkout would shadow this one's libraries. Repository binaries receive rpath arguments from their own package build scripts; downstream application binaries do not inherit those arguments from dependency crates. External applications and rustdoc doctests need an explicit loader environment or application-owned RUNPATH. See [Application Build](./application-build.md#4-build-and-run-the-application). |

### Choosing CUDA architectures

Choose the architecture contract before starting the first native build. Keep
`NATIVE` for artifacts that will run only on this build host. For artifacts
that move between known GPU models, list their targets explicitly, for example:

```bash
export CMAKE_CUDA_ARCHITECTURES="89-real;120a-real"
```

The `a` in `120a` selects the architecture-specific compute capability 12.0
target, the `f` in a value such as `100f` selects the family-specific one, and
`-real` asks CMake for real device code. The old cuDF-only
`CUDF_CMAKE_CUDA_ARCHITECTURES` selector is rejected. The cuDF script maps the
shared value to cuDF's upstream build interface internally.

Cargo passes the same architecture selection to the cuDF shim, including
the production copy built alongside `test-hooks`. The Cargo shim build uses
`CUDAARCHS` only when `CMAKE_CUDA_ARCHITECTURES` is unset. With neither set
it requests `NATIVE`. Set `CMAKE_CUDA_ARCHITECTURES` for the entire build
shell to keep all components on the same targets.

### The architecture contract record

Each native script records the requested `CMAKE_CUDA_ARCHITECTURES` value
verbatim, plus the full-kernel real cubin set it finds in the built library, at
`share/algeon-native/cuda-architectures.env` under that layer's prefix. The
cuVS, cuGraph, and cuML scripts read the upstream record before configuring and
compare real cubin sets after building. Small embedded dependency stub sets are
not treated as targets. An explicitly selected external prefix is exempt,
since algeon scripts did not build it and it carries no record. To inspect the
records:

```bash
for root in "$ALGEON_ROOT"/target/native/{cudf,cuvs,cugraph,cuml}-install; do
  echo "== $root =="
  cat "$root/share/algeon-native/cuda-architectures.env"
done
```

The check compares the native layers against each other only. It does not
compare them against the GPU installed in this host.
