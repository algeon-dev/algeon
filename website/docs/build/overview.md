---
sidebar_position: 1
slug: /build
title: Build & Test
description: Run the Flight SQL server, build an embedded Rust application or compile and test the full workspace.
---

# Build & Test

**Flight SQL server.** Run the [published image](./docker.md#run-the-published-image)
without compiling Algeon, or [build the server from source](#run-as-a-flight-sql-server).

**Rust application.** Use the [checkout quickstart](../integration/datafusion-session.mdx#quickstart)
for unreleased `algeon` 0.2.0 and DataFusion 56.0. To build against
local package archives, follow [Building for an Application](./rust-dependency.md).

**Repository development.** Follow these guides in order:

1. [Prerequisites](./prerequisites.md): the GPU, compiler, Rust, and
   test-runner environment.
2. [Building from Source](./from-source.md): clone the repository and submodules,
   configure the shell, then build the native libraries and Rust workspace.
3. [Tests](./tests.md): focused checks, the local pre-merge gate, and
   acceptance runs.
4. [Docker](./docker.md): the published server image, and packaging your own
   image after a source build.

## Run as a Flight SQL server {/* #run-as-a-flight-sql-server */}

To build only the server and its dependencies:

1. Check the [CPU requirement](./prerequisites.md#cpu-requirement) and
   install the CUDA toolkit, host compiler, and stable Rust from
   [Prerequisites](./prerequisites.md). The pinned nightly toolchain,
   `cargo-nextest`, `cargo-hack`, and the other gate tools are not needed.
2. Clone the repository and configure the build shell as in steps 1 and 2 of
   [Building from Source](./from-source.md#1-clone-and-initialize-the-repository).
3. Build the native libraries in order:
   [cuDF](./from-source.md#build-cudf-and-the-shared-rmm-prefix),
   [cuVS](./from-source.md#build-cuvs),
   [cuGraph](./from-source.md#build-cugraph), and
   [cuML](./from-source.md#build-cuml).
4. Build the server:

   ```bash
   cargo build --release -p algeon-server --features cugraph,cuvs,cuml
   ```

   For device diagnostics, build with `--features cugraph,cuvs,cuml,nvml`
   instead ([NVML diagnostics](./rust-dependency.md#nvml-diagnostics)).

5. Start `target/release/algeon_server`. It needs no configuration file and
   listens on `127.0.0.1:50051`. Start it from the build shell, which clears
   `LD_LIBRARY_PATH`. In a shell where that variable names another checkout's
   native libraries, run `env -u LD_LIBRARY_PATH target/release/algeon_server`
   instead.
6. Run a first query with the
   [Flight SQL quickstart](../integration/flight-sql-server.mdx#quickstart).

The workspace build with `--all-features` and the full gate in
[step 5 of Building from Source](./from-source.md#5-validate-the-checkout) are
for contributors.

## The stack

Algeon uses cuDF for relational operations, cuGraph for graph algorithms,
cuVS for vector operations and cuML for machine learning and forest inference.
cuGraph and cuML both depend on the same cuVS installation.

The [module ownership map](../design/index.mdx#crates-and-ownership) defines the
adapter, planning, runtime and engine boundaries. Their native dependencies are
[`components/cudf`](https://github.com/algeon-dev/algeon/blob/main/components/cudf/README.md),
`components/cuvs`, `components/cuml` and `components/cugraph`. These hold the
safe Rust APIs `algeon-cudf`/`algeon-cudf-sys` (with `algeon-interop`),
`algeon-cuvs`/`algeon-cuvs-sys`, `algeon-cuml`/`algeon-cuml-sys` and
`algeon-cugraph`/`algeon-cugraph-sys`, and pin the
[cuDF](https://github.com/algeon-dev/cudf),
[cuVS](https://github.com/algeon-dev/cuvs) and
[cuGraph](https://github.com/algeon-dev/cugraph) forks and the cuML source as
submodules.

The root Cargo workspace resolves all Rust components through `components/*`.
Cargo fetches Apache DataFusion and the remaining registry or Git dependencies
automatically. The submodule paths are listed in
[step 1 of Building from Source](./from-source.md#1-clone-and-initialize-the-repository).

## Workspace

One root `Cargo.toml` workspace, `Cargo.lock` and `.gitmodules` cover every
component. Components have no separate workspaces, lockfiles or source
registries. The root manifest's `default-members` lists the packages Cargo
builds by default. Select `bench`, `tools` and `examples` explicitly or use
`--workspace`. Package naming, `publish` fields, the release closure and the shared
build-support crate follow the
[workspace and publication contracts](https://github.com/algeon-dev/algeon/blob/main/scripts/test-harness.md#workspace-and-publication-contracts).
Platform and toolchain requirements are in [Prerequisites](./prerequisites.md).

`algeon-iceberg` has `publish = false`. It is the only crate that depends on
iceberg-rust, apart from optional features of the unpublished `bench` and
`tools` crates. The root manifest pins iceberg-rust to a
Git revision of `apache/iceberg-rust` (the one `apache/datafusion-iceberg`
pins). A build of `algeon-iceberg`, directly or through the `iceberg` feature
of `algeon-server` or `bench` or the `iceberg-local-e2e` feature of `tools`,
therefore fetches that revision from GitHub and needs network access to it.

## Build order

For a full build, follow [Building from Source](./from-source.md) in this order:

1. **libcudf and shared RMM**: `scripts/build/build_libcudf.sh` installs into
   `target/native/cudf-install`, the one shared dependency prefix.
2. **libcuvs**: `scripts/build/build_libcuvs.sh` consumes that RMM and installs
   into `target/native/cuvs-install`.
3. **libcugraph**: `scripts/build/build_libcugraph.sh` consumes the same RMM
   and cuVS installs, builds in `target/native/cugraph-build`, and installs into
   `target/native/cugraph-install`.
4. **libcuml**: `scripts/build/build_libcuml.sh` installs cuML and its native dependencies into `target/native/cuml-install` against the shared cuVS and RMM installs.
5. **Rust workspace**: `cargo build --workspace --all-features`. For the full
   pre-merge checks, run `bash scripts/check_all.sh` without arguments.
6. **Docker image**: optional. `docker/build-image.sh` stages the release
   binary and the locally built RAPIDS libraries, then builds the runnable
   image from them.

The native layers share one `CMAKE_CUDA_ARCHITECTURES` value. The build
scripts record it in each library and reject a mismatched downstream build.
The source-build page explains how to choose it.

Continue with [Prerequisites](./prerequisites.md).
