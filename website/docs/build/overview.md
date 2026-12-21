---
sidebar_position: 1
slug: /build
title: Build & Test
description: Run the Flight SQL server, build an embedded Rust application or compile and test the full workspace.
---

# Build & Test

**Flight SQL server.** [Run the published Docker image](./docker.md#run-the-server)
or [build the server from source](#run-as-a-flight-sql-server).

**Rust application.** Use the [checkout quickstart](../integration/datafusion-session.mdx#quickstart)
for unreleased `algeon` 0.2.0 and DataFusion 56.0. To build against
local package archives, follow [Building for an Application](./rust-dependency.md).

**Repository development.** Check the [prerequisites](./prerequisites.md),
[build from source](./from-source.md) and run [focused tests](./tests.md).
[Packaging a Docker image](./docker.md#build-your-own-image) is optional.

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

To query [Iceberg](../integration/data-sources.mdx#iceberg-support), add
`iceberg` to the feature list. Cargo needs GitHub access to fetch the pinned
iceberg-rust revision.

## The stack

cuDF handles relational SQL, cuVS runs vector algorithms, cuGraph runs graph
algorithms and cuML fits or scores models. See the [crate map](../design/index.mdx#crates-and-ownership)
for their Rust interfaces.

## Workspace

Run Cargo from the repository root. Select `bench`, `tools` and `examples`
explicitly or use `--workspace`. See the
[workspace and publication contracts](https://github.com/algeon-dev/algeon/blob/main/scripts/test-harness.md#workspace-and-publication-contracts)
for packaging rules.

## Build order

Build cuDF and RMM, then cuVS, cuGraph, cuML and finally Rust.
Use the same [CUDA architectures](./from-source.md#choosing-cuda-architectures)
throughout. Once the native libraries are installed, run
`cargo build --workspace --all-features` and choose the
[checks for your change](./tests.md).
