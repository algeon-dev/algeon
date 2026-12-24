---
sidebar_position: 5
sidebar_label: Docker
description: Run the published Flight SQL server image or package a local build and test the connection.
---

# Docker

[Run the published server](#run-the-server) with cuGraph, cuVS, cuML and
Iceberg, or [package a local build](#build-your-own-image).

## Container host requirements

You need an [x86-64-v3 CPU](./prerequisites.md#cpu-requirement), an NVIDIA
R580 or newer driver, Docker Engine and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
Turing (T4, RTX 20 series) and older GPUs are unsupported.

<details>
<summary>Check GPU models and compute capabilities</summary>

| Compute capability | Kernel image | GPUs |
| --- | --- | --- |
| 8.0 | `sm_80` | A100, A30 |
| 8.6 | `sm_86` | A10, A10G, A40, RTX A6000, GeForce RTX 30 series |
| 8.9 | `sm_86` | L4, L40S, RTX 6000 Ada, GeForce RTX 40 series |
| 9.0 | `sm_90a` | H100, H200 |
| 10.0, 10.3 | `sm_100f` | B200, B300 |
| 12.0 | `sm_120a` | RTX PRO 6000 Blackwell, GeForce RTX 50 series |

Only compute capability 12.0 has been tested on hardware. The other rows
reflect the bundled kernels.

</details>

## Run the server

The server uses GPU 0 and **starts without authentication**. Bind port 50051
to host loopback only. Mount your Parquet directory read-only.

```bash
docker run --rm --gpus all -p 127.0.0.1:50051:50051 \
  -v "$PWD/data:/data:ro" \
  ghcr.io/algeon-dev/algeon-server:latest
```

For a local build, use the [image tag printed by the build script](#build-the-image)
in these commands.

Enable [authentication](../reference/server-configuration.mdx#authentication)
and [TLS](../reference/server-configuration.mdx#tls) before exposing the port
beyond `127.0.0.1`.

The server registers top-level Parquet files and directories in `/data` as
tables. For example, query `events.parquet` as `events`. See
[data root](../reference/server-configuration.mdx#data-root) for naming rules.
Omit the mount to start with an empty catalog.

## Smoke-test Flight SQL

Run the repository client in another terminal. It needs no native libraries.
Alternatively, [connect with ADBC](../integration/flight-sql-server.mdx#connect-with-adbc).

```bash
cargo run -p tools -- \
  flight-sql-query grpc://127.0.0.1:50051 "SELECT 1 AS one"
```

The query should return one row.

```text
one
1
```

With cuGraph enabled, test PageRank on four vertices.

```bash
cargo run -p tools -- \
  flight-sql-query grpc://127.0.0.1:50051 \
  "SELECT * FROM cugraph_pagerank(edges => (SELECT * FROM (VALUES (1,2),(2,3),(3,1),(3,4)) AS t(src, dst)))"
```

The result has a `vertex` and a `value` column with one row per vertex.

## Configure the container

Mount a [server configuration](../reference/server-configuration.mdx#complete-example)
file readable by the container user (UID 1001).

```bash
docker run --rm --gpus all -p 127.0.0.1:50051:50051 \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/server.toml:/etc/algeon/server.toml:ro" \
  -e ALGEON_SERVER_CONFIG_FILE=/etc/algeon/server.toml \
  ghcr.io/algeon-dev/algeon-server:latest
```

Check the file without starting the server or using a GPU.

```bash
docker run --rm \
  -v "$PWD/server.toml:/etc/algeon/server.toml:ro" \
  -e ALGEON_SERVER_CONFIG_FILE=/etc/algeon/server.toml \
  ghcr.io/algeon-dev/algeon-server:latest --check-config
```

[`--check-config`](../reference/server-configuration.mdx#command-line) prints
effective settings and exits with status 1 for an invalid file.

Environment variables override TOML. The image sets
`ALGEON_SERVER_BIND=0.0.0.0:50051` and `ALGEON_SERVER_DATA_ROOT=/data`.
Use `docker run -e` to override either. Use container paths in SQL.

```sql
CREATE OR REPLACE EXTERNAL TABLE archived_events
STORED AS PARQUET LOCATION '/data/archive/events.parquet';
```

To register tables at every start, mount a SQL file of DDL statements and
point [`init_sql`](../reference/server-configuration.mdx#startup-sql) at its
container path.

### Keep compiled GPU kernels {/* #gpu-kernel-cache */}

The NVIDIA driver stores compiled kernels in `~/.nv/ComputeCache`. The
container user has no home directory, so every start of the server compiles
them again. With `cuvs_cagra`, that adds about 3 s to the first index build and
about 3 s to the first batch of queries. Mount a directory that UID 1001 can
write and name it in `CUDA_CACHE_PATH`.

```bash
mkdir -p kernel-cache && sudo chown 1001 kernel-cache
docker run --rm --gpus all -p 127.0.0.1:50051:50051 \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/kernel-cache:/var/cache/algeon" \
  -e CUDA_CACHE_PATH=/var/cache/algeon \
  ghcr.io/algeon-dev/algeon-server:latest
```

### Check startup and health

GPU initialization happens before the port opens. Look for these log lines.

```text
query admission controller initialized
starting Algeon Flight SQL server
```

Check container health from the host.

```bash
docker ps --filter ancestor=ghcr.io/algeon-dev/algeon-server:latest
```

The image runs [`algeon_server health-check`](../integration/server-deployment.mdx#health-checks)
every 30 seconds. The check reads the container's environment, so name a TOML
file with `ALGEON_SERVER_CONFIG_FILE` rather than with a `--config` argument.

The server [exits with code 69](../integration/server-deployment.mdx#gpu-faults)
when no GPU can recover. Replace `--rm` with `--restart on-failure` to start it
again. Docker doesn't restart a container because its health check fails.

Use `docker stop -t 35 <container>` to allow the default 30 seconds for
shutdown and the [forced exit](../integration/server-deployment.mdx#shut-down)
after it. Increase the timeout if you raise `observability.shutdown_grace_secs`.

## Build your own image

The [packaging script](https://github.com/algeon-dev/algeon/blob/main/docker/build-image.sh)
builds the server and bundles local RAPIDS libraries. Follow
[Build from Source](./from-source.md) first. For a different target GPU,
[choose architectures](#gpu-architectures) before building.

## Prerequisites

- Use an x86-64-v3 build machine with the [required compiler paths](./prerequisites.md#native-build-environment),
  Docker BuildKit, `buildx`, `readelf` and `ldd`. Install `patchelf` and
  `strip` if available. Set `NO_STRIP=1` to keep symbols.
- Keep native install prefixes and build trees together under `target/native`
  or `ALGEON_NATIVE_DIR`. Packaging reads license files from the build trees.
  Both cuGraph and cuML require cuVS. A cuDF-only image needs none of these three.
- Use the same CUDA toolkit as the native build. The script finds `nvcc` via
  `CUDA_HOME`, `CUDA_PATH` or `PATH`, in that order. The default runtime is
  CUDA 13.2.1. Match the toolkit major and use the same or a newer minor.
- Allow GitHub access for the isolated Cargo build with Iceberg enabled.

### GPU architectures

`NATIVE` targets the build host's GPU. For the [release GPU list](#container-host-requirements),
export this setting before building any native library. Check the
[recorded architectures](./from-source.md#the-architecture-contract-record)
before packaging.

```bash
export CMAKE_CUDA_ARCHITECTURES="80-real;86-real;90a-real;100f-real;120a-real"
```

## Build the image

Run the packaging script from the checkout.

```bash
cd "$ALGEON_ROOT"
bash docker/build-image.sh
```

The default includes cuGraph, cuVS, cuML and Iceberg. For cuDF only, set
`FEATURES=''`. Add `nvml` for optional device diagnostics.

```bash
FEATURES='' bash docker/build-image.sh
FEATURES=nvml bash docker/build-image.sh
FEATURES=cugraph,cuml,cuvs,iceberg,nvml bash docker/build-image.sh
```

Use the tag printed by the script. The default looks like
`algeon-server:0.2.0-x86-64-v3`. Other builds append `-cudf` or the sorted
feature names. Set `IMAGE_REPOSITORY` to change the repository name.
Inspect the labels for the revision, features and target GPU architectures.

```bash
docker inspect --format '{{json .Config.Labels}}' algeon-server:0.2.0-x86-64-v3
```

A server built without the `cugraph` feature still installs the cuGraph SQL
frontend and returns a structured `required_feature_disabled` error when
cuGraph execution is requested. Set `ALGEON_SERVER_CUGRAPH_ENABLED=false` to
hide it.

To reuse a matching packaging build at the same revision, run the following
command. An ordinary `target/release` build lacks the required record.

```bash
SKIP_CARGO_BUILD=1 bash docker/build-image.sh
```

For details on staging, checksums and library resolution, see
[the Dockerfile](https://github.com/algeon-dev/algeon/blob/main/docker/Dockerfile)
and [loader checks](https://github.com/algeon-dev/algeon/blob/main/docker/validate-loader-closure.sh).
`CPU_PACKAGE_DIST_DIR` overrides the default `docker/dist` staging directory.

### Licenses

See `/app/licenses` in the image for license texts, Algeon's `NOTICE` and
these inventories.

| File | Contents |
| --- | --- |
| `INVENTORY.tsv` | Component versions, declared licenses, bundled files and license paths |
| `FORKS.tsv` | RAPIDS repositories and commits, with [fork changes](https://algeon.dev/reference/forks) |
| `cuda/LIBRARIES.tsv` | CUDA libraries and their package or license files, including the NVTX exception |

Packaging fails for missing license sources or modified tracked files in a
staged submodule. See [license staging](https://github.com/algeon-dev/algeon/blob/main/docker/stage_licenses.py).

## Publish a release image

Maintainers publish `ghcr.io/algeon-dev/algeon-server:<version>` from a clean
clone of tag `v<version>`, with the release
`CMAKE_CUDA_ARCHITECTURES` list from [GPU architectures](#gpu-architectures)
set for the whole native build and both base images pinned by digest:

```bash
CUDA_RUNTIME_IMAGE='nvidia/cuda:13.2.1-runtime-ubuntu24.04@sha256:<digest>' \
RUNTIME_BASE_IMAGE='ubuntu:24.04@sha256:<digest>' \
  bash docker/build-image.sh
bash docker/publish-image.sh --dry-run algeon-server:<version>-x86-64-v3
bash docker/publish-image.sh algeon-server:<version>-x86-64-v3
```

Log in before publishing. [The script](https://github.com/algeon-dev/algeon/blob/main/docker/publish-image.sh)
checks the revision, clean worktree, default features, GPU targets and base
image digests. Preview tags with `--dry-run`. Only the highest stable version
also updates `:latest`. Set `--repository` to choose another registry path.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| No NVIDIA driver | Pass `--gpus all` and install the NVIDIA Container Toolkit. |
| `cuda>=13.0` or a driver mismatch at `cudaGetDeviceCount` | Upgrade the host driver to R580 or newer. |
| `cudaErrorNoKernelImageForDevice` | Check the [GPU architectures](#gpu-architectures) used for the native libraries. |
| Missing RAPIDS library | Check the install prefixes under `ALGEON_NATIVE_DIR`. |
| `ldd` cannot resolve cuVS | Verify that cuGraph and cuML use the same cuVS prefix and [build order](./from-source.md#3-build-the-native-stack). |
| Runtime older than the build toolkit | Choose a compatible `CUDA_RUNTIME_IMAGE`. |
| `license staging failed` | Check the named build tree, crate or library against the [license inventory](#licenses). |
| `missing packaging build args` | Use `bash docker/build-image.sh` to stage the payload and supply the build arguments. |
