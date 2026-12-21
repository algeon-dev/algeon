---
sidebar_position: 9
title: Roadmap
description: Planned changes to GPU execution, deployment and SQL support, grouped by priority and dependencies.
---

# Roadmap

Algeon is in pre-release. These priorities have no release dates. Expect
public API changes until the near-term work is complete.

Near-term work has no external dependencies. Mid-term work depends on upstream
changes or user requirements. Longer-term work needs additional hardware.
Substrait input and adapters for engines other than DataFusion are
[out of scope](/#scope).

## Near term

- Size memory grants to the plan and recover from failed allocations within
  a query. A grant that's too large can leave VRAM idle. A grant that's too
  small can cause allocation failures. The goal is to run more queries
  concurrently on one GPU with fewer failures.
- Packaged releases that deploy without a native build.
- Expand rustdoc as the public APIs stabilize.
- Remove test coverage for retired contracts to reduce test execution times.
- ClickBench alongside the TPC-H and TPC-DS results.
- More cuVS and cuML algorithms, driven by user requests.

## Mid term

- Iceberg reads beyond the current Parquet path: equality deletes on other
  key types or on evolved keys, column binding by field id, tables spanning several buckets, per-table
  catalog credentials and SigV4-signed REST catalogs. Today these are
  [rejected](../integration/data-sources.mdx#iceberg-rejections) or unsupported.
  `algeon-iceberg` moves from a pinned iceberg-rust Git revision to a
  published release once one builds against the workspace's Arrow version.
- Build against NVIDIA's own repositories instead of the current forks, so
  that users do not compile the shared libraries themselves. Each fork change
  either goes upstream as a pull request, stays as an Algeon-specific feature
  or is dropped, with an issue per change to record the decision.
- Governance controls in the Flight SQL server: authentication and
  authorization that follow the access policies already in place around the
  catalog, and audit logging of what each query read. The shape of both
  follows the first adopter's platform.
- End-to-end comparisons with GPU workloads in production use. Which systems
  to compare against, and how, is still open.
- CPU backends behind the same table functions, for inputs small enough
  that the GPU has no advantage.
  [NetworKit](https://github.com/networkit/networkit),
  [SuiteSparse:GraphBLAS](https://github.com/DrTimothyAldenDavis/GraphBLAS)
  and [FAISS](https://github.com/facebookresearch/faiss) are the candidates.
- Potential cuOpt support, with scope guided by adopter requirements.

## Longer term

- Moving more state to [host memory](../design/memory-and-query-lifetime.mdx#host-spill):
  frame streams, shared sources and sinks, join partitions and sorts, so a
  working set larger than the memory grant does not fail. Aggregates move
  their stored batches today.
- Development and testing on hardware with
  [GPUDirect Storage](https://docs.nvidia.com/gpudirect-storage/). Current
  runs go through KvikIO compatibility mode. The object-storage counterpart,
  [cuObject](https://docs.nvidia.com/gpudirect-storage/cuobject/), follows
  once KvikIO's remote reads support it and an RDMA-capable object store is
  available for testing.
- Multi-GPU execution. Development runs on one GPU today; this
  waits for sponsored hardware.
- File formats other than Parquet on the GPU scan path. Non-Parquet
  sources run on the DataFusion CPU path today.
