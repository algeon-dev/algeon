---
sidebar_position: 1
slug: /reference
description: Check GPU support for SQL and Arrow types, look up table functions and coverage reports, or compare benchmark results.
---

# Reference

## Available reference pages

- [Native SQL Support](./native-sql-support.mdx): check which sources,
  operators and expressions can run on the GPU.
- [Native Evaluation Semantics](./native-evaluation-semantics.mdx): find which
  rows can trigger an error and how `CASE`, `AND` and `OR` limit evaluation.
- [Data Type Support](./data-type-support.md): check which Arrow types the GPU
  can process or pass through and which types each UDTF family accepts.
- [Supported algorithms](./algorithms.mdx): find a graph, vector or machine
  learning algorithm and open its SQL examples.
- [GPU UDTF Catalog API](./gpu-udtf-catalog.mdx): look up the schemas for
  listing, describing and validating cuGraph, cuVS and cuML functions.
- [GPU Coverage Report](./gpu-coverage-report.mdx): interpret the columns, JSON
  fields, blocking reasons, remedies and runtime caveats returned by
  `algeon_explain_coverage` and `EXPLAIN GPU`.
- [Server Configuration](./server-configuration.mdx) lists TOML keys,
  environment variables, defaults and validation rules.
- [Error Codes](./error-codes.mdx) maps error kinds to Flight SQL statuses
  and explains which fields reach a client.
- [Benchmarks](./benchmarks/index.mdx): compare MerRec, TPC-H and TPC-DS
  runs and concurrent server streams.
- [Glossary](./glossary.md): look up Algeon terms and their definitions.
- [Roadmap](./roadmap.md): see planned work and its dependencies.
