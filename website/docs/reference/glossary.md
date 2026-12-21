---
sidebar_position: 8
description: Look up planning, GPU memory, execution and error terms used in Algeon.
---

# Glossary

Select a term for details and examples.

## Planning and lowering

| Term | Meaning |
| --- | --- |
| [UDTF](./gpu-udtf-catalog.mdx) | A user-defined table function. Use it in `FROM` to get rows. |
| [Candidate](../design/native-lowering.mdx#selection-fallback-and-mixed-execution) | A plan or part of a plan considered for GPU execution. |
| [Whole relational candidate](../design/native-lowering.mdx#selection-fallback-and-mixed-execution) | The entire relational plan, checked before smaller parts. |
| [Native fragment](../design/native-lowering.mdx#partitions-and-result-semantics) | A part of a query that Algeon runs on the GPU. |
| [GPU island](./gpu-coverage-report.mdx#final-disposition-and-gpu-path) | GPU work requested explicitly through a table function. |
| [Execution domain](./gpu-coverage-report.mdx#final-disposition-and-gpu-path) | Where an operation runs, on the GPU or in DataFusion on the CPU. |
| [Final-plan requirement, disposition](../design/native-lowering.mdx#baseline-preservation-and-final-plan-requirements) | A requirement restricts the allowed plan. The disposition says whether the final plan uses GPU, CPU or both. |
| [Lowering](../design/native-lowering.mdx#translate-the-work) | Translating DataFusion operations into a GPU execution plan. |
| [IR `QueryPlan`](../design/index.mdx#crates-and-ownership) | Algeon's internal representation of a native query. |
| [Scan facts](../design/data-path.mdx#projection-and-scan-pruning) | The files, schema and pruning information available for a scan. |

## Admission and runtime

| Term | Meaning |
| --- | --- |
| [Admission](../design/memory-and-query-lifetime.mdx#from-capability-validation-to-admission) | The decision to give a query a GPU slot and memory budget. |
| [Grant `MemoryGrant`](../design/memory-and-query-lifetime.mdx#device-profiles-and-grants) | The fixed number of GPU memory bytes available to an attempt. |
| [Bounded execution](../design/memory-and-query-lifetime.mdx#allocation-enforcement) | Running a query within its memory grant. |
| [Host spill](../design/memory-and-query-lifetime.mdx#host-spill) | Temporarily moving stored batches to pinned host memory to free GPU space. |
| [Attempt](../design/memory-and-query-lifetime.mdx#from-capability-validation-to-admission) | One try at running a query, recorded in a `QueryAttemptReport`. |
| [Admission ticket](../design/memory-and-query-lifetime.mdx#from-capability-validation-to-admission) | The request for GPU resources shared by all fragments in an attempt. |
| [Attempt capability evidence `AttemptCapabilityEvidence`](../design/memory-and-query-lifetime.mdx#from-capability-validation-to-admission) | The GPU capabilities a plan needs to run. |
| [Envelope `AdmissionEnvelope`](../design/memory-and-query-lifetime.mdx#from-capability-validation-to-admission) | The resources assigned to an admitted attempt, including its stream and memory budget. |
| [Allocation domain](../design/memory-and-query-lifetime.mdx#allocation-enforcement) | The set of allocations counted against one budget. |
| [Ledger `DeviceLedger`](../design/memory-and-query-lifetime.mdx#device-profiles-and-grants) | The record of memory grants, cache usage and slots on one GPU. |
| [GPU execution pool `GpuExecutionPool`](../design/index.mdx#runtimes-and-threads) | The workers that run jobs for one GPU. |
| [Job class (lifecycle / execution)](../design/index.mdx#runtimes-and-threads) | Which set of permits a job needs for setup, cleanup or execution. |
| [Blocking lane](../design/index.mdx#runtimes-and-threads) | Where synchronous work such as source reads runs without tying up GPU workers. |
| [Attempt lane `lane_count`](./server-configuration.mdx#admission) | A slot held by one attempt until it releases its resources. |
| [Execution lane](../design/gpu-execution.mdx#cuda-streams-and-dependencies) | A permit and CUDA stream for additional work within an attempt. |
| [Root stream](../design/gpu-execution.mdx#cuda-streams-and-dependencies) | The main CUDA stream held for the duration of an attempt. |
| [Stream lease `StreamLease`](../design/memory-and-query-lifetime.mdx#device-profiles-and-grants) | A borrowed CUDA stream and its memory resource, returned after synchronization. |
| [Cooperative cancellation `ExecutionCancellation`](../design/memory-and-query-lifetime.mdx#resident-handoff-and-release) | Stopping at the next cancellation check after any running CUDA call finishes. |

## Data and caching

| Term | Meaning |
| --- | --- |
| [Residency](../design/memory-and-query-lifetime.mdx#resident-handoff-and-release) | How long data stays in GPU memory and when it can be evicted. |
| [Provenance](../design/gpu-table-functions.mdx#resident-results-and-the-query-memory-cap) | The device, stream and source or graph that produced a value. |

## Diagnostics and errors

| Term | Meaning |
| --- | --- |
| [Planning report `PlanningReport`](../design/native-lowering.mdx#selection-fallback-and-mixed-execution) | A record of which candidates were selected for GPU execution and why. |
| [Retry advice](../design/error-ownership.mdx#retry-evidence) | What must happen before the caller can safely consider resubmitting a query. |
| [Code, kind, status](./error-codes.mdx#one-identity-several-projections) | The specific failure, its category and whether the condition is temporary, persistent or permanent. |
