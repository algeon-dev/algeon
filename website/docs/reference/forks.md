---
unlisted: true
title: Forks
description: What Algeon's pinned cuDF, cuGraph and cuVS forks add to upstream 26.12, and the nvForest build patch applied with the unforked cuML pin.
---

# Forks

Algeon pins cuDF, cuGraph and cuVS as Git submodules of its own forks, each
based on upstream `v26.12.00`. The generic bug fixes
are proposed upstream so each fork can shrink. cuML has no fork. Its
submodule pins upstream `v26.12.00`, and the native build patches the nvForest
sources that cuML's CPM build fetches.

## cuDF

The pinned fork is upstream `v26.12.00` plus the changes below on branch
[`algeon-26.12`](https://github.com/algeon-dev/cudf/compare/v26.12.00...algeon-dev:cudf:algeon-26.12).
Upstream 26.12 contains the Parquet predicate pushdown fixes
(NVIDIA/cudf#24320, #24388, #23992), the `read_parquet_footers` footer move and
the chunked reader's input pass sizing (#23795, #24496, #23446), the batched
copy overlap flag limit (#23675) and the worker future drain guard (#24791),
and it removed the sort-based groupby backend (#24251). The fork no longer
carries those changes.

Features:

- Retained join state with exact output sizing and delayed materialization:
  `hash_join::pre_build_reservation_size`,
  `filtered_join::pre_build_reservation_size` with `begin_left_semi_probe` and
  `begin_left_anti_probe`, `conditional_full_join_size`,
  `mixed_left_semi_join_size`, `mixed_left_anti_join_size`, and
  `mixed_left_join_state` for a chunked right side. Admission reserves the
  exact bytes before a build and materializes at most the admitted size. The
  fork has no mixed FULL join state. Algeon's cuDF shim sizes that join by
  calling the public `cudf::mixed_full_join` and keeping its gather maps.
- Prepared regex backreference replacement:
  `prepare_replace_with_backrefs` runs the size pass and
  `get_replace_with_backrefs_prepared_output_size_facts` reports the output,
  retained-state and execute workspace bytes. `execute_replace_with_backrefs`
  then runs only the write pass from the retained state.
- Stream routing: `cudf::detail::install_stream_provider` lets libcudf's
  internal `fork_streams` use attempt-owned streams, and the device-buffer
  datasource stops using a pool stream.
- Remote Parquet byte ranges are coalesced across gaps up to
  `LIBCUDF_PARQUET_REMOTE_COALESCE_GAP_BYTES` (64 KiB by default) to reduce
  the number of remote reads.

Bug fixes:

- `hash_join` and `filtered_join` allocate their retained build-side
  preprocessing from the constructor's memory resource. A
  `statistics_resource_adaptor` passed to the constructor then observes
  exactly the bytes `pre_build_reservation_size` reports. Construction
  temporaries still come from the current device resource, as upstream.
- Semi and anti joins on keys whose only nulls are inside list elements, a
  port of NVIDIA/cudf#25654, which merged after `v26.12.00`. With
  `null_equality::UNEQUAL`, upstream `v26.12.00` crashes in the
  `filtered_join` constructor on such keys, and `mark_join` and the list set
  operations fail an internal check. The port builds the row bitmask from
  column and struct-field masks only, so those rows are inserted and match
  nothing. The fork drops it at the first base that contains #25654.
- Regex patterns whose compiled program is exactly 2048 bytes, the limit for
  copying a program into shared memory. Upstream requests no shared memory at
  that size but still writes the program there, and the kernel fails with
  `cudaErrorIllegalAddress`. The process cannot use the GPU afterwards. The
  fork requests the 2048 bytes.
- The chunked Parquet reader sizes decompression scratch space by resolving
  each codec's decompressor once per read. Upstream resolves it again for
  every page and reads `LIBCUDF_HOST_DECOMPRESSION` and
  `LIBCUDF_NVCOMP_POLICY` each time.
- cuco exception safety, applied as a build-time patch: temporary storage in
  `open_addressing_impl::size()` and `retrieve_all()` is neither leaked nor
  double-freed when an allocation throws. The configure fails when a newer
  cuco revision no longer matches the patch.

Build:

- `CUDF_RMM_BUILD_SHARED` builds and installs RMM as a shared library and
  installs nvtx3 and rapids_logger; cuDF, cuGraph, cuVS and cuML then bind
  one `librmm.so` in a process.

## cuGraph

The pinned fork is upstream `v26.12.00` plus the changes below on branch
[`algeon-26.12`](https://github.com/algeon-dev/cugraph/compare/v26.12.00...algeon-dev:cugraph:algeon-26.12).
Upstream 26.12 contains none of them.

Features:

- Predicate-aware single-GPU BFS, `cugraph_bfs_with_predicates` and
  `bfs_predicate_result_t`, with vertex include and exclude lists, edge-ID
  filters lowered on the device, and target early exit. Backs SQL
  `cugraph_bfs`.
- Error contract for the C API: typed allocation source
  (`cugraph_error_allocation_source`), query-domain attribution of allocation
  failures (`cugraph_error_failure_source`, `cugraph_error_domain_id`,
  `cugraph_error_requested_bytes` and related accessors), exception-safe
  result construction, and precondition or out-of-range vertex failures
  reported as `CUGRAPH_INVALID_INPUT` with a reason. The Rust `ErrorKind`
  needs no message-text parsing.
- Effective device memory provider, `cugraph::detail::effective_device_memory`.
  Internal temporary-buffer sizing reads the query budget supplied by the
  cuDF memory-resource owner instead of `totalGlobalMem`.
- Non-convergence reporting for eigenvector, Katz and HITS centrality
  (`*_allow_nonconvergence`, `cugraph_hits_result_converged`), matching the
  existing PageRank option.
- Graph construction sorts edges on one packed 64-bit key of the two endpoint
  offsets when they fit, so Thrust runs a radix sort in place of a merge sort
  over two columns. With 8-byte vertex IDs the key reuses the minor column and
  peak device memory drops; the memory-frugal path for 4-byte IDs keeps the
  merge sort.

Bug fixes:

- SSSP on an unweighted graph uses unit weights instead of dereferencing a
  null weight property.
- `cugraph_extract_paths` follows SSSP predecessor chains on the device. It
  previously read weighted SSSP distances as hop counts.
- PageRank and personalized PageRank return the failure status before reading
  a result.
- Cosine similarity normalizes over full neighborhoods and guards a zero
  denominator.
- Multisource betweenness stays exact under source batching and accumulates
  deterministically.
- Leiden returns only connected communities and the modularity of the
  returned partition.
- BFS `depth_limit` counts hops; oversized limits are clamped instead of
  wrapping.
- `cugraph_k_core` reads the caller's `degree_type`.
- Strongly connected components rejects symmetric graphs as invalid input.
- Weighted graph construction uses less peak device memory.

Build:

- `build.sh` no longer passes an empty argument to `cmake --build`.
- CMake discovers the cuDF `cudf_rust/error_boundary.hpp` header from the
  RMM prefix and registers the fork's contract tests.

## cuVS

The [pinned cuVS commit](https://github.com/algeon-dev/cuvs/commit/c0e91fa5ee91a0cc000883f906ebf4cfd83869c0)
includes the changes below on top of upstream `v26.12.00`.
Upstream 26.12 adds `cuvsResourcesSetStreamPool` (NVIDIA/cuvs#2642) and the
expanded L2 self-pair clamp fix (NVIDIA/cuvs#2841), which the 26.08 fork
carried; the fork no longer carries either.
Upstream 26.12 also orders the square-root step for fused brute-force kNN
after the distance kernel on the same CUDA stream (NVIDIA/cuvs#2509).

Features (C API):

- Batched `select_k` with min or max selection, `cuvsSelectKBatched`. SQL
  top-k needs both directions; upstream `cuvsSelectK` selects smallest only.
- Stream pool getters `cuvsResourcesGetStreamPoolSize` and
  `cuvsResourcesGetStreamPoolStream`, beside the upstream setter.
  `CuvsResources` attaches each pool stream to the query's stream
  reservation; RAFT allocations on pool streams are then charged to the query
  cap.
- Filtered IVF-PQ search, `cuvsIvfPqSearchWithFilter`. The upstream C API
  takes a row filter for CAGRA and IVF-Flat only, while the C++ search
  supports one for IVF-PQ too.
- Typed out-of-memory errors, `cuvsGetLastErrorKind` and `cuvsErrorKind_t`.
  Device OOM maps to `ErrorKind::OutOfMemory` without parsing message text.

Bug fixes:

- [Fused brute-force kNN](https://github.com/algeon-dev/cuvs/pull/3) takes
  the square root of each partition's L2 distances before merging neighbors.
  With multiple partitions, upstream merges squared distances for
  `L2SqrtExpanded` and `L2SqrtUnexpanded`. Algeon uses one partition.
- RAFT Lanczos restart at an invariant-subspace breakdown, carried as
  `cpp/cmake/patches/raft-lanczos-invariant-subspace.diff` and applied by
  `get_raft.cmake` at configure time. `get_raft.cmake` pins RAFT to the
  `v26.12.00` tag the patch was generated against. Before the patch, spectral
  clustering through cuGraph returned arbitrary partitions or failed to
  converge on graphs with few distinct eigenvalues.
- IVF-Flat and IVF-PQ builds that fail release the index they started.
  Upstream leaks it, with the device memory it had allocated.
- Running out of device memory while an IVF list is allocated keeps its
  out-of-memory type. Upstream reports a generic error, so the caller cannot
  tell an exhausted device from a defect.
- Filtered CAGRA searches with `single_cta` and `multi_kernel` return sorted
  neighbors without gaps or duplicates. Upstream leaves removed rows as
  missing results in the top `k` and can return a row twice.
- An IVF-PQ cosine search returns the same distances whatever ran before it.
  Upstream caches search kernels without the metric, so a cosine search after
  an inner product search of the same shape returns distances that are one too
  low.
- A filtered CAGRA search frees the device copy of its filter payload after the
  launch. Upstream keeps 512 bytes of device memory for almost every search
  until the process ends, and then frees them on a destroyed stream, which can
  crash the process.

Build:

- KvikIO is linked statically into `libcuvs.so` with its symbols hidden and
  is left out of the cuVS export set. The cuGraph and cuML configures then
  need no KvikIO package, and `libcudf.so` remains the only library that
  exports KvikIO symbols. Only the shared-library build is supported.
- cuTile kernels for `sm_90` are built only with CUDA 13.3 or newer, the
  first `tileiras` with an `sm_90` target. With an older toolkit, fused 1-NN
  on `sm_90` uses the kernels without cuTile.

## cuML

`components/cuml/cuml` pins upstream `v26.12.00`. `scripts/build/build_libcuml.sh`
injects two CMake hooks into the CPM-fetched dependencies:

- `scripts/build/cmake/nvforest_device_buffer_rmm.cmake` applies
  `scripts/build/patches/nvforest-device-buffer-rmm.patch` to nvForest. The
  patch allocates GPU forest buffers from the per-device RMM resource in place
  of the CUDA default memory pool, so forest model import draws on the query
  domain's reservation and an allocation failure is a typed RMM out-of-memory
  error. The configure fails if the patch does not apply to the fetched
  nvForest revision.
- `scripts/build/cmake/treelite_disable_openmp.cmake` builds Treelite without
  OpenMP.

cuML's `qnFit` returns the iteration count but not why the solver stopped.
Algeon's cuML shim therefore compiles the solver headers of the pinned source,
`cpp/src/glm/qn`, and reads the return code of `qn_fit`. libcuml is not patched.
Check these private headers when the pin moves.
