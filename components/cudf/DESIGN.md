# cuDF binding design

`components/cudf` wraps [`libcudf`](https://github.com/algeon-dev/cudf), the
RAPIDS C++ DataFrame library, for the native backend of Algeon. This document
describes how the binding is layered, where each ownership and execution rule
is enforced, and which costs the design avoids. The normative rules for
raw-handle code are in [`algeon-cudf-sys/SAFETY.md`](algeon-cudf-sys/SAFETY.md);
the crate layout, fork changes and build commands are in [README.md](README.md).

## Layers

```
+--------------------------------------------------------------------+
| query engine, cuGraph / cuVS / cuML components                     |
+--------------------------------------------------------------------+
        |  safe Rust: DataFrame, Series, Runtime, Exec, prepared exports
        v
+--------------------------------------------------------------------+
| algeon-cudf  (import cudf)                                         |
| owned handles, retained provenance, memory domains, Error          |
+--------------------------------------------------------------------+
        |  unsafe extern "C" calls with an explicit device, stream and MR
        v
+--------------------------------------------------------------------+
| algeon-cudf-sys  (import cudf_sys)                                 |
| generated declarations, borrowed handle tokens, option builders    |
+--------------------------------------------------------------------+
        |  C ABI: status codes, opaque handles, size-tagged structs
        v
+--------------------------------------------------------------------+
| libcudf_rust  (C++ shim in algeon-cudf-sys/native)                 |
| exception boundary, device guard, handle provenance                |
+--------------------------------------------------------------------+
        |  C++ API
        v
+--------------------------------------------------------------------+
| libcudf and RMM  (pinned fork in components/cudf/cudf)             |
+--------------------------------------------------------------------+
```

The shim keeps libcudf objects behind opaque handles, turns C++ exceptions into
status codes, and switches to the requested CUDA device before it calls
libcudf. The sys crate declares that ABI to Rust; it has no owning types and no
`Drop` implementations. The safe crate decides who owns each handle, which
device, stream and allocator an operation uses, and how a failure is reported.
The query engine and the other GPU components depend on the safe crate only.

`algeon-interop` (import `rapids_interop`) sits beside these layers. It owns
the buffer, readiness and lease types that cuDF, cuGraph, cuVS and cuML share,
and `cudf::interop::contract` re-exports it for code that already depends on
`cudf`. Producers and consumers that do not use `cudf` depend on
`algeon-interop` directly.

## One call across the boundary

A `DataFrame`, `Series` or `GroupBy` method that submits GPU work, allocates,
or copies to the host runs through `.on(exec)`. `Exec` names the stream and
memory resource for the outputs, and `Exec::RETAINED` keeps the handles of the
primary input. Metadata reads and `Expr` construction take no execution scope.
Reusable handles take the `Exec` as their last argument; a handle whose native
state binds its execution context at construction, such as the mixed left join
state, runs on that context and takes no override. A sort and a Parquet read
follow the same steps.

```
 cudf (Rust)                                libcudf_rust (C++)
 ---------------------------------------    ----------------------------------
 resolve the output domain
   input stream + MR, or the Exec
   override; another device is an error
 DeviceEntryGuard::enter(device)
   cudaSetDevice only when the thread
   is on a different device
 fill cudf_exec_options_t
   struct_size, device, flags,
   stream, mr, parquet pass read limit
 cudf_sort_ex(view, ..., &opts, &out) -->   cudf_clear_error()
                                            validate struct_size, flags,
                                              device, stream, mr
                                            cudf_device_guard.activate(device)
                                            try {
                                              cudf::sort(view, stream, mr)
                                              out = handle + captured
                                                    provenance
                                              return CUDF_SUCCESS
                                            } catch (...) {
                                              status = translate_exception()
                                              write the thread-local detail
                                              return status
                                            }
 on error                             <--
   copy cudf_last_error_detail()
   build Error { code, operation,
                 facts, ffi_detail }
 on success
   wrap out in a Column that holds the
   output's Arc<ExecutionDomain>
 guard drop restores the prior device
```

The shim rejects a `cudf_exec_options_t` whose `struct_size` is not the size it
was compiled with, before it reads another field, and rejects flag bits outside
the defined set. The production entry points, the `_ex` functions, refuse a null
options pointer, a missing device flag, a null stream or a null memory resource.
`parquet_pass_read_limit_bytes` bounds Parquet read scratch; zero leaves reads
unbounded.

The shim clears the thread's error state when a call starts. When the call
fails, it writes a fixed, copyable record: the status, the failure source of an
allocation, the query domain and member identity, the requested bytes and
alignment, the CUDA error code, and a message of at most
`CUDF_ERROR_MESSAGE_CAPACITY` bytes. The record stays valid until the next shim
call on the same thread. Rust copies it into `CudfErrorDetail` before it makes
another shim call. A caller that runs foreign allocations on the shim's memory
resources, and learns only that one failed, takes the attributed record with
`cudf_take_allocation_failure`.

## Ownership and lifetime

Each kind of libcudf object has its own opaque handle type in the C headers.
`cpp_header_smoke.cpp` asserts at build time that column, table and scalar
handles are distinct types, which keeps a column from being passed where a
table is expected. A handle returned through an owning output belongs to the
caller only after the call reports `CUDF_SUCCESS`. A shim function that fails
part way releases what it had built before it returns.

```
  create, status == CUDF_SUCCESS             borrow
 -------------------------------> OWNED -------------> ColumnView, TableView
                                    |                  (lifetime-bound; dropping
                                    | Drop              a view frees no memory)
                                    v
                      enter the owner device, cudf_*_destroy(handle)
                                    |
                       +------------+------------+
                       |                         |
                 CUDF_SUCCESS                 any error
                       |                         |
                       v                         v
                   released               quarantined
                                          the handle is not touched again;
                                          the device health registry records
                                          the failure, and FATAL_CUDA marks
                                          the device unhealthy for new work
```

Destruction runs under the provenance captured at creation. Because the shim
enters the owning device before it frees, a `Column` can drop on any thread,
and after its `Runtime` is gone. A destroy call consumes ownership even when it
fails: the safe crate records a quarantined teardown in the device health
registry and does not retry. A fatal CUDA status marks the device unhealthy for
the rest of the process, and new work bound to it is rejected. Teardown may
still try to enter the device, but native destruction is suppressed when that
entry cannot be proven.

Where native state is keyed by another handle, Rust field order carries the
invariant. `StreamReservationLease` declares its reservation before its stream,
because a recycled raw stream value could otherwise inherit the dying
reservation's accounting. `ExecutionDomain` drops its binding extensions before
its stream and memory resource, because cross-crate native owners may borrow
those handles during teardown.

Host memory that crosses the boundary is borrowed for the duration of the call.
Host-to-device copies are asynchronous on the stream, and
`cudf_host_source_copy_sync_guard` synchronizes that stream before the shim
returns and the Rust-owned Arrow buffer can go out of scope. A host-copy API
returns only after its output is readable. A device-resident operation may
return with GPU work pending; the owner's retained provenance carries the
ordering.

The main types carry the thread policy below; the contract tests assert the
owner and borrowed-token rows at compile time.

| Type | Send | Sync | Reason |
| --- | --- | --- | --- |
| `Column`, `Table`, `Scalar`, `DeviceBuffer` | yes | yes | immutable after construction; observers create their own view handles |
| `Series`, `DataFrame`, `Runtime` | yes | yes | reference-counted owners over the types above |
| `HostDataFrame`, `PinnedSlabPool` | yes | yes | pinned host memory has no thread affinity; a host frame's slabs are only read once its move has completed |
| `CudaStream`, `CudaEvent`, `DeviceMemoryResource` | yes | yes | the handles may be named from any thread; one thread at a time submits to a stream, arranged through [the submit right](#the-submit-right) or a read grant |
| `ColumnView`, `TableView` | no | no | hold a raw native view handle bound to the owner's lifetime |
| `RoaringBitmap64` | yes | yes | immutable after construction; destroy enters the creation device |
| `DataFrameMixedLeftJoinState`, `DataFrameHashLeftMatchState` | yes | no | mutation requires exclusive access |
| `DeviceEntryGuard` | no | no | the current CUDA device is host-thread state |
| `cudf_sys::BorrowedStream` | yes | no | moving is allowed; shared submission needs the owner's synchronization |
| `cudf_sys::BorrowedEvent`, `BorrowedMemoryResource` | yes | yes | carry no ownership or mutable Rust state |

## Execution provenance

Each owned GPU object carries retained provenance: the device it is pinned to,
the stream that last ordered work on it, and the memory resource for follow-on
allocations. Objects created in one `Runtime` share one bundle, and operations
among them need no synchronization. The bundle's `ExecutionBindingId` changes
whenever the stream or memory resource changes. Consumers compare that identity
without reading native state.

When a data operation such as `merge`, `concat` or a gather combines inputs
from two runtimes on the same device, the safe crate orders the streams with
CUDA events in both directions. The host thread does not block in either
direction.

```
  time -------------------------------------------------------------------->

  stream A    ==[producer of a]==*                             *==[a may be freed]==
  (input a)                       \ record e1         wait e2 /
                                   v                         ^
  stream B    ======================*==[op(a, b)]============*======================
  (output)                       wait e1                 record e2
```

Before the operation, the output stream waits for work already enqueued on each
input's stream. After the operation is enqueued, each foreign input's stream
waits for the operation's completion event. Dropping that input therefore
cannot release its buffers while the operation still reads them.

Structural operations that keep incoming columns unchanged, `with_column` and
`assign` among them, reject mixed provenance and require `copy_into_runtime`
first. Inputs on different devices fail with `RuntimeBindingMismatch`; the
binding does not move data between GPUs on its own.

`DataFrame::move_into_runtime` hands a frame to another runtime on the same
device without copying. The target stream first waits on an event recorded on
the frame's stream; readers on third streams already made that stream wait for
their completion through the reverse fence above. Each column the frame owns
alone is then rebound in place (`cudf_column_rebind_stream_ex`): its buffers
release on the target stream, stay allocated from the resource that allocated
them, and keep that resource alive. A column shared with another owner is
deep-copied, as `try_into_table` does, because rebinding it would change the
release stream under that owner.

A stream takes submissions from one host thread at a time. Recording an event
on a stream while another thread queues a wait on the same stream can make the
CUDA pool hand out a block that is still in use, so the shim and libcudf
serialize those two calls with one mutex, and callers arrange a single
submitter per stream. The two-way fence above submits to the input's stream
from the reader's thread, which breaks that rule when several threads read one
owner's columns at once.

`ReadPublication` covers that case. The owner names the frames, series and
join builds it shares and records one ready event after their last write.
While a reader's stream is idle, the owner calls `grant`: the reader's stream
waits for the ready event and is registered as a reader of each named column
and table. A read of such a column on a registered stream inserts no event.
Other inputs of the same operation are fenced as before.

```
  owner stream    ==[writes]==* ready ============================[free]==
                               \                                  ^
  reader stream 1  ............*==[reads]==* done  --- complete --+
  reader stream 2  ............*====[reads]====* done - complete -+
                  grant: wait ready         owner observes done
```

The lease belongs to the column or table, not to the stream. A column the
owner creates after publication, or a frame that mixes published and new
columns, is fenced normally: only the thread that submits to the owner's
stream can hold one. New objects are always labelled with the owner's own
domain, so an output never inherits a lease.

No reader submits to the stream of published columns, with or without a
grant. A read on a stream that holds no grant is ordered on the host: the
owner's stream is drained before the operation and the reader's stream after
it. That read is correct and slow, so a reader that comes back takes a grant.

The publication and each `ReadGrant` keep the named columns alive. The owner
calls `ReadGrant::complete` once it has observed the reader's work complete,
or `complete_after` with an event recorded on the reader's stream after its
last read. A grant dropped without either drains the reader's stream. If that
fails, the columns are leaked and the device is marked unhealthy.

`publish` records the ready event. `publish_synchronized` records none, for
an owner that has already drained its stream: a grant then waits for nothing
and submits nothing that names the owner's stream. A cache uses it, because
its readers arrive on threads that hold no right to the cache's stream.

An interop export follows the same rule. When the consumer's stream holds a
grant on every exported column, activating the read lease submits nothing to
the producer's stream. Published columns exported to a stream without a
grant, and any read that starts `SynchronousByReturn`, wait on the host for
the producer's stream. Columns that were never published belong to the
thread that submits to their stream: their export records an event on that
stream and the consumer's stream waits for it. The activation enters the
producer's stream through the submit right for that record, so it waits
while another caller is inside.

Work on a granted column runs on the reader's stream only where the call
names the reader's execution: `GpuRecordBatch::new_on`,
`to_host_record_batch_on`, `into_host_batch_cursor_on` and the
`try_prepare_*_list_export_on` methods do. The variants without an
execution run on the column's own stream and are for its owner.

A reusable hash or filtered join copies its build keys on the execution the
join is built on. A build frame can alias columns of another stream, and a
key table left on that stream would have every probe submit to it.

A publication can own what it shares. `keep` gives it the owner of the
columns, and the publication drops that owner after every grant has ended
and every `complete_after` event has been waited for. With `outlives_lease`
the drop runs as one submission to the owner's stream (see below), and the
stream reports `is_retained_past_lease` until then.

### The submit right

`CudaStream` carries the state that says who is inside the stream:

| Call | Caller | Effect |
| --- | --- | --- |
| `lease` | A pool that gives the stream to one query | Waits until no lease and no submission owns the stream. During the lease the lessee decides which of its threads submits. |
| `enter_submission` | A thread outside the lessee, such as the reader of a finished result | One caller at a time. During a lease it enters as the lease's guest, and the lease ends only after it has left. |
| `release_when_free` | The last owner of memory bound to the stream, on any thread | Runs the release now if nobody is inside, otherwise hands it to the caller that is inside, which runs it as it leaves. It never waits. |
| `retain_past_lease` | An owner whose memory outlives the lease | The pool checks `is_retained_past_lease` when the lease ends and doesn't lease a retained stream again. |

A lessee hands a result to another thread only after its own last
submission. The state doesn't check a lessee's own threads.

A release that panics still gives its entry back, so later callers and the
end of the lease don't wait for it. The releases queued behind it are
dropped, which frees what they own.

`DeviceEntryGuard` is `!Send` and `!Sync` because the current CUDA device
belongs to the host thread. The guard enters the owner device; the shim's own
guard repeats the check and is a no-op when the device already matches. A
failed device transition poisons the thread's device authority, and later GPU
work on that thread fails with `FatalCuda`. The remedy in that error is to stop
using the thread for CUDA work.

## Memory domains

```
  device 0                                                   device 1
  +----------------------------------------------------+     +------------+
  | CUDA async pool                                    |     | same shape |
  |  reservation-aware adaptor                         |     +------------+
  |  (installed once as the current RMM resource)      |
  |                                                    |
  |  +--------------------------+                      |
  |  | query domain, cap = G1   |   stream s1 -> m1    |
  |  |  members m1, m2          |   stream s2 -> m2    |
  |  +--------------------------+                      |
  |  +--------------------------+                      |
  |  | query domain, cap = G2   |   stream s3 -> m3    |
  |  |  member m3               |                      |
  |  +--------------------------+                      |
  +----------------------------------------------------+
```

Three levels share one pool on each device. The device domain is created once,
when `DeviceMemoryManager::install` runs at service start or when the first
runtime on that device needs it, and its adaptor stays the current RMM resource
for the process lifetime. Operations do not swap it. A `QueryMemoryDomain` has
an immutable cap; each stream of a query attaches one `StreamReservationLease`,
and the final clone of that lease detaches the member.

The shim records events and makes streams wait for them only through libcudf's
`detail::record_event` and `detail::wait_event`, which share one process-wide
mutex with `fork_streams` and `join_streams`. If one thread records an event on
a stream while another makes that stream wait for an event, driver 595.112.07
can order a later waiter wrongly, and the CUDA async pool then gives it a block
that is still in use. The pool's reuse attributes do not prevent this. RMM's
own pools call CUDA directly, outside the mutex.

The memory resource selected through `Exec` governs outputs only. libcudf takes
a `cudf::memory_resources` pair, and the shim fills its output slot with the
`Exec` resource and its temporary slot with the device's tracked current
resource, which is the device domain's adaptor. The adaptor routes temporaries
by stream to the attached member and charges them to the query cap. Budgeting
therefore attaches a stream reservation and does not rely on the output
resource. Join size data and probe states put a statistics observer in the
output slot, so the retained bytes they report exclude the call's temporaries.
An allocation above the cap fails at its source with the failure source
`RESERVATION_LIMIT`, and Rust keeps no second ledger. When the pool cannot map
an allocation the cap admitted, its pages are held by frees still ordered
behind work on other streams or by its unused reservation. The domain then
synchronizes the device, trims the pool and retries once; a second failure
reports `PHYSICAL` with a `trim_retry_count` of 1. The device synchronization
stalls every stream, so the reclaim runs only on that failure path.

libcudf calls that allocate through CUB's environment API receive an
allocation failure as `cudaErrorMemoryAllocation` and rethrow it as a CUDA
error ([NVIDIA/cudf#25993](https://github.com/NVIDIA/cudf/issues/25993)). The
query domain records each attributed failure for the calling thread, and the
shim's exception boundary reports such a CUDA error with the record's status,
failure source and domain identity. The record is cleared when an FFI call
resets the thread's error state and whenever the boundary translates an
exception.

Size facts are computed without allocating. The shim's `cudf_*_payload_size_ex`
entry points use checked arithmetic, and an overflow returns
`CUDF_ERROR_SIZE_OVERFLOW`. `ops::materialization::table_upper_bound_preflight`
bounds a materialized table from row counts and string payload evidence.
Admission in the query engine consumes these facts; see [Memory and query
lifetime](https://algeon.dev/design/memory-and-query-lifetime#allocation-enforcement).

## Host residency

`DataFrame::move_to_host` moves a frame's buffers into pinned host slabs and
releases its device memory; `HostDataFrame::to_device` allocates them again.
The caller decides when to move and when to restore; a refused move returns
the frame unchanged.

```
  move_to_host(self, pool)                     to_device(&self)
  ------------------------------------------   ------------------------------------------
  every column held by this frame alone,       allocate every buffer through the frame
    else Refused { frame }                       domain's memory resource; a refusal is
  lease all slabs at once,                       a query-limit OutOfMemory and no copy
    else Refused { frame }                       is pending
  describe each buffer (data, null mask,       enqueue host-to-device copies on the
    children) at its own size                    frame's stream
  enqueue device-to-host copies on the         synchronize the stream
    frame's stream; no device allocation       return the frame; the host frame is
  synchronize the stream                         unchanged and can restore again
  release the device buffers
```

Each buffer is copied as it is, at the size of its allocation, so type,
scale, size, null count, the presence of a null mask, children and empty
children survive the trip; `cudf::pack` is not used because it allocates
device memory. One column under several names is copied once and restored as
one column. The host frame keeps the frame's execution domain: the restore
allocates through that domain's memory resource and is charged to its query
cap, and both copies run on its stream, after the work that produced the
frame and after the reads that other streams fenced back into it.

A `PinnedSlabPool` hands out fixed-size slabs carved from larger pinned
regions. It pins a region, outside its lock, only when its free slabs do not
cover an acquire and its capacity allows, and keeps every region until the
pool and every host frame that holds its slabs are gone. A move takes all the
slabs it needs or none and never waits; the process-wide upload pool, one slab
per region, waits for a free slab instead. Neighboring slabs of one region
form one copy range. A host frame reports pin time and copy time separately.

When the completion of a submitted copy cannot be proven, because a copy
submission or the stream synchronization fails, the device is quarantined
through `quarantine_device_resource`, the device buffers the copy reads or
writes are leaked, and the slabs are quarantined: a quarantined slab is never reused and
its region is never freed. Quarantined bytes stop counting against the pool's
capacity.

## Errors

The shim translates each C++ exception at the boundary:

| C++ exception | `cudf_status_t` |
| --- | --- |
| `attributed_out_of_memory`, `rmm::out_of_memory`, `rmm::bad_alloc`, `std::bad_alloc` | `OUT_OF_MEMORY`, with the failure source and request facts the thrower supplied |
| `cudf::rust::invariant_error` | `INVARIANT_VIOLATION`, a shim invariant failed |
| `cudf::fatal_cuda_error` | `FATAL_CUDA` |
| `cudf::cuda_error` | `CUDA` |
| `cudf::data_type_error` | `TYPE` |
| `cudf::logic_error` | `INVALID_OPERATION` |
| `std::out_of_range` | `INDEX` |
| `std::invalid_argument` | `INVALID_ARGUMENT` |
| `std::overflow_error` | `SIZE_OVERFLOW` |
| `std::ios_base::failure` | `IO` |
| other `std::runtime_error` | `IO` inside I/O entry points, `UNKNOWN` elsewhere |
| anything else | `UNKNOWN` |

On the Rust side, `Error` stores one `ErrorCode`; `ErrorKind` and `ErrorStatus`
are projections of it and cannot be set on their own. The error also records
the operation label, typed facts such as the type id or row counts, free-form
details with a `remedy`, the copied native detail, and the chain of cuDF
boundaries it passed. `classify_cudf_error` turns an allocation failure into
physical or reservation attribution for the engine. Query-wide observations
belong to the query runtime; a cuDF operation does not fail because diagnostic
evidence could not be recorded. Ownership of errors across crates is defined
in [Error ownership](https://algeon.dev/design/error-ownership#ownership-by-layer).

## ABI discipline

The C headers under `algeon-cudf-sys/native/include/cudf_rust` are the source
of truth. `src/bindings.rs` is generated from them with the bindgen-cli version
pinned in `Cargo.toml`, is checked in, and is compared against a fresh run by
`scripts/dev/bindings.sh cudf --check` in the full gate. Consumer builds do not
run bindgen. The shim and the Rust crates are always built from one version, so
each struct has one layout and changes in place with its consumers. A prebuilt
shim whose installed headers differ from the crate's is rejected by the build
script. `include/cudf_rust/memory_resource_compat.hpp` defines the memory
resource base class whose vtable the cuDF, cuGraph and cuML shims share, and
this crate's header directory is its only copy.

`native/src/abi_checks.cpp` holds the compile-time assertions behind that
contract. Each shared enum is 32 bits wide. Each `cudf_type_id_t` value equals
the `cudf::type_id` it mirrors, and a pin on `NUM_TYPE_IDS` fails the build
when a cuDF release adds a type id. The structs Rust fills or reads are standard
layout with the field offsets Rust expects, and exported function pointers match
their declared signatures. `struct_size` is compared for equality to catch an
uninitialized or foreign struct, and a zeroed size marks a result record that
was not written. `c_header_smoke.c` compiles the umbrella header as C and
checks the declared function pointer types.

The shim links with a version script that exports `cudf_*` symbols only, and it
installs with `RUNPATH` set to `$ORIGIN`, so the dynamic loader resolves libcudf
and RMM from the same prefix. The version script also keeps any copy of RMM's
per-device resource map that the shim instantiates local, and that copy never
sees the device adaptor installed through `libcudf_rust_rmm_interop`. Shim calls
into libcudf and RMM therefore pass their stream and resource explicitly rather
than taking the defaulted current resource, and a post-link step
(`native/cmake/check-rmm-resource-map.cmake`) fails the build when the linked
shim holds such a copy. The production shim excludes the `cudf_test_*` entry
points; those live in a separate header behind the `test-hooks` feature, and
`native_abi_contract_cpu` inspects the production shim built without hooks.
`CUDF_RUST_CLANG_LINT=1` runs clang-format and clang-tidy over the shim during
the Cargo build.

## Costs the design avoids

No host lock surrounds GPU work. Device domains share no allocator state with
one another, and the only cross-device lock is the registry lookup that finds a
device's manager; it does not span GPU work.

`Series` holds an `Arc<Column>`. A clone, or a move between DataFrames, copies
nothing on the GPU. Length and null count are cached when the `Series` is built
and are read without a device call, and `Display` prints metadata without
materializing values.

Within one runtime, or with `Exec::RETAINED`, no fences are recorded. Both
device guards skip `cudaSetDevice` when the host thread already sits on the
target device.

A prepared device export describes the buffers where they are. The consumer
orders its reads after the producer's readiness event, and the export's
retained owner keeps the storage alive until the lease completes. Arrow
`RecordBatch` conversion goes through host memory on a separate path; the
binding does not promise zero-copy to Arrow.

The query cap is enforced inside the RMM adaptor, where allocations happen, and
each failure carries its own attribution. Preflight sizes are arithmetic over
metadata. Neither needs a trial allocation or a second accounting pass.

## Tests

The sys crate tests the ABI itself. `bindings_contract_cpu` checks the
checked-in bindgen output against the wrapper header and the pinned bindgen
version; `native_abi_contract_cpu` reads the production shim with `nm` and
`readelf` and checks its exported symbols and CMake contract;
`execution_context_contract_cpu` checks at source level that each production
entry point resolves its options through the strict resolver;
`current_resource_invariant_contract_cpu` checks that the shim contains no
current-resource swap and installs it only during device domain setup;
`thread_contract_tests_gpu` asserts the `Send`/`Sync` claims of the borrowed
tokens; `ffi_regressions_gpu` exercises owning handles through failure and
cleanup paths; and `ffi_multi_device_gpu_exclusive` needs more than one GPU.

The safe crate tests the owner contracts. `allocation_failure_sweep_gpu`,
`failure_callback_lifetime_contract_gpu` and the `device_memory_manager_*` and
`query_memory_domain_*` targets cover memory domains; `execution_contracts_gpu`
and `interop_contracts_gpu` cover provenance, teardown and leases;
`multi_gpu_contracts_gpu_exclusive` needs more than one GPU;
`semantic_contracts_cpu` and `semantic_contracts_gpu` hold the operation
tables, host residency included; the quarantine of an unproven host copy is
in `execution_contracts_gpu`.

The `test-hooks` feature builds the `cudf_test_*` ABI, which injects faults at
exact points: the next provenance destroy returns a chosen status, a strings
import fails after its offsets copy, an event synchronize blocks until
released. `cudf::testing::DeviceSafetyTestScope` injects `cudaGetDevice` and
`cudaSetDevice` results on the current thread with an isolated health registry.
Target suffixes `_cpu`, `_gpu` and `_gpu_exclusive` select the nextest lane;
see [Test
layout](https://github.com/algeon-dev/algeon/blob/main/scripts/test-harness.md#test-layout).
