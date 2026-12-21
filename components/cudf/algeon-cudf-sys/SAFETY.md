# Safety contract

`cudf_sys` exposes raw C ABI calls. The C headers and generated bindings
cannot prove CUDA lifetime, execution, or ownership rules; callers must do so.
Use the safe [`cudf`](../README.md) API unless a lower-level
integration needs this boundary.

## Handles and ownership

The ABI's nominal opaque handles are intentionally distinct. A handle returned
through a documented owning output becomes the caller's responsibility only on
success and must be released with its matching `cudf_*_destroy` operation.
Never destroy an unchecked output after a failed call, a borrowed view, or a
borrowed stream/event/memory-resource token. Do not cast handles between
domains or invent handles from native pointers.

Native functions clean up their own partially constructed state on failure.
Callers must still keep every owned input alive until the documented operation
and any submitted GPU work finish. Parent/child or retained-resource lifetime
rules in the relevant C header are part of the ABI contract.

`cudf_ordered_unique_indices_ex` and `cudf_ordered_unique_indices_by_value_ex`
borrow an INT32 row permutation whose indices are valid for their input table.
The safe prepared-sort API owns that permutation. Both operations return owning
indices into the original table and compare rows through the borrowed
permutation.

`cudf_column_view_slice_ex` returns an owning view handle that borrows the
source column storage, including its children. Retain the source storage until
reads through the sliced view complete. `cudf_column_copy_from_view_ex` returns
independent owning storage and copies the active view range and nested shape,
including empty ranges. Cross-stream copies require source readiness before
submission and source-stream ordering after the copy before storage release.

`cudf_column_rebind_stream_ex` changes the stream an owning column releases
on, in place and without a copy; the buffers keep their allocating resource.
It enqueues no ordering. Before the call, order the work already submitted on
the column's previous stream ahead of the new stream, and make sure no other
holder reads the handle during the call.

`cudf_columns_host_layout` reads each buffer's own size by releasing and
rebuilding a native column in place; the buffers do not move. Hold the only
reference to every column for the call. The device addresses it returns stay
valid while the columns live. `cudf_column_host_layout_copy_to_host_ex` and
`cudf_columns_from_host_layout_ex` enqueue copies between those buffers and
caller host ranges. Keep the host ranges, the source columns and the returned
columns alive, and the host ranges unwritten by anyone else, until the stream
is synchronized. When either call fails with `*copies_submitted` set to 1,
copies may still be pending: synchronize the stream before releasing anything,
or leak the host ranges and the columns when that synchronization fails.
`cudf_columns_from_host_layout_ex` leaks the columns it allocated in that case
itself.

## Execution and memory provenance

Execution-sensitive production `_ex` calls require an explicit device, stream,
and memory resource. Each must describe the same live CUDA execution domain;
do not substitute ambient current-device or default-resource state. A memory
resource must outlive every allocation and output created through it.

Runtime identity and allocation ownership are separate. The private RMM
identity boundary only verifies that RAPIDS consumers use one compatible RMM
runtime; it neither transfers allocation ownership nor permits arbitrary raw
RMM pointers as ABI inputs. The owner that created an allocation remains
responsible for its lifetime and device-aware release.

Query-memory-domain grants and member limits are immutable after creation.
`cudf_reservation_handle` owns one query-domain member attachment and must be
detached exactly once. Member resources retain their allocation owner until
all allocations are released. A detached routed member with pending allocation
submissions blocks stream reuse until those submissions finish. Raw sibling
stream attachments require the caller to retain the stream through detach and
asynchronous completion.

## Completion and callbacks

A host-copy/materialization API returns only after its host output is ready to
read. A device-resident or asynchronous operation may return while GPU work is
pending. Keep input/output device storage, views, execution context, stream,
memory resource, and callback state alive until that work is completed on the
correct stream; use the documented event or stream synchronization path.

Pinned host-copy sources require completion even when submission or event
recording returns an error. The staged Arrow importer retains each slab until
event completion, synchronizes the owning stream on early exit, and quarantines
the source and destination allocations with their execution domain when teardown
cannot prove completion. DeviceBuffer host
writes require exclusive Rust access.

Shared prepared exports are adopted through the unsafe constructors in
`algeon-interop`; raw buffer descriptors do not grant read access. cuDF export
adapters prove the allocation, placement and native layout contracts and bind
descriptor access to the export borrow. Attached storage owners accumulate and
remain held by active leases and pending completions. Explicit release without
waiting requires a previously established producer wait after consumer reads.

Incomplete prepared reads synchronize the consumer stream directly, including
after completion-event setup or a borrowed witness wait fails. A failed final
cleanup quarantines the owning device and retains storage for process lifetime.
An unowned borrowed export cannot retain storage after its borrow ends; failed
fallback terminates the process before that release. Consumers exposing borrowed
asynchronous views require an unsafe completion obligation that also covers a
forgotten lease.

Failure callbacks and their `callback_arg` must remain valid for the lifetime
specified by the creating API. They run on the allocating thread and must not
unwind across the C boundary, allocate through the same memory resource, or
re-enter a conflicting operation on the same resource. Return only the action
value documented by the callback's header.

`cudf_memory_manager_install` borrows its callback and argument for the
process lifetime after its installation record reports creation. An incomplete
current-resource switch still retains that binding. Identity-aware reuse must
supply the same callback function and argument; it cannot replace them. Read
the returned record before releasing callback state on an installation error.

## Destruction and threads

Destroy owning handles only once, after dependent asynchronous work completes,
and with the device/provenance required by their API. Do not use a copied raw
handle after destruction. Error paths must either transfer a documented owner
or leave no caller-owned native object to release.

Raw pointers and generated handle aliases carry no automatic safe concurrency
guarantee. `BorrowedStream` is `Send` but not `Sync`: moving it needs the
owner's synchronization and sharing it concurrently is not allowed.
`BorrowedEvent` and `BorrowedMemoryResource` are `Send + Sync` only because
they retain no ownership or mutable Rust state; their underlying CUDA/RMM
objects must still outlive all uses. Higher-level owner types define the rest
of the thread-safety policy.

## Cumulative mixed left membership

`cudf_mixed_left_join_state` retains the AST owner and borrowed logical-left
views; callers retain left device storage and AST literal scalar owners until
destruction. Right batches are borrowed only through completion of `consume`.
The safe DataFrame wrapper retains a frame clone and the complete AST, and
uses execution completion fences to order batch release across streams.
Mutation requires exclusive access; this state is `Send` but not `Sync`.

Construction, consumption, sealing, and materialization require the original
device, stream and MR. Native state buffers and preprocessing retain the
statistics resource reference, whose box outlives them and forwards allocation
to that MR. Temporary AST/preprocessing buffers release on the same stream.
Sealing is one way: native consumption and repeated sealing reject a sealed
state. The safe API consumes its mutable owner into a finalized owner; only
that owner exposes exact output rows and materialization. Gather-map outputs
retain the original execution domain independently of state destruction.

## Cumulative keyed left membership

`cudf_hash_left_match_state` builds a `cudf::hash_join` over borrowed
logical-left key views; callers retain left device storage until destruction.
Right key batches are borrowed only through completion of `consume`, whose
per-batch match indices are allocated from the call's MR and released on the
state's stream. The safe DataFrame wrapper retains a frame clone and uses
execution completion fences to order batch release across streams. Mutation
requires exclusive access; this state is `Send` but not `Sync`.

Construction, consumption, sealing, and materialization require the original
device, stream and MR. The hash table and the one-byte match flags allocate
through a statistics resource whose box outlives them and forwards to that MR,
so the reported retained bytes exclude per-batch match indices. Sealing is one
way, and the safe API exposes output rows and materialization only on the
finalized owner. The ascending gather map retains the original execution domain
independently of state destruction.

## Roaring bitmaps

`cudf_roaring_bitmap64_create_ex` validates the portable 64-bit roaring layout
against `len` (bucket count, strictly ascending bucket and container keys,
container offsets, and container payload bounds) before handing bytes to
libcudf, rejecting malformed buffers with `CUDF_ERROR_INVALID_ARGUMENT`. The
safe API serializes a `roaring::RoaringTreemap`. libcudf allocates the bitmap
through its current device resource, which the strict exec resolver has
verified is the device domain adaptor routed for the call's stream, and the
shim synchronizes that stream before returning, so the bytes may be released
afterwards.

The handle releases its device memory on the creation stream and retains that
stream and resource. A keep mask on another stream reads the bitmap; make the
creation stream wait for that read before destroying the handle. The safe
`Runtime::roaring_keep_mask` does this with its consumer completion fence. The
bitmap is immutable after creation, so `RoaringBitmap64` is `Send` and `Sync`.
