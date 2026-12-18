#ifndef CUDF_RUST_COLUMN_H
#define CUDF_RUST_COLUMN_H

#include "error.h"
#include "execution_context.h"
#include "scalar.h"
#include "types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Opaque handle to a cudf::column (owning).
typedef struct cudf_column_handle_state* cudf_column_handle;

/// Opaque handle to a cudf::column_view (non-owning).
typedef struct cudf_column_view_handle_state* cudf_column_view_handle;

typedef enum cudf_interop_placement_kind_t {
  CUDF_INTEROP_PLACEMENT_HOST        = 0,
  CUDF_INTEROP_PLACEMENT_CUDA_DEVICE = 1,
} cudf_interop_placement_kind_t;

typedef enum cudf_interop_validity_kind_t {
  CUDF_INTEROP_VALIDITY_NONE = 0,
  CUDF_INTEROP_VALIDITY_MASK = 1,
} cudf_interop_validity_kind_t;

typedef enum cudf_interop_layout_kind_t {
  CUDF_INTEROP_LAYOUT_FIXED_WIDTH = 0,
  CUDF_INTEROP_LAYOUT_BINARY_LIKE = 1,
  CUDF_INTEROP_LAYOUT_LIST        = 2,
  CUDF_INTEROP_LAYOUT_STRUCT      = 3,
  CUDF_INTEROP_LAYOUT_DICTIONARY  = 4,
} cudf_interop_layout_kind_t;

typedef struct cudf_interop_buffer_binding_t {
  uint32_t buffer_id;
  void const* data;
  size_t byte_len;
  cudf_interop_placement_kind_t placement_kind;
  int32_t device;
} cudf_interop_buffer_binding_t;

typedef struct cudf_interop_semantic_column_t {
  uint32_t column_id;
  cudf_type_id_t type_id;
  int32_t scale;
  int32_t len;
  int32_t offset;
  cudf_interop_validity_kind_t validity_kind;
  uint32_t validity_buffer_id;
  int32_t null_count;
  cudf_interop_layout_kind_t layout_kind;
  uint32_t values_buffer_id;
  uint32_t offsets_buffer_id;
  uint32_t data_buffer_id;
  uint32_t indices_buffer_id;
  uint32_t child_column_id;
  uint32_t const* child_column_ids;
  int32_t num_child_column_ids;
  uint32_t keys_column_id;
} cudf_interop_semantic_column_t;

/// Create an empty column of the given type with explicit execution options.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. `options->mr` must outlive
/// the returned column.
cudf_status_t cudf_column_create_empty_ex(cudf_type_id_t type_id,
                                          cudf_exec_options_t const* options,
                                          cudf_column_handle* out);

/// One node of a column type tree laid out in depth-first pre-order. The
/// `num_children` nodes after a parent describe its children, each followed
/// by its own subtree. `scale` is read for DECIMAL types only.
typedef struct cudf_column_type_node_t {
  cudf_type_id_t type_id;
  int32_t scale;
  int32_t num_children;
} cudf_column_type_node_t;

/// Create a zero-row column whose type, including every nested child type,
/// is the pre-order tree `nodes[0..num_nodes)`.
///
/// A LIST node takes exactly one child, its element type. A STRUCT node takes
/// one or more children, its field types. Every other node takes none.
/// EMPTY and DICTIONARY32 are rejected with `CUDF_ERROR_TYPE`; a malformed
/// tree, including nodes left over after the root subtree, is rejected with
/// `CUDF_ERROR_INVALID_ARGUMENT`. No device memory is allocated.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. The returned column
/// records that execution provenance.
cudf_status_t cudf_column_create_empty_from_type_tree_ex(cudf_column_type_node_t const* nodes,
                                                         int32_t num_nodes,
                                                         cudf_exec_options_t const* options,
                                                         cudf_column_handle* out);

/// Create a numeric column from host data with explicit execution options.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. `options->mr` must outlive
/// the returned column.
///
/// If host-source copies are queued, the selected stream is synchronized
/// before return on success or failure so the borrowed host buffers are no
/// longer in use.
cudf_status_t cudf_column_create_numeric_ex(cudf_type_id_t type_id,
                                            void const* data,
                                            int32_t size,
                                            uint8_t const* null_mask,
                                            int32_t null_count,
                                            cudf_exec_options_t const* options,
                                            cudf_column_handle* out);

/// Create a fixed-width column from host data with explicit logical dtype and
/// execution options.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. `options->mr` must outlive
/// the returned column.
///
/// If host-source copies are queued, the selected stream is synchronized
/// before return on success or failure so the borrowed host buffers are no
/// longer in use.
cudf_status_t cudf_column_create_fixed_width_from_host_ex(cudf_type_id_t type_id,
                                                          int32_t scale,
                                                          void const* data,
                                                          int32_t size,
                                                          uint8_t const* null_mask,
                                                          int32_t null_count,
                                                          cudf_exec_options_t const* options,
                                                          cudf_column_handle* out);

/// Create a fixed-width sequence column with explicit execution options.
///
/// The output is `[init, init + step, init + 2*step, ...]` with `size` rows.
/// `init` and `step` must be valid fixed-width scalars of the same type.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. `options->mr` must outlive
/// the returned column.
cudf_status_t cudf_column_create_sequence_ex(cudf_scalar_handle init,
                                             cudf_scalar_handle step,
                                             int32_t size,
                                             cudf_exec_options_t const* options,
                                             cudf_column_handle* out);

/// Deep-copy a column with explicit execution options.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. `options->mr` must outlive
/// the returned column.
cudf_status_t cudf_column_copy_ex(cudf_column_handle src,
                                  cudf_exec_options_t const* options,
                                  cudf_column_handle* out);

/// Rebind an owning column in place so that its buffers, those of its
/// children included, release on `options->stream`.
///
/// No device memory is copied and no work is enqueued. The buffers keep the
/// memory resource that allocated them, and the handle keeps that resource
/// alive; `options->mr` is validated and not used. The handle retains
/// `options->stream` in place of its previous stream. `options` must be
/// non-NULL and must name the column's device, a non-NULL stream created on
/// that device, and a non-NULL memory resource. A stream or device that does
/// not match the column fails with `CUDF_ERROR_RUNTIME_BINDING_MISMATCH`.
///
/// The call inserts no cross-stream ordering. Before it, the caller must order
/// every stream that may still read or write the column ahead of
/// `options->stream`. On failure the handle is unchanged.
cudf_status_t cudf_column_rebind_stream_ex(cudf_column_handle handle,
                                           cudf_exec_options_t const* options);

/// One column of a host layout. A set of columns is laid out in depth-first
/// pre-order: the `num_children` nodes after a parent describe its children,
/// each followed by its own subtree, and the next root follows the last node
/// of the previous root's subtree.
///
/// `data_bytes` and `null_mask_bytes` are the sizes of the column's own
/// buffers, not sizes derived from `size`. A `null_mask_bytes` of 0 means the
/// column has no null mask; otherwise it is a multiple of
/// `sizeof(cudf::bitmask_type)`. The layout's host bytes hold, node by node in
/// that order, the data buffer and then the null mask, packed without padding.
typedef struct cudf_column_host_node_t {
  size_t data_bytes;
  size_t null_mask_bytes;
  cudf_type_id_t type_id;
  int32_t scale;
  int32_t size;
  int32_t null_count;
  int32_t num_children;
} cudf_column_host_node_t;

/// Device addresses of the buffers of one host layout node. A null address
/// goes with a size of 0.
typedef struct cudf_column_device_buffers_t {
  void const* data;
  void const* null_mask;
} cudf_column_device_buffers_t;

/// One contiguous host range. A layout's host bytes are spread over a list of
/// ranges, filled in list order.
typedef struct cudf_host_span_t {
  void* data;
  size_t bytes;
} cudf_host_span_t;

/// Describe the owning columns `columns[0..num_columns)` as one host layout.
///
/// `*num_nodes` receives the node count of the layout. When `capacity` is
/// smaller, nothing else is written and the call succeeds; call again with
/// arrays of that many entries. Otherwise `nodes` and `buffers` receive one
/// entry per node and `*total_bytes` the layout's host byte count, which
/// equals the sum of `cudf_column_device_allocated_size` over the columns.
///
/// No device memory is allocated and no work is enqueued. The caller must
/// hold the only reference to every column for the call: a native column is
/// released and rebuilt in place so that each buffer's own size can be read.
/// The buffers do not move, and `buffers` stays valid while the columns live.
cudf_status_t cudf_columns_host_layout(cudf_column_handle const* columns,
                                       int32_t num_columns,
                                       cudf_column_host_node_t* nodes,
                                       cudf_column_device_buffers_t* buffers,
                                       size_t capacity,
                                       size_t* num_nodes,
                                       size_t* total_bytes);

/// Enqueue the copies of the buffers `buffers[0..num_nodes)` of the layout
/// `nodes` into the host ranges `segments[0..num_segments)` on
/// `options->stream`.
///
/// The ranges must hold at least the layout's host byte count, and their
/// memory should be pinned for the copies to run asynchronously. No device
/// memory is allocated; `options->mr` is validated and not used. The call
/// returns once the copies are enqueued: synchronize the stream before the
/// host bytes are read or the columns are released. `*copies_submitted` is
/// set to 1 once a copy may have been enqueued, also when the call fails; on a
/// failure with 0, no copy was enqueued.
cudf_status_t cudf_column_host_layout_copy_to_host_ex(cudf_column_host_node_t const* nodes,
                                                      cudf_column_device_buffers_t const* buffers,
                                                      size_t num_nodes,
                                                      cudf_host_span_t const* segments,
                                                      size_t num_segments,
                                                      cudf_exec_options_t const* options,
                                                      int32_t* copies_submitted);

/// Allocate the `num_columns` columns of the layout `nodes[0..num_nodes)`
/// through `options->mr` and enqueue the copies of their buffers from the host
/// ranges `segments[0..num_segments)` on `options->stream`.
///
/// Every buffer is allocated before the first copy is enqueued, so an
/// allocation failure leaves no copy behind. On success `out[0..num_columns)`
/// receives owning columns that record the options' execution provenance, and
/// the caller must synchronize the stream before the host ranges are reused.
/// `*copies_submitted` is set to 1 once a copy may have been enqueued. On a
/// failure with 1, the allocated columns are leaked, because the pending
/// copies may still write them, and no column is returned. A malformed layout
/// fails with `CUDF_ERROR_INVALID_ARGUMENT`.
cudf_status_t cudf_columns_from_host_layout_ex(cudf_column_host_node_t const* nodes,
                                               size_t num_nodes,
                                               cudf_host_span_t const* segments,
                                               size_t num_segments,
                                               cudf_exec_options_t const* options,
                                               cudf_column_handle* out,
                                               int32_t num_columns,
                                               int32_t* copies_submitted);

/// Deep-copy a column from a column_view with explicit execution options.
///
/// Works for all types including strings and nested types. `options` must be
/// non-NULL and must name an explicit valid device, a non-NULL stream, and a
/// non-NULL memory resource. `options->mr` must outlive the returned column.
cudf_status_t cudf_column_copy_from_view_ex(cudf_column_view_handle src,
                                            cudf_exec_options_t const* options,
                                            cudf_column_handle* out);

/// Deep-copy a column from a prepared-device export semantic graph with
/// explicit execution options.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. `options->mr` must outlive
/// the returned column.
cudf_status_t cudf_column_copy_from_prepared_device_export_ex(
  uint32_t root_column_id,
  cudf_interop_semantic_column_t const* semantic_columns,
  int32_t num_semantic_columns,
  cudf_interop_buffer_binding_t const* bindings,
  int32_t num_bindings,
  cudf_exec_options_t const* options,
  cudf_column_handle* out);

/// Deep-copy a column from a prepared-host export semantic graph with explicit
/// execution options.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. `options->mr` must outlive
/// the returned column.
cudf_status_t cudf_column_copy_from_prepared_host_export_ex(
  uint32_t root_column_id,
  cudf_interop_semantic_column_t const* semantic_columns,
  int32_t num_semantic_columns,
  cudf_interop_buffer_binding_t const* bindings,
  int32_t num_bindings,
  cudf_exec_options_t const* options,
  cudf_column_handle* out);

/// Return payload bytes for this owning column with explicit execution options.
///
/// Compound parent columns contribute through their children; STRING also
/// accounts for its chars payload using the resolved execution stream.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. Payload accounting excludes
/// allocator padding.
cudf_status_t cudf_column_payload_size_ex(cudf_column_handle handle,
                                          cudf_exec_options_t const* options,
                                          size_t* out);

/// Return the total device allocation size of this owning column.
///
/// This forwards to libcudf `column::alloc_size()` and includes padding.
cudf_status_t cudf_column_device_allocated_size(cudf_column_handle handle, size_t* out);

/// Copy the base device pointers retained by this owning column.
///
/// Pass `out == NULL` and `capacity == 0` to query the required count. Shared
/// or nested buffers are returned once per owning column.
cudf_status_t cudf_column_backing_allocation_pointers(cudf_column_handle handle,
                                                       void** out,
                                                       size_t capacity,
                                                       size_t* count);

/// Destroy an owning column handle.
///
/// Ownership is consumed on call, including on failure. CUDF_SUCCESS means
/// cleanup completed; any error means the allocation was quarantined and the
/// handle must not be reused or destroyed again.
cudf_status_t cudf_column_destroy(cudf_column_handle handle);

/// Get an immutable view of a column. The view is heap-allocated and must
/// be freed with cudf_column_view_destroy. The view borrows from `handle`
/// and must not outlive it.
cudf_status_t cudf_column_view(cudf_column_handle handle, cudf_column_view_handle* out);

/// Destroy a column_view handle.
cudf_status_t cudf_column_view_destroy(cudf_column_view_handle handle);

/// Get the type_id of a column_view.
cudf_status_t cudf_column_view_type(cudf_column_view_handle handle, cudf_type_id_t* out);

/// Get the full logical type of a column_view, including decimal scale.
cudf_status_t cudf_column_view_data_type(cudf_column_view_handle handle,
                                         cudf_type_id_t* out_type_id,
                                         int32_t* out_scale);

/// Get the number of elements in a column_view.
cudf_status_t cudf_column_view_size(cudf_column_view_handle handle, int32_t* out);

/// Get the stored null count metadata of a column_view.
cudf_status_t cudf_column_view_null_count(cudf_column_view_handle handle, int32_t* out);

/// Resolve the null count of a column_view with explicit execution options.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. If the view carries an
/// unknown null count, the selected stream is used to compute it.
cudf_status_t cudf_column_view_null_count_ex(cudf_column_view_handle handle,
                                             cudf_exec_options_t const* options,
                                             int32_t* out);

/// Check if the column_view has a null mask allocated.
cudf_status_t cudf_column_view_nullable(cudf_column_view_handle handle, int32_t* out);

/// Get the number of child columns in a column_view.
cudf_status_t cudf_column_view_num_children(cudf_column_view_handle handle, int32_t* out);

/// Get a child column_view by index. The returned view is heap-allocated
/// and must be freed with cudf_column_view_destroy.
cudf_status_t cudf_column_view_child(cudf_column_view_handle handle,
                                     int32_t index,
                                     cudf_column_view_handle* out);

/// Get the logical child column view of a LIST column with the root offset
/// applied to the child range, using explicit execution options.
///
/// Returns `CUDF_ERROR_TYPE` if the input column is not LIST type.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. The memory resource is
/// retained only for provenance; this helper does not allocate output storage.
cudf_status_t cudf_column_view_list_sliced_child_ex(cudf_column_view_handle handle,
                                                    cudf_exec_options_t const* options,
                                                    cudf_column_view_handle* out);

/// Copy column data to host buffer with explicit execution options.
///
/// `host_buf` must be large enough. Only valid for fixed-width types.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. The provided stream is
/// synchronized before return so `host_buf` is fully populated on success.
cudf_status_t cudf_column_view_to_host_ex(cudf_column_view_handle handle,
                                          void* host_buf,
                                          size_t buf_size,
                                          cudf_exec_options_t const* options);

/// Get the raw device (GPU) data pointer of a column_view.
///
/// Returns the pointer to the device memory that backs this column's data.
/// The pointer remains valid as long as the underlying column/table is alive.
///
/// For fixed-width types the pointer addresses `size` contiguous elements.
/// For STRING columns the data pointer is NULL. Use child column views
/// for offsets and a string-specific chars helper for the character buffer.
///
/// The offset of the column view is NOT applied; the pointer is to the
/// base of the device buffer. Callers working with sliced views must add
/// `offset * element_size` manually.
cudf_status_t cudf_column_view_data_ptr(cudf_column_view_handle handle, void const** out);

/// Get the device pointer and active byte length for a STRING column's chars
/// buffer with explicit execution options.
///
/// Returns CUDF_ERROR_TYPE if the column is not STRING type.
/// The returned pointer is the base of the chars child buffer. For sliced
/// parent views, `*out_size` is trimmed so the reported byte span ends at the
/// last byte needed by the logical slice.
/// The returned pointer is borrowed producer-owned device memory.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. The memory resource is
/// retained only for provenance; this helper does not allocate output storage.
cudf_status_t cudf_column_view_string_chars_ptr_and_size_ex(cudf_column_view_handle handle,
                                                            cudf_exec_options_t const* options,
                                                            void const** out_ptr,
                                                            size_t* out_size);

/// Get the raw device null-mask pointer of a column_view.
///
/// Returns `CUDF_ERROR_NULL` when the column has no null mask.
cudf_status_t cudf_column_view_null_mask_ptr(cudf_column_view_handle handle, void const** out);

/// Get the element offset of a column_view into its parent buffer.
///
/// Returns 0 for non-sliced columns. For sliced views, the offset indicates
/// how many elements from the start of the device buffer the view begins.
cudf_status_t cudf_column_view_offset(cudf_column_view_handle handle, int32_t* out);

/// Create a sliced borrowed column view over an existing column view with
/// explicit execution options.
///
/// This is zero-copy with respect to device data: it creates only a new
/// `cudf::column_view` handle. `options` must be non-NULL and must name an
/// explicit valid device, a non-NULL stream, and a non-NULL memory resource.
/// Nullable slices resolve their active-range null count on the selected
/// stream before returning. The memory resource is retained only for
/// provenance; this helper does not allocate output storage.
cudf_status_t cudf_column_view_slice_ex(cudf_column_view_handle handle,
                                        int32_t offset,
                                        int32_t length,
                                        cudf_exec_options_t const* options,
                                        cudf_column_view_handle* out);

/// Copy null mask to host buffer with explicit execution options.
///
/// `host_buf` must be at least bitmask_allocation_size_bytes(size) bytes.
/// Returns CUDF_ERROR_NULL if column has no null mask.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. The selected stream is
/// synchronized before return so `host_buf` is fully populated on success.
/// For sliced views, the exported host bitmask is normalized to the logical
/// slice so the view's first row maps to bit 0.
cudf_status_t cudf_column_view_null_mask_to_host_ex(cudf_column_view_handle handle,
                                                    uint8_t* host_buf,
                                                    size_t buf_size,
                                                    cudf_exec_options_t const* options);

/// Create a column by copying data from an existing device (GPU) pointer.
///
/// `device_data` must point to GPU memory with `size` elements of `type_id`.
/// Performs a device-to-device copy; the new column owns its own memory.
///
/// For `size == 0`, `device_data` may be NULL.
/// For `size > 0`, `device_data` must be non-NULL.
///
/// Execution-sensitive production callers must use
/// `cudf_column_create_from_device_data_ex`; this wrapper rejects calls because
/// explicit execution options are required.
cudf_status_t cudf_column_create_from_device_data(cudf_type_id_t type_id,
                                                  void const* device_data,
                                                  int32_t size,
                                                  cudf_column_handle* out);

/// Create a column by copying data from an existing device (GPU) pointer with
/// explicit execution options.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. `options->mr` must outlive
/// the returned column.
///
/// Unlike `cudf_column_create_from_device_data`, this `_ex` variant does not
/// synchronize before returning. The caller must keep `device_data` valid until
/// work on the selected stream has completed, and must establish any required
/// cross-stream ordering for later consumers of the returned column.
cudf_status_t cudf_column_create_from_device_data_ex(cudf_type_id_t type_id,
                                                     void const* device_data,
                                                     int32_t size,
                                                     cudf_exec_options_t const* options,
                                                     cudf_column_handle* out);

/// Create a STRING type column from host string data with explicit execution
/// options.
///
/// `strings` is an array of pointers to UTF-8 string data (not necessarily
/// null-terminated). `lengths` holds the byte length of each string.
/// `num_strings` is the number of strings.
///
/// If `null_mask` is non-NULL and `null_count` > 0, the null_mask is a
/// packed bitmask (LSB order) indicating which rows are valid.
///
/// For num_strings == 0, an empty STRING column is returned.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. `options->mr` must outlive
/// the returned column.
///
/// If host-source copies are queued, the selected stream is synchronized
/// before return on success or failure so the borrowed host buffers are no
/// longer in use.
cudf_status_t cudf_column_create_strings_ex(char const** strings,
                                            int32_t const* lengths,
                                            int32_t num_strings,
                                            uint8_t const* null_mask,
                                            int32_t null_count,
                                            cudf_exec_options_t const* options,
                                            cudf_column_handle* out);

/// Create a column by repeating a scalar value `size` times with explicit
/// execution options.
///
/// Uses `cudf::make_column_from_scalar` under the hood.
/// For `size == 0`, an empty column of the scalar's type is returned.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. `options->mr` must outlive
/// the returned column.
cudf_status_t cudf_column_from_scalar_ex(cudf_scalar_handle scalar,
                                         int32_t size,
                                         cudf_column_handle* out,
                                         cudf_exec_options_t const* options);

/// Copy string column data to host buffers with explicit execution options.
///
/// For a STRING column with `n` rows, this copies:
///   - `offsets_buf`: n+1 int32 values (byte offsets into chars).
///   - `chars_buf`: the concatenated character bytes.
///
/// Empty STRING columns still require `offsets_buf`; they write exactly one
/// zero offset (`offsets_buf[0] = 0`) and report `*total_chars_bytes = 0`.
/// In that case `chars_buf` is ignored because there are no chars to copy.
///
/// `options` must be non-NULL and must name an explicit valid device, a
/// non-NULL stream, and a non-NULL memory resource. The selected stream is
/// synchronized before return whenever offsets or chars are materialized into
/// the caller's host buffers.
cudf_status_t cudf_column_view_strings_to_host_ex(cudf_column_view_handle handle,
                                                  int32_t* offsets_buf,
                                                  size_t offsets_buf_size,
                                                  char* chars_buf,
                                                  size_t chars_buf_size,
                                                  int32_t* total_chars_bytes,
                                                  cudf_exec_options_t const* options);

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_COLUMN_H
