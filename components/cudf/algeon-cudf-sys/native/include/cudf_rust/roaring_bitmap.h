#ifndef CUDF_RUST_ROARING_BITMAP_H
#define CUDF_RUST_ROARING_BITMAP_H

#include "column.h"
#include "error.h"
#include "execution_context.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Opaque handle to a materialized libcudf 64-bit roaring bitmap.
typedef struct cudf_roaring_bitmap64_handle_state* cudf_roaring_bitmap64_handle;

/// One run of consecutive row positions for `cudf_roaring_bitmap64_keep_mask_ex`.
///
/// Row `i` of the segment, for `i` in `[0, row_count)`, has position
/// `first_row + i`. A NULL `bitmap` keeps every row of the segment.
typedef struct cudf_roaring_bitmap64_row_segment_t {
  cudf_roaring_bitmap64_handle bitmap;
  uint64_t first_row;
  uint64_t row_count;
} cudf_roaring_bitmap64_row_segment_t;

/// Copy a serialized 64-bit roaring bitmap to the device.
///
/// `bytes[0..len)` must hold one bitmap in the portable 64-bit format: a
/// little-endian `uint64_t` bucket count, then for each bucket in ascending
/// order a `uint32_t` high key followed by a 32-bit portable roaring bitmap.
/// libcudf reads the bytes without bounds or format checks, so a malformed
/// buffer is undefined behavior; the shim only rejects `len < 8` and a parse
/// whose size differs from `len`, both with CUDF_ERROR_INVALID_ARGUMENT.
///
/// The bitmap allocates through the device's current resource, the device
/// memory domain adaptor, on `options->stream`: a query-domain member attached
/// to that stream is charged, and otherwise `options->mr` receives the bytes.
/// The host bytes are copied asynchronously and the stream is synchronized
/// before the call returns, so `bytes` may be released afterwards. The handle
/// retains the stream and memory resource; its device memory is released on
/// that stream by `cudf_roaring_bitmap64_destroy`.
///
/// `options` must name an explicit valid device and non-NULL stream/MR.
cudf_status_t cudf_roaring_bitmap64_create_ex(uint8_t const* bytes,
                                              size_t len,
                                              cudf_roaring_bitmap64_handle* out,
                                              cudf_exec_options_t const* options);

/// Return the serialized bitmap bytes held on the device. The bucket directory
/// libcudf allocates beside them, one small descriptor per bucket, is not
/// included.
cudf_status_t cudf_roaring_bitmap64_device_allocated_size(cudf_roaring_bitmap64_handle handle,
                                                          size_t* out);

/// Return the number of keys in the bitmap.
cudf_status_t cudf_roaring_bitmap64_cardinality(cudf_roaring_bitmap64_handle handle, uint64_t* out);

/// Destroy a bitmap under its creation device; its device memory is released
/// on the creation stream. Ownership is consumed on call; failure quarantines
/// the handle and must not be retried.
cudf_status_t cudf_roaring_bitmap64_destroy(cudf_roaring_bitmap64_handle handle);

/// Build a non-null BOOL8 keep mask over `segments[0..num_segments)`.
///
/// The output has the sum of the segments' `row_count` rows, in segment
/// order. Row `i` of segment `s` is true unless `s.bitmap` is non-NULL and
/// contains `s.first_row + i`. A total above the cudf row limit, or a segment
/// whose last position exceeds UINT64_MAX, fails with CUDF_ERROR_SIZE_OVERFLOW
/// before any allocation. A bitmap on a device other than `options->device`
/// fails with CUDF_ERROR_INVALID_ARGUMENT.
///
/// The output is allocated from `options->mr`. Each segment with a bitmap
/// also allocates a temporary UINT64 key column of `row_count` rows through
/// the device's current resource on `options->stream`; it is released on that
/// stream before the next segment's keys are allocated, so the transient
/// device memory is 8 bytes per row of the largest such segment plus the
/// output. The bitmaps must stay alive until the enqueued work completes.
///
/// `options` must name an explicit valid device and non-NULL stream/MR.
cudf_status_t cudf_roaring_bitmap64_keep_mask_ex(
  cudf_roaring_bitmap64_row_segment_t const* segments,
  size_t num_segments,
  cudf_column_handle* out,
  cudf_exec_options_t const* options);

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_ROARING_BITMAP_H
