#ifndef CUDF_RUST_RESHAPE_H
#define CUDF_RUST_RESHAPE_H

#include "column.h"
#include "error.h"
#include "execution_context.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Interleave equal-length columns into one row-major column.
///
/// `options` must be non-NULL and carry an explicit device, stream, and memory
/// resource. `options->mr` must outlive the returned column.
cudf_status_t cudf_interleave_columns_ex(cudf_column_view_handle const* columns,
                                         int32_t num_columns,
                                         cudf_exec_options_t const* options,
                                         cudf_column_handle* out);

/// Copy a flat, non-null FLOAT32, FLOAT64, INT8, or UINT8 column into a dense matrix order.
///
/// The input holds `rows * columns` row-major values. `column_major`
/// selects whether the returned flat column keeps that row-major order (`0`)
/// or rearranges it into contiguous column-major order (`1`). All work uses
/// the explicit stream and memory resource carried by `options`.
cudf_status_t cudf_pack_flat_matrix_ex(cudf_column_view_handle input,
                                               int32_t rows,
                                               int32_t columns,
                                               int32_t column_major,
                                               cudf_exec_options_t const* options,
                                               cudf_column_handle* out);

/// Copy a borrowed device-resident numeric span into a dense matrix order.
///
/// `input` points at `rows * columns` row-major values of `element` on the
/// CUDA device selected by `options`. The caller retains the source allocation
/// and must keep it alive until work enqueued on `options->stream` completes.
/// The returned column performs exactly one output allocation and one payload
/// copy/reorder on the explicit stream and memory resource.
cudf_status_t cudf_pack_borrowed_matrix_ex(void const* input,
                                           int32_t element,
                                           int32_t rows,
                                           int32_t columns,
                                           int32_t column_major,
                                           cudf_exec_options_t const* options,
                                           cudf_column_handle* out);

/// Pack equal-length numeric columns into one row-major FLOAT32 or FLOAT64
/// matrix, writing NaN for each null.
///
/// Each column converts to `element` while it is written into the output, so
/// the inputs can have different types and the returned column is the only
/// allocation. All work uses the explicit stream and memory resource carried
/// by `options`.
cudf_status_t cudf_pack_columns_nulls_as_nan_ex(cudf_column_view_handle const* columns,
                                                int32_t num_columns,
                                                int32_t element,
                                                cudf_exec_options_t const* options,
                                                cudf_column_handle* out);

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_RESHAPE_H
