#ifndef CUDF_RUST_LISTS_H
#define CUDF_RUST_LISTS_H

#include "column.h"
#include "error.h"
#include "execution_context.h"
#include "scalar.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Join the strings of each list into one string, with `separator` between
/// neighbors.
///
/// `input` is a LIST column of STRING and `separator` a valid STRING scalar.
/// Null strings add neither text nor a separator. A null list, an empty list
/// and a list of nulls give a null string. Fails with
/// `CUDF_ERROR_SIZE_OVERFLOW` when one joined string exceeds the largest INT32.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_lists_join_strings_ex(cudf_column_view_handle input,
                                         cudf_scalar_handle separator,
                                         cudf_column_handle* out,
                                         cudf_exec_options_t const* options);

/// Keep the elements of each list whose `mask` element is true, in order.
///
/// `mask` is a LIST column of BOOL8 with the list sizes of `input`; a null mask
/// element drops its element. A list that keeps no element becomes null.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_lists_retain_ex(cudf_column_view_handle input,
                                   cudf_column_view_handle mask,
                                   cudf_column_handle* out,
                                   cudf_exec_options_t const* options);

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_LISTS_H
