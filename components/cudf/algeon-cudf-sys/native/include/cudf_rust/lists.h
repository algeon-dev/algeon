#ifndef CUDF_RUST_LISTS_H
#define CUDF_RUST_LISTS_H

#include "column.h"
#include "error.h"
#include "execution_context.h"
#include "scalar.h"
#include "table.h"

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

/// Take the element at `index` of each list.
///
/// `index` counts from 0, or from the end of the list when it is negative. A
/// null list, and a list without an element at `index`, give null. The output
/// has the element type of `input`.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_lists_extract_element_ex(cudf_column_view_handle input,
                                            int32_t index,
                                            cudf_column_handle* out,
                                            cudf_exec_options_t const* options);

/// Count the elements of each list, null elements included, as INT32.
///
/// An empty list gives 0 and a null list gives null.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_lists_count_elements_ex(cudf_column_view_handle input,
                                           cudf_column_handle* out,
                                           cudf_exec_options_t const* options);

/// Rows that a null or empty list gives when its table is exploded.
typedef enum {
  CUDF_EXPLODE_EMPTY_LIST_NO_ROW   = 0,
  CUDF_EXPLODE_EMPTY_LIST_NULL_ROW = 1,
} cudf_explode_empty_list_t;

/// Give one output row per list element of the input rows
/// `[row_offset, row_offset + row_count)`.
///
/// `column` is the index of a LIST column. The output keeps the column
/// positions of `input`: the elements replace the list, and every other column
/// repeats its value for each element. Rows of one list are adjacent and in
/// element order, and lists keep their input order. Fails with
/// `CUDF_ERROR_SIZE_OVERFLOW` when the output exceeds the largest INT32 row
/// count, and when a repeated column exceeds the size limit of its type.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned table.
cudf_status_t cudf_lists_explode_ex(cudf_table_view_handle input,
                                    int32_t column,
                                    int32_t row_offset,
                                    int32_t row_count,
                                    cudf_explode_empty_list_t empty_list,
                                    cudf_table_handle* out,
                                    cudf_exec_options_t const* options);

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_LISTS_H
