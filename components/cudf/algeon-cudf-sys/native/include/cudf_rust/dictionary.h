#ifndef CUDF_RUST_DICTIONARY_H
#define CUDF_RUST_DICTIONARY_H

#include "column.h"
#include "error.h"
#include "execution_context.h"
#include "types.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Encode a column into a dictionary column.
///
/// The result is an owning column of type DICTIONARY32 whose children are:
///   - child 0: indices column (type `indices_type_id`, default INT32)
///   - child 1: keys column (unique, sorted values from the input)
///
/// For example, encoding [429, 111, 213, 111, 213, 429, 213] yields keys
/// [111, 213, 429] and indices [2, 0, 1, 0, 1, 2, 1].
///
/// The caller must free the result with `cudf_column_destroy`.
///
/// `options` must be non-NULL, name an explicit valid device, provide a
/// non-NULL stream, and provide a non-NULL memory resource. `options->mr` must
/// outlive the returned column.
cudf_status_t cudf_dictionary_encode_ex(cudf_column_view_handle input,
                                        cudf_type_id_t indices_type_id,
                                        cudf_column_handle* out,
                                        cudf_exec_options_t const* options);

/// Get the keys column view from a dictionary column.
///
/// The input must be a DICTIONARY32 column. The returned view borrows from
/// the input and must not outlive it. Free with `cudf_column_view_destroy`.
cudf_status_t cudf_dictionary_keys(cudf_column_view_handle dict_column,
                                   cudf_column_view_handle* out);

/// Get the indices column view from a dictionary column.
///
/// The input must be a DICTIONARY32 column. The returned view borrows from
/// the input and must not outlive it. Free with `cudf_column_view_destroy`.
cudf_status_t cudf_dictionary_indices(cudf_column_view_handle dict_column,
                                      cudf_column_view_handle* out);

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_DICTIONARY_H
