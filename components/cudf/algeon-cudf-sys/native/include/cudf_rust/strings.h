#ifndef CUDF_RUST_STRINGS_H
#define CUDF_RUST_STRINGS_H

#include "column.h"
#include "error.h"
#include "execution_context.h"
#include "scalar.h"
#include "types.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Strip side type matching cudf::strings::side_type.
typedef enum {
  CUDF_STRIP_LEFT  = 0,
  CUDF_STRIP_RIGHT = 1,
  CUDF_STRIP_BOTH  = 2,
} cudf_strip_side_t;

/// Convert string column to lowercase.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_to_lower_ex(cudf_column_view_handle input,
                                       cudf_column_handle* out,
                                       cudf_exec_options_t const* options);

/// Convert string column to uppercase.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_to_upper_ex(cudf_column_view_handle input,
                                       cudf_column_handle* out,
                                       cudf_exec_options_t const* options);

/// Element-wise literal substring containment.
/// Returns BOOL8 column.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_contains_ex(cudf_column_view_handle input,
                                       cudf_scalar_handle target,
                                       cudf_column_handle* out,
                                       cudf_exec_options_t const* options);

/// Element-wise starts-with.
/// Returns BOOL8 column.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_starts_with_ex(cudf_column_view_handle input,
                                          cudf_scalar_handle target,
                                          cudf_column_handle* out,
                                          cudf_exec_options_t const* options);

/// Element-wise ends-with.
/// Returns BOOL8 column.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_ends_with_ex(cudf_column_view_handle input,
                                        cudf_scalar_handle target,
                                        cudf_column_handle* out,
                                        cudf_exec_options_t const* options);

/// Element-wise SQL LIKE pattern match.
/// Returns BOOL8 column.
///
/// `pattern` and `escape_character` are borrowed host byte ranges. Null
/// pointers are accepted only when the corresponding length is zero. The
/// escape range must be empty or contain exactly one byte.
/// On success, synchronizes the selected stream before returning so borrowed
/// `pattern` and `escape_character` host memory is no longer in use.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_like_ex(cudf_column_view_handle input,
                                   char const* pattern,
                                   int32_t pattern_len,
                                   char const* escape_character,
                                   int32_t escape_character_len,
                                   cudf_column_handle* out,
                                   cudf_exec_options_t const* options);

/// Element-wise regex replacement with back-reference templates. Returns STRING column.
///
/// `pattern` and `replacement` are borrowed host byte ranges. Null pointers are
/// accepted only when the corresponding length is zero.
/// On success, synchronizes the selected stream before returning so borrowed
/// `pattern` and `replacement` host memory is no longer in use.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_replace_with_backrefs_ex(cudf_column_view_handle input,
                                                    char const* pattern,
                                                    int32_t pattern_len,
                                                    char const* replacement,
                                                    int32_t replacement_len,
                                                    cudf_column_handle* out,
                                                    cudf_exec_options_t const* options);

/// Exact retained-output / temporary-workspace preflight for
/// `cudf_strings_replace_with_backrefs_ex`.
///
/// Runs the libcudf size-pass for replace-with-backrefs and returns:
/// - `retained_output_bytes`: exact device allocation of the final strings
/// column
/// - `temporary_workspace_bytes`: conservative temporary-workspace upper bound
///   based on actual sizing allocations and execute allocation extents
/// - `reservation_required_bytes`: hard aligned-live-byte reservation bound,
///   using each allocation's actual RMM alignment
///
/// `retained_output_bytes + temporary_workspace_bytes` remains a requested-byte
/// fact. Use `reservation_required_bytes` directly for bounded admission.
/// On success, synchronizes the selected stream so borrowed host pattern and
/// replacement memory is no longer in use. `options` must name an explicit
/// valid device and non-NULL stream/MR.
cudf_status_t cudf_strings_replace_with_backrefs_output_size_ex(cudf_column_view_handle input,
                                                                char const* pattern,
                                                                int32_t pattern_len,
                                                                char const* replacement,
                                                                int32_t replacement_len,
                                                                size_t* retained_output_bytes,
                                                                size_t* temporary_workspace_bytes,
                                                                size_t* reservation_required_bytes,
                                                                cudf_exec_options_t const* options);

/// Opaque prepared replace-with-backrefs handle.
///
/// Owns compiled regex device program, replacement/backref device state, and
/// the completed size-pass offsets. The input column view is borrowed and must
/// outlive the handle through execute. Every device allocation uses the
/// explicit execution memory resource from prepare options.
typedef struct cudf_prepared_replace_with_backrefs_handle_state*
  cudf_prepared_replace_with_backrefs_handle;

/// Prepare reusable replace-with-backrefs state after one size pass.
///
/// Requested-byte facts and the reservation bound are distinct:
/// - retained_output_bytes: final strings column (offsets+chars+nullmask)
/// - retained_state_bytes: exact prepared handle allocation after size pass
/// - peak_execute_workspace_bytes: conservative additional non-output workspace
///   bound based on actual allocation extents
/// - execute_reservation_required_bytes: hard aligned-live-byte reservation
///   bound for execute after this handle has already been prepared
///
/// On success, synchronizes the selected stream so borrowed host pattern and
/// replacement memory is no longer in use. `options` must name an explicit
/// valid device and non-NULL stream/MR. `options->mr` must outlive the handle.
cudf_status_t cudf_strings_prepare_replace_with_backrefs_ex(
  cudf_column_view_handle input,
  char const* pattern,
  int32_t pattern_len,
  char const* replacement,
  int32_t replacement_len,
  cudf_prepared_replace_with_backrefs_handle* out,
  cudf_exec_options_t const* options);

/// Read exact output-size / retained-state facts from a prepared handle.
cudf_status_t cudf_strings_prepared_replace_with_backrefs_output_size_facts(
  cudf_prepared_replace_with_backrefs_handle handle,
  size_t* retained_output_bytes,
  size_t* retained_state_bytes,
  size_t* peak_execute_workspace_bytes,
  size_t* execute_reservation_required_bytes);

/// Consume prepared replace state and run only the write pass.
///
/// Ownership of `handle` is consumed on call. Must not re-run the size kernel.
/// Input and stream must be identical to those supplied to prepare.
/// On success, synchronizes the selected stream. `options` must name an
/// explicit valid device and non-NULL stream/MR. `options->mr` must outlive the
/// returned column.
cudf_status_t cudf_strings_execute_replace_with_backrefs_ex(
  cudf_column_view_handle input,
  cudf_prepared_replace_with_backrefs_handle handle,
  cudf_column_handle* out,
  cudf_exec_options_t const* options);

/// Destroy an unused prepared replace handle. Ownership is consumed on call;
/// success means cleanup completed and failure means the handle is quarantined.
cudf_status_t cudf_strings_prepared_replace_with_backrefs_destroy(
  cudf_prepared_replace_with_backrefs_handle handle);

/// Slice each string.
/// Slices by character positions `[start, stop)` and `step`.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_slice_ex(cudf_column_view_handle input,
                                    int32_t start,
                                    int32_t start_valid,
                                    int32_t stop,
                                    int32_t stop_valid,
                                    int32_t step,
                                    cudf_column_handle* out,
                                    cudf_exec_options_t const* options);

/// Row-wise concatenate string columns.
/// Uses an empty separator. Null inputs are replaced with empty strings.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_concatenate_ex(cudf_column_view_handle const* columns,
                                          int32_t num_columns,
                                          cudf_column_handle* out,
                                          cudf_exec_options_t const* options);

/// Strip characters from one or both sides of each string.
/// `to_strip` is a scalar string of characters to strip. If null scalar,
/// strips whitespace.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_strip_ex(cudf_column_view_handle input,
                                    cudf_strip_side_t side,
                                    cudf_scalar_handle to_strip,
                                    cudf_column_handle* out,
                                    cudf_exec_options_t const* options);

/// Character count.
/// Counts characters in each string and returns an INT32 column. Byte counts
/// come from `cudf_strings_count_bytes_ex`.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_count_characters_ex(cudf_column_view_handle input,
                                               cudf_column_handle* out,
                                               cudf_exec_options_t const* options);

/// Byte count.
/// Returns INT32 column.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_count_bytes_ex(cudf_column_view_handle input,
                                          cudf_column_handle* out,
                                          cudf_exec_options_t const* options);

/// Try-cast strings to integers.
///
/// Converts a string column to integers with SQL `TRY_CAST` semantics: each
/// element that does not parse as an integer that fits `output_type` produces
/// a null row and does not raise an error. Null inputs propagate as null outputs.
///
/// `output_type` must be an integral data type. Builds on
/// `cudf::strings::is_integer(input, output_type)` to detect rows that parse
/// cleanly and fit the target type, `cudf::strings::to_integers(input,
/// output_type)` for the converted values, and `cudf::copy_if_else` to mask
/// rejected rows to null.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_try_to_integers_ex(cudf_column_view_handle input,
                                              cudf_data_type_handle output_type,
                                              cudf_column_handle* out,
                                              cudf_exec_options_t const* options);

/// Formats an integer column as decimal strings.
///
/// `input` must be a non-boolean integral column. Each valid row becomes its
/// plain base-10 text with a leading `-` for negative values and no padding;
/// null rows stay null. Wraps `cudf::strings::from_integers`.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_from_integers_ex(cudf_column_view_handle input,
                                            cudf_column_handle* out,
                                            cudf_exec_options_t const* options);

/// Element-wise regex search. Returns a BOOL8 column that is true where the
/// pattern matches anywhere in the string.
///
/// `pattern` is a borrowed host byte range in libcudf's regex syntax, compiled
/// without flags. A null pointer is accepted only when `pattern_len` is zero.
/// On success, synchronizes the selected stream before returning so borrowed
/// `pattern` host memory is no longer in use.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_contains_re_ex(cudf_column_view_handle input,
                                          char const* pattern,
                                          int32_t pattern_len,
                                          cudf_column_handle* out,
                                          cudf_exec_options_t const* options);

/// Replaces every occurrence of a literal substring. Returns STRING column.
/// `target` and `replacement` are string scalars, and `target` must not be
/// empty.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_replace_ex(cudf_column_view_handle input,
                                      cudf_scalar_handle target,
                                      cudf_scalar_handle replacement,
                                      cudf_column_handle* out,
                                      cudf_exec_options_t const* options);

/// Splits each string on a literal delimiter and returns the field at the
/// zero-based `index`, or an empty string where the string has fewer fields.
/// Null rows stay null. `delimiter` must not be empty and `index` must not be
/// negative.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_split_part_ex(cudf_column_view_handle input,
                                         cudf_scalar_handle delimiter,
                                         int32_t index,
                                         cudf_column_handle* out,
                                         cudf_exec_options_t const* options);

/// Zero-based character position of the first occurrence of `target`, or -1.
/// Returns INT32 column.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_find_ex(cudf_column_view_handle input,
                                   cudf_scalar_handle target,
                                   cudf_column_handle* out,
                                   cudf_exec_options_t const* options);

/// Parses dates or timestamps with the grammar of Arrow's string casts.
///
/// `output_type` is a timestamp type; TIMESTAMP_DAYS reads a date. A UTC offset
/// is applied, and a zone name other than UTC or GMT does not parse. Null rows
/// stay null. When a valid row does not parse or its value does not fit
/// `output_type`, returns no column and writes the first such row to
/// `out_invalid_row`, which is -1 otherwise.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_to_temporal_ex(cudf_column_view_handle input,
                                          cudf_data_type_handle output_type,
                                          cudf_column_handle* out,
                                          int32_t* out_invalid_row,
                                          cudf_exec_options_t const* options);

/// Formats a timestamp column as Arrow's string casts do: `YYYY-MM-DD` for
/// TIMESTAMP_DAYS, and `YYYY-MM-DDTHH:MM:SS` with three, six or nine fraction
/// digits when the fraction is not zero for the other types. A year outside 0
/// to 9999 carries its sign. Null rows stay null. When a valid row is outside
/// the years -262143 to 262142, returns no column and writes the first such row
/// to `out_invalid_row`, which is -1 otherwise.
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_strings_from_temporal_ex(cudf_column_view_handle input,
                                            cudf_column_handle* out,
                                            int32_t* out_invalid_row,
                                            cudf_exec_options_t const* options);

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_STRINGS_H
