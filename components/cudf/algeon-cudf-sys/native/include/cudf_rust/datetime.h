#ifndef CUDF_RUST_DATETIME_H
#define CUDF_RUST_DATETIME_H

#include "column.h"
#include "error.h"
#include "execution_context.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Datetime components wrapped by cudf.
typedef enum {
  CUDF_DATETIME_COMPONENT_YEAR        = 0,
  CUDF_DATETIME_COMPONENT_MONTH       = 1,
  CUDF_DATETIME_COMPONENT_DAY         = 2,
  CUDF_DATETIME_COMPONENT_HOUR        = 3,
  CUDF_DATETIME_COMPONENT_MINUTE      = 4,
  CUDF_DATETIME_COMPONENT_SECOND      = 5,
  CUDF_DATETIME_COMPONENT_MILLISECOND = 6,
  CUDF_DATETIME_COMPONENT_MICROSECOND = 7,
} cudf_datetime_component_t;

/// Datetime floor frequencies. libcudf rounds to DAY and finer; the shim floors
/// to the calendar frequencies from the date fields.
typedef enum {
  CUDF_DATETIME_ROUNDING_DAY         = 0,
  CUDF_DATETIME_ROUNDING_HOUR        = 1,
  CUDF_DATETIME_ROUNDING_MINUTE      = 2,
  CUDF_DATETIME_ROUNDING_SECOND      = 3,
  CUDF_DATETIME_ROUNDING_MILLISECOND = 4,
  CUDF_DATETIME_ROUNDING_MICROSECOND = 5,
  CUDF_DATETIME_ROUNDING_NANOSECOND  = 6,
  /// ISO week, which starts on Monday.
  CUDF_DATETIME_ROUNDING_WEEK    = 7,
  CUDF_DATETIME_ROUNDING_MONTH   = 8,
  CUDF_DATETIME_ROUNDING_QUARTER = 9,
  CUDF_DATETIME_ROUNDING_YEAR    = 10,
} cudf_datetime_rounding_frequency_t;

/// Extract a datetime component as an INT16 column.
///
/// HOUR, MINUTE and SECOND are the time of day. MILLISECOND is the millisecond
/// part of the second and MICROSECOND is the microsecond part of the
/// millisecond, each 0 through 999. Time-of-day fields are non-negative for
/// instants before the epoch.
///
/// `options` must be non-NULL, name an explicit valid device, provide a
/// non-NULL stream, and provide a non-NULL memory resource. `options->mr` must
/// outlive the returned column.
cudf_status_t cudf_datetime_extract_component_ex(cudf_column_view_handle input,
                                                 cudf_datetime_component_t component,
                                                 cudf_column_handle* out,
                                                 cudf_exec_options_t const* options);

/// Floor datetimes to the requested frequency.
///
/// `options` must be non-NULL, name an explicit valid device, provide a
/// non-NULL stream, and provide a non-NULL memory resource. `options->mr` must
/// outlive the returned column.
cudf_status_t cudf_datetime_floor_ex(cudf_column_view_handle input,
                                     cudf_datetime_rounding_frequency_t frequency,
                                     cudf_column_handle* out,
                                     cudf_exec_options_t const* options);

/// Add calendrical months to a timestamp column.
///
/// `options` must be non-NULL, name an explicit valid device, provide a
/// non-NULL stream, and provide a non-NULL memory resource. `options->mr` must
/// outlive the returned column.
cudf_status_t cudf_datetime_add_calendrical_months_scalar_ex(cudf_column_view_handle input,
                                                             int32_t months,
                                                             cudf_column_handle* out,
                                                             cudf_exec_options_t const* options);

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_DATETIME_H
