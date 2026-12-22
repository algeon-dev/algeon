#ifndef CUDF_RUST_ROLLING_H
#define CUDF_RUST_ROLLING_H

#include "column.h"
#include "error.h"
#include "execution_context.h"
#include "groupby.h"
#include "table.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// Aggregate `values` over a row window around each row, within its group.
///
/// Rows of one group must be adjacent in `group_keys`; null keys are equal.
/// The window of row `i` holds the rows `[i + *start, i + *end]` of the group
/// of `i`, so a negative offset is a row before `i`. A null `start` or `end`
/// extends the window to the first or last row of the group. `*start` must not
/// exceed `*end`.
///
/// `kind` is CUDF_AGG_SUM, CUDF_AGG_MIN, CUDF_AGG_MAX or CUDF_AGG_COUNT_VALID.
/// Null values are skipped. A window with fewer than one row is null, and so is
/// a SUM, MIN or MAX without a non-null value.
///
/// A window bounded on at least one side aggregates its rows independently for
/// each output row, so the work grows with the window length. With both bounds
/// null each group is aggregated once.
///
/// `options` must name an explicit valid device and non-NULL stream/MR.
/// `options->mr` must outlive the returned column.
cudf_status_t cudf_grouped_rolling_window_ex(cudf_table_view_handle group_keys,
                                             cudf_column_view_handle values,
                                             int32_t const* start,
                                             int32_t const* end,
                                             cudf_aggregation_kind_t kind,
                                             cudf_column_handle* out,
                                             cudf_exec_options_t const* options);

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_ROLLING_H
