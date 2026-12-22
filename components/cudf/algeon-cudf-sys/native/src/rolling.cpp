#include "cudf_rust/rolling.h"

#include "execution_context_internal.hpp"
#include "shim_common.h"

#include <cudf/aggregation.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/rolling.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <limits>
#include <memory>

namespace {
std::unique_ptr<cudf::rolling_aggregation> make_rolling_aggregation(cudf_aggregation_kind_t kind)
{
  switch (kind) {
    case CUDF_AGG_SUM: return cudf::make_sum_aggregation<cudf::rolling_aggregation>();
    case CUDF_AGG_MIN: return cudf::make_min_aggregation<cudf::rolling_aggregation>();
    case CUDF_AGG_MAX: return cudf::make_max_aggregation<cudf::rolling_aggregation>();
    case CUDF_AGG_COUNT_VALID:
      return cudf::make_count_aggregation<cudf::rolling_aggregation>(cudf::null_policy::EXCLUDE);
    default: return nullptr;
  }
}
}  // namespace

extern "C" {
cudf_status_t cudf_grouped_rolling_window_ex(cudf_table_view_handle group_keys,
                                             cudf_column_view_handle values,
                                             int32_t const* start,
                                             int32_t const* end,
                                             cudf_aggregation_kind_t kind,
                                             cudf_column_handle* out,
                                             cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(group_keys, "group_keys is null");
  CUDF_RUST_NULL_CHECK(values, "values is null");
  // libcudf counts the current row as preceding, so its preceding bound is
  // `1 - start`, which must stay in range.
  if (start != nullptr && *start <= std::numeric_limits<int32_t>::min() + 1) {
    set_error("window start is out of range");
    return CUDF_ERROR_INVALID_OPERATION;
  }
  if (start != nullptr && end != nullptr && *start > *end) {
    set_error("window start must not exceed window end");
    return CUDF_ERROR_INVALID_OPERATION;
  }
  CUDF_RUST_TRY
  {
    auto const aggregation = make_rolling_aggregation(kind);
    if (aggregation == nullptr) {
      set_error("unknown rolling aggregation kind");
      return CUDF_ERROR_INVALID_OPERATION;
    }
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    auto const preceding = start == nullptr ? cudf::window_bounds::unbounded()
                                            : cudf::window_bounds::get(1 - *start);
    auto const following =
      end == nullptr ? cudf::window_bounds::unbounded() : cudf::window_bounds::get(*end);
    auto result = cudf::grouped_rolling_window(*reinterpret_cast<cudf::table_view*>(group_keys),
                                               *reinterpret_cast<cudf::column_view*>(values),
                                               preceding,
                                               following,
                                               1,
                                               *aggregation,
                                               exec->stream,
                                               exec_mrs(*exec));
    *out = cudf_release_column_handle(std::move(result), cudf_capture_exec_provenance(*exec));
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}
}  // extern "C"
