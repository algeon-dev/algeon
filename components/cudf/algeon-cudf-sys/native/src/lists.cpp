#include "cudf_rust/lists.h"

#include "execution_context_internal.hpp"
#include "handle_provenance.hpp"
#include "owning_handle_fwd.hpp"
#include "scalar_handle.hpp"
#include "shim_common.h"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/count_elements.hpp>
#include <cudf/lists/explode.hpp>
#include <cudf/lists/extract.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/lists/stream_compaction.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/combine.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
constexpr int64_t max_string_bytes = std::numeric_limits<cudf::size_type>::max();

// `cudf::strings::join_list_elements` adds the bytes of one output string in a
// size_type and does not check it, so a longer string must be refused first.
void require_joined_strings_fit(cudf::lists_column_view const& lists,
                                cudf::string_scalar const& separator,
                                cudf_exec_context const& exec)
{
  cudf::strings_column_view const strings{lists.child()};
  int64_t const separator_bytes = separator.size();
  int64_t const upper_bound =
    strings.chars_size(exec.stream) + separator_bytes * static_cast<int64_t>(strings.size());
  if (upper_bound <= max_string_bytes) { return; }

  auto const int64    = cudf::data_type{cudf::type_id::INT64};
  auto const mrs      = exec_mrs(exec);
  auto const elements = cudf::strings::count_bytes(strings, exec.stream, mrs);
  cudf::numeric_scalar<int64_t> const separator_size{separator_bytes, true, exec.stream, mrs};
  auto const terminated = cudf::binary_operation(
    elements->view(), separator_size, cudf::binary_operator::ADD, int64, exec.stream, mrs);
  cudf::device_span<cudf::size_type const> const offsets{lists.offsets_begin(),
                                                         static_cast<std::size_t>(lists.size()) + 1};
  auto const joined =
    cudf::segmented_reduce(terminated->view(),
                           offsets,
                           *cudf::make_sum_aggregation<cudf::segmented_reduce_aggregation>(),
                           int64,
                           cudf::null_policy::EXCLUDE,
                           exec.stream,
                           mrs);
  auto const longest = cudf::reduce(joined->view(),
                                    *cudf::make_max_aggregation<cudf::reduce_aggregation>(),
                                    int64,
                                    exec.stream,
                                    mrs);
  auto const& bytes  = static_cast<cudf::numeric_scalar<int64_t> const&>(*longest);
  // Each sum counts one separator per string, and the last string has none.
  if (bytes.is_valid(exec.stream) &&
      bytes.value(exec.stream) - separator_bytes > max_string_bytes) {
    throw std::overflow_error{"a joined string exceeds the largest INT32 byte length"};
  }
}

// A list column whose null rows own no elements. libcudf makes only such
// columns, but an Arrow import keeps the elements that a producer left under a
// null row, and explode reads elements through the offsets.
class sanitized_lists {
 public:
  sanitized_lists(cudf::column_view const& input, cudf_exec_context const& exec) : view_{input}
  {
    if (input.has_nulls() && cudf::has_nonempty_nulls(input, exec.stream)) {
      purged_ = cudf::purge_nonempty_nulls(input, exec.stream, exec_mrs(exec));
      view_   = purged_->view();
    }
  }

  [[nodiscard]] cudf::column_view const& view() const { return view_; }

 private:
  std::unique_ptr<cudf::column> purged_{};
  cudf::column_view view_;
};

// `cudf::explode_outer` adds one row per null or empty list to the element
// count in a size_type and does not check the sum.
void require_outer_rows_fit(cudf::lists_column_view const& lists, cudf_exec_context const& exec)
{
  constexpr int64_t max_rows = std::numeric_limits<cudf::size_type>::max();
  int64_t const elements     = lists.get_sliced_child(exec.stream).size();
  if (elements + lists.size() <= max_rows) { return; }

  auto const mrs   = exec_mrs(exec);
  auto const sizes = cudf::lists::count_elements(lists, exec.stream, mrs);
  cudf::numeric_scalar<cudf::size_type> const zero{0, true, exec.stream, mrs};
  auto const occupied      = cudf::binary_operation(sizes->view(),
                                               zero,
                                               cudf::binary_operator::GREATER,
                                               cudf::data_type{cudf::type_id::BOOL8},
                                               exec.stream,
                                               mrs);
  auto const occupied_rows = cudf::reduce(occupied->view(),
                                          *cudf::make_sum_aggregation<cudf::reduce_aggregation>(),
                                          cudf::data_type{cudf::type_id::INT64},
                                          exec.stream,
                                          mrs);
  auto const& occupied_sum = static_cast<cudf::numeric_scalar<int64_t> const&>(*occupied_rows);
  // The sum is null when every list is null, and then no list has elements.
  int64_t const added_rows =
    lists.size() - (occupied_sum.is_valid(exec.stream) ? occupied_sum.value(exec.stream) : 0);
  if (elements + added_rows > max_rows) {
    throw std::overflow_error{"the exploded table exceeds the largest INT32 row count"};
  }
}
}  // namespace

extern "C" {
cudf_status_t cudf_lists_join_strings_ex(cudf_column_view_handle input,
                                         cudf_scalar_handle separator,
                                         cudf_column_handle* out,
                                         cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(input, "input is null");
  CUDF_RUST_NULL_CHECK(separator, "separator is null");
  CUDF_RUST_TRY
  {
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    auto const& scalar = cudf_scalar_from_handle(separator);
    if (scalar.type().id() != cudf::type_id::STRING) {
      set_error("separator is not a string scalar");
      return CUDF_ERROR_TYPE;
    }
    auto const& separator_string = static_cast<cudf::string_scalar const&>(scalar);
    cudf::lists_column_view const lists{*reinterpret_cast<cudf::column_view*>(input)};
    if (lists.child().type().id() != cudf::type_id::STRING) {
      set_error("input is not a list of strings");
      return CUDF_ERROR_TYPE;
    }
    {
      if (lists.size() > 0) { require_joined_strings_fit(lists, separator_string, *exec); }
      cudf::string_scalar const null_replacement{"", true, exec->stream, exec_mrs(*exec)};
      auto result = cudf::strings::join_list_elements(lists,
                                                      separator_string,
                                                      null_replacement,
                                                      cudf::strings::separator_on_nulls::NO,
                                                      cudf::strings::output_if_empty_list::NULL_ELEMENT,
                                                      exec->stream,
                                                      exec_mrs(*exec));
      *out = cudf_release_column_handle(std::move(result), cudf_capture_exec_provenance(*exec));
    }
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}

cudf_status_t cudf_lists_retain_ex(cudf_column_view_handle input,
                                   cudf_column_view_handle mask,
                                   cudf_column_handle* out,
                                   cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(input, "input is null");
  CUDF_RUST_NULL_CHECK(mask, "mask is null");
  CUDF_RUST_TRY
  {
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    {
      cudf::lists_column_view const lists{*reinterpret_cast<cudf::column_view*>(input)};
      cudf::lists_column_view const masks{*reinterpret_cast<cudf::column_view*>(mask)};
      auto const mrs = exec_mrs(*exec);
      auto result    = cudf::lists::apply_retention_mask(lists, masks, exec->stream, mrs);
      if (result->size() > 0) {
        // The size of a null list is null, and `bools_to_mask` clears the bits
        // of nulls, so null lists stay null.
        auto const sizes =
          cudf::lists::count_elements(cudf::lists_column_view{result->view()}, exec->stream, mrs);
        cudf::numeric_scalar<cudf::size_type> const zero{0, true, exec->stream, mrs};
        auto const kept = cudf::binary_operation(sizes->view(),
                                                 zero,
                                                 cudf::binary_operator::GREATER,
                                                 cudf::data_type{cudf::type_id::BOOL8},
                                                 exec->stream,
                                                 mrs);
        auto [validity, null_count] = cudf::bools_to_mask(kept->view(), exec->stream, mrs);
        if (null_count > 0) { result->set_null_mask(std::move(*validity), null_count); }
      }
      *out = cudf_release_column_handle(std::move(result), cudf_capture_exec_provenance(*exec));
    }
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}

cudf_status_t cudf_lists_extract_element_ex(cudf_column_view_handle input,
                                            int32_t index,
                                            cudf_column_handle* out,
                                            cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(input, "input is null");
  CUDF_RUST_TRY
  {
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    {
      cudf::lists_column_view const lists{*reinterpret_cast<cudf::column_view*>(input)};
      // The bounds check of `extract_list_element` negates a negative index,
      // which overflows for the smallest INT32. No list has an element there
      // or at the largest INT32.
      constexpr auto smallest = std::numeric_limits<int32_t>::min();
      constexpr auto largest  = std::numeric_limits<int32_t>::max();
      auto result             = cudf::lists::extract_list_element(
        lists, index == smallest ? largest : index, exec->stream, exec_mrs(*exec));
      *out = cudf_release_column_handle(std::move(result), cudf_capture_exec_provenance(*exec));
    }
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}

cudf_status_t cudf_lists_count_elements_ex(cudf_column_view_handle input,
                                           cudf_column_handle* out,
                                           cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(input, "input is null");
  CUDF_RUST_TRY
  {
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    {
      cudf::lists_column_view const lists{*reinterpret_cast<cudf::column_view*>(input)};
      auto result = cudf::lists::count_elements(lists, exec->stream, exec_mrs(*exec));
      *out = cudf_release_column_handle(std::move(result), cudf_capture_exec_provenance(*exec));
    }
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}

cudf_status_t cudf_lists_explode_ex(cudf_table_view_handle input,
                                    int32_t column,
                                    int32_t row_offset,
                                    int32_t row_count,
                                    cudf_explode_empty_list_t empty_list,
                                    cudf_table_handle* out,
                                    cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(input, "input is null");
  bool outer = false;
  switch (empty_list) {
    case CUDF_EXPLODE_EMPTY_LIST_NO_ROW: break;
    case CUDF_EXPLODE_EMPTY_LIST_NULL_ROW: outer = true; break;
    default: set_error("invalid empty_list option"); return CUDF_ERROR_INVALID_OPERATION;
  }
  CUDF_RUST_TRY
  {
    auto const& table = *reinterpret_cast<cudf::table_view*>(input);
    if (column < 0 || column >= table.num_columns()) {
      set_error("column index out of bounds");
      return CUDF_ERROR_INVALID_OPERATION;
    }
    if (row_offset < 0 || row_count < 0 || row_offset > table.num_rows() - row_count) {
      set_error("row range out of bounds");
      return CUDF_ERROR_INVALID_OPERATION;
    }
    if (table.column(column).type().id() != cudf::type_id::LIST) {
      set_error("column is not a list");
      return CUDF_ERROR_TYPE;
    }
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    {
      auto const rows =
        cudf::slice(table, {row_offset, row_offset + row_count}, exec->stream).front();
      sanitized_lists const lists{rows.column(column), *exec};
      std::vector<cudf::column_view> columns{rows.begin(), rows.end()};
      columns[column] = lists.view();
      cudf::table_view const source{columns};
      if (outer && row_count > 0) {
        require_outer_rows_fit(cudf::lists_column_view{lists.view()}, *exec);
      }
      auto result = outer ? cudf::explode_outer(source, column, exec->stream, exec_mrs(*exec))
                          : cudf::explode(source, column, exec->stream, exec_mrs(*exec));
      *out        = cudf_release_table_handle(std::move(result), cudf_capture_exec_provenance(*exec));
    }
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}
}  // extern "C"
