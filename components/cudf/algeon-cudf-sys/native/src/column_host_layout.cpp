#include "cudf_rust/column.h"

#include "execution_context_internal.hpp"
#include "handle_provenance.hpp"
#include "owning_handle.hpp"
#include "shim_common.h"

#include <cudf/column/column.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/buffer>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
std::size_t checked_layout_add(std::size_t left, std::size_t right)
{
  CUDF_EXPECTS(right <= std::numeric_limits<std::size_t>::max() - left,
               "host layout byte count overflows size_t",
               std::overflow_error);
  return left + right;
}

/// Walks the layout's host bytes across the segment list in order.
class host_segment_cursor {
 public:
  host_segment_cursor(cudf_host_span_t const* segments, std::size_t num_segments)
    : _segments{segments}, _num_segments{num_segments}
  {
  }

  /// Calls `copy(host, buffer_offset, bytes)` for each piece of the next
  /// `total` layout bytes, one piece per segment it touches.
  template <typename Copy>
  void advance(std::size_t total, Copy&& copy)
  {
    std::size_t done = 0;
    while (done < total) {
      while (_index < _num_segments && _offset == _segments[_index].bytes) {
        ++_index;
        _offset = 0;
      }
      CUDF_EXPECTS(_index < _num_segments,
                   "host segments are smaller than the host layout",
                   std::invalid_argument);
      auto const piece = std::min(total - done, _segments[_index].bytes - _offset);
      copy(static_cast<char*>(_segments[_index].data) + _offset, done, piece);
      _offset += piece;
      done += piece;
    }
  }

 private:
  cudf_host_span_t const* _segments;
  std::size_t _num_segments;
  std::size_t _index  = 0;
  std::size_t _offset = 0;
};

cudf_status_t validate_segments(cudf_host_span_t const* segments, std::size_t num_segments)
{
  if (num_segments > 0) { CUDF_RUST_NULL_CHECK(segments, "segments is null"); }
  for (std::size_t index = 0; index < num_segments; ++index) {
    if (segments[index].bytes > 0 && segments[index].data == nullptr) {
      set_error(CUDF_ERROR_NULL, "host segment with bytes has a null address");
      return CUDF_ERROR_NULL;
    }
  }
  return CUDF_SUCCESS;
}

void validate_host_node(cudf_column_host_node_t const& node)
{
  auto const type_id = static_cast<int32_t>(node.type_id);
  CUDF_EXPECTS(type_id >= 0 && type_id < static_cast<int32_t>(cudf::type_id::NUM_TYPE_IDS),
               "host layout node has an unknown type id",
               std::invalid_argument);
  CUDF_EXPECTS(node.size >= 0 && node.num_children >= 0,
               "host layout node has a negative size or child count",
               std::invalid_argument);
  CUDF_EXPECTS(node.null_count >= 0 && node.null_count <= node.size,
               "host layout node null count is outside [0, size]",
               std::invalid_argument);
  CUDF_EXPECTS(node.null_mask_bytes % sizeof(cudf::bitmask_type) == 0,
               "host layout null mask is not a whole number of bitmask words",
               std::invalid_argument);
  CUDF_EXPECTS(node.null_count == 0 || node.null_mask_bytes > 0,
               "host layout node has nulls but no null mask",
               std::invalid_argument);
}

struct device_destination {
  void* data;
  std::size_t bytes;
};

/// Allocates the column of the subtree at `nodes[cursor]` without copying, and
/// appends its buffers to `destinations` in layout order.
std::unique_ptr<cudf::column> allocate_host_layout_column(
  cudf_column_host_node_t const* nodes,
  std::size_t num_nodes,
  std::size_t& cursor,
  cudf_exec_context const& exec,
  std::vector<device_destination>& destinations)
{
  CUDF_EXPECTS(cursor < num_nodes,
               "host layout ends inside a column subtree",
               std::invalid_argument);
  auto const& node = nodes[cursor++];
  validate_host_node(node);
  auto const id    = to_cudf_type_id(node.type_id);
  auto const dtype = cudf::is_fixed_point(cudf::data_type{id}) ? cudf::data_type{id, node.scale}
                                                               : cudf::data_type{id};

  rmm::device_buffer data(node.data_bytes, exec.stream, *exec.mr);
  auto null_mask = cuda::device_buffer<cudf::bitmask_type>(
    exec.stream, *exec.mr, node.null_mask_bytes / sizeof(cudf::bitmask_type), cuda::no_init);
  if (node.data_bytes > 0) { destinations.push_back({data.data(), node.data_bytes}); }
  if (node.null_mask_bytes > 0) {
    destinations.push_back({null_mask.data(), node.null_mask_bytes});
  }

  std::vector<std::unique_ptr<cudf::column>> children;
  children.reserve(static_cast<std::size_t>(node.num_children));
  for (int32_t child = 0; child < node.num_children; ++child) {
    children.push_back(allocate_host_layout_column(nodes, num_nodes, cursor, exec, destinations));
  }
  return std::make_unique<cudf::column>(
    dtype, node.size, std::move(data), std::move(null_mask), node.null_count, std::move(children));
}
}  // namespace

cudf_status_t cudf_columns_host_layout(cudf_column_handle const* columns,
                                       int32_t num_columns,
                                       cudf_column_host_node_t* nodes,
                                       cudf_column_device_buffers_t* buffers,
                                       size_t capacity,
                                       size_t* num_nodes,
                                       size_t* total_bytes)
{
  CUDF_RUST_NULL_CHECK(num_nodes, "num_nodes is null");
  CUDF_RUST_NULL_CHECK(total_bytes, "total_bytes is null");
  *num_nodes   = 0;
  *total_bytes = 0;
  if (num_columns < 0) {
    set_error(CUDF_ERROR_INVALID_ARGUMENT, "num_columns must be >= 0");
    return CUDF_ERROR_INVALID_ARGUMENT;
  }
  if (num_columns > 0) {
    CUDF_RUST_NULL_CHECK(columns, "columns is null");
    for (int32_t index = 0; index < num_columns; ++index) {
      CUDF_RUST_NULL_CHECK(columns[index], "columns entry is null");
    }
  }
  CUDF_RUST_TRY
  {
    std::size_t count = 0;
    for (int32_t index = 0; index < num_columns; ++index) {
      count += cudf_column_state_from_handle(columns[index]).host_layout_node_count();
    }
    *num_nodes = count;
    if (count == 0 || capacity < count) { return CUDF_SUCCESS; }
    CUDF_RUST_NULL_CHECK(nodes, "nodes is null");
    CUDF_RUST_NULL_CHECK(buffers, "buffers is null");

    std::size_t written = 0;
    for (int32_t index = 0; index < num_columns; ++index) {
      written += cudf_column_state_from_handle(columns[index])
                   .describe_host_layout(nodes + written, buffers + written);
    }
    std::size_t total = 0;
    for (std::size_t index = 0; index < written; ++index) {
      total = checked_layout_add(checked_layout_add(total, nodes[index].data_bytes),
                                 nodes[index].null_mask_bytes);
    }
    *total_bytes = total;
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}

cudf_status_t cudf_column_host_layout_copy_to_host_ex(cudf_column_host_node_t const* nodes,
                                                      cudf_column_device_buffers_t const* buffers,
                                                      size_t num_nodes,
                                                      cudf_host_span_t const* segments,
                                                      size_t num_segments,
                                                      cudf_exec_options_t const* options,
                                                      int32_t* copies_submitted)
{
  CUDF_RUST_NULL_CHECK(copies_submitted, "copies_submitted is null");
  *copies_submitted = 0;
  if (num_nodes > 0) {
    CUDF_RUST_NULL_CHECK(nodes, "nodes is null");
    CUDF_RUST_NULL_CHECK(buffers, "buffers is null");
  }
  if (auto const status = validate_segments(segments, num_segments); status != CUDF_SUCCESS) {
    return status;
  }
  CUDF_RUST_TRY
  {
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    std::vector<std::pair<void const*, std::size_t>> sources;
    sources.reserve(2 * num_nodes);
    std::size_t total    = 0;
    std::size_t capacity = 0;
    for (std::size_t index = 0; index < num_nodes; ++index) {
      for (auto const& [source, bytes] : {std::pair{buffers[index].data, nodes[index].data_bytes},
                                          std::pair{buffers[index].null_mask,
                                                    nodes[index].null_mask_bytes}}) {
        if (bytes == 0) { continue; }
        CUDF_EXPECTS(source != nullptr,
                     "host layout buffer with bytes has a null device address",
                     std::invalid_argument);
        sources.emplace_back(source, bytes);
        total = checked_layout_add(total, bytes);
      }
    }
    for (std::size_t index = 0; index < num_segments; ++index) {
      capacity = checked_layout_add(capacity, segments[index].bytes);
    }
    CUDF_EXPECTS(capacity >= total,
                 "host segments are smaller than the host layout",
                 std::invalid_argument);

    host_segment_cursor cursor{segments, num_segments};
    *copies_submitted = 1;
    for (auto const& [source, bytes] : sources) {
      cursor.advance(bytes, [&](char* host, std::size_t offset, std::size_t piece) {
        CUDF_CUDA_TRY(cudaMemcpyAsync(host,
                                      static_cast<char const*>(source) + offset,
                                      piece,
                                      cudaMemcpyDeviceToHost,
                                      exec->stream.get()));
      });
    }
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}

cudf_status_t cudf_columns_from_host_layout_ex(cudf_column_host_node_t const* nodes,
                                               size_t num_nodes,
                                               cudf_host_span_t const* segments,
                                               size_t num_segments,
                                               cudf_exec_options_t const* options,
                                               cudf_column_handle* out,
                                               int32_t num_columns,
                                               int32_t* copies_submitted)
{
  CUDF_RUST_NULL_CHECK(copies_submitted, "copies_submitted is null");
  *copies_submitted = 0;
  if (num_columns < 0) {
    set_error(CUDF_ERROR_INVALID_ARGUMENT, "num_columns must be >= 0");
    return CUDF_ERROR_INVALID_ARGUMENT;
  }
  if (num_columns > 0) {
    CUDF_RUST_NULL_CHECK(out, "out is null");
    for (int32_t index = 0; index < num_columns; ++index) {
      out[index] = nullptr;
    }
  }
  if (num_nodes > 0) { CUDF_RUST_NULL_CHECK(nodes, "nodes is null"); }
  if (auto const status = validate_segments(segments, num_segments); status != CUDF_SUCCESS) {
    return status;
  }
  CUDF_RUST_TRY
  {
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    std::vector<device_destination> destinations;
    destinations.reserve(2 * num_nodes);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.reserve(static_cast<std::size_t>(num_columns));
    std::size_t cursor = 0;
    for (int32_t index = 0; index < num_columns; ++index) {
      columns.push_back(allocate_host_layout_column(nodes, num_nodes, cursor, *exec, destinations));
    }
    CUDF_EXPECTS(cursor == num_nodes,
                 "host layout has nodes after its last column",
                 std::invalid_argument);
    std::size_t total    = 0;
    std::size_t capacity = 0;
    for (auto const& destination : destinations) {
      total = checked_layout_add(total, destination.bytes);
    }
    for (std::size_t index = 0; index < num_segments; ++index) {
      capacity = checked_layout_add(capacity, segments[index].bytes);
    }
    CUDF_EXPECTS(capacity >= total,
                 "host segments are smaller than the host layout",
                 std::invalid_argument);

    auto const provenance = cudf_capture_exec_provenance(*exec);
    try {
      for (int32_t index = 0; index < num_columns; ++index) {
        out[index] = cudf_release_column_handle(std::move(columns[static_cast<std::size_t>(index)]),
                                                provenance);
      }
    } catch (...) {
      // No copy is pending, so the published columns are destroyed normally.
      for (int32_t index = 0; index < num_columns; ++index) {
        static_cast<void>(cudf_destroy_column_handle_under_provenance(out[index]));
        out[index] = nullptr;
      }
      throw;
    }

    host_segment_cursor host_cursor{segments, num_segments};
    *copies_submitted = 1;
    try {
      for (auto const& destination : destinations) {
        host_cursor.advance(destination.bytes,
                            [&](char* host, std::size_t offset, std::size_t piece) {
                              CUDF_CUDA_TRY(cudaMemcpyAsync(
                                static_cast<char*>(destination.data) + offset,
                                host,
                                piece,
                                cudaMemcpyHostToDevice,
                                exec->stream.get()));
                            });
      }
    } catch (...) {
      // Enqueued copies may still write these columns, so they are never
      // released.
      for (int32_t index = 0; index < num_columns; ++index) {
        out[index] = nullptr;
      }
      throw;
    }
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}
