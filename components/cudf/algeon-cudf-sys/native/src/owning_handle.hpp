#ifndef CUDF_RUST_OWNING_HANDLE_HPP
#define CUDF_RUST_OWNING_HANDLE_HPP

#include "cudf_rust/column.h"
#include "cudf_rust/table.h"
#include "handle_provenance.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <memory>
#include <new>
#include <optional>
#include <vector>

struct cudf_column_handle_array_deleter {
  void operator()(cudf_column_handle* handles) const noexcept { delete[] handles; }
};

using cudf_unique_column_handle_array =
  std::unique_ptr<cudf_column_handle, cudf_column_handle_array_deleter>;

[[nodiscard]] inline cudf_unique_column_handle_array cudf_allocate_column_handle_array(
  std::size_t count) noexcept
{
  return cudf_unique_column_handle_array{count == 0 ? nullptr
                                                    : new (std::nothrow) cudf_column_handle[count]};
}

struct cudf_column_handle_state {
  virtual ~cudf_column_handle_state() = default;

  [[nodiscard]] virtual bool is_native() const noexcept = 0;

  [[nodiscard]] virtual cudf::size_type size() const = 0;

  [[nodiscard]] virtual cudf::column_view view() const = 0;

  [[nodiscard]] virtual std::unique_ptr<cudf::column> deep_copy(
    cuda::stream_ref stream, cudf::memory_resources mr) const = 0;

  [[nodiscard]] virtual std::size_t payload_size(cuda::stream_ref stream) const = 0;

  [[nodiscard]] virtual std::size_t device_allocated_size() const = 0;

  [[nodiscard]] virtual std::vector<void*> backing_allocation_pointers() const;

  [[nodiscard]] virtual std::optional<cudf_handle_provenance> destroy_provenance() const noexcept;

  /// Makes every buffer of this column, its children included, release on
  /// `stream`, and makes the captured provenance retain `stream_lifetime` in
  /// place of the previous stream. Buffers keep the resource that allocated
  /// them, and the provenance keeps that resource's lifetime.
  virtual void rebind_stream(cuda::stream_ref stream, std::shared_ptr<void> stream_lifetime) noexcept = 0;

  /// Writes the host layout of this column, children included, in pre-order
  /// to `nodes` and `buffers`, which hold `host_layout_node_count()` entries,
  /// and returns the number written. The caller holds the only reference to
  /// the handle: a native column is released and rebuilt in place to read
  /// each buffer's own size, and its buffers do not move.
  virtual std::size_t describe_host_layout(cudf_column_host_node_t* nodes,
                                           cudf_column_device_buffers_t* buffers) noexcept = 0;

  [[nodiscard]] std::size_t host_layout_node_count() const;

  virtual std::unique_ptr<cudf::column> release_native_column();
};

struct cudf_table_handle_state {
  virtual ~cudf_table_handle_state() = default;

  [[nodiscard]] virtual bool is_native() const noexcept = 0;

  [[nodiscard]] virtual cudf::size_type num_columns() const = 0;

  [[nodiscard]] virtual cudf::size_type num_rows() const = 0;

  [[nodiscard]] virtual cudf::table_view view() const = 0;

  [[nodiscard]] virtual std::unique_ptr<cudf::table> deep_copy(cuda::stream_ref stream,
                                                               cudf::memory_resources mr) const = 0;

  [[nodiscard]] virtual std::size_t payload_size(cuda::stream_ref stream) const = 0;

  [[nodiscard]] virtual std::size_t device_allocated_size() const = 0;

  [[nodiscard]] virtual std::optional<cudf_handle_provenance> destroy_provenance() const noexcept;

  virtual std::vector<std::unique_ptr<cudf_column_handle_state>> release_columns();

  virtual void restore_released_columns(
    cudf::size_type num_rows, std::vector<std::unique_ptr<cudf_column_handle_state>> columns);
};

cudf_column_handle cudf_release_column_handle(std::unique_ptr<cudf::column> column);

cudf_column_handle cudf_release_column_handle(std::unique_ptr<cudf::column> column,
                                              cudf_handle_provenance provenance);

cudf_column_handle cudf_release_column_handle(std::unique_ptr<cudf_column_handle_state> column);

cudf_column_handle cudf_publish_column_handle(std::unique_ptr<cudf_column_handle_state>& column);

cudf_table_handle cudf_release_table_handle(std::unique_ptr<cudf::table> table);

cudf_table_handle cudf_release_table_handle(std::unique_ptr<cudf::table> table,
                                            cudf_handle_provenance provenance);

cudf_table_handle cudf_release_table_handle(std::unique_ptr<cudf_table_handle_state> table);

cudf_status_t cudf_destroy_column_handle_under_provenance(cudf_column_handle handle) noexcept;

cudf_status_t cudf_destroy_table_handle_under_provenance(cudf_table_handle handle) noexcept;

cudf_column_handle_state& cudf_column_state_from_handle(cudf_column_handle handle);

cudf_table_handle_state& cudf_table_state_from_handle(cudf_table_handle handle);

std::unique_ptr<cudf_column_handle_state> cudf_take_column_state(cudf_column_handle handle);

std::unique_ptr<cudf_table_handle_state> cudf_take_table_state(cudf_table_handle handle);

std::unique_ptr<cudf_table_handle_state> cudf_make_table_handle_state_from_columns(
  cudf::size_type num_rows, std::vector<std::unique_ptr<cudf_column_handle_state>> columns);

#endif  // CUDF_RUST_OWNING_HANDLE_HPP
