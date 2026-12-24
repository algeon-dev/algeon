#include "execution_context_internal.hpp"
#include "cudf_rust/reshape.h"
#include "shim_common.h"

#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda/std/limits>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace {
template <typename T>
__global__ void matrix_pack_column_major(T* output,
                                         T const* input,
                                         std::uint64_t element_count,
                                         std::uint64_t rows,
                                         std::uint64_t columns)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= element_count) { return; }
  auto const column = index / rows;
  auto const row    = index % rows;
  output[index]     = input[row * columns + column];
}

template <typename Element, typename Source>
__global__ void matrix_write_column(Element* output,
                                    Source const* input,
                                    cudf::bitmask_type const* validity,
                                    cudf::size_type validity_offset,
                                    std::uint64_t rows,
                                    std::uint64_t columns)
{
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) { return; }
  auto const valid =
    validity == nullptr || cudf::bit_is_set(validity, validity_offset + static_cast<cudf::size_type>(row));
  output[row * columns] =
    valid ? static_cast<Element>(input[row]) : cuda::std::numeric_limits<Element>::quiet_NaN();
}

// Writes one source column into column `column` of a row-major matrix.
template <typename Element>
struct write_matrix_column {
  template <typename Source>
  void operator()(cudf::column_view const& input,
                  Element* matrix,
                  std::uint64_t column,
                  std::uint64_t columns,
                  cuda::stream_ref stream) const
  {
    if constexpr (cudf::is_numeric<Source>()) {
      constexpr std::uint64_t threads = 256;
      auto const rows                 = static_cast<std::uint64_t>(input.size());
      auto const blocks               = static_cast<std::uint32_t>((rows + threads - 1) / threads);
      matrix_write_column<<<blocks, threads, 0, stream.get()>>>(
        matrix + column, input.data<Source>(), input.null_mask(), input.offset(), rows, columns);
      CUDF_CUDA_TRY(cudaGetLastError());
    } else {
      CUDF_UNREACHABLE("the caller accepts numeric columns only");
    }
  }
};

template <typename Element>
void write_matrix_columns(cudf::column& output,
                          std::vector<cudf::column_view> const& columns,
                          cuda::stream_ref stream)
{
  auto* matrix = output.mutable_view().data<Element>();
  for (std::size_t index = 0; index < columns.size(); ++index) {
    cudf::type_dispatcher(columns[index].type(),
                          write_matrix_column<Element>{},
                          columns[index],
                          matrix,
                          static_cast<std::uint64_t>(index),
                          static_cast<std::uint64_t>(columns.size()),
                          stream);
  }
}

bool supported_matrix_type(cudf::type_id type)
{
  return type == cudf::type_id::FLOAT32 || type == cudf::type_id::FLOAT64 ||
         type == cudf::type_id::INT8 || type == cudf::type_id::UINT8;
}

template <typename T>
void copy_matrix(cudf::column& output,
                 void const* input,
                 cudf::size_type element_count,
                 int32_t rows,
                 int32_t columns,
                 int32_t column_major,
                 cuda::stream_ref stream)
{
  auto* output_data = output.mutable_view().data<T>();
  if (column_major == 0) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(output_data,
                                  input,
                                  static_cast<std::size_t>(element_count) * sizeof(T),
                                  cudaMemcpyDeviceToDevice,
                                  stream.get()));
  } else {
    constexpr int32_t threads = 256;
    auto const count = static_cast<std::uint64_t>(element_count);
    auto const blocks = static_cast<std::uint32_t>((count + threads - 1) / threads);
    matrix_pack_column_major<<<blocks, threads, 0, stream.get()>>>(
      output_data, static_cast<T const*>(input), count, rows, columns);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
}

cudf_status_t pack_borrowed_matrix(void const* input,
                                   cudf::type_id element,
                                   int32_t rows,
                                   int32_t columns,
                                   int32_t column_major,
                                   cudf_exec_options_t const* options,
                                   cudf_column_handle* out)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(input, "input is null");
  if (!supported_matrix_type(element)) {
    set_error("matrix element must be FLOAT32, FLOAT64, INT8, or UINT8");
    return CUDF_ERROR_TYPE;
  }
  if (rows <= 0 || columns <= 0) {
    set_error("flat matrix rows and columns must both be positive");
    return CUDF_ERROR_INVALID_OPERATION;
  }
  if (column_major != 0 && column_major != 1) {
    set_error("column_major must be either 0 or 1");
    return CUDF_ERROR_INVALID_OPERATION;
  }

  CUDF_RUST_TRY
  {
    auto const expected = static_cast<int64_t>(rows) * static_cast<int64_t>(columns);
    if (expected > static_cast<int64_t>(std::numeric_limits<cudf::size_type>::max())) {
      set_error("flat matrix input length must fit cudf size_type");
      return CUDF_ERROR_INVALID_OPERATION;
    }

    auto exec = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    auto const element_count = static_cast<cudf::size_type>(expected);
    auto output = cudf::make_fixed_width_column(cudf::data_type{element},
                                                element_count,
                                                cudf::mask_state::UNALLOCATED,
                                                exec->stream,
                                                exec_mrs(*exec));
    switch (element) {
      case cudf::type_id::FLOAT32:
        copy_matrix<float>(*output, input, element_count, rows, columns, column_major, exec->stream);
        break;
      case cudf::type_id::FLOAT64:
        copy_matrix<double>(*output, input, element_count, rows, columns, column_major, exec->stream);
        break;
      case cudf::type_id::INT8:
      case cudf::type_id::UINT8:
        copy_matrix<std::uint8_t>(*output, input, element_count, rows, columns, column_major, exec->stream);
        break;
      default: break;
    }
    *out = cudf_release_column_handle(std::move(output), cudf_capture_exec_provenance(*exec));
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}
}  // namespace

extern "C" {
cudf_status_t cudf_pack_flat_matrix_ex(cudf_column_view_handle input,
                                       int32_t rows,
                                       int32_t columns,
                                       int32_t column_major,
                                       cudf_exec_options_t const* options,
                                       cudf_column_handle* out)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(input, "input is null");
  if (rows <= 0 || columns <= 0) {
    set_error("flat matrix rows and columns must both be positive");
    return CUDF_ERROR_INVALID_OPERATION;
  }
  if (column_major != 0 && column_major != 1) {
    set_error("column_major must be either 0 or 1");
    return CUDF_ERROR_INVALID_OPERATION;
  }

  CUDF_RUST_TRY
  {
    auto const* view = reinterpret_cast<cudf::column_view const*>(input);
    if (!supported_matrix_type(view->type().id())) {
      set_error("matrix element must be FLOAT32, FLOAT64, INT8, or UINT8");
      return CUDF_ERROR_TYPE;
    }
    if (view->null_count() != 0) {
      set_error("flat matrix packing requires non-null input");
      return CUDF_ERROR_INVALID_OPERATION;
    }
    auto const expected = static_cast<int64_t>(rows) * static_cast<int64_t>(columns);
    if (expected > static_cast<int64_t>(std::numeric_limits<cudf::size_type>::max()) ||
        static_cast<int64_t>(view->size()) != expected) {
      set_error("flat matrix input length must equal rows times columns");
      return CUDF_ERROR_INVALID_OPERATION;
    }
    auto const* active_input = static_cast<std::uint8_t const*>(view->head()) +
                               static_cast<std::size_t>(view->offset()) * cudf::size_of(view->type());
    return pack_borrowed_matrix(active_input, view->type().id(), rows, columns, column_major, options, out);
  }
  CUDF_RUST_CATCH
}

cudf_status_t cudf_pack_borrowed_matrix_ex(void const* input,
                                           int32_t element,
                                           int32_t rows,
                                           int32_t columns,
                                           int32_t column_major,
                                           cudf_exec_options_t const* options,
                                           cudf_column_handle* out)
{
  return pack_borrowed_matrix(input, static_cast<cudf::type_id>(element), rows, columns, column_major, options, out);
}

cudf_status_t cudf_pack_columns_nulls_as_nan_ex(cudf_column_view_handle const* columns,
                                                int32_t num_columns,
                                                int32_t element,
                                                cudf_exec_options_t const* options,
                                                cudf_column_handle* out)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(columns, "columns is null");
  if (num_columns <= 0) {
    set_error("num_columns must be > 0");
    return CUDF_ERROR_INVALID_OPERATION;
  }
  auto const element_type = static_cast<cudf::type_id>(element);
  if (element_type != cudf::type_id::FLOAT32 && element_type != cudf::type_id::FLOAT64) {
    set_error("a matrix with NaN for null must be FLOAT32 or FLOAT64");
    return CUDF_ERROR_TYPE;
  }

  CUDF_RUST_TRY
  {
    std::vector<cudf::column_view> views;
    views.reserve(num_columns);
    for (int32_t index = 0; index < num_columns; ++index) {
      CUDF_RUST_NULL_CHECK(columns[index], "column view handle is null");
      views.push_back(*reinterpret_cast<cudf::column_view const*>(columns[index]));
      if (!cudf::is_numeric(views.back().type())) {
        set_error("matrix input columns must be numeric");
        return CUDF_ERROR_TYPE;
      }
      if (views.back().size() != views.front().size()) {
        set_error("matrix input columns must have the same row count");
        return CUDF_ERROR_INVALID_OPERATION;
      }
    }
    auto const element_count = static_cast<int64_t>(views.front().size()) * num_columns;
    if (element_count > static_cast<int64_t>(std::numeric_limits<cudf::size_type>::max())) {
      set_error("matrix element count must fit cudf size_type");
      return CUDF_ERROR_INVALID_OPERATION;
    }

    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    auto output = cudf::make_fixed_width_column(cudf::data_type{element_type},
                                                static_cast<cudf::size_type>(element_count),
                                                cudf::mask_state::UNALLOCATED,
                                                exec->stream,
                                                exec_mrs(*exec));
    if (element_count != 0) {
      if (element_type == cudf::type_id::FLOAT32) {
        write_matrix_columns<float>(*output, views, exec->stream);
      } else {
        write_matrix_columns<double>(*output, views, exec->stream);
      }
    }
    *out = cudf_release_column_handle(std::move(output), cudf_capture_exec_provenance(*exec));
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}
}  // extern "C"
