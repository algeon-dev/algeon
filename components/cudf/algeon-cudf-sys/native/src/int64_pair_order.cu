#include "sorting_internal.hpp"

#include <cudf/column/column.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>

namespace cudf_rust::sorting {
namespace {

// Gather one word in the permutation left by the preceding, less significant
// word. Flipping bit 63 maps signed INT64 order to unsigned word order.
__global__ void gather_word(std::int64_t const *column, int shift, bool initialize,
                            cudf::size_type size, cudf::size_type *rows,
                            std::uint32_t *words) {
  auto const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= static_cast<unsigned>(size)) { return; }
  if (initialize) { rows[i] = static_cast<cudf::size_type>(i); }
  auto const key = static_cast<std::uint64_t>(column[rows[i]]) ^ (std::uint64_t{1} << 63);
  words[i] = static_cast<std::uint32_t>(key >> shift);
}

} // namespace

std::unique_ptr<cudf::column>
int64_pair_order(cudf::column_view const &first, cudf::column_view const &second,
                 cudf_exec_context const &exec) {
  auto const size = first.size();
  auto const stream = exec.stream;
  auto output = rmm::device_uvector<cudf::size_type>(size, stream, *exec.mr);
  auto alternate = rmm::device_uvector<cudf::size_type>(size, stream, *exec.mr);
  auto words = rmm::device_uvector<std::uint32_t>(2 * static_cast<std::size_t>(size),
                                                  stream, *exec.mr);
  cub::DoubleBuffer<cudf::size_type> rows(output.data(), alternate.data());
  cub::DoubleBuffer<std::uint32_t> keys(words.data(), words.data() + size);
  auto const sort = [&](void *storage, std::size_t &bytes) {
    return cub::DeviceRadixSort::SortPairs(storage, bytes, keys, rows, size, 0, 32, stream.get());
  };
  std::size_t bytes = 0;
  CUDF_CUDA_TRY(sort(nullptr, bytes));
  auto workspace = rmm::device_buffer(bytes, stream, *exec.mr);

  // Four stable sorts reuse the same two word buffers and two row buffers
  // (16 bytes per row in total). No pass permutes either input column.
  constexpr unsigned threads = 256;
  auto const blocks = (static_cast<unsigned>(size) + threads - 1) / threads;
  bool initialize = true;
  for (auto column : {second.data<std::int64_t>(), first.data<std::int64_t>()}) {
    for (int shift : {0, 32}) {
      gather_word<<<blocks, threads, 0, stream.get()>>>(
          column, shift, initialize, size, rows.Current(), keys.Current());
      CUDF_CUDA_TRY(cudaGetLastError());
      initialize = false;
      CUDF_CUDA_TRY(sort(workspace.data(), bytes));
    }
  }
  // CUB can leave the final permutation in either allocation.
  auto &order = rows.Current() == output.data() ? output : alternate;
  return std::make_unique<cudf::column>(
      cudf::data_type{cudf::type_id::INT32}, size, std::move(order).release(),
      cudf_empty_null_mask(stream, *exec.mr), 0);
}

} // namespace cudf_rust::sorting
