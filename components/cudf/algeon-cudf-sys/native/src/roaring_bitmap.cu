#include "cudf_rust/roaring_bitmap.h"
#include "execution_context_internal.hpp"
#include "handle_provenance.hpp"
#include "shim_common.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/roaring_bitmap.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/std/cstddef>
#include <thrust/transform.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

namespace {
// Members destroy in reverse declaration order: the bitmap releases its device
// memory on the creation stream, so it must go before the stream lifetime.
struct roaring_bitmap64_owner {
  std::shared_ptr<void> upstream_mr_lifetime;
  std::shared_ptr<void> stream_lifetime;
  std::unique_ptr<cudf::roaring_bitmap> bitmap;
  rmm::mr::device_memory_resource* mr_raw = nullptr;
  std::size_t device_allocated_size_bytes = 0;
  std::uint64_t cardinality               = 0;
  int32_t device                          = 0;
};

cudf_handle_provenance roaring_bitmap64_provenance(roaring_bitmap64_owner const& owner)
{
  return cudf_handle_provenance{
    owner.device, owner.stream_lifetime, owner.mr_raw, owner.upstream_mr_lifetime};
}

struct logical_not {
  __device__ bool operator()(bool present) const { return !present; }
};

/// Total output rows, validated before any device work.
cudf::size_type checked_keep_mask_rows(cudf_roaring_bitmap64_row_segment_t const* segments,
                                       std::size_t num_segments)
{
  constexpr auto max_rows = static_cast<std::uint64_t>(std::numeric_limits<cudf::size_type>::max());
  std::uint64_t total     = 0;
  for (std::size_t i = 0; i < num_segments; ++i) {
    auto const& segment = segments[i];
    if (segment.row_count > 0 &&
        segment.first_row > std::numeric_limits<std::uint64_t>::max() - (segment.row_count - 1)) {
      throw std::overflow_error("roaring keep mask segment row positions exceed UINT64_MAX");
    }
    if (segment.row_count > max_rows - total) {
      throw std::overflow_error("roaring keep mask row count exceeds cudf::size_type maximum");
    }
    total += segment.row_count;
  }
  return static_cast<cudf::size_type>(total);
}
}  // namespace

extern "C" {
cudf_status_t cudf_roaring_bitmap64_create_ex(uint8_t const* bytes,
                                              size_t len,
                                              cudf_roaring_bitmap64_handle* out,
                                              cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  CUDF_RUST_NULL_CHECK(bytes, "bytes is null");
  CUDF_RUST_TRY
  {
    if (len < sizeof(std::uint64_t)) {
      throw std::invalid_argument(
        "serialized 64-bit roaring bitmap is shorter than its bucket count");
    }
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }

    auto owner                  = std::make_unique<roaring_bitmap64_owner>();
    owner->device               = exec->device;
    owner->upstream_mr_lifetime = exec->mr_lifetime;
    owner->stream_lifetime      = exec->stream_lifetime;
    owner->mr_raw               = exec->mr_raw;
    owner->bitmap               = std::make_unique<cudf::roaring_bitmap>(
      cudf::roaring_bitmap_type::BITS_64,
      std::span<cuda::std::byte const>{reinterpret_cast<cuda::std::byte const*>(bytes), len});
    {
      // libcudf materializes through `polymorphic_allocator<char>{}`, which
      // reads libcudf's current device resource. Resolving the exec options
      // attached a current-resource route for this stream and verified that
      // this resource is the device domain adaptor, so the bitmap is charged
      // like a temporary of this call: to the query-domain member attached to
      // the stream, or else to `options->mr`. cuco copies the caller's host
      // bytes with cudaMemcpyAsync; the stream is synchronized before the
      // borrowed bytes go out of scope.
      cudf_host_source_copy_sync_guard copy_sync{exec->stream};
      copy_sync.mark_copy_may_be_pending();
      owner->bitmap->materialize(exec->stream);
      copy_sync.synchronize_and_release();
    }
    owner->device_allocated_size_bytes = owner->bitmap->size_bytes();
    owner->cardinality                 = owner->bitmap->size();
    if (owner->device_allocated_size_bytes != len) {
      throw std::invalid_argument(
        "serialized 64-bit roaring bitmap length differs from its parsed size");
    }
    *out = reinterpret_cast<cudf_roaring_bitmap64_handle>(owner.release());
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}

cudf_status_t cudf_roaring_bitmap64_device_allocated_size(cudf_roaring_bitmap64_handle handle,
                                                          size_t* out)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = 0;
  CUDF_RUST_NULL_CHECK(handle, "roaring bitmap is null");
  cudf_clear_error();
  *out = reinterpret_cast<roaring_bitmap64_owner const*>(handle)->device_allocated_size_bytes;
  return CUDF_SUCCESS;
}

cudf_status_t cudf_roaring_bitmap64_cardinality(cudf_roaring_bitmap64_handle handle, uint64_t* out)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = 0;
  CUDF_RUST_NULL_CHECK(handle, "roaring bitmap is null");
  cudf_clear_error();
  *out = reinterpret_cast<roaring_bitmap64_owner const*>(handle)->cardinality;
  return CUDF_SUCCESS;
}

cudf_status_t cudf_roaring_bitmap64_destroy(cudf_roaring_bitmap64_handle handle)
{
  if (handle == nullptr) { return CUDF_SUCCESS; }
  auto* owner     = reinterpret_cast<roaring_bitmap64_owner*>(handle);
  auto provenance = roaring_bitmap64_provenance(*owner);
  return cudf_destroy_under_provenance(provenance, [owner] { delete owner; });
}

cudf_status_t cudf_roaring_bitmap64_keep_mask_ex(
  cudf_roaring_bitmap64_row_segment_t const* segments,
  size_t num_segments,
  cudf_column_handle* out,
  cudf_exec_options_t const* options)
{
  CUDF_RUST_NULL_CHECK(out, "out is null");
  *out = nullptr;
  if (num_segments > 0) { CUDF_RUST_NULL_CHECK(segments, "segments is null"); }
  CUDF_RUST_TRY
  {
    auto const total_rows           = checked_keep_mask_rows(segments, num_segments);
    auto exec                       = std::unique_ptr<cudf_exec_context>{};
    cudf_status_t const exec_status = cudf_resolve_required_exec_options(options, &exec);
    if (exec_status != CUDF_SUCCESS) { return exec_status; }
    for (std::size_t i = 0; i < num_segments; ++i) {
      auto const* owner = reinterpret_cast<roaring_bitmap64_owner const*>(segments[i].bitmap);
      if (owner != nullptr && owner->device != exec->device) {
        throw std::invalid_argument(
          "roaring keep mask bitmap belongs to a different CUDA device than the execution context");
      }
    }

    auto output            = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::BOOL8},
                                                total_rows,
                                                cudf::mask_state::UNALLOCATED,
                                                exec->stream,
                                                exec_mrs(*exec));
    auto* const data       = output->mutable_view().data<bool>();
    auto const temporaries = cudf::memory_resources{*exec->temporary_mr, *exec->temporary_mr};
    cudf::size_type offset = 0;
    for (std::size_t i = 0; i < num_segments; ++i) {
      auto const& segment = segments[i];
      auto const rows     = static_cast<cudf::size_type>(segment.row_count);
      if (rows == 0) { continue; }
      if (segment.bitmap == nullptr) {
        // BOOL8 stores one byte per row; 1 is true.
        CUDF_CUDA_TRY(
          cudaMemsetAsync(data + offset, 1, static_cast<std::size_t>(rows), exec->stream.get()));
      } else {
        auto const& bitmap =
          *reinterpret_cast<roaring_bitmap64_owner const*>(segment.bitmap)->bitmap;
        auto const first_row =
          cudf::numeric_scalar<std::uint64_t>(segment.first_row, true, exec->stream, temporaries);
        auto const keys    = cudf::sequence(rows, first_row, exec->stream, temporaries);
        auto const present = cudf::mutable_column_view{
          cudf::data_type{cudf::type_id::BOOL8}, rows, data + offset, nullptr, 0};
        bitmap.contains_async(keys->view(), present, exec->stream);
        // libcudf writes membership; invert it in place instead of allocating
        // a second BOOL8 column for a NOT.
        thrust::transform(rmm::exec_policy_nosync(exec->stream, *exec->temporary_mr),
                          data + offset,
                          data + offset + rows,
                          data + offset,
                          logical_not{});
      }
      offset += rows;
    }
    *out = cudf_release_column_handle(std::move(output), cudf_capture_exec_provenance(*exec));
    return CUDF_SUCCESS;
  }
  CUDF_RUST_CATCH
}
}  // extern "C"
