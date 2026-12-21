#include "cudf_rust/roaring_bitmap.h"
#include "execution_context_internal.hpp"
#include "handle_provenance.hpp"
#include "shim_common.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/roaring_bitmap.hpp>

#include <rmm/exec_policy.hpp>

#include <cuda/std/cstddef>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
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

template <class T>
T read_le(uint8_t const* ptr)
{
  T value{};
  std::memcpy(&value, ptr, sizeof(T));
  return value;
}

/// Validates a portable 64-bit roaring bitmap against `len` before cuco parses
/// it. cuco takes only a raw pointer with no length bound and trusts container
/// offsets, so malformed bytes would otherwise read past `bytes`, allocate
/// arbitrary device memory, or dereference out-of-bounds offsets on the GPU.
void validate_portable_roaring64(uint8_t const* bytes, std::size_t len)
{
  constexpr std::uint32_t serial_cookie_no_runcontainer = 12346;
  constexpr std::uint32_t serial_cookie                 = 12347;
  constexpr std::uint32_t max_num_containers            = 1u << 16;
  constexpr std::uint32_t max_array_container_card      = 4096;
  constexpr std::uint32_t no_offset_threshold           = 4;
  constexpr std::size_t bitset_container_bytes          = 8192;
  // Minimum valid bucket: 4-byte bucket key + 4-byte cookie + 4-byte count.
  constexpr std::size_t min_bucket_bytes = 12;

  if (len < sizeof(std::uint64_t)) {
    throw std::invalid_argument(
      "serialized 64-bit roaring bitmap is shorter than its bucket count");
  }
  auto const num_buckets = read_le<std::uint64_t>(bytes);
  std::size_t pos        = sizeof(std::uint64_t);
  if (num_buckets > (len - pos) / min_bucket_bytes) {
    throw std::invalid_argument(
      "serialized 64-bit roaring bitmap bucket count exceeds buffer length");
  }

  std::uint32_t prev_bucket_key = 0;
  for (std::uint64_t bucket = 0; bucket < num_buckets; ++bucket) {
    if (len - pos < sizeof(std::uint32_t)) {
      throw std::invalid_argument("serialized 64-bit roaring bitmap is truncated at bucket key");
    }
    auto const bucket_key = read_le<std::uint32_t>(bytes + pos);
    pos += sizeof(std::uint32_t);
    if (bucket > 0 && bucket_key <= prev_bucket_key) {
      throw std::invalid_argument(
        "serialized 64-bit roaring bitmap bucket keys are not strictly ascending");
    }
    prev_bucket_key = bucket_key;

    auto const bucket_start = pos;
    if (len - pos < sizeof(std::uint32_t)) {
      throw std::invalid_argument("serialized 64-bit roaring bitmap is truncated at cookie");
    }
    auto const cookie = read_le<std::uint32_t>(bytes + pos);
    pos += sizeof(std::uint32_t);
    bool const has_run = (cookie & 0xFFFFu) == serial_cookie;
    if (!has_run && cookie != serial_cookie_no_runcontainer) {
      throw std::invalid_argument("serialized 64-bit roaring bitmap has an invalid cookie");
    }

    std::uint32_t num_containers = 0;
    if (has_run) {
      num_containers = (cookie >> 16) + 1u;
    } else {
      if (len - pos < sizeof(std::uint32_t)) {
        throw std::invalid_argument(
          "serialized 64-bit roaring bitmap is truncated at container count");
      }
      num_containers = read_le<std::uint32_t>(bytes + pos);
      pos += sizeof(std::uint32_t);
      if (num_containers > max_num_containers) {
        throw std::invalid_argument(
          "serialized 64-bit roaring bitmap container count exceeds maximum");
      }
    }

    std::size_t run_bitmap_pos = 0;
    if (has_run) {
      auto const run_bytes = (static_cast<std::size_t>(num_containers) + 7u) / 8u;
      if (len - pos < run_bytes) {
        throw std::invalid_argument(
          "serialized 64-bit roaring bitmap is truncated at run container bitmap");
      }
      run_bitmap_pos = pos;
      pos += run_bytes;
    }

    auto const key_cards_pos   = pos;
    auto const key_cards_bytes = static_cast<std::size_t>(num_containers) * 4u;
    if (len - pos < key_cards_bytes) {
      throw std::invalid_argument(
        "serialized 64-bit roaring bitmap is truncated at container descriptors");
    }
    pos += key_cards_bytes;

    std::uint16_t prev_key = 0;
    for (std::uint32_t i = 0; i < num_containers; ++i) {
      auto const key = read_le<std::uint16_t>(bytes + key_cards_pos + static_cast<std::size_t>(i) * 4u);
      if (i > 0 && key <= prev_key) {
        throw std::invalid_argument(
          "serialized 64-bit roaring bitmap container keys are not strictly ascending");
      }
      prev_key = key;
    }

    bool const has_offsets = (!has_run) || (num_containers >= no_offset_threshold);
    auto const offsets_pos = pos;
    if (has_offsets) {
      auto const offsets_bytes = static_cast<std::size_t>(num_containers) * sizeof(std::uint32_t);
      if (len - pos < offsets_bytes) {
        throw std::invalid_argument(
          "serialized 64-bit roaring bitmap is truncated at container offsets");
      }
      pos += offsets_bytes;
    }

    for (std::uint32_t i = 0; i < num_containers; ++i) {
      if (has_offsets) {
        auto const expected_offset = pos - bucket_start;
        auto const stored_offset =
          read_le<std::uint32_t>(bytes + offsets_pos + static_cast<std::size_t>(i) * sizeof(std::uint32_t));
        if (static_cast<std::size_t>(stored_offset) != expected_offset) {
          throw std::invalid_argument(
            "serialized 64-bit roaring bitmap container offset is invalid");
        }
      }
      auto const card = 1u + static_cast<std::uint32_t>(read_le<std::uint16_t>(
                               bytes + key_cards_pos + static_cast<std::size_t>(i) * 4u + 2u));
      bool const is_run =
        has_run && ((bytes[run_bitmap_pos + (i / 8u)] & (uint8_t{1} << (i % 8u))) != 0);
      if (is_run) {
        if (len - pos < sizeof(std::uint16_t)) {
          throw std::invalid_argument(
            "serialized 64-bit roaring bitmap is truncated at run container header");
        }
        auto const num_runs = read_le<std::uint16_t>(bytes + pos);
        pos += sizeof(std::uint16_t);
        auto const run_data_bytes = static_cast<std::size_t>(num_runs) * 4u;
        if (len - pos < run_data_bytes) {
          throw std::invalid_argument(
            "serialized 64-bit roaring bitmap is truncated at run container payload");
        }
        pos += run_data_bytes;
      } else if (card <= max_array_container_card) {
        auto const array_bytes = static_cast<std::size_t>(card) * sizeof(std::uint16_t);
        if (len - pos < array_bytes) {
          throw std::invalid_argument(
            "serialized 64-bit roaring bitmap is truncated at array container payload");
        }
        pos += array_bytes;
      } else {
        if (len - pos < bitset_container_bytes) {
          throw std::invalid_argument(
            "serialized 64-bit roaring bitmap is truncated at bitset container payload");
        }
        pos += bitset_container_bytes;
      }
    }
  }

  if (pos != len) {
    throw std::invalid_argument(
      "serialized 64-bit roaring bitmap length differs from its parsed size");
  }
}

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
    validate_portable_roaring64(bytes, len);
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
        auto keys = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::UINT64},
                                                  rows,
                                                  cudf::mask_state::UNALLOCATED,
                                                  exec->stream,
                                                  temporaries);
        auto* const key_data = keys->mutable_view().data<std::uint64_t>();
        // Fill directly on the stream with `exec_policy_nosync` instead of
        // `cudf::sequence`, whose `numeric_scalar::is_valid(stream)` check
        // synchronizes the stream once per segment.
        thrust::sequence(rmm::exec_policy_nosync(exec->stream, *exec->temporary_mr),
                         key_data,
                         key_data + rows,
                         segment.first_row);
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
