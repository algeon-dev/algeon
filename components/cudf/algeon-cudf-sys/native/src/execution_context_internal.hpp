#ifndef CUDF_RUST_EXECUTION_CONTEXT_INTERNAL_HPP
#define CUDF_RUST_EXECUTION_CONTEXT_INTERNAL_HPP

#include "cudf_rust/execution_context.h"
#include "cudf_rust/memory_manager.h"
#include "memory_resource_compat.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>

/// RAII guard that saves the calling thread's current CUDA device and restores
/// it on destruction. Used inside `cudf_resolve_exec_options()` to activate
/// the device requested by `cudf_exec_options_t::device`.
class cudf_device_guard {
 public:
  cudf_device_guard() = default;

  /// Save the current device and switch to `target`.  No-op when
  /// `target` matches the current device.
  cudf_status_t activate(int32_t target);

  ~cudf_device_guard()
  {
    if (active_) { cudaSetDevice(previous_); }
  }

  cudf_device_guard(cudf_device_guard const&) = delete;

  cudf_device_guard& operator=(cudf_device_guard const&) = delete;

  // movable (transfer ownership of the restore obligation)
  cudf_device_guard(cudf_device_guard&& other) noexcept
    : previous_(other.previous_), active_(other.active_)
  {
    other.active_ = false;
  }

  cudf_device_guard& operator=(cudf_device_guard&& other) noexcept
  {
    if (this != &other) {
      if (active_) { cudaSetDevice(previous_); }
      previous_     = other.previous_;
      active_       = other.active_;
      other.active_ = false;
    }
    return *this;
  }

 private:
  int32_t previous_ = 0;
  bool active_      = false;
};

/// Reads the CUDA device count into `count`. On failure `count` is 0, the
/// recorded error names the installed driver's CUDA version or states that no
/// driver is loaded, and the result is `CUDF_ERROR_CUDA`.
cudf_status_t cudf_read_cuda_device_count(int32_t* count);

// Device-domain invariant: each device's current RMM resource is installed
// once when its memory domain is created (manager creation or lazy default)
// and never changes afterwards. Operations must never swap it; libcudf
// temporaries deliberately resolve through the long-lived per-device adaptor
// and are accounted per stream by the reservation-aware adaptor. The
// identity map behind these helpers carries its own internal lock.

rmm::mr::device_memory_resource* cudf_tracked_current_device_resource_raw();
rmm::mr::device_memory_resource* cudf_tracked_current_device_resource_if_installed_raw();

void cudf_set_current_device_resource_raw(rmm::mr::device_memory_resource* target);

void cudf_stream_provider_enter_execution(cuda::stream_ref parent);

void cudf_stream_provider_exit_execution(cuda::stream_ref parent) noexcept;

void cudf_current_resource_route_destroy_preserving_error(
  cudf_current_resource_route_handle route) noexcept;

struct cudf_exec_context {
  cuda::stream_ref stream;
  std::shared_ptr<void> stream_lifetime;
  std::shared_ptr<cuda::mr::any_resource<cuda::mr::device_accessible>> mr;
  rmm::mr::device_memory_resource* mr_raw;
  std::shared_ptr<void> mr_lifetime;
  /// The device's tracked current resource, resolved after device activation.
  /// It receives libcudf temporaries through `exec_mrs`.
  std::shared_ptr<cuda::mr::any_resource<cuda::mr::device_accessible>> temporary_mr;
  int32_t device;
  cudf_current_resource_route_handle current_resource_route = nullptr;
  bool stream_provider_execution_scope = false;
  /// Parquet read/decompression scratch limit in bytes, or 0 for no limit.
  std::size_t parquet_pass_read_limit = 0;
  cudf_device_guard guard;

  cudf_exec_context(cuda::stream_ref stream,
                    std::shared_ptr<void> stream_lifetime,
                    std::shared_ptr<cuda::mr::any_resource<cuda::mr::device_accessible>> mr,
                    rmm::mr::device_memory_resource* mr_raw,
                    std::shared_ptr<void> mr_lifetime,
                    int32_t device,
                    cudf_device_guard guard = {});

  cudf_exec_context(cudf_exec_context const&)                = delete;
  cudf_exec_context& operator=(cudf_exec_context const&)     = delete;
  cudf_exec_context(cudf_exec_context&& other) noexcept;
  cudf_exec_context& operator=(cudf_exec_context&&) noexcept = delete;

  ~cudf_exec_context();
};

cudf_exec_context cudf_make_exec_context();

/// Resources for a libcudf call that accepts `cudf::memory_resources`: outputs
/// go to the exec resource and temporaries to the device's current resource.
/// The single-resource conversion cannot supply the second slot here. It reads
/// the current resource inside the shim, whose version script keeps the shim's
/// copy of RMM's per-device resource map local, so it would return RMM's
/// default CUDA resource instead of the device domain's adaptor.
inline cudf::memory_resources exec_mrs(cudf_exec_context const& exec)
{
  return cudf::memory_resources{*exec.mr, *exec.temporary_mr};
}

cudf_status_t cudf_resolve_exec_options(cudf_exec_options_t const* options, cudf_exec_context* out);

cudf_status_t cudf_resolve_required_exec_options(cudf_exec_options_t const* options,
                                                 std::unique_ptr<cudf_exec_context>* out);

void cudf_record_synchronized_stream(cuda::stream_ref stream);

/// Synchronizes a stream before borrowed host-source buffers are allowed to go
/// out of scope. libcudf host import paths enqueue host-to-device copies on the
/// supplied stream, while the Rust FFI bridge owns only borrowed Arrow host
/// roots for the duration of the shim call.
class cudf_host_source_copy_sync_guard {
 public:
  explicit cudf_host_source_copy_sync_guard(cuda::stream_ref stream) : stream_{stream} {}

  cudf_host_source_copy_sync_guard(cudf_host_source_copy_sync_guard const&) = delete;

  cudf_host_source_copy_sync_guard& operator=(cudf_host_source_copy_sync_guard const&) = delete;

  ~cudf_host_source_copy_sync_guard() noexcept
  {
    if (!copy_may_be_pending_) { return; }
    try {
      stream_.sync();
      cudf_record_synchronized_stream(stream_);
    } catch (...) {
      // Destructors cannot report synchronization failures without masking the
      // original error; explicit synchronize calls still propagate failures.
    }
  }

  void mark_copy_may_be_pending() noexcept { copy_may_be_pending_ = true; }

  void synchronize_and_release()
  {
    stream_.sync();
    cudf_record_synchronized_stream(stream_);
    copy_may_be_pending_ = false;
  }

 private:
  cuda::stream_ref stream_;
  bool copy_may_be_pending_ = false;
};

/// Unallocated null mask for a column whose buffers come from `mr`. The mask
/// holds its own copy of `mr`: `create_null_mask` keeps only a reference to its
/// output resource, which can outlive the buffer or context that supplied it,
/// and its defaulted resource would read the shim's private copy of RMM's
/// per-device resource map.
inline cuda::device_buffer<cudf::bitmask_type> cudf_empty_null_mask(
  cuda::stream_ref stream, cuda::mr::any_resource<cuda::mr::device_accessible> mr)
{
  return cuda::device_buffer<cudf::bitmask_type>(stream, std::move(mr), 0, cuda::no_init);
}

/// Copies a host null mask of `bitmask_allocation_size_bytes(size)` bytes
/// into a typed mask allocated from the exec resource. The copy is enqueued on
/// the exec stream; callers synchronize through
/// `cudf_host_source_copy_sync_guard` before the host bytes go out of scope.
inline cuda::device_buffer<cudf::bitmask_type> cudf_copy_host_null_mask(
  void const* host_mask, cudf::size_type size, cudf_exec_context const& exec)
{
  auto mask =
    cudf::create_null_mask(size, cudf::mask_state::UNINITIALIZED, exec.stream, exec_mrs(exec));
  if (mask.size() > 0) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(mask.data(),
                                  host_mask,
                                  mask.size() * sizeof(cudf::bitmask_type),
                                  cudaMemcpyHostToDevice,
                                  exec.stream.get()));
  }
  return mask;
}

#endif  // CUDF_RUST_EXECUTION_CONTEXT_INTERNAL_HPP
