#include "cudf_rust/error.h"

#include "cudf_rust/error_boundary.hpp"

#include <cudf/utilities/error.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ios>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr std::int32_t k_unknown_cuda_error = -1;

struct thread_error_state {
  cudf_error_detail_t detail{};
  bool has_error = false;
};

thread_local thread_error_state g_error;

// The attributed failure the calling thread raised most recently in this FFI
// call. Device allocations run on the calling thread: libcudf's host worker
// pool and KvikIO's threads read, parse and decompress into host memory or
// into device buffers the caller allocated. A stream can serve FFI calls from
// several threads at once, which rules out a record keyed by stream.
thread_local std::optional<cudf::rust::memory::attributed_out_of_memory>
  g_pending_attributed_out_of_memory;

void reset_error_detail() noexcept
{
  g_pending_attributed_out_of_memory.reset();
  g_error.detail                 = {};
  g_error.detail.status          = CUDF_ERROR_UNKNOWN;
  g_error.detail.failure_source = CUDF_ERROR_FAILURE_SOURCE_UNKNOWN;
  g_error.detail.cuda_error     = k_unknown_cuda_error;
  g_error.has_error              = false;
}

void copy_error_message(cudf_error_detail_t& detail, char const* message) noexcept
{
  auto const* source = message == nullptr ? "Unknown error" : message;
  auto const length  = std::min(std::strlen(source), sizeof(detail.message) - 1);
  std::memcpy(detail.message, source, length);
  detail.message[length] = '\0';
}

void fill_error_detail(cudf_error_detail_t& detail,
                       cudf_status_t status,
                       cudf_error_failure_source_t source,
                       std::uint64_t domain_id,
                       std::uint64_t member_id,
                       std::uint64_t generation,
                       std::size_t requested_bytes,
                       std::size_t alignment,
                       std::int32_t cuda_error,
                       char const* message) noexcept
{
  detail.status          = status;
  detail.failure_source = source;
  detail.domain_id      = domain_id;
  detail.member_id      = member_id;
  detail.generation     = generation;
  detail.requested_bytes = static_cast<std::uint64_t>(requested_bytes);
  detail.alignment      = static_cast<std::uint64_t>(alignment);
  detail.cuda_error     = cuda_error;
  copy_error_message(detail, message);
}

cudf_error_failure_source_t translate_failure_source(cudf_memory_failure_source_t source) noexcept
{
  switch (source) {
    case CUDF_MEMORY_FAILURE_SOURCE_PHYSICAL:
      return CUDF_ERROR_FAILURE_SOURCE_PHYSICAL;
    case CUDF_MEMORY_FAILURE_SOURCE_RESERVATION_LIMIT:
      return CUDF_ERROR_FAILURE_SOURCE_RESERVATION_LIMIT;
    default:
      return CUDF_ERROR_FAILURE_SOURCE_UNKNOWN;
  }
}

void set_exception_detail(cudf_status_t status,
                          char const* message,
                          cudf_error_failure_source_t source = CUDF_ERROR_FAILURE_SOURCE_UNKNOWN,
                          std::uint64_t domain_id = 0,
                          std::uint64_t member_id = 0,
                          std::uint64_t generation = 0,
                          std::size_t requested_bytes = 0,
                          std::size_t alignment = 0,
                          std::int32_t cuda_error = k_unknown_cuda_error) noexcept
{
  fill_error_detail(g_error.detail,
                    status,
                    source,
                    domain_id,
                    member_id,
                    generation,
                    requested_bytes,
                    alignment,
                    cuda_error,
                    message);
  g_error.has_error = true;
}

void fill_attributed_detail(cudf_error_detail_t& detail,
                            cudf::rust::memory::attributed_out_of_memory const& error) noexcept
{
  auto const identity = error.identity();
  fill_error_detail(detail,
                    CUDF_ERROR_OUT_OF_MEMORY,
                    translate_failure_source(error.source()),
                    identity.primary_id,
                    identity.secondary_id,
                    identity.generation,
                    error.requested_bytes(),
                    error.alignment(),
                    error.cuda_error(),
                    error.what());
}

}  // namespace

namespace cudf::rust::memory {

void throw_attributed_out_of_memory(attributed_out_of_memory const& error)
{
  try {
    g_pending_attributed_out_of_memory.emplace(error);
  } catch (...) {
    g_pending_attributed_out_of_memory.reset();
  }
  throw error;
}

}  // namespace cudf::rust::memory

void set_error(std::string const& msg)
{
  // Explicit validation paths do not pass their return status through this
  // helper; the caller's returned status is authoritative in Rust. Exception
  // paths use set_exception_detail instead so their allocation facts are kept.
  g_error.detail                 = {};
  g_error.detail.status          = CUDF_ERROR_UNKNOWN;
  g_error.detail.failure_source = CUDF_ERROR_FAILURE_SOURCE_UNKNOWN;
  g_error.detail.cuda_error     = k_unknown_cuda_error;
  copy_error_message(g_error.detail, msg.c_str());
  g_error.has_error = true;
}

void set_error(char const* msg)
{
  g_error.detail                 = {};
  g_error.detail.status          = CUDF_ERROR_UNKNOWN;
  g_error.detail.failure_source = CUDF_ERROR_FAILURE_SOURCE_UNKNOWN;
  g_error.detail.cuda_error     = k_unknown_cuda_error;
  copy_error_message(g_error.detail, msg);
  g_error.has_error = true;
}

void set_error(cudf_status_t status, char const* msg) noexcept
{
  set_exception_detail(status, msg);
}

extern "C" {
cudf_error_detail_t const* cudf_last_error_detail(void)
{
  return g_error.has_error ? &g_error.detail : nullptr;
}

char const* cudf_last_error_message(void)
{
  return g_error.has_error ? g_error.detail.message : nullptr;
}

void cudf_clear_error(void)
{
  reset_error_detail();
}

// Not wrapped in CUDF_RUST_TRY, which clears the record this function reads.
cudf_status_t cudf_take_allocation_failure(cudf_error_detail_t* out, int32_t* found)
{
  if (out == nullptr || found == nullptr) { return CUDF_ERROR_INVALID_ARGUMENT; }
  *found = 0;
  if (g_pending_attributed_out_of_memory.has_value()) {
    fill_attributed_detail(*out, *g_pending_attributed_out_of_memory);
    g_pending_attributed_out_of_memory.reset();
    *found = 1;
  }
  return CUDF_SUCCESS;
}
}  // extern "C"

namespace {
cudf_status_t translate_attributed_exception(
  cudf::rust::memory::attributed_out_of_memory const& error) noexcept
{
  fill_attributed_detail(g_error.detail, error);
  g_error.has_error = true;
  return CUDF_ERROR_OUT_OF_MEMORY;
}

cudf_status_t translate_exception_impl(cudf_status_t runtime_error_status)
{
  auto pending = std::exchange(g_pending_attributed_out_of_memory, std::nullopt);
  try {
    throw;
  } catch (cudf::rust::memory::attributed_out_of_memory const& e) {
    return translate_attributed_exception(e);
  } catch (cudf::rust::invariant_error const& e) {
    set_exception_detail(CUDF_ERROR_INVARIANT_VIOLATION, e.what());
    return CUDF_ERROR_INVARIANT_VIOLATION;
  } catch (rmm::out_of_memory const& e) {
    // A generic RMM exception does not identify which limiting resource
    // failed. Only an owner-attributed exception may claim physical or
    // reservation-limit provenance at this boundary.
    set_exception_detail(CUDF_ERROR_OUT_OF_MEMORY, e.what());
    return CUDF_ERROR_OUT_OF_MEMORY;
  } catch (rmm::bad_alloc const& e) {
    set_exception_detail(CUDF_ERROR_OUT_OF_MEMORY, e.what());
    return CUDF_ERROR_OUT_OF_MEMORY;
  } catch (cudf::fatal_cuda_error const& e) {
    set_exception_detail(CUDF_ERROR_FATAL_CUDA,
                         e.what(),
                         CUDF_ERROR_FAILURE_SOURCE_UNKNOWN,
                         0,
                         0,
                         0,
                         0,
                         0,
                         static_cast<std::int32_t>(e.error_code()));
    return CUDF_ERROR_FATAL_CUDA;
  } catch (cudf::cuda_error const& e) {
    // CUB's environment API converts every exception from the memory resource
    // into cudaErrorMemoryAllocation (NVIDIA/cudf#25993), so the attributed
    // failure raised on this thread is the cause.
    if (e.error_code() == cudaErrorMemoryAllocation && pending.has_value()) {
      return translate_attributed_exception(*pending);
    }
    set_exception_detail(CUDF_ERROR_CUDA,
                         e.what(),
                         CUDF_ERROR_FAILURE_SOURCE_UNKNOWN,
                         0,
                         0,
                         0,
                         0,
                         0,
                         static_cast<std::int32_t>(e.error_code()));
    return CUDF_ERROR_CUDA;
  } catch (cudf::data_type_error const& e) {
    set_exception_detail(CUDF_ERROR_TYPE, e.what());
    return CUDF_ERROR_TYPE;
  } catch (cudf::logic_error const& e) {
    set_exception_detail(CUDF_ERROR_INVALID_OPERATION, e.what());
    return CUDF_ERROR_INVALID_OPERATION;
  } catch (std::bad_alloc const& e) {
    set_exception_detail(CUDF_ERROR_OUT_OF_MEMORY, e.what());
    return CUDF_ERROR_OUT_OF_MEMORY;
  } catch (std::out_of_range const& e) {
    set_exception_detail(CUDF_ERROR_INDEX, e.what());
    return CUDF_ERROR_INDEX;
  } catch (std::invalid_argument const& e) {
    set_exception_detail(CUDF_ERROR_INVALID_ARGUMENT, e.what());
    return CUDF_ERROR_INVALID_ARGUMENT;
  } catch (std::overflow_error const& e) {
    set_exception_detail(CUDF_ERROR_SIZE_OVERFLOW, e.what());
    return CUDF_ERROR_SIZE_OVERFLOW;
  } catch (std::ios_base::failure const& e) {
    set_exception_detail(CUDF_ERROR_IO, e.what());
    return CUDF_ERROR_IO;
  } catch (std::runtime_error const& e) {
    set_exception_detail(runtime_error_status, e.what());
    return runtime_error_status;
  } catch (std::exception const& e) {
    set_exception_detail(CUDF_ERROR_UNKNOWN, e.what());
    return CUDF_ERROR_UNKNOWN;
  } catch (...) {
    set_exception_detail(CUDF_ERROR_UNKNOWN, "Unknown error");
    return CUDF_ERROR_UNKNOWN;
  }
}
}  // namespace

// Exception-catching helper used by all C shim functions.
// Returns the appropriate cudf_status_t for the caught exception.
cudf_status_t translate_exception() { return translate_exception_impl(CUDF_ERROR_UNKNOWN); }

cudf_status_t translate_io_exception() { return translate_exception_impl(CUDF_ERROR_IO); }

// Macro used throughout the C shim to wrap function bodies.
// Usage:
//   CUDF_RUST_TRY {
//     ... C++ code ...
//     return CUDF_SUCCESS;
//   } CUDF_RUST_CATCH
//
// Defined in `shim_common.h`.
