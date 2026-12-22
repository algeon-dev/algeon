#pragma once

#include "error_detail.h"

#include <cudf_rust/error_boundary.hpp>

#include <rmm/error.hpp>

#include <algorithm>
#include <cstring>
#include <exception>
#include <new>

namespace cugraph_rs {

inline cugraph_error_code_t record_error(cugraph_rs_error_detail_t* error,
                                         cugraph_error_code_t code,
                                         char const* message) noexcept
{
  auto const length = std::min(std::strlen(message), sizeof(error->message) - 1);
  std::memcpy(error->message, message, length);
  error->message[length] = '\0';
  return code;
}

// The exception boundary of every shim entry point that reports a failure
// payload. `error` is reset before `body` runs, so a success leaves it in the
// "no failure" state.
template <typename Body>
cugraph_error_code_t with_error_detail(cugraph_rs_error_detail_t* error,
                                       char const* unknown_failure,
                                       Body&& body) noexcept
{
  if (error == nullptr) { return CUGRAPH_INVALID_INPUT; }
  *error = {};
  error->allocation_source = CUGRAPH_ALLOCATION_SOURCE_UNKNOWN;
  error->failure_source = CUGRAPH_ERROR_FAILURE_SOURCE_UNKNOWN;
  error->cuda_error = -1;
  try {
    return body();
  } catch (cudf::rust::memory::attributed_out_of_memory const& failure) {
    auto const identity = failure.identity();
    error->allocation_source = CUGRAPH_ALLOCATION_SOURCE_RMM_OUT_OF_MEMORY;
    switch (failure.source()) {
      case CUDF_MEMORY_FAILURE_SOURCE_PHYSICAL: error->failure_source = CUGRAPH_ERROR_FAILURE_SOURCE_PHYSICAL; break;
      case CUDF_MEMORY_FAILURE_SOURCE_RESERVATION_LIMIT: error->failure_source = CUGRAPH_ERROR_FAILURE_SOURCE_RESERVATION_LIMIT; break;
      default: break;
    }
    error->domain_id = identity.primary_id;
    error->member_id = identity.secondary_id;
    error->generation = identity.generation;
    error->requested_bytes = failure.requested_bytes();
    error->alignment = failure.alignment();
    error->cuda_error = failure.cuda_error();
    return record_error(error, CUGRAPH_ALLOC_ERROR, failure.what());
  } catch (rmm::out_of_memory const& failure) {
    error->allocation_source = CUGRAPH_ALLOCATION_SOURCE_RMM_OUT_OF_MEMORY;
    return record_error(error, CUGRAPH_ALLOC_ERROR, failure.what());
  } catch (rmm::bad_alloc const& failure) {
    error->allocation_source = CUGRAPH_ALLOCATION_SOURCE_RMM_BAD_ALLOC;
    return record_error(error, CUGRAPH_ALLOC_ERROR, failure.what());
  } catch (std::bad_alloc const& failure) {
    error->allocation_source = CUGRAPH_ALLOCATION_SOURCE_STD_BAD_ALLOC;
    return record_error(error, CUGRAPH_ALLOC_ERROR, failure.what());
  } catch (std::exception const& failure) {
    return record_error(error, CUGRAPH_UNKNOWN_ERROR, failure.what());
  } catch (...) {
    return record_error(error, CUGRAPH_UNKNOWN_ERROR, unknown_failure);
  }
}

}  // namespace cugraph_rs
