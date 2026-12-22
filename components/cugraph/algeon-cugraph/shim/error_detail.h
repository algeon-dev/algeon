#pragma once

#include <cugraph_c/error.h>

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Caller-owned failure payload. No upstream error owner or thread-local state is retained.
typedef struct {
  cugraph_allocation_source_t allocation_source;
  cugraph_error_failure_source_t failure_source;
  uint64_t domain_id;
  uint64_t member_id;
  uint64_t generation;
  uint64_t requested_bytes;
  uint64_t alignment;
  int32_t cuda_error;
  char message[512];
} cugraph_rs_error_detail_t;

#ifdef __cplusplus
}
#endif
