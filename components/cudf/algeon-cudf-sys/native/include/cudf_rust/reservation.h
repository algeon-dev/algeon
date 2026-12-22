#ifndef CUDF_RUST_RESERVATION_H
#define CUDF_RUST_RESERVATION_H

#include "memory_manager.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Opaque handle to one stream-bound query-memory-domain member.
typedef struct cudf_reservation_handle_state* cudf_reservation_handle;

/// Usage of one query memory domain, across all of its members.
typedef struct {
  cudf_memory_resource_usage_t resource;
  uint64_t domain_id;
  uint64_t active_members;
  /// Ceiling requested when the domain was created, in bytes.
  uint64_t ceiling_bytes;
  /// Non-zero while the domain is active.
  int32_t active;
} cudf_query_memory_domain_usage_t;

/// Usage of one query-domain stream member.
typedef struct {
  cudf_memory_resource_usage_t resource;
  uint64_t reservation_id;
  /// Allocations made through the member's direct resource.
  uint64_t direct_total_allocations;
  /// Allocations routed from the device current resource into the member.
  uint64_t routed_total_allocations;
  /// Non-zero while the member is attached to its stream.
  int32_t attached;
} cudf_reservation_usage_t;

cudf_status_t cudf_memory_manager_route_current_resource_raw(cudf_memory_manager_handle manager,
                                                              void* raw_stream,
                                                              cudf_memory_resource_handle resource,
                                                              cudf_current_resource_route_handle* out);
cudf_status_t cudf_reservation_usage(cudf_reservation_handle reservation,
                                     cudf_reservation_usage_t* out);
/// Usage of the query memory domain the member belongs to, across all of the
/// domain's members.
cudf_status_t cudf_reservation_query_domain_usage(cudf_reservation_handle reservation,
                                                  cudf_query_memory_domain_usage_t* out);
cudf_status_t cudf_reservation_detach(cudf_reservation_handle reservation);

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_RESERVATION_H
