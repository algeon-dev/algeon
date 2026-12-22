#pragma once

#include "error_detail.h"

#include <cugraph_c/array.h>
#include <cugraph_c/graph.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  size_t count;
  int64_t source;
  int64_t destination;
  size_t multiplicity;
} cugraph_rs_edge_count_result_t;

cugraph_error_code_t cugraph_rs_count_logical_edges(
  void* cuda_stream,
  void* device_memory_resource,
  cugraph_type_erased_device_array_view_t const* sources,
  cugraph_type_erased_device_array_view_t const* destinations,
  cugraph_graph_properties_t properties,
  cugraph_rs_edge_count_result_t* result,
  cugraph_rs_error_detail_t* error);

#ifdef __cplusplus
}
#endif
