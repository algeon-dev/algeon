#pragma once

// Declarations for hooks that exist only when the shim is compiled with
// CUGRAPH_RS_ENABLE_TEST_HOOKS.

#include "runtime_resource_handle.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Returns 0 on success, 1 for a null argument and 2 when the provider rejects
// the handle.
int32_t cugraph_rs_test_runtime_resource_handle_effective_device_memory(
    cugraph_rs_runtime_resource_handle_t *handle, size_t *out);

// The next destroy on this host thread consumes the owner without crossing the
// upstream void destructor boundary.
void cugraph_rs_test_fail_next_device_resource_destroy(
    cugraph_rs_destroy_status_t status, int32_t cuda_status);

#ifdef __cplusplus
}
#endif
