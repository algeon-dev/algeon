// bindgen input for src/shim_bindings.rs and, with
// CUGRAPH_RS_BINDINGS_TEST_SUPPORT, src/shim_test_support.rs.
#include "edge_count.h"
#include "runtime_resource_handle.h"

#ifdef CUGRAPH_RS_BINDINGS_TEST_SUPPORT
#include "test_support.h"
#endif
