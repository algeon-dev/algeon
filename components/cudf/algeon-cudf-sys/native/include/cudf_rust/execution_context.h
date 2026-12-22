#ifndef CUDF_RUST_EXECUTION_CONTEXT_H
#define CUDF_RUST_EXECUTION_CONTEXT_H

#include "error.h"
#include "memory_resource.h"
#include "stream.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// When bit 0 of `flags` is set, `device` was explicitly provided by the caller
/// and the shim must switch to it before entering libcudf.
#define CUDF_EXEC_FLAG_DEVICE_EXPLICIT 1u

/// Execution options for compute and host-materialization APIs.
///
/// Set `struct_size` to `sizeof(cudf_exec_options_t)`.
///
/// Execution-sensitive production entry points require a non-NULL options
/// pointer, `CUDF_EXEC_FLAG_DEVICE_EXPLICIT`, a non-NULL `stream`, and a
/// non-NULL `mr`. A NULL options pointer, a clear device flag, or a NULL
/// `stream` / `mr` is rejected.
///
/// `device`:  CUDA device ordinal to execute on.  When
///            `CUDF_EXEC_FLAG_DEVICE_EXPLICIT` is set in `flags`, the shim
///            switches to this device before entering libcudf. Production
///            operation paths reject options with the flag clear.
///
/// `mr` must outlive any outputs allocated through it.
///
/// `parquet_pass_read_limit_bytes` bounds the read and decompression scratch of
/// Parquet reads, which row-group selection alone cannot bound; zero leaves
/// reads unbounded. The rows returned are unchanged. The limit is a hint: a
/// single row group that does not fit within it is still loaded.
typedef struct cudf_exec_options_t {
  size_t struct_size;
  int32_t device;
  uint32_t flags;
  cudf_stream_handle stream;
  cudf_memory_resource_handle mr;
  uint64_t parquet_pass_read_limit_bytes;
} cudf_exec_options_t;

#define CUDF_EXEC_OPTIONS_INITIALIZER \
  {sizeof(cudf_exec_options_t), -1, 0u, NULL, NULL, 0u}

#ifdef __cplusplus
}
#endif

#endif  // CUDF_RUST_EXECUTION_CONTEXT_H
