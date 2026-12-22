cmake_minimum_required(VERSION 3.30.4 FATAL_ERROR)

# Fetch rapids-cmake with git clone. GitHub rate-limits the codeload zip
# endpoint (429), and git clone uses a separate path that is not rate-limited.
set(rapids-cmake-fetch-via-git ON)
include(../../cudf/cmake/rapids_config.cmake)
include(rapids-cmake)
include(rapids-cuda)
include(rapids-find)
include(rapids-cpm)
rapids_cpm_init()

rapids_cuda_init_architectures(CUDF_RUST)

project(
  CUDF_RUST
  VERSION "${RAPIDS_VERSION}"
  LANGUAGES C CXX CUDA
)

option(CUDF_USE_PER_THREAD_DEFAULT_STREAM "Build with per-thread default stream" OFF)
option(CUDA_STATIC_RUNTIME "Statically link the CUDA runtime" OFF)
option(CUDF_RUST_ENABLE_CLANG_TIDY "Run clang-tidy for cudf-sys/native while building" OFF)
option(CUDF_RUST_ENABLE_TEST_HOOKS "Build the test-only cudf-rust hook ABI" OFF)

if(CUDF_RUST_ENABLE_CLANG_TIDY)
  set(CUDF_RUST_CLANG_TIDY_EXE
      "${CUDF_RUST_CLANG_TIDY_EXE}"
      CACHE FILEPATH "Path to clang-tidy executable used for cudf-sys/native"
  )
  if(NOT CUDF_RUST_CLANG_TIDY_EXE)
    find_program(
      CUDF_RUST_CLANG_TIDY_EXE
      NAMES "clang-tidy"
      DOC "Path to clang-tidy executable used for cudf-sys/native" REQUIRED
    )
  endif()

  if(NOT CUDF_RUST_CLANG_TIDY_CONFIG_FILE)
    set(CUDF_RUST_CLANG_TIDY_CONFIG_FILE "${PROJECT_SOURCE_DIR}/.clang-tidy")
  endif()
  set(CUDF_RUST_CLANG_TIDY_CONFIG_FILE
      "${CUDF_RUST_CLANG_TIDY_CONFIG_FILE}"
      CACHE FILEPATH "Path to the cudf-sys/native clang-tidy configuration"
  )
  if(NOT EXISTS "${CUDF_RUST_CLANG_TIDY_CONFIG_FILE}")
    message(
      FATAL_ERROR
        "cudf-sys/native requires a clang-tidy config file at ${CUDF_RUST_CLANG_TIDY_CONFIG_FILE}"
    )
  endif()

  function(enable_clang_tidy target)
    set_target_properties(
      ${target}
      PROPERTIES CXX_CLANG_TIDY
                   "${CUDF_RUST_CLANG_TIDY_EXE};--config-file=${CUDF_RUST_CLANG_TIDY_CONFIG_FILE};--extra-arg=-Qunused-arguments"
    )
  endfunction()
endif()

rapids_find_package(CUDAToolkit 12.9 REQUIRED)

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_LIBRARIES CUDA::cudart)
check_cxx_source_compiles(
  "#include <cuda_runtime_api.h>
   int main() {
     cudaMemPoolProps props{};
     props.maxSize = 1;
     cudaMemPoolAttr attr = cudaMemPoolAttrMaxPoolSize;
     (void)attr;
     return props.maxSize == 1 ? 0 : 1;
   }"
  CUDF_RUST_HAS_CUDA_MEMPOOL_MAX_SIZE
)
unset(CMAKE_REQUIRED_LIBRARIES)
if(CUDF_RUST_HAS_CUDA_MEMPOOL_MAX_SIZE)
  add_compile_definitions(CUDF_RUST_HAS_CUDA_MEMPOOL_MAX_SIZE=1)
else()
  add_compile_definitions(CUDF_RUST_HAS_CUDA_MEMPOOL_MAX_SIZE=0)
endif()
message(STATUS "CUDA private-pool max-size API declarations: ${CUDF_RUST_HAS_CUDA_MEMPOOL_MAX_SIZE}")

if(CUDF_USE_PER_THREAD_DEFAULT_STREAM)
  add_compile_definitions(CUDA_API_PER_THREAD_DEFAULT_STREAM CUDF_USE_PER_THREAD_DEFAULT_STREAM)
endif()

rapids_cmake_build_type("Release")

set(CUDF_SOURCE_DIR "${PROJECT_SOURCE_DIR}/../../cudf/cpp")
include("${CMAKE_CURRENT_LIST_DIR}/cmake/cudf-discovery.cmake")

set(CUDF_RUST_CUDF_BUILD_DIR_CANDIDATE "")
set(CUDF_RUST_CUDF_BUILD_DIR_EXPLICIT OFF)
if(DEFINED ENV{CUDF_CPP_BUILD_DIR})
  set(CUDF_RUST_CUDF_BUILD_DIR_CANDIDATE "$ENV{CUDF_CPP_BUILD_DIR}")
  set(CUDF_RUST_CUDF_BUILD_DIR_EXPLICIT ON)
elseif(EXISTS "${CUDF_SOURCE_DIR}/build/CMakeCache.txt")
  set(CUDF_RUST_CUDF_BUILD_DIR_CANDIDATE "${CUDF_SOURCE_DIR}/build")
endif()

if(DEFINED ENV{CUDF_INSTALL_DIR})
  set(CUDF_INSTALL_DIR
      "$ENV{CUDF_INSTALL_DIR}"
      CACHE STRING "path to libcudf install root"
  )
  set(cudf_ROOT "${CUDF_INSTALL_DIR}")
  list(PREPEND CMAKE_PREFIX_PATH ${CUDF_INSTALL_DIR} "${CUDF_INSTALL_DIR}/lib/cmake" "${CUDF_INSTALL_DIR}/lib64/cmake")
  set(CUDF_RUST_CUDF_DISCOVERY_MODE "install")
  message(STATUS "Using dependencies from libcudf installed path: ${CUDF_INSTALL_DIR}")
elseif(DEFINED ENV{CUDF_CPP_BUILD_DIR})
  set(CUDF_CPP_BUILD_DIR
      "$ENV{CUDF_CPP_BUILD_DIR}"
      CACHE STRING "path to libcudf build root"
  )
  set(cudf_ROOT "${CUDF_CPP_BUILD_DIR}")
  list(PREPEND CMAKE_PREFIX_PATH ${CUDF_CPP_BUILD_DIR} "${CUDF_CPP_BUILD_DIR}/_deps/kvikio-build")
  set(CUDF_RUST_CUDF_DISCOVERY_MODE "build")
  message(STATUS "Using pre-configured libcudf from build path: ${CUDF_CPP_BUILD_DIR}")
else()
  message(FATAL_ERROR "Either CUDF_INSTALL_DIR or CUDF_CPP_BUILD_DIR must be defined.")
endif()

set(CUDF_RUST_CUDF_BUILD_DIR "")
if(CUDF_RUST_CUDF_BUILD_DIR_CANDIDATE
   AND EXISTS "${CUDF_RUST_CUDF_BUILD_DIR_CANDIDATE}/CMakeCache.txt"
)
  set(CUDF_RUST_USE_CUDF_BUILD_DIR_METADATA OFF)
  if(CUDF_RUST_CUDF_DISCOVERY_MODE STREQUAL "build")
    set(CUDF_RUST_USE_CUDF_BUILD_DIR_METADATA ON)
  elseif(CUDF_RUST_CUDF_DISCOVERY_MODE STREQUAL "install")
    cudf_rust_build_dir_metadata_matches_install(
      "${CUDF_RUST_CUDF_BUILD_DIR_CANDIDATE}"
      "${CUDF_INSTALL_DIR}"
      "${CUDF_RUST_CUDF_BUILD_DIR_EXPLICIT}"
      CUDF_RUST_USE_CUDF_BUILD_DIR_METADATA
    )
  endif()

  if(CUDF_RUST_USE_CUDF_BUILD_DIR_METADATA)
    set(CUDF_RUST_CUDF_BUILD_DIR "${CUDF_RUST_CUDF_BUILD_DIR_CANDIDATE}")
    cudf_rust_collect_package_prefixes(
      "${CUDF_RUST_CUDF_BUILD_DIR}/CMakeCache.txt"
      CUDF_RUST_CUDF_BUILD_PACKAGE_PREFIXES
    )
    list(PREPEND CMAKE_PREFIX_PATH ${CUDF_RUST_CUDF_BUILD_DIR} ${CUDF_RUST_CUDF_BUILD_PACKAGE_PREFIXES}
         "${CUDF_RUST_CUDF_BUILD_DIR}/_deps/kvikio-build"
    )
  endif()
endif()

rapids_find_package(cudf REQUIRED)
find_package(kvikio CONFIG QUIET)

get_target_property(CUDF_CXX_FLAGS cudf::cudf CUDF_CXX_FLAGS)
get_target_property(CUDF_CUDA_FLAGS cudf::cudf CUDF_CUDA_FLAGS)
get_target_property(CUDF_CXX_DEFINITIONS cudf::cudf CUDF_CXX_DEFINITIONS)
get_target_property(CUDF_CUDA_DEFINITIONS cudf::cudf CUDF_CUDA_DEFINITIONS)

if("${CUDF_CXX_FLAGS}" STREQUAL "CUDF_CXX_FLAGS-NOTFOUND")
  set(CUDF_CXX_FLAGS "")
endif()
if("${CUDF_CUDA_FLAGS}" STREQUAL "CUDF_CUDA_FLAGS-NOTFOUND")
  set(CUDF_CUDA_FLAGS "")
endif()
if("${CUDF_CXX_DEFINITIONS}" STREQUAL "CUDF_CXX_DEFINITIONS-NOTFOUND")
  set(CUDF_CXX_DEFINITIONS "")
endif()
if("${CUDF_CUDA_DEFINITIONS}" STREQUAL "CUDF_CUDA_DEFINITIONS-NOTFOUND")
  set(CUDF_CUDA_DEFINITIONS "")
endif()

set(CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS "unknown")
if(DEFINED CUDF_KVIKIO_REMOTE_IO)
  if(CUDF_KVIKIO_REMOTE_IO)
    set(CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS "enabled")
  else()
    set(CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS "disabled")
  endif()
elseif(CUDF_RUST_CUDF_BUILD_DIR AND EXISTS "${CUDF_RUST_CUDF_BUILD_DIR}/CMakeCache.txt")
  cudf_rust_cache_value(
    "${CUDF_RUST_CUDF_BUILD_DIR}/CMakeCache.txt"
    "CUDF_KVIKIO_REMOTE_IO"
    CUDF_RUST_KVIKIO_REMOTE_IO_CACHE
  )
  if(CUDF_RUST_KVIKIO_REMOTE_IO_CACHE MATCHES "^(ON|TRUE|1)$")
    set(CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS "enabled")
  elseif(CUDF_RUST_KVIKIO_REMOTE_IO_CACHE MATCHES "^(OFF|FALSE|0)$")
    set(CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS "disabled")
  endif()
elseif(DEFINED KvikIO_REMOTE_SUPPORT)
  if(KvikIO_REMOTE_SUPPORT)
    set(CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS "enabled")
  else()
    set(CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS "disabled")
  endif()
endif()
if(CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS STREQUAL "enabled" AND NOT TARGET kvikio::kvikio)
  message(
    FATAL_ERROR
      "libcudf reports KvikIO remote IO enabled, but the kvikio::kvikio CMake target was not found"
  )
endif()
message(STATUS "libcudf KvikIO remote IO build status: ${CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS}")

add_library(cudf_rust_rmm_interop SHARED src/rmm_interop_bridge.cpp)

target_include_directories(
  cudf_rust_rmm_interop
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

set_target_properties(
  cudf_rust_rmm_interop
  PROPERTIES BUILD_RPATH "\$ORIGIN"
             INSTALL_RPATH "\$ORIGIN"
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             POSITION_INDEPENDENT_CODE ON
)

target_compile_options(
  cudf_rust_rmm_interop
  PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_FLAGS}>"
)

target_compile_definitions(
  cudf_rust_rmm_interop
  PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_DEFINITIONS}>"
)

target_link_libraries(cudf_rust_rmm_interop PRIVATE cudf::cudf)
target_link_options(cudf_rust_rmm_interop PRIVATE "-Wl,--no-undefined")

add_library(
  cudf_rust SHARED
  src/error.cpp
  src/handle_provenance.cpp
  src/ast.cpp
  src/arrow_host.cpp
  src/types.cpp
  src/owning_handle.cpp
  src/column.cpp
  src/column_host_layout.cpp
  src/prepared_import.cpp
  src/device_buffer.cpp
  src/table.cpp
  src/scalar.cpp
  src/stream.cpp
  src/event.cpp
  src/memory/allocator_event.cpp
  src/memory/resource.cpp
  src/memory/manager.cpp
  src/memory/reservation.cpp
  src/memory/query_domain.cpp
  src/execution_context.cpp
  src/io_parquet.cpp
  src/sorting.cpp
  src/top_k_float_boundary.cu
  src/partitioning.cpp
  src/filter.cpp
  src/gds.cpp
  src/groupby.cpp
  src/join_hash.cpp
  src/join_conditional.cpp
  src/join_mixed.cpp
  src/join_filter.cpp
  src/join_left_match.cu
  src/lists.cpp
  src/unary.cpp
  src/binary.cpp
  src/decimal_arithmetic.cu
  src/reduction.cpp
  src/concatenate.cpp
  src/reshape.cpp
  src/roaring_bitmap.cu
  src/rolling.cpp
  src/matrix_pack.cu
  src/validation.cu
  src/dictionary.cpp
  src/datetime.cpp
  src/replace.cpp
  src/search.cpp
  src/copying.cpp
  src/strings.cpp
  src/temporal_strings.cu
  src/stream_compaction.cpp
  src/ordered_unique.cu
  src/device.cpp
  src/abi_checks.cpp
  src/c_header_smoke.c
  src/cpp_header_smoke.cpp
)
if(CUDF_RUST_ENABLE_TEST_HOOKS)
  target_sources(
    cudf_rust
    PRIVATE src/test_support.cpp
            src/memory/test_support.cpp
            src/io_test_hooks.cpp
  )
  target_compile_definitions(cudf_rust PRIVATE CUDF_RUST_ENABLE_TEST_HOOKS=1)
endif()
if(CUDF_RUST_ENABLE_CLANG_TIDY)
  enable_clang_tidy(cudf_rust_rmm_interop)
  enable_clang_tidy(cudf_rust)
endif()

target_include_directories(
  cudf_rust
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

set_target_properties(
  cudf_rust
  PROPERTIES BUILD_RPATH "\$ORIGIN"
             INSTALL_RPATH "\$ORIGIN"
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
             POSITION_INDEPENDENT_CODE ON
             INTERFACE_POSITION_INDEPENDENT_CODE ON
)

target_compile_options(
  cudf_rust PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_FLAGS}>"
                    "$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_FLAGS}>"
)

target_compile_definitions(
  cudf_rust PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_DEFINITIONS}>"
                   "$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_DEFINITIONS}>"
)
if(CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS STREQUAL "enabled")
  target_compile_definitions(cudf_rust PRIVATE CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_ENABLED)
elseif(CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_STATUS STREQUAL "disabled")
  target_compile_definitions(cudf_rust PRIVATE CUDF_RUST_LIBCUDF_KVIKIO_REMOTE_IO_DISABLED)
endif()

set(CUDF_RUST_VERSION_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/cmake/cudf-rust.map")
set_property(TARGET cudf_rust APPEND PROPERTY LINK_DEPENDS "${CUDF_RUST_VERSION_SCRIPT}")
target_link_options(
  cudf_rust
  PRIVATE
    "-Wl,--no-undefined"
    "-Wl,--version-script=${CUDF_RUST_VERSION_SCRIPT}"
)
if(NOT CMAKE_NM)
  message(FATAL_ERROR "nm is required to check libcudf_rust for a private RMM resource map")
endif()
add_custom_command(
  TARGET cudf_rust
  POST_BUILD
  COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}" "-DLIBRARY=$<TARGET_FILE:cudf_rust>" -P
          "${CMAKE_CURRENT_SOURCE_DIR}/cmake/check-rmm-resource-map.cmake"
  VERBATIM
)

target_link_libraries(cudf_rust PUBLIC cudf::cudf PRIVATE cudf_rust_rmm_interop)
if(TARGET kvikio::kvikio)
  # libcudf carries KvikIO as a static archive and exports every KvikIO symbol
  # the shim uses. Linking the archive again would give the shim a second
  # `kvikio::defaults` and a second set of bounce-buffer pools that libcudf's
  # own file reads never see, so only the headers come from the target and the
  # symbols bind to libcudf's copy.
  target_include_directories(
    cudf_rust PRIVATE $<TARGET_PROPERTY:kvikio::kvikio,INTERFACE_INCLUDE_DIRECTORIES>
  )
  target_compile_definitions(
    cudf_rust PRIVATE $<TARGET_PROPERTY:kvikio::kvikio,INTERFACE_COMPILE_DEFINITIONS>
  )
  if(TARGET BS::thread_pool)
    target_link_libraries(cudf_rust PRIVATE BS::thread_pool)
  endif()
endif()
target_link_libraries(cudf_rust PRIVATE ${CMAKE_DL_LIBS})

if(CUDA_STATIC_RUNTIME)
  set(CUDF_RUST_CUDA_RUNTIME_MODE "static")
  target_link_libraries(cudf_rust PRIVATE CUDA::cudart_static)
else()
  set(CUDF_RUST_CUDA_RUNTIME_MODE "shared")
  target_link_libraries(cudf_rust PRIVATE CUDA::cudart)
endif()
target_link_libraries(cudf_rust PRIVATE CUDA::cuda_driver)

set(CUDF_RUST_CARGO_LINK_MANIFEST "${CMAKE_CURRENT_BINARY_DIR}/cargo-link.txt")
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/cmake/cargo-link.txt.in" "${CUDF_RUST_CARGO_LINK_MANIFEST}" @ONLY)

install(TARGETS cudf_rust cudf_rust_rmm_interop LIBRARY DESTINATION lib)
# Headers install under include/cudf_rust/. CMake installs update files but
# does not remove outputs that disappeared from the install manifest, so any
# top-level include/*.h left in the prefix is removed here.
install(
  CODE [[
    file(GLOB cudf_rust_legacy_public_headers "${CMAKE_INSTALL_PREFIX}/include/*.h")
    if(cudf_rust_legacy_public_headers)
      file(REMOVE ${cudf_rust_legacy_public_headers})
    endif()
  ]]
)
# Prebuilt discovery compares the installed headers with the crate's, so a
# header that left the source tree (or test_support.h from an earlier
# test-hooks install) must not survive in the prefix.
install(
  CODE [[
    file(REMOVE_RECURSE "${CMAKE_INSTALL_PREFIX}/include/cudf_rust")
  ]]
)
install(DIRECTORY include/cudf_rust/ DESTINATION include/cudf_rust PATTERN "test_support.h" EXCLUDE)
if(CUDF_RUST_ENABLE_TEST_HOOKS)
  install(FILES include/cudf_rust/test_support.h DESTINATION include/cudf_rust)
endif()
install(FILES "${CUDF_RUST_CARGO_LINK_MANIFEST}" DESTINATION share/cudf_rust)
