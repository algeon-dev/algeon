# Injected after project(NVForest) through CMAKE_PROJECT_NVForest_INCLUDE.
# nvForest 26.12 allocates GPU forest buffers from the CUDA default memory pool;
# the patch routes them through the per-device RMM resource so forest import
# draws on the query domain's reservation. cuML fetches nvForest from the
# release branch named by its RAPIDS_BRANCH file, so a branch update that
# conflicts with the patch stops the configure here instead of producing an
# unpatched libnvforest.so.
set(_nvforest_patch "${CMAKE_CURRENT_LIST_DIR}/../patches/nvforest-device-buffer-rmm.patch")
file(REAL_PATH "${CMAKE_CURRENT_SOURCE_DIR}/.." _nvforest_source)
file(REAL_PATH "${CMAKE_BINARY_DIR}/_deps" _nvforest_deps)
cmake_path(IS_PREFIX _nvforest_deps "${_nvforest_source}" NORMALIZE _nvforest_in_build_tree)
if(NOT _nvforest_in_build_tree)
  message(FATAL_ERROR "nvForest source '${_nvforest_source}' is outside '${_nvforest_deps}'; refusing to patch a shared checkout")
endif()
# A tree patched by an earlier configure passes the reverse check and is left as is.
execute_process(COMMAND git -C "${_nvforest_source}" apply --check --reverse "${_nvforest_patch}"
                RESULT_VARIABLE _nvforest_applied OUTPUT_QUIET ERROR_QUIET)
if(NOT _nvforest_applied EQUAL 0)
  execute_process(COMMAND git -C "${_nvforest_source}" apply --check "${_nvforest_patch}"
                  RESULT_VARIABLE _nvforest_applicable)
  if(NOT _nvforest_applicable EQUAL 0)
    message(FATAL_ERROR "nvForest RMM allocation patch does not apply to '${_nvforest_source}'; rebase '${_nvforest_patch}' onto the fetched nvForest revision")
  endif()
  execute_process(COMMAND git -C "${_nvforest_source}" apply "${_nvforest_patch}" COMMAND_ERROR_IS_FATAL ANY)
endif()
