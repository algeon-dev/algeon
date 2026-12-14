# Fails when the linked shim instantiates RMM's per-device resource singleton.
# The version script keeps that copy local, so a current-resource read inside
# the shim sees RMM's initial resource instead of the device adaptor installed
# through cudf_rust_rmm_interop. Default `mr` arguments of libcudf and RMM
# calls are the usual source.
#
# Inputs: NM (nm executable) and LIBRARY (the linked libcudf_rust).

execute_process(
  COMMAND "${NM}" -C "${LIBRARY}"
  OUTPUT_VARIABLE symbols
  ERROR_VARIABLE nm_error
  RESULT_VARIABLE nm_result
)
if(NOT nm_result EQUAL 0)
  message(FATAL_ERROR "nm failed on ${LIBRARY}: ${nm_error}")
endif()

string(REGEX MATCHALL "[^\n]*rmm::[^\n]*(get_ref_map|ref_map_lock|initial_resource)\\(\\)[^\n]*"
       private_copies "${symbols}"
)
if(private_copies)
  list(JOIN private_copies "\n  " listed)
  message(
    FATAL_ERROR
      "${LIBRARY} holds a private copy of RMM's per-device resource singleton:\n  ${listed}\n"
      "Pass the owning stream and resource explicitly instead of relying on a default argument; "
      "`nm -C` on the object files shows which translation unit instantiates it."
  )
endif()
