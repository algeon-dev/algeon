use std::ptr;

use super::*;

fn test_dictionary_encode_ex_uses_explicit_memory_resource() {
    let target_mr = OwnedMemoryResource::new_test_stats();

    let col = make_i32_column(&[3, 1, 3, 2, 4, 2, 1, 5]);
    let view = make_column_view(col);
    let stream = OwnedStream::new();
    let target_stream = stream.borrowed();
    let target_borrowed = target_mr.borrowed();
    let exec = required_exec_options(&target_stream, &target_borrowed);
    let target_before = target_mr.allocation_count();

    let mut out: cudf_sys::cudf_column_handle = ptr::null_mut();
    let status = unsafe { cudf_sys::cudf_dictionary_encode_ex(view, cudf_sys::CUDF_TYPE_INT32, &mut out, &exec) };

    assert_eq!(status, cudf_sys::CUDF_SUCCESS);
    assert!(!out.is_null());
    assert_eq!(last_exec_mr_raw(), target_mr.raw_device_resource());
    assert!(
        target_mr.allocation_count() > target_before,
        "dictionary encode allocations must be charged to the explicit execution memory resource"
    );

    stream.synchronize();
    unsafe {
        cudf_sys::cudf_column_destroy(out);
        cudf_sys::cudf_column_view_destroy(view);
        cudf_sys::cudf_column_destroy(col);
    }
}

pub(super) const CASES: &[(&str, fn())] = &[(
    "dictionary::test_dictionary_encode_ex_uses_explicit_memory_resource",
    test_dictionary_encode_ex_uses_explicit_memory_resource,
)];
