use std::{
    ffi::CStr,
    mem::{align_of, offset_of, size_of},
    os::raw::c_char,
    ptr,
};

use cudf_sys::test_support;

use crate::{
    helpers::*,
    support::{
        OwnedMemoryResource, OwnedStream, last_error_message, last_exec_mr_raw, required_exec_options, run_named_cases,
    },
};

fn io_exec_options() -> (OwnedStream, OwnedMemoryResource, cudf_sys::cudf_exec_options_t) {
    let stream = OwnedStream::new();
    let mr = OwnedMemoryResource::new_test_stats();
    let borrowed_stream = stream.borrowed();
    let borrowed_mr = mr.borrowed();
    let exec = required_exec_options(&borrowed_stream, &borrowed_mr);
    (stream, mr, exec)
}

#[test]
fn test_parquet_pruning_evidence_ffi_layout() {
    type Evidence = cudf_sys::cudf_io_parquet_pruning_evidence_t;

    assert_eq!(size_of::<Evidence>(), 40);
    assert_eq!(align_of::<Evidence>(), 8);
    assert_eq!(offset_of!(Evidence, input_row_groups), 0);
    assert_eq!(offset_of!(Evidence, has_row_groups_after_stats_filter), 8);
    assert_eq!(offset_of!(Evidence, row_groups_after_stats_filter), 16);
    assert_eq!(offset_of!(Evidence, has_row_groups_after_bloom_filter), 24);
    assert_eq!(offset_of!(Evidence, row_groups_after_bloom_filter), 32);
}

#[test]
fn test_error_detail_ffi_layout() {
    type Detail = cudf_sys::cudf_error_detail_t;

    assert_eq!(size_of::<Detail>(), 568);
    assert_eq!(align_of::<Detail>(), 8);
    assert_eq!(offset_of!(Detail, status), 0);
    assert_eq!(offset_of!(Detail, failure_source), 4);
    assert_eq!(offset_of!(Detail, domain_id), 8);
    assert_eq!(offset_of!(Detail, member_id), 16);
    assert_eq!(offset_of!(Detail, generation), 24);
    assert_eq!(offset_of!(Detail, requested_bytes), 32);
    assert_eq!(offset_of!(Detail, alignment), 40);
    assert_eq!(offset_of!(Detail, cuda_error), 48);
    assert_eq!(offset_of!(Detail, message), 52);
    assert_eq!(size_of::<[c_char; cudf_sys::CUDF_ERROR_MESSAGE_CAPACITY as usize]>(), 512);
}

fn test_table_view_null_handle_clears_out() {
    let mut out = std::ptr::dangling_mut::<cudf_sys::cudf_table_view_handle_state>();
    let status = unsafe { cudf_sys::cudf_table_view(ptr::null_mut(), &mut out) };

    assert_eq!(status, cudf_sys::CUDF_ERROR_NULL);
    assert!(out.is_null());
}

fn test_io_read_parquet_missing_file_clears_out() {
    let (_stream, _mr, exec) = io_exec_options();
    let path = unique_missing_path("parquet");
    let mut out_table = std::ptr::dangling_mut::<cudf_sys::cudf_table_handle_state>();
    let mut out_names = std::ptr::dangling_mut::<*mut c_char>();
    let mut out_num_names = -1;
    let mut pruning_evidence = cudf_sys::cudf_io_parquet_pruning_evidence_t {
        input_row_groups: -99,
        has_row_groups_after_stats_filter: -99,
        row_groups_after_stats_filter: -99,
        has_row_groups_after_bloom_filter: -99,
        row_groups_after_bloom_filter: -99,
    };
    let status = unsafe {
        cudf_sys::cudf_io_read_parquet_with_metadata_filter_ex(
            path.as_ptr(),
            ptr::null_mut(),
            0,
            0,
            0,
            -1,
            ptr::null(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut out_table,
            &mut out_names,
            &mut out_num_names,
            &mut pruning_evidence,
            &exec,
        )
    };

    assert_eq!(status, cudf_sys::CUDF_ERROR_IO);
    assert!(out_table.is_null());
    assert!(out_names.is_null());
    assert_eq!(out_num_names, 0);
}

fn test_io_read_parquet_from_host_buffer_invalid_args_clear_out() {
    let (_stream, _mr, exec) = io_exec_options();
    let mut out_table = std::ptr::dangling_mut::<cudf_sys::cudf_table_handle_state>();
    let mut out_names = std::ptr::dangling_mut::<*mut c_char>();
    let mut out_num_names = -1;
    let mut pruning_evidence = cudf_sys::cudf_io_parquet_pruning_evidence_t {
        input_row_groups: -99,
        has_row_groups_after_stats_filter: -99,
        row_groups_after_stats_filter: -99,
        has_row_groups_after_bloom_filter: -99,
        row_groups_after_bloom_filter: -99,
    };
    let status = unsafe {
        cudf_sys::cudf_io_read_parquet_from_host_buffer_with_metadata_filter_ex(
            ptr::null_mut(),
            16,
            ptr::null_mut(),
            0,
            0,
            0,
            -1,
            ptr::null_mut(),
            0,
            ptr::null_mut(),
            &mut out_table,
            &mut out_names,
            &mut out_num_names,
            &mut pruning_evidence,
            &exec,
        )
    };

    assert_eq!(status, cudf_sys::CUDF_ERROR_NULL);
    assert!(out_table.is_null());
    assert!(out_names.is_null());
    assert_eq!(out_num_names, 0);
}

fn test_io_read_parquet_from_host_buffer_empty_buffer_rejected() {
    let (_stream, _mr, exec) = io_exec_options();
    let bytes = [0u8; 1];
    let mut out_table = std::ptr::dangling_mut::<cudf_sys::cudf_table_handle_state>();
    let mut out_names = std::ptr::dangling_mut::<*mut c_char>();
    let mut out_num_names = -1;
    let mut pruning_evidence = cudf_sys::cudf_io_parquet_pruning_evidence_t {
        input_row_groups: -99,
        has_row_groups_after_stats_filter: -99,
        row_groups_after_stats_filter: -99,
        has_row_groups_after_bloom_filter: -99,
        row_groups_after_bloom_filter: -99,
    };
    let status = unsafe {
        cudf_sys::cudf_io_read_parquet_from_host_buffer_with_metadata_filter_ex(
            bytes.as_ptr().cast(),
            0,
            ptr::null_mut(),
            0,
            0,
            0,
            -1,
            ptr::null_mut(),
            0,
            ptr::null_mut(),
            &mut out_table,
            &mut out_names,
            &mut out_num_names,
            &mut pruning_evidence,
            &exec,
        )
    };

    assert_eq!(status, cudf_sys::CUDF_ERROR_INVALID_OPERATION);
    assert!(out_table.is_null());
    assert!(out_names.is_null());
    assert_eq!(out_num_names, 0);
}

fn test_non_io_runtime_error_maps_to_unknown() {
    let status = unsafe { test_support::cudf_test_throw_runtime_error() };

    assert_eq!(status, cudf_sys::CUDF_ERROR_UNKNOWN);
    assert!(last_error_message().contains("non-io runtime failure"));
}

#[test]
fn test_bad_alloc_maps_to_out_of_memory() {
    let status = unsafe { test_support::cudf_test_throw_bad_alloc() };

    assert_eq!(status, cudf_sys::CUDF_ERROR_OUT_OF_MEMORY);
    assert!(!last_error_message().is_empty());
}

fn test_bad_alloc_publishes_copyable_typed_error_detail() {
    let status = unsafe { test_support::cudf_test_throw_bad_alloc() };
    assert_eq!(status, cudf_sys::CUDF_ERROR_OUT_OF_MEMORY);

    let detail = unsafe {
        let ptr = cudf_sys::cudf_last_error_detail();
        assert!(!ptr.is_null());
        ptr::read(ptr)
    };
    assert_eq!(detail.status, cudf_sys::CUDF_ERROR_OUT_OF_MEMORY);
    assert_eq!(detail.failure_source, cudf_sys::CUDF_ERROR_FAILURE_SOURCE_UNKNOWN);
    assert_eq!(detail.domain_id, 0);
    assert_eq!(detail.member_id, 0);
    assert_eq!(detail.generation, 0);
    assert_eq!(detail.requested_bytes, 0);
    assert_eq!(detail.alignment, 0);
    assert_eq!(detail.cuda_error, -1);
    let message = unsafe { CStr::from_ptr(detail.message.as_ptr()) }.to_string_lossy();
    assert!(!message.is_empty());

    unsafe { cudf_sys::cudf_clear_error() };
    assert!(unsafe { cudf_sys::cudf_last_error_detail() }.is_null());
}

fn test_invalid_argument_maps_to_invalid_argument() {
    let status = unsafe { test_support::cudf_test_throw_invalid_argument() };

    assert_eq!(status, cudf_sys::CUDF_ERROR_INVALID_ARGUMENT);
    assert!(last_error_message().contains("invalid argument"));
}

fn test_shim_invariant_error_publishes_invariant_status_with_unknown_source() {
    let status = unsafe { test_support::cudf_test_throw_invariant_error() };
    assert_eq!(status, cudf_sys::CUDF_ERROR_INVARIANT_VIOLATION);

    let detail = unsafe {
        let ptr = cudf_sys::cudf_last_error_detail();
        assert!(!ptr.is_null());
        ptr::read(ptr)
    };
    assert_eq!(detail.status, cudf_sys::CUDF_ERROR_INVARIANT_VIOLATION);
    assert_eq!(detail.failure_source, cudf_sys::CUDF_ERROR_FAILURE_SOURCE_UNKNOWN);
    let message = unsafe { CStr::from_ptr(detail.message.as_ptr()) }.to_string_lossy();
    assert!(message.contains("ownership invariant from test shim"), "{message}");
}

fn test_owning_handle_size_arithmetic_overflow_is_typed_and_does_not_wrap() {
    let mut out = usize::MAX;

    let add_status = unsafe { test_support::cudf_test_checked_owning_handle_size_add(usize::MAX, 1, &mut out) };
    assert_eq!(add_status, cudf_sys::CUDF_ERROR_SIZE_OVERFLOW);
    assert_eq!(out, 0, "failed checked addition must leave a deterministic output");
    assert!(last_error_message().contains("overflow"));

    out = usize::MAX;
    let mul_status = unsafe { test_support::cudf_test_checked_owning_handle_size_mul(usize::MAX, 2, &mut out) };
    assert_eq!(mul_status, cudf_sys::CUDF_ERROR_SIZE_OVERFLOW);
    assert_eq!(out, 0, "failed checked multiplication must leave a deterministic output");
    assert!(last_error_message().contains("overflow"));
}

fn test_roaring_bitmap64_rejects_malformed_bytes() {
    let (_stream, _mr, exec) = io_exec_options();
    let cases: [&[u8]; 5] = [
        // Shorter than 8-byte bucket count.
        &[0, 0, 0, 0],
        // 1 bucket declared, truncated immediately after count.
        &1_u64.to_le_bytes(),
        // Huge bucket count that must fail before reserving host memory.
        &u64::MAX.to_le_bytes(),
        // Valid empty bitmap followed by trailing garbage byte.
        &[0, 0, 0, 0, 0, 0, 0, 0, 0xFF],
        // Two empty buckets with non-ascending keys (0, 0).
        &[
            2, 0, 0, 0, 0, 0, 0, 0, // num_buckets = 2
            0, 0, 0, 0, // bucket 0 key = 0
            0x3a, 0x30, 0, 0, // serial_cookie_no_runcontainer = 12346
            0, 0, 0, 0, // num_containers = 0
            0, 0, 0, 0, // bucket 1 key = 0 (duplicate!)
            0x3a, 0x30, 0, 0, // serial_cookie_no_runcontainer = 12346
            0, 0, 0, 0, // num_containers = 0
        ],
    ];
    for (idx, bytes) in cases.iter().enumerate() {
        let mut out = std::ptr::dangling_mut::<cudf_sys::cudf_roaring_bitmap64_handle_state>();
        let status = unsafe { cudf_sys::cudf_roaring_bitmap64_create_ex(bytes.as_ptr(), bytes.len(), &mut out, &exec) };
        assert_eq!(status, cudf_sys::CUDF_ERROR_INVALID_ARGUMENT, "case {idx} must reject malformed roaring64 bytes");
        assert!(out.is_null(), "case {idx} must null output handle on error");
    }
}

fn test_io_read_parquet_multi_mixed_all_local_flags_allow_null_profiles() {
    let (_stream, _mr, exec) = io_exec_options();
    let path = unique_missing_path("parquet");
    let mut filepaths = [path.as_ptr()];
    let remote_source_flags = [0_i32];
    let mut out_table = std::ptr::dangling_mut::<cudf_sys::cudf_table_handle_state>();
    let mut out_names = std::ptr::dangling_mut::<*mut c_char>();
    let mut out_num_names = -1;
    let mut evidence = cudf_sys::cudf_io_remote_parquet_read_evidence_t {
        backend: -99,
        fallback_reason: -99,
        supports_device_read: -99,
        device_read_used: -99,
        remote_bytes: -99,
        remote_range_count: -99,
        host_read_bytes: -99,
        host_read_count: -99,
        device_read_bytes: -99,
        device_read_count: -99,
    };
    let mut pruning_evidence = cudf_sys::cudf_io_parquet_pruning_evidence_t {
        input_row_groups: -99,
        has_row_groups_after_stats_filter: -99,
        row_groups_after_stats_filter: -99,
        has_row_groups_after_bloom_filter: -99,
        row_groups_after_bloom_filter: -99,
    };

    let status = unsafe {
        cudf_sys::cudf_io_read_parquet_multi_mixed_with_metadata_filter_ex(
            filepaths.as_mut_ptr(),
            remote_source_flags.as_ptr(),
            ptr::null_mut(),
            filepaths.len() as i32,
            ptr::null_mut(),
            0,
            0,
            ptr::null(),
            0,
            ptr::null(),
            0,
            ptr::null_mut(),
            ptr::null(),
            &mut out_table,
            &mut out_names,
            &mut out_num_names,
            &mut evidence,
            &mut pruning_evidence,
            &exec,
        )
    };

    assert_eq!(status, cudf_sys::CUDF_ERROR_IO);
    assert!(out_table.is_null());
    assert!(out_names.is_null());
    assert_eq!(out_num_names, 0);
    assert_eq!(evidence.backend, 0);
    assert_eq!(evidence.fallback_reason, 1);
    assert_eq!(pruning_evidence.input_row_groups, -1);
}

fn test_io_read_parquet_from_host_buffer_with_metadata_invalid_args_clear_outputs() {
    let (_stream, _mr, exec) = io_exec_options();
    let bytes = [0u8; 8];
    let mut out_table = std::ptr::dangling_mut::<cudf_sys::cudf_table_handle_state>();
    let mut out_names = std::ptr::dangling_mut::<*mut c_char>();
    let mut out_num_names = -1;
    let mut pruning_evidence = cudf_sys::cudf_io_parquet_pruning_evidence_t {
        input_row_groups: -99,
        has_row_groups_after_stats_filter: -99,
        row_groups_after_stats_filter: -99,
        has_row_groups_after_bloom_filter: -99,
        row_groups_after_bloom_filter: -99,
    };
    let status = unsafe {
        cudf_sys::cudf_io_read_parquet_from_host_buffer_with_metadata_filter_ex(
            bytes.as_ptr().cast(),
            bytes.len(),
            ptr::null_mut(),
            -1,
            0,
            0,
            -1,
            ptr::null(),
            0,
            ptr::null_mut(),
            &mut out_table,
            &mut out_names,
            &mut out_num_names,
            &mut pruning_evidence,
            &exec,
        )
    };

    assert_eq!(status, cudf_sys::CUDF_ERROR_INVALID_OPERATION);
    assert!(out_table.is_null());
    assert!(out_names.is_null());
    assert_eq!(out_num_names, 0);
    assert_eq!(pruning_evidence.input_row_groups, -1);
}

fn test_io_write_parquet_negative_num_columns_rejected() {
    let (_stream, _mr, exec) = io_exec_options();
    let col = make_i32_column(&[1, 2]);
    let tbl = make_table_from_one_column(col);
    let tv = make_table_view(tbl);
    let path = unique_missing_path("parquet");

    let status = unsafe { cudf_sys::cudf_io_write_parquet_ex(tv, path.as_ptr(), ptr::null_mut(), -1, 0, -1, &exec) };
    assert_eq!(status, cudf_sys::CUDF_ERROR_INVALID_OPERATION);

    unsafe {
        cudf_sys::cudf_table_view_destroy(tv);
        cudf_sys::cudf_table_destroy(tbl);
    }
}

fn test_io_write_parquet_null_column_name_entry_rejected() {
    let (_stream, _mr, exec) = io_exec_options();
    let col = make_i32_column(&[1, 2]);
    let tbl = make_table_from_one_column(col);
    let tv = make_table_view(tbl);
    let path = unique_missing_path("parquet");
    let mut names = [ptr::null()];

    let status = unsafe { cudf_sys::cudf_io_write_parquet_ex(tv, path.as_ptr(), names.as_mut_ptr(), 1, 0, -1, &exec) };
    assert_eq!(status, cudf_sys::CUDF_ERROR_NULL);

    unsafe {
        cudf_sys::cudf_table_view_destroy(tv);
        cudf_sys::cudf_table_destroy(tbl);
    }
}

fn test_io_write_parquet_ex_uses_explicit_memory_resource_for_writer_temporaries() {
    let target_mr = OwnedMemoryResource::new_test_stats();

    let col = make_i32_column(&[10, 20, 30, 40, 50, 60]);
    let tbl = make_table_from_one_column(col);
    let tv = make_table_view(tbl);
    let path = unique_missing_path("parquet");
    let path_buf = std::path::PathBuf::from(path.as_c_str().to_string_lossy().into_owned());
    let stream = OwnedStream::new();
    let target_stream = stream.borrowed();
    let target_borrowed = target_mr.borrowed();
    let exec = required_exec_options(&target_stream, &target_borrowed);

    let status = unsafe { cudf_sys::cudf_io_write_parquet_ex(tv, path.as_ptr(), ptr::null_mut(), 0, 0, -1, &exec) };

    assert_eq!(status, cudf_sys::CUDF_SUCCESS, "{}", last_error_message());
    assert_eq!(last_exec_mr_raw(), target_mr.raw_device_resource());

    stream.synchronize();
    let _ = std::fs::remove_file(path_buf);
    unsafe {
        cudf_sys::cudf_table_view_destroy(tv);
        cudf_sys::cudf_table_destroy(tbl);
    }
}

fn test_io_read_parquet_invalid_reader_args_clear_outputs() {
    use cudf_sys::{CUDF_ERROR_INVALID_OPERATION, CUDF_ERROR_NULL};

    let (_stream, _mr, exec) = io_exec_options();
    let path = unique_missing_path("parquet");
    let mut null_name = [ptr::null()];
    // (input, column names, num_columns, skip_rows, num_rows, status)
    let cases = [
        ("negative num_columns", ptr::null_mut(), -1, 0, -1, CUDF_ERROR_INVALID_OPERATION),
        ("null column name entry", null_name.as_mut_ptr(), 1, 0, -1, CUDF_ERROR_NULL),
        ("negative skip_rows", ptr::null_mut(), 0, -1, -1, CUDF_ERROR_INVALID_OPERATION),
        ("num_rows below -1", ptr::null_mut(), 0, 0, -2, CUDF_ERROR_INVALID_OPERATION),
    ];
    for (input, columns, num_columns, skip_rows, num_rows, expected) in cases {
        let mut out_table = std::ptr::dangling_mut::<cudf_sys::cudf_table_handle_state>();
        let mut out_names = std::ptr::dangling_mut::<*mut c_char>();
        let mut out_num_names = -1;
        let mut pruning_evidence = cudf_sys::cudf_io_parquet_pruning_evidence_t {
            input_row_groups: -99,
            has_row_groups_after_stats_filter: -99,
            row_groups_after_stats_filter: -99,
            has_row_groups_after_bloom_filter: -99,
            row_groups_after_bloom_filter: -99,
        };
        let status = unsafe {
            cudf_sys::cudf_io_read_parquet_with_metadata_filter_ex(
                path.as_ptr(),
                columns,
                num_columns,
                0,
                skip_rows,
                num_rows,
                ptr::null(),
                0,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut out_table,
                &mut out_names,
                &mut out_num_names,
                &mut pruning_evidence,
                &exec,
            )
        };
        assert_eq!(status, expected, "{input}");
        assert!(out_table.is_null(), "{input}");
        assert!(out_names.is_null(), "{input}");
        assert_eq!(out_num_names, 0, "{input}");
        assert_eq!(pruning_evidence.input_row_groups, -1, "{input}");
        assert_eq!(pruning_evidence.has_row_groups_after_stats_filter, 0, "{input}");
        assert_eq!(pruning_evidence.row_groups_after_stats_filter, -1, "{input}");
        assert_eq!(pruning_evidence.has_row_groups_after_bloom_filter, 0, "{input}");
        assert_eq!(pruning_evidence.row_groups_after_bloom_filter, -1, "{input}");
    }
}

fn test_replace_nulls_policy_rejects_invalid_policy_value() {
    let col = make_i32_column_nullable(&[1, 0, 3], &[true, false, true]);
    let view = make_column_view(col);

    let (_stream, _mr, exec) = io_exec_options();
    let mut out = std::ptr::NonNull::<cudf_sys::cudf_column_handle_state>::dangling().as_ptr();
    let status = unsafe { cudf_sys::cudf_replace_nulls_policy_ex(view, 42, &mut out, &exec) };

    assert_eq!(status, cudf_sys::CUDF_ERROR_INVALID_OPERATION);
    assert!(out.is_null(), "invalid policy must not produce an output column");
    assert!(
        last_error_message().contains("policy"),
        "expected invalid policy error message, got: {}",
        last_error_message()
    );

    unsafe {
        cudf_sys::cudf_column_view_destroy(view);
        cudf_sys::cudf_column_destroy(col);
    }
}

#[test]
fn io_and_dictionary_tests_cases() {
    run_named_cases(&[
        (
            "test_io_read_parquet_from_host_buffer_invalid_args_clear_out",
            test_io_read_parquet_from_host_buffer_invalid_args_clear_out,
        ),
        (
            "test_io_write_parquet_ex_uses_explicit_memory_resource_for_writer_temporaries",
            test_io_write_parquet_ex_uses_explicit_memory_resource_for_writer_temporaries,
        ),
        (
            "test_io_read_parquet_from_host_buffer_empty_buffer_rejected",
            test_io_read_parquet_from_host_buffer_empty_buffer_rejected,
        ),
        (
            "test_io_read_parquet_multi_mixed_all_local_flags_allow_null_profiles",
            test_io_read_parquet_multi_mixed_all_local_flags_allow_null_profiles,
        ),
        (
            "test_io_write_parquet_null_column_name_entry_rejected",
            test_io_write_parquet_null_column_name_entry_rejected,
        ),
        ("test_io_write_parquet_negative_num_columns_rejected", test_io_write_parquet_negative_num_columns_rejected),
        ("test_io_read_parquet_missing_file_clears_out", test_io_read_parquet_missing_file_clears_out),
        (
            "test_io_read_parquet_invalid_reader_args_clear_outputs",
            test_io_read_parquet_invalid_reader_args_clear_outputs,
        ),
        (
            "test_replace_nulls_policy_rejects_invalid_policy_value",
            test_replace_nulls_policy_rejects_invalid_policy_value,
        ),
        (
            "test_io_read_parquet_from_host_buffer_with_metadata_invalid_args_clear_outputs",
            test_io_read_parquet_from_host_buffer_with_metadata_invalid_args_clear_outputs,
        ),
        ("test_invalid_argument_maps_to_invalid_argument", test_invalid_argument_maps_to_invalid_argument),
        ("test_bad_alloc_publishes_copyable_typed_error_detail", test_bad_alloc_publishes_copyable_typed_error_detail),
        ("test_non_io_runtime_error_maps_to_unknown", test_non_io_runtime_error_maps_to_unknown),
        (
            "test_owning_handle_size_arithmetic_overflow_is_typed_and_does_not_wrap",
            test_owning_handle_size_arithmetic_overflow_is_typed_and_does_not_wrap,
        ),
        (
            "test_shim_invariant_error_publishes_invariant_status_with_unknown_source",
            test_shim_invariant_error_publishes_invariant_status_with_unknown_source,
        ),
        ("test_roaring_bitmap64_rejects_malformed_bytes", test_roaring_bitmap64_rejects_malformed_bytes),
        ("test_table_view_null_handle_clears_out", test_table_view_null_handle_clears_out),
    ]);
}
