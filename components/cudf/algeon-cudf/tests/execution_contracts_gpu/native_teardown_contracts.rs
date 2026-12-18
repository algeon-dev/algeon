use std::sync::Arc;

use cudf::{
    DataFrame, ErrorCode, Exec, ParquetReadOptions, Runtime,
    core::Table,
    io::parquet::{ParquetTableWriteOptions, write_parquet},
    runtime::{DeviceEntryGuard, DeviceFaultKind, DeviceFaultNativeStatus, DeviceHealthStatus},
    testing::device_safety::{DeviceEntryTestCall, DeviceSafetyTestScope},
};
use cudf_sys::test_support::cudf_test_fail_next_provenance_destroy;

#[test]
fn fatal_native_owner_destroy_failures_never_abort_and_poison_is_sticky() {
    let runtime = Runtime::new().expect("runtime");
    let column = runtime.column_from_slice(&[1_i32, 2, 3]).expect("column");
    let table =
        Table::from_columns(vec![runtime.column_from_slice(&[4_i32, 5, 6]).expect("table column")]).expect("table");
    let parquet_dir = tempfile::TempDir::new().expect("Parquet temp dir");
    let parquet_path = parquet_dir.path().join("device-health.parquet");
    let parquet_options = ParquetTableWriteOptions::builder().filepath(&parquet_path).column_names(&["value"]).build();
    write_parquet(&table, &parquet_options).expect("Parquet fixture");
    let scalar = runtime.scalar(7_i32).expect("scalar");
    let buffer = runtime.device_buffer(64).expect("device buffer");
    let device = runtime.device();
    let scope =
        DeviceSafetyTestScope::install((0..4).map(|_| DeviceEntryTestCall::GetDevice {
            status: cudf_sys::CUDF_SUCCESS,
            device: device.ordinal() as i32,
        }));

    unsafe { cudf_test_fail_next_provenance_destroy(cudf_sys::CUDF_ERROR_FATAL_CUDA) };
    drop(column);
    unsafe { cudf_test_fail_next_provenance_destroy(cudf_sys::CUDF_ERROR_FATAL_CUDA) };
    drop(table);
    unsafe { cudf_test_fail_next_provenance_destroy(cudf_sys::CUDF_ERROR_FATAL_CUDA) };
    drop(scalar);
    unsafe { cudf_test_fail_next_provenance_destroy(cudf_sys::CUDF_ERROR_FATAL_CUDA) };
    drop(buffer);

    let snapshot = scope.health_snapshot(device);
    assert_eq!(snapshot.status(), DeviceHealthStatus::Unhealthy);
    assert_eq!(snapshot.fault_count(), 4);
    assert_eq!(snapshot.quarantined_teardown_count(), 4);
    let first = snapshot.first_fault().expect("fatal teardown records first fault");
    assert_eq!(first.kind(), DeviceFaultKind::FatalDeviceOperation);
    assert_eq!(first.operation(), "Column::drop");
    assert_eq!(first.native_status(), Some(DeviceFaultNativeStatus::Cudf(cudf_sys::CUDF_ERROR_FATAL_CUDA)));

    let error = DeviceEntryGuard::enter(device, "native_teardown_contract::later_work")
        .expect_err("fatal teardown must permanently reject later device work");
    assert_eq!(error.code(), ErrorCode::FatalCuda);
    let compute_error =
        runtime.column_from_slice(&[8_i32, 9]).expect_err("unhealthy device must reject later compute before FFI");
    assert_eq!(compute_error.code(), ErrorCode::FatalCuda);
    let parquet_error = DataFrame::read_parquet(
        ParquetReadOptions::builder().filepath(&parquet_path).with_runtime(&runtime).build(),
        Exec::RETAINED,
    )
    .expect_err("unhealthy device must reject later Parquet decode before FFI");
    assert_eq!(parquet_error.code(), ErrorCode::FatalCuda);
    let memory_resource_error = runtime
        .memory_resource()
        .with_failure_callback(Arc::new(|_| {}))
        .expect_err("unhealthy device must reject later memory-resource creation before FFI");
    assert_eq!(memory_resource_error.code(), ErrorCode::FatalCuda);
    assert_eq!(scope.health_snapshot(device).rejected_operation_count(), 4);
    assert_eq!(scope.remaining_call_count(), 0);
}

mod host_move_completion {
    use cudf::{DataFrame, HostMoveError, PinnedSlabPool, Runtime, testing::device_safety::DeviceSafetyTestScope};
    use cudf_sys::test_support::{cudf_test_stream_allow_synchronize, cudf_test_stream_fail_synchronize};

    /// Fails every stream synchronization until dropped.
    struct FailedSynchronization;

    impl FailedSynchronization {
        fn arm() -> Self {
            unsafe { cudf_test_stream_fail_synchronize() };
            Self
        }
    }

    impl Drop for FailedSynchronization {
        fn drop(&mut self) {
            unsafe { cudf_test_stream_allow_synchronize() };
        }
    }

    fn frame(runtime: &Runtime) -> DataFrame {
        let values = (0..100_000i64).collect::<Vec<_>>();
        let words = values.iter().map(|value| value.to_string()).collect::<Vec<_>>();
        let words = words.iter().map(String::as_str).collect::<Vec<_>>();
        DataFrame::from_series([("v", runtime.series(&values).unwrap()), ("w", runtime.series(&words).unwrap())])
            .unwrap()
    }

    #[test]
    fn move_to_host_quarantines_device_and_slabs_when_synchronization_fails() {
        let scope = DeviceSafetyTestScope::install([]);
        let runtime = Runtime::new().unwrap();
        let pool = PinnedSlabPool::new(64 * 1024, 64 * 1024, 64 * 1024 * 1024).unwrap();
        let frame = frame(&runtime);
        let slab_bytes = frame.host_slab_bytes(&pool).unwrap();
        let failure = FailedSynchronization::arm();
        let Err(HostMoveError::Quarantined(_)) = frame.move_to_host(&pool) else {
            panic!("an unproven copy must quarantine the move");
        };
        drop(failure);
        assert_eq!(scope.health_snapshot(runtime.device()).quarantined_teardown_count(), 2);
        let usage = pool.usage();
        assert_eq!(usage.quarantined_bytes, slab_bytes, "no slab of the failed move returns to the pool");
        assert_eq!(usage.leased_bytes, 0);
    }

    #[test]
    fn to_device_quarantines_device_and_slabs_when_synchronization_fails() {
        let scope = DeviceSafetyTestScope::install([]);
        let runtime = Runtime::new().unwrap();
        let pool = PinnedSlabPool::new(64 * 1024, 64 * 1024, 64 * 1024 * 1024).unwrap();
        let host = frame(&runtime).move_to_host(&pool).unwrap();
        let slab_bytes = host.slab_bytes();
        let failure = FailedSynchronization::arm();
        host.to_device().expect_err("an unproven restore must fail");
        drop(failure);
        assert_eq!(scope.health_snapshot(runtime.device()).quarantined_teardown_count(), 2);
        drop(host);
        let usage = pool.usage();
        assert_eq!(usage.quarantined_bytes, slab_bytes, "the slabs of a failed restore never return to the pool");
        assert_eq!(usage.leased_bytes, 0);
    }
}
