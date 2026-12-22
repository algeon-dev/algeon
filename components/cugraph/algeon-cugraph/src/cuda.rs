//! Shared cudf CUDA device-entry and fail-closed teardown adapters.
//!
//! cuGraph owners do not maintain independent device health or thread poison:
//! every normal entry and destructor uses cudf's process-lifetime authority.

use std::{ffi::c_void, fmt, ptr};

#[cfg(any(test, feature = "test-hooks"))]
use cudf::testing::device_safety;
use cudf::{
    DeviceId,
    runtime::{
        DeviceEntryGuard, DeviceFaultKind, DeviceFaultNativeStatus, drop_device_resource as cudf_drop_device_resource,
        quarantine_device_resource, report_device_fault,
    },
};

#[cfg(all(test, feature = "test-hooks"))]
use crate::shim_test_support::cugraph_rs_test_fail_next_device_resource_destroy;
use crate::{
    error::{Error, ErrorKind, Result},
    shim_bindings::{
        CUGRAPH_RS_DESTROY_FATAL_CUDA, CUGRAPH_RS_DESTROY_SUCCESS, CUGRAPH_RS_DEVICE_RESOURCE_BFS_PREDICATE_RESULT,
        CUGRAPH_RS_DEVICE_RESOURCE_CENTRALITY_RESULT, CUGRAPH_RS_DEVICE_RESOURCE_CLUSTERING_RESULT,
        CUGRAPH_RS_DEVICE_RESOURCE_CORE_RESULT, CUGRAPH_RS_DEVICE_RESOURCE_DEGREES_RESULT,
        CUGRAPH_RS_DEVICE_RESOURCE_DEVICE_ARRAY, CUGRAPH_RS_DEVICE_RESOURCE_EDGE_CENTRALITY_RESULT,
        CUGRAPH_RS_DEVICE_RESOURCE_EDGELIST, CUGRAPH_RS_DEVICE_RESOURCE_EXTRACT_PATHS_RESULT,
        CUGRAPH_RS_DEVICE_RESOURCE_GRAPH, CUGRAPH_RS_DEVICE_RESOURCE_HIERARCHICAL_CLUSTERING_RESULT,
        CUGRAPH_RS_DEVICE_RESOURCE_HITS_RESULT, CUGRAPH_RS_DEVICE_RESOURCE_INDUCED_SUBGRAPH_RESULT,
        CUGRAPH_RS_DEVICE_RESOURCE_K_CORE_RESULT, CUGRAPH_RS_DEVICE_RESOURCE_LABELING_RESULT,
        CUGRAPH_RS_DEVICE_RESOURCE_LAYOUT_RESULT, CUGRAPH_RS_DEVICE_RESOURCE_PATHS_RESULT,
        CUGRAPH_RS_DEVICE_RESOURCE_RANDOM_WALK_RESULT, CUGRAPH_RS_DEVICE_RESOURCE_RESOURCE_HANDLE,
        CUGRAPH_RS_DEVICE_RESOURCE_RNG_STATE, CUGRAPH_RS_DEVICE_RESOURCE_RUNTIME_RESOURCE_HANDLE,
        CUGRAPH_RS_DEVICE_RESOURCE_SAMPLE_RESULT, CUGRAPH_RS_DEVICE_RESOURCE_SIMILARITY_RESULT,
        CUGRAPH_RS_DEVICE_RESOURCE_TRIANGLE_COUNT_RESULT, CUGRAPH_RS_DEVICE_RESOURCE_VERTEX_PAIRS,
        cugraph_rs_destroy_device_resource, cugraph_rs_destroy_status_t, cugraph_rs_device_resource_kind_t,
    },
};

/// Typed local-shim discriminator for every device-bound cuGraph owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum DeviceResourceKind {
    SimilarityResult = CUGRAPH_RS_DEVICE_RESOURCE_SIMILARITY_RESULT,
    VertexPairs = CUGRAPH_RS_DEVICE_RESOURCE_VERTEX_PAIRS,
    RngState = CUGRAPH_RS_DEVICE_RESOURCE_RNG_STATE,
    CoreResult = CUGRAPH_RS_DEVICE_RESOURCE_CORE_RESULT,
    KCoreResult = CUGRAPH_RS_DEVICE_RESOURCE_K_CORE_RESULT,
    DegreesResult = CUGRAPH_RS_DEVICE_RESOURCE_DEGREES_RESULT,
    InducedSubgraphResult = CUGRAPH_RS_DEVICE_RESOURCE_INDUCED_SUBGRAPH_RESULT,
    LayoutResult = CUGRAPH_RS_DEVICE_RESOURCE_LAYOUT_RESULT,
    HierarchicalClusteringResult = CUGRAPH_RS_DEVICE_RESOURCE_HIERARCHICAL_CLUSTERING_RESULT,
    TriangleCountResult = CUGRAPH_RS_DEVICE_RESOURCE_TRIANGLE_COUNT_RESULT,
    RandomWalkResult = CUGRAPH_RS_DEVICE_RESOURCE_RANDOM_WALK_RESULT,
    SampleResult = CUGRAPH_RS_DEVICE_RESOURCE_SAMPLE_RESULT,
    ClusteringResult = CUGRAPH_RS_DEVICE_RESOURCE_CLUSTERING_RESULT,
    Edgelist = CUGRAPH_RS_DEVICE_RESOURCE_EDGELIST,
    Graph = CUGRAPH_RS_DEVICE_RESOURCE_GRAPH,
    BfsPredicateResult = CUGRAPH_RS_DEVICE_RESOURCE_BFS_PREDICATE_RESULT,
    PathsResult = CUGRAPH_RS_DEVICE_RESOURCE_PATHS_RESULT,
    ExtractPathsResult = CUGRAPH_RS_DEVICE_RESOURCE_EXTRACT_PATHS_RESULT,
    RuntimeResourceHandle = CUGRAPH_RS_DEVICE_RESOURCE_RUNTIME_RESOURCE_HANDLE,
    ResourceHandle = CUGRAPH_RS_DEVICE_RESOURCE_RESOURCE_HANDLE,
    CentralityResult = CUGRAPH_RS_DEVICE_RESOURCE_CENTRALITY_RESULT,
    EdgeCentralityResult = CUGRAPH_RS_DEVICE_RESOURCE_EDGE_CENTRALITY_RESULT,
    HitsResult = CUGRAPH_RS_DEVICE_RESOURCE_HITS_RESULT,
    LabelingResult = CUGRAPH_RS_DEVICE_RESOURCE_LABELING_RESULT,
    DeviceArray = CUGRAPH_RS_DEVICE_RESOURCE_DEVICE_ARRAY,
}

struct NativeDestroyFailure {
    status: cugraph_rs_destroy_status_t,
    cuda_status: i32,
}

impl fmt::Display for NativeDestroyFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "native cuGraph teardown failed with status {} and CUDA status {}",
            self.status, self.cuda_status
        )
    }
}

fn map_cudf_device_error(error: cudf::Error, operation: &'static str) -> Error {
    Error::new(ErrorKind::InvalidState, operation)
        .with_message("cudf device-entry safety policy rejected cuGraph work")
        .with_context("cudf_code", error.code().to_string())
        .with_context("cudf_operation", error.operation().to_string())
        .with_context("cudf_message", error.message().to_string())
        .set_source(error)
        .set_persistent()
}

fn validated_device(device: i32, operation: &'static str) -> Result<DeviceId> {
    let physical = usize::try_from(device).ok().and_then(|ordinal| DeviceId::new(ordinal).ok());
    #[cfg(any(test, feature = "test-hooks"))]
    let physical = physical.or_else(|| device_safety::injected_device_id(device));
    physical.ok_or_else(|| {
        Error::new(ErrorKind::InvalidInput, operation)
            .with_message("invalid CUDA owner-device ordinal")
            .with_context("device", device.to_string())
    })
}

/// cuGraph-local wrapper around cudf's host-thread device-entry proof.
#[derive(Debug)]
pub(crate) struct DeviceGuard {
    _inner: DeviceEntryGuard,
}

impl DeviceGuard {
    /// Temporarily enter an immutable owner's CUDA device on this host thread.
    /// This never migrates a query or a device allocation.
    pub(crate) fn enter_owner_device(target: i32, operation: &'static str) -> Result<Self> {
        let device = validated_device(target, operation)?;
        let inner =
            DeviceEntryGuard::enter(device, operation).map_err(|error| map_cudf_device_error(error, operation))?;
        Ok(Self { _inner: inner })
    }
}

/// Consume one cuGraph pointer and use cudf's owner-device teardown policy.
pub(crate) fn drop_device_resource<T>(
    raw: &mut *mut T,
    device: i32,
    operation: &'static str,
    kind: DeviceResourceKind,
) {
    let Ok(device) = validated_device(device, operation) else {
        // The ordinal was captured from a previously validated owner. If it is
        // no longer valid, fail closed without crossing FFI.
        *raw = ptr::null_mut();
        return;
    };
    cudf_drop_device_resource(raw, device, operation, |owned| {
        let mut cuda_status = 0;
        // SAFETY: cudf's teardown authority consumed the unique pointer and
        // proved owner-device entry. The kind matches the pointer's native type,
        // and `cuda_status` is a valid stack out-pointer.
        let status = unsafe {
            cugraph_rs_destroy_device_resource(
                owned.cast::<c_void>(),
                kind as cugraph_rs_device_resource_kind_t,
                &mut cuda_status,
            )
        };
        if status == CUGRAPH_RS_DESTROY_SUCCESS {
            return;
        }
        if status == CUGRAPH_RS_DESTROY_FATAL_CUDA {
            report_device_fault(
                device,
                DeviceFaultKind::FatalDeviceOperation,
                operation,
                Some(DeviceFaultNativeStatus::Cuda(cuda_status)),
            );
        }
        quarantine_device_resource(device, operation, &NativeDestroyFailure { status, cuda_status });
    });
}

pub(crate) fn quarantine_device_drop(operation: &'static str, device: i32, reason: &dyn fmt::Display) {
    if let Ok(device) = validated_device(device, operation) {
        quarantine_device_resource(device, operation, reason);
    }
}

#[cfg(all(test, feature = "test-hooks"))]
pub(crate) fn fail_next_fatal_device_resource_destroy(cuda_status: i32) {
    // SAFETY: the native test hook stores two scalar values in thread-local
    // state and retains no Rust pointers.
    unsafe { cugraph_rs_test_fail_next_device_resource_destroy(CUGRAPH_RS_DESTROY_FATAL_CUDA, cuda_status) };
}
