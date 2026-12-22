use std::{
    fmt,
    marker::PhantomData,
    ptr,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

use cudf::{
    CurrentResourceRouteLease, RawCurrentResourceRouteLease, RawStreamReservationLease, Runtime,
    StreamReservationLease,
    runtime::{BindingExtensionInitError, BindingExtensionLease, DeviceEntryGuard, ExecutionBindingId},
};

use crate::error::{Result, check_cuvs, from_cudf, from_interop, invalid_state};

const CREATE_OPERATION: &str = "CuvsResources::for_runtime";
static NEXT_POOL_MEMBER_ID: AtomicU64 = AtomicU64::new(1);

struct NativeResources {
    raw: AtomicUsize,
    device: cudf::DeviceId,
    stream: usize,
    memory_resource: usize,
    /// Declared last so the RAFT handle is destroyed while the route is installed.
    _current_resource_route: Option<CurrentResourceRouteLease>,
}

// SAFETY: the RAFT handle and the route lease carry no creator-thread identity.
// Every native use holds the binding extension's execution gate and enters the
// recorded device, and `Drop` consumes the handle once.
unsafe impl Send for NativeResources {}
// SAFETY: see the `Send` impl above. Shared access cannot bypass the gate.
unsafe impl Sync for NativeResources {}

impl NativeResources {
    fn create(
        device: cudf::DeviceId,
        stream: usize,
        memory_resource: usize,
        current_resource_route: Option<CurrentResourceRouteLease>,
    ) -> Result<Self> {
        cuvs_sys::validate_runtime_version()
            .map_err(|error| invalid_state(CREATE_OPERATION, error.to_string()).set_source(error))?;
        let _device =
            DeviceEntryGuard::enter(device, CREATE_OPERATION).map_err(|error| from_cudf(CREATE_OPERATION, error))?;
        let mut raw = 0;
        check_cuvs(CREATE_OPERATION, || unsafe { cuvs_sys::cuvsResourcesCreate(&mut raw) })?;
        if raw == 0 {
            return Err(invalid_state(CREATE_OPERATION, "cuVS returned a null resources handle"));
        }
        let set_pool = check_cuvs(CREATE_OPERATION, || unsafe {
            cuvs_sys::cuvsStreamSet(raw, (stream as *mut std::ffi::c_void).cast::<cuvs_sys::CUstream_st>())
        })
        .and_then(|()| check_cuvs(CREATE_OPERATION, || unsafe { cuvs_sys::cuvsResourcesSetStreamPool(raw, 1) }));
        if let Err(error) = set_pool {
            unsafe {
                let _ = cuvs_sys::cuvsResourcesDestroy(raw);
            }
            return Err(error);
        }
        Ok(Self {
            raw: AtomicUsize::new(raw),
            device,
            stream,
            memory_resource,
            _current_resource_route: current_resource_route,
        })
    }

    fn raw(&self, operation: &'static str) -> Result<cuvs_sys::cuvsResources_t> {
        let raw = self.raw.load(Ordering::Acquire);
        if raw == 0 {
            return Err(invalid_state(operation, "the runtime-bound cuVS resources have been closed"));
        }
        Ok(raw)
    }
}

impl Drop for NativeResources {
    fn drop(&mut self) {
        let raw = self.raw.swap(0, Ordering::AcqRel);
        if raw == 0 {
            return;
        }
        if let Ok(_device) = DeviceEntryGuard::enter(self.device, "CuvsResources::drop") {
            unsafe {
                let _ = cuvs_sys::cuvsResourcesDestroy(raw);
            }
        }
    }
}

/// One serialized cuVS resource generation for an exact cudf runtime binding.
///
/// cuVS 26.12 selects a stream per resources handle but no handle-local memory
/// resource; its `cuvsResourcesSetMemoryPool` replaces the process-wide per-device
/// resource, and this bridge never calls it. Native allocations go through the
/// process-lifetime current [`cudf::DeviceMemoryManager`] resource, which
/// dispatches them by stream. A runtime that uses that resource is charged
/// through its stream reservation. For a runtime with another memory resource,
/// such as a [`cudf::CacheAllocationScope`], the handle keeps a route from the
/// runtime stream to that resource. Each routed allocation returns to the
/// resource it came from.
///
/// A handle orders native work on one CUDA stream and charges its workspace to
/// that stream's reservation or route, so it belongs to one caller at a time.
/// Concurrent searches of one index each pass the `CuvsResources` of their own
/// runtime.
pub struct CuvsResources {
    runtime: Arc<Runtime>,
    native: BindingExtensionLease<NativeResources>,
    _not_send_sync: PhantomData<*mut ()>,
}

/// Retains query-domain members or memory-resource routes until native work on the RAFT pool is finished.
/// Drop this guard before the resources handle destroys or replaces its pool.
#[must_use = "dropping pool coverage removes its allocation routes"]
pub struct StreamPoolCoverage {
    members: Vec<RawStreamReservationLease>,
    routes: Vec<RawCurrentResourceRouteLease>,
    _resources: CuvsResources,
}

impl StreamPoolCoverage {
    /// Per-stream reservation usage, empty when the pool uses routes.
    pub fn usage(&self) -> Result<Vec<cudf::ReservationUsage>> {
        self.members
            .iter()
            .map(|member| member.usage().map_err(|error| from_cudf("StreamPoolCoverage::usage", error)))
            .collect()
    }
}

impl CuvsResources {
    pub fn for_runtime(runtime: Arc<Runtime>) -> Result<Self> {
        let binding = runtime.execution_binding().map_err(|error| from_interop(CREATE_OPERATION, error))?;
        let stream = binding.cuda_stream().as_raw() as usize;
        let memory_resource = binding.memory_resource().as_raw() as usize;

        let manager = runtime.device_memory_manager().map_err(|error| from_cudf(CREATE_OPERATION, error))?;
        let manager_runtime = Runtime::builder()
            .with_device(runtime.device())
            .with_stream(runtime.stream().clone())
            .with_memory_resource(manager.resource().clone())
            .build()
            .map_err(|error| from_cudf(CREATE_OPERATION, error))?;
        let manager_binding =
            manager_runtime.execution_binding().map_err(|error| from_interop(CREATE_OPERATION, error))?;
        let uses_manager_resource = memory_resource == manager_binding.memory_resource().as_raw() as usize;

        let native = runtime
            .get_or_try_init_binding_extension(CREATE_OPERATION, || {
                let route = if uses_manager_resource {
                    None
                } else {
                    let route = manager.route_current_resource(runtime.stream(), runtime.memory_resource());
                    Some(route.map_err(|error| from_cudf(CREATE_OPERATION, error))?)
                };
                NativeResources::create(runtime.device(), stream, memory_resource, route)
            })
            .map_err(|error| match error {
                BindingExtensionInitError::Lifecycle(error) => from_cudf(CREATE_OPERATION, error),
                BindingExtensionInitError::Factory(error) => error,
            })?;
        let resources = Self { runtime, native, _not_send_sync: PhantomData };
        resources.validate_exact_binding(CREATE_OPERATION)?;
        Ok(resources)
    }

    /// Cover every RAFT pool stream with siblings of the runtime stream's reservation.
    ///
    /// When `reservation` is `None`, allocations route to the runtime's memory resource.
    pub fn stream_pool_coverage(&self, reservation: Option<&StreamReservationLease>) -> Result<StreamPoolCoverage> {
        let operation = "CuvsResources::stream_pool_coverage";
        self.validate_exact_binding(operation)?;
        if reservation.is_some_and(|lease| {
            lease.stream().identity() != self.runtime.stream().identity() || lease.manager().device() != self.device()
        }) {
            return Err(invalid_state(operation, "reservation must cover the runtime stream on the same device"));
        }
        let manager = self.runtime.device_memory_manager().map_err(|error| from_cudf(operation, error))?;
        let limit = reservation
            .map(|lease| {
                usize::try_from(lease.usage().map_err(|error| from_cudf(operation, error))?.allocation_limit_bytes)
                    .map_err(|_| invalid_state(operation, "reservation limit exceeds usize"))
            })
            .transpose()?;
        let count = self.with_native(operation, |native| {
            let mut count = 0;
            check_cuvs(operation, || unsafe { cuvs_sys::cuvsResourcesGetStreamPoolSize(native, &mut count) })?;
            Ok(count)
        })?;
        if count == 0 {
            return Err(invalid_state(operation, "cuVS resource has no RAFT stream pool"));
        }
        let mut coverage = StreamPoolCoverage {
            members: Vec::with_capacity(count),
            routes: Vec::with_capacity(count),
            _resources: self.retain(),
        };
        for index in 0..count {
            let raw = self.with_native(operation, |native| {
                let mut raw = ptr::null_mut();
                check_cuvs(operation, || unsafe {
                    cuvs_sys::cuvsResourcesGetStreamPoolStream(native, index, &mut raw)
                })?;
                if raw.is_null() {
                    return Err(invalid_state(operation, "cuVS returned a null RAFT pool stream"));
                }
                Ok(raw)
            })?;
            if let Some(reservation) = reservation {
                let id = NEXT_POOL_MEMBER_ID.fetch_add(1, Ordering::Relaxed);
                // SAFETY: coverage retains the resources handle and its pool until the member is detached.
                let member = unsafe { reservation.attach_sibling_raw_stream(raw.cast(), id, limit.expect("limit")) }
                    .map_err(|error| from_cudf(operation, error))?;
                coverage.members.push(member);
            } else {
                // SAFETY: coverage retains the resources handle and its pool until the route is detached.
                let route = unsafe { manager.route_current_resource_raw(raw.cast(), self.runtime.memory_resource()) }
                    .map_err(|error| from_cudf(operation, error))?;
                coverage.routes.push(route);
            }
        }
        Ok(coverage)
    }

    pub fn runtime(&self) -> &Arc<Runtime> {
        &self.runtime
    }

    pub fn device(&self) -> cudf::DeviceId {
        self.runtime.device()
    }

    pub fn binding_id(&self) -> ExecutionBindingId {
        self.runtime.binding_id()
    }

    pub(crate) fn validate_exact_binding(&self, operation: &'static str) -> Result<()> {
        let binding = self.runtime.execution_binding().map_err(|error| from_interop(operation, error))?;
        let guard = self.native.enter(operation).map_err(|error| from_cudf(operation, error))?;
        let native = guard.value();
        let actual_device = binding.device();
        let actual_stream = binding.cuda_stream().as_raw() as usize;
        let actual_memory_resource = binding.memory_resource().as_raw() as usize;
        if actual_device != native.device.ordinal() as i32
            || actual_stream != native.stream
            || actual_memory_resource != native.memory_resource
        {
            return Err(invalid_state(operation, "the cudf runtime no longer matches the cuVS resource binding")
                .with_context("expected_device", native.device.ordinal())
                .with_context("actual_device", actual_device)
                .with_context("expected_stream", format!("0x{:x}", native.stream))
                .with_context("actual_stream", format!("0x{actual_stream:x}"))
                .with_context("expected_memory_resource", format!("0x{:x}", native.memory_resource))
                .with_context("actual_memory_resource", format!("0x{actual_memory_resource:x}")));
        }
        native.raw(operation).map(|_| ())
    }

    pub(crate) fn retain(&self) -> Self {
        Self { runtime: Arc::clone(&self.runtime), native: self.native.clone(), _not_send_sync: PhantomData }
    }

    pub(crate) fn with_native<T>(
        &self,
        operation: &'static str,
        call: impl FnOnce(cuvs_sys::cuvsResources_t) -> Result<T>,
    ) -> Result<T> {
        let binding = self.runtime.execution_binding().map_err(|error| from_interop(operation, error))?;
        let _device = DeviceEntryGuard::enter(self.device(), operation).map_err(|error| from_cudf(operation, error))?;
        let guard = self.native.enter(operation).map_err(|error| from_cudf(operation, error))?;
        let native = guard.value();
        if binding.device() != native.device.ordinal() as i32
            || binding.cuda_stream().as_raw() as usize != native.stream
            || binding.memory_resource().as_raw() as usize != native.memory_resource
        {
            return Err(invalid_state(operation, "cuVS call rejected an execution-binding mismatch"));
        }
        call(native.raw(operation)?)
    }
}

impl fmt::Debug for CuvsResources {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CuvsResources")
            .field("device", &self.device())
            .field("binding_id", &self.binding_id())
            .finish_non_exhaustive()
    }
}
