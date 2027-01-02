//! CUDA stream wrapper.
//!
//! This is an owned `rmm::cuda_stream` wrapper used either as a
//! [`crate::Runtime`] default or as a borrowed
//! [`crate::Exec`] override for one operation.
//! The low-level `_ex` FFI shims in `cudf-sys` accept explicit stream handles,
//! and `cudf` routes supported operations through the resolved stream for
//! the active runtime/override context.

use std::{
    ptr::{self, NonNull},
    sync::Arc,
};

use super::{
    device::DeviceId,
    device_guard::DeviceEntryGuard,
    device_health::{check_device_status_in, record_teardown_failure},
    event::CudaEvent,
    submit_right::{SubmitRight, Submitter},
};
use crate::core::{
    error::{self, Error, ErrorCode, Result},
    native_teardown::drop_device_owned_handle,
};

/// Keeps one attempt's fork-stream route registered while its native work
/// drains. The route owns clones of every stream handle so the native provider
/// cannot return a raw stream after its Rust owner has been released.
///
/// The last stream of the registered set is the parent's reserved fork: the
/// parent is served only from it and no alias can ever claim it. The
/// preceding streams are the auxiliary forks, one per live alias.
#[must_use = "dropping the registration removes the attempt stream route"]
pub struct AttemptStreamProviderRegistration {
    parent: CudaStream,
    fork_streams: Vec<CudaStream>,
    parent_raw: usize,
}

/// Keeps one additional attempt-member stream mapped to the provider until
/// that stream lease has completed and can safely return to its pool.
///
/// The alias holds one auxiliary fork of its route alone for its whole
/// lifetime, so work it launches can never share a stream with another live
/// alias or with the route's parent.
#[must_use = "dropping the alias removes the attempt stream route"]
pub struct AttemptStreamProviderAlias {
    stream: CudaStream,
    raw: usize,
    claimed_fork_index: usize,
}

impl AttemptStreamProviderAlias {
    /// The auxiliary fork index this alias holds alone.
    pub fn claimed_fork_index(&self) -> usize {
        self.claimed_fork_index
    }
}

impl std::fmt::Debug for AttemptStreamProviderAlias {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttemptStreamProviderAlias")
            .field("stream", &self.stream)
            .field("claimed_fork_index", &self.claimed_fork_index)
            .finish()
    }
}

impl std::fmt::Debug for AttemptStreamProviderRegistration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttemptStreamProviderRegistration")
            .field("parent", &self.parent)
            .field("auxiliary_count", &self.auxiliary_count())
            .finish()
    }
}

impl AttemptStreamProviderRegistration {
    /// Register a bounded, attempt-owned fork stream set for `parent`.
    ///
    /// `fork_streams` holds the auxiliary forks followed by the parent's
    /// reserved fork, so it needs at least two entries. Every stream must be a
    /// live stream on the same CUDA device as the parent. The caller must also
    /// attach each stream to the attempt's memory-domain member before native
    /// work can allocate through it.
    pub fn register(parent: &CudaStream, fork_streams: &[CudaStream]) -> Result<Self> {
        let operation = "runtime::AttemptStreamProviderRegistration::register";
        if fork_streams.len() < 2 {
            return Err(Error::new_with(
                ErrorCode::ForeignInvalidArgument,
                operation,
                "attempt fork-stream provider requires one reserved parent fork and at least one auxiliary fork",
            ));
        }
        if let Some((index, stream)) =
            fork_streams.iter().enumerate().find(|(_, stream)| stream.device() != parent.device())
        {
            return Err(Error::new_with(
                ErrorCode::RuntimeBindingMismatch,
                operation,
                "attempt fork-stream provider streams must share the parent device",
            )
            .with_detail("parent_device", parent.device().ordinal().to_string())
            .with_detail("auxiliary_index", index.to_string())
            .with_detail("auxiliary_device", stream.device().ordinal().to_string()));
        }

        let retained_parent = parent.clone();
        let retained_fork_streams = fork_streams.to_vec();
        let _entry = DeviceEntryGuard::enter(parent.device(), operation)?;
        let parent_raw = parent.interop_raw_handle();
        let fork_streams_raw = fork_streams.iter().map(CudaStream::interop_raw_handle).collect::<Vec<_>>();
        error::check_status_in(
            // SAFETY: all pointers refer to live CUDA streams retained by the
            // returned registration and by the caller's attempt owners.
            unsafe {
                cudf_sys::cudf_stream_provider_register_attempt(
                    parent_raw,
                    fork_streams_raw.as_ptr(),
                    fork_streams_raw.len(),
                )
            },
            operation,
        )?;
        Ok(Self { parent: retained_parent, fork_streams: retained_fork_streams, parent_raw: parent_raw as usize })
    }

    /// Return the parent stream retained by this route.
    pub fn parent(&self) -> &CudaStream {
        &self.parent
    }

    /// Return the number of attempt-owned auxiliary forks in the route: every
    /// registered fork but the parent's reserved one.
    pub fn auxiliary_count(&self) -> usize {
        self.fork_streams.len() - 1
    }

    /// Drain every provider-owned auxiliary stream before the route and its
    /// query-domain members are detached during attempt teardown.
    pub fn synchronize_auxiliary_for_teardown(&self) -> Result<()> {
        for stream in &self.fork_streams {
            stream.synchronize_for_teardown("runtime::AttemptStreamProviderRegistration::teardown")?;
        }
        Ok(())
    }

    /// Attach one additional live attempt-member stream as a valid fork parent
    /// holding one auxiliary fork of this route alone.
    ///
    /// The route claims an auxiliary fork no other live alias holds and
    /// confines every fork issued from `stream`, and from the fork it is
    /// served, to it; the route picks the index, since its claim table is the
    /// only record of which forks are taken. The parent's reserved fork is
    /// never claimable. It fails with a typed invalid-input error when every
    /// auxiliary fork is already claimed. The claim is a property of the
    /// alias, so nested forks issued from it on any thread stay inside it, and
    /// detaching the returned alias releases it.
    pub fn attach(&self, stream: &CudaStream) -> Result<AttemptStreamProviderAlias> {
        let operation = "runtime::AttemptStreamProviderRegistration::attach";
        if stream.device() != self.parent.device() {
            return Err(Error::new_with(
                ErrorCode::RuntimeBindingMismatch,
                operation,
                "attempt fork-stream aliases must share the parent device",
            )
            .with_detail("parent_device", self.parent.device().ordinal().to_string())
            .with_detail("stream_device", stream.device().ordinal().to_string()));
        }
        let _entry = DeviceEntryGuard::enter(stream.device(), operation)?;
        let raw = stream.interop_raw_handle();
        let mut claimed_fork_index: usize = 0;
        error::check_status_in(
            // SAFETY: `self.parent_raw` and `raw` refer to live CUDA streams
            // retained by the registration and returned alias respectively,
            // and the out pointer refers to a live local.
            unsafe {
                cudf_sys::cudf_stream_provider_attach_attempt_stream(
                    self.parent_raw as *mut std::ffi::c_void,
                    raw,
                    &raw mut claimed_fork_index,
                )
            },
            operation,
        )
        .map_err(|error| error.with_detail("auxiliary_fork_count", self.auxiliary_count().to_string()))?;
        Ok(AttemptStreamProviderAlias { stream: stream.clone(), raw: raw as usize, claimed_fork_index })
    }
}

impl Drop for AttemptStreamProviderRegistration {
    fn drop(&mut self) {
        let operation = "runtime::AttemptStreamProviderRegistration::drop";
        // This native operation only removes a process-local stream map entry;
        // it must still run when the owner device is unhealthy or unavailable.
        // The registration owns the parent and fork stream clones, so the
        // map is removed before any raw stream can die.
        let status =
            unsafe { cudf_sys::cudf_stream_provider_unregister_attempt(self.parent_raw as *mut std::ffi::c_void) };
        if let Err(error) = error::check_status_in_without_device_report(status, operation) {
            record_teardown_failure(self.parent.device(), operation, &error);
        }
    }
}

impl Drop for AttemptStreamProviderAlias {
    fn drop(&mut self) {
        let operation = "runtime::AttemptStreamProviderAlias::drop";
        // Alias removal only updates the process-local route map, so it must
        // run even if the owner device is unhealthy or unavailable.
        let status = unsafe { cudf_sys::cudf_stream_provider_detach_attempt_stream(self.raw as *mut _) };
        if let Err(error) = error::check_status_in_without_device_report(status, operation) {
            record_teardown_failure(self.stream.device(), operation, &error);
        }
    }
}

/// An owned CUDA stream.
///
/// Wraps an `rmm::cuda_stream` via the C shim. The stream is destroyed when
/// the last clone is dropped.
///
/// Each stream records the CUDA device it was created on. This provenance is
/// used by [`crate::Runtime`] builder validation to reject cross-device
/// handle combinations.
///
/// Use this with [`crate::Runtime::builder`] to supply an explicit default
/// stream for retained provenance, or with [`crate::Exec::with_stream`] to
/// override one operation.
#[derive(Clone)]
pub struct CudaStream {
    handle: Arc<CudaStreamHandle>,
}

struct CudaStreamHandle {
    raw: Option<NonNull<cudf_sys::cudf_stream_handle_state>>,
    device: DeviceId,
    /// The `cudaStream_t` behind `raw`, read once at creation so interop and
    /// diagnostics never enter the device to read it again.
    cuda_stream: usize,
    submit_right: SubmitRight,
}

/// A lease of a stream. While it exists the lessee decides which of its
/// threads submits to the stream, and a caller outside them enters as its
/// guest. Dropping it ends the lease once the last guest has left.
pub struct StreamLeaseRight {
    stream: CudaStream,
}

impl Drop for StreamLeaseRight {
    fn drop(&mut self) {
        self.stream.handle.submit_right.end_lease();
    }
}

/// One submission by a caller that holds no lease of the stream. See
/// [`CudaStream::enter_submission`].
pub struct StreamSubmission {
    stream: CudaStream,
    submitter: Submitter,
}

impl Drop for StreamSubmission {
    fn drop(&mut self) {
        self.stream.handle.submit_right.leave(self.submitter);
    }
}

/// Keeps a stream out of reuse. See [`CudaStream::retain_past_lease`].
pub struct StreamRetention {
    stream: CudaStream,
}

impl Drop for StreamRetention {
    fn drop(&mut self) {
        self.stream.handle.submit_right.unretain();
    }
}

// SAFETY: the handle is an opaque pointer that is never used to mutate host
// memory, so it can move to and be shared with another thread. Synchronizing
// and querying the stream are host calls that may overlap submissions. Work,
// event records, event waits and stream-ordered frees may come from any
// thread, but only from one at a time: the threads that share the stream
// arrange that among themselves (see `submit_right.rs`).
unsafe impl Send for CudaStreamHandle {}
unsafe impl Sync for CudaStreamHandle {}

impl CudaStream {
    /// Create a new CUDA stream on the calling thread's current device.
    pub fn new() -> Result<Self> {
        Self::new_on(DeviceId::current()?)
    }

    /// Create a new CUDA stream on `device`.
    pub fn new_on(device: DeviceId) -> Result<Self> {
        let _entry = DeviceEntryGuard::enter(device, "stream::new")?;
        let mut handle = ptr::null_mut();
        // SAFETY: handle is initialized to null and set by the C shim on success.
        check_device_status_in(unsafe { cudf_sys::cudf_stream_create(&mut handle) }, device, "stream::new")?;
        let mut handle = CudaStreamHandle {
            raw: Some(error::require_non_null(handle, "stream::new", "CUDA stream")?),
            device,
            cuda_stream: 0,
            submit_right: SubmitRight::default(),
        };
        let mut cuda_stream = ptr::null_mut();
        check_device_status_in(
            unsafe { cudf_sys::cudf_stream_raw(handle.raw(), &mut cuda_stream) },
            device,
            "stream::new",
        )?;
        handle.cuda_stream = cuda_stream as usize;
        Ok(Self { handle: Arc::new(handle) })
    }

    /// Record a completion event on this stream on its owner device, without
    /// blocking the host.
    ///
    /// The event orders after every operation already enqueued here. Waiting
    /// on it later observes that work only. Synchronizing the stream also waits
    /// for work enqueued after the event was recorded.
    pub fn record_completion_event(&self) -> Result<CudaEvent> {
        let _entry = DeviceEntryGuard::enter(self.device(), "stream::record_completion_event")?;
        let event = CudaEvent::new_on(self.device())?;
        event.record(self)?;
        Ok(event)
    }

    /// Leases the stream to the caller, once no other lease and no
    /// submission outside a lease owns it. One host thread at a time submits
    /// to a stream, and during a lease the lessee decides which. The lessee
    /// hands a result to another thread only after its own last submission:
    /// that thread then reads and frees the result on this stream as the
    /// lease's guest.
    pub fn lease(&self) -> StreamLeaseRight {
        self.handle.submit_right.begin_lease();
        StreamLeaseRight { stream: self.clone() }
    }

    /// Enters one submission to this stream by a caller that holds no lease
    /// of it, such as the reader of a result on the result's stream. During a
    /// lease the caller is the lessee's guest, and one guest submits at a
    /// time. After the lease the caller owns the stream until the returned
    /// value drops. Blocks while another caller is inside.
    pub fn enter_submission(&self) -> StreamSubmission {
        StreamSubmission { stream: self.clone(), submitter: self.handle.submit_right.enter() }
    }

    /// Runs `release` as one submission to this stream: on the calling thread
    /// when no other caller is inside, otherwise on that caller's thread as
    /// it leaves. It never waits. Memory bound to the stream is freed this
    /// way when its last owner can drop on any thread.
    pub fn release_when_free(&self, release: impl FnOnce() + Send + 'static) {
        self.handle.submit_right.release(Box::new(release));
    }

    /// Declares an owner that keeps freeing on this stream after the lease it
    /// was created under. A pool must not lease the stream again while
    /// [`is_retained_past_lease`](Self::is_retained_past_lease) holds.
    pub fn retain_past_lease(&self) -> StreamRetention {
        self.handle.submit_right.retain();
        StreamRetention { stream: self.clone() }
    }

    /// Whether an owner from an earlier lease still frees on this stream.
    pub fn is_retained_past_lease(&self) -> bool {
        self.handle.submit_right.is_retained()
    }

    /// The CUDA device this stream was created on.
    pub fn device(&self) -> DeviceId {
        self.handle.device
    }

    /// Process-unique identity of this stream's native handle.
    ///
    /// This is an opaque key for maps keyed by stream identity (for example,
    /// one query-domain member per stream); it is not stable across process
    /// runs and must not be persisted.
    pub fn identity(&self) -> usize {
        self.handle.raw() as usize
    }

    /// Block the calling thread until all operations already enqueued on this
    /// stream complete.
    pub fn synchronize(&self) -> Result<()> {
        let _entry = DeviceEntryGuard::enter(self.device(), "stream::synchronize")?;
        // SAFETY: self.handle is valid (NonNull from construction).
        check_device_status_in(
            unsafe { cudf_sys::cudf_stream_synchronize(self.handle.raw()) },
            self.device(),
            "stream::synchronize",
        )
    }

    /// Synchronize before destroying a device-owned resource that retains this
    /// stream. Unlike normal execution, teardown must still attempt owner-device
    /// entry after the device has been marked unhealthy so it can either retire
    /// the resource safely or quarantine it.
    pub(crate) fn synchronize_for_teardown(&self, operation: &'static str) -> Result<()> {
        let _entry = DeviceEntryGuard::enter_for_teardown(self.device(), operation)?;
        // SAFETY: the resource-retirement registry retains a clone of this
        // stream until after the fence has completed.
        check_device_status_in(
            unsafe { cudf_sys::cudf_stream_synchronize(self.handle.raw()) },
            self.device(),
            operation,
        )
    }

    /// Check whether all operations already enqueued on this stream have
    /// completed (non-blocking).
    pub fn is_ready(&self) -> Result<bool> {
        let _entry = DeviceEntryGuard::enter(self.device(), "stream::is_ready")?;
        let mut out: i32 = 0;
        // SAFETY: self.handle is valid (NonNull from construction).
        check_device_status_in(
            unsafe { cudf_sys::cudf_stream_is_ready(self.handle.raw(), &mut out) },
            self.device(),
            "stream::is_ready",
        )?;
        Ok(out != 0)
    }

    /// Make this stream wait for `event` before subsequently enqueued work
    /// proceeds.
    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        if self.device() != event.device() {
            return Err(Error::new_with(
                ErrorCode::RuntimeBindingMismatch,
                "stream::wait_event",
                "CUDA stream and event must have the same immutable owner device",
            )
            .with_detail("stream_device", self.device().ordinal().to_string())
            .with_detail("event_device", event.device().ordinal().to_string())
            .with_detail("reason", "cross_device_stream_event"));
        }
        let _entry = DeviceEntryGuard::enter(self.device(), "stream::wait_event")?;
        #[cfg(any(test, feature = "test-hooks"))]
        super::stream_submissions::record(super::stream_submissions::StreamSubmissionKind::EventWait, self);
        check_device_status_in(
            unsafe { cudf_sys::cudf_stream_wait_event(self.handle.raw(), event.as_raw()) },
            self.device(),
            "stream::wait_event",
        )
    }

    /// Borrow this owner as a low-level `cudf-sys` stream handle.
    ///
    /// The returned wrapper does not transfer ownership. Its lifetime is tied
    /// to `&self`, and only `CudaStream` remains responsible for destruction.
    pub fn as_borrowed_sys(&self) -> cudf_sys::BorrowedStream<'_> {
        unsafe { cudf_sys::BorrowedStream::from_raw(self.handle.raw()) }
    }

    pub(crate) fn as_raw(&self) -> cudf_sys::cudf_stream_handle {
        self.handle.raw()
    }

    /// The underlying `cudaStream_t`.
    pub(crate) fn interop_raw_handle(&self) -> *mut std::ffi::c_void {
        self.handle.cuda_stream as *mut std::ffi::c_void
    }

    pub(crate) fn __debug_raw_handle_value(&self) -> usize {
        self.handle.cuda_stream
    }
}

impl Drop for CudaStreamHandle {
    fn drop(&mut self) {
        let raw = self.raw.take().map_or(ptr::null_mut(), NonNull::as_ptr);
        drop_device_owned_handle(raw, self.device, "CudaStreamHandle::drop", |owned| unsafe {
            cudf_sys::cudf_stream_destroy(owned)
        });
    }
}

impl CudaStreamHandle {
    fn raw(&self) -> cudf_sys::cudf_stream_handle {
        self.raw.expect("live CudaStream always retains its native stream").as_ptr()
    }
}

impl std::fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaStream")
            .field("device", &self.device())
            .field("handle", &self.__debug_raw_handle_value())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        runtime::DeviceHealthStatus,
        testing::device_safety::{DeviceEntryTestCall, DeviceSafetyTestScope},
    };

    #[test]
    fn drop_get_device_failure_quarantines_without_destroying_on_an_unproven_device() {
        let stream = CudaStream::new().expect("stream");
        let device = stream.device();
        let scope = DeviceSafetyTestScope::install([DeviceEntryTestCall::GetDevice {
            status: cudf_sys::CUDF_ERROR_FATAL_CUDA,
            device: device.ordinal() as i32,
        }]);

        drop(stream);

        let snapshot = scope.health_snapshot(device);
        assert_eq!(snapshot.status(), DeviceHealthStatus::Unhealthy);
        assert_eq!(snapshot.quarantined_teardown_count(), 1);
        assert_eq!(scope.remaining_call_count(), 0);
    }

    #[test]
    fn drop_set_device_failure_quarantines_without_wrong_device_destruction() {
        let stream = CudaStream::new().expect("stream");
        let device = stream.device();
        let ambient = if device.ordinal() == 0 { 1 } else { 0 };
        let scope = DeviceSafetyTestScope::install([
            DeviceEntryTestCall::GetDevice { status: cudf_sys::CUDF_SUCCESS, device: ambient },
            DeviceEntryTestCall::SetDevice {
                expected_target: device.ordinal() as i32,
                status: cudf_sys::CUDF_ERROR_FATAL_CUDA,
            },
        ]);

        drop(stream);

        let snapshot = scope.health_snapshot(device);
        assert_eq!(snapshot.status(), DeviceHealthStatus::Unhealthy);
        assert_eq!(snapshot.quarantined_teardown_count(), 1);
        assert_eq!(scope.remaining_call_count(), 0);
    }
}
