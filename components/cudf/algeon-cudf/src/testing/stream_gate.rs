//! A host callback that holds a CUDA stream until the test releases it.
//!
//! Read device data into host memory only after the release: an asynchronous
//! copy to pageable memory on a held stream can hold a CUDA driver lock that
//! other threads need.

use std::{
    ffi::c_void,
    sync::{Arc, Condvar, Mutex},
    time::Duration,
};

use cudf_sys::test_support;

use crate::{interop::cuda_stream_handle, runtime::Runtime};

/// Longest hold. A host call that waits on a held stream by mistake returns
/// after it, and the release then fails the test.
const HOLD_LIMIT: Duration = Duration::from_secs(30);

#[derive(Default)]
struct GateState {
    released: bool,
    expired: bool,
}

/// The state a held stream waits on.
#[derive(Default)]
pub struct StreamGate {
    state: Mutex<GateState>,
    condition: Condvar,
}

impl StreamGate {
    /// Opens the gate and reports whether it was still holding its stream
    /// within the time limit.
    pub fn release(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        state.released = true;
        self.condition.notify_all();
        !state.expired
    }
}

extern "C" fn wait_for_release(raw: *mut c_void) {
    // SAFETY: submission transfers exactly one Arc reference to this callback.
    let gate = unsafe { Arc::from_raw(raw.cast::<StreamGate>()) };
    let state = gate.state.lock().unwrap_or_else(|error| error.into_inner());
    let (mut state, wait) = gate
        .condition
        .wait_timeout_while(state, HOLD_LIMIT, |state| !state.released)
        .unwrap_or_else(|error| error.into_inner());
    state.expired = wait.timed_out();
}

/// Holds `runtime`'s stream at a host callback until `gate` is released.
pub fn hold_stream(runtime: &Runtime, gate: &Arc<StreamGate>) {
    let stream = cuda_stream_handle(runtime.stream()).unwrap();
    let raw = Arc::into_raw(Arc::clone(gate));
    // SAFETY: the callback owns its Arc and makes no CUDA calls.
    let status = unsafe {
        test_support::cudf_test_cuda_launch_host_function(
            stream.as_raw(),
            Some(wait_for_release),
            raw.cast_mut().cast(),
        )
    };
    if status != cudf_sys::CUDF_SUCCESS {
        // SAFETY: a failed launch did not consume the callback's Arc.
        drop(unsafe { Arc::from_raw(raw) });
        panic!("CUDA callback launch failed with {status}");
    }
}

/// A held stream that is released at the latest when this drops, so a failed
/// assertion does not leave the stream blocked.
pub struct HeldStream(Arc<StreamGate>);

impl HeldStream {
    /// Holds `runtime`'s stream: work submitted to it from now on runs after
    /// the release.
    pub fn new(runtime: &Runtime) -> Self {
        let held = Self(Arc::new(StreamGate::default()));
        hold_stream(runtime, &held.0);
        held
    }

    /// Lets the stream run. Panics when the hold had already expired.
    pub fn release(self) {
        assert!(self.0.release(), "the stream was held past the limit: a host call waited on it");
    }
}

impl Drop for HeldStream {
    fn drop(&mut self) {
        self.0.release();
    }
}
