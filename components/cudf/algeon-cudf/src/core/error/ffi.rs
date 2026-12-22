//! Typed payload copied from the cuDF shim error boundary.

use std::{fmt, mem::MaybeUninit};

/// Allocation-failure provenance reported by the native shim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CudfErrorFailureSource {
    /// The upstream physical allocator could not satisfy an allocation.
    Physical,
    /// An enforced reservation or query-domain allocation limit rejected the allocation.
    ReservationLimit,
    /// The shim did not establish a known allocation-failure source.
    Unknown,
}

impl CudfErrorFailureSource {
    pub(crate) fn from_raw(value: cudf_sys::cudf_error_failure_source_t) -> Self {
        match value {
            cudf_sys::CUDF_ERROR_FAILURE_SOURCE_PHYSICAL => Self::Physical,
            cudf_sys::CUDF_ERROR_FAILURE_SOURCE_RESERVATION_LIMIT => Self::ReservationLimit,
            _ => Self::Unknown,
        }
    }
}

impl fmt::Display for CudfErrorFailureSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Physical => "PHYSICAL",
            Self::ReservationLimit => "RESERVATION_LIMIT",
            Self::Unknown => "UNKNOWN",
        })
    }
}

/// The self-contained native payload copied before another shim call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudfErrorDetail {
    /// Authoritative status returned by the failed shim call.
    pub status: u32,
    /// Typed allocation-failure provenance copied at the shim boundary.
    pub failure_source: CudfErrorFailureSource,
    /// Allocation-domain identity, or zero when the throwing owner supplied no identity.
    pub domain_id: u64,
    /// Stream-member identity, or zero when unavailable at the boundary.
    pub member_id: u64,
    /// Native domain generation used to distinguish reused caller ids; zero when unavailable.
    pub generation: u64,
    /// Failed allocation request in bytes, or zero when no request size was supplied.
    pub requested_bytes: u64,
    /// Requested allocation alignment in bytes, or zero when unavailable.
    pub alignment: u64,
    /// CUDA runtime error code, or `-1` when unavailable at the boundary.
    pub cuda_error: i32,
    /// Owned native diagnostic message copied before another shim call can replace it.
    pub message: String,
}

impl CudfErrorDetail {
    pub(crate) fn from_raw(raw: &cudf_sys::cudf_error_detail_t, status: cudf_sys::cudf_status_t) -> Self {
        let message_len = raw.message.iter().position(|byte| *byte == 0).unwrap_or(raw.message.len());
        let message = raw.message[..message_len].iter().map(|byte| *byte as u8).collect::<Vec<_>>();
        Self {
            // The returned status is authoritative even when a validation
            // path populated only the legacy message setter in native code.
            status,
            failure_source: CudfErrorFailureSource::from_raw(raw.failure_source),
            domain_id: raw.domain_id,
            member_id: raw.member_id,
            generation: raw.generation,
            requested_bytes: raw.requested_bytes,
            alignment: raw.alignment,
            cuda_error: raw.cuda_error,
            message: String::from_utf8_lossy(&message).into_owned(),
        }
    }
}

/// Runs `call` and returns the allocation failure that the cuDF memory
/// resources attributed on the calling thread while it ran.
///
/// For components that run foreign RAPIDS calls on the cuDF device resource:
/// such a library reports only that an allocation failed, and this record says
/// whether the query limit or the device refused it. The record is cleared
/// before `call`, so it never describes an earlier failure. A failure raised on
/// another thread is not visible, and a cuDF shim call made by `call` after the
/// failure clears the record. A returned record does not imply that `call`
/// failed, because a library may recover from a rejected allocation.
pub fn with_allocation_failure_record<T>(call: impl FnOnce() -> T) -> (T, Option<CudfErrorDetail>) {
    // SAFETY: clearing only resets the calling thread's shim error state.
    unsafe { cudf_sys::cudf_clear_error() };
    let output = call();
    (output, take_allocation_failure())
}

fn take_allocation_failure() -> Option<CudfErrorDetail> {
    // SAFETY: the payload is plain integers and a byte array, so all zeroes is
    // a valid value of it.
    let mut raw = unsafe { MaybeUninit::<cudf_sys::cudf_error_detail_t>::zeroed().assume_init() };
    let mut found = 0;
    // SAFETY: both pointers are valid for writes for the duration of the call.
    let status = unsafe { cudf_sys::cudf_take_allocation_failure(&mut raw, &mut found) };
    (status == cudf_sys::CUDF_SUCCESS && found != 0).then(|| CudfErrorDetail::from_raw(&raw, raw.status))
}
