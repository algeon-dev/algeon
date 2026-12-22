use std::{error::Error as StdError, ffi::CStr, fmt};

use cudf::{
    CudfAllocationAttribution, CudfErrorDetail, CudfErrorFailureSource, ErrorCode,
    interop::contract::{InteropError, InteropErrorKind},
};
use cuvs_sys::{cuvsError_t, cuvsErrorKind_t};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    Unexpected,
    InvalidInput,
    InvalidState,
    OutOfMemory,
    Unsupported,
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ErrorKind::Unexpected => write!(f, "Unexpected"),
            ErrorKind::InvalidInput => write!(f, "InvalidInput"),
            ErrorKind::InvalidState => write!(f, "InvalidState"),
            ErrorKind::OutOfMemory => write!(f, "OutOfMemory"),
            ErrorKind::Unsupported => write!(f, "Unsupported"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorStatus {
    Permanent,
    Temporary,
    Persistent,
}

impl fmt::Display for ErrorStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ErrorStatus::Permanent => write!(f, "permanent"),
            ErrorStatus::Temporary => write!(f, "temporary"),
            ErrorStatus::Persistent => write!(f, "persistent"),
        }
    }
}

pub struct Error {
    kind: ErrorKind,
    status: ErrorStatus,
    operation: &'static str,
    message: String,
    context: Vec<(&'static str, String)>,
    allocation_failure: Option<Box<CudfErrorDetail>>,
    source: Option<Box<dyn StdError + Send + Sync + 'static>>,
}

impl Error {
    pub fn new(kind: ErrorKind, operation: &'static str) -> Self {
        Self {
            kind,
            status: ErrorStatus::Permanent,
            operation,
            message: String::new(),
            context: Vec::new(),
            allocation_failure: None,
            source: None,
        }
    }

    pub fn with_message(mut self, message: impl Into<String>) -> Self {
        self.message = message.into();
        self
    }

    pub fn with_operation(mut self, operation: &'static str) -> Self {
        if !self.operation.is_empty() {
            self.context.push(("called", self.operation.to_string()));
        }
        self.operation = operation;
        self
    }

    pub fn with_context(mut self, key: &'static str, value: impl ToString) -> Self {
        self.context.push((key, value.to_string()));
        self
    }

    /// Records the cuDF shim payload that [`allocation_attribution`] reads.
    pub fn with_ffi_detail(mut self, detail: CudfErrorDetail) -> Self {
        self.allocation_failure = Some(Box::new(detail));
        self
    }

    /// Attaches the source error when no source is already present.
    ///
    /// A second source is discarded so error decoration cannot replace the
    /// original causal chain.
    pub fn set_source<E>(mut self, source: E) -> Self
    where E: StdError + Send + Sync + 'static {
        if self.source.is_none() {
            self.source = Some(Box::new(source));
        }
        self
    }

    pub fn set_temporary(mut self) -> Self {
        self.status = ErrorStatus::Temporary;
        self
    }

    pub fn set_permanent(mut self) -> Self {
        self.status = ErrorStatus::Permanent;
        self
    }

    pub fn set_persistent(mut self) -> Self {
        self.status = ErrorStatus::Persistent;
        self
    }

    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    pub fn status(&self) -> ErrorStatus {
        self.status
    }

    pub fn operation(&self) -> &'static str {
        self.operation
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    /// The cuDF shim payload of the failure: the one attributed to a device
    /// allocation that cuVS reported as exhausted, or the one of the wrapped
    /// cuDF error.
    pub fn ffi_detail(&self) -> Option<&CudfErrorDetail> {
        self.allocation_failure.as_deref()
    }

    /// Structured diagnostic facts forwarded from cudf/interop/native error
    /// contracts. Consumers must not parse [`message`](Self::message) or
    /// [`Display`](fmt::Display) to classify an error.
    pub fn context(&self) -> impl ExactSizeIterator<Item = (&'static str, &str)> {
        self.context.iter().map(|(key, value)| (*key, value.as_str()))
    }

    pub fn context_value(&self, key: &str) -> Option<&str> {
        self.context.iter().rev().find(|(candidate, _)| *candidate == key).map(|(_, value)| value.as_str())
    }

    pub fn is_temporary(&self) -> bool {
        self.status == ErrorStatus::Temporary
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if f.alternate() {
            let mut d = f.debug_struct("Error");
            d.field("kind", &self.kind).field("status", &self.status).field("operation", &self.operation);
            if !self.message.is_empty() {
                d.field("message", &self.message);
            }
            if !self.context.is_empty() {
                d.field("context", &self.context);
            }
            if let Some(source) = &self.source {
                d.field("source", source);
            }
            d.finish()
        } else {
            write!(f, "{} ({}) at {}", self.kind, self.status, self.operation)?;
            if !self.message.is_empty() {
                write!(f, " => {}", self.message)?;
            }
            if !self.context.is_empty() {
                write!(f, "\n\nContext:")?;
                for (key, value) in &self.context {
                    write!(f, "\n   {key}: {value}")?;
                }
            }
            if let Some(source) = &self.source {
                write!(f, "\n\nSource: {source:#}")?;
            }
            Ok(())
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}) at {}", self.kind, self.status, self.operation)?;
        if !self.message.is_empty() {
            write!(f, " => {}", self.message)?;
        }
        if !self.context.is_empty() {
            write!(f, ", context: {{")?;
            for (i, (key, value)) in self.context.iter().enumerate() {
                if i > 0 {
                    write!(f, ",")?;
                }
                write!(f, " {key}: {value}")?;
            }
            write!(f, " }}")?;
        }
        if let Some(source) = &self.source {
            write!(f, ", source: {source}")?;
        }
        Ok(())
    }
}

impl StdError for Error {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        self.source.as_ref().map(|source| source.as_ref() as &(dyn StdError + 'static))
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Attributes the allocation origin of a cuVS failure.
///
/// Only the failure source that the cuDF memory resources recorded proves a
/// query-limit or physical rejection; an allocation failure without one stays
/// unattributed.
pub fn allocation_attribution(error: &Error) -> CudfAllocationAttribution {
    match error.ffi_detail().map(|detail| detail.failure_source) {
        Some(CudfErrorFailureSource::ReservationLimit) => CudfAllocationAttribution::ConfirmedQueryLimit,
        Some(CudfErrorFailureSource::Physical) => CudfAllocationAttribution::ConfirmedPhysical,
        _ if error.kind == ErrorKind::OutOfMemory => CudfAllocationAttribution::UnattributedAllocationFailure,
        _ => CudfAllocationAttribution::NonAllocationFailure,
    }
}

pub(crate) fn invalid_input(operation: &'static str, message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidInput, operation).with_message(message)
}

pub(crate) fn invalid_state(operation: &'static str, message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidState, operation).with_message(message)
}

pub(crate) fn unsupported(operation: &'static str, message: impl Into<String>) -> Error {
    Error::new(ErrorKind::Unsupported, operation).with_message(message)
}

pub(crate) fn from_cudf(operation: &'static str, error: cudf::Error) -> Error {
    let kind = match error.code() {
        ErrorCode::OutOfMemory | ErrorCode::ForeignResourceExhausted => ErrorKind::OutOfMemory,
        ErrorCode::UnsupportedDtype | ErrorCode::UnsupportedLayout | ErrorCode::UnsupportedOperation => {
            ErrorKind::Unsupported
        },
        ErrorCode::EmptyConstructionRequiresRuntime
        | ErrorCode::RuntimeBindingMismatch
        | ErrorCode::ReadinessUnavailable
        | ErrorCode::ExecutionBindingUnavailable
        | ErrorCode::InvariantViolation
        | ErrorCode::ForeignInvariantViolation => ErrorKind::InvalidState,
        ErrorCode::CudaRuntime
        | ErrorCode::FatalCuda
        | ErrorCode::IoFailure
        | ErrorCode::IoBusy
        | ErrorCode::ForeignTransientDependencyFailure
        | ErrorCode::ForeignPersistentDependencyFailure => ErrorKind::Unexpected,
        _ => ErrorKind::InvalidInput,
    };
    let status = error.status();
    let mut mapped = Error::new(kind, operation)
        .with_message(error.message())
        .with_context("cudf_code", error.code())
        .with_context("cudf_kind", error.kind())
        .with_context("cudf_status", status)
        .with_context("cudf_operation", error.operation());
    if let Some(detail) = error.ffi_detail() {
        mapped = mapped.with_ffi_detail(detail.clone());
    }
    mapped = match status {
        cudf::ErrorStatus::Permanent => mapped.set_permanent(),
        cudf::ErrorStatus::Temporary => mapped.set_temporary(),
        cudf::ErrorStatus::Persistent => mapped.set_persistent(),
    };
    mapped.set_source(error)
}

pub(crate) fn from_interop(operation: &'static str, error: InteropError) -> Error {
    let kind = match error.kind() {
        InteropErrorKind::UnsupportedType
        | InteropErrorKind::UnsupportedLayout
        | InteropErrorKind::PlacementUnsupported
        | InteropErrorKind::ProfileUnsupported => ErrorKind::Unsupported,
        InteropErrorKind::ExecutionBindingUnavailable
        | InteropErrorKind::ExecutionBindingMismatch
        | InteropErrorKind::ReadinessUnavailable
        | InteropErrorKind::ReadinessMismatch => ErrorKind::InvalidState,
        InteropErrorKind::NotFound | InteropErrorKind::InvalidView | InteropErrorKind::MixedDeviceUnsupported => {
            ErrorKind::InvalidInput
        },
    };
    let mut mapped = Error::new(kind, operation)
        .with_message(error.message())
        .with_context("interop_kind", format!("{:?}", error.kind()));
    for (key, value) in error.context() {
        mapped = mapped.with_context(key, value);
    }
    mapped.set_source(error)
}

pub(crate) fn require_nonzero(value: usize, operation: &'static str, name: &'static str) -> Result<usize> {
    if value == 0 { Err(invalid_input(operation, format!("{name} must be greater than zero"))) } else { Ok(value) }
}

/// Runs one cuVS C API call and converts a failure status into an [`Error`].
///
/// cuVS reports only that a device allocation failed. Its allocations go
/// through the cuDF device resource, so the failure source comes from the cuDF
/// shim's record of this thread, scoped to exactly this call.
pub(crate) fn check_cuvs(operation: &'static str, call: impl FnOnce() -> cuvsError_t) -> Result<()> {
    let (status, allocation_failure) = cudf::with_allocation_failure_record(call);
    if status == cuvsError_t::CUVS_SUCCESS {
        return Ok(());
    }

    let kind = unsafe { cuvs_sys::cuvsGetLastErrorKind() };
    let message = unsafe {
        let ptr = cuvs_sys::cuvsGetLastErrorText();
        if ptr.is_null() {
            "cuVS C API returned CUVS_ERROR without an error message".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };

    Err(native_error(status, kind, operation, message, allocation_failure))
}

fn native_error(
    status: cuvsError_t,
    native_kind: cuvsErrorKind_t,
    operation: &'static str,
    message: impl Into<String>,
    allocation_failure: Option<CudfErrorDetail>,
) -> Error {
    let status = match status {
        cuvsError_t::CUVS_ERROR => "CUVS_ERROR".to_string(),
        unknown => format!("{unknown:?}"),
    };
    let kind = match native_kind {
        cuvsErrorKind_t::CUVS_ERROR_KIND_DEVICE_OUT_OF_MEMORY => ErrorKind::OutOfMemory,
        // Host OOM included: OutOfMemory projects to a device allocation
        // failure, so host OOM remains a temporary dependency failure.
        _ => ErrorKind::Unexpected,
    };
    let error = Error::new(kind, operation).with_message(message).with_context("native_status", status);
    match native_kind {
        cuvsErrorKind_t::CUVS_ERROR_KIND_DEVICE_OUT_OF_MEMORY => match allocation_failure {
            Some(detail) => error.with_ffi_detail(detail).set_temporary(),
            None => error.set_temporary(),
        },
        cuvsErrorKind_t::CUVS_ERROR_KIND_HOST_OUT_OF_MEMORY => error.set_temporary(),
        _ => error,
    }
}

#[cfg(test)]
mod tests {
    use cudf::testing::error::{new_with_for_test, with_ffi_detail_for_test};

    use super::*;

    #[test]
    fn native_message_text_never_changes_error_kind() {
        for message in ["out of memory", "invalid argument", "unsupported dtype", "arbitrary localized native text"] {
            let error =
                native_error(cuvsError_t::CUVS_ERROR, cuvsErrorKind_t::CUVS_ERROR_KIND_UNKNOWN, "test", message, None);
            assert_eq!(error.kind(), ErrorKind::Unexpected);
            assert_eq!(error.message(), message);
        }
    }

    #[test]
    fn native_error_kind_classifies_allocations_without_parsing_text() {
        for (native_kind, kind, status) in [
            (cuvsErrorKind_t::CUVS_ERROR_KIND_DEVICE_OUT_OF_MEMORY, ErrorKind::OutOfMemory, ErrorStatus::Temporary),
            (cuvsErrorKind_t::CUVS_ERROR_KIND_HOST_OUT_OF_MEMORY, ErrorKind::Unexpected, ErrorStatus::Temporary),
            (cuvsErrorKind_t::CUVS_ERROR_KIND_NONE, ErrorKind::Unexpected, ErrorStatus::Permanent),
            (cuvsErrorKind_t::CUVS_ERROR_KIND_UNKNOWN, ErrorKind::Unexpected, ErrorStatus::Permanent),
            (cuvsErrorKind_t(u32::MAX), ErrorKind::Unexpected, ErrorStatus::Permanent),
        ] {
            let error = native_error(cuvsError_t::CUVS_ERROR, native_kind, "test", "not an allocation message", None);
            assert_eq!((error.kind(), error.status()), (kind, status));
        }
    }

    #[test]
    fn allocation_attribution_follows_the_recorded_failure_source() {
        use CudfAllocationAttribution::{
            ConfirmedPhysical, ConfirmedQueryLimit, NonAllocationFailure, UnattributedAllocationFailure,
        };

        let detail = |failure_source| CudfErrorDetail {
            status: 0,
            failure_source,
            domain_id: 7,
            member_id: 3,
            generation: 1,
            requested_bytes: 4096,
            alignment: 256,
            cuda_error: -1,
            message: "synthetic allocation failure".to_string(),
        };
        let device = cuvsErrorKind_t::CUVS_ERROR_KIND_DEVICE_OUT_OF_MEMORY;
        let host = cuvsErrorKind_t::CUVS_ERROR_KIND_HOST_OUT_OF_MEMORY;
        for (native_kind, source, expected) in [
            (device, Some(CudfErrorFailureSource::ReservationLimit), ConfirmedQueryLimit),
            (device, Some(CudfErrorFailureSource::Physical), ConfirmedPhysical),
            (device, Some(CudfErrorFailureSource::Unknown), UnattributedAllocationFailure),
            (device, None, UnattributedAllocationFailure),
            (host, Some(CudfErrorFailureSource::ReservationLimit), NonAllocationFailure),
        ] {
            let error = native_error(cuvsError_t::CUVS_ERROR, native_kind, "test", "oom", source.map(detail));
            assert_eq!(allocation_attribution(&error), expected, "{native_kind:?} {source:?}");
        }

        let wrapped = with_ffi_detail_for_test(
            new_with_for_test(ErrorCode::OutOfMemory, "cudf.test", "oom"),
            detail(CudfErrorFailureSource::ReservationLimit),
        );
        assert_eq!(allocation_attribution(&from_cudf("test", wrapped)), ConfirmedQueryLimit);
    }

    #[test]
    fn second_source_keeps_the_first_causal_chain() {
        let error = Error::new(ErrorKind::Unexpected, "test")
            .set_source(std::io::Error::other("first source"))
            .set_source(std::io::Error::other("second source"));

        let source = StdError::source(&error).expect("source");
        assert_eq!(source.to_string(), "first source");
    }
}
