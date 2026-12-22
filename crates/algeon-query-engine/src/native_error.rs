//! Native error projection.
//!
//! The runtime owns the cuDF projection boundary to ensure identical classification
//! of `cudf::Error` across the runtime and query engine. Because cuVS is scoped
//! exclusively to the engine, its error projection is defined in this module.

#[cfg(feature = "cuvs")]
use std::collections::BTreeMap;
#[cfg(any(feature = "cuvs", feature = "cuml"))]
use std::error::Error as StdError;

#[cfg(any(feature = "cuvs", feature = "cuml"))]
use cudf::CudfAllocationAttribution;
#[cfg(any(feature = "cuvs", feature = "cuml"))]
use cudf::core::error::FactKeyName;
#[cfg(feature = "cuml")]
use cuml::{ErrorCode, ErrorKind, ErrorStatus};
use query_planning::error::{MemoryFailure, MemoryUsage, QueryError, QueryErrorCode};
#[cfg(any(feature = "cuvs", feature = "cuml"))]
use query_planning::error::{RAPIDS_LIBRARY_FACT, redact_uri_tokens};
#[cfg(feature = "cuvs")]
use query_runtime::native_error::with_cudf_ffi_detail_facts;
pub(crate) use query_runtime::native_error::{
    cudf_query_error_without_source, cudf_unsupported_type_error, memory_failure,
};
use query_runtime::runtime::ExecutionContext;

/// Memory-scope label of an allocation failure sampled at the attempt's
/// allocation domain. It does not name an operation's budget scope.
const ATTEMPT_DOMAIN_BOUNDARY: &str = "attempt_allocation_domain";

/// Records the attempt allocation domain's counters on an allocation failure
/// that ran outside every budget scope.
///
/// Operations executing under a budget token annotate errors with allocator counters.
/// When an unbudgeted operation fails, it reaches the plan boundary containing only
/// the requested allocation size. The domain limit reflects the attempt grant.
/// Peak usage accounts for the failing operation's working set, whereas current usage
/// excludes it because the working set is released prior to sampling here.
/// Previously recorded scopes are preserved, and sampling errors leave the error unchanged.
pub(crate) fn with_attempt_domain_memory(context: &ExecutionContext, error: QueryError) -> QueryError {
    if !matches!(
        error.code(),
        QueryErrorCode::QueryMemoryLimitExceeded
            | QueryErrorCode::DeviceOutOfMemory
            | QueryErrorCode::DeviceAllocationFailed
    ) || error.context().memory.is_some()
    {
        return error;
    }
    let Ok(Some(usage)) = context.attempt_allocation_domain_usage() else {
        return error;
    };
    let operation = error.operation();
    error.with_memory_failure(MemoryFailure {
        boundary: ATTEMPT_DOMAIN_BOUNDARY.into(),
        operation: operation.into(),
        usage: Some(MemoryUsage {
            limit_bytes: usage.allocation_limit_bytes,
            peak_bytes: usage.peak_bytes,
            peak_aligned_bytes: usage.peak_aligned_bytes,
            current_bytes: usage.current_bytes,
            current_aligned_bytes: usage.current_aligned_bytes,
            failed_allocation_count: usage.failed_allocation_count,
            largest_failed_allocation_bytes: usage.largest_failed_allocation_bytes,
        }),
    })
}

/// Wraps a `cuvs::Error` at the native vector-execution boundary.
///
/// Classification is derived only from the typed allocation source, cuVS kind
/// and status; foreign message text remains diagnostic and never drives retry
/// policy.
#[cfg(feature = "cuvs")]
pub(crate) fn cuvs_query_error(operation: &'static str, message: impl Into<String>, source: cuvs::Error) -> QueryError {
    let code = query_error_code_for_cuvs_error(&source);
    let error = QueryError::new(code, operation, message)
        .with_fact(RAPIDS_LIBRARY_FACT, "cuvs")
        .with_fact("cuvs_kind", source.kind())
        .with_fact("cuvs_status", source.status())
        .with_fact("cuvs_operation", source.operation());
    let cuvs_message = source.message().trim();
    let mut error =
        if cuvs_message.is_empty() { error } else { error.with_fact("cuvs_message", redact_uri_tokens(cuvs_message)) };
    // cuVS context is an ordered container that allows duplicate keys with
    // last-write-wins reads (`context_value`). Collapse to the effective value
    // per key before projecting into the unique fact map so a legitimately
    // repeated key (for example two `native_status` entries) converts without
    // losing the primary error.
    let mut effective_context = BTreeMap::new();
    for (key, value) in source.context().filter(|(key, _)| is_safe_cuvs_context_fact(key)) {
        effective_context.insert(key, value);
    }
    for (key, value) in effective_context {
        error = error.with_fact(key, value);
    }
    if let Some(detail) = source.ffi_detail() {
        error = with_cudf_ffi_detail_facts(error, detail);
    }
    with_cudf_cause_facts(error, source.source()).with_source(source)
}

/// Wraps a prepared cuDF interop failure at a native vector boundary.
///
/// The engine validates vector schemas and selects every requested column
/// before preparing this producer-rooted export. A preparation failure at this
/// point is therefore an execution-binding invariant violation, and input
/// validation has already run.
#[cfg(feature = "cuvs")]
pub(crate) fn cudf_interop_query_error<E>(
    operation: &'static str,
    message: impl Into<String>,
    source_kind: impl Into<String>,
    source: E,
) -> QueryError
where
    E: StdError + Send + Sync + 'static,
{
    let source_kind: String = source_kind.into();
    QueryError::new(QueryErrorCode::RapidsInvariantViolation, operation, message)
        .with_fact(RAPIDS_LIBRARY_FACT, "cudf")
        .with_fact("cudf_interop_kind", source_kind)
        .with_source(source)
}

/// Classifies a `cuvs::Error` into the native-engine error taxonomy.
#[cfg(feature = "cuvs")]
pub(crate) fn query_error_code_for_cuvs_error(error: &cuvs::Error) -> QueryErrorCode {
    classify_cuvs_error(error.kind(), error.status(), cuvs::allocation_attribution(error))
}

#[cfg(feature = "cuvs")]
fn classify_cuvs_error(
    kind: cuvs::ErrorKind,
    status: cuvs::ErrorStatus,
    attribution: CudfAllocationAttribution,
) -> QueryErrorCode {
    match attribution {
        CudfAllocationAttribution::ConfirmedQueryLimit => return QueryErrorCode::QueryMemoryLimitExceeded,
        CudfAllocationAttribution::ConfirmedPhysical => return QueryErrorCode::DeviceOutOfMemory,
        CudfAllocationAttribution::UnattributedAllocationFailure => return QueryErrorCode::DeviceAllocationFailed,
        CudfAllocationAttribution::NonAllocationFailure => {},
    }
    match kind {
        cuvs::ErrorKind::InvalidInput => QueryErrorCode::RapidsInvalidInput,
        cuvs::ErrorKind::Unsupported => QueryErrorCode::RapidsUnsupported,
        cuvs::ErrorKind::InvalidState => QueryErrorCode::InternalInvariantViolation,
        cuvs::ErrorKind::Unexpected => match status {
            cuvs::ErrorStatus::Temporary => QueryErrorCode::RapidsTemporaryFailure,
            cuvs::ErrorStatus::Persistent => QueryErrorCode::DeviceFault,
            cuvs::ErrorStatus::Permanent => QueryErrorCode::RapidsDependencyFailure,
        },
        _ => QueryErrorCode::RapidsDependencyFailure,
    }
}

#[cfg(feature = "cuvs")]
fn is_safe_cuvs_context_fact(key: &str) -> bool {
    matches!(
        key,
        "cudf_code"
            | "cudf_kind"
            | "cudf_status"
            | "cudf_operation"
            | "interop_kind"
            | "native_status"
            | "buffer_binding"
            | "resource_binding"
            | "expected_device"
            | "actual_device"
    )
}

#[cfg(feature = "cuml")]
pub(crate) fn query_error_code_for_cuml_error(error: &cuml::Error) -> QueryErrorCode {
    classify_cuml_error(error.code(), error.kind(), error.status(), cuml::allocation_attribution(error))
}

#[cfg(feature = "cuml")]
fn classify_cuml_error(
    code: cuml::ErrorCode,
    kind: cuml::ErrorKind,
    status: cuml::ErrorStatus,
    attribution: cudf::CudfAllocationAttribution,
) -> QueryErrorCode {
    if code == ErrorCode::HostOutOfMemory {
        return QueryErrorCode::RapidsTemporaryFailure;
    }
    match attribution {
        CudfAllocationAttribution::ConfirmedQueryLimit => return QueryErrorCode::QueryMemoryLimitExceeded,
        CudfAllocationAttribution::ConfirmedPhysical => return QueryErrorCode::DeviceOutOfMemory,
        CudfAllocationAttribution::UnattributedAllocationFailure => return QueryErrorCode::DeviceAllocationFailed,
        CudfAllocationAttribution::NonAllocationFailure => {},
    }
    match kind {
        ErrorKind::InvalidInput => QueryErrorCode::RapidsInvalidInput,
        ErrorKind::Unsupported => QueryErrorCode::RapidsUnsupported,
        ErrorKind::ExecutionContext => QueryErrorCode::InternalInvariantViolation,
        ErrorKind::ResourceExhausted => QueryErrorCode::SizeOverflow,
        ErrorKind::DependencyFailure => match status {
            ErrorStatus::Temporary => QueryErrorCode::RapidsTemporaryFailure,
            ErrorStatus::Persistent => QueryErrorCode::DeviceFault,
            ErrorStatus::Permanent => QueryErrorCode::RapidsDependencyFailure,
        },
        ErrorKind::NonConvergence => QueryErrorCode::AlgorithmDidNotConverge,
        ErrorKind::InvariantViolation => QueryErrorCode::RapidsInvariantViolation,
    }
}

#[cfg(feature = "cuml")]
pub fn cuml_query_error(operation: &'static str, message: impl Into<String>, source: cuml::Error) -> QueryError {
    let mut error = QueryError::new(query_error_code_for_cuml_error(&source), operation, message)
        .with_fact(RAPIDS_LIBRARY_FACT, "cuml")
        .with_fact("cuml_code", source.code())
        .with_fact("cuml_kind", source.kind())
        .with_fact("cuml_status", source.status())
        .with_fact("cuml_phase", source.phase())
        .with_fact("cuml_operation", source.operation());
    if !source.message().trim().is_empty() {
        error = error.with_fact("cuml_message", redact_uri_tokens(source.message().trim()));
    }
    if let Some(detail) = source.ffi_detail() {
        error = with_cuml_ffi_detail_facts(error, detail);
    }
    for (key, value) in source.details().filter(|(key, _)| {
        matches!(
            *key,
            "cudf_code"
                | "cudf_operation"
                | "reason"
                | "null_count"
                | "observed_min"
                | "observed_max"
                | "distinct_count"
                | "matrix_binding_id"
                | "resource_binding_id"
                | "matrix_device"
                | "resource_device"
                | "algorithm"
                | "iterations"
                | "max_iterations"
                | "remedy"
        )
    }) {
        error = error.with_fact(key, value);
    }
    with_cudf_cause_facts(error, source.source()).with_source(source)
}

/// Returns the failed allocation request size only when the cuML FFI detail
/// carries an actual size report rather than a zero-initialized default.
///
/// `cuml_error_detail_t` has no separate presence bit: validation errors and
/// unattributed OOMs (`failure_source == Unknown`) leave `requested_bytes` and
/// `alignment` at zero. Any nonzero size is treated as reported, and zero is
/// preserved only when an attributed allocation source (`Physical` or
/// `ReservationLimit`) also supplied a nonzero allocation alignment.
#[cfg(feature = "cuml")]
fn cuml_reported_requested_bytes(detail: &cuml::CumlErrorDetail) -> Option<u64> {
    if detail.requested_bytes > 0
        || (detail.failure_source != cuml::CumlErrorFailureSource::Unknown && detail.alignment > 0)
    {
        Some(detail.requested_bytes)
    } else {
        None
    }
}

/// Projects cuML FFI allocation provenance onto both diagnostic facts and
/// typed `FailureContext` fields so adapter boundaries read `requested_bytes`
/// without parsing strings.
#[cfg(feature = "cuml")]
fn with_cuml_ffi_detail_facts(mut error: QueryError, detail: &cuml::CumlErrorDetail) -> QueryError {
    error = error
        .with_fact("cuml_failure_source", detail.failure_source)
        .with_fact("cuml_domain_id", detail.domain_id)
        .with_fact("cuml_member_id", detail.member_id)
        .with_fact("cuml_cuda_error", detail.cuda_error)
        .with_fact("failure_source", detail.failure_source);
    if let Some(requested_bytes) = cuml_reported_requested_bytes(detail) {
        // Keep cuML's own reported value under `cuml_requested_bytes`, while
        // aligning the shared `requested_allocation_bytes` fact with the first
        // valid typed `failed_allocation_bytes` retained on `FailureContext`.
        error = error.with_fact("cuml_requested_bytes", requested_bytes).with_failed_allocation_bytes(requested_bytes);
        let shared_requested_bytes = error.context().failed_allocation_bytes.unwrap_or(requested_bytes);
        let shared_text = shared_requested_bytes.to_string();
        if error.fact_value("requested_allocation_bytes") != Some(shared_text.as_str()) {
            error = error.with_fact("requested_allocation_bytes", shared_text);
        }
    }
    if detail.domain_id != 0 {
        error = error.with_fact("allocation_domain_id", detail.domain_id);
    }
    if detail.member_id != 0 {
        error = error.with_fact("allocation_member_id", detail.member_id);
    }
    error
}

/// Projects the budget scope and input-validation diagnostics of every
/// `cudf::Error` in a cuVS or cuML source chain.
///
/// Both libraries wrap the cuDF error that rejected an input or ran under a
/// budget, so its details are otherwise reachable only by walking the chain.
/// The innermost budget scope wins. Projected values are counts, typed
/// reasons, and static remedies; cuDF messages stay in the source chain.
#[cfg(any(feature = "cuvs", feature = "cuml"))]
fn with_cudf_cause_facts(mut error: QueryError, first_cause: Option<&(dyn StdError + 'static)>) -> QueryError {
    let mut current = first_cause;
    while let Some(cause) = current {
        if let Some(cudf_error) = cause.downcast_ref::<cudf::Error>() {
            for (key, value) in cudf_error.details() {
                if matches!(*key, "non_finite_count" | "remedy") {
                    error = error.with_fact(key, value);
                }
            }
            if let Some(value) = cudf_error.fact_value(FactKeyName::ValidationReason) {
                error = error.with_fact(FactKeyName::ValidationReason.as_snake_case(), value);
            }
            if let Some(detail) = cudf_error.budget_exhaustion() {
                error = error.with_memory_failure(memory_failure(detail));
            }
        }
        current = cause.source();
    }
    error
}

#[cfg(all(test, any(feature = "cuvs", feature = "cuml")))]
mod tests {
    use cudf::CudfAllocationAttribution;
    #[cfg(feature = "cuml")]
    use cuml::{ErrorCode, ErrorKind, ErrorStatus};
    use query_planning::error::QueryErrorCode;

    #[cfg(feature = "cuml")]
    use super::{classify_cuml_error, with_cuml_ffi_detail_facts};
    #[cfg(feature = "cuvs")]
    use super::{classify_cuvs_error, cuvs_query_error};

    #[cfg(feature = "cuml")]
    #[test]
    fn cuml_error_projection_uses_typed_code_kind_status_and_allocation_source() {
        use CudfAllocationAttribution::{
            ConfirmedPhysical, ConfirmedQueryLimit, NonAllocationFailure, UnattributedAllocationFailure,
        };
        let cases = [
            (
                ErrorCode::HostOutOfMemory,
                ErrorKind::ResourceExhausted,
                ErrorStatus::Temporary,
                UnattributedAllocationFailure,
                QueryErrorCode::RapidsTemporaryFailure,
            ),
            (
                ErrorCode::OutOfMemory,
                ErrorKind::ResourceExhausted,
                ErrorStatus::Temporary,
                ConfirmedQueryLimit,
                QueryErrorCode::QueryMemoryLimitExceeded,
            ),
            (
                ErrorCode::OutOfMemory,
                ErrorKind::ResourceExhausted,
                ErrorStatus::Temporary,
                ConfirmedPhysical,
                QueryErrorCode::DeviceOutOfMemory,
            ),
            (
                ErrorCode::OutOfMemory,
                ErrorKind::ResourceExhausted,
                ErrorStatus::Temporary,
                UnattributedAllocationFailure,
                QueryErrorCode::DeviceAllocationFailed,
            ),
            (
                ErrorCode::RuntimeBindingMismatch,
                ErrorKind::ExecutionContext,
                ErrorStatus::Permanent,
                NonAllocationFailure,
                QueryErrorCode::InternalInvariantViolation,
            ),
            (
                ErrorCode::CudaRuntime,
                ErrorKind::DependencyFailure,
                ErrorStatus::Temporary,
                NonAllocationFailure,
                QueryErrorCode::RapidsTemporaryFailure,
            ),
            (
                ErrorCode::FatalCuda,
                ErrorKind::DependencyFailure,
                ErrorStatus::Persistent,
                NonAllocationFailure,
                QueryErrorCode::DeviceFault,
            ),
            (
                ErrorCode::ForeignUnknown,
                ErrorKind::DependencyFailure,
                ErrorStatus::Permanent,
                NonAllocationFailure,
                QueryErrorCode::RapidsDependencyFailure,
            ),
        ];
        for (code, kind, status, attribution, expected) in cases {
            assert_eq!(classify_cuml_error(code, kind, status, attribution), expected, "{code:?} {attribution:?}");
        }
    }

    #[cfg(feature = "cuml")]
    #[test]
    fn cuml_ffi_detail_populates_typed_requested_allocation_bytes() {
        use query_planning::error::QueryError;

        let make_detail = |failure_source: cuml::CumlErrorFailureSource, requested_bytes: u64, alignment: u64| {
            cuml::CumlErrorDetail {
                status: 0,
                failure_source,
                domain_id: 7,
                member_id: 3,
                generation: 1,
                requested_bytes,
                alignment,
                cuda_error: 0,
                message: "synthetic".to_string(),
            }
        };

        let absent = QueryError::new(QueryErrorCode::DeviceAllocationFailed, "query_engine.cuml.test", "no detail");
        assert_eq!(absent.context().failed_allocation_bytes, None);
        assert_eq!(absent.fact_value("requested_allocation_bytes"), None);

        let validation = with_cuml_ffi_detail_facts(
            QueryError::new(QueryErrorCode::RapidsInvalidInput, "query_engine.cuml.test", "invalid"),
            &make_detail(cuml::CumlErrorFailureSource::Unknown, 0, 0),
        );
        assert_eq!(validation.code(), QueryErrorCode::RapidsInvalidInput);
        assert_eq!(validation.context().failed_allocation_bytes, None);
        assert_eq!(validation.fact_value("requested_allocation_bytes"), None);
        assert_eq!(validation.fact_value("cuml_requested_bytes"), None);

        let generic_oom = with_cuml_ffi_detail_facts(
            QueryError::new(QueryErrorCode::DeviceAllocationFailed, "query_engine.cuml.test", "oom"),
            &make_detail(cuml::CumlErrorFailureSource::Unknown, 0, 0),
        );
        assert_eq!(generic_oom.code(), QueryErrorCode::DeviceAllocationFailed);
        assert_eq!(generic_oom.context().failed_allocation_bytes, None);
        assert_eq!(generic_oom.fact_value("requested_allocation_bytes"), None);
        assert_eq!(generic_oom.fact_value("cuml_requested_bytes"), None);

        let zero = with_cuml_ffi_detail_facts(
            QueryError::new(QueryErrorCode::QueryMemoryLimitExceeded, "query_engine.cuml.test", "oom"),
            &make_detail(cuml::CumlErrorFailureSource::ReservationLimit, 0, 256),
        );
        assert_eq!(zero.context().failed_allocation_bytes, Some(0));
        assert_eq!(zero.fact_value("requested_allocation_bytes"), Some("0"));
        assert_eq!(zero.fact_value("cuml_requested_bytes"), Some("0"));
        assert_eq!(zero.wire_fact("fact_collision_keys"), None);

        let known = with_cuml_ffi_detail_facts(
            QueryError::new(QueryErrorCode::QueryMemoryLimitExceeded, "query_engine.cuml.test", "oom"),
            &make_detail(cuml::CumlErrorFailureSource::ReservationLimit, 4_096, 256),
        );
        assert_eq!(known.context().failed_allocation_bytes, Some(4_096));
        assert_eq!(known.fact_value("requested_allocation_bytes"), Some("4096"));
        assert_eq!(known.fact_value("cuml_requested_bytes"), Some("4096"));
        assert_eq!(known.wire_fact("fact_collision_keys"), None);

        let existing = with_cuml_ffi_detail_facts(
            QueryError::new(QueryErrorCode::QueryMemoryLimitExceeded, "query_engine.cuml.test", "oom")
                .with_failed_allocation_bytes(2_048),
            &make_detail(cuml::CumlErrorFailureSource::ReservationLimit, 4_096, 256),
        );
        assert_eq!(existing.context().failed_allocation_bytes, Some(2_048));
        assert_eq!(existing.fact_value("requested_allocation_bytes"), Some("2048"));
        assert_eq!(existing.wire_fact("requested_allocation_bytes"), Some("2048".into()));
        assert_eq!(existing.fact_value("cuml_requested_bytes"), Some("4096"));
        assert_eq!(existing.wire_fact("fact_collision_keys"), None);

        let existing_zero = with_cuml_ffi_detail_facts(
            QueryError::new(QueryErrorCode::QueryMemoryLimitExceeded, "query_engine.cuml.test", "oom")
                .with_failed_allocation_bytes(0),
            &make_detail(cuml::CumlErrorFailureSource::ReservationLimit, 4_096, 256),
        );
        assert_eq!(existing_zero.context().failed_allocation_bytes, Some(0));
        assert_eq!(existing_zero.fact_value("requested_allocation_bytes"), Some("0"));
        assert_eq!(existing_zero.wire_fact("requested_allocation_bytes"), Some("0".into()));
        assert_eq!(existing_zero.fact_value("cuml_requested_bytes"), Some("4096"));
        assert_eq!(existing_zero.wire_fact("fact_collision_keys"), None);

        let existing_matching_fact = with_cuml_ffi_detail_facts(
            QueryError::new(QueryErrorCode::QueryMemoryLimitExceeded, "query_engine.cuml.test", "oom")
                .with_failed_allocation_bytes(2_048)
                .with_fact("requested_allocation_bytes", 2_048),
            &make_detail(cuml::CumlErrorFailureSource::ReservationLimit, 4_096, 256),
        );
        assert_eq!(existing_matching_fact.context().failed_allocation_bytes, Some(2_048));
        assert_eq!(existing_matching_fact.fact_value("requested_allocation_bytes"), Some("2048"));
        assert_eq!(existing_matching_fact.fact_value("cuml_requested_bytes"), Some("4096"));
        assert_eq!(existing_matching_fact.wire_fact("fact_collision_keys"), None);

        let existing_conflicting_fact = with_cuml_ffi_detail_facts(
            QueryError::new(QueryErrorCode::QueryMemoryLimitExceeded, "query_engine.cuml.test", "oom")
                .with_failed_allocation_bytes(2_048)
                .with_fact("requested_allocation_bytes", 1_024),
            &make_detail(cuml::CumlErrorFailureSource::ReservationLimit, 4_096, 256),
        );
        assert_eq!(existing_conflicting_fact.context().failed_allocation_bytes, Some(2_048));
        assert_eq!(existing_conflicting_fact.fact_value("requested_allocation_bytes"), Some("1024"));
        assert_eq!(existing_conflicting_fact.fact_value("cuml_requested_bytes"), Some("4096"));
        assert_eq!(
            existing_conflicting_fact.wire_fact("fact_collision_keys"),
            Some("requested_allocation_bytes".into())
        );
    }

    #[cfg(feature = "cuvs")]
    #[test]
    fn cuvs_error_classification_prefers_the_allocation_source() {
        use CudfAllocationAttribution::{ConfirmedPhysical, ConfirmedQueryLimit, UnattributedAllocationFailure};

        for (attribution, expected) in [
            (ConfirmedQueryLimit, QueryErrorCode::QueryMemoryLimitExceeded),
            (ConfirmedPhysical, QueryErrorCode::DeviceOutOfMemory),
            (UnattributedAllocationFailure, QueryErrorCode::DeviceAllocationFailed),
        ] {
            let code = classify_cuvs_error(cuvs::ErrorKind::OutOfMemory, cuvs::ErrorStatus::Temporary, attribution);
            assert_eq!(code, expected, "{attribution:?}");
        }
    }

    #[cfg(feature = "cuvs")]
    #[test]
    fn cuvs_query_error_projects_attributed_allocation_facts_once() {
        use cudf::testing::error;

        let detail = cudf::CudfErrorDetail {
            status: 0,
            failure_source: cudf::CudfErrorFailureSource::ReservationLimit,
            domain_id: 7,
            member_id: 3,
            generation: 1,
            requested_bytes: 4_096,
            alignment: 256,
            cuda_error: -1,
            message: "synthetic allocation failure".to_string(),
        };
        let native = cuvs::Error::new(cuvs::ErrorKind::OutOfMemory, "cuvs.oom").with_ffi_detail(detail.clone());
        // A wrapped cuDF error carries the same payload and the budget scope.
        let cause = error::with_budget_exhaustion_for_test(
            error::with_ffi_detail_for_test(
                error::new_with_for_test(cudf::ErrorCode::OutOfMemory, "cudf.test.op", "oom"),
                detail.clone(),
            ),
            error::budget_exhaustion_detail_for_test(
                1024,
                1024,
                1024,
                512,
                512,
                4096,
                1,
                "test_boundary",
                "cudf.test.op",
            ),
        );
        let wrapped = cuvs::Error::new(cuvs::ErrorKind::OutOfMemory, "cuvs.wrapped")
            .with_context("cudf_operation", cause.operation())
            .with_ffi_detail(detail)
            .set_source(cause);

        for (source, budget_bytes) in [(native, None), (wrapped, Some("1024"))] {
            let error = cuvs_query_error("query_engine.test.from_cuvs", "wrapped cuVS failure", source);

            assert_eq!(error.code(), QueryErrorCode::QueryMemoryLimitExceeded);
            assert_eq!(error.context().failed_allocation_bytes, Some(4_096));
            assert_eq!(error.wire_fact("requested_allocation_bytes"), Some("4096".into()));
            assert_eq!(error.fact_value("failure_source"), Some("RESERVATION_LIMIT"));
            assert_eq!(error.wire_fact("budget_bytes").as_deref(), budget_bytes);
            assert_eq!(error.wire_fact("fact_collision_keys"), None);
        }
    }

    #[cfg(feature = "cuvs")]
    #[test]
    fn cuvs_query_error_maps_only_typed_kind_and_status() {
        let cases = [
            (cuvs::Error::new(cuvs::ErrorKind::InvalidInput, "cuvs.invalid"), QueryErrorCode::RapidsInvalidInput),
            (cuvs::Error::new(cuvs::ErrorKind::Unsupported, "cuvs.unsupported"), QueryErrorCode::RapidsUnsupported),
            (cuvs::Error::new(cuvs::ErrorKind::OutOfMemory, "cuvs.oom"), QueryErrorCode::DeviceAllocationFailed),
            (cuvs::Error::new(cuvs::ErrorKind::InvalidState, "cuvs.state"), QueryErrorCode::InternalInvariantViolation),
            (
                cuvs::Error::new(cuvs::ErrorKind::Unexpected, "cuvs.temporary")
                    .with_context("native_status", "CUVS_ERROR")
                    .set_temporary(),
                QueryErrorCode::RapidsTemporaryFailure,
            ),
            (
                cuvs::Error::new(cuvs::ErrorKind::Unexpected, "cuvs.persistent").set_persistent(),
                QueryErrorCode::DeviceFault,
            ),
        ];
        for (source, expected) in cases {
            let error = cuvs_query_error("query_engine.test.from_cuvs", "wrapped cuVS failure", source);
            assert_eq!(error.code(), expected);
            assert_eq!(error.fact_value("rapids_library"), Some("cuvs"));
            assert!(error.fact_value("cuvs_kind").is_some());
            assert!(error.fact_value("cuvs_status").is_some());
            assert!(error.fact_value("cuvs_operation").is_some());
            if error.fact_value("cuvs_operation") == Some("cuvs.temporary") {
                assert_eq!(error.fact_value("native_status"), Some("CUVS_ERROR"));
            }
        }
    }

    #[cfg(feature = "cuvs")]
    #[test]
    fn cuvs_query_error_duplicate_context_projects_effective_value_without_panic() {
        let source = cuvs::Error::new(cuvs::ErrorKind::Unexpected, "cuvs.duplicate")
            .with_context("native_status", "CUVS_ERROR")
            .with_context("native_status", "CUVS_ERROR_RETRY")
            .set_temporary();
        assert_eq!(source.context_value("native_status"), Some("CUVS_ERROR_RETRY"));

        let error = cuvs_query_error("query_engine.test.from_cuvs_duplicate", "wrapped cuVS failure", source);

        assert_eq!(error.code(), QueryErrorCode::RapidsTemporaryFailure);
        assert_eq!(error.fact_value("native_status"), Some("CUVS_ERROR_RETRY"));
        assert!(error.source_error().is_some());
    }
}
