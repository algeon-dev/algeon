use std::fmt;

use query_planning::error::{QueryErrorCode, QueryErrorKind, QueryErrorStatus};

/// Declares [`ErrorCode`] from one list: each variant either delegates its
/// report label, [`ErrorKind`], and [`ErrorStatus`] to a [`QueryErrorCode`]
/// (`=> native NativeCode;`) or defines an adapter-owned or protocol-translated
/// triple (`=> "label", Kind, Status;`). Every table derives from the list, so
/// a new code cannot ship without all three.
macro_rules! error_codes {
    (@label $label:literal) => {
        $label
    };
    (@label native $native:ident) => {
        QueryErrorCode::$native.as_str()
    };
    (@kind $kind:ident) => {
        ErrorKind::$kind
    };
    (@kind native $native:ident) => {
        const { kind_from_native(QueryErrorCode::$native.kind()) }
    };
    (@status $status:ident) => {
        ErrorStatus::$status
    };
    (@status native $native:ident) => {
        status_from_native(QueryErrorCode::$native.status())
    };
    ($($(#[$doc:meta])* $code:ident => $($label:literal, $kind:ident, $status:ident)? $(native $native:ident)?;)+) => {
        /// Stable, machine-readable adapter error codes.
        ///
        /// Codes describe the closest adapter-level cause. [`ErrorKind`] and
        /// [`ErrorStatus`] are derived from the code by [`ErrorCode::kind`]
        /// and [`ErrorCode::status`]. Consumers should treat those methods as
        /// the policy contract and should not infer behavior from variant
        /// names.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum ErrorCode {
            $($(#[$doc])* $code,)+
        }

        impl ErrorCode {
            /// Every adapter error code, in declaration order.
            pub const ALL: &'static [Self] = &[$(Self::$code),+];

            /// Stable snake-case code label used in reports and error text.
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$code => error_codes!(@label $($label)? $(native $native)?),)+
                }
            }

            /// Stable coarse category of this code.
            ///
            /// `kind` is the broad bucket used for diagnostics and
            /// aggregation. It is less specific than [`ErrorCode`] and stays
            /// stable for consumers that group failures without depending on
            /// every code variant.
            pub const fn kind(self) -> ErrorKind {
                match self {
                    $(Self::$code => error_codes!(@kind $($kind)? $(native $native)?),)+
                }
            }

            /// Retry/remediation status of this code.
            ///
            /// Attempt retry advice is derived only after terminal evidence is
            /// sealed. [`ErrorStatus::Persistent`] means a repeated or
            /// known-continuing dependency failure that requires escalation or
            /// intervention, while [`ErrorStatus::Permanent`] means the
            /// request, input, configuration, or code must change before the
            /// same operation can succeed.
            pub const fn status(self) -> ErrorStatus {
                match self {
                    $(Self::$code => error_codes!(@status $($status)? $(native $native)?),)+
                }
            }
        }
    };
}

error_codes! {
    /// Query execution was canceled by the caller.
    Cancelled => "cancelled", Cancelled, Permanent;
    /// The Flight SQL server stopped the statement at its configured
    /// `admission.query_timeout_ms`.
    ///
    /// An embedded attempt that passes its own deadline reports
    /// [`Self::Cancelled`] with the fact `reason=deadline_expired`.
    QueryTimeout => "query_timeout", Cancelled, Permanent;
    /// The server configuration does not permit this kind of statement, such
    /// as client DDL with `allow_client_ddl = false`, or a `COPY` target
    /// outside `copy.allowed_targets`.
    StatementNotPermitted => "statement_not_permitted", PermissionDenied, Permanent;
    /// SQL text could not be parsed.
    SqlParse => "sql_parse", InvalidInput, Permanent;
    /// The server request envelope or handle was invalid for the operation.
    /// Also a division by zero in a DataFusion operator, which no RAPIDS library
    /// reported.
    InvalidRequest => "invalid_request", InvalidInput, Permanent;
    /// A server, backend, or device configuration value is invalid or
    /// inconsistent with the discovered hardware.
    ///
    /// The same configuration fails again until it changes; the message names
    /// the setting, its value, and the largest accepted value when one exists.
    InvalidConfiguration => "invalid_configuration", InvalidInput, Permanent;
    /// DataFusion rejected the query during logical or physical planning.
    DataFusionPlanning => "datafusion_planning", Planning, Permanent;
    /// Adapter-owned planning exceeded its configured time budget.
    ///
    /// This is classified as permanent for the same request and budget: retry
    /// with table maintenance, a narrower request, or a larger configured
    /// planning budget.
    PlanningTimeout => "planning_timeout", Planning, Permanent;
    /// A requested catalog, schema, table, table function, or similar named object was not found.
    ObjectNotFound => "object_not_found", NotFound, Permanent;
    /// Object storage denied access to a source object, its metadata or a `COPY` target.
    SourceAccessDenied => "source_access_denied", PermissionDenied, Permanent;
    /// Object storage lacked valid authentication credentials.
    SourceUnauthenticated => "source_unauthenticated", Unauthenticated, Permanent;
    /// Object storage could not find a source object or the bucket of a `COPY` target.
    SourceObjectNotFound => "source_object_not_found", NotFound, Permanent;
    /// Object storage failed with a retryable transport or service error.
    SourceTemporaryFailure => "source_temporary_failure", DependencyFailure, Temporary;
    /// A source file or object changed between the planning of the query and
    /// the end of its reads. A new run plans the new content.
    SourceChanged => "source_changed", DependencyFailure, Temporary;
    /// A source reader, source dependency or `COPY` target failed permanently while serving the request.
    SourceDependencyFailure => "source_dependency_failure", DependencyFailure, Permanent;
    /// A named field was not present in a resolved schema.
    FieldNotFound => "field_not_found", InvalidInput, Permanent;
    /// Materialized graph edges or side inputs violate the graph operation's
    /// declared input contract.
    GraphInputInvalid => "graph_input_invalid", InvalidInput, Permanent;
    /// A completed-plan requirement needed a GPU operation that the exact
    /// final physical plan could not provide.
    RequiredGpuOperationUnsupported => "required_gpu_operation_unsupported", Unsupported, Permanent;
    /// The exact completed physical plan did not satisfy a configured final
    /// plan requirement.
    FinalPlanRequirementUnsatisfied => "final_plan_requirement_unsatisfied", Planning, Permanent;
    /// A physical operator is unsupported by the GPU/native adapter path.
    UnsupportedOperator => "unsupported_operator", Unsupported, Permanent;
    /// A physical expression or expression form is unsupported.
    UnsupportedExpression => "unsupported_expression", Unsupported, Permanent;
    /// A data type, physical representation, or type combination is unsupported.
    UnsupportedType => "unsupported_type", Unsupported, Permanent;
    /// A table uses a table-format feature that Algeon does not read, such as
    /// delete files; the `reason` fact names the feature.
    UnsupportedTableFeature => "unsupported_table_feature", Unsupported, Permanent;
    /// A DataFusion physical plan is invalid for the adapter boundary.
    ///
    /// Use this only for malformed or inconsistent plans. A well-formed plan
    /// outside the supported capability catalogue is reported as unsupported.
    InvalidExecutionPlan => "invalid_execution_plan", Planning, Permanent;
    /// An execution plan had an impossible child count for the adapter node.
    InvalidChildCount => "invalid_child_count", Internal, Permanent;
    /// A RAPIDS library (cuDF, cuGraph, cuVS or cuML) rejected an
    /// input, including permanent `NotFound` conditions.
    ///
    /// The `rapids_library` fact names the library. Graph inputs that violate
    /// an engine-owned contract before any library call are
    /// `GraphInputInvalid`.
    RapidsInvalidInput => "rapids_invalid_input", InvalidInput, Permanent;
    /// A RAPIDS library (cuDF, cuGraph, cuVS or cuML) reported a
    /// permanent unsupported capability.
    RapidsUnsupported => "rapids_unsupported", Unsupported, Permanent;
    /// A host materialization size computation overflowed the platform range.
    SizeOverflow => "size_overflow", ResourceExhausted, Permanent;
    /// One unsplittable Arrow host row exceeds the configured deterministic
    /// materialization ceiling.
    HostMaterializationLimitExceeded => "host_materialization_limit_exceeded", ResourceExhausted, Permanent;
    /// A bounded host-staging boundary exceeded its configured cumulative byte
    /// ceiling before GPU admission or a device-to-host copy.
    HostStagingLimitExceeded => "host_staging_limit_exceeded", ResourceExhausted, Permanent;
    /// DataFusion's host memory pool rejected a reservation.
    ///
    /// Represents a temporary resource exhaustion in the host-side pool.
    /// Device memory is governed by the query domain allocator and reports
    /// through [`Self::QueryMemoryLimitExceeded`], [`Self::DeviceOutOfMemory`],
    /// and [`Self::DeviceAllocationFailed`].
    HostMemoryExhausted => "host_memory_exhausted", ResourceExhausted, Temporary;
    /// A RAPIDS library (cuDF, cuGraph, cuVS or cuML) reported a
    /// temporary dependency/runtime failure.
    RapidsTemporaryFailure => "rapids_temporary_failure", DependencyFailure, Temporary;
    /// A RAPIDS library (cuDF, cuGraph, cuVS or cuML) reported a
    /// persistent dependency/runtime failure.
    ///
    /// The failure has been observed to recur or is known to continue. Stop
    /// automatic retries and escalate or wait for intervention.
    RapidsPersistentFailure => "rapids_persistent_failure", DependencyFailure, Persistent;
    /// A RAPIDS library (cuDF, cuGraph, cuVS or cuML) reported a
    /// permanent dependency failure.
    RapidsDependencyFailure => "rapids_dependency_failure", DependencyFailure, Permanent;
    /// An iterative native algorithm reached its configured iteration bound.
    AlgorithmDidNotConverge => "algorithm_did_not_converge", DependencyFailure, Permanent;
    /// A RAPIDS library (cuDF, cuGraph, cuVS or cuML) reported an
    /// invariant or execution-context violation.
    RapidsInvariantViolation => "rapids_invariant_violation", InvariantViolation, Permanent;
    /// The native admission controller could not reserve requested memory.
    ///
    /// Represents a temporary resource condition propagated from native
    /// execution, separate from a cuDF allocator failure.
    MemoryReservationFailed => "memory_reservation_failed", ResourceExhausted, Temporary;
    /// The native query service rejected work because admission capacity was exhausted.
    ServiceOverloaded => "service_overloaded", ResourceExhausted, Temporary;
    /// The requested query cap cannot fit on any eligible device after
    /// subtracting resident ownership.
    QueryBudgetUnavailable => "query_budget_unavailable", ResourceExhausted, Temporary;
    /// The query domain rejected an actual or exact-required allocation over
    /// the query's fixed memory cap.
    QueryMemoryLimitExceeded => native QueryMemoryLimitExceeded;
    /// A device allocation failed with confirmed physical-memory provenance.
    DeviceOutOfMemory => native DeviceOutOfMemory;
    /// A device allocation failed without confirmed physical-memory provenance.
    DeviceAllocationFailed => native DeviceAllocationFailed;
    /// A persistent device or CUDA runtime fault made the affected device
    /// unavailable.
    DeviceFault => "device_fault", DependencyFailure, Persistent;
    /// Cleanup or synchronization could not establish safe release of the
    /// attempt's device resources.
    CleanupFailed => "cleanup_failed", DependencyFailure, Persistent;
    /// An owner, provenance, ledger, or stream-routing invariant was violated.
    InternalInvariantViolation => "internal_invariant_violation", InvariantViolation, Permanent;
    /// One logical Arrow row cannot be represented within the configured
    /// Flight/gRPC message limit.
    ///
    /// This is permanent for the same row and transport limit: callers must
    /// project a smaller value or otherwise change the request. The server
    /// must not raise tonic's message-size limit to hide this condition.
    FlightFrameTooLarge => "flight_frame_too_large", ResourceExhausted, Permanent;
    /// The Flight SQL server transport or its OTLP metrics export failed
    /// outside request handling.
    ServerTransportFailure => "server_transport_failure", DependencyFailure, Permanent;
    /// An internal adapter bug or unreachable condition.
    Internal => "internal", Internal, Permanent;
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Coarse adapter error category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// Caller-requested cancellation or an expired deadline stopped execution.
    Cancelled,
    /// Requested catalog, schema, table, table function, or similar named object was not found.
    NotFound,
    /// The caller or configured source credentials do not have permission.
    PermissionDenied,
    /// The caller or configured source credentials are not authenticated.
    Unauthenticated,
    /// Planning, validation, or physical-plan construction failure.
    Planning,
    /// Caller-provided input is invalid for the requested operation.
    InvalidInput,
    /// Requested operator, expression, type, or native shape is unsupported.
    Unsupported,
    /// Runtime execution failure at the adapter boundary.
    Execution,
    /// Memory or another bounded resource was exhausted or could not be reserved.
    ResourceExhausted,
    /// cuDF or another dependency failed outside resource-exhaustion handling.
    DependencyFailure,
    /// An adapter or cuDF invariant was violated.
    InvariantViolation,
    /// Internal bug or unreachable condition.
    Internal,
}

impl ErrorKind {
    /// Stable snake-case category label used in reports and error text.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cancelled => "cancelled",
            Self::NotFound => "not_found",
            Self::PermissionDenied => "permission_denied",
            Self::Unauthenticated => "unauthenticated",
            Self::Planning => "planning",
            Self::InvalidInput => "invalid_input",
            Self::Unsupported => "unsupported",
            Self::Execution => "execution",
            Self::ResourceExhausted => "resource_exhausted",
            Self::DependencyFailure => "dependency_failure",
            Self::InvariantViolation => "invariant_violation",
            Self::Internal => "internal",
        }
    }
}

impl fmt::Display for ErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Retry and remediation status for adapter errors.
///
/// Provides coarse source classification. Attempt retry advice is derived only
/// after terminal evidence is sealed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorStatus {
    /// The same request will not succeed without changing its query, input,
    /// configuration, or code. Do not retry it automatically.
    Permanent,
    /// The failure may clear without external repair. A sealed attempt report
    /// still needs terminal evidence before it can advise backoff or retry.
    Temporary,
    /// A dependency/runtime failure has been observed to recur or is known to
    /// continue. Stop automatic retries and escalate or wait for intervention.
    ///
    /// This remains distinct from [`Self::Permanent`] because it records a
    /// continuing dependency failure, while `Permanent` records a request that
    /// must change. Neither status alone is retry advice.
    Persistent,
}

impl ErrorStatus {
    /// Stable snake-case status label used in reports and error text.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Permanent => "permanent",
            Self::Temporary => "temporary",
            Self::Persistent => "persistent",
        }
    }
}

impl fmt::Display for ErrorStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Translates a native [`QueryErrorKind`] into its matching adapter
/// [`ErrorKind`] when an adapter code reuses native classification directly.
pub(super) const fn kind_from_native(kind: QueryErrorKind) -> ErrorKind {
    match kind {
        QueryErrorKind::Cancelled => ErrorKind::Cancelled,
        QueryErrorKind::Planning => ErrorKind::Planning,
        QueryErrorKind::InvalidInput => ErrorKind::InvalidInput,
        QueryErrorKind::Unsupported => ErrorKind::Unsupported,
        QueryErrorKind::ResourceExhausted => ErrorKind::ResourceExhausted,
        QueryErrorKind::DependencyFailure => ErrorKind::DependencyFailure,
        QueryErrorKind::InvariantViolation => ErrorKind::InvariantViolation,
        QueryErrorKind::Internal => ErrorKind::Internal,
        // `QueryErrorKind` is `#[non_exhaustive]` across crate boundaries.
        // Delegated codes evaluate this in a `const` block, and the compile-time
        // check below walks `QueryErrorCode::ALL`, so any unmapped native kind
        // fails compilation rather than panicking at runtime.
        _ => panic!("unmapped QueryErrorKind variant"),
    }
}

const _: () = {
    let mut index = 0;
    while index < QueryErrorCode::ALL.len() {
        let _ = kind_from_native(QueryErrorCode::ALL[index].kind());
        index += 1;
    }
};

/// Translates a native [`QueryErrorStatus`] into its identical adapter
/// [`ErrorStatus`].
pub(super) const fn status_from_native(status: QueryErrorStatus) -> ErrorStatus {
    match status {
        QueryErrorStatus::Permanent => ErrorStatus::Permanent,
        QueryErrorStatus::Temporary => ErrorStatus::Temporary,
        QueryErrorStatus::Persistent => ErrorStatus::Persistent,
    }
}

/// Maps a native engine error code to the closest adapter code.
///
/// Most native codes map 1:1 to the same-named adapter code. Explicit boundary
/// translations remain visible here and in [`ErrorCode`] above:
/// - **Protocol kind translations** (`SourceAccessDenied` -> `PermissionDenied`,
///   `SourceUnauthenticated` -> `Unauthenticated`, `SourceObjectNotFound` ->
///   `NotFound`) project native `DependencyFailure` into gRPC/Flight categories.
/// - **Name conversions** (`InvalidPlan` -> `InvalidExecutionPlan`,
///   `InvalidAttemptCorrelation` -> `InvalidRequest`) map native IR and
///   correlation codes onto adapter-level codes.
/// - **Many-to-one projection** (`UnsupportedPipelineContract` ->
///   `UnsupportedOperator`) merges pipeline-contract rejections onto the public
///   operator code because the adapter has no pipeline-contract code.
///   `Error::from_native` preserves the exact native code in `native_code`.
pub(crate) fn code_for_native_error(code: QueryErrorCode) -> ErrorCode {
    match code {
        // Explicit many-to-one projection (`native_code` preserves the exact native code).
        QueryErrorCode::UnsupportedPipelineContract => ErrorCode::UnsupportedOperator,
        // Explicit name conversions onto adapter-level codes.
        QueryErrorCode::InvalidPlan => ErrorCode::InvalidExecutionPlan,
        QueryErrorCode::InvalidAttemptCorrelation => ErrorCode::InvalidRequest,
        // Explicit protocol-kind translations (native `DependencyFailure` ->
        // adapter `PermissionDenied` / `Unauthenticated` / `NotFound`).
        QueryErrorCode::SourceAccessDenied => ErrorCode::SourceAccessDenied,
        QueryErrorCode::SourceUnauthenticated => ErrorCode::SourceUnauthenticated,
        QueryErrorCode::SourceObjectNotFound => ErrorCode::SourceObjectNotFound,
        // Native memory codes whose label, kind, and status are delegated directly in `ErrorCode`.
        QueryErrorCode::QueryMemoryLimitExceeded => ErrorCode::QueryMemoryLimitExceeded,
        QueryErrorCode::DeviceOutOfMemory => ErrorCode::DeviceOutOfMemory,
        QueryErrorCode::DeviceAllocationFailed => ErrorCode::DeviceAllocationFailed,
        // 1:1 native-to-adapter mappings.
        QueryErrorCode::Cancelled => ErrorCode::Cancelled,
        QueryErrorCode::UnsupportedOperator => ErrorCode::UnsupportedOperator,
        QueryErrorCode::UnsupportedExpression => ErrorCode::UnsupportedExpression,
        QueryErrorCode::UnsupportedType => ErrorCode::UnsupportedType,
        QueryErrorCode::InvalidConfiguration => ErrorCode::InvalidConfiguration,
        QueryErrorCode::GraphInputInvalid => ErrorCode::GraphInputInvalid,
        QueryErrorCode::RapidsInvalidInput => ErrorCode::RapidsInvalidInput,
        QueryErrorCode::RapidsUnsupported => ErrorCode::RapidsUnsupported,
        QueryErrorCode::SizeOverflow => ErrorCode::SizeOverflow,
        QueryErrorCode::HostMaterializationLimitExceeded => ErrorCode::HostMaterializationLimitExceeded,
        QueryErrorCode::RapidsTemporaryFailure => ErrorCode::RapidsTemporaryFailure,
        QueryErrorCode::RapidsPersistentFailure => ErrorCode::RapidsPersistentFailure,
        QueryErrorCode::RapidsDependencyFailure => ErrorCode::RapidsDependencyFailure,
        QueryErrorCode::AlgorithmDidNotConverge => ErrorCode::AlgorithmDidNotConverge,
        QueryErrorCode::SourceTemporaryFailure => ErrorCode::SourceTemporaryFailure,
        QueryErrorCode::SourceDependencyFailure => ErrorCode::SourceDependencyFailure,
        QueryErrorCode::RapidsInvariantViolation => ErrorCode::RapidsInvariantViolation,
        QueryErrorCode::MemoryReservationFailed => ErrorCode::MemoryReservationFailed,
        QueryErrorCode::ServiceOverloaded => ErrorCode::ServiceOverloaded,
        QueryErrorCode::QueryBudgetUnavailable => ErrorCode::QueryBudgetUnavailable,
        QueryErrorCode::DeviceFault => ErrorCode::DeviceFault,
        QueryErrorCode::CleanupFailed => ErrorCode::CleanupFailed,
        QueryErrorCode::InternalInvariantViolation => ErrorCode::InternalInvariantViolation,
        QueryErrorCode::Internal => ErrorCode::Internal,
    }
}
