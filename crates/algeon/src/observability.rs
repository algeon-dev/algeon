//! Stable backend observability contracts for application exporters.
//!
//! Re-exports engine snapshot and metric types for application telemetry
//! exporters. Observation snapshots are queried through [`crate::backend::GpuBackend`].
//! Device ledgers record admission grants, while TSV reports and DataFusion
//! execution metrics project from runtime observation snapshots.

pub use query_planning::plan::VectorIndexCacheBypass;
pub use query_runtime::{
    metrics::{
        BACKEND_ATTEMPT_DURATION_BUCKETS_NS, BACKEND_FUNCTION_DURATION_BUCKETS_NS, BACKEND_METRIC_DESCRIPTORS,
        BackendDurationProjectionError, BackendMetric, BackendMetricDescriptor, BackendMetricKind, BackendMetricLabel,
        BackendMetricUnit, BackendMetricUpdatePoint, VectorIndexCacheOutcome, VectorIndexCacheRow,
        VectorRowFilterCounts, backend_metric_descriptors,
    },
    observability::{
        AdmissionRequestId, GpuJobLifecycleState, RuntimeGpuJobObservation, RuntimeObservationExportError,
        RuntimeObservationExportErrorKind, RuntimeObservationExportErrorStatus, RuntimeObservationPayload,
        RuntimeTimelineEvent, SealedRuntimeObservationSnapshot, write_runtime_observation_jsonl,
    },
    runtime::{
        BACKEND_DURATION_BUCKET_COUNT, BACKEND_METRIC_DEVICE_CAPACITY, BackendAdmissionHealth,
        BackendAdmissionMetricsSnapshot, BackendAttemptDisposition, BackendAttemptDuration,
        BackendAttemptMetricsSnapshot, BackendAttemptOutcome, BackendDeviceMetricsSnapshot, BackendDiagnostics,
        BackendHistogramProjection, BackendHistogramSnapshot, BackendMetricAttribute, BackendMetricAttributeValue,
        BackendMetricProjectionError, BackendMetricSample, BackendMetricSampleValue, BackendMetricsSnapshot,
        CacheGraphActivity, CacheSourceActivity, CacheSourceEventSnapshot, CacheVectorIndexActivity, DeviceCacheReport,
        DeviceFacts, DeviceLedgerGrantRow, DeviceLedgerReport, DeviceMemoryFailureReport, DeviceResourceProfile,
        DeviceTelemetrySnapshot, DeviceTelemetryStatus, GpuBackendCloseSnapshot, GpuBackendDeviceStartupRecord,
        GpuBackendFault, GpuCacheOutcome, GpuDeviceClosure, GpuExecutionPoolSnapshot, GpuExecutionQuerySnapshot,
        GpuFunctionCache, GpuFunctionCallOutcome, GpuFunctionMetricsSnapshot, KvikioCompatMode, KvikioProcessConfig,
        QueryServiceAdmissionSnapshot,
    },
};
