use std::{sync::Arc, time::Duration};

use algeon::{
    AttemptOptions, AttemptOutcome, GpuBackend, GpuDeviceConfig, GpuDeviceMemoryLimit, GpuDeviceProfile,
    GpuMemoryOwnership, GpuQueuePolicy, QueryAttempt, QueryAttemptReport,
    attempt::SealedRuntimeObservationSnapshot,
    error::{
        Error, ErrorCode, ErrorStatus, Result,
        native::{QueryError, QueryErrorCode},
    },
    observability::{BackendMetricsSnapshot, backend_metric_descriptors},
    report::PlanningReport,
};

pub fn backend_contract() -> Result<GpuBackend> {
    let profile = GpuDeviceProfile::new(0).with_memory_limit(GpuDeviceMemoryLimit::default());
    let device = GpuDeviceConfig::new(profile, GpuMemoryOwnership::WholeDeviceExclusive);
    GpuBackend::builder().with_devices([device]).with_queue_policy(GpuQueuePolicy::default()).build()
}

pub fn attempt_contract(backend: &GpuBackend, options: AttemptOptions) -> Result<QueryAttempt> {
    let attempt = backend.begin_attempt(options)?;
    let _ = attempt.attempt_id();
    let _ = attempt.cancellation();
    let _ = attempt.completion().is_ready();
    attempt.register_sealed_report_observer(
        |_report: Option<Arc<QueryAttemptReport>>, _snapshot: SealedRuntimeObservationSnapshot| {},
    );
    Ok(attempt)
}

pub fn terminal_outcome_contract(outcome: AttemptOutcome) -> &'static str {
    outcome.stable_label()
}

pub fn error_contract(error: &Error) -> (ErrorCode, &'static str, ErrorStatus) {
    (error.code(), error.operation(), error.status())
}

pub fn native_error_contract(error: &Error) -> Option<(QueryErrorCode, String)> {
    let native = error.source_error()?.downcast_ref::<QueryError>()?;
    Some((native.code(), error.trusted_diagnostic()))
}

pub fn planning_contract() -> PlanningReport {
    PlanningReport::new()
}

pub fn metrics_contract(snapshot: &BackendMetricsSnapshot) -> usize {
    backend_metric_descriptors()
        .iter()
        .map(|descriptor| snapshot.project_backend_metric(descriptor).map_or(0, |samples| samples.len()))
        .sum()
}

pub fn close_contract(backend: &GpuBackend) -> Result<()> {
    backend.close_and_wait(Duration::from_secs(30)).map(|_| ())
}
