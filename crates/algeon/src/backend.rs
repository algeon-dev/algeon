//! Share one GPU backend across DataFusion sessions.
//!
//! Start with [`GpuBackend::builder`], create a
//! [session](GpuBackend::session) and run [SQL](GpuBackend::sql).
//! At service shutdown, await [`GpuBackend::close_and_wait_async`]
//! or use [`GpuBackend::close_and_wait`] on a synchronous thread.

#[cfg(test)]
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use datafusion::{
    execution::{SessionState, SessionStateBuilder},
    prelude::SessionContext,
};
use query_planning::error::QueryError;
#[cfg(all(test, feature = "cugraph"))]
use query_planning::error::Result as QueryEngineResult;
#[cfg(feature = "qualification")]
pub use query_runtime::runtime::DeviceQuarantineInjection;
#[cfg(all(test, feature = "cugraph"))]
use query_runtime::runtime::QueryHandle;
pub use query_runtime::runtime::{
    DeviceCapabilities, GpuDeviceCapacityProbe, GpuDeviceMemoryLimit, GpuMemoryOwnership, VectorIndexStoreConfig,
};
use query_runtime::runtime::{
    GpuBackendConfig, GpuBackendCore, GpuBackendSession, QueryExecutionConfig, QueueBounds, ValidatedGpuBackendConfig,
    probe_device_capacity,
};
/// Device settings shared with the query runtime.
pub use query_runtime::{
    runtime::GpuBackendDeviceConfig as GpuDeviceConfig,
    runtime::GpuBackendDeviceInstallationBounds as GpuDeviceInstallationBounds,
    runtime::GpuBackendDeviceProfile as GpuDeviceProfile,
};

#[cfg(feature = "cugraph")]
use crate::cugraph_sql::GraphBfsSingleflightSnapshot;
use crate::{
    build_info::{algeon_version_table_function, build_info},
    error::{Error, QueryResult, Result},
    native_exec::{NativeExecutionConfig, QueryAdmissionSource, SourceChunking},
    observability::{
        BackendDiagnostics, BackendMetricsSnapshot, DeviceTelemetrySnapshot, GpuBackendCloseSnapshot,
        GpuBackendDeviceStartupRecord, GpuBackendFault, KvikioProcessConfig,
    },
    planner::{GpuExecutionMode, NativeOptimizerConfig, NativeOptimizerOptions},
    s3_storage::install_s3_storage,
    session::{AlgeonSessionStateBuilderExt, SessionBuilder, installed_algeon_native_optimizer_config},
};
#[cfg(feature = "cuvs")]
use crate::{error::ErrorCode, loaded_library::loaded_library_build_id};

/// The GPU backend shared by all DataFusion sessions in a process.
///
/// Clone the handle to share it across requests. Closing any clone stops
/// new attempts and admissions for every session. Work that already holds
/// a permit can finish. Published reports and snapshots remain readable.
///
/// Keep a handle alive while serving queries. An idle [`SessionContext`]
/// does not keep GPU resources alive or delay shutdown. Dropping the last
/// handle starts shutdown without waiting. To detect timeouts or cleanup
/// failures, call [`Self::close_and_wait_async`] or [`Self::close_and_wait`].
#[derive(Debug, Clone)]
pub struct GpuBackend {
    /// The owning handle, through which close and shutdown coordination run.
    core: GpuBackendCore,
    /// Capability copied into installed sessions and admission sources. It
    /// admits and observes attempts; it cannot extend the backend's lifetime
    /// or its GPU ownership.
    session: GpuBackendSession,
    /// Planning template bound to `session`, copied into every installed
    /// session's native rule. It never names a device.
    optimizer_config: NativeOptimizerConfig,
    devices: Vec<GpuDeviceConfig>,
    queue_policy: GpuQueuePolicy,
}

/// Limits how many attempts can wait for a GPU and how long they can wait.
///
/// The queue is shared across devices. Set memory limits and active attempt
/// counts separately on each [`GpuDeviceProfile`]. Start with
/// [`Self::default`] and adjust either limit. Building rejects zero values.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct GpuQueuePolicy {
    max_queued_attempts: usize,
    max_queue_wait: Duration,
}

impl GpuQueuePolicy {
    /// Maximum queued admission waiters. Default 64.
    pub fn max_queued_attempts(&self) -> usize {
        self.max_queued_attempts
    }

    /// Maximum time a waiter may queue before a structured timeout. Default 30s.
    pub fn max_queue_wait(&self) -> Duration {
        self.max_queue_wait
    }

    /// Sets the number of admission waiters permitted across the backend.
    ///
    /// Validation at backend construction rejects zero.
    pub fn with_max_queued_attempts(mut self, max_queued_attempts: usize) -> Self {
        self.max_queued_attempts = max_queued_attempts;
        self
    }

    /// Sets the maximum admission queue wait before a timeout.
    ///
    /// Validation at backend construction rejects a zero duration.
    pub fn with_max_queue_wait(mut self, max_queue_wait: Duration) -> Self {
        self.max_queue_wait = max_queue_wait;
        self
    }
}

impl Default for GpuQueuePolicy {
    fn default() -> Self {
        let bounds = QueueBounds::default();
        Self { max_queued_attempts: bounds.max_waiters, max_queue_wait: bounds.max_wait }
    }
}

/// Builder for [`GpuBackend`].
#[derive(Debug, Clone, Default)]
pub struct GpuBackendBuilder {
    optimizer_config: NativeOptimizerConfig,
    devices: Vec<GpuDeviceConfig>,
    queue_policy: GpuQueuePolicy,
    attempt_completion_queue_capacity: Option<usize>,
    vector_index_store: Option<VectorIndexStoreConfig>,
}

impl GpuBackend {
    /// Starts with the default optimizer and admission queue settings.
    /// Add at least one device before calling [`GpuBackendBuilder::build`].
    pub fn builder() -> GpuBackendBuilder {
        GpuBackendBuilder::default()
    }

    /// Creates a session for relational SQL. Use [`Self::session_builder`]
    /// to register cuGraph, cuVS or cuML functions.
    pub fn session(&self) -> QueryResult<SessionContext> {
        self.session_builder().build()
    }

    /// Starts a session with your choice of GPU functions.
    /// [`SessionBuilder::build`] returns the first setup error.
    /// Use [`Self::install_on`] if you already have a DataFusion builder.
    pub fn session_builder(&self) -> SessionBuilder {
        SessionBuilder(self.install_on(SessionStateBuilder::new_with_default_features()).map_err(Into::into))
    }

    /// Adds GPU planning and admission to an existing DataFusion builder.
    ///
    /// Registers `algeon_explain_coverage()` and `algeon_version()`. The latter
    /// returns [build information](crate::build_info::build_info) and the
    /// backend's execution mode. If you [configured S3](NativeExecutionConfig::with_s3_storage),
    /// DataFusion uses the native reader's endpoint, region and credentials
    /// for unregistered `s3://` URLs.
    ///
    /// To add optional GPU functions, call the appropriate
    /// [`AlgeonSessionStateBuilderExt`] method on the returned builder.
    pub fn install_on(&self, builder: SessionStateBuilder) -> Result<SessionStateBuilder> {
        install_backend_optimizer_config(builder, &self.optimizer_config)
    }

    /// Performs controlled device quarantine for qualification tooling by
    /// closing admission on the specified device ledger. This operation does not
    /// simulate CUDA faults or alter cuDF global health, and is not a production
    /// backend mode.
    #[cfg(feature = "qualification")]
    pub fn quarantine_device_for_qualification(&self, device_ordinal: usize) -> Result<DeviceQuarantineInjection> {
        self.core.fault_injector().quarantine_device(device_ordinal).map_err(|error| {
            Error::from_native(
                "algeon_datafusion.backend.quarantine_device_for_qualification",
                "controlled device quarantine failed",
                error,
            )
        })
    }

    /// Immutable per-device construction records shared by every clone and
    /// session installed from this backend.
    pub fn device_startup_records(&self) -> &[GpuBackendDeviceStartupRecord] {
        self.core.device_startup_records()
    }

    /// Returns KvikIO process settings applied when this backend was built,
    /// including compatibility mode, thread count, and task size shared by
    /// every source read in the process. Returns `None` for builds without
    /// KvikIO support.
    pub fn kvikio_process_config(&self) -> Option<KvikioProcessConfig> {
        self.core.kvikio_process_config()
    }

    /// Checks how much memory you can assign to one CUDA device.
    ///
    /// Use `max_declarable_limit_bytes` to pick an explicit limit before
    /// [`GpuBackendBuilder::build`]. The probe reports the CUDA-visible
    /// total used for this limit and, when NVML is available, the physical
    /// total. It leaves device ownership and the memory manager unchanged.
    pub fn probe_device_capacity(
        device_ordinal: usize,
        memory_ownership: GpuMemoryOwnership,
        backend_reserve_bytes: u64,
    ) -> Result<GpuDeviceCapacityProbe> {
        probe_device_capacity(device_ordinal, memory_ownership, backend_reserve_bytes).map_err(|error| {
            Error::from_native_with_blocking_diagnostics(
                "algeon_datafusion.backend.probe_device_capacity",
                "failed to probe declarable GPU device capacity",
                error,
            )
        })
    }

    /// Returns why this backend can no longer run GPU work, or `None` while
    /// at least one GPU admits queries.
    ///
    /// A fault is permanent: every later GPU query fails with `device_fault`
    /// until you start a new process. Out-of-memory errors and failed queries
    /// are not faults. The state stays readable after shutdown.
    pub fn unrecoverable_fault(&self) -> Option<GpuBackendFault> {
        self.core.unrecoverable_fault()
    }

    /// Waits until this backend can no longer run GPU work. Returns at once
    /// if that has already happened, and never returns on a healthy backend.
    ///
    /// Algeon does not end your process. Await this in a task to stop your
    /// service and let its supervisor start a new process.
    pub async fn wait_for_unrecoverable_fault(&self) -> GpuBackendFault {
        self.core.wait_for_unrecoverable_fault().await
    }

    /// Starts shutdown without waiting. Returns `true` only for the call
    /// that started it. New attempts and admissions fail immediately.
    pub fn close(&self) -> bool {
        self.core.close()
    }

    /// Checks shutdown progress without starting shutdown.
    ///
    /// Inspect `gpu_resource_quiescent` for device release and
    /// `observation_quiescent` for pending reports and callbacks.
    pub fn close_snapshot(&self) -> GpuBackendCloseSnapshot {
        self.core.close_snapshot()
    }

    /// Starts shutdown and blocks until GPU cleanup and report delivery
    /// finish or `timeout` elapses. On Tokio, use [`Self::close_and_wait_async`].
    ///
    /// After a timeout, cleanup continues. Wait again or check
    /// [`Self::close_snapshot`]. If cleanup fails, the process retains device
    /// ownership and cannot build a replacement backend.
    ///
    /// Waiting inside an observation callback fails because shutdown must
    /// wait for that callback to return.
    pub fn close_and_wait(&self, timeout: Duration) -> Result<GpuBackendCloseSnapshot> {
        self.core.close_and_wait(timeout).map_err(|error| {
            Error::from_native("algeon_datafusion.backend.close", "failed to close GPU backend before timeout", error)
        })
    }

    /// Starts shutdown and waits on Tokio's blocking pool.
    ///
    /// Returns the same snapshot and shutdown errors as [`Self::close_and_wait`].
    /// A timeout leaves cleanup running. You can wait again.
    pub async fn close_and_wait_async(&self, timeout: Duration) -> Result<GpuBackendCloseSnapshot> {
        self.core.close_and_wait_async(timeout).await.map_err(|error| {
            Error::from_native("algeon_datafusion.backend.close", "failed to close GPU backend before timeout", error)
        })
    }

    /// Like [`Self::close_and_wait`], but blocks until shutdown completes
    /// or a shared monotonic deadline expires.
    pub fn close_and_wait_until(&self, deadline: std::time::Instant) -> Result<GpuBackendCloseSnapshot> {
        self.core.close_and_wait_until(deadline).map_err(|error| {
            Error::from_native("algeon_datafusion.backend.close", "failed to close GPU backend before deadline", error)
        })
    }

    /// Returns current metrics for this backend. Your application exports
    /// and retains the samples.
    pub fn metrics_snapshot(&self) -> BackendMetricsSnapshot {
        self.session.backend_metrics_snapshot()
    }

    /// Reads the backend's admission, ledger, cache, memory-failure, and
    /// execution-pool reports once. The ledgers are the admission authority;
    /// the other reports are diagnostic cross-checks.
    pub fn diagnostics(&self) -> Result<BackendDiagnostics> {
        self.session.diagnostics().map_err(|error| {
            Error::from_native("algeon_datafusion.backend.diagnostics", "failed to read backend diagnostics", error)
        })
    }

    /// Returns the immutable queue bounds shared by sessions installed from this backend.
    pub fn queue_policy(&self) -> &GpuQueuePolicy {
        &self.queue_policy
    }

    /// Returns diagnostic CUDA/NVML samples. The samples carry no admission state.
    pub fn device_telemetry_snapshots(&self) -> Result<Vec<DeviceTelemetrySnapshot>> {
        self.session.device_telemetry_snapshots().map_err(|error| {
            Error::from_native(
                "algeon_datafusion.backend.device_telemetry_snapshots",
                "failed to read device telemetry snapshots",
                error,
            )
        })
    }

    /// Tests whether both handles refer to the same backend generation.
    ///
    /// Cloned handles compare equal; matching device declarations alone do not.
    pub fn same_backend(&self, other: &Self) -> bool {
        self.core.identity() == other.core.identity()
    }

    pub(crate) fn session_capability(&self) -> &GpuBackendSession {
        &self.session
    }

    /// Whether the session's installed native optimizer is bound to this
    /// backend for query admission.
    ///
    /// Returns false when the session has no native optimizer installed, the
    /// installed optimizer is bound to another backend, or its execution
    /// config carries no query admission authority.
    pub fn is_session_state_bound(&self, state: &SessionState) -> bool {
        installed_algeon_native_optimizer_config(state)
            .is_some_and(|optimizer_config| self.is_execution_config_bound(optimizer_config.native_execution_config()))
    }

    /// Whether the config's query admission source is bound to this backend's
    /// session for query admission.
    pub(crate) fn is_execution_config_bound(&self, config: &NativeExecutionConfig) -> bool {
        config.query_admission_source_matches(&self.session)
    }

    /// Returns the planning template bound to this backend's admission authority.
    pub fn optimizer_config(&self) -> &NativeOptimizerConfig {
        &self.optimizer_config
    }

    /// Exact-request BFS coalescing counters shared by sessions from this backend.
    #[cfg(feature = "cugraph")]
    pub fn cugraph_bfs_singleflight_snapshot(&self) -> GraphBfsSingleflightSnapshot {
        self.optimizer_config.native_execution_config().bfs_singleflight().snapshot()
    }

    /// Returns the validated device declarations retained at backend construction.
    pub fn devices(&self) -> &[GpuDeviceConfig] {
        &self.devices
    }

    fn build_bounded(
        optimizer_config: NativeOptimizerConfig,
        configured_devices: Vec<GpuDeviceConfig>,
        queue_policy: GpuQueuePolicy,
        attempt_completion_queue_capacity: Option<usize>,
        vector_index_store: Option<VectorIndexStoreConfig>,
    ) -> Result<Self> {
        let validated = validated_backend_construction(
            optimizer_config,
            configured_devices,
            queue_policy,
            attempt_completion_queue_capacity,
            vector_index_store,
        )?;
        let devices = validated.core_config.devices().cloned().collect();
        let core = GpuBackendCore::new(validated.core_config).map_err(|error| {
            backend_core_build_error("failed to initialize ownership-enforcing GPU backend core", error)
        })?;
        let session = core.session_capability();
        let max_device_total_memory_bytes = core
            .device_startup_records()
            .iter()
            .map(|record| record.facts.total_bytes)
            .max()
            .expect("a published backend has a startup record for each validated device");
        let min_default_query_grant_bytes = core
            .device_startup_records()
            .iter()
            .map(|record| record.resource_profile.default_query_limit_bytes)
            .min()
            .expect("a published backend has a startup record for each validated device");
        // Keep this as the unadmitted planning template. Every execution
        // context is materialized from the device selected by the per-device
        // ledger and its immutable grant.
        let execution_config =
            validated.optimizer_config.native_execution_config().clone().with_query_admission_source(
                QueryAdmissionSource::new(
                    session.clone(),
                    max_device_total_memory_bytes,
                    min_default_query_grant_bytes,
                ),
            );
        let optimizer_config = validated.optimizer_config.with_native_execution_config(execution_config);
        Ok(GpuBackend { core, session, optimizer_config, devices, queue_policy: validated.queue_policy })
    }
}

/// Wraps a native backend-core construction failure for the `build()` boundary.
///
/// Construction refuses with its structured cause (`reason` plus the byte
/// counts the caller needs to pick a declarable capacity) attached as native
/// facts. This wrapper folds that cause into the adapter message so consumers
/// that only print the outermost error still see the actionable numbers.
/// Without the fold, such a consumer sees only the adapter message.
fn backend_core_build_error(message: &'static str, source: QueryError) -> Error {
    Error::from_native_with_blocking_diagnostics("algeon_datafusion.backend.gpu_core", message, source)
}

pub(crate) fn install_backend_optimizer_config(
    builder: SessionStateBuilder,
    optimizer_config: &NativeOptimizerConfig,
) -> Result<SessionStateBuilder> {
    let builder = match optimizer_config.native_execution_config().s3_storage() {
        Some(storage) => install_s3_storage(builder, storage)?,
        None => builder,
    };
    let mut builder = builder.with_algeon_native(optimizer_config.clone());
    let version = algeon_version_table_function(optimizer_config.execution_mode());
    builder.table_functions().get_or_insert_with(Default::default).insert(version.name().to_string(), version);
    Ok(builder)
}

/// Validated backend-builder input shared by production construction and root
/// unit tests.
///
/// Normalizes and validates profiles, ownership, queue parameters, and
/// execution configuration prior to lease acquisition or CUDA resource creation.
/// Production `build()` performs the subsequent stage of lease acquisition and
/// `GpuBackendCore` construction.
#[derive(Debug)]
struct ValidatedBackendConstruction {
    optimizer_config: NativeOptimizerConfig,
    queue_policy: GpuQueuePolicy,
    core_config: ValidatedGpuBackendConfig,
}

fn validated_backend_construction(
    optimizer_config: NativeOptimizerConfig,
    configured_devices: Vec<GpuDeviceConfig>,
    queue_policy: GpuQueuePolicy,
    attempt_completion_queue_capacity: Option<usize>,
    vector_index_store: Option<VectorIndexStoreConfig>,
) -> Result<ValidatedBackendConstruction> {
    let service_config = backend_query_execution_config(optimizer_config.native_execution_config());
    let mut core_config =
        GpuBackendConfig::new(configured_devices, service_config, backend_queue_bounds(&queue_policy));
    if let Some(capacity) = attempt_completion_queue_capacity {
        core_config = core_config.with_attempt_completion_queue_capacity(capacity);
    }
    if let Some(store) = vector_index_store {
        core_config = core_config.with_vector_index_store(store.with_writer_build(index_writer_build()?));
    }
    let core_config = core_config.validate().map_err(|error| {
        backend_core_build_error("invalid ownership-enforcing GPU backend core configuration", error)
    })?;
    Ok(ValidatedBackendConstruction { optimizer_config, queue_policy, core_config })
}

/// Names this build in the identity of stored vector indexes. The build IDs
/// tell apart cuVS libraries of one version, whose file formats can differ. A
/// library that cannot be identified must not read files of another one.
#[cfg(feature = "cuvs")]
fn index_writer_build() -> Result<String> {
    let build = build_info();
    let mut identity = format!("algeon {} {}", build.version, build.git_commit.unwrap_or("unknown"));
    for library in ["libcuvs.so", "libcuvs_c.so"] {
        let build_id = loaded_library_build_id(library).ok_or_else(|| {
            Error::new(
                ErrorCode::InvalidConfiguration,
                "algeon_datafusion.backend.vector_index_store",
                "a vector index directory needs a cuVS library with a GNU build ID; link it with --build-id",
            )
            .with_log_safe_fact("library", library)
        })?;
        identity.push_str(&format!(" {library}={build_id}"));
    }
    Ok(identity)
}

/// Without the `cuvs` feature no index is written or read.
#[cfg(not(feature = "cuvs"))]
fn index_writer_build() -> Result<String> {
    let build = build_info();
    Ok(format!("algeon {} {}", build.version, build.git_commit.unwrap_or("unknown")))
}

/// Test fixture for paths that execute an installed GPU backend. The
/// process lease remains production-exclusive; tests serialize construction
/// and deterministically close the backend before releasing the fixture lock.
#[cfg(test)]
pub(crate) struct InstalledTestGpuBackend {
    backend: Option<GpuBackend>,
    _serial: MutexGuard<'static, ()>,
}

#[cfg(test)]
impl InstalledTestGpuBackend {
    pub(crate) fn new() -> Self {
        Self::with_config(
            NativeExecutionConfig::new(
                SourceChunking::try_new(64 * 1024 * 1024, 2, 3, 1).expect("valid source chunking"),
            ),
            GpuDeviceProfile::new(0)
                .with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 256 * 1024 * 1024 }),
            GpuQueuePolicy::default(),
        )
    }

    /// Builds a serialized backend instance with test-selected immutable resource
    /// and queue envelopes. Tests retain this fixture for the full lifetime of
    /// every config or ticket cloned from its backend.
    pub(crate) fn with_config(
        native_execution_config: NativeExecutionConfig,
        device_profile: GpuDeviceProfile,
        queue_policy: GpuQueuePolicy,
    ) -> Self {
        Self::with_config_and_execution_mode(
            native_execution_config,
            device_profile,
            queue_policy,
            GpuExecutionMode::NativePreferred,
        )
    }

    /// Builds a serialized backend instance with an explicit execution mode. This
    /// keeps integration tests on the same frozen backend-installation path as
    /// production cells that require native execution.
    pub(crate) fn with_config_and_execution_mode(
        native_execution_config: NativeExecutionConfig,
        device_profile: GpuDeviceProfile,
        queue_policy: GpuQueuePolicy,
        execution_mode: GpuExecutionMode,
    ) -> Self {
        static SERIAL: Mutex<()> = Mutex::new(());

        let serial = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let device = GpuDeviceConfig::new(device_profile, GpuMemoryOwnership::WholeDeviceExclusive);
        // Reports of attempts no caller awaits, such as the internal attempt of
        // a plain `collect`, queue here for tests to inspect.
        let backend = GpuBackend::builder()
            .with_native_execution_config(native_execution_config)
            .with_execution_mode(execution_mode)
            .with_devices([device])
            .with_queue_policy(queue_policy)
            .with_attempt_completion_queue_capacity(64)
            .build()
            .expect("test backend configuration must be valid");
        Self { backend: Some(backend), _serial: serial }
    }

    pub(crate) fn backend(&self) -> &GpuBackend {
        self.backend.as_ref().expect("test backend remains live until fixture drop")
    }

    pub(crate) fn optimizer_config(&self) -> &NativeOptimizerConfig {
        self.backend().optimizer_config()
    }

    #[cfg(feature = "cugraph")]
    pub(crate) fn admit_query(&self) -> QueryEngineResult<QueryHandle> {
        self.backend().session_capability().admit_query()
    }

    pub(crate) fn install_on(&self, builder: SessionStateBuilder) -> Result<SessionStateBuilder> {
        self.backend().install_on(builder)
    }
}

#[cfg(test)]
impl Default for InstalledTestGpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
impl Drop for InstalledTestGpuBackend {
    fn drop(&mut self) {
        let Some(backend) = self.backend.take() else {
            return;
        };
        let close = backend.close_and_wait(Duration::from_secs(10));
        drop(backend);
        if let Err(error) = close
            && !std::thread::panicking()
        {
            panic!("root GPU unit test backend failed to close: {error}");
        }
    }
}

impl GpuBackendBuilder {
    /// Retain bounded reports whose completion receivers were abandoned.
    pub fn with_attempt_completion_queue_capacity(mut self, capacity: usize) -> Self {
        self.attempt_completion_queue_capacity = Some(capacity);
        self
    }

    /// Sets which SQL operators can run on the CPU. The default is
    /// [`GpuExecutionMode::NativeRequired`].
    pub fn with_execution_mode(mut self, mode: GpuExecutionMode) -> Self {
        self.optimizer_config = self.optimizer_config.with_execution_mode(mode);
        self
    }

    /// Sets execution options for native plans. Configure memory limits
    /// and device capacity separately on [`GpuDeviceProfile`].
    pub fn with_native_execution_config(mut self, native_execution_config: NativeExecutionConfig) -> Self {
        self.optimizer_config = self.optimizer_config.with_native_execution_config(native_execution_config);
        self
    }

    /// Sets the native optimizer options used after lowering.
    pub fn with_native_optimizer_options(mut self, options: NativeOptimizerOptions) -> Self {
        self.optimizer_config = self.optimizer_config.with_native_optimizer_options(options);
        self
    }

    /// Adds a CUDA device with automatic capacity and two active query slots.
    ///
    /// Use this only when your process owns the whole device's allocator.
    /// The [default profile](GpuDeviceProfile::new) divides the available
    /// query memory between both slots even when one is idle. Duplicate
    /// ordinals fail validation. For partitions or custom limits, use [`Self::with_devices`].
    pub fn add_exclusive_device(mut self, ordinal: usize) -> Self {
        self.devices
            .push(GpuDeviceConfig::new(GpuDeviceProfile::new(ordinal), GpuMemoryOwnership::WholeDeviceExclusive));
        self
    }

    /// Replaces all previously configured devices, including devices added by
    /// [`Self::add_exclusive_device`].
    pub fn with_devices(mut self, devices: impl IntoIterator<Item = GpuDeviceConfig>) -> Self {
        self.devices = devices.into_iter().collect();
        self
    }

    /// Sets the queue limits shared by all devices.
    pub fn with_queue_policy(mut self, queue_policy: GpuQueuePolicy) -> Self {
        self.queue_policy = queue_policy;
        self
    }

    /// Keeps built vector indexes in a directory, so that a later process
    /// loads them instead of building them again. The default keeps indexes
    /// only in GPU memory.
    ///
    /// Indexes are loaded into the cache share of a device, so at least one
    /// device profile needs a nonzero
    /// [`cache_cap_bytes`](GpuDeviceProfile::with_cache_cap_bytes).
    pub fn with_vector_index_store(mut self, store: VectorIndexStoreConfig) -> Self {
        self.vector_index_store = Some(store);
        self
    }

    /// Validates the declaration, claims process GPU ownership, and initializes the backend.
    ///
    /// Returns a typed configuration, discovery, ownership, or resource-initialization
    /// error if construction cannot publish a usable backend. Use [`Self::validate`]
    /// for checks that do not acquire GPU resources.
    pub fn build(self) -> Result<GpuBackend> {
        GpuBackend::build_bounded(
            self.optimizer_config,
            self.devices,
            self.queue_policy,
            self.attempt_completion_queue_capacity,
            self.vector_index_store,
        )
    }

    /// Checks device settings, installation bounds, memory manager options
    /// and queue limits without claiming devices or initializing CUDA.
    ///
    /// The builder can still be used after validation. [`Self::build`] also
    /// checks capacity against the detected devices.
    /// To check capacity separately, use [`GpuBackend::probe_device_capacity`].
    pub fn validate(&self) -> Result<()> {
        validated_backend_construction(
            self.optimizer_config.clone(),
            self.devices.clone(),
            self.queue_policy.clone(),
            self.attempt_completion_queue_capacity,
            self.vector_index_store.clone(),
        )?;
        Ok(())
    }
}

fn backend_query_execution_config(execution_config: &NativeExecutionConfig) -> QueryExecutionConfig {
    let SourceChunking {
        max_source_chunk_bytes,
        max_row_groups_per_chunk,
        max_retry_attempts,
        min_retry_chunk_row_groups,
    } = execution_config.source_chunking();
    QueryExecutionConfig {
        lakehouse_cache_fill: execution_config.lakehouse_cache_fill_config().clone(),
        source_storage_profiles: execution_config.source_storage_profiles().to_vec(),
        source_scheduler_policy: execution_config.source_scheduler_policy(),
        source_chunk_planning_mode: execution_config.source_chunk_planning_mode(),
        statistical_aggregate_execution_mode: execution_config.statistical_aggregate_execution_mode(),
        planning_policy: execution_config.planning_policy(),
        source_chunk_planning_options: execution_config.source_chunk_planning_options(),
        max_source_chunk_bytes: max_source_chunk_bytes.get(),
        max_row_groups_per_chunk: max_row_groups_per_chunk.get(),
        max_retry_attempts: max_retry_attempts.get(),
        min_retry_chunk_row_groups: min_retry_chunk_row_groups.get(),
    }
}

fn backend_queue_bounds(queue_policy: &GpuQueuePolicy) -> QueueBounds {
    QueueBounds { max_waiters: queue_policy.max_queued_attempts, max_wait: queue_policy.max_queue_wait }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cudf::testing;
    use datafusion::{
        catalog::Session,
        common::Result as DataFusionResult,
        execution::{SessionStateBuilder, context::QueryPlanner},
        logical_expr::LogicalPlan,
        physical_plan::ExecutionPlan,
        physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner},
    };
    use query_planning::error::{QueryError, QueryErrorCode};
    use tokio::runtime::Builder as TestRuntimeBuilder;

    use super::*;
    use crate::{
        error::{ErrorCode, ErrorKind},
        planner::GpuExecutionMode,
        session::{AlgeonSessionStateBuilderExt, installed_algeon_native_optimizer_config},
    };

    fn backend_builder(device_ordinals: &[usize]) -> GpuBackendBuilder {
        let devices = device_ordinals.iter().copied().map(|ordinal| {
            GpuDeviceConfig::new(
                GpuDeviceProfile::new(ordinal).with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 4096 }),
                GpuMemoryOwnership::WholeDeviceExclusive,
            )
        });
        GpuBackend::builder().with_devices(devices)
    }

    fn bounded_execution_config() -> NativeExecutionConfig {
        NativeExecutionConfig::new(SourceChunking::try_new(1024, 1, 3, 1).expect("valid source chunking"))
    }

    fn bounded_backend_builder(device_ordinals: &[usize]) -> GpuBackendBuilder {
        backend_builder(device_ordinals).with_native_execution_config(bounded_execution_config())
    }

    fn validated(builder: GpuBackendBuilder) -> Result<super::ValidatedBackendConstruction> {
        let GpuBackendBuilder { optimizer_config, devices, queue_policy, attempt_completion_queue_capacity, .. } =
            builder;
        super::validated_backend_construction(
            optimizer_config,
            devices,
            queue_policy,
            attempt_completion_queue_capacity,
            None,
        )
    }

    fn validated_devices(backend: &super::ValidatedBackendConstruction) -> Vec<GpuDeviceConfig> {
        backend.core_config.devices().cloned().collect()
    }

    #[test]
    fn backend_validation_projection_keeps_device_configs_independent() {
        let devices = vec![
            GpuDeviceConfig::new(
                GpuDeviceProfile::new(0)
                    .with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 4096 })
                    .with_default_query_limit_bytes(512)
                    .with_source_work_per_attempt(1)
                    .with_max_active_attempts(2)
                    .with_installation_bounds(GpuDeviceInstallationBounds::new(4, 3, 2))
                    .with_telemetry(false),
                GpuMemoryOwnership::WholeDeviceExclusive,
            ),
            GpuDeviceConfig::new(
                GpuDeviceProfile::new(1)
                    .with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 8192 })
                    .with_backend_reserve_bytes(256)
                    .with_default_query_limit_bytes(1024)
                    .with_source_work_per_attempt(3)
                    .with_max_active_attempts(1)
                    .with_installation_bounds(GpuDeviceInstallationBounds::new(4, 2, 1)),
                GpuMemoryOwnership::WholeDeviceExclusive,
            ),
        ];
        let policy = GpuQueuePolicy::default().with_max_queued_attempts(8);
        let backend = validated(
            GpuBackend::builder()
                .with_native_execution_config(bounded_execution_config())
                .with_devices(devices.clone())
                .with_queue_policy(policy),
        )
        .unwrap();

        assert_eq!(backend.queue_policy.max_queued_attempts(), 8);
        assert_eq!(validated_devices(&backend), devices);
        // Validation preserves the configured envelopes but does not resolve a
        // runtime query limit or manufacture a grant.
        assert_eq!(validated_devices(&backend)[0].profile().default_query_limit_bytes(), Some(512));
        assert_eq!(
            backend.optimizer_config.native_execution_config().source_chunking(),
            SourceChunking::try_new(1024, 1, 3, 1).expect("valid source chunking")
        );
    }

    #[test]
    fn backend_rejects_invalid_queue_policy_bounds() {
        for policy in [
            GpuQueuePolicy::default().with_max_queued_attempts(0),
            GpuQueuePolicy::default().with_max_queue_wait(std::time::Duration::ZERO),
        ] {
            let error = validated(bounded_backend_builder(&[0]).with_queue_policy(policy)).unwrap_err();
            assert_eq!(error.code(), ErrorCode::InvalidConfiguration);
        }
    }

    #[test]
    fn backend_install_installs_optimizer_rule_matching_backend_config() {
        let native_execution_config =
            NativeExecutionConfig::new(SourceChunking::try_new(1024, 2, 4, 2).expect("valid source chunking"));
        let optimizer_options = NativeOptimizerOptions::disabled();
        let device = GpuDeviceConfig::new(
            GpuDeviceProfile::new(0).with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 4096 }),
            GpuMemoryOwnership::WholeDeviceExclusive,
        );
        let builder = GpuBackend::builder().with_devices([device]);
        for (builder, mode) in [
            (
                builder
                    .clone()
                    .with_execution_mode(GpuExecutionMode::NativePreferred)
                    .with_native_execution_config(native_execution_config.clone())
                    .with_native_optimizer_options(optimizer_options.clone()),
                GpuExecutionMode::NativePreferred,
            ),
            (
                builder
                    .with_native_optimizer_options(optimizer_options.clone())
                    .with_native_execution_config(native_execution_config.clone())
                    .with_execution_mode(GpuExecutionMode::NativeRequired),
                GpuExecutionMode::NativeRequired,
            ),
        ] {
            let backend = validated(builder).unwrap();
            let state = super::install_backend_optimizer_config(SessionStateBuilder::new(), &backend.optimizer_config)
                .unwrap()
                .build();
            let installed = installed_algeon_native_optimizer_config(&state).unwrap();
            assert_eq!(installed.execution_mode(), mode);
            assert_eq!(installed.native_optimizer_options(), &optimizer_options);
            assert_eq!(
                installed.native_execution_config().source_chunking(),
                native_execution_config.source_chunking()
            );
            assert_eq!(
                installed.native_execution_config().max_source_reads_in_flight(),
                native_execution_config.max_source_reads_in_flight()
            );
            assert!(!state.config_options().entries().iter().any(|entry| entry.key.starts_with("algeon_datafusion.")));
        }
    }

    #[test]
    fn tests_cases_1() {
        testing::run_named_cases(&[
            (
                "backend_session_binding_predicate_tracks_installed_backend_identity",
                backend_session_binding_predicate_tracks_installed_backend_identity,
            ),
            (
                "backend_can_install_independent_custom_planner_and_cuvs_sessions",
                backend_can_install_independent_custom_planner_and_cuvs_sessions,
            ),
            (
                "backend_session_binding_predicate_rejects_sessions_from_another_backend",
                backend_session_binding_predicate_rejects_sessions_from_another_backend,
            ),
            ("backend_async_close_returns_the_sync_close_snapshot_contract", || {
                TestRuntimeBuilder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("case runtime")
                    .block_on(backend_async_close_returns_the_sync_close_snapshot_contract())
            }),
            (
                "backend_probe_device_capacity_reports_live_cuda_totals",
                backend_probe_device_capacity_reports_live_cuda_totals,
            ),
        ]);
    }

    fn backend_session_binding_predicate_tracks_installed_backend_identity() {
        let backend = InstalledTestGpuBackend::new();

        let bound_state = backend.install_on(SessionStateBuilder::new()).unwrap().build();
        assert!(
            backend.backend().is_session_state_bound(&bound_state),
            "a session installed by this backend is bound to it"
        );

        let uninstalled_state = SessionStateBuilder::new().build();
        assert!(
            !backend.backend().is_session_state_bound(&uninstalled_state),
            "a session without the native optimizer is not bound"
        );

        let planning_only_state =
            SessionStateBuilder::new().with_algeon_native(NativeOptimizerConfig::default()).build();
        assert!(
            !backend.backend().is_session_state_bound(&planning_only_state),
            "an installed optimizer without admission authority is not bound"
        );
    }

    #[derive(Debug)]
    struct SentinelQueryPlanner;

    #[async_trait::async_trait]
    impl QueryPlanner for SentinelQueryPlanner {
        async fn create_physical_plan(
            &self,
            logical_plan: &LogicalPlan,
            session: &dyn Session,
        ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
            DefaultPhysicalPlanner::default().create_physical_plan(logical_plan, session).await
        }
    }

    fn backend_can_install_independent_custom_planner_and_cuvs_sessions() {
        let backend = InstalledTestGpuBackend::new();
        let core_builder = SessionStateBuilder::new().with_query_planner(Arc::new(SentinelQueryPlanner));
        let core_state = backend.install_on(core_builder).expect("core install succeeds").build();
        let any = core_state.query_planner().as_ref() as &dyn std::any::Any;
        assert!(any.is::<SentinelQueryPlanner>());
        assert!(backend.backend().is_session_state_bound(&core_state));

        let cuvs_builder = SessionStateBuilder::new_with_default_features();
        let cuvs_builder = backend.install_on(cuvs_builder).expect("backend install succeeds");
        let cuvs_state = cuvs_builder.try_with_cuvs_sql().expect("cuVS install succeeds").build();
        assert!(backend.backend().is_session_state_bound(&cuvs_state));
    }

    fn backend_session_binding_predicate_rejects_sessions_from_another_backend() {
        let first = InstalledTestGpuBackend::new();
        let first_state = first.install_on(SessionStateBuilder::new()).unwrap().build();
        drop(first);

        let second = InstalledTestGpuBackend::new();
        assert!(
            !second.backend().is_session_state_bound(&first_state),
            "a session installed by another backend is not bound"
        );
    }

    #[test]
    fn backend_install_with_cugraph_sql_preserves_conflicting_reinstall_error() {
        use crate::{
            cugraph_sql::{CugraphGraphOptions, CugraphSqlConfig},
            error::DataFusionErrorExt,
        };

        let backend = validated(bounded_backend_builder(&[0])).unwrap();
        let mut installed =
            super::install_backend_optimizer_config(SessionStateBuilder::new(), &backend.optimizer_config)
                .unwrap()
                .try_with_cugraph_sql(CugraphSqlConfig::default())
                .unwrap();
        // Carry the installed catalog (including the cugraph family) into a fresh
        // builder whose table functions are empty, so the conflicting family
        // projection is the failure.
        let builder = SessionStateBuilder::new().with_config(installed.config().as_ref().unwrap().clone());
        let conflicting = CugraphSqlConfig {
            default_graph_options: CugraphGraphOptions { directed: false, ..Default::default() },
            ..Default::default()
        };
        let error = builder.try_with_cugraph_sql(conflicting).unwrap_err();
        let typed = error.find_algeon_error().expect("structured error");
        assert_eq!(typed.code(), ErrorCode::InvalidRequest);
        assert_eq!(typed.operation(), "algeon_datafusion.gpu_functions.install");
        assert!(typed.message().contains("conflicting GPU function family installation"));
    }

    async fn backend_async_close_returns_the_sync_close_snapshot_contract() {
        let backend = InstalledTestGpuBackend::new();

        let snapshot = backend
            .backend()
            .close_and_wait_async(std::time::Duration::from_secs(10))
            .await
            .expect("async close waits for backend quiescence");
        assert!(snapshot.gpu_resource_quiescent);
        assert!(snapshot.observation_quiescent);
    }

    #[cfg(feature = "qualification")]
    #[test]
    fn backend_qualification_quarantine_rejects_unknown_ordinal_with_adapter_operation() {
        let backend = InstalledTestGpuBackend::new();

        let error = backend
            .backend()
            .quarantine_device_for_qualification(usize::MAX)
            .expect_err("quarantine must reject an ordinal with no installed ledger");
        assert_eq!(error.operation(), "algeon_datafusion.backend.quarantine_device_for_qualification");
        assert!(error.fact_value("native_code").is_some());
    }

    #[test]
    fn backend_builder_validate_accepts_consistent_declaration_without_gpu_resources() {
        let builder = bounded_backend_builder(&[0]).add_exclusive_device(0);
        let replacement = GpuDeviceConfig::new(
            GpuDeviceProfile::new(1).with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 4096 }),
            GpuMemoryOwnership::WholeDeviceExclusive,
        );
        let builder = builder.with_devices([replacement.clone()]);
        builder.validate().expect("replacement removes the duplicate device");
        assert_eq!(validated_devices(&validated(builder).unwrap()), [replacement]);
    }

    #[test]
    fn backend_builder_validate_rejects_empty_devices() {
        let error = GpuBackend::builder().with_devices([]).validate().expect_err("dry-run must reject empty devices");
        assert_eq!(error.code(), ErrorCode::InvalidConfiguration);
        assert_eq!(error.fact_value("field"), Some("device_ordinals"));
        assert_eq!(error.fact_value("reason"), Some("empty"));
    }

    fn backend_probe_device_capacity_reports_live_cuda_totals() {
        let probe = GpuBackend::probe_device_capacity(0, GpuMemoryOwnership::WholeDeviceExclusive, 0)
            .expect("GPU lane provides device 0 for capacity probing");
        assert!(probe.cuda_total_bytes > 0);
        assert!(probe.cuda_free_bytes <= probe.cuda_total_bytes);
        assert_eq!(probe.owned_capacity_bytes, probe.cuda_total_bytes);
        assert_eq!(probe.max_declarable_limit_bytes, probe.cuda_total_bytes);
        assert_eq!(probe.max_managed_capacity_bytes, probe.cuda_total_bytes);
    }

    #[test]
    fn backend_core_build_error_surfaces_capacity_cause_in_display() {
        let native = QueryError::new(
            QueryErrorCode::InvalidConfiguration,
            "query_engine.gpu.device_registry.capacity",
            "explicit managed capacity cannot exceed owned device memory",
        )
        .with_fact("device_ordinal", 0_usize)
        .with_fact("configured_limit_bytes", 118111600640_u64)
        .with_fact("owned_capacity_bytes", 101973819392_u64)
        .with_fact("reason", "explicit_capacity_exceeds_owned_capacity");
        let error =
            super::backend_core_build_error("failed to initialize ownership-enforcing GPU backend core", native);
        assert_eq!(error.code(), ErrorCode::InvalidConfiguration);
        let display = error.to_string();
        assert!(display.contains("explicit_capacity_exceeds_owned_capacity"), "{display}");
        assert!(display.contains("owned_capacity_bytes=101973819392"), "{display}");
        assert!(display.contains("configured_limit_bytes=118111600640"), "{display}");
    }

    #[test]
    fn backend_builder_validate_states_the_setting_value_limit_and_largest_accepted_value() {
        const GIB: u64 = 1 << 30;
        let device = GpuDeviceConfig::new(
            GpuDeviceProfile::new(0).with_memory_limit(GpuDeviceMemoryLimit::Explicit { limit_bytes: 100 * GIB }),
            GpuMemoryOwnership::StaticPartition { allocation_limit_bytes: 95 * GIB },
        );

        let error = GpuBackend::builder()
            .with_native_execution_config(bounded_execution_config())
            .with_devices([device])
            .validate()
            .expect_err("a limit above the static partition is a configuration error");

        assert_eq!(error.code(), ErrorCode::InvalidConfiguration);
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(
            error.message().contains(
                "device 0 memory_limit_bytes is 107374182400 bytes (100.00 GiB), above the static partition of 102005473280 bytes (95.00 GiB); the largest accepted value is 102005473280 bytes (95.00 GiB)"
            ),
            "{}",
            error.message()
        );
    }

    /// A rebuilt cuVS fork keeps its version, and its files can differ.
    #[cfg(feature = "cuvs")]
    #[test]
    fn stored_indexes_name_the_loaded_cuvs_libraries() {
        let writer = index_writer_build().expect("writer build");
        for library in ["libcuvs.so", "libcuvs_c.so"] {
            let build_id = loaded_library_build_id(library).expect("build ID");
            assert!(writer.contains(&format!("{library}={build_id}")), "{writer}");
        }
    }
}
