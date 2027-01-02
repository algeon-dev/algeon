//! Native execution context state and query-local runtime controls.
//!
//! An `ExecutionContext` serves as the runtime environment passed to each native operator.
//! It composes scopes defined in `scope`, including the per-device runtime, the query scope
//! (admitted attempt or standalone execution), the stream binding, and per-plan overlays.
//! Context cloning is lightweight and shares these scopes, while derivation selectively
//! substitutes individual scopes.
//!
//! In an admitted context, resource acquisitions (runtime, pool, grant, stream)
//! validate against a `QueryServiceResourceEpoch`. Cloned pools, grants, and stream
//! leases hold this epoch, preventing the service from reaching idle while active
//! and failing remaining work once the service or query handle closes.
//! Host synchronization fences on the context stream acquire no resources and proceed
//! without gating (see `synchronize_stream`), while standalone contexts bypass epoch tracking.
//! Governing admission and lifecycle contracts reside in
//! `website/docs/design/memory-and-query-lifetime.mdx#from-capability-validation-to-admission` and
//! `website/docs/design/memory-and-query-lifetime.mdx#resident-handoff-and-release`.

use std::sync::{Arc, Weak};

use arrow::datatypes::SchemaRef;
use cudf::{DeviceId, Error as CudfError, ReadGrant, Runtime as CudfRuntime, io::parquet::ParquetFooterCache};
use query_planning::{
    admission::AttemptCapabilityEvidence,
    chunk::SourceChunkPlanningOptions,
    correlation::{QueryId, TraceId},
    error::{QueryError, QueryErrorCode, Result},
    execution_contracts::{MemoryControlPolicy, SourceChunkPlanningMode},
    mode::StatisticalAggregateExecutionMode,
    plan::PlanFingerprint,
    policy::PlanningPolicy,
};

use super::{
    AttemptBatchStore, Eviction, GpuExecutionPool, GpuExecutorLease, MemoryGrant, ServiceStreamPool,
    SourceSchedulerPolicy, Spare,
    attempt_domain::AttemptStreamProviderRoute,
    cache::{local_parquet::GpuLocalParquetSourceCache, resident_vector_index::GpuResidentVectorIndexCache},
    gpu::{GrantIdentity, ledger::ResidentOwnerLease},
    io_lifecycle::{IoLifecycle, IoLifecycleLease},
    resident::{GpuResidentInputMap, GpuResultHandle},
    service_stream::StreamCleanupOutcome,
};
#[cfg(feature = "cugraph")]
use super::{allocator_correlation::CacheScopeCorrelationGuard, cache::resident_graph::GpuResidentGraphCache};
use crate::observability::{
    AttemptId, AttemptOutcome, MetricsRecorder, PlanExecutionId, RuntimeExecutionObservationScope,
    RuntimeObservationHandle, RuntimePlanExecutionLifecycle, RuntimeQueryLifecycle, RuntimeStreamLeaseScope,
    SealedRuntimeObservationSnapshot,
};

mod admitted;
mod auxiliary_slots;
mod cancellation;
mod epoch;
mod job_activity;
mod lakehouse;
mod leases;
mod pending_device;
mod read_ahead;
mod scope;
#[cfg(any(test, feature = "test-hooks"))]
mod standalone;
mod stream_pool;

pub(in crate::runtime) use admitted::AdmittedPlanIdentities;
pub(crate) use auxiliary_slots::{AttemptAuxiliaryPermit, AttemptAuxiliarySlots};
pub use cancellation::ExecutionCancellation;
pub(crate) use epoch::{
    QueryResourceAnchor, QueryResourceEpoch, QueryServiceEpoch, QueryServiceEpochUser, QueryServiceResourceEpoch,
};
pub(crate) use job_activity::AttemptJobActivity;
pub use job_activity::{AttemptJob, AttemptJobsEnded, RoomWindow};
pub use pending_device::PendingDeviceAllocation;
pub(in crate::runtime) use pending_device::PendingDeviceBytes;
pub(in crate::runtime) use read_ahead::ReadAheadRegistry;
pub use read_ahead::ReadAheadRelease;
use scope::QueryScope;
pub(in crate::runtime) use scope::{AdmittedAttempt, DeviceRuntime, HeldReads, PlanScope, StreamBinding};
#[cfg(any(test, feature = "test-hooks"))]
pub use standalone::{RuntimeObservationBuildError, RuntimeObservedExecutionContext, StandaloneConfig};
pub(crate) use stream_pool::QueryServiceStreamPool;

/// Immutable execution configuration shared by native query execution.
///
/// The context owns or shares the [`cudf::Runtime`] used for all device work in
/// a query. The runtime determines the CUDA device, stream, and memory resource;
/// the query engine layers its own chunk-planning, reservation, retry, and
/// boundary policies on top of that runtime. Cloning the context is cheap and
/// keeps the same runtime/cache handles.
#[derive(Debug, Clone)]
pub struct ExecutionContext {
    // Fields drop in declaration order, which attempt teardown depends on: the
    // plan scope holds the outward query anchor, and the query scope's grant
    // and domain clones go before the stream binding, whose root lease drop
    // runs the attempt's terminal cleanup (see `StreamBinding`).
    plan: Arc<PlanScope>,
    query: QueryScope,
    stream: Arc<StreamBinding>,
    device: Arc<DeviceRuntime>,
}

/// The deferred-resident phase one plan scope activated from its materialized
/// inputs. It pins the evidence proven at activation and the grant that owned
/// the input storage; later executions of the same scope validate against it
/// in `admitted`.
#[derive(Debug)]
pub(super) struct ActivatedDeferredResidentPhase {
    consumer_execution_scope_fingerprint: PlanFingerprint,
    inputs: Vec<ActivatedDeferredResidentInput>,
    capability_evidence: AttemptCapabilityEvidence,
    grant_identity: GrantIdentity,
}

/// One input that activated a deferred-resident phase. Every later execution
/// of the phase must present an input with the same data facts and the same
/// allocation under the same grant.
#[derive(Debug)]
pub(super) struct ActivatedDeferredResidentInput {
    input_name: String,
    facts: DeferredResidentFacts,
    memory_identity: cudf::DataFrameMemoryIdentity,
}

/// Data facts of one deferred resident input: the producer scope that wrote
/// it, its schema, and its row count.
#[derive(Debug, PartialEq)]
pub(super) struct DeferredResidentFacts {
    producer_execution_scope_fingerprint: PlanFingerprint,
    schema: SchemaRef,
    row_count: u64,
}

impl DeferredResidentFacts {
    pub(super) fn read(input_name: &str, input: &GpuResultHandle) -> Result<Self> {
        let producer_execution_scope_fingerprint = input.producer_execution_scope().ok_or_else(|| {
            QueryError::new(
                QueryErrorCode::InternalInvariantViolation,
                "query_engine.runtime.context",
                "an admitted deferred resident occurrence has no producer scope",
            )
            .with_fact("reason", "deferred_resident_input_scope_missing")
            .with_fact("input_name", input_name)
        })?;
        let row_count = u64::try_from(input.frame().num_rows()).map_err(|_| {
            QueryError::new(
                QueryErrorCode::SizeOverflow,
                "query_engine.runtime.context",
                "the resident input row count exceeds the admission integer range",
            )
            .with_fact("reason", "deferred_resident_input_row_count_overflow")
            .with_fact("input_name", input_name)
        })?;
        Ok(Self { producer_execution_scope_fingerprint, schema: Arc::clone(input.schema()), row_count })
    }

    pub(super) fn producer_execution_scope_fingerprint(&self) -> PlanFingerprint {
        self.producer_execution_scope_fingerprint
    }

    pub(super) fn schema(&self) -> &SchemaRef {
        &self.schema
    }
}

impl ActivatedDeferredResidentPhase {
    fn validate_inputs(&self, inputs: &GpuResidentInputMap, grant: &MemoryGrant) -> Result<()> {
        for activated in &self.inputs {
            let input = inputs.get(&activated.input_name).ok_or_else(|| {
                QueryError::new(
                    QueryErrorCode::InternalInvariantViolation,
                    "query_engine.runtime.context",
                    "the activated deferred resident input is missing",
                )
                .with_fact("reason", "deferred_resident_input_missing")
                .with_fact("input_name", &activated.input_name)
            })?;
            activated.validate_facts(input)?;
            activated.validate_binding(input, grant, self.grant_identity)?;
        }
        Ok(())
    }
}

impl ActivatedDeferredResidentInput {
    /// Binds an input whose facts already matched its admitted producer
    /// occurrence to its allocation under `grant`.
    pub(super) fn bind(
        input_name: String,
        facts: DeferredResidentFacts,
        input: &GpuResultHandle,
        grant: &MemoryGrant,
    ) -> Result<Self> {
        validate_grant_retention(&input_name, input, grant)?;
        Ok(Self { input_name, facts, memory_identity: input.frame().memory_identity() })
    }

    fn validate_facts(&self, input: &GpuResultHandle) -> Result<()> {
        let facts = DeferredResidentFacts::read(&self.input_name, input)?;
        if facts != self.facts {
            return Err(self
                .identity_mismatch()
                .with_fact("input_row_count", facts.row_count)
                .with_fact("activated_row_count", self.facts.row_count));
        }
        Ok(())
    }

    fn validate_binding(&self, input: &GpuResultHandle, grant: &MemoryGrant, phase_grant: GrantIdentity) -> Result<()> {
        validate_grant_retention(&self.input_name, input, grant)?;
        if phase_grant != grant.identity() || input.frame().memory_identity() != self.memory_identity {
            return Err(self.identity_mismatch());
        }
        Ok(())
    }

    fn identity_mismatch(&self) -> QueryError {
        QueryError::new(
            QueryErrorCode::InternalInvariantViolation,
            "query_engine.runtime.context",
            "the GPU-resident graph input differs from the frame that activated its admitted phase",
        )
        .with_fact("reason", "deferred_graph_input_identity_mismatch")
        .with_fact("input_name", &self.input_name)
    }
}

/// A deferred resident input that holds device storage must be retained by
/// the attempt's grant, so the phase never reads storage another grant owns.
fn validate_grant_retention(input_name: &str, input: &GpuResultHandle, grant: &MemoryGrant) -> Result<()> {
    let physical_bytes = input.device_allocated_size_bytes()?;
    if physical_bytes > 0 && input.retained_owner_identity_for(grant).is_none() {
        return Err(QueryError::new(
            QueryErrorCode::InternalInvariantViolation,
            "query_engine.runtime.context",
            "a deferred resident input is not retained by the admitted grant",
        )
        .with_fact("reason", "deferred_resident_grant_owner_mismatch")
        .with_fact("input_name", input_name)
        .with_fact("input_device_bytes", physical_bytes));
    }
    Ok(())
}

/// One native execution observation boundary selected from context ownership.
///
/// This type exposes plan recording and terminal completion without exposing
/// the observation owner stored by the execution context.
#[derive(Debug)]
pub struct RuntimeExecutionObservationLifecycle {
    inner: RuntimeExecutionObservationLifecycleInner,
}

#[derive(Debug)]
enum RuntimeExecutionObservationLifecycleInner {
    Query(RuntimeQueryLifecycle),
    Plan(RuntimePlanExecutionLifecycle),
}

impl RuntimeExecutionObservationLifecycle {
    fn for_context(context: &ExecutionContext, plan_execution_id: PlanExecutionId) -> Self {
        // An admitted attempt seals once for the attempt, so each plan
        // finishes only its own execution; a standalone owner seals the query.
        let inner = match &context.query {
            QueryScope::Admitted(admitted) => RuntimeExecutionObservationLifecycleInner::Plan(
                RuntimePlanExecutionLifecycle::from_attempt(&admitted.attempt, plan_execution_id),
            ),
            QueryScope::Standalone(query) => match &query.observation_owner {
                Some(owner) => RuntimeExecutionObservationLifecycleInner::Query(RuntimeQueryLifecycle::from_owner(
                    owner.clone(),
                    plan_execution_id,
                )),
                None => RuntimeExecutionObservationLifecycleInner::Plan(RuntimePlanExecutionLifecycle::from_handle(
                    context.plan.runtime_observation.clone(),
                    plan_execution_id,
                )),
            },
        };
        Self { inner }
    }

    /// Returns the record-only scope for one native plan invocation.
    pub fn execution_scope(&self) -> RuntimeExecutionObservationScope {
        match &self.inner {
            RuntimeExecutionObservationLifecycleInner::Query(lifecycle) => lifecycle.execution_scope(),
            RuntimeExecutionObservationLifecycleInner::Plan(lifecycle) => lifecycle.execution_scope(),
        }
    }

    /// Completes this plan or standalone query according to context ownership.
    /// A snapshot is returned only when a standalone owner sealed the query;
    /// an admitted attempt's seal belongs to its release path.
    pub fn finish(self, outcome: AttemptOutcome) -> Option<SealedRuntimeObservationSnapshot> {
        match self.inner {
            RuntimeExecutionObservationLifecycleInner::Query(lifecycle) => lifecycle.finish(outcome),
            RuntimeExecutionObservationLifecycleInner::Plan(lifecycle) => {
                lifecycle.finish(outcome);
                None
            },
        }
    }
}

impl ExecutionContext {
    /// Assembles the root context of an admitted attempt.
    pub(in crate::runtime) fn admitted_root(
        device: Arc<DeviceRuntime>,
        attempt: AdmittedAttempt,
        stream: StreamBinding,
        plan: PlanScope,
    ) -> Self {
        Self { plan: Arc::new(plan), query: QueryScope::Admitted(Arc::new(attempt)), stream: Arc::new(stream), device }
    }

    fn admitted(&self) -> Option<&AdmittedAttempt> {
        match &self.query {
            QueryScope::Admitted(attempt) => Some(attempt),
            QueryScope::Standalone(_) => None,
        }
    }

    /// Returns a clone whose plan scope `update` changed.
    fn with_plan(&self, update: impl FnOnce(&mut PlanScope)) -> Self {
        let mut plan = PlanScope::clone(&self.plan);
        update(&mut plan);
        Self { plan: Arc::new(plan), ..self.clone() }
    }

    /// Returns a clone that runs on `stream`, keeping every other scope.
    fn with_stream(&self, stream: StreamBinding) -> Self {
        Self { stream: Arc::new(stream), ..self.clone() }
    }

    /// Attaches one counted query owner to a clone of the internal root template.
    pub(super) fn with_query_resource_anchor(&self, anchor: Arc<QueryResourceAnchor>) -> Self {
        debug_assert!(
            self.admitted().is_some_and(|attempt| anchor.belongs_to(&attempt.query_epoch)),
            "query resource anchor must belong to the context query epoch"
        );
        self.with_plan(|plan| plan.query_anchor = Some(anchor))
    }

    /// Takes a counted user of the service epoch, bound to the plan's query
    /// anchor when the context carries one. `None` for a standalone context.
    /// Fails with `Cancelled` and the reason `query_service_epoch_closed` or
    /// `query_handle_released` once either lifetime is closed.
    fn acquire_resource_epoch(&self, operation: &'static str) -> Result<Option<Arc<QueryServiceResourceEpoch>>> {
        let Some(attempt) = self.admitted() else {
            return Ok(None);
        };
        QueryServiceResourceEpoch::acquire(&attempt.service_epoch, self.plan.query_anchor.as_ref(), operation).map(Some)
    }

    /// Returns the cudf runtime used for all GPU operations.
    pub fn runtime(&self) -> Result<CudfRuntime> {
        let operation = "query_engine.runtime.context.runtime";
        // Validate the query/service epoch at acquisition time, but do not
        // embed it in GPU allocations. Escaping allocations are owned by a
        // ResidentOwnerLease; unowned residual allocations must reach final
        // validation so cleanup can fail closed. Embedding the epoch in one
        // would keep the query epoch alive forever and prevent B-to-R handoff.
        drop(self.acquire_resource_epoch(operation)?);
        Ok(self.stream.runtime().as_ref().clone())
    }

    /// Acquire permission for one file-backed native I/O call.
    ///
    /// Standalone library contexts without a server lifecycle remain
    /// unrestricted. Server contexts carry one generation gate and reject
    /// acquisitions after graceful shutdown begins.
    pub fn acquire_io_lease(&self, operation: &'static str) -> Result<Option<IoLifecycleLease>> {
        self.plan.io_lifecycle.as_ref().map(|lifecycle| lifecycle.acquire(operation)).transpose()
    }

    /// Attach a server-generation I/O lifecycle to this context clone.
    pub fn with_io_lifecycle(self, lifecycle: IoLifecycle) -> Self {
        self.with_plan(|plan| plan.io_lifecycle = Some(lifecycle))
    }

    /// Host-fences this context's stream and returns any asynchronous device
    /// fault that stream reports.
    ///
    /// Unlike [`runtime`](Self::runtime), the fence does not check the query
    /// or service epoch. It enqueues no work and allocates nothing, so cleanup
    /// that runs after cancellation released the query handle can still
    /// complete the work it issued and attribute a fault to it. The caller
    /// must hold the stream binding or the lease from `with_stream_lease`
    /// that this context was created under; a borrowed context that outlives
    /// its lease would fence a pooled stream another attempt may own.
    #[doc(hidden)]
    pub fn synchronize_stream(&self) -> std::result::Result<(), CudfError> {
        self.stream.runtime().synchronize()
    }

    /// Keeps `grants`, under which this context's stream reads another
    /// query's resident output, until the stream has finished its work. The
    /// output's owner keeps it until then.
    pub(crate) fn hold_read_grants(&self, grants: Vec<ReadGrant>) {
        if !grants.is_empty() {
            self.stream.hold_reads(grants);
        }
    }

    /// Returns a shared handle to the runtime.
    ///
    /// The caller receives the same runtime object. A new runtime with copied
    /// configuration is not created.
    pub fn shared_runtime(&self) -> Result<Arc<CudfRuntime>> {
        self.runtime().map(Arc::new)
    }

    /// Returns an opaque lifecycle-bound executor for synchronous GPU work on
    /// this context's device.
    ///
    /// The lease's query-execution job follows this context's own claim on
    /// the attempt: a root context runs it as root-class work, while an
    /// auxiliary fragment context, which is a second native island of the same
    /// attempt, runs it as auxiliary work backed by the attempt auxiliary
    /// permit that context already holds. Root capacity is one job per
    /// admitted attempt, so a second island charging it would fail where it
    /// has a reserved auxiliary slot of its own.
    pub fn gpu_executor(&self) -> Result<GpuExecutorLease> {
        self.gpu_execution_pool().map(if matches!(*self.stream, StreamBinding::AttemptWork { owned: Some(_), .. }) {
            GpuExecutorLease::from_pool_for_auxiliary_fragment
        } else {
            GpuExecutorLease::from_pool
        })
    }

    /// The device pool, bound to this context's resource epoch when admitted.
    /// Jobs submitted through the bound clone fail once the service or the
    /// query handle closes, and each spawned task retains the epoch; the
    /// device pool itself outlives any one service.
    pub(crate) fn gpu_execution_pool(&self) -> Result<GpuExecutionPool> {
        let resource_epoch = self.acquire_resource_epoch("query_engine.runtime.context.gpu_execution_pool")?;
        Ok(match resource_epoch {
            Some(resource_epoch) => self.device.gpu_execution_pool.with_resource_epoch(resource_epoch),
            None => self.device.gpu_execution_pool.clone(),
        })
    }

    /// Returns the admitted attempt's fork-stream route, when this context
    /// carries one. Each lease derived from it holds one auxiliary fork of the
    /// route alone, up to [`AttemptStreamProviderRoute::lane_capacity`];
    /// direct contexts have no route and run serially.
    #[doc(hidden)]
    pub fn attempt_stream_provider_route(&self) -> Option<Arc<AttemptStreamProviderRoute>> {
        self.stream.route().cloned()
    }

    /// Returns the query-wide diagnostic correlation id.
    pub fn query_id(&self) -> Option<&QueryId> {
        self.plan.query_id.as_ref()
    }

    /// Returns the optional parent trace id.
    pub fn trace_id(&self) -> Option<&TraceId> {
        self.plan.trace_id.as_ref()
    }

    /// Returns the engine-minted attempt identity carried by an admitted context.
    ///
    /// This remains absent for direct contexts because they are not part of a
    /// public execution-attempt lifecycle.
    #[doc(hidden)]
    pub fn attempt_id(&self) -> Option<AttemptId> {
        self.admitted().map(|attempt| attempt.attempt_id)
    }

    /// Opens one exact allocator-event window for an exclusive resident graph
    /// checkout. The caller must finish the returned guard after cache-runtime
    /// temporaries are destroyed and before returning the checkout.
    #[cfg(feature = "cugraph")]
    #[doc(hidden)]
    pub fn begin_cache_scope_allocator_correlation(
        &self,
        scope: Arc<cudf::CacheAllocationScope>,
    ) -> Option<CacheScopeCorrelationGuard> {
        self.admitted()?.cache_scope_allocator_correlation.begin(scope)
    }

    /// Returns the shared recording handle without terminal-seal authority.
    pub fn runtime_observation(&self) -> &RuntimeObservationHandle {
        &self.plan.runtime_observation
    }

    /// Opens one native execution boundary without exposing the context's
    /// observation owner.
    #[doc(hidden)]
    pub fn begin_runtime_execution_observation(
        &self,
        plan_execution_id: PlanExecutionId,
    ) -> RuntimeExecutionObservationLifecycle {
        RuntimeExecutionObservationLifecycle::for_context(self, plan_execution_id)
    }

    /// Returns the active native plan-execution scope.
    pub fn runtime_execution_scope(&self) -> Option<&RuntimeExecutionObservationScope> {
        self.plan.runtime_execution_scope.as_ref()
    }

    /// Returns a clone carrying one invocation's recording handle.
    ///
    /// Seal authority remains with the execution lifecycle that supplied the
    /// handle. Identity is validated before the clone can reach workers.
    #[doc(hidden)]
    pub fn with_runtime_observation_handle(&self, observation: RuntimeObservationHandle) -> Result<Self> {
        self.validate_observation_identity(&observation)?;
        Ok(self.with_plan(|plan| plan.runtime_observation = observation))
    }

    /// Returns a clone scoped to one native plan invocation.
    #[doc(hidden)]
    pub fn with_runtime_execution_scope(&self, scope: RuntimeExecutionObservationScope) -> Result<Self> {
        self.validate_observation_identity(scope.observation())?;
        Ok(self.with_plan(|plan| {
            plan.runtime_observation = scope.observation().clone();
            plan.runtime_stream_lease_scope.plan_execution_id = Some(scope.plan_execution_id().clone());
            plan.runtime_execution_scope = Some(scope);
        }))
    }

    fn validate_observation_identity(&self, observation: &RuntimeObservationHandle) -> Result<()> {
        if let Some(query_id) = &self.plan.query_id {
            validate_runtime_observation_query_id(observation, query_id)?;
        }
        if let Some(trace_id) = &self.plan.trace_id {
            validate_runtime_observation_trace_id(observation, trace_id)?;
        }
        Ok(())
    }

    /// Returns a clone carrying explicit GPU job/worker correlation.
    pub fn with_runtime_gpu_stream_scope(&self, scope: RuntimeStreamLeaseScope) -> Self {
        self.with_plan(|plan| {
            plan.runtime_stream_lease_scope.gpu_job_id = scope.gpu_job_id;
            plan.runtime_stream_lease_scope.gpu_worker_id = scope.gpu_worker_id;
        })
    }

    /// Returns a cloned context with a diagnostic query id consistent with observation identity.
    pub fn with_query_id(&self, query_id: impl Into<QueryId>) -> Result<Self> {
        let query_id = query_id.into();
        validate_runtime_observation_query_id(&self.plan.runtime_observation, &query_id)?;
        Ok(self.with_plan(|plan| plan.query_id = Some(query_id)))
    }

    /// Returns a cloned context with a trace id consistent with observation identity.
    pub fn with_trace_id(&self, trace_id: impl Into<TraceId>) -> Result<Self> {
        let trace_id = trace_id.into();
        validate_runtime_observation_trace_id(&self.plan.runtime_observation, &trace_id)?;
        Ok(self.with_plan(|plan| plan.trace_id = Some(trace_id)))
    }

    /// Returns whether this context is backed by a QueryService admission slot.
    pub fn is_query_service_admitted(&self) -> bool {
        self.admitted().is_some()
    }

    /// Returns the backend-owned local-Parquet cache for this context's
    /// ordinal, if its device profile enabled resident caching.
    #[doc(hidden)]
    pub fn resident_source_cache(&self) -> Option<GpuLocalParquetSourceCache> {
        self.device.resident_source_cache.clone()
    }

    /// Returns the backend-owned resident graph cache for this context's
    /// ordinal, if its device profile enabled resident caching.
    #[cfg(feature = "cugraph")]
    #[doc(hidden)]
    pub fn resident_graph_cache(&self) -> Option<GpuResidentGraphCache> {
        self.device.resident_graph_cache.clone()
    }

    /// Returns the backend-owned vector-index cache for this context's
    /// ordinal, if its device profile enabled resident caching.
    #[doc(hidden)]
    pub fn resident_vector_index_cache(&self) -> Option<GpuResidentVectorIndexCache> {
        self.device.resident_vector_index_cache.clone()
    }

    /// Installs the attempt's terminal cleanup on the root stream lease. The
    /// release path installs it before dropping the root context, so the
    /// callbacks run once the cleanup thread has synchronized the root stream.
    /// Returns `false` for a binding other than the root, or when a completion
    /// was already installed; the release path reports the latter as an
    /// ownership fault.
    pub(super) fn install_root_stream_cleanup_completion(
        &self,
        before_quiescence: impl FnOnce(StreamCleanupOutcome) + Send + 'static,
        after_quiescence: impl FnOnce() + Send + 'static,
    ) -> bool {
        let StreamBinding::AttemptRoot { lease, .. } = &*self.stream else {
            return false;
        };
        lease.install_cleanup_completion(before_quiescence, after_quiescence)
    }

    pub(super) fn has_root_stream_lease(&self) -> bool {
        matches!(*self.stream, StreamBinding::AttemptRoot { .. })
    }

    /// Returns the cooperative cancellation flag for this execution.
    pub fn cancellation(&self) -> &ExecutionCancellation {
        match &self.query {
            QueryScope::Standalone(query) => &query.cancellation,
            QueryScope::Admitted(attempt) => &attempt.cancellation,
        }
    }

    /// Counts a lane or source-read job of this context's attempt as running
    /// until the returned guard drops. The job takes it when it starts to run
    /// and holds it for its whole duration.
    #[doc(hidden)]
    pub fn begin_attempt_job(&self) -> AttemptJob {
        self.job_activity().begin()
    }

    /// How many jobs of this context's attempt have ended so far, for a later
    /// [`Self::wait_for_attempt_job_end`] that asks whether one ended since.
    #[doc(hidden)]
    pub fn attempt_jobs_ended(&self) -> AttemptJobsEnded {
        self.job_activity().jobs_ended()
    }

    /// Returns whether a job of this context's attempt other than `waiter`
    /// ended after `since`, or, without `since`, after the call began. Returns
    /// `true` at once when one already ended after `since`, `false` at once
    /// when none did and no other job is running, and otherwise blocks until a
    /// running job ends. `waiter` is the caller's own job, if it runs as one;
    /// it does not count as running while it waits. A caller that is no job is
    /// a coordinator: while it waits it answers the room requests of lane jobs
    /// ([`Self::answer_room_requests`]), recording the moves in `metrics`.
    /// Cancellation, a closed epoch or the deadline fails with the error
    /// [`Self::check_cancellation`] reports.
    #[doc(hidden)]
    pub fn wait_for_attempt_job_end(
        &self,
        waiter: Option<&AttemptJob>,
        since: Option<AttemptJobsEnded>,
        operation: &'static str,
        metrics: &MetricsRecorder,
    ) -> Result<bool> {
        let answer = || {
            if waiter.is_none() {
                self.answer_room_requests(metrics);
            }
        };
        let ended = self.job_activity().wait_for_job_end(waiter, since, self.cancellation(), operation, answer)?;
        self.check_cancellation(operation)?;
        Ok(ended)
    }

    /// A window for the room requests of the lane jobs this context's
    /// coordinator is about to dispatch.
    #[doc(hidden)]
    pub fn open_room_window(&self) -> RoomWindow {
        self.job_activity().open_room_window()
    }

    /// Answers the pending room requests of the attempt's lane jobs by moving
    /// stored batches bound to this context's stream to host memory. The
    /// caller is the coordinator that submits to that stream, between two of
    /// its own steps.
    #[doc(hidden)]
    pub fn answer_room_requests(&self, metrics: &MetricsRecorder) {
        self.job_activity().answer_room_requests(|bytes, spare| self.evict_attempt_batches(bytes, spare, metrics));
    }

    /// Returns whether a job of this context's attempt other than `waiter`
    /// ended after `since` or is running now. Does not wait.
    #[doc(hidden)]
    pub fn attempt_job_ended_or_running(&self, waiter: Option<&AttemptJob>, since: AttemptJobsEnded) -> bool {
        self.job_activity().job_ended_or_running(waiter, since)
    }

    /// The batches that wait between steps of this context's attempt. Every
    /// context of one attempt, of any fragment or lane, reaches the same store.
    #[doc(hidden)]
    pub fn attempt_batches(&self) -> &AttemptBatchStore {
        match &self.query {
            QueryScope::Standalone(query) => &query.batches,
            QueryScope::Admitted(attempt) => &attempt.batches,
        }
    }

    /// Moves stored batches of the attempt that are bound to this context's stream to host
    /// memory, as [`AttemptBatchStore::evict`] does. The caller is the thread that submits to
    /// that stream. The query epoch does not gate the move, so a step that was rejected while
    /// its query is being cancelled still frees what it can.
    #[doc(hidden)]
    pub fn evict_attempt_batches(&self, bytes: u64, spare: Spare, metrics: &MetricsRecorder) -> Result<Eviction> {
        self.attempt_batches().evict(bytes, spare, self.stream.runtime().stream(), metrics)
    }

    fn job_activity(&self) -> &Arc<AttemptJobActivity> {
        match &self.query {
            QueryScope::Standalone(query) => &query.job_activity,
            QueryScope::Admitted(attempt) => &attempt.job_activity,
        }
    }

    /// Parsed Parquet footers shared by every source read of this context's
    /// query attempt, released with the attempt.
    pub fn parquet_footer_cache(&self) -> &ParquetFooterCache {
        match &self.query {
            QueryScope::Standalone(query) => &query.parquet_footers,
            QueryScope::Admitted(attempt) => &attempt.parquet_footers,
        }
    }

    /// Registers a source read started ahead of its consumer with this
    /// context's attempt. The attempt holds it weakly; see `release_read_ahead`.
    #[doc(hidden)]
    pub fn register_read_ahead(&self, entry: Weak<dyn ReadAheadRelease>) {
        self.read_ahead_registry().register(entry);
    }

    /// Releases every source read the attempt started ahead of its consumer
    /// and returns whether any pending read was actually released.
    ///
    /// A query-cap retry calls this first, so the retried work runs with the
    /// memory it would have had with no read ahead. Blocks until each released
    /// read's worker has returned.
    #[doc(hidden)]
    pub fn release_read_ahead(&self) -> bool {
        self.read_ahead_registry().release_all()
    }

    /// Announces `bytes` of device memory that work of this context's attempt has decided to
    /// allocate and has not allocated yet. They count in `pending_device_bytes` until the
    /// returned announcement drops.
    #[doc(hidden)]
    pub fn announce_pending_device_bytes(&self, bytes: u64) -> PendingDeviceAllocation {
        self.pending_device().announce(bytes)
    }

    /// Device bytes announced for this context's attempt and not withdrawn. Work that sizes
    /// itself to the attempt's free device bytes subtracts them from what the allocator has free.
    #[doc(hidden)]
    pub fn pending_device_bytes(&self) -> u64 {
        self.pending_device().total()
    }

    fn pending_device(&self) -> &PendingDeviceBytes {
        match &self.query {
            QueryScope::Standalone(query) => &query.pending_device,
            QueryScope::Admitted(attempt) => &attempt.pending_device,
        }
    }

    fn read_ahead_registry(&self) -> &ReadAheadRegistry {
        match &self.query {
            QueryScope::Standalone(query) => &query.read_ahead,
            QueryScope::Admitted(attempt) => &attempt.read_ahead,
        }
    }

    /// Fails with a structured cancellation error if the execution was cancelled.
    ///
    /// The service epoch, the query epoch, and the cancellation token are
    /// checked in that order. All three fail with `QueryErrorCode::Cancelled`;
    /// the `reason` fact names the closed epoch or the elapsed deadline, and a
    /// caller cancellation carries none.
    pub fn check_cancellation(&self, operation: &'static str) -> Result<()> {
        self.check_service_epoch(operation)?;
        self.cancellation().check(operation)
    }

    fn check_service_epoch(&self, operation: &'static str) -> Result<()> {
        let Some(attempt) = self.admitted() else {
            return Ok(());
        };
        attempt.service_epoch.check_open(operation)?;
        attempt.query_epoch.check_open(operation)
    }

    /// CUDA device that runs this context's work.
    pub fn device(&self) -> DeviceId {
        self.stream.runtime().device()
    }

    /// Returns the engine-level memory control policy.
    pub fn memory_control_policy(&self) -> MemoryControlPolicy {
        match &self.query {
            QueryScope::Standalone(query) => query.memory_control_policy,
            QueryScope::Admitted(attempt) => attempt.memory_control_policy,
        }
    }

    /// Returns the soft governor grant carried by this context, when present.
    ///
    /// The clone is bound to this context's resource epoch. Resident owner
    /// leases derived from it keep only the service generation (see
    /// `QueryServiceResourceEpoch::service_generation_only`), because frozen
    /// residents outlive the attempt.
    pub fn memory_grant(&self) -> Result<Option<MemoryGrant>> {
        let Some(attempt) = self.admitted() else {
            return Ok(None);
        };
        self.admitted_memory_grant(attempt, "query_engine.runtime.context.memory_grant").map(Some)
    }

    fn admitted_memory_grant(&self, attempt: &AdmittedAttempt, operation: &'static str) -> Result<MemoryGrant> {
        let resource_epoch = self.acquire_resource_epoch(operation)?;
        Ok(match resource_epoch {
            Some(resource_epoch) => attempt.memory_grant.with_resource_epoch(resource_epoch),
            None => attempt.memory_grant.clone(),
        })
    }

    #[doc(hidden)]
    pub fn retain_resident_output_owner(&self, bytes: u64) -> Result<Option<ResidentOwnerLease>> {
        match self.memory_grant()? {
            Some(grant) => grant.retain_resident_owner(bytes),
            None => Ok(None),
        }
    }

    /// Shares this stream's member for a budgeted execution stage.
    ///
    /// The stage request cannot change the immutable query-domain cap.
    pub fn execution_budget_token(&self, request: cudf::ExecutionBudgetRequest) -> Result<cudf::ExecutionBudgetToken> {
        let runtime = self.runtime()?;
        Ok(cudf::ExecutionBudgetToken::from_shared_lease(&runtime, request, self.stream.member().clone()))
    }

    /// Returns the immutable domain id for this admitted attempt.
    pub fn attempt_allocation_domain_id(&self) -> Option<u64> {
        self.admitted().map(|attempt| attempt.allocation_domain.domain_id())
    }

    /// Immutable grant identity owned by this admitted attempt domain.
    #[cfg(test)]
    pub(crate) fn attempt_allocation_grant_identity(&self) -> Option<GrantIdentity> {
        self.admitted().map(|attempt| attempt.allocation_domain.grant_identity())
    }

    /// Samples the allocation-domain current and peak usage.
    pub fn attempt_allocation_domain_usage(&self) -> Result<Option<cudf::QueryMemoryDomainUsage>> {
        self.admitted().map(|attempt| attempt.allocation_domain.usage()).transpose()
    }

    /// Returns the device budget used by reservation tracking.
    pub fn device_budget_bytes(&self) -> u64 {
        self.memory_control_policy().device_budget_bytes
    }

    /// Returns source scheduling controls for bounded source execution.
    pub fn source_scheduler_policy(&self) -> SourceSchedulerPolicy {
        self.device.source_scheduler_policy
    }

    /// Returns the source chunk planning mode.
    pub fn source_chunk_planning_mode(&self) -> SourceChunkPlanningMode {
        self.device.source_chunk_planning_mode
    }
    /// Returns the selected execution contract for floating statistical aggregates.
    pub fn statistical_aggregate_execution_mode(&self) -> StatisticalAggregateExecutionMode {
        self.device.statistical_aggregate_execution_mode
    }

    /// Returns whether this query preserves DataFusion input order for floating
    /// statistical aggregates.
    ///
    /// Native execution derives this per query from the aggregate execution
    /// mode and the plan shape, then carries it on every context clone so
    /// source-read workers on spawned threads observe the same scope as the
    /// caller thread.
    pub fn datafusion_order_tracking(&self) -> bool {
        self.plan.datafusion_order_tracking
    }

    /// Attaches the per-query DataFusion exact-order scope to this context clone.
    pub fn with_datafusion_order_tracking(self, enabled: bool) -> Self {
        self.with_plan(|plan| plan.datafusion_order_tracking = enabled)
    }

    /// Join and dynamic-filter thresholds a plan executed without an
    /// admission artifact is admitted under.
    pub fn planning_policy(&self) -> PlanningPolicy {
        self.device.planning_policy
    }

    /// Returns expert throughput source chunk planning policy.
    pub fn source_chunk_planning_options(&self) -> SourceChunkPlanningOptions {
        self.device.source_chunk_planning_options
    }
}

/// The service memory policy an admitted attempt runs under: its device budget
/// becomes the grant's.
pub(in crate::runtime) fn memory_control_policy_for_grant(
    policy: MemoryControlPolicy,
    grant: &MemoryGrant,
) -> MemoryControlPolicy {
    MemoryControlPolicy { device_budget_bytes: grant.budget_bytes(), ..policy }
}

fn validate_runtime_observation_query_id(observation: &RuntimeObservationHandle, query_id: &QueryId) -> Result<()> {
    let Some(observation_query_id) = observation.query_id() else {
        return Ok(());
    };
    if observation_query_id.as_str() == query_id.as_str() {
        return Ok(());
    }
    Err(QueryError::new(
        QueryErrorCode::InvalidPlan,
        "query_engine.runtime_observation.identity",
        "execution context query id conflicts with its runtime observation session",
    )
    .with_fact("reason", "runtime_observation_query_id_mismatch")
    .with_fact("context_query_id", query_id)
    .with_fact("observation_query_id", observation_query_id))
}

fn validate_runtime_observation_trace_id(observation: &RuntimeObservationHandle, trace_id: &TraceId) -> Result<()> {
    // A disabled handle records nothing and carries no trace to conflict with.
    if !observation.is_enabled() {
        return Ok(());
    }
    let observation_trace_id = observation.trace_id().map(TraceId::as_str);
    if observation_trace_id == Some(trace_id.as_str()) {
        return Ok(());
    }
    Err(QueryError::new(
        QueryErrorCode::InvalidPlan,
        "query_engine.runtime_observation.identity",
        "execution context trace id conflicts with its runtime observation session",
    )
    .with_fact("reason", "runtime_observation_trace_id_mismatch")
    .with_fact("context_trace_id", trace_id)
    .with_fact("observation_trace_id", observation_trace_id.unwrap_or("none")))
}

pub(in crate::runtime) fn validate_service_stream_pool_device(
    pool: &ServiceStreamPool,
    runtime_device: DeviceId,
) -> Result<()> {
    if pool.device() != runtime_device {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.service_stream_pool.device",
            "service stream pool device must match the execution runtime device",
        )
        .with_fact("pool_device_ordinal", pool.device().ordinal())
        .with_fact("runtime_device_ordinal", runtime_device.ordinal()));
    }
    Ok(())
}
