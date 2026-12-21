//! Acquisition of the native execution context for one fragment.
//!
//! `execution_context_async` is where a fragment admits: it finds the attempt
//! ticket, acquires the attempt's one admission through it, and stamps the
//! context with query and trace correlation. It awaits in the admission queue
//! and returns a typed error when the queue deadline passes, the attempt is
//! cancelled, or no backend is installed; it never creates a context outside
//! an attempt.

use std::sync::Arc;

use datafusion::{
    execution::{cache::cache_manager::FileMetadataCache, object_store::ObjectStoreUrl},
    object_store::path as object_store_path,
};
use query_planning::error::{QueryError, Result as QueryEngineResult};

use super::{
    AlgeonNativeExecutionContext, ExecutionContext, IoLifecycle, NativeExecutionConfig, QueryAdmissionFacts, QueryId,
    TaskContext, TicketAdmissionContext, TraceId,
};
use crate::{
    error::{Error, ErrorCode, Result},
    native::cached_remote_parquet_footer,
    native_exec::admission::task_context_with_query_admission_ticket,
};

impl AlgeonNativeExecutionContext {
    pub(super) fn ticket_bound(ticket_context: TicketAdmissionContext) -> Self {
        let context = ticket_context.context().context().clone();
        install_session_parquet_footer_lookup(
            &context,
            ticket_context.task_context().runtime_env().cache_manager.get_file_metadata_cache(),
        );
        let admission_facts = ticket_context.admission_facts();
        Self {
            context,
            admission_facts: Some(admission_facts),
            record_admission_facts: ticket_context.should_record_admission_facts(),
            _admission_context: None,
            ticket_context: Some(ticket_context),
        }
    }

    pub(super) fn with_query_id(mut self, query_id: QueryId) -> QueryEngineResult<Self> {
        self.context = self.context.with_query_id(query_id)?;
        Ok(self)
    }

    pub(super) fn with_trace_id(mut self, trace_id: TraceId) -> QueryEngineResult<Self> {
        self.context = self.context.with_trace_id(trace_id)?;
        Ok(self)
    }

    pub(super) fn with_io_lifecycle(mut self, lifecycle: IoLifecycle) -> Self {
        self.context = self.context.clone().with_io_lifecycle(lifecycle);
        self
    }

    pub(crate) fn context(&self) -> &ExecutionContext {
        &self.context
    }

    pub(crate) fn task_context(&self) -> Option<&Arc<TaskContext>> {
        self.ticket_context.as_ref().map(|ticket_context| ticket_context.task_context())
    }

    pub(crate) fn admission_facts(&self) -> Option<QueryAdmissionFacts> {
        self.record_admission_facts.then_some(())?;
        self.admission_facts
    }
}

impl NativeExecutionConfig {
    /// Acquires the admitted native context for the fragment executing in
    /// `task_context`.
    ///
    /// Awaits the attempt's admission when this fragment is the first to ask,
    /// or joins the admission already placed. Fails with `InvalidRequest`
    /// (`reason = gpu_backend_required`) when neither the task context nor the
    /// config carries admission authority.
    pub(crate) async fn execution_context_async(
        &self,
        task_context: Arc<TaskContext>,
    ) -> Result<AlgeonNativeExecutionContext> {
        self.validate_query_policies()?;
        if let Some(ticket) = self.query_admission_ticket_for_task_context(&task_context) {
            let task_context = task_context_with_query_admission_ticket(task_context, Arc::clone(&ticket));
            return ticket
                .acquire_context(task_context)
                .await
                .map(AlgeonNativeExecutionContext::ticket_bound)
                .and_then(|context| self.stamp_acquired_service_context(context))
                .map_err(|error| {
                    Error::from_native_with_blocking_diagnostics(
                        "algeon_datafusion.native_exec.context",
                        "failed to acquire backend query-service algeon native execution context",
                        self.stamp_native_error_correlation(error).with_fact("stage", "ticket_admission"),
                    )
                });
        }

        Err(self.gpu_backend_required_error())
    }

    fn gpu_backend_required_error(&self) -> Error {
        let mut error = Error::new(
            ErrorCode::InvalidRequest,
            "algeon_datafusion.native_exec.context",
            "GPU native execution requires admission from an installed GpuBackend",
        )
        .with_log_safe_fact("reason", "gpu_backend_required")
        .with_log_safe_fact("remediation", "install_algeon_gpu_backend");
        if let Some(query_id) = &self.query_id {
            error = error.with_fact("query_id", query_id.as_str());
        }
        if let Some(trace_id) = &self.trace_id {
            error = error.with_fact("trace_id", trace_id.as_str());
        }
        error
    }

    pub(super) fn stamp_acquired_service_context(
        &self,
        mut context: AlgeonNativeExecutionContext,
    ) -> QueryEngineResult<AlgeonNativeExecutionContext> {
        // An ambient composed-query ticket owns the canonical identity. Child
        // fragment configs may carry independently minted planning ids and
        // must not overwrite the pre-admission observation identity.
        if context.context().query_id().is_none()
            && let Some(query_id) = self.query_id.clone()
        {
            context = context.with_query_id(query_id)?;
        }
        // A recording session always has a query ID, even when unassigned.
        // Its trace identity is fixed at admission, including an absent trace.
        if context.context().trace_id().is_none()
            && let Some(trace_id) = &self.trace_id
            && context.context().runtime_observation().query_id().is_none()
        {
            context = context.with_trace_id(trace_id.clone())?;
        }
        if let Some(lifecycle) = &self.io_lifecycle {
            context = context.with_io_lifecycle(lifecycle.clone());
        }
        Ok(context)
    }

    pub(super) fn stamp_native_error_correlation(&self, mut error: QueryError) -> QueryError {
        if let Some(query_id) = &self.query_id {
            error = error.with_query_id(query_id.clone());
        }
        if let Some(trace_id) = &self.trace_id {
            error = error.with_trace_id(trace_id.clone());
        }
        error
    }
}

/// Connects DataFusion's session [`FileMetadataCache`] to the attempt's
/// [`cudf::io::parquet::ParquetFooterCache`] so dynamic-filter replanning and
/// remote cuDF reads reuse footers parsed at planning time. Only a footer
/// Algeon read from the URI's own bucket and path is reused; see
/// [`cached_remote_parquet_footer`].
fn install_session_parquet_footer_lookup(context: &ExecutionContext, cache: Arc<FileMetadataCache>) {
    context.parquet_footer_cache().set_session_metadata_lookup(Arc::new(move |uri, expected_size| {
        let (store_url, path) = remote_uri_object(uri)?;
        cached_remote_parquet_footer(cache.as_ref(), &store_url, &path, expected_size).map(|(_, footer)| footer)
    }));
}

/// The store URL and in-store path of a remote `s3://` URI. `s3a://` and
/// `s3n://` map to the `s3://` bucket URL, as the Iceberg provider registers
/// its footers.
fn remote_uri_object(uri: &str) -> Option<(ObjectStoreUrl, object_store_path::Path)> {
    let (scheme, rest) = uri.split_once("://")?;
    if !matches!(scheme, "s3" | "s3a" | "s3n") {
        return None;
    }
    let (bucket, key) = rest.split_once('/')?;
    if bucket.is_empty() {
        return None;
    }
    let store_url = ObjectStoreUrl::parse(format!("s3://{bucket}")).ok()?;
    Some((store_url, object_store_path::Path::parse(key.trim_start_matches('/')).ok()?))
}
