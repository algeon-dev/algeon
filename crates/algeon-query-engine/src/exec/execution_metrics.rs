use std::{
    collections::HashMap,
    ops::Deref,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

#[cfg(test)]
use query_planning::correlation::QueryId;
#[cfg(test)]
use query_planning::error::Result;
use query_planning::plan::NodeId;
#[cfg(test)]
use query_runtime::metrics::QueryMetrics;
use query_runtime::observability::{MetricsRecorder, PlanExecutionId, RuntimeObservationHandle};
#[cfg(test)]
use query_runtime::{observability::RuntimeExecutionObservationScope, runtime::ExecutionContext};

#[cfg(test)]
use crate::exec::output::PlanMetrics;

/// Where one plan execution reports metrics, plus the evidence the engine
/// reuses across that execution's occurrences.
///
/// Metrics go to the plan execution's observation owner, which may retain only
/// part of the detail. Evidence that steers execution is kept here, typed, so
/// no decision depends on what the owner retained.
#[derive(Debug, Clone)]
pub struct ExecutionMetrics {
    recorder: MetricsRecorder,
    evidence: Arc<Mutex<ExecutionEvidence>>,
}

#[derive(Debug, Default)]
struct ExecutionEvidence {
    // Null edge rows dropped per filtered node, summed over its occurrences.
    null_edge_rows_dropped: HashMap<String, u64>,
}

impl ExecutionMetrics {
    /// Binds the metrics of one plan execution; see [`MetricsRecorder::bind`].
    pub(crate) fn bind(
        observation: &RuntimeObservationHandle,
        plan_execution_id: PlanExecutionId,
        query_id: &str,
        trace_id: Option<&str>,
    ) -> Self {
        Self::new(MetricsRecorder::bind(observation, plan_execution_id, query_id, trace_id))
    }

    fn new(recorder: MetricsRecorder) -> Self {
        Self { recorder, evidence: Arc::default() }
    }

    /// Where this plan execution's metrics are reduced.
    pub(crate) const fn recorder(&self) -> &MetricsRecorder {
        &self.recorder
    }

    /// A plan execution with a private metrics owner, for callers that drive
    /// engine stages without a query.
    #[cfg(test)]
    pub fn detached(label: &str) -> Self {
        Self::bind(&RuntimeObservationHandle::disabled(), PlanExecutionId::new(label), label, None)
    }

    /// `context` scoped to this plan execution, so work that reports through
    /// the context reaches the same owner. For callers that drive engine
    /// stages without [`crate::exec::execute_query_plan`].
    #[cfg(test)]
    pub fn scope_context(&self, context: &ExecutionContext) -> Result<ExecutionContext> {
        context.with_runtime_execution_scope(RuntimeExecutionObservationScope::for_metrics(
            context.runtime_observation().clone(),
            self.recorder.clone(),
        ))
    }

    /// The owner's current metrics as a detached value.
    #[cfg(test)]
    pub fn snapshot(&self) -> QueryMetrics {
        PlanMetrics::new(self.recorder.clone(), QueryId::default(), None).snapshot()
    }

    /// Records edge rows a node's null filter dropped.
    pub(in crate::exec) fn record_null_edge_rows_dropped(&self, node_id: NodeId, rows: u64) {
        let mut evidence = self.evidence();
        let total = evidence.null_edge_rows_dropped.entry(node_id.to_string()).or_default();
        *total = total.saturating_add(rows);
    }

    /// Edge rows the null filters of `node_id` dropped so far.
    #[cfg(feature = "cugraph")]
    pub(in crate::exec) fn null_edge_rows_dropped(&self, node_id: NodeId) -> u64 {
        self.evidence().null_edge_rows_dropped.get(&node_id.to_string()).copied().unwrap_or(0)
    }

    fn evidence(&self) -> MutexGuard<'_, ExecutionEvidence> {
        self.evidence.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Deref for ExecutionMetrics {
    type Target = MetricsRecorder;

    fn deref(&self) -> &MetricsRecorder {
        &self.recorder
    }
}
