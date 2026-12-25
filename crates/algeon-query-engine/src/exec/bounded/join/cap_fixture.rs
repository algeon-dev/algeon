//! A standalone execution context with a small query cap, for join cases that run against real
//! device allocations and measure what an attempt holds.

use arrow::record_batch::RecordBatch;
use cudf::{DataFrame, ExecutionBudgetRequest};
use query_planning::execution_contracts::MemoryControlPolicy;
use query_runtime::runtime::{StandaloneConfig, resident::GpuDataFrame};

use super::{
    BoundedExecutionAttempt, ExecutionContext, ExecutionMetrics, ResidentGpuFrame, observe_device_memory_bytes,
};

pub(super) struct CapFixture {
    context: ExecutionContext,
    metrics: ExecutionMetrics,
}

impl CapFixture {
    pub(super) fn new(cap_bytes: u64, metrics_label: &'static str) -> Self {
        let memory_control_policy =
            MemoryControlPolicy { device_budget_bytes: cap_bytes, ..StandaloneConfig::default().memory_control_policy };
        let config = StandaloneConfig { memory_control_policy, ..StandaloneConfig::default() };
        Self {
            context: ExecutionContext::standalone(config).expect("standalone execution context"),
            metrics: ExecutionMetrics::detached(metrics_label),
        }
    }

    pub(super) fn attempt(&self) -> BoundedExecutionAttempt<'_> {
        BoundedExecutionAttempt::new(&self.context, self.context.device_budget_bytes(), &self.metrics)
    }

    pub(super) fn metrics(&self) -> &ExecutionMetrics {
        &self.metrics
    }

    /// Device bytes the allocations of this context hold now.
    pub(super) fn held_bytes(&self) -> u64 {
        let token = self.context.execution_budget_token(ExecutionBudgetRequest::new(1)).expect("budget token");
        token.reservation_usage().expect("reservation usage").current_bytes
    }

    /// Query-cap rejections, and the rejected units that were cut.
    pub(super) fn rejections_and_cuts(&self) -> (u64, u64) {
        let snapshot = self.metrics.snapshot();
        (snapshot.retry_resource_exhausted_count, snapshot.retry_count)
    }
}

pub(super) fn upload(execution: &BoundedExecutionAttempt<'_>, batch: &RecordBatch) -> ResidentGpuFrame {
    let runtime = execution.context().runtime().expect("runtime");
    let frame = GpuDataFrame::new(DataFrame::from_record_batch(&runtime, batch).expect("frame upload"));
    let bytes = observe_device_memory_bytes(&frame, execution.metrics()).expect("frame bytes");
    ResidentGpuFrame::with_device_bytes(frame, bytes)
}
