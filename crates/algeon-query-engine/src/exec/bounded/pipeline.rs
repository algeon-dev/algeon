//! Bounded-pipeline execution boundary (the single capability-first path).

use query_planning::{admission::AdmittedPlan, error::Result};
use query_runtime::{
    observability::RuntimeExecutionObservationScope,
    runtime::{ExecutionContext, resident::GpuResidentInputMap},
};

use super::compiled::execute_compiled_pipeline;
use crate::exec::{ExecutionMetrics, ResidentVectorIndexUse, output::QueryOutput};

/// Executes an admitted plan's compiled pipeline. Blocking; the caller is the
/// attempt's root pool job, and the admitted artifact supplies plan, policy
/// and pipeline together so execution cannot pair a plan with a pipeline
/// compiled under another policy.
pub(in crate::exec) fn execute_bounded_pipeline(
    context: &ExecutionContext,
    admitted: &AdmittedPlan,
    gpu_inputs: GpuResidentInputMap,
    vector_index: Option<ResidentVectorIndexUse>,
    metrics: &ExecutionMetrics,
    observation_scope: Option<&RuntimeExecutionObservationScope>,
) -> Result<QueryOutput> {
    execute_compiled_pipeline(context, admitted, gpu_inputs, vector_index, metrics, observation_scope)
}
