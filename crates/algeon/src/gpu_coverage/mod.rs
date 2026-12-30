//! Query-level GPU coverage validation.
//!
//! This module answers the developer-facing planning question: whether the
//! optimized physical path contains known DataFusion CPU execution. It is a
//! plan-time diagnosis surface only and does not decide runtime admission,
//! execution verdicts, or sealed-attempt retry advice.
//!
//! Each validation produces one [`QueryGpuPlanningOutcome`]: either a planned
//! [`FinalPlanCoverage`] describing the single completed executable plan, or
//! a typed rejection recording where planning failed. Candidate diagnostics
//! stay per-candidate under [`crate::report::CandidateOutcome`]; attempt
//! termination stays runtime-owned under [`crate::attempt`].

mod explain_gpu;
mod model;
mod physical;
mod preflight;
mod recursion_guard;
mod remedy;
mod sql;

#[cfg(feature = "server")]
pub(crate) use sql::{coverage_batch, coverage_schema};

#[cfg(all(test, feature = "server"))]
pub(crate) use self::remedy::rejection_remedies;
pub(crate) use self::{
    preflight::{coverage_validator_recursion_error, gpu_coverage_validation_in_progress},
    remedy::{
        ALIAS_EACH_CALL, CAST_PARAMETER, CAST_TO_DOUBLE, MATCH_VERTEX_TYPES, PROVIDE_RELATION_COLUMN,
        RENAME_OR_REMOVE_COLUMN, remedy_of_rejected_values,
    },
    sql::gpu_coverage_table_function,
};

#[cfg(test)]
mod tests;

use std::sync::Arc;

use datafusion::{execution::SessionStateBuilder, prelude::SessionContext};
use futures::future::BoxFuture;

pub use self::{
    explain_gpu::{ExplainGpuOutputMode, ExplainGpuStatement, parse_explain_gpu},
    model::{
        QueryGpuCandidateOutcome, QueryGpuCandidateReasonKind, QueryGpuCoverage, QueryGpuCugraphCall,
        QueryGpuPlanningOutcome, QueryGpuPlanningRejection, QueryGpuRejectionPhase, QueryGpuRemedy, QueryGpuRemedyKind,
        QueryGpuRuntimeCaveat, QueryGpuValidatedUnder,
    },
};
use self::{
    physical::{candidate_outcomes_from_report, cugraph_calls},
    preflight::{
        QueryGpuRejection, classify_physical_planning_error, mark_coverage_validation_in_progress,
        optimizer_config_for_validation, planning_did_io_for_physical_error, preflight_single_query, validated_under,
    },
};
#[cfg(feature = "server")]
use crate::planner::metadata_query::{metadata_session_state, runs_on_datafusion, verify_metadata_query};
use crate::{
    error::Result,
    final_plan_observation::observe_final_plan,
    planner::{native::Invocation, statement::plan_statement},
};
pub use crate::{planner::FinalPlanCoverage, report::CandidateOutcomeKind};

/// Metadata UDTF that exposes query GPU coverage validation.
pub const ALGEON_EXPLAIN_COVERAGE_FUNCTION: &str = "algeon_explain_coverage";
pub(crate) const COVERAGE_VALIDATOR_RECURSION_REASON_CODE: &str = "coverage_validator_recursion_unsupported";
pub(crate) const GPU_COVERAGE_REJECTION_REASON_FACT: &str = "gpu_coverage_rejection_reason";

/// Validate a single SQL query against the native GPU planning path.
///
/// Validation clones caller planning state and plans under an isolated
/// invocation, without binding attempt admission or execution disposition.
/// The caller must have an installed native optimizer rule; validation plans
/// with that rule and its completed-plan requirements.
///
/// Candidate outcomes are retained as optimizer diagnostics. They do not form
/// an alternative verdict. One report can hold several decision kinds at once;
/// they never re-derive the completed plan's disposition.
///
/// `validated_under.catalog_snapshot` is a constant label for the cloned
/// planning state. It is not a catalog or table-state fingerprint. Do not
/// compare coverage verdicts across catalog, view, or table changes solely by
/// this field.
///
/// The Flight SQL server runs a query that reads only metadata, such as
/// `information_schema` tables or `gpu_list_functions()`, on DataFusion in every
/// execution mode. In a query context of that server the outcome is the
/// DataFusion plan and `validated_under.final_plan_requirements` is empty.
pub fn validate_query<'a>(
    ctx: &'a SessionContext,
    sql: impl AsRef<str> + Send + 'a,
) -> BoxFuture<'a, Result<QueryGpuCoverage>> {
    Box::pin(async move {
        let sql = sql.as_ref();
        let invocation = Invocation::detached();
        let mut planning_state_builder = SessionStateBuilder::new_from_existing(ctx.state());
        mark_coverage_validation_in_progress(&mut planning_state_builder);
        let mut planning_state = planning_state_builder.build();
        let runtime_env = Arc::clone(planning_state.runtime_env());
        invocation.install(planning_state.config_mut(), &runtime_env);
        let config = optimizer_config_for_validation(&planning_state)?;
        #[cfg_attr(not(feature = "server"), expect(unused_mut, reason = "only the server runs metadata on DataFusion"))]
        let mut validated_under = validated_under(&planning_state, &config);
        let statement = match preflight_single_query(&planning_state, sql) {
            Ok(statement) => statement,
            Err(rejection) => return Ok(QueryGpuCoverage::rejected(validated_under, *rejection)),
        };
        #[cfg(feature = "server")]
        let reads_metadata = runs_on_datafusion(&planning_state, &statement);
        #[cfg(feature = "server")]
        if reads_metadata {
            planning_state = metadata_session_state(planning_state);
            validated_under.final_plan_requirements.clear();
        }
        let planned = plan_statement(&planning_state, statement).await;
        #[cfg(feature = "server")]
        let planned = planned.and_then(|plan| {
            if reads_metadata {
                verify_metadata_query(&plan, "algeon_datafusion.gpu_coverage.metadata_proof")?
            }
            Ok(plan)
        });
        let logical_plan = match planned {
            Ok(plan) => plan,
            Err(error) => {
                return Ok(QueryGpuCoverage::rejected(
                    validated_under,
                    QueryGpuRejection::from_datafusion_error(QueryGpuRejectionPhase::LogicalPlanning, &error),
                ));
            },
        };
        let plan = match planning_state.create_physical_plan(&logical_plan).await {
            Ok(plan) => plan,
            Err(error) => {
                let diagnostics = invocation.planning_diagnostics();
                let phase = classify_physical_planning_error(&error);
                let planning_did_io = planning_did_io_for_physical_error(phase);
                return Ok(QueryGpuCoverage::rejected_with_diagnostics(
                    validated_under,
                    QueryGpuRejection::from_datafusion_error(phase, &error),
                    diagnostics.as_ref(),
                    planning_did_io,
                ));
            },
        };

        let diagnostics = invocation.planning_diagnostics();
        let observation = observe_final_plan(plan.as_ref());
        let candidate_outcomes = diagnostics
            .as_ref()
            .map(|diagnostics| candidate_outcomes_from_report(&diagnostics.report))
            .unwrap_or_default();
        let cugraph_calls = cugraph_calls(plan.as_ref());
        Ok(QueryGpuCoverage::planned(
            validated_under,
            plan.as_ref(),
            observation,
            candidate_outcomes,
            cugraph_calls,
            diagnostics.as_ref(),
        ))
    })
}
