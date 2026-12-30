//! The native physical optimizer rule and the final-plan binding.
//!
//! `AlgeonNativePhysicalOptimizerRule` runs twice per planning pass (count-only
//! probe, then final rewrite; see `crate::session`). The final rewrite of the
//! query root binds a completed plan to execution: it numbers GPU function
//! occurrences, records the attempt's final disposition, aggregates the
//! capability evidence of every native unit, mints or extends the invocation's
//! admission ticket, and roots the plan in `NativeAdmissionExec`. Candidate
//! declines leave the DataFusion plan in place and are reported, never raised;
//! a malformed plan, an invalid configuration, or an unsatisfied
//! `NativeRequired` requirement is an error. Planning diagnostics belong to the
//! invocation that planned, because the rule instance is shared by every query
//! of a session.
//!
//! The selection contract lives in `website/docs/design/native-lowering.mdx`
//! ("Select an execution path" and "Require GPU execution").

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, PoisonError},
};

use datafusion::{
    common::{
        DataFusionError, Result as DataFusionResult,
        config::{ConfigOptions, OptimizerOptions},
        tree_node::{Transformed, TreeNode},
    },
    execution::SessionState,
    logical_expr::LogicalPlan,
    physical_optimizer::PhysicalOptimizerRule,
    physical_plan::{ChildrenPropertiesMode, ExecutionPlan, ReplaceChildrenOptions},
};
use query_planning::{
    admission::{AttemptCapabilityEvidence, AttemptExecutionManifest, AttemptExecutionOccurrence},
    optimizer::NativeOptimizerDiagnostics,
    plan::{PlanFingerprint, QueryPlan},
    source::SourceDiagnostics,
};

use super::{FinalPlanDisposition, NativeOptimizerConfig, classify_final_plan};
use crate::{
    attempt::InvocationAttempt,
    capability::CapabilityReason,
    cugraph_sql::is_feature_disabled_execution_plan,
    error::{ClientDetail, Error, ErrorCode, Result},
    native::{LiteralText, ResultOrder},
    native_exec::{
        AlgeonNativeExec, GpuFunctionHostOccurrenceExec, NativeExecutionConfig,
        admission::{QueryAdmissionSource, wrap_plan_with_native_admission},
        gpu_resident_producer,
        graph::{GraphExecutionPlan, graph_execution_plan},
        plan_is_query_admission_wrapped,
    },
    native_report::{NativeJoinDiagnosticSummary, physical_join_diagnostics},
    physical_plan::physical_plan_shape,
    report::{CandidateOutcome, GpuCandidate, NotSupportedDetail, PlanningReport},
    session::{ALGEON_NATIVE_COUNT_ONLY_PHYSICAL_OPTIMIZER_RULE_NAME, ALGEON_NATIVE_PHYSICAL_OPTIMIZER_RULE_NAME},
};
#[cfg(feature = "cugraph")]
use crate::{cugraph_sql::CugraphAlgoExec, native_exec::composed_admission_capability_evidence};

mod attempt;
mod capability_envelope;
mod fragment;
mod invocation;
mod shared_resident;

use attempt::{
    NativeOptimizationAttempt, NativeReplacementSink, optimize_count_only_native_plan, optimize_final_native_plan,
    peel_cooperative_native_exec, required_result_order,
};
pub use capability_envelope::{
    NativeCapabilityAcceptedCandidateDiagnostics, NativeCapabilityCompiledGraphDiagnostics,
    NativeCapabilityContractDiagnostics, NativeCapabilityRejectedCandidateDiagnostics,
};
pub(crate) use invocation::Invocation;
#[cfg(feature = "server")]
pub(crate) use invocation::InvocationExecution;

/// Rejects a completed plan that executes DataFusion CPU operators.
///
/// `report` is the planning report of the rewrite that produced `plan`, used
/// only to name the first unsupported candidate in the error.
fn enforce_no_datafusion_cpu(plan: &dyn ExecutionPlan, report: Option<&PlanningReport>) -> Result<()> {
    let disposition = classify_final_plan(plan);
    // A feature-disabled cuGraph plan is a zero-child terminal capability
    // rejection. It executes neither a CPU fallback nor a GPU operator, so it
    // satisfies the no-CPU-execution contract without being misclassified as
    // a native workload.
    if disposition != FinalPlanDisposition::Native && !is_feature_disabled_execution_plan(plan) {
        return Err(final_plan_requirement_error(plan, disposition, report));
    }
    Ok(())
}

/// The `FinalPlanRequirementUnsatisfied` error for a completed plan that keeps
/// DataFusion CPU operators under `NativeRequired`.
///
/// `message()` stays free of caller identifiers. The first unsupported
/// candidate's column or blocking element travels as `ClientDetail`, its
/// bounded classification as log-safe facts, and the admission rejection's
/// own facts as raw facts, following the disclosure model in
/// `website/docs/design/error-ownership.mdx`.
pub(crate) fn final_plan_requirement_error(
    plan: &dyn ExecutionPlan,
    disposition: FinalPlanDisposition,
    report: Option<&PlanningReport>,
) -> Error {
    let rejection = report.and_then(first_native_not_supported);
    let message = rejection.and_then(|(_, _, detail)| detail.blocking_column()).map_or_else(
        || "exact final physical plan does not satisfy the configured GPU execution requirement".to_string(),
        |column| format!("GPU execution does not support a {} column with an unsupported Arrow type", column.role),
    );
    let mut error = Error::new(
        ErrorCode::FinalPlanRequirementUnsatisfied,
        "algeon_datafusion.planner.final_plan_requirement",
        message,
    )
    .with_fact("requirement", "no_datafusion_cpu")
    .with_fact("observed_final_plan_disposition", disposition.as_str())
    .with_fact("terminal_plan_disposition", "rejected")
    .with_fact("physical_plan_root", plan.name());
    if let Some((candidate, capability_reason, detail)) = rejection {
        error = error
            .with_fact("candidate_shape", candidate.shape.to_string())
            .with_fact("capability_reason", capability_reason.code())
            .with_fact("operator_count", candidate.operator_count());
        if let Some(admission) = detail.admission_rejection() {
            // The admission rejection names the contract the candidate missed;
            // a validator refusal carries its own code, operation, and facts.
            // Its facts can name caller columns, so they stay ordinary facts,
            // except `rule`, whose values are the planner's rule identifiers.
            error = error
                .with_log_safe_fact("capability_rejection_reason", admission.reason.as_str())
                .with_log_safe_fact("capability_rejection_boundary", admission.boundary());
            for (key, value) in &admission.facts {
                error = if *key == "rule" { error.with_log_safe_fact(key, value) } else { error.with_fact(key, value) };
            }
        }
        if let Some(blocking) = detail.blocking() {
            // `reason` and the blocking kind are bounded operational
            // classification and may be logged. The column name, Arrow type,
            // and role, like the cast, function, or expression text, quote
            // the query caller's own schema and SQL, so they travel as client
            // detail, out of `message()`, which the server logs verbatim.
            if let Some(column) = detail.blocking_column() {
                error = error.with_client_detail(ClientDetail::UnsupportedColumn {
                    name: column.name.clone(),
                    data_type: column.data_type.clone(),
                    role: column.role,
                });
            }
            error = error.with_plan_blocking(blocking, detail.blocking_with(LiteralText::Masked));
        }
        // The `reason_code` of the candidate, as in its row of the report.
        error = error.with_log_safe_fact("reason", capability_reason.code());
        if let Some(remedy) = capability_reason.remedy(detail) {
            error = error.with_remedy(remedy);
        }
    }
    error
}

fn first_native_not_supported(
    report: &PlanningReport,
) -> Option<(&GpuCandidate, CapabilityReason, &NotSupportedDetail)> {
    report.outcomes().iter().find_map(|outcome| match outcome {
        CandidateOutcome::NotSupported { candidate, capability_reason, detail } => {
            Some((candidate, *capability_reason, detail))
        },
        CandidateOutcome::Selected { .. } | CandidateOutcome::NotSelectedByCost { .. } => None,
    })
}

/// Native planning diagnostics of one optimizer stage run.
///
/// Capability-contract evidence is retained from the planner. The optimizer
/// retains no alternate planning-history projection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativePlanningDiagnostics {
    /// Root DataFusion execution node name seen before native optimization.
    pub input_plan_root: String,
    /// Stable textual shape of the input physical plan used for report context.
    pub input_plan_shape: String,
    /// Join diagnostics captured before native replacement can remove
    /// DataFusion join nodes from the post-native plan.
    pub input_join_diagnostics: Vec<NativeJoinDiagnosticSummary>,
    /// Candidate rewrite outcomes from the native physical optimizer rule.
    pub report: PlanningReport,
    /// DataFusion-free native optimizer diagnostics from the lowered plan.
    pub native_optimizer: NativeOptimizerDiagnostics,
    /// Source-read diagnostics captured while lowering/planning native sources.
    pub source_diagnostics: Vec<SourceDiagnostics>,
    /// Canonical capability-contract evidence.
    pub capability_contract: NativeCapabilityContractDiagnostics,
}

/// Plans `logical` once on `state` and returns the native diagnostics of this
/// call only.
///
/// The call plans under its own invocation, detached from any attempt that
/// `state` belongs to, so it binds no attempt admission. The diagnostics
/// describe the latest native optimizer stage of this planning pass. A session
/// without the native optimizer rule records none and fails with
/// `reason = "native_optimizer_rule_not_installed"`.
pub async fn plan_with_native_diagnostics(
    state: &SessionState,
    logical: &LogicalPlan,
) -> DataFusionResult<(Arc<dyn ExecutionPlan>, NativePlanningDiagnostics)> {
    let invocation = Invocation::detached();
    let mut state = state.clone();
    let runtime_env = Arc::clone(state.runtime_env());
    invocation.install(state.config_mut(), &runtime_env);
    let plan = state.create_physical_plan(logical).await?;
    let diagnostics = invocation.planning_diagnostics().ok_or_else(|| {
        DataFusionError::from(
            Error::new(
                ErrorCode::InvalidRequest,
                "algeon_datafusion.planner.native_diagnostics",
                "the session has no native optimizer rule to record planning diagnostics",
            )
            .with_log_safe_fact("reason", "native_optimizer_rule_not_installed"),
        )
    })?;
    Ok((plan, diagnostics))
}

/// DataFusion physical optimizer rule that rewrites supported plans to native cuDF execution.
///
/// The rule keeps no per-query state. Planning diagnostics belong to the
/// invocation that planned and are read through
/// [`QueryAttempt::planning_diagnostics`](crate::attempt::QueryAttempt::planning_diagnostics),
/// [`plan_with_native_diagnostics`], or [`Self::optimize_with_diagnostics`].
/// Session insertion deduplicates by the public rule names in [`crate::session`].
/// Candidate misses leave the original DataFusion plan intact. Under a reject
/// DataFusion CPU policy, the final stage rejects the plan it completed.
#[derive(Debug)]
pub struct AlgeonNativePhysicalOptimizerRule {
    config: NativeOptimizerConfig,
    stage: NativeOptimizerStage,
    // Where the planned root's result goes. A query root streams Arrow to
    // DataFusion. A cuGraph input subplan is a child of the query root that
    // the graph reads on the device, so a native root is decided in that
    // GPU-resident form here, and the outer run binds admission and checks
    // the CPU policy.
    root_sink: NativeReplacementSink,
    // Where a cuGraph input subplan reports its planning outcomes. The input's
    // graph carries them to the report of the query root.
    input_planning_sink: Option<InputPlanningSink>,
}

/// Receives the latest planning outcomes of one cuGraph input subplan.
///
/// The subplan is planned in its own session state, so its rule has no
/// planning record of the query root to write to. The planner that owns the
/// graph reads the outcomes after planning the input.
#[derive(Debug, Clone, Default)]
pub(crate) struct InputPlanningSink(Arc<Mutex<PlanningReport>>);

impl InputPlanningSink {
    fn record(&self, report: PlanningReport) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = report;
    }

    /// The outcomes of the latest optimizer stage that produced any.
    #[cfg(feature = "cugraph")]
    pub(crate) fn take(&self) -> PlanningReport {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

// Distinct rule identities let the count-only probe run before the final rewrite pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NativeOptimizerStage {
    // Dedicated pass for plans where output-requirement peeling exposes a native count.
    CountOnlyProbe,
    // Full native lowering, fallback handling, and fragment composition.
    Final,
}

impl AlgeonNativePhysicalOptimizerRule {
    /// Create the final native rewrite rule.
    pub fn new(config: NativeOptimizerConfig) -> Self {
        Self {
            config,
            stage: NativeOptimizerStage::Final,
            root_sink: NativeReplacementSink::HostArrow,
            input_planning_sink: None,
        }
    }

    /// The rule for one cuGraph input subplan, whose native root binds into
    /// the graph under `input_name` and whose outcomes go to `sink`.
    #[cfg(feature = "cugraph")]
    pub(crate) fn new_cugraph_subplan(
        config: NativeOptimizerConfig,
        input_name: String,
        sink: InputPlanningSink,
    ) -> Self {
        Self {
            config,
            stage: NativeOptimizerStage::Final,
            root_sink: NativeReplacementSink::GpuResidentProducer { input_name },
            input_planning_sink: Some(sink),
        }
    }

    /// Return the immutable config copied into rewritten native exec nodes.
    pub fn config(&self) -> &NativeOptimizerConfig {
        &self.config
    }

    pub(crate) fn count_only_probe_rule(&self) -> Self {
        Self {
            config: self.config.clone(),
            stage: NativeOptimizerStage::CountOnlyProbe,
            root_sink: self.root_sink.clone(),
            input_planning_sink: self.input_planning_sink.clone(),
        }
    }

    /// Runs this rule once over `plan` and returns the result with this
    /// call's planning diagnostics.
    ///
    /// The call plans under its own invocation, detached from any attempt
    /// carried by `options`. The diagnostics are `None` when `plan` already
    /// holds this rule's native selection, which the rule keeps unchanged.
    pub fn optimize_with_diagnostics(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        options: &ConfigOptions,
    ) -> DataFusionResult<(Arc<dyn ExecutionPlan>, Option<NativePlanningDiagnostics>)> {
        let invocation = Invocation::detached();
        if let Some(outer) = Invocation::of_options(options) {
            invocation.share_session_footers(outer);
        }
        let mut options = options.clone();
        options.extensions.insert(invocation.clone());
        let plan = self.optimize(plan, &options)?;
        Ok((plan, invocation.planning_diagnostics()))
    }

    fn plans_query_root(&self) -> bool {
        matches!(self.root_sink, NativeReplacementSink::HostArrow)
    }

    fn ends_planning_pass(&self) -> bool {
        self.stage == NativeOptimizerStage::Final && self.plans_query_root()
    }
}

impl PhysicalOptimizerRule for AlgeonNativePhysicalOptimizerRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        config: &ConfigOptions,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let invocation = Invocation::of_options(config);
        let rewritten = {
            let _footers = invocation.map(Invocation::footer_scope);
            self.rewrite(plan, invocation, &config.optimizer)
        };
        // The pass ends before the rewrite result is inspected, so a failed
        // rewrite also releases the invocation's footer cache.
        if self.ends_planning_pass()
            && let Some(invocation) = invocation
        {
            invocation.end_planning_pass();
        }
        let (plan, report) = rewritten?;
        // The last step of the final stage, on the plan and report of this
        // rewrite. `crate::session` installs this stage after every other rule
        // already in the pipeline; DataFusion's physical planner runs its
        // sanity check on the plan this stage returns.
        if self.ends_planning_pass() && self.config.execution_mode().rejects_datafusion_cpu() {
            // A plan this rule already selected recorded its report in the
            // earlier stage that selected it.
            let prior = || invocation.and_then(Invocation::planning_diagnostics).map(|diagnostics| diagnostics.report);
            enforce_no_datafusion_cpu(plan.as_ref(), report.or_else(prior).as_ref())?;
        }
        Ok(plan)
    }

    fn name(&self) -> &str {
        match self.stage {
            NativeOptimizerStage::CountOnlyProbe => ALGEON_NATIVE_COUNT_ONLY_PHYSICAL_OPTIMIZER_RULE_NAME,
            NativeOptimizerStage::Final => ALGEON_NATIVE_PHYSICAL_OPTIMIZER_RULE_NAME,
        }
    }

    fn schema_check(&self) -> bool {
        true
    }
}

impl AlgeonNativePhysicalOptimizerRule {
    /// Rewrites `plan` and returns it with this rewrite's planning report, or
    /// `None` when `plan` already held a native selection.
    fn rewrite(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        invocation: Option<&Invocation>,
        optimizer_options: &OptimizerOptions,
    ) -> DataFusionResult<(Arc<dyn ExecutionPlan>, Option<PlanningReport>)> {
        let result_order = match (self.stage, invocation) {
            (NativeOptimizerStage::CountOnlyProbe, Some(invocation)) => {
                let result_order = required_result_order(plan.as_ref());
                invocation.record_result_order(result_order);
                result_order
            },
            (NativeOptimizerStage::Final, Some(invocation)) => invocation.take_result_order(),
            (_, None) => ResultOrder::Required,
        };
        // A plan already rooted in its admission node is final. DataFusion can
        // run the optimizer pipeline over it again (`optimize_with_diagnostics`,
        // coverage), and the binding below must run once per plan.
        if plan_is_query_admission_wrapped(plan.as_ref()) {
            return Ok((plan, None));
        }
        // The count-only probe may already have selected this plan. The final
        // rewrite then keeps the selection, binds admission below, and records
        // no second report; the probe's record already describes it.
        let already_selected = peel_cooperative_native_exec(&plan)
            .or_else(|| plan_holds_native_selection(plan.as_ref()).then(|| Arc::clone(&plan)));
        let retains_prior_selection_report = already_selected.is_some();
        // The DataFusion input as this rewrite saw it; native replacement can
        // remove the join nodes these diagnostics describe.
        let input = invocation.filter(|_| !retains_prior_selection_report).map(|_| {
            (plan.name().to_string(), physical_plan_shape(plan.as_ref()), physical_join_diagnostics(plan.as_ref()))
        });

        let attempt = invocation.and_then(Invocation::attempt);
        let native_execution_config = self.config.native_execution_config().clone();
        let native_execution_config = match invocation {
            Some(invocation) => invocation.execution_config(native_execution_config),
            None => native_execution_config,
        }
        .ensure_query_id();
        let mut native_optimizer_options = self.config.native_optimizer_options().clone();
        let stream_fanout_replay = &mut native_optimizer_options.stream_fanout_replay;
        stream_fanout_replay.device_budget_bytes = stream_fanout_replay.device_budget_bytes.or_else(|| {
            native_execution_config
                .query_admission_source()
                .map(|source| source.planned_query_grant_bytes(attempt.and_then(InvocationAttempt::query_cap_bytes)))
        });
        let effective_config = self
            .config
            .clone()
            .with_native_execution_config(native_execution_config)
            .with_native_optimizer_options(native_optimizer_options);
        let native_execution_config = effective_config.native_execution_config();
        let native_optimizer_options = effective_config.native_optimizer_options();
        let datafusion_cpu_allowed = !self.config.execution_mode().rejects_datafusion_cpu();

        let optimized = match (already_selected, self.config.execution_mode().rewrites_relational_plans(), self.stage) {
            (Some(plan), _, _) => NativeOptimizationAttempt::retained(plan)?,
            (None, false, _) => NativeOptimizationAttempt::retained(Arc::clone(&plan))?,
            (None, true, NativeOptimizerStage::CountOnlyProbe) => optimize_count_only_native_plan(
                Arc::clone(&plan),
                native_execution_config,
                native_optimizer_options,
                datafusion_cpu_allowed,
                &self.root_sink,
            )?,
            (None, true, NativeOptimizerStage::Final) => optimize_final_native_plan(
                Arc::clone(&plan),
                result_order,
                native_execution_config,
                native_optimizer_options,
                datafusion_cpu_allowed,
                &self.root_sink,
                optimizer_options,
            )?,
        };
        let mut optimized = optimized;
        let binds_final_plan = self.ends_planning_pass();
        // Final binding runs once, on the query root's final rewrite. Occurrence
        // ids are assigned before evidence is collected because the execution
        // manifest is part of that evidence, and the attempt learns its
        // disposition before the ticket is minted so the admission that
        // follows has a planning predecessor in the lifecycle.
        if binds_final_plan {
            optimized.plan = bind_final_gpu_function_host_occurrences(
                optimized.plan,
                native_execution_config.host_output_memory_pool_accounting(),
            )?;
        }
        if binds_final_plan
            && plan_contains_gpu_execution(optimized.plan.as_ref())
            && let Some(attempt) = attempt
        {
            attempt.native_admission_planned(optimized.plan.as_ref());
        }
        let native_admission = if binds_final_plan {
            plan_native_admission(optimized.plan.as_ref(), native_execution_config, invocation)?
        } else {
            None
        };
        // A cuGraph input subplan's root stays unwrapped; the outer run wraps
        // the query root once, above the graph.
        if self.plans_query_root()
            && let Some((source, evidence)) = native_admission
        {
            optimized.plan = wrap_plan_with_native_admission(Arc::clone(&optimized.plan), source, evidence);
        }
        if retains_prior_selection_report {
            return Ok((optimized.plan, None));
        }
        if let Some(sink) = &self.input_planning_sink {
            if !optimized.report.outcomes().is_empty() {
                sink.record(optimized.report.clone());
            }
            return Ok((optimized.plan, Some(optimized.report)));
        }
        if self.ends_planning_pass() {
            append_cugraph_input_planning_reports(plan.as_ref(), &mut optimized.report);
        }
        if let (Some(invocation), Some((input_plan_root, input_plan_shape, input_join_diagnostics))) =
            (invocation, input)
        {
            invocation.record_planning(NativePlanningDiagnostics {
                input_plan_root,
                input_plan_shape,
                input_join_diagnostics,
                report: optimized.report.clone(),
                native_optimizer: optimized.native_optimizer,
                source_diagnostics: optimized.source_diagnostics,
                capability_contract: optimized.capability_contract,
            });
        }
        Ok((optimized.plan, Some(optimized.report)))
    }
}

/// Appends the planning outcomes of the cuGraph input relations below `plan`
/// to `report`, after the outcomes of the plan's own candidates.
#[cfg(feature = "cugraph")]
fn append_cugraph_input_planning_reports(plan: &dyn ExecutionPlan, report: &mut PlanningReport) {
    if let Some(cugraph) = plan.downcast_ref::<CugraphAlgoExec>() {
        report.append(cugraph.input_planning_report().clone());
    }
    for child in plan.children() {
        append_cugraph_input_planning_reports(child.as_ref(), report);
    }
}

#[cfg(not(feature = "cugraph"))]
fn append_cugraph_input_planning_reports(_plan: &dyn ExecutionPlan, _report: &mut PlanningReport) {}

/// Roots a directly constructed native plan in the admission node the
/// optimizer rule would place. Unit tests that build native execs without the
/// optimizer rule call this to reuse the admission wiring. They do not copy it.
#[cfg(test)]
pub(crate) fn wrap_direct_native_plan_with_admission(
    plan: Arc<dyn ExecutionPlan>,
    native_execution_config: &NativeExecutionConfig,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    Ok(match plan_native_admission(plan.as_ref(), native_execution_config, None)? {
        Some((source, evidence)) => wrap_plan_with_native_admission(plan, source, evidence),
        None => plan,
    })
}

/// The admission artifacts of a final plan: the backend that admits it and the
/// aggregated evidence of its native fragments. An attempt invocation also
/// mints its one ticket from them, or extends the ticket it already minted.
fn plan_native_admission(
    plan: &dyn ExecutionPlan,
    native_execution_config: &NativeExecutionConfig,
    invocation: Option<&Invocation>,
) -> Result<Option<(QueryAdmissionSource, AttemptCapabilityEvidence)>> {
    let ticket_ask_error = |error| {
        Error::from_native(
            "algeon_datafusion.native_optimizer.graph_ticket_ask",
            "failed to compute query admission ticket requirements",
            error,
        )
    };
    let fragment_evidence_items = native_fragment_capability_evidences(plan)?;
    let Some(source) = native_execution_config.query_admission_source() else {
        return Ok(None);
    };
    if fragment_evidence_items.is_empty() {
        return Ok(None);
    }
    let evidence = AttemptCapabilityEvidence::aggregate(fragment_evidence_items.clone()).map_err(ticket_ask_error)?;
    // `false` means another fragment of this invocation minted the ticket
    // first. This plan's units join its evidence; the ticket stays the one the
    // attempt admits under.
    if let Some((ticket, false)) =
        invocation.and_then(|invocation| invocation.attempt_admission_ticket(source.clone(), Some(evidence.clone())))
    {
        ticket.bind_fragment_evidence(fragment_evidence_items).map_err(ticket_ask_error)?;
    }
    Ok(Some((source, evidence)))
}

fn native_fragment_capability_evidences(plan: &dyn ExecutionPlan) -> Result<Vec<AttemptCapabilityEvidence>> {
    let mut evidence_items = Vec::new();
    collect_native_fragment_capability_evidences(plan, true, &mut evidence_items)?;
    if let Some(manifest) = gpu_function_execution_manifest(plan)? {
        evidence_items.push(AttemptCapabilityEvidence::empty().with_execution_manifest(manifest).map_err(|error| {
            Error::from_native(
                "algeon_datafusion.native_optimizer.execution_manifest",
                "failed to bind the final GPU function occurrence manifest",
                error,
            )
        })?);
    }
    Ok(evidence_items)
}

fn gpu_function_execution_manifest(plan: &dyn ExecutionPlan) -> Result<Option<AttemptExecutionManifest>> {
    let mut occurrences = Vec::new();
    let _ = collect_gpu_function_occurrences(plan, true, &mut occurrences)?;
    if occurrences.is_empty() {
        return Ok(None);
    }
    AttemptExecutionManifest::new(occurrences.into_iter().map(|(_, occurrence)| occurrence).collect())
        .map(Some)
        .map_err(|error| {
            Error::from_native(
                "algeon_datafusion.native_optimizer.execution_manifest",
                "the final GPU function occurrence graph is invalid",
                error,
            )
        })
}

/// Wraps each GPU function whose result crosses into DataFusion as host Arrow
/// in a `GpuFunctionHostOccurrenceExec` and records how many of those nodes
/// read each occurrence.
///
/// Ids are `<producer>#<n>` in pre-order. DataFusion copies a CTE or view at
/// each reference, so one invocation can reach several host boundaries; the
/// copies with one producer identity and one host plan share an id and read
/// one evaluation. A pushed result option changes the host plan and keeps its
/// own id. A function read on the device by a native unit or by another
/// producer is a GPU-resident input and is left unwrapped. Execution later
/// validates each host occurrence against the manifest built from these ids.
fn bind_final_gpu_function_host_occurrences(
    plan: Arc<dyn ExecutionPlan>,
    account_memory_pool: bool,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    let mut binding = HostOccurrenceBinding::default();
    let plan = bind_gpu_function_host_occurrences(plan, true, &mut binding)?;
    if binding.readers.values().all(|readers| *readers == 1) {
        return Ok(plan);
    }
    plan.transform_up(|node| {
        let Some(bound) = node.downcast_ref::<GpuFunctionHostOccurrenceExec>() else {
            return Ok(Transformed::no(node));
        };
        let readers = binding.readers[bound.occurrence_id()];
        if readers == bound.readers() {
            return Ok(Transformed::no(node));
        }
        Ok(Transformed::yes(Arc::new(
            GpuFunctionHostOccurrenceExec::new(
                Arc::clone(bound.input()),
                bound.occurrence_id(),
                bound.producer_identity(),
            )
            .with_readers(readers, account_memory_pool),
        ) as Arc<dyn ExecutionPlan>))
    })
    .map(|transformed| transformed.data)
}

/// Occurrence ids assigned while binding one final plan.
#[derive(Default)]
struct HostOccurrenceBinding {
    next_occurrence: u64,
    /// Occurrence id of each producer identity and host plan fingerprint.
    occurrence_ids: HashMap<(String, PlanFingerprint), String>,
    /// Number of bound nodes that read each occurrence id.
    readers: HashMap<String, usize>,
}

fn bind_gpu_function_host_occurrences(
    plan: Arc<dyn ExecutionPlan>,
    materializes_host_result: bool,
    binding: &mut HostOccurrenceBinding,
) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    if plan.downcast_ref::<GpuFunctionHostOccurrenceExec>().is_some() {
        return Ok(plan);
    }
    if plan.downcast_ref::<AlgeonNativeExec>().is_some_and(AlgeonNativeExec::materializes_host) {
        let children = plan.children().into_iter().cloned().collect::<Vec<_>>();
        let mut rewritten_children = Vec::with_capacity(children.len());
        let mut children_changed = false;
        for child in children {
            let rewritten = bind_gpu_function_host_occurrences(Arc::clone(&child), false, binding)?;
            children_changed |= !Arc::ptr_eq(&child, &rewritten);
            rewritten_children.push(rewritten);
        }
        return if children_changed {
            plan.replace_children(rewritten_children, ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute))
        } else {
            Ok(plan)
        };
    }
    let producer = gpu_resident_producer(plan.as_ref());
    let children = plan.children().into_iter().cloned().collect::<Vec<_>>();
    let mut rewritten_children = Vec::with_capacity(children.len());
    let mut children_changed = false;
    for child in children {
        let child_materializes_host_result = producer.is_none() || gpu_resident_producer(child.as_ref()).is_none();
        let rewritten =
            bind_gpu_function_host_occurrences(Arc::clone(&child), child_materializes_host_result, binding)?;
        children_changed |= !Arc::ptr_eq(&child, &rewritten);
        rewritten_children.push(rewritten);
    }
    let plan = if !children_changed {
        plan
    } else {
        plan.replace_children(rewritten_children, ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute))?
    };
    let Some(producer) = gpu_resident_producer(plan.as_ref()) else {
        return Ok(plan);
    };
    if !materializes_host_result {
        return Ok(plan);
    }
    let Some(host_plan) = producer.host_result_query_plan()? else {
        return Ok(plan);
    };
    let producer_identity = producer.gpu_result_input_name().to_string();
    let HostOccurrenceBinding { next_occurrence, occurrence_ids, readers } = binding;
    let occurrence_id = occurrence_ids
        .entry((producer_identity.clone(), host_plan.execution_fingerprint()))
        .or_insert_with(|| {
            let occurrence_id = format!("{producer_identity}#{next_occurrence}");
            *next_occurrence = next_occurrence.saturating_add(1);
            occurrence_id
        })
        .clone();
    *readers.entry(occurrence_id.clone()).or_default() += 1;
    Ok(Arc::new(GpuFunctionHostOccurrenceExec::new(plan, occurrence_id, producer_identity)))
}

/// Collects the manifest entries for the host occurrences below `plan` and
/// returns the occurrence ids that `plan`'s parent reads through it.
///
/// Each entry records the host occurrences below it as predecessors, in the
/// order DataFusion executes them. Readers that share an occurrence id add
/// one entry, from the first reader in pre-order: their input subtrees are
/// copies of one call, whose nested occurrences share ids in the same way. A
/// host-materializing producer without a bound occurrence is an adapter
/// defect: binding and collection must have walked the same final plan.
fn collect_gpu_function_occurrences(
    plan: &dyn ExecutionPlan,
    materializes_host_result: bool,
    occurrences: &mut Vec<(String, AttemptExecutionOccurrence)>,
) -> Result<Vec<String>> {
    if plan.downcast_ref::<AlgeonNativeExec>().is_some_and(AlgeonNativeExec::materializes_host) {
        let mut predecessors = Vec::new();
        for child in plan.children() {
            for occurrence in collect_gpu_function_occurrences(child.as_ref(), false, occurrences)? {
                if !predecessors.contains(&occurrence) {
                    predecessors.push(occurrence);
                }
            }
        }
        return Ok(predecessors);
    }
    if let Some(bound) = plan.downcast_ref::<GpuFunctionHostOccurrenceExec>() {
        let predecessors = collect_gpu_function_occurrences(bound.input().as_ref(), false, occurrences)?;
        if occurrences.iter().any(|(occurrence_id, _)| occurrence_id == bound.occurrence_id()) {
            return Ok(vec![bound.occurrence_id().to_string()]);
        }
        let producer = gpu_resident_producer(bound.input().as_ref()).ok_or_else(|| {
            Error::new(
                ErrorCode::InvalidExecutionPlan,
                "algeon_datafusion.native_optimizer.execution_manifest",
                "a bound GPU function occurrence no longer wraps a typed producer",
            )
            .with_log_safe_fact("reason", "bound_gpu_occurrence_producer_missing")
            .with_log_safe_fact("occurrence_id", bound.occurrence_id())
        })?;
        let host_plan = producer.host_result_query_plan()?.ok_or_else(|| {
            Error::new(
                ErrorCode::InvalidExecutionPlan,
                "algeon_datafusion.native_optimizer.execution_manifest",
                "a bound GPU function occurrence no longer exposes a host plan",
            )
            .with_log_safe_fact("reason", "bound_gpu_occurrence_host_plan_missing")
            .with_log_safe_fact("occurrence_id", bound.occurrence_id())
        })?;
        occurrences.push((
            bound.occurrence_id().to_string(),
            AttemptExecutionOccurrence::host_arrow_for_producer(
                bound.occurrence_id(),
                bound.producer_identity(),
                &host_plan,
                predecessors,
                producer.host_result_has_deferred_graph_facts(),
            ),
        ));
        return Ok(vec![bound.occurrence_id().to_string()]);
    }
    let producer = gpu_resident_producer(plan);
    let mut predecessors = Vec::new();
    for child in plan.children() {
        let child_materializes_host_result = producer.is_none() || gpu_resident_producer(child.as_ref()).is_none();
        for occurrence in collect_gpu_function_occurrences(child.as_ref(), child_materializes_host_result, occurrences)?
        {
            if !predecessors.contains(&occurrence) {
                predecessors.push(occurrence);
            }
        }
    }
    let Some(producer) = producer else {
        return Ok(predecessors);
    };
    if !materializes_host_result {
        return Ok(predecessors);
    }
    if producer.host_result_query_plan()?.is_none() {
        return Ok(predecessors);
    }
    Err(Error::new(
        ErrorCode::InvalidExecutionPlan,
        "algeon_datafusion.native_optimizer.execution_manifest",
        "a host-materializing GPU function lacks final-plan occurrence lineage",
    )
    .with_log_safe_fact("reason", "gpu_function_occurrence_lineage_missing")
    .with_log_safe_fact("producer_identity", producer.gpu_result_input_name()))
}

/// Whether `plan` holds this rule's selection: a native root, or a fragment
/// that streams host Arrow to a DataFusion parent. Device-resident native
/// units below GPU functions and graphs are planned before the final run, so
/// they do not mark a selection.
fn plan_holds_native_selection(plan: &dyn ExecutionPlan) -> bool {
    fn holds_host_fragment(plan: &dyn ExecutionPlan) -> bool {
        plan.children().iter().any(|child| {
            child.downcast_ref::<AlgeonNativeExec>().is_some_and(AlgeonNativeExec::materializes_host)
                || holds_host_fragment(child.as_ref())
        })
    }
    plan.downcast_ref::<AlgeonNativeExec>().is_some() || holds_host_fragment(plan)
}

fn plan_contains_gpu_execution(plan: &dyn ExecutionPlan) -> bool {
    graph_execution_plan(plan).is_some()
        || gpu_resident_producer(plan).is_some()
        || lowered_native_plan(plan).is_some()
        || plan.children().iter().any(|child| plan_contains_gpu_execution(child.as_ref()))
}

/// Appends one evidence item per executable native unit below `plan`:
/// composed host units with their producers, graph executions, GPU-resident or
/// host producers, and lowered leaf units. `materializes_host_result` selects
/// which of a producer's two evidences applies at this position.
fn collect_native_fragment_capability_evidences(
    plan: &dyn ExecutionPlan,
    materializes_host_result: bool,
    evidence_items: &mut Vec<AttemptCapabilityEvidence>,
) -> Result<()> {
    #[cfg(feature = "cugraph")]
    if let Some(composed) = plan
        .downcast_ref::<AlgeonNativeExec>()
        .filter(|native| native.materializes_host() && !native.gpu_inputs().is_empty())
    {
        evidence_items.push(composed_admission_capability_evidence(composed.native_plan(), composed.gpu_inputs())?);
        for child in plan.children() {
            for descendant in child.children() {
                collect_native_fragment_capability_evidences(descendant.as_ref(), false, evidence_items)?;
            }
        }
        return Ok(());
    }
    let graph_execution_evidence =
        graph_execution_plan(plan).map(GraphExecutionPlan::graph_execution_capability_evidence).transpose()?;
    let producer = gpu_resident_producer(plan);
    for child in plan.children() {
        let child_materializes_host_result = producer.is_none() || gpu_resident_producer(child.as_ref()).is_none();
        collect_native_fragment_capability_evidences(child.as_ref(), child_materializes_host_result, evidence_items)?;
    }
    if let Some(evidence) = graph_execution_evidence {
        evidence_items.push(evidence);
        return Ok(());
    }
    if let Some(producer) = producer {
        evidence_items.push(if materializes_host_result {
            producer.host_result_capability_evidence()?
        } else {
            producer.gpu_result_capability_evidence()?
        });
        return Ok(());
    }
    if let Some(native_plan) = lowered_native_plan(plan) {
        evidence_items.push(AttemptCapabilityEvidence::for_query_plan(native_plan));
    }
    Ok(())
}

fn lowered_native_plan(plan: &dyn ExecutionPlan) -> Option<&QueryPlan> {
    plan.downcast_ref::<AlgeonNativeExec>().map(AlgeonNativeExec::native_plan)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
    #[cfg(feature = "cugraph")]
    use datafusion::physical_plan::coop::CooperativeExec;
    use datafusion::{
        execution::runtime_env::{RuntimeEnv, RuntimeEnvBuilder},
        physical_plan::{empty::EmptyExec, union::UnionExec},
    };
    #[cfg(feature = "cugraph")]
    use query_planning::source::GpuResidentSource;
    use query_planning::{
        plan::{QueryPlan, QueryPlanBuilder},
        source::{LocalParquetFile, LocalParquetSource, SourceNode},
    };

    use super::*;
    #[cfg(feature = "cugraph")]
    use crate::cugraph_sql::{
        CugraphAlgoExec, CugraphAlgorithm, CugraphAlgorithmParams, CugraphAlgorithmSpec,
        CugraphGraphConstructionPolicy, CugraphGraphOptions, CugraphTriangleCountAllParams, result_schema_for_params,
    };
    use crate::{
        backend::InstalledTestGpuBackend,
        error::{DataFusionErrorExt, ErrorCode, ErrorStatus},
        native_exec::SourceChunking,
        planner::GpuExecutionMode,
        report::{NotSupportedDetail, UnsupportedColumnDetail},
    };

    fn local_parquet_native_plan(path: &str) -> QueryPlan {
        let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
        let file = LocalParquetFile::new(path)
            .with_file_size_bytes(8)
            .with_row_group_bytes(vec![8])
            .with_projected_row_group_bytes(vec![8], vec![8])
            .with_row_group_rows(vec![1]);
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::from_files(
            vec![file],
            schema,
            vec!["value".to_string()],
        )));
        builder.finish_with_host_sink(source).unwrap()
    }

    fn native_exec_leaf() -> Arc<dyn ExecutionPlan> {
        Arc::new(
            AlgeonNativeExec::try_new_host_for_test(
                local_parquet_native_plan("/tmp/algeon-datafusion-final-plan-classifier-not-read.parquet"),
                NativeExecutionConfig::default(),
            )
            .expect("native runtime leaf should build without opening its source"),
        )
    }

    #[test]
    fn reject_datafusion_cpu_policy_rejects_the_exact_datafusion_final_plan() {
        let plan = union_over_empty_with_unsupported_field("unsupported");
        let rule = AlgeonNativePhysicalOptimizerRule::new(
            NativeOptimizerConfig::default().with_execution_mode(GpuExecutionMode::NativeRequired),
        );

        let error = rule
            .optimize(plan, &ConfigOptions::default())
            .expect_err("the reject policy must reject a CPU-only final plan");
        let error = error.find_algeon_error().expect("typed adapter error");

        assert_eq!(error.code(), ErrorCode::FinalPlanRequirementUnsatisfied);
        assert_eq!(error.status(), ErrorStatus::Permanent);
        assert_eq!(error.fact_value("requirement"), Some("no_datafusion_cpu"));
        assert_eq!(error.fact_value("observed_final_plan_disposition"), Some("datafusion"));
        assert_eq!(error.fact_value("terminal_plan_disposition"), Some("rejected"));
    }

    #[test]
    fn strict_rejection_schema_detail_is_client_visible_but_not_log_safe() {
        let mut report = PlanningReport::new();
        report.push_not_supported_with_detail(
            GpuCandidate::new("ParquetExec", 1),
            CapabilityReason::UnsupportedType,
            NotSupportedDetail {
                column: Some(UnsupportedColumnDetail::new("訂單明細", "List(Int64)", "projected")),
                ..NotSupportedDetail::default()
            },
        );
        let plan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::new(Schema::empty())));
        let error = final_plan_requirement_error(plan.as_ref(), FinalPlanDisposition::DataFusion, Some(&report));

        assert_eq!(error.code(), ErrorCode::FinalPlanRequirementUnsatisfied);
        assert!(!error.message().contains("訂單明細"), "{}", error.message());
        assert_eq!(
            error.client_detail(),
            Some(&ClientDetail::UnsupportedColumn {
                name: "訂單明細".to_string(),
                data_type: "List(Int64)".to_string(),
                role: "projected",
            })
        );
        let logs = error.facts().log_safe_projection();
        assert!(
            !logs.rendered().unwrap_or_default().contains("訂單明細"),
            "operational logs must not carry caller schema identifiers"
        );
        assert!(
            error
                .facts()
                .retained_capture_entries(error.client_detail())
                .contains(&("unsupported_column".to_string(), "訂單明細".to_string())),
            "query-caller capture must retain the strict-rejection detail"
        );
    }

    fn backend_admission_config() -> (InstalledTestGpuBackend, NativeExecutionConfig) {
        let backend = InstalledTestGpuBackend::new();
        let source = backend
            .optimizer_config()
            .native_execution_config()
            .query_admission_source()
            .expect("installed backend must provide admission authority");
        let config = NativeExecutionConfig::new(SourceChunking::try_new(512, 1, 3, 1).expect("valid source chunking"))
            .with_query_admission_source(source);
        (backend, config)
    }

    #[cfg(feature = "cugraph")]
    fn edge_schema() -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("src", DataType::Int64, false),
            Field::new("dst", DataType::Int64, false),
            Field::new("weight", DataType::Float64, false),
        ]))
    }

    #[cfg(feature = "cugraph")]
    fn deferred_cugraph_exec(config: &NativeExecutionConfig) -> Arc<dyn ExecutionPlan> {
        let params = CugraphAlgorithmParams::TriangleCountAll(CugraphTriangleCountAllParams);
        let spec = CugraphAlgorithmSpec {
            algorithm: CugraphAlgorithm::TriangleCountAll,
            has_weight: true,
            has_edge_id: false,
            graph_options: CugraphGraphOptions {
                directed: false,
                renumber: true,
                construction_policy: CugraphGraphConstructionPolicy::PythonCugraph,
                ..Default::default()
            },
            output_schema: result_schema_for_params(CugraphAlgorithm::TriangleCountAll, &params),
            params,
        };
        let edges = Arc::new(EmptyExec::new(edge_schema())) as Arc<dyn ExecutionPlan>;
        Arc::new(
            CugraphAlgoExec::try_new(spec, edges, vec![], None, None, config.clone())
                .expect("deferred cuGraph fixture should build"),
        ) as Arc<dyn ExecutionPlan>
    }

    #[cfg(feature = "cugraph")]
    #[test]
    fn planner_admission_aggregates_scopes_from_composed_native_fragments() {
        let (_backend, config) = backend_admission_config();
        let left = AlgeonNativeExec::try_new_producer_for_test(
            "left",
            local_parquet_native_plan("/tmp/algeon-datafusion-planner-left-not-read.parquet")
                .clone_with_gpu_resident_sink(),
        )
        .unwrap();
        let right = AlgeonNativeExec::try_new_producer_for_test(
            "right",
            local_parquet_native_plan("/tmp/algeon-datafusion-planner-right-not-read.parquet")
                .clone_with_gpu_resident_sink(),
        )
        .unwrap();
        let schema = left.schema();
        let mut builder = QueryPlanBuilder::new();
        let left_source =
            builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("left", Arc::clone(&schema))));
        let right_source =
            builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("right", Arc::clone(&schema))));
        let union = builder.add_union(vec![left_source, right_source], Arc::clone(&schema)).unwrap();
        let consumer_plan = builder.finish_with_host_sink_schema(union, schema).unwrap();

        let expected =
            composed_admission_capability_evidence(&consumer_plan, &[Arc::new(left.clone()), Arc::new(right.clone())])
                .expect("composed evidence binds both producer occurrences");
        let composed = AlgeonNativeExec::try_new_composed_for_test(
            consumer_plan,
            vec![Arc::new(left), Arc::new(right)],
            config.clone(),
        )
        .unwrap();

        let (_, evidence) = plan_native_admission(&composed, &config, None).unwrap().unwrap();

        assert_eq!(evidence, expected);
        assert!(evidence.required_capabilities().is_empty());
        assert_eq!(evidence.execution_scopes().len(), 3);
    }

    #[cfg(feature = "cugraph")]
    #[test]
    fn planner_admits_registered_graph_descendant() {
        let (_backend, config) = backend_admission_config();
        let graph = deferred_cugraph_exec(&config);
        let plan = Arc::new(CooperativeExec::new(graph)) as Arc<dyn ExecutionPlan>;
        let plan = bind_final_gpu_function_host_occurrences(plan, false)
            .expect("final-plan binding should assign graph occurrence lineage");

        let (_, evidence) = plan_native_admission(plan.as_ref(), &config, None)
            .expect("registered cuGraph discovery should not fail")
            .expect("the final plan must admit before deferred graph preparation");
        assert_eq!(evidence.execution_manifest().unwrap().occurrences().len(), 1);
    }

    #[test]
    fn final_rule_binds_a_ticket_to_a_plan_selected_by_the_count_probe() {
        let (backend, config) = backend_admission_config();
        let optimizer_config = backend.optimizer_config().clone().with_native_execution_config(config);
        let rule = AlgeonNativePhysicalOptimizerRule::new(optimizer_config);
        let selected_by_count_probe = native_exec_leaf();

        let final_plan = rule.optimize(selected_by_count_probe, &ConfigOptions::default()).unwrap();

        assert!(
            plan_is_query_admission_wrapped(final_plan.as_ref()),
            "the final pass must bind admission even when relational selection already happened"
        );
    }

    fn union_over_empty_with_unsupported_field(name: &str) -> Arc<dyn ExecutionPlan> {
        let schema: SchemaRef = Arc::new(Schema::new(vec![Field::new(
            name,
            DataType::Struct(Fields::from(vec![Arc::new(Field::new("x", DataType::Int64, true))])),
            true,
        )]));
        UnionExec::try_new(vec![Arc::new(EmptyExec::new(Arc::clone(&schema))), Arc::new(EmptyExec::new(schema))])
            .expect("union over empty inputs")
    }

    fn unsupported_column_name(diagnostics: &NativePlanningDiagnostics) -> &str {
        diagnostics
            .report
            .outcomes()
            .iter()
            .find_map(|outcome| match outcome {
                CandidateOutcome::NotSupported { detail, .. } => detail.column.as_ref(),
                CandidateOutcome::Selected { .. } | CandidateOutcome::NotSelectedByCost { .. } => None,
            })
            .expect("unsupported column detail")
            .name
            .as_str()
    }

    /// Plans sharing one rule instance, two under their own invocations and
    /// one without any, each get a NativeRequired error and planning record
    /// that name only their own plan's column.
    #[test]
    fn native_required_errors_and_records_name_only_their_own_plan() {
        let rule = AlgeonNativePhysicalOptimizerRule::new(
            NativeOptimizerConfig::default().with_execution_mode(GpuExecutionMode::NativeRequired),
        );
        let rejected_column = |plan, options: &ConfigOptions| {
            let failure = rule.optimize(plan, options).expect_err("NativeRequired rejects the CPU plan");
            failure
                .find_algeon_error()
                .expect("typed adapter error")
                .client_detail()
                .and_then(|detail| detail.value("unsupported_column"))
                .map(Cow::into_owned)
        };
        let invocation_a = Invocation::detached();
        let mut options_a = ConfigOptions::default();
        options_a.extensions.insert(invocation_a.clone());
        let invocation_b = Invocation::detached();
        let mut options_b = ConfigOptions::default();
        options_b.extensions.insert(invocation_b.clone());

        assert_eq!(
            rejected_column(union_over_empty_with_unsupported_field("a_col"), &options_a).as_deref(),
            Some("a_col")
        );
        assert_eq!(
            rejected_column(union_over_empty_with_unsupported_field("b_col"), &options_b).as_deref(),
            Some("b_col")
        );
        assert_eq!(
            rejected_column(union_over_empty_with_unsupported_field("plain_col"), &ConfigOptions::default()).as_deref(),
            Some("plain_col")
        );

        assert_eq!(
            unsupported_column_name(&invocation_a.planning_diagnostics().expect("invocation A record")),
            "a_col"
        );
        assert_eq!(
            unsupported_column_name(&invocation_b.planning_diagnostics().expect("invocation B record")),
            "b_col"
        );
    }

    /// The limits of a plan lose their order only when every query of the
    /// invocation is known to sort nothing.
    #[test]
    fn limits_keep_their_order_unless_no_query_can_sort() {
        let order_after = |queries: &[bool]| {
            let invocation = Invocation::detached();
            for can_sort in queries {
                invocation.record_query_can_sort(*can_sort);
            }
            invocation.record_result_order(ResultOrder::NotRequired);
            invocation.take_result_order()
        };
        assert_eq!(order_after(&[false, false]), ResultOrder::Unordered);
        assert_eq!(order_after(&[true, false]), ResultOrder::NotRequired);
        assert_eq!(order_after(&[]), ResultOrder::NotRequired);
    }

    /// Footers parsed while planning `SELECT SUM(value)` over a registered
    /// local Parquet file `passes` times on one session built over `runtime_env`.
    /// The count-only probe lowers the source before it declines the aggregate,
    /// and the final rewrite lowers it again.
    async fn footer_parses_planning_sum(runtime_env: Arc<RuntimeEnv>, passes: usize) -> usize {
        use arrow::{array::Int64Array, record_batch::RecordBatch};
        use datafusion::{
            execution::SessionStateBuilder,
            prelude::{ParquetReadOptions, SessionContext},
        };
        use parquet::arrow::ArrowWriter;

        use crate::{native::footer_parses_on_this_thread, session::AlgeonSessionStateBuilderExt};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("values.parquet");
        let schema = Arc::new(Schema::new(vec![Field::new("value", DataType::Int64, false)]));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from_iter_values(0..8))]).unwrap();
        let mut writer = ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let state = SessionStateBuilder::new_with_default_features()
            .with_runtime_env(runtime_env)
            .with_algeon_native(NativeOptimizerConfig::default())
            .build();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_parquet("vals", path.to_str().unwrap(), ParquetReadOptions::default()).await.unwrap();

        let parses_before = footer_parses_on_this_thread();
        for _ in 0..passes {
            let logical = ctx.state().create_logical_plan("SELECT SUM(value) FROM vals").await.unwrap();
            let (plan, _) = plan_with_native_diagnostics(&ctx.state(), &logical).await.unwrap();
            assert!(plan_contains_gpu_execution(plan.as_ref()), "the final rewrite lowers the aggregate");
        }
        footer_parses_on_this_thread() - parses_before
    }

    /// The count-only probe and the final rewrite of one planning pass share
    /// the invocation's footers. A session cache too small to hold the footer
    /// leaves that sharing as the only reuse.
    #[tokio::test]
    async fn one_planning_pass_parses_each_footer_once_across_optimizer_stages() {
        let runtime_env = RuntimeEnvBuilder::new().with_metadata_cache_limit(0).build_arc().unwrap();

        assert_eq!(footer_parses_planning_sum(runtime_env, 1).await, 1);
    }

    /// The footer that DataFusion caches while it infers the schema does not
    /// tell which version of the file it is from. The first planning parses the
    /// footer, and later ones on the same session reuse it.
    #[tokio::test]
    async fn planning_reads_local_footers_from_the_session_cache() {
        assert_eq!(footer_parses_planning_sum(Arc::new(RuntimeEnv::default()), 3).await, 1);
    }
}
