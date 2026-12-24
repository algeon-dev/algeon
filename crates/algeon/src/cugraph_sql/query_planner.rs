use std::sync::Arc;

use async_trait::async_trait;
use datafusion::{
    catalog::Session,
    common::Result,
    logical_expr::{LogicalPlan, UserDefinedLogicalNode, physical_planning_context::PhysicalPlanningContext},
    physical_plan::ExecutionPlan,
    physical_planner::{ExtensionPlanner, PhysicalPlanner},
};
#[cfg(feature = "cugraph")]
use datafusion::{
    common::DataFusionError,
    execution::SessionState,
    logical_expr::{Expr as DataFusionExpr, LogicalPlanBuilder, SortExpr as DataFusionSortExpr},
    physical_expr::{LexOrdering, create_physical_sort_exprs},
};
#[cfg(feature = "cugraph")]
use query_planning::expr::{Expr as NativeExpr, SortExpr as NativeSortExpr, SortSpec};

#[cfg(not(feature = "cugraph"))]
use super::planning::CugraphFeatureDisabledExec;
#[cfg(feature = "cugraph")]
use super::{
    CugraphAlgoExec,
    exec::{CugraphEdgeOrdering, CugraphPlanOptions},
    planning::{literal_bfs_source_plan, validate_edge_source_schema},
};
use super::{CugraphLogicalNode, GpuIslandHostBoundaryConfig};
use crate::gpu_functions::require_bound_call;
#[cfg(feature = "cugraph")]
use crate::{
    planner::native::InputPlanningSink,
    report::PlanningReport,
    session::{planning_native_execution_config, session_state_with_native_execution_config},
};

#[derive(Debug)]
pub struct CugraphExtensionPlanner {
    host_boundary_config: GpuIslandHostBoundaryConfig,
}

impl CugraphExtensionPlanner {
    pub(crate) fn new(host_boundary_config: GpuIslandHostBoundaryConfig) -> Self {
        Self { host_boundary_config }
    }
}

#[async_trait]
impl ExtensionPlanner for CugraphExtensionPlanner {
    async fn plan_extension(
        &self,
        planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        logical_inputs: &[&LogicalPlan],
        _physical_inputs: &[Arc<dyn ExecutionPlan>],
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        require_bound_call(node)?;
        let Some(node) = node.as_any().downcast_ref::<CugraphLogicalNode>() else {
            return Ok(None);
        };

        #[cfg(not(feature = "cugraph"))]
        {
            let _ = (planner, logical_inputs, session, self.host_boundary_config, planning_ctx);
            let exec = CugraphFeatureDisabledExec::new(node.spec().algorithm, node.output_schema(), None, None)?;
            return Ok(Some(Arc::new(exec) as Arc<dyn ExecutionPlan>));
        }

        #[cfg(feature = "cugraph")]
        {
            let session_state = session.as_any().downcast_ref::<SessionState>().ok_or_else(|| {
                DataFusionError::Plan("cuGraph extension planning requires a DataFusion SessionState".to_string())
            })?;
            let native_execution_config = planning_native_execution_config(session);
            let edge_ordering = plan_edge_ordering(node, logical_inputs[0], session, planning_ctx)?;
            // Each input is planned on its own state because a native input
            // root becomes a GPU-resident producer named for its role. The
            // outcomes of that planning are labelled with the function and the
            // relation, such as `cugraph_pagerank.edges`, and travel with the
            // graph to the report of the query root.
            let function = node.spec().algorithm.function_name();
            let planning_state = |role: &str| {
                let sink = InputPlanningSink::default();
                let state = session_state_with_native_execution_config(
                    session_state,
                    native_execution_config.clone(),
                    format!("{}.{role}", node.gpu_result_input_name()),
                    sink.clone(),
                )
                .unwrap_or_else(|| session_state.clone());
                (state, sink)
            };
            let mut children = Vec::with_capacity(logical_inputs.len());
            let mut input_planning = PlanningReport::new();
            for (index, (input, relation)) in logical_inputs.iter().zip(node.roles()).enumerate() {
                let role = if index == 0 { "edge".to_string() } else { format!("predicate_{index}") };
                let (state, sink) = planning_state(&role);
                // Give the nested planner the sort so it can lower it together
                // with a resident edge scan. The graph exec requires the same
                // order when the outer physical optimizer handles its inputs.
                let ordered_edges;
                let input = if index == 0 && matches!(edge_ordering, Some(CugraphEdgeOrdering::Input(_))) {
                    ordered_edges = LogicalPlanBuilder::from((*input).clone())
                        .sort(node.edge_ordering().iter().cloned())?
                        .build()?;
                    &ordered_edges
                } else {
                    *input
                };
                children.push(planner.create_physical_plan(input, &state).await?);
                let mut report = sink.take();
                report.label_relation_input(&format!("{function}.{}", relation.as_str()));
                input_planning.append(report);
            }
            let edge_source = children.remove(0);
            let vertex_domain = validate_edge_source_schema(node.spec(), &edge_source.schema())?;
            let mut predicate_sources = Vec::with_capacity(children.len() + 1);
            if let Some(source) =
                literal_bfs_source_plan(&planning_state("bfs_source").0, node.spec(), &vertex_domain).await?
            {
                predicate_sources.push(source);
            }
            predicate_sources.extend(children);
            let exec = CugraphAlgoExec::try_new_with_plan_options(
                node.spec().clone(),
                edge_source,
                predicate_sources,
                CugraphPlanOptions::for_sql_call(edge_ordering),
                native_execution_config,
                self.host_boundary_config,
                node.gpu_result_input_name().to_string(),
            )?
            .with_input_planning_report(input_planning);
            Ok(Some(Arc::new(exec) as Arc<dyn ExecutionPlan>))
        }
    }
}

#[cfg(feature = "cugraph")]
fn plan_edge_ordering(
    node: &CugraphLogicalNode,
    edges: &LogicalPlan,
    session: &dyn Session,
    planning_ctx: &PhysicalPlanningContext,
) -> Result<Option<CugraphEdgeOrdering>> {
    if node.edge_ordering().is_empty() {
        return Ok(None);
    }
    let domain = validate_edge_source_schema(node.spec(), edges.schema().inner())?;
    if domain.requires_mapping(node.spec().algorithm) {
        let keys = node.edge_ordering().iter().map(mapped_edge_sort_key).collect::<Result<Vec<_>>>()?;
        return Ok(Some(CugraphEdgeOrdering::Mapped(SortSpec::new(keys))));
    }
    let ordering =
        create_physical_sort_exprs(node.edge_ordering(), edges.schema(), session.execution_props(), planning_ctx)?;
    Ok(LexOrdering::new(ordering).map(CugraphEdgeOrdering::Input))
}

#[cfg(feature = "cugraph")]
fn mapped_edge_sort_key(sort: &DataFusionSortExpr) -> Result<NativeSortExpr> {
    let DataFusionExpr::Column(column) = &sort.expr else {
        return Err(DataFusionError::Internal("cuGraph edge sort key must refer to an input column".to_string()));
    };
    Ok(NativeSortExpr::new(NativeExpr::column(&column.name), !sort.asc, sort.nulls_first))
}
