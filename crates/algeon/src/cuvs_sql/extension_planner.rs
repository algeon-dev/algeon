use std::sync::Arc;

use async_trait::async_trait;
use datafusion::{
    catalog::Session,
    common::Result,
    logical_expr::{LogicalPlan, UserDefinedLogicalNode, physical_planning_context::PhysicalPlanningContext},
    physical_expr::{LexOrdering, create_physical_sort_exprs},
    physical_plan::ExecutionPlan,
    physical_planner::{ExtensionPlanner, PhysicalPlanner},
};
use query_planning::plan::VectorRelationBinding;

use super::{CuvsAlgoExec, CuvsLogicalNode, row_filter::RowFilterRelations};
use crate::{gpu_functions::require_bound_call, session::planning_native_execution_config};

#[derive(Debug)]
/// DataFusion physical extension planner for validated cuVS logical nodes.
///
/// Calls outside this family remain available to other extension planners.
pub struct CuvsExtensionPlanner;

#[async_trait]
impl ExtensionPlanner for CuvsExtensionPlanner {
    async fn plan_extension(
        &self,
        planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
    ) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        require_bound_call(node)?;
        let Some(node) = node.as_any().downcast_ref::<CuvsLogicalNode>() else {
            return Ok(None);
        };
        let native_execution_config = planning_native_execution_config(session);
        let input_orderings = node
            .input_orderings()
            .iter()
            .zip(logical_inputs)
            .map(|(ordering, input)| {
                create_physical_sort_exprs(ordering, input.schema(), session.execution_props(), planning_ctx)
                    .map(LexOrdering::new)
            })
            .collect::<Result<Vec<_>>>()?;
        let row_filter = match node.validated_options().params().index_dataset() {
            // An ordered dataset numbers its rows in that order instead of file order.
            Some(VectorRelationBinding { input, .. }) if input_orderings[*input].is_some() => None,
            Some(VectorRelationBinding { input, .. }) => {
                RowFilterRelations::plan(planner, logical_inputs[*input], session).await?
            },
            None => None,
        };
        CuvsAlgoExec::try_new(node, physical_inputs.to_vec(), row_filter, input_orderings, native_execution_config)
            .map(|exec| Some(Arc::new(exec) as Arc<dyn ExecutionPlan>))
    }
}
