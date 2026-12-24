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

use super::{
    CuvsAlgoExec, CuvsLogicalNode,
    exec::DatasetSelection,
    row_filter::{DatasetColumnRelations, RowFilterRelations, has_predicate},
};
use crate::{
    gpu_functions::require_bound_call,
    session::{can_use_resident_indexes, planning_native_execution_config},
};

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
        let dataset = node.validated_options().params().index_dataset().map(|dataset| dataset.input);
        let filtered = dataset.is_some_and(|input| has_predicate(logical_inputs[input]));
        let can_use_indexes = can_use_resident_indexes(session);
        // An index of the whole table needs a cache, and its derived relations
        // read every file of the table. An ordered dataset numbers its rows in
        // that order instead of file order.
        let row_filter = match dataset {
            Some(input) if filtered && input_orderings[input].is_none() && can_use_indexes => {
                RowFilterRelations::plan(planner, logical_inputs[input], session).await?
            },
            _ => None,
        };
        let passthrough = node.validated_options().dataset_passthrough();
        let columns = match dataset {
            Some(input)
                if passthrough.clone().next().is_some() && input_orderings[input].is_none() && can_use_indexes =>
            {
                DatasetColumnRelations::plan(planner, logical_inputs[input], passthrough, row_filter.is_some(), session)
                    .await?
            },
            _ => DatasetColumnRelations::default(),
        };
        CuvsAlgoExec::try_new(
            node,
            physical_inputs.to_vec(),
            DatasetSelection { filtered, can_use_indexes, row_filter, columns },
            input_orderings,
            native_execution_config,
        )
        .map(|exec| Some(Arc::new(exec) as Arc<dyn ExecutionPlan>))
    }
}
