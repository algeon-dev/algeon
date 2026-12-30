use query_planning::{
    error::Result,
    pipeline::{PipelineTask, ResidentResourceId},
    plan::{GraphAlgorithm, GraphAlgorithmSpec, GraphWeightDomain, NodeId, PlanNode, QueryPlan},
};

use super::{CompiledGpuResource, CompiledGpuTaskExecutor, CompiledPipelineState};
use crate::exec::bounded::{
    compiled::{
        helpers::{attach_function_name, invalid, plan_node, single_input_resource, single_output_resource},
        resource::CompiledGpuResourcePayload,
    },
    execute_bounded_edge_normalize_from_input,
};

impl CompiledGpuTaskExecutor<'_> {
    pub(super) fn execute_edge_normalize_task(
        &mut self,
        task: &PipelineTask,
        state: &mut CompiledPipelineState<CompiledGpuResource>,
    ) -> Result<Vec<(ResidentResourceId, CompiledGpuResource)>> {
        let node_id = plan_node(task)?;
        let output = single_output_resource(task)?;
        let Some(node) = self.plan.node(node_id) else {
            return Err(invalid("compiled edge normalize task references a missing plan node")
                .with_fact("compiled_task_id", task.id())
                .with_fact("plan_node_id", node_id));
        };
        let PlanNode::EdgeNormalize(edge_normalize) = &node.kind else {
            return Err(invalid("compiled edge normalize task does not reference an edge normalize node")
                .with_fact("compiled_task_id", task.id())
                .with_fact("plan_node_id", node_id));
        };
        let input = single_input_resource(task)?;
        let payload = state.consume_task_input_resource(task, input)?;
        let CompiledGpuResourcePayload::ResidentFrame { frame, .. } = payload.payload else {
            return Err(invalid("compiled edge normalize task requires a resident frame input")
                .with_fact("compiled_task_id", task.id())
                .with_fact("plan_node_id", node_id));
        };
        let weight_reader = weight_reader(self.plan, node_id);
        let frame = execute_bounded_edge_normalize_from_input(
            &mut self.execution,
            node_id,
            edge_normalize,
            weight_reader,
            *frame,
        )
        .map_err(|error| {
            let algorithm = self.plan.nodes().iter().find_map(|node| match &node.kind {
                PlanNode::GraphAlgorithm(graph) if graph.edge_input() == node_id => Some(graph.spec.algorithm),
                _ => None,
            });
            match algorithm {
                Some(algorithm) => attach_function_name(error, "cugraph", algorithm.definition().name),
                None => error,
            }
        })?;
        Ok(vec![(output, CompiledGpuResource::new(frame))])
    }
}

/// The graph algorithm in `plan` that takes the edges of `edges` and whose
/// result depends on their weights.
fn weight_reader(plan: &QueryPlan, edges: NodeId) -> Option<&GraphAlgorithmSpec> {
    plan.nodes().iter().find_map(|node| match &node.kind {
        PlanNode::GraphAlgorithm(graph) if graph.edge_input() == edges => {
            let spec = &graph.spec;
            // A minimum spanning tree accepts every weight and compares them.
            let reads = spec.algorithm == GraphAlgorithm::MinimumSpanningTree
                || spec.algorithm.definition().weight_domain(&spec.params) != GraphWeightDomain::Any;
            reads.then_some(spec)
        },
        _ => None,
    })
}
