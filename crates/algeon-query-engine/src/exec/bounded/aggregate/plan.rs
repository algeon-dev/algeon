use super::{LimitNode, NodeId, ProjectionNode, SortNode};

/// A stage applied to the aggregate's output rows. Only projections are supported.
#[derive(Clone, Copy)]
pub(in crate::exec::bounded) enum BoundedUnaryStage<'a> {
    Projection { node: &'a ProjectionNode },
}

/// A single-consumer aggregate output path whose compiled sort contract
/// permits partition-local pruning before the global top-k task.
pub(in crate::exec::bounded) struct SourceAggregateTopK<'a> {
    pub(in crate::exec::bounded) post_aggregate_stages: Vec<BoundedUnaryStage<'a>>,
    pub(in crate::exec::bounded) sort: &'a SortNode,
    pub(in crate::exec::bounded) limit: (NodeId, &'a LimitNode),
}
