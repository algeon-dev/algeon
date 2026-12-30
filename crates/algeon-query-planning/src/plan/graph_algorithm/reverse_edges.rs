//! Proof that an edge plan holds the reverse of every edge.

use super::{NodeId, PlanNode, QueryPlan, SchemaRef};
use crate::{
    expr::Expr,
    optimizer::predicate_columns,
    plan::{
        nodes::ProjectionNode,
        rowset_fingerprint::{push_rowset, push_source_column, push_token},
        uniqueness::value_source_column,
    },
    source::SourceNode,
};

/// Returns whether every `(source, destination)` pair in the output of an
/// edge-producing plan has its reverse in the same output.
///
/// The proof needs a union of two branches that read the same rows of one
/// source and swap its two endpoint columns. Above the union it follows
/// operators that keep the set of endpoint pairs: projections of the endpoint
/// values, sorts, and aggregates that group by both endpoints. Any other shape
/// returns `false`. The proof says nothing about the other columns, which can
/// differ between an edge and its reverse.
pub fn edge_plan_has_reverse_edges(plan: &QueryPlan, source_column: &str, destination_column: &str) -> bool {
    let root = plan.root_id();
    let Some(schema) = plan.node(root).map(|node| node.output_schema()) else {
        return false;
    };
    let (Some(source), Some(destination)) =
        (unique_field_index(schema, source_column), unique_field_index(schema, destination_column))
    else {
        return false;
    };
    node_has_reverse_edges(plan, root, [source, destination])
}

/// `endpoints` are output column positions of `node_id`.
fn node_has_reverse_edges(plan: &QueryPlan, node_id: NodeId, endpoints: [usize; 2]) -> bool {
    let Some(node) = plan.node(node_id) else {
        return false;
    };
    match &node.kind {
        PlanNode::Projection(projection) => projection_input_endpoints(plan, projection, endpoints)
            .is_some_and(|endpoints| node_has_reverse_edges(plan, projection.input, endpoints)),
        PlanNode::Sort(sort) => node_has_reverse_edges(plan, sort.input, endpoints),
        // Every group holds at least one row with its endpoint values, and
        // every row is in a group.
        PlanNode::Aggregate(aggregate) if aggregate.spec.grouping_sets.is_none() => {
            let expressions = endpoints.map(|index| aggregate.spec.group_exprs.get(index));
            input_endpoints(plan, aggregate.input, expressions)
                .is_some_and(|endpoints| node_has_reverse_edges(plan, aggregate.input, endpoints))
        },
        PlanNode::Union(union) => {
            let [left, right] = union.inputs.as_slice() else {
                return false;
            };
            match (edge_rowset(plan, *left, endpoints), edge_rowset(plan, *right, endpoints)) {
                (Some(left), Some(right)) => left.is_reverse_of(&right),
                _ => false,
            }
        },
        PlanNode::Source(_)
        | PlanNode::Filter(_)
        | PlanNode::Aggregate(_)
        | PlanNode::Window(_)
        | PlanNode::Limit(_)
        | PlanNode::Join(_)
        | PlanNode::Unnest(_)
        | PlanNode::EdgeNormalize(_)
        | PlanNode::GraphAlgorithm(_)
        | PlanNode::VectorAlgorithm(_)
        | PlanNode::MlAlgorithm(_) => false,
    }
}

/// The rows one union branch reads and the source columns of its endpoints.
struct EdgeRowset {
    rows: String,
    endpoints: [String; 2],
}

impl EdgeRowset {
    fn is_reverse_of(&self, other: &Self) -> bool {
        let [source, destination] = &other.endpoints;
        self.rows == other.rows && self.endpoints[0] == *destination && self.endpoints[1] == *source
    }
}

fn edge_rowset(plan: &QueryPlan, node_id: NodeId, endpoints: [usize; 2]) -> Option<EdgeRowset> {
    match &plan.node(node_id)?.kind {
        PlanNode::Projection(projection) => {
            let endpoints = projection_input_endpoints(plan, projection, endpoints)?;
            edge_rowset(plan, projection.input, endpoints)
        },
        PlanNode::Source(_) => source_edge_rowset(plan, node_id, None, endpoints),
        // Source predicate placement leaves the row predicate of a source in
        // a filter directly above it.
        PlanNode::Filter(filter) => source_edge_rowset(plan, filter.input, Some(&filter.predicate), endpoints),
        _ => None,
    }
}

fn source_edge_rowset(
    plan: &QueryPlan,
    node_id: NodeId,
    predicate: Option<&Expr>,
    endpoints: [usize; 2],
) -> Option<EdgeRowset> {
    let node = plan.node(node_id)?;
    let PlanNode::Source(source) = &node.kind else {
        return None;
    };
    let mut rows = String::new();
    if let Some(predicate) = predicate {
        push_token(&mut rows, "predicate", format!("{predicate:?}"));
    }
    let endpoints = match source.as_ref() {
        // Two scans with the same limit can keep different rows.
        SourceNode::LocalParquet(source) if source.scan_limit.is_none() => {
            push_rowset(&mut rows, source);
            // Two tables can give one column name to different file columns.
            for column in predicate.into_iter().chain(&source.reader_predicate).flat_map(predicate_columns) {
                push_source_column(&mut rows, "predicate", source, &column)?;
            }
            let schema = node.output_schema();
            let endpoint = |index: usize| {
                let mut endpoint = String::new();
                push_source_column(&mut endpoint, "endpoint", source, schema.fields().get(index)?.name())?;
                Some(endpoint)
            };
            [endpoint(endpoints[0])?, endpoint(endpoints[1])?]
        },
        // The plan builder keeps one node for equal sources, so two scans of
        // one in-memory table are the same node.
        SourceNode::LiteralBatch(_) => {
            push_token(&mut rows, "node", node_id);
            endpoints.map(|index| index.to_string())
        },
        SourceNode::LocalParquet(_) | SourceNode::GpuResident(_) => return None,
    };
    Some(EdgeRowset { rows, endpoints })
}

fn projection_input_endpoints(
    plan: &QueryPlan,
    projection: &ProjectionNode,
    endpoints: [usize; 2],
) -> Option<[usize; 2]> {
    let expressions = endpoints.map(|index| projection.outputs.get(index).map(|output| &output.expr));
    input_endpoints(plan, projection.input, expressions)
}

/// Positions in `input` of the columns whose values `expressions` keep.
fn input_endpoints(plan: &QueryPlan, input: NodeId, expressions: [Option<&Expr>; 2]) -> Option<[usize; 2]> {
    let schema = plan.node(input)?.output_schema();
    let position = |expr: Option<&Expr>| unique_field_index(schema, value_source_column(expr?, Some(schema))?);
    Some([position(expressions[0])?, position(expressions[1])?])
}

fn unique_field_index(schema: &SchemaRef, name: &str) -> Option<usize> {
    let mut positions = schema.fields().iter().enumerate().filter(|(_, field)| field.name() == name);
    let (position, _) = positions.next()?;
    positions.next().is_none().then_some(position)
}
