//! Source predicate placement: the native filter operator evaluates a local
//! Parquet source's static row predicate.
//!
//! Lowering and the rules of the pass table keep a source's static row
//! selection as its reader predicate, which is where every rule reads it. This
//! stage runs after the table, before shared-resident extraction, and moves
//! each such predicate into a `Filter` directly above its source. The source
//! then reads the row groups planning selected without a reader predicate, and
//! every consumer of the source reads the filter. When the source did not emit
//! a column only the predicate reads, it emits that column and a projection
//! above the filter restores the source's former output. When the source's
//! only consumer is a filter that holds every conjunct of the predicate, that
//! filter evaluates it and the stage adds none. A source keeps a predicate
//! that the reader has to evaluate, and an equality that the reader can look
//! up in Bloom filters
//! ([`LocalParquetSource::reader_predicate_runs_in_reader`]).
//!
//! The rewrite keeps dynamic-filter routes and advisory bindings on their
//! nodes: a route into a placed source still targets the source, and a route
//! whose producer builds from it reads the node that now stands in its place
//! (`RewrittenNodes::placed_source_predicates`).

use std::{collections::BTreeMap, sync::Arc};

use super::{
    NativeOptimizerChange, consumers_by_node, local_parquet_source_reuse::reader_predicate_as_filter_predicate, rewrite,
};
use crate::{
    error::Result,
    expr::Expr,
    plan::{
        FilterNode, NodeId, PlanFacts, PlanNode, ProjectionNode, ProjectionOutput, QueryNode, QueryPlan, RewrittenNodes,
    },
    source::{LocalParquetSource, SourceNode},
};

/// Configuration for source predicate placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourcePredicatePlacementOptions {
    /// Whether the stage moves reader predicates into filters. Without it,
    /// the cuDF reader evaluates each source's reader predicate.
    pub enabled: bool,
}

impl SourcePredicatePlacementOptions {
    /// Returns options with the stage disabled.
    pub fn disabled() -> Self {
        Self { enabled: false }
    }
}

impl Default for SourcePredicatePlacementOptions {
    fn default() -> Self {
        Self { enabled: true }
    }
}

/// Moves every placeable reader predicate of `plan` into a filter above its
/// source. Returns the plan unchanged when the stage is disabled or no source
/// has one.
pub(crate) fn place_source_reader_predicates(
    plan: QueryPlan,
    options: &SourcePredicatePlacementOptions,
) -> Result<(QueryPlan, NativeOptimizerChange)> {
    if !options.enabled || !plan.nodes().iter().any(|node| placeable_source(node).is_some()) {
        return Ok((plan, NativeOptimizerChange::Unchanged));
    }
    let consumers = consumers_by_node(&plan);
    let mut nodes = Vec::with_capacity(plan.node_count());
    let mut readers = BTreeMap::new();
    let mut sources = BTreeMap::new();
    for node in plan.nodes() {
        if let Some(source) = placeable_source(node) {
            let mut source = source.clone();
            let predicate = source.take_reader_predicate_for_filter().expect("a placeable source has a predicate");
            let consumer_filter = match consumers.get(&node.id).map_or(&[][..], Vec::as_slice) {
                [consumer] => match &plan.node(*consumer).map(|consumer| &consumer.kind) {
                    Some(PlanNode::Filter(filter)) => Some(filter),
                    _ => None,
                },
                _ => None,
            };
            let (source_id, reader_id) = push_placed_source(&mut nodes, node, source, predicate, consumer_filter);
            sources.insert(node.id, source_id);
            readers.insert(node.id, reader_id);
            continue;
        }
        let kind = rewrite::clone_plan_node_with_inputs(&node.kind, |input| readers[&input]);
        let id = push_node(&mut nodes, kind, node.facts.clone());
        readers.insert(node.id, id);
    }
    let root = readers[&plan.root_id()];
    let placed = plan.rewrite(RewrittenNodes::placed_source_predicates(nodes, root, readers, sources))?;
    Ok((placed, NativeOptimizerChange::Changed))
}

fn placeable_source(node: &QueryNode) -> Option<&LocalParquetSource> {
    let PlanNode::Source(source) = &node.kind else {
        return None;
    };
    let SourceNode::LocalParquet(source) = source.as_ref() else {
        return None;
    };
    (source.reader_predicate.is_some() && !source.reader_predicate_runs_in_reader()).then_some(source)
}

/// Pushes the source without its predicate, the filter that evaluates it and,
/// when the source now emits more columns, the projection back to the
/// source's former output. Returns the source's id and the id its consumers
/// read.
///
/// No filter is pushed when `consumer_filter`, the source's only consumer,
/// already holds every conjunct of the predicate, as it does when the reader
/// could evaluate only some conjuncts of the frontend's filter: that filter
/// evaluates the predicate for each row the source emits.
fn push_placed_source(
    nodes: &mut Vec<QueryNode>,
    old: &QueryNode,
    source: LocalParquetSource,
    predicate: Expr,
    consumer_filter: Option<&FilterNode>,
) -> (NodeId, NodeId) {
    let output_schema = Arc::clone(source.output_schema());
    // A filter keeps the order of the rows it reads.
    let facts =
        PlanFacts { output_schema: Arc::clone(&output_schema), output_ordering: old.facts.output_ordering.clone() };
    let source_id = push_node(nodes, PlanNode::Source(Box::new(SourceNode::LocalParquet(source))), facts.clone());
    let predicate = reader_predicate_as_filter_predicate(predicate);
    if &output_schema == old.output_schema()
        && let Some(consumer_filter) = consumer_filter
    {
        let held = consumer_filter
            .predicate
            .conjuncts()
            .into_iter()
            .map(|conjunct| reader_predicate_as_filter_predicate(conjunct.clone()))
            .collect::<Vec<_>>();
        if predicate.conjuncts().into_iter().all(|conjunct| held.contains(conjunct)) {
            return (source_id, source_id);
        }
    }
    let filter = FilterNode { input: source_id, predicate };
    let mut reader_id = push_node(nodes, PlanNode::Filter(filter), facts);
    if &output_schema != old.output_schema() {
        let outputs = old
            .output_schema()
            .fields()
            .iter()
            .map(|field| ProjectionOutput::new(Expr::column(field.name().clone()), field.as_ref().clone()))
            .collect::<Vec<_>>();
        reader_id = push_node(nodes, PlanNode::Projection(ProjectionNode::new(reader_id, outputs)), old.facts.clone());
    }
    (source_id, reader_id)
}

fn push_node(nodes: &mut Vec<QueryNode>, kind: PlanNode, facts: PlanFacts) -> NodeId {
    let id = NodeId(nodes.len());
    nodes.push(QueryNode { id, kind, facts });
    id
}
