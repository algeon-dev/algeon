//! Graph structure, edge normalization, and structural algorithm contracts.
use std::fmt;

use super::{GraphConstructionOptions, GraphEdgeColumnBindings};

/// Edge-list normalization inserted before raw cuGraph construction.
///
/// The Python-compatible policy leaves one edge per vertex pair and, for an
/// undirected graph, adds the reverse of every edge that is not a self loop.
/// `duplicate_edges` decides what happens to edges that share a pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeNormalizeSpec {
    /// Edge-list columns used by normalization.
    pub edge_columns: GraphEdgeColumnBindings,
    /// Whether the graph is undirected. `(a, b)` and `(b, a)` then name the
    /// same edge, and the output holds both directions of it.
    pub add_reverse: bool,
    /// Rule for edges that share a vertex pair.
    pub duplicate_edges: GraphDuplicateEdges,
    /// Whether the input holds each `(source, destination)` pair at most
    /// once, as proven by the planner. Without reverse edges there is then
    /// no duplicate. With reverse edges, the duplicate rule still runs unless
    /// the source and destination value ranges are disjoint, because only
    /// overlapping ranges let the input hold both directions of an edge.
    pub distinct_edge_pairs: bool,
}

impl EdgeNormalizeSpec {
    /// Build the Python-compatible edge normalization spec.
    pub fn python_cugraph(edge_columns: GraphEdgeColumnBindings, graph_options: &GraphConstructionOptions) -> Self {
        Self {
            edge_columns,
            add_reverse: !graph_options.directed,
            duplicate_edges: graph_options.duplicate_edges,
            distinct_edge_pairs: graph_options.distinct_edge_pairs,
        }
    }
}

/// Rule for edges that share a vertex pair, applied by edge-list
/// normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GraphDuplicateEdges {
    /// Fail when two edges share a vertex pair.
    Error,
    /// Replace the edges with one edge whose weight is their sum. The edge has
    /// no input row to take an id from, so the rule needs a bound weight column
    /// and no bound edge id.
    Sum,
    /// Keep the last edge in input order.
    Last,
}

impl GraphDuplicateEdges {
    /// Every rule, in documentation order.
    pub const ALL: [Self; 3] = [Self::Error, Self::Sum, Self::Last];

    /// Stable lowercase duplicate-edge rule code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Sum => "sum",
            Self::Last => "last",
        }
    }
}

impl fmt::Display for GraphDuplicateEdges {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Degree direction for core-number and k-core computations.
///
/// Mirrors `cugraph::structure::KCoreDegreeType` without depending on the
/// cugraph feature so the native IR can be constructed without the cuGraph
/// feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GraphKCoreDegreeType {
    /// Use incoming edges.
    In,
    /// Use outgoing edges.
    Out,
    #[default]
    /// Use both incoming and outgoing edges.
    InOut,
}

impl GraphKCoreDegreeType {
    /// Stable lowercase degree-type code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::In => "in",
            Self::Out => "out",
            Self::InOut => "in_out",
        }
    }
}

impl fmt::Display for GraphKCoreDegreeType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Zero-argument all-vertex degree computation.
///
/// No algorithm-specific options beyond the shared graph construction options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GraphDegreesAllParams;

/// Zero-argument all-vertex in-degree computation.
///
/// Direction is fixed by the algorithm; shared graph construction options
/// still control directedness, renumbering, and edge normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GraphInDegreesAllParams;

/// Zero-argument all-vertex out-degree computation.
///
/// Direction is fixed by the algorithm; shared graph construction options
/// still control directedness, renumbering, and edge normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GraphOutDegreesAllParams;

/// Zero-argument all-vertex triangle count.
///
/// Output schema is fixed by [`crate::plan::stable_graph_result_schema`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GraphTriangleCountAllParams;

/// Parameters for core-number computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphCoreNumberParams {
    /// Which edge direction to use when computing core numbers.
    pub degree_type: GraphKCoreDegreeType,
}

impl Default for GraphCoreNumberParams {
    fn default() -> Self {
        Self { degree_type: GraphKCoreDegreeType::InOut }
    }
}

/// Parameters for k-core subgraph extraction.
///
/// Mirrors `cugraph::structure::KCoreParams` without the `cugraph` crate's
/// newtype wrappers so the native IR can be constructed without the cuGraph feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphKCoreParams {
    /// K value for the extracted core. Must be >= 1.
    pub k: u32,
    /// Degree direction to use when computing core numbers internally.
    pub degree_type: GraphKCoreDegreeType,
}

impl Default for GraphKCoreParams {
    fn default() -> Self {
        Self { k: 2, degree_type: GraphKCoreDegreeType::InOut }
    }
}

/// Parameters for minimum spanning tree extraction.
///
/// No algorithm-specific options beyond the shared graph construction options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GraphMstParams;
