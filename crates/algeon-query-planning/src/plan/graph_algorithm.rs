//! Native graph algorithm IR.
//!
//! This module defines stable graph algorithm names, graph construction
//! options, edge-list normalization, parameter defaults, and result schemas.
//! The IR can be built without the optional cuGraph feature; execution support
//! is selected later by the adapter/runtime.
use std::sync::Arc;

use arrow::datatypes::DataType as ArrowDataType;

use super::{Field, NodeId, PlanNode, QueryPlan, Schema, SchemaRef};

mod centrality;
mod community;
mod definition;
mod layout;
mod residency;
mod reverse_edges;
mod similarity;
mod structure;
mod traversal;

pub use centrality::{
    DEFAULT_BETWEENNESS_EXACT_VERTEX_THRESHOLD, GraphBetweennessCentralityParams, GraphBetweennessSeeds,
    GraphEdgeBetweennessCentralityParams, GraphEigenvectorCentralityParams, GraphHitsParams, GraphKatzCentralityParams,
    GraphPageRankParams, GraphPageRankPersonalizationInput, GraphPersonalizedPageRankParams,
};
pub use community::{
    GraphEcgParams, GraphLeidenParams, GraphLouvainParams, GraphSccParams, GraphSpectralClusteringParams,
    GraphWccParams,
};
pub use definition::{
    EmptyGraphEdgeInputAction, EmptyGraphInputPolicy, EmptyGraphSideInputPolicy, GRAPH_OPERATION_REGISTRY,
    GraphAlgorithm, GraphConstructionOptions, GraphConstructionPolicy, GraphEdgeColumnBindings,
    GraphOperationDefinition, GraphOutputSchemaKind, GraphSourceVertexRequirement, GraphVertexIdTypeSupport,
    GraphWeightDomain, GraphWeightPolicy, graph_unreachable_vertex_sentinel,
};
pub use layout::{
    GraphForceAtlas2InitialPositionsInput, GraphForceAtlas2Params, GraphForceAtlas2VertexAttributesInput,
    GraphLayoutRequirement,
};
pub use residency::{
    GraphResidencyDescriptor, GraphResidencyOrientation, GraphResidencyPlanAnalysis,
    GraphSourceFingerprintBypassReason, ResidentGraphKey, edge_plan_has_simple_directed_edge_topology,
    graph_residency_descriptor_for_edge_plan, graph_residency_descriptor_for_local_parquet_source,
};
pub use reverse_edges::edge_plan_has_reverse_edges;
pub use similarity::{GraphSimilarityParams, GraphVertexPairInput};
pub use structure::{
    EdgeNormalizeSpec, GraphCoreNumberParams, GraphDegreesAllParams, GraphDuplicateEdges, GraphInDegreesAllParams,
    GraphKCoreDegreeType, GraphKCoreParams, GraphMstParams, GraphOutDegreesAllParams, GraphTriangleCountAllParams,
};
pub use traversal::{
    GraphBfsEndpointPolicy, GraphBfsParams, GraphBfsPathOutput, GraphBfsPredicateInputs, GraphEdgePredicateInput,
    GraphPredicateInput, GraphSsspParams, GraphSsspSource,
};

/// Algorithm-specific parameters.
#[derive(Debug, Clone, PartialEq)]
pub enum GraphAlgorithmParams {
    /// PageRank damping, convergence tolerance, and iteration cap.
    PageRank(GraphPageRankParams),
    /// PageRank solver options with a relation-backed personalization vector.
    PersonalizedPageRank(GraphPersonalizedPageRankParams),
    /// Breadth-first traversal source, depth bound, predicates, and optional path output.
    Bfs(Box<GraphBfsParams>),
    /// Louvain modularity optimization controls.
    Louvain(GraphLouvainParams),
    /// Power-iteration tolerance and cap for vertex eigenvector scores.
    EigenvectorCentrality(GraphEigenvectorCentralityParams),
    /// Attenuation, constant contribution, and convergence controls for Katz scores.
    KatzCentrality(GraphKatzCentralityParams),
    /// Convergence controls and optional normalization for hub and authority scores.
    Hits(GraphHitsParams),
    /// Vertex betweenness seed selection, normalization, and endpoint inclusion.
    BetweennessCentrality(GraphBetweennessCentralityParams),
    /// Edge betweenness seed selection and normalization.
    EdgeBetweennessCentrality(GraphEdgeBetweennessCentralityParams),
    /// Single-source weighted shortest-path source and optional distance cutoff.
    Sssp(GraphSsspParams),
    /// Request both incoming and outgoing degree counts for every vertex.
    DegreesAll(GraphDegreesAllParams),
    /// Request incoming degree counts for every vertex.
    InDegreesAll(GraphInDegreesAllParams),
    /// Request outgoing degree counts for every vertex.
    OutDegreesAll(GraphOutDegreesAllParams),
    /// Label vertices connected when edge direction is ignored.
    WeaklyConnectedComponents(GraphWccParams),
    /// Label vertices mutually reachable along directed edges.
    StronglyConnectedComponents(GraphSccParams),
    /// Count triangles incident to every vertex.
    TriangleCountAll(GraphTriangleCountAllParams),
    /// Select the degree convention used to compute vertex core numbers.
    CoreNumber(GraphCoreNumberParams),
    /// Select the minimum core degree and degree convention for the returned edge list.
    KCore(GraphKCoreParams),
    /// Request a minimum-weight spanning edge list without additional solver options.
    MinimumSpanningTree(GraphMstParams),
    /// Leiden community resolution, iteration bound, and random seed.
    Leiden(GraphLeidenParams),
    /// Ensemble clustering weights, ensemble size, modularity controls, and random seed.
    Ecg(GraphEcgParams),
    /// Spectral clustering count, eigensolver tolerance, and random seed.
    SpectralModularityMaximization(GraphSpectralClusteringParams),
    /// ForceAtlas2 iteration controls and optional per-vertex attributes and initial positions.
    ForceAtlas2(GraphForceAtlas2Params),
    /// Explicit vertex-pair relation shared by Jaccard, Sorensen, overlap, and cosine metrics.
    Similarity(GraphSimilarityParams),
}

impl GraphAlgorithmParams {
    /// Whether this payload is valid for an algorithm variant.
    ///
    /// Similarity deliberately has one shared payload for four metric
    /// identities. The metric stays in [`GraphAlgorithm`] so the pair side
    /// input and its validation cannot drift across copied parameter variants.
    pub const fn supports_algorithm(&self, algorithm: GraphAlgorithm) -> bool {
        match self {
            Self::PageRank(_) => matches!(algorithm, GraphAlgorithm::PageRank),
            Self::PersonalizedPageRank(_) => matches!(algorithm, GraphAlgorithm::PersonalizedPageRank),
            Self::Bfs(_) => matches!(algorithm, GraphAlgorithm::Bfs),
            Self::Louvain(_) => matches!(algorithm, GraphAlgorithm::Louvain),
            Self::EigenvectorCentrality(_) => matches!(algorithm, GraphAlgorithm::EigenvectorCentrality),
            Self::KatzCentrality(_) => matches!(algorithm, GraphAlgorithm::KatzCentrality),
            Self::Hits(_) => matches!(algorithm, GraphAlgorithm::Hits),
            Self::BetweennessCentrality(_) => matches!(algorithm, GraphAlgorithm::BetweennessCentrality),
            Self::EdgeBetweennessCentrality(_) => matches!(algorithm, GraphAlgorithm::EdgeBetweennessCentrality),
            Self::Sssp(_) => matches!(algorithm, GraphAlgorithm::Sssp),
            Self::DegreesAll(_) => matches!(algorithm, GraphAlgorithm::DegreesAll),
            Self::InDegreesAll(_) => matches!(algorithm, GraphAlgorithm::InDegreesAll),
            Self::OutDegreesAll(_) => matches!(algorithm, GraphAlgorithm::OutDegreesAll),
            Self::WeaklyConnectedComponents(_) => matches!(algorithm, GraphAlgorithm::WeaklyConnectedComponents),
            Self::StronglyConnectedComponents(_) => matches!(algorithm, GraphAlgorithm::StronglyConnectedComponents),
            Self::TriangleCountAll(_) => matches!(algorithm, GraphAlgorithm::TriangleCountAll),
            Self::CoreNumber(_) => matches!(algorithm, GraphAlgorithm::CoreNumber),
            Self::KCore(_) => matches!(algorithm, GraphAlgorithm::KCore),
            Self::MinimumSpanningTree(_) => matches!(algorithm, GraphAlgorithm::MinimumSpanningTree),
            Self::Leiden(_) => matches!(algorithm, GraphAlgorithm::Leiden),
            Self::Ecg(_) => matches!(algorithm, GraphAlgorithm::Ecg),
            Self::SpectralModularityMaximization(_) => {
                matches!(algorithm, GraphAlgorithm::SpectralModularityMaximization)
            },
            Self::ForceAtlas2(_) => matches!(algorithm, GraphAlgorithm::ForceAtlas2),
            Self::Similarity(_) => algorithm.is_similarity(),
        }
    }

    /// Visits every relation-backed side-input ordinal in stable execution order.
    pub fn side_input_ordinals(&self) -> Box<dyn Iterator<Item = usize> + '_> {
        match self {
            Self::Bfs(params) => Box::new(params.side_input_ordinals()),
            Self::PersonalizedPageRank(params) => Box::new(params.side_input_ordinals()),
            Self::Similarity(params) => Box::new(params.side_input_ordinals()),
            Self::Sssp(params) => Box::new(params.side_input_ordinals()),
            Self::BetweennessCentrality(params) => Box::new(params.side_input_ordinals()),
            Self::EdgeBetweennessCentrality(params) => Box::new(params.side_input_ordinals()),
            Self::ForceAtlas2(params) => Box::new(params.side_input_ordinals()),
            _ => Box::new(std::iter::empty()),
        }
    }

    /// Side-input columns that execution reads in the graph's vertex dtype,
    /// as `(side-input ordinal, column)`: vertex ids, and the BFS edge ids
    /// compared with the edge-id column, which shares that dtype.
    pub fn vertex_dtype_side_input_columns(&self) -> Vec<(usize, &str)> {
        fn predicate(input: &GraphPredicateInput) -> (usize, &str) {
            (input.input, input.column.as_str())
        }
        match self {
            Self::Bfs(params) => {
                let predicates = &params.predicates;
                let mut columns = [
                    &params.source_vertices,
                    &predicates.include_vertices,
                    &predicates.exclude_vertices,
                    &predicates.target_vertices,
                    &predicates.include_edge_ids,
                ]
                .into_iter()
                .flatten()
                .map(predicate)
                .collect::<Vec<_>>();
                if let Some(edges) = &predicates.include_edges {
                    columns.push((edges.input, edges.source.as_str()));
                    columns.push((edges.input, edges.destination.as_str()));
                    columns.extend(edges.edge_id.as_deref().map(|edge_id| (edges.input, edge_id)));
                }
                columns
            },
            Self::PersonalizedPageRank(params) => {
                vec![(params.personalization.input, params.personalization.vertex.as_str())]
            },
            Self::Similarity(params) => vec![
                (params.vertex_pairs.input, params.vertex_pairs.first_column.as_str()),
                (params.vertex_pairs.input, params.vertex_pairs.second_column.as_str()),
            ],
            Self::Sssp(GraphSsspParams { source_vertex: GraphSsspSource::Input(input), .. }) => vec![predicate(input)],
            Self::BetweennessCentrality(GraphBetweennessCentralityParams {
                seeds: Some(GraphBetweennessSeeds::Input { input, .. }),
                ..
            })
            | Self::EdgeBetweennessCentrality(GraphEdgeBetweennessCentralityParams {
                seeds: Some(GraphBetweennessSeeds::Input { input, .. }),
                ..
            }) => vec![predicate(input)],
            Self::ForceAtlas2(params) => params
                .vertex_attributes
                .iter()
                .map(|input| (input.input, input.vertex.as_str()))
                .chain(params.initial_positions.iter().map(|input| (input.input, input.vertex.as_str())))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Vertex ids written as literals in the parameters, which execution
    /// converts to the graph's vertex dtype.
    pub fn vertex_id_literals(&self) -> Vec<i64> {
        match self {
            // The scalar source is converted even when a source-vertices
            // relation supplies the traversal sources.
            Self::Bfs(params) => vec![params.source_vertex],
            Self::Sssp(GraphSsspParams { source_vertex: GraphSsspSource::I64(vertex), .. }) => vec![*vertex],
            Self::BetweennessCentrality(GraphBetweennessCentralityParams {
                seeds: Some(GraphBetweennessSeeds::I64(seeds)),
                ..
            })
            | Self::EdgeBetweennessCentrality(GraphEdgeBetweennessCentralityParams {
                seeds: Some(GraphBetweennessSeeds::I64(seeds)),
                ..
            }) => seeds.clone(),
            _ => Vec::new(),
        }
    }
}

/// Native graph algorithm specification.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphAlgorithmSpec {
    /// Algorithm to execute.
    pub algorithm: GraphAlgorithm,
    /// Edge-list column bindings.
    pub edge_columns: GraphEdgeColumnBindings,
    /// Shared graph construction options.
    pub graph_options: GraphConstructionOptions,
    /// Whether this graph algorithm consumes an explicit edge-normalize node
    /// inserted from Python-compatible construction semantics.
    pub edge_normalize_inserted: bool,
    /// Algorithm-specific parameter payload.
    pub params: GraphAlgorithmParams,
    /// Stable output schema expected from execution.
    pub output_schema: SchemaRef,
}

impl GraphAlgorithmSpec {
    /// Create a graph algorithm spec with an explicit output schema.
    ///
    /// # Panics
    ///
    /// Panics when `params` does not support `algorithm`.
    pub fn new(
        algorithm: GraphAlgorithm,
        edge_columns: GraphEdgeColumnBindings,
        graph_options: GraphConstructionOptions,
        params: GraphAlgorithmParams,
        output_schema: SchemaRef,
    ) -> Self {
        assert!(params.supports_algorithm(algorithm), "graph algorithm and parameter variant must match");
        Self { algorithm, edge_columns, graph_options, edge_normalize_inserted: false, params, output_schema }
    }

    /// Sets whether this spec consumes an explicit edge-normalize input.
    pub fn with_edge_normalize_inserted(mut self, inserted: bool) -> Self {
        self.edge_normalize_inserted = inserted;
        self
    }

    /// Create a graph algorithm spec using this crate's stable result schema.
    ///
    /// # Panics
    ///
    /// Panics when `params` does not support `algorithm`.
    pub fn with_stable_schema(
        algorithm: GraphAlgorithm,
        edge_columns: GraphEdgeColumnBindings,
        graph_options: GraphConstructionOptions,
        params: GraphAlgorithmParams,
    ) -> Self {
        let output_schema = algorithm.definition().result_schema_for_params(&params);
        Self::new(algorithm, edge_columns, graph_options, params, output_schema)
    }

    /// This spec with the result columns that hold vertex ids retyped to
    /// `vertex_type`. Other result columns keep their type.
    pub fn with_output_vertex_type(&self, vertex_type: &ArrowDataType) -> Self {
        let vertex_columns = self.algorithm.definition().vertex_output_columns();
        let fields = self
            .output_schema
            .fields()
            .iter()
            .map(|field| {
                if vertex_columns.contains(&field.name().as_str()) {
                    Arc::new(field.as_ref().clone().with_data_type(vertex_type.clone()))
                } else {
                    Arc::clone(field)
                }
            })
            .collect::<Vec<_>>();
        let output_schema = Arc::new(Schema::new_with_metadata(fields, self.output_schema.metadata().clone()));
        Self { output_schema, ..self.clone() }
    }

    /// Unique key emitted by this exact algorithm parameterization, when proven.
    pub fn unique_output_key_columns(&self) -> &'static [&'static str] {
        if matches!(&self.params, GraphAlgorithmParams::Bfs(params) if params.path_output.is_some()) {
            return &["path_index"];
        }
        if self.algorithm.definition().output_vertex_is_unique() { &["vertex"] } else { &[] }
    }
}

/// Stable graph identity available to transient coalescing and resident-cache
/// lookup, when known at planning time.
///
/// Keep this function in sync with graph execution dispatch. It intentionally
/// returns `None` for paths whose graph construction cannot form a stable
/// identity, such as edge-id graph construction and BFS include-edges
/// filtering.
pub fn planned_resident_graph_key(
    descriptor: &GraphResidencyDescriptor,
    spec: &GraphAlgorithmSpec,
) -> Option<ResidentGraphKey> {
    if spec.edge_columns.edge_id.is_some() {
        return None;
    }
    match (&spec.algorithm, &spec.params) {
        (GraphAlgorithm::Bfs, GraphAlgorithmParams::Bfs(params)) if params.predicates.include_edges.is_none() => {
            Some(descriptor.resident_key(spec, GraphResidencyOrientation::Forward))
        },
        (GraphAlgorithm::PageRank, GraphAlgorithmParams::PageRank(_)) => {
            Some(descriptor.resident_key(spec, GraphResidencyOrientation::Transposed))
        },
        (
            GraphAlgorithm::Jaccard | GraphAlgorithm::Sorensen | GraphAlgorithm::Overlap | GraphAlgorithm::Cosine,
            GraphAlgorithmParams::Similarity(_),
        ) => Some(descriptor.resident_key(spec, GraphResidencyOrientation::Forward)),
        _ => None,
    }
}

/// Native graph algorithm operation over one edge-list input.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphAlgorithmNode {
    /// The edge-list input first, then the side inputs; parameter side-input
    /// bindings name their relation by its position here.
    pub inputs: Vec<NodeId>,
    /// Graph algorithm specification.
    pub spec: GraphAlgorithmSpec,
}

impl GraphAlgorithmNode {
    /// The edge-list input node.
    pub fn edge_input(&self) -> NodeId {
        self.inputs[0]
    }

    /// Output schema declared by the graph algorithm spec.
    pub fn output_schema(&self) -> &SchemaRef {
        &self.spec.output_schema
    }
}

/// Native base result schema for graph algorithms using Int64 vertex ids.
///
/// BFS returns raw `vertex`, `distance`, and `predecessor` columns. The SQL
/// adapter owns the four-column `vertices` result with nullable distances and
/// `reachable`; native callers retain the underlying distance sentinel.
/// Use [`graph_result_schema_for_params`] for bounded BFS path output and
/// [`graph_result_schema_for_vertex_type`] for the input graph's vertex-id dtype.
pub fn stable_graph_result_schema(algorithm: GraphAlgorithm) -> SchemaRef {
    let fields = match algorithm {
        GraphAlgorithm::PageRank
        | GraphAlgorithm::PersonalizedPageRank
        | GraphAlgorithm::EigenvectorCentrality
        | GraphAlgorithm::KatzCentrality
        | GraphAlgorithm::BetweennessCentrality => {
            // Centrality-style algorithms expose one score per vertex.
            vec![Field::new("vertex", ArrowDataType::Int64, false), Field::new("value", ArrowDataType::Float64, false)]
        },
        GraphAlgorithm::EdgeBetweennessCentrality => {
            vec![
                Field::new("src", ArrowDataType::Int64, false),
                Field::new("dst", ArrowDataType::Int64, false),
                Field::new("value", ArrowDataType::Float64, false),
            ]
        },
        GraphAlgorithm::Bfs => vec![
            Field::new("vertex", ArrowDataType::Int64, false),
            Field::new("distance", ArrowDataType::Int64, false),
            Field::new("predecessor", ArrowDataType::Int64, true),
        ],
        GraphAlgorithm::Louvain => {
            vec![
                Field::new("vertex", ArrowDataType::Int64, false),
                Field::new("community", ArrowDataType::Int64, false),
            ]
        },
        GraphAlgorithm::Hits => {
            // HITS exposes both hub and authority scores per vertex;
            // upstream cuGraph names them `hub` / `authority`. The
            // adapter renames to `hub_score` / `authority_score` in
            // the stable SQL schema so the meaning is obvious to query
            // authors.
            vec![
                Field::new("vertex", ArrowDataType::Int64, false),
                Field::new("hub_score", ArrowDataType::Float64, false),
                Field::new("authority_score", ArrowDataType::Float64, false),
            ]
        },
        GraphAlgorithm::Sssp => vec![
            Field::new("vertex", ArrowDataType::Int64, false),
            // SSSP distances are weighted (Float64); BFS uses Int64 hop counts.
            Field::new("distance", ArrowDataType::Float64, false),
            // -1 sentinel means no predecessor (source vertex or unreachable);
            // nullable=true matches the BFS predecessor convention.
            Field::new("predecessor", ArrowDataType::Int64, true),
        ],
        GraphAlgorithm::DegreesAll => vec![
            Field::new("vertex", ArrowDataType::Int64, false),
            Field::new("in_degree", ArrowDataType::Int64, false),
            Field::new("out_degree", ArrowDataType::Int64, false),
        ],
        GraphAlgorithm::InDegreesAll => vec![
            Field::new("vertex", ArrowDataType::Int64, false),
            Field::new("in_degree", ArrowDataType::Int64, false),
        ],
        GraphAlgorithm::OutDegreesAll => vec![
            Field::new("vertex", ArrowDataType::Int64, false),
            Field::new("out_degree", ArrowDataType::Int64, false),
        ],
        // WCC and SCC both return a vertex-component assignment. Component
        // ids are not semantically ordered; parity tests use
        // partition-equivalence comparison.
        GraphAlgorithm::WeaklyConnectedComponents | GraphAlgorithm::StronglyConnectedComponents => {
            vec![
                Field::new("vertex", ArrowDataType::Int64, false),
                Field::new("component", ArrowDataType::Int64, false),
            ]
        },
        GraphAlgorithm::TriangleCountAll => vec![
            Field::new("vertex", ArrowDataType::Int64, false),
            Field::new("triangle_count", ArrowDataType::Int64, false),
        ],
        GraphAlgorithm::CoreNumber => vec![
            Field::new("vertex", ArrowDataType::Int64, false),
            Field::new("core_number", ArrowDataType::Int64, false),
        ],
        // KCore and MST return an edge list; column names follow the
        // graph-SQL `src`/`dst` convention. The current output contract omits weight.
        GraphAlgorithm::KCore | GraphAlgorithm::MinimumSpanningTree => {
            vec![Field::new("src", ArrowDataType::Int64, false), Field::new("dst", ArrowDataType::Int64, false)]
        },
        // Leiden, ECG, and spectral modularity maximization return a
        // vertex-community assignment. Community ids are arbitrary
        // identifiers; parity tests use partition-equivalence.
        GraphAlgorithm::Leiden | GraphAlgorithm::Ecg | GraphAlgorithm::SpectralModularityMaximization => {
            vec![
                Field::new("vertex", ArrowDataType::Int64, false),
                Field::new("community", ArrowDataType::Int64, false),
            ]
        },
        GraphAlgorithm::ForceAtlas2 => vec![
            Field::new("vertex", ArrowDataType::Int64, false),
            Field::new("x", ArrowDataType::Float32, false),
            Field::new("y", ArrowDataType::Float32, false),
        ],
        GraphAlgorithm::Jaccard | GraphAlgorithm::Sorensen | GraphAlgorithm::Overlap | GraphAlgorithm::Cosine => vec![
            Field::new("first", ArrowDataType::Int64, false),
            Field::new("second", ArrowDataType::Int64, false),
            Field::new("similarity", ArrowDataType::Float64, false),
        ],
    };
    Arc::new(Schema::new(fields))
}

/// Native result schema after algorithm-specific output options.
///
/// Most graph algorithms use [`stable_graph_result_schema`] without change. BFS
/// returns the raw three-column vertex result unless bounded path output is requested.
pub fn graph_result_schema_for_params(algorithm: GraphAlgorithm, params: &GraphAlgorithmParams) -> SchemaRef {
    algorithm.definition().result_schema_for_params(params)
}

/// Native result schema in the input graph's numeric vertex-id domain.
pub fn graph_result_schema_for_vertex_type(
    algorithm: GraphAlgorithm,
    params: &GraphAlgorithmParams,
    vertex_type: &ArrowDataType,
) -> SchemaRef {
    assert!(
        matches!(vertex_type, ArrowDataType::Int32 | ArrowDataType::Int64),
        "native graph vertex type must be Int32 or Int64"
    );
    let vertex_columns = algorithm.definition().vertex_output_columns();
    let fields = graph_result_schema_for_params(algorithm, params)
        .fields()
        .iter()
        .map(|field| {
            if vertex_columns.contains(&field.name().as_str()) {
                field.as_ref().clone().with_data_type(vertex_type.clone())
            } else {
                field.as_ref().clone()
            }
        })
        .collect::<Vec<_>>();
    Arc::new(Schema::new(fields))
}
