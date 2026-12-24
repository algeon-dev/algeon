//! Resident graph identity, fingerprinting, and planning analysis.
use std::fmt;

use arrow::datatypes::DataType as ArrowDataType;

use super::{EdgeNormalizeSpec, Field, GraphAlgorithmSpec, GraphDuplicateEdges, NodeId, PlanNode, QueryPlan};
use crate::{
    error::{QueryError, QueryErrorCode, Result},
    plan::{
        SourceRowsetFingerprint,
        rowset_fingerprint::{
            has_stable_file_identities, projection_source_column, push_rowset, push_source_column, push_token,
        },
    },
    source::{LocalParquetSource, SourceNode},
};

/// Concrete graph orientation used for resident graph cache keys.
///
/// The cache key is intentionally device-agnostic; residency stores are scoped
/// per device and may index the same key on multiple devices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GraphResidencyOrientation {
    /// Forward cuGraph graph layout.
    Forward,
    /// Transposed cuGraph graph layout.
    Transposed,
}

impl GraphResidencyOrientation {
    /// Stable lowercase orientation code.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Forward => "forward",
            Self::Transposed => "transposed",
        }
    }
}

impl fmt::Display for GraphResidencyOrientation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Reason a graph edge source cannot produce a safe graph-residency key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GraphSourceFingerprintBypassReason {
    /// The graph input is not backed by a local Parquet source.
    NonLocalParquetSource,
    /// A non-column projection or row-changing operator sits between the source
    /// and the graph edge input.
    UnsupportedTransformedInput,
    /// A required graph edge column could not be resolved to a source column.
    MissingEdgeColumn,
    /// Source and destination edge columns exist but do not share a vertex type.
    EdgeVertexDataTypeMismatch,
    /// The source lacks a stable content identity strong enough for a
    /// process-lifetime graph cache.
    UnstableSourceIdentity,
}

impl GraphSourceFingerprintBypassReason {
    /// Stable lowercase bypass code.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::NonLocalParquetSource => "non_local_parquet_source",
            Self::UnsupportedTransformedInput => "unsupported_transformed_input",
            Self::MissingEdgeColumn => "missing_edge_column",
            Self::EdgeVertexDataTypeMismatch => "edge_vertex_data_type_mismatch",
            Self::UnstableSourceIdentity => "unstable_source_identity",
        }
    }
}

impl fmt::Display for GraphSourceFingerprintBypassReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of graph edge-source fingerprint analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphResidencyPlanAnalysis {
    /// A safe graph-residency descriptor was derived.
    Keyable(GraphResidencyDescriptor),
    /// The source must bypass graph residency.
    Bypass(GraphSourceFingerprintBypassReason),
}

impl GraphResidencyPlanAnalysis {
    /// Returns the descriptor when the plan is keyable.
    pub fn descriptor(&self) -> Option<&GraphResidencyDescriptor> {
        match self {
            Self::Keyable(descriptor) => Some(descriptor),
            Self::Bypass(_) => None,
        }
    }

    /// Returns the bypass reason when the plan is not keyable.
    pub fn bypass_reason(&self) -> Option<GraphSourceFingerprintBypassReason> {
        match self {
            Self::Keyable(_) => None,
            Self::Bypass(reason) => Some(*reason),
        }
    }
}

/// Source-side graph residency facts carried with GPU-resident edge frames.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GraphResidencyDescriptor {
    /// Stable source rowset fingerprint.
    pub source_fingerprint: SourceRowsetFingerprint,
    /// Footer-proven upper bound on graph vertices for this exact source
    /// rowset. This is intentionally absent for caller-provided content
    /// identities and every source whose row selection is not complete.
    graph_vertex_upper_bound: Option<u64>,
    /// Footer-proven raw edge-row count for this exact source rowset. Edge
    /// normalization retains that source frame while the normalized graph
    /// frame is live. Bounded graph admission must retain this fact.
    graph_raw_edge_row_count: Option<u64>,
    /// Arrow dtype of the vertex columns of the edge frame that carries this
    /// descriptor. Graph execution narrows Int64 vertex ids that fit Int32 to
    /// Int32 before construction and rewrites this field with the frame, so
    /// the resident key names the vertex type of the graph it caches.
    pub vertex_data_type: ArrowDataType,
    /// Arrow dtype of the semantic weight column when the algorithm consumes
    /// weights.
    pub weight_data_type: Option<ArrowDataType>,
    /// Arrow dtype of the edge-id column when present.
    pub edge_id_data_type: Option<ArrowDataType>,
}

impl GraphResidencyDescriptor {
    /// Footer-proven graph vertex bound for this descriptor's source rowset.
    ///
    /// A descriptor can expose a bound only when the local-Parquet source
    /// analysis proved it belongs to the complete edge rowset; callers cannot
    /// attach an arbitrary value to an external content identity.
    pub const fn graph_vertex_upper_bound(&self) -> Option<u64> {
        self.graph_vertex_upper_bound
    }

    /// Footer-proven raw edge-row count for this descriptor's source rowset.
    ///
    /// A descriptor can expose the count only when the local-Parquet source
    /// analysis proved it belongs to the complete edge rowset; external
    /// identities and partial sources cannot attach a detached count.
    pub const fn graph_raw_edge_row_count(&self) -> Option<u64> {
        self.graph_raw_edge_row_count
    }

    /// Creates a descriptor for a materialized edge rowset with a caller-owned,
    /// immutable content identity.
    ///
    /// The identity must change whenever the edge rows or any value consumed by
    /// graph construction changes. It is retained only in the private cache
    /// key; diagnostics expose its redacted fingerprint.
    pub fn for_content_identity(
        content_identity: impl AsRef<str>,
        vertex_data_type: ArrowDataType,
        weight_data_type: Option<ArrowDataType>,
        edge_id_data_type: Option<ArrowDataType>,
    ) -> Result<Self> {
        let content_identity = content_identity.as_ref().trim();
        if content_identity.is_empty() {
            return Err(QueryError::new(
                QueryErrorCode::InvalidPlan,
                "query_engine.plan.graph_residency_content_identity",
                "graph residency requires a non-empty immutable content identity",
            )
            .with_fact("reason", "missing_content_identity"));
        }
        Ok(Self {
            source_fingerprint: SourceRowsetFingerprint::new(
                "graph-source-v1",
                format!("mode=external_content_identity_graph_edges_v1;content_identity={content_identity}"),
            ),
            graph_vertex_upper_bound: None,
            graph_raw_edge_row_count: None,
            vertex_data_type,
            weight_data_type,
            edge_id_data_type,
        })
    }

    /// Builds a resident graph key for one graph orientation.
    pub fn resident_key(&self, spec: &GraphAlgorithmSpec, orientation: GraphResidencyOrientation) -> ResidentGraphKey {
        ResidentGraphKey {
            source_fingerprint: self.source_fingerprint.clone(),
            source_column: spec.edge_columns.source.clone(),
            destination_column: spec.edge_columns.destination.clone(),
            weight_column: spec.algorithm.consumes_weight().then(|| spec.edge_columns.weight.clone()).flatten(),
            edge_id_column: spec.edge_columns.edge_id.clone(),
            directed: spec.graph_options.directed,
            renumber: spec.graph_options.renumber,
            edge_preparation: GraphEdgePreparationKey::for_spec(spec),
            orientation,
            vertex_data_type: self.vertex_data_type.clone(),
            weight_data_type: self.weight_data_type.clone(),
            edge_id_data_type: self.edge_id_data_type.clone(),
        }
    }
}

/// Device-agnostic resident graph cache key.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ResidentGraphKey {
    /// Stable source rowset fingerprint.
    pub(crate) source_fingerprint: SourceRowsetFingerprint,
    /// Source-vertex binding at the graph operator boundary.
    pub(crate) source_column: String,
    /// Destination-vertex binding at the graph operator boundary.
    pub(crate) destination_column: String,
    /// Semantic weight binding only when the algorithm consumes weights.
    pub weight_column: Option<String>,
    /// Stable edge-id binding, when present.
    pub(crate) edge_id_column: Option<String>,
    pub(crate) directed: bool,
    /// Whether cuGraph may renumber vertices internally.
    pub(crate) renumber: bool,
    /// Edge preparation performed before raw cuGraph construction.
    pub(crate) edge_preparation: GraphEdgePreparationKey,
    /// Concrete cuGraph graph orientation.
    pub orientation: GraphResidencyOrientation,
    /// Vertex id type of the constructed graph, which can be narrower than the
    /// declared edge columns' type.
    pub(crate) vertex_data_type: ArrowDataType,
    /// Arrow dtype of the semantic weight column when consumed.
    pub(crate) weight_data_type: Option<ArrowDataType>,
    /// Arrow dtype of the edge-id column when present.
    pub(crate) edge_id_data_type: Option<ArrowDataType>,
}

/// Edge preparation contract folded into resident graph keys.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum GraphEdgePreparationKey {
    /// The graph consumes the edge rowset as-is.
    None,
    /// The builder inserted Python-compatible edge normalization.
    PythonCompatible {
        /// Whether reverse edges are inserted.
        add_reverse: bool,
        duplicate_edges: GraphDuplicateEdges,
        source_column: String,
        destination_column: String,
        /// Weight column consumed by normalization, when present.
        weight_column: Option<String>,
        /// Edge-id column carried by normalization, when present.
        edge_id_column: Option<String>,
    },
}

impl GraphEdgePreparationKey {
    fn for_spec(spec: &GraphAlgorithmSpec) -> Self {
        if !spec.edge_normalize_inserted {
            return Self::None;
        }
        let normalize = EdgeNormalizeSpec::python_cugraph(spec.edge_columns.clone(), &spec.graph_options);
        // `distinct_edge_pairs` only lets normalization skip a duplicate rule
        // that no row meets; the normalized edge set is the same.
        Self::PythonCompatible {
            add_reverse: normalize.add_reverse,
            duplicate_edges: normalize.duplicate_edges,
            source_column: normalize.edge_columns.source,
            destination_column: normalize.edge_columns.destination,
            weight_column: normalize.edge_columns.weight,
            edge_id_column: normalize.edge_columns.edge_id,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EffectiveGraphEdgeBindings {
    source: String,
    destination: String,
    weight: Option<String>,
    edge_id: Option<String>,
}

impl EffectiveGraphEdgeBindings {
    fn for_spec(spec: &GraphAlgorithmSpec) -> Self {
        Self {
            source: spec.edge_columns.source.clone(),
            destination: spec.edge_columns.destination.clone(),
            weight: spec.algorithm.consumes_weight().then(|| spec.edge_columns.weight.clone()).flatten(),
            edge_id: spec.edge_columns.edge_id.clone(),
        }
    }

    fn columns(&self) -> impl Iterator<Item = (&'static str, &str)> {
        std::iter::once(("source", self.source.as_str()))
            .chain(std::iter::once(("destination", self.destination.as_str())))
            .chain(self.weight.as_deref().map(|column| ("weight", column)))
            .chain(self.edge_id.as_deref().map(|column| ("edge_id", column)))
    }

    fn try_map_columns(
        &self,
        mut map: impl FnMut(&str) -> Option<String>,
    ) -> std::result::Result<Self, GraphSourceFingerprintBypassReason> {
        let weight = match self.weight.as_deref() {
            Some(column) => Some(map(column).ok_or(GraphSourceFingerprintBypassReason::MissingEdgeColumn)?),
            None => None,
        };
        let edge_id = match self.edge_id.as_deref() {
            Some(column) => Some(map(column).ok_or(GraphSourceFingerprintBypassReason::MissingEdgeColumn)?),
            None => None,
        };
        Ok(Self {
            source: map(&self.source).ok_or(GraphSourceFingerprintBypassReason::MissingEdgeColumn)?,
            destination: map(&self.destination).ok_or(GraphSourceFingerprintBypassReason::MissingEdgeColumn)?,
            weight,
            edge_id,
        })
    }
}

/// Derive graph residency facts from an edge-source native plan.
///
/// This helper intentionally analyzes the plan that produced the GPU-resident
/// edge frame. It does not analyze the graph plan that later consumes that frame.
pub fn graph_residency_descriptor_for_edge_plan(
    plan: &QueryPlan,
    spec: &GraphAlgorithmSpec,
) -> GraphResidencyPlanAnalysis {
    let bindings = EffectiveGraphEdgeBindings::for_spec(spec);
    match graph_residency_descriptor_for_edge_node(plan, plan.root_id(), &bindings) {
        Ok(descriptor) => GraphResidencyPlanAnalysis::Keyable(descriptor),
        Err(reason) => GraphResidencyPlanAnalysis::Bypass(reason),
    }
}

/// Returns whether an edge-producing native plan retains a footer-proven
/// complete simple directed rowset for the requested endpoint columns.
///
/// This is deliberately independent of graph-cache eligibility. The proof is
/// usable only through column-preserving projections over one complete local
/// Parquet source; every row-changing or otherwise opaque node fails closed.
/// That lets an adapter omit Python-compatible null filtering and endpoint
/// deduplication without borrowing a file-level certificate for another
/// rowset.
pub fn edge_plan_has_simple_directed_edge_topology(
    plan: &QueryPlan,
    source_column: &str,
    destination_column: &str,
) -> bool {
    edge_node_has_simple_directed_edge_topology(plan, plan.root_id(), source_column, destination_column)
}

fn edge_node_has_simple_directed_edge_topology(
    plan: &QueryPlan,
    node_id: NodeId,
    source_column: &str,
    destination_column: &str,
) -> bool {
    let Some(node) = plan.node(node_id) else {
        return false;
    };
    match &node.kind {
        PlanNode::Source(source) => match source.as_ref() {
            SourceNode::LocalParquet(source) => {
                source.has_simple_directed_edge_topology(source_column, destination_column)
            },
            SourceNode::GpuResident(_) | SourceNode::LiteralBatch(_) => false,
        },
        PlanNode::Projection(projection) => {
            let (Some(source_column), Some(destination_column)) = (
                projection_source_column(projection, source_column),
                projection_source_column(projection, destination_column),
            ) else {
                return false;
            };
            edge_node_has_simple_directed_edge_topology(plan, projection.input, &source_column, &destination_column)
        },
        PlanNode::Filter(_)
        | PlanNode::Aggregate(_)
        | PlanNode::Window(_)
        | PlanNode::Sort(_)
        | PlanNode::Limit(_)
        | PlanNode::Join(_)
        | PlanNode::Union(_)
        | PlanNode::Unnest(_)
        | PlanNode::EdgeNormalize(_)
        | PlanNode::GraphAlgorithm(_)
        | PlanNode::VectorAlgorithm(_)
        | PlanNode::MlAlgorithm(_) => false,
    }
}

/// Derives graph-residency facts from one fully translated local-Parquet
/// source.
///
/// DataFusion adapters use this after proving that a physical scan's complete
/// rowset can be represented by [`crate::source::LocalParquetSource`]. Keeping
/// the descriptor construction here ensures direct scans and native plans use
/// the same stable key contract.
pub fn graph_residency_descriptor_for_local_parquet_source(
    source: &LocalParquetSource,
    spec: &GraphAlgorithmSpec,
) -> GraphResidencyPlanAnalysis {
    let bindings = EffectiveGraphEdgeBindings::for_spec(spec);
    match graph_residency_descriptor_for_local_parquet_source_with_bindings(source, &bindings) {
        Ok(descriptor) => GraphResidencyPlanAnalysis::Keyable(descriptor),
        Err(reason) => GraphResidencyPlanAnalysis::Bypass(reason),
    }
}

fn graph_residency_descriptor_for_edge_node(
    plan: &QueryPlan,
    node_id: NodeId,
    bindings: &EffectiveGraphEdgeBindings,
) -> std::result::Result<GraphResidencyDescriptor, GraphSourceFingerprintBypassReason> {
    let node = plan.node(node_id).ok_or(GraphSourceFingerprintBypassReason::UnsupportedTransformedInput)?;
    match &node.kind {
        PlanNode::Source(source) => match source.as_ref() {
            SourceNode::LocalParquet(source) => {
                graph_residency_descriptor_for_local_parquet_source_with_bindings(source, bindings)
            },
            SourceNode::GpuResident(_) | SourceNode::LiteralBatch(_) => {
                Err(GraphSourceFingerprintBypassReason::NonLocalParquetSource)
            },
        },
        PlanNode::Projection(projection) => {
            let mapped = bindings.try_map_columns(|column| projection_source_column(projection, column))?;
            graph_residency_descriptor_for_edge_node(plan, projection.input, &mapped)
        },
        // A filter directly over a source selects that source's rows, as a
        // reader predicate does, and keys the rowset the same way. Source
        // predicate placement leaves a source's static row predicate in such
        // a filter.
        PlanNode::Filter(filter) => match plan.node(filter.input).map(|input| &input.kind) {
            Some(PlanNode::Source(source)) => match source.as_ref() {
                SourceNode::LocalParquet(source) if source.reader_predicate.is_none() => {
                    let selected = source.clone().with_reader_predicate(filter.predicate.clone());
                    graph_residency_descriptor_for_local_parquet_source_with_bindings(&selected, bindings)
                },
                _ => Err(GraphSourceFingerprintBypassReason::UnsupportedTransformedInput),
            },
            _ => Err(GraphSourceFingerprintBypassReason::UnsupportedTransformedInput),
        },
        PlanNode::Aggregate(_)
        | PlanNode::Window(_)
        | PlanNode::Sort(_)
        | PlanNode::Limit(_)
        | PlanNode::Join(_)
        | PlanNode::Union(_)
        | PlanNode::Unnest(_)
        | PlanNode::EdgeNormalize(_)
        | PlanNode::GraphAlgorithm(_)
        | PlanNode::VectorAlgorithm(_)
        | PlanNode::MlAlgorithm(_) => Err(GraphSourceFingerprintBypassReason::UnsupportedTransformedInput),
    }
}

fn graph_residency_descriptor_for_local_parquet_source_with_bindings(
    source: &LocalParquetSource,
    bindings: &EffectiveGraphEdgeBindings,
) -> std::result::Result<GraphResidencyDescriptor, GraphSourceFingerprintBypassReason> {
    if source.scan_limit.is_some() {
        return Err(GraphSourceFingerprintBypassReason::UnsupportedTransformedInput);
    }
    if !has_stable_file_identities(source) {
        return Err(GraphSourceFingerprintBypassReason::UnstableSourceIdentity);
    }

    let source_field = graph_source_field(source, &bindings.source)?;
    let destination_field = graph_source_field(source, &bindings.destination)?;
    if source_field.data_type() != destination_field.data_type() {
        return Err(GraphSourceFingerprintBypassReason::EdgeVertexDataTypeMismatch);
    }
    let weight_field = bindings.weight.as_deref().map(|column| graph_source_field(source, column)).transpose()?;
    let edge_id_field = bindings.edge_id.as_deref().map(|column| graph_source_field(source, column)).transpose()?;

    let mut fingerprint = String::new();
    push_token(&mut fingerprint, "mode", "local_parquet_graph_edges_v1");
    push_rowset(&mut fingerprint, source);
    for (role, column) in bindings.columns() {
        push_source_column(&mut fingerprint, &format!("edge.{role}"), source, column)
            .ok_or(GraphSourceFingerprintBypassReason::MissingEdgeColumn)?;
    }

    Ok(GraphResidencyDescriptor {
        source_fingerprint: SourceRowsetFingerprint::new("graph-source-v1", fingerprint),
        graph_vertex_upper_bound: source.graph_vertex_upper_bound(),
        graph_raw_edge_row_count: source.graph_raw_edge_row_count(),
        vertex_data_type: source_field.data_type().clone(),
        weight_data_type: weight_field.map(|field| field.data_type().clone()),
        edge_id_data_type: edge_id_field.map(|field| field.data_type().clone()),
    })
}

fn graph_source_field<'a>(
    source: &'a LocalParquetSource,
    column: &str,
) -> std::result::Result<&'a Field, GraphSourceFingerprintBypassReason> {
    source.output_schema().field_with_name(column).map_err(|_| GraphSourceFingerprintBypassReason::MissingEdgeColumn)
}
