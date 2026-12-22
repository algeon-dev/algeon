//! Identity and search contract of vector indexes that outlive one query.

use std::fmt;

use arrow::datatypes::DataType;

use super::{
    CuvsOperation, VectorAlgorithm, VectorAlgorithmParams, VectorCagraBuildAlgo, VectorCagraParams,
    VectorCagraSearchAlgo, VectorDistanceMetric, VectorIvfFlatParams, VectorIvfPqCodebookKind, VectorIvfPqParams,
    VectorRelationBinding, VectorRowIdBinding,
};
use crate::{
    plan::{
        DenseVectorBinding, NodeId, PlanNode, QueryPlan, SourceRowsetFingerprint,
        rowset_fingerprint::{
            has_stable_file_identities, projection_source_column, push_rowset, push_source_column, push_token,
        },
    },
    source::{LocalParquetSource, SourceNode},
};

/// Why a vector search runs without a resident index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorIndexCacheBypass {
    /// The device has no resident cache share.
    CacheDisabled,
    /// The frontend's own operators produce the dataset and stage it on the host.
    HostStagedInput,
    /// The dataset is not read directly from Parquet files.
    NonParquetSource,
    /// A predicate selects part of the source rows.
    FilteredInput,
    /// An operator other than a column projection or an ordered union changes the source rowset.
    TransformedInput,
    /// An identifier or vector column is computed rather than read.
    ComputedColumn,
    /// A source file has no identity that changes with its content.
    UnstableSourceIdentity,
    /// The index, or the memory its build needs, exceeds the whole cache share.
    EntryLargerThanCacheShare,
    /// Pinned entries and other builds leave too little of the cache share.
    CacheShareInUse,
    /// The build ran out of the cache memory reserved for it. The next build of the index reserves more.
    BuildExceededReservation,
}

impl VectorIndexCacheBypass {
    /// Stable lowercase bypass code.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CacheDisabled => "cache_disabled",
            Self::HostStagedInput => "host_staged_input",
            Self::NonParquetSource => "non_parquet_source",
            Self::FilteredInput => "filtered_input",
            Self::TransformedInput => "transformed_input",
            Self::ComputedColumn => "computed_column",
            Self::UnstableSourceIdentity => "unstable_source_identity",
            Self::EntryLargerThanCacheShare => "entry_larger_than_cache_share",
            Self::CacheShareInUse => "cache_share_in_use",
            Self::BuildExceededReservation => "build_exceeded_reservation",
        }
    }
}

impl fmt::Display for VectorIndexCacheBypass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Index build settings. Search-only settings are absent, so searches that
/// differ only in those share one index.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum VectorIndexBuild {
    IvfFlat {
        n_lists: u32,
        kmeans_n_iters: u32,
        /// Bit pattern of the fraction, which has no `Eq` as a float.
        kmeans_trainset_fraction_bits: u64,
    },
    IvfPq {
        n_lists: u32,
        kmeans_n_iters: u32,
        kmeans_trainset_fraction_bits: u64,
        pq_dim: u32,
        pq_bits: u32,
        codebook_kind: VectorIvfPqCodebookKind,
    },
    Cagra {
        graph_degree: u32,
        intermediate_graph_degree: u32,
        build_algo: VectorCagraBuildAlgo,
    },
}

/// Identity of one resident vector index.
///
/// The key names the unfiltered source rowset. It is device-agnostic; each
/// device's cache holds its own entries.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ResidentVectorIndexKey {
    source: SourceRowsetFingerprint,
    metric: VectorDistanceMetric,
    build: VectorIndexBuild,
    cuvs_version: (u16, u16, u16),
}

impl ResidentVectorIndexKey {
    /// Key of the index that `params` builds over `source`. Returns `None` for
    /// an algorithm that builds no reusable index.
    pub fn new(
        source: SourceRowsetFingerprint,
        params: &VectorAlgorithmParams,
        cuvs_version: (u16, u16, u16),
    ) -> Option<Self> {
        let (metric, build) = match params {
            VectorAlgorithmParams::IvfFlat(params) => (
                params.metric,
                VectorIndexBuild::IvfFlat {
                    n_lists: params.n_lists,
                    kmeans_n_iters: params.kmeans_n_iters,
                    kmeans_trainset_fraction_bits: params.kmeans_trainset_fraction.to_bits(),
                },
            ),
            VectorAlgorithmParams::IvfPq(params) => (
                params.metric,
                VectorIndexBuild::IvfPq {
                    n_lists: params.n_lists,
                    kmeans_n_iters: params.kmeans_n_iters,
                    kmeans_trainset_fraction_bits: params.kmeans_trainset_fraction.to_bits(),
                    pq_dim: params.pq_dim,
                    pq_bits: params.pq_bits,
                    codebook_kind: params.codebook_kind,
                },
            ),
            VectorAlgorithmParams::Cagra(params) => (
                params.metric,
                VectorIndexBuild::Cagra {
                    graph_degree: params.graph_degree,
                    intermediate_graph_degree: params.intermediate_graph_degree,
                    build_algo: params.build_algo,
                },
            ),
            VectorAlgorithmParams::BruteForceKnn(_)
            | VectorAlgorithmParams::ResidentIndexSearch(_)
            | VectorAlgorithmParams::PairwiseDistance(_)
            | VectorAlgorithmParams::TopK(_)
            | VectorAlgorithmParams::KMeans(_)
            | VectorAlgorithmParams::Pca(_) => return None,
        };
        Some(Self { source, metric, build, cuvs_version })
    }
}

/// Search settings of one resident-index algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorIndexSearch {
    /// IVF-Flat list probing.
    IvfFlat {
        /// Lists searched per query.
        n_probes: u32,
    },
    /// IVF-PQ list probing.
    IvfPq {
        /// Lists searched per query.
        n_probes: u32,
    },
    /// CAGRA graph traversal.
    Cagra {
        /// Intermediate result capacity.
        itopk_size: u32,
        /// Starting graph nodes explored per search iteration.
        search_width: u32,
        /// Maximum search iteration count; zero selects it automatically.
        max_iterations: u32,
        /// Native search kernel selection.
        search_algo: VectorCagraSearchAlgo,
    },
}

impl VectorIndexSearch {
    /// Search settings of an IVF-Flat call.
    pub const fn ivf_flat(params: &VectorIvfFlatParams) -> Self {
        Self::IvfFlat { n_probes: params.n_probes }
    }

    /// Search settings of an IVF-PQ call.
    pub const fn ivf_pq(params: &VectorIvfPqParams) -> Self {
        Self::IvfPq { n_probes: params.n_probes }
    }

    /// Search settings of a CAGRA call.
    pub const fn cagra(params: &VectorCagraParams) -> Self {
        Self::Cagra {
            itopk_size: params.itopk_size,
            search_width: params.search_width,
            max_iterations: params.max_iterations,
            search_algo: params.search_algo,
        }
    }
}

/// Search of an index that the executor supplies, so the dataset is not an
/// input relation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorResidentIndexSearchParams {
    /// Dense query rows matched against the index.
    pub queries: VectorRelationBinding,
    /// Number of neighbors returned per query row.
    pub k: usize,
    /// Distance or similarity used to rank neighbors.
    pub metric: VectorDistanceMetric,
    /// Algorithm-specific search settings.
    pub search: VectorIndexSearch,
    /// Arrow type of the dataset row identifiers stored with the index.
    pub neighbor_id_type: DataType,
}

impl VectorResidentIndexSearchParams {
    /// Search half of `params`, with the query relation as the only input.
    /// Returns `None` for an algorithm that builds no reusable index.
    pub fn from_params(params: &VectorAlgorithmParams, neighbor_id_type: DataType) -> Option<Self> {
        let (queries, k, metric, search) = match params {
            VectorAlgorithmParams::IvfFlat(params) => {
                (&params.queries, params.k, params.metric, VectorIndexSearch::ivf_flat(params))
            },
            VectorAlgorithmParams::IvfPq(params) => {
                (&params.queries, params.k, params.metric, VectorIndexSearch::ivf_pq(params))
            },
            VectorAlgorithmParams::Cagra(params) => {
                (&params.queries, params.k, params.metric, VectorIndexSearch::cagra(params))
            },
            VectorAlgorithmParams::BruteForceKnn(_)
            | VectorAlgorithmParams::ResidentIndexSearch(_)
            | VectorAlgorithmParams::PairwiseDistance(_)
            | VectorAlgorithmParams::TopK(_)
            | VectorAlgorithmParams::KMeans(_)
            | VectorAlgorithmParams::Pca(_) => return None,
        };
        let queries = VectorRelationBinding { input: 0, ..queries.clone() };
        Some(Self { queries, k, metric, search, neighbor_id_type })
    }

    pub(crate) const fn operation(&self) -> CuvsOperation {
        match self.search {
            VectorIndexSearch::IvfFlat { .. } => CuvsOperation::IvfFlat,
            VectorIndexSearch::IvfPq { .. } => CuvsOperation::IvfPq,
            VectorIndexSearch::Cagra { .. } => CuvsOperation::Cagra,
        }
    }

    /// Algorithm of the searched index.
    pub const fn algorithm(&self) -> VectorAlgorithm {
        match self.search {
            VectorIndexSearch::IvfFlat { .. } => VectorAlgorithm::IvfFlat,
            VectorIndexSearch::IvfPq { .. } => VectorAlgorithm::IvfPq,
            VectorIndexSearch::Cagra { .. } => VectorAlgorithm::Cagra,
        }
    }
}

/// Fingerprints the dataset rowset that `plan` produces for an index build.
///
/// `dataset` binds the output columns of `plan`. Only column projections and
/// ordered unions may sit between the sources and the output: the row order
/// fixes the neighbor ordinals, and a filtered rowset is not the one an index
/// covers. A table format scans files of different layouts, and files with
/// deleted rows, as inputs of one union.
///
/// `resident_input` returns the plan that produces a named GPU-resident input
/// of `plan`, or `None` when no relational plan does. The fingerprint and the
/// bypass reason then describe the files behind that input.
pub fn vector_dataset_fingerprint<'a>(
    plan: &'a QueryPlan,
    dataset: &VectorRelationBinding,
    resident_input: impl Fn(&str) -> Option<&'a QueryPlan>,
) -> std::result::Result<SourceRowsetFingerprint, VectorIndexCacheBypass> {
    let mut fingerprint = String::new();
    push_token(&mut fingerprint, "mode", "parquet_vector_dataset");
    push_node(&mut fingerprint, plan, plan.root_id(), &DatasetColumns::for_binding(dataset), &resident_input)?;
    Ok(SourceRowsetFingerprint::new("vector-dataset", fingerprint))
}

/// Source columns an index reads, in semantic order.
struct DatasetColumns {
    row_id: Option<String>,
    layout: &'static str,
    vectors: Vec<String>,
}

impl DatasetColumns {
    fn for_binding(binding: &VectorRelationBinding) -> Self {
        let row_id = match &binding.row_id {
            VectorRowIdBinding::RowIndex => None,
            VectorRowIdBinding::Column(column) => Some(column.clone()),
        };
        let (layout, vectors) = match &binding.vector {
            DenseVectorBinding::Columns(columns) => ("columns", columns.clone()),
            DenseVectorBinding::VectorColumn(column) => ("vector_column", vec![column.clone()]),
        };
        Self { row_id, layout, vectors }
    }

    fn try_map(&self, map: impl Fn(&str) -> Option<String>) -> std::result::Result<Self, VectorIndexCacheBypass> {
        let mapped = |column: &String| map(column).ok_or(VectorIndexCacheBypass::ComputedColumn);
        Ok(Self {
            row_id: self.row_id.as_ref().map(mapped).transpose()?,
            layout: self.layout,
            vectors: self.vectors.iter().map(mapped).collect::<std::result::Result<_, _>>()?,
        })
    }
}

fn push_node<'a>(
    output: &mut String,
    plan: &'a QueryPlan,
    node_id: NodeId,
    columns: &DatasetColumns,
    resident_input: &impl Fn(&str) -> Option<&'a QueryPlan>,
) -> std::result::Result<(), VectorIndexCacheBypass> {
    let node = plan.node(node_id).ok_or(VectorIndexCacheBypass::TransformedInput)?;
    match &node.kind {
        PlanNode::Source(source) => match source.as_ref() {
            SourceNode::LocalParquet(source) => push_source(output, source, columns),
            SourceNode::GpuResident(source) => {
                let producer = resident_input(&source.input_name).ok_or(VectorIndexCacheBypass::NonParquetSource)?;
                push_node(output, producer, producer.root_id(), columns, resident_input)
            },
            SourceNode::LiteralBatch(_) => Err(VectorIndexCacheBypass::NonParquetSource),
        },
        PlanNode::Projection(projection) => {
            let mapped = columns.try_map(|column| projection_source_column(projection, column))?;
            push_node(output, plan, projection.input, &mapped, resident_input)
        },
        PlanNode::Union(union) => {
            push_token(output, "union.inputs", union.inputs.len());
            for input in &union.inputs {
                let input_schema = plan.node(*input).ok_or(VectorIndexCacheBypass::TransformedInput)?.output_schema();
                // A union binds its inputs by position.
                let mapped = columns.try_map(|column| {
                    let index = node.output_schema().index_of(column).ok()?;
                    Some(input_schema.fields().get(index)?.name().clone())
                })?;
                push_node(output, plan, *input, &mapped, resident_input)?;
            }
            Ok(())
        },
        PlanNode::Filter(_) => Err(VectorIndexCacheBypass::FilteredInput),
        PlanNode::Aggregate(_)
        | PlanNode::Window(_)
        | PlanNode::Sort(_)
        | PlanNode::Limit(_)
        | PlanNode::Join(_)
        | PlanNode::Unnest(_)
        | PlanNode::EdgeNormalize(_)
        | PlanNode::GraphAlgorithm(_)
        | PlanNode::VectorAlgorithm(_)
        | PlanNode::MlAlgorithm(_) => Err(VectorIndexCacheBypass::TransformedInput),
    }
}

fn push_source(
    output: &mut String,
    source: &LocalParquetSource,
    columns: &DatasetColumns,
) -> std::result::Result<(), VectorIndexCacheBypass> {
    if source.reader_predicate.is_some() {
        return Err(VectorIndexCacheBypass::FilteredInput);
    }
    if source.scan_limit.is_some() {
        return Err(VectorIndexCacheBypass::TransformedInput);
    }
    if !has_stable_file_identities(source) {
        return Err(VectorIndexCacheBypass::UnstableSourceIdentity);
    }
    push_rowset(output, source);
    match &columns.row_id {
        Some(column) => {
            push_source_column(output, "row_id", source, column).ok_or(VectorIndexCacheBypass::ComputedColumn)?
        },
        None => push_token(output, "row_id", "row_index"),
    }
    push_token(output, "vector.layout", columns.layout);
    push_token(output, "vector.count", columns.vectors.len());
    for (index, column) in columns.vectors.iter().enumerate() {
        push_source_column(output, &format!("vector.{index}"), source, column)
            .ok_or(VectorIndexCacheBypass::ComputedColumn)?;
    }
    Ok(())
}
