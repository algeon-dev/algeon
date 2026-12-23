//! Identity and search contract of vector indexes that outlive one query.
//!
//! An index covers a whole source rowset. A call over a filtered rowset
//! searches that index with a [`VectorRowFilter`], or runs a
//! [`VectorExactSearchParams`] when few rows pass the filter.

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
    /// A predicate selects part of the source rows and cannot be evaluated apart from them.
    FilteredInput,
    /// Few source rows pass the predicate, so an exact search over them replaces the index search.
    SelectiveFilter,
    /// The index search found fewer neighbors than rows pass the predicate, so an exact search replaced it.
    IncompleteSearch,
    /// A source file changed after the query was planned, so its rows are not those of the index key.
    SourceChanged,
    /// The dataset has no rows.
    EmptyDataset,
    /// A shard of the dataset has too few rows for an index, so the search compared the queries with all of them.
    SmallShard,
    /// A source row that the predicate rejects holds a value that no index can store.
    UnindexableRows,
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
    /// The call selects part of a dataset that the query's memory grant cannot
    /// hold, so the query cannot read it to build the index.
    DatasetLargerThanQueryMemory,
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
            Self::SelectiveFilter => "selective_filter",
            Self::IncompleteSearch => "incomplete_search",
            Self::SourceChanged => "source_changed",
            Self::EmptyDataset => "empty_dataset",
            Self::SmallShard => "small_shard",
            Self::UnindexableRows => "unindexable_rows",
            Self::TransformedInput => "transformed_input",
            Self::ComputedColumn => "computed_column",
            Self::UnstableSourceIdentity => "unstable_source_identity",
            Self::EntryLargerThanCacheShare => "entry_larger_than_cache_share",
            Self::CacheShareInUse => "cache_share_in_use",
            Self::DatasetLargerThanQueryMemory => "dataset_larger_than_query_memory",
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
            | VectorAlgorithmParams::ExactSearch(_)
            | VectorAlgorithmParams::PairwiseDistance(_)
            | VectorAlgorithmParams::TopK(_)
            | VectorAlgorithmParams::KMeans(_)
            | VectorAlgorithmParams::Pca(_) => return None,
        };
        Some(Self { source, metric, build, cuvs_version })
    }

    /// Text that two processes of one build produce exactly for equal keys.
    ///
    /// It contains source paths, so it must not reach reports or logs.
    #[doc(hidden)]
    pub fn persistent_identity(&self) -> String {
        let Self { source, metric, build, cuvs_version } = self;
        let mut identity = String::new();
        push_token(&mut identity, "source", source.text());
        push_token(&mut identity, "metric", metric.as_str());
        push_token(&mut identity, "build", format_args!("{build:?}"));
        push_token(&mut identity, "cuvs", format_args!("{cuvs_version:?}"));
        identity
    }
}

/// Matching rows up to which an exact search takes no longer than an index search.
const EXACT_SEARCH_ROWS: u64 = 20_000;
/// Entries of the graph search list above which an exact search is faster. A
/// filtered graph search keeps about `k * dataset_rows / matching_rows` entries.
const MAX_GRAPH_SEARCH_LIST: u64 = 10_000;
/// Matching rows per neighbor that the probed lists must hold for the recall
/// of an index search to stay near that of the unfiltered search.
const LIST_CANDIDATES_PER_NEIGHBOR: u64 = 32;

/// Whether a shard of a split dataset is searched exactly instead of by index.
///
/// A dataset that grows past a shard starts the next one with few rows. An
/// index build can reject so few, and appended rows would replace the index.
pub const fn vector_shard_prefers_exact_search(shard_rows: u64) -> bool {
    shard_rows <= EXACT_SEARCH_ROWS
}

/// When a search among part of the indexed rows compares the queries with all
/// of them instead of searching the index.
///
/// The constants come from searches of one million 128-dimensional vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorExactSearchRule {
    /// Rule of a graph index.
    Graph {
        /// Number of neighbors per query.
        k: u64,
    },
    /// Rule of an index that searches some of its lists.
    Lists {
        /// Number of neighbors per query.
        k: u64,
        /// Number of lists of the index.
        n_lists: u64,
        /// Number of lists that each query searches.
        n_probes: u64,
    },
}

impl VectorExactSearchRule {
    /// Whether an exact search over `matching_rows` of `dataset_rows` rows
    /// replaces the search of the index.
    pub fn prefers_exact_search(self, matching_rows: u64, dataset_rows: u64) -> bool {
        let limit = match self {
            Self::Graph { k } => k.saturating_mul(dataset_rows) / MAX_GRAPH_SEARCH_LIST,
            Self::Lists { k, n_lists, n_probes } => {
                LIST_CANDIDATES_PER_NEIGHBOR.saturating_mul(k).saturating_mul(n_lists) / n_probes.max(1)
            },
        };
        matching_rows <= limit.max(EXACT_SEARCH_ROWS)
    }

    /// Whether an exact search replaces an index that would be built over the
    /// `matching_rows` rows themselves. Such an index cannot have more lists
    /// than rows.
    pub fn prefers_exact_search_over_new_index(self, matching_rows: u64) -> bool {
        let too_few_rows = matches!(self, Self::Lists { n_lists, .. } if matching_rows < n_lists);
        too_few_rows || self.prefers_exact_search(matching_rows, matching_rows)
    }
}

/// The condition on the row counts, with the names of the call's options.
impl fmt::Display for VectorExactSearchRule {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "matching_rows<=max({EXACT_SEARCH_ROWS}, ")?;
        match self {
            Self::Graph { .. } => write!(formatter, "k*dataset_rows/{MAX_GRAPH_SEARCH_LIST})"),
            Self::Lists { .. } => write!(formatter, "{LIST_CANDIDATES_PER_NEIGHBOR}*k*n_lists/n_probes)"),
        }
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
            | VectorAlgorithmParams::ExactSearch(_)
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

/// Restriction of an index search to part of the indexed rows.
///
/// The relation has one row per dataset row, in dataset order: row `i` decides
/// whether the search may return dataset row `i`. `neighbor_ordinal` counts
/// only the kept rows, so a filtered search numbers its neighbors like a
/// search over the filtered relation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorRowFilter {
    /// Position of the filter relation among the node's inputs.
    pub input: usize,
    /// Boolean column of the relation. Only rows where it is true are kept.
    pub column: String,
}

/// Brute-force search in place of the index search of `replaces`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VectorExactSearchParams {
    /// Dense dataset rows; every row can be a neighbor.
    pub dataset: VectorRelationBinding,
    /// Dense query rows matched against the dataset.
    pub queries: VectorRelationBinding,
    /// Number of neighbors returned per query row.
    pub k: usize,
    /// Distance or similarity used to rank neighbors.
    pub metric: VectorDistanceMetric,
    /// Index algorithm of the call, which defines the accepted vector elements.
    pub replaces: VectorAlgorithm,
}

impl VectorExactSearchParams {
    /// Exact counterpart of `params` over the same relations. Returns `None`
    /// for an algorithm that builds no reusable index.
    pub fn from_params(params: &VectorAlgorithmParams) -> Option<Self> {
        let (dataset, queries, k, metric, replaces) = match params {
            VectorAlgorithmParams::IvfFlat(params) => {
                (&params.dataset, &params.queries, params.k, params.metric, VectorAlgorithm::IvfFlat)
            },
            VectorAlgorithmParams::IvfPq(params) => {
                (&params.dataset, &params.queries, params.k, params.metric, VectorAlgorithm::IvfPq)
            },
            VectorAlgorithmParams::Cagra(params) => {
                (&params.dataset, &params.queries, params.k, params.metric, VectorAlgorithm::Cagra)
            },
            VectorAlgorithmParams::BruteForceKnn(_)
            | VectorAlgorithmParams::ResidentIndexSearch(_)
            | VectorAlgorithmParams::ExactSearch(_)
            | VectorAlgorithmParams::PairwiseDistance(_)
            | VectorAlgorithmParams::TopK(_)
            | VectorAlgorithmParams::KMeans(_)
            | VectorAlgorithmParams::Pca(_) => return None,
        };
        Some(Self { dataset: dataset.clone(), queries: queries.clone(), k, metric, replaces })
    }

    pub(crate) const fn operation(&self) -> CuvsOperation {
        match self.replaces {
            VectorAlgorithm::BruteForceKnn => CuvsOperation::BruteForceKnn,
            VectorAlgorithm::IvfFlat => CuvsOperation::IvfFlat,
            VectorAlgorithm::IvfPq => CuvsOperation::IvfPq,
            VectorAlgorithm::Cagra => CuvsOperation::Cagra,
            VectorAlgorithm::PairwiseDistance => CuvsOperation::PairwiseDistance,
            VectorAlgorithm::TopK => CuvsOperation::TopK,
            VectorAlgorithm::KMeans => CuvsOperation::KMeans,
            VectorAlgorithm::Pca => CuvsOperation::Pca,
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
    push_node(&mut fingerprint, plan, plan.root_id(), Some(&DatasetColumns::for_binding(dataset)), &resident_input)?;
    Ok(SourceRowsetFingerprint::new("vector-dataset", fingerprint))
}

/// Fingerprints the rows that `plan` produces and their order, whatever its
/// output columns are.
///
/// Two plans with equal fingerprints read the same files, row groups and
/// undeleted rows in the same order and keep every row. A native source emits
/// its rows in file order, a projection keeps them and a union concatenates
/// its inputs in order. Row `i` of one output therefore comes from the same
/// table row as row `i` of the other, which is what a [`VectorRowFilter`]
/// requires of the relation that evaluates the predicate.
pub fn vector_rowset_fingerprint<'a>(
    plan: &'a QueryPlan,
    resident_input: impl Fn(&str) -> Option<&'a QueryPlan>,
) -> std::result::Result<SourceRowsetFingerprint, VectorIndexCacheBypass> {
    let mut fingerprint = String::new();
    push_token(&mut fingerprint, "mode", "parquet_vector_rowset");
    push_node(&mut fingerprint, plan, plan.root_id(), None, &resident_input)?;
    Ok(SourceRowsetFingerprint::new("vector-rowset", fingerprint))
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

/// Appends the rowset below `node_id`, and the source columns behind `columns`
/// when the identity covers column values.
fn push_node<'a>(
    output: &mut String,
    plan: &'a QueryPlan,
    node_id: NodeId,
    columns: Option<&DatasetColumns>,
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
            let mapped = columns
                .map(|columns| columns.try_map(|column| projection_source_column(projection, column)))
                .transpose()?;
            push_node(output, plan, projection.input, mapped.as_ref(), resident_input)
        },
        PlanNode::Union(union) => {
            push_token(output, "union.inputs", union.inputs.len());
            for input in &union.inputs {
                let input_schema = plan.node(*input).ok_or(VectorIndexCacheBypass::TransformedInput)?.output_schema();
                // A union binds its inputs by position.
                let mapped = columns
                    .map(|columns| {
                        columns.try_map(|column| {
                            let index = node.output_schema().index_of(column).ok()?;
                            Some(input_schema.fields().get(index)?.name().clone())
                        })
                    })
                    .transpose()?;
                push_node(output, plan, *input, mapped.as_ref(), resident_input)?;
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
    columns: Option<&DatasetColumns>,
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
    let Some(columns) = columns else {
        return Ok(());
    };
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
