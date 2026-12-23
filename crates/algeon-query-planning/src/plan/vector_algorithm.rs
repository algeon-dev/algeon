//! Native vector algorithm IR.
//!
//! The contracts in this module describe relational inputs, algorithm parameters, and result schemas without
//! depending on cuVS. The optional cuVS executor is selected later by the runtime.

use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Schema};

use super::{NEIGHBOR_ORDINAL_COLUMN, NodeId, PassthroughColumns, SchemaRef};

mod brute_force;
mod cagra;
mod common;
mod dataset_shards;
mod definition;
mod ivf_flat;
mod ivf_pq;
mod kmeans;
mod pairwise;
mod pca;
mod resident_index;
mod top_k;

pub use brute_force::VectorBruteForceKnnParams;
pub use cagra::{VectorCagraBuildAlgo, VectorCagraParams, VectorCagraSearchAlgo};
pub use common::{VectorDistanceMetric, VectorRelationBinding, VectorRowIdBinding};
pub use dataset_shards::{
    VectorDatasetShard, vector_dataset_column_bytes, vector_dataset_column_shards, vector_dataset_rows,
    vector_dataset_shards, vector_shard_merge_plan,
};
pub use definition::{
    CUVS_BRUTE_FORCE_KNN_FUNCTION, CUVS_CAGRA_FUNCTION, CUVS_IVF_FLAT_FUNCTION, CUVS_IVF_PQ_FUNCTION,
    CUVS_KMEANS_FUNCTION, CUVS_OPERATION_REGISTRY, CUVS_PAIRWISE_DISTANCE_FUNCTION, CUVS_PCA_FUNCTION,
    CUVS_TOP_K_FUNCTION, CuvsOperation, CuvsOperationDescriptor, CuvsOutputContract, CuvsRelationRole,
    CuvsVectorElementSupport, VectorAlgorithm, canonicalize_cuvs_options,
};
pub use ivf_flat::VectorIvfFlatParams;
pub use ivf_pq::{VectorIvfPqCodebookKind, VectorIvfPqParams};
pub use kmeans::{VectorKMeansInit, VectorKMeansMetric, VectorKMeansParams};
pub use pairwise::VectorPairwiseDistanceParams;
pub use pca::{VectorPcaParams, VectorPcaSolver};
pub use resident_index::{
    ResidentVectorIndexKey, VectorExactSearchParams, VectorExactSearchRule, VectorIndexCacheBypass, VectorIndexSearch,
    VectorResidentIndexSearchParams, VectorRowFilter, vector_dataset_fingerprint, vector_rowset_fingerprint,
    vector_shard_prefers_exact_search,
};
pub use top_k::VectorTopKParams;

/// Algorithm-specific vector parameter payload.
#[derive(Debug, Clone, PartialEq)]
pub enum VectorAlgorithmParams {
    /// Exact brute-force kNN parameters.
    BruteForceKnn(VectorBruteForceKnnParams),
    /// Query-local IVF-Flat search parameters.
    IvfFlat(VectorIvfFlatParams),
    /// Query-local IVF-PQ search parameters.
    IvfPq(VectorIvfPqParams),
    /// Query-local graph search parameters.
    Cagra(VectorCagraParams),
    /// Search of an index that the executor supplies.
    ResidentIndexSearch(VectorResidentIndexSearchParams),
    /// Exact search that replaces an index search over few rows.
    ExactSearch(VectorExactSearchParams),
    /// Pairwise metric values between two relations.
    PairwiseDistance(VectorPairwiseDistanceParams),
    /// Ranked values selected within each input vector.
    TopK(VectorTopKParams),
    /// K-means fit/predict parameters.
    KMeans(VectorKMeansParams),
    /// PCA fit-transform parameters.
    Pca(VectorPcaParams),
}

impl VectorAlgorithmParams {
    /// When this call searches exactly although an index of the unfiltered
    /// dataset exists. Returns `None` for a call that builds no index.
    pub fn exact_search_rule(&self) -> Option<VectorExactSearchRule> {
        match self {
            Self::IvfFlat(params) => Some(VectorExactSearchRule::Lists {
                k: params.k as u64,
                n_lists: params.n_lists.into(),
                n_probes: params.n_probes.into(),
            }),
            Self::IvfPq(params) => Some(VectorExactSearchRule::Lists {
                k: params.k as u64,
                n_lists: params.n_lists.into(),
                n_probes: params.n_probes.into(),
            }),
            Self::Cagra(params) => Some(VectorExactSearchRule::Graph { k: params.k as u64 }),
            Self::BruteForceKnn(_)
            | Self::ResidentIndexSearch(_)
            | Self::ExactSearch(_)
            | Self::PairwiseDistance(_)
            | Self::TopK(_)
            | Self::KMeans(_)
            | Self::Pca(_) => None,
        }
    }

    /// Whether this payload matches the declared algorithm.
    pub const fn supports_algorithm(&self, algorithm: VectorAlgorithm) -> bool {
        let replaced = match self {
            Self::ResidentIndexSearch(params) => Some(params.algorithm()),
            Self::ExactSearch(params) => Some(params.replaces),
            _ => None,
        };
        if let Some(replaced) = replaced {
            return matches!(
                (replaced, algorithm),
                (VectorAlgorithm::IvfFlat, VectorAlgorithm::IvfFlat)
                    | (VectorAlgorithm::IvfPq, VectorAlgorithm::IvfPq)
                    | (VectorAlgorithm::Cagra, VectorAlgorithm::Cagra)
            );
        }
        matches!(
            (self, algorithm),
            (Self::BruteForceKnn(_), VectorAlgorithm::BruteForceKnn)
                | (Self::IvfFlat(_), VectorAlgorithm::IvfFlat)
                | (Self::IvfPq(_), VectorAlgorithm::IvfPq)
                | (Self::Cagra(_), VectorAlgorithm::Cagra)
                | (Self::PairwiseDistance(_), VectorAlgorithm::PairwiseDistance)
                | (Self::TopK(_), VectorAlgorithm::TopK)
                | (Self::KMeans(_), VectorAlgorithm::KMeans)
                | (Self::Pca(_), VectorAlgorithm::Pca)
        )
    }

    /// Dataset of a call that builds an index, or `None` for a call that builds
    /// none.
    pub const fn index_dataset(&self) -> Option<&VectorRelationBinding> {
        match self {
            Self::IvfFlat(params) => Some(&params.dataset),
            Self::IvfPq(params) => Some(&params.dataset),
            Self::Cagra(params) => Some(&params.dataset),
            Self::BruteForceKnn(_)
            | Self::ResidentIndexSearch(_)
            | Self::ExactSearch(_)
            | Self::PairwiseDistance(_)
            | Self::TopK(_)
            | Self::KMeans(_)
            | Self::Pca(_) => None,
        }
    }

    /// Dataset, neighbor count and metric of a nearest-neighbor call as SQL
    /// states it, or `None` for any other call.
    pub const fn neighbor_search(&self) -> Option<(&VectorRelationBinding, usize, VectorDistanceMetric)> {
        match self {
            Self::BruteForceKnn(params) => Some((&params.dataset, params.k, params.metric)),
            Self::IvfFlat(params) => Some((&params.dataset, params.k, params.metric)),
            Self::IvfPq(params) => Some((&params.dataset, params.k, params.metric)),
            Self::Cagra(params) => Some((&params.dataset, params.k, params.metric)),
            Self::ResidentIndexSearch(_)
            | Self::ExactSearch(_)
            | Self::PairwiseDistance(_)
            | Self::TopK(_)
            | Self::KMeans(_)
            | Self::Pca(_) => None,
        }
    }

    /// Visit relation bindings in stable semantic execution order.
    pub fn relation_bindings(&self) -> Box<dyn Iterator<Item = &VectorRelationBinding> + '_> {
        match self {
            Self::BruteForceKnn(params) => Box::new([&params.dataset, &params.queries].into_iter()),
            Self::IvfFlat(params) => Box::new([&params.dataset, &params.queries].into_iter()),
            Self::IvfPq(params) => Box::new([&params.dataset, &params.queries].into_iter()),
            Self::Cagra(params) => Box::new([&params.dataset, &params.queries].into_iter()),
            Self::PairwiseDistance(params) => Box::new([&params.x, &params.y].into_iter()),
            Self::ResidentIndexSearch(params) => Box::new(std::iter::once(&params.queries)),
            Self::ExactSearch(params) => Box::new([&params.dataset, &params.queries].into_iter()),
            Self::TopK(params) => Box::new(std::iter::once(&params.input)),
            Self::KMeans(params) => Box::new(std::iter::once(&params.input).chain(params.initial_centroids.iter())),
            Self::Pca(params) => Box::new(std::iter::once(&params.input)),
        }
    }
}

/// Native vector algorithm specification.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorAlgorithmSpec {
    /// Algorithm to execute.
    pub algorithm: VectorAlgorithm,
    /// Algorithm-specific relation and scalar parameters.
    pub params: VectorAlgorithmParams,
    /// Explicit relational output schema.
    pub output_schema: SchemaRef,
    /// Dataset rows that an index search may return; `None` returns any row.
    pub row_filter: Option<VectorRowFilter>,
    /// Input columns that the result repeats after the algorithm's own columns.
    pub passthrough: Vec<PassthroughColumns>,
}

impl VectorAlgorithmSpec {
    /// Construct a vector algorithm specification.
    pub fn new(algorithm: VectorAlgorithm, params: VectorAlgorithmParams, output_schema: SchemaRef) -> Self {
        assert!(params.supports_algorithm(algorithm), "vector algorithm and parameter variant must match");
        Self { algorithm, params, output_schema, row_filter: None, passthrough: Vec::new() }
    }

    /// Restricts an index search to the dataset rows that `row_filter` keeps.
    pub fn with_row_filter(mut self, row_filter: VectorRowFilter) -> Self {
        self.row_filter = Some(row_filter);
        self
    }

    /// Repeats `passthrough` in the result, whose schema already has the columns.
    pub fn with_passthrough(mut self, passthrough: Vec<PassthroughColumns>) -> Self {
        self.passthrough = passthrough;
        self
    }

    /// Input positions of the relations, of the row filter and of a relation
    /// that only holds passthrough columns.
    pub(crate) fn input_ordinals(&self) -> impl Iterator<Item = usize> + '_ {
        self.algorithm_input_ordinals().chain(
            self.passthrough
                .iter()
                .map(|part| part.input)
                .filter(|input| self.algorithm_input_ordinals().all(|other| other != *input)),
        )
    }

    fn algorithm_input_ordinals(&self) -> impl Iterator<Item = usize> + '_ {
        self.params
            .relation_bindings()
            .map(|binding| binding.input)
            .chain(self.row_filter.iter().map(|row_filter| row_filter.input))
    }

    /// Whether the relation at `input` only holds passthrough columns.
    pub(crate) fn only_passes_through(&self, input: usize) -> bool {
        self.algorithm_input_ordinals().all(|other| other != input)
            && self.passthrough.iter().any(|part| part.input == input)
    }
}

/// Native vector algorithm operation over one or more relation inputs.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorAlgorithmNode {
    /// Relation inputs; each relation binding names its relation by its
    /// position here.
    pub inputs: Vec<NodeId>,
    /// Typed algorithm specification.
    pub spec: VectorAlgorithmSpec,
}

impl VectorAlgorithmNode {
    /// Output schema declared by the vector algorithm specification.
    pub fn output_schema(&self) -> &SchemaRef {
        &self.spec.output_schema
    }
}

/// Stable relational result schema for nearest-neighbor search.
pub fn vector_knn_output_schema(query_id_type: DataType, neighbor_id_type: DataType) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("query_ordinal", DataType::UInt64, false),
        Field::new("query_id", query_id_type, false),
        Field::new(NEIGHBOR_ORDINAL_COLUMN, DataType::UInt64, false),
        Field::new("neighbor_id", neighbor_id_type, false),
        Field::new("rank", DataType::UInt32, false),
        Field::new("distance", DataType::Float32, false),
    ]))
}

/// Stable long-form row-major pairwise metric result.
pub fn vector_pairwise_distance_output_schema(
    x_id_type: DataType,
    y_id_type: DataType,
    distance_type: DataType,
) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("x_ordinal", DataType::UInt64, false),
        Field::new("x_id", x_id_type, false),
        Field::new("y_ordinal", DataType::UInt64, false),
        Field::new("y_id", y_id_type, false),
        Field::new("distance", distance_type, false),
    ]))
}

/// Stable ranked selection result schema.
pub fn vector_top_k_output_schema(id_type: DataType) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("row_ordinal", DataType::UInt64, false),
        Field::new("id", id_type, false),
        Field::new("rank", DataType::UInt32, false),
        Field::new("position", DataType::Int64, false),
        Field::new("value", DataType::Float32, false),
    ]))
}

/// Stable relational result schema for K-means row assignments.
pub fn vector_kmeans_output_schema(row_id_type: DataType) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("row_ordinal", DataType::UInt64, false),
        Field::new("id", row_id_type, false),
        Field::new("cluster_id", DataType::Int32, false),
    ]))
}

/// Stable relational result schema for PCA transformed rows.
pub fn vector_pca_output_schema(row_id_type: DataType, n_components: usize) -> SchemaRef {
    let mut fields = Vec::with_capacity(n_components.saturating_add(2));
    fields.push(Field::new("row_ordinal", DataType::UInt64, false));
    fields.push(Field::new("id", row_id_type, false));
    fields.extend((0..n_components).map(|index| Field::new(format!("pc_{index}"), DataType::Float32, false)));
    Arc::new(Schema::new(fields))
}
