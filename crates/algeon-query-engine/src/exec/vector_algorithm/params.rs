//! Conversion of planned vector parameters to cuVS parameters.

use cuvs::{
    CagraBuildAlgo, CagraIndexParams, CagraSearchAlgo, CagraSearchParams, DistanceMetric, IvfFlatIndexParams,
    IvfFlatSearchParams, IvfPqCodebookKind, IvfPqIndexParams, IvfPqSearchParams,
};
use query_planning::plan::{
    VectorCagraBuildAlgo, VectorCagraParams, VectorCagraSearchAlgo, VectorDistanceMetric, VectorIvfFlatParams,
    VectorIvfPqCodebookKind, VectorIvfPqParams,
};

/// `lists`, or one list per row for a dataset shard with fewer rows. A whole
/// dataset with fewer rows than lists is rejected before.
fn lists_within(lists: u32, rows: usize) -> u32 {
    u32::try_from(rows).map_or(lists, |rows| lists.min(rows))
}

pub(super) fn ivf_flat_index_params(params: &VectorIvfFlatParams, rows: usize) -> IvfFlatIndexParams {
    let mut build = IvfFlatIndexParams::new(distance_metric(params.metric), lists_within(params.n_lists, rows));
    build.kmeans_n_iters = params.kmeans_n_iters;
    build.kmeans_trainset_fraction = params.kmeans_trainset_fraction;
    build
}

pub(super) fn ivf_pq_index_params(params: &VectorIvfPqParams, rows: usize) -> IvfPqIndexParams {
    let mut build = IvfPqIndexParams::new(distance_metric(params.metric), lists_within(params.n_lists, rows));
    build.kmeans_n_iters = params.kmeans_n_iters;
    build.kmeans_trainset_fraction = params.kmeans_trainset_fraction;
    build.pq_dim = params.pq_dim;
    build.pq_bits = params.pq_bits;
    build.codebook_kind = match params.codebook_kind {
        VectorIvfPqCodebookKind::PerSubspace => IvfPqCodebookKind::PerSubspace,
        VectorIvfPqCodebookKind::PerCluster => IvfPqCodebookKind::PerCluster,
    };
    build
}

pub(super) fn cagra_index_params(params: &VectorCagraParams) -> CagraIndexParams {
    let mut build = CagraIndexParams::new(distance_metric(params.metric));
    build.graph_degree = params.graph_degree as usize;
    build.intermediate_graph_degree = params.intermediate_graph_degree as usize;
    build.build_algo = match params.build_algo {
        VectorCagraBuildAlgo::IvfPq => CagraBuildAlgo::IvfPq,
        VectorCagraBuildAlgo::NnDescent => CagraBuildAlgo::NnDescent,
    };
    build
}

pub(super) fn ivf_flat_search_params(n_probes: u32, rows: usize) -> IvfFlatSearchParams {
    IvfFlatSearchParams { n_probes: lists_within(n_probes, rows) }
}

pub(super) fn ivf_pq_search_params(n_probes: u32, rows: usize) -> IvfPqSearchParams {
    IvfPqSearchParams { n_probes: lists_within(n_probes, rows) }
}

pub(super) fn cagra_search_params(
    itopk_size: u32,
    search_width: u32,
    max_iterations: u32,
    search_algo: VectorCagraSearchAlgo,
) -> CagraSearchParams {
    CagraSearchParams {
        itopk_size: itopk_size as usize,
        search_width: search_width as usize,
        max_iterations: max_iterations as usize,
        search_algo: cagra_search_algo(search_algo),
    }
}

const fn cagra_search_algo(algo: VectorCagraSearchAlgo) -> CagraSearchAlgo {
    match algo {
        VectorCagraSearchAlgo::Auto => CagraSearchAlgo::Auto,
        VectorCagraSearchAlgo::SingleCta => CagraSearchAlgo::SingleCta,
        VectorCagraSearchAlgo::MultiCta => CagraSearchAlgo::MultiCta,
        VectorCagraSearchAlgo::MultiKernel => CagraSearchAlgo::MultiKernel,
    }
}

pub(super) fn distance_metric(metric: VectorDistanceMetric) -> DistanceMetric {
    match metric {
        VectorDistanceMetric::SqEuclidean => DistanceMetric::L2Expanded,
        VectorDistanceMetric::Euclidean => DistanceMetric::L2SqrtExpanded,
        VectorDistanceMetric::Cosine => DistanceMetric::CosineExpanded,
        VectorDistanceMetric::InnerProduct => DistanceMetric::InnerProduct,
    }
}
