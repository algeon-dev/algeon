use std::{collections::BTreeMap, time::Instant};

use query_planning::plan::{GraphAlgorithm, GraphAlgorithmNode, GraphAlgorithmSpec};
use query_runtime::{
    metrics::GraphAlgorithmRuntimeMetrics, observability::graph_observation::GraphMeasuredPeakProvenance,
    runtime::GpuCacheOutcome,
};

use crate::exec::{
    CudfSortOptions, DataFrame, Exec, ExecutionContext, ExecutionMetrics, GpuDataFrame, NodeId, QueryError,
    QueryErrorCode, Result, col, cudf_dtype_from_arrow_type, cudf_query_error, cudf_unsupported_type_error,
    nvtx::{NvtxRange, graph_build_range},
};

pub(in crate::exec) mod bounded_betweenness;
mod centrality;
mod community;
pub(in crate::exec) mod diagnostics;
mod empty_input;
pub(in crate::exec) mod graph_build;
pub(in crate::exec) mod graph_builder;
mod layout;
mod params;
mod similarity;
pub(in crate::exec) mod statistics;
mod structure;
mod traversal;
mod validation;
mod vertex_width;

use bounded_betweenness::{RuntimeGraphSpecResolution, resolve_runtime_graph_spec_for_execution};
use centrality::{
    execute_betweenness_centrality, execute_edge_betweenness_centrality, execute_eigenvector_centrality, execute_hits,
    execute_katz_centrality, execute_pagerank, execute_personalized_pagerank,
};
use community::{execute_ecg, execute_leiden, execute_louvain, execute_spectral_modularity_maximization};
use diagnostics::{
    boundary_delta, graph_algorithm_metadata_with_null_drops, graph_algorithm_parameters, map_cugraph_error,
    normalize_graph_result_schema,
};
use empty_input::{empty_graph_execution_result, empty_graph_result_frame, resolve_empty_graph_input};
use graph_build::{project_edge_list, run_with_uncached_cugraph_graph, table_graph_options};
use graph_builder::{run_with_accounted_resident_cugraph_graph, run_with_cugraph_graph};
use layout::execute_force_atlas2;
use params::{
    betweenness_centrality_params, bfs_params, degree_type_to_cugraph, ecg_params, edge_betweenness_centrality_params,
    eigenvector_centrality_params, force_atlas2_params, hits_params, k_core_params, katz_centrality_params,
    leiden_params, louvain_params, pagerank_params, personalized_pagerank_params, similarity_params,
    spectral_clustering_params, sssp_params,
};
use similarity::execute_similarity;
use structure::{
    execute_core_number, execute_degrees_all, execute_in_degrees_all, execute_k_core, execute_minimum_spanning_tree,
    execute_out_degrees_all, execute_strongly_connected_components, execute_triangle_count_all,
    execute_weakly_connected_components, rename_result_columns,
};
use traversal::{execute_bfs, execute_sssp};
pub(in crate::exec) use validation::validate_summed_duplicate_weights;
use validation::{EdgeColumnRole, validate_edge_column, validate_edge_weights};
#[cfg(test)]
pub(in crate::exec) use vertex_width::narrow_id_columns;
use vertex_width::{narrow_graph_vertex_ids, restore_declared_vertex_type};

pub(in crate::exec) fn graph_empty_input_prevalidated(
    context: &ExecutionContext,
    node: &GraphAlgorithmNode,
    sanitized_edges: &DataFrame,
    side_inputs: &BTreeMap<usize, GpuDataFrame>,
    input_rows: u64,
    sanitized_input_rows: u64,
) -> Result<bool> {
    resolve_empty_graph_input(context, node, sanitized_edges, side_inputs, input_rows, sanitized_input_rows)
        .map(|result| result.is_some())
}

#[expect(
    clippy::too_many_arguments,
    reason = "native cuDF/cuGraph/cuVS call parameters stay explicit at the FFI boundary"
)]
pub(in crate::exec) fn execute_graph_algorithm_sanitized(
    context: &ExecutionContext,
    node_id: NodeId,
    node: &GraphAlgorithmNode,
    runtime_spec: RuntimeGraphSpecResolution,
    input: GpuDataFrame,
    side_inputs: BTreeMap<usize, GpuDataFrame>,
    input_rows: u64,
    input_columns: u64,
    null_edge_rows_dropped: u64,
    empty_input_prevalidated: bool,
    metrics: &ExecutionMetrics,
) -> Result<GpuDataFrame> {
    let boundary_before = metrics.boundary();
    let timer = Instant::now();
    let result = if empty_input_prevalidated {
        resolve_empty_graph_input(context, node, input.frame(), &side_inputs, input_rows, input.num_rows() as u64)?
            .expect("prevalidated empty graph input must resolve to an empty result")
    } else {
        let runtime_spec = match runtime_spec {
            RuntimeGraphSpecResolution::Unresolved => {
                resolve_runtime_graph_spec_for_execution(&context.runtime()?, input.frame(), &node.spec)?
            },
            runtime_spec => runtime_spec,
        };
        let spec = runtime_spec.spec_or(&node.spec);
        let executor = graph_algorithm_executor(spec.algorithm)?;
        validate_edge_weights(context, spec, input.frame())?;
        let inputs = GraphAlgorithmExecutionInputs { edge_list: input, side_inputs };
        let (narrowed_spec, inputs) = narrow_graph_vertex_ids(context, spec, inputs)?;
        // This is the first call that can enter the native graph algorithm.
        // Earlier staging and runtime-spec resolution must not classify an
        // attempt as physical graph execution.
        metrics.record_graph_claim_calibration_algorithm_started(node_id, spec.algorithm);
        let outcome = match &narrowed_spec {
            Some(narrowed_spec) => {
                executor(context, narrowed_spec, inputs).and_then(|result| restore_declared_vertex_type(result, spec))
            },
            None => executor(context, spec, inputs),
        };
        match outcome {
            Ok(result) => result,
            Err(error) => {
                record_graph_claim_peak_on_error(
                    metrics,
                    node_id,
                    node.spec.algorithm,
                    error.context().graph_cache_scope_peak_bytes,
                );
                return Err(error);
            },
        }
    };
    let elapsed = timer.elapsed();
    metrics.add_operator_time(elapsed);

    let gpu = GpuDataFrame::new(result.frame);
    let output_device_bytes = gpu.device_allocated_size_bytes().ok();
    let (measured_graph_peak_bytes, measured_peak_provenance) = graph_peak_measurement(result.cache_scope_peak_bytes);
    let graph_peak_bytes = measured_graph_peak_bytes;
    metrics.record_graph_claim_calibration_measurement(
        node_id,
        node.spec.algorithm,
        measured_graph_peak_bytes,
        measured_peak_provenance,
    );
    let boundary_delta = boundary_delta(&boundary_before, &metrics.boundary());
    metrics.record_graph_algorithm_runtime(GraphAlgorithmRuntimeMetrics {
        query_id: None,
        node_id: node_id.to_string(),
        algorithm: node.spec.algorithm.as_str().to_string(),
        runtime_outcome: "succeeded".to_string(),
        input_boundary: "gpu_resident".to_string(),
        output_boundary: "gpu_resident".to_string(),
        construction_policy: node.spec.graph_options.policy.as_str().to_string(),
        source_column: node.spec.edge_columns.source.clone(),
        destination_column: node.spec.edge_columns.destination.clone(),
        weight_column: node.spec.edge_columns.weight.clone(),
        directed: node.spec.graph_options.directed,
        renumber: node.spec.graph_options.renumber,
        algorithm_parameters: graph_algorithm_parameters(&node.spec.params),
        algorithm_metadata: graph_algorithm_metadata_with_null_drops(result.algorithm_metadata, null_edge_rows_dropped),
        input_rows,
        input_columns,
        output_rows: gpu.num_rows() as u64,
        output_columns: gpu.num_columns() as u64,
        output_device_bytes,
        graph_peak_bytes,
        elapsed_ns: elapsed.as_nanos() as u64,
        gpu_resident_input_handoffs: boundary_delta.gpu_resident_input_handoffs,
        host_to_device_uploads: boundary_delta.host_to_device_uploads,
        device_to_host_materializations: boundary_delta.device_to_host_materializations,
        resident_cache: result.resident_cache,
    });
    Ok(gpu)
}

fn graph_peak_measurement(cache_scope_high_water_bytes: Option<u64>) -> (Option<u64>, GraphMeasuredPeakProvenance) {
    match cache_scope_high_water_bytes {
        Some(peak) => (Some(peak), GraphMeasuredPeakProvenance::CacheScopeHighWater),
        None => (None, GraphMeasuredPeakProvenance::Unavailable),
    }
}

fn record_graph_claim_peak_on_error(
    metrics: &ExecutionMetrics,
    node_id: NodeId,
    algorithm: GraphAlgorithm,
    cache_scope_peak_bytes: Option<u64>,
) {
    let (measured_peak_bytes, measured_peak_provenance) = graph_peak_measurement(cache_scope_peak_bytes);
    metrics.record_graph_claim_calibration_measurement(
        node_id,
        algorithm,
        measured_peak_bytes,
        measured_peak_provenance,
    );
}

// Common return envelope for algorithm-specific cuGraph executors.
pub(super) struct GraphAlgorithmExecutionResult {
    pub(super) frame: DataFrame,
    pub(super) algorithm_metadata: String,
    /// Exact high-water bytes from the exclusive resident-cache allocation
    /// scope, when this physical execution used a resident graph runtime.
    /// It is intentionally absent for ordinary attempt-runtime executions.
    pub(super) cache_scope_peak_bytes: Option<u64>,
    /// How the resident graph cache served the execution. `None` for an
    /// executor that does not use the cache.
    pub(super) resident_cache: Option<GpuCacheOutcome>,
}

// Shared graph inputs after edge-list preparation and side-input materialization.
#[derive(Clone)]
pub(super) struct GraphAlgorithmExecutionInputs {
    pub(super) edge_list: GpuDataFrame,
    pub(super) side_inputs: BTreeMap<usize, GpuDataFrame>,
}

type GraphAlgorithmExecutor =
    fn(&ExecutionContext, &GraphAlgorithmSpec, GraphAlgorithmExecutionInputs) -> Result<GraphAlgorithmExecutionResult>;

const GRAPH_ALGORITHM_EXECUTORS: &[(GraphAlgorithm, GraphAlgorithmExecutor)] = &[
    (GraphAlgorithm::PageRank, execute_pagerank),
    (GraphAlgorithm::PersonalizedPageRank, execute_personalized_pagerank),
    (GraphAlgorithm::Bfs, execute_bfs),
    (GraphAlgorithm::Louvain, execute_louvain),
    (GraphAlgorithm::EigenvectorCentrality, execute_eigenvector_centrality),
    (GraphAlgorithm::KatzCentrality, execute_katz_centrality),
    (GraphAlgorithm::Hits, execute_hits),
    (GraphAlgorithm::BetweennessCentrality, execute_betweenness_centrality),
    (GraphAlgorithm::EdgeBetweennessCentrality, execute_edge_betweenness_centrality),
    (GraphAlgorithm::Sssp, execute_sssp),
    (GraphAlgorithm::DegreesAll, execute_degrees_all),
    (GraphAlgorithm::InDegreesAll, execute_in_degrees_all),
    (GraphAlgorithm::OutDegreesAll, execute_out_degrees_all),
    (GraphAlgorithm::WeaklyConnectedComponents, execute_weakly_connected_components),
    (GraphAlgorithm::StronglyConnectedComponents, execute_strongly_connected_components),
    (GraphAlgorithm::TriangleCountAll, execute_triangle_count_all),
    (GraphAlgorithm::CoreNumber, execute_core_number),
    (GraphAlgorithm::KCore, execute_k_core),
    (GraphAlgorithm::MinimumSpanningTree, execute_minimum_spanning_tree),
    (GraphAlgorithm::Leiden, execute_leiden),
    (GraphAlgorithm::Ecg, execute_ecg),
    (GraphAlgorithm::SpectralModularityMaximization, execute_spectral_modularity_maximization),
    (GraphAlgorithm::ForceAtlas2, execute_force_atlas2),
    (GraphAlgorithm::Jaccard, execute_similarity),
    (GraphAlgorithm::Sorensen, execute_similarity),
    (GraphAlgorithm::Overlap, execute_similarity),
    (GraphAlgorithm::Cosine, execute_similarity),
];

fn graph_algorithm_executor(algorithm: GraphAlgorithm) -> Result<GraphAlgorithmExecutor> {
    GRAPH_ALGORITHM_EXECUTORS
        .iter()
        .find(|(registered, _)| *registered == algorithm)
        .map(|(_, executor)| *executor)
        .ok_or_else(|| {
            QueryError::new(
                QueryErrorCode::Internal,
                "query_engine.graph_algorithm.executor_lookup",
                "graph algorithm executor table is missing a registered variant",
            )
            .with_fact("algorithm", algorithm.as_str())
        })
}

#[cfg(test)]
mod graph_peak_measurement_tests {
    use query_planning::plan::{GraphAlgorithm, NodeId};
    use query_runtime::observability::graph_observation::GraphMeasuredPeakProvenance;

    use super::record_graph_claim_peak_on_error;
    use crate::exec::ExecutionMetrics;

    #[test]
    fn graph_claim_error_records_the_measured_cache_scope_peak() {
        let node_id = NodeId::from_index_for_test(7);
        let metrics = ExecutionMetrics::detached("graph-claim-error");
        metrics.record_graph_claim_calibration(node_id, GraphAlgorithm::PageRank);

        record_graph_claim_peak_on_error(&metrics, node_id, GraphAlgorithm::PageRank, Some(1_536));

        let metrics = metrics.snapshot();
        let row = &metrics.graph_claim_calibration_rows[0];
        assert_eq!(row.measured_peak_bytes, Some(1_536));
        assert_eq!(row.measured_peak_provenance, GraphMeasuredPeakProvenance::CacheScopeHighWater);
        assert_eq!(metrics.max_task_observed_peak_bytes, Some(1_536));
    }

    #[test]
    fn graph_claim_error_without_any_measurement_stays_unavailable() {
        let node_id = NodeId::from_index_for_test(8);
        let metrics = ExecutionMetrics::detached("graph-claim-incomplete-error");
        metrics.record_graph_claim_calibration(node_id, GraphAlgorithm::PageRank);

        record_graph_claim_peak_on_error(&metrics, node_id, GraphAlgorithm::PageRank, None);

        let metrics = metrics.snapshot();
        let row = &metrics.graph_claim_calibration_rows[0];
        assert_eq!(row.measured_peak_bytes, None);
        assert_eq!(row.measured_peak_provenance, GraphMeasuredPeakProvenance::Unavailable);
    }
}
