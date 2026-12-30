use std::collections::BTreeMap;
#[cfg(feature = "test-hooks")]
use std::sync::{Mutex, PoisonError};

#[cfg(feature = "test-hooks")]
use cudf::ReservationUsage;
use cudf::{CudfType, Series, TypeId};
use cuvs::{
    BruteForceIndex, CagraIndex, CuvsResources, DeviceBuffer, DeviceElement, IvfFlatIndex, IvfPqIndex, KMeansElement,
    KMeansInit, KMeansMetric, KMeansModel, KMeansParams, MatrixLayout, PairwiseElement, PcaOutputBuffers, PcaParams,
    PcaSolver, ValidatedDeviceTensor, fit_transform_owned, pairwise_distance_into, select_k_into,
};
use query_planning::{
    capability::VectorInputRole,
    error::RAPIDS_LIBRARY_FACT,
    plan::{
        NEIGHBOR_ORDINAL_COLUMN, PassthroughColumns, QueryPlan, VectorAlgorithm, VectorAlgorithmNode,
        VectorAlgorithmParams, VectorDistanceMetric, VectorExactSearchParams, VectorIndexCacheBypass,
        VectorIndexSearch, VectorKMeansInit, VectorKMeansMetric, VectorKMeansParams, VectorPairwiseDistanceParams,
        VectorPcaParams, VectorPcaSolver, VectorRelationBinding, VectorTopKParams, vector_shard_prefers_exact_search,
    },
};
use query_runtime::{
    metrics::{VectorExactSearch, VectorIndexCacheOutcome, VectorIndexCacheRow},
    observability::{RuntimeOperatorStageGuard, RuntimeOperatorStageKind, stage_context_from_execution},
    runtime::cache::resident_vector_index::{ResidentVectorIndexBuildClaim, ResidentVectorIndexLease},
};

use super::{
    EXECUTE_OPERATION, NATIVE_OPERATION,
    assembly::{
        KnnAssemblyParams, assemble_kmeans_output, assemble_knn_output, assemble_pairwise_distance_output,
        assemble_pca_output, assemble_top_k_output,
    },
    params::{
        cagra_index_params, cagra_search_params, distance_metric, ivf_flat_index_params, ivf_flat_search_params,
        ivf_pq_index_params, ivf_pq_search_params,
    },
    resident_index::{ResidentIndexBuild, resident_index},
    row_filter::KeptRows,
    tensor::{
        relation_element, require_vector_element, tensor_dimension, unsupported_vector_element,
        with_owned_relation_matrix, with_relation_tensor, with_search_tensor,
    },
    vector_identity,
};
use crate::exec::{
    ExecutionContext, ExecutionMetrics, GpuDataFrame, NodeId, QueryError, QueryErrorCode, ResidentVectorIndexUse,
    Result, VectorSearchInputs, VectorSearchShard, cudf_query_error, cuvs_query_error,
    dense_relation::{
        DenseRelationInputs, FeatureRule, RelationColumns, VECTOR_OPERATIONS, checked_output_rows,
        locate_rejected_input, matrix_bytes_for, rejects_relation_rows, relation_dimension, relation_id_series_for,
        relation_input_for, require_null_free_relation, size_overflow_for,
    },
    invalid_node_reference,
    passthrough::{append_passthrough_columns, passthrough_series},
};

macro_rules! dispatch_element {
    ($element:expr, $node_id:expr, $algorithm:expr, [$($id:pat => $ty:ty),+ $(,)?], |$type_name:ident| $body:block) => {
        match $element {
            $($id => { type $type_name = $ty; $body },)+
            actual => Err(unsupported_vector_element($node_id, $algorithm, "input", Some(actual))),
        }
    };
}

fn require_matching_elements(left: TypeId, right: TypeId, node_id: NodeId, algorithm: VectorAlgorithm) -> Result<()> {
    if left != right {
        return Err(vector_input_error(
            node_id,
            algorithm,
            "vector_element_type_mismatch",
            "vector relation element types must match at execution",
        )
        .with_fact("left_element", left.name())
        .with_fact("right_element", right.name()));
    }
    Ok(())
}

/// Version of the loaded cuVS library, checked against the bindings.
pub(super) fn native_cuvs_version() -> Result<(u16, u16, u16)> {
    cuvs_sys::validate_runtime_version().map_err(|error| {
        QueryError::new(
            QueryErrorCode::RapidsDependencyFailure,
            EXECUTE_OPERATION,
            "failed to validate the native cuVS runtime version",
        )
        .with_fact(RAPIDS_LIBRARY_FACT, "cuvs")
        .with_source(error)
    })
}

pub(in crate::exec) fn execute_vector_algorithm(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    node: &VectorAlgorithmNode,
    inputs: &BTreeMap<NodeId, GpuDataFrame>,
    vector_search: VectorSearchInputs,
    metrics: &ExecutionMetrics,
) -> Result<GpuDataFrame> {
    context.check_cancellation(EXECUTE_OPERATION)?;
    let VectorSearchInputs { index: vector_index, shard, exact_search } = vector_search;
    let mut inputs = DenseRelationInputs::new(&node.inputs, inputs);
    let relations = || node.spec.params.relation_bindings().map(|binding| relation_columns(node, binding));
    // A rejected value outside the filter does not concern the query, so the
    // dataset of a filtered call is checked where its rows are read.
    let filtered_dataset = node.spec.row_filter.as_ref().and_then(|_| node.spec.params.index_dataset());
    for relation in
        relations().filter(|relation| filtered_dataset.is_none_or(|dataset| dataset.input != relation.input))
    {
        require_null_free_relation(&VECTOR_OPERATIONS, inputs, node_id, node.spec.algorithm.as_str(), relation)?;
    }
    // Vector operators do not have an independent workspace estimate. Use
    // the context's allocation member for the boundary: the live member makes
    // cuVS's device-current temporaries domain-accounted before resources are
    // constructed, and remains attached through all cuVS calls below.
    let budget_bytes = context.device_budget_bytes();
    let budget = usize::try_from(budget_bytes).map_err(|_error| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            EXECUTE_OPERATION,
            "vector execution budget exceeds platform usize range",
        )
        .with_fact("budget_bytes", budget_bytes)
    })?;
    let domain_token =
        context.execution_budget_token(cudf::ExecutionBudgetRequest::new(budget).with_boundary("vector_algorithm"))?;
    let runtime = context.shared_runtime()?;
    let resources = CuvsResources::for_runtime(runtime).map_err(|error| {
        cuvs_query_error(EXECUTE_OPERATION, "failed to create query-local cuVS resources", error)
            .with_fact("node_id", node_id)
            .with_fact("algorithm", node.spec.algorithm.as_str())
    })?;
    // The pool guard remains live through native index destruction and output assembly.
    let _pool_coverage = resources.stream_pool_coverage(Some(domain_token.stream_reservation())).map_err(|error| {
        cuvs_query_error(EXECUTE_OPERATION, "failed to cover cuVS stream pool allocations", error)
            .with_fact("node_id", node_id)
            .with_fact("algorithm", node.spec.algorithm.as_str())
    })?;
    let native_version = native_cuvs_version()
        .map_err(|error| error.with_fact("node_id", node_id).with_fact("algorithm", node.spec.algorithm.as_str()))?;

    // Every path below packs a relation, and packing applies the feature rule of `relations`.
    let locate_input_error = |inputs, error| {
        locate_rejected_input(
            &VECTOR_OPERATIONS,
            resources.runtime(),
            plan,
            inputs,
            node_id,
            node.spec.algorithm.as_str(),
            relations(),
            error,
        )
    };
    let kept_rows = node
        .spec
        .row_filter
        .as_ref()
        .map(|row_filter| KeptRows::from_input(context, inputs, node_id, row_filter))
        .transpose()?;
    let resident_index = match vector_index {
        Some(ResidentVectorIndexUse::Search { index, loaded }) => {
            metrics.recorder().record_vector_index_cache(VectorIndexCacheRow {
                outcome: if loaded { VectorIndexCacheOutcome::Loaded } else { VectorIndexCacheOutcome::Hit },
                shard: shard.map(|shard| shard.position),
                row_filter: kept_rows.as_ref().map(KeptRows::counts),
                exact_search,
                evicted_bytes: index.evicted_bytes(),
            });
            Some(index)
        },
        Some(ResidentVectorIndexUse::Build(claim)) => build_resident_index(
            context,
            plan,
            node_id,
            node,
            inputs,
            kept_rows.as_ref(),
            shard,
            exact_search,
            native_version,
            claim,
            metrics,
        )
        .map_err(|error| locate_input_error(inputs, error))?,
        None => None,
    };
    // The search gathers the columns of a dataset itself, because only it knows
    // the searched rows. Every other ordinal numbers the rows of its relation.
    let repeat_columns = |inputs, output| {
        let parts = node.spec.passthrough.iter().filter(|part| part.ordinal != NEIGHBOR_ORDINAL_COLUMN);
        append_passthrough_columns(context, &VECTOR_OPERATIONS, inputs, node_id, parts, output)
    };
    let dataset_columns = node.spec.passthrough.iter().find(|part| part.ordinal == NEIGHBOR_ORDINAL_COLUMN);
    if let Some(lease) = resident_index {
        return search_resident_index(
            context,
            plan,
            node_id,
            node,
            inputs,
            kept_rows.as_ref(),
            shard,
            &resources,
            native_version,
            lease,
            dataset_columns,
        )
        .and_then(|output| repeat_columns(inputs, output))
        .map_err(|error| locate_input_error(inputs, error));
    }
    // A query-local index covers only the rows that the call selects.
    let mut first_ordinal = shard.map_or(0, |shard| shard.first_row);
    let selected_dataset = match (&kept_rows, filtered_dataset) {
        (Some(kept_rows), Some(dataset)) => {
            let rows = relation_input_for(&VECTOR_OPERATIONS, inputs, dataset.input, node_id, "dataset")?;
            let kept_rows = kept_rows.of_shard(context, shard, rows.num_rows())?;
            first_ordinal = kept_rows.preceding();
            Some((dataset, kept_rows.select(context, rows)?))
        },
        _ => None,
    };
    if let Some((dataset, selected)) = &selected_dataset {
        inputs = inputs.with_relation(dataset.input, selected);
        let algorithm = node.spec.algorithm.as_str();
        require_null_free_relation(&VECTOR_OPERATIONS, inputs, node_id, algorithm, relation_columns(node, dataset))?;
    }

    let exact_shard = match (shard, node.spec.params.index_dataset()) {
        (Some(_), Some(dataset)) => {
            let rows = relation_input_for(&VECTOR_OPERATIONS, inputs, dataset.input, node_id, "dataset")?.num_rows();
            VectorExactSearchParams::from_params(&node.spec.params)
                .filter(|_| vector_shard_prefers_exact_search(rows as u64))
                .map(VectorAlgorithmParams::ExactSearch)
        },
        _ => None,
    };
    let result = match exact_shard.as_ref().unwrap_or(&node.spec.params) {
        VectorAlgorithmParams::ResidentIndexSearch(_) => Err(QueryError::new(
            QueryErrorCode::InternalInvariantViolation,
            EXECUTE_OPERATION,
            "a resident-index search ran without its index",
        )
        .with_fact("node_id", node_id)
        .with_fact("reason", "resident_vector_index_missing")),
        VectorAlgorithmParams::BruteForceKnn(params) => {
            require_vector_element::<f32>(
                relation_element(plan, inputs, &params.dataset, node_id, VectorAlgorithm::BruteForceKnn, "dataset")?,
                node_id,
                VectorAlgorithm::BruteForceKnn,
                "dataset",
            )?;
            execute_knn(
                context,
                plan,
                node_id,
                KnnExecutionOptions {
                    dataset: &params.dataset,
                    dataset_columns,
                    queries: &params.queries,
                    k: params.k,
                    metric: params.metric,
                    algorithm: VectorAlgorithm::BruteForceKnn,
                    n_lists: None,
                    first_ordinal,
                    missing_neighbor: None,
                    build_and_search: |dataset: &ValidatedDeviceTensor<'_, f32>,
                                       queries: &ValidatedDeviceTensor<'_, f32>,
                                       k,
                                       output_rows| {
                        run_knn_native(
                            context,
                            node_id,
                            VectorAlgorithm::BruteForceKnn,
                            &resources,
                            native_version,
                            dataset,
                            queries,
                            output_rows,
                            || BruteForceIndex::build(&resources, dataset, distance_metric(params.metric)),
                            |index, neighbors, distances| {
                                index.search_into(queries, k, neighbors, distances).map(|_| ())
                            },
                            "failed to execute exact kNN search",
                        )
                    },
                },
                inputs,
                &resources,
                native_version,
            )
        },
        VectorAlgorithmParams::ExactSearch(params) => execute_knn(
            context,
            plan,
            node_id,
            KnnExecutionOptions {
                dataset: &params.dataset,
                dataset_columns,
                queries: &params.queries,
                k: params.k,
                metric: params.metric,
                algorithm: params.replaces,
                n_lists: None,
                first_ordinal,
                missing_neighbor: None,
                build_and_search: |dataset: &ValidatedDeviceTensor<'_, f32>,
                                   queries: &ValidatedDeviceTensor<'_, f32>,
                                   k,
                                   output_rows| {
                    run_knn_native(
                        context,
                        node_id,
                        params.replaces,
                        &resources,
                        native_version,
                        dataset,
                        queries,
                        output_rows,
                        || BruteForceIndex::build(&resources, dataset, distance_metric(params.metric)),
                        |index, neighbors, distances| index.search_into(queries, k, neighbors, distances).map(|_| ()),
                        "failed to execute exact kNN search",
                    )
                },
            },
            inputs,
            &resources,
            native_version,
        ),
        VectorAlgorithmParams::IvfFlat(params) => dispatch_element!(
            relation_element(plan, inputs, &params.dataset, node_id, VectorAlgorithm::IvfFlat, "dataset")?,
            node_id, VectorAlgorithm::IvfFlat,
            [TypeId::Float32 => f32, TypeId::Int8 => i8, TypeId::UInt8 => u8], |Element| {
            execute_knn(
            context,
            plan,
            node_id,
            KnnExecutionOptions {
                dataset: &params.dataset,
                dataset_columns,
                queries: &params.queries,
                k: params.k,
                metric: params.metric,
                algorithm: VectorAlgorithm::IvfFlat,
                n_lists: shard.is_none().then_some(params.n_lists),
                first_ordinal,
                missing_neighbor: Some(i64::MAX),
                build_and_search: |dataset: &ValidatedDeviceTensor<'_, Element>,
                                   queries: &ValidatedDeviceTensor<'_, Element>,
                                   k,
                                   output_rows| {
                    run_knn_native(
                        context,
                        node_id,
                        VectorAlgorithm::IvfFlat,
                        &resources,
                        native_version,
                        dataset,
                        queries,
                        output_rows,
                        || {
                            let rows = dataset.rows()?;
                            IvfFlatIndex::build(&resources, dataset, ivf_flat_index_params(params, rows))
                        },
                        |index, neighbors, distances| {
                            let search = ivf_flat_search_params(params.n_probes, dataset.rows()?);
                            index
                                .search_into(
                                    &resources,
                                    queries,
                                    k,
                                    search,
                                    None,
                                    neighbors,
                                    distances,
                                )
                                .map(|_| ())
                        },
                        "failed to execute IVF-Flat kNN search",
                    )
                },
            },
            inputs,
            &resources,
            native_version,
        )
        }),
        VectorAlgorithmParams::IvfPq(params) => dispatch_element!(
            relation_element(plan, inputs, &params.dataset, node_id, VectorAlgorithm::IvfPq, "dataset")?,
            node_id, VectorAlgorithm::IvfPq,
            [TypeId::Float32 => f32, TypeId::Int8 => i8, TypeId::UInt8 => u8], |Element| {
            execute_knn(
            context,
            plan,
            node_id,
            KnnExecutionOptions {
                dataset: &params.dataset,
                dataset_columns,
                queries: &params.queries,
                k: params.k,
                metric: params.metric,
                algorithm: VectorAlgorithm::IvfPq,
                n_lists: shard.is_none().then_some(params.n_lists),
                first_ordinal,
                missing_neighbor: Some(i64::MAX),
                build_and_search: |dataset: &ValidatedDeviceTensor<'_, Element>,
                                   queries: &ValidatedDeviceTensor<'_, Element>,
                                   k,
                                   output_rows| {
                    run_knn_native(
                        context,
                        node_id,
                        VectorAlgorithm::IvfPq,
                        &resources,
                        native_version,
                        dataset,
                        queries,
                        output_rows,
                        || {
                            let rows = dataset.rows()?;
                            IvfPqIndex::build(&resources, dataset, ivf_pq_index_params(params, rows))
                        },
                        |index, neighbors, distances| {
                            let search = ivf_pq_search_params(params.n_probes, dataset.rows()?);
                            index
                                .search_into(
                                    &resources,
                                    queries,
                                    k,
                                    search,
                                    None,
                                    neighbors,
                                    distances,
                                )
                                .map(|_| ())
                        },
                        "failed to execute IVF-PQ kNN search",
                    )
                },
            },
            inputs,
            &resources,
            native_version,
        )
        }),
        VectorAlgorithmParams::Cagra(params) => dispatch_element!(
            relation_element(plan, inputs, &params.dataset, node_id, VectorAlgorithm::Cagra, "dataset")?,
            node_id, VectorAlgorithm::Cagra,
            [TypeId::Float32 => f32, TypeId::Int8 => i8, TypeId::UInt8 => u8], |Element| {
            execute_knn(
            context,
            plan,
            node_id,
            KnnExecutionOptions {
                dataset: &params.dataset,
                dataset_columns,
                queries: &params.queries,
                k: params.k,
                metric: params.metric,
                algorithm: VectorAlgorithm::Cagra,
                n_lists: None,
                first_ordinal,
                missing_neighbor: Some(i64::MAX),
                build_and_search: |dataset: &ValidatedDeviceTensor<'_, Element>,
                                   queries: &ValidatedDeviceTensor<'_, Element>,
                                   k,
                                   output_rows| {
                    let search = cagra_search_params(
                        params.itopk_size,
                        params.search_width,
                        params.max_iterations,
                        params.search_algo,
                    );
                    run_knn_native(
                        context,
                        node_id,
                        VectorAlgorithm::Cagra,
                        &resources,
                        native_version,
                        dataset,
                        queries,
                        output_rows,
                        || CagraIndex::build(&resources, dataset, cagra_index_params(params)),
                        |index, neighbors, distances| {
                            index.search_into(&resources, queries, k, search, None, neighbors, distances).map(|_| ())
                        },
                        "failed to execute CAGRA kNN search",
                    )
                },
            },
            inputs,
            &resources,
            native_version,
        )
        }),
        VectorAlgorithmParams::PairwiseDistance(params) => dispatch_element!(
            relation_element(plan, inputs, &params.x, node_id, VectorAlgorithm::PairwiseDistance, "x")?,
            node_id, VectorAlgorithm::PairwiseDistance, [TypeId::Float32 => f32, TypeId::Float64 => f64], |Element| {
                execute_pairwise_distance::<Element>(context, plan, node_id, params, inputs, &resources, native_version)
            }
        ),
        VectorAlgorithmParams::TopK(params) => {
            require_vector_element::<f32>(
                relation_element(plan, inputs, &params.input, node_id, VectorAlgorithm::TopK, "input")?,
                node_id,
                VectorAlgorithm::TopK,
                "input",
            )?;
            execute_top_k(context, plan, node_id, params, inputs, &resources, native_version)
        },
        VectorAlgorithmParams::KMeans(params) => dispatch_element!(
            relation_element(plan, inputs, &params.input, node_id, VectorAlgorithm::KMeans, "input")?,
            node_id, VectorAlgorithm::KMeans, [TypeId::Float32 => f32, TypeId::Float64 => f64], |Element| {
                execute_kmeans::<Element>(context, plan, node_id, params, inputs, &resources, native_version)
            }
        ),
        VectorAlgorithmParams::Pca(params) => {
            require_vector_element::<f32>(
                relation_element(plan, inputs, &params.input, node_id, VectorAlgorithm::Pca, "input")?,
                node_id,
                VectorAlgorithm::Pca,
                "input",
            )?;
            execute_pca(context, plan, node_id, params, inputs, &resources, native_version)
        },
    };
    #[cfg(feature = "test-hooks")]
    {
        let hook = *VECTOR_POOL_COVERAGE_HOOK.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hook) = hook {
            let usage = _pool_coverage.usage().expect("test hook samples the live RAFT pool members");
            hook(context, &usage);
        }
    }
    result.and_then(|output| repeat_columns(inputs, output)).map_err(|error| locate_input_error(inputs, error))
}

fn relation_columns<'a>(node: &VectorAlgorithmNode, binding: &'a VectorRelationBinding) -> RelationColumns<'a> {
    RelationColumns {
        role: VectorInputRole::for_vector_input(node, binding.input).as_str(),
        input: binding.input,
        row_id: &binding.row_id,
        vector: &binding.vector,
        feature_rule: FeatureRule::Finite,
        label: None,
    }
}

/// Builds the claimed index. Returns `None` when this query must run with a
/// query-local index.
#[expect(
    clippy::too_many_arguments,
    reason = "native cuVS call parameters are fixed by the FFI signature and stay explicit"
)]
fn build_resident_index(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    node: &VectorAlgorithmNode,
    inputs: DenseRelationInputs<'_>,
    kept_rows: Option<&KeptRows>,
    shard: Option<VectorSearchShard>,
    exact_search: Option<VectorExactSearch>,
    native_version: (u16, u16, u16),
    claim: ResidentVectorIndexBuildClaim,
    metrics: &ExecutionMetrics,
) -> Result<Option<ResidentVectorIndexLease>> {
    let algorithm = node.spec.algorithm;
    let (dataset, queries, n_lists) = match &node.spec.params {
        VectorAlgorithmParams::IvfFlat(params) => (&params.dataset, &params.queries, Some(params.n_lists)),
        VectorAlgorithmParams::IvfPq(params) => (&params.dataset, &params.queries, Some(params.n_lists)),
        VectorAlgorithmParams::Cagra(params) => (&params.dataset, &params.queries, None),
        _ => return Ok(None),
    };
    let element = relation_element(plan, inputs, dataset, node_id, algorithm, "dataset")?;
    require_matching_elements(
        element,
        relation_element(plan, inputs, queries, node_id, algorithm, "queries")?,
        node_id,
        algorithm,
    )?;
    let dataset_rows = relation_input_for(&VECTOR_OPERATIONS, inputs, dataset.input, node_id, "dataset")?.num_rows();
    let record = |outcome, evicted_bytes| {
        metrics.recorder().record_vector_index_cache(VectorIndexCacheRow {
            outcome,
            shard: shard.map(|shard| shard.position),
            row_filter: kept_rows.map(KeptRows::counts),
            exact_search,
            evicted_bytes,
        });
    };
    let bypass = |reason| {
        record(VectorIndexCacheOutcome::Bypass(reason), 0);
        Ok(None)
    };
    if dataset_rows == 0 {
        return bypass(claim.bypass(VectorIndexCacheBypass::EmptyDataset)?);
    }
    if shard.is_none() {
        require_lists_within_dataset(algorithm, dataset_rows, n_lists)
            .map_err(|error| error.with_fact("node_id", node_id))?;
    }
    if let Some(kept_rows) = kept_rows {
        kept_rows.require_rows(shard, dataset_rows)?;
        let relation = relation_columns(node, dataset);
        match require_null_free_relation(&VECTOR_OPERATIONS, inputs, node_id, algorithm.as_str(), relation) {
            Ok(()) => {},
            Err(error) if rejects_relation_rows(&error) => {
                return bypass(claim.bypass(VectorIndexCacheBypass::UnindexableRows)?);
            },
            Err(error) => return Err(error),
        }
    }
    let build = ResidentIndexBuild {
        context,
        plan,
        node_id,
        algorithm,
        params: &node.spec.params,
        dataset,
        inputs,
        filtered: kept_rows.is_some(),
        native_version,
    };
    let built = dispatch_element!(
        element, node_id, algorithm,
        [TypeId::Float32 => f32, TypeId::Int8 => i8, TypeId::UInt8 => u8], |Element| { build.run::<Element>(claim) }
    )?;
    match built {
        Ok(lease) => {
            record(VectorIndexCacheOutcome::Built, lease.evicted_bytes());
            Ok(Some(lease))
        },
        Err((reason, evicted_bytes)) => {
            record(VectorIndexCacheOutcome::Bypass(reason), evicted_bytes);
            Ok(None)
        },
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "native cuVS call parameters are fixed by the FFI signature and stay explicit"
)]
fn search_resident_index(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    node: &VectorAlgorithmNode,
    inputs: DenseRelationInputs<'_>,
    kept_rows: Option<&KeptRows>,
    shard: Option<VectorSearchShard>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
    lease: ResidentVectorIndexLease,
    dataset_columns: Option<&PassthroughColumns>,
) -> Result<GpuDataFrame> {
    let algorithm = node.spec.algorithm;
    let (queries, k, metric, search) = match &node.spec.params {
        VectorAlgorithmParams::ResidentIndexSearch(params) => (&params.queries, params.k, params.metric, params.search),
        VectorAlgorithmParams::IvfFlat(params) => {
            (&params.queries, params.k, params.metric, VectorIndexSearch::ivf_flat(params))
        },
        VectorAlgorithmParams::IvfPq(params) => {
            (&params.queries, params.k, params.metric, VectorIndexSearch::ivf_pq(params))
        },
        VectorAlgorithmParams::Cagra(params) => {
            (&params.queries, params.k, params.metric, VectorIndexSearch::cagra(params))
        },
        _ => {
            return Err(QueryError::new(
                QueryErrorCode::InternalInvariantViolation,
                EXECUTE_OPERATION,
                "a resident vector index was supplied to an algorithm that cannot use one",
            )
            .with_fact("node_id", node_id)
            .with_fact("algorithm", algorithm.as_str()));
        },
    };
    dispatch_element!(
        relation_element(plan, inputs, queries, node_id, algorithm, "queries")?,
        node_id, algorithm,
        [TypeId::Float32 => f32, TypeId::Int8 => i8, TypeId::UInt8 => u8], |Element| {
        let index = resident_index::<Element>(context, &lease)?;
        let dataset_columns = dataset_columns
            .map(|part| indexed_columns(inputs, node_id, part, index.rows))
            .transpose()?
            .unwrap_or_default();
        let kept_rows = kept_rows.map(|kept_rows| kept_rows.of_shard(context, shard, index.rows)).transpose()?;
        let kept_rows = kept_rows.as_ref();
        let k = neighbors_per_query(k, kept_rows.map_or(index.rows, KeptRows::count));
        let first_ordinal = match kept_rows {
            Some(kept_rows) => kept_rows.preceding(),
            None => shard.map_or(0, |shard| shard.first_row),
        };
        let dataset_ordinals = kept_rows.map(|kept_rows| kept_rows.kept_ordinals(resources.runtime().exec())).transpose()?;
        execute_knn_queries::<Element>(
            context,
            plan,
            node_id,
            KnnSearch {
                queries,
                k,
                metric,
                algorithm,
                missing_neighbor: Some(i64::MAX),
                dataset_ids: &index.row_ids,
                dataset_columns: &dataset_columns,
                dataset_ordinals: dataset_ordinals.as_ref(),
                first_ordinal,
            },
            index.dimension,
            inputs,
            resources,
            native_version,
            |query_tensor, output_rows| {
                search_knn_native(
                    context,
                    node_id,
                    algorithm,
                    resources,
                    native_version,
                    query_tensor,
                    output_rows,
                    |neighbors, distances| match kept_rows {
                        Some(kept_rows) => kept_rows.with_filter(resources, |filter| {
                            index.search_into(resources, query_tensor, k, search, filter, neighbors, distances)
                        }),
                        None => index.search_into(resources, query_tensor, k, search, None, neighbors, distances),
                    },
                )
            },
        )
    })
}

/// The dataset columns that a search of an index with `rows` rows repeats.
fn indexed_columns(
    inputs: DenseRelationInputs<'_>,
    node_id: NodeId,
    part: &PassthroughColumns,
    rows: usize,
) -> Result<Vec<(String, Series)>> {
    let relation = relation_input_for(&VECTOR_OPERATIONS, inputs, part.input, node_id, "dataset_columns")?;
    if relation.num_rows() != rows {
        return Err(QueryError::new(
            QueryErrorCode::InternalInvariantViolation,
            EXECUTE_OPERATION,
            "the relation of the dataset columns does not have one row per indexed row",
        )
        .with_fact("node_id", node_id)
        .with_fact("relation_rows", relation.num_rows())
        .with_fact("indexed_rows", rows)
        .with_fact("reason", "dataset_columns_row_count_mismatch"));
    }
    passthrough_series(&VECTOR_OPERATIONS, inputs, node_id, part)
}

pub(in crate::exec) fn validate_vector_algorithm_execution(node_id: NodeId, node: &VectorAlgorithmNode) -> Result<()> {
    if node.spec.params.supports_algorithm(node.spec.algorithm) {
        return Ok(());
    }
    Err(QueryError::new(
        QueryErrorCode::InvalidPlan,
        EXECUTE_OPERATION,
        "vector execution received an unknown typed algorithm payload",
    )
    .with_fact("node_id", node_id)
    .with_fact("operator", "vector_algorithm")
    .with_fact("algorithm", node.spec.algorithm.as_str())
    .with_fact("reason", "unknown_vector_algorithm_payload"))
}

struct KnnExecutionOptions<'a, F> {
    dataset: &'a VectorRelationBinding,
    /// Dataset columns that the result repeats.
    dataset_columns: Option<&'a PassthroughColumns>,
    queries: &'a VectorRelationBinding,
    k: usize,
    metric: VectorDistanceMetric,
    algorithm: VectorAlgorithm,
    /// Number of lists that the row count must reach; `None` skips the check.
    n_lists: Option<u32>,
    first_ordinal: u64,
    missing_neighbor: Option<i64>,
    build_and_search: F,
}

#[cfg(feature = "test-hooks")]
static VECTOR_AFTER_INDEX_BUILD_HOOK: Mutex<Option<fn(&ExecutionContext)>> = Mutex::new(None);

/// Runs `hook` after a kNN index build and before its cancellation checkpoint.
#[cfg(feature = "test-hooks")]
pub fn set_vector_after_index_build_hook_for_tests(hook: Option<fn(&ExecutionContext)>) {
    *VECTOR_AFTER_INDEX_BUILD_HOOK.lock().unwrap_or_else(PoisonError::into_inner) = hook;
}

pub(super) fn after_index_build(context: &ExecutionContext) -> Result<()> {
    #[cfg(feature = "test-hooks")]
    if let Some(hook) = *VECTOR_AFTER_INDEX_BUILD_HOOK.lock().unwrap_or_else(PoisonError::into_inner) {
        hook(context);
    }
    context.check_cancellation("query_engine.vector_algorithm.after_index_build")
}

#[cfg(feature = "test-hooks")]
type VectorPoolCoverageHook = fn(&ExecutionContext, &[ReservationUsage]);

#[cfg(feature = "test-hooks")]
static VECTOR_POOL_COVERAGE_HOOK: Mutex<Option<VectorPoolCoverageHook>> = Mutex::new(None);

/// Samples existing RAFT pool members after native dispatch and before their leases detach.
#[cfg(feature = "test-hooks")]
pub fn set_vector_pool_coverage_hook_for_tests(hook: Option<fn(&ExecutionContext, &[ReservationUsage])>) {
    *VECTOR_POOL_COVERAGE_HOOK.lock().unwrap_or_else(PoisonError::into_inner) = hook;
}

#[expect(
    clippy::too_many_arguments,
    reason = "the observer needs the native call's device shapes and execution identity"
)]
fn run_knn_native<I, T: DeviceElement>(
    context: &ExecutionContext,
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
    dataset: &ValidatedDeviceTensor<'_, T>,
    queries: &ValidatedDeviceTensor<'_, T>,
    output_rows: usize,
    build: impl FnOnce() -> cuvs::Result<I>,
    search: impl FnOnce(&I, &mut DeviceBuffer<i64>, &mut DeviceBuffer<f32>) -> cuvs::Result<()>,
    search_error: &'static str,
) -> Result<(DeviceBuffer<i64>, DeviceBuffer<f32>)> {
    let dataset_rows = dataset.rows().map_err(|error| {
        cuvs_query_error(EXECUTE_OPERATION, "failed to inspect the validated kNN dataset shape", error)
    })?;
    let dimension = dataset.columns().map_err(|error| {
        cuvs_query_error(EXECUTE_OPERATION, "failed to inspect the validated kNN dataset dimension", error)
    })?;
    let dataset_bytes = matrix_bytes_for::<T>(&VECTOR_OPERATIONS, dataset_rows, dimension, node_id, "dataset")?;
    let index = observe_native(
        context,
        node_id,
        algorithm,
        resources,
        native_version,
        "build_index",
        dataset_rows,
        dataset_bytes,
        None,
        None,
        || {
            context.check_cancellation("query_engine.vector_algorithm.before_index_build")?;
            let index = build().map_err(|error| {
                cuvs_query_error(NATIVE_OPERATION, "failed to build the query-local kNN index", error)
            })?;
            after_index_build(context)?;
            Ok(index)
        },
    )?;
    search_knn_native(
        context,
        node_id,
        algorithm,
        resources,
        native_version,
        queries,
        output_rows,
        |neighbors, distances| {
            search(&index, neighbors, distances)
                .map_err(|error| cuvs_query_error(NATIVE_OPERATION, search_error, error))
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the observer needs the native call's device shapes and execution identity"
)]
fn search_knn_native<T: DeviceElement>(
    context: &ExecutionContext,
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
    queries: &ValidatedDeviceTensor<'_, T>,
    output_rows: usize,
    search: impl FnOnce(&mut DeviceBuffer<i64>, &mut DeviceBuffer<f32>) -> Result<()>,
) -> Result<(DeviceBuffer<i64>, DeviceBuffer<f32>)> {
    let query_rows = queries.rows().map_err(|error| {
        cuvs_query_error(EXECUTE_OPERATION, "failed to inspect the validated kNN query shape", error)
    })?;
    let dimension = queries.columns().map_err(|error| {
        cuvs_query_error(EXECUTE_OPERATION, "failed to inspect the validated kNN query dimension", error)
    })?;
    let mut neighbors = DeviceBuffer::<i64>::new(resources, output_rows)
        .map_err(|error| cuvs_query_error(NATIVE_OPERATION, "failed to allocate kNN neighbor output", error))?;
    let mut distances = DeviceBuffer::<f32>::new(resources, output_rows)
        .map_err(|error| cuvs_query_error(NATIVE_OPERATION, "failed to allocate kNN distance output", error))?;
    let query_bytes = matrix_bytes_for::<T>(&VECTOR_OPERATIONS, query_rows, dimension, node_id, "queries")?;
    let native_output_bytes = output_rows
        .checked_mul(std::mem::size_of::<i64>() + std::mem::size_of::<f32>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| size_overflow_for(&VECTOR_OPERATIONS, node_id, "native_output_bytes"))?;
    observe_native(
        context,
        node_id,
        algorithm,
        resources,
        native_version,
        "search",
        query_rows,
        query_bytes,
        Some(output_rows),
        Some(native_output_bytes),
        || {
            context.check_cancellation("query_engine.vector_algorithm.before_search")?;
            search(&mut neighbors, &mut distances)?;
            context.check_cancellation("query_engine.vector_algorithm.after_search")?;
            Ok(())
        },
    )?;
    Ok((neighbors, distances))
}

fn execute_knn<T: DeviceElement, F>(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    knn: KnnExecutionOptions<'_, F>,
    inputs: DenseRelationInputs<'_>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
) -> Result<GpuDataFrame>
where
    F: FnOnce(
        &ValidatedDeviceTensor<'_, T>,
        &ValidatedDeviceTensor<'_, T>,
        usize,
        usize,
    ) -> Result<(DeviceBuffer<i64>, DeviceBuffer<f32>)>,
{
    let KnnExecutionOptions {
        dataset,
        dataset_columns,
        queries,
        k,
        metric,
        algorithm,
        n_lists,
        first_ordinal,
        missing_neighbor,
        build_and_search,
    } = knn;
    require_matching_elements(
        relation_element(plan, inputs, dataset, node_id, algorithm, "dataset")?,
        relation_element(plan, inputs, queries, node_id, algorithm, "queries")?,
        node_id,
        algorithm,
    )?;
    let dataset_frame = relation_input_for(&VECTOR_OPERATIONS, inputs, dataset.input, node_id, "dataset")?;
    let dataset_rows = dataset_frame.num_rows();
    let dataset_ids = relation_id_series_for(&VECTOR_OPERATIONS, &dataset.row_id, dataset_frame, "dataset")?;
    let dataset_columns = dataset_columns
        .map(|part| passthrough_series(&VECTOR_OPERATIONS, inputs, node_id, part))
        .transpose()?
        .unwrap_or_default();
    let k = neighbors_per_query(k, dataset_rows);
    let search = KnnSearch {
        queries,
        k,
        metric,
        algorithm,
        missing_neighbor,
        dataset_ids: &dataset_ids,
        dataset_columns: &dataset_columns,
        dataset_ordinals: None,
        first_ordinal,
    };
    if dataset_rows == 0 {
        return assemble_without_neighbors(context, node_id, search, inputs, resources, native_version);
    }
    require_lists_within_dataset(algorithm, dataset_rows, n_lists)
        .map_err(|error| error.with_fact("node_id", node_id))?;

    with_search_tensor::<T, _>(
        context,
        plan,
        node_id,
        algorithm,
        "dataset",
        dataset,
        inputs,
        resources,
        native_version,
        |dataset_tensor| {
            let packed_dataset_rows = dataset_tensor.rows().map_err(|error| {
                cuvs_query_error(EXECUTE_OPERATION, "failed to inspect the validated kNN dataset shape", error)
            })?;
            let dimension = dataset_tensor.columns().map_err(|error| {
                cuvs_query_error(EXECUTE_OPERATION, "failed to inspect the validated kNN dataset dimension", error)
            })?;
            if packed_dataset_rows != dataset_rows {
                return Err(QueryError::new(
                    QueryErrorCode::RapidsInvariantViolation,
                    EXECUTE_OPERATION,
                    "packed kNN dataset row count does not match the evaluated relation",
                )
                .with_fact(RAPIDS_LIBRARY_FACT, "cuvs")
                .with_fact("node_id", node_id)
                .with_fact("relation_rows", dataset_rows)
                .with_fact("packed_rows", packed_dataset_rows)
                .with_fact("reason", "packed_row_count_mismatch"));
            }

            execute_knn_queries::<T>(
                context,
                plan,
                node_id,
                search,
                dimension,
                inputs,
                resources,
                native_version,
                |query_tensor, output_rows| build_and_search(dataset_tensor, query_tensor, k, output_rows),
            )
        },
    )
}

struct KnnSearch<'a> {
    queries: &'a VectorRelationBinding,
    k: usize,
    metric: VectorDistanceMetric,
    algorithm: VectorAlgorithm,
    missing_neighbor: Option<i64>,
    /// Dataset row identifiers, selected by neighbor ordinal.
    dataset_ids: &'a Series,
    /// Dataset columns that the output repeats, in the row order of the identifiers.
    dataset_columns: &'a [(String, Series)],
    /// Output ordinal of each dataset row; `None` keeps the dataset position.
    dataset_ordinals: Option<&'a Series>,
    /// Added to every output ordinal: the dataset rows before the searched ones.
    first_ordinal: u64,
}

impl KnnSearch<'_> {
    fn assembly_params(&self) -> KnnAssemblyParams<'_> {
        KnnAssemblyParams {
            dataset_ids: self.dataset_ids,
            dataset_columns: self.dataset_columns,
            dataset_ordinals: self.dataset_ordinals,
            first_ordinal: self.first_ordinal,
            queries: self.queries,
            k: self.k,
            metric: self.metric,
            missing_neighbor: self.missing_neighbor,
        }
    }
}

/// A query cannot have more neighbors than the dataset has rows, so a larger
/// `k` requests one neighbor per dataset row. cuVS rejects `k` above the row
/// count.
fn neighbors_per_query(k: usize, dataset_rows: usize) -> usize {
    k.min(dataset_rows)
}

pub(super) fn require_lists_within_dataset(
    algorithm: VectorAlgorithm,
    dataset_rows: usize,
    n_lists: Option<u32>,
) -> Result<()> {
    match n_lists {
        Some(n_lists) if n_lists as usize > dataset_rows => Err(QueryError::new(
            QueryErrorCode::RapidsInvalidInput,
            EXECUTE_OPERATION,
            "n_lists must not exceed the evaluated dataset row count",
        )
        .with_fact(RAPIDS_LIBRARY_FACT, "cuvs")
        .with_fact("algorithm", algorithm.as_str())
        .with_fact("reason", "n_lists_exceeds_dataset_rows")
        .with_fact("n_lists", n_lists)
        .with_fact("dataset_rows", dataset_rows)),
        _ => Ok(()),
    }
}

/// The result of a search that has no queries or no dataset rows.
fn assemble_without_neighbors(
    context: &ExecutionContext,
    node_id: NodeId,
    knn: KnnSearch<'_>,
    inputs: DenseRelationInputs<'_>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
) -> Result<GpuDataFrame> {
    let queries = relation_input_for(&VECTOR_OPERATIONS, inputs, knn.queries.input, node_id, "queries")?;
    let neighbors = resources
        .runtime()
        .series(&[] as &[i64])
        .map_err(|error| cudf_query_error(EXECUTE_OPERATION, "failed to construct empty kNN neighbor output", error))?;
    let distances = resources
        .runtime()
        .series(&[] as &[f32])
        .map_err(|error| cudf_query_error(EXECUTE_OPERATION, "failed to construct empty kNN distance output", error))?;
    observe_assembly(context, node_id, knn.algorithm, resources, native_version, 0, || {
        assemble_knn_output(context, knn.assembly_params(), queries, neighbors, distances)
    })
}

/// Packs the query relation, searches it against a dataset of `dimension`
/// columns and assembles the relational result.
#[expect(
    clippy::too_many_arguments,
    reason = "native cuVS call parameters are fixed by the FFI signature and stay explicit"
)]
fn execute_knn_queries<T: DeviceElement>(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    knn: KnnSearch<'_>,
    dimension: usize,
    inputs: DenseRelationInputs<'_>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
    search: impl FnOnce(&ValidatedDeviceTensor<'_, T>, usize) -> Result<(DeviceBuffer<i64>, DeviceBuffer<f32>)>,
) -> Result<GpuDataFrame> {
    let algorithm = knn.algorithm;
    let queries = relation_input_for(&VECTOR_OPERATIONS, inputs, knn.queries.input, node_id, "queries")?;
    let output_rows = checked_output_rows(queries.num_rows(), knn.k, node_id, algorithm.as_str())?;
    if queries.num_rows() == 0 {
        let query_input = inputs.node_id(knn.queries.input);
        let query_schema = plan
            .node(query_input)
            .ok_or_else(|| invalid_node_reference(query_input, "vector query relation references a missing input"))?
            .output_schema();
        let query_dimension = relation_dimension(&knn.queries.vector, query_schema, node_id, "queries")?;
        if query_dimension != dimension {
            return Err(vector_input_error(
                node_id,
                algorithm,
                "feature_dimension_mismatch",
                "kNN dataset and query dimensions must match at execution",
            )
            .with_fact("relation_role", "queries")
            .with_fact("dataset_dimension", dimension)
            .with_fact("query_dimension", query_dimension));
        }
        return assemble_without_neighbors(context, node_id, knn, inputs, resources, native_version);
    }
    if knn.k == 0 {
        return assemble_without_neighbors(context, node_id, knn, inputs, resources, native_version);
    }

    with_search_tensor::<T, _>(
        context,
        plan,
        node_id,
        algorithm,
        "queries",
        knn.queries,
        inputs,
        resources,
        native_version,
        |query_tensor| {
            let query_rows = query_tensor.rows().map_err(|error| {
                cuvs_query_error(EXECUTE_OPERATION, "failed to inspect the validated kNN query shape", error)
            })?;
            if query_rows != queries.num_rows() {
                return Err(QueryError::new(
                    QueryErrorCode::RapidsInvariantViolation,
                    EXECUTE_OPERATION,
                    "packed kNN query row count does not match the evaluated relation",
                )
                .with_fact(RAPIDS_LIBRARY_FACT, "cuvs")
                .with_fact("node_id", node_id)
                .with_fact("relation_rows", queries.num_rows())
                .with_fact("packed_rows", query_rows)
                .with_fact("reason", "packed_row_count_mismatch"));
            }
            let query_dimension = query_tensor.columns().map_err(|error| {
                cuvs_query_error(EXECUTE_OPERATION, "failed to inspect the validated kNN query dimension", error)
            })?;
            if query_dimension != dimension {
                return Err(vector_input_error(
                    node_id,
                    algorithm,
                    "feature_dimension_mismatch",
                    "kNN dataset and query dimensions must match at execution",
                )
                .with_fact("relation_role", "queries")
                .with_fact("dataset_dimension", dimension)
                .with_fact("query_dimension", query_dimension));
            }
            let (neighbors, distances) = search(query_tensor, output_rows)?;

            let neighbors =
                Series::from_column(neighbors.into_column().map_err(|error| {
                    cuvs_query_error(EXECUTE_OPERATION, "failed to adopt kNN neighbor output", error)
                })?)
                .map_err(|error| cudf_query_error(EXECUTE_OPERATION, "failed to wrap kNN neighbor output", error))?;
            let distances =
                Series::from_column(distances.into_column().map_err(|error| {
                    cuvs_query_error(EXECUTE_OPERATION, "failed to adopt kNN distance output", error)
                })?)
                .map_err(|error| cudf_query_error(EXECUTE_OPERATION, "failed to wrap kNN distance output", error))?;

            observe_assembly(context, node_id, algorithm, resources, native_version, output_rows, || {
                context.check_cancellation("query_engine.vector_algorithm.before_assembly")?;
                let output = assemble_knn_output(context, knn.assembly_params(), queries, neighbors, distances)?;
                context.check_cancellation("query_engine.vector_algorithm.after_assembly")?;
                Ok(output)
            })
        },
    )
}

fn execute_pairwise_distance<E: PairwiseElement>(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    params: &VectorPairwiseDistanceParams,
    inputs: DenseRelationInputs<'_>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
) -> Result<GpuDataFrame> {
    require_matching_elements(
        relation_element(plan, inputs, &params.x, node_id, VectorAlgorithm::PairwiseDistance, "x")?,
        relation_element(plan, inputs, &params.y, node_id, VectorAlgorithm::PairwiseDistance, "y")?,
        node_id,
        VectorAlgorithm::PairwiseDistance,
    )?;
    let x = relation_input_for(&VECTOR_OPERATIONS, inputs, params.x.input, node_id, "x")?;
    let y = relation_input_for(&VECTOR_OPERATIONS, inputs, params.y.input, node_id, "y")?;
    let rows = checked_output_rows(x.num_rows(), y.num_rows(), node_id, VectorAlgorithm::PairwiseDistance.as_str())?;
    let assemble = |distances| {
        observe_assembly(context, node_id, VectorAlgorithm::PairwiseDistance, resources, native_version, rows, || {
            context.check_cancellation("query_engine.vector_algorithm.before_assembly")?;
            let result = assemble_pairwise_distance_output(context, params, x, y, distances, E::Distance::TYPE_ID)?;
            context.check_cancellation("query_engine.vector_algorithm.after_assembly")?;
            Ok(result)
        })
    };
    if rows == 0 {
        let empty = resources
            .runtime()
            .series(&[] as &[E::Distance])
            .map_err(|error| cudf_query_error(EXECUTE_OPERATION, "failed to create empty pairwise output", error))?;
        return assemble(empty);
    }
    with_relation_tensor::<E, _>(
        context,
        plan,
        node_id,
        VectorAlgorithm::PairwiseDistance,
        "x",
        &params.x,
        inputs,
        resources,
        native_version,
        |x_tensor| {
            let dimension = tensor_dimension(x_tensor, node_id, "x", "pairwise")?;
            with_relation_tensor::<E, _>(
                context,
                plan,
                node_id,
                VectorAlgorithm::PairwiseDistance,
                "y",
                &params.y,
                inputs,
                resources,
                native_version,
                |y_tensor| {
                    if dimension != tensor_dimension(y_tensor, node_id, "y", "pairwise")? {
                        return Err(vector_input_error(
                            node_id,
                            VectorAlgorithm::PairwiseDistance,
                            "feature_dimension_mismatch",
                            "pairwise dimensions must match",
                        )
                        .with_fact("relation_role", "y"));
                    }
                    let mut distances = DeviceBuffer::<E::Distance>::new(resources, rows).map_err(|error| {
                        cuvs_query_error(NATIVE_OPERATION, "failed to allocate pairwise output", error)
                    })?;
                    observe_native(
                        context,
                        node_id,
                        VectorAlgorithm::PairwiseDistance,
                        resources,
                        native_version,
                        "pairwise_distance",
                        x.num_rows(),
                        matrix_bytes_for::<E>(&VECTOR_OPERATIONS, x.num_rows(), dimension, node_id, "x")?,
                        Some(rows),
                        Some(matrix_bytes_for::<E::Distance>(
                            &VECTOR_OPERATIONS,
                            x.num_rows(),
                            y.num_rows(),
                            node_id,
                            "pairwise_output",
                        )?),
                        || {
                            context.check_cancellation("query_engine.vector_algorithm.before_pairwise")?;
                            pairwise_distance_into(
                                resources,
                                x_tensor,
                                y_tensor,
                                distance_metric(params.metric),
                                &mut distances,
                            )
                            .map_err(|error| {
                                cuvs_query_error(NATIVE_OPERATION, "failed to compute pairwise distances", error)
                            })?;
                            context.check_cancellation("query_engine.vector_algorithm.after_pairwise")
                        },
                    )?;
                    let distances = adopt_vector_output(distances, "pairwise distances")?;
                    assemble(distances)
                },
            )
        },
    )
}

fn execute_top_k(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    params: &VectorTopKParams,
    inputs: DenseRelationInputs<'_>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
) -> Result<GpuDataFrame> {
    let input = relation_input_for(&VECTOR_OPERATIONS, inputs, params.input.input, node_id, "input")?;
    let rows = checked_output_rows(input.num_rows(), params.k, node_id, VectorAlgorithm::TopK.as_str())?;
    let assemble = |positions, values| {
        observe_assembly(context, node_id, VectorAlgorithm::TopK, resources, native_version, rows, || {
            context.check_cancellation("query_engine.vector_algorithm.before_assembly")?;
            let result = assemble_top_k_output(context, params, input, positions, values)?;
            context.check_cancellation("query_engine.vector_algorithm.after_assembly")?;
            Ok(result)
        })
    };
    if input.num_rows() == 0 {
        let positions = resources
            .runtime()
            .series(&[] as &[i64])
            .map_err(|error| cudf_query_error(EXECUTE_OPERATION, "failed to create empty Top-K positions", error))?;
        let values = resources
            .runtime()
            .series(&[] as &[f32])
            .map_err(|error| cudf_query_error(EXECUTE_OPERATION, "failed to create empty Top-K values", error))?;
        return assemble(positions, values);
    }
    with_relation_tensor(
        context,
        plan,
        node_id,
        VectorAlgorithm::TopK,
        "input",
        &params.input,
        inputs,
        resources,
        native_version,
        |tensor| {
            let dimension = tensor_dimension(tensor, node_id, "input", "Top-K")?;
            if params.k > dimension {
                return Err(vector_input_error(
                    node_id,
                    VectorAlgorithm::TopK,
                    "k_exceeds_dimension",
                    "Top-K k must not exceed the evaluated vector dimension",
                )
                .with_fact("k", params.k)
                .with_fact("dimension", dimension));
            }
            let mut positions = DeviceBuffer::<i64>::new(resources, rows)
                .map_err(|error| cuvs_query_error(NATIVE_OPERATION, "failed to allocate Top-K positions", error))?;
            let mut values = DeviceBuffer::<f32>::new(resources, rows)
                .map_err(|error| cuvs_query_error(NATIVE_OPERATION, "failed to allocate Top-K values", error))?;
            let output_bytes = rows
                .checked_mul(std::mem::size_of::<i64>() + std::mem::size_of::<f32>())
                .and_then(|bytes| u64::try_from(bytes).ok())
                .ok_or_else(|| size_overflow_for(&VECTOR_OPERATIONS, node_id, "top_k_output"))?;
            observe_native(
                context,
                node_id,
                VectorAlgorithm::TopK,
                resources,
                native_version,
                "select_k",
                input.num_rows(),
                matrix_bytes_for::<f32>(&VECTOR_OPERATIONS, input.num_rows(), dimension, node_id, "input")?,
                Some(rows),
                Some(output_bytes),
                || {
                    context.check_cancellation("query_engine.vector_algorithm.before_select_k")?;
                    select_k_into(resources, tensor, params.k, params.select_min, &mut values, &mut positions)
                        .map_err(|error| cuvs_query_error(NATIVE_OPERATION, "failed to select Top-K values", error))?;
                    context.check_cancellation("query_engine.vector_algorithm.after_select_k")
                },
            )?;
            assemble(adopt_vector_output(positions, "Top-K positions")?, adopt_vector_output(values, "Top-K values")?)
        },
    )
}

fn adopt_vector_output<T: DeviceElement>(buffer: DeviceBuffer<T>, name: &'static str) -> Result<Series> {
    Series::from_column(
        buffer
            .into_column()
            .map_err(|error| cuvs_query_error(EXECUTE_OPERATION, format!("failed to adopt {name}"), error))?,
    )
    .map_err(|error| cudf_query_error(EXECUTE_OPERATION, format!("failed to wrap {name}"), error))
}

fn vector_input_error(
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    reason: &'static str,
    message: &'static str,
) -> QueryError {
    QueryError::new(QueryErrorCode::RapidsInvalidInput, EXECUTE_OPERATION, message)
        .with_fact(RAPIDS_LIBRARY_FACT, "cuvs")
        .with_fact("node_id", node_id)
        .with_fact("algorithm", algorithm.as_str())
        .with_fact("reason", reason)
}

fn execute_kmeans<E: KMeansElement>(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    params: &VectorKMeansParams,
    inputs: DenseRelationInputs<'_>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
) -> Result<GpuDataFrame> {
    let input = relation_input_for(&VECTOR_OPERATIONS, inputs, params.input.input, node_id, "input")?;
    let input_rows = input.num_rows();
    if input_rows == 0 {
        return Err(vector_input_error(
            node_id,
            VectorAlgorithm::KMeans,
            "empty_input",
            "K-means input must contain at least one row",
        ));
    }
    if input_rows > i32::MAX as usize {
        return Err(vector_input_error(
            node_id,
            VectorAlgorithm::KMeans,
            "row_count_exceeds_cuvs_i32",
            "K-means input row count exceeds the cuVS i32 range",
        )
        .with_fact("input_rows", input_rows)
        .with_fact("maximum_rows", i32::MAX));
    }
    if params.n_clusters > input_rows {
        return Err(vector_input_error(
            node_id,
            VectorAlgorithm::KMeans,
            "cluster_count_exceeds_input_rows",
            "K-means n_clusters must not exceed the evaluated input row count",
        )
        .with_fact("n_clusters", params.n_clusters)
        .with_fact("input_rows", input_rows));
    }
    let native_params = native_kmeans_params(params, node_id)?;
    if let Some(centroids) = &params.initial_centroids {
        require_matching_elements(
            relation_element(plan, inputs, &params.input, node_id, VectorAlgorithm::KMeans, "input")?,
            relation_element(plan, inputs, centroids, node_id, VectorAlgorithm::KMeans, "initial_centroids")?,
            node_id,
            VectorAlgorithm::KMeans,
        )?;
    }

    with_relation_tensor::<E, _>(
        context,
        plan,
        node_id,
        VectorAlgorithm::KMeans,
        "input",
        &params.input,
        inputs,
        resources,
        native_version,
        |input_tensor| {
            let dimension = tensor_dimension(input_tensor, node_id, "input", "K-means")?;
            let input_bytes = matrix_bytes_for::<E>(&VECTOR_OPERATIONS, input_rows, dimension, node_id, "input")?;
            let fit_model = |initial_centroids| {
                observe_native(
                    context,
                    node_id,
                    VectorAlgorithm::KMeans,
                    resources,
                    native_version,
                    "fit",
                    input_rows,
                    input_bytes,
                    None,
                    None,
                    || {
                        context.check_cancellation("query_engine.vector_algorithm.before_kmeans_fit")?;
                        let model = KMeansModel::fit_with_initial_centroids(
                            resources,
                            input_tensor,
                            native_params.clone(),
                            initial_centroids,
                        )
                        .map_err(|error| {
                            cuvs_query_error(NATIVE_OPERATION, "failed to fit query-local K-means", error)
                        })?;
                        context.check_cancellation("query_engine.vector_algorithm.after_kmeans_fit")?;
                        Ok(model)
                    },
                )
            };

            let model = match (&params.init, &params.initial_centroids) {
                (VectorKMeansInit::Relation, Some(centroid_binding)) => with_owned_relation_matrix::<E, _>(
                    context,
                    plan,
                    node_id,
                    VectorAlgorithm::KMeans,
                    "initial_centroids",
                    centroid_binding,
                    inputs,
                    resources,
                    native_version,
                    MatrixLayout::RowMajor,
                    |centroids, centroid_dimension| {
                        if centroid_dimension != dimension {
                            return Err(vector_input_error(
                                node_id,
                                VectorAlgorithm::KMeans,
                                "feature_dimension_mismatch",
                                "K-means input and initial-centroid dimensions must match at execution",
                            )
                            .with_fact("input_dimension", dimension)
                            .with_fact("centroid_dimension", centroid_dimension));
                        }
                        fit_model(Some(centroids))
                    },
                )?,
                (VectorKMeansInit::Relation, None) => {
                    return Err(vector_input_error(
                        node_id,
                        VectorAlgorithm::KMeans,
                        "missing_initial_centroids",
                        "relation-initialized K-means requires an initial-centroids input",
                    ));
                },
                (_, Some(_)) => {
                    return Err(vector_input_error(
                        node_id,
                        VectorAlgorithm::KMeans,
                        "unexpected_initial_centroids",
                        "K-means initial-centroids input requires relation initialization",
                    ));
                },
                (_, None) => fit_model(None)?,
            };

            let mut labels = DeviceBuffer::<i32>::new(resources, input_rows).map_err(|error| {
                cuvs_query_error(NATIVE_OPERATION, "failed to allocate K-means assignment output", error)
            })?;
            observe_native(
                context,
                node_id,
                VectorAlgorithm::KMeans,
                resources,
                native_version,
                "predict",
                input_rows,
                input_bytes,
                Some(input_rows),
                Some(
                    input_rows
                        .checked_mul(std::mem::size_of::<i32>())
                        .and_then(|bytes| u64::try_from(bytes).ok())
                        .ok_or_else(|| {
                            size_overflow_for(&VECTOR_OPERATIONS, node_id, "kmeans_assignment_output_bytes")
                        })?,
                ),
                || {
                    context.check_cancellation("query_engine.vector_algorithm.before_kmeans_predict")?;
                    model.predict_into(input_tensor, &mut labels).map_err(|error| {
                        cuvs_query_error(NATIVE_OPERATION, "failed to predict K-means assignments", error)
                    })?;
                    context.check_cancellation("query_engine.vector_algorithm.after_kmeans_predict")?;
                    Ok(())
                },
            )?;
            let labels = Series::from_column(labels.into_column().map_err(|error| {
                cuvs_query_error(EXECUTE_OPERATION, "failed to adopt K-means assignment output", error)
            })?)
            .map_err(|error| cudf_query_error(EXECUTE_OPERATION, "failed to wrap K-means assignment output", error))?;
            observe_assembly(context, node_id, VectorAlgorithm::KMeans, resources, native_version, input_rows, || {
                assemble_kmeans_output(context, input, &params.input, labels)
            })
        },
    )
}

fn execute_pca(
    context: &ExecutionContext,
    plan: &QueryPlan,
    node_id: NodeId,
    params: &VectorPcaParams,
    inputs: DenseRelationInputs<'_>,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
) -> Result<GpuDataFrame> {
    let input = relation_input_for(&VECTOR_OPERATIONS, inputs, params.input.input, node_id, "input")?;
    let input_rows = input.num_rows();
    if input_rows < 2 {
        return Err(vector_input_error(
            node_id,
            VectorAlgorithm::Pca,
            "insufficient_input_rows",
            "PCA requires at least two input rows",
        )
        .with_fact("input_rows", input_rows));
    }
    let native_params = native_pca_params(params, node_id)?;
    with_owned_relation_matrix(
        context,
        plan,
        node_id,
        VectorAlgorithm::Pca,
        "input",
        &params.input,
        inputs,
        resources,
        native_version,
        MatrixLayout::ColumnMajor,
        |mut packed_input, dimension| {
            if dimension < 2 {
                return Err(vector_input_error(
                    node_id,
                    VectorAlgorithm::Pca,
                    "insufficient_feature_dimension",
                    "PCA requires at least two evaluated input feature columns",
                )
                .with_fact("feature_dimension", dimension)
                .with_fact("minimum_feature_dimension", 2));
            }
            if params.n_components > dimension {
                return Err(vector_input_error(
                    node_id,
                    VectorAlgorithm::Pca,
                    "component_count_exceeds_feature_dimension",
                    "PCA n_components must not exceed the evaluated feature dimension",
                )
                .with_fact("n_components", params.n_components)
                .with_fact("feature_dimension", dimension));
            }
            let input_bytes = matrix_bytes_for::<f32>(&VECTOR_OPERATIONS, input_rows, dimension, node_id, "input")?;
            let mut outputs = PcaOutputBuffers::new(resources, input_rows, dimension, params.n_components)
                .map_err(|error| cuvs_query_error(NATIVE_OPERATION, "failed to allocate PCA device outputs", error))?;
            let transformed_bytes = matrix_bytes_for::<f32>(
                &VECTOR_OPERATIONS,
                input_rows,
                params.n_components,
                node_id,
                "pca_transformed_output",
            )?;
            let fit = observe_native(
                context,
                node_id,
                VectorAlgorithm::Pca,
                resources,
                native_version,
                "fit_transform",
                input_rows,
                input_bytes,
                Some(input_rows),
                Some(transformed_bytes),
                || {
                    context.check_cancellation("query_engine.vector_algorithm.before_pca_fit_transform")?;
                    let fit = fit_transform_owned(resources, &mut packed_input, &native_params, &mut outputs).map_err(
                        |error| cuvs_query_error(NATIVE_OPERATION, "failed to fit and transform PCA", error),
                    )?;
                    context.check_cancellation("query_engine.vector_algorithm.after_pca_fit_transform")?;
                    Ok(fit)
                },
            )?;
            let components = outputs.into_transformed_columns(fit).map_err(|error| {
                cuvs_query_error(EXECUTE_OPERATION, "failed to adopt PCA transformed device output", error)
            })?;
            observe_assembly(context, node_id, VectorAlgorithm::Pca, resources, native_version, input_rows, || {
                assemble_pca_output(context, input, &params.input, &components)
            })
        },
    )
}

fn native_kmeans_params(params: &VectorKMeansParams, node_id: NodeId) -> Result<KMeansParams> {
    let n_clusters = i32::try_from(params.n_clusters).map_err(|_| {
        vector_input_error(
            node_id,
            VectorAlgorithm::KMeans,
            "cluster_count_exceeds_cuvs_i32",
            "K-means n_clusters exceeds the cuVS i32 range",
        )
        .with_fact("n_clusters", params.n_clusters)
        .with_fact("maximum_clusters", i32::MAX)
    })?;
    let max_iterations = i32::try_from(params.max_iterations).map_err(|_| {
        vector_input_error(
            node_id,
            VectorAlgorithm::KMeans,
            "max_iterations_exceeds_cuvs_i32",
            "K-means max_iterations exceeds the cuVS i32 range",
        )
        .with_fact("max_iterations", params.max_iterations)
        .with_fact("maximum_iterations", i32::MAX)
    })?;
    let n_init = i32::try_from(params.n_init).map_err(|_| {
        vector_input_error(
            node_id,
            VectorAlgorithm::KMeans,
            "n_init_exceeds_cuvs_i32",
            "K-means n_init exceeds the cuVS i32 range",
        )
        .with_fact("n_init", params.n_init)
        .with_fact("maximum_n_init", i32::MAX)
    })?;
    let init = match params.init {
        VectorKMeansInit::KMeansPlusPlus => KMeansInit::KMeansPlusPlus,
        VectorKMeansInit::Random => KMeansInit::Random,
        VectorKMeansInit::Relation => KMeansInit::Array,
    };
    let metric = match params.metric {
        VectorKMeansMetric::SqEuclidean => KMeansMetric::L2Expanded,
        VectorKMeansMetric::Euclidean => KMeansMetric::L2SqrtExpanded,
    };
    Ok(KMeansParams {
        n_clusters: usize::try_from(n_clusters).expect("checked nonnegative K-means clusters"),
        max_iterations,
        tolerance: params.tolerance,
        n_init,
        init,
        metric,
    })
}

fn native_pca_params(params: &VectorPcaParams, node_id: NodeId) -> Result<PcaParams> {
    let n_components = i32::try_from(params.n_components).map_err(|_| {
        vector_input_error(
            node_id,
            VectorAlgorithm::Pca,
            "component_count_exceeds_cuvs_i32",
            "PCA n_components exceeds the cuVS i32 range",
        )
        .with_fact("n_components", params.n_components)
        .with_fact("maximum_components", i32::MAX)
    })?;
    let iterations = i32::try_from(params.max_iterations).map_err(|_| {
        vector_input_error(
            node_id,
            VectorAlgorithm::Pca,
            "iterations_exceed_cuvs_i32",
            "PCA max_iterations exceeds the cuVS i32 range",
        )
        .with_fact("max_iterations", params.max_iterations)
        .with_fact("maximum_iterations", i32::MAX)
    })?;
    let tolerance = params.tolerance as f32;
    if !tolerance.is_finite() {
        return Err(vector_input_error(
            node_id,
            VectorAlgorithm::Pca,
            "tolerance_out_of_float32_range",
            "PCA tolerance cannot be represented by cuVS Float32",
        )
        .with_fact("tolerance", params.tolerance));
    }
    let solver = match params.solver {
        VectorPcaSolver::CovEigDq => PcaSolver::CovarianceDivideAndConquer,
        VectorPcaSolver::CovEigJacobi => PcaSolver::CovarianceJacobi,
    };
    Ok(PcaParams {
        n_components: usize::try_from(n_components).expect("checked nonnegative PCA components"),
        // SQL must preserve the input relation even when cuVS is allowed to
        // mutate a private packing allocation internally.
        copy: true,
        whiten: params.whiten,
        solver,
        tolerance,
        iterations,
        flip_signs_based_on_u: params.flip_signs_based_on_u,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "native cuVS call parameters are fixed by the FFI signature and stay explicit"
)]
pub(super) fn observe_native<T>(
    context: &ExecutionContext,
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
    strategy: &'static str,
    input_rows: usize,
    input_bytes: u64,
    output_rows: Option<usize>,
    output_bytes: Option<u64>,
    body: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let identity = vector_identity(node_id, algorithm, resources, native_version)
        .with_strategy_label(strategy)
        .with_input_rows(input_rows as u64)
        .with_input_bytes(input_bytes);
    let (observation, plan_execution_id, parent_span_id) = stage_context_from_execution(context);
    let guard = RuntimeOperatorStageGuard::start(
        observation,
        plan_execution_id,
        parent_span_id,
        RuntimeOperatorStageKind::VectorNative,
        identity,
    );
    match body() {
        Ok(value) => {
            guard.finish(output_rows.map(|rows| rows as u64), output_bytes);
            Ok(value)
        },
        Err(error) => {
            guard.fail(&error);
            Err(error)
        },
    }
}

fn observe_assembly(
    context: &ExecutionContext,
    node_id: NodeId,
    algorithm: VectorAlgorithm,
    resources: &CuvsResources,
    native_version: (u16, u16, u16),
    output_rows: usize,
    body: impl FnOnce() -> Result<GpuDataFrame>,
) -> Result<GpuDataFrame> {
    let identity = vector_identity(node_id, algorithm, resources, native_version);
    let (observation, plan_execution_id, parent_span_id) = stage_context_from_execution(context);
    let guard = RuntimeOperatorStageGuard::start(
        observation,
        plan_execution_id,
        parent_span_id,
        RuntimeOperatorStageKind::VectorAssemble,
        identity,
    );
    match body() {
        Ok(output) => {
            let output_bytes = match output.device_allocated_size_bytes() {
                Ok(output_bytes) => output_bytes,
                Err(error) => {
                    guard.fail(&error);
                    return Err(error);
                },
            };
            guard.finish(Some(output_rows as u64), Some(output_bytes));
            Ok(output)
        },
        Err(error) => {
            guard.fail(&error);
            Err(error)
        },
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, Field, Schema};
    use query_planning::{
        plan::{
            PlanNode, QueryPlanBuilder, VectorAlgorithm, VectorAlgorithmSpec, VectorPcaParams, VectorRowIdBinding,
            vector_pca_output_schema,
        },
        source::{GpuResidentSource, SourceNode},
    };
    use query_runtime::runtime::{ExecutionCancellation, StandaloneConfig};

    use super::*;

    #[test]
    fn dispatch_rejects_an_element_outside_an_operation_sealed_set() {
        let mut builder = QueryPlanBuilder::new();
        let node_id = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new(
            "input",
            Arc::new(Schema::new(vec![Field::new("x", DataType::Float64, false)])),
        )));
        let error = require_vector_element::<f32>(TypeId::Float64, node_id, VectorAlgorithm::Pca, "input")
            .expect_err("PCA has no Float64 kernel");
        assert_eq!(error.code(), QueryErrorCode::UnsupportedType);
        assert_eq!(error.fact_value("reason"), Some("unsupported_vector_element_type"));
        assert_eq!(error.fact_value("element"), Some("float64"));
        let unsupported_arrow =
            unsupported_vector_element(node_id, VectorAlgorithm::Pca, "input", None).with_fact("arrow_type", "Float16");
        assert_eq!(unsupported_arrow.fact_value("element"), None);
        assert_eq!(unsupported_arrow.fact_value("arrow_type"), Some("Float16"));
    }

    #[test]
    fn dispatch_requires_matching_element_types_before_native_execution() {
        let mut builder = QueryPlanBuilder::new();
        let node_id = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new(
            "input",
            Arc::new(Schema::new(vec![Field::new("x", DataType::Float32, false)])),
        )));
        let error =
            require_matching_elements(TypeId::Float32, TypeId::Float64, node_id, VectorAlgorithm::PairwiseDistance)
                .expect_err("mixed pairwise inputs");
        assert_eq!(error.fact_value("reason"), Some("vector_element_type_mismatch"));
    }

    #[test]
    fn direct_enabled_execution_observes_pre_cancel_before_resources_or_inputs() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("x", DataType::Float32, false),
        ]));
        let mut builder = QueryPlanBuilder::new();
        let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("missing", Arc::clone(&schema))));
        let params = VectorPcaParams::new(VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["x"]), 1);
        let root = builder
            .add_vector_algorithm(
                vec![input],
                VectorAlgorithmSpec::new(
                    VectorAlgorithm::Pca,
                    VectorAlgorithmParams::Pca(params),
                    vector_pca_output_schema(DataType::Int64, 1),
                ),
            )
            .unwrap();
        let plan = builder.finish_gpu_resident(root).unwrap();
        let PlanNode::VectorAlgorithm(node) = &plan.node(root).expect("vector node").kind else {
            panic!("root should remain a vector node");
        };
        let cancellation = ExecutionCancellation::new();
        cancellation.cancel();
        let context = ExecutionContext::standalone(StandaloneConfig { cancellation, ..StandaloneConfig::default() })
            .expect("cancelled execution context");

        let metrics = ExecutionMetrics::detached("pre_cancelled_vector");
        let error = match execute_vector_algorithm(
            &context,
            &plan,
            root,
            node,
            &BTreeMap::new(),
            VectorSearchInputs::default(),
            &metrics,
        ) {
            Ok(_) => panic!("pre-cancelled direct execution must stop before resource or input access"),
            Err(error) => error,
        };
        assert_eq!(error.code(), QueryErrorCode::Cancelled);
        assert_eq!(error.operation(), EXECUTE_OPERATION);
    }
}
