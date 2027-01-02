use cudf::{CudfType, DataType as CudfDataType, core::DeviceSlice};
use cugraph::{
    centrality::{PersonalizationVector, PersonalizedPageRankParams},
    cudf_interop::device_array_view_from_slice,
    types::{CugraphElement, DataType as CugraphDataType},
};
use query_planning::plan::{
    GraphAlgorithmParams, GraphAlgorithmSpec, GraphBetweennessSeeds, GraphPageRankPersonalizationInput,
    GraphPredicateInput, planned_resident_graph_key,
};
use query_runtime::runtime::resident::ResidentReads;

use super::{
    DataFrame, ExecutionContext, GpuDataFrame, GraphAlgorithmExecutionInputs, GraphAlgorithmExecutionResult,
    QueryError, QueryErrorCode, Result, betweenness_centrality_params, cudf_query_error,
    edge_betweenness_centrality_params, eigenvector_centrality_params, hits_params, katz_centrality_params,
    map_cugraph_error, normalize_graph_result_schema, pagerank_params, personalized_pagerank_params, project_edge_list,
    rename_result_columns, run_with_accounted_resident_cugraph_graph, run_with_cugraph_graph, table_graph_options,
    validation::scaled_personalization_values,
};

pub(super) fn execute_pagerank(
    context: &ExecutionContext,
    spec: &GraphAlgorithmSpec,
    inputs: GraphAlgorithmExecutionInputs,
) -> Result<GraphAlgorithmExecutionResult> {
    let input = inputs.edge_list;
    let GraphAlgorithmParams::PageRank(params) = &spec.params else {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.graph_algorithm.pagerank",
            "PageRank graph algorithm node carried non-PageRank parameters",
        )
        .with_fact("algorithm", spec.algorithm.as_str()));
    };

    let resident_key = input.graph_residency().and_then(|descriptor| planned_resident_graph_key(descriptor, spec));
    let reads = ResidentReads::of([&input]);
    let input = input.into_frame();
    let (edges, _) = project_edge_list(input, spec)?;
    let options = table_graph_options(spec);
    let pr_params = pagerank_params(params)?;

    let run_pagerank = |runtime: &cudf::Runtime,
                        entered: &cugraph::EnteredContext<'_>,
                        graph: &mut cugraph::Graph<cugraph::Transposed>| {
        let result = graph
            .pagerank(entered, &pr_params)
            .map_err(map_cugraph_error("query_engine.graph_algorithm.pagerank", "cuGraph PageRank failed"))?;
        let converged = result.converged().map_or_else(|_| "unknown".to_string(), |value| value.to_string());
        let algorithm_metadata = format!("converged={},iterations={}", converged, result.num_iterations());
        let frame = result.to_dataframe(runtime).map_err(map_cugraph_error(
            "query_engine.graph_algorithm.pagerank_result",
            "failed to convert cuGraph PageRank result to cudf DataFrame",
        ))?;
        Ok(GraphAlgorithmExecutionResult {
            frame: normalize_graph_result_schema(frame, &spec.output_schema)?,
            algorithm_metadata,
            cache_scope_peak_bytes: None,
            resident_cache: None,
        })
    };
    {
        run_with_accounted_resident_cugraph_graph::<cugraph::Transposed, _>(
            context,
            &reads,
            edges,
            options,
            resident_key,
            "algeon_datafusion_cugraph_pagerank",
            run_pagerank,
        )
    }
}

pub(super) fn execute_personalized_pagerank(
    context: &ExecutionContext,
    spec: &GraphAlgorithmSpec,
    mut inputs: GraphAlgorithmExecutionInputs,
) -> Result<GraphAlgorithmExecutionResult> {
    let input = inputs.edge_list;
    let GraphAlgorithmParams::PersonalizedPageRank(params) = &spec.params else {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.graph_algorithm.personalized_pagerank",
            "PersonalizedPageRank graph algorithm node carried non-PersonalizedPageRank parameters",
        )
        .with_fact("algorithm", spec.algorithm.as_str()));
    };
    let personalization_frame = inputs.side_inputs.remove(&params.personalization.input).ok_or_else(|| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.graph_algorithm.personalized_pagerank",
            "PersonalizedPageRank graph algorithm node is missing its personalization side input",
        )
        .with_fact("side_input_ordinal", params.personalization.input)
    })?;

    let input = input.into_frame();
    let (edges, vertex_type) = project_edge_list(input, spec)?;
    let options = table_graph_options(spec);
    let ppr_params = personalized_pagerank_params(&params.pagerank)?;
    let personalization_frame = personalization_frame.into_frame();
    let personalization = &params.personalization;

    run_with_cugraph_graph::<cugraph::Transposed, _>(
        context,
        edges,
        options,
        "algeon_datafusion_cugraph_personalized_pagerank",
        |runtime, entered, graph| match vertex_type {
            cudf::TypeId::Int32 => match graph.weight_dtype() {
                CugraphDataType::Float32 => personalized_pagerank_typed::<i32, f32>(
                    &personalization_frame,
                    personalization,
                    runtime,
                    entered,
                    graph,
                    &ppr_params,
                    spec,
                ),
                CugraphDataType::Float64 => personalized_pagerank_typed::<i32, f64>(
                    &personalization_frame,
                    personalization,
                    runtime,
                    entered,
                    graph,
                    &ppr_params,
                    spec,
                ),
                dtype => Err(personalized_pagerank_unsupported_weight_dtype(dtype)),
            },
            cudf::TypeId::Int64 => match graph.weight_dtype() {
                CugraphDataType::Float32 => personalized_pagerank_typed::<i64, f32>(
                    &personalization_frame,
                    personalization,
                    runtime,
                    entered,
                    graph,
                    &ppr_params,
                    spec,
                ),
                CugraphDataType::Float64 => personalized_pagerank_typed::<i64, f64>(
                    &personalization_frame,
                    personalization,
                    runtime,
                    entered,
                    graph,
                    &ppr_params,
                    spec,
                ),
                dtype => Err(personalized_pagerank_unsupported_weight_dtype(dtype)),
            },
            dtype => Err(QueryError::new(
                QueryErrorCode::UnsupportedType,
                "query_engine.graph_algorithm.personalized_pagerank",
                "personalized PageRank requires Int32 or Int64 graph vertices",
            )
            .with_fact("vertex_dtype", format!("{dtype:?}"))),
        },
    )
}

pub(super) fn execute_eigenvector_centrality(
    context: &ExecutionContext,
    spec: &GraphAlgorithmSpec,
    inputs: GraphAlgorithmExecutionInputs,
) -> Result<GraphAlgorithmExecutionResult> {
    let input = inputs.edge_list;
    let GraphAlgorithmParams::EigenvectorCentrality(params) = &spec.params else {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.graph_algorithm.eigenvector_centrality",
            "EigenvectorCentrality graph algorithm node carried non-EigenvectorCentrality parameters",
        )
        .with_fact("algorithm", spec.algorithm.as_str()));
    };

    let input = input.into_frame();
    let (edges, _) = project_edge_list(input, spec)?;
    let options = table_graph_options(spec);
    let evc_params = eigenvector_centrality_params(params)?;

    run_with_cugraph_graph::<cugraph::Transposed, _>(
        context,
        edges,
        options,
        "algeon_datafusion_cugraph_eigenvector_centrality",
        |runtime, entered, graph| {
            let result = graph.eigenvector_centrality(entered, &evc_params).map_err(map_cugraph_error(
                "query_engine.graph_algorithm.eigenvector_centrality",
                "cuGraph eigenvector centrality failed",
            ))?;
            let converged = result.converged().map_or_else(|_| "unknown".to_string(), |value| value.to_string());
            let algorithm_metadata = format!("converged={},iterations={}", converged, result.num_iterations());
            let frame = result.to_dataframe(runtime).map_err(map_cugraph_error(
                "query_engine.graph_algorithm.eigenvector_centrality_result",
                "failed to convert cuGraph eigenvector centrality result to cudf DataFrame",
            ))?;
            Ok(GraphAlgorithmExecutionResult {
                frame: normalize_graph_result_schema(frame, &spec.output_schema)?,
                algorithm_metadata,
                cache_scope_peak_bytes: None,
                resident_cache: None,
            })
        },
    )
}

pub(super) fn execute_hits(
    context: &ExecutionContext,
    spec: &GraphAlgorithmSpec,
    inputs: GraphAlgorithmExecutionInputs,
) -> Result<GraphAlgorithmExecutionResult> {
    let input = inputs.edge_list;
    let GraphAlgorithmParams::Hits(params) = &spec.params else {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.graph_algorithm.hits",
            "HITS graph algorithm node carried non-HITS parameters",
        )
        .with_fact("algorithm", spec.algorithm.as_str()));
    };

    let input = input.into_frame();
    let (edges, _) = project_edge_list(input, spec)?;
    let options = table_graph_options(spec);
    let h_params = hits_params(params)?;

    run_with_cugraph_graph::<cugraph::Transposed, _>(
        context,
        edges,
        options,
        "algeon_datafusion_cugraph_hits",
        |runtime, entered, graph| {
            let result = graph
                .hits(entered, &h_params)
                .map_err(map_cugraph_error("query_engine.graph_algorithm.hits", "cuGraph HITS failed"))?;
            let converged = result.converged().map_or_else(|_| "unknown".to_string(), |value| value.to_string());
            let algorithm_metadata = format!(
                "converged={converged},iterations={},hub_score_differences={}",
                result.number_of_iterations(),
                result.hub_score_differences(),
            );
            // Upstream HITS emits `vertex` / `hub` / `authority`; the stable
            // SQL schema renames the score columns to `hub_score` /
            // `authority_score` so the meaning is unambiguous at query time.
            let frame = result.to_dataframe(runtime).map_err(map_cugraph_error(
                "query_engine.graph_algorithm.hits_result",
                "failed to convert cuGraph HITS result to cudf DataFrame",
            ))?;
            let frame =
                frame.rename_columns([("hub", "hub_score"), ("authority", "authority_score")]).map_err(|error| {
                    cudf_query_error(
                        "query_engine.graph_algorithm.hits_result",
                        "failed to rename HITS score columns to the stable SQL schema",
                        error,
                    )
                })?;
            Ok(GraphAlgorithmExecutionResult {
                frame: normalize_graph_result_schema(frame, &spec.output_schema)?,
                algorithm_metadata,
                cache_scope_peak_bytes: None,
                resident_cache: None,
            })
        },
    )
}

pub(super) fn execute_betweenness_centrality(
    context: &ExecutionContext,
    spec: &GraphAlgorithmSpec,
    inputs: GraphAlgorithmExecutionInputs,
) -> Result<GraphAlgorithmExecutionResult> {
    let input = inputs.edge_list;
    let GraphAlgorithmParams::BetweennessCentrality(params) = &spec.params else {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.graph_algorithm.betweenness_centrality",
            "BetweennessCentrality graph algorithm node carried non-BetweennessCentrality parameters",
        )
        .with_fact("algorithm", spec.algorithm.as_str()));
    };

    let input = input.into_frame();
    let (edges, vertex_type) = project_edge_list(input, spec)?;
    let seed_count =
        params.seeds.as_ref().map(|seeds| betweenness_seed_count(seeds, &inputs.side_inputs)).transpose()?;
    let i32_seeds = match (vertex_type, params.seeds.as_ref()) {
        (cudf::TypeId::Int32, Some(seeds)) => {
            Some(betweenness_i32_seeds(&context.runtime()?, seeds, &inputs.side_inputs)?)
        },
        _ => None,
    };
    let i64_seeds = match (vertex_type, params.seeds.as_ref()) {
        (cudf::TypeId::Int64, Some(seeds)) => {
            Some(betweenness_i64_seeds(&context.runtime()?, seeds, &inputs.side_inputs)?)
        },
        _ => None,
    };
    let options = table_graph_options(spec);
    let bc_params = betweenness_centrality_params(params);

    run_with_cugraph_graph::<cugraph::Forward, _>(
        context,
        edges,
        options,
        "algeon_datafusion_cugraph_betweenness_centrality",
        |runtime, entered, graph| {
            let result = match vertex_type {
                cudf::TypeId::Int32 => match i32_seeds.as_deref() {
                    Some(seeds) => graph.betweenness_centrality(entered, seeds, &bc_params),
                    None => graph.betweenness_centrality_all(entered, &bc_params),
                },
                cudf::TypeId::Int64 => match i64_seeds.as_deref() {
                    Some(seeds) => graph.betweenness_centrality(entered, seeds, &bc_params),
                    None => graph.betweenness_centrality_all(entered, &bc_params),
                },
                dtype => {
                    return Err(QueryError::new(
                        QueryErrorCode::UnsupportedType,
                        "query_engine.graph_algorithm.betweenness_centrality",
                        "betweenness centrality requires Int32 or Int64 graph vertices",
                    )
                    .with_fact("vertex_dtype", format!("{dtype:?}")));
                },
            }
            .map_err(map_cugraph_error(
                "query_engine.graph_algorithm.betweenness_centrality",
                "cuGraph betweenness centrality failed",
            ))?;
            let frame = result.to_dataframe(runtime).map_err(map_cugraph_error(
                "query_engine.graph_algorithm.betweenness_centrality_result",
                "failed to convert cuGraph betweenness centrality result to cudf DataFrame",
            ))?;
            let algorithm_metadata = betweenness_algorithm_metadata(seed_count, params.normalized);
            Ok(GraphAlgorithmExecutionResult {
                frame: normalize_graph_result_schema(frame, &spec.output_schema)?,
                algorithm_metadata,
                cache_scope_peak_bytes: None,
                resident_cache: None,
            })
        },
    )
}

pub(super) fn execute_edge_betweenness_centrality(
    context: &ExecutionContext,
    spec: &GraphAlgorithmSpec,
    inputs: GraphAlgorithmExecutionInputs,
) -> Result<GraphAlgorithmExecutionResult> {
    let input = inputs.edge_list;
    let GraphAlgorithmParams::EdgeBetweennessCentrality(params) = &spec.params else {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.graph_algorithm.edge_betweenness_centrality",
            "EdgeBetweennessCentrality graph algorithm node carried non-EdgeBetweennessCentrality parameters",
        )
        .with_fact("algorithm", spec.algorithm.as_str()));
    };

    let input = input.into_frame();
    let (edges, vertex_type) = project_edge_list(input, spec)?;
    let seed_count =
        params.seeds.as_ref().map(|seeds| betweenness_seed_count(seeds, &inputs.side_inputs)).transpose()?;
    let i32_seeds = match (vertex_type, params.seeds.as_ref()) {
        (cudf::TypeId::Int32, Some(seeds)) => {
            Some(betweenness_i32_seeds(&context.runtime()?, seeds, &inputs.side_inputs)?)
        },
        _ => None,
    };
    let i64_seeds = match (vertex_type, params.seeds.as_ref()) {
        (cudf::TypeId::Int64, Some(seeds)) => {
            Some(betweenness_i64_seeds(&context.runtime()?, seeds, &inputs.side_inputs)?)
        },
        _ => None,
    };
    let options = table_graph_options(spec);
    let ebc_params = edge_betweenness_centrality_params(params);

    run_with_cugraph_graph::<cugraph::Forward, _>(
        context,
        edges,
        options,
        "algeon_datafusion_cugraph_edge_betweenness_centrality",
        |runtime, entered, graph| {
            let result = match vertex_type {
                cudf::TypeId::Int32 => match i32_seeds.as_deref() {
                    Some(seeds) => graph.edge_betweenness_centrality(entered, seeds, &ebc_params),
                    None => graph.edge_betweenness_centrality_all(entered, &ebc_params),
                },
                cudf::TypeId::Int64 => match i64_seeds.as_deref() {
                    Some(seeds) => graph.edge_betweenness_centrality(entered, seeds, &ebc_params),
                    None => graph.edge_betweenness_centrality_all(entered, &ebc_params),
                },
                dtype => {
                    return Err(QueryError::new(
                        QueryErrorCode::UnsupportedType,
                        "query_engine.graph_algorithm.edge_betweenness_centrality",
                        "edge betweenness centrality requires Int32 or Int64 graph vertices",
                    )
                    .with_fact("vertex_dtype", format!("{dtype:?}")));
                },
            }
            .map_err(map_cugraph_error(
                "query_engine.graph_algorithm.edge_betweenness_centrality",
                "cuGraph edge betweenness centrality failed",
            ))?;
            let frame = result.to_dataframe(runtime).map_err(map_cugraph_error(
                "query_engine.graph_algorithm.edge_betweenness_centrality_result",
                "failed to convert cuGraph edge betweenness centrality result to cudf DataFrame",
            ))?;
            let frame = rename_result_columns(
                frame,
                &[("source", "src"), ("destination", "dst"), ("score", "value")],
                "query_engine.graph_algorithm.edge_betweenness_centrality_result",
            )?;
            let algorithm_metadata = betweenness_algorithm_metadata(seed_count, params.normalized);
            Ok(GraphAlgorithmExecutionResult {
                frame: normalize_graph_result_schema(frame, &spec.output_schema)?,
                algorithm_metadata,
                cache_scope_peak_bytes: None,
                resident_cache: None,
            })
        },
    )
}

fn betweenness_i32_seeds(
    runtime: &cudf::Runtime,
    seeds: &GraphBetweennessSeeds,
    side_inputs: &std::collections::BTreeMap<usize, GpuDataFrame>,
) -> Result<Vec<i32>> {
    match seeds {
        GraphBetweennessSeeds::I64(values) => values
            .iter()
            .map(|value| {
                i32::try_from(*value).map_err(|_| {
                    QueryError::new(
                        QueryErrorCode::InvalidPlan,
                        "query_engine.graph_algorithm.betweenness_seeds",
                        "betweenness seed vertex does not fit Int32 graph vertex dtype",
                    )
                    .with_fact("seed_vertex", *value)
                })
            })
            .collect(),
        GraphBetweennessSeeds::Input { input, .. } => {
            betweenness_input_series(runtime, input, side_inputs, cudf::TypeId::Int32)?.to_vec_strict::<i32>().map_err(
                |error| {
                    cudf_query_error(
                        "query_engine.graph_algorithm.betweenness_seeds",
                        "failed to read encoded Int32 betweenness seeds",
                        error,
                    )
                },
            )
        },
    }
}

fn betweenness_i64_seeds(
    runtime: &cudf::Runtime,
    seeds: &GraphBetweennessSeeds,
    side_inputs: &std::collections::BTreeMap<usize, GpuDataFrame>,
) -> Result<Vec<i64>> {
    match seeds {
        GraphBetweennessSeeds::I64(values) => Ok(values.clone()),
        GraphBetweennessSeeds::Input { input, .. } => {
            betweenness_input_series(runtime, input, side_inputs, cudf::TypeId::Int64)?.to_vec_strict::<i64>().map_err(
                |error| {
                    cudf_query_error(
                        "query_engine.graph_algorithm.betweenness_seeds",
                        "failed to read encoded Int64 betweenness seeds",
                        error,
                    )
                },
            )
        },
    }
}

fn betweenness_seed_count(
    seeds: &GraphBetweennessSeeds,
    side_inputs: &std::collections::BTreeMap<usize, GpuDataFrame>,
) -> Result<u64> {
    match seeds {
        GraphBetweennessSeeds::I64(values) => Ok(values.len() as u64),
        GraphBetweennessSeeds::Input { input, row_count_upper_bound } => {
            let rows = side_inputs.get(&input.input).map(|frame| frame.num_rows() as u64).ok_or_else(|| {
                QueryError::new(
                    QueryErrorCode::InvalidPlan,
                    "query_engine.graph_algorithm.betweenness_seeds",
                    "betweenness seed side input was not executed",
                )
                .with_fact("side_input_ordinal", input.input)
                .with_fact("column", &input.column)
            })?;
            if rows > *row_count_upper_bound {
                return Err(QueryError::new(
                    QueryErrorCode::InvalidPlan,
                    "query_engine.graph_algorithm.betweenness_seeds",
                    "betweenness seed side input exceeded its proven row-count bound",
                )
                .with_fact("side_input_rows", rows)
                .with_fact("row_count_upper_bound", *row_count_upper_bound));
            }
            Ok(rows)
        },
    }
}

/// The seed column on `runtime`, which the host then reads on that runtime's
/// stream instead of the stream that owns the side input.
fn betweenness_input_series(
    runtime: &cudf::Runtime,
    input: &GraphPredicateInput,
    side_inputs: &std::collections::BTreeMap<usize, GpuDataFrame>,
    vertex_type: cudf::TypeId,
) -> Result<cudf::Series> {
    let frame = side_inputs.get(&input.input).ok_or_else(|| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.graph_algorithm.betweenness_seeds",
            "betweenness seed side input was not executed",
        )
        .with_fact("side_input_ordinal", input.input)
        .with_fact("column", &input.column)
    })?;
    let series = frame.frame().series(&input.column).map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.betweenness_seeds",
            "failed to resolve the betweenness seed side-input column",
            error,
        )
    })?;
    let side_input_dtype = series.dtype().map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.betweenness_seeds",
            "failed to inspect the betweenness seed side-input dtype",
            error,
        )
    })?;
    if series.is_empty() || series.null_count() != 0 || side_input_dtype.id() != vertex_type {
        return Err(QueryError::new(
            QueryErrorCode::GraphInputInvalid,
            "query_engine.graph_algorithm.betweenness_seeds",
            "betweenness seed side input must be non-empty, non-null, and match the graph vertex dtype",
        )
        .with_fact(
            "reason",
            if series.is_empty() {
                "required_side_input_empty"
            } else if series.null_count() != 0 {
                "null_value"
            } else {
                "side_input_type_mismatch"
            },
        )
        .with_fact("side_input_rows", series.len())
        .with_fact("side_input_null_rows", series.null_count())
        .with_fact("side_input_dtype", format!("{:?}", side_input_dtype.id()))
        .with_fact("vertex_dtype", format!("{vertex_type:?}")));
    }
    series.copy_into_runtime(runtime).map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.betweenness_seeds",
            "failed to copy the betweenness seed side input into the query runtime",
            error,
        )
    })
}

fn betweenness_algorithm_metadata(seed_count: Option<u64>, normalized: bool) -> String {
    match seed_count {
        Some(seed_count) => format!("approximate=true,seed_count={seed_count},normalized={normalized}"),
        None => format!("approximate=false,seed_count=all,normalized={normalized}"),
    }
}

pub(super) fn execute_katz_centrality(
    context: &ExecutionContext,
    spec: &GraphAlgorithmSpec,
    inputs: GraphAlgorithmExecutionInputs,
) -> Result<GraphAlgorithmExecutionResult> {
    let input = inputs.edge_list;
    let GraphAlgorithmParams::KatzCentrality(params) = &spec.params else {
        return Err(QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.graph_algorithm.katz_centrality",
            "KatzCentrality graph algorithm node carried non-KatzCentrality parameters",
        )
        .with_fact("algorithm", spec.algorithm.as_str()));
    };

    let input = input.into_frame();
    let (edges, _) = project_edge_list(input, spec)?;
    let options = table_graph_options(spec);
    let kc_params = katz_centrality_params(params)?;

    run_with_cugraph_graph::<cugraph::Transposed, _>(
        context,
        edges,
        options,
        "algeon_datafusion_cugraph_katz_centrality",
        |runtime, entered, graph| {
            let result = graph.katz_centrality(entered, &kc_params).map_err(map_cugraph_error(
                "query_engine.graph_algorithm.katz_centrality",
                "cuGraph Katz centrality failed",
            ))?;
            let converged = result.converged().map_or_else(|_| "unknown".to_string(), |value| value.to_string());
            let algorithm_metadata = format!("converged={},iterations={}", converged, result.num_iterations());
            let frame = result.to_dataframe(runtime).map_err(map_cugraph_error(
                "query_engine.graph_algorithm.katz_centrality_result",
                "failed to convert cuGraph Katz centrality result to cudf DataFrame",
            ))?;
            Ok(GraphAlgorithmExecutionResult {
                frame: normalize_graph_result_schema(frame, &spec.output_schema)?,
                algorithm_metadata,
                cache_scope_peak_bytes: None,
                resident_cache: None,
            })
        },
    )
}

fn personalized_pagerank_typed<V, W>(
    personalization_frame: &DataFrame,
    personalization: &GraphPageRankPersonalizationInput,
    runtime: &cudf::Runtime,
    entered: &cugraph::EnteredContext<'_>,
    graph: &mut cugraph::Graph<cugraph::Transposed>,
    params: &PersonalizedPageRankParams,
    spec: &GraphAlgorithmSpec,
) -> Result<GraphAlgorithmExecutionResult>
where
    V: CudfType + CugraphElement,
    W: CudfType + CugraphElement,
{
    let vertices = personalization_series(personalization_frame, &personalization.vertex, "personalization_vertex")?;
    validate_personalization_series(&vertices, "personalization_vertex")?;
    let values = personalization_values_series::<W>(personalization_frame, &personalization.value, runtime, spec)?;
    let vertex_slice = personalization_device_slice::<V>(&vertices, "personalization_vertex")?;
    let value_slice = personalization_device_slice::<W>(&values, "personalization_value")?;
    let vertex_view = personalization_device_view::<V>(&vertex_slice, "personalization_vertex")?;
    let value_view = personalization_device_view::<W>(&value_slice, "personalization_value")?;
    let personalization = PersonalizationVector { vertices: &vertex_view, values: &value_view };
    let result = graph.personalized_pagerank(entered, params, &personalization).map_err(map_cugraph_error(
        "query_engine.graph_algorithm.personalized_pagerank",
        "cuGraph personalized PageRank failed",
    ))?;
    let converged = result.converged().map_or_else(|_| "unknown".to_string(), |value| value.to_string());
    let algorithm_metadata = format!("converged={},iterations={}", converged, result.num_iterations());
    let frame = result.to_dataframe(runtime).map_err(map_cugraph_error(
        "query_engine.graph_algorithm.personalized_pagerank_result",
        "failed to convert cuGraph personalized PageRank result to cudf DataFrame",
    ))?;
    Ok(GraphAlgorithmExecutionResult {
        frame: normalize_graph_result_schema(frame, &spec.output_schema)?,
        algorithm_metadata,
        cache_scope_peak_bytes: None,
        resident_cache: None,
    })
}

/// The checked and scaled personalization values in the type of the graph
/// weights.
fn personalization_values_series<W>(
    frame: &DataFrame,
    column: &str,
    runtime: &cudf::Runtime,
    spec: &GraphAlgorithmSpec,
) -> Result<cudf::Series>
where
    W: CudfType + CugraphElement,
{
    let values = personalization_series(frame, column, "personalization_value")?;
    validate_personalization_series(&values, "personalization_value")?;
    let target = match W::data_type() {
        CugraphDataType::Float32 => cudf::TypeId::Float32,
        CugraphDataType::Float64 => cudf::TypeId::Float64,
        dtype => return Err(personalized_pagerank_unsupported_weight_dtype(dtype)),
    };
    let dtype = values.dtype().map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.personalized_pagerank",
            "failed to inspect personalized PageRank value dtype",
            error,
        )
        .with_fact("column", column)
    })?;
    if !matches!(dtype.id(), cudf::TypeId::Float32 | cudf::TypeId::Float64) {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedType,
            "query_engine.graph_algorithm.personalized_pagerank",
            "personalized PageRank value column type is unsupported",
        )
        .with_fact("column", column)
        .with_fact("dtype", format!("{dtype:?}")));
    }
    // Narrowing comes after the check and the scaling, because it can turn a
    // value into zero or infinity.
    let values = scaled_personalization_values(runtime, spec, column, values)?;
    if dtype.id() == target {
        return Ok(values);
    }
    let overrides = runtime.exec();
    values.on(overrides).astype(CudfDataType::new(target)).map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.personalized_pagerank",
            "failed to cast personalized PageRank values to the graph weight dtype",
            error,
        )
        .with_fact("column", column)
        .with_fact("source_dtype", format!("{dtype:?}"))
        .with_fact("target_dtype", format!("{target:?}"))
    })
}

fn personalization_series(frame: &DataFrame, column: &str, role: &'static str) -> Result<cudf::Series> {
    frame.series(column).map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.personalized_pagerank",
            "failed to access personalized PageRank input column",
            error,
        )
        .with_fact("role", role)
        .with_fact("column", column)
    })
}

fn personalization_device_slice<'a, T: CudfType>(
    series: &'a cudf::Series,
    role: &'static str,
) -> Result<DeviceSlice<'a>> {
    series.as_column().device_slice::<T>().map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.personalized_pagerank",
            "failed to borrow personalized PageRank input device slice",
            error,
        )
        .with_fact("role", role)
    })
}

fn personalization_device_view<'a, T: CugraphElement>(
    slice: &'a DeviceSlice<'a>,
    role: &'static str,
) -> Result<cugraph::DeviceArrayView<'a, T>> {
    device_array_view_from_slice::<T>(slice)
        .map_err(map_cugraph_error(
            "query_engine.graph_algorithm.personalized_pagerank",
            "failed to wrap personalized PageRank input as a cuGraph device-array view",
        ))
        .map_err(|error| error.with_fact("role", role))
}

fn validate_personalization_series(series: &cudf::Series, role: &'static str) -> Result<()> {
    if series.null_count() == 0 {
        return Ok(());
    }
    Err(QueryError::new(
        QueryErrorCode::InvalidPlan,
        "query_engine.graph_algorithm.personalized_pagerank",
        "personalized PageRank side-input columns must be non-null",
    )
    .with_fact("role", role)
    .with_fact("null_count", series.null_count()))
}

fn personalized_pagerank_unsupported_weight_dtype(dtype: CugraphDataType) -> QueryError {
    QueryError::new(
        QueryErrorCode::UnsupportedType,
        "query_engine.graph_algorithm.personalized_pagerank",
        "personalized PageRank requires Float32 or Float64 graph weights",
    )
    .with_fact("weight_dtype", dtype.to_string())
}
