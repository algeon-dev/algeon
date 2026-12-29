use serde_json::{Map, Value};

use super::{
    CugraphAlgorithm, CugraphAlgorithmParams, CugraphBetweennessSeeds, CugraphBfsOutputMode, CugraphBfsSource,
    CugraphBfsSourceVertex, CugraphDuplicateEdges, CugraphGraphConstructionPolicy, CugraphGraphOptions,
    CugraphKCoreDegreeType, CugraphPageRankParams, CugraphSpectralClusteringParams, CugraphSqlConfig,
    CugraphVertexSelector,
    definitions::{CugraphArgumentKind, CugraphArgumentType, CugraphValueDefinition, arguments_for_algorithm},
    error::{invalid_option, missing_option, plan, unknown_option, unsupported_option},
};
use crate::{
    error::{Error, Result},
    gpu_functions::unknown_name_message,
};

pub(super) fn default_options(
    algorithm: CugraphAlgorithm,
    config: &CugraphSqlConfig,
    source: Option<CugraphBfsSource>,
) -> Result<(CugraphGraphOptions, CugraphAlgorithmParams)> {
    if algorithm == CugraphAlgorithm::Sssp && source.is_none() {
        let definition = declared_value_definition(algorithm, "source_vertex")?;
        return Err(annotate_option_error(
            missing_option(format!(
                "cugraph_sssp option 'source_vertex' is required and must be {}",
                definition.accepted_values()
            )),
            algorithm,
            "source_vertex",
        ));
    }
    let mut graph_options = config.default_graph_options.clone();
    // Several algorithms require (or are only semantically meaningful on)
    // undirected graphs. Set directed=false before parsing user-supplied
    // options so default calls match the Python cuGraph oracle semantics.
    //
    // - WCC: cuGraph WCC requires a symmetric graph by API contract.
    // - triangle_count_all / core_number / k_core: Python cuGraph enforces
    //   undirected; libcugraph accepts directed but produces different
    //   (non-comparable) results, so the adapter default aligns with the
    //   Python oracle to keep parity meaningful.
    // - minimum_spanning_tree / spectral_modularity_maximization: cuGraph
    //   requires an undirected/symmetric graph for these cuGraph C API operations.
    graph_options = algorithm.effective_default_graph_options(&graph_options);
    let params = CugraphAlgorithmParams::from_native_defaults(algorithm, source)?;
    Ok((graph_options, params))
}

pub(super) fn validate_graph_directedness(
    algorithm: CugraphAlgorithm,
    graph_options: &CugraphGraphOptions,
) -> Result<()> {
    let Some(required) = algorithm.native_algorithm().definition().required_graph_directedness() else {
        return Ok(());
    };
    if graph_options.directed == required {
        return Ok(());
    }
    if algorithm.is_similarity() && !required {
        return Err(unsupported_option(format!(
            "{} requires directed=false so cuGraph receives a symmetric graph",
            algorithm.function_name()
        )));
    }
    let message = match (algorithm, required) {
        (CugraphAlgorithm::StronglyConnectedComponents, true) => {
            "cugraph_strongly_connected_components requires directed=true; use \
             cugraph_weakly_connected_components for weak/undirected components"
        },
        (CugraphAlgorithm::WeaklyConnectedComponents, false) => {
            "cugraph_weakly_connected_components requires directed=false so cuGraph receives a symmetric graph"
        },
        (CugraphAlgorithm::MinimumSpanningTree, false) => {
            "cugraph_minimum_spanning_tree requires directed=false so cuGraph receives an undirected graph"
        },
        (CugraphAlgorithm::SpectralModularityMaximization, false) => {
            "cugraph_spectral_modularity_maximization requires directed=false so cuGraph receives an undirected graph"
        },
        _ if required => "cuGraph algorithm requires directed=true",
        _ => "cuGraph algorithm requires directed=false",
    };
    Err(unsupported_option(message))
}

/// Rejects a `duplicate_edges` rule that graph construction would not apply.
pub(super) fn validate_duplicate_edges(
    algorithm: CugraphAlgorithm,
    graph_options: &CugraphGraphOptions,
    has_weight: bool,
    has_edge_id: bool,
) -> Result<()> {
    let Some(rule) = graph_options.duplicate_edges else {
        return Ok(());
    };
    if graph_options.construction_policy == CugraphGraphConstructionPolicy::RawLibcugraph {
        return Err(invalid_option(
            "duplicate_edges has no effect with construction_policy => 'raw_libcugraph', which passes duplicate edges \
             to libcugraph; remove one of the two options",
        ));
    }
    if rule == CugraphDuplicateEdges::Sum && !has_weight {
        let message = if algorithm.native_algorithm().consumes_weight() {
            "duplicate_edges => 'sum' adds edge weights, but the edges relation has no weight column".to_string()
        } else {
            format!("{} ignores edge weights, so duplicate_edges must be 'error' or 'last'", algorithm.function_name())
        };
        return Err(invalid_option(message));
    }
    if rule == CugraphDuplicateEdges::Sum && has_edge_id {
        return Err(invalid_option(
            "duplicate_edges => 'sum' merges edges, which leaves no single edge_id; remove edge_id from the edges \
             relation",
        ));
    }
    Ok(())
}

pub(super) fn apply_options(
    algorithm: CugraphAlgorithm,
    object: &Map<String, Value>,
    graph_options: &mut CugraphGraphOptions,
    params: &mut CugraphAlgorithmParams,
) -> Result<()> {
    for (key, value) in object {
        apply_option(algorithm, key, value, graph_options, params)
            .map_err(|error| annotate_option_error(error, algorithm, key))?;
    }
    Ok(())
}

/// Checks the rules that relate two options of one call.
pub(super) fn validate_option_combinations(algorithm: CugraphAlgorithm, params: &CugraphAlgorithmParams) -> Result<()> {
    let cross_option = match params {
        CugraphAlgorithmParams::PageRank(params) => {
            validate_pagerank_options(params).map_err(|error| error.with_log_safe_fact("argument", "tolerance"))
        },
        CugraphAlgorithmParams::PersonalizedPageRank(params) => validate_pagerank_options(&params.pagerank)
            .map_err(|error| error.with_log_safe_fact("argument", "tolerance")),
        CugraphAlgorithmParams::BetweennessCentrality(_) | CugraphAlgorithmParams::EdgeBetweennessCentrality(_) => {
            validate_betweenness_options(params).map_err(|error| error.with_log_safe_fact("argument", "seeds"))
        },
        CugraphAlgorithmParams::SpectralModularityMaximization(params) => {
            validate_spectral_options(params).map_err(|error| error.with_log_safe_fact("argument", "n_eigenvectors"))
        },
        _ => Ok(()),
    };
    cross_option.map_err(|error| error.with_log_safe_fact("cugraph_operation", algorithm.function_name()))
}

/// Rejects the first option name the function does not declare as a value
/// argument, before any option value is interpreted.
pub(super) fn require_declared_options(algorithm: CugraphAlgorithm, object: &Map<String, Value>) -> Result<()> {
    for key in object.keys() {
        declared_value_definition(algorithm, key).map_err(|error| annotate_option_error(error, algorithm, key))?;
    }
    Ok(())
}

pub(super) fn annotate_option_error(error: Error, algorithm: CugraphAlgorithm, key: &str) -> Error {
    error.with_fact("argument", key).with_log_safe_fact("cugraph_operation", algorithm.function_name())
}

fn invalid_value(algorithm: CugraphAlgorithm, key: &str, definition: &CugraphValueDefinition) -> Error {
    invalid_option(format!("{} option '{key}' must be {}", algorithm.function_name(), definition.accepted_values()))
}

/// The options that name the start vertices of a traversal.
pub(super) const SOURCE_OPTIONS: [&str; 2] = ["source_vertex", "source_vertices"];

/// Removes the source options from `values` and returns the source they name.
pub(super) fn take_source(
    algorithm: CugraphAlgorithm,
    values: &mut Map<String, Value>,
) -> Result<Option<CugraphBfsSource>> {
    let [vertex, vertices] = SOURCE_OPTIONS.map(|option| values.remove(option).map(|value| (option, value)));
    if vertex.is_some() && vertices.is_some() {
        return Err(exactly_one_source());
    }
    let Some((option, value)) = vertex.or(vertices) else {
        return Ok(None);
    };
    let definition = declared_value_definition(algorithm, option)?;
    let source = match definition.value_type {
        CugraphArgumentType::VertexIdArray => source_vertices(&value).map(CugraphBfsSource::LiteralList),
        _ => source_vertex(&value).map(CugraphBfsSource::Scalar),
    };
    source
        .map(Some)
        .ok_or_else(|| annotate_option_error(invalid_value(algorithm, option, &definition), algorithm, option))
}

pub(super) fn exactly_one_source() -> Error {
    invalid_option("cugraph_bfs requires exactly one of source_vertex, source_vertices, or sources")
        .with_log_safe_fact("cugraph_operation", CugraphAlgorithm::Bfs.function_name())
}

fn source_vertex(value: &Value) -> Option<CugraphBfsSourceVertex> {
    value
        .as_i64()
        .map(CugraphBfsSourceVertex::Int64)
        .or_else(|| value.as_str().map(|value| CugraphBfsSourceVertex::Utf8(value.to_string())))
}

/// `None` for anything but a non-empty array of only integers or only strings.
fn source_vertices(value: &Value) -> Option<Vec<CugraphBfsSourceVertex>> {
    let vertices = value.as_array()?.iter().map(source_vertex).collect::<Option<Vec<_>>>()?;
    let string_domain = vertices.first()?.is_utf8();
    vertices.iter().all(|vertex| vertex.is_utf8() == string_domain).then_some(vertices)
}

fn apply_option(
    algorithm: CugraphAlgorithm,
    key: &str,
    value: &Value,
    graph_options: &mut CugraphGraphOptions,
    params: &mut CugraphAlgorithmParams,
) -> Result<()> {
    let definition = declared_value_definition(algorithm, key)?;
    let invalid = || invalid_value(algorithm, key, &definition);
    if !definition.contains(value) {
        return Err(invalid());
    }
    match key {
        "directed" => graph_options.directed = value.as_bool().ok_or_else(invalid)?,
        "renumber" => graph_options.renumber = value.as_bool().ok_or_else(invalid)?,
        "construction_policy" => {
            graph_options.construction_policy = match value.as_str() {
                Some("python_cugraph") => CugraphGraphConstructionPolicy::PythonCugraph,
                Some("raw_libcugraph") => CugraphGraphConstructionPolicy::RawLibcugraph,
                _ => return Err(invalid()),
            };
        },
        "duplicate_edges" => {
            graph_options.duplicate_edges = Some(
                CugraphDuplicateEdges::ALL
                    .into_iter()
                    .find(|rule| value.as_str() == Some(rule.as_str()))
                    .ok_or_else(invalid)?,
            );
        },
        "alpha" if is_pagerank_algorithm(algorithm) => {
            let alpha = value.as_f64().ok_or_else(invalid)?;
            if let Some(params) = pagerank_params_mut(params) {
                params.alpha = alpha;
            }
        },
        "tolerance" if is_pagerank_algorithm(algorithm) => {
            let tolerance = value.as_f64().ok_or_else(invalid)?;
            if let Some(params) = pagerank_params_mut(params) {
                params.tolerance = tolerance;
            }
        },
        "max_iterations" if is_pagerank_algorithm(algorithm) => {
            let max_iterations = value.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(invalid)?;
            if let Some(params) = pagerank_params_mut(params) {
                params.max_iterations = max_iterations;
            }
        },
        "fail_on_nonconvergence" => {
            let fail_on_nonconvergence = value.as_bool().ok_or_else(invalid)?;
            match params {
                CugraphAlgorithmParams::PageRank(params) => params.fail_on_nonconvergence = fail_on_nonconvergence,
                CugraphAlgorithmParams::PersonalizedPageRank(params) => {
                    params.pagerank.fail_on_nonconvergence = fail_on_nonconvergence
                },
                CugraphAlgorithmParams::EigenvectorCentrality(params) => {
                    params.fail_on_nonconvergence = fail_on_nonconvergence
                },
                CugraphAlgorithmParams::KatzCentrality(params) => {
                    params.fail_on_nonconvergence = fail_on_nonconvergence
                },
                CugraphAlgorithmParams::Hits(params) => params.fail_on_nonconvergence = fail_on_nonconvergence,
                _ => {},
            }
        },
        "depth_limit" if algorithm == CugraphAlgorithm::Bfs => {
            if let CugraphAlgorithmParams::Bfs(params) = params {
                params.depth_limit = match value {
                    Value::Null => None,
                    _ => Some(value.as_i64().ok_or_else(invalid)?),
                };
            }
        },
        "output_mode" if algorithm == CugraphAlgorithm::Bfs => {
            let mode = match value.as_str() {
                Some("vertices") => CugraphBfsOutputMode::Vertices,
                Some("path") => CugraphBfsOutputMode::Path,
                _ => return Err(invalid()),
            };
            if let CugraphAlgorithmParams::Bfs(params) = params {
                params.output.mode = mode;
            }
        },
        "max_level"
            if matches!(algorithm, CugraphAlgorithm::Louvain | CugraphAlgorithm::Leiden | CugraphAlgorithm::Ecg) =>
        {
            let max_level = value.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(invalid)?;
            match params {
                CugraphAlgorithmParams::Louvain(params) => params.max_level = max_level,
                CugraphAlgorithmParams::Leiden(params) => params.max_level = max_level,
                CugraphAlgorithmParams::Ecg(params) => params.max_level = max_level,
                _ => {},
            }
        },
        "tolerance" if matches!(algorithm, CugraphAlgorithm::Louvain | CugraphAlgorithm::Ecg) => {
            let tolerance = value.as_f64().ok_or_else(invalid)?;
            match params {
                CugraphAlgorithmParams::Louvain(params) => params.tolerance = tolerance,
                CugraphAlgorithmParams::Ecg(params) => params.tolerance = tolerance,
                _ => {},
            }
        },
        "resolution"
            if matches!(algorithm, CugraphAlgorithm::Louvain | CugraphAlgorithm::Leiden | CugraphAlgorithm::Ecg) =>
        {
            let resolution = value.as_f64().ok_or_else(invalid)?;
            match params {
                CugraphAlgorithmParams::Louvain(params) => params.resolution = resolution,
                CugraphAlgorithmParams::Leiden(params) => params.resolution = resolution,
                CugraphAlgorithmParams::Ecg(params) => params.resolution = resolution,
                _ => {},
            }
        },
        "tolerance" if algorithm == CugraphAlgorithm::EigenvectorCentrality => {
            let tolerance = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::EigenvectorCentrality(params) = params {
                params.tolerance = tolerance;
            }
        },
        "max_iterations" if algorithm == CugraphAlgorithm::EigenvectorCentrality => {
            let max_iterations = value.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::EigenvectorCentrality(params) = params {
                params.max_iterations = max_iterations;
            }
        },
        "alpha" if algorithm == CugraphAlgorithm::KatzCentrality => {
            let alpha = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::KatzCentrality(params) = params {
                params.alpha = alpha;
            }
        },
        "beta" if algorithm == CugraphAlgorithm::KatzCentrality => {
            let beta = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::KatzCentrality(params) = params {
                params.beta = beta;
            }
        },
        "tolerance" if algorithm == CugraphAlgorithm::KatzCentrality => {
            let tolerance = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::KatzCentrality(params) = params {
                params.tolerance = tolerance;
            }
        },
        "max_iterations" if algorithm == CugraphAlgorithm::KatzCentrality => {
            let max_iterations = value.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::KatzCentrality(params) = params {
                params.max_iterations = max_iterations;
            }
        },
        "tolerance" if algorithm == CugraphAlgorithm::Hits => {
            let tolerance = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::Hits(params) = params {
                params.tolerance = tolerance;
            }
        },
        "max_iterations" if algorithm == CugraphAlgorithm::Hits => {
            let max_iterations = value.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::Hits(params) = params {
                params.max_iterations = max_iterations;
            }
        },
        "normalize" if algorithm == CugraphAlgorithm::Hits => {
            let normalize = value.as_bool().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::Hits(params) = params {
                params.normalize = normalize;
            }
        },
        "seeds" if is_betweenness_algorithm(algorithm) => {
            let seeds = if value.is_null() { None } else { Some(parse_betweenness_seeds(value).ok_or_else(invalid)?) };
            match params {
                CugraphAlgorithmParams::BetweennessCentrality(params) => params.seeds = seeds,
                CugraphAlgorithmParams::EdgeBetweennessCentrality(params) => params.seeds = seeds,
                _ => {},
            }
        },
        "k" if is_betweenness_algorithm(algorithm) => {
            let k = match value {
                Value::Null => None,
                _ => Some(value.as_u64().ok_or_else(invalid)?),
            };
            match params {
                CugraphAlgorithmParams::BetweennessCentrality(params) => params.k = k,
                CugraphAlgorithmParams::EdgeBetweennessCentrality(params) => params.k = k,
                _ => {},
            }
        },
        "normalized" if is_betweenness_algorithm(algorithm) => {
            let normalized = value.as_bool().ok_or_else(invalid)?;
            match params {
                CugraphAlgorithmParams::BetweennessCentrality(params) => params.normalized = normalized,
                CugraphAlgorithmParams::EdgeBetweennessCentrality(params) => params.normalized = normalized,
                _ => {},
            }
        },
        "include_endpoints" if algorithm == CugraphAlgorithm::BetweennessCentrality => {
            let include_endpoints = value.as_bool().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::BetweennessCentrality(params) = params {
                params.include_endpoints = include_endpoints;
            }
        },
        "exact_vertex_threshold" if is_betweenness_algorithm(algorithm) => {
            let exact_vertex_threshold = value.as_u64().ok_or_else(invalid)?;
            match params {
                CugraphAlgorithmParams::BetweennessCentrality(params) => {
                    params.exact_vertex_threshold = exact_vertex_threshold
                },
                CugraphAlgorithmParams::EdgeBetweennessCentrality(params) => {
                    params.exact_vertex_threshold = exact_vertex_threshold
                },
                _ => {},
            }
        },
        "cutoff" if algorithm == CugraphAlgorithm::Sssp => {
            if let CugraphAlgorithmParams::Sssp(params) = params {
                params.cutoff = match value {
                    Value::Null => None,
                    _ => Some(value.as_f64().ok_or_else(invalid)?),
                };
            }
        },
        "degree_type" if matches!(algorithm, CugraphAlgorithm::CoreNumber | CugraphAlgorithm::KCore) => {
            let degree_type = match value.as_str() {
                Some("in") => CugraphKCoreDegreeType::In,
                Some("out") => CugraphKCoreDegreeType::Out,
                Some("in_out") => CugraphKCoreDegreeType::InOut,
                _ => return Err(invalid()),
            };
            match params {
                CugraphAlgorithmParams::CoreNumber(params) => params.degree_type = degree_type,
                CugraphAlgorithmParams::KCore(params) => params.degree_type = degree_type,
                _ => {},
            }
        },
        "k" if algorithm == CugraphAlgorithm::KCore => {
            let k = value.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::KCore(params) = params {
                params.k = k;
            }
        },
        "seed"
            if algorithm == CugraphAlgorithm::Leiden
                || algorithm == CugraphAlgorithm::Ecg
                || algorithm == CugraphAlgorithm::SpectralModularityMaximization
                || algorithm == CugraphAlgorithm::ForceAtlas2 =>
        {
            let seed = value.as_u64().ok_or_else(invalid)?;
            match params {
                CugraphAlgorithmParams::Leiden(params) => params.seed = seed,
                CugraphAlgorithmParams::Ecg(params) => params.seed = seed,
                CugraphAlgorithmParams::SpectralModularityMaximization(params) => params.seed = seed,
                CugraphAlgorithmParams::ForceAtlas2(params) => params.seed = seed,
                _ => {},
            }
        },
        "min_weight" if algorithm == CugraphAlgorithm::Ecg => {
            let min_weight = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::Ecg(params) = params {
                params.min_weight = min_weight;
            }
        },
        "ensemble_size" if algorithm == CugraphAlgorithm::Ecg => {
            let ensemble_size = value.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::Ecg(params) = params {
                params.ensemble_size = ensemble_size;
            }
        },
        "n_clusters" if algorithm == CugraphAlgorithm::SpectralModularityMaximization => {
            let n_clusters = value.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::SpectralModularityMaximization(params) = params {
                params.n_clusters = n_clusters;
            }
        },
        "n_eigenvectors" if algorithm == CugraphAlgorithm::SpectralModularityMaximization => {
            let n_eigenvectors = value.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::SpectralModularityMaximization(params) = params {
                params.n_eigenvectors = n_eigenvectors;
            }
        },
        "tolerance" if algorithm == CugraphAlgorithm::SpectralModularityMaximization => {
            let tolerance = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::SpectralModularityMaximization(params) = params {
                params.tolerance = tolerance;
            }
        },
        "max_iterations" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let max_iterations = value.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.max_iterations = max_iterations;
            }
        },
        "outbound_attraction_distribution" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let value = value.as_bool().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.outbound_attraction_distribution = value;
            }
        },
        "lin_log_mode" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let value = value.as_bool().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.lin_log_mode = value;
            }
        },
        "prevent_overlapping" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let value = value.as_bool().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.prevent_overlapping = value;
            }
        },
        "overlap_scaling_ratio" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let overlap_scaling_ratio = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.overlap_scaling_ratio = overlap_scaling_ratio;
            }
        },
        "edge_weight_influence" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let edge_weight_influence = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.edge_weight_influence = edge_weight_influence;
            }
        },
        "jitter_tolerance" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let jitter_tolerance = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.jitter_tolerance = jitter_tolerance;
            }
        },
        "barnes_hut_optimize" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let value = value.as_bool().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.barnes_hut_optimize = value;
            }
        },
        "barnes_hut_theta" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let barnes_hut_theta = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.barnes_hut_theta = barnes_hut_theta;
            }
        },
        "scaling_ratio" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let scaling_ratio = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.scaling_ratio = scaling_ratio;
            }
        },
        "strong_gravity_mode" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let value = value.as_bool().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.strong_gravity_mode = value;
            }
        },
        "gravity" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let gravity = value.as_f64().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.gravity = gravity;
            }
        },
        "verbose" if algorithm == CugraphAlgorithm::ForceAtlas2 => {
            let value = value.as_bool().ok_or_else(invalid)?;
            if let CugraphAlgorithmParams::ForceAtlas2(params) = params {
                params.verbose = value;
            }
        },
        _ => {
            return Err(plan(format!(
                "{} declares option '{key}' but no parameter binds it",
                algorithm.function_name()
            )));
        },
    }
    Ok(())
}

fn is_pagerank_algorithm(algorithm: CugraphAlgorithm) -> bool {
    matches!(algorithm, CugraphAlgorithm::PageRank | CugraphAlgorithm::PersonalizedPageRank)
}

fn is_betweenness_algorithm(algorithm: CugraphAlgorithm) -> bool {
    matches!(algorithm, CugraphAlgorithm::BetweennessCentrality | CugraphAlgorithm::EdgeBetweennessCentrality)
}

/// `None` for anything but a non-empty array of only integers or only strings.
fn parse_betweenness_seeds(value: &Value) -> Option<CugraphBetweennessSeeds> {
    let vertices = value
        .as_array()?
        .iter()
        .map(|value| {
            value
                .as_i64()
                .map(CugraphVertexSelector::Int64)
                .or_else(|| value.as_str().map(|value| CugraphVertexSelector::Utf8(value.to_string())))
        })
        .collect::<Option<Vec<_>>>()?;
    let string_domain = vertices.first()?.is_utf8();
    vertices.iter().all(|vertex| vertex.is_utf8() == string_domain).then_some(CugraphBetweennessSeeds { vertices })
}

fn validate_betweenness_options(params: &CugraphAlgorithmParams) -> Result<()> {
    match params {
        CugraphAlgorithmParams::BetweennessCentrality(params) if params.seeds.is_some() && params.k.is_some() => {
            return Err(invalid_option("betweenness seeds and k are mutually exclusive"));
        },
        CugraphAlgorithmParams::EdgeBetweennessCentrality(params) if params.seeds.is_some() && params.k.is_some() => {
            return Err(invalid_option("betweenness seeds and k are mutually exclusive"));
        },
        _ => {},
    }
    Ok(())
}

/// PageRank with `tolerance => 0` runs a fixed iteration count and never
/// converges, so it succeeds only when the call accepts that outcome.
fn validate_pagerank_options(params: &CugraphPageRankParams) -> Result<()> {
    if params.tolerance == 0.0 && params.fail_on_nonconvergence {
        return Err(invalid_option(
            "tolerance => 0 runs all max_iterations iterations and never converges; add \
             fail_on_nonconvergence => false to accept the last iterate, or use a positive tolerance",
        ));
    }
    Ok(())
}

/// libcugraph rejects more eigenvectors than clusters
/// (`legacy/spectral_clustering.cu`); no per-option range can express that.
fn validate_spectral_options(params: &CugraphSpectralClusteringParams) -> Result<()> {
    if params.n_eigenvectors > params.n_clusters {
        return Err(invalid_option("n_eigenvectors must not exceed n_clusters"));
    }
    Ok(())
}

fn pagerank_params_mut(params: &mut CugraphAlgorithmParams) -> Option<&mut CugraphPageRankParams> {
    match params {
        CugraphAlgorithmParams::PageRank(params) => Some(params),
        CugraphAlgorithmParams::PersonalizedPageRank(params) => Some(&mut params.pagerank),
        _ => None,
    }
}

/// The descriptor of the value argument `key`, the single source of the option
/// names, value kinds and ranges this function accepts.
pub(super) fn declared_value_definition(algorithm: CugraphAlgorithm, key: &str) -> Result<CugraphValueDefinition> {
    let arguments = arguments_for_algorithm(algorithm);
    arguments
        .iter()
        .find_map(|argument| match argument.kind {
            CugraphArgumentKind::Value(definition) if argument.name == key => Some(definition),
            _ => None,
        })
        .ok_or_else(|| {
            let declared_values = arguments
                .iter()
                .filter(|argument| matches!(argument.kind, CugraphArgumentKind::Value(_)))
                .map(|argument| argument.name);
            unknown_option(unknown_name_message("option", key, algorithm.function_name(), declared_values))
        })
}
