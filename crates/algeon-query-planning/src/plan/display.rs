//! `Display` formatting for [`QueryPlan`] and its nodes.
//!
//! The format is human-oriented diagnostic text read by triage tools. It is
//! excluded from the plan fingerprint and offers no parsing contract. A tool
//! that needs a field extends the owning report TSV family in place.

use std::fmt;

use super::{HashJoinBuildArtifactId, JoinOutputColumn, PlanNode, QueryNode, QueryPlan, ResultSink, SortExpr};
use crate::{
    dynamic_filter::DynamicFilterRoute,
    expr::{AggregateExpr, Expr, GroupingSetsSpec},
    source::SourceNode,
};

impl fmt::Display for QueryPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "QueryPlan root={} sink={} dynamic_filter_routes={}",
            self.root_id(),
            self.sink.kind_name(),
            self.annotations.dynamic_filter_routes.len()
        )?;
        for node in &self.nodes {
            node.fmt_with_indent(f, 1)?;
        }
        for route in &self.annotations.dynamic_filter_routes {
            format_dynamic_filter_route(route, f, 1)?;
        }
        match &self.sink {
            ResultSink::GpuResident { input } => {
                writeln!(f, "  Sink id=sink input={input} mode=gpu_resident")
            },
            ResultSink::HostArrow { input, schema } => writeln!(
                f,
                "  Sink id=sink input={input} mode=host_arrow materialization=device_to_host schema_fields={}",
                schema.fields().len()
            ),
            ResultSink::DeferredHostArrow { input, schema } => writeln!(
                f,
                "  Sink id=sink input={input} mode=deferred_host_arrow materialization=frontend schema_fields={}",
                schema.fields().len()
            ),
        }
    }
}

fn format_dynamic_filter_route(route: &DynamicFilterRoute, f: &mut fmt::Formatter<'_>, indent: usize) -> fmt::Result {
    let padding = "  ".repeat(indent);
    writeln!(
        f,
        "{padding}{} DynamicFilterRoute producer_kind={} producer_node={} consumer_kind={} consumer_node={} producer_columns={} consumer_columns={} filter_kinds={} consumer_lowering={} consumer_reduction_stage={} readiness=producer_complete_before_consumer",
        route.id,
        route.producer.kind(),
        route.producer.node_id(),
        route.consumer.kind(),
        route.consumer.node_id(),
        format_strings(&route.producer_columns),
        format_strings(&route.consumer_columns),
        route.filter_kinds.iter().map(ToString::to_string).collect::<Vec<_>>().join(","),
        route.consumer_lowering,
        route.consumer_reduction_stage(),
    )
}

impl QueryNode {
    fn fmt_with_indent(&self, f: &mut fmt::Formatter<'_>, indent: usize) -> fmt::Result {
        let padding = "  ".repeat(indent);
        match &self.kind {
            PlanNode::Source(source) => match source.as_ref() {
                SourceNode::LocalParquet(source) => {
                    let row_group_stats = source.diagnostics.selected_row_group_stats.as_ref().map_or_else(
                        || "unknown".to_string(),
                        |stats| {
                            format!(
                                "{}/{} selected_bytes={} total_bytes={}",
                                stats.selected_row_groups,
                                stats.total_row_groups,
                                stats
                                    .selected_source_bytes()
                                    .map_or_else(|| "unknown".to_string(), |bytes| bytes.to_string()),
                                stats
                                    .total_source_bytes()
                                    .map_or_else(|| "unknown".to_string(), |bytes| bytes.to_string())
                            )
                        },
                    );
                    writeln!(
                        f,
                        "{padding}{} LocalParquetSource files={} path={} format=Parquet direct_device_read={} known_bytes={} selected_row_groups={} row_group_stats={} read_columns={} projected_output_columns={} pure_filter_columns={} predicate={} byte_range={} partition_columns={} zero_column_count={} scan_limit={} max_rows={} schema_mapping={} rejected_features={}",
                        self.id,
                        source.diagnostics.file_count,
                        source
                            .files
                            .first()
                            .map_or_else(|| "none".to_string(), |file| file.location.diagnostic_location()),
                        source.diagnostics.direct_device_read,
                        source.diagnostics.known_bytes.map_or_else(|| "unknown".to_string(), |bytes| bytes.to_string()),
                        source
                            .diagnostics
                            .selected_row_groups
                            .map_or_else(|| "all".to_string(), |row_groups| row_groups.to_string()),
                        row_group_stats,
                        source.diagnostics.read_column_count,
                        source.diagnostics.projected_output_column_count,
                        source.diagnostics.pure_filter_column_count,
                        source.diagnostics.predicate_disposition.as_str(),
                        source.diagnostics.byte_range_disposition.as_str(),
                        source.diagnostics.partition_column_disposition.as_str(),
                        source.diagnostics.zero_column_count_disposition.as_str(),
                        source.diagnostics.scan_limit_disposition.as_str(),
                        source.max_rows.map_or_else(|| "unknown".to_string(), |rows| rows.to_string()),
                        source.diagnostics.schema_mapping_disposition.as_str(),
                        source
                            .diagnostics
                            .rejected_features
                            .iter()
                            .map(|feature| feature.as_str())
                            .collect::<Vec<_>>()
                            .join(","),
                    )
                },
                SourceNode::GpuResident(source) => writeln!(
                    f,
                    "{padding}{} GpuResidentSource input_name={} schema_fields={}",
                    self.id,
                    source.input_name,
                    source.schema.fields().len(),
                ),
                SourceNode::LiteralBatch(source) => writeln!(
                    f,
                    "{padding}{} LiteralBatchSource batches={} rows={} schema_fields={}",
                    self.id,
                    source.batches.len(),
                    source.row_count(),
                    source.schema.fields().len(),
                ),
            },
            PlanNode::Filter(node) => {
                writeln!(f, "{padding}{} Filter input={} predicate={}", self.id, node.input, node.predicate)
            },
            PlanNode::Projection(node) => writeln!(
                f,
                "{padding}{} Projection input={} output_count={} expressions={}",
                self.id,
                node.input,
                node.outputs.len(),
                format_exprs(&node.expressions().cloned().collect::<Vec<_>>()),
            ),
            PlanNode::Aggregate(node) => writeln!(
                f,
                "{padding}{} Aggregate input={} group_count={} aggr_count={} grouping_set_count={} grouping_id_alias={} grouping_sets={} groups={} aggrs={}",
                self.id,
                node.input,
                node.spec.group_exprs.len(),
                node.spec.aggr_exprs.len(),
                node.spec.grouping_sets.as_ref().map_or(0, |grouping_sets| grouping_sets.groups.len()),
                node.spec
                    .grouping_sets
                    .as_ref()
                    .map_or("none", |grouping_sets| grouping_sets.grouping_id_alias.as_str()),
                format_grouping_sets(node.spec.grouping_sets.as_ref()),
                format_exprs(&node.spec.group_exprs),
                format_aggregate_exprs(&node.spec.aggr_exprs),
            ),
            PlanNode::Window(node) => writeln!(
                f,
                "{padding}{} Window input={} partition_count={} order_count={} function_count={} partitions={} order={} functions={}",
                self.id,
                node.input,
                node.spec.partition_by.len(),
                node.spec.order_by.len(),
                node.spec.functions.len(),
                format_exprs(&node.spec.partition_by),
                format_sort_exprs(&node.spec.order_by),
                format_window_functions(&node.spec.functions),
            ),
            PlanNode::Sort(node) => writeln!(
                f,
                "{padding}{} Sort input={} expr_count={} expressions={}",
                self.id,
                node.input,
                node.spec.expressions.len(),
                format_sort_exprs(&node.spec.expressions),
            ),
            PlanNode::Limit(node) => writeln!(
                f,
                "{padding}{} Limit input={} skip={} fetch={}",
                self.id,
                node.input,
                node.spec.skip,
                node.spec.fetch.map_or_else(|| "none".to_string(), |fetch| fetch.to_string()),
            ),
            PlanNode::Join(node) => writeln!(
                f,
                "{padding}{} Join left={} right={} type={} key_count={} residual={} null_equality={} build_side={} build_artifact={} output_projection={}",
                self.id,
                node.inputs[0],
                node.inputs[1],
                node.spec.join_type,
                node.spec.keys.len(),
                node.spec.residual_predicate.as_ref().map_or("none".to_string(), ToString::to_string),
                node.spec.null_equality,
                node.spec.build_side,
                node.spec.build_artifact_id.as_ref().map_or("none", HashJoinBuildArtifactId::as_str),
                format_join_output_projection(&node.spec.output_projection),
            ),
            PlanNode::Union(node) => writeln!(
                f,
                "{padding}{} Union inputs={} input_count={}",
                self.id,
                format_node_ids(&node.inputs),
                node.inputs.len(),
            ),
            PlanNode::Unnest(node) => writeln!(
                f,
                "{padding}{} Unnest input={} column={} output={} keep_empty_lists={}",
                self.id,
                node.input,
                node.column,
                node.output.name(),
                node.keep_empty_lists,
            ),
            PlanNode::EdgeNormalize(node) => writeln!(
                f,
                "{padding}{} EdgeNormalize input={} src_col={} dst_col={} weight_col={} edge_id_col={} add_reverse={} duplicate_edges={} distinct_edge_pairs={}",
                self.id,
                node.input,
                node.spec.edge_columns.source,
                node.spec.edge_columns.destination,
                node.spec.edge_columns.weight.as_deref().unwrap_or("none"),
                node.spec.edge_columns.edge_id.as_deref().unwrap_or("none"),
                node.spec.add_reverse,
                node.spec.duplicate_edges,
                node.spec.distinct_edge_pairs,
            ),
            PlanNode::GraphAlgorithm(node) => writeln!(
                f,
                "{padding}{} GraphAlgorithm input={} side_inputs={} algorithm={} src_col={} dst_col={} weight_col={} edge_id_col={} directed={} renumber={} construction_policy={} params={} predicates={} output_schema_fields={}",
                self.id,
                node.edge_input(),
                format_node_ids(&node.inputs[1..]),
                node.spec.algorithm,
                node.spec.edge_columns.source,
                node.spec.edge_columns.destination,
                node.spec.edge_columns.weight.as_deref().unwrap_or("none"),
                node.spec.edge_columns.edge_id.as_deref().unwrap_or("none"),
                node.spec.graph_options.directed,
                node.spec.graph_options.renumber,
                node.spec.graph_options.policy,
                format_graph_algorithm_params(&node.spec.params),
                format_graph_algorithm_predicates(&node.spec.params),
                node.output_schema().fields().len(),
            ),
            PlanNode::VectorAlgorithm(node) => writeln!(
                f,
                "{padding}{} VectorAlgorithm inputs={} algorithm={} params={}{} output_schema_fields={}",
                self.id,
                format_node_ids(&node.inputs),
                node.spec.algorithm,
                format_vector_algorithm_params(&node.spec.params),
                node.spec.row_filter.as_ref().map_or_else(String::new, |row_filter| format!(
                    " row_filter=({}; column:{})",
                    row_filter.input, row_filter.column
                )) + &format_passthrough(&node.spec.passthrough),
                node.output_schema().fields().len(),
            ),
            PlanNode::MlAlgorithm(node) => writeln!(
                f,
                "{padding}{} MlAlgorithm inputs={} algorithm={} params={}{} output_schema_fields={}",
                self.id,
                format_node_ids(&node.inputs),
                node.spec.algorithm,
                format_ml_algorithm_params(&node.spec.params),
                format_passthrough(&node.spec.passthrough),
                node.output_schema().fields().len(),
            ),
        }
    }
}

fn format_passthrough(passthrough: &[super::PassthroughColumns]) -> String {
    passthrough
        .iter()
        .map(|part| {
            format!(" passthrough=({}; ordinal:{}; columns:{})", part.input, part.ordinal, part.columns.join("|"))
        })
        .collect()
}

fn format_vector_relation(binding: &super::VectorRelationBinding) -> String {
    format!(
        "input:{};row_id:{};features:{}",
        binding.input,
        binding.row_id.diagnostic_label(),
        binding.vector.display_label()
    )
}

fn format_vector_algorithm_params(params: &super::VectorAlgorithmParams) -> String {
    match params {
        super::VectorAlgorithmParams::BruteForceKnn(params) => format!(
            "dataset=({}) queries=({}) k={} metric={}",
            format_vector_relation(&params.dataset),
            format_vector_relation(&params.queries),
            params.k,
            params.metric
        ),
        super::VectorAlgorithmParams::IvfFlat(params) => format!(
            "dataset=({}) queries=({}) k={} metric={} n_lists={} n_probes={} kmeans_n_iters={} kmeans_trainset_fraction={}",
            format_vector_relation(&params.dataset),
            format_vector_relation(&params.queries),
            params.k,
            params.metric,
            params.n_lists,
            params.n_probes,
            params.kmeans_n_iters,
            params.kmeans_trainset_fraction
        ),
        super::VectorAlgorithmParams::IvfPq(params) => format!(
            "dataset=({}) queries=({}) k={} metric={} n_lists={} n_probes={} kmeans_n_iters={} kmeans_trainset_fraction={} pq_dim={} pq_bits={} codebook_kind={:?}",
            format_vector_relation(&params.dataset),
            format_vector_relation(&params.queries),
            params.k,
            params.metric,
            params.n_lists,
            params.n_probes,
            params.kmeans_n_iters,
            params.kmeans_trainset_fraction,
            params.pq_dim,
            params.pq_bits,
            params.codebook_kind
        ),
        super::VectorAlgorithmParams::Cagra(params) => format!(
            "dataset=({}) queries=({}) k={} metric={} graph_degree={} intermediate_graph_degree={} build_algo={:?} itopk_size={} search_width={} max_iterations={} search_algo={:?}",
            format_vector_relation(&params.dataset),
            format_vector_relation(&params.queries),
            params.k,
            params.metric,
            params.graph_degree,
            params.intermediate_graph_degree,
            params.build_algo,
            params.itopk_size,
            params.search_width,
            params.max_iterations,
            params.search_algo
        ),
        super::VectorAlgorithmParams::ResidentIndexSearch(params) => format!(
            "resident_index queries=({}) k={} metric={} search={:?}",
            format_vector_relation(&params.queries),
            params.k,
            params.metric,
            params.search,
        ),
        super::VectorAlgorithmParams::ExactSearch(params) => format!(
            "exact dataset=({}) queries=({}) k={} metric={}",
            format_vector_relation(&params.dataset),
            format_vector_relation(&params.queries),
            params.k,
            params.metric,
        ),
        super::VectorAlgorithmParams::PairwiseDistance(params) => format!(
            "x=({}) y=({}) metric={}",
            format_vector_relation(&params.x),
            format_vector_relation(&params.y),
            params.metric
        ),
        super::VectorAlgorithmParams::TopK(params) => format!(
            "input=({}) k={} select={}",
            format_vector_relation(&params.input),
            params.k,
            if params.select_min { "min" } else { "max" }
        ),
        super::VectorAlgorithmParams::KMeans(params) => format!(
            "input=({}) n_clusters={} max_iterations={} tolerance={} n_init={} init={} initial_centroids={} metric={}",
            format_vector_relation(&params.input),
            params.n_clusters,
            params.max_iterations,
            params.tolerance,
            params.n_init,
            params.init,
            params
                .initial_centroids
                .as_ref()
                .map_or_else(|| "none".to_string(), |binding| format!("({})", format_vector_relation(binding))),
            params.metric
        ),
        super::VectorAlgorithmParams::Pca(params) => format!(
            "input=({}) n_components={} whiten={} solver={} tolerance={} max_iterations={} flip_signs_based_on_u={}",
            format_vector_relation(&params.input),
            params.n_components,
            params.whiten,
            params.solver,
            params.tolerance,
            params.max_iterations,
            params.flip_signs_based_on_u
        ),
    }
}

fn format_ml_algorithm_params(params: &super::MlAlgorithmParams) -> String {
    let (input, components, solver, tolerance, iterations) = match params {
        super::MlAlgorithmParams::Tsvd(p) => (&p.input, p.n_components, p.solver, p.tolerance, p.max_iterations),
        super::MlAlgorithmParams::Hdbscan(p) => {
            return format!(
                "input=({};row_id:{};features:{}) min_samples={} min_cluster_size={} max_cluster_size={} cluster_selection_method={}",
                p.input.input,
                p.input.row_id.diagnostic_label(),
                p.input.features.display_label(),
                p.min_samples,
                p.min_cluster_size,
                p.max_cluster_size,
                p.cluster_selection_method
            );
        },
        super::MlAlgorithmParams::RandomForestClassifier(p) | super::MlAlgorithmParams::RandomForestRegressor(p) => {
            return format!(
                "training=({};row_id:{};features:{};label:{}) predict=({};row_id:{};features:{}) n_trees={} criterion={:?}",
                p.training.input,
                p.training.row_id.diagnostic_label(),
                p.training.features.display_label(),
                p.training.label.as_deref().unwrap_or("none"),
                p.predict.input,
                p.predict.row_id.diagnostic_label(),
                p.predict.features.display_label(),
                p.n_trees,
                p.criterion
            );
        },
        super::MlAlgorithmParams::LogisticRegression(p) => {
            return format!(
                "training=({};row_id:{};features:{};label:{}) predict=({};row_id:{};features:{}) max_iterations={} fail_on_nonconvergence={}",
                p.training.input,
                p.training.row_id.diagnostic_label(),
                p.training.features.display_label(),
                p.training.label.as_deref().unwrap_or("none"),
                p.predict.input,
                p.predict.row_id.diagnostic_label(),
                p.predict.features.display_label(),
                p.max_iterations,
                p.fail_on_nonconvergence
            );
        },
        super::MlAlgorithmParams::ForestPredict(p) => {
            let facts = p.model.facts();
            return format!(
                "input=({};row_id:{};features:{}) model=sha256:{} format={} features={} trees={} stride={} precision={} output={}",
                p.input.input,
                p.input.row_id.diagnostic_label(),
                p.input.features.display_label(),
                p.model.digest().short_hex(),
                p.model.format(),
                facts.num_features,
                facts.num_trees,
                facts.native_output_stride,
                facts.precision,
                p.model.output()
            );
        },
        super::MlAlgorithmParams::Umap(p) => {
            return format!(
                "input=({};row_id:{};features:{}) n_components={} n_neighbors={} init={}",
                p.input.input,
                p.input.row_id.diagnostic_label(),
                p.input.features.display_label(),
                p.n_components,
                p.n_neighbors,
                p.init
            );
        },
    };
    format!(
        "input=({};row_id:{};features:{}) n_components={} solver={} tolerance={} max_iterations={}",
        input.input,
        input.row_id.diagnostic_label(),
        input.features.display_label(),
        components,
        solver,
        tolerance,
        iterations
    )
}

fn format_node_ids(ids: &[super::NodeId]) -> String {
    if ids.is_empty() { "none".to_string() } else { ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(",") }
}

fn format_strings(values: &[String]) -> String {
    if values.is_empty() { "none".to_string() } else { values.join(",") }
}

fn format_exprs(expressions: &[Expr]) -> String {
    if expressions.is_empty() {
        "none".to_string()
    } else {
        expressions.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
    }
}

fn format_aggregate_exprs(expressions: &[AggregateExpr]) -> String {
    if expressions.is_empty() {
        "none".to_string()
    } else {
        expressions
            .iter()
            .map(|expr| {
                let distinct = if expr.distinct { "DISTINCT " } else { "" };
                let filter = expr.filter.as_ref().map(|filter| format!(" FILTER ({filter})")).unwrap_or_default();
                let position = expr.row_position.as_ref().map(|position| format!(" BY {position}")).unwrap_or_default();
                format!("{:?}({distinct}{}){position}{filter} AS {}", expr.function, expr.expr, expr.alias)
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn format_grouping_sets(grouping_sets: Option<&GroupingSetsSpec>) -> String {
    let Some(grouping_sets) = grouping_sets else {
        return "none".to_string();
    };
    if grouping_sets.groups.is_empty() {
        return "empty".to_string();
    }
    grouping_sets
        .groups
        .iter()
        .map(|group| group.iter().map(|masked| if *masked { "1" } else { "0" }).collect::<Vec<_>>().join(""))
        .collect::<Vec<_>>()
        .join("|")
}

fn format_window_functions(functions: &[super::WindowFunction]) -> String {
    if functions.is_empty() {
        "none".to_string()
    } else {
        functions
            .iter()
            .map(|function| match function {
                super::WindowFunction::Aggregate { function, expr, output, frame } => {
                    format!("{function:?}({expr}) {frame:?} AS {}", output.name())
                },
                super::WindowFunction::Rank { output } => format!("RANK() AS {}", output.name()),
                super::WindowFunction::DenseRank { output } => format!("DENSE_RANK() AS {}", output.name()),
                super::WindowFunction::RowNumber { output } => {
                    format!("ROW_NUMBER()::{:?} AS {}", output.data_type(), output.name())
                },
                super::WindowFunction::LagLead { expr, offset, default, output, direction } => {
                    let alias = output.name();
                    let name = match direction {
                        super::ShiftDirection::Lag => "LAG",
                        super::ShiftDirection::Lead => "LEAD",
                    };
                    match default {
                        Some(value) => format!("{name}({expr}, {offset}, {value}) AS {alias}"),
                        None => format!("{name}({expr}, {offset}) AS {alias}"),
                    }
                },
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn format_sort_exprs(expressions: &[SortExpr]) -> String {
    if expressions.is_empty() {
        "none".to_string()
    } else {
        expressions
            .iter()
            .map(|expr| {
                format!(
                    "{} {} NULLS {}",
                    expr.expr,
                    if expr.descending { "DESC" } else { "ASC" },
                    if expr.nulls_first { "FIRST" } else { "LAST" }
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn format_graph_algorithm_params(params: &super::GraphAlgorithmParams) -> String {
    match params {
        super::GraphAlgorithmParams::PageRank(params) => {
            format!(
                "alpha={}:tolerance={}:max_iterations={}:fail_on_nonconvergence={}",
                params.alpha, params.tolerance, params.max_iterations, params.fail_on_nonconvergence
            )
        },
        super::GraphAlgorithmParams::PersonalizedPageRank(params) => format!(
            "alpha={}:tolerance={}:max_iterations={}:fail_on_nonconvergence={}:personalization_input={}:personalization_vertex_col={}:personalization_value_col={}",
            params.pagerank.alpha,
            params.pagerank.tolerance,
            params.pagerank.max_iterations,
            params.pagerank.fail_on_nonconvergence,
            params.personalization.input,
            params.personalization.vertex,
            params.personalization.value,
        ),
        super::GraphAlgorithmParams::Bfs(params) => format!(
            "source_vertex={}:source_vertices={}:depth_limit={}:path_output_rows={}",
            params.source_vertex,
            params
                .source_vertices
                .as_ref()
                .map_or_else(|| "none".to_string(), |input| format!("{}:{}", input.input, input.column)),
            params.depth_limit.map_or_else(|| "none".to_string(), |depth| depth.to_string()),
            params.path_output.map_or_else(|| "none".to_string(), |path| path.max_output_rows.to_string())
        ),
        super::GraphAlgorithmParams::Louvain(params) => {
            format!("max_level={}:tolerance={}:resolution={}", params.max_level, params.tolerance, params.resolution)
        },
        super::GraphAlgorithmParams::EigenvectorCentrality(params) => {
            format!(
                "tolerance={}:max_iterations={}:fail_on_nonconvergence={}",
                params.tolerance, params.max_iterations, params.fail_on_nonconvergence
            )
        },
        super::GraphAlgorithmParams::KatzCentrality(params) => format!(
            "alpha={}:beta={}:tolerance={}:max_iterations={}:fail_on_nonconvergence={}",
            params.alpha, params.beta, params.tolerance, params.max_iterations, params.fail_on_nonconvergence,
        ),
        super::GraphAlgorithmParams::Hits(params) => format!(
            "tolerance={}:max_iterations={}:fail_on_nonconvergence={}:normalize={}",
            params.tolerance, params.max_iterations, params.fail_on_nonconvergence, params.normalize,
        ),
        super::GraphAlgorithmParams::BetweennessCentrality(params) => format!(
            "seeds={}:k={}:normalized={}:include_endpoints={}:exact_vertex_threshold={}",
            betweenness_seeds_label(params.seeds.as_ref()),
            params.k.map_or_else(|| "none".to_string(), |k| k.to_string()),
            params.normalized,
            params.include_endpoints,
            params.exact_vertex_threshold,
        ),
        super::GraphAlgorithmParams::EdgeBetweennessCentrality(params) => format!(
            "seeds={}:k={}:normalized={}:exact_vertex_threshold={}",
            betweenness_seeds_label(params.seeds.as_ref()),
            params.k.map_or_else(|| "none".to_string(), |k| k.to_string()),
            params.normalized,
            params.exact_vertex_threshold,
        ),
        super::GraphAlgorithmParams::Sssp(params) => format!(
            "source_vertex={}:cutoff={}",
            params.source_vertex,
            params.cutoff.map_or_else(|| "none".to_string(), |v| v.to_string()),
        ),
        super::GraphAlgorithmParams::DegreesAll(_) => String::new(),
        super::GraphAlgorithmParams::InDegreesAll(_) => String::new(),
        super::GraphAlgorithmParams::OutDegreesAll(_) => String::new(),
        super::GraphAlgorithmParams::WeaklyConnectedComponents(_) => String::new(),
        super::GraphAlgorithmParams::StronglyConnectedComponents(_) => String::new(),
        super::GraphAlgorithmParams::TriangleCountAll(_) => String::new(),
        super::GraphAlgorithmParams::CoreNumber(params) => {
            format!("degree_type={}", params.degree_type.as_str())
        },
        super::GraphAlgorithmParams::KCore(params) => {
            format!("k={}:degree_type={}", params.k, params.degree_type.as_str())
        },
        super::GraphAlgorithmParams::MinimumSpanningTree(_) => String::new(),
        super::GraphAlgorithmParams::Leiden(params) => {
            format!("max_level={}:resolution={}:seed={}", params.max_level, params.resolution, params.seed)
        },
        super::GraphAlgorithmParams::Ecg(params) => format!(
            "min_weight={}:ensemble_size={}:max_level={}:tolerance={}:resolution={}:seed={}",
            params.min_weight, params.ensemble_size, params.max_level, params.tolerance, params.resolution, params.seed,
        ),
        super::GraphAlgorithmParams::SpectralModularityMaximization(params) => format!(
            "n_clusters={}:n_eigenvectors={}:tolerance={}:seed={}",
            params.n_clusters, params.n_eigenvectors, params.tolerance, params.seed,
        ),
        super::GraphAlgorithmParams::ForceAtlas2(params) => format!(
            "max_iterations={}:outbound_attraction_distribution={}:lin_log_mode={}:prevent_overlapping={}:\
             overlap_scaling_ratio={}:edge_weight_influence={}:jitter_tolerance={}:barnes_hut_optimize={}:\
             barnes_hut_theta={}:scaling_ratio={}:strong_gravity_mode={}:gravity={}:verbose={}:seed={}",
            params.max_iterations,
            params.outbound_attraction_distribution,
            params.lin_log_mode,
            params.prevent_overlapping,
            params.overlap_scaling_ratio,
            params.edge_weight_influence,
            params.jitter_tolerance,
            params.barnes_hut_optimize,
            params.barnes_hut_theta,
            params.scaling_ratio,
            params.strong_gravity_mode,
            params.gravity,
            params.verbose,
            params.seed,
        ),
        super::GraphAlgorithmParams::Similarity(params) => format!(
            "vertex_pairs_input={}:first_column={}:second_column={}",
            params.vertex_pairs.input, params.vertex_pairs.first_column, params.vertex_pairs.second_column,
        ),
    }
}

fn betweenness_seeds_label(seeds: Option<&super::GraphBetweennessSeeds>) -> String {
    seeds.map_or_else(|| "all".to_string(), |seeds| seeds.len().to_string())
}

fn format_graph_algorithm_predicates(params: &super::GraphAlgorithmParams) -> String {
    let super::GraphAlgorithmParams::Bfs(params) = params else {
        return "none".to_string();
    };
    let predicates = &params.predicates;
    let mut labels = Vec::new();
    if let Some(input) = &predicates.include_vertices {
        labels.push(format!("include_vertices:{}:{}", input.input, input.column));
    }
    if let Some(input) = &predicates.exclude_vertices {
        labels.push(format!("exclude_vertices:{}:{}", input.input, input.column));
    }
    if let Some(input) = &predicates.target_vertices {
        labels.push(format!("target_vertices:{}:{}", input.input, input.column));
    }
    if let Some(input) = &predicates.include_edge_ids {
        labels.push(format!("include_edge_ids:{}:{}", input.input, input.column));
    }
    if let Some(input) = &predicates.include_edges {
        labels.push(format!(
            "include_edges:{}:{}:{}:{}",
            input.input,
            input.source,
            input.destination,
            input.edge_id.as_deref().unwrap_or("none")
        ));
    }
    if labels.is_empty() { "none".to_string() } else { labels.join("|") }
}

fn format_join_output_projection(projection: &[JoinOutputColumn]) -> String {
    if projection.is_empty() {
        "none".to_string()
    } else {
        projection.iter().map(ToString::to_string).collect::<Vec<_>>().join(",")
    }
}
