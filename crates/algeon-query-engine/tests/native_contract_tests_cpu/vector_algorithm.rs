use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use query_engine::{
    dimension_pruning::local_dimension_pruning_resolver, exec::preflight_query_plan,
    rapids_backend::rapids_analysis_context,
};
use query_planning::{
    admission::admit,
    capability::{
        CapabilityDecision, EdgeConsumer, EdgeContractKind, InputRole, Reason, UnsupportedPart, VectorInputRole,
    },
    expr::{BinaryOp, ColumnRef, Expr, LiteralValue, SortExpr, SortSpec},
    optimizer::{NativeOptimizerOptions, optimize_query_plan},
    pipeline::{PipelineTaskKind, compile_pipeline},
    plan::{
        CuvsOperation, JoinKey, JoinOutputColumn, JoinSide, JoinSpec, JoinType, NodeId, PlanNode, ProjectionOutput,
        QueryPlan, QueryPlanBuilder, ResidentVectorIndexKey, SourceRowsetFingerprint, VectorAlgorithm,
        VectorAlgorithmParams, VectorAlgorithmSpec, VectorBruteForceKnnParams, VectorCagraBuildAlgo, VectorCagraParams,
        VectorCagraSearchAlgo, VectorDistanceMetric, VectorExactSearchRule, VectorIndexCacheBypass,
        VectorIvfFlatParams, VectorIvfPqParams, VectorKMeansMetric, VectorKMeansParams, VectorPcaParams,
        VectorRelationBinding, VectorRowIdBinding, canonicalize_cuvs_options, vector_dataset_fingerprint,
        vector_dataset_shards, vector_kmeans_output_schema, vector_knn_output_schema,
        vector_pairwise_distance_output_schema, vector_pca_output_schema, vector_rowset_fingerprint,
        vector_top_k_output_schema,
    },
    policy::PlanningPolicy,
    source::{
        CredentialMode, ExcludedRows, GpuResidentSource, LocalParquetFile, LocalParquetSource, PartitionColumn,
        ResolvedParquetSource, SourceNode,
    },
};

#[test]
fn canonical_cuvs_registry_exposes_all_operations_and_exact_output_contracts() {
    assert_eq!(
        vector_knn_output_schema(DataType::Utf8, DataType::Int64)
            .fields()
            .iter()
            .map(|field| field.name())
            .collect::<Vec<_>>(),
        vec!["query_ordinal", "query_id", "neighbor_ordinal", "neighbor_id", "rank", "distance"]
    );
    assert_eq!(
        vector_pairwise_distance_output_schema(DataType::Utf8, DataType::Int32, DataType::Float32)
            .fields()
            .iter()
            .map(|field| field.name())
            .collect::<Vec<_>>(),
        vec!["x_ordinal", "x_id", "y_ordinal", "y_id", "distance"]
    );
    assert_eq!(
        vector_top_k_output_schema(DataType::Utf8).fields().iter().map(|field| field.name()).collect::<Vec<_>>(),
        vec!["row_ordinal", "id", "rank", "position", "value"]
    );
    assert_eq!(
        vector_kmeans_output_schema(DataType::Int32).fields().iter().map(|field| field.name()).collect::<Vec<_>>(),
        vec!["row_ordinal", "id", "cluster_id"]
    );
    assert_eq!(
        vector_pca_output_schema(DataType::LargeUtf8, 2).fields().iter().map(|field| field.name()).collect::<Vec<_>>(),
        vec!["row_ordinal", "id", "pc_0", "pc_1"]
    );
}

#[test]
fn canonical_cuvs_registry_validates_relation_binding_shape() {
    let valid_columns = r#"{"input":{"id":"id","vector":{"columns":["x"]}},"n_clusters":1,"metric":"sqeuclidean"}"#;
    assert!(canonicalize_cuvs_options(CuvsOperation::KMeans, valid_columns).is_ok());

    let valid_vector_column =
        r#"{"input":{"id":"id","vector":{"column":"embedding"}},"n_clusters":1,"metric":"sqeuclidean"}"#;
    assert!(canonicalize_cuvs_options(CuvsOperation::KMeans, valid_vector_column).is_ok());

    let invalid_bindings = [
        (r#"{"input":{},"n_clusters":1,"metric":"sqeuclidean"}"#, "missing_or_invalid_option"),
        (
            r#"{"input":{"id":7,"vector":{"columns":["x"]}},"n_clusters":1,"metric":"sqeuclidean"}"#,
            "missing_or_invalid_option",
        ),
        (r#"{"input":{"id":"id","vector":{}},"n_clusters":1,"metric":"sqeuclidean"}"#, "invalid_vector_binding"),
        (
            r#"{"input":{"id":"id","vector":{"columns":"x"}},"n_clusters":1,"metric":"sqeuclidean"}"#,
            "invalid_vector_binding",
        ),
        (
            r#"{"input":{"id":"id","vector":{"columns":[]}},"n_clusters":1,"metric":"sqeuclidean"}"#,
            "invalid_vector_binding",
        ),
        (
            r#"{"input":{"id":"id","vector":{"columns":["x","x"]}},"n_clusters":1,"metric":"sqeuclidean"}"#,
            "duplicate_vector_column",
        ),
        (
            r#"{"input":{"id":"id","vector":{"columns":["x"],"column":"embedding"}},"n_clusters":1,"metric":"sqeuclidean"}"#,
            "invalid_vector_binding",
        ),
        (
            r#"{"input":{"id":"id","vector":{"column":"embedding","extra":true}},"n_clusters":1,"metric":"sqeuclidean"}"#,
            "unknown_option",
        ),
    ];
    for (raw, expected_code) in invalid_bindings {
        let error = canonicalize_cuvs_options(CuvsOperation::KMeans, raw)
            .expect_err("malformed relation binding should be rejected by canonical metadata");
        assert_eq!(error.code(), expected_code, "raw options: {raw}");
    }
}

#[test]
fn vector_optimizer_rewrite_keeps_relation_bindings_aligned_with_ordered_inputs() {
    let schema = relation_schema("id");
    let query_schema = relation_schema("query_id");
    let mut builder = QueryPlanBuilder::new();
    let dataset = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("dataset", Arc::clone(&schema))));
    let dataset_projection = builder
        .add_projection(
            dataset,
            schema
                .fields()
                .iter()
                .map(|field| ProjectionOutput::new(Expr::column(field.name()), field.as_ref().clone()))
                .collect(),
        )
        .unwrap();
    let queries = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("queries", query_schema)));
    let root = builder.add_vector_algorithm(vec![dataset_projection, queries], knn_spec()).unwrap();
    let plan = builder.finish_with_host_sink(root).unwrap();

    let optimized = optimize_query_plan(
        plan,
        &NativeOptimizerOptions::default(),
        rapids_analysis_context(PlanningPolicy::default()),
        local_dimension_pruning_resolver(),
    )
    .unwrap()
    .plan;
    preflight_query_plan(&optimized).expect("rewritten vector bindings should remain valid");
    let PlanNode::VectorAlgorithm(vector) = &optimized.root_node().kind else {
        panic!("rewritten root should remain a vector algorithm");
    };
    let bound_relations =
        vector.spec.params.relation_bindings().map(|binding| vector.inputs[binding.input]).collect::<Vec<_>>();
    assert_eq!(bound_relations, vector.inputs);
    assert_eq!(vector.inputs.len(), 2);
    assert!(matches!(optimized.node(vector.inputs[0]).map(|node| &node.kind), Some(PlanNode::Source(_))));
    assert!(matches!(optimized.node(vector.inputs[1]).map(|node| &node.kind), Some(PlanNode::Source(_))));
}

#[test]
fn vector_validation_rejects_invalid_bindings_parameters_and_output_schema() {
    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", relation_schema("id"))));
    let missing_feature =
        VectorPcaParams::new(VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["missing"]), 1);
    let root = builder
        .add_vector_algorithm(
            vec![input],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::Pca,
                VectorAlgorithmParams::Pca(missing_feature),
                vector_pca_output_schema(DataType::Int64, 1),
            ),
        )
        .unwrap();
    let missing_feature = builder.finish_with_host_sink(root).unwrap();
    assert_preflight_reason(&missing_feature, "missing_feature_column");

    let zero_k = knn_plan_with_k(0);
    assert_preflight_reason(&zero_k, "zero_k");

    let wrong_schema = pca_plan_with_schema(
        relation_schema("id"),
        2,
        Arc::new(Schema::new(vec![Field::new("wrong", DataType::Float32, false)])),
    );
    assert_preflight_reason(&wrong_schema, "unexpected_output_schema");
}

#[test]
fn vector_column_binding_validates_fixed_size_list_element_type_after_relational_carry() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 2),
            false,
        ),
    ]));
    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", Arc::clone(&schema))));
    let params = VectorPcaParams::new(
        VectorRelationBinding::new_vector_column(0, VectorRowIdBinding::column("id"), "embedding"),
        2,
    );
    let root = builder
        .add_vector_algorithm(
            vec![input],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::Pca,
                VectorAlgorithmParams::Pca(params),
                vector_pca_output_schema(DataType::Int64, 2),
            ),
        )
        .unwrap();
    preflight_query_plan(&builder.finish_with_host_sink(root).unwrap()).expect("fixed-size Float32 vectors are valid");

    let mut non_vector_builder = QueryPlanBuilder::new();
    let non_vector_source =
        non_vector_builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("non_vector_input", schema)));
    preflight_query_plan(&non_vector_builder.finish_with_host_sink(non_vector_source).unwrap())
        .expect("numeric FixedSizeList remains valid as a relational carry column");
}

/// Schema nullability is not part of the input contract: null IDs, features,
/// list rows, and list elements pass planning and fail at execution.
#[test]
fn nullable_typed_ids_features_and_list_vectors_are_admitted() {
    let nullable_wide = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("x0", DataType::Float32, true),
        Field::new("x1", DataType::Float32, true),
    ]));
    preflight_query_plan(&pca_plan_with_schema(nullable_wide, 1, vector_pca_output_schema(DataType::Int64, 1)))
        .expect("nullable-typed ID and wide features are admitted");

    let item = Arc::new(Field::new("item", DataType::Float32, true));
    for vector in [
        DataType::List(Arc::clone(&item)),
        DataType::LargeList(Arc::clone(&item)),
        DataType::FixedSizeList(Arc::clone(&item), 2),
    ] {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("embedding", vector.clone(), true),
        ]));
        let mut builder = QueryPlanBuilder::new();
        let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", schema)));
        let params = VectorPcaParams::new(
            VectorRelationBinding::new_vector_column(0, VectorRowIdBinding::column("id"), "embedding"),
            1,
        );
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
        preflight_query_plan(&builder.finish_with_host_sink(root).unwrap())
            .unwrap_or_else(|error| panic!("nullable-typed {vector:?} is admitted: {error}"));
    }
}

#[test]
fn variable_list_vector_column_defers_dimension_validation_to_the_device_witness() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("embedding", DataType::List(Arc::new(Field::new("item", DataType::Float32, false))), false),
    ]));
    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", schema)));
    let params = VectorPcaParams::new(
        VectorRelationBinding::new_vector_column(0, VectorRowIdBinding::column("id"), "embedding"),
        1,
    );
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

    preflight_query_plan(&builder.finish_with_host_sink(root).unwrap())
        .expect("non-null List<Float32> is admitted subject to a runtime uniform-dimension device witness");
}

#[test]
fn pca_requires_two_feature_columns_when_the_dimension_is_known() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("x", DataType::Float32, false),
    ]));
    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", schema)));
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

    assert_preflight_reason(&builder.finish_with_host_sink(root).unwrap(), "insufficient_feature_dimension");
}

#[test]
fn large_list_vector_column_defers_dimension_validation_to_the_device_witness() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("embedding", DataType::LargeList(Arc::new(Field::new("item", DataType::Float32, false))), false),
    ]));
    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", schema)));
    let params = VectorPcaParams::new(
        VectorRelationBinding::new_vector_column(0, VectorRowIdBinding::column("id"), "embedding"),
        1,
    );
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

    preflight_query_plan(&builder.finish_with_host_sink(root).unwrap())
        .expect("non-null LargeList<Float32> is admitted subject to a runtime uniform-dimension device witness");
}

#[test]
fn vector_column_ingress_tracks_safe_projection_lineage_with_relational_carry_support() {
    let source_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "embedding",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 2),
            false,
        ),
    ]));
    let projected_vector = Field::new(
        "projected_embedding",
        DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 2),
        false,
    );
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", source_schema)));
    let projected = builder
        .add_projection(
            source,
            vec![
                ProjectionOutput::new(Expr::column("id"), Field::new("id", DataType::Int64, false)),
                ProjectionOutput::new(Expr::column("embedding"), projected_vector),
            ],
        )
        .unwrap();
    let params = VectorPcaParams::new(
        VectorRelationBinding::new_vector_column(0, VectorRowIdBinding::column("id"), "projected_embedding"),
        2,
    );
    let root = builder
        .add_vector_algorithm(
            vec![projected],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::Pca,
                VectorAlgorithmParams::Pca(params),
                vector_pca_output_schema(DataType::Int64, 2),
            ),
        )
        .unwrap();
    preflight_query_plan(&builder.finish_with_host_sink(root).unwrap())
        .expect("safe direct-column projection lineage should retain typed vector ingress");
}

#[test]
fn direct_ir_enforces_registry_parameter_maxima_and_logical_id_roles() {
    let oversized_k = knn_plan_with_k(u32::MAX as usize + 1);
    assert_preflight_reason(&oversized_k, "parameter_exceeds_registry_maximum");

    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", relation_schema("id"))));
    let mut kmeans = VectorKMeansParams::new(
        VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["x", "y"]),
        1,
        VectorKMeansMetric::SqEuclidean,
    );
    kmeans.n_clusters = i32::MAX as usize + 1;
    let root = builder
        .add_vector_algorithm(
            vec![input],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::KMeans,
                VectorAlgorithmParams::KMeans(kmeans),
                vector_kmeans_output_schema(DataType::Int64),
            ),
        )
        .unwrap();
    assert_preflight_reason(&builder.finish_with_host_sink(root).unwrap(), "parameter_exceeds_registry_maximum");

    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", relation_schema("id"))));
    let mut kmeans = VectorKMeansParams::new(
        VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["x", "y"]),
        1,
        VectorKMeansMetric::SqEuclidean,
    );
    kmeans.max_iterations = i32::MAX as u32 + 1;
    let root = builder
        .add_vector_algorithm(
            vec![input],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::KMeans,
                VectorAlgorithmParams::KMeans(kmeans),
                vector_kmeans_output_schema(DataType::Int64),
            ),
        )
        .unwrap();
    assert_preflight_reason(&builder.finish_with_host_sink(root).unwrap(), "parameter_exceeds_registry_maximum");

    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", relation_schema("id"))));
    let mut kmeans = VectorKMeansParams::new(
        VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["x", "y"]),
        1,
        VectorKMeansMetric::SqEuclidean,
    );
    kmeans.n_init = i32::MAX as u32 + 1;
    let root = builder
        .add_vector_algorithm(
            vec![input],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::KMeans,
                VectorAlgorithmParams::KMeans(kmeans),
                vector_kmeans_output_schema(DataType::Int64),
            ),
        )
        .unwrap();
    assert_preflight_reason(&builder.finish_with_host_sink(root).unwrap(), "parameter_exceeds_registry_maximum");

    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", relation_schema("id"))));
    let pca = VectorPcaParams::new(
        VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["x", "y"]),
        i32::MAX as usize + 1,
    );
    let root = builder
        .add_vector_algorithm(
            vec![input],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::Pca,
                VectorAlgorithmParams::Pca(pca),
                vector_pca_output_schema(DataType::Int64, 1),
            ),
        )
        .unwrap();
    assert_preflight_reason(&builder.finish_with_host_sink(root).unwrap(), "parameter_exceeds_registry_maximum");

    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", relation_schema("id"))));
    let mut pca = VectorPcaParams::new(VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["x", "y"]), 1);
    pca.max_iterations = i32::MAX as u32 + 1;
    let root = builder
        .add_vector_algorithm(
            vec![input],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::Pca,
                VectorAlgorithmParams::Pca(pca),
                vector_pca_output_schema(DataType::Int64, 1),
            ),
        )
        .unwrap();
    assert_preflight_reason(&builder.finish_with_host_sink(root).unwrap(), "parameter_exceeds_registry_maximum");

    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", relation_schema("id"))));
    let params = VectorPcaParams::new(VectorRelationBinding::new(0, VectorRowIdBinding::RowIndex, ["x", "y"]), 1);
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
    assert_preflight_reason(&builder.finish_with_host_sink(root).unwrap(), "missing_logical_row_id_column");
}

#[test]
fn relation_initialized_kmeans_accepts_row_index_only_for_initial_centroids() {
    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", relation_schema("id"))));
    let centroids = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new(
        "initial_centroids",
        relation_schema("unused_centroid_id"),
    )));
    let params = VectorKMeansParams::new(
        VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["x", "y"]),
        4,
        VectorKMeansMetric::SqEuclidean,
    )
    .with_initial_centroids(VectorRelationBinding::new(1, VectorRowIdBinding::RowIndex, ["x", "y"]));
    let root = builder
        .add_vector_algorithm(
            vec![input, centroids],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::KMeans,
                VectorAlgorithmParams::KMeans(params),
                vector_kmeans_output_schema(DataType::Int64),
            ),
        )
        .unwrap();

    preflight_query_plan(&builder.finish_with_host_sink(root).unwrap())
        .expect("only relation-backed initial centroids may use positional row identity");
}

#[test]
fn invalid_vector_contract_is_rejected_by_capability_before_execution() {
    let plan = pca_plan_with_schema(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("x", DataType::Float64, false),
        ])),
        1,
        vector_pca_output_schema(DataType::Int64, 1),
    );
    let capability = plan
        .capability_analysis(rapids_analysis_context(PlanningPolicy::default()))
        .nodes
        .into_iter()
        .find(|node| node.node_id == plan.root_id())
        .unwrap();
    let CapabilityDecision::Rejected { reason, facts } = capability.executable else {
        panic!("invalid vector dtype should be rejected locally");
    };
    assert_eq!(reason, Reason::UnsupportedVectorAlgorithmNodeCapability(UnsupportedPart::DataType));
    assert_eq!(facts.get("rule").map(String::as_str), Some("unsupported_feature_type"));
    assert_eq!(facts.get("validation_code").map(String::as_str), Some("unsupported_type"));
}

#[test]
fn vector_feature_missing_from_the_source_execution_frame_is_rejected_by_validation_and_capability() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
    ]));
    // The source declares `y` but its execution frame reads only `id` and `x`.
    let source = LocalParquetSource::new("/tmp/vector-execution-frame.parquet", schema, vec!["id".into(), "x".into()]);
    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::LocalParquet(source));
    let params = VectorPcaParams::new(
        VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), vec!["x".to_string(), "y".to_string()]),
        1,
    );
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
    let plan = builder.finish_with_host_sink(root).unwrap();

    let error = preflight_query_plan(&plan).expect_err("validation reads the source's execution frame");
    let capability = plan
        .capability_analysis(rapids_analysis_context(PlanningPolicy::default()))
        .nodes
        .into_iter()
        .find(|node| node.node_id == root)
        .unwrap();
    let CapabilityDecision::Rejected { reason, facts } = capability.executable else {
        panic!("capability must read the same execution frame as validation");
    };
    assert_eq!(reason, Reason::UnsupportedVectorAlgorithmNodeCapability(UnsupportedPart::from_code(error.code())));
    assert_eq!(facts.get("validation_operation").map(String::as_str), Some(error.operation()));
}

#[test]
fn vector_operations_compile_with_role_ordered_resident_inputs() {
    let dataset_schema = relation_schema("id");
    let query_schema = relation_schema("query_id");
    let centroid_schema = relation_schema("centroid_id");
    let cases = [
        (
            "brute_force_knn",
            knn_plan(false),
            vec![
                (NodeId::from_index_for_test(0), VectorInputRole::Dataset, dataset_schema),
                (NodeId::from_index_for_test(1), VectorInputRole::Queries, query_schema),
            ],
        ),
        (
            "kmeans",
            kmeans_plan_with_initial_centroids(),
            vec![
                (NodeId::from_index_for_test(0), VectorInputRole::Input, relation_schema("id")),
                (NodeId::from_index_for_test(1), VectorInputRole::InitialCentroids, centroid_schema),
            ],
        ),
        ("pca", pca_plan(), vec![(NodeId::from_index_for_test(0), VectorInputRole::Input, relation_schema("id"))]),
    ];

    for (algorithm, plan, expected_inputs) in cases {
        let vector_node_id = plan.root_id();
        let PlanNode::VectorAlgorithm(vector) = &plan.root_node().kind else {
            panic!("{algorithm} root should be a vector algorithm");
        };
        let analysis = plan.capability_analysis(rapids_analysis_context(PlanningPolicy::default()));
        let vector_edges = analysis
            .edges
            .iter()
            .filter(|edge| edge.consumer == EdgeConsumer::Node(vector_node_id))
            .collect::<Vec<_>>();
        assert_eq!(vector_edges.len(), expected_inputs.len(), "{algorithm} edge count");

        for (input_index, (producer, role, expected_schema)) in expected_inputs.iter().enumerate() {
            assert_eq!(vector.inputs[input_index], *producer, "{algorithm} vector input order");
            let edge = vector_edges
                .iter()
                .find(|edge| edge.producer == *producer)
                .unwrap_or_else(|| panic!("{algorithm} is missing the edge for {role:?}"));
            assert_eq!(
                edge.input_role,
                InputRole::VectorAlgorithmInput { role: *role },
                "{algorithm} edge role for input {input_index}"
            );
            assert!(edge.contract_kinds.contains(&EdgeContractKind::VectorAlgorithmInput { role: *role }));
            assert_eq!(
                plan.node(*producer).expect("vector producer exists").output_schema().as_ref(),
                expected_schema.as_ref(),
                "{algorithm} producer schema for {role:?}"
            );
        }

        let decision = admit(
            &plan,
            Default::default(),
            PlanningPolicy::default(),
            rapids_analysis_context(PlanningPolicy::default()),
        )
        .expect("bounded admission should classify vector plan");
        let admission = decision.admission().unwrap_or_else(|| {
            panic!("{algorithm} should compile without coverage rejection: {:?}", decision.rejection())
        });
        assert!(decision.rejection().is_none());
        let pipeline = admission.pipeline();
        let vector_tasks =
            pipeline.tasks().iter().filter(|task| task.kind() == PipelineTaskKind::VectorAlgorithm).collect::<Vec<_>>();
        assert_eq!(vector_tasks.len(), 1, "{algorithm} should have one compiled vector task");
        let vector_task = vector_tasks[0];
        assert_eq!(vector_task.plan_node(), Some(vector_node_id));
        assert_eq!(vector_task.input_resources().len(), expected_inputs.len());
        assert_eq!(vector_task.output_resources().len(), 1);

        for (input_index, (producer, role, _)) in expected_inputs.iter().enumerate() {
            let resource_id = vector_task.input_resources()[input_index];
            let resource = pipeline
                .resources()
                .iter()
                .find(|resource| resource.id() == resource_id)
                .unwrap_or_else(|| panic!("{algorithm} {role:?} input resource is missing"));
            let producer_task = pipeline
                .tasks()
                .iter()
                .find(|task| task.id() == resource.producer())
                .expect("resident resource producer task exists");
            assert_eq!(producer_task.plan_node(), Some(*producer), "{algorithm} {role:?} resource producer");
            assert!(resource.consumers().contains(&vector_task.id()), "{algorithm} {role:?} resource consumer");
        }
    }
}

#[test]
fn vector_algorithm_composes_with_relational_tasks_and_keeps_resident_handoffs() {
    let schema = relation_schema("id");
    let mut builder = QueryPlanBuilder::new();
    let source = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", Arc::clone(&schema))));
    let filtered = builder
        .add_filter(source, Expr::binary(Expr::column("x"), BinaryOp::Gt, Expr::literal(LiteralValue::Float32(0.0))))
        .unwrap();
    let projected = builder
        .add_projection(
            filtered,
            schema
                .fields()
                .iter()
                .map(|field| ProjectionOutput::new(Expr::column(field.name()), field.as_ref().clone()))
                .collect(),
        )
        .unwrap();
    let vector = builder
        .add_vector_algorithm(
            vec![projected],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::Pca,
                VectorAlgorithmParams::Pca(VectorPcaParams::new(
                    VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["x", "y"]),
                    1,
                )),
                vector_pca_output_schema(DataType::Int64, 1),
            ),
        )
        .unwrap();
    let output_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("pc_0", DataType::Float32, false),
    ]));
    let output = builder
        .add_projection(
            vector,
            vec![
                ProjectionOutput::new(Expr::column("id"), output_schema.field(0).clone()),
                ProjectionOutput::new(Expr::column("pc_0"), output_schema.field(1).clone()),
            ],
        )
        .unwrap();
    let plan = builder.finish_with_host_sink(output).unwrap();
    let analysis = plan.capability_analysis(rapids_analysis_context(PlanningPolicy::default()));
    let pipeline = compile_pipeline(&plan, &analysis).expect("relational operators can surround a vector task");
    pipeline.validate().expect("compiled vector composition satisfies resident task contracts");

    let task_for_node = |node| {
        pipeline
            .tasks()
            .iter()
            .find(|task| task.plan_node() == Some(node))
            .unwrap_or_else(|| panic!("compiled task for plan node {node} is missing"))
    };
    let vector_task = task_for_node(vector);
    let upstream_task = task_for_node(projected);
    let downstream_task = task_for_node(output);
    assert_eq!(vector_task.kind(), PipelineTaskKind::VectorAlgorithm);
    assert_eq!(upstream_task.kind(), PipelineTaskKind::Unary);
    assert_eq!(downstream_task.kind(), PipelineTaskKind::Unary);

    let input_resource = vector_task.input_resources()[0];
    let input = pipeline.resources().iter().find(|resource| resource.id() == input_resource).unwrap();
    assert_eq!(input.producer(), upstream_task.id());
    assert!(input.consumers().contains(&vector_task.id()));

    let output_resource = vector_task.output_resources()[0];
    let output = pipeline.resources().iter().find(|resource| resource.id() == output_resource).unwrap();
    assert_eq!(output.producer(), vector_task.id());
    assert!(output.consumers().contains(&downstream_task.id()));
}

#[test]
fn resident_index_key_covers_the_rowset_and_build_settings_but_no_search_setting() {
    let cuvs_version = (26, 12, 0);
    let source = dataset_fingerprint(dataset_source(dataset_file()));
    let key = |source: &SourceRowsetFingerprint, params: &VectorAlgorithmParams| {
        ResidentVectorIndexKey::new(source.clone(), params, cuvs_version).expect("an index algorithm")
    };

    let cagra =
        VectorCagraParams::new(dataset_binding("id"), dataset_binding("id"), 10, VectorDistanceMetric::SqEuclidean);
    let cagra_key = |edit: &dyn Fn(&mut VectorCagraParams)| {
        let mut params = cagra.clone();
        edit(&mut params);
        key(&source, &VectorAlgorithmParams::Cagra(params))
    };
    let base = cagra_key(&|_params| {});
    let same_index: [&dyn Fn(&mut VectorCagraParams); 5] = [
        &|params| params.k = 1,
        &|params| params.itopk_size = 512,
        &|params| params.search_width = 4,
        &|params| params.max_iterations = 7,
        &|params| params.search_algo = VectorCagraSearchAlgo::MultiCta,
    ];
    for edit in same_index {
        assert_eq!(cagra_key(edit), base);
    }
    let other_index: [&dyn Fn(&mut VectorCagraParams); 4] = [
        &|params| params.metric = VectorDistanceMetric::InnerProduct,
        &|params| params.graph_degree += 1,
        &|params| params.intermediate_graph_degree += 1,
        &|params| params.build_algo = VectorCagraBuildAlgo::NnDescent,
    ];
    for edit in other_index {
        assert_ne!(cagra_key(edit), base);
    }
    assert_ne!(
        ResidentVectorIndexKey::new(source.clone(), &VectorAlgorithmParams::Cagra(cagra.clone()), (26, 12, 1)),
        Some(base)
    );

    let ivf_flat = VectorIvfFlatParams::new(
        dataset_binding("id"),
        dataset_binding("id"),
        10,
        VectorDistanceMetric::SqEuclidean,
        8,
    );
    let ivf_pq =
        VectorIvfPqParams::new(dataset_binding("id"), dataset_binding("id"), 10, VectorDistanceMetric::SqEuclidean, 8);
    let flat_key = key(&source, &VectorAlgorithmParams::IvfFlat(ivf_flat.clone()));
    let pq_key = key(&source, &VectorAlgorithmParams::IvfPq(ivf_pq.clone()));
    assert_ne!(flat_key, pq_key);
    let probes = VectorIvfFlatParams { n_probes: ivf_flat.n_probes + 1, ..ivf_flat.clone() };
    assert_eq!(key(&source, &VectorAlgorithmParams::IvfFlat(probes)), flat_key);
    let lists = VectorIvfFlatParams { n_lists: 9, ..ivf_flat };
    assert_ne!(key(&source, &VectorAlgorithmParams::IvfFlat(lists)), flat_key);
    let codebook_bits = VectorIvfPqParams { pq_bits: ivf_pq.pq_bits - 1, ..ivf_pq };
    assert_ne!(key(&source, &VectorAlgorithmParams::IvfPq(codebook_bits)), pq_key);

    let other_rowsets = [
        dataset_file().with_stable_id("local:/tmp/vectors.parquet:4096:mtime=2:ctime=1:inode=1"),
        dataset_file().with_file_size_bytes(4097),
        dataset_file().with_row_groups(vec![0]),
        dataset_file().with_excluded_rows(ExcludedRows::from_ranges([1..2, 3..4]).expect("deleted rows")),
    ];
    for file in other_rowsets {
        assert_ne!(dataset_fingerprint(dataset_source(file)), source);
    }

    let object = |identity: &str| dataset_source(object_file(identity));
    let first = dataset_fingerprint(object("\"etag-1\""));
    assert_eq!(dataset_fingerprint(object("\"etag-1\"")), first);
    assert_ne!(dataset_fingerprint(object("\"etag-2\"")), first, "a rewritten object has another key");
}

#[test]
fn resident_index_dataset_follows_projections_and_names_the_reason_for_every_other_input() {
    let direct = dataset_fingerprint(dataset_source(dataset_file()));
    let projected = |vector: Expr| {
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::LocalParquet(dataset_source(dataset_file())));
        let outputs = vec![
            ProjectionOutput::new(Expr::column("id"), Field::new("item", DataType::Int64, false)),
            ProjectionOutput::new(vector, Field::new("x", DataType::Float32, false)),
            ProjectionOutput::new(Expr::column("y"), Field::new("y", DataType::Float32, false)),
        ];
        let root = builder.add_projection(source, outputs).expect("projection");
        builder.finish_gpu_resident(root).expect("projected dataset")
    };
    assert_eq!(
        vector_dataset_fingerprint(&projected(Expr::column("x")), &dataset_binding("item"), |_| None),
        Ok(direct.clone())
    );
    assert_ne!(
        vector_dataset_fingerprint(&projected(Expr::column("y")), &dataset_binding("item"), |_| None),
        Ok(direct),
        "the key names the source column that a projection renames"
    );
    assert_eq!(
        vector_dataset_fingerprint(
            &projected(Expr::binary(Expr::column("x"), BinaryOp::Add, Expr::column("y"))),
            &dataset_binding("item"),
            |_| None,
        ),
        Err(VectorIndexCacheBypass::ComputedColumn)
    );

    // The union binds the second input by position, not by its column names.
    let other_file = || {
        LocalParquetFile::new("/tmp/more-vectors.parquet")
            .with_stable_id("local:/tmp/more-vectors.parquet:100:mtime=1:ctime=1:inode=1")
            .with_file_size_bytes(100)
    };
    let union = |first: LocalParquetFile, second: LocalParquetFile, second_x: &str| {
        let mut builder = QueryPlanBuilder::new();
        let first = builder.add_source(SourceNode::LocalParquet(dataset_source(first)));
        let second = builder.add_source(SourceNode::LocalParquet(dataset_source(second)));
        let renamed = [("b", DataType::Int64, "id"), ("c", DataType::Float32, second_x), ("a", DataType::Float32, "y")]
            .into_iter()
            .map(|(name, data_type, column)| {
                ProjectionOutput::new(Expr::column(column), Field::new(name, data_type, false))
            })
            .collect();
        let second = builder.add_projection(second, renamed).expect("projection");
        let root = builder.add_union(vec![first, second], relation_schema("id")).expect("union");
        let plan = builder.finish_gpu_resident(root).expect("union dataset");
        vector_dataset_fingerprint(&plan, &dataset_binding("id"), |_| None).expect("a union of files has a key")
    };
    let both = union(dataset_file(), other_file(), "x");
    assert_eq!(union(dataset_file(), other_file(), "x"), both);
    assert_ne!(union(other_file(), dataset_file(), "x"), both, "the input order fixes the row order");
    assert_ne!(union(dataset_file(), other_file(), "y"), both, "each input names its own source columns");

    let filter = || Expr::binary(Expr::column("id"), BinaryOp::Gt, Expr::literal(LiteralValue::Int64(4)));
    let bypass = |source: SourceNode, transform: &dyn Fn(&mut QueryPlanBuilder, NodeId) -> NodeId| {
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(source);
        let root = transform(&mut builder, source);
        let plan = builder.finish_gpu_resident(root).expect("dataset plan");
        vector_dataset_fingerprint(&plan, &dataset_binding("id"), |_| None).expect_err("the dataset has no key")
    };
    let parquet = |source: LocalParquetSource| SourceNode::LocalParquet(source);
    let unchanged = |_builder: &mut QueryPlanBuilder, source: NodeId| source;
    assert_eq!(
        bypass(parquet(dataset_source(dataset_file())), &|builder, source| builder
            .add_filter(source, filter())
            .expect("filter")),
        VectorIndexCacheBypass::FilteredInput
    );
    assert_eq!(
        bypass(parquet(dataset_source(dataset_file()).with_reader_predicate(filter())), &unchanged),
        VectorIndexCacheBypass::FilteredInput
    );
    assert_eq!(
        bypass(parquet(dataset_source(dataset_file()).with_scan_limit(Some(5))), &unchanged),
        VectorIndexCacheBypass::TransformedInput
    );
    assert_eq!(
        bypass(parquet(dataset_source(LocalParquetFile::new("/tmp/vectors.parquet"))), &unchanged),
        VectorIndexCacheBypass::UnstableSourceIdentity
    );
    // A weak entity tag may stay the same when the bytes change.
    for identity in ["", "W/\"etag-1\"", "w/\"etag-1\""] {
        assert_eq!(
            bypass(parquet(dataset_source(object_file(identity))), &unchanged),
            VectorIndexCacheBypass::UnstableSourceIdentity,
            "{identity:?}"
        );
    }
    assert_eq!(
        bypass(SourceNode::GpuResident(GpuResidentSource::new("shared", relation_schema("id"))), &unchanged),
        VectorIndexCacheBypass::NonParquetSource
    );
}

/// A short graph list or few probed lists would miss neighbors that a larger
/// table still finds by index, so the limit follows the table and the options.
#[test]
fn exact_search_limit_grows_with_the_graph_list_and_with_the_lists_not_probed() {
    let largest_exact = |rule: VectorExactSearchRule, dataset_rows: u64| {
        (0..=dataset_rows).step_by(10_000).take_while(|rows| rule.prefers_exact_search(*rows, dataset_rows)).last()
    };
    let graph = |k| VectorExactSearchRule::Graph { k };
    assert_eq!(largest_exact(graph(10), 1_000_000), Some(20_000));
    assert_eq!(largest_exact(graph(10), 100_000_000), Some(100_000));
    assert_eq!(largest_exact(graph(100), 100_000_000), Some(1_000_000));
    let lists = |n_probes| VectorExactSearchRule::Lists { k: 100, n_lists: 1_000, n_probes };
    assert_eq!(largest_exact(lists(1_000), 1_000_000), Some(20_000));
    assert_eq!(largest_exact(lists(10), 1_000_000), Some(320_000));
}

/// A row filter numbers rows as the index does only if both relations read the
/// same rows in the same order.
#[test]
fn a_rowset_is_named_by_its_rows_and_their_order_and_not_by_its_columns() {
    let rowset = |sources: Vec<LocalParquetSource>, transform: &dyn Fn(&mut QueryPlanBuilder, NodeId) -> NodeId| {
        let mut builder = QueryPlanBuilder::new();
        let inputs = sources
            .into_iter()
            .map(|source| {
                let schema = Arc::clone(&source.schema);
                (builder.add_source(SourceNode::LocalParquet(source)), schema)
            })
            .collect::<Vec<_>>();
        let schema = Arc::clone(&inputs[0].1);
        let root = match inputs.as_slice() {
            [(only, _)] => *only,
            _ => builder.add_union(inputs.iter().map(|(input, _)| *input).collect(), schema).expect("union"),
        };
        let root = transform(&mut builder, root);
        vector_rowset_fingerprint(&builder.finish_gpu_resident(root).expect("plan"), |_| None)
    };
    let unchanged = |_builder: &mut QueryPlanBuilder, root: NodeId| root;
    let filter = || Expr::binary(Expr::column("id"), BinaryOp::Gt, Expr::literal(LiteralValue::Int64(4)));
    let predicate_value = |builder: &mut QueryPlanBuilder, root: NodeId| {
        let kept = ProjectionOutput::new(filter(), Field::new("kept", DataType::Boolean, true));
        builder.add_projection(root, vec![kept]).expect("projection")
    };
    let other_file = || {
        LocalParquetFile::new("/tmp/more-vectors.parquet")
            .with_stable_id("local:/tmp/more-vectors.parquet:100:mtime=1:ctime=1:inode=1")
            .with_file_size_bytes(100)
    };

    let whole = rowset(vec![dataset_source(dataset_file())], &unchanged).expect("rows of one file");
    assert_eq!(rowset(vec![dataset_source(dataset_file())], &predicate_value), Ok(whole.clone()));
    let one_row_group = dataset_file().with_row_groups(vec![1]);
    assert_ne!(rowset(vec![dataset_source(one_row_group)], &predicate_value), Ok(whole));

    let files = |first: LocalParquetFile, second: LocalParquetFile| vec![dataset_source(first), dataset_source(second)];
    let both = rowset(files(dataset_file(), other_file()), &unchanged).expect("rows of a union");
    assert_eq!(rowset(files(dataset_file(), other_file()), &predicate_value), Ok(both.clone()));
    assert_ne!(rowset(files(other_file(), dataset_file()), &predicate_value), Ok(both));

    // The value of a partition column is not in the file, so it does not name other rows.
    let partitioned = |region: &str, id: &str| {
        let file = dataset_file().with_partition_values(vec![LiteralValue::Utf8(region.into())]);
        let mut source =
            dataset_source(file).with_partition_columns(vec![PartitionColumn::new("region", DataType::Utf8, false)]);
        source.schema = Arc::new(Schema::new(
            source
                .schema
                .fields()
                .iter()
                .cloned()
                .chain([Arc::new(Field::new("region", DataType::Utf8, false))])
                .collect::<Vec<_>>(),
        ));
        let mut builder = QueryPlanBuilder::new();
        let root = builder.add_source(SourceNode::LocalParquet(source));
        let plan = builder.finish_gpu_resident(root).expect("partitioned dataset");
        let rows = vector_rowset_fingerprint(&plan, |_| None).expect("rows of one file");
        (rows, vector_dataset_fingerprint(&plan, &dataset_binding(id), |_| None).expect("keyable dataset"))
    };
    let (rows, by_id) = partitioned("east", "id");
    assert_eq!(rowset(vec![dataset_source(dataset_file())], &unchanged), Ok(rows.clone()));
    assert_eq!(dataset_fingerprint(dataset_source(dataset_file())), by_id, "a column beside the vectors");
    assert_eq!(partitioned("west", "id"), (rows, by_id));
    assert_ne!(partitioned("west", "region").1, partitioned("east", "region").1, "identifiers of other values");

    let filtered = |builder: &mut QueryPlanBuilder, root: NodeId| builder.add_filter(root, filter()).expect("filter");
    assert_eq!(
        rowset(vec![dataset_source(dataset_file())], &filtered),
        Err(VectorIndexCacheBypass::FilteredInput),
        "a filter removes the rows that the bits stand for"
    );
}

/// Rows of each shard of a dataset, with the row groups that its sources read
/// as `<file>:<row groups>`. `None` when the dataset is not split.
fn shard_row_groups(plan: &QueryPlan, vector: VectorRelationBinding, elements: u64) -> Option<Vec<(u64, String)>> {
    let shards = vector_dataset_shards(plan, &vector, elements).expect("valid shard plans")?;
    let describe = |plan: &QueryPlan| {
        let files = plan.nodes().iter().filter_map(|node| match &node.kind {
            PlanNode::Source(source) => match source.as_ref() {
                SourceNode::LocalParquet(source) => Some(source.files.iter()),
                _ => None,
            },
            _ => None,
        });
        files
            .flatten()
            .enumerate()
            .filter_map(|(index, file)| {
                let groups = file.row_groups.as_ref().expect("a shard names its row groups");
                (!groups.is_empty()).then(|| format!("{index}:{groups:?}"))
            })
            .collect::<Vec<_>>()
            .join(" ")
    };
    Some(shards.iter().map(|shard| (shard.source_rows, describe(&shard.plan))).collect())
}

/// Shard ordinals are sums of the rows before a shard, so the shards have to
/// hold every row once and in dataset order.
#[test]
fn dataset_shards_are_contiguous_runs_of_row_groups_within_the_element_limit() {
    let file = |name: &str, rows: &[u64]| {
        LocalParquetFile::new(format!("/tmp/{name}.parquet"))
            .with_stable_id(format!("local:/tmp/{name}.parquet:100:mtime=1:ctime=1:inode=1"))
            .with_file_size_bytes(100)
            .with_row_group_rows(rows.to_vec())
    };
    let source = |files: Vec<LocalParquetFile>| {
        let schema = relation_schema("id");
        let columns = schema.fields().iter().map(|field| field.name().clone()).collect();
        LocalParquetSource::from_files(files, schema, columns)
    };
    let scan = |source: LocalParquetSource| {
        let mut builder = QueryPlanBuilder::new();
        let root = builder.add_source(SourceNode::LocalParquet(source));
        builder.finish_gpu_resident(root).expect("dataset plan")
    };
    let shards = |files: Vec<LocalParquetFile>, elements: u64| {
        shard_row_groups(&scan(source(files)), dataset_binding("id"), elements)
    };
    let expected = |shards: &[(u64, &str)]| {
        Some(shards.iter().map(|(rows, groups)| (*rows, (*groups).to_string())).collect::<Vec<_>>())
    };

    // The vectors have two columns, so 30 rows hold 60 elements.
    let files = || vec![file("a", &[10, 10, 10]), file("b", &[10, 25])];
    assert_eq!(shards(files(), 130), None, "65 rows fit");
    assert_eq!(shards(files(), 129), expected(&[(40, "0:[0, 1, 2] 1:[0]"), (25, "1:[1]")]));
    assert_eq!(shards(files(), 59), expected(&[(20, "0:[0, 1]"), (20, "0:[2] 1:[0]"), (25, "1:[1]")]));
    // The scan rejects a row group that no matrix can hold.
    assert_eq!(shards(vec![file("a", &[10, 90, 10])], 100), expected(&[(10, "0:[0]"), (90, "0:[1]"), (10, "0:[2]")]));

    let selected = file("a", &[10, 10, 10]).with_row_groups(vec![0, 2]);
    let deleted = ExcludedRows::from_ranges([5..8, 20..22]).expect("deleted rows");
    assert_eq!(shards(vec![selected.with_excluded_rows(deleted)], 20), expected(&[(7, "0:[0]"), (8, "0:[2]")]));

    // A list has no width in its type, so the footer counts its elements.
    let list_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("item", DataType::new_list(DataType::Float32, false), false),
    ]));
    let lists = |file: LocalParquetFile| {
        let source =
            LocalParquetSource::from_files(vec![file], Arc::clone(&list_schema), vec!["id".into(), "item".into()]);
        let mut builder = QueryPlanBuilder::new();
        let source = builder.add_source(SourceNode::LocalParquet(source));
        let outputs = vec![
            ProjectionOutput::new(Expr::column("id"), Field::new("id", DataType::Int64, false)),
            ProjectionOutput::new(Expr::column("item"), list_schema.field(1).clone().with_name("vector")),
        ];
        let root = builder.add_projection(source, outputs).expect("projection");
        let vector = VectorRelationBinding::new_vector_column(0, VectorRowIdBinding::column("id"), "vector");
        shard_row_groups(&builder.finish_gpu_resident(root).expect("list dataset"), vector, 1_000)
    };
    let counted = file("a", &[10, 10]).with_list_elements(1, vec![640, 640]);
    assert_eq!(lists(counted), expected(&[(10, "0:[0]"), (10, "0:[1]")]));
    assert_eq!(lists(file("a", &[10, 10])), None, "the width of the lists is unknown");

    // A filter keeps the row groups; any operator that places rows itself has no shards.
    let filter = || Expr::binary(Expr::column("id"), BinaryOp::Gt, Expr::literal(LiteralValue::Int64(4)));
    let above = |transform: &dyn Fn(&mut QueryPlanBuilder, NodeId) -> NodeId| {
        let mut builder = QueryPlanBuilder::new();
        let scan = builder.add_source(SourceNode::LocalParquet(source(files())));
        let root = transform(&mut builder, scan);
        shard_row_groups(&builder.finish_gpu_resident(root).expect("dataset plan"), dataset_binding("id"), 129)
    };
    let two_shards = expected(&[(40, "0:[0, 1, 2] 1:[0]"), (25, "1:[1]")]);
    assert_eq!(above(&|builder, scan| builder.add_filter(scan, filter()).expect("filter")), two_shards);
    let sort = || SortSpec::new(vec![SortExpr::new(Expr::column("id"), false, false)]);
    assert_eq!(above(&|builder, scan| builder.add_sort(scan, sort()).expect("sort")), None);
    let limited = scan(source(files()).with_scan_limit(Some(60)));
    assert_eq!(shard_row_groups(&limited, dataset_binding("id"), 60), None);
    let union = |first: Vec<LocalParquetFile>, second: Vec<LocalParquetFile>| {
        let mut builder = QueryPlanBuilder::new();
        let inputs = [first, second].map(|files| builder.add_source(SourceNode::LocalParquet(source(files))));
        let root = builder.add_union(inputs.to_vec(), relation_schema("id")).expect("union");
        shard_row_groups(&builder.finish_gpu_resident(root).expect("union"), dataset_binding("id"), 60)
    };
    assert_eq!(
        union(vec![file("a", &[10, 10])], vec![file("b", &[10, 10])]),
        expected(&[(30, "0:[0, 1] 1:[0]"), (10, "1:[1]")])
    );
    assert_eq!(union(vec![file("a", &[20, 20])], vec![file("a", &[20, 20])]), None, "one source read twice");
}

/// The key of a full shard survives a change elsewhere in the table, so only
/// the changed shards build again.
#[test]
fn a_dataset_shard_is_named_by_its_own_files() {
    let file = |name: &str, version: u64| {
        LocalParquetFile::new(format!("/tmp/{name}.parquet"))
            .with_stable_id(format!("local:/tmp/{name}.parquet:100:mtime={version}:ctime=1:inode=1"))
            .with_file_size_bytes(100)
            .with_row_group_rows(vec![10, 10])
    };
    let keys = |files: Vec<LocalParquetFile>| {
        let schema = relation_schema("id");
        let columns = schema.fields().iter().map(|field| field.name().clone()).collect();
        let mut builder = QueryPlanBuilder::new();
        let root = builder.add_source(SourceNode::LocalParquet(LocalParquetSource::from_files(files, schema, columns)));
        let plan = builder.finish_gpu_resident(root).expect("dataset plan");
        let binding = dataset_binding("id");
        vector_dataset_shards(&plan, &binding, 60)
            .expect("valid shard plans")
            .expect("more than one shard")
            .iter()
            .map(|shard| vector_dataset_fingerprint(&shard.plan, &binding, |_| None).expect("keyable shard"))
            .collect::<Vec<_>>()
    };
    let before = keys(vec![file("a", 1), file("b", 1), file("c", 1)]);
    assert_eq!(before.len(), 2);
    assert_ne!(before[0], before[1]);
    let changed = keys(vec![file("a", 1), file("b", 1), file("c", 2)]);
    assert_eq!(changed[0], before[0]);
    assert_ne!(changed[1], before[1]);
    let appended = keys(vec![file("a", 1), file("b", 1), file("c", 1), file("d", 1)]);
    assert_eq!(appended[..2], before[..], "appended rows start another shard");
}

fn dataset_file() -> LocalParquetFile {
    LocalParquetFile::new("/tmp/vectors.parquet")
        .with_stable_id("local:/tmp/vectors.parquet:4096:mtime=1:ctime=1:inode=1")
        .with_file_size_bytes(4096)
        .with_row_group_rows(vec![10, 10])
}

fn object_file(content_identity: &str) -> LocalParquetFile {
    let resolved =
        ResolvedParquetSource::remote_kvikio("s3://bucket/vectors.parquet", CredentialMode::SharedProcessEnv)
            .with_content_identity(content_identity);
    LocalParquetFile::from_resolved_parquet_source(resolved)
        .expect("object source")
        .with_file_size_bytes(4096)
        .with_row_group_rows(vec![10, 10])
}

fn dataset_source(file: LocalParquetFile) -> LocalParquetSource {
    let schema = relation_schema("id");
    let columns = schema.fields().iter().map(|field| field.name().clone()).collect();
    LocalParquetSource::from_files(vec![file], schema, columns)
}

fn dataset_binding(id: &str) -> VectorRelationBinding {
    VectorRelationBinding::new(0, VectorRowIdBinding::column(id), ["x", "y"])
}

fn dataset_fingerprint(source: LocalParquetSource) -> SourceRowsetFingerprint {
    let mut builder = QueryPlanBuilder::new();
    let root = builder.add_source(SourceNode::LocalParquet(source));
    let plan = builder.finish_gpu_resident(root).expect("dataset plan");
    vector_dataset_fingerprint(&plan, &dataset_binding("id"), |_| None).expect("keyable dataset")
}

fn knn_plan(with_join_input: bool) -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let dataset = if with_join_input {
        joined_vector_relation(&mut builder)
    } else {
        builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("dataset", relation_schema("id"))))
    };
    let queries =
        builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("queries", relation_schema("query_id"))));
    let root = builder.add_vector_algorithm(vec![dataset, queries], knn_spec()).unwrap();
    builder.finish_with_host_sink(root).unwrap()
}

fn knn_plan_with_k(k: usize) -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let dataset = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("dataset", relation_schema("id"))));
    let queries =
        builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("queries", relation_schema("query_id"))));
    let mut params = match knn_spec().params {
        VectorAlgorithmParams::BruteForceKnn(params) => params,
        _ => unreachable!(),
    };
    params.k = k;
    let spec = VectorAlgorithmSpec::new(
        VectorAlgorithm::BruteForceKnn,
        VectorAlgorithmParams::BruteForceKnn(params),
        vector_knn_output_schema(DataType::Int64, DataType::Int64),
    );
    let root = builder.add_vector_algorithm(vec![dataset, queries], spec).unwrap();
    builder.finish_with_host_sink(root).unwrap()
}

fn knn_spec() -> VectorAlgorithmSpec {
    VectorAlgorithmSpec::new(
        VectorAlgorithm::BruteForceKnn,
        VectorAlgorithmParams::BruteForceKnn(VectorBruteForceKnnParams::new(
            VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["x", "y"]),
            VectorRelationBinding::new(1, VectorRowIdBinding::column("query_id"), ["x", "y"]),
            3,
            VectorDistanceMetric::SqEuclidean,
        )),
        vector_knn_output_schema(DataType::Int64, DataType::Int64),
    )
}

fn kmeans_plan_with_initial_centroids() -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", relation_schema("id"))));
    let centroids = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new(
        "initial_centroids",
        relation_schema("centroid_id"),
    )));
    let params = VectorKMeansParams::new(
        VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), ["x", "y"]),
        2,
        VectorKMeansMetric::SqEuclidean,
    )
    .with_initial_centroids(VectorRelationBinding::new(1, VectorRowIdBinding::RowIndex, ["x", "y"]));
    let root = builder
        .add_vector_algorithm(
            vec![input, centroids],
            VectorAlgorithmSpec::new(
                VectorAlgorithm::KMeans,
                VectorAlgorithmParams::KMeans(params),
                vector_kmeans_output_schema(DataType::Int64),
            ),
        )
        .unwrap();
    builder.finish_with_host_sink(root).unwrap()
}

fn pca_plan() -> QueryPlan {
    pca_plan_with_schema(relation_schema("id"), 2, vector_pca_output_schema(DataType::Int64, 2))
}

fn pca_plan_with_schema(schema: SchemaRef, n_components: usize, output_schema: SchemaRef) -> QueryPlan {
    let mut builder = QueryPlanBuilder::new();
    let features = schema
        .fields()
        .iter()
        .map(|field| field.name().as_str())
        .filter(|name| *name != "id")
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let input = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("input", schema)));
    let params =
        VectorPcaParams::new(VectorRelationBinding::new(0, VectorRowIdBinding::column("id"), features), n_components);
    let root = builder
        .add_vector_algorithm(
            vec![input],
            VectorAlgorithmSpec::new(VectorAlgorithm::Pca, VectorAlgorithmParams::Pca(params), output_schema),
        )
        .unwrap();
    builder.finish_with_host_sink(root).unwrap()
}

fn joined_vector_relation(builder: &mut QueryPlanBuilder) -> NodeId {
    let left_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("x", DataType::Float32, false),
    ]));
    let right_schema = Arc::new(Schema::new(vec![
        Field::new("right_id", DataType::Int64, false),
        Field::new("y", DataType::Float32, false),
    ]));
    let output_schema = relation_schema("id");
    let left = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("dataset_left", left_schema)));
    let right = builder.add_source(SourceNode::GpuResident(GpuResidentSource::new("dataset_right", right_schema)));
    builder
        .add_join(
            left,
            right,
            JoinSpec::new(
                JoinType::Inner,
                vec![JoinKey::new(ColumnRef::input(0, "id", "id"), ColumnRef::input(1, "right_id", "right_id"))],
            )
            .with_output_projection(vec![
                JoinOutputColumn::left(ColumnRef::input(0, "id", "id"), "id"),
                JoinOutputColumn::left(ColumnRef::input(0, "x", "x"), "x"),
                JoinOutputColumn::right(ColumnRef::input(1, "y", "y"), "y"),
            ])
            .with_build_side(JoinSide::Right),
            output_schema,
        )
        .unwrap()
}

fn relation_schema(id: &str) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(id, DataType::Int64, false),
        Field::new("x", DataType::Float32, false),
        Field::new("y", DataType::Float32, false),
    ]))
}

fn assert_preflight_reason(plan: &QueryPlan, expected: &str) {
    let error = preflight_query_plan(plan).expect_err("invalid vector contract should fail preflight");
    assert_eq!(error.fact_value("reason"), Some(expected));
}
