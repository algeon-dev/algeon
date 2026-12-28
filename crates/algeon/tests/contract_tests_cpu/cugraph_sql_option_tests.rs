use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use algeon::{
    QueryFailure,
    cugraph_sql::{
        CUGRAPH_BFS_FUNCTION, CUGRAPH_ECG_FUNCTION, CUGRAPH_EIGENVECTOR_CENTRALITY_FUNCTION, CUGRAPH_HITS_FUNCTION,
        CUGRAPH_KATZ_CENTRALITY_FUNCTION, CUGRAPH_LEIDEN_FUNCTION, CUGRAPH_LOUVAIN_FUNCTION,
        CUGRAPH_MINIMUM_SPANNING_TREE_FUNCTION, CUGRAPH_PAGERANK_FUNCTION, CUGRAPH_PERSONALIZED_PAGERANK_FUNCTION,
        CUGRAPH_SPECTRAL_MODULARITY_MAXIMIZATION_FUNCTION, CUGRAPH_SSSP_FUNCTION, CugraphSqlConfig,
    },
    error::{ClientDetail, DataFusionErrorExt, ErrorCode},
    gpu_functions::{GPU_DESCRIBE_FUNCTION_FUNCTION, GPU_LIST_FUNCTIONS_FUNCTION, GPU_VALIDATE_CALL_FUNCTION},
    session::AlgeonSessionStateBuilderExt,
};
use arrow::{
    array::{Array, BooleanArray, StringArray},
    datatypes::{DataType, Field, Schema},
    record_batch::RecordBatch,
};
use datafusion::{
    common::{DFSchema, ScalarValue},
    datasource::MemTable,
    execution::SessionStateBuilder,
    prelude::SessionContext,
};
use serde_json::{Map, Value, json};

const INVALID_VALUE: &str = "missing_or_invalid_option";
const UNKNOWN_OPTION: &str = "unknown_option";

fn register_table(ctx: &SessionContext, name: &str, columns: &[(&str, DataType)]) {
    let schema = Arc::new(Schema::new(
        columns.iter().map(|(column, data_type)| Field::new(*column, data_type.clone(), false)).collect::<Vec<_>>(),
    ));
    let batch = RecordBatch::new_empty(Arc::clone(&schema));
    let provider = MemTable::try_new(schema, vec![vec![batch]]).expect("fixture MemTable");
    ctx.register_table(name, Arc::new(provider)).expect("register fixture table");
}

/// A session with the `Int64`-vertex tables every function's first descriptor
/// example names.
fn cugraph_context() -> SessionContext {
    let state = SessionStateBuilder::new_with_default_features()
        .try_with_cugraph_sql(CugraphSqlConfig::default())
        .expect("install cuGraph SQL contracts")
        .build();
    let ctx = SessionContext::new_with_state(state);
    let vertex = DataType::Int64;
    register_table(&ctx, "edges", &[("src", vertex.clone()), ("dst", vertex.clone())]);
    register_table(
        &ctx,
        "target_edges",
        &[("src", vertex.clone()), ("dst", vertex.clone()), ("weight", DataType::Float64)],
    );
    register_table(&ctx, "ppr_seeds", &[("vertex", vertex.clone()), ("value", DataType::Float64)]);
    register_table(&ctx, "candidate_pairs", &[("first", vertex.clone()), ("second", vertex)]);
    ctx
}

async fn collect(ctx: &SessionContext, sql: &str) -> RecordBatch {
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    assert_eq!(batches.len(), 1, "{sql}");
    batches.into_iter().next().unwrap()
}

fn text(batch: &RecordBatch, column: &str, row: usize) -> Option<String> {
    let array = batch.column_by_name(column).unwrap_or_else(|| panic!("missing column {column}"));
    let array = array.as_any().downcast_ref::<StringArray>().unwrap_or_else(|| panic!("{column} is not Utf8"));
    (!array.is_null(row)).then(|| array.value(row).to_string())
}

/// One cuGraph function as `gpu_describe_function` advertises it, with the
/// first example's relations and options as a call that is valid on its own.
struct Described {
    function: String,
    options_schema: Value,
    relations: BTreeMap<String, String>,
    base_options: Map<String, Value>,
}

async fn cugraph_functions(ctx: &SessionContext) -> Vec<String> {
    let batch = collect(
        ctx,
        &format!("SELECT function_name FROM {GPU_LIST_FUNCTIONS_FUNCTION}() WHERE provider = 'cugraph' ORDER BY 1"),
    )
    .await;
    (0..batch.num_rows()).map(|row| text(&batch, "function_name", row).unwrap()).collect()
}

async fn describe(ctx: &SessionContext, function: &str) -> Described {
    let batch = collect(
        ctx,
        &format!(
            "SELECT options_schema_json, examples_json \
             FROM {GPU_DESCRIBE_FUNCTION_FUNCTION}('{function}')"
        ),
    )
    .await;
    let options_schema = serde_json::from_str(&text(&batch, "options_schema_json", 0).unwrap()).unwrap();
    let examples: Value = serde_json::from_str(&text(&batch, "examples_json", 0).unwrap()).unwrap();
    let call = &examples[0]["call_json"];
    let relations = call["relations"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(role, relation)| (role.clone(), relation["table"].as_str().unwrap().to_string()))
        .collect();
    Described {
        function: function.to_string(),
        options_schema,
        relations,
        base_options: call["options"].as_object().unwrap().clone(),
    }
}

fn sql_literal(value: &Value) -> String {
    match value {
        Value::String(value) => format!("'{}'", value.replace('\'', "''")),
        other => other.to_string(),
    }
}

impl Described {
    fn sql(&self, overrides: &Map<String, Value>) -> String {
        let mut options = self.base_options.clone();
        options.extend(overrides.clone());
        let relations = self.relations.iter().map(|(role, table)| format!("{role} => (SELECT * FROM {table})"));
        let values = options.iter().map(|(name, value)| format!("{name} => {}", sql_literal(value)));
        format!("SELECT * FROM {}({})", self.function, relations.chain(values).collect::<Vec<_>>().join(", "))
    }

    fn call_json(&self, overrides: &Map<String, Value>) -> String {
        let mut options = self.base_options.clone();
        options.extend(overrides.clone());
        let relations = self.relations.iter().map(|(role, table)| (role.clone(), json!({"table": table}))).collect();
        json!({"relations": Value::Object(relations), "options": Value::Object(options)}).to_string()
    }
}

/// The typed adapter rejection of a SQL call.
struct Rejection {
    code: ErrorCode,
    reason: Option<String>,
    argument: Option<String>,
    message: String,
}

/// Plans one SQL call and returns its typed rejection, if any.
async fn plan_rejection(
    ctx: &SessionContext,
    described: &Described,
    overrides: &Map<String, Value>,
) -> Option<Rejection> {
    let sql = described.sql(overrides);
    let error = ctx.state().create_logical_plan(&sql).await.err()?;
    let typed = error.find_algeon_error().unwrap_or_else(|| panic!("untyped planning error for {sql}: {error:?}"));
    Some(Rejection {
        code: typed.code(),
        reason: typed.fact_value("reason").map(str::to_string),
        argument: typed.fact_value("argument").map(str::to_string),
        message: typed.message().to_string(),
    })
}

/// `gpu_validate_call` outcome: `(valid, error_code, message, details)`.
async fn validate(
    ctx: &SessionContext,
    described: &Described,
    overrides: &Map<String, Value>,
) -> (bool, Option<String>, String, Value) {
    let call = described.call_json(overrides).replace('\'', "''");
    let batch = collect(
        ctx,
        &format!(
            "SELECT valid, error_code, message, details_json FROM {GPU_VALIDATE_CALL_FUNCTION}('{}', '{call}')",
            described.function
        ),
    )
    .await;
    let valid = batch.column_by_name("valid").unwrap().as_any().downcast_ref::<BooleanArray>().unwrap().value(0);
    let details = serde_json::from_str(&text(&batch, "details_json", 0).unwrap()).unwrap();
    (valid, text(&batch, "error_code", 0), text(&batch, "message", 0).unwrap(), details)
}

/// One probe value: the SQL/JSON value and whether the descriptor admits it.
struct Case {
    value: Value,
    admitted: bool,
}

/// The numeric type of an advertised option schema, looking through the
/// `oneOf [type, null]` wrapper of a nullable option.
fn numeric_type(schema: &Value) -> Option<&str> {
    let declared = schema.get("type").or_else(|| schema["oneOf"].get(0)?.get("type"))?.as_str()?;
    matches!(declared, "integer" | "number").then_some(declared)
}

/// An advertised bound. Top-level bounds are the declared range; the value
/// type's own bounds sit inside the nullable wrapper.
fn bound(schema: &Value, key: &str) -> Option<serde_json::Number> {
    schema.get(key).or_else(|| schema["oneOf"].get(0)?.get(key))?.as_number().cloned()
}

fn integer(number: &serde_json::Number) -> i128 {
    number.as_i64().map(i128::from).or_else(|| number.as_u64().map(i128::from)).expect("integer bound")
}

fn integer_value(value: i128) -> Option<Value> {
    i64::try_from(value).map(Value::from).ok().or_else(|| u64::try_from(value).map(Value::from).ok())
}

/// Values on and just past every bound the schema advertises. Integer bounds
/// step by one; float bounds step by a margin far above `f64` resolution and
/// below the spacing of any bound the descriptors declare.
fn cases(schema: &Value, numeric: &str) -> Vec<Case> {
    let mut cases = Vec::new();
    for (is_lower, inclusive, exclusive) in
        [(true, "minimum", "exclusiveMinimum"), (false, "maximum", "exclusiveMaximum")]
    {
        let (number, is_exclusive) = match (bound(schema, inclusive), bound(schema, exclusive)) {
            (Some(number), _) => (number, false),
            (None, Some(number)) => (number, true),
            (None, None) => continue,
        };
        // An exclusive bound is itself the nearest value outside, and the
        // nearest value inside is one step away from it.
        let (inside, outside) = if numeric == "integer" {
            let at = integer(&number);
            let step = if is_lower { 1 } else { -1 };
            let (inside, outside) = if is_exclusive { (at + step, at) } else { (at, at - step) };
            // A value past the 64-bit literal range cannot be written as SQL.
            (integer_value(inside), integer_value(outside))
        } else {
            const MARGIN: f64 = 1e-6;
            let at = number.as_f64().unwrap();
            let step = if is_lower { MARGIN } else { -MARGIN };
            let (inside, outside) = if is_exclusive { (at + step, at) } else { (at, at - step) };
            (Some(json!(inside)), Some(json!(outside)))
        };
        cases.extend(inside.map(|value| Case { value, admitted: true }));
        cases.extend(outside.map(|value| Case { value, admitted: false }));
    }
    cases
}

/// Options whose acceptance depends on another option. libcugraph requires
/// `n_eigenvectors <= n_clusters`, so probing one raises the other with it. A tolerance
/// of zero never converges, so probing it allows that where the function can fail for it.
fn companion_options(
    function: &str,
    properties: &Map<String, Value>,
    option: &str,
    value: &Value,
) -> Map<String, Value> {
    let mut companions = Map::new();
    if function == CUGRAPH_SPECTRAL_MODULARITY_MAXIMIZATION_FUNCTION && option == "n_eigenvectors" {
        let clusters = value.as_i64().unwrap_or(2).clamp(2, i64::from(i32::MAX));
        companions.insert("n_clusters".to_string(), json!(clusters));
    }
    if option == "tolerance" && value.as_f64() == Some(0.0) && properties.contains_key("fail_on_nonconvergence") {
        companions.insert("fail_on_nonconvergence".to_string(), json!(false));
    }
    companions
}

/// The numeric ranges `gpu_describe_function` advertises are the ranges both
/// SQL planning and `gpu_validate_call` enforce: the boundary value inside is
/// accepted and the value just outside is rejected as an invalid option value
/// of that argument. The walk covers every function and every numeric option,
/// so a new argument is held to its own descriptor without a new test.
#[tokio::test]
async fn cugraph_numeric_options_enforce_exactly_the_advertised_bounds() {
    let ctx = cugraph_context();
    let mut probed = Vec::new();
    for function in cugraph_functions(&ctx).await {
        let described = describe(&ctx, &function).await;
        let properties = described.options_schema["properties"].as_object().unwrap().clone();
        for (option, schema) in &properties {
            let Some(numeric) = numeric_type(schema) else { continue };
            probed.push(format!("{function}.{option}"));
            for case in cases(schema, numeric) {
                let mut overrides = companion_options(&function, &properties, option, &case.value);
                overrides.insert(option.clone(), case.value.clone());
                let context = format!("{function} {option} => {}", case.value);

                let planned = plan_rejection(&ctx, &described, &overrides).await;
                let (valid, code, message, details) = validate(&ctx, &described, &overrides).await;
                if case.admitted {
                    assert!(
                        planned.is_none(),
                        "{context} must plan: {}",
                        planned.map_or_else(String::new, |r| r.message)
                    );
                    assert!(valid, "{context} must validate: {message}");
                    continue;
                }
                let planned = planned.unwrap_or_else(|| panic!("{context} must not plan"));
                assert_eq!(planned.code, ErrorCode::InvalidRequest, "{context}");
                assert_eq!(planned.reason.as_deref(), Some(INVALID_VALUE), "{context}: {}", planned.message);
                assert_eq!(planned.argument.as_deref(), Some(option.as_str()), "{context}");
                assert!(!valid, "{context} must not validate");
                assert_eq!(code.as_deref(), Some(INVALID_VALUE), "{context}: {message}");
                assert_eq!(details["path"], format!("options.{option}"), "{context}");
                assert_eq!(details["argument"], option.as_str(), "{context}");
            }
        }
    }
    for expected in [
        "cugraph_pagerank.alpha",
        "cugraph_katz_centrality.beta",
        "cugraph_louvain.tolerance",
        "cugraph_ecg.tolerance",
        "cugraph_ecg.resolution",
        "cugraph_spectral_modularity_maximization.n_clusters",
        "cugraph_spectral_modularity_maximization.tolerance",
        "cugraph_force_atlas2.barnes_hut_theta",
        "cugraph_bfs.depth_limit",
        "cugraph_betweenness_centrality.k",
        "cugraph_k_core.k",
    ] {
        assert!(probed.iter().any(|probe| probe == expected), "the descriptor walk never reached {expected}");
    }
}

fn advertised(schema: &Value, option: &str, bound: &str) -> Option<f64> {
    schema["properties"][option][bound].as_f64()
}

/// Native cuGraph requires ECG's `tolerance` and `resolution` in (0.0, 1.0]
/// (`ecg_impl.cuh`), while Louvain and Leiden accept any positive resolution
/// and any non-negative Louvain tolerance. The descriptors must say so.
#[tokio::test]
async fn cugraph_community_descriptors_state_the_native_ranges() {
    let ctx = cugraph_context();
    let ecg = describe(&ctx, CUGRAPH_ECG_FUNCTION).await.options_schema;
    for option in ["tolerance", "resolution"] {
        assert_eq!(advertised(&ecg, option, "exclusiveMinimum"), Some(0.0), "ecg {option}");
        assert_eq!(advertised(&ecg, option, "maximum"), Some(1.0), "ecg {option}");
        assert_eq!(advertised(&ecg, option, "minimum"), None, "ecg {option}");
    }
    for function in [CUGRAPH_LOUVAIN_FUNCTION, CUGRAPH_LEIDEN_FUNCTION] {
        let schema = describe(&ctx, function).await.options_schema;
        assert_eq!(advertised(&schema, "resolution", "exclusiveMinimum"), Some(0.0), "{function}");
        assert_eq!(advertised(&schema, "resolution", "maximum"), None, "{function}");
    }
    let louvain = describe(&ctx, CUGRAPH_LOUVAIN_FUNCTION).await.options_schema;
    assert_eq!(advertised(&louvain, "tolerance", "minimum"), Some(0.0));
    assert_eq!(advertised(&louvain, "tolerance", "maximum"), None);
}

/// At `tolerance => 0` no convergence test passes. PageRank accepts it when
/// `fail_on_nonconvergence => false` lets the call return, which requests
/// exactly `max_iterations` iterations. Eigenvector centrality, Katz
/// centrality and HITS take a positive tolerance only. The descriptors must say
/// so.
#[tokio::test]
async fn cugraph_epsilon_admits_zero_only_for_pagerank() {
    let ctx = cugraph_context();
    for function in [CUGRAPH_PAGERANK_FUNCTION, CUGRAPH_PERSONALIZED_PAGERANK_FUNCTION] {
        let schema = describe(&ctx, function).await.options_schema;
        assert_eq!(advertised(&schema, "tolerance", "minimum"), Some(0.0), "{function}");
        assert_eq!(advertised(&schema, "tolerance", "exclusiveMinimum"), None, "{function}");
        let described = describe(&ctx, function).await;
        let mut overrides = Map::from_iter([("tolerance".to_string(), json!(0))]);
        let rejection = plan_rejection(&ctx, &described, &overrides).await.expect("a call that cannot converge");
        assert!(rejection.message.contains("fail_on_nonconvergence"), "{function}: {}", rejection.message);
        overrides.insert("fail_on_nonconvergence".to_string(), json!(false));
        assert!(plan_rejection(&ctx, &described, &overrides).await.is_none(), "{function}");
    }
    for function in [CUGRAPH_EIGENVECTOR_CENTRALITY_FUNCTION, CUGRAPH_KATZ_CENTRALITY_FUNCTION, CUGRAPH_HITS_FUNCTION] {
        let schema = describe(&ctx, function).await.options_schema;
        assert_eq!(advertised(&schema, "tolerance", "exclusiveMinimum"), Some(0.0), "{function}");
        assert_eq!(advertised(&schema, "tolerance", "minimum"), None, "{function}");
    }
}

/// A weight under another name must not leave the graph unweighted without a
/// diagnostic, in SQL or in catalog validation.
#[tokio::test]
async fn cugraph_rejects_edge_columns_it_does_not_recognize() {
    let ctx = cugraph_context();
    register_table(
        &ctx,
        "usd_edges",
        &[("src", DataType::Int64), ("dst", DataType::Int64), ("usd", DataType::Float64)],
    );
    for call in [
        "cugraph_pagerank(edges => (SELECT src, dst, usd FROM usd_edges))",
        "cugraph_minimum_spanning_tree(edges => (SELECT src, dst, usd AS weight, usd FROM usd_edges))",
        "cugraph_weakly_connected_components(edges => (SELECT src, dst, usd FROM usd_edges))",
    ] {
        let error = ctx.state().create_logical_plan(&format!("SELECT * FROM {call}")).await.expect_err(call);
        let error = error.find_algeon_error().unwrap();
        assert_eq!(error.code(), ErrorCode::InvalidRequest, "{call}");
        assert_eq!(error.fact_value("reason"), Some("unrecognized_relation_column"), "{call}");
        assert_eq!(error.client_detail().and_then(|detail| detail.value("field")).as_deref(), Some("usd"), "{call}");
        assert!(error.message().contains("src, dst, weight"), "{call}: {}", error.message());
    }
    let renamed = "SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst, usd AS weight FROM usd_edges))";
    ctx.state().create_logical_plan(renamed).await.expect("the renamed column is the weight");

    let call = json!({"relations": {"edges": {"table": "usd_edges"}}, "options": {}});
    let batch =
        collect(&ctx, &format!("SELECT error_code, details_json FROM gpu_validate_call('cugraph_pagerank', '{call}')"))
            .await;
    assert_eq!(text(&batch, "error_code", 0).as_deref(), Some("unrecognized_relation_column"));
    let details: Value = serde_json::from_str(&text(&batch, "details_json", 0).unwrap()).unwrap();
    assert_eq!(details["path"], "relations.edges.fields.usd");
    assert_eq!(details["remedy_code"], "rename_or_remove_column");
}

/// `duplicate_edges` rejects a rule that graph construction would not apply,
/// and the descriptor default follows whether the function reads weights.
#[tokio::test]
async fn cugraph_duplicate_edges_rejects_rules_without_an_effect() {
    let ctx = cugraph_context();
    let plan = async |call: &str| ctx.state().create_logical_plan(&format!("SELECT * FROM {call}")).await;
    for (call, expected) in [
        ("cugraph_pagerank(edges => (SELECT src, dst FROM edges), duplicate_edges => 'sum')", "no weight column"),
        (
            "cugraph_louvain(edges => (SELECT src, dst, weight FROM target_edges), duplicate_edges => 'sum')",
            "duplicate_edges",
        ),
        (
            "cugraph_pagerank(edges => (SELECT src, dst FROM edges), duplicate_edges => 'last', \
             construction_policy => 'raw_libcugraph')",
            "raw_libcugraph",
        ),
        (
            "cugraph_pagerank(edges => (SELECT src, dst, weight, src AS edge_id FROM target_edges), \
             duplicate_edges => 'sum')",
            "edge_id",
        ),
        ("cugraph_pagerank(edges => (SELECT src, dst FROM edges), duplicate_edges => 'first')", "duplicate_edges"),
    ] {
        let error = plan(call).await.expect_err(call);
        let error = error.find_algeon_error().unwrap();
        assert_eq!(error.code(), ErrorCode::InvalidRequest, "{call}");
        assert!(error.message().contains(expected), "{call}: {}", error.message());
    }
    for call in [
        "cugraph_pagerank(edges => (SELECT src, dst, weight FROM target_edges), duplicate_edges => 'sum')",
        "cugraph_pagerank(edges => (SELECT src, dst FROM edges), duplicate_edges => 'error')",
        "cugraph_louvain(edges => (SELECT src, dst, weight FROM target_edges), duplicate_edges => 'last')",
    ] {
        plan(call).await.expect(call);
    }
    for (function, default) in [
        (CUGRAPH_LOUVAIN_FUNCTION, Some("last")),
        (CUGRAPH_MINIMUM_SPANNING_TREE_FUNCTION, Some("error")),
        (CUGRAPH_PAGERANK_FUNCTION, None),
    ] {
        let schema = describe(&ctx, function).await.options_schema;
        assert_eq!(schema["properties"]["duplicate_edges"]["default"].as_str(), default, "{function}");
    }
}

/// libcugraph ignores Leiden's `theta`, so the SQL surface does not offer it.
#[tokio::test]
async fn cugraph_leiden_does_not_offer_the_ignored_theta_argument() {
    let ctx = cugraph_context();
    let leiden = describe(&ctx, CUGRAPH_LEIDEN_FUNCTION).await;
    assert!(leiden.options_schema["properties"].get("theta").is_none());
    let overrides = Map::from_iter([("theta".to_string(), json!(1.0))]);
    let rejection = plan_rejection(&ctx, &leiden, &overrides).await.expect("theta must not plan");
    assert_eq!(rejection.reason.as_deref(), Some("unknown_argument"));
    let (valid, code, ..) = validate(&ctx, &leiden, &overrides).await;
    assert!(!valid);
    assert_eq!(code.as_deref(), Some(UNKNOWN_OPTION));
}

/// libcugraph rejects more spectral eigenvectors than clusters; no per-option
/// range expresses that, so it is a cross-option check.
#[tokio::test]
async fn cugraph_spectral_rejects_more_eigenvectors_than_clusters() {
    let ctx = cugraph_context();
    let spectral = describe(&ctx, CUGRAPH_SPECTRAL_MODULARITY_MAXIMIZATION_FUNCTION).await;
    let call = |clusters: i64, eigenvectors: i64| {
        Map::from_iter([
            ("n_clusters".to_string(), json!(clusters)),
            ("n_eigenvectors".to_string(), json!(eigenvectors)),
        ])
    };

    assert!(plan_rejection(&ctx, &spectral, &call(3, 3)).await.is_none());
    assert!(validate(&ctx, &spectral, &call(3, 3)).await.0);

    let rejection =
        plan_rejection(&ctx, &spectral, &call(3, 4)).await.expect("4 eigenvectors over 3 clusters must not plan");
    assert_eq!(rejection.code, ErrorCode::InvalidRequest);
    assert_eq!(rejection.reason.as_deref(), Some(INVALID_VALUE));
    assert_eq!(rejection.argument.as_deref(), Some("n_eigenvectors"));
    let (valid, code, _, details) = validate(&ctx, &spectral, &call(3, 4)).await;
    assert!(!valid);
    assert_eq!(code.as_deref(), Some(INVALID_VALUE));
    assert_eq!(details["path"], "options.n_eigenvectors");
}

/// The spectral embedding keeps the trivial Laplacian eigenvector, which is
/// constant on a connected graph, so one eigenvector would put every vertex in
/// one community.
#[tokio::test]
async fn cugraph_spectral_rejects_a_single_eigenvector() {
    let ctx = cugraph_context();
    let spectral = describe(&ctx, CUGRAPH_SPECTRAL_MODULARITY_MAXIMIZATION_FUNCTION).await;
    let overrides = Map::from_iter([("n_eigenvectors".to_string(), json!(1))]);

    let rejection = plan_rejection(&ctx, &spectral, &overrides).await.expect("one eigenvector must not plan");
    assert_eq!(rejection.reason.as_deref(), Some(INVALID_VALUE));
    assert_eq!(rejection.argument.as_deref(), Some("n_eigenvectors"));
    let (valid, code, ..) = validate(&ctx, &spectral, &overrides).await;
    assert!(!valid);
    assert_eq!(code.as_deref(), Some(INVALID_VALUE));
}

/// A mistyped argument names the function's valid arguments and the nearest
/// one, in SQL planning and in `gpu_validate_call`. Agents guessed
/// `sources => [...]` and `source => 2595` for `cugraph_sssp`, whose source
/// argument is `source_vertex`.
#[tokio::test]
async fn cugraph_unknown_arguments_suggest_the_nearest_declared_name() {
    let ctx = cugraph_context();
    let sssp = describe(&ctx, CUGRAPH_SSSP_FUNCTION).await;

    for (guess, value) in [("sources", json!([2595])), ("source", json!(2595)), ("souce_vertex", json!(2595))] {
        let overrides = Map::from_iter([(guess.to_string(), value.clone())]);

        let rejection = plan_rejection(&ctx, &sssp, &overrides).await.expect("an undeclared argument must not plan");
        assert_eq!(rejection.code, ErrorCode::InvalidRequest, "{guess}");
        assert_eq!(rejection.reason.as_deref(), Some("unknown_argument"), "{guess}");
        for expected in [format!("unknown argument '{guess}'"), "Did you mean 'source_vertex'?".into(), "cutoff".into()]
        {
            assert!(rejection.message.contains(&expected), "{guess}: {}", rejection.message);
        }

        let (valid, code, message, details) = validate(&ctx, &sssp, &overrides).await;
        assert!(!valid, "{guess}");
        assert_eq!(code.as_deref(), Some(UNKNOWN_OPTION), "{guess}");
        for expected in [format!("unknown option '{guess}'"), "Did you mean 'source_vertex'?".into(), "cutoff".into()] {
            assert!(message.contains(&expected), "{guess}: {message}");
        }
        assert_eq!(details["path"], format!("options.{guess}"), "{guess}");
    }

    // The valid names are listed even when no declared name is near enough to suggest.
    let pagerank = describe(&ctx, CUGRAPH_PAGERANK_FUNCTION).await;
    let overrides = Map::from_iter([("zzzzzzzz".to_string(), json!(1))]);
    let rejection = plan_rejection(&ctx, &pagerank, &overrides).await.expect("an undeclared argument must not plan");
    assert!(!rejection.message.contains("Did you mean"), "{}", rejection.message);
    assert!(rejection.message.contains("alpha, tolerance, max_iterations"), "{}", rejection.message);
}

/// An option another function declares is unknown here, including the BFS-only
/// `source_vertices` on a function without it and `source_vertex` on a function
/// that takes no source.
#[tokio::test]
async fn cugraph_validation_reports_undeclared_source_options_as_unknown() {
    let ctx = cugraph_context();
    for (function, option, value) in [
        (CUGRAPH_SSSP_FUNCTION, "source_vertices", json!([1, 2])),
        (CUGRAPH_PAGERANK_FUNCTION, "source_vertex", json!(1)),
    ] {
        let described = describe(&ctx, function).await;
        let overrides = Map::from_iter([(option.to_string(), value)]);
        let (valid, code, _, details) = validate(&ctx, &described, &overrides).await;
        assert!(!valid, "{function} {option}");
        assert_eq!(code.as_deref(), Some(UNKNOWN_OPTION), "{function} {option}");
        assert_eq!(details["argument"], option, "{function} {option}");
    }
}

#[tokio::test]
async fn cugraph_bfs_rejects_retired_output_options_in_sql_and_metadata() {
    let ctx = cugraph_context();
    let bfs = describe(&ctx, CUGRAPH_BFS_FUNCTION).await;
    for (option, value, expected_reason, expected_code) in [
        ("output_mode", json!("raw"), INVALID_VALUE, INVALID_VALUE),
        ("output_mode", json!("normalized"), INVALID_VALUE, INVALID_VALUE),
        ("return_target_info", json!(true), "unknown_argument", UNKNOWN_OPTION),
        ("return_target_info", json!(false), "unknown_argument", UNKNOWN_OPTION),
    ] {
        let overrides = Map::from_iter([(option.to_string(), value.clone())]);
        let rejection = plan_rejection(&ctx, &bfs, &overrides).await.expect("retired BFS option must not plan");
        assert_eq!(rejection.code, ErrorCode::InvalidRequest, "{option} => {value}");
        assert_eq!(rejection.reason.as_deref(), Some(expected_reason), "{option} => {value}");
        assert!(rejection.message.contains(option), "{}", rejection.message);
        let (valid, code, message, _) = validate(&ctx, &bfs, &overrides).await;
        assert!(!valid, "{option} => {value}");
        assert_eq!(code.as_deref(), Some(expected_code), "{option} => {value}");
        assert!(message.contains(option), "{message}");
    }
}

#[tokio::test]
async fn cugraph_bfs_targets_require_path_in_sql_and_metadata() {
    let ctx = cugraph_context();
    register_table(&ctx, "targets", &[("vertex", DataType::Int64)]);
    for mode in [None, Some("vertices"), Some("path")] {
        let option = mode.map(|mode| format!(", output_mode => '{mode}'")).unwrap_or_default();
        let sql = format!(
            "SELECT * FROM cugraph_bfs(edges => (SELECT src, dst FROM edges), source_vertex => 0{option}, \
             target_vertices => (SELECT vertex FROM targets))"
        );
        let planned = ctx.state().create_logical_plan(&sql).await;
        let mut options = json!({"source_vertex": 0});
        if let Some(mode) = mode {
            options["output_mode"] = json!(mode);
        }
        let call = json!({
            "relations": {"edges": {"table": "edges"}, "target_vertices": {"table": "targets"}},
            "options": options,
        });
        let batch =
            collect(&ctx, &format!("SELECT valid, message FROM gpu_validate_call('cugraph_bfs', '{call}')")).await;
        let valid = batch.column(0).as_any().downcast_ref::<BooleanArray>().unwrap().value(0);
        assert_eq!(valid, mode == Some("path"), "{mode:?}");
        if mode == Some("path") {
            planned.expect("path accepts the target relation");
        } else {
            let error = planned.expect_err("vertices rejects targets during planning");
            assert_eq!(error.find_algeon_error().unwrap().code(), ErrorCode::InvalidExecutionPlan);
            assert!(error.to_string().contains("path"), "{error}");
            assert!(text(&batch, "message", 0).unwrap().contains("path"));
        }
    }

    let error = ctx.state().create_logical_plan(
        "SELECT * FROM cugraph_bfs(edges => (SELECT src, dst FROM edges), source_vertex => 0, output_mode => 'path')"
    ).await.expect_err("path requires its target relation");
    assert!(error.to_string().contains("target_vertices"), "{error}");
    let bfs = describe(&ctx, CUGRAPH_BFS_FUNCTION).await;
    let (valid, _, message, _) =
        validate(&ctx, &bfs, &Map::from_iter([("output_mode".to_string(), json!("path"))])).await;
    assert!(!valid);
    assert!(message.contains("target_vertices"), "{message}");
}

#[tokio::test]
async fn cugraph_ecg_sql_rejects_out_of_range_tolerance_and_resolution_during_planning() {
    let ctx = cugraph_context();
    let ecg = describe(&ctx, CUGRAPH_ECG_FUNCTION).await;
    for (option, rejected, accepted) in [("resolution", json!(3), json!(1.0)), ("tolerance", json!(0), json!(1.0))] {
        let overrides = Map::from_iter([(option.to_string(), rejected.clone())]);
        let rejection = plan_rejection(&ctx, &ecg, &overrides)
            .await
            .unwrap_or_else(|| panic!("{option} => {rejected} must not plan"));
        assert_eq!(rejection.code, ErrorCode::InvalidRequest, "{option}");
        assert_eq!(rejection.reason.as_deref(), Some(INVALID_VALUE), "{option}");
        assert_eq!(rejection.argument.as_deref(), Some(option), "{option}");

        let overrides = Map::from_iter([(option.to_string(), accepted.clone())]);
        assert!(
            plan_rejection(&ctx, &ecg, &overrides).await.is_none(),
            "{option} => {accepted} is the native upper bound"
        );
    }
}

/// The committed specs the website renders must equal what
/// `gpu_describe_function` returns, so a descriptor change cannot ship with a
/// stale spec. Refresh them with `website/scripts/capture-gpu-function-specs.sh`.
#[tokio::test]
async fn captured_cugraph_specs_match_the_descriptors() {
    let ctx = cugraph_context();
    let repository = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("adapter manifest must be two levels below the repository root");
    let spec_directory = repository.join("website/gpu-function-specs/cugraph");
    let functions = cugraph_functions(&ctx).await;

    let mut captured_names = fs::read_dir(&spec_directory)
        .unwrap_or_else(|error| panic!("read captured cuGraph specs at {}: {error}", spec_directory.display()))
        .map(|entry| entry.expect("read captured cuGraph spec entry").path())
        .filter(|path| path.extension().and_then(|extension| extension.to_str()) == Some("json"))
        .map(|path| path.file_stem().and_then(|stem| stem.to_str()).expect("UTF-8 spec file name").to_string())
        .collect::<Vec<_>>();
    captured_names.sort();
    assert_eq!(captured_names, functions, "captured specs must cover exactly the registered cuGraph functions");

    for function in &functions {
        let batch = collect(&ctx, &format!("SELECT * FROM {GPU_DESCRIBE_FUNCTION_FUNCTION}('{function}')")).await;
        let captured: Value =
            serde_json::from_str(&fs::read_to_string(spec_directory.join(format!("{function}.json"))).unwrap())
                .unwrap();
        for field in batch.schema().fields() {
            let described = match field.data_type() {
                DataType::Boolean => {
                    json!(
                        batch
                            .column_by_name(field.name())
                            .unwrap()
                            .as_any()
                            .downcast_ref::<BooleanArray>()
                            .unwrap()
                            .value(0)
                    )
                },
                _ => text(&batch, field.name(), 0).map_or(Value::Null, Value::String),
            };
            assert_eq!(
                captured[field.name()],
                described,
                "{function}.{} drifted from its captured spec; run website/scripts/capture-gpu-function-specs.sh",
                field.name()
            );
        }
        assert_eq!(captured.as_object().unwrap().len(), batch.num_columns(), "{function} spec field set drifted");
    }
}

/// One `gpu_validate_call` row reports every option error and the relation
/// schema error together, in Algeon's own words.
#[tokio::test]
async fn cugraph_validation_reports_option_and_schema_problems_in_one_row() {
    let ctx = cugraph_context();
    let call =
        json!({"relations": {"edges": {"table": "candidate_pairs"}}, "options": {"alpha": 2.0, "tolerance": -1.0}})
            .to_string();
    let batch = collect(
        &ctx,
        &format!("SELECT valid, error_code, message, details_json FROM {GPU_VALIDATE_CALL_FUNCTION}('{CUGRAPH_PAGERANK_FUNCTION}', '{call}')"),
    )
    .await;
    assert!(!batch.column(0).as_any().downcast_ref::<BooleanArray>().unwrap().value(0));
    assert_eq!(text(&batch, "error_code", 0).as_deref(), Some(INVALID_VALUE));
    let message = text(&batch, "message", 0).unwrap();
    assert!(!message.contains("External error"), "{message}");
    for problem in ["'alpha'", "'tolerance'", "missing canonical source column 'src'"] {
        assert!(message.contains(problem), "{problem}: {message}");
    }
    assert_eq!(message.matches("; ").count(), 2, "{message}");
    // The details locate the first problem, and list the others the same way.
    let details: Value = serde_json::from_str(&text(&batch, "details_json", 0).unwrap()).unwrap();
    assert_eq!(details["edges"]["resolved"], true, "{details}");
    let others = details["other_problems"].as_array().unwrap();
    let paths = [&details, &others[0], &others[1]].map(|problem| problem["path"].as_str().unwrap());
    assert_eq!((others.len(), paths), (2, ["options.alpha", "options.tolerance", "relations.edges.fields.src"]));
    assert_eq!(
        (&others[0]["error_code"], &others[1]["error_code"]),
        (&json!(INVALID_VALUE), &json!("column_not_found"))
    );
    assert_eq!(others[1]["remedy_code"], "provide_relation_column");
    for problem in others {
        assert!(message.contains(problem["message"].as_str().unwrap()), "{message}: {problem}");
    }
}

/// A request that names the wrong relations reports each role with its place.
#[tokio::test]
async fn validation_locates_every_wrong_relation_role() {
    let ctx = cugraph_context();
    let validate = async |call: Value| {
        let sql = format!(
            "SELECT error_code, message, details_json
             FROM {GPU_VALIDATE_CALL_FUNCTION}('{CUGRAPH_PERSONALIZED_PAGERANK_FUNCTION}', '{call}')"
        );
        let batch = collect(&ctx, &sql).await;
        let details: Value = serde_json::from_str(&text(&batch, "details_json", 0).unwrap()).unwrap();
        (text(&batch, "error_code", 0).unwrap(), text(&batch, "message", 0).unwrap(), details)
    };
    let (code, message, details) =
        validate(json!({"relations": {"edge": {"table": "edges"}, "seeds": {"table": "ppr_seeds"}}, "options": {}}))
            .await;
    assert_eq!(code, "unknown_relation_role");
    assert_eq!(message.matches("; ").count(), 3, "{message}");
    assert_eq!((&details["path"], &details["relation_role"]), (&json!("relations.edge"), &json!("edge")));
    let others = details["other_problems"].as_array().unwrap().iter();
    assert_eq!(
        others.map(|problem| (&problem["error_code"], &problem["path"])).collect::<Vec<_>>(),
        [
            (&json!("unknown_relation_role"), &json!("relations.seeds")),
            (&json!("missing_relation"), &json!("relations.edges")),
            (&json!("missing_relation"), &json!("relations.personalization")),
        ]
    );

    let (code, _, details) =
        validate(json!({"relations": {"edges": {"table": "edges; DROP TABLE edges"}}, "options": {}})).await;
    assert_eq!(code, "invalid_table_reference");
    assert_eq!(details, json!({"path": "relations.edges", "relation_role": "edges"}));
}

#[tokio::test]
async fn cugraph_vertex_dtype_rejection_lists_the_supported_vertex_types() {
    let ctx = cugraph_context();
    register_table(&ctx, "float_edges", &[("src", DataType::Float64), ("dst", DataType::Float64)]);
    let error = ctx
        .state()
        .create_logical_plan("SELECT * FROM cugraph_pagerank(edges => (SELECT src, dst FROM float_edges))")
        .await
        .unwrap_err();
    let typed = error.find_algeon_error().expect("typed vertex dtype rejection");
    assert_eq!(typed.code(), ErrorCode::UnsupportedType);
    assert_eq!(
        typed.message(),
        "cugraph_pagerank edges column 'src' must have type Int32, Int64, Utf8, LargeUtf8 or Utf8View; \
         a cast to an accepted type can change its values"
    );
}

/// Tables with each integer vertex type, and edges whose endpoints mix them.
fn integer_vertex_context() -> SessionContext {
    let ctx = cugraph_context();
    let (narrow, wide) = (DataType::Int32, DataType::Int64);
    for (name, src, dst, id) in [
        ("edges_i32", &narrow, &narrow, &narrow),
        ("edges_i64", &wide, &wide, &wide),
        ("edges_i32_i64", &narrow, &wide, &narrow),
        ("edges_i64_i32", &wide, &narrow, &narrow),
        ("edges_wide_id", &narrow, &narrow, &wide),
    ] {
        let columns =
            [("src", src.clone()), ("dst", dst.clone()), ("weight", DataType::Float64), ("edge_id", id.clone())];
        register_table(&ctx, name, &columns);
    }
    for (suffix, vertex) in [("i32", &narrow), ("i64", &wide), ("text", &DataType::Utf8)] {
        let columns = [
            ("vertex", vertex.clone()),
            ("value", DataType::Float64),
            ("mass", DataType::Float32),
            ("x", DataType::Float32),
            ("y", DataType::Float32),
        ];
        register_table(&ctx, &format!("vertices_{suffix}"), &columns);
    }
    ctx
}

/// Types of the vertex columns in a result schema.
fn vertex_types(schema: &DFSchema) -> Vec<&DataType> {
    let vertices = ["vertex", "predecessor", "src", "dst", "first", "second"];
    schema
        .fields()
        .iter()
        .filter(|field| vertices.contains(&field.name().as_str()))
        .map(|field| field.data_type())
        .collect()
}

#[tokio::test]
async fn cugraph_reads_mixed_integer_vertex_ids_as_int64() {
    let ctx = integer_vertex_context();
    // The last value counts the columns that the call casts.
    for (call, casts) in [
        ("cugraph_pagerank(edges => (SELECT src, dst FROM edges_i32_i64))", 1),
        ("cugraph_pagerank(edges => (SELECT src, dst FROM edges_i64_i32))", 1),
        // The native graph of this function has Int32 vertices, so its Int64
        // vertices go through a codebook.
        ("cugraph_minimum_spanning_tree(edges => (SELECT src, dst, weight FROM edges_i32_i64))", 1),
        ("cugraph_sssp(edges => (SELECT src, dst, weight FROM edges_i32_i64), source_vertex => 1)", 1),
        ("cugraph_bfs(edges => (SELECT src, dst FROM edges_i64_i32), source_vertices => [1, 5000000000])", 1),
        (
            "cugraph_personalized_pagerank(edges => (SELECT src, dst FROM edges_i32),
             personalization => (SELECT vertex, value FROM vertices_i64))",
            2,
        ),
        (
            "cugraph_personalized_pagerank(edges => (SELECT src, dst FROM edges_i64),
             personalization => (SELECT vertex, value FROM vertices_i32))",
            1,
        ),
        (
            "cugraph_bfs(edges => (SELECT src, dst, edge_id FROM edges_i32),
             sources => (SELECT vertex FROM vertices_i32),
             target_vertices => (SELECT vertex FROM vertices_i32),
             include_vertices => (SELECT vertex FROM vertices_i64),
             include_edge_ids => (SELECT edge_id FROM edges_i32),
             include_edges => (SELECT src, dst, edge_id FROM edges_i32), output_mode => 'path')",
            9,
        ),
        (
            "cugraph_bfs(edges => (SELECT src, dst, edge_id FROM edges_i32_i64), source_vertex => 1,
             exclude_vertices => (SELECT vertex FROM vertices_i32),
             include_edges => (SELECT src, dst, edge_id FROM edges_i64))",
            3,
        ),
        (
            "cugraph_jaccard(edges => (SELECT src, dst FROM edges_i32),
             vertex_pairs => (SELECT src AS first, dst AS second FROM edges_i64_i32))",
            3,
        ),
        (
            "cugraph_force_atlas2(edges => (SELECT src, dst FROM edges_i32),
             vertex_attributes => (SELECT vertex, mass FROM vertices_i32),
             initial_positions => (SELECT vertex, x, y FROM vertices_i64))",
            3,
        ),
        // An edge ID has the vertex type, so a wide one widens the vertices.
        ("cugraph_pagerank(edges => (SELECT src, dst, edge_id FROM edges_wide_id))", 2),
        (
            "cugraph_bfs(edges => (SELECT src, dst, edge_id FROM edges_i32), source_vertex => 1,
             include_edge_ids => (SELECT edge_id FROM edges_wide_id))",
            3,
        ),
    ] {
        let plan = ctx.state().create_logical_plan(&format!("SELECT * FROM {call}")).await.expect(call);
        let types = vertex_types(plan.schema());
        assert!(!types.is_empty() && types.iter().all(|data_type| **data_type == DataType::Int64), "{call}: {types:?}");
        let display = plan.display_indent().to_string();
        assert_eq!(display.matches("CAST(").count(), casts, "{call}: {display}");
        ctx.state().create_physical_plan(&plan).await.expect(call);
    }
}

#[tokio::test]
async fn cugraph_keeps_one_integer_vertex_type_without_a_cast() {
    let ctx = integer_vertex_context();
    for (suffix, vertex) in [("i32", DataType::Int32), ("i64", DataType::Int64)] {
        let sql = format!(
            "SELECT * FROM cugraph_bfs(edges => (SELECT src, dst, edge_id FROM edges_{suffix}), source_vertex => 1,
             include_vertices => (SELECT vertex FROM vertices_{suffix}))"
        );
        let plan = ctx.state().create_logical_plan(&sql).await.unwrap();
        assert_eq!(vertex_types(plan.schema()), [&vertex, &vertex]);
        assert!(!plan.display_indent().to_string().contains("CAST("), "{}", plan.display_indent());
    }
}

/// The edge sort keys that choose the last duplicate still name the columns of
/// the widened relation.
#[tokio::test]
async fn cugraph_widening_keeps_the_declared_edge_order() {
    let ctx = integer_vertex_context();
    for edges in [
        "SELECT src, dst, weight FROM edges_i32_i64 ORDER BY src DESC, weight",
        "SELECT e.src, e.dst, e.weight FROM edges_i32_i64 AS e ORDER BY 1 DESC, 3",
    ] {
        for rule in ["'last'", "$1"] {
            let sql = format!(
                "SELECT * FROM cugraph_sssp(edges => ({edges}), source_vertex => 1, duplicate_edges => {rule})"
            );
            let mut plan = ctx.state().create_logical_plan(&sql).await.unwrap();
            if rule == "$1" {
                plan = plan.with_param_values(vec![ScalarValue::from("last")]).unwrap();
            }
            let display = plan.display_indent().to_string();
            assert!(display.contains("input_order[edges]=[") && display.contains(".src DESC"), "{display}");
            ctx.state().create_physical_plan(&plan).await.unwrap_or_else(|error| panic!("{sql}: {error}"));
        }
    }
}

#[tokio::test]
async fn cugraph_parameters_take_the_widened_vertex_type() {
    let ctx = integer_vertex_context();
    let sql = "SELECT * FROM cugraph_bfs(edges => (SELECT src, dst FROM edges_i32 WHERE weight > $2),
               source_vertices => $1, include_vertices => (SELECT vertex FROM vertices_i64))";
    let plan = ctx.state().create_logical_plan(sql).await.unwrap();
    assert_eq!(vertex_types(plan.schema()), [&DataType::Int64, &DataType::Int64]);
    assert_eq!(plan.get_parameter_types().unwrap()["$1"], Some(DataType::new_list(DataType::Int64, true)));

    let sources = ScalarValue::List(ScalarValue::new_list_nullable(
        &[ScalarValue::from(1_i64), ScalarValue::from(5_000_000_000_i64)],
        &DataType::Int64,
    ));
    let bound = plan.with_param_values(vec![sources, ScalarValue::from(0.5)]).unwrap();
    assert_eq!(vertex_types(bound.schema()), [&DataType::Int64, &DataType::Int64]);
    ctx.state().create_physical_plan(&bound).await.unwrap();
}

const EXACT_INTEGERS: [DataType; 6] =
    [DataType::Int8, DataType::Int16, DataType::Int32, DataType::UInt8, DataType::UInt16, DataType::UInt32];

/// Calls that read a weight or value column named by the placeholder, which
/// the first item says how to select.
const VALUE_COLUMN_CALLS: [(&str, &str); 4] = [
    ("weight", "cugraph_sssp(edges => ({}), source_vertex => 1)"),
    ("weight", "cugraph_minimum_spanning_tree(edges => ({}))"),
    // This function ignores the weight and still checks its type.
    ("weight", "cugraph_core_number(edges => ({}))"),
    ("value", "cugraph_personalized_pagerank(edges => (SELECT src, dst FROM edges_i32), personalization => ({}))"),
];

/// The call with its weight or value column computed by `expression` in the
/// relation `from`.
fn value_column_call(column: &str, call: &str, expression: &str, from: &str) -> String {
    let ids =
        if column == "weight" { "CAST(1 AS INT) AS src, CAST(2 AS INT) AS dst" } else { "CAST(1 AS INT) AS vertex" };
    call.replace("{}", &format!("SELECT {ids}, {expression} AS {column}{from}"))
}

#[tokio::test]
async fn cugraph_reads_narrow_integer_weights_and_values_as_double() {
    let ctx = integer_vertex_context();
    let floats = [DataType::Float32, DataType::Float64];
    for data_type in EXACT_INTEGERS.iter().chain(&floats) {
        ctx.deregister_table("numbers").unwrap();
        register_table(&ctx, "numbers", &[("n", data_type.clone())]);
        for (column, call) in VALUE_COLUMN_CALLS {
            let call = value_column_call(column, call, "n", " FROM numbers");
            let plan = ctx.state().create_logical_plan(&format!("SELECT * FROM {call}")).await.expect(&call);
            let casts = plan.display_indent().to_string().matches("AS Float64)").count();
            assert_eq!(casts, usize::from(!floats.contains(data_type)), "{call} with {data_type}");
            ctx.state().create_physical_plan(&plan).await.expect(&call);
        }
    }
}

/// `Float64` has 53 significant bits, so the check reads the integer and not
/// the result of a cast to `Float64` and back, which can return its input.
#[tokio::test]
async fn cugraph_reads_a_wide_integer_literal_only_when_double_represents_it() {
    let ctx = integer_vertex_context();
    register_table(&ctx, "wide", &[("n", DataType::Int64)]);
    for view in ["one AS SELECT 1 AS n", "ones AS SELECT 1 AS n UNION ALL SELECT 2"] {
        ctx.sql(&format!("CREATE VIEW {view}")).await.unwrap().collect().await.unwrap();
    }
    for (expression, from, accepted) in [
        ("1", "", true),
        ("0", "", true),
        ("9007199254740992", "", true),
        ("-9007199254740992", "", true),
        ("9007199254740993", "", false),
        ("-9007199254740993", "", false),
        ("9007199254740994", "", true),
        ("9223372036854775807", "", false),
        ("-9223372036854775808", "", true),
        ("18446744073709551615", "", false),
        ("18446744073709549568", "", true),
        // The literal is found through projections and aliases.
        ("n", " FROM (SELECT m AS n FROM (SELECT 7 AS m) AS a) AS b WHERE n > 0", true),
        ("n", " FROM (VALUES (1), (2)) AS v (n)", true),
        ("n", " FROM (VALUES (1), (9007199254740993)) AS v (n)", false),
        // Every branch of a union must hold such literals.
        ("n", " FROM (SELECT 1 AS n UNION ALL SELECT 2) AS u", true),
        ("n", " FROM (SELECT 1 AS n UNION SELECT 2 UNION SELECT 3) AS u", true),
        ("n", " FROM (SELECT DISTINCT n FROM (VALUES (1), (2)) AS v (n) ORDER BY n LIMIT 1) AS u", true),
        ("n", " FROM (SELECT 1 AS n UNION ALL SELECT 9007199254740993) AS u", false),
        ("n", " FROM (SELECT 1 AS n UNION ALL SELECT n FROM wide) AS u", false),
        ("n", " FROM (SELECT 1 AS n UNION SELECT n FROM one) AS u", false),
        ("n", " FROM (SELECT 1 AS n UNION ALL SELECT COUNT(*) FROM wide) AS u", false),
        ("n", " FROM (SELECT 1 AS n) AS a CROSS JOIN (SELECT 2 AS m) AS b", false),
        ("n", " FROM (SELECT unnest([1, 2]) AS n) AS u", false),
        ("n", " FROM (SELECT 1 AS n GROUP BY 1) AS u", false),
        ("MAX(n)", " FROM (VALUES (1), (2)) AS v (n)", false),
        // These columns are judged by their type.
        ("n", " FROM wide", false),
        ("n", " FROM ones", false),
        ("n", " FROM one", false),
        ("n", " FROM one AS renamed", false),
        ("COUNT(*)", " FROM wide", false),
        ("CAST(1 AS BIGINT)", "", false),
        ("$1", "", false),
        ("CAST($1 AS BIGINT)", "", false),
        ("CAST(1 AS DECIMAL(10, 2))", "", false),
    ] {
        for (column, call) in VALUE_COLUMN_CALLS {
            // This function accepts no negative weight.
            let accepted = accepted && !(expression.starts_with('-') && call.starts_with("cugraph_sssp"));
            let call = value_column_call(column, call, expression, from);
            let planned = ctx.state().create_logical_plan(&format!("SELECT * FROM {call}")).await;
            assert_eq!(planned.is_ok(), accepted, "{call}: {:?}", planned.err());
            if let Ok(plan) = planned {
                assert!(plan.display_indent().to_string().contains("AS Float64)"), "{}", plan.display_indent());
            }
        }
    }

    let with = "WITH seeds AS (SELECT CAST(1 AS INT) AS vertex, 1 AS value)
         SELECT * FROM cugraph_personalized_pagerank(edges => (SELECT src, dst FROM edges_i32),
             personalization => (SELECT vertex, value FROM seeds), alpha => $1)";
    let plan = ctx.state().create_logical_plan(with).await.unwrap();
    let bound = plan.clone().with_param_values(vec![ScalarValue::from(0.5)]).unwrap();
    assert_eq!(plan.schema(), bound.schema());
    ctx.state().create_physical_plan(&bound).await.unwrap();
}

/// Planning rejects weights that are all negative or NaN constants, for every
/// function whose algorithm needs weights of zero or greater. It leaves other
/// weights to the check at execution.
#[tokio::test]
async fn cugraph_rejects_constant_weights_below_zero_during_planning() {
    let ctx = integer_vertex_context();
    register_table(&ctx, "numbers", &[("n", DataType::Float64)]);
    let restricted = [
        "cugraph_pagerank(edges => ({}))",
        "cugraph_personalized_pagerank(edges => ({}), personalization => (SELECT vertex, value FROM vertices_i32))",
        "cugraph_sssp(edges => ({}), source_vertex => 1)",
        "cugraph_force_atlas2(edges => ({}))",
        "cugraph_jaccard(edges => ({}), vertex_pairs => (SELECT src AS first, dst AS second FROM edges_i32))",
        "cugraph_sorensen(edges => ({}), vertex_pairs => (SELECT src AS first, dst AS second FROM edges_i32))",
        "cugraph_overlap(edges => ({}), vertex_pairs => (SELECT src AS first, dst AS second FROM edges_i32))",
        "cugraph_cosine(edges => ({}), vertex_pairs => (SELECT src AS first, dst AS second FROM edges_i32))",
    ];
    // This function orders the weights, so their sign does not matter.
    let unrestricted = ["cugraph_minimum_spanning_tree(edges => ({}))"];
    for (expression, from, below_zero) in [
        ("-1", "", true),
        ("-1.5", "", true),
        ("CAST(-1 AS DOUBLE)", "", true),
        ("CAST('NaN' AS DOUBLE)", "", true),
        ("n", " FROM (VALUES (-1), (-2)) AS v (n)", true),
        ("n", " FROM (SELECT -1 AS n UNION ALL SELECT -2) AS u", true),
        ("0", "", false),
        ("-0.0", "", false),
        ("n", " FROM (VALUES (-1), (1)) AS v (n)", false),
        ("n", " FROM numbers", false),
    ] {
        for (template, restricted) in
            restricted.iter().map(|call| (call, true)).chain(unrestricted.iter().map(|call| (call, false)))
        {
            let call = value_column_call("weight", template, expression, from);
            let planned = ctx.state().create_logical_plan(&format!("SELECT * FROM {call}")).await;
            if !(below_zero && restricted) {
                planned.expect(&call);
                continue;
            }
            let failure = QueryFailure::from(planned.expect_err(&call));
            let function = call.split('(').next().unwrap();
            assert_eq!(
                failure.client_message(),
                format!(
                    "{function}: the edges relation has a negative or NaN weight, and the function accepts only \
                     weights of zero or greater (field 'weight')"
                )
            );
            let typed = failure.algeon_error().expect("typed rejection");
            assert_eq!(typed.code(), ErrorCode::GraphInputInvalid, "{call}");
            for (fact, value) in [("reason", "weight_out_of_range"), ("relation_role", "edges")] {
                assert_eq!(typed.fact_value(fact), Some(value), "{call}");
            }
            assert_eq!(typed.client_detail(), Some(&ClientDetail::Field { name: "weight".into() }), "{call}");
        }
    }
}

/// The catalog lists an edge ID type exactly when SQL planning and
/// `gpu_validate_call` accept it beside integer vertices, for every function.
#[tokio::test]
async fn cugraph_edge_id_types_agree_with_the_catalog() {
    let ctx = cugraph_context();
    let candidates = [
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Float64,
        DataType::Utf8,
    ];
    for data_type in &candidates {
        register_table(
            &ctx,
            &format!("edges_{data_type}").to_lowercase(),
            &[
                ("src", DataType::Int32),
                ("dst", DataType::Int32),
                ("weight", DataType::Float64),
                ("edge_id", data_type.clone()),
            ],
        );
    }
    for function in cugraph_functions(&ctx).await {
        let mut described = describe(&ctx, &function).await;
        let sql = format!("SELECT relation_roles_json FROM {GPU_DESCRIBE_FUNCTION_FUNCTION}('{function}')");
        let roles: Value =
            serde_json::from_str(&text(&collect(&ctx, &sql).await, "relation_roles_json", 0).unwrap()).unwrap();
        let named = |items: &Value, name: &str| {
            items.as_array().unwrap().iter().find(|item| item["name"] == name).cloned().expect(name)
        };
        let advertised = named(&named(&roles, "edges")["fields"], "edge_id")["data_types"].clone();
        let mut planned = Vec::new();
        let mut validated = Vec::new();
        for data_type in &candidates {
            described.relations.insert("edges".into(), format!("edges_{data_type}").to_lowercase());
            if plan_rejection(&ctx, &described, &Map::new()).await.is_none() {
                planned.push(data_type.to_string());
            }
            if validate(&ctx, &described, &Map::new()).await.0 {
                validated.push(data_type.to_string());
            }
        }
        assert_eq!((json!(planned), json!(validated)), (advertised.clone(), advertised), "{function}");
    }
}

/// A rejected column travels as typed facts: a caller reads the relation, the
/// field and both types without parsing the message.
#[tokio::test]
async fn cugraph_rejects_a_column_type_with_typed_facts() {
    let ctx = integer_vertex_context();
    register_table(&ctx, "edges_i8", &[("src", DataType::Int8), ("dst", DataType::Int64)]);
    register_table(&ctx, "edges_text", &[("src", DataType::Utf8), ("dst", DataType::Int32)]);
    register_table(
        &ctx,
        "edges_all_text",
        &[("src", DataType::Utf8), ("dst", DataType::Utf8), ("edge_id", DataType::Int64)],
    );
    let integers = [DataType::Int32, DataType::Int64];
    let strings = [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View];
    let vertices = [integers.as_slice(), &strings].concat();
    let values = vec![DataType::Float32, DataType::Float64];
    let (mismatch, vertex, edge_id, weight, value) = (
        "vertex_dtype_mismatch",
        "unsupported_vertex_dtype",
        "unsupported_edge_id_dtype",
        "unsupported_weight_dtype",
        "unsupported_value_dtype",
    );
    let mapped = "edge_id_with_mapped_vertices";
    for (call, role, field, actual, expected, lossy, reason) in [
        (
            "cugraph_pagerank(edges => (SELECT src, dst FROM edges_text))",
            "edges",
            "dst",
            DataType::Int32,
            strings.to_vec(),
            Some(false),
            mismatch,
        ),
        (
            "cugraph_bfs(edges => (SELECT src, dst FROM edges_i32), source_vertex => 'a')",
            "edges",
            "src",
            DataType::Int32,
            strings.to_vec(),
            Some(false),
            mismatch,
        ),
        (
            "cugraph_bfs(edges => (SELECT src, dst FROM edges_i32_i64),
             sources => (SELECT vertex FROM vertices_text))",
            "sources",
            "vertex",
            DataType::Utf8,
            integers.to_vec(),
            None,
            mismatch,
        ),
        (
            "cugraph_personalized_pagerank(edges => (SELECT src, dst FROM edges_i32),
             personalization => (SELECT 'a' AS vertex, 1 AS value))",
            "personalization",
            "vertex",
            DataType::Utf8,
            integers.to_vec(),
            None,
            mismatch,
        ),
        // No call accepts this type for a vertex, also in a side relation.
        (
            "cugraph_bfs(edges => (SELECT src, dst FROM edges_i32),
             sources => (SELECT CAST(vertex AS DOUBLE) AS vertex FROM vertices_i32))",
            "sources",
            "vertex",
            DataType::Float64,
            integers.to_vec(),
            Some(true),
            vertex,
        ),
        (
            "cugraph_personalized_pagerank(edges => (SELECT src, dst FROM edges_i32),
             personalization => (SELECT CAST(vertex AS DECIMAL(12, 2)) AS vertex, value FROM vertices_i32))",
            "personalization",
            "vertex",
            DataType::Decimal128(12, 2),
            integers.to_vec(),
            Some(true),
            vertex,
        ),
        // The endpoint that is no integer is reported with the types the caller
        // wrote, so the other columns are not widened first.
        (
            "cugraph_pagerank(edges => (SELECT src, dst FROM edges_i8))",
            "edges",
            "src",
            DataType::Int8,
            vertices,
            Some(false),
            vertex,
        ),
        (
            "cugraph_bfs(edges => (SELECT src, dst, weight AS edge_id FROM edges_i32), source_vertex => 1)",
            "edges",
            "edge_id",
            DataType::Float64,
            integers.to_vec(),
            Some(true),
            edge_id,
        ),
        // Int64 holds every UInt32, and Int32 does not.
        (
            "cugraph_pagerank(edges => (SELECT src, CAST(dst AS INT UNSIGNED) AS dst FROM edges_i32))",
            "edges",
            "dst",
            DataType::UInt32,
            [integers.as_slice(), &strings].concat(),
            Some(true),
            vertex,
        ),
        // Int64 vertices of this function go through a codebook without edge
        // IDs, so a wide edge ID cannot widen the vertices.
        (
            "cugraph_minimum_spanning_tree(edges => (SELECT src, dst, weight, edge_id FROM edges_wide_id))",
            "edges",
            "edge_id",
            DataType::Int64,
            vec![DataType::Int32],
            Some(true),
            edge_id,
        ),
        (
            "cugraph_minimum_spanning_tree(edges => (SELECT src, dst, weight, edge_id FROM edges_i64))",
            "edges",
            "edge_id",
            DataType::Int64,
            vec![],
            None,
            mapped,
        ),
        (
            "cugraph_pagerank(edges => (SELECT src, dst, edge_id FROM edges_all_text))",
            "edges",
            "edge_id",
            DataType::Int64,
            vec![],
            None,
            mapped,
        ),
        (
            "cugraph_sssp(edges => (SELECT src, dst, COUNT(*) AS weight FROM edges_i32 GROUP BY src, dst),
             source_vertex => 1)",
            "edges",
            "weight",
            DataType::Int64,
            values.clone(),
            Some(true),
            weight,
        ),
        (
            "cugraph_personalized_pagerank(edges => (SELECT src, dst FROM edges_i32),
             personalization => (SELECT vertex, CAST(value AS DECIMAL(10, 2)) AS value FROM vertices_i32))",
            "personalization",
            "value",
            DataType::Decimal128(10, 2),
            values.clone(),
            Some(true),
            value,
        ),
        // DOUBLE holds every integer of ten digits. FLOAT rounds 16777217.
        (
            "cugraph_sssp(edges => (SELECT src, dst, CAST(16777217 AS DECIMAL(10, 0)) AS weight FROM edges_i32),
             source_vertex => 1)",
            "edges",
            "weight",
            DataType::Decimal128(10, 0),
            values.clone(),
            Some(true),
            weight,
        ),
        // Both types hold every integer of seven digits.
        (
            "cugraph_personalized_pagerank(edges => (SELECT src, dst FROM edges_i32),
             personalization => (SELECT vertex, CAST(value AS DECIMAL(7, 0)) AS value FROM vertices_i32))",
            "personalization",
            "value",
            DataType::Decimal128(7, 0),
            values.clone(),
            Some(false),
            value,
        ),
        // A cast of text can fail, which is no answer to the question.
        (
            "cugraph_sssp(edges => (SELECT src, dst, 'x' AS weight FROM edges_i32), source_vertex => 1)",
            "edges",
            "weight",
            DataType::Utf8,
            values,
            None,
            weight,
        ),
        (
            "cugraph_force_atlas2(edges => (SELECT src, dst FROM edges_i32),
             vertex_attributes => (SELECT vertex, value AS mass FROM vertices_i32))",
            "vertex_attributes",
            "mass",
            DataType::Float64,
            vec![DataType::Float32],
            Some(true),
            value,
        ),
    ] {
        let error = ctx.state().create_logical_plan(&format!("SELECT * FROM {call}")).await.expect_err(call);
        let failure = QueryFailure::from(error);
        let client = failure.client_message();
        for named in [format!("{role} column '{field}'"), format!("has Arrow type `{actual}`")] {
            assert!(client.contains(&named), "{call}: {client}");
        }
        let typed = failure.algeon_error().expect("typed rejection");
        let code =
            if expected.is_empty() { ErrorCode::RequiredGpuOperationUnsupported } else { ErrorCode::UnsupportedType };
        assert_eq!((typed.code(), typed.fact_value("reason")), (code, Some(reason)), "{call}");
        let function_name = call.split('(').next().unwrap();
        let Some(ClientDetail::RelationField {
            function_name: rejecting_function,
            relation_role,
            field: rejected_field,
            actual_type,
            expected_types,
            precision_loss_possible,
        }) = typed.client_detail()
        else {
            panic!("{call}: {typed:?}")
        };
        assert_eq!((*rejecting_function, *relation_role, rejected_field.as_str()), (function_name, role, field));
        assert_eq!((actual_type, expected_types, precision_loss_possible), (&actual, &expected, &lossy), "{call}");
        assert_eq!(typed.message().contains("can change its values"), lossy == Some(true), "{call}");
    }
}

/// `gpu_validate_call` applies the conversions of SQL planning to the
/// registered relation, and locates a rejected field.
#[tokio::test]
async fn cugraph_validation_applies_the_type_rules_of_sql_planning() {
    let ctx = integer_vertex_context();
    let columns = |weight: DataType, edge_id: DataType| {
        [("src", DataType::Int32), ("dst", DataType::Int32), ("weight", weight), ("edge_id", edge_id)]
    };
    register_table(&ctx, "narrow_weight", &columns(DataType::Int16, DataType::Int32));
    register_table(&ctx, "wide_weight", &columns(DataType::Int64, DataType::Int32));
    register_table(&ctx, "text_weight", &columns(DataType::Utf8, DataType::Int32));
    register_table(
        &ctx,
        "text_vertices",
        &[("src", DataType::Utf8), ("dst", DataType::Utf8), ("edge_id", DataType::Int64)],
    );
    // No edge ID is accepted beside text vertices, so no type is listed.
    let call = json!({"relations": {"edges": {"table": "text_vertices"}}, "options": {"source_vertex": "a"}});
    let batch =
        collect(&ctx, &format!("SELECT details_json FROM {GPU_VALIDATE_CALL_FUNCTION}('cugraph_bfs', '{call}')")).await;
    let details: Value = serde_json::from_str(&text(&batch, "details_json", 0).unwrap()).unwrap();
    assert_eq!((&details["field"], &details["actual_type"]), (&json!("edge_id"), &json!("Int64")), "{details}");
    assert!(details.get("expected_types").is_none(), "{details}");
    ctx.sql("CREATE VIEW literal_weight AS SELECT src, dst, 1 AS weight FROM edges_i32")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    for (table, vertex_type) in [
        ("narrow_weight", Some("Int32")),
        ("edges_wide_id", Some("Int64")),
        ("wide_weight", None),
        ("text_weight", None),
        ("literal_weight", None),
    ] {
        let sql = format!("SELECT * FROM cugraph_sssp(edges => (SELECT * FROM {table}), source_vertex => 1)");
        let planned = ctx.state().create_logical_plan(&sql).await;
        assert_eq!(planned.is_ok(), vertex_type.is_some(), "{table}");
        let call = json!({"relations": {"edges": {"table": table}}, "options": {"source_vertex": 1}});
        let batch =
            collect(&ctx, &format!("SELECT * FROM {GPU_VALIDATE_CALL_FUNCTION}('cugraph_sssp', '{call}')")).await;
        assert_eq!(text(&batch, "error_code", 0).is_none(), vertex_type.is_some(), "{table}");
        if let Some(vertex_type) = vertex_type {
            let schema: Value = serde_json::from_str(&text(&batch, "output_schema_json", 0).unwrap()).unwrap();
            assert_eq!(schema["fields"][0]["data_type"], vertex_type, "{table}");
            let plan = planned.unwrap();
            assert_eq!(plan.schema().field(0).data_type().to_string(), vertex_type, "{table}");
        } else {
            let details: Value = serde_json::from_str(&text(&batch, "details_json", 0).unwrap()).unwrap();
            assert_eq!(details["path"], "relations.edges.fields.weight");
            assert_eq!(details["field"], "weight");
            assert_eq!(details["expected_types"], json!(["Float32", "Float64"]));
            if table == "text_weight" {
                // Whether a cast changes a value has no answer, and no cast
                // makes text a weight in every query.
                for unknown in ["precision_loss_possible", "remedy_code", "remedy_kind", "remedy"] {
                    assert!(details.get(unknown).is_none(), "{details}");
                }
                continue;
            }
            assert_eq!(details["actual_type"], "Int64");
            assert_eq!(details["precision_loss_possible"], true);
            assert_eq!(details["remedy_code"], "cast_to_double");
            assert_eq!(details["remedy_kind"], "user_action");
            assert_eq!(details["remedy"], "Cast the input column to DOUBLE if precision loss is acceptable.");
        }
    }
}
