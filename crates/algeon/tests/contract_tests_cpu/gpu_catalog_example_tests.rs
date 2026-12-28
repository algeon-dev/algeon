//! The catalog examples of every GPU function, checked against tables that hold
//! only the columns the examples name.

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use algeon::{
    QueryFailure,
    cugraph_sql::CugraphSqlConfig,
    cuml_sql::{CUML_RANDOM_FOREST_REGRESSOR_FUNCTION, CumlModelStoreConfig, CumlSqlConfig},
    session::AlgeonSessionStateBuilderExt,
};
use arrow::{
    array::{BooleanArray, RecordBatch, StringArray},
    datatypes::{DataType, Field, Schema},
};
use datafusion::{datasource::MemTable, execution::SessionStateBuilder, prelude::SessionContext};
use serde_json::Value;

/// A session with the tables the examples of `function` read. Regression
/// labels are Float32 and class labels are Int32.
fn example_context(function: &str, models: &Path) -> SessionContext {
    let model_store = Some(CumlModelStoreConfig::new(models));
    let state = SessionStateBuilder::new_with_default_features()
        .try_with_cugraph_sql(CugraphSqlConfig::default())
        .unwrap()
        .try_with_cuml_sql(CumlSqlConfig { model_store })
        .unwrap()
        .try_with_cuvs_sql()
        .unwrap()
        .build();
    let ctx = SessionContext::new_with_state(state);
    let label = if function == CUML_RANDOM_FOREST_REGRESSOR_FUNCTION { DataType::Float32 } else { DataType::Int32 };
    let vertex = |name| (name, DataType::Int64);
    let feature = |name| (name, DataType::Float32);
    let vectors = vec![vertex("id"), feature("d0"), feature("d1")];
    let mut tables = vec![
        ("target_edges", vec![vertex("src"), vertex("dst"), ("weight", DataType::Float64)]),
        ("ppr_seeds", vec![vertex("vertex"), ("value", DataType::Float64)]),
        ("candidate_pairs", vec![vertex("first"), vertex("second")]),
        ("bfs_sources", vec![vertex("vertex")]),
        ("targets", vec![vertex("vertex")]),
        ("t", vec![vertex("id"), feature("d0"), feature("d1"), feature("d2"), feature("d3")]),
        ("train", vec![vertex("id"), feature("d0"), ("label", label)]),
        ("test", vec![vertex("id"), feature("d0")]),
    ];
    for name in ["dataset_vectors", "query_vectors", "input_vectors", "x_vectors", "y_vectors"] {
        tables.push((name, vectors.clone()));
    }
    for (name, columns) in tables {
        let fields = columns.into_iter().map(|(column, data_type)| Field::new(column, data_type, false));
        let schema = Arc::new(Schema::new(fields.collect::<Vec<_>>()));
        let batch = RecordBatch::new_empty(Arc::clone(&schema));
        ctx.register_table(name, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap())).unwrap();
    }
    ctx
}

async fn strings(ctx: &SessionContext, sql: &str) -> Vec<Vec<String>> {
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    batches
        .iter()
        .flat_map(|batch| (0..batch.num_rows()).map(move |row| (batch, row)))
        .map(|(batch, row)| {
            let columns = batch.columns().iter();
            columns
                .map(|column| column.as_any().downcast_ref::<StringArray>().unwrap().value(row).to_string())
                .collect()
        })
        .collect()
}

#[tokio::test]
async fn every_catalog_example_validates_and_plans() {
    let models = tempfile::tempdir().unwrap();
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../components/cuml/algeon-cuml/tests/fixtures/forest");
    fs::copy(fixtures.join("xgb_binary_logistic.json"), models.path().join("scorer.json")).unwrap();
    let functions = strings(
        &example_context("", models.path()),
        "SELECT provider, function_name FROM gpu_list_functions() ORDER BY function_name",
    )
    .await;

    let mut checked = BTreeMap::<String, usize>::new();
    for row in functions {
        let [provider, function] = row.try_into().unwrap();
        let ctx = example_context(&function, models.path());
        let described = strings(&ctx, &format!("SELECT examples_json FROM gpu_describe_function('{function}')")).await;
        let examples = serde_json::from_str::<Vec<Value>>(&described[0][0]).unwrap();
        assert!(!examples.is_empty(), "{function}");
        for example in examples {
            let (call, sql) = if provider == "cugraph" {
                (&example["call_json"], &example["execution_sql"])
            } else {
                (&example["validation"]["call"], &example["quickstart"]["sql"])
            };
            let validation = format!(
                "SELECT valid, message FROM gpu_validate_call('{function}', '{}')",
                call.to_string().replace('\'', "''")
            );
            let batches = ctx.sql(&validation).await.unwrap().collect().await.unwrap();
            let valid = batches[0].column(0).as_any().downcast_ref::<BooleanArray>().unwrap().value(0);
            let message = batches[0].column(1).as_any().downcast_ref::<StringArray>().unwrap().value(0);
            assert!(valid, "{function} {call}: {message}");
            let sql = sql.as_str().unwrap();
            ctx.state().create_logical_plan(sql).await.unwrap_or_else(|error| panic!("{sql}: {error}"));
        }
        *checked.entry(provider).or_default() += 1;
    }
    assert_eq!(checked.keys().collect::<Vec<_>>(), ["cugraph", "cuml", "cuvs"]);
}

/// A call without an alias is qualified by its function name, as a table is by
/// its own name. An alias replaces that qualifier.
#[tokio::test]
async fn function_name_qualifies_the_columns_of_a_call_without_an_alias() {
    let models = tempfile::tempdir().unwrap();
    let ctx = example_context("", models.path());
    let plan = async |sql: &str| ctx.state().create_logical_plan(sql).await;
    let pagerank = "cugraph_pagerank(edges => (SELECT src, dst FROM target_edges)";
    for (call, key, table) in [
        (format!("{pagerank})"), "vertex", "targets"),
        (format!("{pagerank}, alpha => $1)"), "vertex", "targets"),
        ("cuml_umap(input => (SELECT id, d0, d1 FROM t))".to_string(), "id", "test"),
        (
            "cuvs_kmeans(input => (SELECT id, d0, d1 FROM t), n_clusters => 1, metric => 'sqeuclidean')".to_string(),
            "id",
            "test",
        ),
    ] {
        let function = call.split('(').next().unwrap();
        let shouted = function.to_uppercase();
        let result = plan(&format!("SELECT * FROM {call}")).await.expect(&call);
        let columns = (0..result.schema().fields().len()).map(|index| format!("c{index}")).collect::<Vec<_>>();
        let renamed = columns.join(", ");
        for sql in [
            format!("SELECT {key} AS joined, {function}.{key}, {table}.{key} FROM {call} JOIN {table} USING ({key})"),
            format!("SELECT {key} FROM {table} JOIN {call} USING ({key})"),
            format!("SELECT {key} FROM {call} WHERE {shouted}.{key} > 1 AND \"{function}\".{key} < 9"),
            format!("SELECT r.{key} FROM {call} AS r JOIN {table} USING ({key})"),
            format!("SELECT r.c0 FROM {call} AS r ({renamed})"),
        ] {
            plan(&sql).await.unwrap_or_else(|error| panic!("{sql}: {error}"));
        }
        for sql in [
            format!("SELECT {function}.{key} FROM {call} AS r"),
            format!("SELECT r.{key} FROM {call} AS r ({renamed})"),
            format!("SELECT {key} FROM {call} JOIN {table} ON {table}.{key} = {function}.{key}"),
        ] {
            plan(&sql).await.expect_err(&sql);
        }
    }
}

/// Two calls of one function without aliases have the same qualifier. The
/// client text says how to tell them apart; a table joined to itself keeps
/// DataFusion's message.
#[tokio::test]
async fn repeated_call_without_aliases_asks_for_an_alias_per_call() {
    let models = tempfile::tempdir().unwrap();
    let ctx = example_context("", models.path());
    let call = "cugraph_pagerank(edges => (SELECT src, dst FROM target_edges))";
    let message = async |sql: &str| {
        let error = ctx.state().create_logical_plan(sql).await.expect_err(sql);
        QueryFailure::from(error).client_message()
    };
    let repeated = message(&format!("SELECT * FROM {call} CROSS JOIN {call}")).await;
    assert!(repeated.contains("give each call its own alias, such as cugraph_pagerank(...) AS a"), "{repeated}");
    let table = message("SELECT * FROM targets CROSS JOIN targets").await;
    assert!(!table.contains("alias"), "{table}");

    let aliased = format!("SELECT a.vertex, b.vertex FROM {call} AS a CROSS JOIN {call} AS b");
    ctx.state().create_logical_plan(&aliased).await.unwrap();
}
