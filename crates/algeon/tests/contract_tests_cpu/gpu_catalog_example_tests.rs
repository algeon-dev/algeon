//! The catalog examples of every GPU function, checked against tables that hold
//! only the columns the examples name.

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use algeon::{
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
