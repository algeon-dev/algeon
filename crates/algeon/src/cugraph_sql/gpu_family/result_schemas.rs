use arrow::datatypes::{DataType, SchemaRef};
use serde_json::{Value, json};

use crate::cugraph_sql::{CugraphAlgorithm, CugraphVertexIdDomain, stable_result_schema};

pub(super) fn result_schemas_json(algorithm: CugraphAlgorithm) -> String {
    let (default_schema, schemas) = if algorithm == CugraphAlgorithm::Bfs {
        (
            "vertices",
            json!({
                "vertices": bfs_vertices_mode_schema(),
                "path": bfs_path_mode_schema()
            }),
        )
    } else {
        let mut schema = schema_json_value(&stable_result_schema(algorithm));
        let output_columns = algorithm.definition().vertex_output_columns();
        if let Some(fields) = schema.get_mut("fields").and_then(Value::as_array_mut) {
            for field in fields {
                if output_columns.iter().any(|column| field["name"] == column.name) {
                    field["data_type"] = json!(vertex_types());
                }
            }
        }
        ("default", json!({"default": schema}))
    };
    json!({
        "default_schema": default_schema,
        "schemas": schemas,
        "call_specific_authority": "gpu_validate_call",
        "note": "Generic registry schemas; run gpu_validate_call for the concrete table-specific output schema."
    })
    .to_string()
}

fn schema_json_value(schema: &SchemaRef) -> Value {
    json!({
        "fields": schema
            .fields()
            .iter()
            .map(|field| {
                json!({
                    "name": field.name(),
                    "data_type": data_type_label(field.data_type()),
                    "nullable": field.is_nullable(),
                })
            })
            .collect::<Vec<_>>()
    })
}

fn bfs_vertices_mode_schema() -> Value {
    let fields = vec![
        metadata_field("vertex", &vertex_types(), false),
        metadata_field("distance", "Int64", true),
        metadata_field("predecessor", &vertex_types(), true),
        metadata_field("reachable", "Boolean", false),
    ];
    json!({"fields": fields})
}

fn bfs_path_mode_schema() -> Value {
    json!({
        "fields": [
            metadata_field("path_index", "Int64", false),
            metadata_field("source", &vertex_types(), false),
            metadata_field("target", &vertex_types(), false),
            metadata_field("vertex", &vertex_types(), false),
            metadata_field("distance", "Int64", false)
        ]
    })
}

/// The types a vertex output can have: one per vertex domain of the edges.
fn vertex_types() -> String {
    CugraphVertexIdDomain::ALL.map(|domain| domain.output_data_type().to_string()).join("|")
}

fn metadata_field(name: &str, data_type: &str, nullable: bool) -> Value {
    json!({"name": name, "data_type": data_type, "nullable": nullable})
}

fn data_type_label(data_type: &DataType) -> String {
    match data_type {
        DataType::Int32 => "Int32".to_string(),
        DataType::Int64 => "Int64".to_string(),
        DataType::Float32 => "Float32".to_string(),
        DataType::Float64 => "Float64".to_string(),
        DataType::Utf8 => "Utf8".to_string(),
        DataType::LargeUtf8 => "LargeUtf8".to_string(),
        DataType::Utf8View => "Utf8View".to_string(),
        DataType::Boolean => "Boolean".to_string(),
        other => format!("{other:?}"),
    }
}
