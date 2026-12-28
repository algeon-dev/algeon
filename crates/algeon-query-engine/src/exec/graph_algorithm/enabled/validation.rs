use query_planning::plan::{GraphAlgorithmSpec, GraphWeightDomain};

use super::{DataFrame, ExecutionContext, QueryError, QueryErrorCode, Result, cudf_query_error};

const EDGE_WEIGHTS_OPERATION: &str = "query_engine.graph_algorithm.edge_weights";

#[derive(Debug, Clone, Copy)]
pub(super) enum EdgeColumnRole {
    Vertex,
    Weight,
    EdgeId,
}

pub(super) fn validate_edge_column(frame: &DataFrame, column: &str, role: EdgeColumnRole) -> Result<cudf::DataType> {
    let series = frame.series(column).map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.validate_edge_column",
            "failed to access cuGraph edge-list column",
            error,
        )
        .with_fact("column", column)
    })?;
    if series.null_count() != 0 {
        return Err(QueryError::new(
            QueryErrorCode::GraphInputInvalid,
            "query_engine.graph_algorithm.validate_edge_column",
            "cuGraph materialized input columns must be non-null",
        )
        .with_fact("column", column)
        .with_fact("null_count", series.null_count()));
    }
    let dtype = series.dtype().map_err(|error| {
        cudf_query_error(
            "query_engine.graph_algorithm.validate_edge_column",
            "failed to inspect cuGraph edge-list column type",
            error,
        )
        .with_fact("column", column)
    })?;
    let supported = match role {
        EdgeColumnRole::Vertex | EdgeColumnRole::EdgeId => {
            matches!(dtype.id(), cudf::TypeId::Int32 | cudf::TypeId::Int64)
        },
        EdgeColumnRole::Weight => matches!(dtype.id(), cudf::TypeId::Float32 | cudf::TypeId::Float64),
    };
    if supported {
        return Ok(dtype);
    }
    Err(QueryError::new(
        QueryErrorCode::UnsupportedType,
        "query_engine.graph_algorithm.validate_edge_column",
        "cuGraph edge-list column has unsupported dtype",
    )
    .with_fact("column", column)
    .with_fact(
        "role",
        match role {
            EdgeColumnRole::Vertex => "vertex",
            EdgeColumnRole::Weight => "weight",
            EdgeColumnRole::EdgeId => "edge_id",
        },
    )
    .with_fact("cudf_dtype", format!("{dtype:?}")))
}

/// Checks the weights of `edges` against the values `spec`'s algorithm accepts.
///
/// Two reductions decide it without an allocation per edge. The sum is NaN when
/// a weight is NaN, which the minimum alone can miss, and zero when no weight
/// is above zero.
pub(super) fn validate_edge_weights(
    context: &ExecutionContext,
    spec: &GraphAlgorithmSpec,
    edges: &DataFrame,
) -> Result<()> {
    let definition = spec.algorithm.definition();
    let Some(weight) = spec.edge_columns.weight.as_deref() else {
        return Ok(());
    };
    let domain = definition.weight_domain();
    if domain == GraphWeightDomain::Any || edges.num_rows() == 0 {
        return Ok(());
    }
    let dtype = validate_edge_column(edges, weight, EdgeColumnRole::Weight)?;
    let runtime = context.runtime()?;
    let (min, sum) = edges
        .series(weight)
        .and_then(|series| {
            let weights = series.on(runtime.exec());
            Ok(if dtype.id() == cudf::TypeId::Float32 {
                (weights.min_value::<f32>()?.map(f64::from), f64::from(weights.sum_value::<f32>()?))
            } else {
                (weights.min_value::<f64>()?, weights.sum_value::<f64>()?)
            })
        })
        .map_err(|error| {
            cudf_query_error(EDGE_WEIGHTS_OPERATION, "failed to check the graph edge weights", error)
                .with_fact("column", weight)
        })?;
    let (reason, problem, remedy) = if sum.is_nan() || min.is_some_and(|min| min < 0.0) {
        (
            "weight_out_of_range",
            "a negative or NaN weight, and the function accepts only weights of zero or greater",
            "filter out or transform the edges whose weight is negative or NaN",
        )
    } else if domain == GraphWeightDomain::NonNegativeWithPositive && sum == 0.0 {
        (
            "weights_all_zero",
            "no weight above zero, and the function needs at least one",
            "use cugraph_bfs, which ignores weights, to find the reachable vertices",
        )
    } else {
        return Ok(());
    };
    let function_name = format!("cugraph_{}", definition.name);
    Err(QueryError::new(
        QueryErrorCode::GraphInputInvalid,
        EDGE_WEIGHTS_OPERATION,
        format!("{function_name}: the edges relation has {problem}"),
    )
    .with_fact("function_name", function_name)
    .with_fact("relation_role", "edges")
    .with_fact("field", weight)
    .with_fact("reason", reason)
    .with_fact("remedy", remedy))
}
