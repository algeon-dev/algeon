use std::sync::Arc;

use arrow::datatypes::SchemaRef as ArrowSchemaRef;
use query_planning::prepared::{AVG_COUNT_STATE_TYPE, avg_sum_state_type};

use super::{
    AggregateExpr, AggregateFunction, AggregateSpec, ArrowDataType, AvgStateAliases, Expr, Field, QueryError,
    QueryErrorCode, Result, Schema, global_valid_count_state_alias, lower_column_expr,
};

pub(in crate::exec) fn partial_global_aggregate_spec(spec: &AggregateSpec) -> AggregateSpec {
    AggregateSpec::new(
        Vec::new(),
        spec.aggr_exprs
            .iter()
            .enumerate()
            .flat_map(|(index, expr)| match expr.function {
                AggregateFunction::Avg => {
                    AvgStateAliases::for_aggregate_index(index).partial_aggregates(&expr.expr).to_vec()
                },
                AggregateFunction::Sum | AggregateFunction::Min | AggregateFunction::Max => vec![
                    expr.clone(),
                    AggregateExpr::new(
                        AggregateFunction::Count,
                        expr.expr.clone(),
                        global_valid_count_state_alias(expr.alias.as_str()),
                    ),
                ],
                AggregateFunction::Median
                | AggregateFunction::Percentile
                | AggregateFunction::ArrayAgg
                | AggregateFunction::StringAgg
                | AggregateFunction::FirstValue
                | AggregateFunction::LastValue => {
                    unreachable!("a whole-group aggregate does not have a native global partial/final state")
                },
                AggregateFunction::Count | AggregateFunction::NUnique => {
                    vec![expr.clone()]
                },
                AggregateFunction::StddevSamp
                | AggregateFunction::StddevPop
                | AggregateFunction::VarSamp
                | AggregateFunction::VarPop => vec![expr.clone()],
            })
            .collect(),
    )
}

pub(in crate::exec) fn partial_global_aggregate_output_schema(
    spec: &AggregateSpec,
    input_schema: &ArrowSchemaRef,
    aggregate_output_schema: &ArrowSchemaRef,
) -> Result<Arc<Schema>> {
    let mut fields = Vec::with_capacity(spec.aggr_exprs.len());
    for (index, expr) in spec.aggr_exprs.iter().enumerate() {
        match expr.function {
            AggregateFunction::Avg => {
                let state = AvgStateAliases::for_aggregate_index(index);
                let input_type = global_aggregate_input_data_type(&expr.expr, input_schema)?;
                let output_field = global_aggregate_output_field(expr.alias.as_str(), aggregate_output_schema)?;
                let sum_state_type = avg_sum_state_type(&input_type, output_field.data_type())?;
                fields.push(Field::new(state.sum(), sum_state_type, true));
                fields.push(Field::new(state.count(), AVG_COUNT_STATE_TYPE, false));
            },
            AggregateFunction::Count | AggregateFunction::NUnique => {
                // The merged state is the output column, so it has the declared count type.
                let output_field = global_aggregate_output_field(expr.alias.as_str(), aggregate_output_schema)?;
                fields.push(output_field.with_nullable(false));
            },
            AggregateFunction::Sum | AggregateFunction::Min | AggregateFunction::Max => {
                fields.push(global_aggregate_output_field(expr.alias.as_str(), aggregate_output_schema)?);
                fields.push(Field::new(
                    global_valid_count_state_alias(expr.alias.as_str()),
                    ArrowDataType::Int64,
                    false,
                ));
            },
            AggregateFunction::Median
            | AggregateFunction::Percentile
            | AggregateFunction::ArrayAgg
            | AggregateFunction::StringAgg
            | AggregateFunction::FirstValue
            | AggregateFunction::LastValue => {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedOperator,
                    "query_engine.global_aggregate.state_schema",
                    "a whole-group aggregate does not have a native global partial/final state",
                )
                .with_fact("alias", expr.alias.as_str()));
            },
            AggregateFunction::StddevSamp
            | AggregateFunction::StddevPop
            | AggregateFunction::VarSamp
            | AggregateFunction::VarPop => {
                fields.push(global_aggregate_output_field(expr.alias.as_str(), aggregate_output_schema)?);
            },
        }
    }
    Ok(Arc::new(Schema::new(fields)))
}

pub(in crate::exec) fn final_global_aggregate_state_output_schema(
    spec: &AggregateSpec,
    input_schema: &ArrowSchemaRef,
    aggregate_output_schema: &ArrowSchemaRef,
) -> Result<Arc<Schema>> {
    partial_global_aggregate_output_schema(spec, input_schema, aggregate_output_schema)
}

pub(in crate::exec) fn final_global_aggregate_spec(spec: &AggregateSpec) -> AggregateSpec {
    AggregateSpec::new(
        Vec::new(),
        spec.aggr_exprs
            .iter()
            .enumerate()
            .flat_map(|(index, expr)| match expr.function {
                AggregateFunction::Count => vec![AggregateExpr::new(
                    AggregateFunction::Sum,
                    Expr::column(expr.alias.clone()),
                    expr.alias.clone(),
                )],
                AggregateFunction::NUnique => vec![AggregateExpr::new(
                    AggregateFunction::Sum,
                    Expr::column(expr.alias.clone()),
                    expr.alias.clone(),
                )],
                AggregateFunction::Avg => AvgStateAliases::for_aggregate_index(index).merge_aggregates().to_vec(),
                AggregateFunction::Sum | AggregateFunction::Min | AggregateFunction::Max => {
                    let valid_count_alias = global_valid_count_state_alias(expr.alias.as_str());
                    vec![
                        AggregateExpr::new(expr.function, Expr::column(expr.alias.clone()), expr.alias.clone()),
                        AggregateExpr::new(
                            AggregateFunction::Sum,
                            Expr::column(valid_count_alias.clone()),
                            valid_count_alias,
                        ),
                    ]
                },
                AggregateFunction::Median
                | AggregateFunction::Percentile
                | AggregateFunction::ArrayAgg
                | AggregateFunction::StringAgg
                | AggregateFunction::FirstValue
                | AggregateFunction::LastValue => {
                    unreachable!("a whole-group aggregate does not have a native global final-merge state")
                },
                AggregateFunction::StddevSamp
                | AggregateFunction::StddevPop
                | AggregateFunction::VarSamp
                | AggregateFunction::VarPop => vec![expr.clone()],
            })
            .collect(),
    )
}

fn global_aggregate_input_data_type(expr: &Expr, input_schema: &ArrowSchemaRef) -> Result<ArrowDataType> {
    let input_column = lower_column_expr(expr, "query_engine.global_aggregate.state_schema")?;
    let field = input_schema.field_with_name(input_column.as_str()).map_err(|error| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.global_aggregate.state_schema",
            "global aggregate state references a column missing from its input schema",
        )
        .with_fact("column", input_column.as_str())
        .with_fact("arrow_error", error.to_string())
    })?;
    Ok(field.data_type().clone())
}

fn global_aggregate_output_field(alias: &str, output_schema: &ArrowSchemaRef) -> Result<Field> {
    output_schema.field_with_name(alias).cloned().map_err(|error| {
        QueryError::new(
            QueryErrorCode::InvalidPlan,
            "query_engine.global_aggregate.state_schema",
            "global aggregate state references a column missing from its output schema",
        )
        .with_fact("alias", alias)
        .with_fact("arrow_error", error.to_string())
    })
}
