use cudf::QuantileInterpolation;
use query_planning::prepared::{WholeGroupStateAliases, percentile_fraction};

use super::{
    AggregateExpr, AggregateFunction, AggregateSpec, AvgStateAliases, CudfAggSpec, GroupByAgg, QueryError,
    QueryErrorCode, Result, aggregate_expr_is_exact_nunique, lower_column_expr, lower_named_column_expr,
};

pub(crate) struct LoweredAggregate {
    pub(crate) key_columns: Vec<String>,
    pub(crate) output_key_names: Vec<String>,
    pub(crate) aggregations: Vec<CudfAggSpec>,
    pub(crate) output_names: Vec<String>,
}

/// Output names of a grouped aggregate, once every key and argument is proven to be a column.
pub(crate) fn grouped_aggregate_output_names(spec: &AggregateSpec) -> Result<Vec<String>> {
    let mut names = lower_aggregate_spec_keys(spec)?.output_key_names;
    for expr in &spec.aggr_exprs {
        lower_column_expr(&expr.expr, "query_engine.aggregate.lower_expr")?;
        names.push(expr.alias.clone());
    }
    Ok(names)
}

pub(crate) fn lower_single_stage_grouped_aggregate_spec(spec: &AggregateSpec) -> Result<LoweredAggregate> {
    let mut aggregate = lower_aggregate_spec_keys(spec)?;
    let mut aggregations = Vec::with_capacity(spec.aggr_exprs.len().saturating_mul(2));
    let mut output_names = aggregate.output_key_names.clone();

    for (index, expr) in spec.aggr_exprs.iter().enumerate() {
        let input_column = lower_column_expr(&expr.expr, "query_engine.aggregate.lower_single_expr")?;
        match expr.function {
            AggregateFunction::Avg => {
                let state = AvgStateAliases::for_aggregate_index(index);
                aggregations.extend(lower_avg_state_aggregations(state.partial_aggregates(&expr.expr))?);
                output_names.extend(state.output_names());
            },
            function if function.selects_row() && shared_row_state_index(spec, index) != index => {},
            function if function.reads_whole_group() => {
                let states = lower_whole_group_state_aggregations(index, expr)?;
                output_names.extend(states.iter().map(|state| state.resolved_output_name()));
                aggregations.extend(states);
            },
            _ => {
                aggregations.push(
                    CudfAggSpec::new(input_column, lower_aggregate_function(expr)).with_alias(expr.alias.as_str()),
                );
                output_names.push(expr.alias.clone());
            },
        }
    }

    aggregate.aggregations = aggregations;
    aggregate.output_names = output_names;
    Ok(aggregate)
}

pub(crate) fn lower_partial_aggregate_spec(spec: &AggregateSpec) -> Result<LoweredAggregate> {
    let mut aggregate = lower_aggregate_spec_keys(spec)?;
    let mut aggregations = Vec::with_capacity(spec.aggr_exprs.len().saturating_mul(2));
    let mut output_names = aggregate.output_key_names.clone();

    for (index, expr) in spec.aggr_exprs.iter().enumerate() {
        let input_column = lower_column_expr(&expr.expr, "query_engine.aggregate.lower_partial_expr")?;
        match expr.function {
            AggregateFunction::Avg => {
                let state = AvgStateAliases::for_aggregate_index(index);
                aggregations.extend(lower_avg_state_aggregations(state.partial_aggregates(&expr.expr))?);
                output_names.extend(state.output_names());
            },
            function if function.reads_whole_group() => {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedOperator,
                    "query_engine.aggregate.lower_partial",
                    "aggregate over whole groups does not have native partial/final state",
                )
                .with_fact("function", function.as_str())
                .with_fact("alias", expr.alias.as_str()));
            },
            _ => {
                aggregations.push(
                    CudfAggSpec::new(input_column, lower_aggregate_function(expr)).with_alias(expr.alias.as_str()),
                );
                output_names.push(expr.alias.clone());
            },
        }
    }

    aggregate.aggregations = aggregations;
    aggregate.output_names = output_names;
    Ok(aggregate)
}

pub(crate) fn lower_final_aggregate_spec(spec: &AggregateSpec) -> Result<LoweredAggregate> {
    let keys = lower_aggregate_spec_keys(spec)?;
    let mut aggregations = Vec::with_capacity(spec.aggr_exprs.len().saturating_mul(2));
    let mut output_names = keys.output_key_names.clone();
    for (index, expr) in spec.aggr_exprs.iter().enumerate() {
        match expr.function {
            AggregateFunction::Avg => {
                let state = AvgStateAliases::for_aggregate_index(index);
                aggregations.extend(lower_avg_state_aggregations(state.merge_aggregates())?);
                output_names.extend(state.output_names());
            },
            function if function.reads_whole_group() => {
                return Err(QueryError::new(
                    QueryErrorCode::UnsupportedOperator,
                    "query_engine.aggregate.lower_final",
                    "aggregate over whole groups does not have native partial/final state",
                )
                .with_fact("function", function.as_str())
                .with_fact("alias", expr.alias.as_str()));
            },
            _ => {
                aggregations.push(
                    CudfAggSpec::new(expr.alias.as_str(), lower_final_aggregate_function(expr.function))
                        .with_alias(expr.alias.as_str()),
                );
                output_names.push(expr.alias.clone());
            },
        }
    }

    Ok(LoweredAggregate {
        key_columns: keys.output_key_names.clone(),
        output_key_names: keys.output_key_names,
        aggregations,
        output_names,
    })
}

/// cuDF aggregations for the partial or merge state of one AVG, as the shared
/// AVG decomposition defines them.
pub(crate) fn lower_avg_state_aggregations(state: [AggregateExpr; 2]) -> Result<Vec<CudfAggSpec>> {
    state
        .iter()
        .map(|expr| {
            let input_column = lower_column_expr(&expr.expr, "query_engine.aggregate.lower_avg_state")?;
            Ok(CudfAggSpec::new(input_column, lower_aggregate_function(expr)).with_alias(expr.alias.as_str()))
        })
        .collect()
}

/// Index of the first aggregate of `spec` that selects its row as the row-selecting aggregate at
/// `index` does. That aggregate computes the state for both.
pub(crate) fn shared_row_state_index(spec: &AggregateSpec, index: usize) -> usize {
    let expr = &spec.aggr_exprs[index];
    spec.aggr_exprs[..index]
        .iter()
        .position(|other| other.function == expr.function && other.expr == expr.expr)
        .unwrap_or(index)
}

/// cuDF aggregations for the states a whole-group aggregate computes its value from. An
/// `array_agg` that keeps a filter collects the filter column beside the values. A first or last
/// value reads a column of row positions here.
fn lower_whole_group_state_aggregations(index: usize, expr: &AggregateExpr) -> Result<Vec<CudfAggSpec>> {
    const OPERATION: &str = "query_engine.aggregate.lower_whole_group_state";
    let state = WholeGroupStateAliases::for_aggregate_index(index);
    let input = lower_column_expr(&expr.expr, OPERATION)?;
    if expr.function.selects_row() {
        let end = if expr.function == AggregateFunction::FirstValue { GroupByAgg::Min } else { GroupByAgg::Max };
        return Ok(vec![CudfAggSpec::new(input, end).with_alias(state.row())]);
    }
    if let Some(quantile) = percentile_fraction(expr) {
        let element = |interpolation| GroupByAgg::Quantile { quantile, interpolation };
        return Ok(vec![
            CudfAggSpec::new(input.as_str(), element(QuantileInterpolation::Lower)).with_alias(state.lower()),
            CudfAggSpec::new(input.as_str(), element(QuantileInterpolation::Higher)).with_alias(state.upper()),
            CudfAggSpec::new(input.as_str(), GroupByAgg::Count { include_nulls: false }).with_alias(state.count()),
        ]);
    }
    let include_nulls = expr.function == AggregateFunction::ArrayAgg;
    let mut states =
        vec![CudfAggSpec::new(input, GroupByAgg::CollectList { include_nulls }).with_alias(state.values())];
    if let Some(filter) = &expr.filter {
        states.push(
            CudfAggSpec::new(lower_column_expr(filter, OPERATION)?, GroupByAgg::CollectList { include_nulls: true })
                .with_alias(state.retained()),
        );
    }
    Ok(states)
}

pub(crate) fn lower_aggregate_function(expr: &AggregateExpr) -> GroupByAgg {
    if aggregate_expr_is_exact_nunique(expr) {
        return GroupByAgg::NUnique;
    }
    match expr.function {
        AggregateFunction::Sum => GroupByAgg::Sum,
        AggregateFunction::Min => GroupByAgg::Min,
        AggregateFunction::Max => GroupByAgg::Max,
        AggregateFunction::Count => GroupByAgg::Count { include_nulls: false },
        AggregateFunction::NUnique => GroupByAgg::NUnique,
        AggregateFunction::Avg => GroupByAgg::Mean,
        AggregateFunction::Median
        | AggregateFunction::Percentile
        | AggregateFunction::ArrayAgg
        | AggregateFunction::StringAgg
        | AggregateFunction::FirstValue
        | AggregateFunction::LastValue => unreachable!("a whole-group aggregate is lowered as explicit states"),
        AggregateFunction::StddevSamp => GroupByAgg::Std { ddof: 1 },
        AggregateFunction::StddevPop => GroupByAgg::Std { ddof: 0 },
        AggregateFunction::VarSamp => GroupByAgg::Variance { ddof: 1 },
        AggregateFunction::VarPop => GroupByAgg::Variance { ddof: 0 },
    }
}

pub(crate) fn lower_final_aggregate_function(function: AggregateFunction) -> GroupByAgg {
    match function {
        AggregateFunction::Sum => GroupByAgg::Sum,
        AggregateFunction::Min => GroupByAgg::Min,
        AggregateFunction::Max => GroupByAgg::Max,
        AggregateFunction::Count => GroupByAgg::Sum,
        AggregateFunction::NUnique => GroupByAgg::Sum,
        AggregateFunction::Avg => unreachable!("avg final aggregate is lowered as explicit sum/count state"),
        AggregateFunction::Median
        | AggregateFunction::Percentile
        | AggregateFunction::ArrayAgg
        | AggregateFunction::StringAgg
        | AggregateFunction::FirstValue
        | AggregateFunction::LastValue => unreachable!("a whole-group aggregate does not have partial/final state"),
        AggregateFunction::StddevSamp
        | AggregateFunction::StddevPop
        | AggregateFunction::VarSamp
        | AggregateFunction::VarPop => {
            unreachable!("floating statistical final aggregate uses the whole-input statistical aggregate path")
        },
    }
}

pub(crate) fn lower_aggregate_spec_keys(spec: &AggregateSpec) -> Result<LoweredAggregate> {
    if spec.group_exprs.is_empty() {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedOperator,
            "query_engine.aggregate.lower",
            "native execution currently requires at least one group key",
        ));
    }
    let mut key_columns = Vec::with_capacity(spec.group_exprs.len());
    let mut output_key_names = Vec::with_capacity(spec.group_exprs.len());
    for expr in &spec.group_exprs {
        let (input_column, output_name) = lower_named_column_expr(expr, "query_engine.aggregate.lower_key")?;
        key_columns.push(input_column);
        output_key_names.push(output_name);
    }
    if let Some(grouping_sets) = &spec.grouping_sets {
        key_columns.push(grouping_sets.grouping_id_alias.clone());
        output_key_names.push(grouping_sets.grouping_id_alias.clone());
    }

    Ok(LoweredAggregate { key_columns, output_key_names, aggregations: Vec::new(), output_names: Vec::new() })
}

#[cfg(test)]
mod tests {
    use query_planning::expr::Expr;

    use super::*;

    fn median_spec() -> AggregateSpec {
        AggregateSpec::new(
            vec![Expr::column("key")],
            vec![AggregateExpr::new(AggregateFunction::Median, Expr::column("value"), "median_value")],
        )
    }

    #[test]
    fn median_rejects_partial_and_final_state_lowering() {
        let partial = match lower_partial_aggregate_spec(&median_spec()) {
            Ok(_) => panic!("median partial state must reject"),
            Err(error) => error,
        };
        assert_eq!(partial.code(), QueryErrorCode::UnsupportedOperator);
        assert_eq!(partial.operation(), "query_engine.aggregate.lower_partial");
        assert_eq!(partial.fact_value("alias"), Some("median_value"));

        let final_merge = match lower_final_aggregate_spec(&median_spec()) {
            Ok(_) => panic!("median final state must reject"),
            Err(error) => error,
        };
        assert_eq!(final_merge.code(), QueryErrorCode::UnsupportedOperator);
        assert_eq!(final_merge.operation(), "query_engine.aggregate.lower_final");
        assert_eq!(final_merge.fact_value("alias"), Some("median_value"));
    }

    #[test]
    fn median_lowers_for_single_stage_grouped_aggregate() {
        let lowered =
            lower_single_stage_grouped_aggregate_spec(&median_spec()).expect("median single-stage aggregate lowers");
        assert_eq!(
            lowered.output_names,
            vec![
                "key",
                "__algeon_native_whole_group_0_lower",
                "__algeon_native_whole_group_0_upper",
                "__algeon_native_whole_group_0_count",
            ]
        );
        assert_eq!(lowered.aggregations.len(), 3);
    }

    #[test]
    fn mixed_avg_and_median_lower_for_single_stage_grouped_aggregate() {
        let spec = AggregateSpec::new(
            vec![Expr::column("key")],
            vec![
                AggregateExpr::new(AggregateFunction::Avg, Expr::column("value"), "avg_value"),
                AggregateExpr::new(AggregateFunction::Median, Expr::column("value"), "median_value"),
            ],
        );

        let lowered = lower_single_stage_grouped_aggregate_spec(&spec)
            .expect("mixed avg and median single-stage aggregate lowers");

        assert_eq!(
            lowered.output_names,
            vec![
                "key",
                "__algeon_native_avg_0_sum",
                "__algeon_native_avg_0_count",
                "__algeon_native_whole_group_1_lower",
                "__algeon_native_whole_group_1_upper",
                "__algeon_native_whole_group_1_count",
            ]
        );
        assert_eq!(lowered.aggregations.len(), 5);
    }

    #[test]
    fn first_and_last_values_over_the_same_rows_share_one_position() {
        let select = |function, positions, alias| AggregateExpr::new(function, Expr::column(positions), alias);
        let spec = AggregateSpec::new(
            vec![Expr::column("key")],
            vec![
                select(AggregateFunction::FirstValue, "position", "a"),
                select(AggregateFunction::FirstValue, "position", "b"),
                select(AggregateFunction::LastValue, "position", "c"),
                select(AggregateFunction::FirstValue, "filtered_position", "d"),
                select(AggregateFunction::LastValue, "position", "e"),
            ],
        );

        let lowered = lower_single_stage_grouped_aggregate_spec(&spec).expect("row positions lower");

        assert_eq!(
            lowered.output_names,
            vec![
                "key",
                "__algeon_native_whole_group_0_row",
                "__algeon_native_whole_group_2_row",
                "__algeon_native_whole_group_3_row",
            ]
        );
        assert_eq!((0..5).map(|index| shared_row_state_index(&spec, index)).collect::<Vec<_>>(), [0, 0, 2, 3, 2]);
    }
}
