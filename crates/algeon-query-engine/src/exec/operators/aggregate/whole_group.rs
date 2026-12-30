//! Aggregates whose value comes from all rows of a group: percentiles, `array_agg`, `string_agg`,
//! and `first_value` and `last_value` (`row_selection.rs`).
//!
//! One groupby computes the states of `WholeGroupStateAliases`, and this module turns them into
//! the output columns. A global aggregate runs the same groupby over one constant key, so both
//! forms share their NULL, NaN and ordering rules. libcudf collects a list in input row order.

use std::collections::BTreeSet;

use arrow::datatypes::SchemaRef as ArrowSchemaRef;
use query_planning::prepared::{WholeGroupStateAliases, percentile_final_expr, percentile_fraction};

use super::{
    AggregateExpr, AggregateFunction, AggregateSpec, BudgetedOutput, DataFrame, Exec, ExecutionBudgetToken,
    ExecutionContext, ExecutionMetrics, Expr, LiteralValue, QueryError, QueryErrorCode, Result, budgeted_value,
    cudf_query_error, execute_groupby_aggregate, execute_groupby_aggregate_with_budget, lit, lower_column_expr,
    lower_expr, lower_single_stage_grouped_aggregate_spec,
    row_selection::{SelectableRows, number_selectable_rows},
    unique_temp_column_name,
};

/// The budget token of a bounded operator and the metrics its reports go to.
pub(super) type Budget<'a> = Option<(&'a ExecutionBudgetToken, &'a ExecutionMetrics)>;

/// Adds the output column of each whole-group aggregate of `spec` to a groupby output that holds
/// their states. The state columns stay in the frame. `rows` are the ones a first or last value
/// selects from.
pub(in crate::exec) fn finalize_whole_group_output_columns(
    context: &ExecutionContext,
    mut frame: DataFrame,
    spec: &AggregateSpec,
    rows: Option<SelectableRows>,
    output_schema: &ArrowSchemaRef,
    budget: Budget<'_>,
) -> Result<DataFrame> {
    if let Some(rows) = rows {
        frame = rows.add_selected_values(context, frame, spec, budget)?;
    }
    let mut percentiles = Vec::new();
    for (index, expr) in spec.aggr_exprs.iter().enumerate() {
        let state = WholeGroupStateAliases::for_aggregate_index(index);
        if let Some(fraction) = percentile_fraction(expr) {
            let field = output_schema.field_with_name(expr.alias.as_str()).map_err(|_error| {
                QueryError::new(
                    QueryErrorCode::InvalidPlan,
                    FINALIZE,
                    "percentile aggregate output field is missing from output schema",
                )
                .with_fact("alias", expr.alias.as_str())
            })?;
            let value = percentile_final_expr(
                Expr::column(state.lower()),
                Expr::column(state.upper()),
                Expr::column(state.count()),
                fraction,
                field.data_type(),
            );
            percentiles.push((expr.alias.clone(), lower_expr(&value)?));
            continue;
        }
        let series = |name: String| {
            frame.series(name.as_str()).map_err(|error| {
                cudf_query_error(FINALIZE, "failed to access a collected aggregate state", error)
                    .with_fact("alias", expr.alias.as_str())
            })
        };
        let output = match (expr.function, &expr.parameter) {
            (AggregateFunction::StringAgg, Some(LiteralValue::Utf8(delimiter))) => {
                let values = series(state.values())?;
                run(context, budget, "series::list::join_strings", |exec| {
                    values.on(exec).list().join_strings(delimiter)
                })?
            },
            (AggregateFunction::ArrayAgg, _) if expr.filter.is_some() => {
                let values = series(state.values())?;
                let retained = series(state.retained())?;
                run(context, budget, "series::list::retain", |exec| values.on(exec).list().retain(&retained))?
            },
            (AggregateFunction::ArrayAgg, _) => series(state.values())?,
            _ => continue,
        };
        frame = frame.with_column(expr.alias.as_str(), output).map_err(|error| {
            cudf_query_error(FINALIZE, "failed to add a collected aggregate output column", error)
                .with_fact("alias", expr.alias.as_str())
        })?;
    }
    if percentiles.is_empty() {
        return Ok(frame);
    }
    run(context, budget, "dataframe::with_columns", |exec| frame.on(exec).with_columns(percentiles))
}

const FINALIZE: &str = "query_engine.aggregate.finalize_whole_group";

/// Computes the whole-group aggregates of a global `spec` over `frame` and returns one row with a
/// column for each of them.
pub(in crate::exec) fn execute_global_whole_group_aggregates(
    context: &ExecutionContext,
    frame: &DataFrame,
    spec: &AggregateSpec,
    output_schema: &ArrowSchemaRef,
    budget: Budget<'_>,
) -> Result<DataFrame> {
    let exprs = spec.aggr_exprs.iter().filter(|expr| expr.function.reads_whole_group()).cloned().collect::<Vec<_>>();
    let (frame, AggregateSpec { aggr_exprs: mut exprs, .. }, rows) =
        number_selectable_rows(context, frame.clone(), AggregateSpec::new(Vec::new(), exprs), budget)?;
    // A groupby over no rows has no group, while a global aggregate has one output row.
    let input = if frame.num_rows() == 0 { null_input_row(context, &frame, &mut exprs, budget)? } else { frame };
    let key = unique_temp_column_name(&input, "__algeon_native_global_group");
    // In the domain of the frame, see `row_selection.rs`.
    let input = run(context, budget, "dataframe::with_columns", |_| {
        input.on(Exec::RETAINED).with_columns([(key.as_str(), lit(0_i8))])
    })?;
    let grouped = AggregateSpec::new(vec![Expr::column(key)], exprs);
    let aggregate = lower_single_stage_grouped_aggregate_spec(&grouped)?;
    let states = match budget {
        Some((token, metrics)) => execute_groupby_aggregate_with_budget(
            token.exec(),
            input,
            &aggregate,
            token,
            metrics,
            GLOBAL,
            "failed to execute bounded native global whole-group aggregate",
        )?,
        None => execute_groupby_aggregate(context.runtime()?.exec(), input, &aggregate, GLOBAL)?,
    };
    finalize_whole_group_output_columns(context, states, &grouped, rows, output_schema, budget)
}

const GLOBAL: &str = "query_engine.global_aggregate.whole_group";

/// One row that no aggregate retains: every argument is NULL, and the filter of an `array_agg`,
/// which would keep the NULL as an element, is false.
fn null_input_row(
    context: &ExecutionContext,
    frame: &DataFrame,
    exprs: &mut [AggregateExpr],
    budget: Budget<'_>,
) -> Result<DataFrame> {
    let columns = exprs
        .iter()
        .map(|expr| lower_column_expr(&expr.expr, GLOBAL))
        .collect::<Result<BTreeSet<_>>>()?
        .into_iter()
        .map(|column| {
            let dtype = frame.series(column.as_str()).and_then(|series| series.dtype()).map_err(|error| {
                cudf_query_error(GLOBAL, "failed to inspect a global aggregate argument", error)
                    .with_fact("column", column.as_str())
            })?;
            let runtime = context.runtime()?;
            let nulls = run(context, budget, "runtime::nulls", |exec| runtime.on(exec)?.nulls(dtype, 1))?;
            Ok((column, nulls))
        })
        .collect::<Result<Vec<_>>>()?;
    let row = DataFrame::from_series(columns.iter().map(|(name, series)| (name.as_str(), series.clone())))
        .map_err(|error| cudf_query_error(GLOBAL, "failed to construct a NULL aggregate input row", error))?;
    let retained = unique_temp_column_name(&row, "__algeon_native_global_retained");
    for expr in exprs.iter_mut().filter(|expr| expr.function == AggregateFunction::ArrayAgg) {
        expr.filter = Some(Expr::column(retained.as_str()));
    }
    run(context, budget, "dataframe::with_columns", |exec| row.on(exec).with_columns([(retained.as_str(), lit(false))]))
}

/// Runs one cuDF call under the budget token, or on the context's runtime without one.
pub(super) fn run<T: BudgetedOutput>(
    context: &ExecutionContext,
    budget: Budget<'_>,
    kernel: &'static str,
    call: impl FnOnce(Exec<'_>) -> cudf::Result<T>,
) -> Result<T> {
    let output = match budget {
        Some((token, metrics)) => token.run(kernel, call).map(|outcome| budgeted_value(outcome, metrics, FINALIZE)),
        None => call(context.runtime()?.exec()),
    };
    output.map_err(|error| {
        cudf_query_error(FINALIZE, "failed to compute a whole-group aggregate output", error)
            .with_fact("kernel", kernel)
    })
}
