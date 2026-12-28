//! `first_value` and `last_value`: the input of one row of each group.
//!
//! The frame of a whole-group aggregate holds every row of its groups in input order, so the first
//! row of a group is the one with the smallest row position. Positions are numbered in this frame,
//! after any partitioning, and mean nothing in another one. The groupby computes `MIN` or `MAX` of
//! the position, and the selected rows are then gathered from the arguments.
//!
//! A position is NULL where a filter or `IGNORE NULLS` passes over the row. The argument itself is
//! not masked, because a NULL in a selected row is a result. Calls that read the same positions
//! from the same end share one state, so their outputs come from one row also when rows tie.

use std::collections::BTreeSet;

use query_planning::prepared::WholeGroupStateAliases;

use super::{
    AggregateSpec, ArrowDataType, BinaryOp, CaseWhen, DataFrame, ExecutionContext, Expr, LiteralValue, Result,
    cudf_query_error, lower_column_expr, lower_expr, unique_temp_column_name,
    whole_group::{Budget, run},
};
use crate::prepared::shared_row_state_index;

const OPERATION: &str = "query_engine.aggregate.select_rows";

/// The rows that the position states of one aggregate point into.
pub(in crate::exec) struct SelectableRows {
    /// The argument columns of the row-selecting aggregates.
    arguments: DataFrame,
    /// The column of `arguments` each aggregate of the spec reads, `None` for other functions.
    argument_names: Vec<Option<String>>,
}

/// Numbers the rows of `frame` for the row-selecting aggregates of `spec`, and returns the frame
/// and spec in which those aggregates read a position column without a filter. Returns no rows when
/// `spec` selects none.
pub(super) fn number_selectable_rows(
    context: &ExecutionContext,
    frame: DataFrame,
    mut spec: AggregateSpec,
    budget: Budget<'_>,
) -> Result<(DataFrame, AggregateSpec, Option<SelectableRows>)> {
    let argument_names = spec
        .aggr_exprs
        .iter()
        .map(|expr| expr.function.selects_row().then(|| lower_column_expr(&expr.expr, OPERATION)).transpose())
        .collect::<Result<Vec<_>>>()?;
    let columns = argument_names.iter().flatten().map(String::as_str).collect::<BTreeSet<_>>();
    if columns.is_empty() {
        return Ok((frame, spec, None));
    }
    let arguments = frame
        .select(columns.into_iter().collect::<Vec<_>>())
        .map_err(|error| cudf_query_error(OPERATION, "failed to read the arguments of selected rows", error))?;

    let position = unique_temp_column_name(&frame, "__algeon_native_row_position");
    let frame = run(context, budget, "dataframe::with_position_column", |exec| {
        frame.on(exec).with_position_column(position.as_str())
    })?;
    let mut masked = Vec::<(String, Expr)>::new();
    for (expr, argument) in spec.aggr_exprs.iter_mut().zip(&argument_names) {
        let Some(argument) = argument else { continue };
        let not_null = expr.ignore_nulls.then(|| Expr::is_not_null(Expr::column(argument.as_str())));
        let retained = match (expr.filter.take(), not_null) {
            (Some(filter), Some(not_null)) => Some(Expr::binary(filter, BinaryOp::And, not_null)),
            (filter, not_null) => filter.or(not_null),
        };
        expr.ignore_nulls = false;
        let column = match retained {
            None => position.clone(),
            Some(retained) => match masked.iter().find(|(_, condition)| *condition == retained) {
                Some((name, _)) => name.clone(),
                None => {
                    let name = unique_temp_column_name(&frame, &format!("{position}_{}", masked.len()));
                    masked.push((name.clone(), retained));
                    name
                },
            },
        };
        expr.expr = Expr::column(column);
    }
    let frame = if masked.is_empty() {
        frame
    } else {
        let masked = masked
            .into_iter()
            .map(|(name, retained)| {
                let position = CaseWhen::new(retained, Expr::column(position.as_str()));
                let null = Expr::literal(LiteralValue::Null(ArrowDataType::Int32));
                Ok((name, lower_expr(&Expr::case(vec![position], null))?))
            })
            .collect::<Result<Vec<_>>>()?;
        run(context, budget, "dataframe::with_columns", |exec| frame.on(exec).with_columns(masked))?
    };
    Ok((frame, spec, Some(SelectableRows { arguments, argument_names })))
}

impl SelectableRows {
    /// Adds the output column of each row-selecting aggregate of `spec` to a groupby output that
    /// holds their position states. The arguments are released when this returns.
    pub(super) fn add_selected_values(
        self,
        context: &ExecutionContext,
        mut frame: DataFrame,
        spec: &AggregateSpec,
        budget: Budget<'_>,
    ) -> Result<DataFrame> {
        for state in (0..spec.aggr_exprs.len()).filter(|index| self.argument_names[*index].is_some()) {
            if shared_row_state_index(spec, state) != state {
                continue;
            }
            let selected = (state..spec.aggr_exprs.len())
                .filter(|index| self.argument_names[*index].is_some() && shared_row_state_index(spec, *index) == state)
                .map(|index| {
                    let argument = self.argument_names[index].as_deref().expect("filtered on an argument");
                    (spec.aggr_exprs[index].alias.as_str(), argument)
                })
                .collect::<Vec<_>>();
            let columns = selected.iter().map(|(_, argument)| *argument).collect::<BTreeSet<_>>();
            let arguments = self
                .arguments
                .select(columns.into_iter().collect::<Vec<_>>())
                .map_err(|error| cudf_query_error(OPERATION, "failed to read the arguments of selected rows", error))?;
            let positions = frame
                .series(WholeGroupStateAliases::for_aggregate_index(state).row().as_str())
                .map_err(|error| cudf_query_error(OPERATION, "failed to access selected row positions", error))?;
            // A group without a retained row has no position. libcudf takes no NULL in a gather map
            // and returns NULL for a row past the end of the input.
            let positions = if positions.null_count() == 0 {
                positions
            } else {
                let past_end = i32::try_from(arguments.num_rows()).expect("a cuDF column has at most i32::MAX rows");
                run(context, budget, "series::fillna", |exec| positions.on(exec).fillna(past_end))?
            };
            let values = run(context, budget, "dataframe::gather", |exec| arguments.on(exec).gather(&positions))?;
            for (alias, argument) in selected {
                frame = values.series(argument).and_then(|value| frame.with_column(alias, value)).map_err(|error| {
                    cudf_query_error(OPERATION, "failed to add a selected value", error).with_fact("alias", alias)
                })?;
            }
        }
        Ok(frame)
    }
}
