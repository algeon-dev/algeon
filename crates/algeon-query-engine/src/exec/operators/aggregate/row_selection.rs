//! `first_value` and `last_value`: the input of one row of each group.
//!
//! The first row of a group is the one with the smallest row position. Positions are numbered in
//! the frame of the whole-group aggregate, after any partitioning, and mean nothing in another one.
//! The groupby computes `MIN` or `MAX` of the position, and the selected rows are then gathered
//! from the arguments.
//!
//! The frame holds the rows in the order its calls read them, except for a call whose
//! `row_position` numbers the rows in another order. Such a call takes the `MIN` or `MAX` of an
//! Int64 with its own number in the high half and the position in the frame in the low half, so
//! the number selects the row and the position finds it.
//!
//! A position is NULL where a filter or `IGNORE NULLS` passes over the row. The argument itself is
//! not masked, because a NULL in a selected row is a result. Calls that read the same positions
//! from the same end share one state, so their outputs come from one row also when rows tie.
//!
//! The position columns are allocated in the domain of the frame. A join or a union can leave its
//! output in another domain than the attempt's, and a frame that takes a column of a third domain
//! copies all its other columns there.

use std::collections::BTreeSet;

use query_planning::prepared::WholeGroupStateAliases;

use super::{
    AggregateExpr, AggregateSpec, ArrowDataType, BinaryOp, CaseWhen, DataFrame, Exec, ExecutionContext, Expr,
    LiteralValue, Result, cudf_query_error, lower_column_expr, lower_expr, unique_temp_column_name,
    whole_group::{Budget, run},
};
use crate::prepared::shared_row_state_index;

const OPERATION: &str = "query_engine.aggregate.select_rows";

/// Factor that moves a number above every Int32 row position.
const HIGH_HALF: i64 = 1 << 32;

/// The rows that the position states of one aggregate point into.
pub(in crate::exec) struct SelectableRows {
    /// The argument columns of the row-selecting aggregates.
    arguments: DataFrame,
    /// How each aggregate of the spec reads its row, `None` for other functions.
    calls: Vec<Option<RowCall>>,
}

struct RowCall {
    /// The column of the arguments that the call returns.
    argument: String,
    /// Whether the state holds a number of the plan above the row position.
    numbered: bool,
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
    let calls = spec
        .aggr_exprs
        .iter()
        .map(|expr| {
            let call = || {
                let argument = lower_column_expr(&expr.expr, OPERATION)?;
                Ok(RowCall { argument, numbered: expr.row_position.is_some() })
            };
            expr.function.selects_row().then(call).transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let columns = calls.iter().flatten().map(|call| call.argument.as_str()).collect::<BTreeSet<_>>();
    if columns.is_empty() {
        return Ok((frame, spec, None));
    }
    let arguments = frame
        .select(columns.into_iter().collect::<Vec<_>>())
        .map_err(|error| cudf_query_error(OPERATION, "failed to read the arguments of selected rows", error))?;

    let position = unique_temp_column_name(&frame, "__algeon_native_row_position");
    let frame = run(context, budget, "dataframe::with_position_column", |_| {
        frame.on(Exec::RETAINED).with_position_column(position.as_str())
    })?;
    let positions = positions_read(&spec, position.as_str())?;
    let mut computed = Vec::<(String, Expr)>::new();
    for (expr, read) in spec.aggr_exprs.iter_mut().zip(positions) {
        let Some(read) = read else { continue };
        expr.filter = None;
        expr.ignore_nulls = false;
        expr.row_position = None;
        let column = if read == Expr::column(position.as_str()) {
            position.clone()
        } else if let Some((name, _)) = computed.iter().find(|(_, other)| *other == read) {
            name.clone()
        } else {
            let name = unique_temp_column_name(&frame, &format!("{position}_{}", computed.len()));
            computed.push((name.clone(), read));
            name
        };
        expr.expr = Expr::column(column);
    }
    let frame = if computed.is_empty() {
        frame
    } else {
        let computed =
            computed.into_iter().map(|(name, read)| Ok((name, lower_expr(&read)?))).collect::<Result<Vec<_>>>()?;
        run(context, budget, "dataframe::with_columns", |_| frame.on(Exec::RETAINED).with_columns(computed))?
    };
    Ok((frame, spec, Some(SelectableRows { arguments, calls })))
}

/// The positions each row-selecting aggregate of `spec` reads, over the column `position` that
/// numbers the rows of the frame. `None` for other functions.
fn positions_read(spec: &AggregateSpec, position: &str) -> Result<Vec<Option<Expr>>> {
    let read = |expr: &AggregateExpr| {
        let row = match &expr.row_position {
            Some(number) => numbered_position(number.clone(), position),
            None => Expr::column(position),
        };
        let argument = lower_column_expr(&expr.expr, OPERATION)?;
        let not_null = expr.ignore_nulls.then(|| Expr::is_not_null(Expr::column(argument)));
        let retained = match (expr.filter.clone(), not_null) {
            (Some(filter), Some(not_null)) => Expr::binary(filter, BinaryOp::And, not_null),
            (Some(retained), None) | (None, Some(retained)) => retained,
            (None, None) => return Ok(row),
        };
        let null = Expr::literal(LiteralValue::Null(position_type(expr)));
        Ok(Expr::case(vec![CaseWhen::new(retained, row)], null))
    };
    spec.aggr_exprs.iter().map(|expr| expr.function.selects_row().then(|| read(expr)).transpose()).collect()
}

fn position_type(expr: &AggregateExpr) -> ArrowDataType {
    if expr.row_position.is_some() { ArrowDataType::Int64 } else { ArrowDataType::Int32 }
}

/// Type and nullability of each column that [`number_selectable_rows`] adds to the frame for
/// `spec`.
pub(super) fn position_columns(spec: &AggregateSpec) -> Result<Vec<(ArrowDataType, bool)>> {
    let position = Expr::column("position");
    let mut read = Vec::new();
    let mut columns = Vec::new();
    for (expr, positions) in spec.aggr_exprs.iter().zip(positions_read(spec, "position")?) {
        let Some(positions) = positions else { continue };
        if columns.is_empty() {
            columns.push((ArrowDataType::Int32, false));
        }
        if positions != position && !read.contains(&positions) {
            columns.push((position_type(expr), expr.filter.is_some() || expr.ignore_nulls));
            read.push(positions);
        }
    }
    Ok(columns)
}

/// `number` above the row position in `position`, as one Int64. Both are not negative.
fn numbered_position(number: Expr, position: &str) -> Expr {
    let int64 = |expr| Expr::cast(expr, ArrowDataType::Int64);
    let high = Expr::binary(int64(number), BinaryOp::Multiply, Expr::literal(LiteralValue::Int64(HIGH_HALF)));
    Expr::binary(high, BinaryOp::Add, int64(Expr::column(position)))
}

/// The row position in the low half of [`numbered_position`].
fn position_of_number(state: &str) -> Expr {
    let low = Expr::literal(LiteralValue::Int64(HIGH_HALF - 1));
    Expr::cast(Expr::binary(Expr::column(state), BinaryOp::BitwiseAnd, low), ArrowDataType::Int32)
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
        for (state, call) in self.calls.iter().enumerate() {
            let Some(call) = call else { continue };
            if shared_row_state_index(spec, state) != state {
                continue;
            }
            let row = WholeGroupStateAliases::for_aggregate_index(state).row();
            if call.numbered {
                let position = lower_expr(&position_of_number(row.as_str()))?;
                frame = run(context, budget, "dataframe::with_columns", |exec| {
                    frame.on(exec).with_columns([(row.as_str(), position)])
                })?;
            }
            let selected = self.calls[state..]
                .iter()
                .enumerate()
                .filter_map(|(offset, call)| Some((state + offset, call.as_ref()?)))
                .filter(|(index, _)| shared_row_state_index(spec, *index) == state)
                .map(|(index, call)| (spec.aggr_exprs[index].alias.as_str(), call.argument.as_str()))
                .collect::<Vec<_>>();
            let columns = selected.iter().map(|(_, argument)| *argument).collect::<BTreeSet<_>>();
            let arguments = self
                .arguments
                .select(columns.into_iter().collect::<Vec<_>>())
                .map_err(|error| cudf_query_error(OPERATION, "failed to read the arguments of selected rows", error))?;
            let positions = frame
                .series(row.as_str())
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
