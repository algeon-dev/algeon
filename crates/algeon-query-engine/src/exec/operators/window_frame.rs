//! Window aggregates whose frame depends on the current row: cumulative `ROWS` and `RANGE`
//! frames, and `ROWS` frames between two finite offsets.

use std::time::Instant;

use arrow::datatypes::SchemaRef as ArrowSchemaRef;
use cudf::{
    Series,
    ops::rolling::{RollingAgg, RollingWindow},
};
use query_planning::{plan::WindowFunction, prepared::avg_argument_cast_type};

use super::{
    AggregateExpr, AggregateFunction, AggregateSpec, ArrowDataType, AvgStateAliases, CudfSortOptions, DataFrame, Exec,
    ExecutionContext, ExecutionMetrics, QueryError, QueryErrorCode, Result, ScanAgg, WindowFrame, WindowNode,
    attach_window_outputs, cast_count_output_columns, cast_reduction_output_columns, col, cudf_dtype_from_arrow_type,
    cudf_query_error, cudf_unsupported_type_error, distinct_names, finalize_avg_output_columns, lit, lit_null,
    lower_column_expr, rank_partition_keys, unique_temp_column_name, when,
};

const OPERATION: &str = "query_engine.window.ordered_aggregate";

/// One aggregate of the window node with the work column that holds its argument.
struct OrderedAggregate {
    expr: AggregateExpr,
    frame: WindowFrame,
    value: String,
    /// Column that is 1 where a floating argument of MIN or MAX is NaN, else 0. The argument
    /// column is NULL on those rows.
    nan_flag: Option<String>,
}

/// Appends every aggregate of `node` whose frame is not the whole partition.
///
/// Builds a narrow work frame (partition keys, ORDER BY keys, arguments and a row index), sorts it
/// by partition and then ORDER BY keys, evaluates each frame over it, and restores the input order
/// with a stable sort on the row index before attaching the results to `frame`. The payload
/// columns of `frame` take part in neither sort.
pub(super) fn execute_ordered_window_aggregates(
    context: &ExecutionContext,
    node: &WindowNode,
    input_schema: &ArrowSchemaRef,
    frame: DataFrame,
    output_schema: &ArrowSchemaRef,
    metrics: &ExecutionMetrics,
) -> Result<DataFrame> {
    if node.spec.order_by.is_empty() {
        return Err(QueryError::new(
            QueryErrorCode::UnsupportedOperator,
            OPERATION,
            "native aggregate windows over an ordered frame require ORDER BY",
        ));
    }
    let exec_runtime = context.runtime()?;
    let overrides = exec_runtime.exec();
    let timer = Instant::now();

    let row_index_name = unique_temp_column_name(&frame, "__algeon_native_window_input_row_index");
    let row_index = frame.on(Exec::RETAINED).row_positions().map_err(work_frame_error)?;
    // The work frame does not outlive this function, so a synthesized global
    // key needs no cleanup.
    let (keyed, partition_keys) =
        rank_partition_keys(context, frame.clone(), &node.spec.partition_by, &mut Vec::new())?;
    let order_keys =
        node.spec.order_by.iter().map(|key| lower_column_expr(&key.expr, OPERATION)).collect::<Result<Vec<_>>>()?;

    // Evaluating the arguments before the sort keeps every payload column of
    // `frame` out of both sorts.
    let mut aggregates = Vec::new();
    let mut argument_columns = Vec::new();
    let mut work_exprs = Vec::new();
    for (index, function) in node.spec.functions.iter().enumerate() {
        let WindowFunction::Aggregate { function, expr, output, frame: window_frame } = function else {
            continue;
        };
        if *window_frame == WindowFrame::WholePartition {
            continue;
        }
        let argument = lower_column_expr(expr, OPERATION)?;
        let input_type = input_schema
            .field_with_name(&argument)
            .map_err(|_error| {
                QueryError::new(QueryErrorCode::InvalidPlan, OPERATION, "window aggregate argument is missing")
                    .with_fact("field", argument.as_str())
            })?
            .data_type();
        let value = unique_temp_column_name(&keyed, &format!("__algeon_native_window_value_{index}"));
        let mut value_expr = col(argument.as_str());
        let mut nan_flag = None;
        match function {
            AggregateFunction::Avg => {
                if let Some(sum_type) = avg_argument_cast_type(input_type) {
                    value_expr = value_expr.cast(cudf_type(&sum_type)?);
                }
            },
            // NaN is the largest value to DataFusion, while a libcudf scan or
            // rolling comparison with NaN is false in both directions.
            AggregateFunction::Min | AggregateFunction::Max if input_type.is_floating() => {
                let is_nan = || col(argument.as_str()).ne(col(argument.as_str()));
                let flag = unique_temp_column_name(&keyed, &format!("__algeon_native_window_nan_{index}"));
                work_exprs.push(when(is_nan()).then(1i32).otherwise(0i32).alias(flag.as_str()));
                value_expr = when(is_nan()).then(lit_null(cudf_type(input_type)?)).otherwise(value_expr);
                nan_flag = Some(flag);
            },
            _ => {},
        }
        work_exprs.push(value_expr.alias(value.as_str()));
        argument_columns.push(argument);
        let expr = AggregateExpr::new(*function, expr.clone(), output.name().clone());
        aggregates.push(OrderedAggregate { expr, frame: *window_frame, value, nan_flag });
    }

    let input_names = distinct_names(partition_keys.iter().chain(&order_keys).chain(&argument_columns).cloned());
    let work_names = aggregates.iter().flat_map(|aggregate| aggregate.nan_flag.iter().chain([&aggregate.value]));
    let sorted_names =
        distinct_names(partition_keys.iter().chain(&order_keys).chain(work_names).chain([&row_index_name]).cloned());
    let mut descending = vec![false; partition_keys.len()];
    let mut nulls_first = vec![false; partition_keys.len()];
    for key in &node.spec.order_by {
        descending.push(key.descending);
        nulls_first.push(key.nulls_first);
    }
    let sort_options = CudfSortOptions::new().with_descending(descending).with_nulls_first(nulls_first);
    let sorted = keyed
        .select(input_names)
        .and_then(|inputs| inputs.with_column(row_index_name.as_str(), row_index))
        .and_then(|inputs| inputs.on(overrides).with_columns(work_exprs))
        .and_then(|valued| valued.select(sorted_names))
        .and_then(|sort_input| {
            sort_input.on(overrides).sort_values(partition_keys.iter().chain(&order_keys), sort_options)
        })
        .map_err(work_frame_error)?;

    let peer_keys = distinct_names(partition_keys.iter().chain(&order_keys).cloned());
    let input = SortedWindowInput::new(sorted, partition_keys, peer_keys, &aggregates)?;
    let mut outputs = input.sorted.select([row_index_name.as_str()]).map_err(work_frame_error)?;
    for (index, aggregate) in aggregates.iter().enumerate() {
        outputs = append_aggregate(&input, outputs, index, aggregate)?;
    }
    let aliases = aggregates.iter().map(|aggregate| aggregate.expr.alias.clone()).collect::<Vec<_>>();
    let spec = AggregateSpec::new(Vec::new(), aggregates.into_iter().map(|aggregate| aggregate.expr).collect());
    outputs = finalize_avg_output_columns(context, outputs, &spec, output_schema)?;
    outputs = cast_reduction_output_columns(outputs, &spec, output_schema)?;
    outputs = cast_count_output_columns(outputs, &spec, output_schema)?;

    let restored = outputs
        .select([&row_index_name].into_iter().chain(&aliases))
        .and_then(|outputs| {
            outputs.on(Exec::RETAINED).sort_values([row_index_name.as_str()], CudfSortOptions::new().with_stable(true))
        })
        .map_err(|error| {
            cudf_query_error(OPERATION, "failed to restore the input order of ordered window aggregates", error)
        })?;
    let output = attach_window_outputs(
        frame,
        &restored,
        &aliases,
        overrides,
        OPERATION,
        "failed to attach ordered window aggregates to the input frame",
    )?;
    metrics.add_operator_time(timer.elapsed());
    Ok(output)
}

fn work_frame_error(error: cudf::Error) -> QueryError {
    cudf_query_error(OPERATION, "failed to sort the arguments of ordered window aggregates", error)
}

fn cudf_type(data_type: &ArrowDataType) -> Result<cudf::DataType> {
    cudf_dtype_from_arrow_type(data_type).map_err(|error| {
        cudf_unsupported_type_error(OPERATION, "window aggregate argument type is not supported", error)
    })
}

/// Appends the value of `aggregate` to `outputs`, or its sum and count state for AVG, which
/// `finalize_avg_output_columns` divides.
fn append_aggregate(
    input: &SortedWindowInput,
    outputs: DataFrame,
    index: usize,
    aggregate: &OrderedAggregate,
) -> Result<DataFrame> {
    let OrderedAggregate { expr, frame, value, nan_flag } = aggregate;
    let alias = expr.alias.as_str();
    let output_error = |error| {
        cudf_query_error(OPERATION, "failed to append an ordered window aggregate", error).with_fact("alias", alias)
    };
    let append =
        |outputs: DataFrame, name: &str, series: Series| outputs.with_column(name, series).map_err(output_error);
    // A bounded frame can hold no row at all, whose count libcudf reports as NULL.
    let append_count = |outputs: DataFrame, name: &str| {
        let outputs = append(outputs, name, input.evaluate(*frame, value, RollingAgg::Count)?)?;
        let count = col(name).cast(cudf::DataType::new(cudf::TypeId::Int64));
        let count = when(col(name).is_null()).then(0i64).otherwise(count);
        outputs.on(Exec::RETAINED).with_columns([count.alias(name)]).map_err(output_error)
    };
    match expr.function {
        AggregateFunction::Count => append_count(outputs, alias),
        AggregateFunction::Avg => {
            let state = AvgStateAliases::for_aggregate_index(index);
            let outputs = append(outputs, state.sum(), input.evaluate(*frame, value, RollingAgg::Sum)?)?;
            append_count(outputs, state.count())
        },
        AggregateFunction::Sum => append(outputs, alias, input.evaluate(*frame, value, RollingAgg::Sum)?),
        AggregateFunction::Min | AggregateFunction::Max => {
            let is_min = expr.function == AggregateFunction::Min;
            let agg = if is_min { RollingAgg::Min } else { RollingAgg::Max };
            let outputs = append(outputs, alias, input.evaluate(*frame, value, agg)?)?;
            let Some(nan_flag) = nan_flag else {
                return Ok(outputs);
            };
            // MAX is NaN when the frame holds one. MIN is NaN only when the
            // frame holds nothing else.
            let nan_count = unique_temp_column_name(&outputs, "__algeon_native_window_nan_count");
            let outputs = append(outputs, &nan_count, input.evaluate(*frame, nan_flag, RollingAgg::Sum)?)?;
            let has_nan = col(nan_count.as_str()).gt(0i32);
            let takes_nan = if is_min { has_nan & col(alias).is_null() } else { has_nan };
            let dtype = outputs.series(alias).and_then(|series| series.dtype()).map_err(output_error)?;
            let result = when(takes_nan).then(lit(f64::NAN).cast(dtype)).otherwise(col(alias));
            outputs.on(Exec::RETAINED).with_columns([result.alias(alias)]).map_err(output_error)
        },
        function => Err(QueryError::new(
            QueryErrorCode::UnsupportedOperator,
            OPERATION,
            "native aggregate window function is unsupported over an ordered frame",
        )
        .with_fact("function", format!("{function:?}"))),
    }
}

/// Window arguments sorted by partition keys and then ORDER BY keys.
struct SortedWindowInput {
    sorted: DataFrame,
    partition_keys: Vec<String>,
    /// For each row, the position of the last row of its peer group. Present when a frame needs it.
    last_peer: Option<Series>,
}

impl SortedWindowInput {
    fn new(
        sorted: DataFrame,
        partition_keys: Vec<String>,
        peer_keys: Vec<String>,
        aggregates: &[OrderedAggregate],
    ) -> Result<Self> {
        let reads_peers =
            aggregates.iter().any(|aggregate| aggregate.frame == WindowFrame::RangeUnboundedPrecedingToCurrent);
        let last_peer = if reads_peers {
            let position = unique_temp_column_name(&sorted, "__algeon_native_window_position");
            let whole_group = RollingWindow { start: None, end: None };
            let last_peer = sorted
                .on(Exec::RETAINED)
                .row_positions()
                .and_then(|positions| sorted.with_column(position.as_str(), positions))
                .and_then(|positioned| {
                    positioned.on(Exec::RETAINED).group_rolling_sorted(
                        &peer_keys,
                        position.as_str(),
                        whole_group,
                        RollingAgg::Max,
                    )
                })
                .map_err(|error| cudf_query_error(OPERATION, "failed to locate the last peer of each row", error))?;
            Some(last_peer)
        } else {
            None
        };
        Ok(Self { sorted, partition_keys, last_peer })
    }

    /// `agg` of the non-null rows of `value` in the frame of each row, aligned to the sorted rows.
    ///
    /// SUM, MIN and MAX are NULL for a frame without a non-null value. COUNT is NULL only for a
    /// frame without rows.
    fn evaluate(&self, frame: WindowFrame, value: &str, agg: RollingAgg) -> Result<Series> {
        match (frame, &self.last_peer) {
            (WindowFrame::Rows { start, end }, _) => {
                let window = RollingWindow { start: Some(start), end: Some(end) };
                self.sorted.on(Exec::RETAINED).group_rolling_sorted(&self.partition_keys, value, window, agg)
            },
            (WindowFrame::RowsUnboundedPrecedingToCurrent, _) => self.cumulative(value, agg),
            // The running value of the last peer covers the whole peer group.
            (WindowFrame::RangeUnboundedPrecedingToCurrent, Some(last_peer)) => {
                self.cumulative(value, agg).and_then(|running| running.on(Exec::RETAINED).gather(last_peer))
            },
            (WindowFrame::RangeUnboundedPrecedingToCurrent, None) | (WindowFrame::WholePartition, _) => {
                return Err(QueryError::new(
                    QueryErrorCode::InvalidPlan,
                    OPERATION,
                    "window frame was not prepared for ordered evaluation",
                )
                .with_fact("frame", format!("{frame:?}")));
            },
        }
        .map_err(|error| {
            cudf_query_error(OPERATION, "failed to evaluate an ordered window frame", error)
                .with_fact("frame", format!("{frame:?}"))
                .with_fact("aggregation", format!("{agg:?}"))
        })
    }

    /// Running aggregate from the start of the partition.
    ///
    /// A libcudf grouped scan is NULL where the row's value is NULL, while a SQL running aggregate
    /// carries the earlier value across it. A second scan counts the non-null values seen so far.
    /// Where that count is positive the output is the forward-filled scan, whose fill source lies
    /// inside the partition because a non-null row of the same partition precedes this one.
    /// Elsewhere the scan's NULL stands.
    fn cumulative(&self, value: &str, agg: RollingAgg) -> cudf::Result<Series> {
        const VALID: &str = "valid";
        const SCAN: &str = "scan";
        const FILLED: &str = "filled";
        let scan = |frame: &DataFrame, value: &str, agg| {
            frame.on(Exec::RETAINED).group_scan_sorted(&self.partition_keys, value, agg)
        };
        let valid = when(col(value).is_null()).then(0i32).otherwise(1i32);
        let valid_name = unique_temp_column_name(&self.sorted, "__algeon_native_window_valid");
        let with_valid = self.sorted.on(Exec::RETAINED).with_columns([valid.alias(valid_name.as_str())])?;
        let seen = scan(&with_valid, &valid_name, ScanAgg::Sum)?;
        let scan_agg = match agg {
            RollingAgg::Count => return Ok(seen),
            RollingAgg::Sum => ScanAgg::Sum,
            RollingAgg::Min => ScanAgg::Min,
            RollingAgg::Max => ScanAgg::Max,
        };
        let scanned = scan(&self.sorted, value, scan_agg)?;
        let filled = scanned.on(Exec::RETAINED).ffill()?;
        let carried = when(col(VALID).gt(0i32)).then(col(FILLED)).otherwise(col(SCAN));
        DataFrame::from_series([(VALID, seen), (SCAN, scanned), (FILLED, filled)])?
            .on(Exec::RETAINED)
            .with_columns([carried.alias(SCAN)])?
            .series(SCAN)
    }
}
