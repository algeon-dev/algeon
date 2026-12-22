//! Parameters of prepared statements: placeholders, their types and the bound
//! values.
//!
//! Bound values are query data, like SQL text. No error, log line or `Debug`
//! output here contains one.

use std::{collections::HashSet, fmt, iter, mem::size_of, ops::ControlFlow, sync::Arc};

use arrow::{
    array::{Array, ArrayRef, RecordBatch},
    compute::{CastOptions, cast_with_options, concat_batches},
    datatypes::{DataType, Field},
};
use arrow_flight::{FlightData, decode::FlightRecordBatchStream};
use datafusion::{
    common::{ParamValues, ScalarValue, tree_node::Transformed},
    error::Result as DataFusionResult,
    logical_expr::Expr,
    optimizer::{ApplyOrder, OptimizerConfig, OptimizerRule},
    sql::{
        parser::{CopyToSource, Statement as DataFusionSqlStatement},
        sqlparser::ast::{Expr as SqlExpr, Value as SqlValue, visit_expressions, visit_expressions_mut},
    },
};
use futures::stream::iter as stream_iter;

use super::{
    DataFusionError, Error, ErrorCode, LogicalPlan, PeekableFlightDataStream, Schema, StreamExt, TryStreamExt,
};
use crate::error::Result;

/// Limit of one parameter row, as received and as stored. A handle stores one
/// row, so the handle limits also bound the stored rows.
const MAX_PARAMETER_ROW_BYTES: usize = 1024 * 1024;

/// The placeholders of one prepared statement, in order. The type is `None`
/// when DataFusion cannot infer it.
#[derive(Debug, Clone, Default)]
pub(super) struct StatementParameters(Vec<Option<DataType>>);

/// One row of values for a prepared statement's placeholders.
pub(in crate::server) struct ParameterBinding(Vec<ScalarValue>);

impl fmt::Debug for ParameterBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ParameterBinding({} values)", self.0.len())
    }
}

fn invalid(operation: &'static str, message: impl Into<String>) -> Error {
    Error::new(ErrorCode::InvalidRequest, operation, message)
}

/// Visits the expressions of an SQL statement, also below the DataFusion
/// statements that contain one, `EXPLAIN` and `COPY`.
fn visit_statement(
    mut statement: &DataFusionSqlStatement,
    visitor: impl FnMut(&SqlExpr) -> ControlFlow<()>,
) -> ControlFlow<()> {
    while let DataFusionSqlStatement::Explain(explain) = statement {
        statement = &explain.statement;
    }
    match statement {
        DataFusionSqlStatement::Statement(statement) => visit_expressions(statement.as_ref(), visitor),
        DataFusionSqlStatement::CopyTo(copy) => match &copy.source {
            CopyToSource::Query(query) => visit_expressions(query.as_ref(), visitor),
            CopyToSource::Relation(_) => ControlFlow::Continue(()),
        },
        _ => ControlFlow::Continue(()),
    }
}

/// [`visit_statement`] for changes.
fn visit_statement_mut(
    mut statement: &mut DataFusionSqlStatement,
    visitor: impl FnMut(&mut SqlExpr) -> ControlFlow<()>,
) -> ControlFlow<()> {
    while let DataFusionSqlStatement::Explain(explain) = statement {
        statement = &mut explain.statement;
    }
    match statement {
        DataFusionSqlStatement::Statement(statement) => visit_expressions_mut(statement.as_mut(), visitor),
        DataFusionSqlStatement::CopyTo(copy) => match &mut copy.source {
            CopyToSource::Query(query) => visit_expressions_mut(query.as_mut(), visitor),
            CopyToSource::Relation(_) => ControlFlow::Continue(()),
        },
        _ => ControlFlow::Continue(()),
    }
}

pub(super) fn has_placeholders(statement: &DataFusionSqlStatement) -> bool {
    visit_statement(statement, |expression| match expression {
        SqlExpr::Value(value) if matches!(value.value, SqlValue::Placeholder(_)) => ControlFlow::Break(()),
        _ => ControlFlow::Continue(()),
    })
    .is_break()
}

/// Rewrites `?` placeholders to `$1`, `$2` and so on in the order of the SQL
/// text, and returns the number of parameters. DataFusion identifies a
/// parameter by its number only.
pub(super) fn number_placeholders(statement: &mut DataFusionSqlStatement, operation: &'static str) -> Result<usize> {
    let mut numbers = HashSet::new();
    let mut positions = Vec::new();
    let named = visit_statement(statement, |expression| {
        if let SqlExpr::Value(value) = expression
            && let SqlValue::Placeholder(name) = &value.value
        {
            match name.strip_prefix('$').map(str::parse::<usize>) {
                Some(Ok(number)) => {
                    numbers.insert(number);
                },
                None if name == "?" => positions.push(value.span.start),
                _ => return ControlFlow::Break(()),
            }
        }
        ControlFlow::Continue(())
    });
    if named.is_break() || (!numbers.is_empty() && !positions.is_empty()) {
        return Err(invalid(operation, "write every placeholder as `?`, or number them `$1`, `$2` and so on"));
    }
    if (1..=numbers.len()).any(|number| !numbers.contains(&number)) {
        return Err(invalid(operation, "placeholders must be numbered from `$1` without gaps"));
    }
    if positions.is_empty() {
        return Ok(numbers.len());
    }
    // The visitor follows the syntax tree, which for example puts LIMIT before
    // OFFSET whatever the text says.
    positions.sort_unstable();
    let _ = visit_statement_mut(statement, |expression| {
        if let SqlExpr::Value(value) = expression
            && matches!(value.value, SqlValue::Placeholder(_))
            && let Ok(index) = positions.binary_search(&value.span.start)
        {
            value.value = SqlValue::Placeholder(placeholder_name(index));
        }
        ControlFlow::Continue(())
    });
    Ok(positions.len())
}

fn placeholder_name(index: usize) -> String {
    format!("${}", index + 1)
}

/// `EXPLAIN GPU` and statements outside `CreatePreparedStatement` take none.
pub(super) fn placeholders_not_accepted(operation: &'static str) -> Error {
    invalid(
        operation,
        "placeholders are accepted only in prepared queries; prepare the statement and bind its parameters, or write the values in the SQL",
    )
}

pub(super) fn reject_ddl_placeholders(
    plan: &LogicalPlan,
    operation: &'static str,
) -> std::result::Result<(), DataFusionError> {
    if matches!(plan, LogicalPlan::Ddl(_)) && !plan.get_parameter_names()?.is_empty() {
        return Err(invalid(operation, "DDL does not accept placeholders; write the values in the SQL").into());
    }
    Ok(())
}

impl StatementParameters {
    /// `count` is the number of placeholders in the SQL text.
    pub(super) fn of_plan(
        plan: &LogicalPlan,
        count: usize,
        operation: &'static str,
    ) -> std::result::Result<Self, DataFusionError> {
        let mut types = plan.get_parameter_fields()?;
        (0..count)
            .map(|index| {
                let name = placeholder_name(index);
                // A planner extension can consume an expression, so a value
                // bound to the plan would not reach it.
                types.remove(&name).map(|field| field.map(|field| field.data_type().clone())).ok_or_else(|| {
                    invalid(operation, format!("a parameter cannot be bound where the statement uses {name}")).into()
                })
            })
            .collect::<std::result::Result<_, _>>()
            .map(Self)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn all_types_are_known(&self) -> bool {
        self.0.iter().all(Option::is_some)
    }

    /// The Flight SQL parameter schema. `Null` stands for an unknown type.
    pub(super) fn schema(&self) -> Schema {
        let fields = self.0.iter().enumerate().map(|(index, data_type)| {
            Field::new(placeholder_name(index), data_type.clone().unwrap_or(DataType::Null), true)
        });
        Schema::new(fields.collect::<Vec<_>>())
    }

    /// Converts the row of a `DoPut` to the placeholder types.
    pub(super) fn bind(
        &self,
        rows: Option<&RecordBatch>,
        operation: &'static str,
    ) -> Result<Option<Arc<ParameterBinding>>> {
        let columns = rows.map_or(&[][..], RecordBatch::columns);
        if columns.len() != self.0.len() {
            return Err(invalid(
                operation,
                format!("the prepared statement takes {} parameters, got {}", self.0.len(), columns.len()),
            ));
        }
        let Some(rows) = rows else {
            return Ok(None);
        };
        if rows.num_rows() != 1 {
            return Err(invalid(operation, format!("bind exactly one parameter row, got {}", rows.num_rows())));
        }
        let values = iter::zip(columns, &self.0)
            .enumerate()
            .map(|(index, (column, expected))| {
                convert(column, expected.as_ref()).ok_or_else(|| {
                    let expected = expected.as_ref().unwrap_or(column.data_type());
                    invalid(
                        operation,
                        format!(
                            "the value of parameter {} has type {} and does not convert to {expected}",
                            placeholder_name(index),
                            column.data_type()
                        ),
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if values.iter().map(ScalarValue::size).sum::<usize>() > MAX_PARAMETER_ROW_BYTES {
            return Err(parameter_row_too_large(operation));
        }
        Ok(Some(Arc::new(ParameterBinding(values))))
    }
}

/// `None` when the value does not convert to `expected`. The Arrow error would
/// quote the value.
///
/// Only a floating-point target may round. Rounding for another target would
/// make a comparison match rows that the value does not match.
fn convert(column: &ArrayRef, expected: Option<&DataType>) -> Option<ScalarValue> {
    let source = column.data_type();
    if column.logical_null_count() > 0 {
        return ScalarValue::try_from(expected.unwrap_or(source)).ok();
    }
    let options = CastOptions { safe: false, ..CastOptions::default() };
    let converted = match expected {
        Some(expected) if expected != source => {
            let converted = cast_with_options(column, expected, &options).ok()?;
            // Text has many spellings of one number or date, so it cannot be
            // compared after a round trip. Parsing it reports invalid text,
            // but rounds a decimal without an error.
            let may_differ = expected.is_floating() || (source.is_string() && !expected.is_decimal());
            if !may_differ && cast_with_options(&converted, source, &options).ok()?.as_ref() != column.as_ref() {
                return None;
            }
            converted
        },
        _ => Arc::clone(column),
    };
    ScalarValue::try_from_array(&converted, 0).ok().map(ScalarValue::compacted)
}

/// Replaces the placeholders of `plan` with the bound values.
pub(super) fn bind_parameters(
    plan: LogicalPlan,
    binding: Option<&ParameterBinding>,
    operation: &'static str,
) -> std::result::Result<LogicalPlan, DataFusionError> {
    match binding {
        Some(binding) => plan.with_param_values(ParamValues::from(binding.0.clone())),
        None if plan.get_parameter_names()?.is_empty() => Ok(plan),
        None => Err(invalid(
            operation,
            "the prepared statement has placeholders without values; bind its parameters with DoPut before executing it",
        )
        .into()),
    }
}

/// Names the computed join keys of a statement with bound values.
///
/// DataFusion evaluates such a key in a projection and names its column after
/// the expression, which shows a bound value. Errors and reports name columns.
#[derive(Debug)]
pub(super) struct NameComputedJoinKeys;

impl OptimizerRule for NameComputedJoinKeys {
    fn name(&self) -> &'static str {
        "algeon_name_computed_join_keys"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::BottomUp)
    }

    fn rewrite(&self, plan: LogicalPlan, _config: &dyn OptimizerConfig) -> DataFusionResult<Transformed<LogicalPlan>> {
        let LogicalPlan::Join(mut join) = plan else {
            return Ok(Transformed::no(plan));
        };
        let mut renamed = false;
        for (index, (left, right)) in join.on.iter_mut().enumerate() {
            for (side, key) in [("left", left), ("right", right)] {
                if !matches!(key, Expr::Column(_) | Expr::Alias(_)) {
                    *key = key.clone().alias(format!("{side} join key {}", index + 1));
                    renamed = true;
                }
            }
        }
        Ok(Transformed::new_transformed(LogicalPlan::Join(join), renamed))
    }
}

/// Reads the parameter rows of a `DoPut`. Returns `None` when the client sent
/// no columns, as some clients do for a statement without parameters.
pub(super) async fn read_parameter_rows(
    mut stream: PeekableFlightDataStream,
    operation: &'static str,
) -> Result<Option<RecordBatch>> {
    let not_readable = || invalid(operation, "the parameters are not a readable Arrow stream");
    let mut messages = Vec::new();
    let mut received = 0;
    while let Some(message) = stream.next().await {
        let message = message.map_err(|error| not_readable().with_source(error))?;
        received += size_of::<FlightData>() + message.data_header.len() + message.data_body.len();
        if received > MAX_PARAMETER_ROW_BYTES {
            return Err(parameter_row_too_large(operation));
        }
        // A message can carry the command alone.
        if !message.data_header.is_empty() {
            messages.push(Ok(message));
        }
    }
    let mut rows = FlightRecordBatchStream::new_from_flight_data(stream_iter(messages));
    let mut decoded = Vec::new();
    while let Some(batch) = rows.try_next().await.map_err(|error| not_readable().with_source(error))? {
        decoded.push(batch);
    }
    let Some(schema) = rows.schema().filter(|schema| !schema.fields().is_empty()) else {
        return Ok(None);
    };
    concat_batches(schema, &decoded).map(Some).map_err(|error| not_readable().with_source(error))
}

fn parameter_row_too_large(operation: &'static str) -> Error {
    invalid(operation, format!("the parameter row is larger than {MAX_PARAMETER_ROW_BYTES} bytes"))
}

#[cfg(test)]
mod tests {
    use arrow::{
        array::{Date32Array, Decimal128Array, Float64Array, Int64Array, NullArray, StringArray},
        datatypes::TimeUnit,
    };

    use super::*;

    #[test]
    fn values_convert_only_when_they_keep_their_meaning() {
        let int = |value| Arc::new(Int64Array::from(vec![value])) as ArrayRef;
        let float = |value| Arc::new(Float64Array::from(vec![value])) as ArrayRef;
        let text = |value| Arc::new(StringArray::from(vec![value])) as ArrayRef;
        let price = DataType::Decimal128(15, 2);
        let decimal = Arc::new(Decimal128Array::from(vec![6]).with_precision_and_scale(2, 2).unwrap()) as ArrayRef;

        for (value, target, expected) in [
            (int(7), DataType::Int32, ScalarValue::Int32(Some(7))),
            (int(7), DataType::Float64, ScalarValue::Float64(Some(7.0))),
            (float(0.1), DataType::Float32, ScalarValue::Float32(Some(0.1))),
            (float(0.06), price.clone(), ScalarValue::Decimal128(Some(6), 15, 2)),
            (decimal, price.clone(), ScalarValue::Decimal128(Some(6), 15, 2)),
            (text("a"), DataType::Utf8View, ScalarValue::Utf8View(Some("a".to_string()))),
            (text("1970-01-02"), DataType::Date32, ScalarValue::Date32(Some(1))),
            (Arc::new(NullArray::new(1)), DataType::Int64, ScalarValue::Int64(None)),
        ] {
            assert_eq!(convert(&value, Some(&target)), Some(expected), "{target}");
        }
        let midday = ScalarValue::TimestampSecond(Some(43_200), None).to_array().unwrap();
        for (value, target) in [
            (int(1 << 40), DataType::Int32),
            (float(3.7), DataType::Int64),
            (float(0.055), price.clone()),
            (text("1.239"), price),
            (text("tomorrow"), DataType::Timestamp(TimeUnit::Nanosecond, None)),
            (midday, DataType::Date32),
            (Arc::new(Date32Array::from(vec![1])), DataType::Boolean),
        ] {
            assert_eq!(convert(&value, Some(&target)), None, "{} to {target}", value.data_type());
        }
    }

    #[test]
    fn debug_output_omits_the_values() {
        let binding = ParameterBinding(vec![ScalarValue::from("secret-value")]);
        assert_eq!(format!("{binding:?}"), "ParameterBinding(1 values)");
    }
}
