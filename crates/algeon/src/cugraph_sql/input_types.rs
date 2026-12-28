//! Type rules for the relation columns of a cuGraph call.
//!
//! SQL planning and `gpu_validate_call` convert the inputs of a call here
//! before the schema checks run. A conversion to `Int64` or `Float64` happens
//! only when the new type represents every value of the column. The checks
//! reject the columns left over, which still have the type the caller gave
//! them.
//!
//! The converted column is what the plan feeds to the graph. Personalized
//! PageRank then reads personalization values in the type of the edge weights,
//! which is `Float32` for `Float32` weights and for a graph without weights.

use std::f64::consts::LOG2_10;

use arrow::datatypes::DataType;
use datafusion::{
    common::{Column, Result as DataFusionResult, ScalarValue, TableReference},
    logical_expr::{Distinct, Expr, LogicalPlan, LogicalPlanBuilder, cast},
};
use query_planning::plan::GraphWeightDomain;

use super::{
    CUGRAPH_EDGE_WEIGHT_COLUMN, CugraphAlgorithm, CugraphRelationRole, CugraphVertexIdDomain,
    definitions::CugraphRelationColumnType,
    error::weight_out_of_range,
    logical::relation_columns,
    types::{NUMERIC_VERTEX_DTYPES, is_numeric_vertex_dtype},
};

/// Types cuGraph reads as edge weights and vertex values.
pub(super) const FLOAT_VALUE_DTYPES: [DataType; 2] = [DataType::Float32, DataType::Float64];

/// Integer types whose every value `Float64` represents exactly.
pub(super) const EXACT_INTEGER_VALUE_DTYPES: [DataType; 6] =
    [DataType::Int8, DataType::Int16, DataType::Int32, DataType::UInt8, DataType::UInt16, DataType::UInt32];

/// Converts the relation columns of a call to the types its graph reads.
///
/// Vertex and edge ID columns that mix `Int32` and `Int64` all become `Int64`.
/// A weight or value column becomes `Float64` when it has one of the
/// [`EXACT_INTEGER_VALUE_DTYPES`], or when it is an `Int64` or `UInt64` literal
/// that `Float64` represents exactly.
///
/// The edge weights are rejected here when all of them are literals outside the
/// weights the algorithm accepts. The execution engine checks every other
/// weight column.
///
/// DataFusion plans a view as its definition under an alias. `is_view` tells
/// such an alias from a subquery or CTE: a view is judged by its schema, so a
/// literal in its definition does not count.
pub(super) fn convert_inputs(
    algorithm: CugraphAlgorithm,
    inputs: Vec<LogicalPlan>,
    roles: &[CugraphRelationRole],
    is_view: &dyn Fn(&TableReference, &LogicalPlan) -> bool,
) -> DataFusionResult<Vec<LogicalPlan>> {
    let widens_ids = widens_integer_ids(algorithm, &inputs, roles);
    let restricts_weights = algorithm.native_algorithm().definition().weight_domain() != GraphWeightDomain::Any;
    roles
        .iter()
        .zip(inputs)
        .map(|(role, input)| {
            let targets = input
                .schema()
                .fields()
                .iter()
                .enumerate()
                .map(|(index, field)| match (column_type(algorithm, *role, field.name())?, field.data_type()) {
                    (CugraphRelationColumnType::VertexId | CugraphRelationColumnType::EdgeId, DataType::Int32) => {
                        widens_ids.then_some(DataType::Int64)
                    },
                    (CugraphRelationColumnType::Numeric, data_type) => (EXACT_INTEGER_VALUE_DTYPES.contains(data_type)
                        || holds_exact_literals(&input, index, is_view))
                    .then_some(DataType::Float64),
                    _ => None,
                })
                .collect::<Vec<_>>();
            if restricts_weights
                && *role == CugraphRelationRole::Edges
                && let Some(index) = input.schema().index_of_column_by_name(None, CUGRAPH_EDGE_WEIGHT_COLUMN)
                && (targets[index].is_some() || FLOAT_VALUE_DTYPES.contains(input.schema().field(index).data_type()))
                && every_row_is_literal(&input, index, is_view, &is_negative_or_nan)
            {
                return Err(weight_out_of_range(algorithm).into());
            }
            if targets.iter().all(Option::is_none) {
                return Ok(input);
            }
            // A converted column keeps its qualifier and name, which the edge
            // sort keys refer to.
            let columns = input
                .schema()
                .iter()
                .zip(targets)
                .map(|((qualifier, field), target)| {
                    let column = Expr::Column(Column::from((qualifier, field)));
                    match target {
                        Some(target) => cast(column, target).alias_qualified(qualifier.cloned(), field.name()),
                        None => column,
                    }
                })
                .collect::<Vec<_>>();
            LogicalPlanBuilder::from(input).project(columns)?.build()
        })
        .collect()
}

fn column_type(
    algorithm: CugraphAlgorithm,
    role: CugraphRelationRole,
    name: &str,
) -> Option<CugraphRelationColumnType> {
    relation_columns(algorithm, role)?.iter().find(|column| column.name == name).map(|column| column.column_type)
}

/// Whether the integer IDs of a call mix `Int32` and `Int64`.
///
/// cuGraph stores edge IDs in the vertex type, so a wide edge ID widens the
/// vertices too. It does not when the algorithm maps `Int64` vertices through a
/// codebook, which has no edge IDs. Edges without integer endpoints keep every
/// ID column as it is.
fn widens_integer_ids(algorithm: CugraphAlgorithm, inputs: &[LogicalPlan], roles: &[CugraphRelationRole]) -> bool {
    let ids = roles
        .iter()
        .zip(inputs)
        .flat_map(|(role, input)| {
            input
                .schema()
                .fields()
                .iter()
                .filter_map(|field| Some((*role, column_type(algorithm, *role, field.name())?, field.data_type())))
        })
        .collect::<Vec<_>>();
    let integer_endpoints = ids
        .iter()
        .filter(|(role, column_type, _)| {
            *role == CugraphRelationRole::Edges && *column_type == CugraphRelationColumnType::VertexId
        })
        .all(|(_, _, data_type)| is_numeric_vertex_dtype(data_type));
    let has_id = |wanted: DataType, edge_ids: bool| {
        ids.iter().any(|(_, column_type, data_type)| {
            **data_type == wanted
                && (*column_type == CugraphRelationColumnType::VertexId
                    || edge_ids && *column_type == CugraphRelationColumnType::EdgeId)
        })
    };
    integer_endpoints
        && has_id(DataType::Int32, true)
        && has_id(DataType::Int64, !CugraphVertexIdDomain::Int64.requires_mapping(algorithm))
}

/// Whether `index` is an `Int64` or `UInt64` column whose every row comes from
/// an integer literal that `Float64` represents exactly.
fn holds_exact_literals(
    plan: &LogicalPlan,
    index: usize,
    is_view: &dyn Fn(&TableReference, &LogicalPlan) -> bool,
) -> bool {
    matches!(plan.schema().field(index).data_type(), DataType::Int64 | DataType::UInt64)
        && every_row_is_literal(plan, index, is_view, &|expr| match expr {
            Expr::Literal(ScalarValue::Int64(Some(value)), _) => float64_represents(value.unsigned_abs()),
            Expr::Literal(ScalarValue::UInt64(Some(value)), _) => float64_represents(*value),
            _ => false,
        })
}

/// Whether `expr` is a constant below zero or NaN.
fn is_negative_or_nan(expr: &Expr) -> bool {
    fn constant(expr: &Expr) -> Option<ScalarValue> {
        match expr {
            Expr::Literal(value, _) => Some(value.clone()),
            Expr::Negative(inner) => constant(inner)?.arithmetic_negate().ok(),
            Expr::Cast(cast) => constant(&cast.expr)?.cast_to(cast.field.data_type()).ok(),
            _ => None,
        }
    }
    let value = constant(expr).and_then(|value| value.cast_to(&DataType::Float64).ok());
    matches!(value, Some(ScalarValue::Float64(Some(value))) if value < 0.0 || value.is_nan())
}

/// Whether every row of column `index` comes from an expression that satisfies
/// `accepts`.
///
/// The search follows columns and aliases, through operators that only select,
/// reorder or append rows, to a select list or `VALUES`. It stops at a view.
fn every_row_is_literal(
    plan: &LogicalPlan,
    index: usize,
    is_view: &dyn Fn(&TableReference, &LogicalPlan) -> bool,
    accepts: &dyn Fn(&Expr) -> bool,
) -> bool {
    let holds = |input: &LogicalPlan, index| every_row_is_literal(input, index, is_view, accepts);
    match plan {
        LogicalPlan::Projection(projection) => projection.expr.get(index).is_some_and(|expr| {
            let mut expr = expr;
            while let Expr::Alias(alias) = expr {
                expr = &alias.expr;
            }
            match expr {
                Expr::Column(column) => projection
                    .input
                    .schema()
                    .maybe_index_of_column(column)
                    .is_some_and(|index| holds(&projection.input, index)),
                expr => accepts(expr),
            }
        }),
        LogicalPlan::Values(values) => values.values.iter().all(|row| row.get(index).is_some_and(accepts)),
        LogicalPlan::SubqueryAlias(alias) => !is_view(&alias.alias, &alias.input) && holds(&alias.input, index),
        LogicalPlan::Filter(filter) => holds(&filter.input, index),
        LogicalPlan::Sort(sort) => holds(&sort.input, index),
        LogicalPlan::Limit(limit) => holds(&limit.input, index),
        LogicalPlan::Distinct(Distinct::All(input)) => holds(input, index),
        LogicalPlan::Union(union) => union.inputs.iter().all(|input| holds(input, index)),
        _ => false,
    }
}

/// Whether `Float64` has a value equal to the integer `magnitude`: its
/// significant bits, without trailing zeros, fit the significand. A round trip
/// through `f64` cannot decide this, because the cast back saturates.
const fn float64_represents(magnitude: u64) -> bool {
    magnitude == 0 || u64::BITS - magnitude.leading_zeros() - magnitude.trailing_zeros() <= f64::MANTISSA_DIGITS
}

/// Types a weight or value column is accepted by, whatever its values.
pub(super) fn accepted_value_dtypes() -> Vec<DataType> {
    EXACT_INTEGER_VALUE_DTYPES.into_iter().chain(FLOAT_VALUE_DTYPES).collect()
}

/// Types an edge ID is accepted by beside integer vertices.
///
/// An `Int64` edge ID widens `Int32` vertices to `Int64`. An algorithm that maps
/// `Int64` vertices through a codebook would then have no edge IDs, so it
/// accepts only `Int32`.
pub(super) fn accepted_edge_id_dtypes(algorithm: CugraphAlgorithm) -> &'static [DataType] {
    if CugraphVertexIdDomain::Int64.requires_mapping(algorithm) { &[DataType::Int32] } else { &NUMERIC_VERTEX_DTYPES }
}

/// Whether a cast of the numeric type `actual` to at least one of the
/// `expected` types can change a value. `None` when `actual` is not numeric or
/// no type is expected.
pub(super) fn cast_can_change_values(actual: &DataType, expected: &[DataType]) -> Option<bool> {
    (actual.is_numeric() && !expected.is_empty())
        .then(|| !expected.iter().all(|target| holds_every_value(actual, target)))
}

fn holds_every_value(source: &DataType, target: &DataType) -> bool {
    if source == target || target.is_string() {
        return true;
    }
    match (integer_range(source), target) {
        (Some((bits, _)), DataType::Float32) => bits <= f32::MANTISSA_DIGITS,
        (Some((bits, _)), DataType::Float64) => bits <= f64::MANTISSA_DIGITS,
        (Some((bits, signed)), target) => integer_range(target)
            .is_some_and(|(target_bits, target_signed)| bits <= target_bits && (target_signed || !signed)),
        (None, DataType::Float32) => source == &DataType::Float16,
        (None, DataType::Float64) => matches!(source, DataType::Float16 | DataType::Float32),
        (None, _) => false,
    }
}

/// The magnitude bits and signedness of a type that stores only integers.
fn integer_range(data_type: &DataType) -> Option<(u32, bool)> {
    match data_type {
        DataType::Int8 => Some((7, true)),
        DataType::Int16 => Some((15, true)),
        DataType::Int32 => Some((31, true)),
        DataType::Int64 => Some((63, true)),
        DataType::UInt8 => Some((8, false)),
        DataType::UInt16 => Some((16, false)),
        DataType::UInt32 => Some((32, false)),
        DataType::UInt64 => Some((64, false)),
        DataType::Decimal32(precision, 0)
        | DataType::Decimal64(precision, 0)
        | DataType::Decimal128(precision, 0)
        | DataType::Decimal256(precision, 0) => {
            // 10^precision is no power of two, so this rounds up to the bits of
            // the largest value, 10^precision - 1.
            Some(((f64::from(*precision) * LOG2_10).ceil() as u32, true))
        },
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use arrow::datatypes::DataType;

    use super::{FLOAT_VALUE_DTYPES, cast_can_change_values, float64_represents};

    #[test]
    fn float64_represents_an_integer_with_at_most_53_significant_bits() {
        const LIMIT: u64 = 1 << 53;
        for (magnitude, exact) in [
            (0, true),
            (1, true),
            (LIMIT - 1, true),
            (LIMIT, true),
            (LIMIT + 1, false),
            (LIMIT + 2, true),
            (LIMIT + 3, false),
            (i64::MAX.unsigned_abs(), false),
            (i64::MIN.unsigned_abs(), true),
            (u64::MAX - 2047, true),
            (u64::MAX, false),
        ] {
            assert_eq!(float64_represents(magnitude), exact, "{magnitude}");
        }
    }

    #[test]
    fn a_cast_can_change_values_when_one_expected_type_does_not_hold_them_all() {
        let values = FLOAT_VALUE_DTYPES.to_vec();
        for (actual, targets, expected) in [
            (DataType::Int64, values.clone(), Some(true)),
            (DataType::UInt64, values.clone(), Some(true)),
            // `Float64` holds every value of these two types and `Float32` does not.
            (DataType::Decimal128(15, 0), values.clone(), Some(true)),
            (DataType::Decimal128(15, 0), vec![DataType::Float64], Some(false)),
            (DataType::Decimal128(16, 0), vec![DataType::Float64], Some(true)),
            (DataType::Decimal128(7, 0), values.clone(), Some(false)),
            // 16777217 fits this type and not `Float32`.
            (DataType::Decimal128(10, 0), values.clone(), Some(true)),
            (DataType::Decimal128(10, 2), values.clone(), Some(true)),
            (DataType::Utf8, values, None),
            (DataType::Int32, vec![DataType::Float32], Some(true)),
            (DataType::Int16, vec![DataType::Float32], Some(false)),
            (DataType::Float64, vec![DataType::Float32], Some(true)),
            (DataType::Int64, vec![DataType::Int32], Some(true)),
            (DataType::UInt32, vec![DataType::Int32], Some(true)),
            (DataType::UInt32, vec![DataType::Int32, DataType::Int64], Some(true)),
            (DataType::UInt16, vec![DataType::Int32, DataType::Int64], Some(false)),
            (DataType::Float64, vec![DataType::Int32, DataType::Int64, DataType::Utf8], Some(true)),
            (DataType::Int64, vec![DataType::Utf8, DataType::LargeUtf8], Some(false)),
            (DataType::Int64, vec![], None),
        ] {
            assert_eq!(cast_can_change_values(&actual, &targets), expected, "{actual} to {targets:?}");
        }
    }
}
