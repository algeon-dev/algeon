//! Row-group predicates and their evaluation against footer statistics.
//!
//! DataFusion physical filters and native reader predicates both lower to
//! [`RowGroupPruningExpr`]. Evaluation proves that no row of a group makes the
//! predicate true, or keeps the group.

use std::{cmp::Ordering, mem};

use arrow::datatypes::{DataType, TimeUnit};
use parquet::{
    basic::{ConvertedType, LogicalType, TimeUnit as ParquetTimeUnit},
    file::{
        metadata::{ColumnChunkMetaData, RowGroupMetaData},
        statistics::Statistics,
    },
    schema::types::{ColumnDescriptor, SchemaDescriptor},
};
use query_planning::parquet_stats::{integer_statistics_range, leaf_column_chunk, leaf_column_statistics};

/// Comparison between a column and a non-null literal. None of them is true
/// for a null column value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::native) enum ColumnComparison {
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
}

impl ColumnComparison {
    /// The comparison that holds with its operands exchanged.
    pub(in crate::native) fn inverted(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::NotEq => Self::NotEq,
            Self::Lt => Self::Gt,
            Self::LtEq => Self::GtEq,
            Self::Gt => Self::Lt,
            Self::GtEq => Self::LtEq,
        }
    }

    fn may_satisfy<T: PartialOrd>(self, min: T, max: T, literal: T) -> bool {
        match self {
            Self::Eq => min <= literal && literal <= max,
            // Footers may round bounds outward, so equal bounds do not prove
            // that every row holds that value.
            Self::NotEq => true,
            Self::Lt => min < literal,
            Self::LtEq => min <= literal,
            Self::Gt => max > literal,
            Self::GtEq => max >= literal,
        }
    }

    fn float_may_satisfy(self, min: f64, max: f64, literal: f64) -> bool {
        min.is_nan() || max.is_nan() || literal.is_nan() || self.may_satisfy(min, max, literal)
    }
}

#[derive(Debug, Clone)]
pub(in crate::native) enum RowGroupPruningExpr {
    Comparison { column_index: usize, op: ColumnComparison, literal: PruningLiteral },
    InList { column_index: usize, literals: Vec<PruningLiteral> },
    IsNull { column_index: usize },
    IsNotNull { column_index: usize },
    And(Box<RowGroupPruningExpr>, Box<RowGroupPruningExpr>),
    Or(Box<RowGroupPruningExpr>, Box<RowGroupPruningExpr>),
}

/// Literal in the domain its column's statistics are compared in.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::native) enum PruningLiteral {
    Boolean(bool),
    /// `raw * 10^-scale`. Integers have scale zero.
    Exact {
        raw: i128,
        scale: i8,
    },
    /// Date or timestamp in the unit of `data_type`.
    Temporal {
        raw: i64,
        data_type: DataType,
    },
    Float64(f64),
    Bytes(Vec<u8>),
}

impl PruningLiteral {
    pub(in crate::native) fn integer(value: impl Into<i128>) -> Self {
        Self::Exact { raw: value.into(), scale: 0 }
    }

    pub(in crate::native) fn temporal(raw: impl Into<i64>, data_type: DataType) -> Self {
        Self::Temporal { raw: raw.into(), data_type }
    }
}

impl RowGroupPruningExpr {
    /// A literal without a statistics form still rules out groups whose
    /// column holds only nulls.
    pub(in crate::native) fn comparison(
        column_index: usize,
        op: ColumnComparison,
        literal: Option<PruningLiteral>,
    ) -> Self {
        match literal {
            Some(literal) => Self::Comparison { column_index, op, literal },
            None => Self::IsNotNull { column_index },
        }
    }

    /// `literals` leaves out null list members, which match no row. It is
    /// `None` when some member has no statistics form.
    pub(in crate::native) fn in_list(column_index: usize, literals: Option<Vec<PruningLiteral>>) -> Self {
        match literals {
            Some(literals) => Self::InList { column_index, literals },
            None => Self::IsNotNull { column_index },
        }
    }

    /// A conjunction prunes with either side alone when the other has no
    /// row-group form.
    pub(in crate::native) fn conjunction(left: Option<Self>, right: Option<Self>) -> Option<Self> {
        match (left, right) {
            (Some(left), Some(right)) => Some(Self::And(Box::new(left), Box::new(right))),
            (expr, None) | (None, expr) => expr,
        }
    }

    /// A disjunction prunes only when both sides have a row-group form.
    pub(in crate::native) fn disjunction(left: Option<Self>, right: Option<Self>) -> Option<Self> {
        Some(Self::Or(Box::new(left?), Box::new(right?)))
    }

    /// Whether some row of the group may make the predicate true. A group
    /// whose statistics are missing or incomparable is kept.
    pub(in crate::native) fn may_match(&self, row_group: &RowGroupMetaData, schema: &SchemaDescriptor) -> bool {
        self.evaluate(row_group, schema).unwrap_or(true)
    }

    /// `Some(false)` proves that no row matches; `None` means the statistics
    /// do not decide.
    fn evaluate(&self, row_group: &RowGroupMetaData, schema: &SchemaDescriptor) -> Option<bool> {
        match self {
            Self::Comparison { column_index, op, literal } => {
                let column = leaf_column_chunk(row_group, schema, *column_index)?;
                if has_non_null_values(column, row_group) == Some(false) {
                    return Some(false);
                }
                comparison_may_satisfy(column, *op, literal)
            },
            Self::InList { column_index, literals } => {
                let column = leaf_column_chunk(row_group, schema, *column_index)?;
                if has_non_null_values(column, row_group) == Some(false) {
                    return Some(false);
                }
                in_list_may_satisfy(column, literals)
            },
            Self::IsNull { column_index } => {
                Some(leaf_column_statistics(row_group, schema, *column_index)?.null_count_opt()? > 0)
            },
            Self::IsNotNull { column_index } => {
                has_non_null_values(leaf_column_chunk(row_group, schema, *column_index)?, row_group)
            },
            Self::And(left, right) => Some(left.may_match(row_group, schema) && right.may_match(row_group, schema)),
            Self::Or(left, right) => Some(left.may_match(row_group, schema) || right.may_match(row_group, schema)),
        }
    }
}

/// `None` when the footer does not record the column's null count.
fn has_non_null_values(column: &ColumnChunkMetaData, row_group: &RowGroupMetaData) -> Option<bool> {
    let row_count = u64::try_from(row_group.num_rows()).ok()?;
    Some(column.statistics()?.null_count_opt()? < row_count)
}

fn in_list_may_satisfy(column: &ColumnChunkMetaData, literals: &[PruningLiteral]) -> Option<bool> {
    let mut saw_unknown = false;
    for literal in literals {
        match comparison_may_satisfy(column, ColumnComparison::Eq, literal) {
            Some(true) => return Some(true),
            Some(false) => {},
            None => saw_unknown = true,
        }
    }
    (!saw_unknown).then_some(false)
}

fn comparison_may_satisfy(
    column: &ColumnChunkMetaData,
    op: ColumnComparison,
    literal: &PruningLiteral,
) -> Option<bool> {
    let statistics = column.statistics()?;
    match (statistics, literal) {
        (Statistics::Boolean(stats), PruningLiteral::Boolean(literal)) => {
            Some(op.may_satisfy(*stats.min_opt()?, *stats.max_opt()?, *literal))
        },
        (Statistics::Int32(_) | Statistics::Int64(_), PruningLiteral::Exact { raw, scale }) => {
            let range = integer_statistics_range(column)?;
            let literal = rescale_decimal_raw(*raw, *scale, stored_scale(column.column_descr())?)?;
            Some(op.may_satisfy(range.min, range.max, literal))
        },
        (Statistics::Int32(_) | Statistics::Int64(_), PruningLiteral::Temporal { raw, data_type })
            if stores_temporal_type(column.column_descr(), data_type) =>
        {
            let range = integer_statistics_range(column)?;
            Some(op.may_satisfy(range.min, range.max, i128::from(*raw)))
        },
        (Statistics::Float(stats), PruningLiteral::Float64(literal)) => {
            Some(op.float_may_satisfy(f64::from(*stats.min_opt()?), f64::from(*stats.max_opt()?), *literal))
        },
        (Statistics::Double(stats), PruningLiteral::Float64(literal)) => {
            Some(op.float_may_satisfy(*stats.min_opt()?, *stats.max_opt()?, *literal))
        },
        (Statistics::ByteArray(_) | Statistics::FixedLenByteArray(_), PruningLiteral::Exact { raw, scale })
            if is_decimal(column.column_descr()) =>
        {
            let (min, max) = byte_bounds(statistics)?;
            let literal = rescale_decimal_raw(*raw, *scale, stored_scale(column.column_descr())?)?;
            Some(op.may_satisfy(decimal_i128_from_be_bytes(min)?, decimal_i128_from_be_bytes(max)?, literal))
        },
        (Statistics::ByteArray(_), PruningLiteral::Bytes(literal)) => {
            let (min, max) = byte_bounds(statistics)?;
            Some(op.may_satisfy(min, max, literal.as_slice()))
        },
        _ => None,
    }
}

/// Min and max of a byte array column. Writers ordered the deprecated
/// `min`/`max` footer fields by signed bytes, which bounds neither strings
/// nor decimals.
fn byte_bounds(statistics: &Statistics) -> Option<(&[u8], &[u8])> {
    if statistics.is_min_max_deprecated() {
        return None;
    }
    Some((statistics.min_bytes_opt()?, statistics.max_bytes_opt()?))
}

fn is_decimal(column: &ColumnDescriptor) -> bool {
    column.converted_type() == ConvertedType::DECIMAL
}

/// Scale of the values the file stores, which for a decimal can differ from
/// the scale the table declares. Other columns hold whole units.
fn stored_scale(column: &ColumnDescriptor) -> Option<i8> {
    if is_decimal(column) { i8::try_from(column.type_scale()).ok() } else { Some(0) }
}

/// Whether the file stores `data_type` in its own unit. A table can declare
/// another unit, in which its literals do not compare with the raw bounds.
fn stores_temporal_type(column: &ColumnDescriptor, data_type: &DataType) -> bool {
    let stored_unit = match (column.logical_type_ref(), column.converted_type()) {
        (Some(LogicalType::Timestamp(timestamp)), _) => match timestamp.unit {
            ParquetTimeUnit::MILLIS => Some(TimeUnit::Millisecond),
            ParquetTimeUnit::MICROS => Some(TimeUnit::Microsecond),
            ParquetTimeUnit::NANOS => Some(TimeUnit::Nanosecond),
        },
        (_, ConvertedType::TIMESTAMP_MILLIS) => Some(TimeUnit::Millisecond),
        (_, ConvertedType::TIMESTAMP_MICROS) => Some(TimeUnit::Microsecond),
        _ => None,
    };
    match data_type {
        DataType::Date32 => column.converted_type() == ConvertedType::DATE,
        // Parquet has no annotation for these; Arrow writes plain INT64.
        DataType::Date64 | DataType::Timestamp(TimeUnit::Second, _) => {
            column.logical_type_ref().is_none() && column.converted_type() == ConvertedType::NONE
        },
        DataType::Timestamp(unit, _) => stored_unit == Some(*unit),
        _ => false,
    }
}

/// `raw` at another scale, or `None` when that overflows or drops digits.
fn rescale_decimal_raw(raw: i128, source_scale: i8, target_scale: i8) -> Option<i128> {
    let factor = 10_i128.checked_pow(u32::from(target_scale.abs_diff(source_scale)))?;
    match target_scale.cmp(&source_scale) {
        Ordering::Equal => Some(raw),
        Ordering::Greater => raw.checked_mul(factor),
        Ordering::Less => (raw % factor == 0).then_some(raw / factor),
    }
}

fn decimal_i128_from_be_bytes(bytes: &[u8]) -> Option<i128> {
    if bytes.is_empty() || bytes.len() > mem::size_of::<i128>() {
        return None;
    }
    let sign_extension = if bytes[0] & 0x80 == 0 { 0x00 } else { 0xff };
    let mut value = [sign_extension; mem::size_of::<i128>()];
    value[mem::size_of::<i128>() - bytes.len()..].copy_from_slice(bytes);
    Some(i128::from_be_bytes(value))
}

/// Whether a cast keeps every value, so that comparing the cast column equals
/// comparing the stored one.
pub(in crate::native) fn value_preserving_pruning_cast(source_type: &DataType, target_type: &DataType) -> bool {
    if source_type == target_type {
        return true;
    }
    match (integer_type(source_type), integer_type(target_type)) {
        (Some((source_signed, source_bits)), Some((target_signed, target_bits))) => {
            if source_signed == target_signed {
                source_bits <= target_bits
            } else {
                target_signed && source_bits < target_bits
            }
        },
        _ => false,
    }
}

/// Signedness and width of an integer type.
fn integer_type(data_type: &DataType) -> Option<(bool, u8)> {
    match data_type {
        DataType::Int8 => Some((true, 8)),
        DataType::Int16 => Some((true, 16)),
        DataType::Int32 => Some((true, 32)),
        DataType::Int64 => Some((true, 64)),
        DataType::UInt8 => Some((false, 8)),
        DataType::UInt16 => Some((false, 16)),
        DataType::UInt32 => Some((false, 32)),
        DataType::UInt64 => Some((false, 64)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::datatypes::{DataType, TimeUnit};
    use parquet::{
        data_type::{ByteArray, FixedLenByteArray},
        file::{metadata::ColumnChunkMetaData, statistics::Statistics},
        schema::{parser::parse_message_type, types::SchemaDescriptor},
    };

    use super::{ColumnComparison, PruningLiteral, comparison_may_satisfy};

    fn column(field: &str, statistics: Statistics) -> ColumnChunkMetaData {
        let message = parse_message_type(&format!("message schema {{ required {field}; }}")).unwrap();
        let schema = SchemaDescriptor::new(Arc::new(message));
        ColumnChunkMetaData::builder(Arc::clone(&schema.columns()[0])).set_statistics(statistics).build().unwrap()
    }

    fn fixed_bounds(min: &[u8], max: &[u8], deprecated: bool) -> Statistics {
        let bytes = |value: &[u8]| Some(FixedLenByteArray::from(value.to_vec()));
        Statistics::fixed_len_byte_array(bytes(min), bytes(max), None, Some(0), deprecated)
    }

    fn byte_bounds(min: &[u8], max: &[u8], deprecated: bool) -> Statistics {
        let bytes = |value: &[u8]| Some(ByteArray::from(value.to_vec()));
        Statistics::byte_array(bytes(min), bytes(max), None, Some(0), deprecated)
    }

    /// Each column stores -1.50 to 2.00 at scale 2.
    #[test]
    fn decimal_literals_compare_exactly_in_every_storage_type() {
        let (min, max) = ((-150_i128).to_be_bytes(), 200_i128.to_be_bytes());
        let columns = [
            column("int32 k (DECIMAL(9,2))", Statistics::int32(Some(-150), Some(200), None, Some(0), false)),
            column("int64 k (DECIMAL(18,2))", Statistics::int64(Some(-150), Some(200), None, Some(0), false)),
            column("fixed_len_byte_array(16) k (DECIMAL(38,2))", fixed_bounds(&min, &max, false)),
            // Two's complement in the fewest bytes, so min and max differ in length.
            column("binary k (DECIMAL(38,2))", byte_bounds(&[0xff, 0x6a], &[0x00, 0xc8], false)),
        ];
        let cases = [
            (ColumnComparison::Lt, -150, 2, Some(false)),
            (ColumnComparison::LtEq, -150, 2, Some(true)),
            (ColumnComparison::Gt, 2, 0, Some(false)),
            (ColumnComparison::GtEq, 2, 0, Some(true)),
            (ColumnComparison::Eq, 0, 0, Some(true)),
            (ColumnComparison::Eq, 2010, 3, Some(false)),
            // 2.005 has no scale-2 form.
            (ColumnComparison::Gt, 2005, 3, None),
            (ColumnComparison::Gt, i128::MAX, 0, None),
        ];
        for column in &columns {
            for (op, raw, scale, expected) in cases {
                assert_eq!(
                    comparison_may_satisfy(column, op, &PruningLiteral::Exact { raw, scale }),
                    expected,
                    "{:?} {op:?} {raw}e-{scale}",
                    column.column_type(),
                );
            }
        }
    }

    #[test]
    fn temporal_literals_compare_only_in_the_stored_unit() {
        let bounds = || Statistics::int64(Some(5), Some(7), None, Some(0), false);
        let days = || Statistics::int32(Some(5), Some(7), None, Some(0), false);
        let timestamp = |unit| DataType::Timestamp(unit, None);
        let cases = [
            ("int64 k (TIMESTAMP(MILLIS,false))", bounds(), timestamp(TimeUnit::Millisecond), Some(false)),
            ("int64 k (TIMESTAMP_MICROS)", bounds(), timestamp(TimeUnit::Microsecond), Some(false)),
            ("int64 k (TIMESTAMP(NANOS,false))", bounds(), timestamp(TimeUnit::Nanosecond), Some(false)),
            ("int64 k", bounds(), timestamp(TimeUnit::Second), Some(false)),
            ("int32 k (DATE)", days(), DataType::Date32, Some(false)),
            ("int64 k", bounds(), DataType::Date64, Some(false)),
            ("int64 k (TIMESTAMP(MICROS,false))", bounds(), timestamp(TimeUnit::Nanosecond), None),
            ("int64 k", bounds(), timestamp(TimeUnit::Nanosecond), None),
            ("int64 k (TIMESTAMP(MICROS,false))", bounds(), DataType::Date32, None),
            ("int32 k (DATE)", days(), DataType::Date64, None),
        ];
        for (field, statistics, data_type, expected) in cases {
            let literal = PruningLiteral::temporal(8, data_type.clone());
            assert_eq!(
                comparison_may_satisfy(&column(field, statistics), ColumnComparison::Eq, &literal),
                expected,
                "{field} {data_type}"
            );
        }
    }

    #[test]
    fn bounds_that_do_not_order_the_column_are_not_used() {
        let zero = PruningLiteral::Exact { raw: 0, scale: 0 };
        let text = PruningLiteral::Bytes(b"z".to_vec());
        let cases = [
            ("fixed_len_byte_array(1) k (DECIMAL(2,0))", fixed_bounds(&[5], &[7], true), &zero),
            ("binary k (UTF8)", byte_bounds(b"a", b"b", true), &text),
            ("int32 k (INTEGER(32,false))", Statistics::int32(Some(5), Some(7), None, Some(0), true), &zero),
            // Plain bytes hold no number.
            ("fixed_len_byte_array(1) k", fixed_bounds(&[5], &[7], false), &zero),
        ];
        for (field, statistics, literal) in cases {
            let column = column(field, statistics);
            assert_eq!(comparison_may_satisfy(&column, ColumnComparison::Eq, literal), None, "{field}");
        }
    }
}
