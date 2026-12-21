//! DataFusion filters as Iceberg predicates for manifest pruning.
//!
//! Every filter stays in the plan above the scan (the provider reports
//! `Inexact` pushdown), so a filter that cannot be converted only loses
//! pruning. Within an `AND`, a convertible side still prunes on its own;
//! under `NOT` and `OR` both sides must convert, since dropping one side
//! there would widen or narrow the result.
//!
//! Comparisons, `IN` lists and `LIKE 'prefix%'` convert when one side is a
//! top-level column and the other non-null literals. Timestamp and decimal
//! literals convert only to the column's own Iceberg type: binding would
//! otherwise reinterpret a value of another unit, time zone kind or scale.

use std::{ops::Not, sync::Arc};

use datafusion::{
    logical_expr::{Expr, Operator, expr::Like},
    scalar::ScalarValue,
};
use iceberg::{
    expr::{Bind, Predicate, Reference},
    spec::{Datum, PrimitiveType, Schema, SchemaRef},
};

/// The conjunction of the filters that convert and bind to `schema`.
///
/// A filter whose literal does not bind to the column type is dropped, so a
/// type the converter maps imprecisely never fails the scan.
pub(crate) fn filters_to_predicate(filters: &[Expr], schema: &SchemaRef) -> Option<Predicate> {
    filters
        .iter()
        .filter_map(|filter| filter_to_predicate(filter, schema, true))
        .filter(|predicate| predicate.bind(Arc::clone(schema), true).is_ok())
        .reduce(Predicate::and)
}

fn filter_to_predicate(expr: &Expr, schema: &Schema, allow_partial_and: bool) -> Option<Predicate> {
    match expr {
        Expr::BinaryExpr(binary) => match binary.op {
            Operator::And => {
                let left = filter_to_predicate(&binary.left, schema, allow_partial_and);
                let right = filter_to_predicate(&binary.right, schema, allow_partial_and);
                match (left, right) {
                    (Some(left), Some(right)) => Some(left.and(right)),
                    (Some(side), None) | (None, Some(side)) if allow_partial_and => Some(side),
                    _ => None,
                }
            },
            Operator::Or => {
                let left = filter_to_predicate(&binary.left, schema, allow_partial_and)?;
                Some(left.or(filter_to_predicate(&binary.right, schema, allow_partial_and)?))
            },
            Operator::Eq | Operator::NotEq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq => {
                comparison_to_predicate(&binary.left, binary.op, &binary.right, schema).or_else(|| {
                    comparison_to_predicate(&binary.right, reverse_operator(binary.op)?, &binary.left, schema)
                })
            },
            _ => None,
        },
        Expr::Not(expr) => filter_to_predicate(expr, schema, false).map(Not::not),
        Expr::IsNull(expr) => column_name(expr).map(|column| Reference::new(column).is_null()),
        Expr::IsNotNull(expr) => column_name(expr).map(|column| Reference::new(column).is_not_null()),
        Expr::Column(column) => Some(Reference::new(column.name()).equal_to(Datum::bool(true))),
        // DataFusion's simplifier rewrites lists of up to three items as
        // `OR`ed comparisons; longer lists arrive here.
        Expr::InList(in_list) => {
            let column = column_name(&in_list.expr)?;
            let column_type = column_type(schema, column);
            let datums = in_list
                .list
                .iter()
                .map(|item| match item {
                    Expr::Literal(value, _) => scalar_to_datum(value, column_type),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            if datums.is_empty() {
                return None;
            }
            let reference = Reference::new(column);
            Some(if in_list.negated { reference.is_not_in(datums) } else { reference.is_in(datums) })
        },
        Expr::Like(like) => like_to_predicate(like, schema),
        _ => None,
    }
}

fn comparison_to_predicate(left: &Expr, operator: Operator, right: &Expr, schema: &Schema) -> Option<Predicate> {
    let column = column_name(left)?;
    let Expr::Literal(value, _) = right else {
        return None;
    };
    let datum = scalar_to_datum(value, column_type(schema, column))?;
    let reference = Reference::new(column);
    Some(match operator {
        Operator::Eq => reference.equal_to(datum),
        Operator::NotEq => reference.not_equal_to(datum),
        Operator::Lt => reference.less_than(datum),
        Operator::LtEq => reference.less_than_or_equal_to(datum),
        Operator::Gt => reference.greater_than(datum),
        Operator::GtEq => reference.greater_than_or_equal_to(datum),
        _ => return None,
    })
}

/// `column LIKE 'prefix%'` as `STARTS WITH`, for a case-sensitive pattern
/// whose only wildcard is the final `%`.
fn like_to_predicate(like: &Like, schema: &Schema) -> Option<Predicate> {
    let column = column_name(&like.expr)?;
    if like.case_insensitive || column_type(schema, column) != Some(&PrimitiveType::String) {
        return None;
    }
    let Expr::Literal(
        ScalarValue::Utf8(Some(pattern)) | ScalarValue::LargeUtf8(Some(pattern)) | ScalarValue::Utf8View(Some(pattern)),
        _,
    ) = like.pattern.as_ref()
    else {
        return None;
    };
    // DataFusion treats `\` as the escape character when the query names
    // none, so a prefix containing it is not a literal prefix.
    let escape = like.escape_char.unwrap_or('\\');
    let prefix =
        pattern.strip_suffix('%').filter(|prefix| !prefix.is_empty() && !prefix.contains(['%', '_', escape]))?;
    let reference = Reference::new(column);
    let datum = Datum::string(prefix);
    Some(if like.negated { reference.not_starts_with(datum) } else { reference.starts_with(datum) })
}

fn column_name(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Column(column) => Some(column.name()),
        _ => None,
    }
}

fn column_type<'a>(schema: &'a Schema, column: &str) -> Option<&'a PrimitiveType> {
    schema.field_by_name(column)?.field_type.as_primitive_type()
}

/// The Iceberg literal of `value` compared with a column of `column_type`.
fn scalar_to_datum(value: &ScalarValue, column_type: Option<&PrimitiveType>) -> Option<Datum> {
    match value {
        ScalarValue::Boolean(Some(value)) => Some(Datum::bool(*value)),
        ScalarValue::Int8(Some(value)) => Some(Datum::int(i32::from(*value))),
        ScalarValue::Int16(Some(value)) => Some(Datum::int(i32::from(*value))),
        ScalarValue::Int32(Some(value)) => Some(Datum::int(*value)),
        ScalarValue::Int64(Some(value)) => Some(Datum::long(*value)),
        ScalarValue::Float32(Some(value)) if !value.is_nan() => Some(Datum::float(*value)),
        ScalarValue::Float64(Some(value)) if !value.is_nan() => Some(Datum::double(*value)),
        ScalarValue::Utf8(Some(value)) | ScalarValue::LargeUtf8(Some(value)) | ScalarValue::Utf8View(Some(value)) => {
            Some(Datum::string(value))
        },
        ScalarValue::Date32(Some(value)) => Some(Datum::date(*value)),
        // Arrow stores every zoned timestamp as UTC microseconds whatever its
        // zone name, which is the Iceberg `timestamptz` value. A naive
        // timestamp is wall-clock time, the Iceberg `timestamp` value.
        ScalarValue::TimestampMicrosecond(Some(value), zone) => match (zone, column_type?) {
            (None, PrimitiveType::Timestamp) => Some(Datum::timestamp_micros(*value)),
            (Some(_), PrimitiveType::Timestamptz) => Some(Datum::timestamptz_micros(*value)),
            _ => None,
        },
        ScalarValue::Decimal128(Some(mantissa), _, scale) => {
            let PrimitiveType::Decimal { precision, scale: column_scale } = *column_type? else {
                return None;
            };
            let mantissa = rescale_exactly(*mantissa, i32::from(*scale), i32::try_from(column_scale).ok()?)?;
            // The binary single-value form carries the unscaled value exactly;
            // binding then rejects a value beyond the column's precision.
            Datum::try_from_bytes(&mantissa.to_be_bytes(), PrimitiveType::Decimal { precision, scale: column_scale })
                .ok()
        },
        _ => None,
    }
}

/// The unscaled value of `mantissa` at scale `from` expressed at scale `to`,
/// or `None` when that loses digits or overflows.
fn rescale_exactly(mantissa: i128, from: i32, to: i32) -> Option<i128> {
    let factor = 10_i128.checked_pow(to.abs_diff(from))?;
    if to >= from { mantissa.checked_mul(factor) } else { (mantissa % factor == 0).then(|| mantissa / factor) }
}

fn reverse_operator(operator: Operator) -> Option<Operator> {
    match operator {
        Operator::Eq => Some(Operator::Eq),
        Operator::NotEq => Some(Operator::NotEq),
        Operator::Lt => Some(Operator::Gt),
        Operator::LtEq => Some(Operator::GtEq),
        Operator::Gt => Some(Operator::Lt),
        Operator::GtEq => Some(Operator::LtEq),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::{
        logical_expr::{Expr, col, expr::Like, lit},
        scalar::ScalarValue,
    };
    use iceberg::{
        expr::{Predicate, Reference},
        spec::{Datum, NestedField, PrimitiveType, Schema, SchemaRef, Type},
    };

    use super::filters_to_predicate;

    const AMOUNT: PrimitiveType = PrimitiveType::Decimal { precision: 6, scale: 2 };

    fn schema() -> SchemaRef {
        Arc::new(
            Schema::builder()
                .with_fields(vec![
                    NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                    NestedField::optional(2, "name", Type::Primitive(PrimitiveType::String)).into(),
                    NestedField::optional(3, "at", Type::Primitive(PrimitiveType::Timestamp)).into(),
                    NestedField::optional(4, "at_utc", Type::Primitive(PrimitiveType::Timestamptz)).into(),
                    NestedField::optional(5, "amount", Type::Primitive(AMOUNT)).into(),
                ])
                .build()
                .unwrap(),
        )
    }

    fn convert(filter: Expr) -> Option<Predicate> {
        filters_to_predicate(&[filter], &schema())
    }

    fn amount(mantissa: i128) -> Datum {
        Datum::try_from_bytes(&mantissa.to_be_bytes(), AMOUNT).unwrap()
    }

    fn like(pattern: &str, negated: bool, escape_char: Option<char>, case_insensitive: bool) -> Expr {
        Expr::Like(Like::new(negated, Box::new(col("name")), Box::new(lit(pattern)), escape_char, case_insensitive))
    }

    #[test]
    fn a_literal_on_the_left_reverses_the_comparison() {
        let predicate = filters_to_predicate(&[lit(5_i64).lt(col("id"))], &schema()).unwrap();
        assert_eq!(predicate, Reference::new("id").greater_than(Datum::long(5)));
    }

    #[test]
    fn an_and_keeps_its_convertible_side_but_an_or_or_not_needs_both() {
        let unconvertible = col("name").like(lit("%a"));
        let id_filter = col("id").gt_eq(lit(10_i64));
        let and = filters_to_predicate(&[id_filter.clone().and(unconvertible.clone())], &schema()).unwrap();
        assert_eq!(and, Reference::new("id").greater_than_or_equal_to(Datum::long(10)));
        assert!(filters_to_predicate(&[id_filter.clone().or(unconvertible.clone())], &schema()).is_none());
        assert!(filters_to_predicate(&[!(id_filter.and(unconvertible))], &schema()).is_none());
    }

    #[test]
    fn a_filter_whose_literal_does_not_bind_is_dropped_and_the_rest_are_conjoined() {
        let unbindable = col("id").eq(lit(ScalarValue::Utf8(Some("not a number".to_string()))));
        let name = col("name").eq(lit(ScalarValue::Utf8View(Some("ann".to_string()))));
        let id = col("id").is_not_null();
        let predicate = filters_to_predicate(&[unbindable, name, id], &schema()).unwrap();
        assert_eq!(
            predicate,
            Reference::new("name").equal_to(Datum::string("ann")).and(Reference::new("id").is_not_null())
        );
    }

    #[test]
    fn a_timestamp_converts_only_to_a_column_of_the_same_zone_kind_and_unit() {
        let micros = 1_704_153_600_000_000_i64;
        let naive = || lit(ScalarValue::TimestampMicrosecond(Some(micros), None));
        let zoned = || lit(ScalarValue::TimestampMicrosecond(Some(micros), Some("+08:00".into())));
        assert_eq!(
            convert(col("at").gt_eq(naive())),
            Some(Reference::new("at").greater_than_or_equal_to(Datum::timestamp_micros(micros)))
        );
        // The zone name does not change the stored UTC value.
        assert_eq!(
            convert(col("at_utc").lt(zoned())),
            Some(Reference::new("at_utc").less_than(Datum::timestamptz_micros(micros)))
        );
        assert!(convert(col("at").gt_eq(zoned())).is_none());
        assert!(convert(col("at_utc").gt_eq(naive())).is_none());
        assert!(convert(col("at").gt_eq(lit(ScalarValue::TimestampNanosecond(Some(micros * 1_000), None)))).is_none());
    }

    #[test]
    fn a_decimal_converts_at_the_column_scale_only_without_losing_digits() {
        let decimal = |mantissa, precision, scale| lit(ScalarValue::Decimal128(Some(mantissa), precision, scale));
        assert_eq!(
            convert(col("amount").gt(decimal(15, 3, 1))),
            Some(Reference::new("amount").greater_than(amount(150)))
        );
        assert_eq!(
            convert(col("amount").lt_eq(decimal(1_500, 5, 3))),
            Some(Reference::new("amount").less_than_or_equal_to(amount(150)))
        );
        assert!(convert(col("amount").gt(decimal(1_505, 5, 3))).is_none());
        // Beyond the column's precision of 6 the literal does not bind.
        assert!(convert(col("amount").lt(decimal(10_000_000, 8, 2))).is_none());
        assert!(convert(col("id").eq(decimal(15, 3, 1))).is_none());
    }

    #[test]
    fn an_in_list_converts_only_when_every_item_is_a_non_null_literal() {
        let ids = [1_i64, 2, 3, 4];
        let list = || ids.iter().map(|id| lit(*id)).collect::<Vec<_>>();
        let datums = ids.map(Datum::long);
        assert_eq!(convert(col("id").in_list(list(), false)), Some(Reference::new("id").is_in(datums.clone())));
        assert_eq!(convert(col("id").in_list(list(), true)), Some(Reference::new("id").is_not_in(datums)));
        let with_null = list().into_iter().chain([lit(ScalarValue::Int64(None))]).collect();
        assert!(convert(col("id").in_list(with_null, false)).is_none());
        let with_column = list().into_iter().chain([col("id")]).collect();
        assert!(convert(col("id").in_list(with_column, false)).is_none());
    }

    #[test]
    fn like_converts_a_literal_prefix_followed_by_one_trailing_wildcard() {
        let prefix = || Datum::string("ab");
        assert_eq!(convert(like("ab%", false, None, false)), Some(Reference::new("name").starts_with(prefix())));
        assert_eq!(convert(like("ab%", true, None, false)), Some(Reference::new("name").not_starts_with(prefix())));
        for pattern in ["%", "%ab", "a_%", "a%b%", "a\\%%", "ab"] {
            assert!(convert(like(pattern, false, None, false)).is_none(), "{pattern}");
        }
        assert!(convert(like("a#b%", false, Some('#'), false)).is_none());
        assert!(convert(like("ab%", false, None, true)).is_none());
        assert!(convert(col("id").like(lit("1%"))).is_none());
    }

    #[test]
    fn nan_float_literals_do_not_convert() {
        assert!(convert(col("id").eq(lit(f64::NAN))).is_none());
        assert!(convert(col("id").eq(lit(f32::NAN))).is_none());
        assert!(convert(col("id").in_list(vec![lit(1.0_f64), lit(f64::NAN)], false)).is_none());
        assert!(convert(col("id").in_list(vec![lit(1.0_f32), lit(f32::NAN)], true)).is_none());
    }
}
