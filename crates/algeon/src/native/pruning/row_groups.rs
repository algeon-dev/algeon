use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion::execution::object_store::ObjectStoreUrl;
use query_planning::parquet_stats::ascii_prefix_upper_bound;

use super::{
    BinaryExpr, CastExpr, CoalescedLocalParquetFile, Column, ColumnComparison, FileScanConfig, FileSource, FilterExec,
    InListExpr, IsNotNullExpr, IsNullExpr, LikeExpr, Literal, NotExpr, Operator, ParquetSource, PartitionedFile,
    PhysicalExpr, PruningLiteral, RowGroupPruningExpr, ScalarValue, SchemaRef, filter_on_scan_input,
    has_only_native_file_extensions, object_parquet_footer, scan_predicate_without_dynamic_filter_hints,
    validate_pruning_only_parquet_predicate, value_preserving_pruning_cast,
};
use crate::native::source::native_physical_file_schema;

pub(in crate::native) fn metadata_row_group_selections(
    coalesced_files: &[CoalescedLocalParquetFile<'_>],
    file_scan: &FileScanConfig,
    parquet_source: &ParquetSource,
    filter: Option<&FilterExec>,
    source_schema: &SchemaRef,
) -> Option<Vec<Vec<usize>>> {
    let files = coalesced_files.iter().map(|file| file.file).collect::<Vec<_>>();
    if files.is_empty()
        || file_scan.expr_adapter_factory.is_some()
        || file_scan.limit.is_some()
        || file_scan.preserves_file_order()
        || files.iter().any(|file| !has_only_native_file_extensions(file) || file.ordering.is_some())
    {
        return None;
    }
    // The filter above the scan selects the rows; without one, the scan
    // predicate does, as DataFusion plans it with Parquet filter pushdown on.
    let row_predicate = match filter {
        Some(filter) => {
            if parquet_source.filter().is_some()
                && validate_pruning_only_parquet_predicate(parquet_source, Some(filter), source_schema).is_err()
            {
                return None;
            }
            filter_on_scan_input(parquet_source, filter)?
        },
        None => scan_predicate_without_dynamic_filter_hints(&parquet_source.filter()?)?,
    };
    // Footer statistics are addressed by physical column position, which the
    // footer schema gives; DataFusion's file schema may order columns otherwise.
    let physical_schema = native_physical_file_schema(file_scan).ok()?;
    let predicate = row_group_pruning_expr(&row_predicate, &physical_schema.columns)?;
    let selections = files
        .iter()
        .map(|file| metadata_row_group_selection(&file_scan.object_store_url, file, &predicate))
        .collect::<Option<Vec<_>>>()?;
    let selected_row_groups = selections.iter().map(|selection| selection.row_groups.len()).sum::<usize>();
    let total_row_groups = selections.iter().map(|selection| selection.total_row_groups).sum::<usize>();
    // Zero selected row groups stays an explicit empty selection per file;
    // `None` would read every row group.
    if selected_row_groups < total_row_groups {
        Some(selections.into_iter().map(|selection| selection.row_groups).collect())
    } else {
        None
    }
}

#[derive(Debug, Clone)]
struct MetadataRowGroupSelection {
    row_groups: Vec<usize>,
    total_row_groups: usize,
}

fn metadata_row_group_selection(
    object_store_url: &ObjectStoreUrl,
    file: &PartitionedFile,
    predicate: &RowGroupPruningExpr,
) -> Option<MetadataRowGroupSelection> {
    let metadata = object_parquet_footer(object_store_url, &file.object_meta).ok()?;
    let schema = metadata.file_metadata().schema_descr();
    let total_row_groups = metadata.num_row_groups();
    if total_row_groups == 0 {
        return None;
    }
    let row_groups = metadata
        .row_groups()
        .iter()
        .enumerate()
        .filter_map(|(index, row_group)| predicate.may_match(row_group, schema).then_some(index))
        .collect();
    Some(MetadataRowGroupSelection { row_groups, total_row_groups })
}

#[derive(Debug, Clone)]
struct PruningColumn {
    column_index: usize,
    data_type: DataType,
}

fn row_group_pruning_expr(expr: &Arc<dyn PhysicalExpr>, file_schema: &SchemaRef) -> Option<RowGroupPruningExpr> {
    if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
        let column = pruning_column(is_null.arg(), file_schema)?;
        return Some(RowGroupPruningExpr::IsNull { column_index: column.column_index });
    }
    if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
        let column = pruning_column(is_not_null.arg(), file_schema)?;
        return Some(RowGroupPruningExpr::IsNotNull { column_index: column.column_index });
    }
    if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
        if in_list.negated() {
            return None;
        }
        let column = pruning_column(in_list.expr(), file_schema)?;
        let mut values = Vec::with_capacity(in_list.list().len());
        for expr in in_list.list() {
            let value = expr.downcast_ref::<Literal>()?.value();
            if !value.is_null() {
                values.push(value);
            }
        }
        let literals = values.into_iter().map(|value| pruning_literal(value, &column.data_type)).collect();
        return Some(RowGroupPruningExpr::in_list(column.column_index, literals));
    }
    if let Some(like) = expr.downcast_ref::<LikeExpr>() {
        return prefix_pattern_predicate(like, file_schema);
    }
    // DataFusion simplifies `flag = true` to `flag` and `flag = false` to
    // `NOT flag`.
    if let Some(not) = expr.downcast_ref::<NotExpr>() {
        return boolean_column_predicate(not.arg(), false, file_schema);
    }
    let Some(binary) = expr.downcast_ref::<BinaryExpr>() else {
        return boolean_column_predicate(expr, true, file_schema);
    };
    match binary.op() {
        Operator::And => {
            return RowGroupPruningExpr::conjunction(
                row_group_pruning_expr(binary.left(), file_schema),
                row_group_pruning_expr(binary.right(), file_schema),
            );
        },
        Operator::Or => {
            return RowGroupPruningExpr::disjunction(
                row_group_pruning_expr(binary.left(), file_schema),
                row_group_pruning_expr(binary.right(), file_schema),
            );
        },
        _ => {},
    }
    let op = column_comparison(*binary.op())?;
    let (column, literal, op) = match binary.right().downcast_ref::<Literal>() {
        Some(literal) => (binary.left(), literal, op),
        None => (binary.right(), binary.left().downcast_ref::<Literal>()?, op.inverted()),
    };
    let column = pruning_column(column, file_schema)?;
    let literal = pruning_literal(literal.value(), &column.data_type);
    Some(RowGroupPruningExpr::comparison(column.column_index, op, literal))
}

/// `column LIKE 'prefix%'` as the range of strings that start with `prefix`.
///
/// Only a case-sensitive pattern of ASCII characters whose one wildcard is the
/// final `%` has that form. DataFusion plans no escape character other than
/// `\`, so a prefix without one is literal.
fn prefix_pattern_predicate(like: &LikeExpr, file_schema: &SchemaRef) -> Option<RowGroupPruningExpr> {
    if like.negated() || like.case_insensitive() {
        return None;
    }
    let pattern = like.pattern().downcast_ref::<Literal>()?.value().try_as_str()??;
    let prefix = pattern.strip_suffix('%').filter(|prefix| !prefix.contains(['%', '_', '\\']))?;
    let upper_bound = ascii_prefix_upper_bound(prefix)?;
    let column = pruning_column(like.expr(), file_schema)?;
    let bound = |op, value: &str| {
        let literal = pruning_literal(&ScalarValue::from(value), &column.data_type);
        RowGroupPruningExpr::comparison(column.column_index, op, literal)
    };
    RowGroupPruningExpr::conjunction(
        Some(bound(ColumnComparison::GtEq, prefix)),
        Some(bound(ColumnComparison::Lt, &upper_bound)),
    )
}

fn boolean_column_predicate(
    expr: &Arc<dyn PhysicalExpr>,
    value: bool,
    file_schema: &SchemaRef,
) -> Option<RowGroupPruningExpr> {
    let column = pruning_column(expr, file_schema)?;
    (column.data_type == DataType::Boolean).then(|| {
        RowGroupPruningExpr::comparison(column.column_index, ColumnComparison::Eq, Some(PruningLiteral::Boolean(value)))
    })
}

fn column_comparison(op: Operator) -> Option<ColumnComparison> {
    match op {
        Operator::Eq => Some(ColumnComparison::Eq),
        Operator::NotEq => Some(ColumnComparison::NotEq),
        Operator::Lt => Some(ColumnComparison::Lt),
        Operator::LtEq => Some(ColumnComparison::LtEq),
        Operator::Gt => Some(ColumnComparison::Gt),
        Operator::GtEq => Some(ColumnComparison::GtEq),
        _ => None,
    }
}

fn pruning_column(expr: &Arc<dyn PhysicalExpr>, file_schema: &SchemaRef) -> Option<PruningColumn> {
    if let Some(cast) = expr.downcast_ref::<CastExpr>() {
        let column = pruning_column(cast.expr(), file_schema)?;
        if value_preserving_pruning_cast(&column.data_type, cast.cast_type()) {
            return Some(PruningColumn { data_type: cast.cast_type().clone(), ..column });
        }
        return None;
    }
    let column = expr.downcast_ref::<Column>()?;
    let column_index = file_schema.index_of(column.name()).ok()?;
    let data_type = file_schema.field(column_index).data_type().clone();
    Some(PruningColumn { column_index, data_type })
}

fn pruning_literal(value: &ScalarValue, column_type: &DataType) -> Option<PruningLiteral> {
    match value {
        ScalarValue::Boolean(Some(value)) => Some(PruningLiteral::Boolean(*value)),
        ScalarValue::Int8(Some(value)) => Some(PruningLiteral::integer(*value)),
        ScalarValue::Int16(Some(value)) => Some(PruningLiteral::integer(*value)),
        ScalarValue::Int32(Some(value)) => Some(PruningLiteral::integer(*value)),
        ScalarValue::Int64(Some(value)) => Some(PruningLiteral::integer(*value)),
        ScalarValue::UInt8(Some(value)) => Some(PruningLiteral::integer(*value)),
        ScalarValue::UInt16(Some(value)) => Some(PruningLiteral::integer(*value)),
        ScalarValue::UInt32(Some(value)) => Some(PruningLiteral::integer(*value)),
        ScalarValue::UInt64(Some(value)) => Some(PruningLiteral::integer(*value)),
        ScalarValue::Decimal32(Some(raw), _, scale) => {
            Some(PruningLiteral::Exact { raw: (*raw).into(), scale: *scale })
        },
        ScalarValue::Decimal64(Some(raw), _, scale) => {
            Some(PruningLiteral::Exact { raw: (*raw).into(), scale: *scale })
        },
        ScalarValue::Decimal128(Some(raw), _, scale) => Some(PruningLiteral::Exact { raw: *raw, scale: *scale }),
        ScalarValue::Date32(Some(raw)) => Some(PruningLiteral::temporal(*raw, value.data_type())),
        ScalarValue::Date64(Some(raw)) => Some(PruningLiteral::temporal(*raw, value.data_type())),
        ScalarValue::TimestampSecond(Some(raw), None)
        | ScalarValue::TimestampMillisecond(Some(raw), None)
        | ScalarValue::TimestampMicrosecond(Some(raw), None)
        | ScalarValue::TimestampNanosecond(Some(raw), None) => Some(PruningLiteral::temporal(*raw, value.data_type())),
        ScalarValue::Float32(Some(value)) => Some(PruningLiteral::Float64(f64::from(*value))),
        ScalarValue::Float64(Some(value)) => Some(PruningLiteral::Float64(*value)),
        ScalarValue::Utf8(Some(value)) | ScalarValue::LargeUtf8(Some(value)) | ScalarValue::Utf8View(Some(value))
            if matches!(column_type, DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View) =>
        {
            Some(PruningLiteral::Bytes(value.as_bytes().to_vec()))
        },
        _ => None,
    }
}
