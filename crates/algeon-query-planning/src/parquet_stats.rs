//! Shared Parquet footer/statistics helpers used by native pruning and sizing.

use std::collections::BTreeSet;

use arrow::datatypes::{DataType, Field, Schema};
use parquet::{
    basic::{ConvertedType, SortOrder, Type as PhysicalType},
    file::{
        metadata::{ColumnChunkMetaData, ParquetMetaData, RowGroupMetaData},
        statistics::Statistics,
    },
    schema::types::{ColumnDescriptor, SchemaDescriptor},
};

/// A primitive field of a `Struct` column, read as a file column of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructFieldColumn {
    /// Names from the root column down to the field.
    pub path: Vec<String>,
    /// The field under its dotted path, nullable when any struct above it is.
    pub field: Field,
}

/// The primitive fields below the `Struct` columns of `schema`, depth first.
///
/// A file column index addresses a root column of the file schema, or, from
/// the number of root columns on, the entry of this list at the remaining
/// offset. Fields inside a list or map are not in the list, because one row
/// can hold several of them.
pub fn struct_field_columns(schema: &Schema) -> Vec<StructFieldColumn> {
    fn collect(field: &Field, parents: &[String], nullable: bool, columns: &mut Vec<StructFieldColumn>) {
        let path = [parents, &[field.name().clone()]].concat();
        let nullable = nullable || field.is_nullable();
        match field.data_type() {
            DataType::Struct(children) => {
                for child in children {
                    collect(child, &path, nullable, columns);
                }
            },
            data_type if parents.is_empty() || data_type.is_nested() => {},
            _ => {
                let field = field.clone().with_name(path.join(".")).with_nullable(nullable);
                columns.push(StructFieldColumn { path, field });
            },
        }
    }
    let mut columns = Vec::new();
    for field in schema.fields() {
        collect(field, &[], false, &mut columns);
    }
    columns
}

/// Leaf index of every [`struct_field_columns`] entry of a Parquet file, in
/// the same order.
fn struct_field_leaf_indices(schema: &SchemaDescriptor) -> impl Iterator<Item = usize> {
    (0..schema.num_columns()).filter(|leaf_index| {
        let leaf = schema.column(*leaf_index);
        leaf.max_rep_level() == 0 && leaf.path().parts().len() > 1
    })
}

/// Leaf column indexes of a file column, in footer order. A primitive column
/// or a struct field has one leaf; a nested root has one per primitive field
/// beneath it.
pub(crate) fn file_column_leaf_indices(schema: &SchemaDescriptor, file_index: usize) -> Vec<usize> {
    match file_index.checked_sub(schema.root_schema().get_fields().len()) {
        Some(offset) => struct_field_leaf_indices(schema).nth(offset).into_iter().collect(),
        None => (0..schema.num_columns())
            .filter(|leaf_index| schema.get_column_root_idx(*leaf_index) == file_index)
            .collect(),
    }
}

/// Leaf column index of a file column that is a primitive root column or a
/// struct field. `None` for a nested root and for an unknown index.
pub fn primitive_file_column_leaf_index(schema: &SchemaDescriptor, file_index: usize) -> Option<usize> {
    let roots = schema.root_schema().get_fields();
    if roots.get(file_index).is_some_and(|root| !root.is_primitive()) {
        return None;
    }
    file_column_leaf_indices(schema, file_index).first().copied()
}

/// Returns the column chunk metadata of a primitive file column.
pub fn leaf_column_chunk<'a>(
    row_group: &'a RowGroupMetaData,
    schema: &SchemaDescriptor,
    file_column_index: usize,
) -> Option<&'a ColumnChunkMetaData> {
    let leaf_column_index = primitive_file_column_leaf_index(schema, file_column_index)?;
    row_group.columns().get(leaf_column_index)
}

/// Returns the statistics of a primitive file column.
pub fn leaf_column_statistics<'a>(
    row_group: &'a RowGroupMetaData,
    schema: &SchemaDescriptor,
    file_column_index: usize,
) -> Option<&'a Statistics> {
    leaf_column_chunk(row_group, schema, file_column_index)?.statistics()
}

/// Which encoded byte count to read from a Parquet column chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColumnByteKind {
    /// Compressed bytes reported by the Parquet column metadata.
    Compressed,
    /// Uncompressed bytes reported by the Parquet column metadata.
    Uncompressed,
}

/// Sums compressed or uncompressed bytes over every leaf column of the
/// requested file columns. Returns `None` when an index names no column of the
/// footer schema.
pub fn row_group_column_bytes(
    row_group: &RowGroupMetaData,
    file_column_indexes: &BTreeSet<usize>,
    kind: ColumnByteKind,
) -> Option<u64> {
    let schema = row_group.schema_descr();
    let roots = schema.root_schema().get_fields().len();
    let struct_fields = struct_field_leaf_indices(schema).collect::<Vec<_>>();
    if file_column_indexes.last().is_some_and(|file_index| *file_index >= roots + struct_fields.len()) {
        return None;
    }
    let root_leaves = (0..schema.num_columns())
        .filter(|leaf_index| file_column_indexes.contains(&schema.get_column_root_idx(*leaf_index)));
    let field_leaves = file_column_indexes.range(roots..).map(|file_index| struct_fields[file_index - roots]);
    root_leaves.chain(field_leaves).try_fold(0u64, |total, leaf_index| {
        let column = row_group.columns().get(leaf_index)?;
        let bytes = match kind {
            ColumnByteKind::Compressed => column.compressed_size(),
            ColumnByteKind::Uncompressed => column.uncompressed_size(),
        };
        total.checked_add(u64::try_from(bytes).ok()?)
    })
}

/// Returns per-row-group null counts of a primitive file column. A row whose
/// enclosing struct is null counts as null.
pub fn row_group_null_counts_for_file_column(
    metadata: &ParquetMetaData,
    file_column_index: usize,
) -> Option<Vec<Option<u64>>> {
    let schema = metadata.file_metadata().schema_descr();
    let leaf_index = primitive_file_column_leaf_index(schema, file_column_index)?;
    Some(
        metadata
            .row_groups()
            .iter()
            .map(|row_group| {
                row_group
                    .columns()
                    .get(leaf_index)
                    .and_then(|column| column.statistics())
                    .and_then(|statistics| statistics.null_count_opt())
            })
            .collect(),
    )
}

/// Inclusive integer range decoded from Parquet Int32/Int64 statistics, wide
/// enough to hold both the signed and unsigned physical-slot domains.
///
/// Parquet stores `Integer{is_signed:false}` / converted `UINT_8/16/32/64`
/// column min/max in the same physical INT32/INT64 statistics slot as signed
/// values, ordered by unsigned comparison. Decoding that slot as plain `i32`
/// / `i64` sign-extends values above the signed range (e.g. a `UInt32` max of
/// `3_000_000_000` decodes as a negative `i32`). `i128` is wide enough to hold
/// an unsigned `u64` without truncation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntegerStatisticsRange {
    /// Minimum integer value recorded by Parquet statistics.
    pub min: i128,
    /// Maximum integer value recorded by Parquet statistics.
    pub max: i128,
}

/// Decodes Int32/Int64 Parquet statistics into an inclusive range, reading
/// unsigned-sorted columns as unsigned. Other physical types return `None`, as
/// do unsigned columns whose footer has only the deprecated `min`/`max`
/// fields, which writers ordered as signed values.
pub fn integer_statistics_range(column: &ColumnChunkMetaData) -> Option<IntegerStatisticsRange> {
    let statistics = column.statistics()?;
    let unsigned = column.column_descr().sort_order() == SortOrder::UNSIGNED;
    if unsigned && statistics.is_min_max_deprecated() {
        return None;
    }
    match statistics {
        Statistics::Int32(stats) => {
            let min = *stats.min_opt()?;
            let max = *stats.max_opt()?;
            Some(if unsigned {
                IntegerStatisticsRange { min: i128::from(min as u32), max: i128::from(max as u32) }
            } else {
                IntegerStatisticsRange { min: i128::from(min), max: i128::from(max) }
            })
        },
        Statistics::Int64(stats) => {
            let min = *stats.min_opt()?;
            let max = *stats.max_opt()?;
            Some(if unsigned {
                IntegerStatisticsRange { min: i128::from(min as u64), max: i128::from(max as u64) }
            } else {
                IntegerStatisticsRange { min: i128::from(min), max: i128::from(max) }
            })
        },
        _ => None,
    }
}

/// Inclusive `i64` range decoded from integer Parquet statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct I64StatisticsRange {
    /// Minimum integer value recorded by Parquet statistics.
    pub min: i64,
    /// Maximum integer value recorded by Parquet statistics.
    pub max: i64,
}

/// Decodes Int32/Int64 statistics for a leaf column in a row group, narrowed
/// to `i64`. Returns `None` (unknown stats; callers retain the row group)
/// when the logical-type-aware range does not fit `i64`, e.g. a `UINT_64`
/// column with a value above `i64::MAX`.
pub(crate) fn row_group_i64_range(
    row_group: &RowGroupMetaData,
    leaf_column_index: usize,
) -> Option<I64StatisticsRange> {
    let range = integer_statistics_range(row_group.columns().get(leaf_column_index)?)?;
    Some(I64StatisticsRange { min: i64::try_from(range.min).ok()?, max: i64::try_from(range.max).ok()? })
}

/// Decodes Int32/Int64 statistics of a primitive file column.
pub fn row_group_i64_range_for_file_column(
    row_group: &RowGroupMetaData,
    schema: &SchemaDescriptor,
    file_column_index: usize,
) -> Option<I64StatisticsRange> {
    let leaf_column_index = primitive_file_column_leaf_index(schema, file_column_index)?;
    row_group_i64_range(row_group, leaf_column_index)
}

/// Returns the exclusive upper bound, in byte order, of the strings that start
/// with an ASCII `prefix`: every such string lies in `[prefix, bound)`. An
/// empty or non-ASCII prefix, or one that ends in `0x7f`, has no bound here.
pub fn ascii_prefix_upper_bound(prefix: &str) -> Option<String> {
    if !prefix.is_ascii() {
        return None;
    }
    let mut bytes = prefix.as_bytes().to_vec();
    let last = bytes.last_mut()?;
    if *last == 0x7f {
        return None;
    }
    *last += 1;
    String::from_utf8(bytes).ok()
}

/// Stored bytes of the Bloom filter in each row group of a primitive file
/// column, when a reader can look up a `data_type` literal in them.
///
/// `None` unless every row group records a filter with its length and the file
/// stores the column as `data_type`, so the literal needs no conversion before
/// it is hashed. Only 32-bit and 64-bit integers and strings qualify. Narrower
/// integers have too few distinct values for a membership test to rule out a
/// row group.
pub fn file_column_bloom_filter_bytes(
    metadata: &ParquetMetaData,
    file_column_index: usize,
    data_type: &DataType,
) -> Option<Vec<u64>> {
    let schema = metadata.file_metadata().schema_descr();
    let leaf_index = primitive_file_column_leaf_index(schema, file_column_index)?;
    if !stores_integer_or_string(&schema.column(leaf_index), data_type) {
        return None;
    }
    metadata
        .row_groups()
        .iter()
        .map(|row_group| {
            let column = row_group.columns().get(leaf_index)?;
            column.bloom_filter_offset()?;
            u64::try_from(column.bloom_filter_length()?).ok()
        })
        .collect()
}

/// Elements that each row group stores for a variable-width list column.
///
/// `None` for any other column type, and for a list of nested values. A null
/// or empty list counts as one element, so the counts are upper bounds.
pub fn file_column_list_elements(
    metadata: &ParquetMetaData,
    file_column_index: usize,
    data_type: &DataType,
) -> Option<Vec<u64>> {
    if !matches!(data_type, DataType::List(_) | DataType::LargeList(_)) {
        return None;
    }
    let leaves = file_column_leaf_indices(metadata.file_metadata().schema_descr(), file_column_index);
    let [leaf] = leaves.as_slice() else {
        return None;
    };
    metadata
        .row_groups()
        .iter()
        .map(|row_group| u64::try_from(row_group.columns().get(*leaf)?.num_values()).ok())
        .collect()
}

fn stores_integer_or_string(column: &ColumnDescriptor, data_type: &DataType) -> bool {
    let unannotated = column.logical_type_ref().is_none() && column.converted_type() == ConvertedType::NONE;
    match (data_type, column.physical_type()) {
        (DataType::Int32, PhysicalType::INT32) => unannotated || column.converted_type() == ConvertedType::INT_32,
        (DataType::Int64, PhysicalType::INT64) => unannotated || column.converted_type() == ConvertedType::INT_64,
        (DataType::UInt32, PhysicalType::INT32) => column.converted_type() == ConvertedType::UINT_32,
        (DataType::UInt64, PhysicalType::INT64) => column.converted_type() == ConvertedType::UINT_64,
        (DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View, PhysicalType::BYTE_ARRAY) => {
            column.converted_type() == ConvertedType::UTF8
        },
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeSet, sync::Arc};

    use arrow::datatypes::DataType;
    use parquet::{
        arrow::parquet_to_arrow_schema,
        file::{
            metadata::{ColumnChunkMetaData, FileMetaData, ParquetMetaData, RowGroupMetaData},
            statistics::Statistics,
        },
        schema::{parser::parse_message_type, types::SchemaDescriptor},
    };

    use super::{
        ColumnByteKind, I64StatisticsRange, file_column_bloom_filter_bytes, primitive_file_column_leaf_index,
        row_group_column_bytes, row_group_i64_range, struct_field_columns,
    };

    fn row_group_with_statistics(schema_body: &str, statistics: Statistics) -> RowGroupMetaData {
        let parquet_type = parse_message_type(schema_body).expect("test Parquet schema should parse");
        let schema = Arc::new(SchemaDescriptor::new(Arc::new(parquet_type)));
        let column = ColumnChunkMetaData::builder(Arc::clone(&schema.columns()[0]))
            .set_statistics(statistics)
            .build()
            .expect("test column metadata should build");
        RowGroupMetaData::builder(Arc::clone(&schema))
            .set_num_rows(2)
            .add_column_metadata(column)
            .build()
            .expect("test row-group metadata should build")
    }

    #[test]
    fn row_group_i64_range_decodes_unsigned_int32_statistics_as_unsigned() {
        let row_group = row_group_with_statistics(
            "message schema { required int32 k (INTEGER(32,false)); }",
            Statistics::int32(Some(100), Some(3_000_000_000u32 as i32), None, None, false),
        );
        let range = row_group_i64_range(&row_group, 0).expect("unsigned int32 stats should decode");
        assert_eq!(range, I64StatisticsRange { min: 100, max: 3_000_000_000 });
    }

    #[test]
    fn row_group_i64_range_is_none_for_unsigned_int64_beyond_i64_max() {
        let row_group = row_group_with_statistics(
            "message schema { required int64 k (INTEGER(64,false)); }",
            Statistics::int64(Some(0), Some(u64::MAX as i64), None, None, false),
        );
        assert_eq!(row_group_i64_range(&row_group, 0), None);
    }

    #[test]
    fn row_group_i64_range_keeps_signed_int32_statistics_unchanged() {
        let row_group = row_group_with_statistics(
            "message schema { required int32 k; }",
            Statistics::int32(Some(-5), Some(42), None, None, false),
        );
        let range = row_group_i64_range(&row_group, 0).expect("signed int32 stats should decode");
        assert_eq!(range, I64StatisticsRange { min: -5, max: 42 });
    }

    #[test]
    fn bloom_filters_serve_only_a_literal_type_the_file_stores() {
        let cases = [
            ("required int32 k", DataType::Int32, true),
            ("required int32 k (INTEGER(32,true))", DataType::Int32, true),
            ("required int32 k (UINT_32)", DataType::UInt32, true),
            ("required int64 k", DataType::Int64, true),
            ("required int64 k (INTEGER(64,false))", DataType::UInt64, true),
            ("required binary k (STRING)", DataType::Utf8View, true),
            ("required int32 k", DataType::Int64, false),
            ("required int32 k (UINT_32)", DataType::Int32, false),
            ("required int32 k (INTEGER(16,true))", DataType::Int16, false),
            // Its converted type is NONE, like that of a plain integer.
            ("required int64 k (TIMESTAMP(NANOS,false))", DataType::Int64, false),
            ("required binary k", DataType::Utf8, false),
        ];
        for (field, data_type, expected) in cases {
            let parquet_type = parse_message_type(&format!("message schema {{ {field}; }}")).unwrap();
            let schema = Arc::new(SchemaDescriptor::new(Arc::new(parquet_type)));
            let bytes = |filters: &[(Option<i64>, Option<i32>)]| {
                let row_groups = filters
                    .iter()
                    .map(|(offset, length)| {
                        let column = ColumnChunkMetaData::builder(schema.column(0))
                            .set_bloom_filter_offset(*offset)
                            .set_bloom_filter_length(*length);
                        RowGroupMetaData::builder(Arc::clone(&schema))
                            .add_column_metadata(column.build().unwrap())
                            .build()
                            .unwrap()
                    })
                    .collect();
                let file = FileMetaData::new(1, 0, None, None, Arc::clone(&schema), None);
                file_column_bloom_filter_bytes(&ParquetMetaData::new(file, row_groups), 0, &data_type)
            };
            let filter = (Some(4), Some(48));
            assert_eq!(bytes(&[filter, filter]), expected.then(|| vec![48, 48]), "{field} {data_type}");
            assert_eq!(bytes(&[filter, (None, None)]), None, "{field}: one row group has no filter");
            assert_eq!(bytes(&[filter, (Some(4), None)]), None, "{field}: one filter has no length");
        }
    }

    #[test]
    fn single_leaf_mapping_refuses_nested_roots_and_maps_later_primitives() {
        let parquet_type = parse_message_type(
            "
            message schema {
              optional group payload {
                optional int32 x;
                optional int32 y;
              }
              optional int32 fact_key;
            }
            ",
        )
        .expect("test Parquet schema should parse");
        let schema = SchemaDescriptor::new(Arc::new(parquet_type));

        assert_eq!(primitive_file_column_leaf_index(&schema, 0), None);
        assert_eq!(primitive_file_column_leaf_index(&schema, 1), Some(2));
    }

    #[test]
    fn row_group_column_bytes_sums_root_leaves_after_a_nested_root() {
        let parquet_type = parse_message_type(
            "
            message schema {
              optional group payload {
                optional int32 x;
                optional int32 y;
              }
              optional int32 fact_key;
            }
            ",
        )
        .expect("test Parquet schema should parse");
        let schema = Arc::new(SchemaDescriptor::new(Arc::new(parquet_type)));
        let leaf_sizes = [(10, 100), (20, 200), (40, 400)];
        let row_group = leaf_sizes
            .iter()
            .zip(schema.columns())
            .fold(RowGroupMetaData::builder(Arc::clone(&schema)).set_num_rows(2), |builder, (sizes, column)| {
                let (compressed, uncompressed) = *sizes;
                builder.add_column_metadata(
                    ColumnChunkMetaData::builder(Arc::clone(column))
                        .set_total_compressed_size(compressed)
                        .set_total_uncompressed_size(uncompressed)
                        .build()
                        .expect("test column metadata should build"),
                )
            })
            .build()
            .expect("test row-group metadata should build");

        let fact_key = BTreeSet::from([1]);
        let payload = BTreeSet::from([0]);
        assert_eq!(row_group_column_bytes(&row_group, &fact_key, ColumnByteKind::Compressed), Some(40));
        assert_eq!(row_group_column_bytes(&row_group, &fact_key, ColumnByteKind::Uncompressed), Some(400));
        assert_eq!(row_group_column_bytes(&row_group, &payload, ColumnByteKind::Compressed), Some(30));
        let y = BTreeSet::from([3]);
        assert_eq!(row_group_column_bytes(&row_group, &y, ColumnByteKind::Uncompressed), Some(200));
        assert_eq!(row_group_column_bytes(&row_group, &BTreeSet::from([4]), ColumnByteKind::Compressed), None);
    }

    #[test]
    fn single_leaf_mapping_refuses_list_roots_with_one_required_leaf() {
        let parquet_type = parse_message_type(
            "
            message schema {
              optional group items (LIST) {
                repeated group list {
                  required int32 element;
                }
              }
              optional int32 fact_key;
            }
            ",
        )
        .expect("test Parquet schema should parse");
        let schema = SchemaDescriptor::new(Arc::new(parquet_type));

        // The list has one leaf whose own null count is zero while the nullable
        // parent still holds nulls, so its footer cannot prove non-null rows.
        assert_eq!(schema.num_columns(), 2);
        assert_eq!(primitive_file_column_leaf_index(&schema, 0), None);
        assert_eq!(primitive_file_column_leaf_index(&schema, 1), Some(1));
    }

    #[test]
    fn single_leaf_mapping_uses_parquet_root_indexes_not_names() {
        let parquet_type = parse_message_type(
            "
            message schema {
              optional int32 duplicate_name;
              optional int64 duplicate_name;
            }
            ",
        )
        .expect("test Parquet schema should parse");
        let schema = SchemaDescriptor::new(Arc::new(parquet_type));

        assert_eq!(primitive_file_column_leaf_index(&schema, 0), Some(0));
        assert_eq!(primitive_file_column_leaf_index(&schema, 1), Some(1));
    }

    /// Planning names a struct field by its position in the Arrow schema and
    /// reads its footer metadata by the same position.
    #[test]
    fn struct_fields_follow_the_root_columns_in_arrow_and_parquet() {
        let parquet_type = parse_message_type(
            "
            message schema {
              required int64 id;
              optional group payload {
                required int64 user;
                optional group tags (LIST) {
                  repeated group list {
                    optional int32 element;
                  }
                }
                required group inner {
                  optional double score;
                  required int64 at;
                }
              }
              required group place {
                required int32 zip;
              }
            }
            ",
        )
        .unwrap();
        let schema = SchemaDescriptor::new(Arc::new(parquet_type));
        let columns = struct_field_columns(&parquet_to_arrow_schema(&schema, None).unwrap());

        assert_eq!(
            columns.iter().map(|column| (column.field.name().as_str(), column.field.is_nullable())).collect::<Vec<_>>(),
            [("payload.user", true), ("payload.inner.score", true), ("payload.inner.at", true), ("place.zip", false)]
        );
        for (offset, column) in columns.iter().enumerate() {
            let leaf = primitive_file_column_leaf_index(&schema, 3 + offset).unwrap();
            assert_eq!(schema.column(leaf).path().parts(), column.path);
        }
        assert_eq!(primitive_file_column_leaf_index(&schema, 3 + columns.len()), None);
    }
}
