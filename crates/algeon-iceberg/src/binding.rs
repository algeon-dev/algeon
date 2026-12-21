//! Resolve Iceberg field ids to the physical names both Parquet readers use.

use std::{collections::HashMap, sync::Arc};

use arrow::datatypes::{DataType, Field, Fields, Schema as ArrowSchema, TimeUnit};
use datafusion::{datasource::table_schema::TableSchema, scalar::ScalarValue};
use iceberg::spec::{
    Literal, MappedField, NestedField, PartitionSpec, PrimitiveLiteral, Schema as IcebergSchema, Struct, Transform,
    Type,
};
use parquet::arrow::PARQUET_FIELD_ID_META_KEY;

use crate::error::UnsupportedReason;

/// Why one projected field of one file is unreadable, with the Iceberg
/// field it concerns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BindingRejection {
    pub(crate) reason: UnsupportedReason,
    pub(crate) field: String,
}

/// The binding facts of one data file.
pub(crate) struct FileBinding<'a> {
    pub(crate) last_column_id: i32,
    pub(crate) spec: Option<&'a PartitionSpec>,
    pub(crate) partition: Option<&'a Struct>,
    /// The table's name mapping, consulted for files without field ids.
    pub(crate) name_mapping: Option<&'a [MappedField]>,
}

pub(crate) struct BoundProjection {
    pub(crate) schema: TableSchema,
    pub(crate) constants: Vec<ScalarValue>,
    pub(crate) indices: Vec<usize>,
}

impl FileBinding<'_> {
    /// Keep physical names and ordinals through pruning and decoding, but
    /// expose the table's types and nullability even for required old files.
    pub(crate) fn bind(
        &self,
        schema: &IcebergSchema,
        projected: &Fields,
        physical_fields: &Fields,
        file_fields: &Fields,
    ) -> Result<BoundProjection, BindingRejection> {
        if projected.is_empty() {
            return Ok(BoundProjection {
                schema: TableSchema::from(Arc::new(ArrowSchema::new(file_fields.clone()))),
                constants: Vec::new(),
                indices: Vec::new(),
            });
        }
        let has_field_ids = fields_have_ids(physical_fields);
        let checker = Checker { spec: self.spec, has_field_ids };
        let mismatch =
            if has_field_ids { UnsupportedReason::FieldIdMismatch } else { UnsupportedReason::MissingFieldIds };
        let mut by_id = HashMap::new();
        let mut by_name = HashMap::new();
        for (index, physical) in physical_fields.iter().enumerate() {
            let invalid = || checker.rejection(mismatch, physical.name());
            let (id, mapped) = if has_field_ids {
                (field_id(physical).ok_or_else(invalid)?, None)
            } else {
                let mut matches = self
                    .name_mapping
                    .unwrap_or_default()
                    .iter()
                    .filter(|entry| entry.names().iter().any(|name| name == physical.name()));
                let entry = matches.next().ok_or_else(invalid)?;
                if matches.next().is_some() {
                    return Err(invalid());
                }
                (entry.field_id().ok_or_else(invalid)?, Some(entry))
            };
            if id <= 0 || by_name.insert(physical.name(), id).is_some() || by_id.insert(id, (index, mapped)).is_some() {
                return Err(invalid());
            }
        }
        let mut fields = file_fields.to_vec();
        let mut indices = Vec::with_capacity(projected.len());
        let mut constant_fields = Vec::new();
        let mut constants = Vec::new();
        let mut constant_indices = Vec::new();
        for logical in projected {
            let field = schema
                .as_struct()
                .field_by_name(logical.name())
                .ok_or_else(|| checker.rejection(mismatch, logical.name()))?;
            if let Some(&(index, mapped)) = by_id.get(&field.id) {
                let physical = &physical_fields[index];
                checker.check_nested(&field.field_type, physical, &children(mapped), &field.name)?;
                let stored = file_fields[index].data_type();
                let mut bound = logical.as_ref().clone().with_name(physical.name());
                if !same_stored_type(logical.data_type(), stored) {
                    if !can_promote(stored, logical.data_type()) {
                        return Err(checker.rejection(UnsupportedReason::ColumnTypeMismatch, &field.name));
                    }
                    // Footer bounds and the decoder use the stored type. The
                    // projection above this layout widens before the union.
                    bound = bound.with_data_type(stored.clone());
                }
                fields[index] = Arc::new(bound);
                indices.push(index);
            } else {
                if by_name.get(&field.name).is_some_and(|id| *id > self.last_column_id) {
                    return Err(checker.rejection(mismatch, &field.name));
                }
                // A dropped column can occupy the logical name. A constant
                // must not shadow it in the reader's name-based lookup.
                let mut name = field.name.clone();
                while fields.iter().chain(&constant_fields).any(|physical| physical.name() == &name) {
                    name.push('_');
                }
                let missing = Arc::new(logical.as_ref().clone().with_name(name));
                let value = if let Some(index) = checker.identity_index(field.id) {
                    let invalid = || checker.rejection(UnsupportedReason::PartitionColumnAbsent, &field.name);
                    let value = self.partition.and_then(|data| data.iter().nth(index)).ok_or_else(invalid)?;
                    match value {
                        Some(value) => Some(constant(value, logical.data_type()).ok_or_else(invalid)?),
                        None if !field.required => None,
                        None => return Err(invalid()),
                    }
                } else if let Some(value) = &field.initial_default {
                    Some(
                        constant(value, logical.data_type())
                            .ok_or_else(|| checker.rejection(UnsupportedReason::RequiredColumnAbsent, &field.name))?,
                    )
                } else {
                    checker.check_missing(field, &field.name)?;
                    None
                };
                if let Some(value) = value {
                    constant_indices.push(indices.len());
                    indices.push(constants.len());
                    constants.push(value);
                    constant_fields.push(missing);
                } else {
                    indices.push(fields.len());
                    fields.push(missing);
                }
            }
        }
        // DataFusion appends partition columns after all file columns,
        // including the nullable columns synthesized by the Parquet reader.
        for index in constant_indices {
            indices[index] += fields.len();
        }
        let schema =
            TableSchema::builder(Arc::new(ArrowSchema::new(fields))).with_table_partition_cols(constant_fields).build();
        Ok(BoundProjection { schema, constants, indices })
    }
}

/// Name-mapping entries of one level. Empty for files with field ids.
type Mapping<'a> = [&'a MappedField];

struct Checker<'a> {
    spec: Option<&'a PartitionSpec>,
    has_field_ids: bool,
}

impl Checker<'_> {
    fn identity_index(&self, id: i32) -> Option<usize> {
        self.spec?.fields().iter().position(|f| f.source_id == id && f.transform == Transform::Identity)
    }

    fn check_missing(&self, field: &NestedField, path: &str) -> Result<(), BindingRejection> {
        if self.identity_index(field.id).is_some() {
            Err(self.rejection(UnsupportedReason::PartitionColumnAbsent, path))
        } else if field.required || field.initial_default.is_some() {
            Err(self.rejection(UnsupportedReason::RequiredColumnAbsent, path))
        } else {
            Ok(())
        }
    }

    /// Checks one struct member, found by name and by id among `file_fields`.
    fn check_struct_member(
        &self,
        field: &NestedField,
        file_fields: &Fields,
        mapping: &Mapping<'_>,
        path: &str,
    ) -> Result<(), BindingRejection> {
        let by_name = file_fields.iter().position(|file_field| file_field.name() == &field.name);
        let mapped = mapping.iter().copied().find(|entry| entry.field_id() == Some(field.id));
        let by_id = if self.has_field_ids {
            file_fields.iter().position(|file_field| field_id(file_field) == Some(field.id))
        } else {
            mapped.and_then(|entry| {
                file_fields.iter().position(|file_field| entry.names().iter().any(|name| name == file_field.name()))
            })
        };
        let mismatch =
            if self.has_field_ids { UnsupportedReason::FieldIdMismatch } else { UnsupportedReason::MissingFieldIds };
        match (by_name, by_id) {
            (None, None) => self.check_missing(field, path),
            (Some(by_name), Some(by_id)) if by_name == by_id => {
                self.check_nested(&field.field_type, &file_fields[by_name], &children(mapped), path)
            },
            _ => Err(self.rejection(mismatch, path)),
        }
    }

    /// Checks the children of a column both rules selected.
    fn check_nested(
        &self,
        field_type: &Type,
        file_field: &Field,
        mapping: &Mapping<'_>,
        path: &str,
    ) -> Result<(), BindingRejection> {
        match (field_type, file_field.data_type()) {
            (Type::Struct(struct_type), DataType::Struct(file_children)) => {
                for child in struct_type.fields() {
                    let child_path = format!("{path}.{}", child.name);
                    self.check_struct_member(child, file_children, mapping, &child_path)?;
                }
                Ok(())
            },
            (Type::List(list), DataType::List(element) | DataType::LargeList(element)) => {
                self.check_positional(&list.element_field, element, mapping, path)
            },
            (Type::Map(map), DataType::Map(entries, _)) => {
                let DataType::Struct(entry_fields) = entries.data_type() else {
                    return Ok(());
                };
                let [key, value] = entry_fields.iter().collect::<Vec<_>>()[..] else {
                    return Ok(());
                };
                self.check_positional(&map.key_field, key, mapping, path)?;
                self.check_positional(&map.value_field, value, mapping, path)
            },
            _ => Ok(()),
        }
    }

    /// List elements and map keys and values bind by position, so only
    /// their field ids, when the file has them, and their children are
    /// compared.
    fn check_positional(
        &self,
        field: &NestedField,
        file_field: &Field,
        mapping: &Mapping<'_>,
        path: &str,
    ) -> Result<(), BindingRejection> {
        if self.has_field_ids && field_id(file_field) != Some(field.id) {
            return Err(self.rejection(UnsupportedReason::FieldIdMismatch, path));
        }
        let mapped = mapping.iter().copied().find(|entry| entry.field_id() == Some(field.id));
        self.check_nested(&field.field_type, file_field, &children(mapped), path)
    }

    fn rejection(&self, reason: UnsupportedReason, path: &str) -> BindingRejection {
        BindingRejection { reason, field: path.to_string() }
    }
}

fn children(entry: Option<&MappedField>) -> Vec<&MappedField> {
    entry.map(|entry| entry.fields().iter().map(AsRef::as_ref).collect()).unwrap_or_default()
}

fn can_promote(stored: &DataType, table: &DataType) -> bool {
    match (stored, table) {
        (DataType::Int32, DataType::Int64) | (DataType::Float32, DataType::Float64) => true,
        (DataType::Decimal128(p, s), DataType::Decimal128(q, t)) => s == t && p < q,
        _ => false,
    }
}

/// Interpret the Iceberg literal in the source field's logical type. A day
/// transform also produces an integer, but cannot supply the source value.
fn constant(value: &Literal, ty: &DataType) -> Option<ScalarValue> {
    let Literal::Primitive(value) = value else { return None };
    Some(match (ty, value) {
        (DataType::Boolean, PrimitiveLiteral::Boolean(v)) => ScalarValue::Boolean(Some(*v)),
        (DataType::Int32, PrimitiveLiteral::Int(v)) => ScalarValue::Int32(Some(*v)),
        (DataType::Int64, PrimitiveLiteral::Long(v)) => ScalarValue::Int64(Some(*v)),
        (DataType::Int64, PrimitiveLiteral::Int(v)) => ScalarValue::Int64(Some(i64::from(*v))),
        (DataType::Float32, PrimitiveLiteral::Float(v)) => ScalarValue::Float32(Some(v.0)),
        (DataType::Float64, PrimitiveLiteral::Double(v)) => ScalarValue::Float64(Some(v.0)),
        (DataType::Float64, PrimitiveLiteral::Float(v)) => ScalarValue::Float64(Some(f64::from(v.0))),
        (DataType::Date32, PrimitiveLiteral::Int(v)) => ScalarValue::Date32(Some(*v)),
        (DataType::Timestamp(TimeUnit::Microsecond, zone), PrimitiveLiteral::Long(v)) => {
            ScalarValue::TimestampMicrosecond(Some(*v), zone.clone())
        },
        (DataType::Timestamp(TimeUnit::Nanosecond, zone), PrimitiveLiteral::Long(v)) => {
            ScalarValue::TimestampNanosecond(Some(*v), zone.clone())
        },
        (DataType::Decimal128(p, s), PrimitiveLiteral::Int128(v)) => ScalarValue::Decimal128(Some(*v), *p, *s),
        (DataType::Utf8View, PrimitiveLiteral::String(v)) => ScalarValue::Utf8View(Some(v.clone())),
        (DataType::BinaryView, PrimitiveLiteral::Binary(v)) => ScalarValue::BinaryView(Some(v.clone())),
        _ => return None,
    })
}

fn field_id(field: &Field) -> Option<i32> {
    field.metadata().get(PARQUET_FIELD_ID_META_KEY).and_then(|id| id.parse().ok())
}

/// Whether any column of the file, at any level, carries a field id.
fn fields_have_ids(fields: &Fields) -> bool {
    fields.iter().any(|field| field_id(field).is_some() || data_type_has_ids(field.data_type()))
}

fn data_type_has_ids(data_type: &DataType) -> bool {
    match data_type {
        DataType::Struct(children) => fields_have_ids(children),
        DataType::List(child) | DataType::LargeList(child) | DataType::Map(child, _) => {
            field_id(child).is_some() || data_type_has_ids(child.data_type())
        },
        _ => false,
    }
}

/// Compare stored types before DataFusion can insert a cast that the native reader would not perform.
fn same_stored_type(table: &DataType, file: &DataType) -> bool {
    match (table, file) {
        (_, DataType::Dictionary(_, value)) => same_stored_type(table, value),
        (
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View,
        )
        | (
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView,
            DataType::Binary | DataType::LargeBinary | DataType::BinaryView,
        ) => true,
        (
            DataType::List(table)
            | DataType::LargeList(table)
            | DataType::ListView(table)
            | DataType::LargeListView(table),
            DataType::List(file) | DataType::LargeList(file) | DataType::ListView(file) | DataType::LargeListView(file),
        ) => same_stored_type(table.data_type(), file.data_type()),
        (DataType::FixedSizeList(table, table_len), DataType::FixedSizeList(file, file_len)) => {
            table_len == file_len && same_stored_type(table.data_type(), file.data_type())
        },
        (DataType::Map(table, _), DataType::Map(file, _)) => same_stored_type(table.data_type(), file.data_type()),
        (DataType::Struct(table), DataType::Struct(file)) => table.iter().all(|table_child| {
            file.iter()
                .find(|file_child| file_child.name() == table_child.name())
                .is_none_or(|file_child| same_stored_type(table_child.data_type(), file_child.data_type()))
        }),
        // Iceberg names UTC `+00:00`; writers also record `UTC`.
        (DataType::Timestamp(table_unit, table_zone), DataType::Timestamp(file_unit, file_zone)) => {
            table_unit == file_unit && table_zone.is_some() == file_zone.is_some()
        },
        (table, file) => table == file,
    }
}
