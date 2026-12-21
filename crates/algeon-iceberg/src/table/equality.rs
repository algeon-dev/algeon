//! Equality deletes applied as hash anti-joins above the data scan.
//!
//! iceberg-rust pairs each data file with the equality deletes that apply to
//! it: those with a larger data sequence number that are global, because
//! their spec is unpartitioned, or share the data file's spec and partition.
//! One anti-join per key set and scope removes a data row when an applicable
//! delete row has equal keys, NULL matching NULL. When a delete does not
//! apply to every data file of its scope, data rows carry their file's
//! sequence number and delete rows an effective one, and the join residual
//! `data_sequence < delete_sequence` keeps the pairing. Partition-scoped
//! deletes also join on a scope constant. The plan has one join per key set
//! and scope however many deletes the snapshot holds.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::Arc,
};

use algeon::error::Result;
use datafusion::{
    arrow::datatypes::{DataType, Field, FieldRef, Fields, Schema, SchemaRef as ArrowSchemaRef},
    catalog::Session,
    common::{JoinSide, JoinType, NullEquality, Result as DataFusionResult, ScalarValue},
    datasource::{listing::PartitionedFile, table_schema::TableSchema},
    execution::{cache::cache_manager::FileMetadataCache, object_store::ObjectStoreUrl},
    logical_expr::Operator,
    object_store::{ObjectStore, path::Path as ObjectPath},
    physical_expr::{
        PhysicalExpr,
        expressions::{BinaryExpr, Column},
    },
    physical_plan::{
        ExecutionPlan,
        joins::{
            HashJoinExec, PartitionMode,
            utils::{ColumnIndex, JoinFilter},
        },
        projection::ProjectionExec,
    },
};
use futures::{StreamExt, stream};
use iceberg::{
    scan::{FileScanTask, FileScanTaskDeleteFile},
    spec::{DataContentType, PrimitiveType, SchemaRef as IcebergSchemaRef, Struct, TableMetadata, Type},
};
use parquet::arrow::parquet_to_arrow_schema;

use super::{FOOTER_FETCH_CONCURRENCY, ScanContext, ScanFile, row_count_statistics, split_location, union_scan};
use crate::{
    binding::{BoundProjection, FileBinding},
    error::UnsupportedReason,
};

/// Session inputs for reading equality delete files.
pub(super) struct DeleteInputs<'a> {
    pub(super) state: &'a dyn Session,
    pub(super) context: &'a ScanContext<'a>,
    pub(super) store: &'a Arc<dyn ObjectStore>,
    pub(super) store_url: &'a ObjectStoreUrl,
    pub(super) metadata_cache: &'a Arc<FileMetadataCache>,
    pub(super) metadata_size_hint: Option<usize>,
}

/// The data sequence number and partition scope of one data file.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileFacts {
    sequence: i64,
    scope: i64,
}

/// One delete file with the sequence number and scope its rows carry.
struct DeleteFile {
    delete: FileScanTaskDeleteFile,
    sequence: i64,
    scope: i64,
}

/// The equality deletes of one key set, either all global or each scoped
/// to one partition.
struct DeleteGroup {
    keys: Vec<i32>,
    scoped: bool,
    /// Whether a data file in the scope of one of the deletes is not paired
    /// with it. Without one, every key match applies and the join needs no
    /// sequence residual.
    sequenced: bool,
    files: Vec<DeleteFile>,
}

/// The equality deletes of one scan and the columns the data side needs.
pub(super) struct EqualityDeletes {
    schema: IcebergSchemaRef,
    /// The projected columns followed by unprojected keys.
    read_fields: Fields,
    /// Present when a group compares sequence numbers.
    data_sequence: Option<FieldRef>,
    delete_sequence: FieldRef,
    /// Present when a group is scoped to partitions.
    scope: Option<FieldRef>,
    files: HashMap<String, FileFacts>,
    groups: Vec<DeleteGroup>,
}

impl EqualityDeletes {
    /// Pairs the scan's equality deletes with their data files. Returns
    /// `None` when no task has one.
    ///
    /// The manifest sequence number of a delete is not part of the task, so
    /// each delete gets the smallest number larger than that of every data
    /// file Iceberg paired it with. The scan is rejected when a data file of
    /// the same scope that Iceberg did not pair would then match.
    pub(super) fn plan(
        context: &ScanContext<'_>,
        metadata: &TableMetadata,
        tasks: &[(FileScanTask, ObjectPath)],
        table_schema: &ArrowSchemaRef,
        projected: &ArrowSchemaRef,
    ) -> Result<Option<Self>> {
        let mut deletes = BTreeMap::<&str, (&FileScanTaskDeleteFile, HashSet<&str>)>::new();
        for (task, _) in tasks {
            for delete in task.deletes().iter().filter(|delete| delete.file_type() == DataContentType::EqualityDeletes)
            {
                deletes
                    .entry(delete.file_path())
                    .or_insert_with(|| (delete, HashSet::new()))
                    .1
                    .insert(task.data_file_path());
            }
        }
        if deletes.is_empty() {
            return Ok(None);
        }
        let reject = |message: &str| context.rejection(UnsupportedReason::DeleteFiles, message);

        let mut scopes = HashMap::<(i32, Option<&Struct>), i64>::new();
        let mut scope_specs = Vec::new();
        let mut files = HashMap::<String, FileFacts>::new();
        for (task, _) in tasks {
            let missing = || reject("a data file of a snapshot with equality deletes has no sequence number or spec");
            let sequence = task.data_sequence_number().ok_or_else(missing)?;
            let spec_id = task.partition_spec().ok_or_else(missing)?.spec_id();
            let next = i64::try_from(scopes.len()).map_err(|_| missing())?;
            let scope = *scopes.entry((spec_id, task.partition())).or_insert_with(|| {
                scope_specs.push(spec_id);
                next
            });
            let facts = FileFacts { sequence, scope };
            if files.insert(task.data_file_path().to_string(), facts).is_some_and(|known| known != facts) {
                return Err(missing());
            }
        }

        let current = metadata.current_schema();
        let mut groups = BTreeMap::<(Vec<i32>, bool), (bool, Vec<DeleteFile>)>::new();
        for (delete, targets) in deletes.into_values() {
            let mut keys = delete.equality_ids().unwrap_or_default().to_vec();
            keys.sort_unstable();
            keys.dedup();
            if keys.is_empty() {
                return Err(reject("an equality delete file has no equality field ids"));
            }
            for &id in &keys {
                let field = current.as_struct().fields().iter().find(|field| field.id == id);
                let comparable = field.is_some_and(|field| {
                    matches!(
                        *field.field_type,
                        Type::Primitive(
                            PrimitiveType::Boolean
                                | PrimitiveType::Int
                                | PrimitiveType::Long
                                | PrimitiveType::Date
                                | PrimitiveType::String
                        )
                    )
                });
                if !comparable {
                    return Err(reject("an equality delete has a key column the scan cannot compare")
                        .with_fact("path", delete.file_path())
                        .with_fact("equality_field_id", id));
                }
            }
            let spec = metadata
                .partition_spec_by_id(delete.partition_spec_id())
                .ok_or_else(|| reject("an equality delete has an unknown partition spec"))?;
            let scoped = !spec.fields().is_empty();
            let inconsistent = || {
                reject("an equality delete applies to data files inconsistently").with_fact("path", delete.file_path())
            };
            let paired = targets.iter().map(|target| files[*target]).collect::<Vec<_>>();
            let sequence = paired
                .iter()
                .map(|facts| facts.sequence)
                .max()
                .and_then(|sequence| sequence.checked_add(1))
                .ok_or_else(inconsistent)?;
            let scope = if scoped {
                let scope = paired[0].scope;
                let spec_index = usize::try_from(scope).map_err(|_| inconsistent())?;
                if paired.iter().any(|facts| facts.scope != scope) || scope_specs[spec_index] != spec.spec_id() {
                    return Err(inconsistent());
                }
                scope
            } else {
                0
            };
            let mut unpaired = files
                .iter()
                .filter(|(path, facts)| !targets.contains(path.as_str()) && (!scoped || facts.scope == scope))
                .peekable();
            let sequenced = unpaired.peek().is_some();
            if unpaired.any(|(_, facts)| facts.sequence < sequence) {
                return Err(inconsistent());
            }
            let group = groups.entry((keys, scoped)).or_default();
            group.0 |= sequenced;
            group.1.push(DeleteFile { delete: delete.clone(), sequence, scope });
        }

        let mut read_fields = projected.fields().to_vec();
        for (keys, _) in groups.keys() {
            for &id in keys {
                let name = &current.as_struct().fields().iter().find(|field| field.id == id).unwrap().name;
                if !read_fields.iter().any(|field| field.name() == name) {
                    let field = table_schema
                        .field_with_name(name)
                        .map_err(|_| reject("an equality key is missing from the table schema"))?;
                    read_fields.push(Arc::new(field.clone()));
                }
            }
        }
        let hidden = |base: &str| {
            let mut name = base.to_string();
            while table_schema.fields().iter().any(|field| field.name() == &name) {
                name.push('_');
            }
            Arc::new(Field::new(name, DataType::Int64, false))
        };
        let groups = groups
            .into_iter()
            .map(|((keys, scoped), (sequenced, files))| DeleteGroup { keys, scoped, sequenced, files })
            .collect::<Vec<_>>();
        Ok(Some(Self {
            schema: Arc::clone(current),
            read_fields: read_fields.into(),
            data_sequence: groups.iter().any(|group| group.sequenced).then(|| hidden("_iceberg_data_sequence")),
            delete_sequence: hidden("_iceberg_delete_sequence"),
            scope: groups.iter().any(|group| group.scoped).then(|| hidden("_iceberg_delete_scope")),
            files,
            groups,
        }))
    }

    /// The columns each data file binds: the projection and unprojected keys.
    pub(super) fn read_fields(&self) -> Fields {
        self.read_fields.clone()
    }

    /// The data scan's output: [`Self::read_fields`], then the data
    /// sequence number and the partition scope when a join compares them.
    pub(super) fn data_schema(&self) -> ArrowSchemaRef {
        let mut fields = self.read_fields.to_vec();
        fields.extend(self.data_sequence.iter().chain(&self.scope).cloned());
        Arc::new(Schema::new(fields))
    }

    /// Appends the sequence number and scope of the data file at `location`
    /// that [`Self::data_schema`] includes.
    pub(super) fn add_data_constants(&self, location: &str, binding: &mut BoundProjection, file: &mut PartitionedFile) {
        let facts = self.files[location];
        let sequence = self.data_sequence.iter().map(|field| (Arc::clone(field), facts.sequence));
        let scope = self.scope.iter().map(|field| (Arc::clone(field), facts.scope));
        append_constants(binding, file, sequence.chain(scope));
    }

    /// Removes deleted rows from `data`, whose schema is
    /// [`Self::data_schema`], and projects `projected` from what remains.
    pub(super) async fn apply(
        &self,
        inputs: &DeleteInputs<'_>,
        data: Arc<dyn ExecutionPlan>,
        projected: &ArrowSchemaRef,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let data_sequence_index = self.read_fields.len();
        let scope_index = data_sequence_index + usize::from(self.data_sequence.is_some());
        let mut plan = data;
        for group in &self.groups {
            let key_fields = self.key_fields(&group.keys)?;
            let deletes = self.delete_scan(inputs, group, &key_fields).await?;
            let mut on = Vec::with_capacity(key_fields.len() + 1);
            for (index, field) in key_fields.iter().enumerate() {
                let data_index = self.read_fields.iter().position(|read| read.name() == field.name()).unwrap();
                on.push(column_pair(field.name(), index, data_index));
            }
            if let (true, Some(scope)) = (group.scoped, &self.scope) {
                let delete_index = key_fields.len() + usize::from(group.sequenced);
                on.push(column_pair(scope.name(), delete_index, scope_index));
            }
            let filter = match (group.sequenced, &self.data_sequence) {
                (true, Some(data_sequence)) => {
                    let residual = BinaryExpr::new(
                        Arc::new(Column::new(data_sequence.name(), 0)),
                        Operator::Lt,
                        Arc::new(Column::new(self.delete_sequence.name(), 1)),
                    );
                    Some(JoinFilter::new(
                        Arc::new(residual),
                        vec![
                            ColumnIndex { index: data_sequence_index, side: JoinSide::Right },
                            ColumnIndex { index: key_fields.len(), side: JoinSide::Left },
                        ],
                        Arc::new(Schema::new(vec![Arc::clone(data_sequence), Arc::clone(&self.delete_sequence)])),
                    ))
                },
                _ => None,
            };
            plan = Arc::new(HashJoinExec::try_new(
                deletes,
                plan,
                on,
                filter,
                &JoinType::RightAnti,
                None,
                PartitionMode::CollectLeft,
                NullEquality::NullEqualsNull,
                false,
            )?);
        }
        let columns = projected.fields().iter().enumerate().map(|(index, field)| {
            (Arc::new(Column::new(field.name(), index)) as Arc<dyn PhysicalExpr>, field.name().clone())
        });
        Ok(Arc::new(ProjectionExec::try_new(columns, plan)?))
    }

    fn key_fields(&self, keys: &[i32]) -> DataFusionResult<Fields> {
        let names = keys.iter().map(|&id| &self.schema.as_struct().fields().iter().find(|f| f.id == id).unwrap().name);
        names
            .map(|name| {
                let field = self.read_fields.iter().find(|field| field.name() == name);
                Ok(Arc::clone(field.unwrap()))
            })
            .collect()
    }

    /// Scans the delete files of `group` as `keys`, then the effective
    /// sequence number and the scope when the group compares them.
    async fn delete_scan(
        &self,
        inputs: &DeleteInputs<'_>,
        group: &DeleteGroup,
        keys: &Fields,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let mut fields = keys.to_vec();
        fields.extend(group.sequenced.then(|| Arc::clone(&self.delete_sequence)));
        fields.extend(self.scope.iter().filter(|_| group.scoped).cloned());
        let schema = Arc::new(Schema::new(fields));
        // Collected first: a mapping closure in the stream type would make
        // the `async_trait` scan future fail its higher-ranked `Send` check.
        let reads =
            group
                .files
                .iter()
                .enumerate()
                .map(|(ordinal, file)| async move {
                    Ok((ordinal, self.bound_delete_file(inputs, group, file, keys).await?))
                })
                .collect::<Vec<_>>();
        let files = stream::iter(reads).buffered(FOOTER_FETCH_CONCURRENCY);
        union_scan(inputs.state, inputs.store_url, files, group.files.len(), &schema, None).await
    }

    /// [`Self::delete_file`] with the sequence number and scope that
    /// `group` compares appended.
    async fn bound_delete_file(
        &self,
        inputs: &DeleteInputs<'_>,
        group: &DeleteGroup,
        file: &DeleteFile,
        keys: &Fields,
    ) -> DataFusionResult<ScanFile> {
        let (physical, mut binding, mut scan_file) = self.delete_file(inputs, &file.delete, keys).await?;
        let sequence = group.sequenced.then(|| (Arc::clone(&self.delete_sequence), file.sequence));
        let scope = self.scope.iter().filter(|_| group.scoped).map(|field| (Arc::clone(field), file.scope));
        append_constants(&mut binding, &mut scan_file, sequence.into_iter().chain(scope));
        Ok(ScanFile { physical, binding, file: scan_file, excluded: None })
    }

    /// Binds one delete file's key columns by field id. Every key must be a
    /// stored column: a missing one would otherwise read as NULL and match
    /// NULL data keys.
    async fn delete_file(
        &self,
        inputs: &DeleteInputs<'_>,
        delete: &FileScanTaskDeleteFile,
        keys: &Fields,
    ) -> DataFusionResult<(Fields, BoundProjection, PartitionedFile)> {
        let context = inputs.context;
        let location = delete.file_path();
        let reject =
            |message: &str| context.rejection(UnsupportedReason::DeleteFiles, message).with_fact("path", location);
        let (_, path) = split_location(location).ok_or_else(|| reject("a delete file uses an unsupported location"))?;
        let size = delete.file_size_in_bytes().ok_or_else(|| reject("an equality delete has no recorded size"))?;
        let (object, footer) = context
            .fetch_object_and_footer(
                inputs.store,
                inputs.store_url,
                Arc::clone(inputs.metadata_cache),
                inputs.metadata_size_hint,
                location,
                size,
                path,
            )
            .await?;
        let file_metadata = footer.file_metadata();
        let file_schema = parquet_to_arrow_schema(file_metadata.schema_descr(), file_metadata.key_value_metadata())?;
        let physical = parquet_to_arrow_schema(file_metadata.schema_descr(), None)?;
        let binding =
            FileBinding { last_column_id: context.last_column_id, spec: None, partition: None, name_mapping: None };
        let bound = binding.bind(&self.schema, keys, physical.fields(), file_schema.fields()).map_err(|rejection| {
            reject("an equality delete file cannot be bound to the table's key columns")
                .with_fact("column", rejection.field)
        })?;
        if !bound.constants.is_empty() || bound.indices.iter().any(|&index| index >= physical.fields().len()) {
            return Err(reject("an equality delete file lacks a key column").into());
        }
        let statistics = row_count_statistics(delete.record_count(), bound.schema.file_schema());
        let file = PartitionedFile::new_from_meta(object).with_statistics(Arc::new(statistics));
        Ok((file_schema.fields, bound, file))
    }
}

fn column_pair(name: &str, left: usize, right: usize) -> (Arc<dyn PhysicalExpr>, Arc<dyn PhysicalExpr>) {
    (Arc::new(Column::new(name, left)), Arc::new(Column::new(name, right)))
}

/// Appends per-file `Int64` constant columns after the binding's partition
/// columns. Each constant takes a name distinct from the file's physical and
/// partition columns so DataFusion's name-based partition substitution cannot
/// shadow a renamed physical column; `parquet_scan` restores the canonical
/// hidden name by position.
fn append_constants(
    binding: &mut BoundProjection,
    file: &mut PartitionedFile,
    constants: impl IntoIterator<Item = (FieldRef, i64)>,
) {
    let file_schema = Arc::clone(binding.schema.file_schema());
    let mut columns = binding.schema.table_partition_cols().to_vec();
    for (field, value) in constants {
        let mut name = field.name().clone();
        while file_schema.fields().iter().chain(&columns).any(|existing| existing.name() == &name) {
            name.push('_');
        }
        let field = if name == *field.name() { field } else { Arc::new(field.as_ref().clone().with_name(name)) };
        binding.indices.push(file_schema.fields().len() + columns.len());
        columns.push(field);
        file.partition_values.push(ScalarValue::Int64(Some(value)));
    }
    binding.schema = TableSchema::builder(file_schema).with_table_partition_cols(columns).build();
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion::{
        arrow::datatypes::{DataType, Field, Schema},
        common::ScalarValue,
        datasource::{listing::PartitionedFile, table_schema::TableSchema},
    };

    use super::append_constants;
    use crate::binding::BoundProjection;

    #[test]
    fn append_constants_disambiguates_colliding_physical_column_names() {
        let file_schema = Arc::new(Schema::new(vec![
            Field::new("_iceberg_data_sequence", DataType::Int64, false),
            Field::new("_iceberg_delete_scope", DataType::Utf8, true),
        ]));
        let mut binding =
            BoundProjection { schema: TableSchema::from(file_schema), indices: vec![0, 1], constants: Vec::new() };
        let mut file = PartitionedFile::new("part-0.parquet", 10);
        append_constants(
            &mut binding,
            &mut file,
            [
                (Arc::new(Field::new("_iceberg_data_sequence", DataType::Int64, false)), 7),
                (Arc::new(Field::new("_iceberg_delete_scope", DataType::Int64, false)), 3),
            ],
        );
        let partition_names: Vec<_> =
            binding.schema.table_partition_cols().iter().map(|field| field.name().as_str()).collect();
        assert_eq!(partition_names, ["_iceberg_data_sequence_", "_iceberg_delete_scope_"]);
        assert_eq!(binding.indices, [0, 1, 2, 3]);
        assert_eq!(file.partition_values, [ScalarValue::Int64(Some(7)), ScalarValue::Int64(Some(3))]);
    }
}
