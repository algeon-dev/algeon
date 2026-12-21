#![allow(dead_code, reason = "shared test helpers used across independent integration test targets")]

//! In-process Iceberg tables: a memory catalog over a local warehouse, data
//! files written by Iceberg's Parquet writer or by hand, and snapshots
//! committed with `fast_append` or assembled from hand-written manifests.

use std::{
    collections::HashMap,
    fs::{self, File},
    path::Path,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use algeon::error::{DataFusionErrorExt, Error as AlgeonError, ErrorCode};
use algeon_iceberg::IcebergCatalogProvider;
use datafusion::{
    arrow::{
        array::{ArrayRef, BooleanArray, Date32Array, Int32Array, Int64Array, RecordBatch, StringArray},
        datatypes::{DataType, Field, Schema as ArrowSchema, SchemaRef as ArrowSchemaRef},
    },
    common::Result as DataFusionResult,
    datasource::{physical_plan::FileScanConfig, source::DataSourceExec},
    parquet::{
        arrow::{ArrowWriter, PARQUET_FIELD_ID_META_KEY, arrow_writer::ArrowWriterOptions},
        file::properties::WriterProperties,
        schema::types::ColumnPath,
    },
    physical_plan::ExecutionPlan,
    prelude::SessionContext,
};
use iceberg::{
    Catalog, CatalogBuilder, MetadataLocation, NamespaceIdent, TableCreation, TableIdent,
    io::LocalFsStorageFactory,
    memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder},
    puffin::{Blob, CompressionCodec, DELETION_VECTOR_V1, PuffinReader, PuffinWriter},
    spec::{
        DataContentType, DataFile, DataFileBuilder, DataFileFormat, FormatVersion, Literal, MAIN_BRANCH,
        ManifestContentType, ManifestListWriter, ManifestWriterBuilder, NestedField, Operation, PrimitiveType, Schema,
        Snapshot, Struct, Summary, TableMetadata, TableMetadataBuilder, Transform, Type, UnboundPartitionField,
        UnboundPartitionSpec,
    },
    table::Table,
    transaction::{ApplyTransactionAction, Transaction},
    writer::{
        IcebergWriter, IcebergWriterBuilder,
        base_writer::data_file_writer::DataFileWriterBuilder,
        file_writer::{
            ParquetWriterBuilder,
            location_generator::{DefaultFileNameGenerator, DefaultLocationGenerator},
            rolling_writer::RollingFileWriterBuilder,
        },
    },
};
use tempfile::TempDir;

pub(crate) const NAMESPACE: &str = "ns";

static FILE_PREFIX: AtomicUsize = AtomicUsize::new(0);

/// A memory catalog whose warehouse is a temporary local directory.
pub(crate) struct Warehouse {
    pub(crate) dir: TempDir,
    pub(crate) catalog: Arc<dyn Catalog>,
}

impl Warehouse {
    pub(crate) async fn new() -> Self {
        Self::with_properties(HashMap::new()).await
    }

    /// A warehouse whose catalog FileIO also receives `properties`.
    pub(crate) async fn with_properties(properties: HashMap<String, String>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut catalog_properties = properties;
        catalog_properties.insert(MEMORY_CATALOG_WAREHOUSE.to_string(), format!("file://{}", dir.path().display()));
        let catalog = MemoryCatalogBuilder::default()
            .with_storage_factory(Arc::new(LocalFsStorageFactory))
            .load("test", catalog_properties)
            .await
            .unwrap();
        catalog.create_namespace(&NamespaceIdent::new(NAMESPACE.to_string()), HashMap::new()).await.unwrap();
        Self { dir, catalog: Arc::new(catalog) }
    }

    pub(crate) fn ident(name: &str) -> TableIdent {
        TableIdent::new(NamespaceIdent::new(NAMESPACE.to_string()), name.to_string())
    }

    pub(crate) async fn create_table(
        &self,
        name: &str,
        schema: Schema,
        partition_spec: Option<UnboundPartitionSpec>,
        properties: HashMap<String, String>,
    ) -> Table {
        let creation = TableCreation::builder()
            .name(name.to_string())
            .schema(schema)
            .partition_spec_opt(partition_spec)
            .properties(properties)
            .build();
        self.catalog.create_table(&NamespaceIdent::new(NAMESPACE.to_string()), creation).await.unwrap()
    }

    pub(crate) async fn append(&self, table: &Table, files: Vec<DataFile>) -> Table {
        let transaction = Transaction::new(table);
        let transaction = transaction.fast_append().add_data_files(files).apply(transaction).unwrap();
        transaction.commit(self.catalog.as_ref()).await.unwrap()
    }

    pub(crate) async fn commit_schema(&self, table: &Table, schema: Schema) -> Table {
        let metadata = TableMetadataBuilder::new_from_metadata(table.metadata().clone(), None)
            .add_current_schema(schema)
            .unwrap()
            .build()
            .unwrap()
            .metadata;
        let location = write_metadata(table, &metadata).await;
        self.catalog.drop_table(table.identifier()).await.unwrap();
        self.catalog.register_table(table.identifier(), location).await.unwrap();
        let updated = self.catalog.load_table(table.identifier()).await.unwrap();
        assert_eq!(updated.metadata().current_snapshot_id(), table.metadata().current_snapshot_id());
        assert_ne!(updated.metadata().current_schema_id(), table.metadata().current_schema_id());
        updated
    }

    /// Field 2 changed from required `amount` to optional `value_now`.
    /// Only the second layout contains the new `amount` (field 3).
    pub(crate) async fn mixed_layouts(&self, name: &str, reverse: bool) {
        let long = Type::Primitive(PrimitiveType::Long);
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", long.clone()).into(),
                NestedField::optional(2, "value_now", long.clone()).into(),
                NestedField::optional(3, "amount", long).into(),
            ])
            .build()
            .unwrap();
        let table = self.create_table(name, schema, None, HashMap::new()).await;
        let old = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                field_with_id("id", DataType::Int64, false, 1),
                field_with_id("amount", DataType::Int64, false, 2),
            ])),
            vec![Arc::new(Int64Array::from(vec![101, 102])), Arc::new(Int64Array::from(vec![1, 2]))],
        )
        .unwrap();
        let new = RecordBatch::try_new(
            Arc::new(ArrowSchema::new(vec![
                field_with_id("amount", DataType::Int64, true, 3),
                field_with_id("id", DataType::Int64, false, 1),
                field_with_id("value_now", DataType::Int64, true, 2),
            ])),
            vec![
                Arc::new(Int64Array::from(vec![Some(50), None])),
                Arc::new(Int64Array::from(vec![103, 104])),
                Arc::new(Int64Array::from(vec![Some(1), None])),
            ],
        )
        .unwrap();
        let mut files = Vec::new();
        for (index, batch) in [old, new].iter().enumerate() {
            let path = self.local_path(&format!("{name}-{index}.parquet"));
            let size = write_parquet(path.as_ref(), batch);
            files.push(data_file(&format!("file://{path}"), size, 2).build().unwrap());
        }
        if reverse {
            files.reverse();
        }
        self.append(&table, files).await;
    }

    /// Registers `people` before deletes and `deleted` after deletes.
    pub(crate) async fn deleted_people(&self) {
        let table = self.create_table("people", people_schema(), None, HashMap::new()).await;
        let mut files = Vec::new();
        for start in [1, 101, 201] {
            let ids = (start..start + 8).collect::<Vec<_>>();
            let schema = people_arrow_schema(Some([1, 2, 3]));
            let batch = people_batch(&schema, &ids);
            let years = ids
                .iter()
                .map(|&id| (id % 2 == 1).then(|| 2000 + i32::try_from(id / 100).unwrap()))
                .collect::<Vec<_>>();
            let batch = RecordBatch::try_new(
                schema,
                vec![Arc::clone(batch.column(0)), Arc::clone(batch.column(1)), Arc::new(Int32Array::from(years))],
            )
            .unwrap();
            let path = self.local_path(&format!("people-{start}.parquet"));
            let properties = WriterProperties::builder().set_max_row_group_row_count(Some(4)).build();
            let mut writer =
                ArrowWriter::try_new(File::create(&path).unwrap(), batch.schema(), Some(properties)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            let size = fs::metadata(&path).unwrap().len();
            files.push(data_file(&format!("file://{path}"), size, 8).build().unwrap());
        }
        let paths = files.iter().map(|file| file.file_path().to_string()).collect::<Vec<_>>();
        let [first, second, third] = [0, 1, 2].map(|index| paths[index].as_str());
        // Offsets 4 and 7 are the first and last rows of the second row group.
        let multi_file =
            self.write_position_deletes("multiple.parquet", &[(first, 4), (first, 7), (second, 4), (second, 7)]);
        // Repeat a delete for the second data file and delete every row of the third.
        let mut positions = vec![(second, 4)];
        positions.extend((0..8).map(|pos| (third, pos)));
        let overlapping = self.write_position_deletes("overlapping.parquet", &positions);
        let last_only = self.create_table("last_only", people_schema(), None, HashMap::new()).await;
        let last_only = self.append(&last_only, vec![files[2].clone()]).await;
        self.commit_deletes(&last_only, "all_deleted", vec![overlapping.clone()]).await;
        let dv_table = self.create_table("dv_people", people_schema(), None, HashMap::new()).await;
        let dv_table = self.append(&dv_table, files.clone()).await;
        let table = self.append(&table, files).await;
        self.commit_deletes(&table, "deleted", vec![multi_file, overlapping]).await;
        // `dv_legacy` deletes offsets 0 and 3 of the first file and 1 of the
        // second in Parquet. After the V3 upgrade, `dv_deleted` adds one
        // Puffin file whose vectors delete offsets 0 and 5 of the first file
        // and every row of the third. The first file's vector supersedes its
        // Parquet deletes, so offset 3 is visible again.
        let legacy = self.write_position_deletes("legacy.parquet", &[(first, 0), (first, 3), (second, 1)]);
        let legacy = self.commit_deletes(&dv_table, "dv_legacy", vec![legacy]).await;
        let upgraded = self.upgrade_to_v3(&legacy).await;
        let (first_vector, first_count) = deletion_vector_blob([0, 5]);
        let (third_vector, third_count) = deletion_vector_blob(0..8);
        let vectors = vec![(first, first_vector, first_count), (third, third_vector, third_count)];
        let vectors = self.write_deletion_vectors(&upgraded, "vectors.puffin", vectors).await;
        self.commit_deletes(&upgraded, "dv_deleted", vectors).await;
    }

    /// Tables with equality deletes over `people_schema` rows `(id, name,
    /// year)`, partitioned by identity `year`.
    ///
    /// - `eq_scoped`: data at sequence 1, then at sequence 2 a delete of
    ///   names `a` (twice) and NULL in year 2000 and a new year-2000 row 31
    ///   named `a`, which the delete does not reach.
    /// - `eq_deleted`: rows 21 (`a`) and 22 (NULL) at sequence 3, then
    ///   after the spec becomes unpartitioned a global delete of ids 12 and
    ///   21 at sequence 4.
    /// - `eq_mixed`: `eq_deleted` plus a position delete of row 22.
    /// - `eq_composite`: unpartitioned; one delete on `(name, year)` with a
    ///   payload column and NULL keys, another on `id`.
    /// - `eq_promoted`: unpartitioned; ids 0..10 with `year` = id % 5 stored
    ///   as int, a delete of year 1 stored as int, then `year` promoted to
    ///   long, ids 10..20 stored as long and a delete of year 2 stored as
    ///   long.
    ///
    /// It ends with [`Self::flag_and_date_deletes`].
    pub(crate) async fn equality_deletes(&self) {
        let year = UnboundPartitionField::builder()
            .source_ids(vec![3])
            .name("year".to_string())
            .transform(Transform::Identity)
            .build()
            .unwrap();
        let by_year = UnboundPartitionSpec::builder().add_partition_field(year).unwrap().build();
        let table = self.create_table("eq_original", people_schema(), Some(by_year), HashMap::new()).await;
        let spec_id = table.metadata().default_partition_spec_id();
        let year_file = |name: &str, year: i32, rows: &[(i64, Option<&str>)]| {
            let rows = rows.iter().map(|&(id, name)| (id, name, Some(year))).collect::<Vec<_>>();
            self.write_rows(name, &rows)
                .partition(Struct::from_iter([Some(Literal::int(year))]))
                .partition_spec_id(spec_id)
                .build()
                .unwrap()
        };
        let first = year_file(
            "eq-2000.parquet",
            2000,
            &[(1, Some("a")), (2, Some("a")), (3, Some("b")), (4, None), (5, Some("c"))],
        );
        let other = year_file("eq-2001.parquet", 2001, &[(11, Some("a")), (12, Some("b")), (13, None)]);
        let table = self.append(&table, vec![first, other]).await;
        let names = self
            .write_equality_deletes(
                "eq-names.parquet",
                &[2],
                &[(None, Some("a"), None), (None, Some("a"), None), (None, None, None)],
            )
            .partition(Struct::from_iter([Some(Literal::int(2000))]))
            .partition_spec_id(spec_id)
            .build()
            .unwrap();
        let same_sequence = year_file("eq-2000-same.parquet", 2000, &[(31, Some("a"))]);
        let table = self.commit_deletes_with_data(&table, "eq_working", vec![names], vec![same_sequence]).await;
        let pinned = table.metadata_location().unwrap().to_string();
        self.catalog.register_table(&Self::ident("eq_scoped"), pinned).await.unwrap();
        let later = year_file("eq-2000-later.parquet", 2000, &[(21, Some("a")), (22, None)]);
        let later_path = later.file_path().to_string();
        let table = self.append(&table, vec![later]).await;
        let table = self.set_default_spec(&table, UnboundPartitionSpec::builder().build()).await;
        let ids = self
            .write_equality_deletes("eq-ids.parquet", &[1], &[(Some(12), None, None), (Some(21), None, None)])
            .partition_spec_id(table.metadata().default_partition_spec_id())
            .build()
            .unwrap();
        let table = self.commit_deletes(&table, "eq_deleted", vec![ids]).await;
        // Without a partition, the delete reaches the data file by path.
        let position = self.write_position_deletes("eq-positions.parquet", &[(&later_path, 1)]);
        let position = DataFileBuilder::default()
            .content(DataContentType::PositionDeletes)
            .file_path(position.file_path().to_string())
            .file_format(DataFileFormat::Parquet)
            .partition(Struct::empty())
            .record_count(1)
            .file_size_in_bytes(position.file_size_in_bytes())
            .referenced_data_file(Some(later_path))
            .partition_spec_id(table.metadata().default_partition_spec_id())
            .build()
            .unwrap();
        self.commit_deletes(&table, "eq_mixed", vec![position]).await;

        let table = self.create_table("eq_composite_original", people_schema(), None, HashMap::new()).await;
        let rows = [
            (1, Some("a"), Some(2000)),
            (2, Some("a"), None),
            (3, None, Some(2000)),
            (4, None, None),
            (5, Some("b"), Some(1999)),
        ];
        let table = self.append(&table, vec![self.write_rows("eq-composite.parquet", &rows).build().unwrap()]).await;
        // The id column is payload: its values do not take part in matching.
        let pairs = [(Some(9), Some("a"), Some(2000)), (Some(9), Some("a"), Some(2000)), (Some(9), None, None)];
        let pairs = self.write_equality_deletes("eq-pairs.parquet", &[2, 3], &pairs).build().unwrap();
        let ids =
            self.write_equality_deletes("eq-composite-ids.parquet", &[1], &[(Some(5), None, None)]).build().unwrap();
        let table = self.commit_deletes(&table, "eq_composite", vec![pairs.clone(), ids.clone()]).await;
        // Keys bind by field id: renaming `name` keeps the deletes.
        let renamed = Schema::builder()
            .with_schema_id(table.metadata().current_schema_id() + 1)
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                NestedField::optional(2, "label", Type::Primitive(PrimitiveType::String)).into(),
                NestedField::optional(3, "year", Type::Primitive(PrimitiveType::Int)).into(),
            ])
            .build()
            .unwrap();
        let renamed = self.commit_schema(&table, renamed).await;
        let pinned = renamed.metadata_location().unwrap().to_string();
        self.catalog.register_table(&Self::ident("eq_renamed"), pinned).await.unwrap();

        // V3: a deletion vector of row 2 alongside the same equality deletes.
        let table = self.create_table("eq_v3_original", people_schema(), None, HashMap::new()).await;
        let table = self.upgrade_to_v3(&table).await;
        let data = self.write_rows("eq-v3.parquet", &rows).build().unwrap();
        let target = data.file_path().to_string();
        let table = self.append(&table, vec![data]).await;
        let (vector, count) = deletion_vector_blob([1]);
        let mut deletes = self.write_deletion_vectors(&table, "eq-v3.puffin", vec![(&target, vector, count)]).await;
        deletes.extend([pairs, ids]);
        self.commit_deletes(&table, "eq_v3", deletes).await;

        let table = self.create_table("eq_promoted_original", people_schema(), None, HashMap::new()).await;
        let rows = (0..10).map(|id| (id, None, Some(i32::try_from(id % 5).unwrap()))).collect::<Vec<_>>();
        let table = self.append(&table, vec![self.write_rows("eq-promoted-int.parquet", &rows).build().unwrap()]).await;
        let int_key = self.write_equality_deletes("eq-promoted-int-key.parquet", &[3], &[(None, None, Some(1))]);
        let table = self.commit_deletes(&table, "eq_promoted_int", vec![int_key.build().unwrap()]).await;
        let mut promoted = people_schema().as_struct().fields().to_vec();
        promoted[2] = NestedField::optional(3, "year", Type::Primitive(PrimitiveType::Long)).into();
        let promoted = Schema::builder()
            .with_schema_id(table.metadata().current_schema_id() + 1)
            .with_fields(promoted)
            .build()
            .unwrap();
        let table = self.commit_schema(&table, promoted).await;
        let long_years = |name: &str, ids: std::ops::Range<i64>, key: bool| {
            let fields =
                vec![field_with_id("id", DataType::Int64, false, 1), field_with_id("year", DataType::Int64, true, 3)];
            let (ids, years): (Vec<_>, Vec<_>) = ids.map(|id| (id, id % 5)).unzip();
            let columns: Vec<ArrayRef> = if key {
                vec![Arc::new(Int64Array::from(years))]
            } else {
                vec![Arc::new(Int64Array::from(ids)), Arc::new(Int64Array::from(years))]
            };
            let fields = if key { vec![fields[1].clone()] } else { fields };
            let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).unwrap();
            let path = self.local_path(name);
            let size = write_parquet(path.as_ref(), &batch);
            data_file(&format!("file://{path}"), size, u64::try_from(batch.num_rows()).unwrap())
        };
        let table =
            self.append(&table, vec![long_years("eq-promoted-long.parquet", 10..20, false).build().unwrap()]).await;
        let mut long_key = long_years("eq-promoted-long-key.parquet", 2..3, true);
        long_key.content(DataContentType::EqualityDeletes).equality_ids(Some(vec![3]));
        self.commit_deletes(&table, "eq_promoted", vec![long_key.build().unwrap()]).await;
        self.flag_and_date_deletes().await;
    }

    /// Equality deletes on Boolean and Date keys over one base table
    /// partitioned by `region`, with `(flag, day)` pairs `(true, d0)`,
    /// `(false, d0)`, `(NULL, d1)`, `(true, NULL)`, `(false, d1)` and
    /// `(NULL, NULL)`, where `d0` is before the epoch. Region `x` holds ids
    /// 1 to 6 and region `y` ids 11 to 16, both at sequence 1.
    ///
    /// - `eq_flag`: a delete of `flag` in (true, true, NULL) in region `x`,
    ///   with a same-sequence file of ids 21 `(true, d0)` and 22
    ///   `(NULL, NULL)` that it does not reach.
    /// - `eq_day`: a delete of `day` in (`d0`, NULL) in region `x`, with the
    ///   same file.
    /// - `eq_flag_day_region`: after the spec becomes unpartitioned, one
    ///   global delete on `(flag, day, region)` of `(true, d0, 'x')`,
    ///   `(NULL, NULL, 'y')` and `(false, d1, 'z')`. It removes ids 1 and 16.
    pub(crate) async fn flag_and_date_deletes(&self) {
        const D0: i32 = -1;
        const D1: i32 = 20_000;
        let schema = Schema::builder()
            .with_fields(vec![
                NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
                NestedField::optional(2, "flag", Type::Primitive(PrimitiveType::Boolean)).into(),
                NestedField::optional(3, "day", Type::Primitive(PrimitiveType::Date)).into(),
                NestedField::optional(4, "region", Type::Primitive(PrimitiveType::String)).into(),
            ])
            .build()
            .unwrap();
        let region = UnboundPartitionField::builder()
            .source_ids(vec![4])
            .name("region".to_string())
            .transform(Transform::Identity)
            .build()
            .unwrap();
        let by_region = UnboundPartitionSpec::builder().add_partition_field(region).unwrap().build();
        let table = self.create_table("eq_flag_original", schema, Some(by_region), HashMap::new()).await;
        let spec_id = table.metadata().default_partition_spec_id();

        let ids = |ids: Vec<i64>| {
            (field_with_id("id", DataType::Int64, false, 1), Arc::new(Int64Array::from(ids)) as ArrayRef)
        };
        let flags = |flags: Vec<Option<bool>>| {
            (field_with_id("flag", DataType::Boolean, true, 2), Arc::new(BooleanArray::from(flags)) as ArrayRef)
        };
        let days = |days: Vec<Option<i32>>| {
            (field_with_id("day", DataType::Date32, true, 3), Arc::new(Date32Array::from(days)) as ArrayRef)
        };
        let regions = |regions: Vec<&str>| {
            (field_with_id("region", DataType::Utf8, true, 4), Arc::new(StringArray::from(regions)) as ArrayRef)
        };
        let write = |name: &str, columns: Vec<(Field, ArrayRef)>| {
            let (fields, columns): (Vec<_>, Vec<_>) = columns.into_iter().unzip();
            let rows = columns[0].len() as u64;
            let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).unwrap();
            let path = self.local_path(name);
            let size = write_parquet(path.as_ref(), &batch);
            data_file(&format!("file://{path}"), size, rows)
        };
        let in_region = |mut file: DataFileBuilder, region: &str| {
            file.partition(Struct::from_iter([Some(Literal::string(region))]));
            file.partition_spec_id(spec_id).build().unwrap()
        };
        let pairs = [
            (Some(true), Some(D0)),
            (Some(false), Some(D0)),
            (None, Some(D1)),
            (Some(true), None),
            (Some(false), Some(D1)),
            (None, None),
        ];
        let data = |name: &str, region: &str, first: i64, pairs: &[(Option<bool>, Option<i32>)]| {
            let rows = (first..).take(pairs.len()).collect();
            let columns = vec![
                ids(rows),
                flags(pairs.iter().map(|pair| pair.0).collect()),
                days(pairs.iter().map(|pair| pair.1).collect()),
                regions(vec![region; pairs.len()]),
            ];
            in_region(write(name, columns), region)
        };
        let base = vec![data("flag-x.parquet", "x", 1, &pairs), data("flag-y.parquet", "y", 11, &pairs)];
        let table = self.append(&table, base).await;
        let same_sequence = vec![data("flag-x-same.parquet", "x", 21, &[(Some(true), Some(D0)), (None, None)])];
        let delete = |name: &str, keys: &[i32], columns: Vec<(Field, ArrayRef)>| {
            let mut file = write(name, columns);
            file.content(DataContentType::EqualityDeletes).equality_ids(Some(keys.to_vec()));
            file
        };

        let flag_keys = delete("flag-keys.parquet", &[2], vec![flags(vec![Some(true), Some(true), None])]);
        let flag_keys = in_region(flag_keys, "x");
        self.commit_deletes_with_data(&table, "eq_flag", vec![flag_keys], same_sequence.clone()).await;
        let day_keys = delete("day-keys.parquet", &[3], vec![days(vec![Some(D0), None])]);
        let day_keys = in_region(day_keys, "x");
        self.commit_deletes_with_data(&table, "eq_day", vec![day_keys], same_sequence).await;

        // Replacing the default spec replaces the catalog entry of `table`.
        let table = self.set_default_spec(&table, UnboundPartitionSpec::builder().build()).await;
        let keys = vec![
            flags(vec![Some(true), None, Some(false)]),
            days(vec![Some(D0), None, Some(D1)]),
            regions(vec!["x", "y", "z"]),
        ];
        let mut global = delete("flag-day-region-keys.parquet", &[2, 3, 4], keys);
        global.partition_spec_id(table.metadata().default_partition_spec_id());
        self.commit_deletes(&table, "eq_flag_day_region", vec![global.build().unwrap()]).await;
    }

    /// A data file of `(id, name, year)` rows written with field ids.
    pub(crate) fn write_rows(&self, name: &str, rows: &[(i64, Option<&str>, Option<i32>)]) -> DataFileBuilder {
        let batch = RecordBatch::try_new(
            people_arrow_schema(Some([1, 2, 3])),
            vec![
                Arc::new(Int64Array::from_iter_values(rows.iter().map(|row| row.0))),
                Arc::new(StringArray::from_iter(rows.iter().map(|row| row.1))),
                Arc::new(Int32Array::from_iter(rows.iter().map(|row| row.2))),
            ],
        )
        .unwrap();
        let path = self.local_path(name);
        let size = write_parquet(path.as_ref(), &batch);
        data_file(&format!("file://{path}"), size, rows.len() as u64)
    }

    /// An equality delete file on `equality_ids` with columns `id`, `name`
    /// and `year`. A column is written when it is a key or any row sets it.
    pub(crate) fn write_equality_deletes(
        &self,
        name: &str,
        equality_ids: &[i32],
        rows: &[(Option<i64>, Option<&str>, Option<i32>)],
    ) -> DataFileBuilder {
        let written = |id: i32, set: bool| equality_ids.contains(&id) || set;
        let mut fields = Vec::new();
        let mut columns: Vec<ArrayRef> = Vec::new();
        if written(1, rows.iter().any(|row| row.0.is_some())) {
            // `id` is required, as Iceberg writers store it.
            fields.push(field_with_id("id", DataType::Int64, false, 1));
            columns.push(Arc::new(Int64Array::from_iter_values(rows.iter().map(|row| row.0.unwrap()))));
        }
        if written(2, rows.iter().any(|row| row.1.is_some())) {
            fields.push(field_with_id("name", DataType::Utf8, true, 2));
            columns.push(Arc::new(StringArray::from_iter(rows.iter().map(|row| row.1))));
        }
        if written(3, rows.iter().any(|row| row.2.is_some())) {
            fields.push(field_with_id("year", DataType::Int32, true, 3));
            columns.push(Arc::new(Int32Array::from_iter(rows.iter().map(|row| row.2))));
        }
        let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), columns).unwrap();
        let path = self.local_path(name);
        let size = write_parquet(path.as_ref(), &batch);
        let mut builder = data_file(&format!("file://{path}"), size, rows.len() as u64);
        builder.content(DataContentType::EqualityDeletes).equality_ids(Some(equality_ids.to_vec()));
        builder
    }

    /// `table` with `spec` as its default partition spec.
    pub(crate) async fn set_default_spec(&self, table: &Table, spec: UnboundPartitionSpec) -> Table {
        let metadata = TableMetadataBuilder::new_from_metadata(table.metadata().clone(), None)
            .add_default_partition_spec(spec)
            .unwrap()
            .build()
            .unwrap()
            .metadata;
        let location = write_metadata(table, &metadata).await;
        self.catalog.drop_table(table.identifier()).await.unwrap();
        self.catalog.register_table(table.identifier(), location).await.unwrap()
    }

    pub(crate) async fn retry_deletes(&self) {
        use datafusion::parquet::basic::{Compression, Encoding};

        const ROWS_PER_GROUP: usize = 4096;
        const GROUPS: usize = 8;
        let table = self.create_table("retry_original", people_schema(), None, HashMap::new()).await;
        let schema = Arc::new(ArrowSchema::new(vec![field_with_id("id", DataType::Int64, false, 1)]));
        let path = self.local_path("retry-data.parquet");
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(ROWS_PER_GROUP))
            // Tiny pages make decoder scratch larger than the output frame.
            .set_data_page_row_count_limit(1)
            .set_write_batch_size(1)
            .set_compression(Compression::UNCOMPRESSED)
            .set_encoding(Encoding::PLAIN)
            .set_dictionary_enabled(false)
            .build();
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), Arc::clone(&schema), Some(properties)).unwrap();
        let mut deleted_positions = Vec::new();
        let location = format!("file://{path}");
        for group in 0..GROUPS {
            let start = i64::try_from(group * ROWS_PER_GROUP).unwrap();
            let end = i64::try_from((group + 1) * ROWS_PER_GROUP).unwrap();
            let ids = Int64Array::from_iter_values(start..end);
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids)]).unwrap();
            writer.write(&batch).unwrap();
            deleted_positions.extend([(location.as_str(), start), (location.as_str(), end - 1)]);
        }
        writer.close().unwrap();
        let size = fs::metadata(&path).unwrap().len();
        let rows = u64::try_from(GROUPS * ROWS_PER_GROUP).unwrap();
        let file = data_file(&location, size, rows).build().unwrap();
        let table = self.append(&table, vec![file.clone()]).await;
        let deletes = self.write_position_deletes("retry-deletes.parquet", &deleted_positions);
        let deleted = self.commit_deletes(&table, "retry_deleted", vec![deletes]).await;
        // A later snapshot of the same file also deletes the middle row of each group.
        let middle = (0..GROUPS)
            .map(|group| (location.as_str(), i64::try_from(group * ROWS_PER_GROUP + ROWS_PER_GROUP / 2).unwrap()))
            .collect::<Vec<_>>();
        let more = self.write_position_deletes("retry-more-deletes.parquet", &middle);
        self.commit_deletes(&deleted, "retry_more_deleted", vec![more]).await;
        let positions = deleted_positions.iter().map(|(_, position)| u32::try_from(*position).unwrap());
        self.vector_twin("retry_dv", file, positions).await;
    }

    /// One file of four row groups of 256 rows. Group `g` holds ids `g`,
    /// `g + 4`, and so on, so every group's bounds hold most ids and a Bloom
    /// filter on `id` tells the groups apart.
    /// - `bloom`: no deletes.
    /// - `bloom_position`: a position delete removes id 42.
    /// - `bloom_equality`: an equality delete removes id 42.
    pub(crate) async fn bloom_filters(&self) {
        const GROUPS: i64 = 4;
        const ROWS_PER_GROUP: i64 = 256;
        let schema = people_arrow_schema(Some([1, 2, 3]));
        let id = ColumnPath::from("id");
        let properties = WriterProperties::builder()
            .set_column_bloom_filter_enabled(id.clone(), true)
            .set_column_bloom_filter_fpp(id.clone(), 0.0001)
            .set_column_bloom_filter_max_ndv(id, ROWS_PER_GROUP as u64)
            .build();
        let path = self.local_path("bloom.parquet");
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), Arc::clone(&schema), Some(properties)).unwrap();
        for group in 0..GROUPS {
            let ids = (0..ROWS_PER_GROUP).map(|row| group + GROUPS * row).collect::<Vec<_>>();
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from(ids.clone())),
                Arc::new(StringArray::from_iter_values(ids.iter().map(|id| format!("{id:0400}")))),
                Arc::new(Int32Array::from_iter_values(ids.iter().map(|id| *id as i32))),
            ];
            writer.write(&RecordBatch::try_new(Arc::clone(&schema), columns).unwrap()).unwrap();
            writer.flush().unwrap();
        }
        writer.close().unwrap();
        let location = format!("file://{path}");
        let rows = (GROUPS * ROWS_PER_GROUP) as u64;
        let file = data_file(&location, fs::metadata(&path).unwrap().len(), rows).build().unwrap();
        let table = self.create_table("bloom", people_schema(), None, HashMap::new()).await;
        let table = self.append(&table, vec![file]).await;
        // Id 42 is row 10 of group 2.
        let position =
            self.write_position_deletes("bloom-pos.parquet", &[(location.as_str(), 2 * ROWS_PER_GROUP + 10)]);
        self.commit_deletes(&table, "bloom_position", vec![position]).await;
        let equality = self.write_equality_deletes("bloom-eq.parquet", &[1], &[(Some(42), None, None)]);
        self.commit_deletes(&table, "bloom_equality", vec![equality.build().unwrap()]).await;
    }

    /// Files whose footers name the Parquet root group differently, as
    /// Arrow (`arrow_schema`) and Spark (`table`) writers do.
    /// - `roots_mixed`: ids 0..100 from the Arrow writer and 100..200 under a
    ///   root named `table`.
    /// - `roots_eq`: ids 0..100 at sequence 1, then at sequence 2 an equality
    ///   delete of ids 5, 150 and 250 committed with ids 100..200 from the
    ///   Arrow writer and 200..300 under `table`, which it does not delete.
    pub(crate) async fn mixed_writer_roots(&self) {
        let first = self.write_ids("roots-arrow.parquet", 0..100, None);
        let table = self.create_table("roots_mixed", people_schema(), None, HashMap::new()).await;
        let spark = self.write_ids("roots-table.parquet", 100..200, Some("table"));
        self.append(&table, vec![first.clone(), spark]).await;
        let table = self.create_table("roots_eq_original", people_schema(), None, HashMap::new()).await;
        let table = self.append(&table, vec![first]).await;
        let deletes = self
            .write_equality_deletes(
                "roots-ids.parquet",
                &[1],
                &[(Some(5), None, None), (Some(150), None, None), (Some(250), None, None)],
            )
            .build()
            .unwrap();
        let same_commit = vec![
            self.write_ids("roots-arrow-same.parquet", 100..200, None),
            self.write_ids("roots-table-same.parquet", 200..300, Some("table")),
        ];
        self.commit_deletes_with_data(&table, "roots_eq", vec![deletes], same_commit).await;
    }

    /// A data file of `ids` in field 1, its root group named `root` or the
    /// Arrow writer's default.
    fn write_ids(&self, name: &str, ids: std::ops::Range<i64>, root: Option<&str>) -> DataFile {
        let schema = Arc::new(ArrowSchema::new(vec![field_with_id("id", DataType::Int64, false, 1)]));
        let rows = ids.end - ids.start;
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from_iter_values(ids))]).unwrap();
        let path = self.local_path(name);
        let mut options = ArrowWriterOptions::new();
        if let Some(root) = root {
            options = options.with_schema_root(root.to_string());
        }
        let mut writer = ArrowWriter::try_new_with_options(File::create(&path).unwrap(), schema, options).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let size = fs::metadata(&path).unwrap().len();
        data_file(&format!("file://{path}"), size, u64::try_from(rows).unwrap()).build().unwrap()
    }

    /// `keys_deleted`: ids 0..2^21 in one file of eight row groups, and an
    /// equality delete of every even id: 2^20 keys, 8 MiB decoded.
    pub(crate) async fn large_key_deletes(&self) {
        let table = self.create_table("keys_original", people_schema(), None, HashMap::new()).await;
        let schema = Arc::new(ArrowSchema::new(vec![field_with_id("id", DataType::Int64, false, 1)]));
        let write = |name: &str, ids: Vec<i64>, groups: usize| {
            let path = self.local_path(name);
            let properties = WriterProperties::builder().set_max_row_group_row_count(Some(ids.len() / groups)).build();
            let mut writer =
                ArrowWriter::try_new(File::create(&path).unwrap(), Arc::clone(&schema), Some(properties)).unwrap();
            let rows = ids.len() as u64;
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(Int64Array::from(ids))]).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            data_file(&format!("file://{path}"), fs::metadata(&path).unwrap().len(), rows)
        };
        let data = write("keys-data.parquet", (0..1 << 21).collect(), 8).build().unwrap();
        let table = self.append(&table, vec![data]).await;
        let mut keys = write("keys-even.parquet", (0..1 << 21).step_by(2).collect(), 1);
        keys.content(DataContentType::EqualityDeletes).equality_ids(Some(vec![1]));
        self.commit_deletes(&table, "keys_deleted", vec![keys.build().unwrap()]).await;
    }

    /// `{name}_deleted`: a V3 table of the one data file `file` whose
    /// deletion vector deletes `positions`.
    async fn vector_twin(&self, name: &str, file: DataFile, positions: impl IntoIterator<Item = u32>) {
        let table = self.create_table(&format!("{name}_original"), people_schema(), None, HashMap::new()).await;
        let table = self.upgrade_to_v3(&table).await;
        let target = file.file_path().to_string();
        let table = self.append(&table, vec![file]).await;
        let (vector, count) = deletion_vector_blob(positions);
        let vectors = vec![(target.as_str(), vector, count)];
        let vectors = self.write_deletion_vectors(&table, &format!("{name}.puffin"), vectors).await;
        self.commit_deletes(&table, &format!("{name}_deleted"), vectors).await;
    }

    /// `streamed_deleted`: one file of 32 groups of 65,536 rows with ids equal
    /// to positions, minus the rows [`streamed_row_is_deleted`] names. Decoded,
    /// the file takes 16 MiB; one group takes 512 KiB. `streamed_dv_deleted`
    /// deletes the same rows with a deletion vector.
    pub(crate) async fn streamed_deletes(&self) {
        use datafusion::parquet::basic::{Compression, Encoding};

        let table = self.create_table("streamed_original", people_schema(), None, HashMap::new()).await;
        let schema = Arc::new(ArrowSchema::new(vec![field_with_id("id", DataType::Int64, false, 1)]));
        let path = self.local_path("streamed-data.parquet");
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(STREAMED_ROWS_PER_GROUP as usize))
            .set_compression(Compression::UNCOMPRESSED)
            .set_encoding(Encoding::PLAIN)
            .set_dictionary_enabled(false)
            .build();
        let mut writer =
            ArrowWriter::try_new(File::create(&path).unwrap(), Arc::clone(&schema), Some(properties)).unwrap();
        for group in 0..STREAMED_GROUPS {
            let start = group * STREAMED_ROWS_PER_GROUP;
            let ids = Int64Array::from_iter_values(start..start + STREAMED_ROWS_PER_GROUP);
            writer.write(&RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids)]).unwrap()).unwrap();
        }
        writer.close().unwrap();
        let size = fs::metadata(&path).unwrap().len();
        let location = format!("file://{path}");
        let rows = u64::try_from(STREAMED_GROUPS * STREAMED_ROWS_PER_GROUP).unwrap();
        let file = data_file(&location, size, rows).build().unwrap();
        let table = self.append(&table, vec![file.clone()]).await;
        let deleted = (0..STREAMED_GROUPS * STREAMED_ROWS_PER_GROUP).filter(|&id| streamed_row_is_deleted(id));
        let positions = deleted.clone().map(|id| (location.as_str(), id)).collect::<Vec<_>>();
        let deletes = self.write_position_deletes("streamed-deletes.parquet", &positions);
        self.commit_deletes(&table, "streamed_deleted", vec![deletes]).await;
        // Groups of 65,536 rows give the vector one dense container per group.
        self.vector_twin("streamed_dv", file, deleted.map(|id| u32::try_from(id).unwrap())).await;
    }

    pub(crate) fn write_position_deletes(&self, name: &str, positions: &[(&str, i64)]) -> DataFile {
        let schema = Arc::new(ArrowSchema::new(vec![
            field_with_id("file_path", DataType::Utf8, false, 2_147_483_546),
            field_with_id("pos", DataType::Int64, false, 2_147_483_545),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from_iter_values(positions.iter().map(|(path, _)| *path))),
                Arc::new(Int64Array::from_iter_values(positions.iter().map(|(_, pos)| *pos))),
            ],
        )
        .unwrap();
        let path = self.local_path(name);
        let size = write_parquet(path.as_ref(), &batch);
        data_file(&format!("file://{path}"), size, positions.len() as u64)
            .content(DataContentType::PositionDeletes)
            .build()
            .unwrap()
    }

    /// Registers `name` at a child snapshot containing the supplied delete files.
    /// Iceberg's transactions cannot commit delete files, so the manifest,
    /// manifest list and metadata are written by hand. Their names include
    /// `name`, so tables committed from one parent do not share them.
    pub(crate) async fn commit_deletes(&self, table: &Table, name: &str, files: Vec<DataFile>) -> Table {
        self.commit_deletes_with_data(table, name, files, Vec::new()).await
    }

    /// [`Self::commit_deletes`] with `data` added in the same snapshot, so
    /// both share one sequence number.
    pub(crate) async fn commit_deletes_with_data(
        &self,
        table: &Table,
        name: &str,
        files: Vec<DataFile>,
        data: Vec<DataFile>,
    ) -> Table {
        let metadata = table.metadata();
        let parent = metadata.current_snapshot().unwrap();
        let snapshot_id = parent.snapshot_id() + 1;
        let sequence_number = metadata.last_sequence_number() + 1;
        let file_io = table.file_io();
        let metadata_dir = format!("{}/metadata", metadata.location());

        let manifest_output = file_io.new_output(format!("{metadata_dir}/deletes-{name}-{snapshot_id}.avro")).unwrap();
        let builder = ManifestWriterBuilder::new(
            manifest_output,
            Some(snapshot_id),
            Arc::clone(metadata.current_schema()),
            metadata.default_partition_spec().as_ref().clone(),
        );
        let v3 = metadata.format_version() == FormatVersion::V3;
        let mut manifest = if v3 { builder.build_v3_deletes() } else { builder.build_v2_deletes() };
        for file in files {
            manifest.add_file(file, sequence_number).unwrap();
        }
        let mut added = vec![manifest.write_manifest_file().await.unwrap()];
        if !data.is_empty() {
            assert!(!v3, "row ids of added data files are not assigned");
            let output = file_io.new_output(format!("{metadata_dir}/data-{name}-{snapshot_id}.avro")).unwrap();
            let mut manifest = ManifestWriterBuilder::new(
                output,
                Some(snapshot_id),
                Arc::clone(metadata.current_schema()),
                metadata.default_partition_spec().as_ref().clone(),
            )
            .build_v2_data();
            for file in data {
                manifest.add_file(file, sequence_number).unwrap();
            }
            added.push(manifest.write_manifest_file().await.unwrap());
        }

        let existing =
            table.manifest_list_reader(parent).load().await.unwrap().consume_entries().into_iter().collect::<Vec<_>>();
        // Rows of data manifests that the V3 list numbers for the first time.
        let numbered_rows = existing
            .iter()
            .filter(|manifest| manifest.content == ManifestContentType::Data && manifest.first_row_id.is_none())
            .map(|manifest| manifest.added_rows_count.unwrap() + manifest.existing_rows_count.unwrap())
            .sum::<u64>();
        let manifest_list = format!("{metadata_dir}/snap-{name}-{snapshot_id}.avro");
        let writer = file_io.new_output(&manifest_list).unwrap().writer().await.unwrap();
        let parent_id = Some(parent.snapshot_id());
        let mut list = if v3 {
            // Data manifests written before the upgrade get row ids from here.
            ManifestListWriter::v3(writer, snapshot_id, parent_id, sequence_number, Some(metadata.next_row_id()))
        } else {
            ManifestListWriter::v2(writer, snapshot_id, parent_id, sequence_number)
        };
        list.add_manifests(existing.into_iter().chain(added)).unwrap();
        list.close().await.unwrap();

        let snapshot = Snapshot::builder()
            .with_snapshot_id(snapshot_id)
            .with_parent_snapshot_id(Some(parent.snapshot_id()))
            .with_sequence_number(sequence_number)
            .with_timestamp_ms(parent.timestamp_ms() + 1)
            .with_manifest_list(manifest_list)
            .with_summary(Summary { operation: Operation::Delete, additional_properties: HashMap::new() })
            .with_schema_id(metadata.current_schema_id());
        let snapshot =
            if v3 { snapshot.with_row_range(metadata.next_row_id(), numbered_rows).build() } else { snapshot.build() };
        let new_metadata = TableMetadataBuilder::new_from_metadata(metadata.clone(), None)
            .set_branch_snapshot(snapshot, MAIN_BRANCH)
            .unwrap()
            .build()
            .unwrap()
            .metadata;
        let location = write_metadata(table, &new_metadata).await;
        self.catalog.register_table(&Self::ident(name), location).await.unwrap()
    }

    /// `table` at format version 3, which deletion vectors require.
    pub(crate) async fn upgrade_to_v3(&self, table: &Table) -> Table {
        let transaction = Transaction::new(table);
        let transaction =
            transaction.upgrade_table_version().set_format_version(FormatVersion::V3).apply(transaction).unwrap();
        transaction.commit(self.catalog.as_ref()).await.unwrap()
    }

    /// A Puffin file `name` with one `deletion-vector-v1` blob per
    /// `(data file, blob, cardinality)` entry, and the manifest entry of
    /// each blob. Corruption tests pass edited [`deletion_vector_blob`] bytes.
    pub(crate) async fn write_deletion_vectors(
        &self,
        table: &Table,
        name: &str,
        vectors: Vec<(&str, Vec<u8>, u64)>,
    ) -> Vec<DataFile> {
        let location = format!("file://{}", self.local_path(name));
        let output = table.file_io().new_output(&location).unwrap();
        let mut writer = PuffinWriter::new(&output, HashMap::new(), false).await.unwrap();
        for (target, data, cardinality) in &vectors {
            let properties = HashMap::from([
                ("referenced-data-file".to_string(), (*target).to_string()),
                ("cardinality".to_string(), cardinality.to_string()),
            ]);
            // The Puffin spec gives deletion vectors snapshot and sequence -1.
            let blob = Blob::builder()
                .r#type(DELETION_VECTOR_V1.to_string())
                .fields(vec![2_147_483_545])
                .snapshot_id(-1)
                .sequence_number(-1)
                .data(data.clone())
                .properties(properties)
                .build();
            writer.add(blob, CompressionCodec::None).await.unwrap();
        }
        let size = writer.close().await.unwrap().size;
        let reader = PuffinReader::new(table.file_io().new_input(&location).unwrap()).await.unwrap();
        let blobs = reader.file_metadata().await.unwrap().blobs().to_vec();
        vectors
            .iter()
            .zip(blobs)
            .map(|((target, _, cardinality), blob)| {
                deletion_vector_entry(&location, size, target, blob.offset(), blob.length(), *cardinality)
            })
            .collect()
    }

    /// A path under the warehouse directory for a hand-written file.
    pub(crate) fn local_path(&self, name: &str) -> String {
        self.dir.path().join(name).display().to_string()
    }

    /// A session with every top-level namespace of the catalog as a schema
    /// of the `iceberg` catalog.
    pub(crate) async fn session(&self) -> SessionContext {
        let ctx = SessionContext::new();
        self.register(&ctx).await;
        ctx
    }

    pub(crate) async fn register(&self, ctx: &SessionContext) {
        let provider = IcebergCatalogProvider::try_new(Arc::clone(&self.catalog), None).await.unwrap();
        ctx.register_catalog("iceberg", Arc::new(provider));
    }
}

async fn write_metadata(table: &Table, metadata: &TableMetadata) -> String {
    let location = MetadataLocation::from_str(table.metadata_location().unwrap())
        .unwrap()
        .with_next_version()
        .try_with_new_metadata(metadata)
        .unwrap();
    metadata.write_to(table.file_io(), &location).await.unwrap();
    location.to_string()
}

/// `id long required, name string optional, year int optional`.
pub(crate) fn people_schema() -> Schema {
    Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "name", Type::Primitive(PrimitiveType::String)).into(),
            NestedField::optional(3, "year", Type::Primitive(PrimitiveType::Int)).into(),
        ])
        .build()
        .unwrap()
}

/// A batch of `people_schema` rows with ids `ids`; `year` is the id
/// divided by 100 plus 2000.
pub(crate) fn people_batch(schema: &ArrowSchemaRef, ids: &[i64]) -> RecordBatch {
    let names = ids.iter().map(|id| format!("person-{id}")).collect::<Vec<_>>();
    let years = ids.iter().map(|id| 2000 + i32::try_from(id / 100).unwrap()).collect::<Vec<_>>();
    RecordBatch::try_new(
        Arc::clone(schema),
        vec![
            Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef,
            Arc::new(StringArray::from(names)) as ArrayRef,
            Arc::new(Int32Array::from(years)) as ArrayRef,
        ],
    )
    .unwrap()
}

/// Writes `ids` through Iceberg's Parquet writer, which records field ids
/// and column bounds.
pub(crate) async fn write_people(table: &Table, ids: &[i64]) -> Vec<DataFile> {
    let iceberg_schema = Arc::clone(table.metadata().current_schema());
    let arrow_schema: ArrowSchemaRef = Arc::new(iceberg_schema.as_ref().try_into().unwrap());
    let rolling = RollingFileWriterBuilder::new_with_default_file_size(
        ParquetWriterBuilder::new(Default::default(), iceberg_schema),
        table.file_io().clone(),
        DefaultLocationGenerator::new(table.metadata()).unwrap(),
        // A generator numbers files from zero, so each call needs its own prefix.
        DefaultFileNameGenerator::new(
            format!("data-{}", FILE_PREFIX.fetch_add(1, Ordering::Relaxed)),
            None,
            DataFileFormat::Parquet,
        ),
    );
    let mut writer = DataFileWriterBuilder::new(rolling).build(None).await.unwrap();
    writer.write(people_batch(&arrow_schema, ids)).await.unwrap();
    writer.close().await.unwrap()
}

/// An Arrow field with a Parquet field id.
pub(crate) fn field_with_id(name: &str, data_type: DataType, nullable: bool, id: i32) -> Field {
    Field::new(name, data_type, nullable)
        .with_metadata(HashMap::from([(PARQUET_FIELD_ID_META_KEY.to_string(), id.to_string())]))
}

/// Writes `batch` as a Parquet file at `path` with Arrow's writer, which
/// keeps whatever field ids the batch schema carries.
pub(crate) fn write_parquet_bytes(batch: &RecordBatch) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    bytes
}

pub(crate) fn write_parquet(path: &Path, batch: &RecordBatch) -> u64 {
    let file = File::create(path).unwrap();
    let mut writer = ArrowWriter::try_new(file, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    fs::metadata(path).unwrap().len()
}

/// A manifest entry for a hand-written data file at `location`.
pub(crate) fn data_file(location: &str, size: u64, rows: u64) -> DataFileBuilder {
    let mut builder = DataFileBuilder::default();
    builder
        .content(DataContentType::Data)
        .file_path(location.to_string())
        .file_format(DataFileFormat::Parquet)
        .partition(Struct::empty())
        .record_count(rows)
        .file_size_in_bytes(size);
    builder
}

/// The manifest entry of one deletion vector blob in the Puffin file at
/// `location`.
pub(crate) fn deletion_vector_entry(
    location: &str,
    size: u64,
    target: &str,
    offset: u64,
    length: u64,
    cardinality: u64,
) -> DataFile {
    data_file(location, size, cardinality)
        .content(DataContentType::PositionDeletes)
        .file_format(DataFileFormat::Puffin)
        .referenced_data_file(Some(target.to_string()))
        .content_offset(Some(i64::try_from(offset).unwrap()))
        .content_size_in_bytes(Some(i64::try_from(length).unwrap()))
        .build()
        .unwrap()
}

/// A `deletion-vector-v1` blob of `positions` below 2^32 and its
/// cardinality, framed as the Puffin spec defines: big-endian length of
/// the magic and vector, magic, a portable 64-bit Roaring bitmap, then a
/// big-endian CRC-32 of the magic and vector. Containers of more than
/// 4,096 values are bitsets, the others sorted arrays.
pub(crate) fn deletion_vector_blob(positions: impl IntoIterator<Item = u32>) -> (Vec<u8>, u64) {
    let mut positions = positions.into_iter().collect::<Vec<_>>();
    positions.sort_unstable();
    positions.dedup();
    let mut containers: Vec<(u16, Vec<u16>)> = Vec::new();
    for position in &positions {
        let (key, low) = ((position >> 16) as u16, *position as u16);
        match containers.last_mut() {
            Some((last, values)) if *last == key => values.push(low),
            _ => containers.push((key, vec![low])),
        }
    }
    let bodies = containers
        .iter()
        .map(|(_, values)| {
            if values.len() <= 4096 {
                values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>()
            } else {
                let mut words = [0_u64; 1024];
                for &value in values {
                    words[usize::from(value / 64)] |= 1 << (value % 64);
                }
                words.iter().flat_map(|word| word.to_le_bytes()).collect()
            }
        })
        .collect::<Vec<_>>();
    // A bitmap without run containers: cookie, count, keys and
    // cardinalities, then one offset per container.
    let mut bitmap = Vec::new();
    bitmap.extend(12_346_u32.to_le_bytes());
    bitmap.extend(u32::try_from(containers.len()).unwrap().to_le_bytes());
    for (key, values) in &containers {
        bitmap.extend(key.to_le_bytes());
        bitmap.extend(u16::try_from(values.len() - 1).unwrap().to_le_bytes());
    }
    let mut offset = bitmap.len() + 4 * containers.len();
    for body in &bodies {
        bitmap.extend(u32::try_from(offset).unwrap().to_le_bytes());
        offset += body.len();
    }
    bitmap.extend(bodies.concat());
    // The 64-bit treemap holds at most the bitmap of high key 0.
    let mut body = vec![0xD1, 0xD3, 0x39, 0x64];
    if positions.is_empty() {
        body.extend(0_u64.to_le_bytes());
    } else {
        body.extend(1_u64.to_le_bytes());
        body.extend(0_u32.to_le_bytes());
        body.extend(bitmap);
    }
    let mut blob = u32::try_from(body.len()).unwrap().to_be_bytes().to_vec();
    blob.extend(&body);
    blob.extend(crc32(&body).to_be_bytes());
    (blob, positions.len() as u64)
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

/// `people_schema` columns as an Arrow schema whose fields carry the field
/// ids in `ids`, or none when `ids` is `None`.
pub(crate) fn people_arrow_schema(ids: Option<[i32; 3]>) -> ArrowSchemaRef {
    let fields = [("id", DataType::Int64, false), ("name", DataType::Utf8, true), ("year", DataType::Int32, true)];
    Arc::new(ArrowSchema::new(
        fields
            .into_iter()
            .enumerate()
            .map(|(index, (name, data_type, nullable))| match ids {
                Some(ids) => field_with_id(name, data_type, nullable, ids[index]),
                None => Field::new(name, data_type, nullable),
            })
            .collect::<Vec<_>>(),
    ))
}

/// The file scan of a plan's only `DataSourceExec`.
pub(crate) fn file_scan(plan: &Arc<dyn ExecutionPlan>) -> FileScanConfig {
    fn find(plan: &Arc<dyn ExecutionPlan>, found: &mut Vec<FileScanConfig>) {
        if let Some(source) = plan.downcast_ref::<DataSourceExec>()
            && let Some(config) = source.data_source().downcast_ref::<FileScanConfig>()
        {
            found.push(config.clone());
        }
        for child in plan.children() {
            find(child, found);
        }
    }
    let mut found = Vec::new();
    find(plan, &mut found);
    assert_eq!(found.len(), 1, "the plan must hold one file scan");
    found.pop().unwrap()
}

pub(crate) async fn plan(ctx: &SessionContext, sql: &str) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
    ctx.sql(sql).await?.create_physical_plan().await
}

/// The code and facts of an Algeon error.
#[derive(Debug)]
pub(crate) struct Failure {
    pub(crate) code: ErrorCode,
    pub(crate) facts: HashMap<String, String>,
}

impl Failure {
    pub(crate) fn fact(&self, key: &str) -> Option<&str> {
        self.facts.get(key).map(String::as_str)
    }
}

pub(crate) async fn plan_failure(ctx: &SessionContext, sql: &str) -> Failure {
    let error = plan(ctx, sql).await.expect_err("planning must fail");
    let error: &AlgeonError = error.find_algeon_error().unwrap_or_else(|| panic!("not an Algeon error: {error}"));
    Failure {
        code: error.code(),
        facts: error.facts().iter().map(|(key, value)| (key.to_string(), value.to_string())).collect(),
    }
}

pub(crate) async fn sorted_ids(ctx: &SessionContext, sql: &str) -> Vec<i64> {
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    let mut ids = batches
        .iter()
        .flat_map(|batch| {
            let column = batch.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            column.iter().map(Option::unwrap).collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    ids.sort_unstable();
    ids
}

pub(crate) const STREAMED_ROWS_PER_GROUP: i64 = 65_536;
pub(crate) const STREAMED_GROUPS: i64 = 32;

/// Every third row of groups 0 to 3, the middle of group 10, and all of
/// group 20.
pub(crate) fn streamed_row_is_deleted(id: i64) -> bool {
    let (group, offset) = (id / STREAMED_ROWS_PER_GROUP, id % STREAMED_ROWS_PER_GROUP);
    (group < 4 && offset % 3 == 0) || (group == 10 && (1..STREAMED_ROWS_PER_GROUP - 1).contains(&offset)) || group == 20
}

pub(crate) fn delete_cases() -> Vec<(&'static str, Vec<i64>)> {
    let survivors = vec![1, 2, 3, 4, 6, 7, 101, 102, 103, 104, 106, 107];
    // The first file's vector supersedes its Parquet deletes; the second
    // file keeps them; the third file's vector deletes every row.
    let vector_survivors = vec![2, 3, 4, 5, 7, 8, 101, 103, 104, 105, 106, 107, 108];
    vec![
        ("SELECT id FROM iceberg.ns.deleted", survivors.clone()),
        ("SELECT id FROM iceberg.ns.deleted WHERE id BETWEEN 5 AND 8 OR id BETWEEN 105 AND 108", vec![6, 7, 106, 107]),
        ("SELECT id FROM iceberg.ns.deleted WHERE id >= 200", vec![]),
        ("SELECT id FROM iceberg.ns.all_deleted", vec![]),
        ("SELECT COUNT(*) FROM iceberg.ns.all_deleted", vec![0]),
        ("SELECT COUNT(*) FROM iceberg.ns.deleted", vec![12]),
        ("SELECT COUNT(year) FROM iceberg.ns.deleted", vec![6]),
        ("SELECT COUNT(*) FROM iceberg.ns.deleted WHERE id >= 5", vec![8]),
        ("SELECT MIN(id) FROM iceberg.ns.deleted WHERE id > 4", vec![6]),
        ("SELECT MAX(id) FROM iceberg.ns.deleted", vec![107]),
        (
            "SELECT a.id FROM iceberg.ns.deleted a JOIN iceberg.ns.deleted b ON a.id = b.id - 100",
            vec![1, 2, 3, 4, 6, 7],
        ),
        ("SELECT id FROM iceberg.ns.people", (1..=8).chain(101..=108).chain(201..=208).collect()),
        ("SELECT id FROM iceberg.ns.deleted", survivors),
        ("SELECT id FROM iceberg.ns.dv_deleted", vector_survivors.clone()),
        ("SELECT COUNT(*) FROM iceberg.ns.dv_deleted", vec![13]),
        ("SELECT COUNT(year) FROM iceberg.ns.dv_deleted", vec![7]),
        ("SELECT id FROM iceberg.ns.dv_deleted WHERE id >= 5", vec![5, 7, 8, 101, 103, 104, 105, 106, 107, 108]),
        (
            "SELECT id FROM iceberg.ns.dv_legacy",
            [2, 3, 5, 6, 7, 8, 101, 103, 104, 105, 106, 107, 108].into_iter().chain(201..=208).collect(),
        ),
        (
            "SELECT a.id FROM iceberg.ns.dv_deleted a JOIN iceberg.ns.dv_legacy b ON a.id = b.id",
            vec![2, 3, 5, 7, 8, 101, 103, 104, 105, 106, 107, 108],
        ),
        ("SELECT id FROM iceberg.ns.dv_deleted", vector_survivors),
        ("SELECT id FROM iceberg.ns.eq_scoped", vec![3, 5, 11, 12, 13, 31]),
        ("SELECT id FROM iceberg.ns.eq_deleted", vec![3, 5, 11, 13, 22, 31]),
        ("SELECT COUNT(*) FROM iceberg.ns.eq_deleted", vec![6]),
        ("SELECT COUNT(year) FROM iceberg.ns.eq_deleted", vec![6]),
        ("SELECT id FROM iceberg.ns.eq_deleted WHERE year = 2000", vec![3, 5, 22, 31]),
        ("SELECT id FROM iceberg.ns.eq_deleted WHERE name IS NULL", vec![13, 22]),
        ("SELECT id FROM iceberg.ns.eq_deleted ORDER BY id LIMIT 2", vec![3, 5]),
        ("SELECT id FROM iceberg.ns.eq_mixed", vec![3, 5, 11, 13, 31]),
        ("SELECT id FROM iceberg.ns.eq_composite", vec![2, 3]),
        ("SELECT COUNT(*) FROM iceberg.ns.eq_composite", vec![2]),
        ("SELECT id FROM iceberg.ns.eq_renamed WHERE label IS NULL OR label = 'a'", vec![2, 3]),
        ("SELECT id FROM iceberg.ns.eq_v3", vec![3]),
        ("SELECT id FROM iceberg.ns.eq_promoted", vec![0, 3, 4, 5, 8, 9, 10, 11, 13, 14, 15, 16, 18, 19]),
        ("SELECT COUNT(*) FROM iceberg.ns.eq_promoted WHERE year <> 0", vec![10]),
        ("SELECT a.id FROM iceberg.ns.eq_deleted a JOIN iceberg.ns.eq_composite b ON a.id = b.id", vec![3]),
        // Boolean and Date keys. Region `x` rows with a matching key disappear;
        // the same-sequence ids 21 and 22 stay.
        ("SELECT id FROM iceberg.ns.eq_flag", vec![2, 5, 11, 12, 13, 14, 15, 16, 21, 22]),
        ("SELECT COUNT(*) FROM iceberg.ns.eq_flag", vec![10]),
        ("SELECT id FROM iceberg.ns.eq_flag ORDER BY id LIMIT 2", vec![2, 5]),
        ("SELECT COUNT(*) FROM (SELECT id FROM iceberg.ns.eq_flag LIMIT 9)", vec![9]),
        ("SELECT id FROM iceberg.ns.eq_flag WHERE flag", vec![11, 14, 21]),
        ("SELECT COUNT(flag) FROM iceberg.ns.eq_flag", vec![7]),
        ("SELECT id FROM iceberg.ns.eq_day", vec![3, 5, 11, 12, 13, 14, 15, 16, 21, 22]),
        ("SELECT COUNT(*) FROM iceberg.ns.eq_day", vec![10]),
        ("SELECT id FROM iceberg.ns.eq_day ORDER BY id LIMIT 2", vec![3, 5]),
        ("SELECT id FROM iceberg.ns.eq_day WHERE day IS NULL", vec![14, 16, 22]),
        ("SELECT id FROM iceberg.ns.eq_flag_day_region", vec![2, 3, 4, 5, 6, 11, 12, 13, 14, 15]),
        ("SELECT COUNT(*) FROM iceberg.ns.eq_flag_day_region", vec![10]),
        ("SELECT id FROM iceberg.ns.eq_flag_day_region ORDER BY id LIMIT 2", vec![2, 3]),
    ]
}
