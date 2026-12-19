use std::{collections::HashMap, fs::File, sync::Arc};

use algeon_datafusion::error::{ErrorCode, QueryFailure};
use arrow::{
    array::{Int64Array, RecordBatch},
    datatypes::{DataType, Schema as ArrowSchema},
};
use datafusion::{
    assert_batches_sorted_eq,
    catalog::TableProvider,
    common::{ScalarValue, stats::Precision},
    datasource::{
        file_format::parquet::ParquetFormat,
        listing::{ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl},
    },
    execution::object_store::ObjectStoreUrl,
    object_store::{ObjectStoreExt, PutPayload, memory::InMemory, path::Path as ObjectPath},
    physical_plan::empty::EmptyExec,
};
use iceberg::{
    spec::{DataFile, NestedField, PrimitiveType, Schema as IcebergSchema, Type},
    table::Table,
};
use parquet::arrow::{ArrowSchemaConverter, ArrowWriter, arrow_writer::ArrowWriterOptions};

use crate::support::{
    Warehouse, data_file, file_scan, people_arrow_schema, people_batch, people_schema, plan, sorted_ids, write_parquet,
    write_parquet_bytes, write_people,
};

fn long_schema(columns: &[(i32, &str)]) -> IcebergSchema {
    IcebergSchema::builder()
        .with_fields(
            columns
                .iter()
                .map(|&(id, name)| Arc::new(NestedField::optional(id, name, Type::Primitive(PrimitiveType::Long)))),
        )
        .build()
        .unwrap()
}

async fn events(warehouse: &Warehouse, name: &str) -> Table {
    let schema = long_schema(&[(1, "event_id"), (2, "amount")]);
    let batch = RecordBatch::try_new(
        Arc::new(ArrowSchema::try_from(&schema).unwrap()),
        vec![Arc::new(Int64Array::from(vec![1, 2])), Arc::new(Int64Array::from(vec![10, 20]))],
    )
    .unwrap();
    let table = warehouse.create_table(name, schema, None, HashMap::new()).await;
    let path = warehouse.local_path(&format!("{name}.parquet"));
    let size = write_parquet(path.as_ref(), &batch);
    warehouse.append(&table, vec![data_file(&format!("file://{path}"), size, 2).build().unwrap()]).await
}

#[tokio::test]
async fn metadata_only_drop_and_readd_preserves_the_field_for_already_resolved_queries() {
    let warehouse = Warehouse::new().await;
    let table = events(&warehouse, "events").await;
    let ctx = warehouse.session().await;
    let star = "SELECT * FROM iceberg.ns.events";
    let sum = "SELECT SUM(amount) FROM iceberg.ns.events";
    let resolved = ctx.sql(sum).await.unwrap();
    assert_eq!(sorted_ids(&ctx, sum).await, [30]);
    let rows = ctx.sql(star).await.unwrap().collect().await.unwrap();
    assert_batches_sorted_eq!(
        [
            "+----------+--------+",
            "| event_id | amount |",
            "+----------+--------+",
            "| 1        | 10     |",
            "| 2        | 20     |",
            "+----------+--------+",
        ],
        &rows
    );

    let dropped = warehouse.commit_schema(&table, long_schema(&[(1, "event_id")])).await;
    let rows = ctx.sql(star).await.unwrap().collect().await.unwrap();
    assert_batches_sorted_eq!(
        ["+----------+", "| event_id |", "+----------+", "| 1        |", "| 2        |", "+----------+"],
        &rows
    );
    assert_eq!(QueryFailure::from(ctx.sql(sum).await.unwrap_err()).code(), ErrorCode::FieldNotFound);

    warehouse.commit_schema(&dropped, long_schema(&[(1, "event_id"), (3, "amount")])).await;
    let original = resolved.collect().await.unwrap();
    assert_eq!(original[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap(), &Int64Array::from(vec![30]));
    let rows = ctx.sql(star).await.unwrap().collect().await.unwrap();
    assert_batches_sorted_eq!(
        [
            "+----------+--------+",
            "| event_id | amount |",
            "+----------+--------+",
            "| 1        |        |",
            "| 2        |        |",
            "+----------+--------+",
        ],
        &rows
    );
    let rows = ctx.sql(sum).await.unwrap().collect().await.unwrap();
    assert_eq!(rows[0].column(0).null_count(), 1);
    assert_eq!(sorted_ids(&ctx, "SELECT COUNT(amount) FROM iceberg.ns.events").await, [0]);
    assert!(sorted_ids(&ctx, "SELECT event_id FROM iceberg.ns.events WHERE amount > 0").await.is_empty());
    assert_eq!(sorted_ids(&ctx, "SELECT event_id FROM iceberg.ns.events").await, [1, 2]);
}

#[tokio::test]
async fn metadata_only_add_and_rename_bind_projection_and_filter_to_current_schema() {
    let warehouse = Warehouse::new().await;
    let added = events(&warehouse, "added").await;
    let renamed = events(&warehouse, "renamed").await;
    let ctx = warehouse.session().await;
    warehouse.commit_schema(&added, long_schema(&[(1, "event_id"), (2, "amount"), (3, "bonus")])).await;
    let sql = "SELECT event_id, bonus FROM iceberg.ns.added WHERE bonus IS NULL";
    let rows = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    let schema = rows[0].schema();
    let bonus = schema.field_with_name("bonus").unwrap();
    assert_eq!(bonus.data_type(), &DataType::Int64);
    assert!(bonus.is_nullable());
    assert_batches_sorted_eq!(
        [
            "+----------+-------+",
            "| event_id | bonus |",
            "+----------+-------+",
            "| 1        |       |",
            "| 2        |       |",
            "+----------+-------+",
        ],
        &rows
    );

    warehouse.commit_schema(&renamed, long_schema(&[(1, "event_id"), (2, "value_now")])).await;
    let error = ctx.sql("SELECT amount FROM iceberg.ns.renamed").await.unwrap_err();
    assert_eq!(QueryFailure::from(error).code(), ErrorCode::FieldNotFound);
    assert_eq!(sorted_ids(&ctx, "SELECT value_now FROM iceberg.ns.renamed").await, [10, 20]);
    assert_eq!(sorted_ids(&ctx, "SELECT event_id FROM iceberg.ns.renamed WHERE value_now > 15").await, [2]);
}

#[tokio::test]
async fn mixed_layouts_keep_nullable_values_and_filter_by_field_id_in_either_order() {
    let warehouse = Warehouse::new().await;
    let ctx = warehouse.session().await;
    for (name, reverse) in [("forward", false), ("backward", true)] {
        warehouse.mixed_layouts(name, reverse).await;
        let sql = |query: &str| query.replace('@', &format!("iceberg.ns.{name}"));
        let rows = ctx.sql(&sql("SELECT * FROM @")).await.unwrap().collect().await.unwrap();
        for batch in &rows {
            assert!(batch.schema().field(1).is_nullable());
            assert!(batch.schema().field(2).is_nullable());
        }
        assert_batches_sorted_eq!(
            [
                "+-----+-----------+--------+",
                "| id  | value_now | amount |",
                "+-----+-----------+--------+",
                "| 101 | 1         |        |",
                "| 102 | 2         |        |",
                "| 103 | 1         | 50     |",
                "| 104 |           |        |",
                "+-----+-----------+--------+",
            ],
            &rows
        );
        assert_eq!(sorted_ids(&ctx, &sql("SELECT id FROM @ WHERE value_now < 2")).await, [101, 103]);
        assert_eq!(sorted_ids(&ctx, &sql("SELECT id FROM @ WHERE amount IS NULL")).await, [101, 102, 104]);
        assert_eq!(
            sorted_ids(&ctx, &sql("SELECT id FROM @ ORDER BY value_now DESC NULLS LAST, id LIMIT 2")).await,
            [101, 102]
        );
    }
}

#[tokio::test]
async fn directly_registered_provider_keeps_its_snapshot_across_queries() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("people", people_schema(), None, HashMap::new()).await;
    let table = warehouse.append(&table, write_people(&table, &[1]).await).await;
    let ctx = warehouse.session().await;
    let provider = ctx.table_provider("iceberg.ns.people").await.unwrap();
    ctx.register_table("pinned", provider).unwrap();

    let sql = "SELECT id FROM pinned";
    assert_eq!(sorted_ids(&ctx, sql).await, [1]);
    warehouse.append(&table, write_people(&table, &[2]).await).await;
    assert_eq!(sorted_ids(&ctx, sql).await, [1]);
    assert_eq!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.people").await, [1, 2]);
}

#[tokio::test]
async fn each_task_is_one_whole_file_with_manifest_size_footer_statistics_and_a_cached_footer() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("people", people_schema(), None, HashMap::new()).await;
    let first = write_people(&table, &[1, 2, 3]).await;
    let second = write_people(&table, &[101, 102]).await;
    let manifest = first
        .iter()
        .chain(&second)
        .map(|file| (file.file_path().to_string(), file.file_size_in_bytes()))
        .collect::<HashMap<_, _>>();
    let table = warehouse.append(&table, first).await;
    warehouse.append(&table, second).await;
    let ctx = warehouse.session().await;

    let plan = plan(&ctx, "SELECT id, name FROM iceberg.ns.people").await.unwrap();
    let scan = file_scan(&plan);
    assert_eq!(scan.object_store_url, ObjectStoreUrl::local_filesystem());
    let scan_files = scan.file_groups.iter().flat_map(|group| group.files()).collect::<Vec<_>>();
    assert_eq!(scan_files.len(), 2);
    let cache = ctx.runtime_env().cache_manager.get_file_metadata_cache();
    let mut row_counts = Vec::new();
    for file in scan_files {
        assert!(file.range.is_none());
        let location = format!("file:///{}", file.object_meta.location);
        assert_eq!(Some(&file.object_meta.size), manifest.get(&location), "{location}");
        let rows = file.statistics.as_ref().unwrap().num_rows;
        row_counts.push(rows);
        assert!(cache.get(&file.object_meta.location).is_some(), "the footer of {location} must be cached");
    }
    row_counts.sort_by_key(|rows| rows.get_value().copied());
    assert_eq!(row_counts, [Precision::Exact(2), Precision::Exact(3)]);
    // The scan reports the footers' column statistics, merged over both files.
    let statistics = scan.statistics();
    assert_eq!(statistics.num_rows, Precision::Exact(5));
    let id = &statistics.column_statistics[0];
    assert_eq!(id.min_value, Precision::Exact(ScalarValue::Int64(Some(1))));
    assert_eq!(id.max_value, Precision::Exact(ScalarValue::Int64(Some(102))));
    assert_eq!(id.null_count, Precision::Exact(0));
    assert_eq!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.people").await, [1, 2, 3, 101, 102]);
}

#[tokio::test]
async fn a_filter_prunes_data_files_by_manifest_bounds() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("people", people_schema(), None, HashMap::new()).await;
    let mut files = write_people(&table, &[1, 2, 3]).await;
    files.extend(write_people(&table, &[101, 102]).await);
    warehouse.append(&table, files).await;
    let ctx = warehouse.session().await;

    let sql = "SELECT id FROM iceberg.ns.people WHERE id >= 100";
    let scan = file_scan(&plan(&ctx, sql).await.unwrap());
    assert_eq!(scan.file_groups.iter().map(|group| group.len()).sum::<usize>(), 1);
    assert_eq!(sorted_ids(&ctx, sql).await, [101, 102]);
}

#[tokio::test]
async fn a_table_without_a_snapshot_scans_no_rows() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("empty", people_schema(), None, HashMap::new()).await;
    let ctx = warehouse.session().await;

    let plan = plan(&ctx, "SELECT name, id FROM iceberg.ns.empty").await.unwrap();
    assert_eq!(plan.schema().fields().iter().map(|field| field.name().as_str()).collect::<Vec<_>>(), ["name", "id"]);
    assert!(
        plan.downcast_ref::<EmptyExec>().is_some()
            || plan.children().iter().any(|child| child.downcast_ref::<EmptyExec>().is_some())
    );
    assert!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.empty").await.is_empty());

    let resolved = ctx.sql("SELECT name FROM iceberg.ns.empty").await.unwrap();
    warehouse.commit_schema(&table, long_schema(&[(1, "id")])).await;
    assert!(resolved.collect().await.unwrap().is_empty());
    let error = ctx.sql("SELECT name FROM iceberg.ns.empty").await.unwrap_err();
    assert_eq!(QueryFailure::from(error).code(), ErrorCode::FieldNotFound);
}

#[tokio::test]
async fn s3a_locations_read_through_the_s3_bucket_store() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("remote", people_schema(), None, HashMap::new()).await;
    let store = Arc::new(InMemory::new());
    let bytes = write_parquet_bytes(&people_batch(&people_arrow_schema(Some([1, 2, 3])), &[7, 8]));
    let size = bytes.len() as u64;
    store.put(&ObjectPath::from("data/remote.parquet"), PutPayload::from(bytes)).await.unwrap();
    let file: DataFile = data_file("s3a://bucket/data/remote.parquet", size, 2).build().unwrap();
    warehouse.append(&table, vec![file]).await;
    let ctx = warehouse.session().await;
    ctx.register_object_store(ObjectStoreUrl::parse("s3://bucket").unwrap().as_ref(), store);

    let plan = plan(&ctx, "SELECT id FROM iceberg.ns.remote").await.unwrap();
    let scan = file_scan(&plan);
    assert_eq!(scan.object_store_url, ObjectStoreUrl::parse("s3://bucket").unwrap());
    let location = &scan.file_groups[0].files()[0].object_meta.location;
    assert_eq!(location.as_ref(), "data/remote.parquet");
    assert!(ctx.runtime_env().cache_manager.get_file_metadata_cache().get(location).is_some());
    assert_eq!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.remote").await, [7, 8]);
}

#[tokio::test]
async fn parquet_ids_take_precedence_over_an_embedded_arrow_schema_without_ids() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("physical_ids", people_schema(), None, HashMap::new()).await;
    let path = warehouse.local_path("physical_ids.parquet");
    let batch = people_batch(&people_arrow_schema(None), &[4, 5]);
    let descriptor = ArrowSchemaConverter::new().convert(&people_arrow_schema(Some([1, 2, 3]))).unwrap();
    let options = ArrowWriterOptions::new().with_parquet_schema(descriptor);
    let file = File::create(&path).unwrap();
    let mut writer = ArrowWriter::try_new_with_options(&file, batch.schema(), options).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let size = file.metadata().unwrap().len();
    warehouse.append(&table, vec![data_file(&format!("file://{path}"), size, 2).build().unwrap()]).await;
    let ctx = warehouse.session().await;
    assert_eq!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.physical_ids").await, [4, 5]);
}

#[tokio::test]
async fn files_without_field_ids_bind_through_the_table_name_mapping() {
    let warehouse = Warehouse::new().await;
    let mapping = r#"[{"field-id":1,"names":["id","person_id"]},{"field-id":2,"names":["name"]},{"field-id":3,"names":["year"]}]"#;
    let properties = HashMap::from([("schema.name-mapping.default".to_string(), mapping.to_string())]);
    let table = warehouse.create_table("added", people_schema(), None, properties).await;
    let path = warehouse.local_path("added.parquet");
    let mut fields = people_arrow_schema(None).fields().to_vec();
    fields[0] = Arc::new(fields[0].as_ref().clone().with_name("person_id"));
    let batch = people_batch(&Arc::new(ArrowSchema::new(fields)), &[4, 5, 6]);
    let size = write_parquet(path.as_ref(), &batch);
    warehouse.append(&table, vec![data_file(&format!("file://{path}"), size, 3).build().unwrap()]).await;
    let ctx = warehouse.session().await;

    assert_eq!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.added WHERE name <> 'person-5'").await, [4, 6]);
}

/// String columns use the type a DataFusion listing table infers for the
/// same files under the session's default `schema_force_view_types`.
#[tokio::test]
async fn string_columns_have_the_listing_table_type() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("people", people_schema(), None, HashMap::new()).await;
    let files = write_people(&table, &[1, 2]).await;
    let location = files[0].file_path().to_string();
    warehouse.append(&table, files).await;
    let ctx = warehouse.session().await;

    let url = ListingTableUrl::parse(&location).unwrap();
    let options = ListingOptions::new(Arc::new(ParquetFormat::default()));
    let config = ListingTableConfig::new(url).with_listing_options(options).infer_schema(&ctx.state()).await.unwrap();
    let listing = ListingTable::try_new(config).unwrap();
    let listing_type = listing.schema().field_with_name("name").unwrap().data_type().clone();

    let iceberg = ctx.table("iceberg.ns.people").await.unwrap();
    let iceberg_type = iceberg.schema().field_with_name(None, "name").unwrap().data_type().clone();
    assert_eq!(listing_type, DataType::Utf8View);
    assert_eq!(iceberg_type, listing_type);
}
