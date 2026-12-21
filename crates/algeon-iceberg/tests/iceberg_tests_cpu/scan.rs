use std::{
    collections::HashMap,
    fmt,
    fs::{self, File},
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use algeon::error::{ErrorCode, QueryFailure};
use arrow::{
    array::{Int64Array, RecordBatch},
    datatypes::{DataType, Schema as ArrowSchema},
};
use async_trait::async_trait;
use datafusion::{
    assert_batches_sorted_eq,
    catalog::TableProvider,
    common::{ScalarValue, stats::Precision},
    datasource::{
        file_format::parquet::ParquetFormat,
        listing::{ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl},
    },
    execution::object_store::ObjectStoreUrl,
    object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore, ObjectStoreExt,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as ObjectStoreResult, memory::InMemory,
        path::Path as ObjectPath,
    },
    physical_plan::{displayable, empty::EmptyExec},
    prelude::SessionContext,
};
use futures::stream::BoxStream;
use iceberg::{
    spec::{DataFile, NestedField, PrimitiveType, Schema as IcebergSchema, Type},
    table::Table,
};
use parquet::arrow::{ArrowSchemaConverter, ArrowWriter, arrow_writer::ArrowWriterOptions};
use tokio::{
    sync::{Notify, Semaphore},
    task::yield_now,
    time::timeout,
};

use crate::support::{
    Warehouse, data_file, delete_cases, field_with_id, file_scan, people_arrow_schema, people_batch, people_schema,
    plan, sorted_ids, write_parquet, write_parquet_bytes, write_people,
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

#[derive(Debug)]
struct CountingStore {
    inner: InMemory,
    head_calls: AtomicUsize,
    get_calls: AtomicUsize,
    gets_by_path: Mutex<HashMap<String, usize>>,
    /// The first `GET` of this path waits for a permit, so a test can hold
    /// one fetch in flight while other scans start.
    gate: Option<(ObjectPath, Semaphore)>,
    blocked: Notify,
}

impl CountingStore {
    fn new() -> Self {
        Self {
            inner: InMemory::new(),
            head_calls: AtomicUsize::new(0),
            get_calls: AtomicUsize::new(0),
            gets_by_path: Mutex::new(HashMap::new()),
            gate: None,
            blocked: Notify::new(),
        }
    }

    fn gating_first_get_of(path: &str) -> Self {
        Self { gate: Some((ObjectPath::from(path), Semaphore::new(0))), ..Self::new() }
    }

    fn counts(&self) -> (usize, usize) {
        (self.head_calls.load(Ordering::Relaxed), self.get_calls.load(Ordering::Relaxed))
    }

    fn gets_of(&self, path: &str) -> usize {
        self.gets_by_path.lock().unwrap().get(path).copied().unwrap_or(0)
    }

    fn open_gate(&self) {
        if let Some((_, gate)) = &self.gate {
            gate.add_permits(1);
        }
    }
}

impl fmt::Display for CountingStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CountingStore")
    }
}

#[async_trait]
impl ObjectStore for CountingStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> ObjectStoreResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &ObjectPath, options: GetOptions) -> ObjectStoreResult<GetResult> {
        if options.head {
            self.head_calls.fetch_add(1, Ordering::Relaxed);
        } else {
            self.get_calls.fetch_add(1, Ordering::Relaxed);
            let first = {
                let mut gets = self.gets_by_path.lock().unwrap();
                let count = gets.entry(location.to_string()).or_default();
                *count += 1;
                *count == 1
            };
            if let Some((gated, gate)) = &self.gate
                && first
                && gated == location
            {
                self.blocked.notify_one();
                gate.acquire().await.unwrap().forget();
            }
        }
        self.inner.get_opts(location, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
    ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjectPath>) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjectPath>) -> ObjectStoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(&self, from: &ObjectPath, to: &ObjectPath, options: CopyOptions) -> ObjectStoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

#[tokio::test]
async fn planning_sends_no_heads_deduplicates_concurrent_cold_footers_and_skips_warm_gets() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("remote", people_schema(), None, HashMap::new()).await;
    let store = Arc::new(CountingStore::new());
    let bytes_a = write_parquet_bytes(&people_batch(&people_arrow_schema(Some([1, 2, 3])), &[1, 2]));
    let bytes_b = write_parquet_bytes(&people_batch(&people_arrow_schema(Some([1, 2, 3])), &[3, 4]));
    let size_a = bytes_a.len() as u64;
    let size_b = bytes_b.len() as u64;
    store.put(&ObjectPath::from("data/a.parquet"), PutPayload::from(bytes_a)).await.unwrap();
    store.put(&ObjectPath::from("data/b.parquet"), PutPayload::from(bytes_b)).await.unwrap();
    let files = vec![
        data_file("s3://bucket/data/a.parquet", size_a, 2).build().unwrap(),
        data_file("s3://bucket/data/b.parquet", size_b, 2).build().unwrap(),
    ];
    warehouse.append(&table, files).await;
    let ctx = warehouse.session().await;
    ctx.register_object_store(ObjectStoreUrl::parse("s3://bucket").unwrap().as_ref(), Arc::clone(&store) as _);

    // Cold self-join plans two scans of the same two files concurrently:
    // zero HEADs and at most one suffix GET per distinct file.
    let self_join = "SELECT a.id FROM iceberg.ns.remote a JOIN iceberg.ns.remote b ON a.id = b.id";
    plan(&ctx, self_join).await.unwrap();
    let (heads_cold, gets_cold) = store.counts();
    assert_eq!(heads_cold, 0, "cold planning must not issue HEAD requests");
    assert_eq!(gets_cold, 2, "concurrent cold scans of the same 2 files must fetch each footer once");

    // Warm replan hits the session metadata cache with zero HEADs and zero GETs.
    plan(&ctx, self_join).await.unwrap();
    let (heads_warm, gets_warm) = store.counts();
    assert_eq!(heads_warm, 0, "warm planning must not issue HEAD requests");
    assert_eq!(gets_warm, gets_cold, "warm planning must not re-fetch cached footers");
}

#[tokio::test]
async fn a_footer_cached_for_one_bucket_does_not_serve_the_same_path_and_size_in_another() {
    let warehouse = Warehouse::new().await;
    let ctx = warehouse.session().await;
    let schema = people_arrow_schema(Some([1, 2, 3]));
    let mut sizes = Vec::new();
    for (name, bucket, ids) in [("left", "bucket-a", [1, 2]), ("right", "bucket-b", [3, 4])] {
        let table = warehouse.create_table(name, people_schema(), None, HashMap::new()).await;
        let bytes = write_parquet_bytes(&people_batch(&schema, &ids));
        sizes.push(bytes.len());
        let store = Arc::new(InMemory::new());
        store.put(&ObjectPath::from("data/part.parquet"), PutPayload::from(bytes.clone())).await.unwrap();
        let location = format!("s3://{bucket}/data/part.parquet");
        warehouse.append(&table, vec![data_file(&location, bytes.len() as u64, 2).build().unwrap()]).await;
        ctx.register_object_store(ObjectStoreUrl::parse(format!("s3://{bucket}")).unwrap().as_ref(), store);
    }
    assert_eq!(sizes[0], sizes[1], "both objects must have one size for the cache key to collide");

    assert_eq!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.left").await, [1, 2]);
    // With the left footer's statistics (max id 2), this filter would prune
    // every row of the right object.
    assert_eq!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.right WHERE id >= 3").await, [3, 4]);
}

#[tokio::test]
async fn sessions_sharing_a_provider_share_one_cold_fetch_and_each_cache_its_footer() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("remote", people_schema(), None, HashMap::new()).await;
    let store = Arc::new(CountingStore::gating_first_get_of("data/a.parquet"));
    let schema = people_arrow_schema(Some([1, 2, 3]));
    let mut files = Vec::new();
    for (name, ids) in [("a", [1, 2]), ("b", [3, 4])] {
        let bytes = write_parquet_bytes(&people_batch(&schema, &ids));
        let location = format!("data/{name}.parquet");
        files.push(data_file(&format!("s3://bucket/{location}"), bytes.len() as u64, 2).build().unwrap());
        store.put(&ObjectPath::from(location), PutPayload::from(bytes)).await.unwrap();
    }
    warehouse.append(&table, files).await;
    let first = warehouse.session().await;
    let second = SessionContext::new();
    let provider = first.table_provider("iceberg.ns.remote").await.unwrap();
    for ctx in [&first, &second] {
        ctx.register_object_store(ObjectStoreUrl::parse("s3://bucket").unwrap().as_ref(), Arc::clone(&store) as _);
        ctx.register_table("pinned", Arc::clone(&provider)).unwrap();
    }

    // The first scan holds the cold fetch of a.parquet open. The second
    // session's scan starts its files in path order, so once it has fetched
    // b.parquet it is waiting on that same fetch of a.parquet.
    let release = async {
        for _ in 0..100_000 {
            if store.gets_of("data/b.parquet") == 2 {
                break;
            }
            yield_now().await;
        }
        store.open_gate();
    };
    let (planned_first, planned_second, ()) =
        tokio::join!(plan(&first, "SELECT id FROM pinned"), plan(&second, "SELECT id FROM pinned"), release);
    planned_first.unwrap();
    planned_second.unwrap();

    assert_eq!(store.gets_of("data/a.parquet"), 1, "the two scans must share one cold fetch");
    let location = ObjectPath::from("data/a.parquet");
    for ctx in [&first, &second] {
        assert!(
            ctx.runtime_env().cache_manager.get_file_metadata_cache().get(&location).is_some(),
            "every session that planned the scan must cache the footer native lowering reads"
        );
        assert_eq!(sorted_ids(ctx, "SELECT id FROM pinned").await, [1, 2, 3, 4]);
    }
}

#[tokio::test]
async fn schema_provider_reuses_unchanged_table_provider_and_refreshes_after_commit() {
    let warehouse = Warehouse::new().await;
    let table = warehouse.create_table("people", people_schema(), None, HashMap::new()).await;
    let table = warehouse.append(&table, write_people(&table, &[1, 2]).await).await;
    let ctx = warehouse.session().await;

    let first = ctx.table_provider("iceberg.ns.people").await.unwrap();
    let second = ctx.table_provider("iceberg.ns.people").await.unwrap();
    assert!(Arc::ptr_eq(&first, &second), "unchanged table should reuse its cached provider and manifest cache");

    warehouse.append(&table, write_people(&table, &[3]).await).await;
    let third = ctx.table_provider("iceberg.ns.people").await.unwrap();
    assert!(!Arc::ptr_eq(&second, &third), "a new commit must invalidate the cached provider");
    assert_eq!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.people").await, [1, 2, 3]);
}

#[tokio::test]
async fn position_deletes_select_visible_rows_across_files_and_snapshots() {
    let warehouse = Warehouse::new().await;
    warehouse.deleted_people().await;
    warehouse.equality_deletes().await;
    let ctx = warehouse.session().await;
    for (sql, expected) in delete_cases() {
        assert_eq!(sorted_ids(&ctx, sql).await, expected, "{sql}");
    }
    // One anti-join per key set and scope. Only the scoped delete that
    // misses a same-sequence file compares sequence numbers.
    for (table, joins) in [("eq_scoped", ["scoped, sequenced"].as_slice()), ("eq_composite", &["global", "global"])] {
        let rendered = displayable(plan(&ctx, &format!("SELECT id FROM iceberg.ns.{table}")).await.unwrap().as_ref())
            .indent(false)
            .to_string();
        let actual = rendered
            .lines()
            .filter(|line| line.contains("HashJoinExec"))
            .map(|line| {
                assert!(line.contains("join_type=RightAnti") && line.contains("NullsEqual"), "{line}");
                match (line.contains("_iceberg_delete_scope"), line.contains("filter=")) {
                    (true, true) => "scoped, sequenced",
                    (false, false) => "global",
                    _ => panic!("{line}"),
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(actual, joins, "{rendered}");
    }
    let batches = ctx.sql("SELECT id FROM iceberg.ns.deleted LIMIT 11").await.unwrap().collect().await.unwrap();
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 11);
}

#[tokio::test]
async fn cancelling_a_delete_read_releases_the_request_and_replans_from_scratch() {
    let warehouse = Warehouse::new().await;
    warehouse.deleted_people().await;
    let ctx = warehouse.session().await;
    let path = warehouse.local_path("multiple.parquet");
    let store = Arc::new(CountingStore::gating_first_get_of(path.trim_start_matches('/')));
    for name in
        ["multiple.parquet", "overlapping.parquet", "people-1.parquet", "people-101.parquet", "people-201.parquet"]
    {
        let path = warehouse.local_path(name);
        let key = ObjectPath::from(path.trim_start_matches('/'));
        store.put(&key, PutPayload::from(fs::read(path).unwrap())).await.unwrap();
    }
    ctx.register_object_store(ObjectStoreUrl::local_filesystem().as_ref(), Arc::clone(&store) as _);
    let sql = "SELECT id FROM iceberg.ns.deleted";
    tokio::select! {
        result = plan(&ctx, sql) => panic!("scan completed before the delete read was released: {result:?}"),
        () = store.blocked.notified() => {}
    }
    store.open_gate();
    // Delete reads run as tasks that the dropped scan aborts; the runtime
    // drops an aborted task at its next turn, and with it the gated request,
    // which hands the opened permit back.
    let gate = &store.gate.as_ref().unwrap().1;
    timeout(Duration::from_secs(5), async {
        while gate.available_permits() != 1 {
            yield_now().await;
        }
    })
    .await
    .expect("the cancelled delete read keeps its request");
    assert_eq!(sorted_ids(&ctx, sql).await, [1, 2, 3, 4, 6, 7, 101, 102, 103, 104, 106, 107]);
}

/// Avro manifest writers can encode an unset `equality_ids` field on a
/// position delete entry as an empty array (`Some([])`). Such a file must
/// apply only as a position delete, never as an empty-key equality delete.
#[tokio::test]
async fn position_delete_with_empty_equality_ids_only_deletes_named_positions() {
    use arrow::array::StringArray;
    use iceberg::spec::{DataContentType, Literal, Struct, Transform, UnboundPartitionField, UnboundPartitionSpec};

    let warehouse = Warehouse::new().await;
    let year = UnboundPartitionField::builder()
        .source_ids(vec![3])
        .name("year".to_string())
        .transform(Transform::Identity)
        .build()
        .unwrap();
    let spec = UnboundPartitionSpec::builder().add_partition_field(year).unwrap().build();
    let table = warehouse.create_table("pos_empty_eq_base", people_schema(), Some(spec), HashMap::new()).await;
    let spec_id = table.metadata().default_partition_spec_id();
    let partition = Struct::from_iter([Some(Literal::int(2000))]);
    let data_path = warehouse.local_path("pos-empty-eq-data.parquet");
    let data_batch = people_batch(&people_arrow_schema(Some([1, 2, 3])), &[10, 11, 12, 13]);
    let data_size = write_parquet(data_path.as_ref(), &data_batch);
    let data_location = format!("file://{data_path}");
    let mut data_builder = data_file(&data_location, data_size, 4);
    data_builder.partition(partition.clone()).partition_spec_id(spec_id);
    let table = warehouse.append(&table, vec![data_builder.build().unwrap()]).await;

    let delete_schema = Arc::new(ArrowSchema::new(vec![
        field_with_id("file_path", DataType::Utf8, false, 2_147_483_546),
        field_with_id("pos", DataType::Int64, false, 2_147_483_545),
    ]));
    let delete_batch = RecordBatch::try_new(
        delete_schema,
        vec![Arc::new(StringArray::from(vec![data_location.as_str()])), Arc::new(Int64Array::from(vec![1]))],
    )
    .unwrap();
    let delete_path = warehouse.local_path("pos-empty-eq-del.parquet");
    let delete_size = write_parquet(delete_path.as_ref(), &delete_batch);
    let mut delete_builder = data_file(&format!("file://{delete_path}"), delete_size, 1);
    delete_builder
        .content(DataContentType::PositionDeletes)
        .partition(partition)
        .partition_spec_id(spec_id)
        .equality_ids(Some(Vec::new()));
    warehouse.commit_deletes(&table, "pos_empty_eq", vec![delete_builder.build().unwrap()]).await;

    let ctx = warehouse.session().await;
    assert_eq!(sorted_ids(&ctx, "SELECT id FROM iceberg.ns.pos_empty_eq").await, [10, 12, 13]);
}
