//! Manifest pruning of timestamp, decimal, `IN`, `LIKE` and `starts_with` filters: the
//! provider plans the data files that Iceberg's own `plan_files` keeps for
//! an equivalent hand-written predicate, and no matching row is lost.

use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use arrow::{
    array::{ArrayRef, Decimal128Array, Int64Array, RecordBatch, StringArray, TimestampMicrosecondArray},
    datatypes::SchemaRef as ArrowSchemaRef,
};
use futures::TryStreamExt;
use iceberg::{
    expr::{Predicate, Reference},
    spec::{
        DataFile, DataFileFormat, Datum, Literal, NestedField, PartitionKey, PrimitiveType, Schema, Struct, Transform,
        Type, UnboundPartitionField, UnboundPartitionSpec,
    },
    table::Table,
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

use crate::support::{Warehouse, file_scan, plan, sorted_ids};

const DAYS: i64 = 4;
const MICROS_PER_DAY: i64 = 86_400_000_000;
/// 2024-01-01T00:00:00Z.
const FIRST_DAY_MICROS: i64 = 1_704_067_200_000_000;
const FIRST_DAY: i32 = 19_723;
const CODES: [[&str; 2]; DAYS as usize] =
    [["apple", "apricot"], ["banana", "bandana"], ["cherry", "citrus"], ["date", "durian"]];

static FILE_PREFIX: AtomicUsize = AtomicUsize::new(0);

/// `id`, `at_utc` (timestamptz, the `day` partition source), `at`
/// (timestamp), `amount` (decimal(10, 2)) and `code`.
fn events_schema() -> Schema {
    let primitive = |primitive| Type::Primitive(primitive);
    Schema::builder()
        .with_fields(vec![
            NestedField::required(1, "id", primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "at_utc", primitive(PrimitiveType::Timestamptz)).into(),
            NestedField::optional(3, "at", primitive(PrimitiveType::Timestamp)).into(),
            NestedField::optional(4, "amount", primitive(PrimitiveType::Decimal { precision: 10, scale: 2 })).into(),
            NestedField::optional(5, "code", primitive(PrimitiveType::String)).into(),
        ])
        .build()
        .unwrap()
}

/// One file per day from 2024-01-01. Day `d` holds ids `10d + 1` at its
/// first microsecond and `10d + 2` at its last; `at` is the same wall-clock
/// time as `at_utc`, and the amounts are `100d + 0.25` and `100d + 0.75`.
async fn daily_events(warehouse: &Warehouse) -> Table {
    let spec = UnboundPartitionSpec::builder()
        .add_partition_field(
            UnboundPartitionField::builder()
                .source_ids(vec![2])
                .name("at_utc_day".to_string())
                .transform(Transform::Day)
                .build()
                .unwrap(),
        )
        .unwrap()
        .build();
    let table = warehouse.create_table("events", events_schema(), Some(spec), HashMap::new()).await;
    let mut files = Vec::new();
    for day in 0..DAYS {
        files.extend(write_day(&table, day).await);
    }
    warehouse.append(&table, files).await
}

async fn write_day(table: &Table, day: i64) -> Vec<DataFile> {
    let metadata = table.metadata();
    let schema = Arc::clone(metadata.current_schema());
    let arrow_schema: ArrowSchemaRef = Arc::new(schema.as_ref().try_into().unwrap());
    let start = FIRST_DAY_MICROS + day * MICROS_PER_DAY;
    let times = vec![start, start + MICROS_PER_DAY - 1];
    let batch = RecordBatch::try_new(
        arrow_schema,
        vec![
            Arc::new(Int64Array::from(vec![10 * day + 1, 10 * day + 2])) as ArrayRef,
            Arc::new(TimestampMicrosecondArray::from(times.clone()).with_timezone("+00:00")),
            Arc::new(TimestampMicrosecondArray::from(times)),
            Arc::new(
                Decimal128Array::from(vec![i128::from(day) * 10_000 + 25, i128::from(day) * 10_000 + 75])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(StringArray::from(CODES[usize::try_from(day).unwrap()].to_vec())),
        ],
    )
    .unwrap();
    let partition = Struct::from_iter([Some(Literal::date(FIRST_DAY + i32::try_from(day).unwrap()))]);
    let key = PartitionKey::new(metadata.default_partition_spec().as_ref().clone(), Arc::clone(&schema), partition);
    let rolling = RollingFileWriterBuilder::new_with_default_file_size(
        ParquetWriterBuilder::new(Default::default(), schema),
        table.file_io().clone(),
        DefaultLocationGenerator::new(metadata).unwrap(),
        DefaultFileNameGenerator::new(
            format!("events-{}", FILE_PREFIX.fetch_add(1, Ordering::Relaxed)),
            None,
            DataFileFormat::Parquet,
        ),
    );
    let mut writer = DataFileWriterBuilder::new(rolling).build(Some(key)).await.unwrap();
    writer.write(batch).await.unwrap();
    writer.close().await.unwrap()
}

/// The number of data files Iceberg's own planning keeps for `predicate`.
async fn independent_file_count(warehouse: &Warehouse, predicate: Predicate) -> usize {
    let table = warehouse.catalog.load_table(&Warehouse::ident("events")).await.unwrap();
    let tasks = table.scan().with_filter(predicate).build().unwrap().plan_files().await.unwrap();
    tasks.try_collect::<Vec<_>>().await.unwrap().len()
}

fn decimal(mantissa: i128) -> Datum {
    Datum::try_from_bytes(&mantissa.to_be_bytes(), PrimitiveType::Decimal { precision: 10, scale: 2 }).unwrap()
}

#[tokio::test]
async fn timestamp_decimal_in_and_like_filters_plan_the_files_of_an_independent_plan_files() {
    let warehouse = Warehouse::new().await;
    daily_events(&warehouse).await;
    let ctx = warehouse.session().await;
    let utc = |text: &str| Datum::timestamptz_from_str(text).unwrap();
    let naive = |text: &str| Datum::timestamp_from_str(text).unwrap();
    let cases: Vec<(&str, Predicate, Vec<i64>)> = vec![
        // The first microsecond of a day partition.
        (
            "at_utc >= TIMESTAMP '2024-01-03 00:00:00+00:00'",
            Reference::new("at_utc").greater_than_or_equal_to(utc("2024-01-03T00:00:00+00:00")),
            vec![21, 22, 31, 32],
        ),
        // 08:00 at +08:00 is the first microsecond of 2024-01-02 in UTC.
        (
            "at_utc <= TIMESTAMP '2024-01-02 08:00:00+08:00'",
            Reference::new("at_utc").less_than_or_equal_to(utc("2024-01-02T00:00:00+00:00")),
            vec![1, 2, 11],
        ),
        (
            "at BETWEEN TIMESTAMP '2024-01-02 23:59:59.999999' AND TIMESTAMP '2024-01-03 00:00:00'",
            Reference::new("at")
                .greater_than_or_equal_to(naive("2024-01-02T23:59:59.999999"))
                .and(Reference::new("at").less_than_or_equal_to(naive("2024-01-03T00:00:00"))),
            vec![12, 21],
        ),
        // A literal of scale 1 against the scale-2 column.
        (
            "amount >= CAST('200.5' AS DECIMAL(4, 1))",
            Reference::new("amount").greater_than_or_equal_to(decimal(20_050)),
            vec![22, 31, 32],
        ),
        ("amount = CAST('100.750' AS DECIMAL(6, 3))", Reference::new("amount").equal_to(decimal(10_075)), vec![12]),
        (
            "code IN ('apple', 'banana', 'fig', 'kiwi')",
            Reference::new("code").is_in(["apple", "banana", "fig", "kiwi"].map(Datum::string)),
            vec![1, 11],
        ),
        ("code LIKE 'ban%'", Reference::new("code").starts_with(Datum::string("ban")), vec![11, 12]),
        ("starts_with(code, 'ban')", Reference::new("code").starts_with(Datum::string("ban")), vec![11, 12]),
        // Every value of the 2024-01-03 file starts with `c`.
        ("code NOT LIKE 'c%'", Reference::new("code").not_starts_with(Datum::string("c")), vec![1, 2, 11, 12, 31, 32]),
    ];
    for (filter, predicate, expected_ids) in cases {
        let sql = format!("SELECT id FROM iceberg.ns.events WHERE {filter}");
        let scan = file_scan(&plan(&ctx, &sql).await.unwrap());
        let planned = scan.file_groups.iter().map(|group| group.len()).sum::<usize>();
        let independent = independent_file_count(&warehouse, predicate).await;
        assert!(independent < usize::try_from(DAYS).unwrap(), "{filter}: the predicate must prune a file");
        assert_eq!(planned, independent, "{filter}");
        assert_eq!(sorted_ids(&ctx, &sql).await, expected_ids, "{filter}");
    }
}
