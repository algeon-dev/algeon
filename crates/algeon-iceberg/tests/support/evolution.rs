//! Evolved Iceberg snapshots used by the CPU and native query tests.

use std::{collections::HashMap, str::FromStr, sync::Arc};

use arrow::{
    array::{Decimal128Array, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch},
    datatypes::{DataType, Schema as ArrowSchema},
};
use iceberg::{
    MetadataLocation,
    spec::{
        Datum, FormatVersion, Literal, NestedField, PrimitiveType, Schema, Struct, TableMetadataBuilder, Transform,
        Type, UnboundPartitionField, UnboundPartitionSpec,
    },
    transaction::{ApplyTransactionAction, Transaction},
};

use crate::support::{Warehouse, data_file, field_with_id, write_parquet};

fn schema(evolved: bool) -> Schema {
    let (number, weight, precision) = if evolved {
        (PrimitiveType::Long, PrimitiveType::Double, 10)
    } else {
        (PrimitiveType::Int, PrimitiveType::Float, 6)
    };
    let mut fields = vec![
        NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
        NestedField::optional(2, "number", Type::Primitive(number)).into(),
        NestedField::optional(3, "weight", Type::Primitive(weight)).into(),
        NestedField::optional(4, "amount", Type::Primitive(PrimitiveType::Decimal { precision, scale: 2 })).into(),
        NestedField::required(5, "region", Type::Primitive(PrimitiveType::Long)).into(),
    ];
    if evolved {
        fields.push(
            NestedField::optional(6, "bonus", Type::Primitive(PrimitiveType::Long))
                .with_initial_default(Literal::long(7))
                .with_write_default(Literal::long(99))
                .into(),
        );
    }
    Schema::builder().with_fields(fields).build().unwrap()
}

pub(crate) async fn prepare(warehouse: &Warehouse) {
    let identity = UnboundPartitionSpec::builder()
        .add_partition_field(
            UnboundPartitionField::builder()
                .source_ids(vec![5])
                .name("region")
                .transform(Transform::Identity)
                .build()
                .unwrap(),
        )
        .unwrap()
        .build();
    let table = warehouse.create_table("evolved", schema(false), Some(identity), HashMap::new()).await;
    let transaction = Transaction::new(&table);
    let table = transaction
        .upgrade_table_version()
        .set_format_version(FormatVersion::V3)
        .apply(transaction)
        .unwrap()
        .commit(warehouse.catalog.as_ref())
        .await
        .unwrap();
    let old = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            field_with_id("id", DataType::Int64, false, 1),
            field_with_id("number", DataType::Int32, true, 2),
            field_with_id("weight", DataType::Float32, true, 3),
            field_with_id("amount", DataType::Decimal128(6, 2), true, 4),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3])),
            Arc::new(Int32Array::from(vec![Some(i32::MAX), None, Some(i32::MIN)])),
            Arc::new(Float32Array::from(vec![Some(1.25), None, Some(-1.25)])),
            Arc::new(
                Decimal128Array::from(vec![Some(999_999), None, Some(-999_999)])
                    .with_precision_and_scale(6, 2)
                    .unwrap(),
            ),
        ],
    )
    .unwrap();
    let path = warehouse.local_path("evolved-old.parquet");
    let size = write_parquet(path.as_ref(), &old);
    let file = data_file(&format!("file://{path}"), size, 3)
        .partition(Struct::from_iter([Some(Literal::long(11))]))
        .lower_bounds(HashMap::from([
            (2, Datum::int(i32::MIN)),
            (3, Datum::float(-1.25_f32)),
            (4, Datum::decimal_from_str("-9999.99").unwrap()),
        ]))
        .upper_bounds(HashMap::from([
            (2, Datum::int(i32::MAX)),
            (3, Datum::float(1.25_f32)),
            (4, Datum::decimal_from_str("9999.99").unwrap()),
        ]))
        .partition_spec_id(table.metadata().default_partition_spec_id())
        .build()
        .unwrap();
    let table = warehouse.append(&table, vec![file]).await;
    let table = warehouse.commit_schema(&table, schema(true)).await;
    let spec = UnboundPartitionSpec::builder().build();
    let metadata = TableMetadataBuilder::new_from_metadata(table.metadata().clone(), None)
        .add_default_partition_spec(spec)
        .unwrap()
        .build()
        .unwrap()
        .metadata;
    let old_spec = table.metadata().default_partition_spec_id();
    assert_ne!(metadata.default_partition_spec_id(), old_spec);
    let metadata_path = MetadataLocation::from_str(table.metadata_location().unwrap())
        .unwrap()
        .with_next_version()
        .try_with_new_metadata(&metadata)
        .unwrap();
    metadata.write_to(table.file_io(), &metadata_path).await.unwrap();
    let metadata_path = metadata_path.to_string();
    warehouse.catalog.drop_table(table.identifier()).await.unwrap();
    let table = warehouse.catalog.register_table(table.identifier(), metadata_path.clone()).await.unwrap();
    // Keep this table pinned to the evolved schema/spec and the single old data file.
    warehouse.catalog.register_table(&Warehouse::ident("evolved_old"), metadata_path).await.unwrap();

    let new = RecordBatch::try_new(
        Arc::new(ArrowSchema::new(vec![
            field_with_id("id", DataType::Int64, false, 1),
            field_with_id("number", DataType::Int64, true, 2),
            field_with_id("weight", DataType::Float64, true, 3),
            field_with_id("amount", DataType::Decimal128(10, 2), true, 4),
            field_with_id("region", DataType::Int64, false, 5),
            field_with_id("bonus", DataType::Int64, true, 6),
        ])),
        vec![
            Arc::new(Int64Array::from(vec![4, 5])),
            Arc::new(Int64Array::from(vec![i64::from(i32::MAX) + 1, i64::from(i32::MIN) - 1])),
            Arc::new(Float64Array::from(vec![1.000_000_01, -1.000_000_01])),
            Arc::new(Decimal128Array::from(vec![1_000_000, -1_000_000]).with_precision_and_scale(10, 2).unwrap()),
            Arc::new(Int64Array::from(vec![12, 13])),
            Arc::new(Int64Array::from(vec![None, Some(23)])),
        ],
    )
    .unwrap();
    let path = warehouse.local_path("evolved-new.parquet");
    let size = write_parquet(path.as_ref(), &new);
    let file = data_file(&format!("file://{path}"), size, 2)
        .lower_bounds(HashMap::from([
            (2, Datum::long(i64::from(i32::MIN) - 1)),
            (3, Datum::double(-1.000_000_01)),
            (4, Datum::decimal_from_str("-10000.00").unwrap()),
            (6, Datum::long(23)),
        ]))
        .upper_bounds(HashMap::from([
            (2, Datum::long(i64::from(i32::MAX) + 1)),
            (3, Datum::double(1.000_000_01)),
            (4, Datum::decimal_from_str("10000.00").unwrap()),
            (6, Datum::long(23)),
        ]))
        .partition_spec_id(table.metadata().default_partition_spec_id())
        .build()
        .unwrap();
    warehouse.append(&table, vec![file]).await;
}

/// Int64 results for the old layout alone and both layouts together.
pub(crate) fn cases() -> Vec<(&'static str, Vec<i64>)> {
    vec![
        ("SELECT id FROM iceberg.ns.evolved_old WHERE number = 2147483647", vec![1]),
        ("SELECT id FROM iceberg.ns.evolved_old WHERE weight = 1.25", vec![1]),
        ("SELECT id FROM iceberg.ns.evolved_old WHERE amount = CAST('-9999.99' AS DECIMAL(10, 2))", vec![3]),
        ("SELECT id FROM iceberg.ns.evolved_old WHERE region = 11 AND bonus = 7", vec![1, 2, 3]),
        ("SELECT SUM(bonus) FROM iceberg.ns.evolved_old", vec![21]),
        ("SELECT id FROM iceberg.ns.evolved WHERE number > 2147483647", vec![4]),
        ("SELECT id FROM iceberg.ns.evolved WHERE number < -2147483648", vec![5]),
        ("SELECT id FROM iceberg.ns.evolved WHERE weight > 1.0", vec![1, 4]),
        ("SELECT id FROM iceberg.ns.evolved WHERE weight = 1.0", vec![]),
        ("SELECT id FROM iceberg.ns.evolved WHERE amount >= CAST('9999.99' AS DECIMAL(10, 2))", vec![1, 4]),
        ("SELECT id FROM iceberg.ns.evolved WHERE amount < CAST('-9999.99' AS DECIMAL(10, 2))", vec![5]),
        ("SELECT id FROM iceberg.ns.evolved WHERE number IS NULL AND weight IS NULL AND amount IS NULL", vec![2]),
        ("SELECT id FROM iceberg.ns.evolved WHERE bonus = 7", vec![1, 2, 3]),
        ("SELECT id FROM iceberg.ns.evolved WHERE bonus IS NULL", vec![4]),
        ("SELECT id FROM iceberg.ns.evolved WHERE bonus = 23", vec![5]),
        ("SELECT id FROM iceberg.ns.evolved WHERE region IN (11, 13)", vec![1, 2, 3, 5]),
        ("SELECT SUM(bonus) FROM iceberg.ns.evolved", vec![44]),
        ("SELECT COUNT(number) FROM iceberg.ns.evolved", vec![4]),
        ("SELECT SUM(number) FROM iceberg.ns.evolved", vec![-2]),
        ("SELECT COUNT(*) FROM iceberg.ns.evolved WHERE bonus IS NULL", vec![1]),
        ("SELECT bonus FROM iceberg.ns.evolved_old", vec![7, 7, 7]),
        ("SELECT region FROM iceberg.ns.evolved", vec![11, 11, 11, 12, 13]),
        (
            "SELECT number FROM iceberg.ns.evolved WHERE number IS NOT NULL",
            vec![-2147483649, -2147483648, 2147483647, 2147483648],
        ),
    ]
}

pub(crate) const TOTALS: &str = "SELECT SUM(weight), SUM(amount) FROM iceberg.ns.evolved WHERE id IN (1, 2, 4)";

pub(crate) fn check_totals(batches: &[RecordBatch]) {
    let batch = batches.iter().find(|batch| batch.num_rows() > 0).unwrap();
    let weights = batch.column(0).as_any().downcast_ref::<Float64Array>().unwrap();
    let amounts = batch.column(1).as_any().downcast_ref::<Decimal128Array>().unwrap();
    assert_eq!(weights.iter().collect::<Vec<_>>(), [Some(2.250_000_01)]);
    assert_eq!(amounts.scale(), 2);
    assert_eq!(amounts.iter().collect::<Vec<_>>(), [Some(1_999_999)]);
}

pub(crate) const VALUES: &str = "SELECT weight, amount FROM iceberg.ns.evolved ORDER BY id";

pub(crate) fn check_values(batches: &[RecordBatch]) {
    let weights =
        batches.iter().flat_map(|batch| batch.column(0).as_any().downcast_ref::<Float64Array>().unwrap().iter());
    assert!(weights.eq([Some(1.25), None, Some(-1.25), Some(1.000_000_01), Some(-1.000_000_01)]));
    let amounts = batches.iter().flat_map(|batch| {
        let column = batch.column(1).as_any().downcast_ref::<Decimal128Array>().unwrap();
        assert_eq!((column.precision(), column.scale()), (10, 2));
        column.iter()
    });
    assert!(amounts.eq([Some(999_999), None, Some(-999_999), Some(1_000_000), Some(-1_000_000)]));
}
