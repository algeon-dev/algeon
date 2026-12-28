use parquet::file::reader::{FileReader, SerializedFileReader};

use super::*;

pub(in crate::exec::bounded) fn fixture_local_parquet_file(path: &Path) -> LocalParquetFile {
    let mut file = LocalParquetFile::new(path);
    let reader = SerializedFileReader::try_from(path).unwrap_or_else(|error| {
        panic!("written pipeline fixture must be readable as Parquet: {}: {error}", path.display())
    });
    let metadata = reader.metadata();
    let file_size = fs::metadata(path)
        .unwrap_or_else(|error| panic!("written pipeline fixture must be stat-able: {}: {error}", path.display()))
        .len();
    let row_group_rows = metadata
        .row_groups()
        .iter()
        .map(|row_group| u64::try_from(row_group.num_rows()).expect("fixture row count fits u64"))
        .collect::<Vec<_>>();
    let row_group_bytes = metadata
        .row_groups()
        .iter()
        .map(|row_group| u64::try_from(row_group.compressed_size()).expect("fixture compressed bytes fit u64"))
        .collect::<Vec<_>>();
    let projected_uncompressed_bytes = metadata
        .row_groups()
        .iter()
        .map(|row_group| u64::try_from(row_group.total_byte_size()).expect("fixture uncompressed bytes fit u64"))
        .collect::<Vec<_>>();
    file = file
        .with_file_size_bytes(file_size)
        .with_row_groups((0..metadata.num_row_groups()).collect())
        .with_row_group_rows(row_group_rows)
        .with_row_group_bytes(row_group_bytes.clone())
        .with_projected_row_group_bytes(row_group_bytes, projected_uncompressed_bytes);
    file
}

pub(super) fn enrich_fixture_local_parquet_file(mut file: LocalParquetFile) -> LocalParquetFile {
    if !file.path.is_file() {
        return file;
    }
    let exact = fixture_local_parquet_file(&file.path);
    file.file_size_bytes = exact.file_size_bytes;
    file.row_group_bytes = exact.row_group_bytes;
    file.projected_row_group_compressed_bytes = exact.projected_row_group_compressed_bytes;
    file.projected_row_group_uncompressed_bytes = exact.projected_row_group_uncompressed_bytes;
    file.row_group_rows = exact.row_group_rows;
    if file.row_groups.is_none() {
        file.row_groups = exact.row_groups;
    }
    file
}

pub(super) fn write_source_unary_parquet(path: &Path) -> Arc<Schema> {
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int32, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4])), Arc::new(Int32Array::from(vec![10, 20, 30, 40]))],
    )
    .unwrap();
    let file = File::create(path).unwrap();
    let props = WriterProperties::builder().set_max_row_group_row_count(Some(2)).build();
    let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    schema
}

pub(super) fn write_join_parquets(left_path: &Path, right_path: &Path) {
    let left_schema = Arc::new(Schema::new(vec![
        Field::new("left_id", DataType::Int32, false),
        Field::new("left_value", DataType::Int32, false),
    ]));
    let left_batch = RecordBatch::try_new(
        Arc::clone(&left_schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4])), Arc::new(Int32Array::from(vec![10, 20, 30, 40]))],
    )
    .unwrap();
    write_parquet(left_path, Arc::clone(&left_schema), &left_batch);

    let right_schema = Arc::new(Schema::new(vec![
        Field::new("right_id", DataType::Int32, false),
        Field::new("right_value", DataType::Int32, false),
    ]));
    let right_batch = RecordBatch::try_new(
        Arc::clone(&right_schema),
        vec![Arc::new(Int32Array::from(vec![2, 4, 5])), Arc::new(Int32Array::from(vec![200, 400, 500]))],
    )
    .unwrap();
    write_parquet(right_path, Arc::clone(&right_schema), &right_batch);
}

pub(super) fn write_aggregate_join_input_parquets(left_path: &Path, right_path: &Path) {
    let left_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("amount", DataType::Int64, false),
    ]));
    let left_batch = RecordBatch::try_new(
        Arc::clone(&left_schema),
        vec![Arc::new(Int32Array::from(vec![1, 1, 2, 3])), Arc::new(Int64Array::from(vec![10, 5, 20, 30]))],
    )
    .unwrap();
    write_parquet(left_path, Arc::clone(&left_schema), &left_batch);

    let right_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let right_batch =
        RecordBatch::try_new(Arc::clone(&right_schema), vec![Arc::new(Int32Array::from(vec![1, 2, 4]))]).unwrap();
    write_parquet(right_path, Arc::clone(&right_schema), &right_batch);
}

pub(super) fn write_self_join_parquet(path: &Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("value", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 4])), Arc::new(Int32Array::from(vec![10, 20, 40]))],
    )
    .unwrap();
    write_parquet(path, Arc::clone(&schema), &batch);
}

/// A dimension of two row groups whose `year = 2000` rows are `d` 1, 3, and
/// 4, and two facts that both match `d` 1 and 3 against it.
pub(super) fn write_shared_filtered_dimension_parquets(dimension_path: &Path, fact_paths: [&Path; 2]) {
    let dimension_schema = Arc::new(Schema::new(vec![
        Field::new("d", DataType::Int32, false),
        Field::new("year", DataType::Int32, false),
    ]));
    let dimension = RecordBatch::try_new(
        Arc::clone(&dimension_schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4])), Arc::new(Int32Array::from(vec![2000, 2001, 2000, 2000]))],
    )
    .unwrap();
    write_parquet(dimension_path, dimension_schema, &dimension);
    let fact_schema =
        Arc::new(Schema::new(vec![Field::new("d", DataType::Int32, false), Field::new("v", DataType::Int32, true)]));
    for (path, keys, values) in
        [(fact_paths[0], vec![1, 2, 3], vec![10, 20, 30]), (fact_paths[1], vec![3, 4, 1], vec![300, 400, 100])]
    {
        let fact = RecordBatch::try_new(
            Arc::clone(&fact_schema),
            vec![Arc::new(Int32Array::from(keys)), Arc::new(Int32Array::from(values))],
        )
        .unwrap();
        write_parquet(path, Arc::clone(&fact_schema), &fact);
    }
}

pub(super) fn write_multi_join_parquets(a_path: &Path, b_path: &Path, c_path: &Path) {
    let a_schema = Arc::new(Schema::new(vec![
        Field::new("a_id", DataType::Int32, false),
        Field::new("a_value", DataType::Int32, false),
    ]));
    let a_batch = RecordBatch::try_new(
        Arc::clone(&a_schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3])), Arc::new(Int32Array::from(vec![10, 20, 30]))],
    )
    .unwrap();
    write_parquet(a_path, Arc::clone(&a_schema), &a_batch);

    let b_schema = Arc::new(Schema::new(vec![
        Field::new("b_id", DataType::Int32, false),
        Field::new("b_value", DataType::Int32, false),
    ]));
    let b_batch = RecordBatch::try_new(
        Arc::clone(&b_schema),
        vec![Arc::new(Int32Array::from(vec![2, 3, 4])), Arc::new(Int32Array::from(vec![200, 300, 400]))],
    )
    .unwrap();
    write_parquet(b_path, Arc::clone(&b_schema), &b_batch);

    let c_schema = Arc::new(Schema::new(vec![
        Field::new("c_id", DataType::Int32, false),
        Field::new("c_value", DataType::Int32, false),
    ]));
    let c_batch = RecordBatch::try_new(
        Arc::clone(&c_schema),
        vec![Arc::new(Int32Array::from(vec![3, 2, 5])), Arc::new(Int32Array::from(vec![3000, 2000, 5000]))],
    )
    .unwrap();
    write_parquet(c_path, Arc::clone(&c_schema), &c_batch);
}

pub(super) fn write_residual_stream_join_parquets(a_path: &Path, b_path: &Path, c_path: &Path) {
    let a_schema = Arc::new(Schema::new(vec![
        Field::new("a_id", DataType::Int32, false),
        Field::new("a_value", DataType::Int32, false),
    ]));
    let a_batch_0 = RecordBatch::try_new(
        Arc::clone(&a_schema),
        vec![Arc::new(Int32Array::from(vec![1, 2])), Arc::new(Int32Array::from(vec![10, 20]))],
    )
    .unwrap();
    let a_batch_1 = RecordBatch::try_new(
        Arc::clone(&a_schema),
        vec![Arc::new(Int32Array::from(vec![3, 4])), Arc::new(Int32Array::from(vec![30, 40]))],
    )
    .unwrap();
    write_parquet_batches(a_path, Arc::clone(&a_schema), &[a_batch_0, a_batch_1], 2);

    let b_schema = Arc::new(Schema::new(vec![
        Field::new("b_id", DataType::Int32, false),
        Field::new("b_value", DataType::Int32, false),
    ]));
    let b_batch = RecordBatch::try_new(
        Arc::clone(&b_schema),
        vec![Arc::new(Int32Array::from(vec![2, 4])), Arc::new(Int32Array::from(vec![200, 400]))],
    )
    .unwrap();
    write_parquet(b_path, Arc::clone(&b_schema), &b_batch);

    let c_schema = Arc::new(Schema::new(vec![
        Field::new("c_id", DataType::Int32, false),
        Field::new("c_value", DataType::Int32, false),
    ]));
    let c_batch = RecordBatch::try_new(
        Arc::clone(&c_schema),
        vec![Arc::new(Int32Array::from(vec![2, 4])), Arc::new(Int32Array::from(vec![15, 45]))],
    )
    .unwrap();
    write_parquet(c_path, Arc::clone(&c_schema), &c_batch);
}

pub(super) fn write_single_join_post_root_parquets(customers_path: &Path, orders_path: &Path) {
    let customer_schema = Arc::new(Schema::new(vec![Field::new("c_custkey", DataType::Int32, false)]));
    let customer_batch =
        RecordBatch::try_new(Arc::clone(&customer_schema), vec![Arc::new(Int32Array::from(vec![1, 2, 3]))]).unwrap();
    write_parquet(customers_path, Arc::clone(&customer_schema), &customer_batch);

    let orders_schema = Arc::new(Schema::new(vec![
        Field::new("o_orderkey", DataType::Int32, false),
        Field::new("o_custkey", DataType::Int32, false),
    ]));
    let orders_batch = RecordBatch::try_new(
        Arc::clone(&orders_schema),
        vec![Arc::new(Int32Array::from(vec![10, 20, 30])), Arc::new(Int32Array::from(vec![1, 1, 2]))],
    )
    .unwrap();
    write_parquet(orders_path, Arc::clone(&orders_schema), &orders_batch);
}

pub(super) fn write_string_group_join_post_root_parquets(customers_path: &Path, orders_path: &Path) {
    let customer_schema = Arc::new(Schema::new(vec![
        Field::new("c_custkey", DataType::Int32, false),
        Field::new("c_name", DataType::Utf8, false),
    ]));
    let customer_batch = RecordBatch::try_new(
        Arc::clone(&customer_schema),
        vec![Arc::new(Int32Array::from(vec![1, 2, 3])), Arc::new(StringArray::from(vec!["A", "BBBB", "CCC"]))],
    )
    .unwrap();
    write_parquet(customers_path, Arc::clone(&customer_schema), &customer_batch);

    let orders_schema = Arc::new(Schema::new(vec![
        Field::new("o_orderkey", DataType::Int32, false),
        Field::new("o_custkey", DataType::Int32, false),
    ]));
    let orders_batch = RecordBatch::try_new(
        Arc::clone(&orders_schema),
        vec![Arc::new(Int32Array::from(vec![10, 20, 30])), Arc::new(Int32Array::from(vec![1, 1, 2]))],
    )
    .unwrap();
    write_parquet(orders_path, Arc::clone(&orders_schema), &orders_batch);
}

pub(super) fn write_nonlinear_topk_contract_parquets() {
    remove_nonlinear_topk_contract_parquets();
    for label in [
        "aggregate-over-join-topk-a",
        "aggregate-over-join-topk-b",
        "aggregate-over-join-topk-c",
        "aggregate-over-join-topk-d",
        "aggregate-over-join-topk-e",
        "aggregate-over-join-topk-f",
        "resident-aggregate-post-aggregate-topk-a",
        "resident-aggregate-post-aggregate-topk-b",
        "resident-aggregate-post-aggregate-topk-c",
        "resident-aggregate-subquery-filter-a",
        "resident-aggregate-subquery-filter-b",
        "resident-aggregate-subquery-filter-c",
        "resident-aggregate-subquery-filter-d",
    ] {
        write_key_value_parquet(Path::new(&format!("/tmp/{label}.parquet")), &[1, 2, 3], &[10, 20, 30]);
    }
    for label in ["resident-aggregate-post-aggregate-topk-lineitem", "resident-aggregate-subquery-filter-lineitem"] {
        write_key_value_parquet(Path::new(&format!("/tmp/{label}.parquet")), &[1, 2, 2, 3], &[1, 2, 3, 4]);
    }
}

pub(super) fn remove_nonlinear_topk_contract_parquets() {
    for label in [
        "aggregate-over-join-topk-a",
        "aggregate-over-join-topk-b",
        "aggregate-over-join-topk-c",
        "aggregate-over-join-topk-d",
        "aggregate-over-join-topk-e",
        "aggregate-over-join-topk-f",
        "resident-aggregate-post-aggregate-topk-a",
        "resident-aggregate-post-aggregate-topk-b",
        "resident-aggregate-post-aggregate-topk-c",
        "resident-aggregate-post-aggregate-topk-lineitem",
        "resident-aggregate-subquery-filter-a",
        "resident-aggregate-subquery-filter-b",
        "resident-aggregate-subquery-filter-c",
        "resident-aggregate-subquery-filter-d",
        "resident-aggregate-subquery-filter-lineitem",
    ] {
        let _ = fs::remove_file(format!("/tmp/{label}.parquet"));
    }
}

pub(super) fn write_nullable_key_value_parquet(path: &Path, keys: &[Option<i32>], values: &[Option<i64>]) {
    assert_eq!(keys.len(), values.len());
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, true), Field::new("v", DataType::Int64, true)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(keys.to_vec())), Arc::new(Int64Array::from(values.to_vec()))],
    )
    .unwrap();
    write_parquet(path, schema, &batch);
}

pub(super) fn write_key_value_parquet(path: &Path, keys: &[i32], values: &[i64]) {
    assert_eq!(keys.len(), values.len());
    let schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int32, false), Field::new("v", DataType::Int64, true)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(keys.to_vec())), Arc::new(Int64Array::from(values.to_vec()))],
    )
    .unwrap();
    write_parquet(path, schema, &batch);
}

pub(super) fn write_parquet(path: &Path, schema: Arc<Schema>, batch: &RecordBatch) {
    write_parquet_batches(path, schema, std::slice::from_ref(batch), 2);
}

/// Writes a left file of two row groups of `rows_per_row_group` rows, with `left_id` and
/// `left_value` both the row number, and a small right file whose ids match one row of each left
/// row group.
pub(super) fn write_two_row_group_join_parquets(left_path: &Path, right_path: &Path, rows_per_row_group: usize) {
    let left_schema = Arc::new(Schema::new(vec![
        Field::new("left_id", DataType::Int32, false),
        Field::new("left_value", DataType::Int32, false),
    ]));
    let ids = (0..2 * rows_per_row_group as i32).collect::<Vec<_>>();
    let left_batch = RecordBatch::try_new(
        Arc::clone(&left_schema),
        vec![Arc::new(Int32Array::from(ids.clone())), Arc::new(Int32Array::from(ids))],
    )
    .unwrap();
    write_parquet_batches(left_path, left_schema, std::slice::from_ref(&left_batch), rows_per_row_group);

    let right_schema = Arc::new(Schema::new(vec![
        Field::new("right_id", DataType::Int32, false),
        Field::new("right_value", DataType::Int32, false),
    ]));
    let right_batch = RecordBatch::try_new(
        Arc::clone(&right_schema),
        vec![
            Arc::new(Int32Array::from(vec![1, rows_per_row_group as i32 + 1, -5])),
            Arc::new(Int32Array::from(vec![100, 200, 300])),
        ],
    )
    .unwrap();
    write_parquet_batches(right_path, right_schema, std::slice::from_ref(&right_batch), rows_per_row_group);
}

fn write_parquet_batches(path: &Path, schema: Arc<Schema>, batches: &[RecordBatch], rows_per_row_group: usize) {
    let file = File::create(path).unwrap();
    let props = WriterProperties::builder().set_max_row_group_row_count(Some(rows_per_row_group)).build();
    let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }
    writer.close().unwrap();
}
