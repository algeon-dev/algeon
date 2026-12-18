//! Moving a DataFrame to pinned host slabs and back.

use std::{sync::Arc, time::Duration};

use arrow::{
    array::{
        ArrayRef, BooleanArray, Date32Array, Decimal32Array, Decimal64Array, Decimal128Array, DurationNanosecondArray,
        Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, Int64Builder, ListBuilder,
        StringArray, TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
        TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    },
    record_batch::RecordBatch,
};
use cudf::{
    CudfAllocationAttribution, DataFrame, HostDataFrame, HostMoveError, HostMoveRefusal, PinnedSlabPool, Runtime,
    Series, StreamReservationLease, TypeId, allocation_attribution,
    testing::{
        ColumnView, column::column_view_to_fixed_width_host_bytes_for_test, dictionary, prelude::BorrowedViewTestingExt,
    },
};
use static_assertions::assert_impl_all;

use crate::common;

assert_impl_all!(HostDataFrame: Send, Sync);
assert_impl_all!(PinnedSlabPool: Clone, Send, Sync);

const SLAB_BYTES: usize = 4 * 1024;
/// Small slabs and regions, so that one buffer spans many slabs and regions.
fn small_slab_pool() -> PinnedSlabPool {
    PinnedSlabPool::new(SLAB_BYTES, 16 * SLAB_BYTES, 64 * 1024 * 1024).unwrap()
}

fn list_array(rows: &[Option<Vec<i64>>]) -> ArrayRef {
    let mut builder = ListBuilder::new(Int64Builder::new());
    for row in rows {
        match row {
            Some(values) => {
                builder.values().append_slice(values);
                builder.append(true);
            },
            None => builder.append(false),
        }
    }
    Arc::new(builder.finish())
}

/// Five rows of every column type the Arrow import builds, with nulls.
fn every_arrow_type_batch() -> RecordBatch {
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("i8", Arc::new(Int8Array::from(vec![Some(1), None, Some(-3), Some(4), Some(5)]))),
        ("i16", Arc::new(Int16Array::from(vec![Some(1), Some(2), None, Some(4), Some(5)]))),
        ("i32", Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5]))),
        ("i64", Arc::new(Int64Array::from(vec![Some(i64::MIN), None, Some(0), Some(i64::MAX), None]))),
        ("u8", Arc::new(UInt8Array::from(vec![0, 1, 2, 254, 255]))),
        ("u16", Arc::new(UInt16Array::from(vec![Some(7), None, Some(9), Some(10), Some(11)]))),
        ("u32", Arc::new(UInt32Array::from(vec![1, 2, 3, 4, u32::MAX]))),
        ("u64", Arc::new(UInt64Array::from(vec![Some(1), Some(2), Some(3), None, Some(u64::MAX)]))),
        ("f32", Arc::new(Float32Array::from(vec![Some(1.5), None, Some(-0.0), Some(f32::INFINITY), Some(3.25)]))),
        ("f64", Arc::new(Float64Array::from(vec![Some(f64::NAN), Some(2.5), None, Some(-1e300), Some(0.0)]))),
        ("bool", Arc::new(BooleanArray::from(vec![Some(true), None, Some(false), Some(true), Some(false)]))),
        ("date", Arc::new(Date32Array::from(vec![Some(0), Some(19_000), None, Some(-1), Some(20_000)]))),
        ("ts_s", Arc::new(TimestampSecondArray::from(vec![Some(1), None, Some(3), Some(4), Some(5)]))),
        ("ts_ms", Arc::new(TimestampMillisecondArray::from(vec![1, 2, 3, 4, 5]))),
        ("ts_us", Arc::new(TimestampMicrosecondArray::from(vec![Some(1), Some(2), None, Some(4), Some(5)]))),
        ("ts_ns", Arc::new(TimestampNanosecondArray::from(vec![Some(1), Some(2), Some(3), None, Some(5)]))),
        ("dur_ns", Arc::new(DurationNanosecondArray::from(vec![Some(-1), None, Some(3), Some(4), Some(5)]))),
        (
            "dec32",
            Arc::new(
                Decimal32Array::from(vec![Some(12_345), None, Some(-1), Some(0), Some(99_999)])
                    .with_precision_and_scale(9, 2)
                    .unwrap(),
            ),
        ),
        (
            "dec64",
            Arc::new(
                Decimal64Array::from(vec![Some(1), Some(-123_456_789_012), None, Some(0), Some(7)])
                    .with_precision_and_scale(18, 4)
                    .unwrap(),
            ),
        ),
        (
            "dec128",
            Arc::new(
                Decimal128Array::from(vec![Some(i128::from(i64::MAX) * 1000), Some(-5), Some(0), None, Some(42)])
                    .with_precision_and_scale(38, 6)
                    .unwrap(),
            ),
        ),
        ("utf8", Arc::new(StringArray::from(vec![Some(""), Some("alpha"), None, Some("βeta"), Some("")]))),
        ("empty_utf8", Arc::new(StringArray::from(vec![""; 5]))),
        ("list", list_array(&[Some(vec![1, 2]), None, Some(vec![]), Some(vec![3]), Some(vec![4, 5, 6])])),
    ];
    RecordBatch::try_from_iter(columns).unwrap()
}

/// The Arrow export of `batch` after a device import, which widens decimals
/// and normalizes list child nullability.
fn device_export(runtime: &Runtime, batch: &RecordBatch) -> RecordBatch {
    runtime.dataframe_from_record_batch(batch).unwrap().to_record_batch().unwrap()
}

/// Nested lists and structs, which only the Parquet reader builds, and a
/// dictionary column.
fn nested_and_dictionary_frame(runtime: &Runtime) -> DataFrame {
    let nested = vec![vec![vec![1, 2], vec![3]], vec![vec![], vec![4, 5]], vec![vec![6]]];
    let frame = common::nested_dataframe(
        runtime,
        vec![
            ("category", common::utf8_array(&["beta", "alpha", "beta"])),
            ("nested", common::nested_int64_list_array(&nested)),
            (
                "point",
                common::struct_array(vec![
                    (
                        "meta",
                        common::struct_array(vec![
                            ("x", common::int64_array(&[1, 2, 3])),
                            ("name", common::utf8_array(&["one", "", "three"])),
                        ]),
                    ),
                    ("coords", common::nested_int64_list_array(&nested)),
                ]),
            ),
        ],
    );
    let category = frame.series("category").unwrap();
    let encoded = dictionary::encode(&category.testing_view().unwrap(), TypeId::Int32).unwrap();
    let category = Series::from_column(encoded).unwrap();
    DataFrame::from_series([
        ("category", category),
        ("nested", frame.series("nested").unwrap()),
        ("point", frame.series("point").unwrap()),
    ])
    .unwrap()
}

fn assert_same_column(expected: &ColumnView<'_>, actual: &ColumnView<'_>, path: &str) {
    let dtype = expected.data_type().unwrap();
    assert_eq!(actual.data_type().unwrap(), dtype, "{path}: type");
    assert_eq!(actual.len().unwrap(), expected.len().unwrap(), "{path}: length");
    assert_eq!(actual.null_count().unwrap(), expected.null_count().unwrap(), "{path}: null count");
    assert_eq!(actual.nullable().unwrap(), expected.nullable().unwrap(), "{path}: null mask presence");
    assert_eq!(actual.to_host_validity().unwrap(), expected.to_host_validity().unwrap(), "{path}: validity");
    match dtype.id() {
        TypeId::String => {
            assert_eq!(actual.to_optional_strings().unwrap(), expected.to_optional_strings().unwrap(), "{path}")
        },
        TypeId::List | TypeId::Struct | TypeId::Dictionary32 | TypeId::Empty => {},
        _ => assert_eq!(
            column_view_to_fixed_width_host_bytes_for_test(actual).unwrap(),
            column_view_to_fixed_width_host_bytes_for_test(expected).unwrap(),
            "{path}: values"
        ),
    }
    let children = expected.num_children().unwrap();
    assert_eq!(actual.num_children().unwrap(), children, "{path}: children");
    for index in 0..children {
        assert_same_column(&expected.child(index).unwrap(), &actual.child(index).unwrap(), &format!("{path}.{index}"));
    }
}

fn assert_same_frame(expected: &DataFrame, actual: &DataFrame) {
    assert_eq!(actual.column_names(), expected.column_names());
    assert_eq!(actual.num_rows(), expected.num_rows());
    for name in expected.column_names() {
        let expected = expected.series(name).unwrap();
        let actual = actual.series(name).unwrap();
        assert_same_column(&expected.testing_view().unwrap(), &actual.testing_view().unwrap(), name);
    }
}

/// Moves `frame` out and back twice, and checks both restores against a
/// device copy taken before the move.
fn round_trip(frame: DataFrame, pool: &PinnedSlabPool) -> DataFrame {
    let reference_runtime = Runtime::new().unwrap();
    let expected = frame.copy_into_runtime(&reference_runtime).unwrap();
    let bytes = frame.host_layout_bytes().unwrap();
    let slab_bytes = frame.host_slab_bytes(pool).unwrap();
    let host = frame.move_to_host(pool).unwrap();
    assert_eq!(host.host_bytes(), bytes);
    assert_eq!(host.slab_bytes(), slab_bytes);
    assert_eq!(pool.usage().leased_bytes, slab_bytes);
    let restored = host.to_device().unwrap();
    assert_same_frame(&expected, &restored);
    assert_same_frame(&expected, &host.to_device().unwrap());
    drop(host);
    assert_eq!(pool.usage().leased_bytes, 0, "dropping the host frame returns its slabs");
    restored
}

fn every_arrow_type_round_trips_with_values_and_nulls() {
    let runtime = Runtime::new().unwrap();
    let batch = every_arrow_type_batch();
    let pool = small_slab_pool();
    let restored = round_trip(runtime.dataframe_from_record_batch(&batch).unwrap(), &pool);
    assert_eq!(restored.to_record_batch().unwrap(), device_export(&runtime, &batch));
}

fn nested_and_dictionary_columns_round_trip() {
    let runtime = Runtime::new().unwrap();
    let pool = small_slab_pool();
    round_trip(nested_and_dictionary_frame(&runtime), &pool);
}

fn buffers_larger_than_slabs_and_regions_round_trip() {
    let runtime = Runtime::new().unwrap();
    let rows = 300_000;
    let values = (0..rows as i64).map(|value| value * 7 - 11).collect::<Vec<_>>();
    let validity = (0..rows).map(|row| row % 13 != 0).collect::<Vec<_>>();
    let words = (0..rows).map(|row| if row % 5 == 0 { String::new() } else { format!("w{row}") }).collect::<Vec<_>>();
    let words = words.iter().map(String::as_str).collect::<Vec<_>>();
    let frame = DataFrame::from_series([
        ("values", Series::from_column(runtime.column_from_slice_nullable(&values, &validity).unwrap()).unwrap()),
        ("words", runtime.series(&words).unwrap()),
    ])
    .unwrap();
    let pool = small_slab_pool();
    assert!(frame.host_layout_bytes().unwrap() > 16 * 16 * SLAB_BYTES, "the frame spans several regions");
    round_trip(frame, &pool);
}

fn zero_rows_and_zero_columns_round_trip() {
    let runtime = Runtime::new().unwrap();
    let pool = small_slab_pool();
    let empty = every_arrow_type_batch().slice(0, 0);
    let restored = round_trip(runtime.dataframe_from_record_batch(&empty).unwrap(), &pool);
    assert_eq!(restored.num_rows(), 0);
    assert_eq!(restored.to_record_batch().unwrap(), device_export(&runtime, &empty));

    let no_columns =
        runtime.dataframe_from_record_batch(&every_arrow_type_batch()).unwrap().select(Vec::<&str>::new()).unwrap();
    assert_eq!(no_columns.host_slab_bytes(&pool).unwrap(), 0);
    let restored = round_trip(no_columns, &pool);
    assert_eq!((restored.num_columns(), restored.num_rows()), (0, 5));
}

fn several_names_of_one_column_move_and_return_as_one_column() {
    let runtime = Runtime::new().unwrap();
    let shared = runtime.series(&[1i32, 2, 3]).unwrap();
    let frame =
        DataFrame::from_series([("a", shared.clone()), ("b", runtime.series(&["x", "y", ""]).unwrap()), ("c", shared)])
            .unwrap();
    assert!(frame.owns_columns_exclusively(), "names of one frame count as one holder");
    let distinct_bytes = frame.select(["a", "b"]).unwrap().host_layout_bytes().unwrap();
    assert_eq!(frame.host_layout_bytes().unwrap(), distinct_bytes, "a column under two names is copied once");
    let pool = small_slab_pool();
    let restored = round_trip(frame, &pool);
    assert_eq!(restored.column_names(), vec!["a", "b", "c"]);
    assert_eq!(common::dataframe_device_ptr(&restored, "a"), common::dataframe_device_ptr(&restored, "c"));
}

fn shared_column_is_refused_and_the_frame_is_unchanged() {
    let runtime = Runtime::new().unwrap();
    let frame = runtime.dataframe_from_record_batch(&every_arrow_type_batch()).unwrap();
    let outside = frame.series("utf8").unwrap();
    assert!(!frame.owns_columns_exclusively());
    let pool = small_slab_pool();
    let Err(HostMoveError::Refused { frame, reason }) = frame.move_to_host(&pool) else {
        panic!("a frame with a shared column must be refused");
    };
    assert_eq!(reason, HostMoveRefusal::SharedColumn { column: "utf8".to_string() });
    assert_eq!(pool.usage().pinned_bytes, 0, "a refused move pins nothing");
    assert_eq!(frame.to_record_batch().unwrap(), device_export(&runtime, &every_arrow_type_batch()));
    drop(outside);
    assert!((*frame).move_to_host(&pool).is_ok(), "the frame moves once it holds its columns alone");
}

fn full_pool_is_refused_and_the_frame_is_unchanged() {
    let runtime = Runtime::new().unwrap();
    let frame = runtime.dataframe_from_record_batch(&every_arrow_type_batch()).unwrap();
    let pool = PinnedSlabPool::new(256, 256, 1024).unwrap();
    let needed = frame.host_slab_bytes(&pool).unwrap();
    assert!(needed > 1024);
    let Err(HostMoveError::Refused { frame, reason }) = frame.move_to_host(&pool) else {
        panic!("a frame larger than the pool must be refused");
    };
    assert_eq!(reason, HostMoveRefusal::PoolFull { slab_bytes: needed });
    assert_eq!(pool.usage().pinned_bytes, 0);
    assert_eq!(pool.usage().leased_bytes, 0);
    assert_eq!(frame.to_record_batch().unwrap(), device_export(&runtime, &every_arrow_type_batch()));
}

/// A runtime whose allocations are charged to a query domain capped at
/// `cap` bytes.
fn capped_runtime(cap: usize) -> (Runtime, StreamReservationLease) {
    let base = Runtime::builder().with_device_memory_manager().build().unwrap();
    let member = common::query_domain_member(&base, 1, cap).unwrap();
    let runtime = base.with_memory_resource_override(member.manager().resource(), "host_move_tests::capped").unwrap();
    (runtime, member)
}

fn domain_bytes(member: &StreamReservationLease) -> u64 {
    member.query_domain_usage().unwrap().current_bytes
}

fn move_releases_and_restore_charges_query_domain_bytes() {
    let (runtime, member) = capped_runtime(64 * 1024 * 1024);
    let frame = runtime.dataframe_from_record_batch(&every_arrow_type_batch()).unwrap();
    let before = domain_bytes(&member);
    let frame_bytes = frame.host_layout_bytes().unwrap() as u64;
    assert!(before >= frame_bytes && frame_bytes > 0);
    let pool = small_slab_pool();
    let host = frame.move_to_host(&pool).unwrap();
    assert_eq!(domain_bytes(&member), before - frame_bytes, "the move frees the frame's device buffers");
    let restored = host.to_device().unwrap();
    assert_eq!(domain_bytes(&member), before, "the restore allocates through the frame's domain");
    assert_eq!(restored.to_record_batch().unwrap(), device_export(&runtime, &every_arrow_type_batch()));
}

fn restore_refused_by_the_query_cap_leaves_the_host_frame_usable() {
    let cap = 4 * 1024 * 1024;
    let (runtime, member) = capped_runtime(cap);
    let values = (0..262_144i64).collect::<Vec<_>>();
    let frame = DataFrame::from_series([("v", runtime.series(&values).unwrap())]).unwrap();
    let pool = small_slab_pool();
    let host: HostDataFrame = frame.move_to_host(&pool).unwrap();
    let filler = runtime.series(&vec![0u8; 3 * 1024 * 1024][..]).unwrap();
    let error = host.to_device().unwrap_err();
    assert_eq!(allocation_attribution(&error), CudfAllocationAttribution::ConfirmedQueryLimit, "{error}");
    assert_eq!(domain_bytes(&member), 3 * 1024 * 1024, "a refused restore keeps no allocation");
    drop(filler);
    let restored = host.to_device().unwrap();
    assert_eq!(restored.series("v").unwrap().to_vec_strict::<i64>().unwrap(), values);
}

fn reused_slabs_need_no_pinning_and_leases_return_to_zero() {
    let runtime = Runtime::new().unwrap();
    let frame = || runtime.dataframe_from_record_batch(&every_arrow_type_batch()).unwrap();
    let needed = frame().host_slab_bytes(&small_slab_pool()).unwrap();
    let pool = PinnedSlabPool::new(SLAB_BYTES, 16 * SLAB_BYTES, needed).unwrap();
    let first = frame().move_to_host(&pool).unwrap();
    assert_eq!(pool.usage().pinned_bytes, needed);
    drop(first);
    assert_eq!(pool.usage().leased_bytes, 0);
    let second =
        frame().move_to_host(&pool).expect("the pool holds one frame, so the second move takes the first's slabs");
    assert_eq!(second.pin_time(), Duration::ZERO, "reused slabs need no pinning");
    assert_eq!(pool.usage().pinned_bytes, needed, "regions stay pinned for the pool's lifetime");
    drop(second);
    assert_eq!(pool.usage().leased_bytes, 0);
}

pub(crate) const CASES: &[crate::NamedCase] = &[
    ("every_arrow_type_round_trips_with_values_and_nulls", every_arrow_type_round_trips_with_values_and_nulls),
    ("nested_and_dictionary_columns_round_trip", nested_and_dictionary_columns_round_trip),
    ("buffers_larger_than_slabs_and_regions_round_trip", buffers_larger_than_slabs_and_regions_round_trip),
    ("zero_rows_and_zero_columns_round_trip", zero_rows_and_zero_columns_round_trip),
    (
        "several_names_of_one_column_move_and_return_as_one_column",
        several_names_of_one_column_move_and_return_as_one_column,
    ),
    ("shared_column_is_refused_and_the_frame_is_unchanged", shared_column_is_refused_and_the_frame_is_unchanged),
    ("full_pool_is_refused_and_the_frame_is_unchanged", full_pool_is_refused_and_the_frame_is_unchanged),
    ("move_releases_and_restore_charges_query_domain_bytes", move_releases_and_restore_charges_query_domain_bytes),
    (
        "restore_refused_by_the_query_cap_leaves_the_host_frame_usable",
        restore_refused_by_the_query_cap_leaves_the_host_frame_usable,
    ),
    ("reused_slabs_need_no_pinning_and_leases_return_to_zero", reused_slabs_need_no_pinning_and_leases_return_to_zero),
];
