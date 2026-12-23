//! Contracts for runtime-owned dense Float32 matrix packing.

use std::sync::Arc;

use ::arrow::{
    array::{Array, FixedSizeListArray, Float64Array, Int8Array, Int64Array, ListArray},
    buffer::{OffsetBuffer, ScalarBuffer},
    datatypes::{DataType as ArrowDataType, Field, Schema},
    record_batch::RecordBatch,
};
use cudf::{
    CudfType, DataFrame, DenseMatrixLayout, ErrorCode, ExecutionBudgetRequest, Runtime, TypeId,
    core::error::{FactKeyName, FactValue},
    frame::dataframe::GpuRecordBatch,
};

use crate::common::{
    execution_budget_token, last_exec_mr_value, last_exec_stream_value, last_sync_stream_value, reset_exec_observation,
};

fn row_major_pack_interleaves_columns_on_target_runtime() {
    let input_runtime = Runtime::new().unwrap();
    let output_runtime = Runtime::new().unwrap();
    let first = input_runtime.column_from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let second = output_runtime.column_from_slice(&[10.0f32, 20.0, 30.0]).unwrap();

    let matrix = output_runtime.pack_columns(&[&first, &second], DenseMatrixLayout::RowMajor).unwrap();

    assert_eq!(matrix.shape(), [3, 2]);
    assert_eq!(matrix.len(), 6);
    assert!(!matrix.is_empty());
    assert_eq!(matrix.layout(), DenseMatrixLayout::RowMajor);
    assert_eq!(matrix.row_stride_elements(), 2);
    assert_eq!(matrix.column_stride_elements(), 1);
    assert_eq!(matrix.placement(), output_runtime.placement());
    assert_eq!(matrix.binding_id(), output_runtime.binding_id());
    assert_eq!(matrix.as_column().data_type().unwrap().id(), TypeId::Float32);
    assert_eq!(matrix.as_column().to_vec::<f32>().unwrap(), vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0]);

    let validated = matrix.validate().unwrap();
    assert_eq!(validated.shape(), matrix.shape());
    assert_eq!(validated.layout(), matrix.layout());
    assert!(!validated.as_ptr().unwrap().is_null());
    assert_eq!(validated.as_ptr().unwrap(), validated.as_ptr().unwrap());
}

fn column_major_pack_concatenates_columns() {
    let runtime = Runtime::new().unwrap();
    let first = runtime.column_from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let second = runtime.column_from_slice(&[10.0f32, 20.0, 30.0]).unwrap();

    let matrix = runtime.pack_columns(&[&first, &second], DenseMatrixLayout::ColumnMajor).unwrap();

    assert_eq!(matrix.shape(), [3, 2]);
    assert_eq!(matrix.row_stride_elements(), 1);
    assert_eq!(matrix.column_stride_elements(), 3);
    assert_eq!(matrix.into_column().to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0]);
}

fn numeric_pack_layouts_round_trip<T: CudfType + PartialEq + std::fmt::Debug>(first: &[T], second: &[T]) {
    let runtime = Runtime::new().unwrap();
    let a = runtime.column_from_slice(first).unwrap();
    let b = runtime.column_from_slice(second).unwrap();
    let rows = first.len();
    let row_major = first.iter().zip(second).flat_map(|(&x, &y)| [x, y]).collect::<Vec<_>>();
    let column_major = first.iter().chain(second).copied().collect::<Vec<_>>();
    for (layout, expected) in
        [(DenseMatrixLayout::RowMajor, &row_major), (DenseMatrixLayout::ColumnMajor, &column_major)]
    {
        let wide = runtime.pack_columns(&[&a, &b], layout).unwrap();
        assert_eq!(wide.element(), T::TYPE_ID);
        assert_eq!(wide.shape(), [rows, 2]);
        assert_eq!(wide.as_column().to_vec::<T>().unwrap(), *expected);
        let flat = runtime.column_from_slice(&row_major).unwrap();
        let nested = runtime.pack_flat_column(&flat, rows, 2, layout).unwrap();
        assert_eq!(nested.element(), T::TYPE_ID);
        assert_eq!(nested.as_column().to_vec::<T>().unwrap(), *expected);
        let validated = nested.validate().unwrap();
        assert_eq!(validated.element(), T::TYPE_ID);
        assert_eq!(validated.binding_id(), runtime.binding_id());
        assert!(!validated.as_ptr().unwrap().is_null());
    }
}

fn numeric_pack_supports_all_element_widths_and_layouts() {
    numeric_pack_layouts_round_trip(&[-5i8, 2, 101], &[7i8, -100, 4]);
    numeric_pack_layouts_round_trip(&[0u8, 200, 255], &[17u8, 1, 42]);
    numeric_pack_layouts_round_trip(&[1.25f64, -2.5, 3.75], &[10.0f64, 20.5, -30.25]);
}

fn pack_rejects_mixed_supported_elements_and_unsupported_first_element() {
    let runtime = Runtime::new().unwrap();
    let int8 = runtime.column_from_slice(&[1i8, 2]).unwrap();
    let uint8 = runtime.column_from_slice(&[3u8, 4]).unwrap();
    let mixed = runtime.pack_columns(&[&int8, &uint8], DenseMatrixLayout::RowMajor).unwrap_err();
    assert_eq!(mixed.code(), ErrorCode::TypeMismatch);
    assert_eq!(mixed.fact_value(FactKeyName::ColumnIndex), Some(&FactValue::Usize(1)));
    assert_eq!(mixed.fact_value(FactKeyName::LeftTypeId), Some(&FactValue::TypeId(TypeId::UInt8)));
    assert_eq!(mixed.fact_value(FactKeyName::RightTypeId), Some(&FactValue::TypeId(TypeId::Int8)));
    let int32 = runtime.column_from_slice(&[1i32, 2]).unwrap();
    for error in [
        runtime.pack_columns(&[&int32], DenseMatrixLayout::RowMajor).unwrap_err(),
        runtime.pack_flat_column(&int32, 1, 2, DenseMatrixLayout::ColumnMajor).unwrap_err(),
    ] {
        assert_eq!(error.code(), ErrorCode::TypeMismatch);
        assert_eq!(error.fact_value(FactKeyName::LeftTypeId), Some(&FactValue::TypeId(TypeId::Int32)));
        assert_eq!(error.detail_value("supported_elements"), Some("Float32, Float64, Int8, UInt8"));
    }
}

fn float64_finite_validation_rejects_nan_and_infinity() {
    let runtime = Runtime::new().unwrap();
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let column = runtime.column_from_slice(&[1.0f64, invalid]).unwrap();
        let matrix = runtime.pack_flat_column(&column, 1, 2, DenseMatrixLayout::ColumnMajor).unwrap();
        let error = matrix.validate().unwrap_err();
        assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(error.detail_value("non_finite_count"), Some("1"));
        assert_eq!(
            error.fact_value(FactKeyName::ExecutionBindingId),
            Some(&FactValue::U64(runtime.binding_id().get()))
        );
    }
    let finite = runtime.column_from_slice(&[1.5f64, -4.0]).unwrap();
    let matrix = runtime.pack_columns(&[&finite], DenseMatrixLayout::RowMajor).unwrap();
    matrix.validate().unwrap();
}

fn list_exports_keep_element_binding_and_finite_evidence() {
    let runtime = Runtime::new().unwrap();
    let item = Arc::new(Field::new("item", ArrowDataType::Int8, false));
    let fixed = FixedSizeListArray::new(Arc::clone(&item), 2, Arc::new(Int8Array::from(vec![-2, 7, 12, -9])), None);
    let schema = Arc::new(Schema::new(vec![Field::new("values", ArrowDataType::FixedSizeList(item, 2), false)]));
    let host = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(fixed) as Arc<dyn Array>]).unwrap();
    let gpu = GpuRecordBatch::new(DataFrame::from_record_batch(&runtime, &host).unwrap(), schema).unwrap();
    let validated = gpu.try_prepare_fixed_size_list_export(0).unwrap();
    assert_eq!(validated.element(), TypeId::Int8);
    assert_eq!(validated.child_byte_offset(), validated.child_offset());
    assert_eq!(validated.binding_id(), runtime.binding_id());
    let packed = validated.pack_active_child_into_runtime(&runtime, DenseMatrixLayout::ColumnMajor).unwrap();
    assert_eq!(packed.into_column().to_vec::<i8>().unwrap(), vec![-2, 12, 7, -9]);

    let item = Arc::new(Field::new("item", ArrowDataType::Float64, false));
    let list = ListArray::new(
        Arc::clone(&item),
        OffsetBuffer::new(ScalarBuffer::from(vec![0, 2, 4])),
        Arc::new(Float64Array::from(vec![1.25, 2.5, -3.0, 4.75])),
        None,
    );
    let schema = Arc::new(Schema::new(vec![Field::new("values", ArrowDataType::List(item), false)]));
    let host = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(list) as Arc<dyn Array>]).unwrap();
    let gpu = GpuRecordBatch::new(DataFrame::from_record_batch(&runtime, &host).unwrap(), schema).unwrap();
    let validated = gpu.try_prepare_uniform_list_export(0).unwrap();
    assert_eq!(validated.element(), TypeId::Float64);
    assert_eq!(validated.child_byte_offset(), validated.child_offset() * 8);
    let packed = validated.pack_active_child_into_runtime(&runtime, DenseMatrixLayout::RowMajor).unwrap();
    assert_eq!(packed.into_column().to_vec::<f64>().unwrap(), vec![1.25, 2.5, -3.0, 4.75]);

    let item = Arc::new(Field::new("item", ArrowDataType::Float64, false));
    let list = ListArray::new(
        Arc::clone(&item),
        OffsetBuffer::new(ScalarBuffer::from(vec![0, 2])),
        Arc::new(Float64Array::from(vec![1.0, f64::INFINITY])),
        None,
    );
    let schema = Arc::new(Schema::new(vec![Field::new("values", ArrowDataType::List(item), false)]));
    let host = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(list) as Arc<dyn Array>]).unwrap();
    let gpu = GpuRecordBatch::new(DataFrame::from_record_batch(&runtime, &host).unwrap(), schema).unwrap();
    let error = gpu.try_prepare_uniform_list_export(0).unwrap_err();
    assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
    assert_eq!(error.detail_value("non_finite_count"), Some("1"));
}

fn pack_rejects_empty_input() {
    let runtime = Runtime::new().unwrap();
    let error =
        runtime.pack_columns(&[], DenseMatrixLayout::RowMajor).expect_err("empty matrix input must be rejected");

    assert_eq!(error.code(), ErrorCode::EmptyInput);
    assert_eq!(error.operation(), "runtime::pack_columns");
    assert_eq!(error.detail_value("reason"), Some("empty_input"));
}

fn pack_rejects_non_float32_column_with_index_and_types() {
    let runtime = Runtime::new().unwrap();
    let first = runtime.column_from_slice(&[1.0f32, 2.0]).unwrap();
    let second = runtime.column_from_slice(&[3i32, 4]).unwrap();
    let error = runtime
        .pack_columns(&[&first, &second], DenseMatrixLayout::RowMajor)
        .expect_err("mixed dtypes must be rejected");

    assert_eq!(error.code(), ErrorCode::TypeMismatch);
    assert_eq!(error.fact_value(FactKeyName::ColumnIndex), Some(&FactValue::Usize(1)));
    assert_eq!(error.fact_value(FactKeyName::LeftTypeId), Some(&FactValue::TypeId(TypeId::Int32)));
    assert_eq!(error.fact_value(FactKeyName::RightTypeId), Some(&FactValue::TypeId(TypeId::Float32)));
}

fn pack_rejects_row_count_mismatch() {
    let runtime = Runtime::new().unwrap();
    let first = runtime.column_from_slice(&[1.0f32, 2.0]).unwrap();
    let second = runtime.column_from_slice(&[3.0f32]).unwrap();
    let error = runtime
        .pack_columns(&[&first, &second], DenseMatrixLayout::ColumnMajor)
        .expect_err("row count mismatch must be rejected");

    assert_eq!(error.code(), ErrorCode::ColumnLengthMismatch);
    assert_eq!(error.fact_value(FactKeyName::ColumnIndex), Some(&FactValue::Usize(1)));
    assert_eq!(error.fact_value(FactKeyName::ExpectedRows), Some(&FactValue::Usize(2)));
    assert_eq!(error.fact_value(FactKeyName::ActualRows), Some(&FactValue::Usize(1)));
}

fn pack_rejects_null_feature_values() {
    let runtime = Runtime::new().unwrap();
    let column = runtime.column_from_slice_nullable(&[1.0f32, 0.0, 3.0], &[true, false, true]).unwrap();
    let error = runtime
        .pack_columns(&[&column], DenseMatrixLayout::RowMajor)
        .expect_err("null feature values must be rejected");

    assert_eq!(error.code(), ErrorCode::NullUnexpected);
    assert_eq!(error.fact_value(FactKeyName::ColumnIndex), Some(&FactValue::Usize(0)));
    assert_eq!(error.detail_value("null_count"), Some("1"));
    assert_eq!(error.detail_value("reason"), Some("null_feature_value"));
}

fn pack_preserves_non_null_nan_and_infinity_for_separate_value_validation() {
    let runtime = Runtime::new().unwrap();
    let column = runtime.column_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]).unwrap();

    let packed = runtime.pack_columns(&[&column], DenseMatrixLayout::RowMajor).unwrap();
    let values = packed.as_column().to_vec::<f32>().unwrap();
    assert!(values[0].is_nan());
    assert_eq!(values[1], f32::INFINITY);
    assert_eq!(values[2], f32::NEG_INFINITY);
}

fn finite_validation_rejects_nan_and_both_infinities() {
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let runtime = Runtime::new().unwrap();
        let column = runtime.column_from_slice(&[1.0f32, invalid, 3.0]).unwrap();
        let matrix = runtime.pack_columns(&[&column], DenseMatrixLayout::RowMajor).unwrap();

        let error = matrix.validate().expect_err("non-finite matrix input must be rejected");

        assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(error.operation(), "packed_matrix::validate");
        assert_eq!(
            error.fact_value(FactKeyName::ValidationReason),
            Some(&FactValue::Str("non_finite_vector_value".into()))
        );
        assert_eq!(error.fact_value(FactKeyName::ExecutionBindingId), Some(&FactValue::U64(matrix.binding_id().get())));
        assert_eq!(
            error.fact_value(FactKeyName::ValidationDevice),
            Some(&FactValue::DeviceId(matrix.device().ordinal() as i32))
        );
        assert_eq!(
            error.fact_value(FactKeyName::ValidationStream),
            Some(&FactValue::Usize(matrix.placement().stream_debug))
        );
        assert_eq!(error.fact_value(FactKeyName::ControlPlaneScalarBytes), Some(&FactValue::Usize(4)));
        assert_eq!(error.detail_value("non_finite_count"), Some("1"));
        assert_eq!(error.detail_value("validation_evidence"), Some("bounded_control_scalar"));
        assert_eq!(error.detail_value("reason"), None);
        assert_eq!(error.detail_value("control_plane_scalar_bytes"), None);
    }
}

fn finite_validation_covers_multi_column_gpu_packed_output() {
    let runtime = Runtime::new().unwrap();
    let first = runtime.column_from_slice(&[1.0f32, 2.0]).unwrap();
    let second = runtime.column_from_slice(&[f32::INFINITY, f32::NEG_INFINITY]).unwrap();
    let matrix = runtime.pack_columns(&[&first, &second], DenseMatrixLayout::ColumnMajor).unwrap();

    let error = matrix.validate().expect_err("all packed columns must participate in finite validation");

    assert_eq!(error.detail_value("non_finite_count"), Some("2"));
    assert_eq!(error.detail_value("validated_values"), Some("4"));
}

fn finite_validation_accepts_empty_matrix_with_bounded_scalar_proof() {
    let runtime = Runtime::new().unwrap();
    let empty = runtime.column_from_slice::<f32>(&[]).unwrap();
    let matrix = runtime.pack_columns(&[&empty], DenseMatrixLayout::RowMajor).unwrap();

    let validated = matrix.validate().unwrap();

    assert_eq!(validated.len(), 0);
    assert!(validated.is_empty());
    assert_eq!(validated.binding_id(), matrix.binding_id());
}

fn finite_validation_uses_exact_binding() {
    let runtime = Runtime::new().unwrap();
    let first = runtime.column_from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let second = runtime.column_from_slice(&[10.0f32, 20.0, 30.0]).unwrap();
    let matrix = runtime.pack_columns(&[&first, &second], DenseMatrixLayout::RowMajor).unwrap();
    let placement = matrix.placement();

    reset_exec_observation();
    let validated = matrix.validate().unwrap();

    assert_eq!(validated.len(), matrix.len());
    assert_eq!(validated.binding_id(), matrix.binding_id());
    assert_eq!(validated.placement(), placement);
    assert_eq!(validated.rows(), matrix.rows());
    assert_eq!(validated.columns(), matrix.columns());
    assert_eq!(validated.row_stride_elements(), matrix.row_stride_elements());
    assert_eq!(validated.column_stride_elements(), matrix.column_stride_elements());
    assert_eq!(last_exec_stream_value(), placement.stream_debug);
    assert_eq!(last_sync_stream_value(), placement.stream_debug);
    assert_eq!(last_exec_mr_value(), placement.memory_resource_debug);
}

fn unpack_dense_matrix_recovers_columns_on_device() {
    let runtime = Runtime::new().unwrap();
    let rows = 4;
    let columns = 3;
    let sources = (0..columns)
        .map(|column| {
            runtime.column_from_slice(&(0..rows).map(|row| (column * 10 + row) as f32).collect::<Vec<_>>()).unwrap()
        })
        .collect::<Vec<_>>();
    for layout in [DenseMatrixLayout::RowMajor, DenseMatrixLayout::ColumnMajor] {
        let packed = runtime.pack_columns(&sources.iter().collect::<Vec<_>>(), layout).unwrap();
        let restored = runtime.unpack_dense_matrix(packed.into_column(), rows, columns, layout).unwrap();
        assert_eq!(restored.len(), sources.len());
        for (column, source) in restored.iter().zip(&sources) {
            assert_eq!(column.to_vec_strict::<f32>().unwrap(), source.to_vec::<f32>().unwrap());
        }
    }
}

/// Bit patterns, so that a comparison covers NaN and signed zero.
fn bits32(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| if value.is_nan() { f32::NAN.to_bits() } else { value.to_bits() }).collect()
}

fn bits64(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| if value.is_nan() { f64::NAN.to_bits() } else { value.to_bits() }).collect()
}

fn nulls_as_nan_pack_converts_each_column_once_on_target_runtime() {
    let input_runtime = Runtime::new().unwrap();
    let output_runtime = Runtime::new().unwrap();
    // 2^60 + 2^36 + 1 lies just above halfway between two Float32 values. It
    // rounds up in one step, and down when Float64 absorbs the last bit first.
    let large = (1_i64 << 60) + (1 << 36) + 1;
    let singles = input_runtime.column_from_slice(&[0.5_f32, f32::NAN, -0.0]).unwrap();
    let host = RecordBatch::try_from_iter([
        ("integers", Arc::new(Int64Array::from(vec![Some(large), None, Some(-3)])) as Arc<dyn Array>),
        ("doubles", Arc::new(Float64Array::from(vec![None, Some(16_777_217.0), Some(0.1)]))),
    ])
    .unwrap();
    let nullable = DataFrame::from_record_batch(&input_runtime, &host).unwrap();
    let (integers, doubles) = (nullable.series("integers").unwrap(), nullable.series("doubles").unwrap());
    let columns = [&singles, integers.as_column(), doubles.as_column()];

    let packed = output_runtime.pack_columns_nulls_as_nan(&columns, TypeId::Float32).unwrap();
    assert_eq!((packed.shape(), packed.layout()), ([3, 3], DenseMatrixLayout::RowMajor));
    assert_eq!(packed.binding_id(), output_runtime.binding_id());
    assert_eq!(
        bits32(&packed.as_column().to_vec::<f32>().unwrap()),
        bits32(&[0.5, large as f32, f32::NAN, f32::NAN, f32::NAN, 16_777_216.0, -0.0, -3.0, 0.1])
    );
    assert_ne!(large as f32, large as f64 as f32);
    assert_eq!(packed.validate_missing_as_nan().unwrap().element(), TypeId::Float32);
    assert_eq!(packed.validate().unwrap_err().detail_value("non_finite_count"), Some("3"));

    let packed = output_runtime.pack_columns_nulls_as_nan(&columns, TypeId::Float64).unwrap();
    assert_eq!(
        bits64(&packed.as_column().to_vec::<f64>().unwrap()),
        bits64(&[0.5, large as f64, f64::NAN, f64::NAN, f64::NAN, 16_777_217.0, -0.0, -3.0, 0.1])
    );
    packed.validate_missing_as_nan().unwrap();
}

fn nulls_as_nan_pack_allocates_only_its_output() {
    const ROWS: usize = 1 << 16;
    let input_runtime = Runtime::new().unwrap();
    let singles = input_runtime.column_from_slice(&vec![0.5_f32; ROWS]).unwrap();
    let validity = (0..ROWS).map(|row| row % 3 != 0).collect::<Vec<_>>();
    let integers = input_runtime.column_from_slice_nullable(&vec![7_i64; ROWS], &validity).unwrap();
    let doubles = input_runtime.column_from_slice_nullable(&vec![0.25_f64; ROWS], &validity).unwrap();
    for (columns, element, element_bytes) in
        [([&singles; 8], TypeId::Float64, 8), ([&integers; 8], TypeId::Float32, 4), ([&doubles; 8], TypeId::Float64, 8)]
    {
        let runtime = Runtime::builder().with_device_memory_manager().build().unwrap();
        let output_bytes = ROWS * 8 * element_bytes;
        let token = execution_budget_token(
            &runtime,
            ExecutionBudgetRequest::new(4 * output_bytes).with_boundary("nulls_as_nan_pack"),
        )
        .unwrap();
        let packed = runtime.pack_columns_nulls_as_nan(&columns, element).unwrap();
        assert_eq!(packed.shape(), [ROWS, 8]);
        assert_eq!(token.reservation_usage().unwrap().peak_bytes, output_bytes as u64, "{element}");
    }
}

fn missing_as_nan_validation_rejects_infinite_and_out_of_range_values() {
    let runtime = Runtime::new().unwrap();
    let column = runtime.column_from_slice(&[f64::NAN, 1.0e300, f64::NEG_INFINITY, 1.0]).unwrap();
    for (element, infinite) in [(TypeId::Float32, "2"), (TypeId::Float64, "1")] {
        let packed = runtime.pack_columns_nulls_as_nan(&[&column], element).unwrap();
        let error = packed.validate_missing_as_nan().unwrap_err();
        assert_eq!(error.code(), ErrorCode::ValueOutOfRange);
        assert_eq!(error.detail_value("infinite_count"), Some(infinite), "{element}");
    }
    let error = runtime.pack_columns_nulls_as_nan(&[], TypeId::Float32).unwrap_err();
    assert_eq!(error.code(), ErrorCode::EmptyInput);
}

fn convert_packed_matrix_to_float32_runs_on_target_runtime() {
    let input_runtime = Runtime::new().unwrap();
    let output_runtime = Runtime::new().unwrap();
    let values = [0.1f64, -3.5, 16_777_217.0, 1.0e300, 7.25, -0.0];
    let first = input_runtime.column_from_slice(&values[..3]).unwrap();
    let second = input_runtime.column_from_slice(&values[3..]).unwrap();
    for layout in [DenseMatrixLayout::RowMajor, DenseMatrixLayout::ColumnMajor] {
        let wide = input_runtime.pack_columns(&[&first, &second], layout).unwrap();
        let narrow = output_runtime.convert_packed_matrix_to_float32(&wide).unwrap();

        assert_eq!(narrow.shape(), [3, 2]);
        assert_eq!(narrow.layout(), layout);
        assert_eq!(narrow.element(), TypeId::Float32);
        assert_eq!(narrow.binding_id(), output_runtime.binding_id());
        let source = wide.as_column().to_vec::<f64>().unwrap();
        let narrowed = narrow.as_column().to_vec::<f32>().unwrap();
        assert_eq!(narrowed, source.iter().map(|value| *value as f32).collect::<Vec<_>>());
        // 16_777_217 lies halfway between two Float32 values and rounds to even.
        assert!(narrowed.contains(&16_777_216.0));
        assert!(narrowed.contains(&f32::INFINITY));
        assert_eq!(narrow.validate().unwrap_err().detail_value("non_finite_count"), Some("1"));
        assert_eq!(wide.element(), TypeId::Float64);
        assert_eq!(wide.as_column().to_vec::<f64>().unwrap().len(), 6);
    }
    let signed = input_runtime.column_from_slice(&[i8::MIN, -1, i8::MAX]).unwrap();
    let signed = input_runtime.pack_columns(&[&signed], DenseMatrixLayout::RowMajor).unwrap();
    let signed = output_runtime.convert_packed_matrix_to_float32(&signed).unwrap();
    assert_eq!(signed.as_column().to_vec::<f32>().unwrap(), [-128.0, -1.0, 127.0]);
    let unsigned = input_runtime.column_from_slice(&[0u8, 128, u8::MAX]).unwrap();
    let unsigned = input_runtime.pack_columns(&[&unsigned], DenseMatrixLayout::RowMajor).unwrap();
    let unsigned = output_runtime.convert_packed_matrix_to_float32(&unsigned).unwrap();
    assert_eq!(unsigned.as_column().to_vec::<f32>().unwrap(), [0.0, 128.0, 255.0]);
    let single = input_runtime.column_from_slice(&[1.5f32, -2.0]).unwrap();
    let single = input_runtime.pack_columns(&[&single], DenseMatrixLayout::RowMajor).unwrap();
    let error = output_runtime.convert_packed_matrix_to_float32(&single).unwrap_err();
    assert_eq!(error.code(), ErrorCode::TypeMismatch);
}

pub(super) const CASES: &[(&str, fn())] = &[
    (
        "matrix_tests::row_major_pack_interleaves_columns_on_target_runtime",
        row_major_pack_interleaves_columns_on_target_runtime,
    ),
    ("matrix_tests::column_major_pack_concatenates_columns", column_major_pack_concatenates_columns),
    (
        "matrix_tests::nulls_as_nan_pack_converts_each_column_once_on_target_runtime",
        nulls_as_nan_pack_converts_each_column_once_on_target_runtime,
    ),
    ("matrix_tests::nulls_as_nan_pack_allocates_only_its_output", nulls_as_nan_pack_allocates_only_its_output),
    (
        "matrix_tests::missing_as_nan_validation_rejects_infinite_and_out_of_range_values",
        missing_as_nan_validation_rejects_infinite_and_out_of_range_values,
    ),
    (
        "matrix_tests::convert_packed_matrix_to_float32_runs_on_target_runtime",
        convert_packed_matrix_to_float32_runs_on_target_runtime,
    ),
    ("matrix_tests::unpack_dense_matrix_recovers_columns_on_device", unpack_dense_matrix_recovers_columns_on_device),
    (
        "matrix_tests::numeric_pack_supports_all_element_widths_and_layouts",
        numeric_pack_supports_all_element_widths_and_layouts,
    ),
    (
        "matrix_tests::pack_rejects_mixed_supported_elements_and_unsupported_first_element",
        pack_rejects_mixed_supported_elements_and_unsupported_first_element,
    ),
    (
        "matrix_tests::float64_finite_validation_rejects_nan_and_infinity",
        float64_finite_validation_rejects_nan_and_infinity,
    ),
    (
        "matrix_tests::list_exports_keep_element_binding_and_finite_evidence",
        list_exports_keep_element_binding_and_finite_evidence,
    ),
    ("matrix_tests::pack_rejects_empty_input", pack_rejects_empty_input),
    (
        "matrix_tests::pack_rejects_non_float32_column_with_index_and_types",
        pack_rejects_non_float32_column_with_index_and_types,
    ),
    ("matrix_tests::pack_rejects_row_count_mismatch", pack_rejects_row_count_mismatch),
    ("matrix_tests::pack_rejects_null_feature_values", pack_rejects_null_feature_values),
    (
        "matrix_tests::pack_preserves_non_null_nan_and_infinity_for_separate_value_validation",
        pack_preserves_non_null_nan_and_infinity_for_separate_value_validation,
    ),
    (
        "matrix_tests::finite_validation_rejects_nan_and_both_infinities",
        finite_validation_rejects_nan_and_both_infinities,
    ),
    (
        "matrix_tests::finite_validation_covers_multi_column_gpu_packed_output",
        finite_validation_covers_multi_column_gpu_packed_output,
    ),
    (
        "matrix_tests::finite_validation_accepts_empty_matrix_with_bounded_scalar_proof",
        finite_validation_accepts_empty_matrix_with_bounded_scalar_proof,
    ),
    ("matrix_tests::finite_validation_uses_exact_binding", finite_validation_uses_exact_binding),
];
